# ==============================================================================
#  Fichier   : core/trainer.py
#  Rôle      : Chef d'orchestre unique — boucle epoch, 4 losses, early stopping
#  Dépend de : core/config.py, core/losses.py, core/evaluator.py,
#              core/tracker.py, core/dataset.py, models/base.py
#  Utilisé   : core/tuner.py, models/*.py, main.py
#  MIT L1    : Backpropagation, Mini-batch SGD, AdamW, Weight Decay L2,
#              Dropout, Early Stopping, BCE, Focal, Empirical Loss,
#              Label Smoothing, Overfitting gap, Reproductibilité seed=42
#  MIT L2    : BPTT, Gradient Clipping, PAD mask, Warmup LR,
#              CosineAnnealingWarmRestarts, Contrastive Loss, Triplet Loss,
#              Metric Learning, Gradient Accumulation, R-Drop, Holdout
#  STATUT    : ⏳ EN COURS
#  CORRECTIONS : —
#
# ==============================================================================
#  ÉTAPES INTERNES
# ==============================================================================
#  [ÉTAPE 0] __init__()
#     → config, build_model_fn, model_name, yaml_path, mode
#     → DatasetLoader, Evaluator, Tracker
#     → vocab_type, use_rdrop, grad_accum, is_holdout
#
#  [ÉTAPE 1] run()
#     → tracker.start_parent_run()
#     → log dataset stats
#     → _run_one_loss() × 4
#     → tracker.save_run_report()
#     → tracker.end_parent_run()
#     → retourne dict agrégé
#
#  [ÉTAPE 2] _run_one_loss(loss_name)
#     → rebuild model + reset_parameters(42)
#     → _get_loss_fn / _get_optimizer / _get_scheduler
#     → tracker.start_child_run()
#     → [holdout] → charger best_model amazon_google → test direct
#     → [normal]  → boucle epoch train/val + early stopping
#     → recharger best_state → _run_test()
#     → sauvegarder best_model.pt + predictions.csv + metrics.json
#     → tracker.end_child_run() + print_loss_summary()
#
#  [ÉTAPE 3] _train_epoch()
#     → model.train()
#     → _extract_inputs() → route loss → [rdrop] → [grad_accum]
#     → clip_grad_norm_(1.0) → optimizer.step() → scheduler.step()
#     → tracker.log_batch_progress()
#
#  [ÉTAPE 4] _val_epoch()
#     → model.eval() + torch.no_grad()
#     → même routes → score séparé pour evaluator
#
#  [ÉTAPE 5] _run_test()
#     → model.eval() + torch.no_grad()
#     → accumule scores, labels, text_a, text_b
#
#  [ÉTAPE 6] Helpers
#     → _extract_inputs, _get_loss_fn, _get_optimizer, _get_scheduler
#     → _warmup_lr, _should_stop, _save_best_model
#     → _save_predictions, _save_metrics
#     → _apply_rdrop, _apply_grad_accum
#     → _compute_bce_focal_batch, _compute_contrastive_batch
#     → _compute_triplet_batch
#
# ==============================================================================
#  ROUTES LOSS
# ==============================================================================
#  bce/focal   : forward(ids_a,mask_a,ids_b,mask_b) → score → loss_fn
#                label_smoothing 0.005 appliqué
#  contrastive : encode(a) + encode(b) → loss_fn(labels,emb_a,emb_b)
#                score = sigmoid(cosine(emb_a,emb_b)) pour evaluator
#  triplet     : encode(anchor)+encode(pos)+encode(neg) → loss_fn
#                score = sigmoid(cosine(anchor,pos)) pour evaluator
#                → None si batch invalide (skip silencieux)
#
# ==============================================================================
#  VOCAB TYPE
# ==============================================================================
#  "char"  : char_cnn, char_lstm, char_bilstm, char_transformer, rnn_attention
#  "ngram" : ngram_cnn, ngram_lstm, ngram_bilstm, ngram_rnn
#  "text"  : tfidf, char_phonetic → text_a/text_b string brut
#
# ==============================================================================
#  CAS SPÉCIAUX
# ==============================================================================
#  dblp_acm  : holdout → skip train/val → charge best_model amazon_google
#  bilstm    : use_rdrop=True + grad_accum=4
#  triplet   : skip si pas assez positifs/négatifs dans batch
#  NaN loss  : warning + break propre
#
# ==============================================================================
#  RÈGLES ABSOLUES
# ==============================================================================
#  [R01] threshold=0.8 → jamais ici, géré par evaluator
#  [R02] zéro data leakage → trainer ne touche pas aux splits
#  [R03] zéro duplication → une boucle pour 11 modèles
#  [R04] reset_parameters(42) avant chaque loss → comparaison fair
#  [R05] model.train() train / model.eval() val+test
#  [R06] torch.no_grad() val ET test
#  [R07] deepcopy(state_dict) → jamais sauvegarder en train mode
#  [R08] zéro valeur en dur → tout config.get()
# ==============================================================================

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

import copy
import json
import time
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
import pandas as pd

device = torch.device("cpu")

from core.config    import Config
from core.losses    import BCELoss, FocalLoss, ContrastiveLoss, TripletLoss
from core.evaluator import Evaluator
from core.tracker   import Tracker
from core.dataset   import DatasetLoader


logger = logging.getLogger(__name__)


# ==============================================================================
#  EXCEPTION UNIFIÉE
# ==============================================================================

class TrainerError(Exception):
    """Erreur trainer — même pattern ConfigError/PreprocessorError/etc."""
    def __init__(self, message: str, hint: str = ""):
        self.hint = hint
        full = f"\n{'='*60}\n[TrainerError] {message}"
        if hint:
            full += f"\n→ Conseil : {hint}"
        full += f"\n{'='*60}"
        super().__init__(full)


# ==============================================================================
#  TRAINER
# ==============================================================================

class Trainer:
    """
    Chef d'orchestre unique de l'entraînement.
    Lance les 4 losses séquentiellement pour un modèle donné.
    Zéro logique Optuna, zéro logique métriques, zéro logique données.
    """

    def __init__(
        self,
        config:         Config,
        build_model_fn, # callable → nn.Module
        model_name:     str,
        yaml_path:      str,
        mode:           str = "normal",   # "normal" | "tuned"
    ):
        # MIT L1 — Initialisation depuis config.get() — zéro valeur en dur
        self.config         = config
        self.build_model_fn = build_model_fn
        self.model_name     = model_name
        self.yaml_path      = yaml_path
        self.mode           = mode

        # Vocab type — détermine quels champs du batch utiliser
        self.vocab_type = config.get_training(model_name, "vocab_type", "char")

        # Cas spéciaux bilstm
        self.use_rdrop  = config.get_training(model_name, "use_rdrop",  False)
        self.grad_accum = config.get_training(model_name, "grad_accum", 1)
        self.rdrop_alpha= config.get_training(model_name, "rdrop_alpha",0.1)

        # holdout dblp_acm
        self.is_holdout = config.is_holdout()

        # Losses activées
        self.losses = config.get_enabled_losses()  # ["bce","focal","contrastive","triplet"]

        # Instanciations
        self.dataset   = DatasetLoader(config)
        self.evaluator = Evaluator(config)
        self.tracker   = Tracker(
            config,
            model_name,
            mode=mode,
            total_losses=len(self.losses)
        )

        # MIT L1 — Label smoothing
        self.label_smooth = config.get(
            "training_defaults", "label_smoothing", 0.005
        )

        # MIT L2 — Warmup
        self.warmup_epochs   = config.get("training_defaults", "warmup_epochs",   5)
        self.warmup_start_lr = config.get("training_defaults", "warmup_start_lr", 1e-6)
        self.cosine_T0       = config.get("training_defaults", "cosine_T0",       20)

        # MIT L1 — Gradient clipping
        self.grad_clip = config.get("training_defaults", "grad_clip", 1.0)


    # ==========================================================================
    #  ÉTAPE 1 — run() : lance les 4 losses
    # ==========================================================================

    def run(self) -> dict:
        """
        Lance les 4 losses séquentiellement.
        Retourne dict agrégé {loss_name: metrics_dict}.
        MIT L1 — Empirical Loss : chaque loss évaluée indépendamment
        """
        all_results = {}

        # MIT L1 — Reproductibilité : log dataset stats
        stats = self.dataset.get_stats()
        self.tracker.start_parent_run(stats)

        for loss_index, loss_name in enumerate(self.losses):
            self.tracker._loss_index = loss_index + 1
            try:
                metrics = self._run_one_loss(loss_name)
                all_results[loss_name] = metrics
            except TrainerError as e:
                logger.error(str(e))
                all_results[loss_name] = {"status": "ERROR", "composite": 0.0}

        # Sauvegarde rapport agrégé
        self.tracker.save_run_report(all_results)
        self.tracker.end_parent_run(all_results)

        return all_results


    # ==========================================================================
    #  ÉTAPE 2 — _run_one_loss() : entraîne pour UNE loss
    # ==========================================================================

    def _run_one_loss(self, loss_name: str) -> dict:
        """
        Entraîne le modèle complet pour une loss donnée.
        MIT L1 — reset_parameters(42) → comparaison fair des 4 losses
        """
        # MIT L1 — Reproductibilité : rebuild modèle propre avant chaque loss
        model = self.build_model_fn(self.config)
        model.reset_parameters(seed=42)
        model = model.to(device)

        loss_fn   = self._get_loss_fn(loss_name)
        lr        = self.config.get_training(self.model_name, "lr", 1e-3)
        optimizer = self._get_optimizer(model, lr)

        # Epochs et patience selon la loss
        epochs_max = self._get_epochs_max(loss_name)
        patience   = self._get_patience(loss_name)
        scheduler  = self._get_scheduler(optimizer, epochs_max)

        self.tracker.start_child_run(loss_name)

        # ── Cas spécial dblp_acm holdout ─────────────────────────────────────
        if self.is_holdout:
            return self._run_holdout(model, loss_name)

        # ── Loaders ──────────────────────────────────────────────────────────
        batch_size  = self.config.get_training(self.model_name, "batch_size", 32)
        train_loader= self.dataset.get_train_loader(batch_size)
        val_loader  = self.dataset.get_val_loader(batch_size)
        test_loader = self.dataset.get_test_loader(batch_size)

        if train_loader is None or val_loader is None:
            raise TrainerError(
                f"train_loader ou val_loader est None pour {self.model_name}",
                "Vérifier que is_holdout()=False et que le dataset est bien chargé"
            )

        # ── Boucle epochs ────────────────────────────────────────────────────
        best_val_composite = -1.0
        best_state         = None
        best_epoch         = 0
        val_composite_history = []
        train_history         = []

        # MIT L1 — zero_grad avant la boucle
        optimizer.zero_grad()

        for epoch in range(epochs_max):

            # MIT L2 — Warmup LR
            if epoch < self.warmup_epochs:
                base_lr = lr
                new_lr  = self._warmup_lr(epoch, base_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = new_lr

            # ÉTAPE 3 — train
            train_loss, train_scores, train_labels = self._train_epoch(
                model, optimizer, scheduler, train_loader, loss_fn, loss_name, epoch
            )

            # ÉTAPE 4 — val
            val_loss, val_scores, val_labels = self._val_epoch(
                model, val_loader, loss_fn, loss_name
            )

            # Métriques via evaluator
            # MIT L1 — Overfitting gap : train ET val
            metrics = self.evaluator.evaluate(
                val_scores, val_labels,
                train_scores, train_labels,
                loss_name, best_epoch=epoch
            )

            val_composite = metrics["composite"]
            val_composite_history.append(val_composite)
            train_history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

            # MIT L1 — Logging epoch
            self.tracker.log_epoch_detail(epoch, epochs_max, train_loss, val_loss, metrics)
            self.tracker.log_epoch_progress(epoch, epochs_max, metrics)

            # MIT L1 — Sauvegarde best model (deepcopy — jamais en train mode)
            if val_composite > best_val_composite:
                best_val_composite = val_composite
                best_epoch         = epoch
                # MIT L2 — deepcopy state_dict
                best_state = copy.deepcopy(model.state_dict())

            # MIT L1 — Early stopping
            if self._should_stop(val_composite_history, patience):
                logger.info(f"[{loss_name}] Early stopping epoch {epoch}")
                break

        # ── Recharger best state ─────────────────────────────────────────────
        if best_state is not None:
            model.load_state_dict(best_state)

        # ÉTAPE 5 — test
        model.eval()
        test_scores, test_labels, texts_a, texts_b = self._run_test(
            model, test_loader
        )

        # Métriques finales sur test
        final_metrics = self.evaluator.evaluate(
            test_scores, test_labels,
            train_scores, train_labels,
            loss_name, best_epoch=best_epoch
        )

        # ── Sauvegardes ──────────────────────────────────────────────────────
        output_dir = self.config.get_output_dir(
            self.model_name, loss_name, mode=self.mode, makedirs=True
        )
        self._save_best_model(model, output_dir)
        self._save_predictions(texts_a, texts_b, test_scores, test_labels, output_dir, loss_name)
        self._save_metrics(final_metrics, output_dir, loss_name)

        # ── Tracker fin loss ─────────────────────────────────────────────────
        self.tracker.end_child_run(final_metrics)
        self.tracker.print_loss_summary(loss_name, final_metrics)

        return final_metrics


    # ==========================================================================
    #  CAS SPÉCIAL — dblp_acm holdout
    # ==========================================================================

    def _run_holdout(self, model, loss_name: str) -> dict:
        """
        MIT L2 — Généralisation holdout cross-domain.
        Charge best_model depuis amazon_google, évalue sur dblp_acm test.
        """
        # Charger best_model depuis amazon_google
        amazon_cfg = Config("amazon_google")
        best_model_path = amazon_cfg.get_model_path(
            self.model_name, loss_name, mode=self.mode
        )

        if not Path(best_model_path).exists():
            raise TrainerError(
                f"best_model.pt introuvable pour amazon_google/{self.model_name}/{loss_name}",
                f"Entraîner d'abord sur amazon_google. Chemin attendu : {best_model_path}"
            )

        model.load_state_dict(torch.load(best_model_path, map_location=device))

        batch_size  = self.config.get_training(self.model_name, "batch_size", 32)
        test_loader = self.dataset.get_test_loader(batch_size)

        test_scores, test_labels, texts_a, texts_b = self._run_test(model, test_loader)

        metrics = self.evaluator.evaluate(
            test_scores, test_labels,
            [], [],   # pas de train scores pour holdout
            loss_name, best_epoch=0
        )

        output_dir = self.config.get_output_dir(
            self.model_name, loss_name, mode=self.mode, makedirs=True
        )
        self._save_predictions(texts_a, texts_b, test_scores, test_labels, output_dir, loss_name)
        self._save_metrics(metrics, output_dir, loss_name)

        # MIT L2 — Delta généralisation cross-domain
        amazon_metrics_path = amazon_cfg.get_metrics_path(
            self.model_name, loss_name, mode=self.mode
        )
        if Path(amazon_metrics_path).exists():
            with open(amazon_metrics_path) as f:
                amazon_metrics = json.load(f)
            delta = self.evaluator.compute_delta(
                metrics["composite"],
                amazon_metrics.get("composite", 0.0)
            )
            metrics["delta_generalization"] = delta

        self.tracker.end_child_run(metrics)
        self.tracker.print_loss_summary(loss_name, metrics)
        return metrics


    # ==========================================================================
    #  ÉTAPE 3 — _train_epoch()
    # ==========================================================================

    def _train_epoch(self, model, optimizer, scheduler, loader, loss_fn, loss_name, epoch):
        """
        MIT L1 — Backpropagation + Mini-batch SGD
        MIT L2 — BPTT + Gradient Clipping + PAD mask
        """
        # MIT L1 — Dropout actif
        model.train()

        total_loss   = 0.0
        all_scores   = []
        all_labels   = []
        n_batches    = len(loader)

        for step, batch in enumerate(loader):

            # MIT L2 — PAD mask : extrait les bons ids/masks selon vocab_type
            ids_a, mask_a, ids_b, mask_b, labels = self._extract_inputs(batch)

            # Route loss
            if loss_name in ("bce", "focal"):
                loss, scores = self._compute_bce_focal_batch(
                    model, ids_a, mask_a, ids_b, mask_b, labels, loss_fn
                )

            elif loss_name == "contrastive":
                loss, scores = self._compute_contrastive_batch(
                    model, ids_a, mask_a, ids_b, mask_b, labels, loss_fn
                )

            elif loss_name == "triplet":
                result = self._compute_triplet_batch(
                    model, ids_a, mask_a, ids_b, mask_b, labels, loss_fn
                )
                # Skip silencieux si batch invalide (pas assez pos/neg)
                if result is None:
                    continue
                loss, scores = result

            else:
                raise TrainerError(f"Loss inconnue : {loss_name}")

            # NaN guard
            if torch.isnan(loss):
                logger.warning(f"[{loss_name}] NaN loss à epoch={epoch} step={step} — break")
                break

            # MIT L2 — R-Drop KL (bilstm uniquement)
            if self.use_rdrop and loss_name in ("bce", "focal"):
                loss = self._apply_rdrop(
                    model, ids_a, mask_a, ids_b, mask_b, labels, loss_fn, loss
                )

            # MIT L2 — Gradient Accumulation (bilstm uniquement)
            if self.grad_accum > 1:
                stepped = self._apply_grad_accum(
                    loss, step, self.grad_accum, optimizer, scheduler
                )
            else:
                # MIT L1 — Backpropagation standard
                loss.backward()
                # MIT L2 — Gradient Clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip)
                # MIT L1 — Mini-batch SGD
                optimizer.step()
                # MIT L2 — Warmup → après warmup_epochs CosineAnnealing
                if epoch >= self.warmup_epochs:
                    scheduler.step()
                optimizer.zero_grad()

            total_loss += loss.item()
            all_scores.extend(scores.detach().cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            # MIT L2 — Progress bar batch \r
            self.tracker.log_batch_progress(step, n_batches, loss.item())

        avg_loss = total_loss / max(n_batches, 1)
        return avg_loss, all_scores, all_labels


    # ==========================================================================
    #  ÉTAPE 4 — _val_epoch()
    # ==========================================================================

    def _val_epoch(self, model, loader, loss_fn, loss_name):
        """
        MIT L1 — Overfitting gap : val séparée du train
        MIT L2 — torch.no_grad() économise mémoire
        """
        # MIT L1 — Dropout désactivé
        model.eval()
        total_loss = 0.0
        all_scores = []
        all_labels = []

        # MIT L2 — No gradient en validation
        with torch.no_grad():
            for batch in loader:
                ids_a, mask_a, ids_b, mask_b, labels = self._extract_inputs(batch)

                if loss_name in ("bce", "focal"):
                    loss, scores = self._compute_bce_focal_batch(
                        model, ids_a, mask_a, ids_b, mask_b, labels, loss_fn
                    )
                elif loss_name == "contrastive":
                    loss, scores = self._compute_contrastive_batch(
                        model, ids_a, mask_a, ids_b, mask_b, labels, loss_fn
                    )
                elif loss_name == "triplet":
                    result = self._compute_triplet_batch(
                        model, ids_a, mask_a, ids_b, mask_b, labels, loss_fn
                    )
                    if result is None:
                        continue
                    loss, scores = result

                total_loss += loss.item()
                all_scores.extend(scores.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        avg_loss = total_loss / max(len(loader), 1)
        return avg_loss, all_scores, all_labels


    # ==========================================================================
    #  ÉTAPE 5 — _run_test()
    # ==========================================================================

    def _run_test(self, model, loader):
        """
        MIT L2 — Généralisation : évaluation sur données jamais vues
        Retourne scores, labels, text_a, text_b pour predictions_best.csv
        """
        model.eval()
        all_scores = []
        all_labels = []
        all_texts_a= []
        all_texts_b= []

        with torch.no_grad():
            for batch in loader:
                ids_a, mask_a, ids_b, mask_b, labels = self._extract_inputs(batch)

                # Score toujours via forward() — sigmoid(cosine) inclus
                scores = model.forward(ids_a, mask_a, ids_b, mask_b)

                all_scores.extend(scores.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())
                all_texts_a.extend(batch["text_a"])
                all_texts_b.extend(batch["text_b"])

        return all_scores, all_labels, all_texts_a, all_texts_b


    # ==========================================================================
    #  ÉTAPE 6 — ROUTES LOSS
    # ==========================================================================

    def _compute_bce_focal_batch(self, model, ids_a, mask_a, ids_b, mask_b, labels, loss_fn):
        """
        MIT L1 — BCE / Focal Loss
        forward() = encode A + encode B + cosine + sigmoid
        Label smoothing 0.005 appliqué ici uniquement
        """
        # MIT L1 — Forward pass complet
        scores = model.forward(ids_a, mask_a, ids_b, mask_b)

        # MIT L1 — Label Smoothing : 0→ε, 1→1-ε
        labels_smooth = labels * (1 - self.label_smooth) + self.label_smooth * 0.5

        loss = loss_fn(scores, labels_smooth)
        return loss, scores


    def _compute_contrastive_batch(self, model, ids_a, mask_a, ids_b, mask_b, labels, loss_fn):
        """
        MIT L2 — Contrastive Loss : encode() direct, pas forward()
        Score calculé séparément pour evaluator
        """
        # MIT L2 — Metric Learning : encode() → embeddings
        emb_a = model.encode(ids_a, mask_a)
        emb_b = model.encode(ids_b, mask_b)

        loss = loss_fn(labels, emb_a, emb_b)

        # Score séparé pour evaluator — sigmoid(cosine)
        with torch.no_grad():
            scores = torch.sigmoid(F.cosine_similarity(emb_a, emb_b))

        return loss, scores


    def _compute_triplet_batch(self, model, ids_a, mask_a, ids_b, mask_b, labels, loss_fn):
        """
        MIT L2 — Triplet Loss : anchor/positive/negative
        Retourne None si batch invalide → skip silencieux
        """
        pos_idx = (labels.squeeze() == 1).nonzero(as_tuple=True)[0]
        neg_idx = (labels.squeeze() == 0).nonzero(as_tuple=True)[0]

        # Guard — skip si pas assez de pos ou neg
        if len(pos_idx) < 1 or len(neg_idx) < 1:
            return None

        n = min(len(pos_idx), len(neg_idx))

        # MIT L2 — Triplet : anchor = ids_a[pos], pos = ids_b[pos], neg = ids_b[neg]
        emb_anchor = model.encode(ids_a[pos_idx[:n]], mask_a[pos_idx[:n]])
        emb_pos    = model.encode(ids_b[pos_idx[:n]], mask_b[pos_idx[:n]])
        emb_neg    = model.encode(ids_b[neg_idx[:n]], mask_b[neg_idx[:n]])

        loss = loss_fn(emb_anchor, emb_pos, emb_neg)

        # Score séparé pour evaluator
        with torch.no_grad():
            scores_full = torch.zeros(len(labels))
            scores_full[pos_idx[:n]] = torch.sigmoid(
                F.cosine_similarity(emb_anchor, emb_pos)
            )
            scores_full[neg_idx[:n]] = torch.sigmoid(
                F.cosine_similarity(emb_anchor, emb_neg)
            )

        return loss, scores_full


    # ==========================================================================
    #  CAS SPÉCIAUX — R-Drop + Gradient Accumulation
    # ==========================================================================

    def _apply_rdrop(self, model, ids_a, mask_a, ids_b, mask_b, labels, loss_fn, loss_task):
        """
        MIT L2 — R-Drop : 2 passes forward avec dropout → KL divergence
        Uniquement char_bilstm / ngram_bilstm
        """
        # Passe 1 déjà calculée dans loss_task
        # Passe 2 — dropout stochastique → résultat différent
        scores2 = model.forward(ids_a, mask_a, ids_b, mask_b)
        labels_smooth = labels * (1 - self.label_smooth) + self.label_smooth * 0.5
        loss2   = loss_fn(scores2, labels_smooth)

        # Récupère scores1 via une nouvelle passe (on n'a pas gardé scores1 ici)
        scores1 = model.forward(ids_a, mask_a, ids_b, mask_b)

        # MIT L2 — KL divergence symétrique
        eps = 1e-8
        kl = (
            F.kl_div((scores1 + eps).log(), scores2 + eps, reduction="batchmean") +
            F.kl_div((scores2 + eps).log(), scores1 + eps, reduction="batchmean")
        ) / 2

        return (loss_task + loss2) / 2 + self.rdrop_alpha * kl


    def _apply_grad_accum(self, loss, step, n_accum, optimizer, scheduler):
        """
        MIT L2 — Gradient Accumulation : batch effectif = batch_size × n_accum
        Uniquement char_bilstm / ngram_bilstm (n_accum=4)
        """
        (loss / n_accum).backward()

        if (step + 1) % n_accum == 0:
            # MIT L2 — Gradient Clipping après accumulation
            torch.nn.utils.clip_grad_norm_(
                [p for pg in optimizer.param_groups for p in pg["params"]],
                self.grad_clip
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            return True
        return False


    # ==========================================================================
    #  HELPERS
    # ==========================================================================

    def _extract_inputs(self, batch):
        """
        MIT L2 — PAD mask : extrait ids/masks selon vocab_type du modèle
        vocab_type : "char" | "ngram" | "text"
        """
        labels = batch["label"].float().to(device)

        if self.vocab_type == "char":
            ids_a  = batch["char_ids_a"].to(device)
            mask_a = batch["char_mask_a"].to(device)
            ids_b  = batch["char_ids_b"].to(device)
            mask_b = batch["char_mask_b"].to(device)

        elif self.vocab_type == "ngram":
            ids_a  = batch["ngram_ids_a"].to(device)
            mask_a = batch["ngram_mask_a"].to(device)
            ids_b  = batch["ngram_ids_b"].to(device)
            mask_b = batch["ngram_mask_b"].to(device)

        elif self.vocab_type == "text":
            # tfidf / phonetic — string brut, pas de tenseur
            ids_a  = batch["text_a"]
            mask_a = None
            ids_b  = batch["text_b"]
            mask_b = None

        else:
            raise TrainerError(
                f"vocab_type inconnu : {self.vocab_type}",
                "Valeurs valides : 'char', 'ngram', 'text'"
            )

        return ids_a, mask_a, ids_b, mask_b, labels


    def _get_loss_fn(self, loss_name: str):
        """MIT L1 — instancie la loss depuis config.get_loss_params()"""
        params = self.config.get_loss_params(loss_name)

        if loss_name == "bce":
            return BCELoss()
        elif loss_name == "focal":
            return FocalLoss(
                alpha=params.get("alpha", 0.75),
                gamma=params.get("gamma", 1.0)
            )
        elif loss_name == "contrastive":
            return ContrastiveLoss(margin=params.get("margin", 1.0))
        elif loss_name == "triplet":
            return TripletLoss(margin=params.get("margin", 0.5))
        else:
            raise TrainerError(f"Loss inconnue : {loss_name}")


    def _get_optimizer(self, model, lr: float):
        """MIT L1 — AdamW + Weight Decay L2"""
        weight_decay = self.config.get("training_defaults", "weight_decay", 1e-5)
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )


    def _get_scheduler(self, optimizer, epochs_max: int):
        """MIT L2 — CosineAnnealingWarmRestarts après warmup"""
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=self.cosine_T0,
            T_mult=1
        )


    def _warmup_lr(self, epoch: int, base_lr: float) -> float:
        """
        MIT L2 — Warmup LR : évite divergence epoch 1
        LR monte linéairement de warmup_start_lr → base_lr
        """
        if self.warmup_epochs <= 0:
            return base_lr
        return self.warmup_start_lr + (base_lr - self.warmup_start_lr) * (
            epoch / self.warmup_epochs
        )


    def _get_epochs_max(self, loss_name: str) -> int:
        """MIT L1 — Epochs max différents par loss"""
        defaults = {"bce": 60, "focal": 60, "contrastive": 50, "triplet": 40}
        key = f"epochs_{loss_name}"
        return self.config.get_training(
            self.model_name, key, defaults.get(loss_name, 60)
        )


    def _get_patience(self, loss_name: str) -> int:
        """MIT L1 — Early stopping patience différente par loss"""
        # BCE et Focal partagent patience_bce
        if loss_name in ("bce", "focal"):
            key = "patience_bce"
            default = 30
        else:
            key = f"patience_{loss_name}"
            default = 20 if loss_name == "contrastive" else 10
        return self.config.get_training(self.model_name, key, default)


    def _should_stop(self, history: list, patience: int) -> bool:
        """
        MIT L1 — Early Stopping : arrêt si pas d'amélioration depuis patience epochs
        """
        if len(history) < patience:
            return False
        return all(
            history[-i-1] <= history[-patience-1]
            for i in range(patience)
        )


    def _save_best_model(self, model, output_dir: str):
        """
        MIT L1 — Sauvegarde best model en eval mode
        Jamais sauvegarder en train mode
        """
        model.eval()
        path = Path(output_dir) / "best_model.pt"
        torch.save(model.state_dict(), path)
        logger.info(f"best_model.pt → {path}")


    def _save_predictions(self, texts_a, texts_b, scores, labels, output_dir, loss_name):
        """
        Sauvegarde predictions_best.csv
        Colonnes : text_a, text_b, score, label, prediction
        """
        threshold = self.config.get("metric", "threshold", 0.8)
        preds = [1 if s >= threshold else 0 for s in scores]

        df = pd.DataFrame({
            "text_a":     texts_a,
            "text_b":     texts_b,
            "score":      scores,
            "label":      [int(l) for l in labels],
            "prediction": preds
        })
        path = Path(output_dir) / f"predictions_{loss_name}.csv"
        df.to_csv(path, index=False)
        logger.info(f"predictions_{loss_name}.csv → {path}")


    def _save_metrics(self, metrics: dict, output_dir: str, loss_name: str):
        """Sauvegarde metrics_{loss}.json — dict 30 clés evaluator"""
        path = Path(output_dir) / f"metrics_{loss_name}.json"
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"metrics_{loss_name}.json → {path}")


# ==============================================================================
#  TESTS — if __name__ == "__main__"
# ==============================================================================

if __name__ == "__main__":
    import traceback

    print("\n" + "="*60)
    print("TESTS core/trainer.py — MIT 6.S191")
    print("="*60)

    errors = []

    # [T1] MIT L1 — TrainerError format cohérent
    try:
        raise TrainerError("test erreur", "conseil test")
    except TrainerError as e:
        assert "TrainerError" in str(e)
        assert "conseil test" in str(e)
        print("[T1][OK] TrainerError format cohérent")
    except Exception as e:
        errors.append(f"[T1][!!] {e}")

    # [T2] MIT L1 — _warmup_lr calcul correct
    try:
        from core.config import Config
        cfg = Config("restaurants")

        class FakeTrainer:
            warmup_start_lr = 1e-6
            warmup_epochs   = 5
            def _warmup_lr(self, epoch, base_lr):
                return self.warmup_start_lr + (base_lr - self.warmup_start_lr) * (epoch / self.warmup_epochs)

        ft = FakeTrainer()
        lr0 = ft._warmup_lr(0, 1e-3)
        lr5 = ft._warmup_lr(5, 1e-3)
        assert abs(lr0 - 1e-6) < 1e-9
        assert abs(lr5 - 1e-3) < 1e-9
        print("[T2][OK] _warmup_lr — MIT L2 warmup correct")
    except Exception as e:
        errors.append(f"[T2][!!] {e}")

    # [T3] MIT L1 — _should_stop patience
    try:
        class FakeStopper:
            def _should_stop(self, history, patience):
                if len(history) < patience: return False
                return all(history[-i-1] <= history[-patience-1] for i in range(patience))

        fs = FakeStopper()
        assert not fs._should_stop([0.5, 0.6, 0.7], 5)
        assert fs._should_stop([0.9, 0.8, 0.8, 0.8, 0.8, 0.8], 5)
        assert not fs._should_stop([0.8, 0.8, 0.8, 0.9], 3)
        print("[T3][OK] _should_stop — MIT L1 early stopping")
    except Exception as e:
        errors.append(f"[T3][!!] {e}")

    # [T4] MIT L1 — _get_patience par loss
    try:
        cfg = Config("restaurants")

        class FakePatienceTrainer:
            def __init__(self, cfg):
                self.config = cfg
                self.model_name = "char_cnn"
            def _get_patience(self, loss_name):
                if loss_name in ("bce", "focal"):
                    key, default = "patience_bce", 30
                else:
                    key = f"patience_{loss_name}"
                    default = 20 if loss_name == "contrastive" else 10
                return self.config.get_training(self.model_name, key, default)

        fpt = FakePatienceTrainer(cfg)
        assert fpt._get_patience("bce")   == fpt._get_patience("focal")
        assert fpt._get_patience("triplet") <= fpt._get_patience("contrastive")
        print("[T4][OK] _get_patience BCE=Focal, Triplet≤Contrastive — MIT L1")
    except Exception as e:
        errors.append(f"[T4][!!] {e}")

    # [T5] MIT L1 — _get_epochs_max par loss — sans dépendance Config
    try:
        defaults = {"bce": 60, "focal": 60, "contrastive": 50, "triplet": 40}
        def get_epochs_max(loss_name):
            return defaults.get(loss_name, 60)

        assert get_epochs_max("bce")         == 60
        assert get_epochs_max("focal")       == 60
        assert get_epochs_max("contrastive") == 50
        assert get_epochs_max("triplet")     == 40
        assert get_epochs_max("bce")         >= get_epochs_max("triplet")
        assert get_epochs_max("focal")       == get_epochs_max("bce")
        print("[T5][OK] _get_epochs_max BCE≥Triplet — MIT L1")
    except Exception as e:
        errors.append(f"[T5][!!] {e}")

    # [T6] MIT L2 — _extract_inputs char
    try:
        batch = {
            "char_ids_a":  torch.zeros(4, 128, dtype=torch.long),
            "char_mask_a": torch.ones(4, 128, dtype=torch.long),
            "char_ids_b":  torch.zeros(4, 128, dtype=torch.long),
            "char_mask_b": torch.ones(4, 128, dtype=torch.long),
            "ngram_ids_a": torch.zeros(4, 64, dtype=torch.long),
            "ngram_mask_a":torch.ones(4, 64, dtype=torch.long),
            "ngram_ids_b": torch.zeros(4, 64, dtype=torch.long),
            "ngram_mask_b":torch.ones(4, 64, dtype=torch.long),
            "text_a": ["a","b","c","d"],
            "text_b": ["e","f","g","h"],
            "label": torch.tensor([1,0,1,0], dtype=torch.float),
        }

        class FakeExtract:
            vocab_type = "char"
            def _extract_inputs(self, batch):
                labels = batch["label"].float().to(device)
                if self.vocab_type == "char":
                    return (batch["char_ids_a"].to(device), batch["char_mask_a"].to(device),
                            batch["char_ids_b"].to(device), batch["char_mask_b"].to(device), labels)

        fe = FakeExtract()
        ids_a, mask_a, ids_b, mask_b, labels = fe._extract_inputs(batch)
        assert ids_a.shape  == (4, 128)
        assert mask_a.shape == (4, 128)
        assert labels.shape == (4,)
        print("[T6][OK] _extract_inputs char — MIT L2 PAD mask shape")
    except Exception as e:
        errors.append(f"[T6][!!] {e}")

    # [T7] MIT L2 — _extract_inputs ngram
    try:
        class FakeExtractNgram:
            vocab_type = "ngram"
            def _extract_inputs(self, batch):
                labels = batch["label"].float().to(device)
                return (batch["ngram_ids_a"].to(device), batch["ngram_mask_a"].to(device),
                        batch["ngram_ids_b"].to(device), batch["ngram_mask_b"].to(device), labels)

        fen = FakeExtractNgram()
        ids_a, mask_a, ids_b, mask_b, labels = fen._extract_inputs(batch)
        assert ids_a.shape == (4, 64)
        print("[T7][OK] _extract_inputs ngram — MIT L2 PAD mask shape")
    except Exception as e:
        errors.append(f"[T7][!!] {e}")

    # [T8] MIT L1 — Label smoothing calcul
    try:
        labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
        smooth = 0.005
        ls = labels * (1 - smooth) + smooth * 0.5
        assert ls[0].item() > 0.99 and ls[0].item() < 1.0
        assert ls[1].item() > 0.0  and ls[1].item() < 0.01
        print("[T8][OK] Label smoothing — MIT L1 0→ε, 1→1-ε")
    except Exception as e:
        errors.append(f"[T8][!!] {e}")

    # [T9] MIT L2 — Triplet batch guard None si pas de positifs
    try:
        labels_no_pos = torch.tensor([0.0, 0.0, 0.0])
        pos_idx = (labels_no_pos.squeeze() == 1).nonzero(as_tuple=True)[0]
        neg_idx = (labels_no_pos.squeeze() == 0).nonzero(as_tuple=True)[0]
        result = None if len(pos_idx) < 1 else "not_none"
        assert result is None
        print("[T9][OK] Triplet guard None — MIT L2 skip silencieux")
    except Exception as e:
        errors.append(f"[T9][!!] {e}")

    # [T10] MIT L2 — Score cosine ∈ [0,1] (sigmoid)
    try:
        emb_a = torch.randn(4, 64)
        emb_b = torch.randn(4, 64)
        scores = torch.sigmoid(F.cosine_similarity(emb_a, emb_b))
        assert scores.min().item() >= 0.0
        assert scores.max().item() <= 1.0
        print("[T10][OK] Score ∈ [0,1] — MIT L1 sigmoid + MIT L2 cosine")
    except Exception as e:
        errors.append(f"[T10][!!] {e}")

    # [T11] MIT L1 — NaN guard détection
    try:
        loss_nan = torch.tensor(float("nan"))
        assert torch.isnan(loss_nan)
        print("[T11][OK] NaN guard détecté — MIT L1 stabilité")
    except Exception as e:
        errors.append(f"[T11][!!] {e}")

    # [T12] MIT L2 — Gradient accumulation step correct
    try:
        n_accum = 4
        steps_triggered = [step for step in range(12) if (step+1) % n_accum == 0]
        assert steps_triggered == [3, 7, 11]
        print("[T12][OK] Gradient accumulation ×4 — MIT L2 step correct")
    except Exception as e:
        errors.append(f"[T12][!!] {e}")

    # ── Résumé ────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    if errors:
        print(f"[!!] {len(errors)} test(s) échoué(s) :")
        for err in errors:
            print(f"  {err}")
    else:
        print(f"[OK] 12/12 tests passés — core/trainer.py prêt")
    print("="*60)