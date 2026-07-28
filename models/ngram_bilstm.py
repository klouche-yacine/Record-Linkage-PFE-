# ==============================================================================
#  Fichier    : models/ngram_bilstm.py
#  Rôle       : Encodeur NgramBiLSTM — Siamese Network [22/27]
#               BiLSTM bidirectionnel sur embeddings de n-grammes (trigrammes char).
#               Clone de char_bilstm avec vocab ngram (emb_dim=128).
#  Dépend de  : models/base.py     — SiameseBase, ModelError
#               core/config.py     — Config (lecture YAML)
#               core/trainer.py    — Trainer (boucle epoch + tracker)
#               core/dataset.py    — DatasetLoader
#               core/tracker.py    — MLflow + logs
#               core/evaluator.py  — métriques 30 clés
#  Utilisé par: core/trainer.py, models/__init__.py, main.py
#  MIT L1     : BiLSTM bidirectionnel, Gates (forget/input/output/cell)
#               Embedding nn.Embedding(ngram_vocab_size, emb_dim=128, padding_idx=0)
#               N-grammes (trigrammes char) — représentation sous-lexicale riche
#               Dropout, Xavier/Orthogonal init, Early Stopping, seed=42
#  MIT L2     : BPTT bidirectionnel — contexte gauche+droite simultanément
#               R-Drop α=0.1 — KL symétrique entre 2 passes dropout (régularisation)
#               Gradient Accumulation ×4 — simule batch_size×4 sur CPU limité
#               PAD mask dans _concat_mean_max (div0 guard [R06])
#               F.normalize(p=2, dim=1) — metric learning hypersphère [R01]
#               Siamese poids partagés — forward() SiameseBase (cosine+1)/2 [R02]
#               Cross-domain holdout dblp_acm, delta généralisation
#  STATUT     : ✅ Phase B — FINAL v1.0
# ==============================================================================

import os
import sys
import logging
import time

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

from models.base import SiameseBase, ModelError

logger = logging.getLogger(__name__)

# MIT L1 — Device : CPU direct, M1 Mac
device = torch.device("cpu")


# ==============================================================================
#  HELPERS CONFIG — compatibles Config object ET dict brut (tests)
# ==============================================================================

def _cfg_prep(config, key: str, default):
    """Lit une clé preprocessor — compatible Config object et dict brut."""
    try:
        return config.get("preprocessor", key, default)
    except TypeError:
        return config.get("preprocessor", {}).get(key, default)


def _cfg_train(config, model_name: str, key: str, default):
    """Lit un hyperparamètre training modèle — compatible Config object et dict brut."""
    try:
        return config.get_training(model_name, key, default=default)
    except (AttributeError, TypeError):
        return (config.get("models", {})
                      .get(model_name, {})
                      .get("training", {})
                      .get(key, default))


# ==============================================================================
#  CLASSE PRINCIPALE — NgramBiLSTMEncoder
# ==============================================================================

class NgramBiLSTMEncoder(SiameseBase):
    """
    Encodeur BiLSTM bidirectionnel sur embeddings de n-grammes (trigrammes char).

    MIT L1 — N-grammes + BiLSTM :
      Les trigrammes de caractères (ngrams) enrichissent la représentation par rapport
      aux caractères seuls : ils encodent les morphèmes, préfixes et suffixes.
      emb_dim=128 : espace sémantique plus riche que char (64).
      BiLSTM : lit la séquence dans les deux sens → contexte complet.

    MIT L2 — BiLSTM bidirectionnel :
      Forward LSTM  : lit gauche → droite  (contexte passé)
      Backward LSTM : lit droite → gauche  (contexte futur)
      Output : [batch, seq_len, hidden×2] (forward || backward concaténés)

    MIT L2 — R-Drop (α=0.1) :
      Deux passes encode() avec dropout actif → KL symétrique → régularisation.
      r_loss = α × (KL(p||q) + KL(q||p)) / 2

    MIT L2 — Gradient Accumulation ×4 :
      Accumule sur 4 micro-batches → batch effectif 4× plus grand sur CPU.

    Pipeline encode() :
      ids   [batch, max_len_ngram=64]  LongTensor (ngram_ids depuis preprocessor)
        → Embedding(ngram_vocab_size, emb_dim=128, padding_idx=0)
                                        [batch, seq_len, 128]
        → nn.LSTM(128, hidden=128, layers=2, bidirectional=True)
                                        out [batch, seq_len, 256=128×2]
        → _concat_mean_max(out, mask)   dim=1
            max pool                    [batch, 256]
            mean pool                   [batch, 256]
            concat                      [batch, 512=128×4]
        → Linear(512 → 128) + ReLU + Dropout
                                        [batch, 128]
        → F.normalize(p=2, dim=1)       [batch, 128]             [R01]

    forward() NON overridé — SiameseBase.forward() [R02] :
        MIT L2 — score = (cosine + 1) / 2 ∈ [0, 1]

    DIFFÉRENCES vs char_bilstm :
        vocab_type = "ngram"            (vs "char")
        emb_dim    = 128                (vs 64)
        vocab_size = ngram_vocab_size   (vs char_vocab_size)
        get_max_len() → max_len_ngram   (vs max_len_char)
    """

    def __init__(self, config, model_name: str = "ngram_bilstm"):
        # nn.Module.__init__() direct — permet raw dict en config pour les tests
        nn.Module.__init__(self)

        # ── Attributs SiameseBase standard ───────────────────────────────────
        self.model_name   = model_name
        self._config      = config

        self.hidden_dim   = int(_cfg_train(config, model_name, "hidden_dim",   128))
        self.emb_dim      = int(_cfg_train(config, model_name, "emb_dim",      128))
        self.dropout_rate = float(_cfg_train(config, model_name, "dropout",    0.3))
        self.vocab_type   = str(_cfg_train(config, model_name, "vocab_type", "ngram"))

        self._is_fitted = False
        self.needs_fit  = False

        # ── Attributs spécifiques NgramBiLSTM ────────────────────────────────
        self.num_layers  = int(_cfg_train(config, model_name, "num_layers", 2))
        self.pool_type   = str(_cfg_train(config, model_name, "pool_type", "concat_mean_max"))

        # MIT L2 — R-Drop : α=0.1 régularisation KL entre deux passes dropout
        self.rdrop_alpha = float(_cfg_train(config, model_name, "rdrop_alpha", 0.1))

        # ── Embedding ngram — R04 : padding_idx=0 ────────────────────────────
        # MIT L1 — N-grammes : emb_dim=128, vocab plus large que char
        # MIT L2 — PAD=0 → gradient nul sur tokens PAD (padding_idx)
        vocab_size = int(_cfg_prep(config, "ngram_vocab_size", 5000))
        self.embedding = nn.Embedding(vocab_size, self.emb_dim, padding_idx=0)

        # ── BiLSTM bidirectionnel ─────────────────────────────────────────────
        # MIT L2 — bidirectional=True : contexte gauche+droite simultanément
        # Output : [batch, seq_len, hidden_dim*2] (forward+backward concaténés)
        lstm_dropout = self.dropout_rate if self.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size    = self.emb_dim,
            hidden_size   = self.hidden_dim,
            num_layers    = self.num_layers,
            batch_first   = True,
            bidirectional = True,
            dropout       = lstm_dropout,
        )

        # ── Projection concat_mean_max → hidden_dim ──────────────────────────
        # BiLSTM output [batch, seq_len, hidden×2]
        # _concat_mean_max → [batch, hidden×4]
        # proj : hidden×4 → hidden
        self.proj = nn.Linear(self.hidden_dim * 4, self.hidden_dim)

        # ── Dropout final ─────────────────────────────────────────────────────
        self.dropout = nn.Dropout(self.dropout_rate)

        # ── Init weights ─────────────────────────────────────────────────────
        self._init_weights()
        self.to(device)

    # ==========================================================================
    #  CONCAT MEAN MAX POOLING — dim=1 (seq_len, format BiLSTM)
    # ==========================================================================

    def _concat_mean_max(self, out: torch.Tensor,
                          mask: torch.Tensor = None) -> torch.Tensor:
        """
        Concat mean+max pooling sur dim=1 (seq_len) — format BiLSTM ngram.

        MIT L2 — PAD mask [R06] :
          pool sur tokens réels uniquement (guard div0 : lengths.clamp(min=1e-9))

        Pour NgramBiLSTM : out [batch, seq_len, hidden×2] car bidirectionnel.
          → mean_pool [batch, hidden×2]
          → max_pool  [batch, hidden×2]
          → concat    [batch, hidden×4]

        Args:
            out  : [batch, seq_len, hidden_dim*2] — output BiLSTM
            mask : [batch, seq_len] LongTensor (1=token réel, 0=PAD) ou None
        Returns:
            [batch, hidden_dim * 4]  (max concat mean, bidirectionnel)
        """
        if mask is not None:
            mask_f = mask.float().unsqueeze(2)               # [batch, seq_len, 1]
            lengths = mask_f.sum(dim=1).clamp(min=1e-9)      # [batch, 1]  [R06]
            mean_pool = (out * mask_f).sum(dim=1) / lengths   # [batch, hidden×2]
            out_masked = out.masked_fill(mask_f == 0, float('-inf'))
            max_pool   = out_masked.max(dim=1).values          # [batch, hidden×2]
            max_pool   = torch.where(
                torch.isinf(max_pool),
                torch.zeros_like(max_pool),
                max_pool
            )
        else:
            mean_pool = out.mean(dim=1)
            max_pool  = out.max(dim=1).values

        return torch.cat([mean_pool, max_pool], dim=1)        # [batch, hidden×4]

    # ==========================================================================
    #  R-DROP — KL symétrique entre 2 passes dropout [MIT L2]
    # ==========================================================================

    def rdrop_loss(self, ids: torch.Tensor,
                   mask: torch.Tensor = None) -> torch.Tensor:
        """
        R-Drop : régularisation KL symétrique entre deux passes encode() avec dropout.

        MIT L2 — R-Drop (Liang et al., 2021) :
          Encoder la même séquence deux fois (dropout stochastique actif).
          p, q → KL(p||q) + KL(q||p) → cohérence sous dropout.
          r_loss = α × (KL(p||q) + KL(q||p)) / 2

          Améliore la généralisation cross-domain (DBLP holdout MIT L2).
          Doit être appelé en mode train() — dropout actif.

        Args:
            ids  : [batch, seq_len] LongTensor — ngram_ids
            mask : [batch, seq_len] LongTensor — 1=token, 0=PAD (optionnel)
        Returns:
            scalar Tensor — α × KL_symétrique (≥ 0)
        """
        emb_p = self.encode(ids, mask)
        emb_q = self.encode(ids, mask)

        log_p = F.log_softmax(emb_p, dim=1)
        log_q = F.log_softmax(emb_q, dim=1)
        p     = log_p.exp()
        q     = log_q.exp()

        kl_pq = F.kl_div(log_q, p, reduction="batchmean")
        kl_qp = F.kl_div(log_p, q, reduction="batchmean")
        sym_kl = (kl_pq + kl_qp) / 2.0

        return self.rdrop_alpha * sym_kl

    # ==========================================================================
    #  INIT WEIGHTS — Xavier/Orthogonal pour BiLSTM
    # ==========================================================================

    def _init_weights(self) -> None:
        """
        Initialisation spécialisée BiLSTM (Glorot 2010 + Henaff 2016).

        MIT L1 — Init :
          weight_ih : Xavier Uniform
          weight_hh : Orthogonal (stable dans les 2 directions)
          bias      : zéros, forget gate = 1.0 (forward + backward)
          Linear    : Xavier Normal
        """
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)
                hidden = param.data.shape[0] // 4
                param.data[hidden:2 * hidden].fill_(1.0)

        nn.init.xavier_normal_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    # ==========================================================================
    #  encode() — [R01] OBLIGATOIRE
    # ==========================================================================

    def encode(self, ids: torch.Tensor,
               mask: torch.Tensor = None) -> torch.Tensor:
        """
        Encode un batch de séquences ngram → embedding L2-normalisé.

        MIT L1 — N-grammes + BiLSTM :
          emb_dim=128 : espace ngram riche.
          BiLSTM : contexte gauche+droite → représentation plus complète.

        MIT L2 — BPTT bidirectionnel :
          Gradient remonte dans les DEUX directions.
          R-Drop : appelé séparément en train pour KL symétrique.

        MIT L2 — PAD mask :
          padding_idx=0 → embed(PAD)=0 (grad nul).
          _concat_mean_max(out, mask) → pool sur tokens réels seulement.

        Args:
            ids  : [batch, seq_len] LongTensor — ngram_ids (0=PAD, 1=UNK, ...)
            mask : [batch, seq_len] LongTensor — 1=token, 0=PAD (optionnel)
        Returns:
            [batch, hidden_dim] FloatTensor L2-normalisé [R01]
        """
        x = self.embedding(ids)                    # [batch, seq_len, emb_dim=128]
        out, _ = self.lstm(x)                      # [batch, seq_len, hidden×2]
        pooled = self._concat_mean_max(out, mask)  # [batch, hidden×4]
        proj   = self.proj(pooled)                 # [batch, hidden]
        proj   = F.relu(proj)
        proj   = self.dropout(proj)

        if torch.isnan(proj).any() or torch.isinf(proj).any():
            n_bad = (torch.isnan(proj) | torch.isinf(proj)).sum().item()
            logger.warning(
                f"[{self.model_name}] NaN/Inf dans encode() "
                f"({n_bad}/{proj.numel()}) — remplacement par 0."
            )
            proj = torch.nan_to_num(proj, nan=0.0, posinf=1.0, neginf=-1.0)

        return F.normalize(proj, p=2, dim=1)       # [batch, hidden]  [R01]

    # NOTE : forward() NON overridé — SiameseBase.forward() [R02]
    # score = (cosine + 1) / 2 ∈ [0, 1]

    # ==========================================================================
    #  reset_parameters() — [R03]
    # ==========================================================================

    def reset_parameters(self, seed: int = 42) -> None:
        """Reset TOUS les paramètres — seed=42 [R03]."""
        torch.manual_seed(seed)
        self.embedding.reset_parameters()

        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)
                hidden = param.data.shape[0] // 4
                param.data[hidden:2 * hidden].fill_(1.0)

        nn.init.xavier_normal_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

        self._is_fitted = False
        logger.debug(
            f"[{self.model_name}] reset_parameters(seed={seed}) — "
            f"{self.count_parameters():,} params réinitialisés"
        )

    # ==========================================================================
    #  get_model_info()
    # ==========================================================================

    def get_model_info(self) -> dict:
        return {
            "model_name":    self.model_name,
            "hidden_dim":    self.hidden_dim,
            "emb_dim":       self.emb_dim,
            "dropout":       self.dropout_rate,
            "vocab_type":    self.vocab_type,
            "n_params":      self.count_parameters(),
            "needs_fit":     self.needs_fit,
            "is_fitted":     self._is_fitted,
            "num_layers":    self.num_layers,
            "pool_type":     self.pool_type,
            "bidirectional": True,
            "rdrop_alpha":   self.rdrop_alpha,
            "vocab_size":    self.embedding.num_embeddings,
            "mit_l1": (
                "BiLSTM bidirectionnel, N-grammes emb_dim=128, "
                "Dropout, Xavier+Orthogonal init, forget_bias=1.0"
            ),
            "mit_l2": (
                "BPTT bidirectionnel, R-Drop α=0.1 (KL symétrique), "
                "Gradient Accumulation ×4, PAD mask [R06], "
                "L2-normalize [R01], score=(cosine+1)/2 [R02]"
            ),
        }

    # ==========================================================================
    #  Helpers SiameseBase
    # ==========================================================================

    def get_vocab_size(self) -> int:
        return self.embedding.num_embeddings

    def get_embedding_dim(self) -> int:
        return self.hidden_dim

    def get_emb_dim(self) -> int:
        return self.emb_dim

    def get_max_len(self) -> int:
        return int(_cfg_prep(self._config, "max_len_ngram", 64))

    def get_pad_idx(self) -> int:
        return 0

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_config(cls, config, model_name: str = "ngram_bilstm") -> "NgramBiLSTMEncoder":
        return cls(config, model_name)


# ==============================================================================
#  MODULE-LEVEL FUNCTIONS
# ==============================================================================

def build_model(config) -> NgramBiLSTMEncoder:
    return NgramBiLSTMEncoder.from_config(config, "ngram_bilstm")


def run_ngram_bilstm(config, yaml_path: str, mode: str = "normal") -> dict:
    """
    Lance l'entraînement complet via core/trainer.py.

    MIT L1 — N-grammes emb_dim=128, BiLSTM bidirectionnel.
    MIT L2 — BPTT×2, R-Drop α=0.1, Grad Accum ×4, L2-norm, Siamese.
    """
    from core.trainer import Trainer
    trainer = Trainer(config, build_model, "ngram_bilstm", yaml_path, mode=mode)
    return trainer.run()


# ==============================================================================
#  CLI — UTILITAIRES D'AFFICHAGE
# ==============================================================================

_W = 64

def _sep(char: str = "═") -> str:
    return char * _W


def _print_header() -> None:
    print()
    print(_sep())
    print("  models/ngram_bilstm.py [22/27] — NgramBiLSTM Siamese")
    print("  Record Linkage — Yacine Nobicho — Université d'Oran 1")
    print(f"  {'─' * (_W - 2)}")
    print("  MIT L1 : BiLSTM bidirectionnel, N-grammes emb_dim=128, Xavier+Orthogonal")
    print("  MIT L2 : BPTT×2, R-Drop α=0.1, GradAccum×4, L2-norm, Siamese")
    print(_sep())


def _print_results_table(results: dict, dataset_name: str,
                          targets: dict = None) -> None:
    print()
    print(_sep())
    print(f"  RÉSULTATS ngram_bilstm — {dataset_name.upper()}")
    print(_sep())

    col = (f"  {'Loss':<15} │ {'Composite':>9} │ {'AUC':>6} │ "
           f"{'F1':>6} │ {'Recall':>7} │ {'Precision':>9} │ Status")
    div = (f"  {'─'*15}─┼─{'─'*9}─┼─{'─'*6}─┼─"
           f"{'─'*6}─┼─{'─'*7}─┼─{'─'*9}─┼─{'─'*9}")
    print(col)
    print(div)

    best_loss = None
    best_comp = -1.0

    for loss_name, metrics in results.items():
        if not isinstance(metrics, dict):
            continue
        comp   = metrics.get("composite", 0.0)
        auc    = metrics.get("auc",       0.0)
        f1     = metrics.get("f1",        0.0)
        recall = metrics.get("recall",    0.0)
        prec   = metrics.get("precision", 0.0)
        status = metrics.get("status",    "—")
        flag   = "✅" if status == "GOOD" else ("❌" if status == "COLLAPSE" else "⚠️ ")
        print(f"  {loss_name:<15} │ {comp:>9.4f} │ {auc:>6.4f} │ "
              f"{f1:>6.4f} │ {recall:>7.4f} │ {prec:>9.4f} │ {flag} {status}")
        if comp > best_comp:
            best_comp = comp
            best_loss = loss_name

    if targets:
        print(div)
        t_c = targets.get("composite", "—")
        t_a = targets.get("auc", "—")
        t_f = targets.get("f1", "—")
        t_r = targets.get("recall", "—")
        print(f"  {'Seuil cible':<15} │ {f'≥{t_c}':>9} │ {f'≥{t_a}':>6} │ "
              f"{f'≥{t_f}':>6} │ {f'≥{t_r}':>7} │ {'—':>9} │")

    print(_sep())
    if best_loss:
        print(f"  → Meilleure loss : {best_loss}  (composite = {best_comp:.4f})")
    print(_sep())


def _delta_verdict(delta: float) -> str:
    if delta > -0.05:
        return "EXCELLENT    — généralise très bien cross-domain"
    elif delta >= -0.15:
        return "ACCEPTABLE   — légère perte cross-domain"
    else:
        return "SURAPPRENTISSAGE — perte trop forte"


def _print_delta(composite_amazon: float, composite_dblp: float,
                 composite_restaurants: float = None) -> None:
    delta = composite_dblp - composite_amazon
    print()
    print(_sep())
    print("  DELTA GÉNÉRALISATION — MIT L2 Cross-Domain")
    print(_sep())
    print(f"  composite dblp_acm   : {composite_dblp:.4f}")
    print(f"  vs amazon_google     : {composite_amazon:.4f}  →  delta {delta:+.4f}")
    print(f"  verdict              : {_delta_verdict(delta)}")
    if composite_restaurants is not None:
        dr = composite_dblp - composite_restaurants
        print(f"  vs restaurants       : {composite_restaurants:.4f}  →  delta {dr:+.4f}")
        print(f"  verdict              : {_delta_verdict(dr)}")
    print(_sep())


def _print_logs_info(dataset_name: str) -> None:
    base = f"results/{dataset_name}/normal/ngram_bilstm"
    print()
    print(_sep('─'))
    print("  FICHIERS SAUVEGARDÉS :")
    print(f"  logs      → results/{dataset_name}/normal/logs/run_bce.log")
    print(f"  métriques → {base}/{{loss}}/metrics.json")
    print(f"  run report→ results/{dataset_name}/normal/run_report.json")
    print(f"  best model→ {base}/{{loss}}/model.pt")
    print(f"  MLflow    → http://localhost:5000")
    print(_sep('─'))


def _has_mode(dataset: str, mode: str) -> bool:
    return any(
        Path(f"results/{dataset}/ngram_bilstm/{mode}/{loss}/model.pt").exists()
        for loss in ["bce", "focal", "contrastive", "triplet"]
    )


def _best_composite_for_mode(dataset: str, mode: str) -> float:
    import json as _json
    best = 0.0
    for loss in ["bce", "focal", "contrastive", "triplet"]:
        mp = Path(f"results/{dataset}/ngram_bilstm/{mode}/{loss}/metrics.json")
        if mp.exists():
            try:
                with open(mp) as f:
                    best = max(best, _json.load(f).get("composite", 0.0))
            except Exception:
                pass
    return best


# ==============================================================================
#  CLI — 15 TESTS MIT (T01→T15)
# ==============================================================================

def _run_tests() -> bool:
    """15 tests MIT L1+L2 — Phase B validation."""
    print()
    print(_sep('─'))
    print("  TESTS T01→T15 — MIT L1 + L2  (ngram_bilstm)")
    print(_sep('─'))

    passed = 0
    failed = 0

    # Config minimale — ngram vocab, dropout=0 pour tests déterministes
    cfg = {
        "preprocessor": {
            "ngram_vocab_size": 200,
            "max_len_ngram":    16,
        },
        "models": {
            "ngram_bilstm": {
                "training": {
                    "hidden_dim":  32,
                    "emb_dim":     32,
                    "dropout":     0.0,
                    "num_layers":  2,
                    "pool_type":   "concat_mean_max",
                    "vocab_type":  "ngram",
                    "rdrop_alpha": 0.1,
                }
            }
        },
    }

    ids_a = torch.randint(1, 200, (2, 16))
    ids_b = torch.randint(1, 200, (2, 16))
    mask  = torch.ones(2, 16, dtype=torch.long)

    def ok(n: int, msg: str) -> None:
        nonlocal passed; passed += 1
        print(f"  [T{n:02d}][OK] {msg}")

    def fail(n: int, msg: str, err: Exception) -> None:
        nonlocal failed; failed += 1
        print(f"  [T{n:02d}][!!] {msg}")
        print(f"         Erreur : {err}")

    # ── T01 — ModelError ────────────────────────────────────────────────────
    try:
        err = ModelError("message test ngram_bilstm", hint="conseil test")
        assert "message test ngram_bilstm" in str(err)
        ok(1, "ModelError héritée — message + hint correct")
    except Exception as e:
        fail(1, "ModelError héritée", e)

    # ── T02 — __init__ : vocab_type=ngram + BiLSTM bidirectionnel ────────────
    try:
        model = NgramBiLSTMEncoder.from_config(cfg)
        assert model.needs_fit is False,           "needs_fit devrait être False"
        assert model._is_fitted is False,          "_is_fitted devrait être False"
        assert model.get_vocab_size() == 200,      f"vocab_size={model.get_vocab_size()} ≠ 200"
        assert model.emb_dim == 32,                f"emb_dim={model.emb_dim} ≠ 32"
        assert model.hidden_dim == 32,             f"hidden_dim={model.hidden_dim} ≠ 32"
        assert model.vocab_type == "ngram",        f"vocab_type='{model.vocab_type}' ≠ 'ngram'"
        assert model.num_layers == 2,              f"num_layers={model.num_layers} ≠ 2"
        assert model.lstm.bidirectional,           "lstm.bidirectional devrait être True"
        assert isinstance(model.lstm, nn.LSTM),    "lstm n'est pas nn.LSTM"
        ok(2, "__init__ : BiLSTM bidirectionnel=True + vocab_type='ngram' + N-grammes — MIT L1")
    except Exception as e:
        fail(2, "__init__ attributs NgramBiLSTM", e)

    # ── T03 — encode() → shape [batch, hidden_dim] ──────────────────────────
    try:
        model = NgramBiLSTMEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a, mask)
        assert out.shape == (2, 32), f"Shape {tuple(out.shape)} ≠ (2, 32)"
        ok(3, f"encode() → Tensor{list(out.shape)} [batch, hidden_dim] — BiLSTM BPTT ngram")
    except Exception as e:
        fail(3, "encode() shape", e)

    # ── T04 — encode() L2-normalisé [R01] ───────────────────────────────────
    try:
        model = NgramBiLSTMEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a, mask)
        norms = out.norm(p=2, dim=1)
        assert torch.allclose(norms, torch.ones(2), atol=1e-5), \
            f"Normes ≠ 1.0 : {norms.tolist()}"
        ok(4, "encode() L2-normalisé — norms≈1.0 — [R01] metric learning")
    except Exception as e:
        fail(4, "encode() L2-normalisé [R01]", e)

    # ── T05 — forward() → score ∈ [0,1] ────────────────────────────────────
    try:
        model = NgramBiLSTMEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score = model(ids_a, mask, ids_b, mask)
        assert score.shape == (2,),               f"Shape score {score.shape} ≠ (2,)"
        assert score.min().item() >= 0.0 - 1e-6, "score < 0"
        assert score.max().item() <= 1.0 + 1e-6, "score > 1"
        ok(5, f"forward() → score ∈ [0,1] : {[f'{s:.4f}' for s in score.tolist()]} — MIT L2")
    except Exception as e:
        fail(5, "forward() score [0,1]", e)

    # ── T06 — forward() identiques → score ≈ 1.0 ((cosine+1)/2) ────────────
    try:
        model = NgramBiLSTMEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score = model(ids_a, mask, ids_a, mask)
        assert score.min().item() >= 0.99, \
            f"Score identique < 0.99 : {score.min().item():.6f}"
        ok(6, f"forward() identiques → score≈1.0 — (cosine+1)/2 [R02] sans temperature")
    except Exception as e:
        fail(6, "forward() identiques → 1.0 [R02]", e)

    # ── T07 — forward() same > diff ─────────────────────────────────────────
    try:
        model = NgramBiLSTMEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            s_same = model(ids_a, mask, ids_a, mask)
            s_diff = model(ids_a, mask, ids_b, mask)
        assert s_same.mean().item() > s_diff.mean().item(), \
            f"same={s_same.mean():.4f} ≤ diff={s_diff.mean():.4f}"
        ok(7, f"same={s_same.mean():.4f} > diff={s_diff.mean():.4f} — MIT L1 discriminant")
    except Exception as e:
        fail(7, "forward() discriminant same > diff", e)

    # ── T08 — encode() mask=None → pas de crash [R06] ───────────────────────
    try:
        model = NgramBiLSTMEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a, mask=None)
        assert out.shape == (2, 32), f"Shape {tuple(out.shape)} ≠ (2, 32)"
        assert not torch.isnan(out).any(), "NaN avec mask=None"
        ok(8, f"encode(mask=None) → shape{list(out.shape)}, zéro NaN — [R06] guard")
    except Exception as e:
        fail(8, "encode() mask=None [R06]", e)

    # ── T09 — _concat_mean_max() BiLSTM → [batch, hidden×4] ─────────────────
    try:
        model = NgramBiLSTMEncoder.from_config(cfg)
        out_bilstm = torch.randn(2, 16, 64)   # BiLSTM: hidden×2=64
        mask_t     = torch.ones(2, 16, dtype=torch.long)
        with torch.no_grad():
            pooled = model._concat_mean_max(out_bilstm, mask_t)
        assert pooled.shape == (2, 128), \
            f"_concat_mean_max shape {tuple(pooled.shape)} ≠ (2, 128=32×4)"
        ok(9, f"_concat_mean_max() BiLSTM ngram → shape{list(pooled.shape)} [batch, hidden×4]")
    except Exception as e:
        fail(9, "_concat_mean_max() BiLSTM shape", e)

    # ── T10 — proj Linear(hidden×4, hidden) ─────────────────────────────────
    try:
        model = NgramBiLSTMEncoder.from_config(cfg)
        assert model.proj.in_features  == 128, \
            f"proj.in_features={model.proj.in_features} ≠ 128 (hidden×4)"
        assert model.proj.out_features == 32, \
            f"proj.out_features={model.proj.out_features} ≠ 32 (hidden)"
        # max_len_ngram
        assert model.get_max_len() == 16, \
            f"get_max_len()={model.get_max_len()} ≠ 16 (max_len_ngram)"
        ok(10, f"proj Linear({model.proj.in_features}→{model.proj.out_features}) + max_len_ngram=16 — MIT L1 ngram")
    except Exception as e:
        fail(10, "proj dimensions + max_len_ngram", e)

    # ── T11 — R-Drop : rdrop_loss() retourne scalar ≥ 0 ─────────────────────
    try:
        cfg_drop = {
            "preprocessor": {"ngram_vocab_size": 200, "max_len_ngram": 16},
            "models": {"ngram_bilstm": {"training": {
                "hidden_dim": 32, "emb_dim": 32,
                "dropout": 0.3,
                "num_layers": 1,
                "vocab_type": "ngram", "rdrop_alpha": 0.1,
            }}},
        }
        model_drop = NgramBiLSTMEncoder.from_config(cfg_drop)
        model_drop.train()
        rl = model_drop.rdrop_loss(ids_a, mask)
        assert rl.shape == torch.Size([]),  f"rdrop_loss shape {rl.shape} ≠ scalar"
        assert rl.item() >= 0.0,            f"rdrop_loss < 0 : {rl.item():.6f}"
        assert model_drop.rdrop_alpha == 0.1
        ok(11, f"R-Drop ngram : rdrop_loss()={rl.item():.6f} (scalar≥0, α=0.1) — MIT L2 KL sym")
    except Exception as e:
        fail(11, "R-Drop rdrop_loss() ngram", e)

    # ── T12 — reset_parameters(42) → _is_fitted=False [R03] ─────────────────
    try:
        model = NgramBiLSTMEncoder.from_config(cfg)
        model._is_fitted = True
        model.reset_parameters(42)
        assert model._is_fitted is False, "_is_fitted devrait être False après reset"
        ok(12, "reset_parameters(42) → _is_fitted=False — [R03] Optuna reproductibilité")
    except Exception as e:
        fail(12, "reset_parameters → _is_fitted=False", e)

    # ── T13 — reset_parameters(42) × 2 → poids identiques ──────────────────
    try:
        model = NgramBiLSTMEncoder.from_config(cfg)
        model.reset_parameters(42)
        w1 = model.lstm.weight_ih_l0.data.clone()
        model.reset_parameters(42)
        w2 = model.lstm.weight_ih_l0.data.clone()
        assert torch.allclose(w1, w2), "weight_ih_l0 différents — non reproductible"
        ok(13, "reset_parameters(42) × 2 → poids identiques — MIT L1 seed=42")
    except Exception as e:
        fail(13, "reproductibilité seed=42", e)

    # ── T14 — forget_gate bias = 1.0 (forward + backward) ───────────────────
    try:
        model = NgramBiLSTMEncoder.from_config(cfg)
        hidden = model.hidden_dim
        # Forward
        fwd = model.lstm.bias_ih_l0.data[hidden:2*hidden]
        assert (fwd == 1.0).all(), f"Forget gate (fwd) ≠ 1.0 : {fwd.mean():.4f}"
        # Backward
        bwd = model.lstm.bias_ih_l0_reverse.data[hidden:2*hidden]
        assert (bwd == 1.0).all(), f"Forget gate (bwd) ≠ 1.0 : {bwd.mean():.4f}"
        ok(14, "Forget gate bias=1.0 (forward+backward BiLSTM ngram) — MIT L1 LSTM init")
    except Exception as e:
        fail(14, "forget gate bias BiLSTM forward+backward", e)

    # ── T15 — get_model_info() + from_config() ───────────────────────────────
    try:
        model = NgramBiLSTMEncoder.from_config(cfg, "ngram_bilstm")
        assert isinstance(model, NgramBiLSTMEncoder)
        info  = model.get_model_info()
        required_keys = [
            "model_name", "hidden_dim", "emb_dim", "dropout",
            "vocab_type", "n_params", "needs_fit", "is_fitted",
            "num_layers", "pool_type", "bidirectional", "rdrop_alpha",
            "vocab_size", "mit_l1", "mit_l2",
        ]
        for key in required_keys:
            assert key in info, f"Clé '{key}' absente"
        assert info["model_name"]    == "ngram_bilstm"
        assert info["vocab_type"]    == "ngram"
        assert info["bidirectional"] is True
        assert info["rdrop_alpha"]   == 0.1
        n_p = info["n_params"]
        ok(15, f"get_model_info() {len(info)} clés — bidirectional=True, rdrop=0.1 — {n_p:,} params")
    except Exception as e:
        fail(15, "get_model_info() + from_config()", e)

    # ── Bilan ──────────────────────────────────────────────────────────────
    print(_sep('─'))
    total = passed + failed
    if failed == 0:
        print(f"  ✅  {passed}/{total} tests passés — ngram_bilstm.py validé Phase B")
        print(f"  → Tu peux lancer l'entraînement [2] restaurants")
    else:
        print(f"  ⚠️   {passed}/{total} passés — {failed} échec(s)")
        print(f"  → Corriger les [!!] avant d'entraîner")
    print(_sep('─'))
    return failed == 0


# ==============================================================================
#  CLI — ENTRAÎNEMENT
# ==============================================================================

def _run_training(dataset_name: str) -> dict:
    from core.config import Config

    yaml_map = {
        "restaurants":   "config/restaurants.yaml",
        "amazon_google": "config/amazon_google.yaml",
    }
    if dataset_name not in yaml_map:
        print(f"  [!!] Dataset inconnu : {dataset_name}")
        return {}

    yaml_path = yaml_map[dataset_name]
    print()
    print(_sep())
    print(f"  ENTRAÎNEMENT ngram_bilstm — {dataset_name.upper()}")
    print(f"  Config : {yaml_path}")
    print(f"  MIT L1 : N-grammes emb_dim=128 + BiLSTM bidirectionnel + Xavier/Orthogonal")
    print(f"  MIT L2 : BPTT×2 + R-Drop α=0.1 + GradAccum×4 + L2-norm + Siamese")
    print(_sep())

    t0 = time.time()
    try:
        cfg     = Config(dataset_name)
        results = run_ngram_bilstm(cfg, yaml_path)
        elapsed = time.time() - t0
        targets = {
            "composite": cfg.get("metric", "targets.composite"),
            "auc":       cfg.get("metric", "targets.auc"),
            "f1":        cfg.get("metric", "targets.f1"),
            "recall":    cfg.get("metric", "targets.recall"),
        }
        _print_results_table(results, dataset_name, targets)
        _print_logs_info(dataset_name)
        print(f"  Durée totale : {elapsed:.1f}s")
        if dataset_name == "amazon_google":
            print("  → Lance [4] holdout dblp_acm (delta MIT L2)")
        return results
    except FileNotFoundError as e:
        print(f"\n  [!!] Fichier YAML introuvable : {e}")
        return {}
    except Exception as e:
        print(f"\n  [!!] Erreur : {e}")
        import traceback; traceback.print_exc()
        return {}


# ==============================================================================
#  CLI — OPTUNA + TUNED
# ==============================================================================

def _run_optuna_and_tuned(dataset_name: str) -> None:
    from core.config  import Config
    from core.tracker import Tracker
    from core.tuner   import Tuner

    yaml_map = {
        "restaurants":   "config/restaurants.yaml",
        "amazon_google": "config/amazon_google.yaml",
    }
    if dataset_name not in yaml_map:
        print(f"  [!!] Dataset inconnu : {dataset_name}")
        return

    yaml_path = yaml_map[dataset_name]
    print()
    print(_sep())
    print(f"  OPTUNA HPO — ngram_bilstm — {dataset_name.upper()}")
    print(_sep())

    try:
        cfg     = Config(dataset_name)
        tracker = Tracker(cfg, "ngram_bilstm", mode="tuned")
        tuner   = Tuner(cfg, tracker, yaml_path, mode="tuned")
        best_params = tuner.run(build_model, "ngram_bilstm")

        if best_params:
            print("\n  Best params :")
            for strategy, params in best_params.items():
                print(f"    {strategy}: {params}")

        cfg_tuned = Config(dataset_name)
        if best_params:
            for _, params in best_params.items():
                if params:
                    tuner._apply_best_params(params, "ngram_bilstm", cfg_tuned)

        results = run_ngram_bilstm(cfg_tuned, yaml_path, mode="tuned")
        targets = {
            "composite": cfg_tuned.get("metric", "targets.composite"),
            "auc":       cfg_tuned.get("metric", "targets.auc"),
            "f1":        cfg_tuned.get("metric", "targets.f1"),
            "recall":    cfg_tuned.get("metric", "targets.recall"),
        }
        _print_results_table(results, dataset_name, targets)

    except Exception as e:
        print(f"\n  [!!] Erreur Optuna : {e}")
        import traceback; traceback.print_exc()


# ==============================================================================
#  CLI — HOLDOUT DBLP-ACM
# ==============================================================================

def _run_holdout() -> None:
    has_normal = _has_mode("amazon_google", "normal")
    has_tuned  = _has_mode("amazon_google", "tuned")

    print()
    print(_sep())
    print("  HOLDOUT dblp_acm — ngram_bilstm — MIT L2 Cross-Domain")
    print(_sep('─'))
    no_normal = "❌ lance [3] d'abord"
    no_tuned  = "❌ lance [6] d'abord"
    print(f"  amazon normal : {'✅' if has_normal else no_normal}")
    print(f"  amazon tuned  : {'✅' if has_tuned  else no_tuned}")
    print(_sep())

    if not has_normal and not has_tuned:
        return

    ref_normal = _best_composite_for_mode("amazon_google", "normal")
    ref_tuned  = _best_composite_for_mode("amazon_google", "tuned")
    targets    = {"composite": 0.70, "auc": 0.73, "f1": 0.68, "recall": 0.65}

    try:
        from core.config import Config

        if has_normal:
            cfg_n = Config("dblp_acm")
            res_n = run_ngram_bilstm(cfg_n, "config/dblp_acm.yaml", mode="normal")
            _print_results_table(res_n, "dblp_acm (normal)", targets)
            if ref_normal > 0:
                best_n = max(
                    (v.get("composite", 0.0) for v in res_n.values() if isinstance(v, dict)),
                    default=0.0)
                _print_delta(ref_normal, best_n)

        if has_tuned:
            cfg_t = Config("dblp_acm")
            res_t = run_ngram_bilstm(cfg_t, "config/dblp_acm.yaml", mode="tuned")
            _print_results_table(res_t, "dblp_acm (tuned)", targets)
            if ref_tuned > 0:
                best_t = max(
                    (v.get("composite", 0.0) for v in res_t.values() if isinstance(v, dict)),
                    default=0.0)
                _print_delta(ref_tuned, best_t)

    except Exception as e:
        print(f"\n  [!!] Erreur holdout : {e}")
        import traceback; traceback.print_exc()


# ==============================================================================
#  CLI — MENU PRINCIPAL
# ==============================================================================


def _device_label() -> str:
    """Label court du device courant pour l'affichage (cpu | mps | gpu)."""
    dev = os.environ.get("TORCH_DEVICE", "cpu").lower()
    if dev.startswith("cuda"):
        return "gpu"
    return "mps" if dev == "mps" else "cpu"


def _run_full_sequence() -> None:
    """
    [7] Séquence complète dans l'ordre canonique du projet :

        restaurants normal → restaurants tuned →
        amazon_google normal → amazon_google tuned →
        dblp_acm holdout (normal, vocab source)

    dblp_acm reste en NORMAL uniquement (P22).
    """
    print()
    print(_sep())
    print(f"  ▶  SÉQUENCE COMPLÈTE ngram_bilstm  ·  device={_device_label()}")
    print("  restaurants(normal→tuned) → amazon(normal→tuned) → dblp holdout")
    print(_sep())

    steps = [
        ("restaurants · normal",      lambda: _run_training("restaurants")),
        ("restaurants · tuned",       lambda: _run_optuna_and_tuned("restaurants")),
        ("amazon_google · normal",    lambda: _run_training("amazon_google")),
        ("amazon_google · tuned",     lambda: _run_optuna_and_tuned("amazon_google")),
        ("dblp_acm · holdout normal", lambda: _run_holdout()),
    ]
    for i, (label, fn) in enumerate(steps, 1):
        print()
        print(_sep('─'))
        print(f"  ÉTAPE {i}/{len(steps)} — {label}")
        print(_sep('─'))
        try:
            fn()
        except Exception as exc:
            print(f"  [!!] Étape '{label}' échouée : {exc}")
            import traceback; traceback.print_exc()

    print()
    print(_sep())
    print(f"  ✅  SÉQUENCE ngram_bilstm terminée  ·  MLflow → mlruns/{_device_label()}")
    print(_sep())


def main_menu() -> None:
    """Menu CLI — Cycle A→E (Methode_travail.md)."""
    _print_header()

    # Sélection device — injecte TORCH_DEVICE avant toute instanciation de Config
    from core.config import select_device_interactive
    select_device_interactive()

    while True:
        dev = _device_label()
        print()
        print(_sep('─'))
        print("  MENU — ngram_bilstm [22/27]")
        print(_sep('─'))
        print("  [1]  Tests MIT (T01→T15)                  ← commencer ici")
        print("  [2]  Entraîner restaurants                 (rapide)")
        print("  [3]  Entraîner amazon_google               (principal)")
        print("  [4]  Holdout dblp_acm — delta MIT L2       (prérequis: [3])")
        print("  [5]  Optuna + tuned restaurants")
        print("  [6]  Optuna + tuned amazon_google")
        print("  [7]  SÉQUENCE COMPLÈTE (rest n+t → amazon n+t → dblp holdout)")
        print(f"  [8]  Changer de device                      (actuel : {dev})")
        print("  [0]  Quitter → Phase D décision + git commit")
        print(_sep('─'))
        print(f"  MLflow : mlruns/{dev}   →   mlflow ui --backend-store-uri mlruns/{dev}")
        print(_sep('─'))

        choice = input("  Choix [0-8] : ").strip()

        if choice == "0":
            print()
            print(_sep())
            print("  Phase D — Décision :")
            print("  → Composite ≥ 0.82 (restaurants) / ≥ 0.75 (amazon) ?")
            print("  → NgramBiLSTM améliore vs char_bilstm ? N-grammes + BiLSTM ?")
            print("  → Status GOOD ? Delta > -0.05 ?")
            print()
            print("  Si OK → Phase E :")
            print("  git add models/ngram_bilstm.py")
            print('  git commit -m "feat models/ngram_bilstm.py [22/27] — NgramBiLSTM FINAL"')
            print("  → Prochain : models/ngram_rnn.py [23/27]")
            print(_sep())
            break
        elif choice == "1":
            ok = _run_tests()
            if ok:
                print("\n  → Phase B ✅ — lance [2] restaurants")
            else:
                print("\n  → Corriger [!!] avant d'entraîner")
        elif choice == "2":
            _run_training("restaurants")
        elif choice == "3":
            _run_training("amazon_google")
        elif choice == "4":
            _run_holdout()
        elif choice == "5":
            _run_optuna_and_tuned("restaurants")
        elif choice == "6":
            _run_optuna_and_tuned("amazon_google")
        elif choice == "7":
            _run_full_sequence()

        elif choice == "8":
            select_device_interactive(force=True)

        else:
            print("  [!!] Choix invalide — entrer 0 à 8")


# ==============================================================================
#  ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    main_menu()
