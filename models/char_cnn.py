# ==============================================================================
#  Fichier    : models/char_cnn.py
#  Rôle       : Encodeur CharCNN — Siamese Network [17/27]
#               Conv1D multi-kernel sur embeddings de caractères.
#               Premier encodeur neural discret après la baseline TF-IDF.
#  Dépend de  : models/base.py     — SiameseBase (forward hérité), ModelError
#               core/config.py     — Config (lecture YAML)
#               core/trainer.py    — Trainer (boucle epoch + tracker)
#               core/dataset.py    — DatasetLoader
#               core/tracker.py    — MLflow + logs + progress bars
#               core/evaluator.py  — métriques 30 clés
#  Utilisé par: core/trainer.py, models/__init__.py, main.py
#  MIT L1     : CNN (Conv1D multi-kernel [2,3,4,5,6,7] — N-gram features)
#               Embedding nn.Embedding(vocab_size, emb_dim, padding_idx=0)
#               BatchNorm1d (normalise activations concat_dim)
#               ReLU (non-linéarité après conv et projection)
#               Dropout (régularisation anti-overfit)
#               Skip Connection use_residual=True (gradient stable)
#               Kaiming Normal init (He 2015 — optimal pour ReLU)
#               Temperature Scaling sigmoid(t×cosine), t appris — calibration
#               Early Stopping (patience par loss via trainer)
#               Reproductibilité seed=42 (reset_parameters)
#  MIT L2     : Embedding padding_idx=0 (PAD=0 → zéro gradient PAD)
#               Mix Pooling (max+mean par kernel — riche représentation)
#               F.normalize(p=2, dim=1) — metric learning hypersphère
#               Siamese poids partagés (forward hérité SiameseBase)
#               Cross-domain : holdout dblp_acm, delta généralisation
#  STATUT     : ✅ Phase B — FINAL v1.0
#  Corrections: S9-F2 dim=1 cosine · S9-F3 temperature.data.clamp_ · S9-F4 NaN log · S9-F5 get_model_info temperature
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

# MIT L1 — Device : CPU direct, M1 Mac, jamais de branche conditionnelle
device = torch.device("cpu")


# ==============================================================================
#  HELPERS CONFIG — compatibles Config object ET dict brut (tests)
# ==============================================================================

def _cfg_prep(config, key: str, default):
    """Lit une clé preprocessor — compatible Config object et dict brut (tests)."""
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
#  CLASSE PRINCIPALE — CharCNNEncoder
# ==============================================================================

class CharCNNEncoder(SiameseBase):
    """
    Encodeur CNN multi-kernel sur embeddings de caractères.

    Pipeline encode() :
      ids   [batch, max_len=128]  LongTensor (char_ids depuis preprocessor)
        → Embedding(vocab_size, emb_dim=64, padding_idx=0)
                                  [batch, 128, 64]         MIT L2 PAD mask
        → permute(0,2,1)          [batch, 64, 128]         Conv1d format
        → Conv1d(64, 64, k) + ReLU  × 4 kernels [2,3,4,5]
                                  [batch, 64, 128-k+1]     MIT L1 CNN
        → _mix_pool_cnn() (max+mean dim=2)
                                  [batch, 128]  par kernel  MIT L2 MixPool
        → cat(4 kernels)          [batch, 512=64×2×4]      concat_dim
        → BatchNorm1d(512)                                  MIT L1 BN
        → Linear(512→128) + skip  [batch, 128]             MIT L1 Skip
        → ReLU + Dropout(0.3)
        → F.normalize(p=2, dim=1) [batch, 128]             MIT L2 metric

    Différences vs tfidf :
      - forward() OVERRIDÉ — Temperature Scaling : sigmoid(t×cosine)
        MIT L1 : calibre le score autour de threshold=0.8 (t appris par backprop)
        cosine_min = ln(4)/t → t=2.0 → cosine_min=0.693 (sélectif, robuste)
      - needs_fit = False — embedding direct, pas de TfidfVectorizer
    """

    def __init__(self, config, model_name: str = "char_cnn"):
        # nn.Module.__init__() et NON super(SiameseBase).__init__() :
        # → permet raw dict en config pour les tests
        # → on pose manuellement les mêmes attributs que SiameseBase.__init__
        nn.Module.__init__(self)

        # ── Attributs identiques à SiameseBase.__init__ ──────────────────────
        self.model_name   = model_name
        self._config      = config  # gardé pour get_max_len() etc.

        self.hidden_dim   = int(_cfg_train(config, model_name, "hidden_dim",  128))
        self.emb_dim      = int(_cfg_train(config, model_name, "emb_dim",      64))
        self.dropout_rate = float(_cfg_train(config, model_name, "dropout",    0.3))
        self.vocab_type   = str(_cfg_train(config, model_name, "vocab_type", "char"))

        # Flags fit — SiameseBase.forward() vérifie ces attributs
        self._is_fitted = False
        self.needs_fit  = False

        # ── Attributs spécifiques char_cnn ───────────────────────────────────
        self.num_kernels  = int(_cfg_train(config, model_name, "num_kernels",  64))
        self.kernel_sizes = list(_cfg_train(config, model_name, "kernel_sizes", [2, 3, 4, 5]))
        self.use_residual = bool(_cfg_train(config, model_name, "use_residual", True))

        # ── pool_type lu depuis YAML — MIT L1 R05 : zéro valeur en dur ──────
        # char_cnn supporte uniquement "mix_pool" (max+mean sur dim=2 Conv1d)
        # ngram_cnn hérite la même contrainte
        # Autres valeurs (concat_mean_max, attention, cls_token) → LSTM/Attention
        self.pool_type = str(_cfg_train(config, model_name, "pool_type", "mix_pool"))
        if self.pool_type != "mix_pool":
            logger.warning(
                f"[{model_name}] pool_type='{self.pool_type}' non supporté par CharCNN "
                "→ fallback 'mix_pool' (Conv1d dim=2)"
            )
            self.pool_type = "mix_pool"

        # ── Embedding discret — premier dans le projet après tfidf ───────────
        # MIT L2 — PAD=0 : padding_idx=0 → gradient nul sur tokens PAD
        # MIT L1 — Embedding appris par backprop (kaiming à l'init)
        vocab_size = int(_cfg_prep(config, "char_vocab_size", 100))
        self.embedding = nn.Embedding(vocab_size, self.emb_dim, padding_idx=0)

        # ── Conv1D multi-kernel — cœur du CharCNN ────────────────────────────
        # MIT L1 — CNN : chaque kernel k extrait des features de n-grammes de taille k
        # nn.ModuleList : premier usage dans le projet (tfidf utilisait Sequential)
        # in_channels  = emb_dim  (dimension embedding chars)
        # out_channels = num_kernels (maps de features)
        # kernel_size  = k ∈ {2,3,4,5} → bi/tri/tétra/penta-grammes
        self.convs = nn.ModuleList([
            nn.Conv1d(self.emb_dim, self.num_kernels, kernel_size=k)
            for k in self.kernel_sizes
        ])

        # MIT L1 — Per-Conv BatchNorm1d (S8) : un BN par kernel
        # Standard ResNet block : Conv → BN → ReLU (au lieu de Conv → ReLU)
        # Normalise les activations de CHAQUE kernel indépendamment avant pooling
        # Avantage : gradients plus stables par kernel, convergence plus rapide
        # kernel k → bn_k normalise [batch, num_kernels] après pooling
        self.conv_bns = nn.ModuleList([
            nn.BatchNorm1d(self.num_kernels * 2)   # *2 car mix_pool (max+mean)
            for _ in self.kernel_sizes
        ])

        # concat_dim = num_kernels × 2 (max+mean) × len(kernel_sizes)
        # = 64 × 2 × 4 = 512 pour la config YAML par défaut
        self._concat_dim = self.num_kernels * 2 * len(self.kernel_sizes)

        # MIT L1 — BatchNorm1d global : normalise les concat_dim features après concat
        # Complète les per-Conv BN : normalisation à 2 niveaux = convergence robuste
        self.bn = nn.BatchNorm1d(self._concat_dim)

        # Projection finale concat_dim → hidden_dim
        self.proj = nn.Linear(self._concat_dim, self.hidden_dim)

        # MIT L1 — Skip connection (use_residual=True)
        # Connexion directe concat_dim → hidden_dim sans biais
        # → gradient stable même avec ReLU (ResNet inspiration)
        if self.use_residual:
            self.skip = nn.Linear(self._concat_dim, self.hidden_dim, bias=False)
        else:
            self.skip = None

        # MIT L1 — Dropout partagé — appliqué manuellement dans encode()
        self.dropout = nn.Dropout(self.dropout_rate)

        # MIT L1 — Temperature Scaling : score = sigmoid(t × cosine)
        # t appris par backprop depuis temperature_init (YAML, défaut=2.0)
        # clamped [0.1, 5.0] — empêche saturation ou effondrement
        # cosine_min = ln(4)/t → t=2.0 → cosine_min=0.693 → seuil threshold=0.8 atteignable
        # Résout : val composite=0.40 (contrastive/triplet) malgré AUC=1.0
        temperature_init = float(_cfg_train(config, model_name, "temperature_init", 2.0))
        self.temperature = nn.Parameter(torch.tensor(temperature_init))
        self._temperature_init = temperature_init

        # MIT L1 — Kaiming Normal (He 2015) pour les Conv + Xavier pour Linear
        self._init_weights()

        self.to(device)

    # ==========================================================================
    #  MIX POOLING — dim=2 (spécifique Conv1d)
    # ==========================================================================

    def _mix_pool_cnn(self, x: torch.Tensor) -> torch.Tensor:
        """
        Mix pooling sur la dimension séquentielle de la sortie Conv1d.

        IMPORTANT : Conv1d produit [batch, out_channels, conv_len].
        → pooling sur dim=2 (conv_len), PAS dim=1.
        Les helpers _max_pool/_mean_pool de SiameseBase poolent sur dim=1
        (format LSTM [batch, seq_len, hidden]) → INCOMPATIBLES ici.

        MIT L1 — Mix Pool (max + mean) :
          max_pool  : capture le signal le plus fort (feature présence)
          mean_pool : capture la densité du signal (feature fréquence)
          concat    : représentation riche vs GlobalMaxPool seul

        Args:
            x : [batch, num_kernels, conv_len]

        Returns:
            [batch, num_kernels * 2]  (max concat mean)
        """
        max_pool  = x.max(dim=2).values    # [batch, num_kernels]
        mean_pool = x.mean(dim=2)          # [batch, num_kernels]
        return torch.cat([max_pool, mean_pool], dim=1)  # [batch, num_kernels*2]

    # ==========================================================================
    #  INIT WEIGHTS — Kaiming Normal pour Conv1d
    # ==========================================================================

    def _init_weights(self) -> None:
        """
        Initialisation Kaiming Normal pour Conv1d (He et al. 2015).

        MIT L1 — Kaiming init :
          mode='fan_out' : adapté pour couche suivie de ReLU
          nonlinearity='relu' : corrige le facteur √2
          Évite le vanishing gradient au départ vs init uniforme

        Linear layers : Xavier normal (Glorot 2010).
        Embedding : uniforme par défaut (nn.Embedding.reset_parameters).
        """
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

        # MIT L1 — Per-Conv BN init : weight=1, bias=0 (standard BN init) (S8)
        for bn_k in self.conv_bns:
            nn.init.ones_(bn_k.weight)
            nn.init.zeros_(bn_k.bias)

        nn.init.xavier_normal_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

        if self.skip is not None:
            nn.init.xavier_normal_(self.skip.weight)

    # ==========================================================================
    #  encode() — OBLIGATOIRE [R01]
    # ==========================================================================

    def encode(self, ids: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Encode un batch de séquences char → embedding L2-normalisé.

        MIT L1 — CNN forward :
          Embedding → permute → Conv1d×4 + ReLU → mix_pool → cat
          → BatchNorm1d → Linear + skip → ReLU → Dropout → F.normalize

        MIT L2 — PAD mask :
          padding_idx=0 → gradient nul sur tokens PAD dans Embedding
          (mask non utilisé explicitement ici — PAD embed = zéro vecteur)

        Args:
            ids  : [batch, seq_len] LongTensor — char_ids (0=PAD, 1=UNK, ...)
            mask : [batch, seq_len] LongTensor — 1=token, 0=PAD (optionnel)
                   Non utilisé directement : padding_idx=0 gère les PADs

        Returns:
            [batch, hidden_dim] FloatTensor L2-normalisé sur hypersphère unité
        """
        # ── Embedding ─────────────────────────────────────────────────────────
        # MIT L2 — PAD=0 → padding_idx=0 → embed(PAD) = zéro vecteur
        # ids : [batch, seq_len=128]
        x = self.embedding(ids)              # [batch, seq_len, emb_dim]

        # ── Permute pour Conv1d ───────────────────────────────────────────────
        # Conv1d attend [batch, in_channels, seq_len]
        x = x.permute(0, 2, 1)              # [batch, emb_dim, seq_len]

        # ── CNN multi-kernel + mix pooling ────────────────────────────────────
        # MIT L1 — Conv1d + ReLU + mix_pool pour chaque kernel k ∈ kernel_sizes
        # Pas de padding dans Conv1d : seq_len=128, k≤5 → conv_len ≥ 124 > 0
        pooled = []
        for conv, bn_k in zip(self.convs, self.conv_bns):
            # MIT L1 — Per-Conv block : Conv → mix_pool → BN → ReLU (S8)
            # Standard ResNet-style : normaliser APRÈS pooling pour stabiliser
            c = conv(x)                     # [batch, num_kernels, seq_len-k+1]
            p = self._mix_pool_cnn(c)       # [batch, num_kernels*2]
            p = bn_k(p)                     # MIT L1 — Per-Conv BN (S8)
            p = F.relu(p)                   # ReLU après BN (ordre optimal)
            pooled.append(p)

        # ── Concat toutes les features ────────────────────────────────────────
        out = torch.cat(pooled, dim=1)       # [batch, concat_dim=512]

        # ── BatchNorm1d ───────────────────────────────────────────────────────
        # MIT L1 — Normalise les 512 features avant projection
        # En eval() : utilise running_mean/var (initialement 0/1)
        out = self.bn(out)

        # ── Projection + Skip connection ──────────────────────────────────────
        # MIT L1 — Linear + ReLU (projection concat_dim → hidden_dim)
        proj = self.proj(out)               # [batch, hidden_dim]
        if self.skip is not None:
            proj = proj + self.skip(out)    # MIT L1 — Skip connection résiduelle
        proj = F.relu(proj)
        proj = self.dropout(proj)           # MIT L1 — Dropout régularisation

        # ── Guard NaN/Inf ─────────────────────────────────────────────────────
        if torch.isnan(proj).any() or torch.isinf(proj).any():
            n_bad = (torch.isnan(proj) | torch.isinf(proj)).sum().item()
            logger.warning(
                f"[{self.model_name}] NaN/Inf détectés dans encode() "
                f"({n_bad}/{proj.numel()} valeurs) — remplacement par 0."
            )
            proj = torch.nan_to_num(proj, nan=0.0, posinf=1.0, neginf=-1.0)

        # ── L2-normalize → hypersphère unité ─────────────────────────────────
        # MIT L2 — Metric Learning [R01] : OBLIGATOIRE
        return F.normalize(proj, p=2, dim=1)  # [batch, hidden_dim]

    # ==========================================================================
    #  forward() — OVERRIDE SiameseBase — Temperature Scaling
    # ==========================================================================

    def forward(self, ids_a: torch.Tensor, mask_a: torch.Tensor,
                ids_b: torch.Tensor, mask_b: torch.Tensor) -> torch.Tensor:
        """
        Override SiameseBase.forward() avec Temperature Scaling.

        MIT L1 — Temperature Scaling :
          score = sigmoid(t × cosine)   au lieu de (cosine+1)/2
          t = self.temperature.clamp(0.1, 5.0)  — appris par backprop
          Calibre le score autour du threshold=0.8 :
            score ≥ 0.8 ↔ cosine ≥ ln(4)/t = 1.3863/t
            t=2.0 → cosine_min=0.693 (sélectif)
            t=5.0 → cosine_min=0.277 (permissif)

        MIT L2 — emb_a et emb_b L2-normalisés par encode()
          cosine(emb_a, emb_b) = dot(emb_a, emb_b) ∈ [-1, 1]
          sigmoid(t × 1.0) → score identiques toujours > 0.85

        Returns:
            [batch] FloatTensor ∈ (0, 1)
        """
        if self.needs_fit and not self._is_fitted:
            raise ModelError(
                f"[{self.model_name}] forward() appelé sans fit()",
                hint="char_cnn.needs_fit=False — cette erreur ne devrait pas arriver"
            )
        emb_a = self.encode(ids_a, mask_a)
        emb_b = self.encode(ids_b, mask_b)
        cosine = F.cosine_similarity(emb_a, emb_b, dim=1)  # dim=1 explicite — robuste si batch=1
        t = self.temperature.clamp(0.1, 5.0)   # [S8] aligné sur tfidf.py
        self.temperature.data.clamp_(0.1, 5.0)  # persiste la borne dans .data (MLflow/save cohérents)
        return torch.sigmoid(t * cosine)

    # ==========================================================================
    #  reset_parameters() — reproductibilité Optuna
    # ==========================================================================

    def reset_parameters(self, seed: int = 42) -> None:
        """
        Reset TOUS les paramètres — même état initial pour chaque loss.

        MIT L1 — Reproductibilité seed=42 :
          torch.manual_seed(seed) avant tous les resets
          → chaque loss part exactement du même point

        Différence vs SiameseBase.reset_parameters() :
          Conv1d reset avec Kaiming Normal (pas le reset par défaut)
          → cohérent avec _init_weights() à l'init
        """
        torch.manual_seed(seed)

        # Embedding — reset_parameters() uniforme par défaut
        self.embedding.reset_parameters()

        # Conv1d — Kaiming Normal (cohérent avec _init_weights)
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

        # Per-Conv BN reset (S8)
        for bn_k in self.conv_bns:
            bn_k.reset_parameters()

        # BatchNorm1d global — running_mean=0, running_var=1, weight=1, bias=0
        self.bn.reset_parameters()

        # Linear proj + skip — Xavier Normal
        nn.init.xavier_normal_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

        if self.skip is not None:
            nn.init.xavier_normal_(self.skip.weight)

        # MIT L1 — Temperature reset à la valeur initiale YAML
        # Garantit reproductibilité entre les 4 losses (Optuna deepcopy)
        self.temperature.data.fill_(self._temperature_init)

        # Requis par SiameseBase.forward() guard et trainer re-fit
        self._is_fitted = False

        logger.debug(
            f"[{self.model_name}] reset_parameters(seed={seed}) — "
            f"{self.count_parameters():,} params réinitialisés"
        )

    # ==========================================================================
    #  get_model_info() — étendu avec infos CNN
    # ==========================================================================

    def get_model_info(self) -> dict:
        """
        Dict complet pour tracker.log_model_info().
        Étend le dict SiameseBase avec les clés CNN spécifiques.
        """
        return {
            # ── Clés SiameseBase standard ─────────────────────────────────────
            "model_name":     self.model_name,
            "hidden_dim":     self.hidden_dim,
            "emb_dim":        self.emb_dim,
            "dropout":        self.dropout_rate,
            "vocab_type":     self.vocab_type,
            "n_params":       self.count_parameters(),
            "needs_fit":      self.needs_fit,
            "is_fitted":      self._is_fitted,
            # ── Clés CNN spécifiques ──────────────────────────────────────────
            "num_kernels":    self.num_kernels,
            "kernel_sizes":   self.kernel_sizes,
            "use_residual":   self.use_residual,
            "pool_type":      self.pool_type,       # "mix_pool" — lu depuis YAML (R05)
            "concat_dim":     self._concat_dim,
            "vocab_size":         self.embedding.num_embeddings,
            # ── Temperature Scaling ───────────────────────────────────────────
            "temperature_init":   self._temperature_init,
            "temperature_current": float(self.temperature.data.clamp(0.1, 5.0).item()),  # valeur réelle utilisée
            # ── MIT mapping ───────────────────────────────────────────────────
            "mit_l1":         "Conv1d multi-kernel, BatchNorm1d, ReLU, Kaiming init, Skip, Temperature Scaling",
            "mit_l2":         "PAD mask (padding_idx=0), mix_pool, L2-normalize, Siamese poids partagés",
        }

    # ==========================================================================
    #  Helpers SiameseBase overridés pour compatibilité dict tests
    # ==========================================================================

    def get_vocab_size(self) -> int:
        """Retourne la taille réelle du vocab embedding."""
        return self.embedding.num_embeddings

    def get_embedding_dim(self) -> int:
        """hidden_dim = dimension sortie encode()."""
        return self.hidden_dim

    def get_emb_dim(self) -> int:
        """emb_dim = dimension embedding entrée."""
        return self.emb_dim

    def get_max_len(self) -> int:
        """max_len_char depuis preprocessor config."""
        return int(_cfg_prep(self._config, "max_len_char", 128))

    def get_pad_idx(self) -> int:
        """PAD=0 — immuable dans tout le projet."""
        return 0

    def count_parameters(self) -> int:
        """Nombre de paramètres entraînables."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ==========================================================================
    #  Factory
    # ==========================================================================

    @classmethod
    def from_config(cls, config, model_name: str = "char_cnn") -> "CharCNNEncoder":
        """Factory — crée un CharCNNEncoder depuis un Config ou dict brut."""
        return cls(config, model_name)


# ==============================================================================
#  MODULE-LEVEL FUNCTIONS — appelées par Trainer et main.py
# ==============================================================================

def build_model(config) -> CharCNNEncoder:
    """Factory function appelée par Trainer et MODEL_REGISTRY."""
    return CharCNNEncoder.from_config(config, "char_cnn")


def run_char_cnn(config, yaml_path: str, mode: str = "normal") -> dict:
    """
    Lance l'entraînement complet via core/trainer.py.

    Le Trainer gère TOUT :
      - Boucle epoch train/val                          (MIT L1 backprop)
      - tracker.start/end_parent_run()                  (MLflow Parent Run)
      - tracker.start/end_child_run()  par loss         (MLflow Child Run)
      - tracker.log_epoch_detail()     → logs/run_{loss}.log
      - tracker.log_epoch_progress()   → barre \\r console + ETA
      - tracker.log_batch_progress()   → barre batch \\r
      - tracker.save_run_report()      → run_report.json agrégé
      - tracker.print_loss_summary()   → tableau console fin loss
      - evaluator.evaluate()           → dict 30 clés après chaque epoch
      - torch.save(model.pt)           → meilleur modèle
      - viz/plots.py                   → G01-G15 graphiques

    Returns:
        dict { loss_name → dict métriques (30 clés evaluator) }
    """
    from core.trainer import Trainer
    trainer = Trainer(config, build_model, "char_cnn", yaml_path, mode=mode)
    return trainer.run()


# ==============================================================================
#  CLI — UTILITAIRES D'AFFICHAGE
# ==============================================================================

_W = 64  # largeur console

def _sep(char: str = "═") -> str:
    return char * _W


def _print_header() -> None:
    print()
    print(_sep())
    print("  models/char_cnn.py [17/27] — CharCNN Siamese")
    print("  Record Linkage — Yacine Nobicho — Université d'Oran 1")
    print(f"  {'─' * (_W - 2)}")
    print("  MIT L1 : Conv1d multi-kernel + BatchNorm + Kaiming init")
    print("  MIT L2 : PAD mask + Mix Pool + L2-normalize + Siamese")
    print(_sep())


def _print_results_table(results: dict, dataset_name: str,
                          targets: dict = None) -> None:
    """
    Tableau Composite/AUC/F1/Recall/Status par loss.
    Compatible avec le dict retourné par trainer.run().
    """
    print()
    print(_sep())
    print(f"  RÉSULTATS char_cnn — {dataset_name.upper()}")
    print(_sep())

    col = (f"  {'Loss':<15} │ {'Composite':>9} │ {'AUC':>6} │ "
           f"{'F1':>6} │ {'Recall':>7} │ {'Precision':>9} │ {'Accuracy':>8} │ Status")
    divider = (f"  {'─'*15}─┼─{'─'*9}─┼─{'─'*6}─┼─"
               f"{'─'*6}─┼─{'─'*7}─┼─{'─'*9}─┼─{'─'*8}─┼─{'─'*9}")
    print(col)
    print(divider)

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
        acc    = metrics.get("accuracy",  0.0)
        status = metrics.get("status",    "—")
        flag = "✅" if status == "GOOD" else ("❌" if status == "COLLAPSE" else "⚠️ ")
        print(
            f"  {loss_name:<15} │ {comp:>9.4f} │ {auc:>6.4f} │ "
            f"{f1:>6.4f} │ {recall:>7.4f} │ {prec:>9.4f} │ {acc:>8.4f} │ {flag} {status}"
        )
        if comp > best_comp:
            best_comp = comp
            best_loss = loss_name

    if targets:
        print(divider)
        t_c = targets.get("composite", "—")
        t_a = targets.get("auc",       "—")
        t_f = targets.get("f1",        "—")
        t_r = targets.get("recall",    "—")
        print(
            f"  {'Seuil cible':<15} │ {f'≥{t_c}':>9} │ {f'≥{t_a}':>6} │ "
            f"{f'≥{t_f}':>6} │ {f'≥{t_r}':>7} │ {'—':>9} │ {'—':>8} │"
        )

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
    """Delta généralisation cross-domain — MIT L2 argument jury."""
    delta_amazon = composite_dblp - composite_amazon

    print()
    print(_sep())
    print("  DELTA GÉNÉRALISATION — MIT L2 Cross-Domain")
    print(_sep())
    print(f"  composite dblp_acm      : {composite_dblp:.4f}")
    print()
    print(f"  vs amazon_google        : {composite_amazon:.4f}  →  delta {delta_amazon:+.4f}")
    print(f"  verdict                 : {_delta_verdict(delta_amazon)}")

    if composite_restaurants is not None:
        delta_rest = composite_dblp - composite_restaurants
        print()
        print(f"  vs restaurants          : {composite_restaurants:.4f}  →  delta {delta_rest:+.4f}")
        print(f"  verdict                 : {_delta_verdict(delta_rest)}")

    print(_sep('─'))
    print("  Seuils (ARCHITECTURE.md) :")
    print("    delta > -0.05          : excellent — généralise bien")
    print("    delta ∈ [-0.15, -0.05] : acceptable")
    print("    delta < -0.15          : sur-apprentissage domaine source")
    print(_sep())


def _print_logs_info(dataset_name: str) -> None:
    """Indique où sont sauvegardés tous les logs du run."""
    base = f"results/{dataset_name}/normal/char_cnn"
    print()
    print(_sep('─'))
    print("  FICHIERS SAUVEGARDÉS par tracker.py :")
    print(f"  logs/              → results/{dataset_name}/normal/logs/run_bce.log")
    print(f"  métriques JSON     → {base}/{{loss}}/metrics.json")
    print(f"  run report         → results/{dataset_name}/normal/run_report.json")
    print(f"  best model         → {base}/{{loss}}/model.pt")
    print(f"  graphiques         → {base}/{{loss}}/plots/*.png")
    print(f"  MLflow             → http://localhost:5000  (record_linkage_{dataset_name})")
    print(_sep('─'))


# ==============================================================================
#  CLI — 15 TESTS MIT (T01→T15)
# ==============================================================================

def _run_tests() -> bool:
    """
    15 tests MIT — validés avant tout entraînement.
    Phase C (exécution) de notre méthode de travail.

    Retourne True si tous passent, False sinon.
    Chaque test affiche [OK] ou [!!].
    """
    print()
    print(_sep('─'))
    print("  TESTS T01→T15 — MIT L1 + L2")
    print(_sep('─'))

    passed = 0
    failed = 0

    # ── Config minimale pour les tests ──────────────────────────────────────
    # dropout=0.0 → encode() déterministe en mode eval
    # kernel_sizes=[2,3] → batch_size=2 ≥ 1 pad+1 tok → conv valide
    cfg = {
        "preprocessor": {
            "char_vocab_size": 50,
            "max_len_char":    16,
        },
        "models": {
            "char_cnn": {
                "training": {
                    "hidden_dim":       32,
                    "emb_dim":          16,
                    "dropout":          0.0,
                    "num_kernels":      8,
                    "kernel_sizes":     [2, 3],
                    "use_residual":     True,
                    "vocab_type":       "char",
                    "temperature_init": 2.0,
                }
            }
        },
    }

    # Tenseurs réutilisables dans les tests (batch=2, seq_len=16)
    ids_a  = torch.randint(1, 50, (2, 16))   # tokens 1-49 (non PAD)
    ids_b  = torch.randint(1, 50, (2, 16))   # différents
    mask   = torch.ones(2, 16, dtype=torch.long)

    def ok(n: int, msg: str) -> None:
        nonlocal passed
        passed += 1
        print(f"  [T{n:02d}][OK] {msg}")

    def fail(n: int, msg: str, err: Exception) -> None:
        nonlocal failed
        failed += 1
        print(f"  [T{n:02d}][!!] {msg}")
        print(f"         Erreur : {err}")

    # ──────────────────────────────────────────────────────────────────────
    # T01 — ModelError héritée correcte (message + hint)
    # MIT L1 — gestion d'erreur unifiée projet
    # ──────────────────────────────────────────────────────────────────────
    try:
        err = ModelError("message test char_cnn", hint="conseil test")
        assert "message test char_cnn" in str(err)
        ok(1, "ModelError héritée — message + hint correct")
    except Exception as e:
        fail(1, "ModelError héritée", e)

    # ──────────────────────────────────────────────────────────────────────
    # T02 — __init__ : needs_fit=False + vocab_size = char_vocab_size
    # MIT L1 — char_cnn n'a pas de fit() contrairement à tfidf
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg)
        assert model.needs_fit is False,      "needs_fit devrait être False"
        assert model._is_fitted is False,     "_is_fitted devrait être False"
        assert model.get_vocab_size() == 50,          f"vocab_size={model.get_vocab_size()} ≠ 50"
        assert model.emb_dim == 16,                   f"emb_dim={model.emb_dim} ≠ 16"
        assert model.hidden_dim == 32,                f"hidden_dim={model.hidden_dim} ≠ 32"
        assert isinstance(model.temperature, nn.Parameter), "temperature n'est pas nn.Parameter"
        assert abs(model._temperature_init - 2.0) < 1e-6, f"_temperature_init={model._temperature_init} ≠ 2.0"
        ok(2, f"__init__ : needs_fit=False + vocab_size=50 + temperature=nn.Parameter — MIT L1")
    except Exception as e:
        fail(2, "__init__ attributs", e)

    # ──────────────────────────────────────────────────────────────────────
    # T03 — encode() → shape [batch, hidden_dim]
    # MIT L1 — forward pass CNN shape correcte
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a, mask)
        expected = (2, 32)  # batch=2, hidden_dim=32
        assert out.shape == expected, f"Shape {tuple(out.shape)} ≠ {expected}"
        ok(3, f"encode() → Tensor{list(out.shape)} [batch, hidden_dim] — MIT L1 CNN")
    except Exception as e:
        fail(3, "encode() shape", e)

    # ──────────────────────────────────────────────────────────────────────
    # T04 — encode() L2-normalisé → normes ≈ 1.0
    # MIT L2 — Metric Learning : sphère unité obligatoire [R01]
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a, mask)
        norms = out.norm(p=2, dim=1)
        assert torch.allclose(norms, torch.ones(2), atol=1e-5), \
            f"Normes ≠ 1.0 : {norms.tolist()}"
        ok(4, f"encode() L2-normalisé — norms={norms.tolist()} ≈ 1.0 — MIT L2 metric")
    except Exception as e:
        fail(4, "encode() L2-normalisé", e)

    # ──────────────────────────────────────────────────────────────────────
    # T05 — forward() → score ∈ [0,1]
    # MIT L2 — Siamese Network : score de similarité ∈ [0,1]
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score = model(ids_a, mask, ids_b, mask)
        assert score.shape == (2,),                  f"Shape score {score.shape} ≠ (2,)"
        assert score.min().item() >= 0.0 - 1e-6,     f"score < 0 : {score.min().item()}"
        assert score.max().item() <= 1.0 + 1e-6,     f"score > 1 : {score.max().item()}"
        ok(5, f"forward() → score ∈ [0,1] : {score.tolist()} — MIT L2 Siamese")
    except Exception as e:
        fail(5, "forward() score [0,1]", e)

    # ──────────────────────────────────────────────────────────────────────
    # T06 — forward() identiques → score ≈ 1.0
    # MIT L2 — Siamese : cosine(emb_a, emb_a) = 1.0 → (1+1)/2 = 1.0
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score = model(ids_a, mask, ids_a, mask)  # identiques
        # MIT L1 Temperature : sigmoid(t × 1.0) avec t=2.0 → sigmoid(2)=0.880
        # Score identique toujours > 0.85 quelque soit temperature_init ≥ 1.0
        assert score.min().item() >= 0.85, \
            f"Score identique < 0.85 : {score.min().item():.4f} (temperature={model._temperature_init})"
        ok(6, f"forward() identiques → score≥0.85 : {[f'{s:.4f}' for s in score.tolist()]} — MIT L1 Temperature")
    except Exception as e:
        fail(6, "forward() identiques → 1.0", e)

    # ──────────────────────────────────────────────────────────────────────
    # T07 — forward() score(same) > score(different)
    # MIT L1 — pouvoir discriminant de l'encodeur
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score_same = model(ids_a, mask, ids_a, mask)   # identiques
            score_diff = model(ids_a, mask, ids_b, mask)   # différents
        assert score_same.mean().item() > score_diff.mean().item(), \
            f"same={score_same.mean():.4f} ≤ diff={score_diff.mean():.4f}"
        ok(7, f"same={score_same.mean():.4f} > diff={score_diff.mean():.4f} — MIT L1 discriminant")
    except Exception as e:
        fail(7, "forward() discriminant same > diff", e)

    # ──────────────────────────────────────────────────────────────────────
    # T08 — encode() mask=None → pas de crash, shape correcte
    # MIT L2 — [R06] guard mask=None (base.py _mean_pool guard)
    # char_cnn n'utilise pas mask explicitement (PAD embedding=0)
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a, mask=None)  # mask=None accepté
        assert out.shape == (2, 32), f"Shape {tuple(out.shape)} ≠ (2, 32)"
        assert not torch.isnan(out).any(), "NaN détecté avec mask=None"
        ok(8, f"encode(mask=None) → shape{list(out.shape)}, zéro NaN — MIT L2 R06")
    except Exception as e:
        fail(8, "encode() mask=None", e)

    # ──────────────────────────────────────────────────────────────────────
    # T09 — _mix_pool_cnn() dim correcte
    # MIT L1 — Mix Pooling sur dim=2 (conv_len), pas dim=1
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg)
        # Simule la sortie d'un Conv1d : [batch, num_kernels, conv_len]
        x_conv = torch.randn(2, 8, 14)   # num_kernels=8, conv_len=14 (16-2)
        with torch.no_grad():
            out = model._mix_pool_cnn(x_conv)
        assert out.shape == (2, 16), \
            f"_mix_pool_cnn shape {tuple(out.shape)} ≠ (2, 16=8×2)"
        # Vérifie max ≥ mean (max pooling ≥ mean pooling)
        max_part  = out[:, :8]
        mean_part = out[:, 8:]
        assert (max_part >= mean_part - 1e-5).all(), "max < mean — logique mix pool"
        ok(9, f"_mix_pool_cnn() → shape{list(out.shape)} [batch, num_k×2] — MIT L1 CNN")
    except Exception as e:
        fail(9, "_mix_pool_cnn() dim", e)

    # ──────────────────────────────────────────────────────────────────────
    # T10 — BatchNorm1d présent dans modules
    # MIT L1 — BatchNorm1d : normalise les 512 features concat_dim
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg)
        # [S8] Per-Conv BN + global BN : vérifier les deux
        assert hasattr(model, "conv_bns"), "conv_bns absent — per-Conv BN manquant [S8]"
        assert len(model.conv_bns) == len(model.kernel_sizes), \
            f"conv_bns count {len(model.conv_bns)} ≠ kernel_sizes {len(model.kernel_sizes)}"
        expected_per_conv = 8 * 2  # num_kernels × 2 (mix_pool)
        assert model.conv_bns[0].num_features == expected_per_conv, \
            f"conv_bns[0].num_features={model.conv_bns[0].num_features} ≠ {expected_per_conv}"
        expected_concat = 8 * 2 * 2  # num_kernels × 2 × len([2,3])
        assert model.bn.num_features == expected_concat, \
            f"bn.num_features={model.bn.num_features} ≠ {expected_concat}"
        ok(10, f"Per-Conv BN({expected_per_conv})×{len(model.conv_bns)} + BN global({expected_concat}) — MIT L1 [S8]")
    except Exception as e:
        fail(10, "BatchNorm1d présent", e)

    # ──────────────────────────────────────────────────────────────────────
    # T11 — nn.ModuleList len(kernel_sizes) convs
    # MIT L1 — CNN multi-kernel : premier nn.ModuleList du projet
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg)
        assert isinstance(model.convs, nn.ModuleList), \
            f"model.convs devrait être nn.ModuleList"
        assert len(model.convs) == 2, \
            f"len(convs)={len(model.convs)} ≠ 2 (kernel_sizes=[2,3])"
        for i, (conv, k) in enumerate(zip(model.convs, [2, 3])):
            assert isinstance(conv, nn.Conv1d),  f"convs[{i}] n'est pas Conv1d"
            assert conv.kernel_size == (k,),     f"convs[{i}].kernel_size={conv.kernel_size} ≠ ({k},)"
            assert conv.in_channels == 16,       f"convs[{i}].in_channels={conv.in_channels} ≠ 16"
            assert conv.out_channels == 8,       f"convs[{i}].out_channels={conv.out_channels} ≠ 8"
        ok(11, f"nn.ModuleList {len(model.convs)} Conv1d — kernels={[2,3]} — MIT L1 CNN")
    except Exception as e:
        fail(11, "nn.ModuleList Conv1d", e)

    # ──────────────────────────────────────────────────────────────────────
    # T12 — use_residual → skip Linear présent
    # MIT L1 — Skip connection : stabilité gradient (ResNet inspiration)
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg)
        assert model.use_residual is True, "use_residual devrait être True"
        assert model.skip is not None,     "skip devrait être un Linear"
        assert isinstance(model.skip, nn.Linear), "skip n'est pas nn.Linear"
        assert model.skip.bias is None,    "skip.bias devrait être None (bias=False)"
        expected_in  = 8 * 2 * 2   # concat_dim
        expected_out = 32           # hidden_dim
        assert model.skip.in_features  == expected_in,  \
            f"skip.in={model.skip.in_features} ≠ {expected_in}"
        assert model.skip.out_features == expected_out, \
            f"skip.out={model.skip.out_features} ≠ {expected_out}"

        # Vérifier use_residual=False → skip=None
        cfg_no_res = {
            "preprocessor": {"char_vocab_size": 50},
            "models": {"char_cnn": {"training": {
                "hidden_dim": 32, "emb_dim": 16, "dropout": 0.0,
                "num_kernels": 8, "kernel_sizes": [2, 3], "use_residual": False,
            }}}
        }
        model_no = CharCNNEncoder.from_config(cfg_no_res)
        assert model_no.skip is None, "skip devrait être None si use_residual=False"

        ok(12, f"use_residual=True → skip Linear({expected_in}→{expected_out}) — MIT L1 Skip")
    except Exception as e:
        fail(12, "use_residual skip Linear", e)

    # ──────────────────────────────────────────────────────────────────────
    # T13 — reset_parameters(42) → _is_fitted=False
    # MIT L1 — reproductibilité Optuna (reset entre les 4 losses)
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg)
        t_init = model._temperature_init
        # Simule un entraînement partiel
        model._is_fitted = True
        model.temperature.data.fill_(9.9)   # simule température apprise
        model.reset_parameters(42)
        assert model._is_fitted is False, "_is_fitted devrait être False après reset"
        t_after = model.temperature.data.item()
        assert abs(t_after - t_init) < 1e-6, \
            f"temperature non reset : {t_after:.4f} ≠ {t_init}"
        ok(13, f"reset_parameters(42) → _is_fitted=False + temperature={t_after:.1f} — MIT L1 reproductibilité")
    except Exception as e:
        fail(13, "reset_parameters → _is_fitted=False", e)

    # ──────────────────────────────────────────────────────────────────────
    # T14 — reset_parameters(42) × 2 → mêmes poids Conv1d
    # MIT L1 — seed=42 → déterminisme total
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg)
        model.reset_parameters(42)
        w1 = model.convs[0].weight.data.clone()
        model.reset_parameters(42)
        w2 = model.convs[0].weight.data.clone()
        assert torch.allclose(w1, w2), \
            "Poids Conv1d[0] différents après même seed — non reproductible"
        ok(14, "reset_parameters(42) × 2 → poids Conv1d[0] identiques — MIT L1 seed=42")
    except Exception as e:
        fail(14, "reproductibilité seed=42 Conv1d", e)

    # ──────────────────────────────────────────────────────────────────────
    # T15 — get_model_info() clés + from_config() factory
    # MIT L1 — tracker.log_model_info() → MLflow params
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = CharCNNEncoder.from_config(cfg, "char_cnn")
        assert isinstance(model, CharCNNEncoder), "from_config ne retourne pas CharCNNEncoder"
        info  = model.get_model_info()
        required_keys = [
            "model_name", "hidden_dim", "emb_dim", "dropout",
            "vocab_type", "n_params", "needs_fit", "is_fitted",
            "num_kernels", "kernel_sizes", "use_residual", "concat_dim",
            "vocab_size", "temperature_init", "temperature_current",
            "mit_l1", "mit_l2",
        ]
        for key in required_keys:
            assert key in info, f"Clé '{key}' absente de get_model_info()"
        assert info["model_name"] == "char_cnn"
        assert info["needs_fit"]  is False
        n_p = info["n_params"]
        ok(15, f"get_model_info() {len(info)} clés — {n_p:,} params — from_config() OK")
    except Exception as e:
        fail(15, "get_model_info() + from_config()", e)

    # ── Bilan tests ────────────────────────────────────────────────────────
    print(_sep('─'))
    total = passed + failed
    if failed == 0:
        print(f"  ✅  {passed}/{total} tests passés — char_cnn.py validé Phase B")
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
    """
    Lance l'entraînement complet via core/trainer.py.

    Lit les YAML, construit Config, appelle run_char_cnn().
    Affiche le tableau Composite/AUC/F1/Recall + seuils cibles.
    """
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
    print(f"  ENTRAÎNEMENT char_cnn — {dataset_name.upper()}")
    print(f"  Config    : {yaml_path}")
    print(f"  MIT L1    : Conv1d multi-kernel + BatchNorm + Kaiming init + Skip")
    print(f"  MIT L2    : PAD mask + Mix Pool + L2-normalize + Siamese")
    print(f"  Tracker   : MLflow + logs/run_{{loss}}.log + run_report.json")
    print(_sep())
    print("  Démarrage Trainer...")

    t0 = time.time()
    try:
        cfg     = Config(dataset_name)
        results = run_char_cnn(cfg, yaml_path)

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
            print(f"  → Lance [4] pour le holdout dblp_acm (delta MIT L2)")

        return results

    except FileNotFoundError as e:
        print(f"\n  [!!] Fichier YAML introuvable : {e}")
        print(f"  → Vérifier que {yaml_path} existe")
        return {}
    except Exception as e:
        print(f"\n  [!!] Erreur entraînement : {e}")
        import traceback; traceback.print_exc()
        return {}


# ==============================================================================
#  CLI — OPTUNA + TUNED TRAINING
# ==============================================================================

def _run_optuna_and_tuned(dataset_name: str) -> None:
    """
    Phase D optionnelle : Optuna HPO → entraînement final avec best params.

    Étape 1 — Optuna (tuner.py) :
      Strategies bce_focal / contrastive / triplet → N trials chacune
      TPE sampler + MedianPruner → best_params sauvegardés dans tuning_best YAML
    Étape 2 — Entraînement tuned :
      Trainer(mode="tuned") → lit tuning_best depuis YAML
      Résultats sauvegardés dans results/{dataset}/char_cnn/tuned/{loss}/
    """
    from core.config  import Config
    from core.tracker import Tracker
    from core.tuner   import Tuner, TunerError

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
    print(f"  OPTUNA HPO — {dataset_name.upper()}")
    print(f"  Objectif  : maximiser composite = 0.40×AUC + 0.40×F1 + 0.20×Recall")
    print(f"  Stratégies: bce_focal / contrastive / triplet")
    print(f"  Storage   : results/{dataset_name}/optuna.db")
    print(_sep())

    t0 = time.time()
    try:
        cfg     = Config(dataset_name)
        tracker = Tracker(cfg, "char_cnn", mode="tuned")
        tuner   = Tuner(cfg, tracker, yaml_path, mode="tuned")

        print("  Démarrage Optuna...")
        best_params = tuner.run(build_model, "char_cnn")

        if best_params:
            print()
            print("  Optuna terminé — meilleurs paramètres trouvés :")
            for strategy, params in best_params.items():
                print(f"    {strategy}: {params}")
        else:
            print("  [!!] Aucun best_params retourné — vérifier le log Optuna")

        print()
        print(_sep())
        print(f"  ENTRAÎNEMENT TUNÉ — {dataset_name.upper()}")
        print(f"  Mode     : tuned → best_params Optuna injectés dans config")
        print(f"  Résultats: results/{dataset_name}/tuned/char_cnn/")
        print(_sep())

        cfg_tuned = Config(dataset_name)
        if best_params:
            n_applied = 0
            for strategy_name, params in best_params.items():
                if params:
                    tuner._apply_best_params(params, "char_cnn", cfg_tuned)
                    n_applied += 1
            if n_applied:
                print(f"  Best params appliqués ({n_applied} stratégies) → config tuned prête")

        results = run_char_cnn(cfg_tuned, yaml_path, mode="tuned")

        elapsed = time.time() - t0
        targets = {
            "composite": cfg_tuned.get("metric", "targets.composite"),
            "auc":       cfg_tuned.get("metric", "targets.auc"),
            "f1":        cfg_tuned.get("metric", "targets.f1"),
            "recall":    cfg_tuned.get("metric", "targets.recall"),
        }
        _print_results_table(results, dataset_name, targets)
        print(f"  Durée totale : {elapsed:.1f}s")

    except TunerError as e:
        print(f"\n  [!!] Tuner error : {e}")
    except FileNotFoundError as e:
        print(f"\n  [!!] Fichier introuvable : {e}")
    except Exception as e:
        print(f"\n  [!!] Erreur Optuna : {e}")
        import traceback; traceback.print_exc()


# ==============================================================================
#  CLI — HOLDOUT DBLP-ACM
# ==============================================================================

def _has_mode(dataset: str, mode: str) -> bool:
    """Vérifie si au moins un model.pt existe pour ce mode."""
    return any(
        Path(f"results/{dataset}/char_cnn/{mode}/{loss}/model.pt").exists()
        for loss in ["bce", "focal", "contrastive", "triplet"]
    )


def _best_composite_for_mode(dataset: str, mode: str) -> float:
    """Extrait le meilleur composite depuis les metrics.json d'un mode."""
    import json as _json
    best = 0.0
    for loss in ["bce", "focal", "contrastive", "triplet"]:
        mp = Path(f"results/{dataset}/char_cnn/{mode}/{loss}/metrics.json")
        if mp.exists():
            try:
                with open(mp) as f:
                    best = max(best, _json.load(f).get("composite", 0.0))
            except Exception:
                pass
    return best


def _run_holdout() -> None:
    """
    Holdout dblp_acm — évalue NORMAL et TUNED côte à côte.

    Modèle entraîné sur amazon_google → testé sur dblp_acm (jamais vu).
    Vocab char : chargé depuis results/amazon_google/cache/vocab_char.json
    Poids model.pt : différents (normal vs tuned).

    MIT L2 — Cross-domain : delta = composite_dblp - composite_amazon
    Cibles YAML : composite ≥ 0.70 / auc ≥ 0.73 / f1 ≥ 0.68 / recall ≥ 0.65
    """
    has_normal_ag = _has_mode("amazon_google", "normal")
    has_tuned_ag  = _has_mode("amazon_google", "tuned")

    print()
    print(_sep())
    print("  HOLDOUT dblp_acm — MIT L2 Cross-Domain · Normal vs Tuned")
    print("  Vocab char : résultats/amazon_google/cache/vocab_char.json")
    print(_sep('─'))
    print(f"  amazon normal  : {'✅ disponible' if has_normal_ag  else '❌ manquant — lance [3]'}")
    print(f"  amazon tuned   : {'✅ disponible' if has_tuned_ag   else '❌ manquant — lance [6]'}")
    print(_sep())

    if not has_normal_ag and not has_tuned_ag:
        print("  [!!] Aucun modèle amazon_google trouvé — lance d'abord [3]")
        return

    ref_amazon_normal = _best_composite_for_mode("amazon_google", "normal")
    ref_amazon_tuned  = _best_composite_for_mode("amazon_google", "tuned")

    targets_holdout = {"composite": 0.70, "auc": 0.73, "f1": 0.68, "recall": 0.65}
    results_normal  = None
    results_tuned   = None
    t0 = time.time()

    try:
        from core.config import Config

        if has_normal_ag:
            print()
            print(_sep('─'))
            print("  [1/2] Évaluation NORMAL")
            print(_sep('─'))
            cfg_n = Config("dblp_acm")
            results_normal = run_char_cnn(cfg_n, "config/dblp_acm.yaml", mode="normal")
            _print_results_table(results_normal, "dblp_acm (normal)", targets_holdout)

        if has_tuned_ag:
            print()
            print(_sep('─'))
            print("  [2/2] Évaluation TUNED")
            print(_sep('─'))
            cfg_t = Config("dblp_acm")
            results_tuned = run_char_cnn(cfg_t, "config/dblp_acm.yaml", mode="tuned")
            _print_results_table(results_tuned, "dblp_acm (tuned)", targets_holdout)

        # ── Comparaison delta ─────────────────────────────────────────────────
        def _best_comp(res: dict) -> float:
            return max(
                (v.get("composite", 0.0) for v in (res or {}).values()
                 if isinstance(v, dict)),
                default=0.0,
            )

        if results_normal and ref_amazon_normal > 0:
            _print_delta(ref_amazon_normal, _best_comp(results_normal))
        if results_tuned and ref_amazon_tuned > 0:
            _print_delta(ref_amazon_tuned, _best_comp(results_tuned))

        elapsed = time.time() - t0
        _print_logs_info("dblp_acm")
        print(f"  Durée totale évaluation : {elapsed:.1f}s")

    except FileNotFoundError as e:
        print(f"\n  [!!] Fichier YAML introuvable : {e}")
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
    print(f"  ▶  SÉQUENCE COMPLÈTE char_cnn  ·  device={_device_label()}")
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
    print(f"  ✅  SÉQUENCE char_cnn terminée  ·  MLflow → mlruns/{_device_label()}")
    print(_sep())


def main_menu() -> None:
    """
    Menu interactif CLI — Phase C (exécution & analyse) de notre méthode.

    Cycle Methode_travail.md :
      Phase A (audit)   → fait ✅ (session 8)
      Phase B (code)    → fait ✅
      Phase C (exec)    → CE MENU — on lance, on lit les résultats
      Phase D (décision)→ après lecture résultats dans ce menu
      Phase E (commit)  → git commit + notes projet + ngram_cnn.py [18/27]

    Ordre recommandé :
      [1] Tests → tous [OK] ?
      [2] Restaurants → rapide, vérifie que ça tourne
      [3] Amazon Google → entraînement principal, composite sauvegardé
      [4] Holdout dblp_acm → delta généralisation MIT L2 → argument jury
      [0] Quitter → git commit si tous OK
    """
    _print_header()

    # Sélection device — injecte TORCH_DEVICE avant toute instanciation de Config
    from core.config import select_device_interactive
    select_device_interactive()

    while True:
        dev = _device_label()
        print()
        print(_sep('─'))
        print("  MENU — Que veux-tu faire ?")
        print(_sep('─'))
        print("  [1]  Lancer les 15 tests MIT (T01→T15)     ← commencer ici")
        print("  [2]  Entraîner sur restaurants              (~900 rec, rapide)")
        print("  [3]  Entraîner sur amazon_google            (~4589 rec, principal)")
        print("  [4]  Holdout dblp_acm — delta MIT L2        (prérequis : [3])")
        print("  [5]  Optuna + tuned restaurants             (prérequis : [2])")
        print("  [6]  Optuna + tuned amazon_google           (prérequis : [3])")
        print("  [7]  SÉQUENCE COMPLÈTE (rest n+t → amazon n+t → dblp holdout)")
        print(f"  [8]  Changer de device                      (actuel : {dev})")
        print("  [0]  Quitter → Phase D décision + git commit")
        print(_sep('─'))
        print(f"  Logs   : results/{dev}/{{dataset}}/char_cnn/{{mode}}/run.log  |  terminal.log")
        print(f"  MLflow : mlruns/{dev}   →   mlflow ui --backend-store-uri mlruns/{dev}")
        print(_sep('─'))

        choice = input("  Choix [0-8] : ").strip()

        if choice == "0":
            print()
            print(_sep())
            print("  Phase D — Décision (Methode_travail.md) :")
            print("  → Composite ≥ seuil cible ?  (restaurants ≥ 0.82, amazon ≥ 0.75)")
            print("  → Status = GOOD sur toutes les losses ?")
            print("  → Gap train/val < 0.10 ?")
            print("  → Delta généralisation > -0.05 (excellent) ?")
            print()
            print("  Si tout OK → Phase E :")
            print("  git add models/char_cnn.py")
            print('  git commit -m "feat models/char_cnn.py [17/27] — CharCNN FINAL"')
            print("  → Prochain : models/ngram_cnn.py [18/27]")
            print(_sep())
            break

        elif choice == "1":
            all_ok = _run_tests()
            if all_ok:
                print()
                print("  → Phase B validée ✅")
                print("  → Recommandation : lancer [2] restaurants d'abord")
            else:
                print()
                print("  → Corriger les [!!] avant d'entraîner")
                print("  → Ne pas passer au modèle suivant avec des tests en échec")

        elif choice == "2":
            results = _run_training("restaurants")
            if results:
                print()
                print("  → Phase C (restaurants) terminée")
                print("  → Analyser les résultats ci-dessus (Q1→Q10 Methode_travail.md)")
                print("  → Composite ≥ 0.82 ? AUC ≥ 0.85 ? F1 ≥ 0.80 ?")
                print("  → Lance [3] amazon_google si satisfait, ou [5] Optuna restaurants")

        elif choice == "3":
            results = _run_training("amazon_google")
            if results:
                print()
                print("  → Phase C (amazon_google) terminée")
                print("  → Composite ≥ 0.75 ? AUC ≥ 0.78 ? F1 ≥ 0.72 ?")
                print("  → Lance [4] pour le holdout dblp_acm (MIT L2)")
                print("  → Lance [6] Optuna amazon_google pour améliorer les résultats")

        elif choice == "4":
            _run_holdout()
            print()
            print("  → Phase C (holdout) terminée")
            print("  → Delta > -0.05 ? → excellent, le modèle généralise")
            print("  → Delta ∈ [-0.15, -0.05] ? → acceptable")
            print("  → Delta < -0.15 ? → sur-apprentissage du domaine amazon")

        elif choice == "5":
            _run_optuna_and_tuned("restaurants")
            print()
            print("  → Optuna restaurants terminé")
            print("  → Résultats tuned : results/restaurants/tuned/char_cnn/")
            print("  → Comparer composite tuned vs normal")

        elif choice == "6":
            _run_optuna_and_tuned("amazon_google")
            print()
            print("  → Optuna amazon_google terminé")
            print("  → Résultats tuned : results/amazon_google/tuned/char_cnn/")
            print("  → Lance [4] holdout avec le modèle tuned si amélioration")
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
