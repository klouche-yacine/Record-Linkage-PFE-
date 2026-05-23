# ==============================================================================
#  Fichier    : models/rnn_attention.py
#  Rôle       : Encodeur RNNAttention — Siamese Network [24/27]
#               BiGRU bidirectionnel + MultiheadAttention (self-attention) + HNM.
#               L'attention pondère les sorties BiGRU par importance contextuelle.
#  Dépend de  : models/base.py     — SiameseBase, ModelError
#               core/config.py     — Config (lecture YAML)
#               core/trainer.py    — Trainer (boucle epoch + tracker)
#               core/dataset.py    — DatasetLoader
#               core/tracker.py    — MLflow + logs
#               core/evaluator.py  — métriques 30 clés
#  Utilisé par: core/trainer.py, models/__init__.py, main.py
#  MIT L1     : BiGRU (reset/update gates, bidirectionnel)
#               Embedding nn.Embedding(ngram_vocab_size, emb_dim=128, padding_idx=0)
#               N-grammes (trigrammes char), Dropout, Xavier/Orthogonal init
#               MultiheadAttention : QKV attention — clé/valeur/requête
#  MIT L2     : Self-Attention (Q=K=V) — pondération contextuelle des tokens
#               key_padding_mask — ignore les tokens PAD dans l'attention [R06]
#               Hard Negative Mining (HNM) — triplet avec négatif le plus dur
#               BPTT (Backpropagation Through Time) — gradient sur séquence
#               F.normalize(p=2, dim=1) — metric learning hypersphère [R01]
#               Siamese poids partagés — forward() SiameseBase (cosine+1)/2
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
#  CLASSE PRINCIPALE — RNNAttentionEncoder
# ==============================================================================

class RNNAttentionEncoder(SiameseBase):
    """
    Encodeur BiGRU + MultiheadAttention (self-attention) + HNM sur n-grammes.

    MIT L2 — Self-Attention (MultiheadAttention, Q=K=V) :
      L'attention calcule une pondération de chaque token par rapport à tous
      les autres tokens de la séquence (contexte global).
      Multi-head : num_heads=4 projections parallèles → diversité des représentations.
        head_dim = embed_dim / num_heads = hidden×2 / 4
      key_padding_mask : les tokens PAD sont ignorés dans le calcul d'attention.
      En sortie : chaque position est une combinaison pondérée de tous les tokens.
      L'importance relative des tokens est APPRISE, pas fixée.

    MIT L2 — Hard Negative Mining (HNM) :
      Pour chaque ancre, sélectionne le négatif le plus difficile (sim max
      parmi les négatifs du batch) → triplet loss informatif.
      Évite le mode "easy negative collapse" des triplets random.
      Implémenté comme méthode séparée hnm_loss() [R02 — no forward() override].

    MIT L1 — BiGRU bidirectionnel :
      Lit la séquence dans les deux sens → contexte gauche ET droit.
      Forward + Backward concat → [batch, seq_len, hidden×2]
      Capture les dépendances morphologiques dans les deux sens.

    Pipeline encode() :
      ids   [batch, max_len_ngram]   LongTensor
        → Embedding(ngram_vocab_size, 128, padding_idx=0) [batch, seq_len, 128]
        → BiGRU(128, hidden, bidirectional=True)          [batch, seq_len, hidden×2]
        → MultiheadAttention(Q=K=V, key_padding_mask)     [batch, seq_len, hidden×2]
        → _mean_pool(attn_out, mask)                       [batch, hidden×2]
        → Linear(hidden×2, hidden) + ReLU + Dropout       [batch, hidden]
        → F.normalize(p=2, dim=1)                          [batch, hidden]  [R01]

    forward() NON overridé — SiameseBase.forward() [R02] :
        score = (cosine + 1) / 2 ∈ [0, 1]
        score ≥ 0.8 → DUPLICATE / score < 0.8 → NON-DUPLICATE

    DIFFÉRENCES vs ngram_bilstm :
        nn.GRU  (vs nn.LSTM) — plus léger, reset+update gates
        MultiheadAttention   — pondération contextuelle QKV [absent dans bilstm]
        HNM via hnm_loss()   — triplet with hardest negative [absent dans bilstm]
        mean pool (vs concat_mean_max) — attention fournit déjà la pondération

    DIFFÉRENCES vs rnn_attention (ngram_rnn) :
        bidirectional=True     — BiGRU (vs GRU unidirectionnel)
        MultiheadAttention     — self-attention sur BiGRU output
        HNM                    — Hard Negative Mining
        proj Linear(hidden×2)  — same dimension (BiGRU unidirectionnel aussi ×2)
    """

    def __init__(self, config, model_name: str = "rnn_attention"):
        # nn.Module.__init__() direct — permet raw dict en config pour les tests
        nn.Module.__init__(self)

        # ── Attributs SiameseBase standard ───────────────────────────────────
        self.model_name   = model_name
        self._config      = config

        self.hidden_dim   = int(_cfg_train(config, model_name, "hidden_dim",   128))
        self.emb_dim      = int(_cfg_train(config, model_name, "emb_dim",      128))
        self.dropout_rate = float(_cfg_train(config, model_name, "dropout",    0.3))
        self.vocab_type   = str(_cfg_train(config, model_name, "vocab_type",  "ngram"))

        self._is_fitted = False
        self.needs_fit  = False

        # ── Attributs spécifiques RNNAttention ───────────────────────────────
        self.num_layers  = int(_cfg_train(config, model_name, "num_layers",  2))
        self.num_heads   = int(_cfg_train(config, model_name, "num_heads",   4))

        # embed_dim pour MHA = hidden_dim * 2 (BiGRU bidirectionnel)
        self._attn_dim = self.hidden_dim * 2

        # ── Embedding ngram — R04 : padding_idx=0 ────────────────────────────
        # MIT L2 — PAD=0 → gradient nul sur tokens PAD
        # MIT L1 — N-grammes : vocabulaire sous-lexical, emb_dim=128
        vocab_size = int(_cfg_prep(config, "ngram_vocab_size", 5000))
        self.embedding = nn.Embedding(vocab_size, self.emb_dim, padding_idx=0)

        # ── BiGRU bidirectionnel ──────────────────────────────────────────────
        # MIT L1 — BiGRU : lit la séquence dans les deux sens
        # MIT L2 — BPTT : gradient remonte à travers toutes les étapes
        # dropout entre couches GRU (seulement si num_layers > 1)
        gru_dropout = self.dropout_rate if self.num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size    = self.emb_dim,
            hidden_size   = self.hidden_dim,
            num_layers    = self.num_layers,
            batch_first   = True,
            bidirectional = True,     # → output [batch, seq_len, hidden×2]
            dropout       = gru_dropout,
        )

        # ── MultiheadAttention — MIT L2 Self-Attention ───────────────────────
        # embed_dim = hidden×2 (concat forward+backward BiGRU)
        # num_heads = 4 → head_dim = hidden×2/4
        # batch_first=True : entrée/sortie [batch, seq_len, embed_dim]
        # Q=K=V=gru_out → self-attention (pondération contextuelle)
        attn_dropout = self.dropout_rate * 0.5  # dropout plus faible pour l'attention
        self.attention = nn.MultiheadAttention(
            embed_dim   = self._attn_dim,
            num_heads   = self.num_heads,
            dropout     = attn_dropout,
            batch_first = True,
        )

        # ── Layer Norm post-attention ─────────────────────────────────────────
        # MIT L1 — normalisation stable après attention (add & norm)
        self.attn_norm = nn.LayerNorm(self._attn_dim)

        # ── Projection mean_pool → hidden_dim ────────────────────────────────
        # mean_pool sur attn_out → [batch, hidden_dim*2]
        # proj réduit hidden_dim*2 → hidden_dim (espace Siamese)
        self.proj = nn.Linear(self._attn_dim, self.hidden_dim)

        # ── Dropout final ─────────────────────────────────────────────────────
        self.dropout = nn.Dropout(self.dropout_rate)

        # ── Init weights ─────────────────────────────────────────────────────
        self._init_weights()
        self.to(device)

    # ==========================================================================
    #  MEAN POOL — dim=1 (seq_len, format attention)
    # ==========================================================================

    def _mean_pool(self, out: torch.Tensor,
                   mask: torch.Tensor = None) -> torch.Tensor:
        """
        Mean pooling sur dim=1 (seq_len).

        MIT L2 — PAD mask [R06] :
          L'attention a déjà pondéré les tokens importants.
          La mean pool ici agrège proprement sur les vrais tokens (pas PAD).
          guard div0 : lengths.clamp(min=1e-9) si tous PAD.

        Args:
            out  : [batch, seq_len, embed_dim] — sortie attention
            mask : [batch, seq_len] LongTensor (1=token réel, 0=PAD) ou None
        Returns:
            [batch, embed_dim]
        """
        if mask is not None:
            mask_f  = mask.float().unsqueeze(2)                  # [batch, seq_len, 1]
            lengths = mask_f.sum(dim=1).clamp(min=1e-9)          # [batch, 1]
            return (out * mask_f).sum(dim=1) / lengths           # [batch, embed_dim]
        return out.mean(dim=1)                                    # [batch, embed_dim]

    # ==========================================================================
    #  INIT WEIGHTS
    # ==========================================================================

    def _init_weights(self) -> None:
        """
        Initialisation spécialisée pour BiGRU + MHA.

        MIT L1 — Init :
          GRU weight_ih  : Xavier Uniform
          GRU weight_hh  : Orthogonal (préserve les normes dans la récurrence)
          GRU bias       : zéros (GRU pas de forget gate spécifique)
          MHA            : PyTorch défaut (Xavier-like pour in/out proj)
          LayerNorm      : weight=1, bias=0 (défaut PyTorch)
          Linear proj    : Xavier Normal
        """
        # ── GRU init ──────────────────────────────────────────────────────────
        for name, param in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)

        # ── MHA : PyTorch initialise lui-même avec kaiming/xavier ────────────
        # Pas besoin d'override — les projections Q/K/V sont bien initialisées.

        # ── Linear proj ───────────────────────────────────────────────────────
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

        MIT L2 — Self-Attention :
          L'attention calcule pour chaque token une représentation
          enrichie par le contexte global de la séquence.
          Q=K=V : self-attention (le token interroge lui-même le contexte).
          key_padding_mask : les tokens PAD (mask=0) sont ignorés
          dans le calcul des scores d'attention → pas de bruit PAD.

        MIT L2 — HNM (Hard Negative Mining) :
          hnm_loss() utilise encode() pour obtenir les embeddings,
          puis sélectionne le négatif le plus dur → appel externe par trainer.

        MIT L2 — BPTT :
          Le gradient remonte à travers le BiGRU (BPTT) ET
          à travers les poids d'attention (backprop normale).

        MIT L1 — BiGRU :
          Lit la séquence gauche→droite ET droite→gauche.
          Le contexte gauche ET droit est disponible pour l'attention.

        Args:
            ids  : [batch, seq_len] LongTensor — ngram_ids (0=PAD, 1=UNK, ...)
            mask : [batch, seq_len] LongTensor — 1=token réel, 0=PAD (optionnel)
        Returns:
            [batch, hidden_dim] FloatTensor L2-normalisé sur hypersphère [R01]
        """
        # ── Embedding ngram ───────────────────────────────────────────────────
        x = self.embedding(ids)              # [batch, seq_len, emb_dim=128]

        # ── BiGRU — MIT L2 BPTT + MIT L1 BiGRU ──────────────────────────────
        # out   : [batch, seq_len, hidden×2]  — concat forward+backward
        # h_n   : [num_layers×2, batch, hidden] — états finaux (non utilisés)
        gru_out, _ = self.gru(x)             # [batch, seq_len, hidden×2]

        # ── MultiheadAttention — MIT L2 Self-Attention ───────────────────────
        # key_padding_mask : True aux positions PAD → ignorées dans l'attention
        # PyTorch MHA attend : True=ignorer (masquer), False=garder
        key_padding_mask = None
        if mask is not None:
            key_padding_mask = (mask == 0)   # True aux PAD [batch, seq_len]

        # Q=K=V=gru_out → self-attention : chaque token interroge le contexte
        attn_out, _ = self.attention(
            query           = gru_out,
            key             = gru_out,
            value           = gru_out,
            key_padding_mask= key_padding_mask,
            need_weights    = False,         # pas besoin des poids d'attention
        )                                    # [batch, seq_len, hidden×2]

        # ── Residual + LayerNorm (Add & Norm) ────────────────────────────────
        # MIT L1 — Skip connection : stabilise l'entraînement
        attn_out = self.attn_norm(gru_out + attn_out)  # [batch, seq_len, hidden×2]

        # ── Mean pool sur tokens réels (PAD exclus) ───────────────────────────
        # MIT L2 — [R06] guard div0
        pooled = self._mean_pool(attn_out, mask)  # [batch, hidden×2]

        # ── Projection ───────────────────────────────────────────────────────
        proj = self.proj(pooled)             # [batch, hidden]
        proj = F.relu(proj)
        proj = self.dropout(proj)

        # ── Guard NaN/Inf ─────────────────────────────────────────────────────
        if torch.isnan(proj).any() or torch.isinf(proj).any():
            n_bad = (torch.isnan(proj) | torch.isinf(proj)).sum().item()
            logger.warning(
                f"[{self.model_name}] NaN/Inf dans encode() "
                f"({n_bad}/{proj.numel()}) — remplacement par 0."
            )
            proj = torch.nan_to_num(proj, nan=0.0, posinf=1.0, neginf=-1.0)

        # ── L2-normalize → hypersphère unité ─────────────────────────────────
        # MIT L2 — Metric Learning [R01] : OBLIGATOIRE
        return F.normalize(proj, p=2, dim=1)   # [batch, hidden]

    # NOTE : forward() NON overridé — SiameseBase.forward() utilisé [R02]
    # MIT L2 — score = (cosine + 1) / 2 ∈ [0, 1]

    # ==========================================================================
    #  hnm_loss() — Hard Negative Mining [MIT L2]
    # ==========================================================================

    def hnm_loss(self, ids: torch.Tensor, mask: torch.Tensor,
                 labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
        """
        Hard Negative Mining — triplet loss avec le négatif le plus difficile.

        MIT L2 — HNM (Hard Negative Mining) :
          Principe : pour chaque ancre (anchor), au lieu d'un négatif aléatoire,
          on choisit le négatif le PLUS DIFFICILE : celui dont l'embedding
          est le plus proche de l'ancre dans l'espace métrique.
          → Triplets les plus informatifs → convergence plus rapide.
          → Évite le mode collapse des triplets faciles (loss → 0 trop vite).

        Active Learning analogy :
          HNM est une forme d'active learning : on sélectionne les exemples
          les plus informatifs (near-misses) pour guider l'apprentissage.

        Formule triplet :
          L = max(0, d(anchor, positive) - d(anchor, hardest_negative) + margin)
          Où d = distance cosine (1 - cosine) car embeddings L2-normalisés.

        R02 compliance :
          Cette méthode est séparée de forward() — appelée par trainer
          comme régulariseur additionnel si configuré.

        Args:
            ids    : [batch, seq_len] LongTensor — ngram_ids
            mask   : [batch, seq_len] LongTensor — 1=token, 0=PAD
            labels : [batch] LongTensor — étiquettes (0=négatif, 1=positif)
            margin : float — marge du triplet loss (défaut 0.3)
        Returns:
            Scalar FloatTensor — mean HNM triplet loss
        """
        # Obtenir les embeddings L2-normalisés
        embs = self.encode(ids, mask)          # [batch, hidden]

        # Matrice de similarité cosine : embs @ embs^T
        # (L2-normalisé → dot product = cosine similarity)
        sim_matrix = torch.mm(embs, embs.t())  # [batch, batch]

        # Distance cosine : d = 1 - cosine
        dist_matrix = 1.0 - sim_matrix         # [batch, batch]

        losses = []
        batch_size = labels.size(0)

        for i in range(batch_size):
            # Masques positif/négatif pour l'ancre i
            pos_mask = (labels == labels[i])   # même classe
            neg_mask = ~pos_mask

            # Exclure l'ancre elle-même
            pos_mask[i] = False

            if pos_mask.sum() == 0 or neg_mask.sum() == 0:
                # Pas assez d'exemples pour former un triplet
                continue

            # Hard positive : positif le PLUS LOIN (distance max)
            d_pos = dist_matrix[i][pos_mask].max()

            # Hard negative : négatif le PLUS PROCHE (distance min)
            d_neg = dist_matrix[i][neg_mask].min()

            # Triplet loss : on veut d_pos < d_neg - margin
            loss = F.relu(d_pos - d_neg + margin)
            losses.append(loss)

        if not losses:
            # Pas de triplet valide dans le batch — retourner 0 avec gradient
            return torch.tensor(0.0, device=embs.device, requires_grad=True)

        return torch.stack(losses).mean()

    # ==========================================================================
    #  reset_parameters() — reproductibilité Optuna [R03]
    # ==========================================================================

    def reset_parameters(self, seed: int = 42) -> None:
        """
        Reset TOUS les paramètres avec seed=42. [R03]

        MIT L1 — Reproductibilité :
          Appelé par Trainer avant chaque loss (4×/run).
          GRU + MHA + LayerNorm + proj réinitialisés.
        """
        torch.manual_seed(seed)

        # Embedding
        self.embedding.reset_parameters()

        # GRU — Xavier/Orthogonal
        for name, param in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)

        # MHA — reset_parameters() intégré PyTorch
        self.attention._reset_parameters()

        # LayerNorm — weight=1, bias=0
        nn.init.ones_(self.attn_norm.weight)
        nn.init.zeros_(self.attn_norm.bias)

        # Linear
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
        """Dict complet pour tracker.log_model_info() — MLflow params."""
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
            "num_heads":     self.num_heads,
            "attn_dim":      self._attn_dim,
            "bidirectional": True,
            "rnn_type":      "bigru",
            "vocab_size":    self.embedding.num_embeddings,
            "mit_l1": (
                "BiGRU bidirectionnel (reset+update gates), "
                "MultiheadAttention QKV, N-grammes emb_dim=128, Xavier+Orthogonal init"
            ),
            "mit_l2": (
                "Self-Attention (Q=K=V, key_padding_mask PAD), HNM hnm_loss(), "
                "BPTT, L2-normalize [R01], score=(cosine+1)/2 [R02], Siamese"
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

    # ==========================================================================
    #  Factory
    # ==========================================================================

    @classmethod
    def from_config(cls, config,
                    model_name: str = "rnn_attention") -> "RNNAttentionEncoder":
        """Factory — crée un RNNAttentionEncoder depuis un Config ou dict brut."""
        return cls(config, model_name)


# ==============================================================================
#  MODULE-LEVEL FUNCTIONS — appelées par Trainer et main.py
# ==============================================================================

def build_model(config) -> RNNAttentionEncoder:
    """Factory function appelée par Trainer et MODEL_REGISTRY."""
    return RNNAttentionEncoder.from_config(config, "rnn_attention")


def run_rnn_attention(config, yaml_path: str, mode: str = "normal") -> dict:
    """
    Lance l'entraînement complet via core/trainer.py.

    MIT L1 — BiGRU + MultiheadAttention (num_heads=4)
    MIT L2 — Self-Attention (Q=K=V), HNM, BPTT, PAD mask, L2-normalize.
    CosineAnnealingWarmRestarts : scheduler adapté aux modèles attention.

    Returns:
        dict { loss_name → dict métriques (30 clés evaluator) }
    """
    from core.trainer import Trainer
    trainer = Trainer(config, build_model, "rnn_attention", yaml_path, mode=mode)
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
    print("  models/rnn_attention.py [24/27] — BiGRU+Attention Siamese")
    print("  Record Linkage — Yacine Nobicho — Université d'Oran 1")
    print(f"  {'─' * (_W - 2)}")
    print("  MIT L1 : BiGRU (reset+update), MultiheadAttention QKV, N-grammes")
    print("  MIT L2 : Self-Attention, HNM, BPTT, PAD mask key_padding_mask")
    print(_sep())


def _print_results_table(results: dict, dataset_name: str,
                          targets: dict = None) -> None:
    print()
    print(_sep())
    print(f"  RÉSULTATS rnn_attention — {dataset_name.upper()}")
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
    base = f"results/{dataset_name}/normal/rnn_attention"
    print()
    print(_sep('─'))
    print("  FICHIERS SAUVEGARDÉS :")
    print(f"  logs     → results/{dataset_name}/normal/logs/run_bce.log")
    print(f"  métriques→ {base}/{{loss}}/metrics.json")
    print(f"  run report→ results/{dataset_name}/normal/run_report.json")
    print(f"  best model→ {base}/{{loss}}/model.pt")
    print(f"  MLflow   → http://localhost:5000")
    print(_sep('─'))


def _has_mode(dataset: str, mode: str) -> bool:
    return any(
        Path(f"results/{dataset}/rnn_attention/{mode}/{loss}/model.pt").exists()
        for loss in ["bce", "focal", "contrastive", "triplet"]
    )


def _best_composite_for_mode(dataset: str, mode: str) -> float:
    import json as _json
    best = 0.0
    for loss in ["bce", "focal", "contrastive", "triplet"]:
        mp = Path(f"results/{dataset}/rnn_attention/{mode}/{loss}/metrics.json")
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
    """
    15 tests MIT L1+L2 — Phase B validation.
    Retourne True si tous passent.
    """
    print()
    print(_sep('─'))
    print("  TESTS T01→T15 — MIT L1 + L2  (rnn_attention)")
    print(_sep('─'))

    passed = 0
    failed = 0

    # Config minimale — dropout=0.0 → encode() déterministe en eval
    # hidden=32, emb=32, num_heads=4 → attn_dim=64, head_dim=16
    cfg = {
        "preprocessor": {
            "ngram_vocab_size": 200,
            "max_len_ngram":    16,
        },
        "models": {
            "rnn_attention": {
                "training": {
                    "hidden_dim":  32,
                    "emb_dim":     32,
                    "dropout":     0.0,
                    "num_layers":  2,
                    "num_heads":   4,
                    "vocab_type":  "ngram",
                }
            }
        },
    }

    ids_a  = torch.randint(1, 200, (4, 16))
    ids_b  = torch.randint(1, 200, (4, 16))
    mask   = torch.ones(4, 16, dtype=torch.long)
    labels = torch.tensor([1, 0, 1, 0], dtype=torch.long)

    def ok(n: int, msg: str) -> None:
        nonlocal passed; passed += 1
        print(f"  [T{n:02d}][OK] {msg}")

    def fail(n: int, msg: str, err: Exception) -> None:
        nonlocal failed; failed += 1
        print(f"  [T{n:02d}][!!] {msg}")
        print(f"         Erreur : {err}")

    # ── T01 — ModelError ────────────────────────────────────────────────────
    try:
        err = ModelError("message test rnn_attention", hint="conseil test")
        assert "message test rnn_attention" in str(err)
        ok(1, "ModelError héritée — message + hint correct")
    except Exception as e:
        fail(1, "ModelError héritée", e)

    # ── T02 — __init__ : vocab_type=ngram + BiGRU + MHA ─────────────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg)
        assert model.needs_fit is False,              "needs_fit devrait être False"
        assert model._is_fitted is False,             "_is_fitted devrait être False"
        assert model.get_vocab_size() == 200,         f"vocab_size ≠ 200"
        assert model.emb_dim == 32,                   f"emb_dim={model.emb_dim} ≠ 32"
        assert model.hidden_dim == 32,                f"hidden_dim={model.hidden_dim} ≠ 32"
        assert model.vocab_type == "ngram",           f"vocab_type ≠ 'ngram'"
        assert model.num_heads == 4,                  f"num_heads={model.num_heads} ≠ 4"
        assert model._attn_dim == 64,                 f"_attn_dim={model._attn_dim} ≠ 64"
        assert isinstance(model.gru, nn.GRU),         "gru n'est pas nn.GRU"
        assert model.gru.bidirectional,               "gru.bidirectional devrait être True"
        assert isinstance(model.attention, nn.MultiheadAttention), \
            "attention n'est pas nn.MultiheadAttention"
        ok(2, "BiGRU bidirectionnel + MHA(num_heads=4) — MIT L1 QKV attention")
    except Exception as e:
        fail(2, "__init__ BiGRU + MHA", e)

    # ── T03 — encode() → shape [batch, hidden_dim] ──────────────────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a[:2], mask[:2])
        assert out.shape == (2, 32), f"Shape {tuple(out.shape)} ≠ (2, 32)"
        ok(3, f"encode() → Tensor{list(out.shape)} [batch, hidden_dim] — MIT L2 BPTT+Attention")
    except Exception as e:
        fail(3, "encode() shape", e)

    # ── T04 — encode() L2-normalisé → normes ≈ 1.0 [R01] ───────────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a[:2], mask[:2])
        norms = out.norm(p=2, dim=1)
        assert torch.allclose(norms, torch.ones(2), atol=1e-5), \
            f"Normes ≠ 1.0 : {norms.tolist()}"
        ok(4, f"encode() L2-normalisé — norms≈1.0 — [R01] metric learning")
    except Exception as e:
        fail(4, "encode() L2-normalisé [R01]", e)

    # ── T05 — forward() → score ∈ [0,1] ────────────────────────────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score = model(ids_a[:2], mask[:2], ids_b[:2], mask[:2])
        assert score.shape == (2,),               f"Shape score {score.shape} ≠ (2,)"
        assert score.min().item() >= 0.0 - 1e-6, f"score < 0"
        assert score.max().item() <= 1.0 + 1e-6, f"score > 1"
        ok(5, f"forward() → score ∈ [0,1] : {[f'{s:.4f}' for s in score.tolist()]} — MIT L2")
    except Exception as e:
        fail(5, "forward() score [0,1]", e)

    # ── T06 — forward() identiques → score ≈ 1.0 [R02] ─────────────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score = model(ids_a[:2], mask[:2], ids_a[:2], mask[:2])
        assert score.min().item() >= 0.99, \
            f"Score identique < 0.99 : {score.min().item():.6f}"
        ok(6, f"forward() identiques → score≈1.0 : {[f'{s:.4f}' for s in score.tolist()]} — [R02]")
    except Exception as e:
        fail(6, "forward() identiques → 1.0", e)

    # ── T07 — forward() same > diff ─────────────────────────────────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score_same = model(ids_a[:2], mask[:2], ids_a[:2], mask[:2])
            score_diff = model(ids_a[:2], mask[:2], ids_b[:2], mask[:2])
        assert score_same.mean().item() > score_diff.mean().item(), \
            f"same={score_same.mean():.4f} ≤ diff={score_diff.mean():.4f}"
        ok(7, f"same={score_same.mean():.4f} > diff={score_diff.mean():.4f} — MIT L1 discriminant")
    except Exception as e:
        fail(7, "forward() discriminant same > diff", e)

    # ── T08 — encode() mask=None → pas de crash [R06] ───────────────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a[:2], mask=None)
        assert out.shape == (2, 32), f"Shape {tuple(out.shape)} ≠ (2, 32)"
        assert not torch.isnan(out).any(), "NaN détecté avec mask=None"
        ok(8, f"encode(mask=None) → shape{list(out.shape)}, zéro NaN — [R06] guard")
    except Exception as e:
        fail(8, "encode() mask=None", e)

    # ── T09 — key_padding_mask : PAD ignoré dans l'attention ─────────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg)
        model.eval()
        # Séquence avec PAD à partir de la position 8
        mask_partial = torch.zeros(2, 16, dtype=torch.long)
        mask_partial[:, :8] = 1
        mask_full = torch.ones(2, 16, dtype=torch.long)
        with torch.no_grad():
            out_partial = model.encode(ids_a[:2], mask_partial)
            out_full    = model.encode(ids_a[:2], mask_full)
        # Les deux doivent être différents (attention sur tokens différents)
        assert not torch.allclose(out_partial, out_full, atol=1e-4), \
            "encode(mask_partial) == encode(mask_full) — key_padding_mask non appliqué"
        assert not torch.isnan(out_partial).any(), "NaN avec mask partiel"
        ok(9, "key_padding_mask : encode partiel ≠ complet — MIT L2 attention PAD guard")
    except Exception as e:
        fail(9, "key_padding_mask PAD mask", e)

    # ── T10 — MHA : attn_dim = hidden×2, num_heads=4, head_dim=16 ────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg)
        assert model.attention.embed_dim == 64, \
            f"MHA embed_dim={model.attention.embed_dim} ≠ 64 (hidden×2)"
        assert model.attention.num_heads == 4, \
            f"MHA num_heads={model.attention.num_heads} ≠ 4"
        # head_dim = embed_dim / num_heads = 64/4 = 16
        head_dim = model.attention.embed_dim // model.attention.num_heads
        assert head_dim == 16, f"head_dim={head_dim} ≠ 16"
        # LayerNorm post-attention
        assert model.attn_norm.normalized_shape == (64,), \
            f"LayerNorm shape {model.attn_norm.normalized_shape} ≠ (64,)"
        ok(10, f"MHA embed_dim=64, num_heads=4, head_dim=16, LayerNorm(64) — MIT L2 attention")
    except Exception as e:
        fail(10, "MHA config embed_dim + num_heads + head_dim", e)

    # ── T11 — BiGRU output shape [batch, seq_len, hidden×2] ─────────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg)
        model.eval()
        x = model.embedding(ids_a[:2])     # [2, 16, 32]
        with torch.no_grad():
            gru_out, _ = model.gru(x)      # [2, 16, 64]
        assert gru_out.shape == (2, 16, 64), \
            f"BiGRU output {tuple(gru_out.shape)} ≠ (2, 16, 64=32×2)"
        # proj doit accepter hidden×2 = 64
        assert model.proj.in_features  == 64, f"proj.in_features={model.proj.in_features} ≠ 64"
        assert model.proj.out_features == 32, f"proj.out_features={model.proj.out_features} ≠ 32"
        ok(11, f"BiGRU output{list(gru_out.shape)} [batch,seq,hidden×2] — proj(64→32) — MIT L1")
    except Exception as e:
        fail(11, "BiGRU output shape", e)

    # ── T12 — reset_parameters(42) → _is_fitted=False [R03] ─────────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg)
        model._is_fitted = True
        model.reset_parameters(42)
        assert model._is_fitted is False, "_is_fitted devrait être False après reset"
        ok(12, "reset_parameters(42) → _is_fitted=False — [R03] Optuna reproductibilité")
    except Exception as e:
        fail(12, "reset_parameters → _is_fitted=False", e)

    # ── T13 — reset_parameters(42) × 2 → mêmes poids GRU ───────────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg)
        model.reset_parameters(42)
        w1 = model.gru.weight_ih_l0.data.clone()
        model.reset_parameters(42)
        w2 = model.gru.weight_ih_l0.data.clone()
        assert torch.allclose(w1, w2), \
            "weight_ih_l0 différents après même seed — non reproductible"
        ok(13, "reset_parameters(42) × 2 → poids GRU[0] identiques — MIT L1 seed=42")
    except Exception as e:
        fail(13, "reproductibilité seed=42 GRU", e)

    # ── T14 — hnm_loss() — Hard Negative Mining [MIT L2] ────────────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg)
        model.train()  # dropout actif (ici 0.0 mais comportement train)
        loss = model.hnm_loss(ids_a, mask, labels)
        assert isinstance(loss, torch.Tensor),     "hnm_loss ne retourne pas un Tensor"
        assert loss.shape == (),                   f"hnm_loss shape {loss.shape} ≠ scalar"
        assert loss.item() >= 0.0,                 f"hnm_loss < 0 : {loss.item()}"
        assert loss.requires_grad,                 "hnm_loss sans requires_grad"
        # Vérifier que backward() fonctionne
        loss.backward()
        ok(14, f"hnm_loss()={loss.item():.6f} scalar≥0, backward() OK — MIT L2 HNM")
    except Exception as e:
        fail(14, "hnm_loss() Hard Negative Mining", e)

    # ── T15 — get_model_info() + from_config() ───────────────────────────────
    try:
        model = RNNAttentionEncoder.from_config(cfg, "rnn_attention")
        assert isinstance(model, RNNAttentionEncoder), \
            "from_config ne retourne pas RNNAttentionEncoder"
        info = model.get_model_info()
        required_keys = [
            "model_name", "hidden_dim", "emb_dim", "dropout",
            "vocab_type", "n_params", "needs_fit", "is_fitted",
            "num_layers", "num_heads", "attn_dim", "bidirectional",
            "rnn_type", "vocab_size", "mit_l1", "mit_l2",
        ]
        for key in required_keys:
            assert key in info, f"Clé '{key}' absente de get_model_info()"
        assert info["model_name"]    == "rnn_attention"
        assert info["vocab_type"]    == "ngram"
        assert info["bidirectional"] is True
        assert info["rnn_type"]      == "bigru"
        assert info["num_heads"]     == 4
        assert info["attn_dim"]      == 64
        n_p = info["n_params"]
        ok(15, f"get_model_info() {len(info)} clés — {n_p:,} params — from_config() OK")
    except Exception as e:
        fail(15, "get_model_info() + from_config()", e)

    # ── Bilan ──────────────────────────────────────────────────────────────
    print(_sep('─'))
    total = passed + failed
    if failed == 0:
        print(f"  ✅  {passed}/{total} tests passés — rnn_attention.py validé Phase B")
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
    """Lance l'entraînement complet via core/trainer.py."""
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
    print(f"  ENTRAÎNEMENT rnn_attention — {dataset_name.upper()}")
    print(f"  Config : {yaml_path}")
    print(f"  MIT L1 : BiGRU + MultiheadAttention (num_heads=4) + N-grammes emb_dim=128")
    print(f"  MIT L2 : Self-Attention (Q=K=V), HNM, BPTT, PAD key_padding_mask")
    print(_sep())

    t0 = time.time()
    try:
        cfg     = Config(dataset_name)
        results = run_rnn_attention(cfg, yaml_path)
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
    """Optuna HPO → entraînement tuned."""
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
    print(f"  OPTUNA HPO — rnn_attention — {dataset_name.upper()}")
    print(_sep())

    try:
        cfg     = Config(dataset_name)
        tracker = Tracker(cfg, "rnn_attention", mode="tuned")
        tuner   = Tuner(cfg, tracker, yaml_path, mode="tuned")
        best_params = tuner.run(build_model, "rnn_attention")

        if best_params:
            print("\n  Best params :")
            for strategy, params in best_params.items():
                print(f"    {strategy}: {params}")

        cfg_tuned = Config(dataset_name)
        if best_params:
            for _, params in best_params.items():
                if params:
                    tuner._apply_best_params(params, "rnn_attention", cfg_tuned)

        results = run_rnn_attention(cfg_tuned, yaml_path, mode="tuned")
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
    """Holdout dblp_acm — delta MIT L2 cross-domain."""
    has_normal = _has_mode("amazon_google", "normal")
    has_tuned  = _has_mode("amazon_google", "tuned")

    print()
    print(_sep())
    print("  HOLDOUT dblp_acm — rnn_attention — MIT L2 Cross-Domain")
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
            res_n = run_rnn_attention(cfg_n, "config/dblp_acm.yaml", mode="normal")
            _print_results_table(res_n, "dblp_acm (normal)", targets)
            if ref_normal > 0:
                best_n = max(
                    (v.get("composite", 0.0) for v in res_n.values() if isinstance(v, dict)),
                    default=0.0)
                _print_delta(ref_normal, best_n)

        if has_tuned:
            cfg_t = Config("dblp_acm")
            res_t = run_rnn_attention(cfg_t, "config/dblp_acm.yaml", mode="tuned")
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
    [7] Séquence complète dans l'ordre canonique CLAUDE.md :

        restaurants normal → restaurants tuned →
        amazon_google normal → amazon_google tuned →
        dblp_acm holdout (normal, vocab source)

    dblp_acm reste en NORMAL uniquement (P22).
    """
    print()
    print(_sep())
    print(f"  ▶  SÉQUENCE COMPLÈTE rnn_attention  ·  device={_device_label()}")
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
    print(f"  ✅  SÉQUENCE rnn_attention terminée  ·  MLflow → mlruns/{_device_label()}")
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
        print("  MENU — rnn_attention [24/27]")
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
            print("  → BiGRU+Attention améliore-t-il vs ngram_rnn (GRU seul) ?")
            print("  → HNM réduit-il l'OVERFIT ? Status GOOD ? Delta > -0.05 ?")
            print()
            print("  Si OK → Phase E :")
            print("  git add models/rnn_attention.py")
            print('  git commit -m "feat models/rnn_attention.py [24/27] — BiGRU+Attention FINAL"')
            print("  → Prochain : models/char_transformer.py [25/27]")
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
