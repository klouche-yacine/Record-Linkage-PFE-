# ==============================================================================
#  Fichier    : models/char_transformer.py
#  Rôle       : Encodeur CharTransformer — Siamese Network [25/27]
#               TransformerEncoder (Pre-LN) + PositionalEncoding sinusoïdale
#               + learnable CLS token pooling + Hard Negative Mining (HNM).
#               Le modèle le plus expressif du projet — MIT L2 ★★★★★.
#  Dépend de  : models/base.py     — SiameseBase, ModelError
#               core/config.py     — Config (lecture YAML)
#               core/trainer.py    — Trainer (boucle epoch + tracker)
#               core/dataset.py    — DatasetLoader
#               core/tracker.py    — MLflow + logs
#               core/evaluator.py  — métriques 30 clés
#  Utilisé par: core/trainer.py, models/__init__.py, main.py
#  MIT L1     : Transformer (attention multi-têtes), Embedding char emb_dim=128
#               Positional Encoding (sin/cos), CLS token (BERT-style)
#               BOS=2/EOS=3 (préprocesseur), Dropout, Xavier init, seed=42
#  MIT L2     : Self-Attention QKV + Multi-Head (num_heads=4) — attention globale
#               src_key_padding_mask — PAD ignoré dans l'attention [R06]
#               CLS token pool — représentation globale de la séquence
#               Hard Negative Mining (HNM) — triplet avec négatif le plus dur
#               BOS/EOS : délimiteurs de séquence (PAD_IDX=0, BOS_IDX=2, EOS_IDX=3)
#               F.normalize(p=2, dim=1) — metric learning hypersphère [R01]
#               Siamese poids partagés — forward() SiameseBase (cosine+1)/2
#               Cross-domain holdout dblp_acm, delta généralisation
#  STATUT     : ✅ Phase B — FINAL v1.0
# ==============================================================================

import os
import sys
import math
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

# MIT L2 — Constantes spéciales — ordre FIXE (spécification projet)
PAD_IDX = 0
UNK_IDX = 1
BOS_IDX = 2
EOS_IDX = 3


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
#  SINUSOIDAL POSITIONAL ENCODING — Vaswani et al. (2017)
# ==============================================================================

class SinusoidalPositionalEncoding(nn.Module):
    """
    Encodage positionnel sinusoïdal fixe — Vaswani et al. (2017).

    MIT L2 — Positional Encoding :
      Le Transformer n'a pas de notion intrinsèque d'ordre des tokens.
      PE encode la position de chaque token via des fonctions sin/cos
      à différentes fréquences → le modèle apprend les relations positionnelles.

      PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
      PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Propriétés clés :
      - Fixe (register_buffer, pas de paramètre appris)
      - Généralise à des longueurs non vues à l'entraînement
      - PE(pos+k) peut s'exprimer linéairement via PE(pos) → relative pos
    """

    def __init__(self, d_model: int, max_len: int = 260, dropout: float = 0.1):
        nn.Module.__init__(self)
        self.dropout = nn.Dropout(p=dropout)

        # Calcul de la matrice PE [max_len, d_model]
        pe = torch.zeros(max_len, d_model)
        position  = torch.arange(0, max_len).unsqueeze(1).float()       # [max_len, 1]
        div_term  = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )                                                                  # [d_model/2]

        pe[:, 0::2] = torch.sin(position * div_term)   # dimensions paires
        pe[:, 1::2] = torch.cos(position * div_term)   # dimensions impaires

        pe = pe.unsqueeze(0)    # [1, max_len, d_model] pour broadcast batch
        # register_buffer : sauvegardé dans state_dict mais pas un nn.Parameter
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Ajoute PE à x.

        Args:
            x : [batch, seq_len, d_model]
        Returns:
            [batch, seq_len, d_model] + PE(0..seq_len-1)
        """
        x = x + self.pe[:, : x.size(1), :]   # broadcast sur batch
        return self.dropout(x)


# ==============================================================================
#  CLASSE PRINCIPALE — CharTransformerEncoder
# ==============================================================================

class CharTransformerEncoder(SiameseBase):
    """
    Encodeur Transformer sur caractères avec CLS pooling et HNM.

    MIT L2 — Transformer Self-Attention :
      Chaque token calcule son attention sur TOUS les autres tokens.
      Multi-head (num_heads=4) : 4 projections parallèles → diversité des
      patterns d'attention (syntaxique, sémantique, positionnels...).
      Pre-LN (norm_first=True) : LayerNorm avant attention → entraînement stable.
      src_key_padding_mask : tokens PAD masqués → n'influencent pas l'attention.

    MIT L2 — CLS Token Pooling (BERT-style) :
      Un token [CLS] learnable est prépendu à chaque séquence.
      Après le Transformer, le vecteur CLS agrège l'information globale.
      C'est la représentation de TOUTE la séquence → embedding Siamese.
      La position 0 est toujours non-masquée (CLS reçoit toute l'attention).

    MIT L2 — BOS/EOS :
      PAD=0, UNK=1, BOS=2, EOS=3 — ordre FIXE (spécification projet).
      Le préprocesseur ajoute BOS en début et EOS en fin de séquence.
      Le Transformer peut ainsi distinguer début et fin de record.

    MIT L2 — Hard Negative Mining (HNM) :
      hnm_loss() — triplet avec hard positive + hard negative intra-batch.
      Sélectionne les exemples les plus informatifs pour l'apprentissage.

    UNIQUE : emb_dim = hidden_dim = 128
      Contrairement aux autres modèles (char: emb_dim=64, ngram: emb_dim=128),
      ici emb_dim=hidden_dim=128 car le Transformer opère dans un espace unique.
      Il n'y a pas de réduction dimensionnelle : la séquence entière est encodée
      dans un espace de dimension 128 du début à la fin.

    Pipeline encode() :
      ids   [batch, max_len_char]    LongTensor
        → Embedding(char_vocab_size, 128, padding_idx=0) [batch, seq, 128]
        → SinusoidalPositionalEncoding                    [batch, seq, 128]
        → cat([CLS, x], dim=1)                            [batch, 1+seq, 128]
        → TransformerEncoder(src_key_padding_mask)        [batch, 1+seq, 128]
        → CLS pool : out[:, 0, :]                         [batch, 128]
        → Linear(128, 128) + ReLU + Dropout               [batch, 128]
        → F.normalize(p=2, dim=1)                         [batch, 128]  [R01]

    forward() NON overridé — SiameseBase.forward() [R02] :
        score = (cosine + 1) / 2 ∈ [0, 1]
    """

    def __init__(self, config, model_name: str = "char_transformer"):
        # nn.Module.__init__() direct — permet raw dict en config pour les tests
        nn.Module.__init__(self)

        # ── Attributs SiameseBase standard ───────────────────────────────────
        self.model_name   = model_name
        self._config      = config

        # UNIQUE : emb_dim = hidden_dim = 128
        self.hidden_dim   = int(_cfg_train(config, model_name, "hidden_dim",       128))
        self.emb_dim      = int(_cfg_train(config, model_name, "emb_dim",          128))
        self.dropout_rate = float(_cfg_train(config, model_name, "dropout",        0.3))
        self.vocab_type   = str(_cfg_train(config, model_name, "vocab_type",      "char"))

        self._is_fitted = False
        self.needs_fit  = False

        # ── Attributs spécifiques CharTransformer ─────────────────────────────
        self.num_layers      = int(_cfg_train(config, model_name, "num_layers",      2))
        self.num_heads       = int(_cfg_train(config, model_name, "num_heads",       4))
        self.dim_feedforward = int(_cfg_train(config, model_name, "dim_feedforward", 256))

        # Vérification num_heads divise emb_dim
        if self.emb_dim % self.num_heads != 0:
            raise ModelError(
                f"emb_dim={self.emb_dim} doit être divisible par num_heads={self.num_heads}",
                hint=f"Choisir num_heads ∈ {[h for h in [1,2,4,8] if self.emb_dim % h == 0]}"
            )

        # ── Embedding char — R04 : padding_idx=0 ─────────────────────────────
        # MIT L2 — PAD=0 → gradient nul sur tokens PAD
        # MIT L1 — char : emb_dim=128=hidden_dim (unique)
        vocab_size = int(_cfg_prep(config, "char_vocab_size", 100))
        self.embedding = nn.Embedding(vocab_size, self.emb_dim, padding_idx=0)

        # ── Sinusoidal Positional Encoding — Vaswani 2017 ────────────────────
        # MIT L2 — PE : encode l'ordre des tokens (sin/cos à fréquences variées)
        # max_len + 4 : +1 pour CLS, +1 buffer, +2 pour BOS/EOS éventuels
        max_len = int(_cfg_prep(config, "max_len_char", 128))
        self._max_len = max_len
        pe_dropout = self.dropout_rate * 0.3   # dropout léger sur PE
        self.pos_enc = SinusoidalPositionalEncoding(
            d_model = self.emb_dim,
            max_len = max_len + 4,
            dropout = pe_dropout,
        )

        # ── Learnable CLS token — BERT-style ─────────────────────────────────
        # MIT L2 — CLS pooling : agrège l'information globale de la séquence
        # Initialisé à zéro, appris pendant l'entraînement
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.emb_dim))

        # ── TransformerEncoder — Pre-LN (norm_first=True) ────────────────────
        # MIT L2 — Self-Attention : contexte global (O(n²) tokens)
        # Pre-LN : LayerNorm AVANT attention → gradients plus stables
        # batch_first=True : [batch, seq, emb_dim] (cohérent avec le reste)
        attn_dropout = self.dropout_rate * 0.5
        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = self.emb_dim,
            nhead           = self.num_heads,
            dim_feedforward = self.dim_feedforward,
            dropout         = attn_dropout,
            batch_first     = True,
            norm_first      = True,    # Pre-LN : plus stable à l'entraînement
        )
        # Final LayerNorm après toutes les couches
        final_norm = nn.LayerNorm(self.emb_dim)
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers           = self.num_layers,
            norm                 = final_norm,
            enable_nested_tensor = False,   # Pre-LN incompatible avec nested tensors
        )

        # ── Projection CLS → hidden_dim ──────────────────────────────────────
        # emb_dim = hidden_dim = 128 → Linear(128, 128)
        # Utile pour apprendre une transformation finale de l'espace CLS
        self.proj = nn.Linear(self.emb_dim, self.hidden_dim)

        # ── Dropout final ─────────────────────────────────────────────────────
        self.dropout_layer = nn.Dropout(self.dropout_rate)

        # ── Init weights ─────────────────────────────────────────────────────
        self._init_weights()
        self.to(device)

    # ==========================================================================
    #  INIT WEIGHTS
    # ==========================================================================

    def _init_weights(self) -> None:
        """
        Initialisation pour Transformer.

        MIT L1 — Init Transformer :
          CLS token    : zéros — appris pendant l'entraînement
          Embedding    : défaut PyTorch (uniforme)
          Transformer  : PyTorch défaut (Xavier-like pour MHA + Linear)
          proj Linear  : Xavier Normal
          pos_enc      : PE sinusoïdale fixe (register_buffer, pas de param)
        """
        # CLS token : zéros
        nn.init.zeros_(self.cls_token)

        # proj : Xavier Normal
        nn.init.xavier_normal_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    # ==========================================================================
    #  encode() — [R01] OBLIGATOIRE
    # ==========================================================================

    def encode(self, ids: torch.Tensor,
               mask: torch.Tensor = None) -> torch.Tensor:
        """
        Encode un batch de séquences char → embedding L2-normalisé.

        MIT L2 — Self-Attention (Transformer) :
          Chaque token peut attendre sur TOUS les autres en O(n²).
          Multi-head permet de capter différents types de relations.
          Pre-LN (norm_first=True) stabilise le gradient sur les couches profondes.

        MIT L2 — CLS Pooling :
          Le token CLS est un vecteur appris prépendu à la séquence.
          Après le Transformer, CLS a accès (via attention) à toute la séquence.
          out[:, 0, :] est la représentation globale → embedding Siamese.

        MIT L2 — BOS/EOS :
          Le préprocesseur encode : [BOS=2, char_1, ..., char_n, EOS=3, PAD, ...]
          Le Transformer traite BOS et EOS comme des tokens normaux.
          CLS est prépendu par le MODÈLE (avant BOS) → position absolue 0.

        MIT L2 — src_key_padding_mask :
          True = token ignoré dans l'attention (PAD).
          CLS est toujours visible (position 0 → always False).

        Args:
            ids  : [batch, seq_len] LongTensor — char_ids (0=PAD, 2=BOS, 3=EOS, ...)
            mask : [batch, seq_len] LongTensor — 1=token réel, 0=PAD (optionnel)
        Returns:
            [batch, hidden_dim] FloatTensor L2-normalisé sur hypersphère [R01]
        """
        batch_size = ids.size(0)

        # ── Embedding char ────────────────────────────────────────────────────
        # MIT L1 — emb_dim=128=hidden_dim (unique dans le projet)
        x = self.embedding(ids)              # [batch, seq_len, emb_dim=128]

        # ── Positional Encoding sinusoïdale ───────────────────────────────────
        # MIT L2 — PE : encode l'ordre des tokens
        x = self.pos_enc(x)                  # [batch, seq_len, emb_dim]

        # ── Prepend CLS token ─────────────────────────────────────────────────
        # MIT L2 — CLS : token appris, représentation globale de la séquence
        cls = self.cls_token.expand(batch_size, -1, -1)  # [batch, 1, emb_dim]
        x   = torch.cat([cls, x], dim=1)     # [batch, 1+seq_len, emb_dim]

        # ── src_key_padding_mask — PAD ignoré ────────────────────────────────
        # MIT L2 — [R06] : True = position ignorée dans l'attention
        src_key_padding_mask = None
        if mask is not None:
            # CLS à la position 0 → toujours non-masqué (False)
            cls_mask = torch.ones(batch_size, 1, dtype=torch.long,
                                   device=ids.device)               # [batch, 1]
            mask_with_cls = torch.cat([cls_mask, mask], dim=1)      # [batch, 1+seq_len]
            src_key_padding_mask = (mask_with_cls == 0)             # True=PAD

        # ── TransformerEncoder ────────────────────────────────────────────────
        # MIT L2 — Self-Attention : chaque token lit le contexte global
        out = self.transformer(
            x,
            src_key_padding_mask = src_key_padding_mask,
        )                                    # [batch, 1+seq_len, emb_dim]

        # ── CLS Pooling : position 0 ──────────────────────────────────────────
        # MIT L2 — CLS agrège via attention toute l'information de la séquence
        cls_out = out[:, 0, :]               # [batch, emb_dim=128]

        # ── Projection ───────────────────────────────────────────────────────
        proj = self.proj(cls_out)            # [batch, hidden_dim=128]
        proj = F.relu(proj)
        proj = self.dropout_layer(proj)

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
        return F.normalize(proj, p=2, dim=1)   # [batch, hidden_dim=128]

    # NOTE : forward() NON overridé — SiameseBase.forward() utilisé [R02]
    # MIT L2 — score = (cosine + 1) / 2 ∈ [0, 1]

    # ==========================================================================
    #  hnm_loss() — Hard Negative Mining [MIT L2]
    # ==========================================================================

    def hnm_loss(self, ids: torch.Tensor, mask: torch.Tensor,
                 labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
        """
        Hard Negative Mining — triplet loss avec le négatif le plus difficile.

        MIT L2 — HNM :
          Pour chaque ancre, sélectionne :
            - hard positive  : positif le plus LOIN (distance cosine max)
            - hard negative  : négatif le plus PROCHE (distance cosine min)
          Triplet : L = max(0, d_pos - d_neg + margin)
          Plus informatif que des triplets aléatoires → convergence plus rapide.

        Active Learning :
          Analogue à l'active learning : sélectionne les exemples les plus
          difficiles (near-misses) pour maximiser l'information de chaque batch.

        R02 compliance :
          Méthode séparée — appelée en externe par trainer si configuré.

        Args:
            ids    : [batch, seq_len] LongTensor — char_ids
            mask   : [batch, seq_len] LongTensor — 1=token, 0=PAD
            labels : [batch] LongTensor — 0=négatif, 1=positif
            margin : float — marge triplet (défaut 0.3)
        Returns:
            Scalar FloatTensor — mean HNM triplet loss
        """
        embs = self.encode(ids, mask)          # [batch, hidden_dim]

        # Matrice de similarité cosine (embeddings déjà L2-normalisés)
        sim_matrix  = torch.mm(embs, embs.t()) # [batch, batch]
        dist_matrix = 1.0 - sim_matrix         # distance cosine

        losses = []
        for i in range(labels.size(0)):
            pos_mask = (labels == labels[i])
            neg_mask = ~pos_mask
            pos_mask[i] = False                # exclure soi-même

            if pos_mask.sum() == 0 or neg_mask.sum() == 0:
                continue

            d_pos = dist_matrix[i][pos_mask].max()   # hard positive
            d_neg = dist_matrix[i][neg_mask].min()   # hard negative
            losses.append(F.relu(d_pos - d_neg + margin))

        if not losses:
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
          Embedding + CLS + Transformer layers + proj réinitialisés.
          PE sinusoïdale : buffer fixe — pas besoin de reset.
        """
        torch.manual_seed(seed)

        # Embedding
        self.embedding.reset_parameters()

        # CLS token → zéros
        nn.init.zeros_(self.cls_token)

        # Transformer layers
        for layer in self.transformer.layers:
            # MHA
            layer.self_attn._reset_parameters()
            # Feedforward
            nn.init.xavier_uniform_(layer.linear1.weight)
            nn.init.zeros_(layer.linear1.bias)
            nn.init.xavier_uniform_(layer.linear2.weight)
            nn.init.zeros_(layer.linear2.bias)
            # LayerNorms
            nn.init.ones_(layer.norm1.weight)
            nn.init.zeros_(layer.norm1.bias)
            nn.init.ones_(layer.norm2.weight)
            nn.init.zeros_(layer.norm2.bias)

        # Final LayerNorm
        if self.transformer.norm is not None:
            nn.init.ones_(self.transformer.norm.weight)
            nn.init.zeros_(self.transformer.norm.bias)

        # proj Linear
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
            "model_name":      self.model_name,
            "hidden_dim":      self.hidden_dim,
            "emb_dim":         self.emb_dim,
            "dropout":         self.dropout_rate,
            "vocab_type":      self.vocab_type,
            "n_params":        self.count_parameters(),
            "needs_fit":       self.needs_fit,
            "is_fitted":       self._is_fitted,
            "num_layers":      self.num_layers,
            "num_heads":       self.num_heads,
            "dim_feedforward": self.dim_feedforward,
            "head_dim":        self.emb_dim // self.num_heads,
            "vocab_size":      self.embedding.num_embeddings,
            "mit_l1": (
                "Transformer (Pre-LN), SinusoidalPositionalEncoding, "
                "CLS learnable, BOS=2/EOS=3, char emb_dim=hidden=128"
            ),
            "mit_l2": (
                "Self-Attention QKV (num_heads=4), src_key_padding_mask PAD, "
                "CLS pool, HNM hnm_loss(), L2-normalize [R01], score=(cosine+1)/2 [R02]"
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
        return int(_cfg_prep(self._config, "max_len_char", 128))

    def get_pad_idx(self) -> int:
        return PAD_IDX

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ==========================================================================
    #  Factory
    # ==========================================================================

    @classmethod
    def from_config(cls, config,
                    model_name: str = "char_transformer") -> "CharTransformerEncoder":
        """Factory — crée un CharTransformerEncoder depuis un Config ou dict brut."""
        return cls(config, model_name)


# ==============================================================================
#  MODULE-LEVEL FUNCTIONS — appelées par Trainer et main.py
# ==============================================================================

def build_model(config) -> CharTransformerEncoder:
    """Factory function appelée par Trainer et MODEL_REGISTRY."""
    return CharTransformerEncoder.from_config(config, "char_transformer")


def run_char_transformer(config, yaml_path: str, mode: str = "normal") -> dict:
    """
    Lance l'entraînement complet via core/trainer.py.

    MIT L1 — TransformerEncoder (Pre-LN, num_heads=4, num_layers=2)
    MIT L2 — Self-Attention, CLS pool, HNM, PE sinusoïdale, BOS/EOS.
    CosineAnnealingWarmRestarts + warmup : essentiel pour les Transformers.

    Returns:
        dict { loss_name → dict métriques (30 clés evaluator) }
    """
    from core.trainer import Trainer
    trainer = Trainer(config, build_model, "char_transformer", yaml_path, mode=mode)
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
    print("  models/char_transformer.py [25/27] — Transformer Siamese ★★★★★")
    print("  Record Linkage — Yacine Nobicho — Université d'Oran 1")
    print(f"  {'─' * (_W - 2)}")
    print("  MIT L1 : Transformer Pre-LN, SinusoidalPE, CLS token, BOS/EOS")
    print("  MIT L2 : Self-Attention QKV, src_key_padding_mask, HNM, CLS pool")
    print(_sep())


def _print_results_table(results: dict, dataset_name: str,
                          targets: dict = None) -> None:
    print()
    print(_sep())
    print(f"  RÉSULTATS char_transformer — {dataset_name.upper()}")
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
    base = f"results/{dataset_name}/normal/char_transformer"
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
        Path(f"results/{dataset}/char_transformer/{mode}/{loss}/model.pt").exists()
        for loss in ["bce", "focal", "contrastive", "triplet"]
    )


def _best_composite_for_mode(dataset: str, mode: str) -> float:
    import json as _json
    best = 0.0
    for loss in ["bce", "focal", "contrastive", "triplet"]:
        mp = Path(f"results/{dataset}/char_transformer/{mode}/{loss}/metrics.json")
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
    print("  TESTS T01→T15 — MIT L1 + L2  (char_transformer)")
    print(_sep('─'))

    passed = 0
    failed = 0

    # Config minimale — emb_dim=hidden_dim=32 (tests), num_heads=4, dropout=0.0
    # 32 % 4 = 0 ✓,  head_dim = 8
    cfg = {
        "preprocessor": {
            "char_vocab_size": 50,
            "max_len_char":    16,
        },
        "models": {
            "char_transformer": {
                "training": {
                    "hidden_dim":      32,
                    "emb_dim":         32,
                    "dropout":         0.0,
                    "num_layers":      2,
                    "num_heads":       4,
                    "dim_feedforward": 64,
                    "vocab_type":      "char",
                }
            }
        },
    }

    ids_a  = torch.randint(1, 50, (4, 16))
    ids_b  = torch.randint(1, 50, (4, 16))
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
        err = ModelError("message test char_transformer", hint="conseil test")
        assert "message test char_transformer" in str(err)
        ok(1, "ModelError héritée — message + hint correct")
    except Exception as e:
        fail(1, "ModelError héritée", e)

    # ── T02 — __init__ : vocab_type=char + CLS + PE + Transformer ────────────
    try:
        model = CharTransformerEncoder.from_config(cfg)
        assert model.needs_fit is False,           "needs_fit devrait être False"
        assert model._is_fitted is False,          "_is_fitted devrait être False"
        assert model.get_vocab_size() == 50,       f"vocab_size ≠ 50"
        assert model.emb_dim == 32,                f"emb_dim={model.emb_dim} ≠ 32"
        assert model.hidden_dim == 32,             f"hidden_dim={model.hidden_dim} ≠ 32"
        assert model.emb_dim == model.hidden_dim,  "emb_dim ≠ hidden_dim (unique propriété)"
        assert model.vocab_type == "char",         f"vocab_type ≠ 'char'"
        assert model.num_heads == 4,               f"num_heads={model.num_heads} ≠ 4"
        assert model.num_layers == 2,              f"num_layers={model.num_layers} ≠ 2"
        assert isinstance(model.cls_token, nn.Parameter), "cls_token n'est pas nn.Parameter"
        assert model.cls_token.shape == (1, 1, 32),       f"cls_token shape ≠ (1,1,32)"
        assert isinstance(model.pos_enc, SinusoidalPositionalEncoding), \
            "pos_enc n'est pas SinusoidalPositionalEncoding"
        assert isinstance(model.transformer, nn.TransformerEncoder), \
            "transformer n'est pas nn.TransformerEncoder"
        ok(2, "CLS(1,1,32) + SinusoidalPE + TransformerEncoder — MIT L2 BERT-style CLS")
    except Exception as e:
        fail(2, "__init__ CLS + PE + Transformer", e)

    # ── T03 — encode() → shape [batch, hidden_dim] ──────────────────────────
    try:
        model = CharTransformerEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a[:2], mask[:2])
        assert out.shape == (2, 32), f"Shape {tuple(out.shape)} ≠ (2, 32)"
        ok(3, f"encode() → Tensor{list(out.shape)} [batch, hidden_dim] — MIT L2 Transformer")
    except Exception as e:
        fail(3, "encode() shape", e)

    # ── T04 — encode() L2-normalisé → normes ≈ 1.0 [R01] ───────────────────
    try:
        model = CharTransformerEncoder.from_config(cfg)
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
        model = CharTransformerEncoder.from_config(cfg)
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
        model = CharTransformerEncoder.from_config(cfg)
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
        model = CharTransformerEncoder.from_config(cfg)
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
        model = CharTransformerEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a[:2], mask=None)
        assert out.shape == (2, 32), f"Shape {tuple(out.shape)} ≠ (2, 32)"
        assert not torch.isnan(out).any(), "NaN détecté avec mask=None"
        ok(8, f"encode(mask=None) → shape{list(out.shape)}, zéro NaN — [R06] guard")
    except Exception as e:
        fail(8, "encode() mask=None", e)

    # ── T09 — src_key_padding_mask : PAD ignoré dans l'attention ─────────────
    try:
        model = CharTransformerEncoder.from_config(cfg)
        model.eval()
        mask_partial = torch.zeros(2, 16, dtype=torch.long)
        mask_partial[:, :8] = 1
        mask_full = torch.ones(2, 16, dtype=torch.long)
        with torch.no_grad():
            out_partial = model.encode(ids_a[:2], mask_partial)
            out_full    = model.encode(ids_a[:2], mask_full)
        assert not torch.allclose(out_partial, out_full, atol=1e-4), \
            "encode(mask_partial) == encode(mask_full) — src_key_padding_mask non appliqué"
        assert not torch.isnan(out_partial).any(), "NaN avec mask partiel"
        ok(9, "src_key_padding_mask : encode partiel ≠ complet — MIT L2 PAD ignoré")
    except Exception as e:
        fail(9, "src_key_padding_mask PAD masking", e)

    # ── T10 — Sinusoidal PE : positions différentes → valeurs différentes ─────
    try:
        model = CharTransformerEncoder.from_config(cfg)
        pe = model.pos_enc.pe  # [1, max_len, emb_dim]
        # PE(0) ≠ PE(1) ≠ PE(2) — positions différentes → encodages différents
        assert not torch.allclose(pe[0, 0, :], pe[0, 1, :], atol=1e-4), \
            "PE(0) == PE(1) — PE non fonctionnel"
        assert not torch.allclose(pe[0, 1, :], pe[0, 2, :], atol=1e-4), \
            "PE(1) == PE(2) — PE non fonctionnel"
        # PE est fixe (register_buffer, pas nn.Parameter)
        assert not isinstance(model.pos_enc.pe, nn.Parameter), \
            "PE ne devrait pas être nn.Parameter (doit être register_buffer)"
        # PE dimensions paires = sin, impaires = cos
        pe0 = pe[0, 0, :]
        assert not (pe0 == 0).all(), "PE(pos=0) est tout-zéros — PE non initialisé"
        ok(10, f"SinusoidalPE : PE(0)≠PE(1)≠PE(2), register_buffer — MIT L2 Vaswani 2017")
    except Exception as e:
        fail(10, "SinusoidalPE positions différentes", e)

    # ── T11 — CLS token : learnable, position 0, avec CLS dans mask ──────────
    try:
        model = CharTransformerEncoder.from_config(cfg)
        # CLS doit être un nn.Parameter (learnable)
        assert isinstance(model.cls_token, nn.Parameter), "cls_token n'est pas nn.Parameter"
        assert model.cls_token.requires_grad, "cls_token.requires_grad devrait être True"
        # CLS est prépendu → seq de longueur 1+seq_len en entrée du transformer
        model.eval()
        x = model.embedding(ids_a[:2])
        x = model.pos_enc(x)
        cls = model.cls_token.expand(2, -1, -1)
        x_with_cls = torch.cat([cls, x], dim=1)
        assert x_with_cls.shape == (2, 17, 32), \
            f"Séquence avec CLS : {tuple(x_with_cls.shape)} ≠ (2, 17, 32)"
        # proj : 32→32 (emb_dim=hidden_dim=32 dans tests)
        assert model.proj.in_features  == 32, f"proj.in_features={model.proj.in_features} ≠ 32"
        assert model.proj.out_features == 32, f"proj.out_features={model.proj.out_features} ≠ 32"
        ok(11, f"CLS learnable + prépend (1+16=17 tokens) + proj(32→32) — MIT L2 CLS pool")
    except Exception as e:
        fail(11, "CLS token learnable + prépend", e)

    # ── T12 — reset_parameters(42) → _is_fitted=False [R03] ─────────────────
    try:
        model = CharTransformerEncoder.from_config(cfg)
        model._is_fitted = True
        model.reset_parameters(42)
        assert model._is_fitted is False, "_is_fitted devrait être False après reset"
        ok(12, "reset_parameters(42) → _is_fitted=False — [R03] Optuna reproductibilité")
    except Exception as e:
        fail(12, "reset_parameters → _is_fitted=False", e)

    # ── T13 — reset_parameters(42) × 2 → mêmes poids proj ───────────────────
    try:
        model = CharTransformerEncoder.from_config(cfg)
        model.reset_parameters(42)
        w1 = model.proj.weight.data.clone()
        model.reset_parameters(42)
        w2 = model.proj.weight.data.clone()
        assert torch.allclose(w1, w2), \
            "proj.weight différents après même seed — non reproductible"
        # CLS doit être zéros après reset
        assert (model.cls_token == 0).all(), \
            "cls_token ≠ 0 après reset — devrait être réinitialisé à zéros"
        ok(13, "reset_parameters(42) × 2 → proj.weight identiques, cls=0 — MIT L1 seed=42")
    except Exception as e:
        fail(13, "reproductibilité seed=42 proj", e)

    # ── T14 — hnm_loss() — Hard Negative Mining [MIT L2] ────────────────────
    try:
        model = CharTransformerEncoder.from_config(cfg)
        model.train()
        loss = model.hnm_loss(ids_a, mask, labels)
        assert isinstance(loss, torch.Tensor),  "hnm_loss ne retourne pas un Tensor"
        assert loss.shape == (),                f"hnm_loss shape {loss.shape} ≠ scalar"
        assert loss.item() >= 0.0,              f"hnm_loss < 0 : {loss.item()}"
        assert loss.requires_grad,              "hnm_loss sans requires_grad"
        loss.backward()
        ok(14, f"hnm_loss()={loss.item():.6f} scalar≥0, backward() OK — MIT L2 HNM")
    except Exception as e:
        fail(14, "hnm_loss() Hard Negative Mining", e)

    # ── T15 — get_model_info() + from_config() ───────────────────────────────
    try:
        model = CharTransformerEncoder.from_config(cfg, "char_transformer")
        assert isinstance(model, CharTransformerEncoder), \
            "from_config ne retourne pas CharTransformerEncoder"
        info = model.get_model_info()
        required_keys = [
            "model_name", "hidden_dim", "emb_dim", "dropout",
            "vocab_type", "n_params", "needs_fit", "is_fitted",
            "num_layers", "num_heads", "dim_feedforward", "head_dim",
            "vocab_size", "mit_l1", "mit_l2",
        ]
        for key in required_keys:
            assert key in info, f"Clé '{key}' absente de get_model_info()"
        assert info["model_name"] == "char_transformer"
        assert info["vocab_type"] == "char"
        assert info["emb_dim"]    == info["hidden_dim"],  "emb_dim ≠ hidden_dim"
        assert info["num_heads"]  == 4
        assert info["head_dim"]   == 8   # 32/4 dans les tests
        n_p = info["n_params"]
        ok(15, f"get_model_info() {len(info)} clés — {n_p:,} params — from_config() OK")
    except Exception as e:
        fail(15, "get_model_info() + from_config()", e)

    # ── Bilan ──────────────────────────────────────────────────────────────
    print(_sep('─'))
    total = passed + failed
    if failed == 0:
        print(f"  ✅  {passed}/{total} tests passés — char_transformer.py validé Phase B")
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
    print(f"  ENTRAÎNEMENT char_transformer — {dataset_name.upper()}")
    print(f"  Config : {yaml_path}")
    print(f"  MIT L1 : Transformer Pre-LN (num_heads=4), SinusoidalPE, CLS token")
    print(f"  MIT L2 : Self-Attention, src_key_padding_mask, HNM, BOS/EOS")
    print(_sep())

    t0 = time.time()
    try:
        cfg     = Config(dataset_name)
        results = run_char_transformer(cfg, yaml_path)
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
    print(f"  OPTUNA HPO — char_transformer — {dataset_name.upper()}")
    print(_sep())

    try:
        cfg     = Config(dataset_name)
        tracker = Tracker(cfg, "char_transformer", mode="tuned")
        tuner   = Tuner(cfg, tracker, yaml_path, mode="tuned")
        best_params = tuner.run(build_model, "char_transformer")

        if best_params:
            print("\n  Best params :")
            for strategy, params in best_params.items():
                print(f"    {strategy}: {params}")

        cfg_tuned = Config(dataset_name)
        if best_params:
            for _, params in best_params.items():
                if params:
                    tuner._apply_best_params(params, "char_transformer", cfg_tuned)

        results = run_char_transformer(cfg_tuned, yaml_path, mode="tuned")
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
    print("  HOLDOUT dblp_acm — char_transformer — MIT L2 Cross-Domain")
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
            res_n = run_char_transformer(cfg_n, "config/dblp_acm.yaml", mode="normal")
            _print_results_table(res_n, "dblp_acm (normal)", targets)
            if ref_normal > 0:
                best_n = max(
                    (v.get("composite", 0.0) for v in res_n.values() if isinstance(v, dict)),
                    default=0.0)
                _print_delta(ref_normal, best_n)

        if has_tuned:
            cfg_t = Config("dblp_acm")
            res_t = run_char_transformer(cfg_t, "config/dblp_acm.yaml", mode="tuned")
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
    print(f"  ▶  SÉQUENCE COMPLÈTE char_transformer  ·  device={_device_label()}")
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
    print(f"  ✅  SÉQUENCE char_transformer terminée  ·  MLflow → mlruns/{_device_label()}")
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
        print("  MENU — char_transformer [25/27]")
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
            print("  → Transformer (★★★★★) améliore-t-il vs BiGRU+Attention [24] ?")
            print("  → CLS pool + HNM réduisent-ils l'OVERFIT ?")
            print("  → Status GOOD ? Delta > -0.05 ?")
            print()
            print("  Si OK → Phase E :")
            print("  git add models/char_transformer.py")
            print('  git commit -m "feat models/char_transformer.py [25/27] — FINAL"')
            print("  → Prochain : models/char_phonetic.py [26/27]")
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
