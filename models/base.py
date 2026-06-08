# ==============================================================================
#  Fichier   : models/base.py
#  Rôle      : SiameseBase — classe abstraite pour les 11 encodeurs
#              forward() + encode() + fit() + reset_parameters() + helpers
#              ZÉRO duplication — logique commune centralisée ici
#  Dépend de : core/config.py → Config
#              torch, torch.nn, abc
#  Utilisé   : models/*.py (11 encodeurs héritent de SiameseBase)
#              core/trainer.py → forward() / encode() / fit() / reset_parameters()
#  MIT L1    : Réseau neurones (nn.Module), Dropout partagé,
#              Initialisation reproductible (seed=42),
#              Binary Classification (score ∈ [0,1])
#  MIT L2    : Siamese Network (poids partagés encode A = encode B),
#              Metric Learning (L2-norm hypersphère, (cosine+1)/2),
#              PAD mask (_apply_mask + _mean_pool),
#              Embedding padding_idx=0 (PAD=0)
#  STATUT    : ✅ FINAL v1.0
#  CORRECTIONS : —
#
# ==============================================================================
#  INTERFACE OBLIGATOIRE POUR CHAQUE MODÈLE FILS
# ==============================================================================
#  1. super().__init__(config, model_name)   dans __init__
#  2. encode(ids, mask) → Tensor [batch, hidden_dim] L2-normalisé
#  3. F.normalize(emb, p=2, dim=1) à la fin de encode()
#  4. NE PAS override forward() — défini une fois ici pour tous
#  5. needs_fit = True → override fit() [TfidfModel uniquement]
#
# ==============================================================================
#  SCORE FINAL
# ==============================================================================
#  emb_a, emb_b L2-normalisés → cosine ∈ [-1,1]
#  score = (cosine + 1) / 2   → ∈ [0,1] sans saturation, gradient=0.5
#  score ≥ 0.8 → DUPLICATE / score < 0.8 → NON-DUPLICATE
#
# ==============================================================================
#  emb_dim vs hidden_dim
# ==============================================================================
#  emb_dim   : taille vecteurs embedding entrée (default 64 char, 128 ngram)
#  hidden_dim: taille sortie encode() = espace siamois (default 128)
#  CNN/LSTM  : emb_dim → couches → projection → hidden_dim
#
# ==============================================================================
#  CAS SPÉCIAUX
# ==============================================================================
#  tfidf          : needs_fit=True, fit() obligatoire, vocab_type="text"
#  char_phonetic  : vocab_type="char", fit()=no-op, features déterministes
#  char_bilstm    : use_rdrop=True, grad_accum=4 → géré par trainer
#  ngram_bilstm   : use_rdrop=True, grad_accum=4 → géré par trainer
#  char_transformer: BOS/EOS → get_max_len() retourne max_len+2
#
# ==============================================================================
#  RÈGLES ABSOLUES
# ==============================================================================
#  [R01] encode() DOIT retourner F.normalize(emb, p=2, dim=1)
#  [R02] forward() JAMAIS overridé dans les fils
#  [R03] reset_parameters(42) → _is_fitted = False
#  [R04] PAD=0 → padding_idx=0 dans Embedding
#  [R05] zéro valeur en dur → config.get()
#  [R06] _mean_pool → guard division zéro + mask=None
#  [R07] needs_fit=True → ModelError si encode() appelé sans fit()
# ==============================================================================
#
# ==============================================================================
#  ÉTAPES INTERNES
# ==============================================================================
#  [ÉTAPE 0] __init__(config, model_name)
#     → lit hidden_dim, emb_dim, dropout, vocab_type depuis config
#     → self.dropout = nn.Dropout(dropout_rate)
#     → self._is_fitted = False
#     → self.needs_fit  = False
#
#  [ÉTAPE 1] forward(ids_a, mask_a, ids_b, mask_b) → Tensor [batch]
#     → guard needs_fit + _is_fitted
#     → encode(a) → emb_a L2-normalisé
#     → encode(b) → emb_b L2-normalisé
#     → cosine = F.cosine_similarity(emb_a, emb_b)
#     → score = (cosine + 1) / 2   ← Option C MIT L2
#
#  [ÉTAPE 2] encode(ids, mask) → abstractmethod
#     → implémenté par chaque modèle fils
#     → DOIT retourner F.normalize(emb, p=2, dim=1)
#
#  [ÉTAPE 3] fit(texts) → no-op par défaut
#     → override TfidfModel uniquement
#     → sets _is_fitted = True
#
#  [ÉTAPE 4] reset_parameters(seed=42)
#     → torch.manual_seed(42)
#     → reset tous les modules
#     → _is_fitted = False
#
#  [ÉTAPE 5] Helpers
#     → get_model_info()     : dict complet pour tracker
#     → get_embedding_dim()  : hidden_dim
#     → get_emb_dim()        : emb_dim entrée
#     → get_vocab_size()     : char ou ngram selon vocab_type
#     → get_max_len()        : +2 si BOS/EOS char_transformer
#     → get_pad_idx()        : PAD=0 toujours
#     → count_parameters()   : n params entraînables
#     → save_fitted_state()  : no-op base
#     → load_fitted_state()  : no-op base
#     → _apply_mask()        : zéro PAD, guard mask=None
#     → _mean_pool()         : moyenne non-PAD, guard div zéro
#     → _max_pool()          : max sur seq_len
#     → __repr__()           : debug rapide
# ==============================================================================

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

import logging
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cpu")

from core.config import Config

logger = logging.getLogger(__name__)


# ==============================================================================
#  EXCEPTION UNIFIÉE
# ==============================================================================

class ModelError(Exception):
    """Erreur modèle — même pattern ConfigError/TrainerError/etc."""
    def __init__(self, message: str, hint: str = ""):
        self.hint = hint
        full = f"\n{'='*60}\n[ModelError] {message}"
        if hint:
            full += f"\n→ Conseil : {hint}"
        full += f"\n{'='*60}"
        super().__init__(full)


# ==============================================================================
#  SIAMESE BASE
# ==============================================================================

class SiameseBase(nn.Module, ABC):
    """
    Classe abstraite — fondation des 11 encodeurs.
    Définit le contrat Siamois : encode(A) = encode(B) même réseau.
    MIT L2 — Siamese Network : poids partagés, espace embedding commun.
    """

    def __init__(self, config: Config, model_name: str):
        super().__init__()

        self.config     = config
        self.model_name = model_name

        # ── Hyperparamètres depuis config — zéro valeur en dur ───────────────
        # MIT L1 — Architecture
        self.hidden_dim   = config.get_training(model_name, "hidden_dim",  128)
        self.emb_dim      = config.get_training(model_name, "emb_dim",      64)
        self.dropout_rate = config.get_training(model_name, "dropout",     0.3)
        self.vocab_type   = config.get_training(model_name, "vocab_type", "char")

        # ── Dropout partagé — appliqué dans encode() de chaque fils ─────────
        # MIT L1 — Régularisation dropout
        self.dropout = nn.Dropout(self.dropout_rate)

        # ── Flags fit ────────────────────────────────────────────────────────
        # True uniquement pour TfidfModel
        self._is_fitted = False
        self.needs_fit  = False


    # ==========================================================================
    #  ÉTAPE 1 — forward()
    # ==========================================================================

    def forward(
        self,
        ids_a:  torch.Tensor,
        mask_a: torch.Tensor,
        ids_b:  torch.Tensor,
        mask_b: torch.Tensor,
    ) -> torch.Tensor:
        """
        Réseau siamois complet — MÊME pour les 11 modèles.
        MIT L2 — Siamese : encode(A) et encode(B) même réseau poids partagés.
        MIT L2 — Metric Learning : (cosine+1)/2 → score ∈ [0,1]
        NE PAS OVERRIDER dans les fils.
        """
        # Guard — tfidf doit être fitted avant forward()
        if self.needs_fit and not self._is_fitted:
            raise ModelError(
                f"{self.model_name} nécessite fit() avant forward()",
                "Appeler model.fit(train_texts) dans trainer avant la boucle epoch"
            )

        # MIT L2 — poids partagés : même encode() appelé deux fois
        emb_a = self.encode(ids_a, mask_a)  # [batch, hidden_dim]
        emb_b = self.encode(ids_b, mask_b)  # [batch, hidden_dim]

        # MIT L2 — Cosine similarity → score ∈ [0,1]
        # Option C : (cosine+1)/2 — linéaire, gradient=0.5 constant
        # emb L2-normalisés → cosine ∈ [-1,1]
        cosine = F.cosine_similarity(emb_a, emb_b, dim=1)  # [batch]
        score  = (cosine + 1.0) / 2.0                      # [batch] ∈ [0,1]

        return score


    # ==========================================================================
    #  ÉTAPE 2 — encode() — ABSTRAITE
    # ==========================================================================

    @abstractmethod
    def encode(
        self,
        ids:  torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode un record → embedding L2-normalisé.
        MIT L2 — Metric Learning : embedding sur hypersphère unitaire.

        Args:
            ids  : [batch, seq_len] LongTensor (char_ids ou ngram_ids)
                   OU list[str] si vocab_type="text" (tfidf/phonetic)
            mask : [batch, seq_len] LongTensor (1=token, 0=PAD)
                   OU None si vocab_type="text"

        Returns:
            emb  : [batch, hidden_dim] FloatTensor L2-normalisé
                   OBLIGATOIRE : F.normalize(emb, p=2, dim=1)
        """
        ...


    # ==========================================================================
    #  ÉTAPE 3 — fit()
    # ==========================================================================

    def fit(self, texts: list) -> None:
        """
        No-op par défaut — override uniquement TfidfModel.
        MIT L1 — Fit sur train UNIQUEMENT — zéro leakage val/test.
        Appelé par trainer avant la boucle epoch.
        """
        self._is_fitted = True


    # ==========================================================================
    #  ÉTAPE 4 — reset_parameters()
    # ==========================================================================

    def reset_parameters(self, seed: int = 42) -> None:
        """
        Reset TOUS les paramètres du modèle.
        MIT L1 — Reproductibilité : même initialisation avant chaque loss.
        Appelé par trainer avant chaque _run_one_loss().
        """
        # MIT L1 — seed=42 reproductibilité absolue
        torch.manual_seed(seed)

        for module in self.modules():
            if module is self:
                continue
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

        # TfidfModel doit re-fitter après reset
        self._is_fitted = False

        logger.debug(
            f"[{self.model_name}] reset_parameters(seed={seed}) — "
            f"{self.count_parameters():,} params réinitialisés"
        )


    # ==========================================================================
    #  ÉTAPE 5 — Helpers
    # ==========================================================================

    def get_model_info(self) -> dict:
        """
        Dict complet pour tracker.log_model_info().
        Loggué au début de chaque run.
        """
        return {
            "model_name":   self.model_name,
            "hidden_dim":   self.hidden_dim,
            "emb_dim":      self.emb_dim,
            "dropout":      self.dropout_rate,
            "vocab_type":   self.vocab_type,
            "n_params":     self.count_parameters(),
            "needs_fit":    self.needs_fit,
            "is_fitted":    self._is_fitted,
        }


    def get_embedding_dim(self) -> int:
        """Retourne hidden_dim — dimension sortie encode()"""
        return self.hidden_dim


    def get_emb_dim(self) -> int:
        """Retourne emb_dim — dimension embedding entrée"""
        return self.emb_dim


    def get_vocab_size(self) -> int:
        """
        Retourne vocab_size selon vocab_type.
        MIT L2 — Embedding : taille vocabulaire char ou ngram.
        PAD=0, UNK=1, BOS=2, EOS=3 inclus.
        """
        if self.vocab_type == "char":
            return self.config.get("preprocessor", "char_vocab_size", 100)
        elif self.vocab_type == "ngram":
            return self.config.get("preprocessor", "ngram_vocab_size", 10000)
        else:
            # vocab_type="text" — tfidf/phonetic — pas de vocab discret
            return 0


    def get_max_len(self) -> int:
        """
        Retourne max_len selon vocab_type.
        char_transformer : +2 si use_bos_eos=True (BOS + EOS).
        """
        use_bos_eos = self.config.get_training(
            self.model_name, "use_bos_eos", False
        )

        if self.vocab_type == "char":
            base = self.config.get("preprocessor", "max_len_char", 128)
        elif self.vocab_type == "ngram":
            base = self.config.get("preprocessor", "max_len_ngram", 64)
        else:
            return 0

        return base + 2 if use_bos_eos else base


    def get_pad_idx(self) -> int:
        """
        PAD=0 toujours.
        MIT L2 — padding_idx=0 dans nn.Embedding.
        """
        return 0


    def count_parameters(self) -> int:
        """
        Nombre total de paramètres entraînables.
        Loggué par tracker au début du run — diagnostic architecture.
        """
        return sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )


    def save_fitted_state(self, path: str) -> None:
        """
        No-op par défaut.
        Override TfidfModel → sauvegarde vectorizer fitted via pickle.
        """
        pass


    def load_fitted_state(self, path: str) -> None:
        """
        No-op par défaut.
        Override TfidfModel → charge vectorizer fitted via pickle.
        """
        pass


    # ==========================================================================
    #  HELPERS INTERNES — _apply_mask / _mean_pool / _max_pool
    # ==========================================================================

    def _apply_mask(
        self,
        x:    torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Met à zéro les positions PAD avant pooling.
        MIT L2 — PAD mask : séquences de longueur variable.

        Args:
            x    : [batch, seq_len, hidden]
            mask : [batch, seq_len] LongTensor — ou None si vocab_type="text"

        Returns:
            x masqué [batch, seq_len, hidden]
        """
        if mask is None:
            return x
        return x * mask.unsqueeze(-1).float()


    def _mean_pool(
        self,
        x:    torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Moyenne sur tokens non-PAD uniquement.
        MIT L2 — Mean pooling correct avec mask.
        Guard division zéro si séquence entièrement PAD.

        Args:
            x    : [batch, seq_len, hidden]
            mask : [batch, seq_len] LongTensor — ou None

        Returns:
            pooled : [batch, hidden]
        """
        if mask is None:
            # vocab_type="text" — moyenne sur toute la séquence
            return x.mean(dim=1)

        mask_f  = mask.float().unsqueeze(-1)        # [batch, seq_len, 1]
        sum_emb = (x * mask_f).sum(dim=1)           # [batch, hidden]
        count   = mask_f.sum(dim=1).clamp(min=1e-9) # [batch, 1] — guard div zéro
        return sum_emb / count                       # [batch, hidden]


    def _max_pool(self, x: torch.Tensor) -> torch.Tensor:
        """
        Max pooling sur dimension seq_len.
        MIT L1 — Max pooling CNN : capture feature la plus forte.

        Args:
            x : [batch, seq_len, hidden]

        Returns:
            pooled : [batch, hidden]
        """
        return x.max(dim=1).values


    # ==========================================================================
    #  hnm_loss — Hard Negative Mining [MIT L2]
    #  [AUDIT 2026-06] Remonté dans SiameseBase : était dupliqué et limité à
    #  rnn_attention/char_transformer alors que le trainer ne l'appelait jamais
    #  (code mort). Générique (n'utilise que encode()) → tous les encodeurs
    #  neuronaux non-text peuvent l'utiliser (ngram_lstm, char_bilstm, etc.).
    # ==========================================================================

    def hnm_loss(self, ids: torch.Tensor, mask: torch.Tensor,
                 labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
        """
        Hard Negative Mining — triplet avec le négatif le PLUS difficile.

        MIT L2 — HNM : pour chaque ancre, hard positive (le + loin) + hard negative
        (le + proche) → triplet le + informatif → fight le collapse des triplets faciles.
        L = max(0, d(anchor, hard_pos) − d(anchor, hard_neg) + margin), d = 1 − cosine.
        Appelée par trainer comme régulariseur additionnel (R02 — hors forward()).
        Retourne 0 (avec gradient) si aucun triplet valide dans le batch.
        """
        labels = labels.view(-1)                   # [B,1] → [B] (sinon pos_mask devient 2-D)
        embs = self.encode(ids, mask)              # [batch, hidden] L2-normalisé
        dist = 1.0 - torch.mm(embs, embs.t())      # distance cosine (L2-norm → dot=cosine)
        losses = []
        for i in range(labels.size(0)):
            pos_mask = (labels == labels[i]).clone()
            pos_mask[i] = False
            neg_mask = labels != labels[i]
            if pos_mask.sum() == 0 or neg_mask.sum() == 0:
                continue
            d_pos = dist[i][pos_mask].max()        # hard positive (le + loin)
            d_neg = dist[i][neg_mask].min()        # hard negative (le + proche)
            losses.append(torch.relu(d_pos - d_neg + margin))
        if not losses:
            return torch.tensor(0.0, device=embs.device, requires_grad=True)
        return torch.stack(losses).mean()


    # ==========================================================================
    #  __repr__
    # ==========================================================================

    def __repr__(self) -> str:
        """Debug rapide — affiche modèle + dimensions + params"""
        return (
            f"{self.__class__.__name__}("
            f"model={self.model_name}, "
            f"emb_dim={self.emb_dim}, "
            f"hidden_dim={self.hidden_dim}, "
            f"vocab={self.vocab_type}, "
            f"params={self.count_parameters():,}, "
            f"needs_fit={self.needs_fit})"
        )


# ==============================================================================
#  verify_interface
# ==============================================================================

def verify_interface(model: "SiameseBase", config=None) -> None:  # noqa: ARG001
    """
    Vérifie le contrat Siamois minimal d'un modèle.
    Lève AssertionError si une méthode obligatoire est absente ou incorrecte.
    MIT L2 — Siamese contrat : encode, forward, fit, reset_parameters.
    """
    required_methods = ["encode", "forward", "fit", "reset_parameters",
                        "get_model_info", "count_parameters"]
    for method in required_methods:
        assert hasattr(model, method), f"verify_interface: méthode manquante '{method}'"
        assert callable(getattr(model, method)), f"verify_interface: '{method}' n'est pas callable"

    info = model.get_model_info()
    required_keys = {"model_name", "hidden_dim", "emb_dim", "dropout",
                     "vocab_type", "n_params", "needs_fit", "is_fitted"}
    missing = required_keys - info.keys()
    assert not missing, f"verify_interface: clés manquantes dans get_model_info(): {missing}"

    assert model.count_parameters() >= 0, "verify_interface: count_parameters() négatif"


# ==============================================================================
#  TESTS — if __name__ == "__main__"
# ==============================================================================

if __name__ == "__main__":

    print("\n" + "="*60)
    print("TESTS models/base.py — MIT 6.S191")
    print("="*60)

    errors = []

    # ── Modèle minimal de test ────────────────────────────────────────────────
    class _DummyModel(SiameseBase):
        """Modèle minimal pour tester SiameseBase"""
        def __init__(self, config):
            super().__init__(config, "char_cnn")
            self.proj = nn.Linear(self.emb_dim, self.hidden_dim)

        def encode(self, ids, mask):
            # Simule un embedding : ids → float → projection → L2-norm
            if isinstance(ids, list):
                x = torch.zeros(len(ids), self.hidden_dim)
            else:
                x = torch.zeros(ids.size(0), self.emb_dim)
                x = self.proj(x)
            return F.normalize(x, p=2, dim=1)

    # Config minimale mock
    class _MockConfig:
        dataset_name = "restaurants"
        def get_training(self, model, key, default=None):
            vals = {
                "hidden_dim": 128, "emb_dim": 64,
                "dropout": 0.3, "vocab_type": "char",
                "use_bos_eos": False,
            }
            return vals.get(key, default)
        def get(self, section, key, default=None):
            vals = {
                ("preprocessor","char_vocab_size"):  100,
                ("preprocessor","ngram_vocab_size"): 10000,
                ("preprocessor","max_len_char"):     128,
                ("preprocessor","max_len_ngram"):    64,
            }
            return vals.get((section, key), default)
        def is_holdout(self): return False
        def is_enabled(self, k): return True

    cfg   = _MockConfig()
    model = _DummyModel(cfg)

    # [T1] ModelError format cohérent
    try:
        raise ModelError("test", "conseil")
    except ModelError as e:
        assert "ModelError" in str(e)
        assert "conseil"    in str(e)
        print("[T1][OK] ModelError format cohérent — même pattern")
    except Exception as e:
        errors.append(f"[T1][!!] {e}")

    # [T2] MIT L2 — SiameseBase est abstraite — encode() obligatoire
    try:
        try:
            _ = SiameseBase(cfg, "char_cnn")
            errors.append("[T2][!!] SiameseBase devrait être abstraite")
        except TypeError:
            pass
        print("[T2][OK] SiameseBase abstraite — encode() obligatoire MIT L2")
    except Exception as e:
        errors.append(f"[T2][!!] {e}")

    # [T3] MIT L2 — forward() retourne score ∈ [0,1]
    try:
        batch = 4
        ids_a = torch.zeros(batch, 10, dtype=torch.long)
        msk_a = torch.ones(batch,  10, dtype=torch.long)
        ids_b = torch.zeros(batch, 10, dtype=torch.long)
        msk_b = torch.ones(batch,  10, dtype=torch.long)
        score = model.forward(ids_a, msk_a, ids_b, msk_b)
        assert score.shape == (batch,)
        assert (score >= 0.0).all() and (score <= 1.0).all()
        print("[T3][OK] forward() score ∈ [0,1] shape [batch] — MIT L2")
    except Exception as e:
        errors.append(f"[T3][!!] {e}")

    # [T4] MIT L2 — score = (cosine+1)/2 — identiques → score=1.0
    try:
        emb = F.normalize(torch.randn(4, 128), p=2, dim=1)
        cosine = F.cosine_similarity(emb, emb, dim=1)
        score  = (cosine + 1.0) / 2.0
        assert torch.allclose(score, torch.ones(4), atol=1e-5)
        print("[T4][OK] embeddings identiques → score=1.0 — MIT L2 cosine")
    except Exception as e:
        errors.append(f"[T4][!!] {e}")

    # [T5] MIT L2 — score — opposés → score=0.0
    try:
        emb_a = F.normalize(torch.ones(1, 128),  p=2, dim=1)
        emb_b = F.normalize(-torch.ones(1, 128), p=2, dim=1)
        cosine = F.cosine_similarity(emb_a, emb_b, dim=1)
        score  = (cosine + 1.0) / 2.0
        assert torch.allclose(score, torch.zeros(1), atol=1e-5)
        print("[T5][OK] embeddings opposés → score=0.0 — MIT L2 cosine")
    except Exception as e:
        errors.append(f"[T5][!!] {e}")

    # [T6] MIT L1 — reset_parameters(42) reproductible
    try:
        model.reset_parameters(42)
        params_1 = [p.clone() for p in model.parameters()]
        model.reset_parameters(42)
        params_2 = [p.clone() for p in model.parameters()]
        for p1, p2 in zip(params_1, params_2):
            assert torch.allclose(p1, p2), "reset non reproductible"
        print("[T6][OK] reset_parameters(42) reproductible — MIT L1")
    except Exception as e:
        errors.append(f"[T6][!!] {e}")

    # [T7] MIT L1 — reset_parameters() → _is_fitted=False
    try:
        model._is_fitted = True
        model.reset_parameters(42)
        assert not model._is_fitted
        print("[T7][OK] reset_parameters() → _is_fitted=False — MIT L1")
    except Exception as e:
        errors.append(f"[T7][!!] {e}")

    # [T8] MIT L2 — _mean_pool mask=None → mean séquence complète
    try:
        x     = torch.randn(2, 5, 128)
        out   = model._mean_pool(x, mask=None)
        expected = x.mean(dim=1)
        assert torch.allclose(out, expected)
        print("[T8][OK] _mean_pool mask=None → mean complet — MIT L2")
    except Exception as e:
        errors.append(f"[T8][!!] {e}")

    # [T9] MIT L2 — _mean_pool avec mask — ignore PAD
    try:
        x    = torch.ones(2, 4, 8)
        mask = torch.tensor([[1,1,0,0],[1,1,1,0]], dtype=torch.long)
        out  = model._mean_pool(x, mask)
        # batch 0 : 2 tokens non-PAD → mean = 1.0
        # batch 1 : 3 tokens non-PAD → mean = 1.0
        assert torch.allclose(out, torch.ones(2, 8), atol=1e-5)
        print("[T9][OK] _mean_pool ignore PAD tokens — MIT L2")
    except Exception as e:
        errors.append(f"[T9][!!] {e}")

    # [T10] MIT L2 — _mean_pool guard div zéro (mask tout PAD)
    try:
        x    = torch.ones(1, 4, 8)
        mask = torch.zeros(1, 4, dtype=torch.long)  # tout PAD
        out  = model._mean_pool(x, mask)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()
        print("[T10][OK] _mean_pool guard div zéro — MIT L2")
    except Exception as e:
        errors.append(f"[T10][!!] {e}")

    # [T11] MIT L1 — _apply_mask mask=None → x inchangé
    try:
        x   = torch.randn(2, 5, 64)
        out = model._apply_mask(x, mask=None)
        assert torch.equal(out, x)
        print("[T11][OK] _apply_mask mask=None → x inchangé — MIT L1")
    except Exception as e:
        errors.append(f"[T11][!!] {e}")

    # [T12] MIT L2 — _max_pool shape correcte
    try:
        x   = torch.randn(3, 10, 128)
        out = model._max_pool(x)
        assert out.shape == (3, 128)
        print("[T12][OK] _max_pool shape [batch, hidden] — MIT L2 CNN")
    except Exception as e:
        errors.append(f"[T12][!!] {e}")

    # [T13] MIT L1 — count_parameters > 0
    try:
        n = model.count_parameters()
        assert n > 0
        print(f"[T13][OK] count_parameters={n:,} > 0 — MIT L1 diagnostic")
    except Exception as e:
        errors.append(f"[T13][!!] {e}")

    # [T14] MIT L2 — get_vocab_size par vocab_type
    try:
        assert model.get_vocab_size()  == 100   # char
        assert model.get_pad_idx()     == 0     # PAD=0
        assert model.get_max_len()     == 128   # char sans BOS/EOS
        assert model.get_embedding_dim()== 128  # hidden_dim
        assert model.get_emb_dim()     == 64    # emb_dim
        print("[T14][OK] get_vocab_size/pad_idx/max_len cohérents — MIT L2")
    except Exception as e:
        errors.append(f"[T14][!!] {e}")

    # [T15] MIT L1 — needs_fit=True → ModelError si pas fitted
    try:
        model.needs_fit  = True
        model._is_fitted = False
        try:
            ids = torch.zeros(2, 10, dtype=torch.long)
            msk = torch.ones(2,  10, dtype=torch.long)
            model.forward(ids, msk, ids, msk)
            errors.append("[T15][!!] ModelError aurait dû être levée")
        except ModelError as e:
            assert "ModelError" in str(e)
        model.needs_fit  = False
        model._is_fitted = False
        print("[T15][OK] needs_fit guard → ModelError — MIT L1")
    except Exception as e:
        errors.append(f"[T15][!!] {e}")

    # [T16] MIT L2 — L2-norm → norme = 1.0
    try:
        emb = torch.randn(4, 128)
        emb_normed = F.normalize(emb, p=2, dim=1)
        norms = emb_normed.norm(dim=1)
        assert torch.allclose(norms, torch.ones(4), atol=1e-5)
        print("[T16][OK] F.normalize L2-norm → ||emb||=1.0 — MIT L2 hypersphère")
    except Exception as e:
        errors.append(f"[T16][!!] {e}")

    # [T17] MIT L2 — fit() no-op → _is_fitted=True
    try:
        model._is_fitted = False
        model.fit(["text_a", "text_b"])
        assert model._is_fitted
        print("[T17][OK] fit() no-op → _is_fitted=True — MIT L1 no leakage")
    except Exception as e:
        errors.append(f"[T17][!!] {e}")

    # [T18] MIT L1 — get_model_info() — clés complètes
    try:
        info = model.get_model_info()
        required = {
            "model_name","hidden_dim","emb_dim",
            "dropout","vocab_type","n_params",
            "needs_fit","is_fitted"
        }
        assert required.issubset(info.keys())
        assert info["model_name"] == "char_cnn"
        assert info["hidden_dim"] == 128
        print("[T18][OK] get_model_info() clés complètes — MIT L1 tracker")
    except Exception as e:
        errors.append(f"[T18][!!] {e}")

    # ── Résumé ────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    if errors:
        print(f"[!!] {len(errors)} test(s) échoué(s) :")
        for err in errors:
            print(f"  {err}")
    else:
        print("[OK] 18/18 tests passés — models/base.py prêt")
    print("="*60)