# ==============================================================================
#  Fichier    : models/tfidf.py
#  Rôle       : Encodeur TF-IDF + MLP — Baseline Siamese [16/27]
#               Premier encodeur — point de référence absolu.
#               Tout autre modèle DOIT le battre.
#  Dépend de  : models/base.py     — SiameseBase (forward hérité)
#               core/config.py     — Config (lecture YAML)
#               models/base.py     — ModelError
#               core/trainer.py    — Trainer (boucle epoch + tracker)
#               core/dataset.py    — DatasetLoader
#               core/tracker.py    — MLflow + logs + progress bars
#               core/evaluator.py  — métriques 30 clés
#  Utilisé par: core/trainer.py, models/__init__.py, main.py
#  MIT L1     : Feature Engineering TF-IDF char_wb ngram[2,4]
#               MLP forward (Linear → BN → ReLU → Dropout → Linear)
#               Backpropagation (loss.backward() via trainer)
#               BatchNorm1d (normalise activations entre couches)
#               Dropout 0.3 (régularisation)
#               Early Stopping (patience par loss via trainer)
#               Baseline référence (TF-IDF = calibration jury)
#               Zéro data leakage (fit() sur train UNIQUEMENT)
#               Reproductibilité seed=42 (reset_parameters)
#               Stabilité NaN/Inf guard (encode)
#  MIT L2     : F.normalize(p=2, dim=1) — metric learning L2 sphere
#               Siamese poids partagés (forward hérité SiameseBase)
#               Généralisation : tfidf_min_df=2 (ignore termes rares)
#               Cross-domain : holdout dblp_acm, delta généralisation
#  STATUT     : ✅ FINAL v1.5
#  Corrections: C_mps — _build_mlp() : .to(device) → .to(self.temperature.device)
#                     device global = cpu, trainer peut déplacer sur mps/cuda
#                     → MLP restait sur cpu → RuntimeError au 1er forward
#               C1 — MLP construit lazy dans _build_mlp() après fit()
#                    (real_vocab_size peut être < max_features)
#               C2 — _run_holdout() chemin model.pt corrigé (M9 alignement)
#                    recherche dynamique du meilleur loss via metrics.json
#               C3 — temperature nn.Parameter(5.0) dans forward() :
#                    sigmoid(1.0)=0.731 < threshold=0.8 → F1 structurellement 0
#                    sigmoid(temperature×cosine) dé-plafonne les scores
#                    MIT L1 : temperature scaling = calibration apprise par backprop
#               C4 — temperature.clamp(0.1, 10.0) dans forward() :
#                    sans clamp, gradient peut pousser temperature → +inf
#                    → sigmoid sature → gradient ≈ 0 → collapse gradient
#               C5 — _temperature_init depuis config (R01 zéro valeur en dur)
#                    + reset propre dans reset_parameters() → reproductibilité
#               C7 — [S13] Dual-vectorizer : char_wb [2,4] + word [1,2] → concat → MLP
#                    Récupère les FN "apple remote"/"delphi 2006" que char seul rate
#                    stop_words="english" sur word → filtre termes génériques → réduit FP
#                    tfidf_use_dual: true/false dans YAML → zéro valeur en dur [R05]
# ==============================================================================

import os
import sys
import pickle
import logging
import time

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from models.base import SiameseBase, ModelError

logger = logging.getLogger(__name__)

# MIT L1 — Device : CPU direct, jamais de fonction intermédiaire
device = torch.device("cpu")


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
#  CLASSE AUXILIAIRE — MLP résiduel profond (use_deep_mlp=True)
# ==============================================================================

class _ResidualMLP(nn.Module):
    """
    MLP 3 couches avec connexion résiduelle (skip connection).

    Architecture :
      vocab → 2×hidden → hidden → hidden   (branche principale)
      vocab → hidden                         (branche skip, bias=False)
      out = main(x) + skip(x)               (résidu)

    MIT L1 — Deep MLP : représentation plus riche que 2 couches
    MIT L1 — Skip connection : stabilise le gradient (ResNet inspiration)
    MIT L1 — LayerNorm : normalisation stable (marche avec batch_size=1)
    MIT L1 — Dropout : régularisation indépendante par couche
    """

    def __init__(self, in_dim: int, hidden_dim: int, dropout_rate: float):
        super().__init__()
        dim2 = hidden_dim * 2
        self.main = nn.Sequential(
            nn.Linear(in_dim, dim2),          # vocab → 2×hidden
            nn.LayerNorm(dim2),               # stabilisation
            nn.ReLU(),                        # MIT L1 activation
            nn.Dropout(dropout_rate),         # MIT L1 régularisation
            nn.Linear(dim2, hidden_dim),      # 2×hidden → hidden
            nn.LayerNorm(hidden_dim),         # stabilisation
            nn.ReLU(),                        # activation
            nn.Dropout(dropout_rate),         # régularisation
            nn.Linear(hidden_dim, hidden_dim),# hidden → hidden (projection finale)
        )
        # Connexion résiduelle : projection directe vocab → hidden
        self.skip = nn.Linear(in_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x) + self.skip(x)   # résidu = main + skip

    def reset_parameters(self) -> None:
        """Réinitialise TOUTES les couches (main + skip)."""
        for layer in self.main:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        self.skip.reset_parameters()


# ==============================================================================
#  CLASSE PRINCIPALE — TFIDFEncoder
# ==============================================================================

class TFIDFEncoder(SiameseBase):
    """
    Encodeur TF-IDF + MLP — Baseline Siamese Network.

    Pipeline encode() :
      text (str / list[str])
        → TfidfVectorizer.transform()  [batch, tfidf_vocab_size]   MIT L1 Feature Eng.
        → np.asarray(todense())        dense float32               stabilité
        → FloatTensor                  [batch, tfidf_vocab_size]
        → Linear(vocab → hidden)       réduction dimensionnelle    MIT L1 MLP
        → BatchNorm1d(hidden)                                       MIT L1 BN
        → ReLU()                                                    MIT L1 activation
        → Dropout(dropout_rate)                                     MIT L1 régul.
        → Linear(hidden → hidden)      projection finale           MIT L1 MLP
        → F.normalize(p=2, dim=1)      sphère unité               MIT L2 metric

    Le seul modèle avec needs_fit=True :
      → trainer.py détecte needs_fit et appelle model.fit(train_texts)
        AVANT la boucle d'entraînement — zéro leakage garanti.
    """

    def __init__(self, config: dict, model_name: str = "tfidf"):
        nn.Module.__init__(self)

        # ── Lecture YAML via config — MIT L1 : zéro valeur en dur ─────────
        # helpers compatibles Config object (trainer réel) et dict brut (tests)
        self.model_name   = model_name
        # API consistency avec SiameseBase : tous les modèles exposent emb_dim et vocab_type
        # tfidf n'a pas d'embedding discret → emb_dim=0 (YAML confirme : emb_dim: 0)
        self.emb_dim      = 0
        self.vocab_type   = str(_cfg_train(config, model_name, "vocab_type", "text"))
        self.vocab_size   = _cfg_prep(config, "tfidf_vocab_size",   10000)
        self.analyzer     = _cfg_prep(config, "tfidf_analyzer",     "char_wb")
        self.ngram_range  = tuple(_cfg_prep(config, "tfidf_ngram_range", [2, 4]))
        self.min_df       = _cfg_prep(config, "tfidf_min_df",       2)
        self.sublinear_tf = _cfg_prep(config, "tfidf_sublinear_tf", True)
        self.hidden_dim   = _cfg_train(config, model_name, "hidden_dim",   128)
        self.dropout_rate = _cfg_train(config, model_name, "dropout",      0.3)
        # C6 — Deep MLP + residual : meilleure capacité de généralisation
        # use_deep_mlp=True  → 3 couches (vocab→2h→h→h) + connexion résiduelle
        # use_deep_mlp=False → architecture originale 2 couches (maintenu par défaut)
        self.use_deep_mlp = bool(_cfg_train(config, model_name, "use_deep_mlp", True))

        # C7 — [S13] Dual-vectorizer : char_wb [2,4] + word [1,2] → concat → MLP
        # MIT L1 Feature Engineering : deux représentations complémentaires
        #   char_wb capte la morphologie (sous-chaînes) → robustesse aux fautes/abréviations
        #   word    capte la sémantique lexicale (tokens entiers)  → corrige FN "apple remote"
        #   stop_words="english" sur word → filtre termes génériques → réduit FP cross-brand
        self.use_dual        = bool(_cfg_prep(config, "tfidf_use_dual", False))
        self.vocab_size_word = int(_cfg_prep(config, "tfidf_vocab_size_word", 8000))
        self.ngram_range_word = tuple(_cfg_prep(config, "tfidf_ngram_range_word", [1, 2]))
        _sw_raw              = _cfg_prep(config, "tfidf_stop_words_word", None)
        # normalise null/"null"/"none"/"" → None Python
        self.stop_words_word = _sw_raw if _sw_raw not in (None, "null", "none", "", "None") else None

        # ── TfidfVectorizer sklearn — non fitté à l'init ───────────────────
        # MIT L1 — Feature Engineering :
        #   analyzer='char_wb'    → sous-chaînes de caractères (word boundary)
        #   ngram_range=[2,4]     → bi/tri/quadri-grammes de caractères
        #   min_df=2              → ignore les termes ultra-rares → généralisation
        #   sublinear_tf=True     → tf = 1+log(tf), compresse les fréquences
        self._vectorizer = TfidfVectorizer(
            max_features = self.vocab_size,
            analyzer     = self.analyzer,
            ngram_range  = self.ngram_range,
            min_df       = self.min_df,
            sublinear_tf = self.sublinear_tf,
        )
        # C7 — Vectorizer word (dual uniquement)
        self._vectorizer_word = None
        self._real_vocab_word = 0      # 0 si use_dual=False → in_dim = _real_vocab seulement
        if self.use_dual:
            self._vectorizer_word = TfidfVectorizer(
                max_features = self.vocab_size_word,
                analyzer     = "word",
                ngram_range  = self.ngram_range_word,
                stop_words   = self.stop_words_word,
                min_df       = self.min_df,
                sublinear_tf = self.sublinear_tf,
            )

        self._is_fitted   = False
        self._real_vocab  = None  # taille réelle après fit() — inconnue à l'init

        # Signal pour core/trainer.py → déclenche l'appel à model.fit()
        self.needs_fit   = True

        # ── MLP construit APRÈS fit() — taille réelle du vocab inconnue ───
        # MIT L1 — Perceptron multicouche :
        #   Linear(real_vocab → hidden) : réduction dimensionnelle TF-IDF → embedding
        #   LayerNorm                    : normalise par feature (batch_size=1 ok)
        #   ReLU                         : non-linéarité
        #   Dropout                      : régularisation anti-overfit
        #   Linear(hidden → hidden)      : projection dans l'espace embedding final
        #
        # POURQUOI LAZY : max_features=10000 mais le vectorizer sklearn
        # peut créer MOINS de features si le corpus est petit.
        # Le premier Linear doit utiliser len(vectorizer.vocabulary_) — la vraie
        # taille — et non vocab_size (max demandé).
        # → mlp est None à l'init, construit dans fit() après vectorizer.fit().
        self.mlp = None  # → construit dans _build_mlp() appelé par fit()

        # C3/C5 — Temperature scaling lu depuis config (R01 zéro valeur en dur)
        # sigmoid(1.0)=0.731 < threshold=0.8 → F1=0 sans temperature
        # _temperature_init stocké pour reset propre entre les 4 losses (C5)
        self._temperature_init = float(
            _cfg_train(config, model_name, "temperature_init", 5.0)
        )
        self.temperature = nn.Parameter(torch.tensor(self._temperature_init))

        self.to(device)

    def _build_mlp(self, real_vocab_size: int, real_vocab_word: int = 0) -> None:
        """
        Construit le MLP avec la vraie taille du vocabulaire TF-IDF.
        Appelé par fit() après vectorizer.fit() — jamais à l'init.

        MIT L1 — MLP forward pass : real_vocab → hidden_dim → hidden_dim
        C1  : correction — real_vocab_size != max_features si corpus petit.
        C_deep : use_deep_mlp=True → _ResidualMLP (vocab→2h→h→h + skip)
                 use_deep_mlp=False → Sequential 2 couches (baseline)
        C7  : dual → in_dim = real_vocab_char + real_vocab_word
        """
        self._real_vocab      = real_vocab_size
        self._real_vocab_word = real_vocab_word
        in_dim = real_vocab_size + real_vocab_word  # C7 : concat char + word

        if self.use_deep_mlp:
            # ── Architecture profonde avec connexion résiduelle ──────────────
            # [char+word] → 2×hidden → hidden → hidden  (branche main)
            # [char+word] → hidden                        (branche skip, bias=False)
            # out = main(x) + skip(x)
            # MIT L1 — Skip connection : gradient stable même sur couche profonde
            # C7 : in_dim = char_vocab + word_vocab (dual) ou char_vocab seul
            self.mlp = _ResidualMLP(
                in_dim       = in_dim,
                hidden_dim   = self.hidden_dim,
                dropout_rate = self.dropout_rate,
            ).to(self.temperature.device)  # C_mps — suivre le device réel du modèle (cpu/mps/cuda)
        else:
            # ── Architecture originale 2 couches (compatibilité / ablation) ──
            # MIT L1 — MLP 2 couches : reference baseline
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, self.hidden_dim),            # MIT L1 perceptron
                nn.LayerNorm(self.hidden_dim),                 # MIT L1 Norm — LayerNorm (works batch_size=1)
                nn.ReLU(),                                     # MIT L1 activation
                nn.Dropout(self.dropout_rate),                 # MIT L1 Dropout
                nn.Linear(self.hidden_dim, self.hidden_dim),   # MIT L1 projection
            ).to(self.temperature.device)  # C_mps — suivre le device réel du modèle (cpu/mps/cuda)

    # ──────────────────────────────────────────────────────────────────────────
    #  forward() — override pour tfidf (texte brut, pas ids)
    # ──────────────────────────────────────────────────────────────────────────
    def forward(self, text_a, text_b, *args, **kwargs) -> torch.FloatTensor:
        """
        Override forward() de SiameseBase pour accepter du texte brut.

        MIT L2 — Siamese poids partagés :
          Le même encodeur (self) traite text_a ET text_b
          → les poids partagés apprennent une notion universelle de similarité

        Retourne P(match) ∈ [0,1] via cosine_similarity + sigmoid.
        """
        # MIT L2 — Siamese : même encodeur θ appliqué aux deux entrées
        emb_a = self.encode(text_a)   # [batch, hidden_dim]
        emb_b = self.encode(text_b)   # [batch, hidden_dim]

        # C3 — Temperature scaling : sigmoid(t×cosine) dé-plafonne score > 0.731
        # C4 — clamp(0.1, 5.0) : max abaissé à 5.0 pour réduire les FP cross-domain
        #       Avec t=5.0 : cosine > 0.277 → MATCH (trop permissif sur dblp_acm)
        #       Avec t=2.0 : cosine > 0.693 → MATCH (plus sélectif, moins de FP)
        #       C12 — max=5.0 combiné à temperature_init=2.0 → frontière cosine ≥ 0.46
        cosine = F.cosine_similarity(emb_a, emb_b, dim=1)           # [-1, 1]
        t      = self.temperature.clamp(min=0.1, max=5.0)            # C12 : max 10→5
        self.temperature.data.clamp_(0.1, 5.0)  # persiste la borne dans .data (MLflow/save cohérents)
        score  = torch.sigmoid(t * cosine)                           # (0, 1)
        return score

    # ──────────────────────────────────────────────────────────────────────────
    #  fit() — MIT L1 : zéro data leakage absolu
    # ──────────────────────────────────────────────────────────────────────────
    def fit(self, texts: list) -> None:
        """
        Entraîne le TfidfVectorizer sur la liste de textes bruts.

        RÈGLE ABSOLUE R02 : appelé UNIQUEMENT sur les textes train.
        Jamais sur val. Jamais sur test. Jamais sur dblp_acm.

        MIT L1 — Zéro data leakage :
          Même philosophie que preprocessor.build_vocab(df_train) :
          le vocabulaire TF-IDF est construit exclusivement
          depuis les données d'entraînement.

        Appelé par core/trainer.py AVANT la boucle epoch
        quand model.needs_fit is True.
        """
        if not texts:
            raise ModelError(
                "fit() reçoit une liste vide.",
                hint="Vérifier que le DataLoader train contient des données."
            )

        # MIT L1 — Feature Engineering : construction du vocabulaire TF-IDF char_wb
        self._vectorizer.fit(texts)
        vocab_char = len(self._vectorizer.vocabulary_)

        # C7 — [S13] Dual : fit aussi le vectorizer word sur les MÊMES textes train
        # Zéro leakage : les deux vectorizers voient UNIQUEMENT les textes train
        vocab_word = 0
        if self.use_dual and self._vectorizer_word is not None:
            self._vectorizer_word.fit(texts)
            vocab_word = len(self._vectorizer_word.vocabulary_)
            logger.info(
                f"[tfidf] fit() word — vocab word réel : {vocab_word} tokens "
                f"(max_features={self.vocab_size_word}, stop_words={self.stop_words_word})"
            )

        # C1 — MLP construit avec les VRAIES tailles de vocab après fit()
        # C7 — in_dim = vocab_char + vocab_word (dual) ou vocab_char seul
        self._build_mlp(vocab_char, vocab_word)
        self._is_fitted = True
        logger.info(
            f"[tfidf] fit() terminé — {len(texts)} textes — "
            f"vocab char : {vocab_char} | vocab word : {vocab_word} "
            f"({'dual' if self.use_dual else 'char seul'})"
        )
        print(
            f"  [tfidf] fit() — {len(texts)} textes — "
            f"vocab char : {vocab_char}"
            + (f" | word : {vocab_word} (dual)" if self.use_dual else "")
        )

    # ──────────────────────────────────────────────────────────────────────────
    #  encode() — pipeline complet texte → embedding
    # ──────────────────────────────────────────────────────────────────────────
    def encode(self, text, pad_mask=None) -> torch.FloatTensor:
        """
        Transforme texte brut en embedding dense L2-normalisé.

        Args:
            text     : str ou list[str] — texte(s) brut(s)
            pad_mask : ignoré (TF-IDF opère sur texte, pas sur ids)

        Returns:
            FloatTensor [batch, hidden_dim] — L2-normalisé (norme ≈ 1.0)

        MIT L1 — Feature Engineering → MLP forward pass
        MIT L2 — F.normalize(p=2) → metric learning sur sphère unité
        """
        # Guard MIT L1 — fit() obligatoire avant encode()
        if not self._is_fitted:
            raise ModelError(
                "encode() appelé avant fit().",
                hint="Appeler model.fit(train_texts) avant encode(). "
                     "Le Trainer le fait automatiquement (needs_fit=True)."
            )

        # Normalisation entrée : str → list[str]
        if isinstance(text, str):
            text = [text]

        # MIT L1 — Feature Engineering : TF-IDF char_wb transform
        sparse_char = self._vectorizer.transform(text)
        dense_char  = sparse_char.toarray().astype(np.float32)

        # C7 — [S13] Dual : concat features char + word avant MLP
        if self.use_dual and self._vectorizer_word is not None and self._real_vocab_word > 0:
            sparse_word = self._vectorizer_word.transform(text)
            dense_word  = sparse_word.toarray().astype(np.float32)
            dense = np.concatenate([dense_char, dense_word], axis=1)  # [batch, char+word]
        else:
            dense = dense_char  # [batch, char]

        # MIT L1 — Stabilité numérique : guard NaN/Inf
        if np.isnan(dense).any() or np.isinf(dense).any():
            raise ModelError(
                "NaN/Inf détecté dans la sortie TF-IDF.",
                hint="Vérifier les textes d'entrée (vides ou malformés)."
            )

        # [batch, vocab_size] → FloatTensor sur le device du modèle (cpu / mps / cuda)
        x = torch.FloatTensor(dense).to(self.temperature.device)

        # MIT L1 — MLP forward pass (Linear→BN→ReLU→Dropout→Linear)
        # LayerNorm : batch_size=1 ok en train ET eval → plus de crash triplet
        x = self.mlp(x)   # [batch, hidden_dim]

        # MIT L2 — Metric Learning : L2-normalisation obligatoire
        # Projection sur la sphère unité → cosine_similarity bien défini
        # Compatible avec Contrastive Loss et Triplet Loss
        # norm(emb, p=2, dim=1) = 1.0 pour chaque embedding
        x = F.normalize(x, p=2, dim=1, eps=1e-8)  # eps=1e-8 : robustesse si vecteur nul (texte vide)

        return x   # [batch, hidden_dim]

    # ──────────────────────────────────────────────────────────────────────────
    #  Persistance du vectorizer sklearn (pickle)
    # ──────────────────────────────────────────────────────────────────────────
    def save_fitted_state(self, path: str) -> None:
        """
        Sauvegarde le vectorizer sklearn fitté via pickle.
        torch.save() ne supporte pas les objets sklearn.
        Les poids MLP entraînés sont dans best_model.pt (via trainer).
          pkl = { 'vectorizer': ..., 'real_vocab': ..., 'hidden_dim': ... }
        Utilisé par trainer.py après fit() pour persistance cross-session.
        """
        if not self._is_fitted:
            raise ModelError(
                "save_fitted_state() appelé avant fit().",
                hint="Appeler fit() sur train_texts avant de sauvegarder."
            )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vectorizer":      self._vectorizer,
            "real_vocab":      self._real_vocab,
            "hidden_dim":      self.hidden_dim,
            # C7 — [S13] Dual-vectorizer : sauvegardé avec le char pour cohérence pkl
            "vectorizer_word": self._vectorizer_word,
            "real_vocab_word": self._real_vocab_word,
            "use_dual":        self.use_dual,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        logger.info(f"[tfidf] vectorizer sauvegardé → {path}")
        print(f"  [tfidf] vectorizer sauvegardé → {path}")

    def load_fitted_state(self, path: str) -> None:
        """
        Charge le vectorizer depuis pkl et reconstruit le MLP (poids aléatoires).
        Les poids entraînés sont chargés séparément depuis best_model.pt par trainer.
        MIT L2 — Cross-domain : vocab amazon_google → encode dblp_acm.
        """
        path = Path(path)
        if not path.exists():
            raise ModelError(
                f"Fichier vectorizer introuvable : {path}",
                hint="Lancer d'abord l'entraînement amazon_google (option [3])."
            )
        with open(path, "rb") as f:
            payload = pickle.load(f)

        if isinstance(payload, dict):
            self._vectorizer      = payload["vectorizer"]
            real_vocab            = payload["real_vocab"]
            # C7 — [S13] Dual : charge le vectorizer word si présent dans le pkl
            self._vectorizer_word = payload.get("vectorizer_word", None)
            self._real_vocab_word = int(payload.get("real_vocab_word", 0) or 0)
        else:
            # Ancien format : vectorizer seul (rétro-compatibilité)
            self._vectorizer      = payload
            real_vocab            = len(self._vectorizer.vocabulary_)
            self._vectorizer_word = None
            self._real_vocab_word = 0

        # Sync use_dual avec ce qui est réellement dans le pkl — indispensable pour
        # le holdout cross-domain : le modèle est construit depuis la config dblp
        # (use_dual=False) mais le pkl amazon a un word vectorizer (use_dual=True).
        # Sans ce sync, encode() n'applique pas le word branch → shape mismatch MLP.
        self.use_dual = (self._vectorizer_word is not None and self._real_vocab_word > 0)
        self._build_mlp(real_vocab, self._real_vocab_word)
        self._is_fitted = True
        logger.info(f"[tfidf] vectorizer chargé ← {path}")
        print(f"  [tfidf] vectorizer chargé ← {path}")

    # ──────────────────────────────────────────────────────────────────────────
    #  reset_parameters() — MIT L1 : reproductibilité seed=42
    # ──────────────────────────────────────────────────────────────────────────
    def reset_parameters(self, seed: int = 42) -> None:
        """
        Réinitialise les poids MLP + recrée le vectorizer vierge.

        MIT L1 — Reproductibilité :
          même seed → mêmes poids initiaux → runs comparables.
          Utilisé par Optuna (deepcopy + reset entre trials).

        IMPORTANT : après reset, needs_fit=True → fit() requis à nouveau.
        """
        # MIT L1 — Seed pour reproductibilité totale
        torch.manual_seed(seed)

        # Réinitialise le MLP — compatible Sequential et _ResidualMLP
        if self.mlp is not None:
            if hasattr(self.mlp, "reset_parameters"):
                # _ResidualMLP possède sa propre méthode reset_parameters()
                self.mlp.reset_parameters()
            else:
                # nn.Sequential — itère sur les couches
                for layer in self.mlp:
                    if hasattr(layer, "reset_parameters"):
                        layer.reset_parameters()

        # C5 — Reset temperature à _temperature_init (R01 : pas de valeur en dur)
        # Garantit comparaison fair entre les 4 losses (même init)
        _t_init = getattr(self, "_temperature_init", 5.0)
        self.temperature.data.fill_(_t_init)

        # Recrée le vectorizer char vierge — doit être refitté
        self._vectorizer = TfidfVectorizer(
            max_features = self.vocab_size,
            analyzer     = self.analyzer,
            ngram_range  = self.ngram_range,
            min_df       = self.min_df,
            sublinear_tf = self.sublinear_tf,
        )
        # C7 — [S13] Recrée le vectorizer word vierge si dual activé
        if self.use_dual:
            self._vectorizer_word = TfidfVectorizer(
                max_features = self.vocab_size_word,
                analyzer     = "word",
                ngram_range  = self.ngram_range_word,
                stop_words   = self.stop_words_word,
                min_df       = self.min_df,
                sublinear_tf = self.sublinear_tf,
            )

        self._is_fitted = False
        # Si le vocab réel est connu, on reconstruit le MLP avec le seed
        # (Optuna : deepcopy + reset → même poids initiaux reproductibles)
        if self._real_vocab is not None:
            self._build_mlp(self._real_vocab, self._real_vocab_word or 0)
        else:
            self.mlp = None  # sera construit par fit() → _build_mlp()

    # ──────────────────────────────────────────────────────────────────────────
    #  get_model_info() — pour tracker.py / MLflow
    # ──────────────────────────────────────────────────────────────────────────
    def get_model_info(self) -> dict:
        """
        Retourne le dict d'information modèle pour MLflow et tracker.py.
        Logué dans le Parent Run MLflow au démarrage de l'entraînement.
        """
        n_params = (sum(p.numel() for p in self.mlp.parameters())
                    if self.mlp is not None else 0) + 1  # +1 temperature parameter
        in_dim   = (self._real_vocab or 0) + (self._real_vocab_word or 0)
        mlp_arch = (
            f"_ResidualMLP([char+word]={in_dim}→{self.hidden_dim*2}→{self.hidden_dim}→{self.hidden_dim}+skip)"
            if self.use_deep_mlp
            else f"Sequential([char+word]={in_dim}→{self.hidden_dim}→{self.hidden_dim})"
        )
        return {
            "model_name":           self.model_name,
            "emb_dim":              self.emb_dim,          # 0 — tfidf, pas d'embedding discret
            "vocab_type":           self.vocab_type,        # "text" — texte brut (TF-IDF, pas ids)
            "needs_fit":            self.needs_fit,
            "use_deep_mlp":         self.use_deep_mlp,
            "mlp_architecture":     mlp_arch,
            # C7 — dual-vectorizer info
            "tfidf_use_dual":       self.use_dual,
            "tfidf_vocab_size":     self.vocab_size,
            "tfidf_vocab_reel":     self._real_vocab,
            "tfidf_vocab_size_word":self.vocab_size_word   if self.use_dual else 0,
            "tfidf_vocab_reel_word":self._real_vocab_word  if self.use_dual else 0,
            "tfidf_stop_words":     str(self.stop_words_word) if self.use_dual else "N/A",
            "tfidf_analyzer":       self.analyzer,
            "tfidf_ngram_range":    str(self.ngram_range),
            "tfidf_ngram_range_word":str(self.ngram_range_word) if self.use_dual else "N/A",
            "tfidf_min_df":         self.min_df,
            "tfidf_sublinear_tf":   self.sublinear_tf,
            "hidden_dim":           self.hidden_dim,
            "dropout_rate":         self.dropout_rate,
            "n_params":             n_params,
            "temperature":          float(self.temperature.data.clamp(0.1, 5.0).item()),
            "mit_l1": (
                "TF-IDF char_wb[2,4]+word[1,2](stop_words) + Deep ResidualMLP + Zéro leakage"
                if self.use_dual else
                "TF-IDF char_wb ngram[2,4] + Deep ResidualMLP(3 couches + skip) + Zéro leakage"
            ),
            "mit_l2": (
                "F.normalize(p=2) L2 sphere + Siamese poids partagés + min_df=2 généralisation"
            ),
        }

    # ──────────────────────────────────────────────────────────────────────────
    #  from_config() — factory classmethod
    # ──────────────────────────────────────────────────────────────────────────
    @classmethod
    def from_config(cls, config: dict, model_name: str = "tfidf"):
        """
        Instancie TFIDFEncoder depuis le dict config YAML.
        MIT L1 : zéro valeur en dur — tout depuis config.get().
        Utilisé par build_model() et dans les tests.
        """
        return cls(config, model_name)


# ==============================================================================
#  FONCTIONS MODULE — interface trainer + main
# ==============================================================================

def build_model(config: dict) -> TFIDFEncoder:
    """
    Factory utilisée par core/trainer.py.
    Signature standardisée : build_model(config) → nn.Module.
    """
    return TFIDFEncoder.from_config(config, "tfidf")


def run_tfidf(config, yaml_path: str, mode: str = "normal") -> dict:
    """
    Lance l'entraînement complet via core/trainer.py.

    Le Trainer gère TOUT :
      - model.fit(train_texts) si needs_fit=True       (MIT L1 zéro leakage)
      - Boucle epoch train/val                          (MIT L1 backprop)
      - tracker.start/end_parent_run()                  (MLflow Parent Run)
      - tracker.start/end_child_run()  par loss         (MLflow Child Run)
      - tracker.log_epoch_detail()     → logs/run_{loss}.log
      - tracker.log_epoch_progress()   → barre \r console + ETA
      - tracker.log_batch_progress()   → barre batch \r
      - tracker.save_run_report()      → run_report.json agrégé
      - tracker.print_loss_summary()   → tableau console fin loss
      - evaluator.evaluate()           → dict 30 clés après chaque epoch
      - model.save_fitted_state()      → pkl vectorizer après fit()
      - torch.save(best_model.pt)      → meilleur modèle

    Returns:
        dict { loss_name → dict métriques (30 clés evaluator) }
    """
    from core.trainer import Trainer
    trainer = Trainer(config, build_model, "tfidf", yaml_path, mode=mode)
    return trainer.run()


# ==============================================================================
#  CLI — UTILITAIRES D'AFFICHAGE
# ==============================================================================

_W = 64  # largeur console

def _sep(char="═"):
    return char * _W

def _print_header():
    print()
    print(_sep())
    print("  models/tfidf.py [16/27] — TF-IDF Baseline Siamese")
    print("  Record Linkage — Yacine Nobicho — Université d'Oran 1")
    print(f"  {'─' * (_W - 2)}")
    print("  MIT L1 : Feature Engineering TF-IDF + MLP + Zéro Leakage")
    print("  MIT L2 : L2-normalize (p=2) + Siamese Network")
    print(_sep())

def _print_results_table(results: dict, dataset_name: str,
                          targets: dict = None) -> None:
    """
    Tableau Composite/AUC/F1/Recall/Status par loss.
    Compatible avec le dict retourné par trainer.run().
    """
    print()
    print(_sep())
    print(f"  RÉSULTATS tfidf — {dataset_name.upper()}")
    print(_sep())

    col = f"  {'Loss':<15} │ {'Composite':>9} │ {'AUC':>6} │ " \
          f"{'F1':>6} │ {'Recall':>7} │ Status"
    divider = f"  {'─'*15}─┼─{'─'*9}─┼─{'─'*6}─┼─" \
              f"{'─'*6}─┼─{'─'*7}─┼─{'─'*9}"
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
        status = metrics.get("status",    "—")
        # Indicateur visuel ✅/⚠️
        flag = "✅" if status == "GOOD" else ("❌" if status == "COLLAPSE" else "⚠️ ")
        print(
            f"  {loss_name:<15} │ {comp:>9.4f} │ {auc:>6.4f} │ "
            f"{f1:>6.4f} │ {recall:>7.4f} │ {flag} {status}"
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
            f"{f'≥{t_f}':>6} │ {f'≥{t_r}':>7} │"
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


def _print_delta(
    composite_amazon: float,
    composite_dblp: float,
    composite_restaurants: float = None,
) -> None:
    """
    Delta de généralisation cross-domain — MIT L2 argument jury.
    Affiche le delta vs amazon_google (primaire) ET vs restaurants (si disponible).
    """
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
    base = f"results/{dataset_name}/tfidf"
    print()
    print(_sep('─'))
    print("  FICHIERS SAUVEGARDÉS par tracker.py :")
    print(f"  logs/              → {base}/logs/run_bce.log")
    print(f"                     → {base}/logs/run_focal.log")
    print(f"                     → {base}/logs/run_contrastive.log")
    print(f"                     → {base}/logs/run_triplet.log")
    print(f"  métriques JSON     → {base}/metrics_{{loss}}.json")
    print(f"  run report         → {base}/run_report.json")
    print(f"  best model         → {base}/best_model.pt")
    print(f"  vectorizer pkl     → results/{dataset_name}/cache/tfidf_vectorizer.pkl")
    print(f"  graphiques         → {base}/plots/*.png  (via viz/plots.py)")
    print(f"  MLflow             → http://localhost:5000  (experiment: record_linkage_{dataset_name})")
    print(_sep('─'))


# ==============================================================================
#  CLI — 15 TESTS MIT (T1→T15)
# ==============================================================================

def _run_tests() -> bool:
    """
    15 tests MIT — validés avant tout entraînement.
    Correspond à Phase C (exécution) de notre méthode de travail.

    Retourne True si tous passent, False sinon.
    Chaque test affiche [OK] ou [!!] — cohérent avec tous nos fichiers.
    """
    print()
    print(_sep('─'))
    print("  TESTS T01→T15 — MIT L1 + L2")
    print(_sep('─'))

    passed = 0
    failed = 0

    # ── Config minimale pour les tests ──────────────────────────────────────
    # dropout_rate=0.0 pour rendre encode() déterministe en mode eval
    cfg = {
        "preprocessor": {
            "tfidf_vocab_size":   500,
            "tfidf_analyzer":     "char_wb",
            "tfidf_ngram_range":  [2, 3],
            "tfidf_min_df":       1,
            "tfidf_sublinear_tf": True,
        },
        "models": {
            "tfidf": {
                "training": {
                    "hidden_dim":    64,
                    "dropout":       0.0,  # clé correcte (dropout_rate était ignoré)
                }
            }
        },
    }

    train_texts = [
        "Pizza Roma via del corso centro",
        "Burger King Times Square Manhattan",
        "Sushi Bar Ginza Tokyo Japan",
        "Le Petit Bistro Paris France",
        "Tacos El Rey Mexico City",
        "Indian Palace Curry House London",
    ]
    val_texts   = ["New restaurant downtown avenue", "Old spaghetti factory"]
    test_texts  = ["Completely unseen restaurant text description"]

    def ok(n, msg):
        nonlocal passed
        passed += 1
        print(f"  [T{n:02d}][OK] {msg}")

    def fail(n, msg, err):
        nonlocal failed
        failed += 1
        print(f"  [T{n:02d}][!!] {msg}")
        print(f"         Erreur : {err}")

    # ──────────────────────────────────────────────────────────────────────
    # T01 — ModelError héritée correcte (message + hint)
    # ──────────────────────────────────────────────────────────────────────
    try:
        err = ModelError("message test", hint="conseil test")
        assert "message test" in str(err)
        ok(1, "ModelError héritée — message + hint correct")
    except Exception as e:
        fail(1, "ModelError héritée", e)

    # ──────────────────────────────────────────────────────────────────────
    # T02 — needs_fit=True + _is_fitted=False après __init__
    # MIT L1 — signal pour trainer.py
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = TFIDFEncoder.from_config(cfg)
        assert model.needs_fit is True,    "needs_fit devrait être True"
        assert model._is_fitted is False,  "_is_fitted devrait être False"
        ok(2, "needs_fit=True + _is_fitted=False après __init__ — MIT L1")
    except Exception as e:
        fail(2, "needs_fit initial", e)

    # ──────────────────────────────────────────────────────────────────────
    # T03 — encode() sans fit() → ModelError (guard MIT L1)
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = TFIDFEncoder.from_config(cfg)
        raised = False
        try:
            model.encode("test text sans fit")
        except ModelError:
            raised = True
        assert raised, "ModelError non levée — guard manquant"
        ok(3, "encode() sans fit() → ModelError — MIT L1 guard")
    except Exception as e:
        fail(3, "guard encode() sans fit()", e)

    # ──────────────────────────────────────────────────────────────────────
    # T04 — fit() → _is_fitted=True + vectorizer construit
    # MIT L1 — Zéro leakage : fit sur train UNIQUEMENT
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = TFIDFEncoder.from_config(cfg)
        model.fit(train_texts)
        assert model._is_fitted is True
        assert hasattr(model._vectorizer, "vocabulary_")
        assert len(model._vectorizer.vocabulary_) > 0
        n_tokens = len(model._vectorizer.vocabulary_)
        ok(4, f"fit() → _is_fitted=True + {n_tokens} tokens — MIT L1 leakage")
    except Exception as e:
        fail(4, "fit() résultat", e)

    # ──────────────────────────────────────────────────────────────────────
    # T05 — encode() shape [batch, hidden_dim]
    # MIT L1 — forward pass shape correcte
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = TFIDFEncoder.from_config(cfg)
        model.fit(train_texts)
        model.eval()
        with torch.no_grad():
            out = model.encode(train_texts[:3])
        expected = (3, 64)
        assert out.shape == expected, f"Shape {out.shape} ≠ {expected}"
        ok(5, f"encode() → Tensor{list(out.shape)} [batch, hidden_dim] — MIT L1")
    except Exception as e:
        fail(5, "encode() shape", e)

    # ──────────────────────────────────────────────────────────────────────
    # T06 — encode() L2-normalisé → norme ≈ 1.0
    # MIT L2 — Metric Learning : sphère unité obligatoire
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = TFIDFEncoder.from_config(cfg)
        model.fit(train_texts)
        model.eval()
        with torch.no_grad():
            out   = model.encode(train_texts[:4])
            norms = torch.norm(out, p=2, dim=1)
        assert torch.allclose(norms, torch.ones(4), atol=1e-5), \
            f"Normes : {norms.tolist()}"
        ok(6, f"L2-normalize → normes≈1.0 {[f'{n:.5f}' for n in norms.tolist()[:2]]} — MIT L2")
    except Exception as e:
        fail(6, "L2-normalize", e)

    # ──────────────────────────────────────────────────────────────────────
    # T07 — forward() score ∈ [0, 1]
    # MIT L1 — sigmoid final
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = TFIDFEncoder.from_config(cfg)
        model.fit(train_texts)
        model.eval()
        with torch.no_grad():
            score = model(train_texts[:2], train_texts[2:4])
        assert score.min() >= 0.0 and score.max() <= 1.0, \
            f"Score hors [0,1] : {score.tolist()}"
        ok(7, f"forward() score ∈ [0,1] → {score.tolist()} — MIT L1 sigmoid")
    except Exception as e:
        fail(7, "forward() score range", e)

    # ──────────────────────────────────────────────────────────────────────
    # T08 — texte identique → cosine ≈ 1.0 → sigmoid ≈ 0.731
    # MIT L1 — Baseline : même texte → même embedding → cosine = 1.0
    # NOTE : sigmoid(cosine=1.0) = 0.731 — pas > 0.90.
    # On vérifie cosine ≈ 1.0 (le vrai critère de similarité parfaite).
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = TFIDFEncoder.from_config(cfg)
        model.fit(train_texts)
        model.eval()
        txt = ["Pizza Roma via del corso centro"]
        with torch.no_grad():
            emb_a  = model.encode(txt)
            emb_b  = model.encode(txt)
            cosine = F.cosine_similarity(emb_a, emb_b).item()
            score  = torch.sigmoid(torch.tensor(cosine)).item()
        # Texte identique → embeddings identiques → cosine = 1.0
        assert cosine > 0.999, f"Cosine identique : {cosine:.6f} ≠ 1.0"
        assert score  > 0.70,  f"Sigmoid identique : {score:.4f} < 0.70"
        ok(8, f"cosine identique={cosine:.5f}≈1.0 sigmoid={score:.4f} — MIT L1 baseline")
    except Exception as e:
        fail(8, "score texte identique", e)

    # ──────────────────────────────────────────────────────────────────────
    # T09 — score(identique) > score(différent)
    # MIT L1 — pouvoir discriminant de l'encodeur
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = TFIDFEncoder.from_config(cfg)
        model.fit(train_texts)
        model.eval()
        with torch.no_grad():
            e_pizza_1 = model.encode(["Pizza Roma via del corso centro"])
            e_pizza_2 = model.encode(["Pizza Roma via del corso centro"])
            e_sushi   = model.encode(["Sushi Bar Ginza Tokyo Japan"])
            s_same = torch.sigmoid(F.cosine_similarity(e_pizza_1, e_pizza_2)).item()
            s_diff = torch.sigmoid(F.cosine_similarity(e_pizza_1, e_sushi)).item()
        assert s_same > s_diff, \
            f"same={s_same:.4f} ≤ diff={s_diff:.4f} — discriminant insuffisant"
        ok(9, f"same={s_same:.4f} > diff={s_diff:.4f} — MIT L1 discriminant")
    except Exception as e:
        fail(9, "score discriminant", e)

    # ──────────────────────────────────────────────────────────────────────
    # T10 — reset_parameters(42) → _is_fitted=False
    # MIT L1 — reproductibilité Optuna (deepcopy + reset)
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = TFIDFEncoder.from_config(cfg)
        model.fit(train_texts)
        assert model._is_fitted is True
        model.reset_parameters(42)
        assert model._is_fitted is False, "_is_fitted devrait être False après reset"
        ok(10, "reset_parameters(42) → _is_fitted=False — MIT L1 reproductibilité")
    except Exception as e:
        fail(10, "reset_parameters → _is_fitted=False", e)

    # ──────────────────────────────────────────────────────────────────────
    # T11 — reset_parameters(42) × 2 → mêmes poids MLP
    # MIT L1 — seed=42 → déterminisme total
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = TFIDFEncoder.from_config(cfg)
        model.fit(train_texts)        # MLP construit (vocab réel connu)
        model.reset_parameters(42)
        # Accès premier Linear compatible _ResidualMLP et nn.Sequential
        if isinstance(model.mlp, _ResidualMLP):
            first_linear = model.mlp.main[0]   # _ResidualMLP : branche main
        else:
            first_linear = model.mlp[0]         # nn.Sequential
        w1 = first_linear.weight.data.clone()
        model.reset_parameters(42)
        if isinstance(model.mlp, _ResidualMLP):
            first_linear = model.mlp.main[0]
        else:
            first_linear = model.mlp[0]
        w2 = first_linear.weight.data.clone()
        assert torch.allclose(w1, w2), \
            "Poids différents après même seed — non reproductible"
        ok(11, "seed=42 × 2 → poids MLP identiques — MIT L1 seed")
    except Exception as e:
        fail(11, "reproductibilité seed=42", e)

    # ──────────────────────────────────────────────────────────────────────
    # T12 — save_fitted_state() / load_fitted_state() → persistent
    # MIT L1 — persistance vectorizer entre sessions
    # ──────────────────────────────────────────────────────────────────────
    try:
        import tempfile
        model = TFIDFEncoder.from_config(cfg)
        model.fit(train_texts)
        with tempfile.TemporaryDirectory() as tmp:
            pkl_path = os.path.join(tmp, "cache", "tfidf_vectorizer.pkl")
            model.save_fitted_state(pkl_path)
            assert os.path.exists(pkl_path), "Fichier pkl non créé"

            model2 = TFIDFEncoder.from_config(cfg)
            model2.load_fitted_state(pkl_path)
            assert model2._is_fitted is True

            # pkl = vectorizer seul (P5) — MLP weights chargés séparément
            # Simule ce que fait trainer : torch.load(best_model.pt)
            model2.mlp.load_state_dict(model.mlp.state_dict())

            model.eval(); model2.eval()
            with torch.no_grad():
                out1 = model.encode(val_texts)
                out2 = model2.encode(val_texts)
            assert torch.allclose(out1, out2, atol=1e-5), \
                "Sorties différentes après reload pkl + MLP weights"
        ok(12, "save/load_fitted_state() → vectorizer pkl + MLP reload → sorties ≡")
    except Exception as e:
        fail(12, "save/load_fitted_state()", e)

    # ──────────────────────────────────────────────────────────────────────
    # T13 — encode() strings vides → pas de crash, shape correcte
    # MIT L1 — stabilité numérique (guard NaN)
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = TFIDFEncoder.from_config(cfg)
        model.fit(train_texts)
        model.eval()
        with torch.no_grad():
            out = model.encode(["", "   ", "x"])
        assert out.shape == (3, 64), f"Shape {out.shape} ≠ (3, 64)"
        assert not torch.isnan(out).any(),  "NaN détecté"
        assert not torch.isinf(out).any(),  "Inf détecté"
        ok(13, f"strings vides → shape{list(out.shape)}, zéro NaN/Inf — MIT L1 stabilité")
    except Exception as e:
        fail(13, "strings vides stabilité", e)

    # ──────────────────────────────────────────────────────────────────────
    # T14 — get_model_info() complet (needs_fit + MIT keys)
    # MIT L1 — informations MLflow tracker
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = TFIDFEncoder.from_config(cfg)
        info  = model.get_model_info()
        assert info["needs_fit"]   is True,    "needs_fit absent"
        assert info["model_name"] == "tfidf",  "model_name incorrect"
        assert "hidden_dim"   in info,          "hidden_dim absent"
        assert "n_params"     in info,          "n_params absent"
        assert "mit_l1"       in info,          "mit_l1 absent"
        assert "mit_l2"       in info,          "mit_l2 absent"
        ok(14, f"get_model_info() — {len(info)} clés — needs_fit=True — {info['n_params']} params")
    except Exception as e:
        fail(14, "get_model_info()", e)

    # ──────────────────────────────────────────────────────────────────────
    # T15 — fit(train) → encode(val/test) fonctionne sans crash
    # MIT L1 — Zéro data leakage : le vectorizer n'a vu que train
    # Le TF-IDF utilise UNK implicitement pour les tokens inconnus (idf=0)
    # ──────────────────────────────────────────────────────────────────────
    try:
        model = TFIDFEncoder.from_config(cfg)
        # MIT L1 — fit UNIQUEMENT sur train — règle absolue
        model.fit(train_texts)
        model.eval()
        with torch.no_grad():
            # Val et test contiennent des textes JAMAIS vus pendant fit()
            out_val  = model.encode(val_texts)   # textes non vus
            out_test = model.encode(test_texts)  # texte complètement nouveau
        assert out_val.shape[1]  == 64, f"Shape val  : {out_val.shape}"
        assert out_test.shape[1] == 64, f"Shape test : {out_test.shape}"
        assert not torch.isnan(out_val).any(),  "NaN dans val"
        assert not torch.isnan(out_test).any(), "NaN dans test"
        ok(15, "fit(train) → encode(val/test) OK — MIT L1 zéro leakage absolu")
    except Exception as e:
        fail(15, "zéro leakage val/test", e)

    # ── Bilan tests ────────────────────────────────────────────────────────
    print(_sep('─'))
    total = passed + failed
    if failed == 0:
        print(f"  ✅  {passed}/{total} tests passés — tfidf.py validé Phase B")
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

    Le Trainer gère TOUT le tracking (MLflow + logs + progress bars) :
      tracker.start_parent_run()     → Parent Run MLflow + timer global
      tracker.log(model_info)        → params dans MLflow
      Pour chaque loss :
        tracker.start_child_run()    → Child Run MLflow + timer loss
        Pour chaque epoch :
          tracker.log_epoch_progress() → barre \r console + ETA (E13)
          Pour chaque batch :
            tracker.log_batch_progress() → barre \r console (E14)
          evaluator.evaluate()          → dict 30 clés
          tracker.log_epoch_detail()    → logs/run_{loss}.log (E4)
        tracker.print_loss_summary()   → tableau console fin loss
        tracker.end_child_run()        → durée loss + résumé
        tracker.save_artifacts()       → metrics_{loss}.json + pkl
      tracker.save_run_report()      → run_report.json agrégé
      tracker.end_parent_run()       → best loss + decision + durée totale

    Phase C de notre méthode : exécution réelle → lecture résultats → décision.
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
    print(f"  ENTRAÎNEMENT tfidf — {dataset_name.upper()}")
    print(f"  Config    : {yaml_path}")
    print(f"  MIT L1    : fit(train) → zéro leakage + MLP backprop")
    print(f"  MIT L2    : L2-normalize + Siamese poids partagés")
    print(f"  Tracker   : MLflow + logs/run_{{loss}}.log + run_report.json")
    print(_sep())
    print("  Démarrage Trainer...")

    t0 = time.time()
    try:
        cfg     = Config(dataset_name)
        results = run_tfidf(cfg, yaml_path)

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

        # ── Persistance composite pour delta holdout ───────────────────────
        if dataset_name in ("restaurants", "amazon_google"):
            best_comp = max(
                (v.get("composite", 0.0) for v in results.values()
                 if isinstance(v, dict)),
                default=0.0
            )
            comp_cache = Path(f"results/{dataset_name}/cache/tfidf_best_composite.txt")
            comp_cache.parent.mkdir(parents=True, exist_ok=True)
            comp_cache.write_text(str(best_comp))
            print(f"  → composite {dataset_name} sauvegardé : {best_comp:.4f}")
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
      Résultats sauvegardés dans results/{dataset}/tfidf/tuned/{loss}/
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
        tracker = Tracker(cfg, "tfidf", mode="tuned")
        tuner   = Tuner(cfg, tracker, yaml_path, mode="tuned")

        print("  Démarrage Optuna...")
        best_params = tuner.run(build_model, "tfidf")

        if best_params:
            print()
            print("  Optuna terminé — meilleurs paramètres trouvés :")
            for strategy, params in best_params.items():
                print(f"    {strategy}: {params}")
        else:
            print("  [!!] Aucun best_params retourné — vérifier le log Optuna")

        # Entraînement final avec les meilleurs params (mode="tuned")
        print()
        print(_sep())
        print(f"  ENTRAÎNEMENT TUNÉ — {dataset_name.upper()}")
        print(f"  Mode     : tuned → best_params Optuna injectés dans config")
        print(f"  Résultats: results/{dataset_name}/tuned/tfidf/")
        print(_sep())

        # BUG-FIX #4 — appliquer les best_params Optuna à cfg_tuned
        # Sans ce fix : cfg_tuned recharge le YAML sans les best_params
        # → tuned run identique à normal run (hyperparams YAML par défaut)
        cfg_tuned = Config(dataset_name)
        if best_params:
            n_applied = 0
            for strategy_name, params in best_params.items():
                if params:
                    tuner._apply_best_params(params, "tfidf", cfg_tuned)
                    n_applied += 1
            if n_applied:
                print(f"  Best params appliqués ({n_applied} stratégies) → config tuned prête")
                # Résumé des params effectifs
                lr_eff  = cfg_tuned._cfg.get("models", {}).get("tfidf", {}).get("training", {}).get("lr", "N/A")
                bs_eff  = cfg_tuned._cfg.get("models", {}).get("tfidf", {}).get("training", {}).get("batch_size", "N/A")
                print(f"     lr={lr_eff}  batch_size={bs_eff}")
        else:
            print("  [!] Aucun best_params — tuned = YAML defaults (Optuna n'a pas convergé)")

        results = run_tfidf(cfg_tuned, yaml_path, mode="tuned")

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

def _holdout_get_best_composite(results: dict) -> float:
    """Extrait le meilleur composite dblp depuis les résultats du trainer."""
    return max(
        (v.get("composite", 0.0) for v in results.values() if isinstance(v, dict)),
        default=0.0,
    )


def _holdout_get_rest_composite(results: dict) -> float | None:
    """Extrait composite restaurants injecté par trainer._run_holdout (additional_sources)."""
    for v in results.values():
        if isinstance(v, dict) and "composite_restaurants_ref" in v:
            return v["composite_restaurants_ref"]
    return None


def _print_holdout_comparison(
    normal:  dict | None,
    tuned:   dict | None,
    ref_amazon_normal:  float,
    ref_amazon_tuned:   float,
    ref_rest_normal:    float | None,
    ref_rest_tuned:     float | None,
) -> None:
    """
    Affiche la comparaison côte à côte normal vs tuned sur dblp_acm.
    Chaque côté montre composite/AUC/F1/Recall + delta vs amazon + delta vs restaurants.
    """
    def _best_metrics(results: dict) -> dict:
        """Retourne les métriques de la best loss."""
        best, best_comp = {}, -1.0
        for v in (results or {}).values():
            if isinstance(v, dict) and v.get("composite", 0.0) > best_comp:
                best_comp = v["composite"]
                best = v
        return best

    mn = _best_metrics(normal)
    tn = _best_metrics(tuned)

    def _fmt(v, key, fmt=".4f"):
        x = v.get(key)
        return f"{x:{fmt}}" if x is not None else "  N/A "

    def _delta_str(comp_dblp, comp_ref):
        if comp_dblp is None or comp_ref is None:
            return "  N/A "
        d = comp_dblp - comp_ref
        return f"{d:+.4f}"

    def _verdict_short(comp_dblp, comp_ref):
        if comp_dblp is None or comp_ref is None:
            return ""
        d = comp_dblp - comp_ref
        if d > -0.05:   return "EXCELLENT"
        if d >= -0.15:  return "ACCEPTABLE"
        return "SURAPPRENTISSAGE"

    mn_comp = mn.get("composite")
    tn_comp = tn.get("composite") if tn else None

    print()
    print(_sep())
    print("  COMPARAISON HOLDOUT dblp_acm — Normal vs Tuned")
    print(_sep())
    print(f"  {'Métrique':<22} {'NORMAL':>12}  {'TUNED':>12}  {'Gain':>8}")
    print(_sep('─'))

    for key, label in [
        ("composite",  "Composite"),
        ("auc",        "AUC"),
        ("f1",         "F1"),
        ("recall",     "Recall"),
        ("precision",  "Precision"),
    ]:
        nv = mn.get(key)
        tv = tn.get(key) if tn else None
        nv_s = f"{nv:.4f}" if nv is not None else "  N/A "
        tv_s = f"{tv:.4f}" if tv is not None else "  N/A "
        gain = f"{tv - nv:+.4f}" if (nv is not None and tv is not None) else "  N/A "
        print(f"  {label:<22} {nv_s:>12}  {tv_s:>12}  {gain:>8}")

    print(_sep('─'))
    print(f"  {'Delta vs amazon (normal)':<22} {_delta_str(mn_comp, ref_amazon_normal):>12}  {'':>12}  {_verdict_short(mn_comp, ref_amazon_normal)}")
    if tuned:
        print(f"  {'Delta vs amazon (tuned)':<22} {'':>12}  {_delta_str(tn_comp, ref_amazon_tuned):>12}  {_verdict_short(tn_comp, ref_amazon_tuned)}")
    if ref_rest_normal is not None:
        print(f"  {'Delta vs restau (normal)':<22} {_delta_str(mn_comp, ref_rest_normal):>12}  {'':>12}  {_verdict_short(mn_comp, ref_rest_normal)}")
    if tuned and ref_rest_tuned is not None:
        print(f"  {'Delta vs restau (tuned)':<22} {'':>12}  {_delta_str(tn_comp, ref_rest_tuned):>12}  {_verdict_short(tn_comp, ref_rest_tuned)}")

    print(_sep('─'))
    if mn_comp is not None and tn_comp is not None:
        overall_gain = tn_comp - mn_comp
        winner = "TUNED" if overall_gain > 0 else ("NORMAL" if overall_gain < 0 else "ÉGALITÉ")
        print(f"  Meilleur modèle : {winner}  (gain composite = {overall_gain:+.4f})")
    elif tn_comp is None:
        print("  Tuned non disponible — entraîne d'abord avec Optuna [5] ou [6]")
    print(_sep())


def _run_holdout() -> None:
    """
    Holdout dblp_acm — évalue NORMAL et TUNED côte à côte.

    Vocab (pkl vectorizer) = identique pour les deux modes.
    Poids model.pt = différents (normal = hyperparams YAML, tuned = best Optuna).

    Sources évaluées :
      - amazon_google (primaire)     → delta principal MIT L2
      - restaurants (supplémentaire) → delta cross-domain bonus
    """
    import json as _json

    pkl_amazon = Path("results/amazon_google/cache/tfidf_vectorizer.pkl")
    pkl_rest   = Path("results/restaurants/cache/tfidf_vectorizer.pkl")

    # ── Détection modèles disponibles ────────────────────────────────────────
    def _has_mode(dataset: str, mode: str) -> bool:
        return any(
            Path(f"results/{dataset}/tfidf/{mode}/{loss}/model.pt").exists()
            for loss in ["bce", "focal", "contrastive", "triplet"]
        )

    def _best_composite_for_mode(dataset: str, mode: str) -> float:
        best = 0.0
        for loss in ["bce", "focal", "contrastive", "triplet"]:
            mp = Path(f"results/{dataset}/tfidf/{mode}/{loss}/metrics.json")
            if mp.exists():
                try:
                    with open(mp) as f:
                        best = max(best, _json.load(f).get("composite", 0.0))
                except Exception:
                    pass
        return best

    has_normal_ag   = _has_mode("amazon_google", "normal")
    has_tuned_ag    = _has_mode("amazon_google", "tuned")
    has_normal_rest = _has_mode("restaurants",   "normal") and pkl_rest.exists()
    has_tuned_rest  = _has_mode("restaurants",   "tuned")  and pkl_rest.exists()

    print()
    print(_sep())
    print("  HOLDOUT dblp_acm — MIT L2 Cross-Domain · Normal vs Tuned")
    print("  Vocab (pkl) : identique pour les deux modes")
    print(_sep('─'))
    print(f"  amazon normal  : {'✅ disponible' if has_normal_ag   else '❌ manquant — lance [3]'}")
    print(f"  amazon tuned   : {'✅ disponible' if has_tuned_ag    else '❌ manquant — lance [6]'}")
    print(f"  restau normal  : {'✅ disponible' if has_normal_rest else '❌ manquant — lance [2]'}")
    print(f"  restau tuned   : {'✅ disponible' if has_tuned_rest  else '❌ manquant — lance [5]'}")
    print(_sep())

    if not has_normal_ag and not has_tuned_ag:
        print("  [!!] Aucun modèle amazon_google trouvé — lance d'abord [3]")
        return
    if not pkl_amazon.exists():
        print(f"  [!!] Vectorizer amazon absent : {pkl_amazon}")
        print("       Lance d'abord [3] amazon_google")
        return

    # Référence composite source pour delta
    ref_amazon_normal = _best_composite_for_mode("amazon_google", "normal")
    ref_amazon_tuned  = _best_composite_for_mode("amazon_google", "tuned")
    ref_rest_normal   = _best_composite_for_mode("restaurants",   "normal") if has_normal_rest else None
    ref_rest_tuned    = _best_composite_for_mode("restaurants",   "tuned")  if has_tuned_rest  else None

    targets_holdout = {"composite": 0.70, "auc": 0.73, "f1": 0.68, "recall": 0.65}
    results_normal  = None
    results_tuned   = None
    t0 = time.time()

    try:
        from core.config import Config

        # ── Évaluation mode NORMAL ────────────────────────────────────────────
        if has_normal_ag:
            print()
            print(_sep('─'))
            print("  [1/2] Évaluation NORMAL")
            print(_sep('─'))
            cfg_n = Config("dblp_acm")
            results_normal = run_tfidf(cfg_n, "config/dblp_acm.yaml", mode="normal")
            _print_results_table(results_normal, "dblp_acm (normal)", targets_holdout)

        # ── Évaluation mode TUNED ─────────────────────────────────────────────
        if has_tuned_ag:
            print()
            print(_sep('─'))
            print("  [2/2] Évaluation TUNED")
            print(_sep('─'))
            cfg_t = Config("dblp_acm")
            results_tuned = run_tfidf(cfg_t, "config/dblp_acm.yaml", mode="tuned")
            _print_results_table(results_tuned, "dblp_acm (tuned)", targets_holdout)

        # ── Comparaison côte à côte ───────────────────────────────────────────
        # Restaurants composite depuis les métriques injectées par additional_sources
        if results_normal:
            r = _holdout_get_rest_composite(results_normal)
            if r is not None:
                ref_rest_normal = r
        if results_tuned:
            r = _holdout_get_rest_composite(results_tuned)
            if r is not None:
                ref_rest_tuned = r

        _print_holdout_comparison(
            normal            = results_normal,
            tuned             = results_tuned,
            ref_amazon_normal = ref_amazon_normal,
            ref_amazon_tuned  = ref_amazon_tuned,
            ref_rest_normal   = ref_rest_normal,
            ref_rest_tuned    = ref_rest_tuned,
        )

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
    [7] Séquence complète d'un modèle, dans l'ordre canonique CLAUDE.md :

        restaurants normal → restaurants tuned →
        amazon_google normal → amazon_google tuned →
        dblp_acm holdout (normal, vocab source)

    dblp_acm reste en NORMAL uniquement (P22 — tuned sur holdout détruit la
    généralisation). Chaque étape réutilise les fonctions existantes → MLflow
    enregistre dans mlruns/{device} pour chaque run.
    """
    print()
    print(_sep())
    print(f"  ▶  SÉQUENCE COMPLÈTE tfidf  ·  device={_device_label()}")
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
    print(f"  ✅  SÉQUENCE tfidf terminée  ·  MLflow → mlruns/{_device_label()}")
    print(_sep())


def main_menu():
    """
    Menu interactif CLI — Phase C (exécution & analyse) de notre méthode.

    Cycle Methode_travail.md :
      Phase A (audit)   → fait ✅
      Phase B (code)    → fait ✅
      Phase C (exec)    → CE MENU — on lance, on lit les résultats
      Phase D (décision)→ après lecture résultats dans ce menu
      Phase E (commit)  → git commit + PROGRESSION.md + char_cnn.py [17/27]

    Ordre recommandé :
      [1] Tests → tous [OK] ?
      [2] Restaurants → rapide, vérifie que ça tourne
      [3] Amazon Google → entraînement principal, pkl + composite sauvegardés
      [4] Holdout dblp_acm → delta généralisation MIT L2 → argument jury
      [0] Quitter → git commit si tous OK
    """
    _print_header()

    # Sélection device PARTAGÉE (cpu/cuda/mps) — même helper que main.py.
    # Injecte TORCH_DEVICE AVANT toute instanciation de Config → mlruns/{device}
    # et results/{device} cohérents quel que soit le point d'entrée.
    from core.config import select_device_interactive
    select_device_interactive()

    while True:
        dev = _device_label()
        print()
        print(_sep('─'))
        print(f"  MENU — Que veux-tu faire ?   (device={dev})")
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
        print(f"  Logs     : results/{dev}/{{dataset}}/tfidf/{{mode}}/run.log  |  terminal.log")
        print(f"  Loss logs: results/{dev}/{{dataset}}/tfidf/{{mode}}/logs/run_{{loss}}.log")
        print(f"  MLflow   : mlruns/{dev}   →   mlflow ui --backend-store-uri mlruns/{dev}")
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
            print("  git add models/tfidf.py")
            print('  git commit -m "feat models/tfidf.py [16/27] — TF-IDF baseline FINAL"')
            print("  → Prochain : models/char_cnn.py [17/27]")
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
                print("  → Vectorizer pkl + composite sauvegardés")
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
            print("  → Résultats tuned : results/restaurants/tuned/tfidf/")
            print("  → Comparer composite tuned vs normal")

        elif choice == "6":
            _run_optuna_and_tuned("amazon_google")
            print()
            print("  → Optuna amazon_google terminé")
            print("  → Résultats tuned : results/amazon_google/tuned/tfidf/")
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
