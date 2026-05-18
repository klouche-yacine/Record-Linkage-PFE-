# ==============================================================================
#  Fichier    : models/__init__.py
#  Rôle       : Registry centralisé des 11 modèles Siamese [27/27]
#               MODEL_REGISTRY : nom → build_model function
#               build_model()  : factory point d'entrée unique
#  MIT L1     : Factory pattern — abstraction du choix de modèle
#               Encapsulation — le trainer ne connaît pas les classes concrètes
#  MIT L2     : Siamese architecture — tous les modèles partagent le contrat
#               SiameseBase (encode, forward, reset_parameters)
#  STATUT     : ✅ FINAL v1.0
# ==============================================================================

from __future__ import annotations

import importlib
import logging
from typing import Callable, Dict, List

logger = logging.getLogger(__name__)

# ==============================================================================
#  LAZY IMPORTS — chaque modèle importé à la demande (evite les dépendances
#  circulaires et accélère le démarrage quand un seul modèle est utilisé)
# ==============================================================================

def _lazy(module_path: str) -> Callable:
    """
    Retourne une fonction build_model chargée en lazy depuis module_path.

    MIT L1 — Lazy loading : on n'importe que le modèle demandé.
    Évite de charger tous les poids/buffers en mémoire au démarrage.
    """
    def _factory(config):
        mod = importlib.import_module(module_path)
        return mod.build_model(config)
    _factory.__module_path__ = module_path
    _factory.__name__ = f"build_{module_path.split('.')[-1]}"
    return _factory


# ==============================================================================
#  MODEL_REGISTRY — 11 modèles Siamese
# ==============================================================================
#
#  Clé      : nom utilisé dans les YAML (models.<nom>.training)
#             et dans core/trainer.py, Tuner, Evaluator
#  Valeur   : callable(config) → SiameseBase instance
#
#  MIT L1/L2 mapping :
#    tfidf          — TF-IDF char_wb + MLP résiduel  (L1)
#    char_cnn       — Conv1D multi-kernel + BN + skip + temperature (L1+L2)
#    ngram_cnn      — Conv1D n-grammes + temperature (L1+L2)
#    char_lstm      — LSTM unidirectionnel + BPTT (L2)
#    ngram_lstm     — LSTM n-grammes + BPTT (L2)
#    char_bilstm    — BiLSTM + R-Drop α=0.1 (L2)
#    ngram_bilstm   — BiLSTM n-grammes + R-Drop (L2)
#    ngram_rnn      — GRU léger num_layers=2 (L2)
#    rnn_attention  — BiGRU + MHA + HNM (L2)
#    char_transformer — TransformerEncoder + SinusoidalPE + CLS + HNM (L2)
#    char_phonetic  — EmbeddingBag dual-path + Soundex jellyfish (L1+L2)
# ==============================================================================

MODEL_REGISTRY: Dict[str, Callable] = {
    "tfidf":            _lazy("models.tfidf"),
    "char_cnn":         _lazy("models.char_cnn"),
    "ngram_cnn":        _lazy("models.ngram_cnn"),
    "char_lstm":        _lazy("models.char_lstm"),
    "ngram_lstm":       _lazy("models.ngram_lstm"),
    "char_bilstm":      _lazy("models.char_bilstm"),
    "ngram_bilstm":     _lazy("models.ngram_bilstm"),
    "ngram_rnn":        _lazy("models.ngram_rnn"),
    "rnn_attention":    _lazy("models.rnn_attention"),
    "char_transformer": _lazy("models.char_transformer"),
    "char_phonetic":    _lazy("models.char_phonetic"),
}

# Ordre canonique pour l'affichage (baseline → complexité croissante)
MODEL_ORDER: List[str] = [
    "tfidf",
    "char_cnn", "ngram_cnn",
    "char_lstm", "ngram_lstm",
    "char_bilstm", "ngram_bilstm",
    "ngram_rnn",
    "rnn_attention",
    "char_transformer",
    "char_phonetic",
]

# Étoiles MIT (complexité/expressivité) pour affichage
_MODEL_STARS: Dict[str, str] = {
    "tfidf":            "★",
    "char_cnn":         "★★",
    "ngram_cnn":        "★★",
    "char_lstm":        "★★★",
    "ngram_lstm":       "★★★",
    "char_bilstm":      "★★★★",
    "ngram_bilstm":     "★★★★",
    "ngram_rnn":        "★★★",
    "rnn_attention":    "★★★★",
    "char_transformer": "★★★★★",
    "char_phonetic":    "★★★★★",
}


# ==============================================================================
#  FACTORY PUBLIQUE
# ==============================================================================

def build_model(config, model_name: str):
    """
    Factory point d'entrée unique — instancie le modèle demandé.

    MIT L1 — Factory Pattern :
      Le trainer (et main.py) n'a pas besoin de connaître les classes
      concrètes. Il demande juste un modèle par son nom.
      → Découplage total entre le code appelant et les implémentations.

    Args:
        config     : Config object ou dict brut
        model_name : clé dans MODEL_REGISTRY (ex. "char_lstm")
    Returns:
        SiameseBase instance prête à l'emploi
    Raises:
        ValueError si model_name inconnu
    """
    if model_name not in MODEL_REGISTRY:
        available = ", ".join(MODEL_ORDER)
        raise ValueError(
            f"Modèle inconnu: '{model_name}'. "
            f"Disponibles: {available}"
        )
    logger.debug(f"[ModelRegistry] instanciation de '{model_name}'")
    return MODEL_REGISTRY[model_name](config)


def get_model_names() -> List[str]:
    """Liste des noms de modèles dans l'ordre canonique."""
    return [m for m in MODEL_ORDER if m in MODEL_REGISTRY]


def get_model_info_table() -> str:
    """Tableau formaté pour affichage CLI."""
    lines = []
    lines.append(f"  {'#':<3} {'Modèle':<18} {'Stars':<8} {'Vocab':<7} {'MIT'}")
    lines.append("  " + "─" * 58)
    vocab_map = {
        "tfidf": "text", "char_cnn": "char", "ngram_cnn": "ngram",
        "char_lstm": "char", "ngram_lstm": "ngram",
        "char_bilstm": "char", "ngram_bilstm": "ngram",
        "ngram_rnn": "ngram", "rnn_attention": "ngram",
        "char_transformer": "char", "char_phonetic": "char",
    }
    mit_map = {
        "tfidf": "L1", "char_cnn": "L1+L2", "ngram_cnn": "L1+L2",
        "char_lstm": "L2", "ngram_lstm": "L2",
        "char_bilstm": "L2", "ngram_bilstm": "L2",
        "ngram_rnn": "L2", "rnn_attention": "L2",
        "char_transformer": "L2", "char_phonetic": "L1+L2",
    }
    for i, name in enumerate(get_model_names(), 1):
        stars = _MODEL_STARS.get(name, "")
        vocab = vocab_map.get(name, "?")
        mit   = mit_map.get(name, "?")
        lines.append(f"  {i:<3} {name:<18} {stars:<8} {vocab:<7} {mit}")
    return "\n".join(lines)


# ==============================================================================
#  EXPORTS
# ==============================================================================

__all__ = [
    "MODEL_REGISTRY",
    "MODEL_ORDER",
    "build_model",
    "get_model_names",
    "get_model_info_table",
]
