# ==============================================================================
#  Fichier : tests/smoke_test.py
#  Rôle    : Test d'INTÉGRATION smoke — mini-run end-to-end par modèle.
#
#  Pourquoi : les 15 tests unitaires de chaque modèle vérifient le fichier
#             ISOLÉ. Ils ne détectent PAS les bugs de CONTRAT inter-fichiers
#             (signature de fonction, clé YAML, ordre d'appel) — historiquement
#             ces bugs n'étaient trouvés que par audit manuel.
#             Ce test exerce toute la chaîne Config → Preprocessor →
#             DatasetLoader → Trainer → loss → Evaluator → Tracker → Plotter
#             en 2 epochs sur restaurants → un bug de contrat crashe ici,
#             automatiquement, en < 1 min.
#
#  Usage   : .venv/bin/python tests/smoke_test.py
#            exit 0 = tous les modèles passent · exit 1 = au moins un échec
#
#  Étendre : ajouter chaque nouveau modèle dans MODELS ci-dessous.
# ==============================================================================

import os
import sys
import copy
import shutil
import traceback
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from core.config import Config
from core.trainer import Trainer

# ── Registry des modèles implémentés — 11/11 modèles ─────────────────────────
import models.tfidf           as _m_tfidf
import models.char_cnn        as _m_char_cnn
import models.ngram_cnn       as _m_ngram_cnn
import models.char_lstm       as _m_char_lstm
import models.ngram_lstm      as _m_ngram_lstm
import models.char_bilstm     as _m_char_bilstm
import models.ngram_bilstm    as _m_ngram_bilstm
import models.ngram_rnn       as _m_ngram_rnn
import models.rnn_attention   as _m_rnn_attention
import models.char_transformer as _m_char_transformer
import models.char_phonetic   as _m_char_phonetic

MODELS = {
    "tfidf":            (_m_tfidf.build_model,            "config/restaurants.yaml"),
    "char_cnn":         (_m_char_cnn.build_model,         "config/restaurants.yaml"),
    "ngram_cnn":        (_m_ngram_cnn.build_model,        "config/restaurants.yaml"),
    "char_lstm":        (_m_char_lstm.build_model,        "config/restaurants.yaml"),
    "ngram_lstm":       (_m_ngram_lstm.build_model,       "config/restaurants.yaml"),
    "char_bilstm":      (_m_char_bilstm.build_model,      "config/restaurants.yaml"),
    "ngram_bilstm":     (_m_ngram_bilstm.build_model,     "config/restaurants.yaml"),
    "ngram_rnn":        (_m_ngram_rnn.build_model,        "config/restaurants.yaml"),
    "rnn_attention":    (_m_rnn_attention.build_model,    "config/restaurants.yaml"),
    "char_transformer": (_m_char_transformer.build_model, "config/restaurants.yaml"),
    "char_phonetic":    (_m_char_phonetic.build_model,    "config/restaurants.yaml"),
}

# ── Paramètres du smoke run ──────────────────────────────────────────────────
SMOKE_DATASET  = "restaurants"                      # petit, homogène, rapide
SMOKE_LOSSES   = ["bce", "contrastive", "triplet"]  # 3 batch-computers distincts
SMOKE_EPOCHS   = 2
SMOKE_ROOT     = _ROOT / "results" / "_smoke"       # dossier ISOLÉ — ne touche pas results/
SMOKE_OUT_DIR  = SMOKE_ROOT / SMOKE_DATASET         # résultats smoke : results/_smoke/restaurants/
SMOKE_MLRUNS   = SMOKE_ROOT / "_mlruns"             # MLflow smoke isolé


def _make_smoke_config(model_name: str) -> Config:
    """Config restaurants réduite : 2 epochs, 3 losses, sorties isolées dans results/_smoke/."""
    cfg = copy.deepcopy(Config(SMOKE_DATASET))
    raw = cfg._cfg

    # ── Isolation complète des sorties ────────────────────────────────────────
    # output_dir → results/_smoke/restaurants/  (au lieu de results/restaurants/)
    # Tous les chemins du Trainer (model.pt, metrics.json, plots/, logs/) en découlent.
    raw.setdefault("results", {})["output_dir"] = str(SMOKE_OUT_DIR)

    # MLflow isolé → ne pollue pas mlruns/
    raw.setdefault("mlflow", {})["tracking_uri"] = str(SMOKE_MLRUNS)

    # Losses réduites aux 3 chemins de calcul distincts
    raw["losses"]["enabled"] = SMOKE_LOSSES

    # num_workers=0 — évite l'épuisement de ressources multiprocessing sur Mac
    # (11 modèles back-to-back avec 4 workers chacun → UnpicklingError / semaphore leak)
    raw.setdefault("global", {})["num_workers"] = 0

    # Epochs/patience = 2 — écrits dans training_defaults ET le bloc training
    # du modèle (get_training lit le bloc modèle en priorité).
    targets = [raw.get("training_defaults", {})]
    model_training = raw.get("models", {}).get(model_name, {}).get("training")
    if model_training is not None:
        targets.append(model_training)
    for sect in targets:
        for loss in ("bce", "focal", "contrastive", "triplet"):
            sect[f"epochs_{loss}"]   = SMOKE_EPOCHS
            sect[f"patience_{loss}"] = SMOKE_EPOCHS

    return cfg


def _check_results(results: dict) -> None:
    """Vérifie que chaque loss a produit des métriques cohérentes."""
    if not isinstance(results, dict) or not results:
        raise AssertionError(f"run() n'a rien retourné : {results!r}")
    for loss in SMOKE_LOSSES:
        if loss not in results:
            raise AssertionError(f"loss '{loss}' absente du résultat")
        m = results[loss]
        comp = m.get("composite")
        if comp is None or not (0.0 <= float(comp) <= 1.0):
            raise AssertionError(f"[{loss}] composite invalide : {comp!r}")


def _cleanup(model_names) -> None:
    """Supprime le dossier smoke entier — n'affecte jamais results/restaurants/."""
    shutil.rmtree(SMOKE_ROOT, ignore_errors=True)


def main() -> int:
    print("=" * 64)
    print("  SMOKE TEST — intégration end-to-end")
    print(f"  dataset={SMOKE_DATASET} · losses={SMOKE_LOSSES} · epochs={SMOKE_EPOCHS}")
    print("=" * 64)

    report = {}
    for model_name, (build_fn, yaml_path) in MODELS.items():
        print(f"\n── {model_name} ──")
        try:
            cfg = _make_smoke_config(model_name)
            results = Trainer(cfg, build_fn, model_name, yaml_path, mode="normal").run()
            _check_results(results)
            report[model_name] = ("PASS", "")
        except Exception as exc:               # noqa: BLE001 — on veut tout attraper
            report[model_name] = ("FAIL", f"{type(exc).__name__}: {exc}")
            traceback.print_exc()

    _cleanup(MODELS.keys())

    print("\n" + "=" * 64)
    print("  RÉSULTAT")
    print("=" * 64)
    n_fail = 0
    for model_name, (status, detail) in report.items():
        icon = "✅" if status == "PASS" else "❌"
        print(f"  {icon} {model_name:<14} {status}" + (f"  — {detail}" if detail else ""))
        n_fail += (status == "FAIL")

    if n_fail:
        print(f"\n  ❌ {n_fail}/{len(MODELS)} modèle(s) en échec — contrat inter-fichiers cassé")
        return 1
    print(f"\n  ✅ {len(MODELS)}/{len(MODELS)} modèles — chaîne d'intégration saine")
    return 0


if __name__ == "__main__":
    sys.exit(main())
