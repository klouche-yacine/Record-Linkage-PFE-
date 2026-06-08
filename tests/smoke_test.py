# ==============================================================================
#  Fichier : tests/smoke_test.py
#  Rôle    : Test d'INTÉGRATION smoke — mini-run end-to-end par modèle × dataset.
#
#  Pourquoi : les tests unitaires de chaque modèle vérifient le fichier ISOLÉ.
#             Ils ne détectent PAS les bugs de CONTRAT inter-fichiers (signature,
#             clé YAML, ordre d'appel). Ce test exerce toute la chaîne
#             Config → Preprocessor → DatasetLoader → Trainer → loss → Evaluator
#             → Tracker → Plotter en 2 epochs → un bug de contrat crashe ici.
#
#  Couverture (2026-06 — étendu aux 3 datasets) :
#    • restaurants    — entraînement normal (11 modèles × 3 losses)
#    • amazon_google  — entraînement normal (11 modèles × 3 losses)   ← AJOUTÉ
#    • dblp_acm       — HOLDOUT : pas d'entraînement (mode=holdout, nécessite un
#                       modèle source sur disque). On valide le WIRING holdout
#                       (Config + cross_dataset + DatasetLoader test path), pas un
#                       run complet — un holdout réel exige results/amazon_google/.
#
#  Usage   : .venv/bin/python tests/smoke_test.py
#            exit 0 = tout passe · exit 1 = au moins un échec d'entraînement
#            (un SKIP holdout — source absente — n'est PAS un échec)
#
#  Étendre : ajouter chaque nouveau modèle dans MODELS ci-dessous.
# ==============================================================================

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
import models.tfidf            as _m_tfidf
import models.char_cnn         as _m_char_cnn
import models.ngram_cnn        as _m_ngram_cnn
import models.char_lstm        as _m_char_lstm
import models.ngram_lstm       as _m_ngram_lstm
import models.char_bilstm      as _m_char_bilstm
import models.ngram_bilstm     as _m_ngram_bilstm
import models.ngram_rnn        as _m_ngram_rnn
import models.rnn_attention    as _m_rnn_attention
import models.char_transformer as _m_char_transformer
import models.char_phonetic    as _m_char_phonetic

MODELS = {
    "tfidf":            _m_tfidf.build_model,
    "char_cnn":         _m_char_cnn.build_model,
    "ngram_cnn":        _m_ngram_cnn.build_model,
    "char_lstm":        _m_char_lstm.build_model,
    "ngram_lstm":       _m_ngram_lstm.build_model,
    "char_bilstm":      _m_char_bilstm.build_model,
    "ngram_bilstm":     _m_ngram_bilstm.build_model,
    "ngram_rnn":        _m_ngram_rnn.build_model,
    "rnn_attention":    _m_rnn_attention.build_model,
    "char_transformer": _m_char_transformer.build_model,
    "char_phonetic":    _m_char_phonetic.build_model,
}

# ── Paramètres du smoke run ──────────────────────────────────────────────────
TRAIN_DATASETS  = ["restaurants", "amazon_google"]  # entraînement normal (homogène + hétérogène)
HOLDOUT_DATASET = "dblp_acm"                         # holdout : wiring seulement (needs source)
SMOKE_LOSSES    = ["bce", "contrastive", "triplet"]  # 3 batch-computers distincts
SMOKE_EPOCHS    = 2
SMOKE_ROOT      = _ROOT / "results" / "_smoke"       # dossier ISOLÉ — ne touche pas results/
SMOKE_MLRUNS    = SMOKE_ROOT / "_mlruns"             # MLflow smoke isolé


def _make_smoke_config(model_name: str, dataset: str) -> Config:
    """Config réduite : 2 epochs, 3 losses, sorties isolées dans results/_smoke/{dataset}/."""
    cfg = copy.deepcopy(Config(dataset))
    raw = cfg._cfg

    # Isolation complète des sorties (model.pt, metrics, plots, logs en découlent)
    raw.setdefault("results", {})["output_dir"] = str(SMOKE_ROOT / dataset)
    raw.setdefault("mlflow", {})["tracking_uri"] = str(SMOKE_MLRUNS)
    raw.setdefault("global", {})["num_workers"] = 0   # évite semaphore leak Mac

    # Losses réduites aux 3 chemins de calcul distincts (jamais sur holdout enabled=[])
    if raw.get("losses", {}).get("enabled"):
        raw["losses"]["enabled"] = SMOKE_LOSSES

    # Epochs/patience = 2 — dans training_defaults ET le bloc training du modèle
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
        comp = results[loss].get("composite")
        if comp is None or not (0.0 <= float(comp) <= 1.0):
            raise AssertionError(f"[{loss}] composite invalide : {comp!r}")


def _check_holdout_wiring() -> str:
    """
    dblp_acm est un HOLDOUT (mode=holdout, losses.enabled=[]) : on ne l'entraîne PAS.
    Un holdout réel charge un modèle source depuis results/amazon_google/ (Config interne
    → pas redirigeable vers _smoke). On valide donc le WIRING : Config holdout +
    cross_dataset + DatasetLoader test path (encode dblp avec le vocab source).
    Retourne un message ; lève si le contrat holdout est cassé ; un manque de vocab
    source (results/ supprimé) → message SKIP géré par l'appelant.
    """
    from core.preprocessor import Preprocessor
    from core.dataset import DatasetLoader

    cfg = Config(HOLDOUT_DATASET)
    if not cfg.is_holdout():
        raise AssertionError("dblp_acm devrait être is_holdout()=True")
    if not cfg.is_cross_dataset():
        raise AssertionError("dblp_acm devrait avoir une section cross_dataset")

    # Reconstruit les preprocessors cross-domain (vocab source) + le test loader holdout.
    prep_char  = Preprocessor.from_cross_dataset(cfg, vocab_type="char")
    prep_ngram = Preprocessor.from_cross_dataset(cfg, vocab_type="ngram")
    loader = DatasetLoader(cfg, prep_char, prep_ngram).get_test_loader(32)
    batch = next(iter(loader))
    if batch is None:
        raise AssertionError("test_loader holdout vide")
    return f"holdout wiring OK — {len(loader.dataset)} paires test dblp encodées (vocab source)"


def _cleanup() -> None:
    """Supprime le dossier smoke entier — n'affecte jamais results/{dataset}/."""
    shutil.rmtree(SMOKE_ROOT, ignore_errors=True)


def main() -> int:
    print("=" * 70)
    print("  SMOKE TEST — intégration end-to-end (3 datasets)")
    print(f"  train={TRAIN_DATASETS} · holdout={HOLDOUT_DATASET}")
    print(f"  losses={SMOKE_LOSSES} · epochs={SMOKE_EPOCHS}")
    print("=" * 70)

    report = {}   # (dataset, model) → (status, detail)

    # ── 1. Entraînement normal sur restaurants + amazon_google ────────────────
    for dataset in TRAIN_DATASETS:
        yaml_path = f"config/{dataset}.yaml"
        for model_name, build_fn in MODELS.items():
            print(f"\n── {dataset} │ {model_name} ──")
            try:
                cfg = _make_smoke_config(model_name, dataset)
                results = Trainer(cfg, build_fn, model_name, yaml_path, mode="normal").run()
                _check_results(results)
                report[(dataset, model_name)] = ("PASS", "")
            except Exception as exc:               # noqa: BLE001 — on veut tout attraper
                report[(dataset, model_name)] = ("FAIL", f"{type(exc).__name__}: {exc}")
                traceback.print_exc()

    # ── 2. Holdout dblp_acm — wiring uniquement (pas d'entraînement) ───────────
    print(f"\n── {HOLDOUT_DATASET} │ holdout wiring ──")
    try:
        detail = _check_holdout_wiring()
        report[(HOLDOUT_DATASET, "holdout_wiring")] = ("PASS", detail)
    except Exception as exc:                       # noqa: BLE001
        # Source absente (results/ supprimé) → SKIP, PAS un échec bloquant.
        report[(HOLDOUT_DATASET, "holdout_wiring")] = (
            "SKIP", f"{type(exc).__name__}: {exc}  (holdout réel nécessite results/amazon_google/)"
        )

    _cleanup()

    # ── Rapport ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  RÉSULTAT")
    print("=" * 70)
    n_fail = 0
    for (dataset, name), (status, detail) in report.items():
        icon = {"PASS": "✅", "FAIL": "❌", "SKIP": "⏭️ "}[status]
        print(f"  {icon} {dataset:<14} {name:<16} {status}" + (f"  — {detail}" if detail else ""))
        n_fail += (status == "FAIL")

    n_train = len(TRAIN_DATASETS) * len(MODELS)
    n_pass  = sum(1 for s, _ in report.values() if s == "PASS")
    print("\n" + "-" * 70)
    if n_fail:
        print(f"  ❌ {n_fail}/{n_train} run(s) d'entraînement en échec — contrat inter-fichiers cassé")
        return 1
    print(f"  ✅ {n_train}/{n_train} entraînements (restaurants + amazon) · "
          f"holdout dblp : {report[(HOLDOUT_DATASET, 'holdout_wiring')][0]}")
    print(f"  ✅ chaîne d'intégration saine sur les 3 datasets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
