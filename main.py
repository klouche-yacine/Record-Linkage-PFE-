# ==============================================================================
#  Fichier    : main.py
#  Rôle       : Point d'entrée CLI unifié — lance n'importe quel modèle
#               sur n'importe quel dataset en mode normal ou tuned.
#
#  Usage      :
#    python main.py                          # menu interactif
#    python main.py --model char_lstm --dataset restaurants
#    python main.py --model all --dataset amazon_google
#    python main.py --model char_transformer --dataset dblp_acm --mode tuned
#    python main.py --list                   # tableau des 11 modèles
#    python main.py --smoke                  # lance le smoke test d'intégration
#
#  MIT L1     : Factory pattern — main.py ne connaît pas les classes concrètes.
#               Séparation concerns : CLI ici, logique dans trainer/models.
#  MIT L2     : Menu unifié — tous les modèles Siamese accessibles identiquement.
#
#  STATUT     : ✅ FINAL v1.0
# ==============================================================================

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Optional

# ── Racine du projet dans sys.path ────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

from core.config import Config
from models import MODEL_ORDER, build_model, get_model_info_table

# ==============================================================================
#  CONSTANTES
# ==============================================================================

YAML_MAP = {
    "restaurants":   "config/restaurants.yaml",
    "amazon_google": "config/amazon_google.yaml",
    "dblp_acm":      "config/dblp_acm.yaml",
}

DATASETS = list(YAML_MAP.keys())

# Mapping model → run_<model> function dans son module (mode normal / holdout)
_RUN_FN_MAP = {
    "tfidf":            ("models.tfidf",            "run_tfidf"),
    "char_cnn":         ("models.char_cnn",          "run_char_cnn"),
    "ngram_cnn":        ("models.ngram_cnn",         "run_ngram_cnn"),
    "char_lstm":        ("models.char_lstm",         "run_char_lstm"),
    "ngram_lstm":       ("models.ngram_lstm",        "run_ngram_lstm"),
    "char_bilstm":      ("models.char_bilstm",       "run_char_bilstm"),
    "ngram_bilstm":     ("models.ngram_bilstm",      "run_ngram_bilstm"),
    "ngram_rnn":        ("models.ngram_rnn",         "run_ngram_rnn"),
    "rnn_attention":    ("models.rnn_attention",     "run_rnn_attention"),
    "char_transformer": ("models.char_transformer",  "run_char_transformer"),
    "char_phonetic":    ("models.char_phonetic",     "run_char_phonetic"),
}

# Mapping model → _run_optuna_and_tuned(dataset_name) pour le mode tuned.
# BUG-FIX : mode="tuned" via _run_fn_map → Trainer(mode="tuned") sans Optuna
# → tuning_best=null dans YAML → _apply_loss_tuning() no-op → identique à normal.
# La seule façon correcte est d'appeler _run_optuna_and_tuned() qui :
#   1. Lance Optuna (TPE, 80 trials) → best_params en mémoire
#   2. Applique best_params avec tuner._apply_best_params() sur cfg en mémoire
#   3. Lance Trainer(mode="tuned") avec la config enrichie
_TUNED_FN_MAP = {
    "tfidf":            ("models.tfidf",            "_run_optuna_and_tuned"),
    "char_cnn":         ("models.char_cnn",          "_run_optuna_and_tuned"),
    "ngram_cnn":        ("models.ngram_cnn",         "_run_optuna_and_tuned"),
    "char_lstm":        ("models.char_lstm",         "_run_optuna_and_tuned"),
    "ngram_lstm":       ("models.ngram_lstm",        "_run_optuna_and_tuned"),
    "char_bilstm":      ("models.char_bilstm",       "_run_optuna_and_tuned"),
    "ngram_bilstm":     ("models.ngram_bilstm",      "_run_optuna_and_tuned"),
    "ngram_rnn":        ("models.ngram_rnn",         "_run_optuna_and_tuned"),
    "rnn_attention":    ("models.rnn_attention",     "_run_optuna_and_tuned"),
    "char_transformer": ("models.char_transformer",  "_run_optuna_and_tuned"),
    "char_phonetic":    ("models.char_phonetic",     "_run_optuna_and_tuned"),
}

# Cibles composite par dataset (pour affichage résultats)
_TARGETS = {
    "restaurants":   {"composite": 0.82, "auc": 0.90, "f1": 0.80, "recall": 0.75},
    "amazon_google": {"composite": 0.75, "auc": 0.85, "f1": 0.70, "recall": 0.65},
    "dblp_acm":      {"composite": 0.70, "auc": 0.80, "f1": 0.65, "recall": 0.60},
}

_SEP_HEAVY = "=" * 68
_SEP_LIGHT = "─" * 68


# ==============================================================================
#  HELPERS AFFICHAGE
# ==============================================================================

def _sep(char: str = "=") -> str:
    return char * 68


def _print_header(model_name: str, dataset_name: str, mode: str) -> None:
    print()
    print(_sep())
    print(f"  🚀  Record Linkage — {model_name.upper()}  ·  {dataset_name.upper()}")
    print(f"  Mode     : {mode}")
    print(f"  Config   : {YAML_MAP.get(dataset_name, '?')}")
    print(f"  MIT L1   : contrastive/triplet loss · L2-norm · early stopping")
    print(f"  MIT L2   : Siamese poids partagés · metric learning · cross-domain")
    print(_sep())


def _print_results_summary(results: dict, dataset_name: str) -> None:
    """Tableau récapitulatif composite/AUC/F1/Recall par loss."""
    if not results:
        print("  ⚠️  Aucun résultat retourné.")
        return

    targets = _TARGETS.get(dataset_name, {})
    target_comp = targets.get("composite", 0.0)

    print()
    print(_sep("─"))
    print(f"  RÉSULTATS — {dataset_name.upper()}")
    print(f"  {'Loss':<14} {'Composite':>10} {'AUC':>8} {'F1':>8} {'Recall':>8} {'Precision':>10} {'Accuracy':>10}  {'Status'}")
    print(f"  {'─'*14} {'─'*10} {'─'*8} {'─'*8} {'─'*8} {'─'*10} {'─'*10}  {'─'*8}")

    best_loss = None
    best_comp = -1.0
    for loss in ("bce", "focal", "contrastive", "triplet"):
        if loss not in results:
            continue
        m = results[loss]
        if not isinstance(m, dict):
            continue
        comp      = m.get("composite", float("nan"))
        auc       = m.get("auc",       float("nan"))
        f1        = m.get("f1",        float("nan"))
        recall    = m.get("recall",    float("nan"))
        precision = m.get("precision", float("nan"))
        accuracy  = m.get("accuracy",  float("nan"))
        status    = m.get("status",    "—")
        mark      = "★" if (isinstance(comp, float) and comp > target_comp) else " "
        print(f"  {mark}{loss:<13} {comp:>10.4f} {auc:>8.4f} {f1:>8.4f} {recall:>8.4f}"
              f" {precision:>10.4f} {accuracy:>10.4f}  {status}")
        if isinstance(comp, float) and comp > best_comp:
            best_comp = comp
            best_loss = loss

    print(_sep("─"))
    if best_loss:
        decision = "DEPLOY" if best_comp >= target_comp else "REVIEW"
        print(f"  ▶  best_loss={best_loss}  composite={best_comp:.4f}  [{decision}]")
        print(f"  ★  Cible composite : {target_comp:.2f}")
    print(_sep("─"))


# ==============================================================================
#  LANCER UN MODÈLE
# ==============================================================================

def _run_model(model_name: str, dataset_name: str, mode: str = "normal") -> dict:
    """
    Lance l'entraînement d'un modèle sur un dataset.

    MIT L1 — Factory Pattern :
      On utilise le run_fn propre au modèle (run_char_lstm, run_tfidf…)
      qui encapsule la logique spécifique du modèle.
      main.py ne connaît aucune classe concrète.

    Args:
        model_name   : clé dans MODEL_REGISTRY
        dataset_name : "restaurants" | "amazon_google" | "dblp_acm"
        mode         : "normal" | "tuned"
    Returns:
        dict results par loss (vide pour le mode tuned car géré en interne)
    """
    if model_name not in _RUN_FN_MAP:
        print(f"  [!!] Modèle inconnu : '{model_name}'")
        print(f"  Disponibles : {', '.join(MODEL_ORDER)}")
        return {}

    if dataset_name not in YAML_MAP:
        print(f"  [!!] Dataset inconnu : '{dataset_name}'")
        print(f"  Disponibles : {', '.join(DATASETS)}")
        return {}

    # ── HOLDOUT-TUNED — dblp_acm en mode tuned ────────────────────────────────
    # dblp_acm est un HOLDOUT : on n'y tune JAMAIS (tuning.enabled=false). Le mode
    # "tuned" sur dblp signifie « charger la source TUNED (amazon_google/.../tuned)
    # et évaluer sur dblp » → Trainer(mode="tuned").run() → _run_holdout(source tuned).
    # NE PAS passer par _run_optuna_and_tuned (qui lancerait Optuna sur dblp = bug).
    if mode == "tuned" and dataset_name == "dblp_acm":
        module_path, fn_name = _RUN_FN_MAP[model_name]
        _print_header(model_name, dataset_name, "tuned (holdout — source tunée)")
        t0 = time.time()
        try:
            cfg     = Config(dataset_name)
            run_fn  = getattr(importlib.import_module(module_path), fn_name)
            results = run_fn(cfg, YAML_MAP[dataset_name], mode="tuned")
            _print_results_summary(results, dataset_name)
            print(f"  Durée totale : {time.time() - t0:.1f}s")
            return results
        except Exception as exc:
            print(f"\n  [!!] Erreur holdout-tuned : {exc}")
            traceback.print_exc()
            return {}

    # ── Mode TUNED — appeler _run_optuna_and_tuned(dataset_name) ──────────────
    # BUG-FIX : passer mode="tuned" à run_fn() ne lance PAS Optuna.
    # Trainer._apply_loss_tuning() lit tuning_best depuis le YAML — null par défaut
    # → run tuned identique à normal. La seule voie correcte est _run_optuna_and_tuned
    # qui : (1) lance Optuna TPE, (2) applique best_params en mémoire, (3) Trainer(tuned).
    if mode == "tuned":
        module_path, fn_name = _TUNED_FN_MAP[model_name]
        _print_header(model_name, dataset_name, mode)
        t0 = time.time()
        try:
            mod      = importlib.import_module(module_path)
            tuned_fn = getattr(mod, fn_name)
            tuned_fn(dataset_name)   # _run_optuna_and_tuned(dataset_name) → None
            elapsed  = time.time() - t0
            print(f"  Durée totale : {elapsed:.1f}s")
            return {}
        except Exception as exc:
            print(f"\n  [!!] Erreur tuned : {exc}")
            traceback.print_exc()
            return {}

    # ── Mode NORMAL / HOLDOUT ─────────────────────────────────────────────────
    module_path, fn_name = _RUN_FN_MAP[model_name]
    yaml_path = YAML_MAP[dataset_name]

    _print_header(model_name, dataset_name, mode)
    print(f"  Chargement Config {dataset_name}...")

    t0 = time.time()
    try:
        cfg     = Config(dataset_name)
        mod     = importlib.import_module(module_path)
        run_fn  = getattr(mod, fn_name)
        results = run_fn(cfg, yaml_path, mode=mode)

        elapsed = time.time() - t0
        _print_results_summary(results, dataset_name)
        print(f"  Durée totale : {elapsed:.1f}s")
        return results

    except FileNotFoundError as exc:
        print(f"\n  [!!] Fichier introuvable : {exc}")
        print(f"  → Vérifier que {yaml_path} existe")
        return {}
    except Exception as exc:
        print(f"\n  [!!] Erreur entraînement : {exc}")
        traceback.print_exc()
        return {}


def _run_cross_validation(model_name: str, dataset_name: str, k_folds: int = 5) -> dict:
    """
    [ROBUST-B] k-fold cross-validation cluster-level (restaurants).

    Pourquoi : restaurants n'a que 112 paires positives au total → un split unique
    n'expose que ~16 positifs en test (estimation instable). Le k-fold réutilise
    les 112 paires comme test exactement une fois → on rapporte composite moyen ±
    écart-type sur K folds, bien plus robuste qu'un point unique.

    Chaque fold = un run complet (4 losses) avec mode='cv_foldK' (sorties isolées).
    Agrège mean/std/min/max par loss → results/{device}/{ds}/{model}/cv/.
    """
    import numpy as _np

    if model_name not in _RUN_FN_MAP or dataset_name not in YAML_MAP:
        print(f"  [!!] modèle ou dataset inconnu : {model_name} / {dataset_name}")
        return {}

    module_path, fn_name = _RUN_FN_MAP[model_name]
    yaml_path = YAML_MAP[dataset_name]
    run_fn    = getattr(importlib.import_module(module_path), fn_name)

    print()
    print(_sep())
    print(f"  🔁  CROSS-VALIDATION {k_folds}-fold — {model_name.upper()} · {dataset_name.upper()}")
    print(_sep())

    per_fold: list = []   # [{loss: metrics_dict}, ...]
    t0 = time.time()
    for k in range(k_folds):
        print(f"\n  ── Fold {k + 1}/{k_folds} ──")
        cfg = Config(dataset_name)
        cfg.cv_fold_idx = k
        cfg.cv_n_folds  = k_folds
        try:
            results_k = run_fn(cfg, yaml_path, mode=f"cv_fold{k}")
            per_fold.append(results_k or {})
        except Exception as exc:
            print(f"  [!!] fold {k} échoué : {exc}")
            traceback.print_exc()
            per_fold.append({})

    # ── Agrégation par loss ──
    losses = ("bce", "focal", "contrastive", "triplet")
    agg: dict = {}
    for loss in losses:
        comps = [f[loss]["composite"] for f in per_fold
                 if isinstance(f.get(loss), dict) and f[loss].get("composite") is not None]
        if not comps:
            continue
        def _stat(key):
            vals = [f[loss][key] for f in per_fold
                    if isinstance(f.get(loss), dict) and f[loss].get(key) is not None]
            return (float(_np.mean(vals)), float(_np.std(vals))) if vals else (None, None)
        cm, cs = _stat("composite")
        am, a_s = _stat("auc")
        fm, fs = _stat("f1")
        rm, rs = _stat("recall")
        agg[loss] = {
            "composite_mean": cm, "composite_std": cs,
            "composite_min": float(_np.min(comps)), "composite_max": float(_np.max(comps)),
            "auc_mean": am, "auc_std": a_s,
            "f1_mean": fm, "f1_std": fs,
            "recall_mean": rm, "recall_std": rs,
            "n_folds": len(comps), "per_fold_composite": [round(c, 4) for c in comps],
        }

    # ── Écriture rapport ──
    cfg0   = Config(dataset_name)
    cv_dir = cfg0.output_dir / model_name / "cv"
    cv_dir.mkdir(parents=True, exist_ok=True)
    target = _TARGETS.get(dataset_name, {}).get("composite", 0.0)
    report = {
        "model": model_name, "dataset": dataset_name, "k_folds": k_folds,
        "target_composite": target, "losses": agg,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(cv_dir / "cv_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    # ── Affichage + log texte ──
    lines = [
        f"# CROSS-VALIDATION {k_folds}-fold — {model_name} | {dataset_name}",
        f"# Généré : {report['generated_at']}",
        f"# Cible composite : {target:.2f}",
        "",
        f"  {'Loss':<14}{'composite (mean±std)':<26}{'min/max':<18}{'Décision':<10}",
        f"  {'─'*14}{'─'*26}{'─'*18}{'─'*10}",
    ]
    best_loss, best_mean = None, -1.0
    for loss in losses:
        if loss not in agg:
            continue
        a  = agg[loss]
        cm, cs = a["composite_mean"], a["composite_std"]
        robust = (cm - cs) >= target          # borne basse au-dessus de la cible
        dec = "DEPLOY" if robust else ("REVIEW" if cm >= target else "REJECT")
        lines.append(
            f"  {loss:<14}{cm:.4f} ± {cs:.4f}{'':<8}"
            f"{a['composite_min']:.3f}/{a['composite_max']:.3f}      {dec:<10}"
        )
        if cm > best_mean:
            best_mean, best_loss = cm, loss
    lines += ["", f"  Best loss : {best_loss}  composite_mean={best_mean:.4f}",
              f"  Durée     : {time.time() - t0:.1f}s", ""]
    text = "\n".join(lines)
    with open(cv_dir / "cv_report.log", "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print("\n" + text)
    print(f"  Rapport CV → {cv_dir}")
    return report


def _run_all_models(dataset_name: str, mode: str = "normal") -> None:
    """Lance tous les modèles séquentiellement sur un dataset."""
    print()
    print(_sep())
    print(f"  🔁  ALL MODELS — {dataset_name.upper()}  mode={mode}")
    print(_sep())
    report = {}
    for model_name in MODEL_ORDER:
        t0 = time.time()
        try:
            results = _run_model(model_name, dataset_name, mode)
            best = max(
                (v.get("composite", 0.0) for v in results.values()
                 if isinstance(v, dict)),
                default=0.0,
            )
            report[model_name] = ("OK", best)
        except Exception as exc:
            report[model_name] = ("FAIL", str(exc))
        elapsed = time.time() - t0
        print(f"  {model_name} → {elapsed:.0f}s")

    # Bilan final
    print()
    print(_sep())
    print("  BILAN GLOBAL")
    print(_sep("─"))
    for name, (status, val) in report.items():
        icon = "✅" if status == "OK" else "❌"
        val_str = f"{val:.4f}" if isinstance(val, float) else str(val)
        print(f"  {icon}  {name:<20} {val_str}")
    print(_sep())


# ==============================================================================
#  MENU INTERACTIF
# ==============================================================================

def _interactive_menu() -> None:
    """
    Menu interactif — affiché quand aucun argument CLI n'est fourni.

    MIT L1 — séparation concerns :
      Menu → saisit les choix → délègue à _run_model()
    """
    while True:
        print()
        print(_sep())
        print("  🎯  Record Linkage — PFE · Yacine Nobicho · Oran 1")
        print(_sep("─"))
        print("  [0]  Afficher le tableau des modèles")
        print("  [1]  Lancer un modèle (choix modèle + dataset)")
        print("  [2]  Lancer TOUS les modèles sur un dataset")
        print("  [3]  Smoke test d'intégration (2 epochs, vérification chaîne)")
        print("  [6]  Cross-validation K-fold [ROBUST-B] (restaurants — auto par modèle)")
        print("  [5]  Ouvrir MLflow UI  (backend = mlruns/{device})")
        print("  [4]  Quitter")
        print(_sep("─"))

        try:
            choice = input("  → Votre choix [0-6] : ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n  Au revoir.")
            return

        if choice == "0":
            # ── Tableau des modèles ──────────────────────────────────────────
            print()
            print(_sep())
            print("  TABLEAU DES 11 MODÈLES")
            print(_sep("─"))
            print(get_model_info_table())
            print(_sep())

        elif choice == "1":
            # ── Sélectionner modèle ──────────────────────────────────────────
            print()
            print(_sep("─"))
            print("  MODÈLES DISPONIBLES :")
            for i, name in enumerate(MODEL_ORDER, 1):
                print(f"    {i:>2}. {name}")
            print(_sep("─"))
            try:
                model_input = input("  → Nom ou numéro du modèle : ").strip()
                # Accepter numéro ou nom
                if model_input.isdigit():
                    idx = int(model_input) - 1
                    if 0 <= idx < len(MODEL_ORDER):
                        model_name = MODEL_ORDER[idx]
                    else:
                        print(f"  [!!] Numéro invalide (1-{len(MODEL_ORDER)})")
                        continue
                elif model_input in MODEL_ORDER:
                    model_name = model_input
                else:
                    print(f"  [!!] Modèle inconnu : '{model_input}'")
                    continue

                # Sélectionner dataset
                print()
                print("  DATASETS DISPONIBLES :")
                for i, ds in enumerate(DATASETS, 1):
                    print(f"    {i}. {ds}")
                print("      (dblp_acm = holdout, entraîner amazon_google d'abord)")
                ds_input = input("  → Nom ou numéro du dataset : ").strip()
                if ds_input.isdigit():
                    idx = int(ds_input) - 1
                    if 0 <= idx < len(DATASETS):
                        dataset_name = DATASETS[idx]
                    else:
                        print(f"  [!!] Numéro invalide (1-{len(DATASETS)})")
                        continue
                elif ds_input in DATASETS:
                    dataset_name = ds_input
                else:
                    print(f"  [!!] Dataset inconnu : '{ds_input}'")
                    continue

                # Mode normal / tuned
                mode_input = input("  → Mode [normal/tuned, défaut=normal] : ").strip().lower()
                mode = "tuned" if mode_input == "tuned" else "normal"

                _run_model(model_name, dataset_name, mode)

            except (KeyboardInterrupt, EOFError):
                print("\n  Annulé.")

        elif choice == "2":
            # ── Tous les modèles ─────────────────────────────────────────────
            print()
            print("  DATASETS DISPONIBLES :")
            for i, ds in enumerate(DATASETS, 1):
                print(f"    {i}. {ds}")
            try:
                ds_input = input("  → Nom ou numéro du dataset : ").strip()
                if ds_input.isdigit():
                    idx = int(ds_input) - 1
                    dataset_name = DATASETS[idx] if 0 <= idx < len(DATASETS) else None
                elif ds_input in DATASETS:
                    dataset_name = ds_input
                else:
                    dataset_name = None

                if dataset_name is None:
                    print(f"  [!!] Dataset invalide : '{ds_input}'")
                    continue

                mode_input = input("  → Mode [normal/tuned, défaut=normal] : ").strip().lower()
                mode = "tuned" if mode_input == "tuned" else "normal"

                _run_all_models(dataset_name, mode)

            except (KeyboardInterrupt, EOFError):
                print("\n  Annulé.")

        elif choice == "3":
            # ── Smoke test ───────────────────────────────────────────────────
            print()
            print(_sep())
            print("  🧪  SMOKE TEST — intégration end-to-end")
            print(_sep("─"))
            smoke_path = str(_ROOT / "tests" / "smoke_test.py")
            import subprocess
            result = subprocess.run(
                [sys.executable, smoke_path],
                cwd=str(_ROOT),
            )
            if result.returncode == 0:
                print("\n  ✅  Smoke test PASS — chaîne d'intégration saine")
            else:
                print("\n  ❌  Smoke test FAIL — voir traceback ci-dessus")

        elif choice == "5":
            # ── MLflow UI ────────────────────────────────────────────────────
            device = os.environ.get("TORCH_DEVICE", "cpu")
            backend = str(_ROOT / "mlruns" / device)
            port_input = input("  → Port MLflow [défaut=5000] : ").strip() or "5000"
            try:
                port = int(port_input)
            except ValueError:
                port = 5000
            print()
            print(_sep())
            print(f"  📊  MLflow UI — backend={backend}  port={port}")
            print(f"  Ouvrir : http://127.0.0.1:{port}")
            print(f"  Arrêter : Ctrl+C")
            print(_sep("─"))
            import subprocess
            subprocess.run(
                [
                    str(_ROOT / ".venv" / "bin" / "mlflow"),
                    "ui",
                    "--backend-store-uri", backend,
                    "--port", str(port),
                ],
                cwd=str(_ROOT),
            )

        elif choice == "6":
            # ── Cross-validation k-fold [ROBUST-B] — restaurants uniquement ────
            print()
            print(_sep("─"))
            print("  CROSS-VALIDATION K-FOLD [ROBUST-B] — restaurants uniquement")
            print("  (split cluster-level ; composite mean±std robuste vs point unique)")
            print(_sep("─"))
            try:
                k_input = input("  → Nombre de folds [défaut=5] : ").strip()
                k_folds = int(k_input) if k_input.isdigit() and int(k_input) >= 2 else 5

                print()
                print("  MODÈLES : 'all' (les 11, auto) ou un nom/numéro")
                for i, name in enumerate(MODEL_ORDER, 1):
                    print(f"    {i:>2}. {name}")
                model_input = input("  → Modèle ou 'all' : ").strip()

                if model_input.lower() == "all":
                    for _m in MODEL_ORDER:
                        _run_cross_validation(_m, "restaurants", k_folds)
                else:
                    if model_input.isdigit():
                        idx = int(model_input) - 1
                        if not (0 <= idx < len(MODEL_ORDER)):
                            print(f"  [!!] Numéro invalide (1-{len(MODEL_ORDER)})")
                            continue
                        model_name = MODEL_ORDER[idx]
                    elif model_input in MODEL_ORDER:
                        model_name = model_input
                    else:
                        print(f"  [!!] Modèle inconnu : '{model_input}'")
                        continue
                    _run_cross_validation(model_name, "restaurants", k_folds)

            except (KeyboardInterrupt, EOFError):
                print("\n  Annulé.")

        elif choice == "4":
            print("  Au revoir.")
            return

        else:
            print(f"  [!!] Choix invalide : '{choice}' — entrez 0, 1, 2, 3, 4, 5 ou 6")


# ==============================================================================
#  ARGPARSE CLI
# ==============================================================================

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Record Linkage — PFE · Yacine Nobicho · Oran 1\n"
            "Lance un ou tous les modèles Siamese sur un dataset."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exemples :\n"
            "  python main.py                              # menu interactif\n"
            "  python main.py --list                       # tableau des modèles\n"
            "  python main.py --model char_lstm --dataset restaurants\n"
            "  python main.py --model all --dataset amazon_google\n"
            "  python main.py --model char_transformer --dataset dblp_acm --mode tuned\n"
            "  python main.py --model all --dataset restaurants --mode cv --k-folds 5  # ROBUST-B\n"
            "  python main.py --smoke                      # smoke test\n"
        ),
    )
    parser.add_argument(
        "--model", "-m",
        metavar="NAME",
        help=(
            f"Nom du modèle à entraîner (ou 'all'). "
            f"Choix : {', '.join(MODEL_ORDER)}, all"
        ),
    )
    parser.add_argument(
        "--dataset", "-d",
        metavar="DS",
        choices=DATASETS,
        help=f"Dataset cible. Choix : {', '.join(DATASETS)}",
    )
    parser.add_argument(
        "--mode",
        choices=["normal", "tuned", "cv"],
        default="normal",
        help="Mode : normal (défaut) | tuned (Optuna best params) | cv (k-fold ROBUST-B, restaurants)",
    )
    parser.add_argument(
        "--k-folds",
        type=int,
        default=5,
        metavar="K",
        help="Nombre de folds pour --mode cv (défaut 5). restaurants uniquement.",
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="Afficher le tableau des 11 modèles et quitter",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Lancer le smoke test d'intégration et quitter",
    )
    return parser


# ==============================================================================
#  POINT D'ENTRÉE
# ==============================================================================

def _select_device_interactif() -> None:
    """
    Phase 2 — Sélection machine au démarrage.
    Délègue au helper PARTAGÉ core.config.select_device_interactive() — même
    implémentation que les models/*.py → un seul code device dans tout le projet.

    MIT L1 : device doit être choisi AVANT l'instanciation des modèles.
    MIT L2 : cudnn.deterministic sera activé automatiquement si cuda (Trainer.__init__).
    """
    from core.config import select_device_interactive
    select_device_interactive()


def main(argv: Optional[list] = None) -> int:
    """
    Point d'entrée principal.

    MIT L1 — Factory pattern : main() délègue à _run_model()
    MIT L2 — Tous les modèles Siamese accessibles via la même interface
    """
    parser = _build_parser()
    args   = parser.parse_args(argv)

    # Phase 2 — Sélection machine au démarrage (skip si CLI args passés directement)
    if args.model is None and args.dataset is None and not args.list and not args.smoke:
        _select_device_interactif()

    # ── [--list] ─────────────────────────────────────────────────────────────
    if args.list:
        print()
        print(_sep())
        print("  TABLEAU DES 11 MODÈLES SIAMESE")
        print(_sep("─"))
        print(get_model_info_table())
        print(_sep())
        return 0

    # ── [--smoke] ────────────────────────────────────────────────────────────
    if args.smoke:
        import subprocess
        smoke_path = str(_ROOT / "tests" / "smoke_test.py")
        result = subprocess.run([sys.executable, smoke_path], cwd=str(_ROOT))
        return result.returncode

    # ── Aucun argument → menu interactif ─────────────────────────────────────
    if args.model is None and args.dataset is None:
        _interactive_menu()
        return 0

    # ── Vérifier que model ET dataset sont fournis ───────────────────────────
    if args.model is None:
        parser.error("--model est requis quand --dataset est fourni")
    if args.dataset is None:
        parser.error("--dataset est requis quand --model est fourni")

    # ── [--mode cv] Cross-validation k-fold [ROBUST-B] ────────────────────────
    # restaurants uniquement : le split cluster-level k-fold (dataset.py) ne couvre
    # que le chemin homogène. amazon = split mapping-level (composantes connexes),
    # pas de rotation k-fold implémentée → refus explicite.
    if args.mode == "cv":
        if args.dataset != "restaurants":
            parser.error(
                "--mode cv : restaurants uniquement (split cluster-level k-fold). "
                "amazon_google/dblp_acm non supportés."
            )
        if args.k_folds < 2:
            parser.error("--k-folds doit être ≥ 2")
        if args.model == "all":
            # W3 — auto par modèle : k-fold sur les 11 modèles séquentiellement
            for _m in MODEL_ORDER:
                _run_cross_validation(_m, args.dataset, args.k_folds)
        else:
            if args.model not in _RUN_FN_MAP:
                parser.error(
                    f"Modèle inconnu : '{args.model}'. "
                    f"Disponibles : {', '.join(MODEL_ORDER)}, all"
                )
            _run_cross_validation(args.model, args.dataset, args.k_folds)
        return 0

    # ── Lancer ───────────────────────────────────────────────────────────────
    if args.model == "all":
        _run_all_models(args.dataset, args.mode)
        return 0

    if args.model not in _RUN_FN_MAP:
        parser.error(
            f"Modèle inconnu : '{args.model}'. "
            f"Disponibles : {', '.join(MODEL_ORDER)}, all"
        )

    # mode="tuned" → _run_model dispatche vers _TUNED_FN_MAP (bug-fix)
    results = _run_model(args.model, args.dataset, args.mode)
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
