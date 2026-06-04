# ==============================================================================
#  Fichier   : core/build_comparison.py
#  Rôle      : Générateur du LOG MASTER de comparaison — comparison_master.md
#              Lit TOUS les run_report.json + cv_report.json sur disque pour un
#              device et agrège : ranking normal + CI, normal vs tuned, K-fold
#              stability, bootstrap CI solidité, holdout 2-modes, décisions,
#              changements depuis la dernière génération.
#  Dépend de : results/{device}/{dataset}/{model}/{mode}/run_report.json
#              results/{device}/{dataset}/{model}/cv/cv_report.json
#  Utilisé   : core/tracker.py (appel auto en fin de save_run_report) + CLI
#  MIT L1    : Reproductibilité (vue d'ensemble unique de tous les runs)
#  MIT L2    : Généralisation (holdout 2-modes : delta_tuned vs delta_normal)
#  STATUT    : ✅ v1.0
#
#  Usage CLI :
#    python core/build_comparison.py            # device depuis TORCH_DEVICE (def cpu)
#    python core/build_comparison.py --device cpu
# ==============================================================================

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parent.parent

_DATASETS = ["restaurants", "amazon_google", "dblp_acm"]
_SOURCES  = ["restaurants", "amazon_google"]   # sources possibles pour holdout DBLP
_LOSSES   = ["bce", "focal", "contrastive", "triplet"]
_TARGETS  = {"restaurants": 0.82, "amazon_google": 0.75, "dblp_acm": 0.70}


# ──────────────────────────────────────────────────────────────────────────────
#  Lecture disque
# ──────────────────────────────────────────────────────────────────────────────

def _load_json(path: Path) -> Optional[dict]:
    """Charge un JSON, retourne None si absent/illisible (jamais de crash)."""
    try:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return None


def _scan_runs(results_root: Path) -> dict:
    """
    Scanne results/{device}/ → structure :
      runs[dataset][model][mode] = run_report.json (dict)
      cv[model]                  = cv_report.json (dict, restaurants)
    """
    runs: dict = {}
    cv:   dict = {}
    for ds in _DATASETS:
        ds_dir = results_root / ds
        if not ds_dir.is_dir():
            continue
        runs.setdefault(ds, {})
        for model_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir() and p.name != "cache"):
            model = model_dir.name
            for mode in ("normal", "tuned"):
                rep = _load_json(model_dir / mode / "run_report.json")
                if rep:
                    runs[ds].setdefault(model, {})[mode] = rep
            # K-fold (restaurants)
            cvr = _load_json(model_dir / "cv" / "cv_report.json")
            if cvr:
                cv[model] = cvr
    return {"runs": runs, "cv": cv}


# ──────────────────────────────────────────────────────────────────────────────
#  Helpers métriques
# ──────────────────────────────────────────────────────────────────────────────

def _best(report: dict) -> tuple:
    """(best_loss, best_composite) depuis un run_report."""
    if not report:
        return ("—", 0.0)
    return (report.get("best_loss", "—"), report.get("best_composite", 0.0) or 0.0)


def _loss_metric(report: dict, loss: str, key: str, default=None):
    return (report.get("losses", {}).get(loss, {}) or {}).get(key, default)


def _ci_str(report: dict, loss: str) -> str:
    ci = _loss_metric(report, loss, "ci_composite")
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        return f"[{ci[0]:.3f}–{ci[1]:.3f}]"
    return "—"


def _ci_overlap(rep_a: dict, rep_b: dict, loss: str) -> Optional[bool]:
    """True si les CI composite des 2 reports se chevauchent (gain non significatif)."""
    ca = _loss_metric(rep_a, loss, "ci_composite")
    cb = _loss_metric(rep_b, loss, "ci_composite")
    if not (isinstance(ca, (list, tuple)) and isinstance(cb, (list, tuple))):
        return None
    return not (ca[1] < cb[0] or cb[1] < ca[0])


# ──────────────────────────────────────────────────────────────────────────────
#  Sections du rapport
# ──────────────────────────────────────────────────────────────────────────────

def _section_ranking(runs: dict) -> list:
    lines = ["## §1 — RANKING NORMAL (composite best_loss + Bootstrap CI)", ""]
    lines.append("| # | Modèle | Restaurants | CI 95% | Amazon | CI 95% |")
    lines.append("|---|--------|-------------|--------|--------|--------|")
    # ranking par composite restaurants normal
    models = set()
    for ds in _SOURCES:
        models |= set(runs.get(ds, {}).keys())
    rows = []
    for m in models:
        r_rest = runs.get("restaurants", {}).get(m, {}).get("normal", {})
        r_amz  = runs.get("amazon_google", {}).get(m, {}).get("normal", {})
        bl_r, bc_r = _best(r_rest)
        bl_a, bc_a = _best(r_amz)
        rows.append((m, bc_r, bl_r, _ci_str(r_rest, bl_r) if r_rest else "—",
                     bc_a, bl_a, _ci_str(r_amz, bl_a) if r_amz else "—"))
    rows.sort(key=lambda x: x[1], reverse=True)
    for i, (m, bc_r, bl_r, ci_r, bc_a, bl_a, ci_a) in enumerate(rows, 1):
        lines.append(f"| {i} | {m} | {bc_r:.4f} {bl_r} | {ci_r} | {bc_a:.4f} {bl_a} | {ci_a} |")
    lines.append("")
    return lines


def _section_normal_vs_tuned(runs: dict) -> list:
    lines = ["## §2 — NORMAL vs TUNED (delta tuning + CI overlap)", ""]
    lines.append("| Modèle | Dataset | Normal | Tuned | Δ | CI overlap | Verdict |")
    lines.append("|--------|---------|--------|-------|---|------------|---------|")
    found = False
    for ds in _SOURCES:
        for m, modes in sorted(runs.get(ds, {}).items()):
            if "tuned" not in modes:
                continue
            found = True
            r_n = modes.get("normal", {})
            r_t = modes.get("tuned", {})
            _, bc_n = _best(r_n)
            bl_t, bc_t = _best(r_t)
            delta = bc_t - bc_n
            overlap = _ci_overlap(r_t, r_n, bl_t) if r_n else None
            ov_str = "—" if overlap is None else ("OUI" if overlap else "NON")
            if delta <= 0:
                verdict = "inutile ⚠"
            elif overlap:
                verdict = "non significatif ⚠"
            else:
                verdict = "gain réel ✓"
            lines.append(f"| {m} | {ds} | {bc_n:.4f} | {bc_t:.4f} | {delta:+.4f} | {ov_str} | {verdict} |")
    if not found:
        lines.append("| — | — | aucun run tuned trouvé | | | | |")
    lines.append("")
    return lines


def _section_kfold(cv: dict) -> list:
    lines = ["## §3 — K-FOLD STABILITY (ROBUST-B, restaurants)", ""]
    if not cv:
        lines += ["_Aucun cv_report.json trouvé (menu [6] non lancé)._", ""]
        return lines
    lines.append("| Modèle | Best loss | Mean ± Std | Stabilité | min/max |")
    lines.append("|--------|-----------|------------|-----------|---------|")
    for m, rep in sorted(cv.items()):
        losses = rep.get("losses", {})
        if not losses:
            continue
        bl = max(losses, key=lambda l: losses[l].get("composite_mean", 0) or 0)
        a = losses[bl]
        mean = a.get("composite_mean", 0) or 0
        std  = a.get("composite_std", 0) or 0
        stab = "STABLE ✓" if std < 0.04 else ("INSTABLE ⚠" if std < 0.06 else "TRÈS INSTABLE ❌")
        lines.append(f"| {m} | {bl} | {mean:.4f} ± {std:.4f} | {stab} | "
                     f"{a.get('composite_min',0):.3f}/{a.get('composite_max',0):.3f} |")
    lines.append("")
    return lines


def _section_bootstrap(runs: dict) -> list:
    lines = ["## §4 — BOOTSTRAP CI — SOLIDITÉ (width best_loss)", ""]
    buckets = {"TRÈS SOLIDE": [], "SOLIDE": [], "FRAGILE": [], "SUSPECT": []}
    for ds in _SOURCES:
        for m, modes in runs.get(ds, {}).items():
            r = modes.get("normal", {})
            if not r:
                continue
            bl, _ = _best(r)
            st = _loss_metric(r, bl, "ci_status")
            if st in buckets:
                buckets[st].append(f"{m}/{ds[:4]}")
    for st, items in buckets.items():
        if items:
            lines.append(f"- **{st}** : {', '.join(sorted(items))}")
    if not any(buckets.values()):
        lines.append("_Aucune donnée CI (bootstrap désactivé ?)._")
    lines.append("")
    return lines


def _section_holdout(runs: dict) -> list:
    lines = ["## §5 — HOLDOUT DBLP (généralisation cross-domain)", ""]
    dblp = runs.get("dblp_acm", {})
    if not dblp:
        lines += ["_Aucun run holdout DBLP trouvé._", ""]
        return lines
    lines.append("| Modèle | Δ normal | Δ tuned | Tuning généralise ? |")
    lines.append("|--------|----------|---------|---------------------|")
    for m, modes in sorted(dblp.items()):
        dn = dt = None
        r_n = modes.get("normal", {})
        r_t = modes.get("tuned", {})
        bl_n, _ = _best(r_n)
        bl_t, _ = _best(r_t)
        dn = _loss_metric(r_n, bl_n, "delta_generalization") if r_n else None
        dt = _loss_metric(r_t, bl_t, "delta_generalization") if r_t else None
        if dn is not None and dt is not None:
            verdict = "AIDE ✓" if dt > dn + 0.01 else ("NUIT ⚠" if dt < dn - 0.05 else "NEUTRE")
        else:
            verdict = "—"
        lines.append(f"| {m} | {dn if dn is not None else '—'} | "
                     f"{dt if dt is not None else '—'} | {verdict} |")
    lines.append("")
    return lines


def _section_decisions(runs: dict) -> list:
    lines = ["## §6 — DÉCISIONS FINALES", ""]
    deploy, review, reject = [], [], []
    for ds in _SOURCES:
        tgt = _TARGETS[ds]
        for m, modes in runs.get(ds, {}).items():
            r = modes.get("normal", {})
            if not r:
                continue
            _, bc = _best(r)
            tag = f"{m}/{ds[:4]}"
            if bc >= tgt:
                deploy.append(tag)
            elif bc >= tgt - 0.07:
                review.append(tag)
            else:
                reject.append(tag)
    lines.append(f"- **DEPLOY** ({len(deploy)}) : {', '.join(sorted(deploy)) or '—'}")
    lines.append(f"- **REVIEW** ({len(review)}) : {', '.join(sorted(review)) or '—'}")
    lines.append(f"- **REJECT** ({len(reject)}) : {', '.join(sorted(reject)) or '—'}")
    lines.append("")
    return lines


# ──────────────────────────────────────────────────────────────────────────────
#  Génération
# ──────────────────────────────────────────────────────────────────────────────

def build_comparison(device: Optional[str] = None, results_dir: Optional[Path] = None) -> Optional[Path]:
    """
    Génère results/{device}/comparison_master.md à partir de tous les run_report.

    Robuste : ne lève jamais (retourne None en cas d'erreur) → sûr à appeler
    automatiquement en fin de chaque run sans risquer de casser l'entraînement.
    """
    try:
        device = device or os.environ.get("TORCH_DEVICE", "cpu")
        results_root = results_dir or (_ROOT / "results" / device)
        if not results_root.is_dir():
            return None

        data = _scan_runs(results_root)
        runs, cv = data["runs"], data["cv"]

        out = [
            f"# COMPARAISON GLOBALE — 11 modèles × 2 datasets",
            f"> Régénéré : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · device={device}",
            f"> Source : tous les run_report.json + cv_report.json sur disque",
            "",
        ]
        out += _section_ranking(runs)
        out += _section_normal_vs_tuned(runs)
        out += _section_kfold(cv)
        out += _section_bootstrap(runs)
        out += _section_holdout(runs)
        out += _section_decisions(runs)

        out += [
            "## §7 — LÉGENDE",
            "- CI overlap OUI → gain tuning non significatif statistiquement.",
            "- Stabilité K-fold : STABLE std<0.04 · INSTABLE <0.06 · TRÈS INSTABLE ≥0.06.",
            "- Solidité CI : SOLIDE width<0.10 · FRAGILE <0.15 · SUSPECT ≥0.15 (→ K-fold).",
            "- Holdout : delta = composite(dblp) − composite(source). Tuning AIDE si Δtuned>Δnormal.",
            "",
        ]

        path = results_root / "comparison_master.md"
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
        return path
    except Exception:
        return None


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Génère comparison_master.md")
    p.add_argument("--device", default=os.environ.get("TORCH_DEVICE", "cpu"))
    args = p.parse_args(argv)
    path = build_comparison(device=args.device)
    if path:
        print(f"✅ comparison_master.md généré → {path}")
        return 0
    print("⚠  Aucun résultat trouvé ou erreur de génération.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
