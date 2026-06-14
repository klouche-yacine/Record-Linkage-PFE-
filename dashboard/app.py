#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dashboard interactif — Record Linkage PFE
==========================================
Lit les fiches `resultats/{model}.md` (frontmatter = ANALYSE) ET les artefacts disque
(`results/cpu/{ds}/{model}/{mode}/...` = logs/plots/métriques bruts) pour TOUT montrer.

Architecture :
  · Fiche  = explication des résultats (frontmatter + §0-§8).
  · Dashboard = vue détaillée de TOUT le travail, lue à la volée sur disque :
      dataset → mode → loss : bilan_4losses · table 30 métriques · run_{loss}.log complet ·
      plots clés (+ voir tout) · tuned : Optuna console + best_params + fANOVA.

Ajouts session 2026-06-12 :
  · Sweep de seuil INTERACTIF par loss (slider → acc/prec/recall/F1 recalculés en direct
    depuis predictions_{loss}.csv = le §4 rendu vivant).
  · Explorateur FP/FN par loss (table des paires mal classées lues sur predictions_{loss}.csv).
  · Vue comparative globale (comparison_master.md = ranking des 11 modèles) dans Vue d'ensemble.
  · Holdout DBLP 2-sources (vocab amazon ET restaurants → 2 deltas).
  · Logs tuned restaurants ET amazon (Optuna console + best_params) — auto-détectés.

Le dashboard lit le disque uniquement (ni code pipeline, ni YAML, ni résultats modifiés).

Lancer :  .venv/bin/python dashboard/app.py   →  http://127.0.0.1:7860
"""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import pandas as pd
import yaml

# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
FICHES_DIR = ROOT / "resultats"
RESULTS_DIR = ROOT / "results" / "cpu"
COMPARISON_MASTER = RESULTS_DIR / "comparison_master.md"
BILAN_PATH = FICHES_DIR / "BILAN.md"
SYNTHESE_PATH = FICHES_DIR / "SYNTHESE.md"
GLOSSAIRE_PATH = ROOT / "dashboard" / "glossaire.json"
CONFIG_DIR = ROOT / "config"
IMPORTANCE_ICON = {"haute": "🔴 haute", "moyenne": "🟠 moyenne", "faible": "⚪ faible"}

DATASET_LABELS = {
    "restaurants": "Restaurants",
    "amazon_google": "Amazon-Google",
    "dblp_acm": "DBLP (holdout)",
    "dblp_holdout": "DBLP (holdout)",
}
DECISION_ICON = {
    "DEPLOY": "🟢", "ROBUSTE": "🟢", "REVIEW": "🟡", "FRAGILE": "🟡",
    "REJECT": "🔴", "REWORK": "🔴", "absent": "⚪",
}
LOSSES = ["bce", "focal", "contrastive", "triplet"]
KEY_PLOTS = ["score_distribution", "confusion_matrix", "roc_curve", "threshold_analysis"]
# Cellules candidates (dataset_dir, mode, label) — affichées si run_report.json existe.
CELLS = [
    ("restaurants", "normal", "Restaurants — normal"),
    ("restaurants", "tuned", "Restaurants — tuned"),
    ("amazon_google", "normal", "Amazon-Google — normal"),
    ("amazon_google", "tuned", "Amazon-Google — tuned"),
    ("dblp_acm", "normal", "DBLP — holdout"),
]
METRIC_ORDER = [
    "composite", "auc", "f1", "recall", "precision", "accuracy", "average_precision",
    "tp", "tn", "fp", "fn", "score_gap", "gap", "status", "best_epoch", "max_epochs",
    "convergence_speed", "threshold", "best_threshold_info", "threshold_drift", "c8_needed",
    "ci_composite", "ci_width", "ci_status", "n_near_miss", "near_miss_range",
    "n_high_confidence_fp", "n_high_confidence_fn", "delta_generalization", "source_composite",
]


# --------------------------------------------------------------------------- #
# Helpers disque
# --------------------------------------------------------------------------- #
def read_text(path) -> str:
    p = Path(path)
    if not p.exists():
        return "(fichier absent)"
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return f"(erreur lecture : {e})"


def cell_dir(model, ds, mode) -> Path:
    return RESULTS_DIR / ds / model / mode


def cell_exists(model, ds, mode) -> bool:
    return (cell_dir(model, ds, mode) / "run_report.json").exists()


def metrics_df(model, ds, mode, loss) -> pd.DataFrame:
    p = cell_dir(model, ds, mode) / loss / "metrics.json"
    if not p.exists():
        return pd.DataFrame([{"Métrique": "—", "Valeur": "(absent)"}])
    d = json.load(open(p))
    rows, seen = [], set()
    for k in METRIC_ORDER:
        if k in d:
            v = d[k]
            v = f"{v:.4f}" if isinstance(v, float) else str(v)
            rows.append({"Métrique": k, "Valeur": v})
            seen.add(k)
    for k, v in d.items():
        if k not in seen and not isinstance(v, (list, dict)):
            v = f"{v:.4f}" if isinstance(v, float) else str(v)
            rows.append({"Métrique": k, "Valeur": v})
    return pd.DataFrame(rows)


def metric_value(model, ds, mode, loss, key, default=None):
    p = cell_dir(model, ds, mode) / loss / "metrics.json"
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8")).get(key, default)
    except (json.JSONDecodeError, OSError):
        return default


def loss_plots(model, ds, mode, loss) -> tuple[list, list]:
    """Retourne (plots_clés, autres_plots) pour une loss."""
    base = cell_dir(model, ds, mode) / loss / "plots" / loss
    key, others = [], []
    for k in KEY_PLOTS:
        f = base / f"{k}.png"
        if f.exists():
            key.append((str(f), k))
    for f in sorted(base.glob("*.png")):
        if f.stem not in KEY_PLOTS:
            others.append((str(f), f.stem))
    return key, others


def cell_plots(model, ds, mode) -> list:
    """Plots agrégés / holdout au niveau cellule (4losses, convergence, G18-G22, delta)."""
    out = []
    for f in sorted((cell_dir(model, ds, mode) / "plots").glob("*.png")):
        out.append((str(f), f.stem))
    return out


def losses_present(model, ds, mode) -> list[str]:
    return [l for l in LOSSES if (cell_dir(model, ds, mode) / l / "metrics.json").exists()]


# --------------------------------------------------------------------------- #
# Predictions — sweep de seuil + explorateur FP/FN (lecture predictions_{loss}.csv)
# --------------------------------------------------------------------------- #
def load_predictions(model, ds, mode, loss) -> pd.DataFrame | None:
    p = cell_dir(model, ds, mode) / loss / f"predictions_{loss}.csv"
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p)
    except (OSError, pd.errors.ParserError):
        return None
    if not {"score", "label"}.issubset(df.columns):
        return None
    return df


def sweep_counts(df: pd.DataFrame, thr: float):
    y = df["label"].astype(int).to_numpy()
    s = df["score"].astype(float).to_numpy()
    pred = (s >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    n = len(y)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return acc, prec, rec, f1, tp, tn, fp, fn


def sweep_md(df: pd.DataFrame, thr: float) -> str:
    acc, prec, rec, f1, tp, tn, fp, fn = sweep_counts(df, thr)
    obj = "✅ atteint" if (acc > 0.80 and prec > 0.80) else "❌ non atteint"
    return (
        f"**Seuil = {thr:.2f}** &nbsp;·&nbsp; acc = **{acc:.3f}** &nbsp;·&nbsp; "
        f"prec = **{prec:.3f}** &nbsp;·&nbsp; recall = **{rec:.3f}** &nbsp;·&nbsp; "
        f"F1 = **{f1:.3f}**\n\n"
        f"objectif acc & prec > 0.80 : **{obj}** &nbsp;|&nbsp; "
        f"TP={tp} · TN={tn} · FP={fp} · FN={fn} (n={tp+tn+fp+fn})"
    )


def atelier_list_cells(model) -> list[str]:
    """Liste plate des cellules avec predictions pour l'atelier seuil : 'ds · mode · loss'."""
    if not model:
        return []
    opts = []
    for ds, mode, _label in CELLS:
        if not cell_exists(model, ds, mode):
            continue
        for loss in losses_present(model, ds, mode):
            if (cell_dir(model, ds, mode) / loss / f"predictions_{loss}.csv").exists():
                opts.append(f"{ds} · {mode} · {loss}")
    return opts


def _parse_cell_str(cell_str):
    parts = [x.strip() for x in cell_str.split("·")]
    return parts if len(parts) == 3 else (None, None, None)


def atelier_default_thr(model, cell_str) -> float:
    if not model or not cell_str:
        return 0.80
    ds, mode, loss = _parse_cell_str(cell_str)
    if ds is None:
        return 0.80
    t = metric_value(model, ds, mode, loss, "threshold", 0.80)
    try:
        t = float(t)
    except (TypeError, ValueError):
        t = 0.80
    return min(max(t, 0.0), 1.0)


def atelier_render(model, cell_str, thr):
    empty = pd.DataFrame([{"type": "—", "score": "—", "text_a": "(sélectionne une cellule)", "text_b": ""}])
    if not model or not cell_str:
        return "*(sélectionne un modèle et une cellule)*", empty
    ds, mode, loss = _parse_cell_str(cell_str)
    if ds is None:
        return "*(cellule invalide)*", empty
    pdf = load_predictions(model, ds, mode, loss)
    if pdf is None or pdf.empty:
        return "*(predictions absentes pour cette cellule)*", empty
    return sweep_md(pdf, thr), fp_fn_table(pdf, thr)


def make_sweep_updater(df: pd.DataFrame):
    """Factory de closure pour le slider de seuil (df capturé par valeur, pas en défaut
    d'argument — un DataFrame en défaut casse l'inspection de signature de Gradio)."""
    def _upd(thr):
        return sweep_md(df, thr), fp_fn_table(df, thr)
    return _upd


def fp_fn_table(df: pd.DataFrame, thr: float, max_rows: int = 40) -> pd.DataFrame:
    y = df["label"].astype(int)
    pred = (df["score"].astype(float) >= thr).astype(int)
    fp_mask = (pred == 1) & (y == 0)
    fn_mask = (pred == 0) & (y == 1)
    sub = df[fp_mask | fn_mask].copy()
    if sub.empty:
        return pd.DataFrame([{"type": "—", "score": "—", "text_a": "(aucune erreur à ce seuil)", "text_b": ""}])
    sub["type"] = ["FP" if m else "FN" for m in fp_mask[fp_mask | fn_mask]]
    # FP triés score décroissant (haute confiance) · FN score croissant — on trie par |score-thr| desc
    sub["_conf"] = (sub["score"].astype(float) - thr).abs()
    sub = sub.sort_values("_conf", ascending=False).head(max_rows)
    cols = [c for c in ("type", "score", "text_a", "text_b") if c in sub.columns]
    out = sub[cols].copy()
    if "score" in out.columns:
        out["score"] = out["score"].astype(float).round(4)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Holdout DBLP 2-sources
# --------------------------------------------------------------------------- #
def dblp_two_source_df(model):
    """DBLP holdout = 2 sources (amazon + restaurants), chacune ré-encode DBLP avec son vocab.
    Lit run_report.json → 2 deltas par loss. composite(dblp·vocab rest) = ref_rest + delta_rest."""
    rp = cell_dir(model, "dblp_acm", "normal") / "run_report.json"
    if not rp.exists():
        return None
    try:
        losses = json.loads(rp.read_text(encoding="utf-8")).get("losses", {})
    except (json.JSONDecodeError, OSError):
        return None
    rows = []
    for loss in LOSSES:
        b = losses.get(loss)
        if not isinstance(b, dict):
            continue
        d_amz = b.get("delta_generalization")
        src_amz = b.get("source_composite")
        dblp_amz = b.get("composite")
        d_rest = b.get("delta_restaurants")
        ref_rest = b.get("composite_restaurants_ref")
        dblp_rest = (ref_rest + d_rest) if (ref_rest is not None and d_rest is not None) else None
        rows.append({
            "loss": loss,
            "DBLP·vocab amazon": f"{dblp_amz:.4f}" if dblp_amz is not None else "—",
            "src amazon": f"{src_amz:.4f}" if src_amz is not None else "—",
            "Δ amazon": f"{d_amz:+.3f}" if d_amz is not None else "—",
            "DBLP·vocab restaurants": f"{dblp_rest:.4f}" if dblp_rest is not None else "—",
            "src restaurants": f"{ref_rest:.4f}" if ref_rest is not None else "—",
            "Δ restaurants": f"{d_rest:+.3f}" if d_rest is not None else "—",
            "robuste 2 sources ?": "✓ OUI" if (d_amz or 0) > 0 and (d_rest or 0) > 0 else "non",
        })
    return pd.DataFrame(rows) if rows else None


# --------------------------------------------------------------------------- #
# Fiches (frontmatter + corps)
# --------------------------------------------------------------------------- #
def parse_fiche(path: Path) -> dict | None:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return None
    parts = text.split("---", 2)
    if len(parts) < 3:
        return None
    try:
        meta = yaml.safe_load(parts[1]) or {}
    except yaml.YAMLError:
        return None
    meta["_body"] = parts[2].strip()
    meta["_file"] = path.name
    return meta


def load_all_fiches() -> dict[str, dict]:
    fiches = {}
    for p in sorted(FICHES_DIR.glob("*.md")):
        if p.name.startswith("00_"):
            continue
        meta = parse_fiche(p)
        if meta and meta.get("model"):
            fiches[meta["model"]] = meta
    return fiches


def _fmt(v, nd=4):
    if v is None or v == "":
        return "—"
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}"
    return str(v)


def _dblp_delta_str(dh: dict) -> str:
    """Deltas de généralisation cross-domain (Δ normal / Δ tuned), signés."""
    dn, dt = dh.get("delta_normal"), dh.get("delta_tuned")
    parts = []
    if dn is not None:
        parts.append(f"Δn={dn:+.3f}")
    if dt is not None:
        parts.append(f"Δt={dt:+.3f}")
    return " / ".join(parts) if parts else "—"


# --------------------------------------------------------------------------- #
# Théorie & Implémentation — glossaire.json (source unique DRY) + §1.0 fiches
# --------------------------------------------------------------------------- #
def load_glossaire() -> dict:
    try:
        return json.loads(GLOSSAIRE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _esc(s) -> str:
    """Échappe les pipes pour ne pas casser les tables markdown."""
    return str(s).replace("|", "\\|").replace("\n", " ")


def glossaire_pipeline_md(g) -> str:
    out = ["### A · Pipeline & split (zéro fuite)", ""]
    for it in g.get("pipeline", []):
        out.append(f"**{it['titre']}**  \n{it['texte']}\n")
    return "\n".join(out)


def glossaire_tokenisation_md(g) -> str:
    t = g.get("tokenisation", {})
    out = ["### B · Du texte aux tokens", "", t.get("intro", ""), ""]
    nz = t.get("nettoyage", {})
    out.append(f"**Nettoyage commun** (`{nz.get('fonction', '_clean_text')}`) :")
    for e in nz.get("etapes", []):
        out.append(f"- {e}")
    out += ["", "**Trois familles de vocabulaire :**", "",
            "| Famille | Opération | Description | Modèles |", "|---|---|---|---|"]
    for f in t.get("familles", []):
        out.append(f"| **{_esc(f['nom'])}** | `{_esc(f['operation'])}` | "
                   f"{_esc(f['description'])} | {_esc(f['modeles'])} |")
    ex = t.get("exemple", {})
    if ex:
        out += ["", f"**Exemple réel — `{ex.get('mot')}`** :",
                f"- char ({len(ex.get('char', []))}) : `{ex.get('char')}`",
                f"- n-gramme 2+3 ({len(ex.get('ngram_total', []))}) : `{ex.get('ngram_total')}`",
                "", f"> {ex.get('lecture', '')}"]
    return "\n".join(out)


def glossaire_briques_md(g) -> str:
    out = ["### C · Briques d'architecture (+ modèles, MIT)", "",
           "| Brique | Rôle | Pourquoi | Modèles | MIT |", "|---|---|---|---|---|"]
    for b in g.get("briques", []):
        out.append(f"| **{_esc(b['nom'])}** | {_esc(b['role'])} | {_esc(b['pourquoi'])} | "
                   f"{_esc(b.get('modeles', '—'))} | {_esc(b['mit'])} |")
    return "\n".join(out)


def glossaire_jetons_md(g) -> str:
    j = g.get("jetons_speciaux", {})
    out = ["### Jetons spéciaux (PAD · UNK · BOS · EOS)", "", j.get("intro", ""), "",
           "| Jeton | idx | Rôle | Pourquoi |", "|---|---|---|---|"]
    for t in j.get("jetons", []):
        out.append(f"| **{_esc(t['nom'])}** | {t['idx']} | {_esc(t['role'])} | {_esc(t['pourquoi'])} |")
    return "\n".join(out)


def glossaire_hyperparams_md(g) -> str:
    """Section D — exhaustive, groupée par catégorie, avec importance qualitative."""
    cats = ["Optimisation", "Régularisation", "Architecture", "Losses", "Décision"]
    hps = g.get("hyperparametres", [])
    out = ["### D · Hyperparamètres (tous · rôle · importance · MIT · plage)", "",
           "*Importance qualitative générale ; l'importance chiffrée (fANOVA) est dans le panneau "
           "« détail par modèle » plus bas.*", ""]
    for cat in cats:
        rows = [h for h in hps if h.get("categorie") == cat]
        if not rows:
            continue
        out += [f"#### {cat}", "", "| Hyperparamètre | Rôle | Importance | MIT | Plage | Note |",
                "|---|---|---|---|---|---|"]
        for h in rows:
            imp = IMPORTANCE_ICON.get(h.get("importance", ""), h.get("importance", "—"))
            out.append(f"| **{_esc(h['nom'])}** | {_esc(h['role'])} | {imp} | {_esc(h['mit'])} | "
                       f"`{_esc(h.get('plage', '—'))}` | {_esc(h.get('note', ''))} |")
        out.append("")
    return "\n".join(out)


def glossaire_acronymes_md(g) -> str:
    out = ["### E · Acronymes", "", "| Sigle | Sens |", "|---|---|"]
    for a in g.get("acronymes", []):
        out.append(f"| **{_esc(a['sigle'])}** | {_esc(a['sens'])} |")
    return "\n".join(out)


def glossaire_datasets_md(g) -> str:
    d = g.get("datasets", {})
    out = ["### Datasets (restaurants · amazon · dblp)", "", d.get("intro", ""), "",
           "| Dataset | Type | Taille | Test | Colonnes | Losses (réglées par dataset) | Cible & specifics |",
           "|---|---|---|---|---|---|---|"]
    for it in d.get("items", []):
        out.append(f"| **{_esc(it['nom'])}** | {_esc(it['type'])} | {_esc(it['taille'])} | "
                   f"{_esc(it['test'])} | {_esc(it['colonnes'])} | {_esc(it['losses'])} | "
                   f"{_esc(it['cible'])} |")
    return "\n".join(out)


def glossaire_scores_md(g) -> str:
    s = g.get("scores", {})
    out = ["### Score : du cosinus à [0,1]", "", s.get("intro", ""), "",
           "| Formule de score | Calcul | Modèles | Plage | Note |", "|---|---|---|---|---|"]
    for f in s.get("formules", []):
        out.append(f"| **{_esc(f['nom'])}** | `{_esc(f['formule'])}` | {_esc(f['modeles'])} | "
                   f"{_esc(f['plage'])} | {_esc(f['note'])} |")
    return "\n".join(out)


def glossaire_losses_md(g) -> str:
    L = g.get("losses", {})
    out = ["### Les 4 fonctions de perte", "", L.get("intro", ""), "",
           "| Loss | Famille | MIT | Optimise | Quand elle gagne | Hyperparamètres |",
           "|---|---|---|---|---|---|"]
    for it in L.get("items", []):
        out.append(f"| **{_esc(it['nom'])}** | {_esc(it['famille'])} | {_esc(it['mit'])} | "
                   f"{_esc(it['optimise'])} | {_esc(it['quand_gagne'])} | {_esc(it['hyperparams'])} |")
    return "\n".join(out)


def glossaire_statuts_md(g) -> str:
    s = g.get("statuts", {})
    out = ["### Statuts & décisions de l'audit", "", s.get("intro", ""), "",
           "**Statuts evaluator (santé du run) :**", "",
           "| Statut | Sens | Action (MIT) |", "|---|---|---|"]
    for it in s.get("evaluator", []):
        out.append(f"| **{_esc(it['nom'])}** | {_esc(it['sens'])} | {_esc(it['action'])} |")
    out += ["", "**Métriques de santé :**", "", "| Métrique | Sens |", "|---|---|"]
    for it in s.get("metriques_sante", []):
        out.append(f"| **{_esc(it['nom'])}** | {_esc(it['sens'])} |")
    out += ["", "**Décisions de déploiement :**", "", "| Décision | Sens |", "|---|---|"]
    for it in s.get("decisions", []):
        out.append(f"| **{_esc(it['nom'])}** | {_esc(it['sens'])} |")
    return "\n".join(out)


def glossaire_tracking_md(g) -> str:
    t = g.get("tracking", {})
    out = ["### Suivi d'expériences (MLflow & logs)", "", t.get("intro", ""), ""]
    for p in t.get("points", []):
        out.append(f"- {p}")
    return "\n".join(out)


def forward_steps(meta: dict) -> list[list[str]]:
    """Extrait les lignes de la table §1.0 (forward pas-à-pas) d'une fiche — DRY total."""
    lines = meta.get("_body", "").splitlines()
    start = next((i for i, l in enumerate(lines) if "§1.0" in l), None)
    if start is None:
        return []
    steps = []
    for ln in lines[start + 1:]:
        s = ln.strip()
        if s.startswith("## "):
            break
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if cells and cells[0].isdigit():
                steps.append(cells)
    return steps


def forward_step_md(steps, k) -> str:
    if not steps:
        return "_Pas de §1.0 forward dans cette fiche._"
    k = max(1, min(int(k), len(steps)))
    out = [f"**Forward pass — étape {k} / {len(steps)}**", ""]
    for i, st in enumerate(steps, 1):
        etape = st[1] if len(st) > 1 else ""
        transfo = st[2] if len(st) > 2 else ""
        pourquoi = st[3] if len(st) > 3 else ""
        if i < k:
            out.append(f"{i}. ✅ {etape} — `{transfo}`")
        elif i == k:
            out.append(f"\n### ▶ {i}. {etape}\n"
                       f"- **transformation des dimensions** : {transfo}\n"
                       f"- **pourquoi** : {pourquoi}\n")
        else:
            out.append(f"{i}. ◻︎ _{etape}_")
    return "\n".join(out)


def model_hp_df(model, ds):
    """Table hyperparamètre × loss lue du run_report.json normal."""
    rp = cell_dir(model, ds, "normal") / "run_report.json"
    if not rp.exists():
        return None
    try:
        hp = json.loads(rp.read_text(encoding="utf-8")).get("hyperparameters", {})
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(hp, dict) or not hp:
        return None
    keys = []
    for loss in LOSSES:
        d = hp.get(loss)
        if isinstance(d, dict):
            for k in d:
                if k not in keys:
                    keys.append(k)
    if not keys:
        return None
    rows = []
    for k in keys:
        row = {"hyperparamètre": k}
        for loss in LOSSES:
            d = hp.get(loss)
            v = d.get(k, "—") if isinstance(d, dict) else "—"
            row[loss] = f"{v:.4g}" if isinstance(v, float) else str(v)
        rows.append(row)
    return pd.DataFrame(rows)


def hp_defs_md(present_keys, glos) -> str:
    """Définitions glossaire des hyperparamètres réellement présents (match par sous-chaîne)."""
    out = []
    for d in glos.get("hyperparametres", []):
        nom = d["nom"]
        if any(k in nom for k in present_keys):
            note = f" ({d['note']})" if d.get("note") else ""
            out.append(f"- **{nom}** · _{d.get('mit', '')}_ · plage `{d.get('plage', '—')}` — "
                       f"{d.get('role', '')}{note}")
    return "\n".join(out)


def model_fanova_df(model, ds):
    """Importance fANOVA (Optuna) par stratégie, lue dans optuna_{strategy}.json (mode tuned)."""
    base = cell_dir(model, ds, "tuned")
    strategies = ["bce_focal", "contrastive", "triplet"]
    data, params = {}, []
    for strat in strategies:
        p = base / f"optuna_{strat}.json"
        if not p.exists():
            continue
        try:
            imp = json.loads(p.read_text(encoding="utf-8")).get("importance", {})
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(imp, dict) or not imp:
            continue
        data[strat] = imp
        for k in imp:
            if k not in params:
                params.append(k)
    if not data:
        return None
    params.sort(key=lambda k: max(data[s].get(k, 0) for s in data), reverse=True)
    rows = []
    for k in params:
        row = {"hyperparamètre": k}
        for strat in strategies:
            v = data.get(strat, {}).get(k)
            row[strat] = f"{v * 100:.1f}%" if isinstance(v, (int, float)) else "—"
        rows.append(row)
    return pd.DataFrame(rows)


def model_yaml_md(model, ds):
    """Extrait réel du config/{ds}.yaml : models.{model}.training + bloc losses."""
    p = CONFIG_DIR / f"{ds}.yaml"
    if not p.exists():
        return None
    try:
        cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return None
    mblock = (cfg.get("models", {}) or {}).get(model)
    if not mblock:
        return None
    snippet = {
        "models": {model: {"training": mblock.get("training", {})}},
        "losses": cfg.get("losses", {}),
    }
    try:
        return yaml.safe_dump(snippet, sort_keys=False, allow_unicode=True,
                              default_flow_style=False)
    except yaml.YAMLError:
        return None


# --------------------------------------------------------------------------- #
# Vue d'ensemble
# --------------------------------------------------------------------------- #
def build_overview(fiches) -> pd.DataFrame:
    rows = []
    for model, meta in fiches.items():
        comp = meta.get("complexite", "")
        champ = meta.get("champion_loss_objectif", "—")
        ds_block = meta.get("datasets", {}) or {}
        for ds_key in ("restaurants", "amazon_google"):
            d = ds_block.get(ds_key)
            if not d:
                continue
            dec = str(d.get("decision", "—"))
            obj = d.get("objectif_atteint")
            rows.append({
                "Modèle": model, "★": comp, "Dataset": DATASET_LABELS.get(ds_key, ds_key),
                "Décision": f"{DECISION_ICON.get(dec, '')} {dec}".strip(),
                "best_loss": d.get("best_loss", "—"), "composite": _fmt(d.get("composite")),
                "acc": _fmt(d.get("acc"), 3), "prec": _fmt(d.get("prec"), 3),
                "recall": _fmt(d.get("recall"), 3),
                "obj.≥0.80": "✅" if obj else ("❌" if obj is False else "—"),
                "CI": str(d.get("ci_status", "—")), "champion obj.": champ,
            })
        dh = ds_block.get("dblp_holdout")
        if dh:
            verdict = str(dh.get("verdict", "—"))
            rows.append({
                "Modèle": model, "★": comp, "Dataset": DATASET_LABELS["dblp_holdout"],
                "Décision": f"{DECISION_ICON.get(verdict, '')} {verdict}".strip(),
                "best_loss": dh.get("best_loss", champ),
                "composite": _fmt(dh.get("composite")),
                "acc": _fmt(dh.get("acc"), 3), "prec": _fmt(dh.get("prec"), 3),
                "recall": _fmt(dh.get("recall"), 3), "obj.≥0.80": "—",
                "CI": _dblp_delta_str(dh), "champion obj.": champ,
            })
    return pd.DataFrame(rows)


def filter_overview(df, datasets, decisions, only_obj):
    out = df.copy()
    if datasets:
        out = out[out["Dataset"].isin(datasets)]
    if decisions:
        out = out[out["Décision"].apply(lambda x: any(d in x for d in decisions))]
    if only_obj:
        out = out[out["obj.≥0.80"] == "✅"]
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Carte synthèse d'un modèle (depuis la fiche)
# --------------------------------------------------------------------------- #
def synthese_md(model, fiches) -> str:
    meta = fiches.get(model, {})
    champ = meta.get("champion_loss_objectif", "—")
    lines = [f"## {model}  ·  {meta.get('complexite', '')}  ·  champion objectif : `{champ}`",
             f"*MIT {meta.get('mit', '—')} · vocab {meta.get('vocab', '—')} · "
             f"score = {meta.get('score_formula', '—')}*", "",
             "| Dataset | Décision | best_loss | composite | acc | prec | recall | obj. | CI |",
             "|---|---|---|---|---|---|---|---|---|"]
    ds_block = meta.get("datasets", {}) or {}
    for ds_key in ("restaurants", "amazon_google"):
        d = ds_block.get(ds_key)
        if not d:
            continue
        dec = str(d.get("decision", "—"))
        oa = d.get("objectif_atteint")
        lines.append(
            f"| {DATASET_LABELS.get(ds_key, ds_key)} | {DECISION_ICON.get(dec,'')} {dec} | "
            f"{d.get('best_loss','—')} | {_fmt(d.get('composite'))} | {_fmt(d.get('acc'),3)} | "
            f"{_fmt(d.get('prec'),3)} | {_fmt(d.get('recall'),3)} | "
            f"{'✅' if oa else ('❌' if oa is False else '—')} | {d.get('ci_status','—')} |")
    dh = ds_block.get("dblp_holdout")
    if dh:
        verdict = str(dh.get("verdict", "—"))
        lines.append(
            f"| DBLP (holdout) | {DECISION_ICON.get(verdict,'')} {verdict} | {dh.get('best_loss', champ)} | "
            f"{_fmt(dh.get('composite'))} | "
            f"{_fmt(dh.get('acc'),3)} | {_fmt(dh.get('prec'),3)} | {_fmt(dh.get('recall'),3)} | — | {_dblp_delta_str(dh)} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def build_app() -> gr.Blocks:
    fiches = load_all_fiches()
    models = sorted(fiches.keys())
    overview = build_overview(fiches)
    all_ds = sorted(overview["Dataset"].unique().tolist()) if not overview.empty else []
    all_dec = ["DEPLOY", "ROBUSTE", "REVIEW", "FRAGILE", "REJECT", "REWORK"]
    n_deploy = int(overview["Décision"].str.contains("DEPLOY").sum()) if not overview.empty else 0
    comparison_master_txt = read_text(COMPARISON_MASTER)
    # Bilan comparatif transversal (frontmatter YAML retiré pour un rendu propre)
    _bilan_raw = read_text(BILAN_PATH)
    bilan_txt = _bilan_raw.split("---", 2)[2] if _bilan_raw.startswith("---") else _bilan_raw
    # Glossaire théorie (source unique DRY). SYNTHESE.md reste un fichier (base des slides), sans onglet.
    glos = load_glossaire()

    with gr.Blocks(title="Record Linkage PFE — Dashboard") as app:
        gr.Markdown(
            f"# 🔗 Record Linkage — Dashboard d'audit\n"
            f"**{len(models)} modèle(s)** · {n_deploy} cellule(s) DEPLOY · "
            f"fiches `resultats/*.md` (analyse) + artefacts disque (logs/plots/métriques bruts) · "
            f"composite = 0.40·AUC + 0.40·F1 + 0.20·Recall · objectif = acc ET prec > 0.80")

        # ---- Onglet 1 : Vue d'ensemble -------------------------------------- #
        with gr.Tab("📊 Vue d'ensemble"):
            with gr.Row():
                f_ds = gr.CheckboxGroup(all_ds, label="Datasets", value=[])
                f_dec = gr.CheckboxGroup(all_dec, label="Décision", value=[])
                f_obj = gr.Checkbox(label="Objectif acc&prec ≥ 0.80 uniquement", value=False)
            table = gr.Dataframe(value=overview, interactive=False, wrap=True)
            gr.Markdown("🟢 DEPLOY/ROBUSTE · 🟡 REVIEW/FRAGILE · 🔴 REJECT · "
                        "Objectif (acc ET prec > 0.80) ≠ composite.")
            for c in (f_ds, f_dec, f_obj):
                c.change(lambda a, b, o: filter_overview(overview, a, b, o),
                         [f_ds, f_dec, f_obj], table)
            with gr.Accordion("🏆 Vue comparative globale — comparison_master.md (ranking des 11 modèles)",
                              open=False):
                gr.Markdown(comparison_master_txt)

        # ---- Onglet : Bilan comparatif (fiche transversale BILAN.md) -------- #
        with gr.Tab("📊 Bilan comparatif"):
            gr.Markdown(
                bilan_txt if bilan_txt.strip()
                else "_`resultats/BILAN.md` introuvable._")

        # ---- Onglet : Théorie & Implémentation (glossaire.json + §1.0) ---- #
        with gr.Tab("🔬 Théorie & Implémentation"):
            gr.Markdown(
                "# 🔬 Théorie & Implémentation\n"
                "*Source unique (DRY) : `dashboard/glossaire.json` pour les briques/hyperparamètres/"
                "acronymes, et le **§1.0** des fiches pour le forward pas-à-pas.*")
            with gr.Accordion("A · Pipeline & split (zéro fuite)", open=False):
                gr.Markdown(glossaire_pipeline_md(glos))
            with gr.Accordion("📚 Datasets (restaurants · amazon · dblp)", open=False):
                gr.Markdown(glossaire_datasets_md(glos))
            with gr.Accordion("B · Du texte aux tokens (char · ngram · TF-IDF)", open=False):
                gr.Markdown(glossaire_tokenisation_md(glos))
            with gr.Accordion("B′ · Jetons spéciaux (PAD · UNK · BOS · EOS)", open=False):
                gr.Markdown(glossaire_jetons_md(glos))
            with gr.Accordion("C · Glossaire des briques (+ modèles, MIT)", open=False):
                gr.Markdown(glossaire_briques_md(glos))
            with gr.Accordion("🎯 Score : (cosinus+1)/2 vs sigmoid·temperature", open=False):
                gr.Markdown(glossaire_scores_md(glos))
            with gr.Accordion("🧮 Les 4 fonctions de perte (BCE · Focal · Contrastive · Triplet)",
                              open=False):
                gr.Markdown(glossaire_losses_md(glos))
            with gr.Accordion("D · Glossaire des hyperparamètres (+ MIT, plages, importance)",
                              open=False):
                gr.Markdown(glossaire_hyperparams_md(glos))
            with gr.Accordion("🩺 Statuts & décisions (GOOD/OVERFIT/UNDERFIT/COLLAPSE → "
                              "DEPLOY/REVIEW/REJECT)", open=False):
                gr.Markdown(glossaire_statuts_md(glos))
            with gr.Accordion("E · Acronymes", open=False):
                gr.Markdown(glossaire_acronymes_md(glos))
            with gr.Accordion("🧪 Suivi d'expériences (MLflow & logs)", open=False):
                gr.Markdown(glossaire_tracking_md(glos))

            gr.Markdown(
                "---\n## 🧩 Détail composé par modèle\n"
                "*Hyperparamètres réels (`run_report.json`) × définitions (glossaire) × "
                "forward pas-à-pas (§1.0 de la fiche).*")
            th_sel = gr.Dropdown(models, label="Modèle",
                                 value=models[0] if models else None)

            @gr.render(inputs=th_sel)
            def render_theorie(model):
                if not model:
                    gr.Markdown("Aucun modèle.")
                    return
                meta = fiches.get(model, {})
                gr.Markdown(f"### ⏯️ Forward pass pas-à-pas — `{model}`")
                steps = forward_steps(meta)
                if steps:
                    gr.Markdown("*Glisse pour dérouler le forward étape par étape "
                                "(dimensions + « pourquoi »).*")
                    stp = gr.Slider(1, len(steps), value=1, step=1, label="étape du forward")
                    fout = gr.Markdown(forward_step_md(steps, 1))
                    stp.change(lambda k, _s=steps: forward_step_md(_s, k), stp, fout)
                else:
                    gr.Markdown("_Pas de §1.0 forward dans cette fiche._")

                for ds in ("restaurants", "amazon_google"):
                    df = model_hp_df(model, ds)
                    ytxt = model_yaml_md(model, ds)
                    fdf = model_fanova_df(model, ds)
                    if df is None and ytxt is None and fdf is None:
                        continue
                    gr.Markdown(f"---\n#### 🗂️ {DATASET_LABELS.get(ds, ds)}")
                    if ytxt:
                        with gr.Accordion(f"📄 YAML réel — config/{ds}.yaml "
                                          f"(models.{model}.training + losses)", open=False):
                            gr.Code(ytxt, language="yaml")
                    if df is not None:
                        with gr.Accordion("⚙️ Hyperparamètres actifs (par loss) + définitions",
                                          open=False):
                            gr.Dataframe(value=df, interactive=False, wrap=True)
                            defs = hp_defs_md(set(df["hyperparamètre"]), glos)
                            if defs:
                                gr.Markdown("**Définitions (glossaire) :**\n\n" + defs)
                    if fdf is not None:
                        with gr.Accordion("📊 Importance fANOVA (Optuna tuned) — quel hyperparam "
                                          "pilote la perf", open=False):
                            gr.Markdown(
                                "*Part de variance de la performance expliquée par chaque "
                                "hyperparamètre (fANOVA, en %), par stratégie de tuning. "
                                "Plus c'est haut, plus le réglage compte.*")
                            gr.Dataframe(value=fdf, interactive=False, wrap=True)

        # ---- Onglet 2 : Détail par modèle (viewer hiérarchique) ------------- #
        with gr.Tab("🔬 Détail par modèle"):
            sel = gr.Dropdown(models, label="Modèle", value=models[0] if models else None)

            @gr.render(inputs=sel)
            def render_detail(model):
                if not model:
                    gr.Markdown("Aucun modèle.")
                    return
                gr.Markdown(synthese_md(model, fiches))
                with gr.Accordion("📄 Fiche complète (analyse §0-§8)", open=False):
                    gr.Markdown(fiches.get(model, {}).get("_body", ""))

                gr.Markdown("---\n### 🗂️ Détail par cellule (dataset → mode → loss)")
                for ds, mode, label in CELLS:
                    if not cell_exists(model, ds, mode):
                        continue
                    is_tuned = (mode == "tuned")
                    with gr.Accordion(f"{'🔧 ' if is_tuned else '📁 '}{label}", open=False):
                        # bilan 4 losses
                        bilan = read_text(cell_dir(model, ds, mode) / "bilan_4losses.log")
                        with gr.Accordion("📋 bilan_4losses.log", open=True):
                            gr.Code(bilan, label="bilan_4losses")
                        # holdout DBLP : table 2-sources (vocab amazon + vocab restaurants)
                        if ds == "dblp_acm":
                            ts_df = dblp_two_source_df(model)
                            if ts_df is not None:
                                gr.Markdown(
                                    "**🌐 Holdout 2-sources** — DBLP est ré-encodé par le vocab de *chaque* source "
                                    "→ 2 deltas. `Δ>0` = généralise mieux que la source. "
                                    "*robuste 2 sources* = Δ+ depuis amazon **ET** restaurants."
                                )
                                gr.Dataframe(value=ts_df, interactive=False, wrap=True,
                                             label="DBLP holdout — 2 sources")
                        # plots agrégés / holdout
                        cps = cell_plots(model, ds, mode)
                        if cps:
                            lbl = "📈 Plots holdout (G18-G22)" if ds == "dblp_acm" else "📈 Plots agrégés"
                            with gr.Accordion(lbl, open=False):
                                gr.Gallery(value=cps, columns=3, height=380, allow_preview=True)
                        # tuned : Optuna console + best_params (restaurants ET amazon)
                        if is_tuned:
                            with gr.Accordion("🔧 Optuna (TPE) — console + best_params + fANOVA", open=False):
                                for strat in ("bce_focal", "contrastive", "triplet"):
                                    cpath = cell_dir(model, ds, mode) / "logs" / f"optuna_{strat}_console.log"
                                    if cpath.exists():
                                        gr.Code(read_text(cpath), label=f"optuna_{strat}_console.log")
                                bp = cell_dir(model, ds, mode) / "tuned_hyperparams.log"
                                if bp.exists():
                                    gr.Code(read_text(bp), label="tuned_hyperparams.log")
                        # par loss
                        for loss in losses_present(model, ds, mode):
                            with gr.Accordion(f"▸ {loss}", open=False):
                                gr.Dataframe(value=metrics_df(model, ds, mode, loss),
                                             interactive=False, wrap=True, label="métriques")
                                rlog = cell_dir(model, ds, mode) / "logs" / f"run_{loss}.log"
                                with gr.Accordion(f"📜 run_{loss}.log (train/val/test complet)", open=False):
                                    gr.Code(read_text(rlog), label=f"run_{loss}.log")

                                # --- Sweep de seuil interactif + explorateur FP/FN (predictions) ---
                                pdf = load_predictions(model, ds, mode, loss)
                                if pdf is not None and not pdf.empty:
                                    thr0 = metric_value(model, ds, mode, loss, "threshold", 0.80)
                                    try:
                                        thr0 = float(thr0)
                                    except (TypeError, ValueError):
                                        thr0 = 0.80
                                    thr0 = min(max(thr0, 0.0), 1.0)
                                    with gr.Accordion("🎚️ Sweep de seuil interactif + explorateur FP/FN", open=True):
                                        gr.Markdown(
                                            f"*{len(pdf)} paires de test · le seuil YAML utilisé est "
                                            f"**{thr0:.2f}**. Glisse pour recalculer acc/prec/recall/F1 "
                                            f"et la liste des erreurs en direct.*")
                                        thr_sld = gr.Slider(0.0, 1.0, value=thr0, step=0.01,
                                                            label="seuil de décision")
                                        sweep_out = gr.Markdown(sweep_md(pdf, thr0))
                                        fpfn_out = gr.Dataframe(value=fp_fn_table(pdf, thr0),
                                                               interactive=False, wrap=True,
                                                               label="paires mal classées (FP / FN) à ce seuil")

                                        thr_sld.change(make_sweep_updater(pdf), thr_sld,
                                                       [sweep_out, fpfn_out])

                                key, others = loss_plots(model, ds, mode, loss)
                                if key:
                                    gr.Gallery(value=key, columns=4, height=300,
                                               allow_preview=True, label="plots clés")
                                if others:
                                    with gr.Accordion(f"➕ voir les {len(others)} autres plots", open=False):
                                        gr.Gallery(value=others, columns=4, height=300, allow_preview=True)

        # ---- Onglet 3 : Atelier seuil & FP/FN (plat, sans imbrication) ------ #
        with gr.Tab("🎚️ Atelier seuil & FP/FN"):
            gr.Markdown(
                "**Sweep de seuil interactif + explorateur FP/FN** — choisis un modèle puis une cellule "
                "*(dataset · mode · loss)*, glisse le seuil : acc/prec/recall/F1 et la liste des paires "
                "mal classées se recalculent **en direct** depuis `predictions_{loss}.csv`.")
            _m0 = models[0] if models else None
            _cells0 = atelier_list_cells(_m0)
            _cell0 = _cells0[0] if _cells0 else None
            _thr0 = atelier_default_thr(_m0, _cell0)
            with gr.Row():
                a_model = gr.Dropdown(models, label="Modèle", value=_m0)
                a_cell = gr.Dropdown(_cells0, label="Cellule (dataset · mode · loss)", value=_cell0)
            a_thr = gr.Slider(0.0, 1.0, value=_thr0, step=0.01, label="seuil de décision")
            _md0, _tbl0 = atelier_render(_m0, _cell0, _thr0)
            a_out = gr.Markdown(_md0)
            a_tbl = gr.Dataframe(value=_tbl0, interactive=False, wrap=True,
                                 label="paires mal classées (FP / FN) à ce seuil")

            def _on_model(model):
                opts = atelier_list_cells(model)
                return gr.update(choices=opts, value=(opts[0] if opts else None))

            a_model.change(_on_model, a_model, a_cell)
            a_cell.change(atelier_default_thr, [a_model, a_cell], a_thr).then(
                atelier_render, [a_model, a_cell, a_thr], [a_out, a_tbl])
            a_thr.change(atelier_render, [a_model, a_cell, a_thr], [a_out, a_tbl])

        # ---- Onglet 4 : À propos ------------------------------------------- #
        with gr.Tab("ℹ️ À propos"):
            gr.Markdown(
                "**Dashboard PFE Record Linkage.**\n\n"
                "- **Fiche `resultats/{model}.md`** = analyse (frontmatter parseable + §0-§8 : apprentissage, "
                "résultats réels, robustesse CI/K-fold, tuning, holdout, actions, décision).\n"
                "- **Dashboard** = lecture disque de TOUT : `bilan_4losses.log`, table 30 métriques, "
                "`run_{loss}.log` complet (train/val/test), sweep de seuil interactif + explorateur FP/FN "
                "(`predictions_{loss}.csv`), plots clés + voir tout, Optuna console + fANOVA, "
                "comparaison globale (`comparison_master.md`).\n"
                "- **📊 Bilan comparatif** (`BILAN.md`) · **🔬 Théorie & Implémentation** (`glossaire.json` : "
                "pipeline, tokenisation, jetons spéciaux, briques, hyperparamètres + importance, acronymes ; "
                "par modèle : YAML réel, hyperparams actifs, importance fANOVA, forward pas-à-pas depuis le §1.0 "
                "des fiches). *(La synthèse narrative `SYNTHESE.md` reste un fichier, base des slides.)*\n\n"
                "Ajouter un modèle = écrire sa fiche `resultats/{model}.md` ; les cellules détectées sur disque "
                "s'affichent automatiquement. Modèles chargés : "
                f"`{', '.join(models) if models else 'aucun'}`.")
    return app


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", server_port=7860, show_error=True,
                       theme=gr.themes.Soft())