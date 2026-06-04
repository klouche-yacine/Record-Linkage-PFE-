# Fiche Technique — plots.py

> Chemin : `viz/plots.py` · Rôle : génère 15 graphiques diagnostic (G01-G15) + 5 graphs holdout (G18-G22) en lisant `results/` · Statut : ✅ FINAL v1.1 (12/12 tests)

## 1. Rôle

`viz/plots.py` définit `Plotter`, qui produit 15 graphiques diagnostic du comportement d'un modèle (Overfit / Underfit / Collapse / Good visibles immédiatement). Le module ne contient AUCUNE logique d'entraînement : il lit uniquement les artefacts de `results/` (logs JSON Lines, `predictions_*.csv`, `metrics.json`) et `DatasetLoader.get_stats()`. Backend matplotlib `Agg` (sauvegarde fichier sans affichage).

## 2. Place dans le pipeline

- **Dépend de / appelle :** `core/config.py` (`Config` — chemins, seuils), `core/dataset.py` (`DatasetLoader.get_stats()` pour G12), `matplotlib`, `seaborn`, `sklearn.metrics` (`roc_curve`, `precision_recall_curve`, `average_precision_score`), `pandas`, `numpy`.
- **Utilisé par :** `core/trainer.py` (appelle `plot_per_loss()` après chaque loss), `main.py` (appelle `plot_all()` après tous les runs).

## 3. Déroulé — ce qui se passe

**`plot_per_loss(loss_name)`** — appelé par le trainer après chaque `_run_one_loss()` :
1. Itère sur 11 graphiques par loss : `loss_curves`, `composite_curve`, `roc_curve`, `pr_curve`, `confusion_matrix`, `score_distribution`, `threshold_analysis`, `near_misses`, `confidence_analysis`, `lr_curve`, `gap_evolution`.
2. Pour chaque clé : `_skip_if_disabled(key)` consulte `plots.{key}` du YAML ; si activé, appelle la méthode dans un `try/except` (échec → warning + skip propre).

**`plot_all()`** — appelé par `main.py` après tous les runs :
1. `plot_per_loss()` pour chaque loss de `config.get_enabled_losses()`.
2. Puis les graphiques agrégés : `4losses_comparison`, `convergence_speed`, `dataset_stats`, `delta_generalization`, **+ 5 graphs HOLDOUT G18-G22** (`metric_degradation`, `score_shift`, `threshold_transfer`, `delta_by_source_loss`, `delta_normal_vs_tuned`), sous même contrôle `_skip_if_disabled()`. Les G18-G22 s'auto-skippent si `not is_holdout()` ou données source/dblp absentes.

Chaque méthode `plot_*` : charge sa source (`_load_log` / `_load_predictions` / `_load_metrics`), guard fichier absent → return, construit `fig, ax = plt.subplots()`, trace, puis `_save_fig()` (DPI 150, `bbox_inches=tight`, `plt.close()`).

## 4. Éléments clés

**Les 15 graphiques :**

| ID | Fichier | Source | Contenu |
|----|---------|--------|---------|
| G01 | `loss_curves.png` | log | train/val loss + gap + status annoté |
| G02 | `composite_curve.png` | log | composite + best_epoch + plateau |
| G03 | `roc_curve.png` | predictions | ROC + AUC |
| G04 | `pr_curve.png` | predictions | Precision-Recall + AP |
| G05 | `confusion_matrix.png` | metrics | heatmap TP/TN/FP/FN |
| G06 | `score_distribution.png` | predictions | histogrammes pos/neg + zone overlap |
| G07 | `threshold_analysis.png` | predictions | F1/P/R vs threshold + ligne 0.8 |
| G08 | `4losses_comparison.png` | metrics | bar chart composite + seuil cible (agrégé) |
| G09 | `convergence_speed.png` | metrics | best_epoch coloré fast/normal/slow (agrégé) |
| G10 | `near_misses.png` | predictions | table paires limites [0.75,0.85] |
| G11 | `confidence_analysis.png` | metrics | count + ratio FP/FN haute confiance |
| G12 | `dataset_stats.png` | `get_stats()` | pos/neg par split (agrégé) |
| G13 | `delta_generalization.png` | metrics | amazon vs dblp (agrégé, dblp_acm uniquement) |
| G14 | `lr_curve.png` | log + config | warmup linéaire + cosine reconstruit |
| G15 | `gap_evolution.png` | log | gap composite par epoch |

**Les 5 graphs HOLDOUT (G18-G22) — dblp_acm uniquement (`is_holdout()`), MIT L2 généralisation :**

| ID | Fichier | Source | Contenu |
|----|---------|--------|---------|
| G18 | `G18_metric_degradation.png` | metrics source + dblp | barres composite/AUC/F1/R/P : source vs dblp (où ça chute) |
| G19 | `G19_score_shift.png` | predictions source + dblp | distribution scores match/non-match : source vs dblp (collapse cross-domain) |
| G20 | `G20_threshold_transfer.png` | predictions + metrics dblp | F1 vs threshold sur dblp + seuil source vs seuil optimal dblp (drift C8 cross-domain) |
| G21 | `G21_delta_by_source_loss.png` | metrics dblp | delta par source (amazon/restaurants) × loss (quelle source/loss généralise) |
| G22 | `G22_delta_normal_vs_tuned.png` | metrics dblp normal + tuned | delta_normal vs delta_tuned (le tuning AIDE/NUIT la généralisation) |

**Autres éléments :** `PlotterError`, constantes globales `LOSS_COLORS`, `CONVERGENCE_COLORS`, `STATUS_COLORS`, `FIGSIZE` ; helpers `_load_log` (JSON Lines `.jsonl` prioritaire sur `.log`), `_load_predictions`, `_load_metrics`, `_get_plot_path`, `_save_fig`, `_style_setup`, `_skip_if_disabled`, `_get_target_composite`.

## 5. Points d'attention / pièges

- **[R01]** : `plt.close(fig)` systématique après `savefig` (dans `_save_fig`) — zéro fuite mémoire matplotlib.
- **[R02]** : tout fichier source absent → `logger.warning` + skip propre, jamais de crash.
- **[R03]** : `_skip_if_disabled()` consulte `plots.{key}` du YAML avant chaque graphique — gère les cas spéciaux dataset (dblp_acm : G01/G02/G07/G09/G11/G14/G15 désactivés, G13 activé).
- **[R05]** : ligne de référence dans G06/G07 tracée à `metric.threshold` (fallback global 0.8) — seuil visuel uniquement. Le threshold de DÉCISION effectif par modèle est dans `models.{model}.training.threshold` [v4], lu par `Evaluator`, pas par Plotter. `best_threshold_info` (seuil F1-optimal, informatif) est seulement annoté en G07 — accepte un float OU un dict.
- **[R07]** : aucun import `torch` direct.
- **[R10]** : `_style_setup()` appelé une seule fois dans `__init__`.
- **`_load_log`** : lit `.jsonl` (format propre) en priorité, fallback `.log` ; ne garde que les enregistrements `epoch` (filtre les JSON holdout).
- **G14** : courbe LR entièrement reconstruite depuis la config (warmup linéaire + `CosineAnnealingWarmRestarts`) — pas de dépendance à un fichier LR loggé.
- **G13** : si aucun `delta_generalization` dans les metrics → `plt.close(fig)` + skip (évite figure vide).

## 6. MIT mapping

- **MIT L1** : Overfitting gap (G01, G15), Empirical Loss (G01), convergence composite (G02), AUC/ROC (G03), courbe PR (G04), Confusion Matrix (G05), Score Distribution (G06), calibration threshold 0.8 (G07), comparaison expérimentale des losses (G08), confidence FP/FN (G11), distribution des données (G12).
- **MIT L2** : convergence speed fast/normal/slow (G09), Active Learning — near misses [0.75,0.85] (G10), généralisation cross-domain delta (G13), LR Warmup + CosineAnnealingWarmRestarts (G14), évolution du gap d'overfit (G15), **généralisation holdout (G18 dégradation par métrique · G19 distribution shift · G20 transfert de seuil · G21 delta source×loss · G22 tuning normal vs tuned)**.

## 7. Tests

12 tests (T1→T12) dans le bloc `if __name__ == "__main__"`. Couverture : format `PlotterError` (T1), constantes `LOSS_COLORS` / `CONVERGENCE_COLORS` / `STATUS_COLORS` / `FIGSIZE` (T2-T5), calcul F1 threshold ∈ [0,1] (T6), reconstruction LR warmup (T7) et cosine ∈ [0, base_lr] (T8), calcul gap croissant → overfit (T9), delta généralisation négatif → dégradation (T10), seuils cibles par dataset (T11), plage near misses [0.75,0.85] (T12).
