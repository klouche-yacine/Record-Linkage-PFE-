# Fiche Technique — evaluator.py

> Chemin : `core/evaluator.py` · Rôle : calcul de toutes les métriques d'évaluation (~34 clés) + détection du statut · Statut : ✅ FINAL v5.0 — threshold PER-LOSS [0.70-0.95] + ci_status + drift C8 auto + Bootstrap CI (ROBUST-A)

## 1. Rôle

`Evaluator` calcule toutes les métriques d'un run modèle×loss à partir des scores bruts (sigmoid [0,1]) et des labels. Il retourne un dictionnaire de ~30 clés : métriques principales (AUC, F1, Recall, Precision, Accuracy, Composite), matrice de confusion (TP/TN/FP/FN), gap d'overfitting, statut (GOOD/OVERFIT/UNDERFIT/COLLAPSE), vitesse de convergence, comptages FP/FN haute confiance, near-misses, et Bootstrap CI (ROBUST-A). Il calcule aussi le delta de généralisation cross-domain. Il ne fait pas l'entraînement, ne logue pas dans MLflow et n'accède pas aux YAML directement.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `core/config.py` (Config — threshold per-modèle, targets, confidence, gap_max, composite_weights, collapse_detection), `sklearn.metrics` (roc_auc_score, f1_score, precision_recall_fscore_support, confusion_matrix, average_precision_score, accuracy_score), `torch`, `numpy`.
- **Utilisé par :** `core/trainer.py` (appelé après chaque epoch sur val, et en fin de run sur le test set + holdout). Instancié avec `Evaluator(config, model_name)` depuis `trainer.py` L236.

## 3. Déroulé — comment `evaluate()` calcule les 30 clés

1. **Validation** : `loss_name` ∈ {bce, focal, contrastive, triplet} ; conversion Tensor→numpy float32 ; guard NaN/Inf → `EvaluatorError`.
2. **AUC** : `roc_auc_score` ; guard classe unique → AUC forcé à 0.5.
3. **Threshold PER-LOSS [v5]** : `preds = scores >= threshold` où `threshold = cfg.get_threshold(model_name, loss_name)` → `threshold_{loss}` → per-modèle → global → défaut per-loss, clampé **[0.70, 0.95]**. En holdout : `threshold_override` (seuil de la source). Si `model_name=None` (tests) : fallback `self._threshold`.
4. **Métriques sklearn** : `precision_recall_fscore_support` (binary), `accuracy_score`, `average_precision_score`.
5. **Composite** : `compute_composite()` = 0.40×AUC + 0.40×F1 + 0.20×Recall (poids lus du YAML, arrondi 6 décimales).
6. **Matrice de confusion** : `confusion_matrix` → TP, TN, FP, FN.
7. **Gap** : `composite_train − composite_val` si `composite_train` fourni, sinon `None` (holdout).
8. **Statut** : `compute_status()` (recalculé si `best_epoch` disponible).
9. **Convergence** : `compute_convergence_speed()` sur l'historique des epochs → `best_epoch`, `convergence_speed`, `plateau_start`, `slope_early`.
10. **Confiance** : `_compute_confidence_counts()` → `n_high_confidence_fp/fn` (Active Learning Phase 3).
11. **Near-misses** : `_detect_near_misses()` → paires limites autour du seuil.
12. **Best threshold (info)** : `_find_best_threshold()` — seuil F1-optimal calculé post-hoc sur le test set pour calibrer les YAML ; ne modifie PAS le threshold de décision.
13. **Bootstrap CI [ROBUST-A]** : `compute_bootstrap_ci()` — 1000 tirages stratifiés, IC 95 % percentile → `ci_composite`, `ci_lower`, `ci_upper`, `ci_level=0.95`, `n_bootstrap=1000`.
14. **Solidité CI [v5]** : `_classify_ci()` → `ci_width` (= hi−lo) + `ci_status` ∈ {TRÈS SOLIDE <0.05, SOLIDE <0.10, FRAGILE <0.15, SUSPECT ≥0.15}.
15. **Drift seuil C8 [v5]** : `threshold_drift` = |best_threshold_info − threshold| ; `c8_needed = drift > 0.05` → réalignement `threshold_{loss}` recommandé.
16. **Méta** : `n_samples`, `n_pos`, `n_neg`, `pos_ratio`, `loss_name`, `threshold`.

Le dict final regroupe ces ~30 clés, compatible avec `tracker.end_child_run()`.

## 4. Éléments clés

| Méthode | Rôle |
|---------|------|
| `__init__(cfg, model_name=None)` | Stocke `model_name` ; `self._threshold` = fallback per-modèle. Threshold per-loss résolu dans `evaluate()` |
| `_classify_ci(ci_composite)` | **[v5]** → (ci_width, ci_status) SOLIDE/FRAGILE/SUSPECT |
| `evaluate()` | Calcule le dict ~30 clés |
| `compute_composite(auc,f1,recall)` | 0.40×AUC + 0.40×F1 + 0.20×Recall (immuable) |
| `compute_status(gap,best_epoch,auc,f1,composite)` | COLLAPSE > OVERFIT > UNDERFIT > GOOD |
| `compute_convergence_speed(history)` | fast / normal / slow / no_convergence |
| `compute_bootstrap_ci(scores,labels,n=1000)` | **[ROBUST-A]** IC 95 % stratifié sur composite |
| `compute_delta(comp_dblp,comp_amazon)` | delta cross-domain |
| `_compute_confidence_counts` | FP/FN haute confiance |
| `_detect_near_misses` | paires zone [seuil±0.05] |
| `_find_best_threshold` | seuil F1-optimal (informatif — calibre les YAML) |

**Constantes** : `_CONV_FAST=20`, `_CONV_SLOW=50`, `_PLATEAU_WINDOW=10` ; poids composite (0.40/0.40/0.20) en fallback si YAML absent.

**Règles de statut** : COLLAPSE si `(F1<0.05 ET AUC≤0.95)` OU `AUC<0.55` OU `composite<0.30` ; OVERFIT si `gap>gap_max` ; UNDERFIT si `best_epoch<20 ET AUC<0.70 ET F1<0.60` ; sinon GOOD.

## 5. Points d'attention / pièges

- **Threshold PER-LOSS [v5 — 2026-06-04]** : `evaluate()` appelle `cfg.get_threshold(model_name, loss_name)` → seuil propre à chaque loss (BCE/focal hauts, contrastive/triplet bas), clampé [0.70, 0.95]. Rétro-compatible : sans `threshold_{loss}` au YAML → fallback per-modèle. `c8_needed`/`threshold_drift` signalent automatiquement le réalignement.
- **`_find_best_threshold()` est informatif uniquement** : il calcule le seuil optimal post-hoc pour calibrer les YAML, mais ne modifie pas le threshold de décision du run courant.
- **Guard classe unique** : si `len(unique(labels)) < 2`, AUC = 0.5 (warning) plutôt que crash.
- **Guard NaN/Inf** : `EvaluatorError` levée si les scores contiennent NaN ou Inf.
- **`gap = None` en holdout** : `composite_train` absent → OVERFIT non applicable.
- **Faux collapse metric learning** : AUC>0.95 avec F1=0 = problème de calibration temperature, PAS un collapse — d'où la condition `f1 < min ET auc ≤ 0.95`.
- **Bootstrap CI [ROBUST-A]** : activé par défaut. Restaurants 38 paires → IC large (souvent FRAGILE/SUSPECT) ; amazon **588 paires** → IC étroit (SOLIDE). `ci_status` rend la solidité lisible et alimente `comparison_master.md` §4.

## 6. MIT mapping

- **L1** : Overfitting (gap = composite_train − composite_val → statut), Empirical Loss (métriques sur données réelles), Confidence Score (FP/FN haute confiance → Active Learning), Composite (0.40/0.40/0.20), AUC/ROC, Confusion Matrix.
- **L2** : Généralisation (delta = composite_dblp − composite_amazon), Metric Learning (AUC = séparation de l'espace embedding), Convergence (best_epoch, slope, plateau → diagnostics LR), Bootstrap CI stratifié [ROBUST-A] (fiabilisation sur petits jeux de test).

## 7. Tests

**22/22 tests OK** (`if __name__ == "__main__"`) : instanciation, composite et pondération, statuts GOOD/OVERFIT/UNDERFIT/COLLAPSE (+ cas non-collapse calibration + collapse via score_gap), dict de clés complet, guard classe unique, confidence counts, near-misses, convergence fast/normal/slow/no_convergence, delta, zéro valeur en dur, guard NaN, Bootstrap CI déterministe (ci_composite ∈ [0,1], ci_lower ≤ ci_upper, stratification). Validé après ajout threshold per-loss + ci_status (non-régression).
