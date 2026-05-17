# Fiche Technique — evaluator.py

> Chemin : `core/evaluator.py` · Rôle : calcul de toutes les métriques d'évaluation (~30 clés) + détection du statut · Statut : ✅ FINAL v1.0

## 1. Rôle

`Evaluator` calcule toutes les métriques d'un run modèle×loss à partir des scores bruts (sigmoid [0,1]) et des labels. Il retourne un dictionnaire de ~30 clés : métriques principales (AUC, F1, Recall, Precision, Accuracy, Composite), matrice de confusion (TP/TN/FP/FN), gap d'overfitting, statut (GOOD/OVERFIT/UNDERFIT/COLLAPSE), vitesse de convergence, comptages FP/FN haute confiance et near-misses. Il calcule aussi le delta de généralisation cross-domain. Il ne fait pas l'entraînement, ne logue pas dans MLflow et n'accède pas aux YAML directement.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `core/config.py` (Config — threshold, targets, confidence, gap_max, composite_weights, collapse_detection), `sklearn.metrics` (roc_auc_score, f1_score, precision_recall_fscore_support, confusion_matrix, average_precision_score, accuracy_score), `torch`, `numpy`.
- **Utilisé par :** `core/trainer.py` (appelé après chaque epoch sur val, et en fin de run sur le test set + holdout).

## 3. Déroulé — comment `evaluate()` calcule les 30 clés

1. **Validation** : `loss_name` ∈ {bce, focal, contrastive, triplet} ; conversion Tensor→numpy float32 ; guard NaN/Inf → `EvaluatorError`.
2. **AUC** : `roc_auc_score` ; guard classe unique → AUC forcé à 0.5.
3. **Décisions binaires** : `preds = scores >= threshold` (0.8, jamais modifié).
4. **Métriques sklearn** : `precision_recall_fscore_support` (binary), `accuracy_score`, `average_precision_score`.
5. **Composite** : `compute_composite()` = 0.40×AUC + 0.40×F1 + 0.20×Recall (poids lus du YAML, arrondi 6 décimales).
6. **Matrice de confusion** : `confusion_matrix` → TP, TN, FP, FN.
7. **Gap** : `composite_train − composite_val` si `composite_train` fourni, sinon `None` (holdout).
8. **Statut** : `compute_status()` (recalculé si `best_epoch` disponible).
9. **Convergence** : `compute_convergence_speed()` sur l'historique des epochs → `best_epoch`, `convergence_speed`, `plateau_start`, `slope_early`.
10. **Confiance** : `_compute_confidence_counts()` → `n_high_confidence_fp/fn` (Active Learning Phase 3).
11. **Near-misses** : `_detect_near_misses()` → paires limites autour du seuil.
12. **Best threshold** : `_find_best_threshold()` (info seulement — threshold=0.8 jamais modifié).
13. **Méta** : `n_samples`, `n_pos`, `n_neg`, `pos_ratio`, `loss_name`, `threshold`.

Le dict final regroupe ces ~30 clés, compatible avec `tracker.end_child_run()`.

## 4. Éléments clés

| Méthode | Rôle |
|---------|------|
| `evaluate()` | Calcule le dict ~30 clés |
| `compute_composite(auc,f1,recall)` | 0.40×AUC + 0.40×F1 + 0.20×Recall (immuable) |
| `compute_status(gap,best_epoch,auc,f1,composite)` | COLLAPSE > OVERFIT > UNDERFIT > GOOD |
| `compute_convergence_speed(history)` | fast / normal / slow / no_convergence |
| `compute_delta(comp_dblp,comp_amazon)` | delta cross-domain |
| `_compute_confidence_counts` | FP/FN haute confiance |
| `_detect_near_misses` | paires zone [seuil±0.05] |
| `_find_best_threshold` | seuil F1-optimal (informatif) |

**Constantes** : `_CONV_FAST=20`, `_CONV_SLOW=50`, `_PLATEAU_WINDOW=10` ; poids composite (0.40/0.40/0.20) en fallback si YAML absent.

**Règles de statut** : COLLAPSE si `(F1<0.05 ET AUC≤0.95)` OU `AUC<0.55` OU `composite<0.30` ; OVERFIT si `gap>gap_max` ; UNDERFIT si `best_epoch<20 ET AUC<0.70 ET F1<0.60` ; sinon GOOD.

## 5. Points d'attention / pièges

- **threshold=0.8 jamais modifié** : `_find_best_threshold()` est purement informatif (calibration), il n'altère pas les décisions.
- **Guard classe unique** : si `len(unique(labels)) < 2`, AUC = 0.5 (warning) plutôt que crash.
- **Guard NaN/Inf** : `EvaluatorError` levée si les scores contiennent NaN ou Inf (signale un problème de gradient).
- **`gap = None` en holdout** : `composite_train` absent → OVERFIT non applicable, statut basé sur les autres règles.
- **Faux collapse metric learning** : AUC>0.95 avec F1=0 (contrastive/triplet) = problème de calibration de la température, PAS un collapse — d'où la condition `f1 < min ET auc ≤ 0.95`. Un vrai collapse a AUC≈0.5.
- **Poids/seuils lus du YAML** : `composite_weights` et `collapse_detection` viennent du YAML ; les constantes module-level ne servent que de fallback.

## 6. MIT mapping

- **L1** : Overfitting (gap = composite_train − composite_val → statut), Empirical Loss (métriques sur données réelles), Confidence Score (FP/FN haute confiance → Active Learning), Composite (0.40/0.40/0.20).
- **L2** : Généralisation (delta = composite_dblp − composite_amazon), Metric Learning (AUC = séparation de l'espace embedding), Convergence (best_epoch, slope, plateau → diagnostics LR).

## 7. Tests

**20/20 tests OK** (`if __name__ == "__main__"`) : instanciation, composite et pondération, statuts GOOD/OVERFIT/UNDERFIT/COLLAPSE (+ cas non-collapse calibration), dict 30 clés, guard classe unique, confidence counts, near-misses, convergence fast/normal/slow/no_convergence, delta, zéro valeur en dur, guard NaN.
