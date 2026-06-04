# Fiche Technique — trainer.py

> Chemin : `core/trainer.py` · Rôle : chef d'orchestre unique de l'entraînement (boucle epoch, 4 losses, early stopping, holdout cross-domain) · Statut : ✅ FINAL v4.0

## 1. Rôle

`Trainer` est le chef d'orchestre du pipeline d'entraînement. Pour un modèle donné, il lance séquentiellement les 4 fonctions de perte (`bce`, `focal`, `contrastive`, `triplet`), chacune avec son propre cycle complet : reset des poids, boucle epoch train/val, early stopping, test final, sauvegarde des artefacts. Il gère aussi le mode holdout (`dblp_acm`) où il n'y a pas de boucle epoch : un modèle pré-entraîné est chargé et évalué pour mesurer la généralisation cross-domain. Le Trainer ne contient aucune logique de métriques (déléguée à `Evaluator`), de logging (déléguée à `Tracker`), de données (déléguée à `DatasetLoader`) ni d'Optuna.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `core/config.py` (Config), `core/losses.py` (BCELoss, FocalLoss, ContrastiveLoss, TripletLoss), `core/evaluator.py` (Evaluator), `core/tracker.py` (Tracker), `core/dataset.py` (DatasetLoader), `core/preprocessor.py` (Preprocessor), `models/base.py` (modèle via `build_model_fn`), `viz/plots.py` (Plotter), `torch`, `mlflow`.
- **Utilisé par :** `core/tuner.py` (instancié N fois par trial Optuna), `models/*.py` (fonction `run_model`), `main.py`.

## 3. Déroulé — ce qui se passe

### `__init__()`
Lit `vocab_type`, `rdrop_alpha` (→ `use_rdrop` si > 0), `gradient_accumulation`, `warmup_epochs`, `cosine_T0/T_mult`, `gradient_clip`, `label_smoothing` depuis la config. Instancie `Preprocessor` ×2 (char + ngram) — via `from_cross_dataset()` si holdout — puis `DatasetLoader`, `Evaluator`, `Tracker`. **[S14-2]** Prend un snapshot `_base_training` (deepcopy de `models.{model}.training`) et `_base_margins` (margins contrastive/triplet) : point de restauration pour `_apply_loss_tuning()`.

### `run()` — orchestration des 4 losses
1. Ferme tout run MLflow actif résiduel ; `tracker.start_parent_run()` ; logue les stats dataset via `log_params()`.
2. Si holdout avec `losses.enabled=[]` : détecte dynamiquement les losses disponibles en cherchant les `model.pt` dans `results/amazon_google` (fallback `["bce"]`).
3. Pour chaque loss : `_run_one_loss()` ; en cas de `TrainerError`, enregistre `{"status": "ERROR", "composite": 0.0}`.
4. `tracker.save_run_report()` → `tracker.end_parent_run()`.
5. Génère les graphiques agrégés (G08, G09, G12, G13) via `Plotter`.

### `_run_one_loss(loss_name)` — boucle epoch (mode normal)
0. **[S14-2]** `_apply_loss_tuning(loss_name)` : restaure la base `training`/`margins` puis applique `models.{model}.tuning_best.{stratégie}` de la loss courante (bce/focal ↔ `bce_focal`, contrastive ↔ `contrastive`, triplet ↔ `triplet`). Valeurs `null` ignorées ; mode normal = no-op. Garantit que chaque loss part de la même base → zéro écrasement entre stratégies.
1. `build_model_fn(config)` → `reset_parameters(seed=42)` → comparaison équitable des 4 losses.
2. Si `needs_fit` (TF-IDF) : `fit()` sur le train (concat amazon+google si hétérogène) puis `save_fitted_state()`.
3. Instancie `Evaluator(config, model_name)` [v5 — threshold PER-LOSS via `get_threshold(model, loss)`] ; `loss_fn`, `optimizer` (AdamW), `scheduler` (CosineAnnealingWarmRestarts) ; `start_child_run()` ; affiche le bloc HYPERPARAMÈTRES [P16b/v1.7 — filtrés par loss×modèle] via `logger.info()` (threshold_{loss} + lr/dropout/wd/batch_size/epochs/patience/warmup) ; `_print_dataset_table()` — tableau récapitulatif des paires train/val/test avant la boucle.
4. **Si holdout → bascule vers `_run_holdout()`.**
5. Construit les loaders train/val/test.
6. **Boucle epoch** (`range(epochs_max)`) :
   - Warmup LR linéaire si `epoch < warmup_epochs`.
   - `_train_epoch()` : `model.train()`, route loss, R-Drop, grad_accum, `clip_grad_norm_`, `optimizer.step()`, `scheduler.step()` (après warmup).
   - `_val_epoch()` : `model.eval()` + `torch.no_grad()`, mêmes routes sans backward.
   - `evaluator.evaluate()` sur val ; calcul du gap en temps réel (composite train − val) ; enrichissement (`loss_val/train`, `lr_current`) ; `tracker.log_epoch_metrics()`.
   - Détection calibration metric learning : si loss ∈ {contrastive, triplet} et `f1==0` et `auc>0.90` → `val_metric = -val_loss` (au lieu du composite) pour le best/early-stop.
   - Sélection du best : amélioration de `val_metric`, ou tie-break par `val_loss` plus bas quand le composite sature. `deepcopy(state_dict)`.
   - `log_epoch_detail()` + `log_epoch_progress()` ; `_should_stop()` → early stopping.
7. Recharge `best_state` ; `_run_test()` sur le test set.
8. `evaluator.evaluate()` final (avec `composite_train` → gap, et `epoch_metrics_history` → convergence).
9. Sauvegardes : `model.pt`, `predictions_{loss}.csv`, `metrics.json`.
10. MLflow : `log_final_run_metrics()`, artefacts, `end_child_run()`, `print_loss_summary()`, graphiques per-loss, ré-ouverture du child run pour logguer les PNG.

### `_run_holdout()` — chemin holdout MULTI-SOURCE (dblp_acm)
1. Lit `cross_dataset_info` : `source_dataset` (primaire, ex. `amazon_google`) + `additional_sources` (ex. `restaurants`).
2. `_evaluate_holdout_from_source()` pour la source primaire (sauvegarde prédictions/metrics).
3. Pour chaque source supplémentaire : ré-évalue avec le vocab de cette source, et ajoute `delta_{dataset}` + `composite_{dataset}_ref` aux métriques.
4. Chaque évaluation : `_get_holdout_test_loader(source_vocab_dir)` reconstruit le test_loader avec le vocab correct de la source (mémoïsé), charge `best_model.pt` de la source (et le vectorizer pkl si TF-IDF), `load_state_dict()`, `_run_test()`, `evaluator.evaluate()`, puis `compute_delta(composite_dblp, composite_source)`.
5. `tracker._write_holdout_log()` ; `log_final_run_metrics()` ; artefacts ; `end_child_run()` ; graphiques holdout + PNG MLflow.

## 4. Éléments clés

| Élément | Rôle |
|---------|------|
| `TrainerError` | Exception unifiée (format `===`) |
| `run()` | Orchestre les 4 losses + parent run |
| `_run_one_loss()` | Cycle complet pour 1 loss |
| `_apply_loss_tuning()` | **[S14-2]** restaure la base puis applique `tuning_best.{stratégie}` de la loss (zéro écrasement entre losses) |
| `_run_holdout()` | Holdout cross-domain multi-source |
| `_evaluate_holdout_from_source()` | Charge un modèle source + delta |
| `_get_holdout_test_loader()` | Test loader par vocab source (mémoïsé) |
| `_train_epoch()` / `_val_epoch()` / `_run_test()` | Passes train / val / test |
| `_compute_bce_focal_batch` | `forward()` + label smoothing |
| `_compute_contrastive_batch` | `encode()` ×2 + `sigmoid(t·cosine)` + BCE auxiliaire |
| `_compute_triplet_batch` | anchor/pos/neg, `None` si batch invalide |
| `_apply_rdrop` / `_apply_grad_accum` | spécifiques bilstm |
| `_get_loss_fn / _get_optimizer / _get_scheduler` | AdamW + CosineAnnealingWarmRestarts |
| `_should_stop` | early stopping (patience + min_delta) |
| `_get_hyperparams_dict` | dict complet pour MLflow |

Routes loss : `bce/focal` via `forward()` ; `contrastive` via `encode()` ×2 ; `triplet` via anchor/pos/neg. `device` = `config.device_label` (cpu/mps/gpu) — chemins de sortie device-aware (§15 P15).

## 5. Points d'attention / pièges

- **`_should_stop` fallback `-inf`** : `best_before` vaut `float("-inf")` (et non `0.0`) — en mode calibration `val_metric = -val_loss` est négatif, un fallback à 0.0 stopperait prématurément dès `epoch == patience`.
- **Best-model tie-break par `val_loss`** : quand le composite sature (ex. =1.0 dès E0), le modèle au `val_loss` le plus bas est gardé (embeddings mieux séparés).
- **grad_accum + warmup** : `_apply_grad_accum(do_scheduler_step=epoch >= warmup_epochs)` — le scheduler n'avance pas pendant le warmup, sinon warmup manuel et cosine entrent en conflit.
- **Calibration metric learning** : contrastive/triplet peuvent avoir AUC≈1.0 mais F1=0 (sigmoid(t·cosine) pas encore calibré) — pas un collapse ; un BCE auxiliaire (`0.1·aux`) crée le chemin de gradient vers `temperature`.
- **`triplet` skip silencieux** : `_compute_triplet_batch` retourne `None` si le batch n'a pas assez de positifs/négatifs.
- **NaN loss** (`nan_guard`, lu du YAML) : warning + `continue` + `optimizer.zero_grad()` → le batch fautif est sauté, pas toute l'epoch (corrigé S10-4/5, idem boucle val).
- **Holdout multi-source** : impératif de reconstruire le test_loader avec le bon vocab — un `char_cnn` entraîné sur restaurants exige le vocab restaurants, sinon indices char faux.
- Corrections historiques : B4/B5 (clés YAML `gradient_accumulation`/`rdrop_alpha`), B10 (`cosine_T_mult` lu du YAML), C_temp (temperature scaling val/test cohérent), C_df_train (concat amazon+google pour TF-IDF hétérogène), M1→M10 (signatures tracker).

## 6. MIT mapping

- **L1** : Backpropagation, Mini-batch SGD, AdamW, Weight Decay L2, Dropout, Early Stopping (patience + min_delta), BCE/Focal Loss, Empirical Loss, Label Smoothing (0.005), Overfitting gap, Reproductibilité (seed=42, reset_parameters).
- **L2** : BPTT, Gradient Clipping, PAD mask, Warmup LR, CosineAnnealingWarmRestarts, Contrastive Loss, Triplet Loss, Metric Learning, Gradient Accumulation, R-Drop (KL divergence), Holdout cross-domain + delta de généralisation.

## 7. Tests

Bloc `if __name__ == "__main__"` présent (`TrainerError`, `_warmup_lr`, etc.). Validation principale via les exécutions réelles sur les 3 datasets (Phase C du cycle A→E).
