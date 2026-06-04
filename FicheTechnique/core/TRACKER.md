# Fiche Technique — tracker.py

> Chemin : `core/tracker.py` · Rôle : interface unique MLflow + logger console/fichiers + progress bars · Statut : ✅ FINAL v1.7 — hyperparams filtrés par loss×modèle + bloc `hyperparameters` JSON + QUOI AMÉLIORER + comparison_master auto

## 1. Rôle

`Tracker` est l'interface unique entre le projet et MLflow. Il gère les runs imbriqués (Parent Run = modèle → Child Runs = losses), logue les paramètres, métriques par epoch, métriques finales et artefacts. Il fournit aussi un logger unifié (console + fichier `run.log`), des fichiers de log dédiés par loss au double format (`run_{loss}.log` texte lisible + `run_{loss}.jsonl` JSON Lines pour `viz/plots.py`), des progress bars overwrite `\r` et l'affichage Optuna. Il ne contient aucune logique d'entraînement ni de calcul de métriques (il logue le gap, ne le calcule pas).

## 2. Place dans le pipeline

- **Dépend de / appelle :** `core/config.py` (Config), `mlflow`, `logging`, `pathlib`, `colorama` (optionnel — couleurs console).
- **Utilisé par :** `core/trainer.py` (seul appelant direct ; `tuner.py` appelle aussi `start/log_trial/end_optuna` via le callback Optuna). Zéro dépendance vers `tuner.py`, `evaluator.py`, `models/*` — couche 3 indépendante.

## 3. Déroulé — ce qui se passe

### Parent / Child runs
1. `start_parent_run()` : timer global, ferme tout run actif résiduel, ouvre le run MLflow du modèle, affiche le bloc START.
2. `start_child_run(loss_name)` : timer loss, numérotation 1-based, ouvre les logs dédiés (`_open_loss_log`), ferme un child run résiduel sans toucher au parent, ouvre le child run `nested=True`. **[E23]** Si `logged_model: true` et hors trial Optuna : `mlflow.initialize_logged_model(name="{model}_{loss}", source_run_id, model_type="siamese_encoder", tags={dataset, loss, mode})` → stocke `_current_model_id`.
3. `end_child_run()` : affiche durée/composite/statut, ferme les logs dédiés, **[E23]** reset `_current_model_id = None`, `mlflow.end_run()`.
4. `end_parent_run()` : temps total, best loss, décision (DEPLOY ≥0.85 / REVIEW ≥0.75 / REJECT), `mlflow.end_run()`.

### Logging par epoch — format dual
`log_epoch_metrics()` logue dans MLflow avec `step=epoch` (courbes : `composite_val`, `auc_val`, `f1_val`, `recall_val`, `precision_val`, `accuracy_val`, `gap`, `loss_val/train`, `lr`). **[E23]** Si `_logged_model_enabled` : `mlflow.log_metrics(..., model_id=_current_model_id)` — chaque point de courbe est lié à l'entité LoggedModel.
`log_epoch_detail()` écrit dans **les deux fichiers** :
- `run_{loss}.log` : ligne de tableau structuré lisible (Ep, Composite, AUC, F1, Recall, Precision, L.train, L.val, LR, Gap, Status) + marqueur ★ BEST.
- `run_{loss}.jsonl` : un objet JSON par ligne (epoch, train/val_loss, composite, auc, f1, recall, precision, gap, status, lr, is_best) — consommé par `viz/plots.py` pour G01/G02/G14/G15.

### Métriques finales / artefacts
`log_final_run_metrics()` logue le résumé test (`test_*`, confusion matrix, best_epoch, final_gap, delta_generalization). **[E23]** Si `_logged_model_enabled` : `mlflow.log_metrics(summary, model_id=_current_model_id)`. `log_artifact` / `log_figure` / `log_all_figures` poussent `model.pt`, `metrics.json`, prédictions et PNG dans MLflow.

### [E23] MLflow 3 LoggedModel — dataset linkage
`log_mlflow_evaluation()` : après `mlflow.evaluate()`, si `_logged_model_enabled` :
1. `mlflow.data.from_pandas(eval_df, name="test_{dataset}", targets="label")` → `test_dataset`
2. `mlflow.log_metrics({"eval_roc_auc": ..., "eval_composite": ...}, model_id=_current_model_id, dataset=test_dataset)` — lie les métriques d'évaluation à l'entité ET au dataset.
3. `mlflow.log_input(test_dataset, context="test")` — enregistre le dataset dans l'onglet "Datasets" de l'UI MLflow 3.
Résultat UI : onglet **"Models"** → liste des LoggedModels (`tfidf_bce`, `tfidf_focal`, ...) comparables ; onglet **"Datasets"** → lien direct modèle ↔ jeu de test.

### [v1.7] Hyperparamètres filtrés + run_report enrichi + QUOI AMÉLIORER + master log
- `_write_hyperparams_header(loss)` : n'affiche QUE les hyperparamètres applicables à `loss × modèle`
  (focal α/γ→focal · pos_weight→bce · margin→contrastive/triplet · lr_contrastive→contrastive ·
  temperature_init→tfidf/char_cnn · phonetic_ratio→char_phonetic · num_layers/heads→attention/transformer ·
  rdrop/grad_accum→char_bilstm · HNM mining_start_epoch si activé) + `threshold_{loss}` toujours.
- `_build_hyperparams_block(results)` : construit le bloc **`hyperparameters`** par loss dans `run_report.json`
  (threshold per-loss + lr/dropout/wd/cosine_T0/... filtrés) → reproductibilité sans relire le YAML.
- `_build_improvement_hint(metrics, loss)` : section **QUOI AMÉLIORER** dans `run_{loss}.log` (action + MIT,
  dérivée de status/score_gap/gap/drift C8/ci_status). `_write_test_block` logue aussi la solidité CI.
- **comparison_master.md auto** : `save_run_report()` appelle `core.build_comparison.build_comparison(device)`
  en fin de run (hors trial Optuna) → vue d'ensemble régénérée à chaque run.

### Rapport / progress / Optuna
`save_run_report()` → `run_report.json` (best_loss + decision + bloc `hyperparameters` + 4 losses avec `ci_status`/`threshold_drift`). `print_loss_summary()` : résumé console enrichi (TP/TN/FP/FN, near-miss, explication du gap, delta). `log_epoch_progress` / `log_batch_progress` : barres overwrite `\r` + ETA (console uniquement). `start_optuna` / `log_trial_progress` / `end_optuna` : header, summary par trial, summary final + Top 5 + importance fANOVA, sauvegarde `optuna_{strategy}.json`.

## 4. Éléments clés

| Élément | Rôle |
|---------|------|
| `TrackerError` | Exception unifiée (format `═══`) |
| `start/end_parent_run` | Parent run MLflow (modèle) |
| `start/end_child_run` | Child run imbriqué (loss) — E23 : crée/reset LoggedModel entity |
| `log_params` | Hyperparamètres (chunked par 100) |
| `log_epoch_metrics` | Courbes MLflow par epoch — E23 : `model_id` lié |
| `log_epoch_detail` | Format dual `.log` + `.jsonl` |
| `log_final_run_metrics` | Résumé test (`test_*`) — E23 : `model_id` lié |
| `_current_model_id` | ID entité LoggedModel (None si disabled/trial) |
| `log_artifact / log_all_figures` | Artefacts + PNG |
| `_write_holdout_log` | Bloc résumé pour le holdout |
| `save_run_report` | `run_report.json` + bloc `hyperparameters` + appel auto `build_comparison` |
| `_build_hyperparams_block` | **[v1.7]** hyperparams par loss filtrés → JSON |
| `_write_hyperparams_header` | **[v1.7]** en-tête log filtré par loss×modèle + threshold per-loss |
| `_build_improvement_hint` | **[v1.7]** section QUOI AMÉLIORER (action + MIT) |
| `_compute_decision` | DEPLOY / REVIEW / REJECT |
| `start/log_trial/end_optuna` | Affichage Optuna |

**Constantes** : `_VALID_LOSSES`, `_BAR_WIDTH=20`, format de log. `device` non utilisé (pas de tenseurs).

## 5. Points d'attention / pièges

- **`.jsonl` ouvert en mode `'w'`** : `_open_loss_log()` ouvre `run_{loss}.jsonl` en écriture (pas append) — sinon les epochs s'accumulent entre runs successifs et superposent les courbes (le fix S7 avait corrigé le `.log` mais oublié le `.jsonl`).
- **Logs dans `{results_dir}/logs/`** : `run_{loss}.log`/`.jsonl` directement sous `results/{device}/{ds}/{model}/{mode}/logs/` (S13 — plus de sous-dossier model_name, déjà dans le chemin). `viz/plots.py` y lit G01/G02/G14/G15.
- **[v1.7] comparison_master jamais bloquant** : `build_comparison()` est enveloppé dans `try/except` et sauté pendant les trials Optuna (`trial_number is None`) — il ne peut jamais casser un run.
- **[v1.7] threshold per-loss** : `_write_hyperparams_header` et `_build_hyperparams_block` appellent `cfg.get_threshold(model, loss)` — fallback per-modèle si `threshold_{loss}` absent.
- **Garde `mlflow.active_run()`** : `start_parent_run` et `start_child_run` ferment tout run actif résiduel (trial Optuna crashé, exception non rattrapée) avant `start_run` — sinon empilement ou échec du nested run.
- **`run.log` global** : écrit dans `results/{dataset}/run.log` (pas dans `normal/` ni `tuned/`) — c'est le log du dataset, pas du mode.
- **Console vs fichier** : si colorama disponible, le handler console du logger est supprimé pour éviter le triple affichage ; les progress bars `\r` n'écrivent que sur la console.
- **Guard non-numériques** : `log_summary_metrics` / `log_final_run_metrics` ignorent les valeurs non castables en float (status, loss_name) via `try/except`.
- **`end_child_run` dans `finally`** : trainer.py doit l'appeler en `finally` pour garantir la fermeture même en cas d'exception.
- **[E23] `initialize_logged_model` silencieux sur trial Optuna** : `loss_name.startswith("trial_")` → pas de LoggedModel créé (ne pollue pas l'onglet Models avec 50+ entités trial). Activé uniquement pour les 4 losses normales/tunées.
- **[E23] Fallback si `initialize_logged_model` échoue** : `try/except` dans `start_child_run` — `_current_model_id = None`, `log_epoch_metrics`/`log_final_run_metrics` tombent dans le chemin classique sans `model_id`.
- **[E23] `eval_df` dataset** : contient `score`, `label`, `prediction` — 3 colonnes seulement. Le `mlflow.data.from_pandas` crée un dataset reproductible (hash SHA256) → même dataset reconnu entre re-runs.

## 6. MIT mapping

- **L1** : Reproductibilité (run_id unique tracé, tous les hyperparamètres logués), Empirical evaluation (métriques par epoch), Early Stopping (best_epoch logué), Overfitting (gap logué — calculé par evaluator.py).
- **L2** : Généralisation cross-domain (delta logué), nested runs MLflow (Parent → Child), LoggedModel entities (E23) — traçabilité complète modèle ↔ métriques ↔ dataset.

## 7. Tests

**27/27 tests OK** (mentionné dans l'historique projet) : Logger, MLflow, métriques, `_format_bar`, `_format_time`, ETA, progress bars, Optuna.
