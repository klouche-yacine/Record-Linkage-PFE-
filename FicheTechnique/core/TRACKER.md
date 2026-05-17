# Fiche Technique — tracker.py

> Chemin : `core/tracker.py` · Rôle : interface unique MLflow + logger console/fichiers + progress bars · Statut : ✅ FINAL v1.2

## 1. Rôle

`Tracker` est l'interface unique entre le projet et MLflow. Il gère les runs imbriqués (Parent Run = modèle → Child Runs = losses), logue les paramètres, métriques par epoch, métriques finales et artefacts. Il fournit aussi un logger unifié (console + fichier `run.log`), des fichiers de log dédiés par loss au double format (`run_{loss}.log` texte lisible + `run_{loss}.jsonl` JSON Lines pour `viz/plots.py`), des progress bars overwrite `\r` et l'affichage Optuna. Il ne contient aucune logique d'entraînement ni de calcul de métriques (il logue le gap, ne le calcule pas).

## 2. Place dans le pipeline

- **Dépend de / appelle :** `core/config.py` (Config), `mlflow`, `logging`, `pathlib`, `colorama` (optionnel — couleurs console).
- **Utilisé par :** `core/trainer.py` (seul appelant direct ; `tuner.py` appelle aussi `start/log_trial/end_optuna` via le callback Optuna). Zéro dépendance vers `tuner.py`, `evaluator.py`, `models/*` — couche 3 indépendante.

## 3. Déroulé — ce qui se passe

### Parent / Child runs
1. `start_parent_run()` : timer global, ferme tout run actif résiduel, ouvre le run MLflow du modèle, affiche le bloc START.
2. `start_child_run(loss_name)` : timer loss, numérotation 1-based, ouvre les logs dédiés (`_open_loss_log`), ferme un child run résiduel sans toucher au parent, ouvre le child run `nested=True`.
3. `end_child_run()` : affiche durée/composite/statut, ferme les logs dédiés, `mlflow.end_run()`.
4. `end_parent_run()` : temps total, best loss, décision (DEPLOY ≥0.85 / REVIEW ≥0.75 / REJECT), `mlflow.end_run()`.

### Logging par epoch — format dual
`log_epoch_metrics()` logue dans MLflow avec `step=epoch` (courbes : `composite_val`, `auc_val`, `f1_val`, `recall_val`, `precision_val`, `accuracy_val`, `gap`, `loss_val/train`, `lr`).
`log_epoch_detail()` écrit dans **les deux fichiers** :
- `run_{loss}.log` : ligne de tableau structuré lisible (Ep, Composite, AUC, F1, Recall, Precision, L.train, L.val, LR, Gap, Status) + marqueur ★ BEST.
- `run_{loss}.jsonl` : un objet JSON par ligne (epoch, train/val_loss, composite, auc, f1, recall, precision, gap, status, lr, is_best) — consommé par `viz/plots.py` pour G01/G02/G14/G15.

### Métriques finales / artefacts
`log_final_run_metrics()` logue le résumé test (`test_*`, confusion matrix, best_epoch, final_gap, delta_generalization). `log_artifact` / `log_figure` / `log_all_figures` poussent `model.pt`, `metrics.json`, prédictions et PNG dans MLflow.

### Rapport / progress / Optuna
`save_run_report()` → `run_report.json` (best_loss + decision + 4 losses). `print_loss_summary()` : résumé console enrichi (TP/TN/FP/FN, near-miss, explication du gap, delta). `log_epoch_progress` / `log_batch_progress` : barres overwrite `\r` + ETA (console uniquement). `start_optuna` / `log_trial_progress` / `end_optuna` : header, summary par trial, summary final + Top 5 + importance fANOVA, sauvegarde `optuna_{strategy}.json`.

## 4. Éléments clés

| Élément | Rôle |
|---------|------|
| `TrackerError` | Exception unifiée (format `═══`) |
| `start/end_parent_run` | Parent run MLflow (modèle) |
| `start/end_child_run` | Child run imbriqué (loss) |
| `log_params` | Hyperparamètres (chunked par 100) |
| `log_epoch_metrics` | Courbes MLflow par epoch |
| `log_epoch_detail` | Format dual `.log` + `.jsonl` |
| `log_final_run_metrics` | Résumé test (`test_*`) |
| `log_artifact / log_all_figures` | Artefacts + PNG |
| `_write_holdout_log` | Bloc résumé pour le holdout |
| `save_run_report` | `run_report.json` |
| `_compute_decision` | DEPLOY / REVIEW / REJECT |
| `start/log_trial/end_optuna` | Affichage Optuna |

**Constantes** : `_VALID_LOSSES`, `_BAR_WIDTH=20`, format de log. `device` non utilisé (pas de tenseurs).

## 5. Points d'attention / pièges

- **`.jsonl` ouvert en mode `'w'`** : `_open_loss_log()` ouvre `run_{loss}.jsonl` en écriture (pas append) — sinon les epochs s'accumulent entre runs successifs et superposent les courbes (le fix S7 avait corrigé le `.log` mais oublié le `.jsonl`).
- **Logs dans `logs/{model_name}/`** : sous-dossier par modèle obligatoire — `viz/plots.py` lit via `get_logs_dir(model_name=...)`, sans lui G01/G02/G14/G15 ne sont jamais générés.
- **Garde `mlflow.active_run()`** : `start_parent_run` et `start_child_run` ferment tout run actif résiduel (trial Optuna crashé, exception non rattrapée) avant `start_run` — sinon empilement ou échec du nested run.
- **`run.log` global** : écrit dans `results/{dataset}/run.log` (pas dans `normal/` ni `tuned/`) — c'est le log du dataset, pas du mode.
- **Console vs fichier** : si colorama disponible, le handler console du logger est supprimé pour éviter le triple affichage ; les progress bars `\r` n'écrivent que sur la console.
- **Guard non-numériques** : `log_summary_metrics` / `log_final_run_metrics` ignorent les valeurs non castables en float (status, loss_name) via `try/except`.
- **`end_child_run` dans `finally`** : trainer.py doit l'appeler en `finally` pour garantir la fermeture même en cas d'exception.

## 6. MIT mapping

- **L1** : Reproductibilité (run_id unique tracé, tous les hyperparamètres logués), Empirical evaluation (métriques par epoch), Early Stopping (best_epoch logué), Overfitting (gap logué — calculé par evaluator.py).
- **L2** : Généralisation cross-domain (delta logué), nested runs MLflow (Parent → Child).

## 7. Tests

**27/27 tests OK** (mentionné dans l'historique projet) : Logger, MLflow, métriques, `_format_bar`, `_format_time`, ETA, progress bars, Optuna.
