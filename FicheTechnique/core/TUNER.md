# Fiche Technique — tuner.py

> Chemin : `core/tuner.py` · Rôle : wrapper Optuna pur — optimise les hyperparamètres via TPE en déléguant tout à Trainer · Statut : ⏳ EN COURS

## 1. Rôle

`Tuner` est un wrapper Optuna pur : il explore l'espace des hyperparamètres (lr, dropout, batch_size, hidden_dim, margin) avec l'échantillonneur TPE et le pruner MedianPruner. Il ne contient aucune logique d'entraînement — chaque trial instancie un `Trainer` qu'il lance. Il fonctionne par stratégie (`bce_focal`, `contrastive`, `triplet`), avec un `deepcopy(config)` obligatoire par trial pour isoler les configurations. Le tuning est désactivé sur le holdout `dblp_acm` (jamais d'optimisation cross-domain).

## 2. Place dans le pipeline

- **Dépend de / appelle :** `core/config.py` (Config), `core/trainer.py` (Trainer — lancé N fois), `core/tracker.py` (Tracker — `start/log_trial/end_optuna`), `optuna` (TPESampler, MedianPruner, SQLite storage).
- **Utilisé par :** `models/*.py`, `main.py`.

## 3. Déroulé — la boucle Optuna

### `__init__()`
Vérifie `tuning.enabled` (log info si False, pas d'erreur) ; lève `TunerError` si `is_holdout()` (dblp_acm). Lit `n_trials`, `n_startup_trials`, `direction` ; configure le storage SQLite (`optuna.db`) persistant entre sessions.

### `run(build_model_fn, model_name)`
`_get_strategies()` (réduit à 1 stratégie si `force_loss` défini) → pour chaque stratégie : `_run_strategy()`. Retourne `{strategy: best_params}`.

### `_run_strategy(strategy, build_fn, model_name)`
1. `study_name = {dataset}_{model_name}_{strategy}`.
2. `create_study` : `TPESampler(seed=42)` + `MedianPruner` + storage SQLite + `load_if_exists=True` (reprend si interrompu).
3. `tracker.start_optuna()` avec l'espace de recherche (`_build_search_space`).
4. `study.optimize(objective, n_trials, timeout, callbacks=[_tracker_callback], gc_after_trial=True)`.
5. Guard study vide → `TunerError`.
6. Extrait `best_trial` + `n_pruned` + importance fANOVA → `tracker.end_optuna()`.
7. `_save_best_params()` → `best_params_{strategy}.json`.

### `_objective(trial, strategy, build_fn, model_name)`
1. **`deepcopy(config)` OBLIGATOIRE** — zéro pollution entre trials.
2. Restreint `losses.enabled` aux losses de la stratégie (BUG-FIX #1 — sinon 4 losses/trial → timeout).
3. Réduit les epochs (`epoch_factor=0.25`, min 8) pour permettre plus de trials.
4. `_suggest_hyperparams()` injecte dans `trial_config._cfg`.
5. Instancie `Trainer(trial_config, ...)` → `run()`.
6. Extrait le meilleur composite parmi les losses valides ; stocke les métriques dans `trial.user_attrs` ; `gc.collect()` ; retourne `best_composite`.

### `_suggest_hyperparams()`
`lr` log-uniforme [1e-4, 1e-2] (tous) ; `dropout` [0.1, 0.5] et `hidden_dim` [64,128,256] (sauf `vocab_type="text"`) ; `batch_size` [16,32,64] ([16,32] pour bilstm) ; `margin` (contrastive [0.5,2.0] / triplet [0.1,1.0]). `char_transformer` : `hidden_dim` divisible par `num_heads`.

## 4. Éléments clés

| Élément | Rôle |
|---------|------|
| `TunerError` | Exception unifiée (format `===`) |
| `STRATEGIES` | `["bce_focal", "contrastive", "triplet"]` |
| `STRATEGY_LOSSES` | losses par stratégie |
| `LOSS_TO_STRATEGY` | mapping `force_loss` → stratégie |
| `run()` | lance les stratégies |
| `_run_strategy()` | crée le study + optimise |
| `_objective()` | fonction objectif (deepcopy + Trainer) |
| `_suggest_hyperparams()` | espace de recherche TPE |
| `_get_timeout()` | timeout YAML (bce_focal 300 / contrastive 240 / triplet 150) |
| `_save_best_params / get_best_params` | persistance JSON |
| `_apply_best_params()` | injecte best_params pour le run final |
| `_tracker_callback()` | transmet la progression au tracker |

**Jamais modifiés par Optuna** : threshold, seed, device, num_workers, focal_alpha, focal_gamma.

## 5. Points d'attention / pièges

- **`deepcopy(config)` obligatoire [R01]** : sans isolation, les hyperparamètres d'un trial polluent les suivants.
- **Injection dans `_cfg`** : correction C1 — `_suggest_hyperparams` et `_apply_best_params` écrivent dans `trial_config._cfg` (et non `._data`, inexistant).
- **BUG-FIX #1** : sans restriction de `losses.enabled` à la stratégie + réduction des epochs (×0.25), un trial entraînerait les 4 losses → timeout après 1 trial.
- **Objectif = val_composite uniquement [R02]** — jamais le composite train.
- **`load_if_exists=True` [R07]** : reprend un study interrompu (storage SQLite persistant).
- **Holdout** : `TunerError` levée dès `__init__` si `is_holdout()` — le tuning se fait sur `amazon_google`, jamais sur `dblp_acm`.
- **`force_loss`** lu dans la section `tuning` du YAML → réduit à une seule stratégie.
- **Importance fANOVA** dans un `try/except` : peut échouer si trop peu de trials complétés.
- **Trial échoué** : toute exception du `Trainer` → `TrialPruned()` (le trial est pruné, pas un crash global).

## 6. MIT mapping

- **L1** : Hyperparameter Tuning (TPE explore lr/hidden/dropout/batch), Reproductibilité (TPESampler seed=42), Overfitting (objectif = val_composite), Early Stopping (MedianPruner coupe les mauvais trials).
- **L2** : Généralisation (val_composite comme objectif), Metric Learning (margin pour contrastive/triplet), Convergence (timeout par stratégie depuis YAML), Cross-domain (holdout dblp_acm → jamais de tuning).

## 7. Tests

**12/12 tests OK** (`if __name__ == "__main__"`) : format `TunerError`, `STRATEGIES`, `LOSS_TO_STRATEGY`, détection bilstm, `hidden_dim % num_heads`, `vocab_type="text"`, timeouts, isolation `deepcopy`, extraction best_composite, skip clés internes, `STRATEGY_LOSSES`, `TunerError` holdout.
