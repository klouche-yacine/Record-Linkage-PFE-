# Fiche Technique — config.py

> Chemin : `core/config.py` · Rôle : seul lecteur des fichiers YAML, expose les valeurs via une API typée · Statut : ✅ FINAL

## 1. Rôle
`config.py` est le **point d'entrée unique** vers les fichiers `config/*.yaml`. Aucun autre fichier du projet ne lit un YAML directement : tous passent par la classe `Config`. Elle charge le YAML d'un dataset, le valide (sections, modèles, valeurs immuables) et expose chaque valeur via des méthodes typées qui gèrent les défauts et la hiérarchie de fallback.

## 2. Place dans le pipeline
- **Dépend de / appelle :** `config/{dataset}.yaml`, librairie `yaml`, `pathlib`.
- **Utilisé par :** `core/preprocessor.py`, `core/dataset.py`, `core/losses.py`, `core/trainer.py`, `core/evaluator.py`, `core/tracker.py`, `core/tuner.py`, `models/*.py`, `viz/plots.py`.

## 3. Déroulé — ce qui se passe
1. `__init__(dataset_name, strict=True)` — vérifie que `dataset_name ∈ VALID_DATASETS` (`restaurants`, `amazon_google`, `dblp_acm`).
2. `_load_yaml()` — charge `config/{dataset}.yaml`. Lève `ConfigError` si le fichier est absent ou vide.
3. `_validate()` (si `strict=True`) — vérifie les `required_sections` et `required_models`, impose `global.seed == 42`, exige `metric.threshold` numérique, et **valide que tout `threshold`/`threshold_{loss}` per-modèle est dans [0.70, 0.95]** (P6).
4. Lecture à la demande : chaque appelant interroge `Config` via `get()`, `get_training()`, `get_loss_params()`, etc. `_resolve_dot()` permet la notation pointée (`"char.max_len"` → `data["char"]["max_len"]`).

## 4. Éléments clés

| Élément | Rôle |
|---|---|
| `ConfigError` | Exception avec message formaté (`═══`), fichier YAML et conseil |
| `VALID_DATASETS` / `VALID_LOSSES` | Listes de validation |
| `LOSS_TO_TUNING_KEY` | Mappe `bce`/`focal` → `bce_focal`, `contrastive`, `triplet` |
| `get(section, key, default)` | Lecture générique avec notation pointée |
| `get_training(model, key, loss, default)` | Hiérarchie 3 niveaux : `tuning_best` → `models.<m>.training` → `training_defaults` → `default` |
| `get_tuned(model, key, loss, default)` | Priorité `tuning_best`, fallback `get_training()` sans boucle infinie |
| `get_threshold(model, loss)` | **PER-LOSS [0.70-0.95]** : `threshold_{loss}` → `threshold` per-modèle → `metric.threshold` → `THRESHOLD_DEFAULTS_BY_LOSS[loss]` → 0.80. Clampé. |
| `THRESHOLD_MIN/MAX` · `THRESHOLD_DEFAULTS_BY_LOSS` | Bornes [0.70, 0.95] + défauts per-loss (bce 0.80 · focal 0.78 · contrastive/triplet 0.72) |
| `get_output_dir / get_model_path / get_metrics_path / get_graphs_dir / get_logs_dir` | Construction des chemins `results/{dataset}/{mode}/{model}/{loss}/...` |
| `get_enabled_losses() / get_loss_params(name)` | Losses actives et leurs paramètres |
| `is_holdout() / is_cross_dataset()` | Flags : `train_split == 0.0` / présence section `cross_dataset` |
| `get_confidence(model)` | Seuils confidence ; override modèle symétrique autour de 0.5 |
| Propriétés | `dataset_name`, `output_dir`, `seed`, `device`, `mlflow_experiment` |

## 5. Points d'attention / pièges
- **Valeurs immuables / thresholds verrouillés :** `_validate()` lève `ConfigError` si `seed ≠ 42`, si `metric.threshold` absent/non numérique, ou si un `threshold`/`threshold_{loss}` per-modèle sort de **[0.70, 0.95]** (P6). Le threshold effectif par run est résolu par `get_threshold(model, loss)` (per-loss) — appelé par `Evaluator.evaluate()` avec `loss_name`. Sans `threshold_{loss}` au YAML → fallback per-modèle (rétro-compatible).
- **[ROBUST-B] K-fold CV** : attributs runtime `cv_fold_idx` et `cv_n_folds` (entiers, injectés avant `__init__`). Mode `cv_fold{k}` reconnu par `get_output_dir()`. Cache isolé par fold : `results/{ds}/cache/cv{K}_fold{k}/`. Vocab construit sur `df_train` du fold courant uniquement.
- **`get_viz_plots()` lit `cfg["plots"]` à la racine** — correction C3 : la section `viz` n'existe pas dans les YAML.
- `get()` lève `ConfigError` si la section est absente **et** qu'aucun `default` n'est fourni — évite les `KeyError` silencieux.
- `get_tuned()` retombe sur `get_training()` **sans la loss** pour éviter une boucle infinie.
- Mode `tuned` autorisé pour `dblp_acm` (holdout) : signifie que la source est le modèle tuné, pas un entraînement sur dblp.
- `strict=False` désactive `_validate()` — réservé aux tests unitaires.

## 6. MIT mapping
- **MIT L1 :** `seed=42` (reproductibilité), `threshold=0.8`, Confidence Score (`get_confidence`), hiérarchie `training_defaults` (Early Stopping, Dropout, Weight Decay lus depuis le YAML).
- **MIT L2 :** flags `is_holdout()` / `is_cross_dataset()` (généralisation cross-domain), paramètres Contrastive/Triplet/Hard Mining/Warmup exposés via `get_loss_params()` et `get_training()`.

## 7. Tests
Pas de bloc `__main__` de tests unitaires dans ce fichier. La validation est assurée en amont par `config/generate_configs.py` (validation croisée des 3 YAML) et en aval par `_validate()` à chaque instanciation de `Config`.
