# Fiche Technique — restaurants.yaml

> Chemin : `config/restaurants.yaml` · Rôle : configuration centrale du dataset restaurants (dataset homogène, référence) · Statut : ✅ FINAL

## 1. Rôle
Ce fichier centralise TOUS les paramètres pour le dataset `restaurants` (dataset homogène : un seul CSV, appariement par identifiant de cluster). C'est le fichier de référence du projet : les deux autres YAML s'alignent sur sa structure (22 sections). Il pilote la totalité du pipeline — données, prétraitement, losses, entraînement, métriques, tuning, visualisation — pour les 11 modèles encodeurs.

## 2. Place dans le pipeline
- **Dépend de / lu par :** ne dépend de rien (couche 1, base de tout). Lu exclusivement par `core/config.py` (classe `Config`), qui est le seul lecteur autorisé. Validé par `config/generate_configs.py` avant tout run.
- **Produit / utilisé par :** fournit tous les hyperparamètres consommés par `core/` (losses, preprocessor, dataset, evaluator, tracker, tuner, trainer), `models/*.py` et `viz/plots.py`.

## 3. Déroulé — sections principales (dans l'ordre)
1. **global** — seed=42, device=cpu, num_workers=4 → reproductibilité et exécution CPU.
2. **dataset** — source CSV unique, `columns.text=[name, address, city, phone, category]`, label=`cluster`, split 70/15/15, `pos_neg_ratio=3.0`, dédup Jaccard 0.95, semi-hard sampling sur `category`. Pilote `core/dataset.py`.
3. **preprocessor** — tailles de vocab char/ngram, longueurs max, params TF-IDF, tokens spéciaux PAD/UNK/BOS/EOS, cache `.pt`. Pilote `core/preprocessor.py`.
4. **losses** — `enabled=[bce, focal, contrastive, triplet]`, params de chaque loss (focal alpha=0.75/gamma=1.0, contrastive margin=1.0, triplet margin=0.5).
5. **training_defaults** — valeurs par défaut d'entraînement (lr, weight_decay, dropout, epochs/patience par loss, warmup, scheduler cosine).
6. **metric** — pondération composite (0.40/0.40/0.20), `threshold=0.8`, seuils de confiance, cibles, détection collapse, delta targets.
7. **mlflow / results** — nom d'expérience, URI de tracking, dossiers de sortie.
8. **plots** — 15 drapeaux booléens G01-G15 (`delta_generalization: false` car non cross-domain).
9. **tuning** — Optuna activé, 50 trials, storage SQLite, timeouts par loss, `immutable_params`.
10. **ensemble / validation / blocking / comparison / scoreboard / active_learning / explainability / api / dashboard / export** — sections des phases futures (la plupart `enabled: false`).
11. **models** — 21e section : 11 blocs modèles indépendants, chacun avec `training` (dev) et `tuning_best` (post-Optuna).

## 4. Éléments clés

| Paramètre | Valeur | Effet |
|-----------|--------|-------|
| `dataset.pos_neg_ratio` | 3.0 | v3 : 1.0→3.0, plus de négatifs → tâche plus difficile |
| `dataset.split` | 70/15/15 | split sur RECORDS (zéro leakage) |
| `semi_hard_sampling.field` | category | paires même catégorie = plus difficiles |
| `losses.focal` | alpha=0.75, gamma=1.0 | dataset équilibré → focus léger |
| `losses.contrastive.margin` | **2.0** | v4 : 1.2→2.0 (fix collapse char_transformer restaurants) |
| `metric.composite_weights` | auc 0.40 / f1 0.40 / recall 0.20 | pondération immuable |
| `metric.targets.composite` | 0.82 | cible (dataset simple) |
| `training_defaults.cosine_T0` | 40 | v3 : 20→40, moins de restarts → évite collapse |
| `losses.triplet.margin` | **0.8** | v4 : 0.5→0.8 (fix collapse ngram_rnn restaurants) |
| `tuning.enabled` | true | Optuna 50 trials |
| `models.tfidf` | dropout=0.5, lr=3e-4, epochs_bce=120 | v3 : régularisation forte, convergence lente |

Les 11 modèles : tfidf, char_cnn, ngram_cnn, char_lstm, ngram_lstm, char_bilstm, ngram_bilstm, ngram_rnn, rnn_attention, char_transformer, char_phonetic.

## 5. Points d'attention / pièges
- **Valeurs immuables cross-YAML** : `global.seed=42`, `global.device=cpu`. `generate_configs.py` vérifie cette cohérence. `metric.threshold=0.8` est le fallback global — le threshold réel utilisé par chaque modèle est dans `models.{model}.training.threshold` [v4 — 14 valeurs calibrées, plage 0.65–0.85, §2 P6 spécification projet]. Ne jamais modifier le fallback global; calibrer les seuils per-modèle uniquement.
- `tuning.enabled: true` ici — `generate_configs.py` émet un *warning* (et non une erreur) recommandant `false` en dev.
- `tuning.n_startup_trials: 5` (S14, était 10) — TPE s'active dès le trial 6.
- Les poids du composite ne changent JAMAIS : 0.40×AUC + 0.40×F1 + 0.20×Recall.
- `char_transformer` : `emb_dim=128=hidden_dim` obligatoire (TransformerEncoder), `num_heads=4` → 128 % 4 = 0.
- `tfidf` : `temperature_init=2.0` (v2 : était 5.0 → trop de FP cross-domain).
- Ne jamais lire ce YAML directement dans le code : tout passe par `core/config.py`.

## 6. Notes utiles
- Fichier de référence : restaurants étant le dataset le plus simple (homogène, ~900 paires), c'est le terrain de validation initial de chaque nouveau modèle (cycle A→E).
- `batch_size` adapté au volume : 16-32 (vs 32-64 pour amazon_google).
- `delta_generalization: false` dans `plots` — le graphique G13 est réservé à dblp_acm (cross-domain).
- `dataset.stratify_by_cluster: true` — split stratifié par cluster (le seul des 3 YAML à l'activer).
- Sections phases 2-4 (blocking, comparison, active_learning, api…) présentes mais `enabled: false` : structure préparée, non utilisée en phase 1.
