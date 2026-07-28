# Fiche Technique — amazon_google.yaml

> Chemin : `config/amazon_google.yaml` · Rôle : configuration centrale du dataset amazon_google (dataset hétérogène) · Statut : ✅ FINAL (v2.0)

## 1. Rôle
Ce fichier centralise TOUS les paramètres pour le dataset `amazon_google` (dataset hétérogène : deux sources distinctes — produits Amazon et Google — appariées via un mapping gold). Il suit la même structure 21 sections que `restaurants.yaml` mais adapte les valeurs à un dataset plus grand, plus déséquilibré et plus difficile (descriptions produit hétérogènes). Il sert aussi de modèle source pour le holdout cross-domain dblp_acm.

## 2. Place dans le pipeline
- **Dépend de / lu par :** ne dépend de rien (couche 1). Lu exclusivement par `core/config.py`. Validé par `config/generate_configs.py`.
- **Produit / utilisé par :** fournit les hyperparamètres à `core/`, `models/*.py`, `viz/plots.py`. Son vocab et ses modèles entraînés (`results/amazon_google/cache/` et `results/amazon_google/`) sont réutilisés par dblp_acm comme source cross-domain.

## 3. Déroulé — sections principales (dans l'ordre)
1. **global** — seed=42, device=cpu, num_workers=4.
2. **dataset** — 3 fichiers (`source_a`=Amazon.csv, `source_b`=GoogleProducts.csv, `matches`=mapping gold), `columns.text=[name, manufacturer, description, price]`, label=`mapping`, `numeric_to_str_columns=[price]`, `pos_neg_ratio=4.0`, semi-hard sampling sur `manufacturer`.
3. **preprocessor** — `max_len_char=192`, vocab char/ngram, params TF-IDF, tokens spéciaux, cache.
4. **losses** — focal renforcée (alpha=0.85, gamma=2.0), contrastive margin=1.5.
5. **training_defaults** — lr, weight_decay, dropout, epochs/patience, cosine_T0=40.
6. **metric** — composite 0.40/0.40/0.20, `threshold=0.8`, cibles réduites (composite 0.75, gap_max 0.12).
7. **mlflow / results** — expérience `record_linkage_amazon_google`.
8. **plots** — 15 drapeaux (`delta_generalization: false`).
9. **tuning** — Optuna activé, timeouts ×2 vs restaurants (dataset plus grand).
10. **ensemble / validation / blocking / … / export** — phases futures, `enabled: false`.
11. **models** — 11 blocs modèles (`training` + `tuning_best`), `batch_size` 32-64.

## 4. Éléments clés

| Paramètre | Valeur | Différence vs restaurants |
|-----------|--------|---------------------------|
| `dataset` type | hétérogène, 3 CSV | restaurants = 1 CSV |
| `dataset.pos_neg_ratio` | 4.0 | restaurants = 3.0 |
| `dataset.stratify_by_cluster` | false | restaurants = true |
| `semi_hard_sampling.field` | manufacturer | restaurants = category |
| `preprocessor.max_len_char` | 192 | restaurants = 128 |
| `losses.focal` | alpha=0.85, gamma=2.0 | restaurants = 0.75 / 1.0 (focus plus fort, dataset déséquilibré) |
| `losses.contrastive.margin` | 1.5 | restaurants = 1.0 (v3 : 0.8→1.5) |
| `metric.targets.composite` | 0.75 | restaurants = 0.82 |
| `metric.targets.gap_max` | 0.12 | restaurants = 0.10 |
| `tuning.timeout_bce_focal` | 600 | restaurants = 300 (×2) |
| `models.tfidf.temperature_init` | 2.0 | sigmoid(2.0×cosine)≥0.8 ↔ cosine≥0.693 |

## 5. Points d'attention / pièges
- **Valeurs immuables cross-YAML** : `seed=42`, `device=cpu`. Poids composite immuables : 0.40×AUC + 0.40×F1 + 0.20×Recall. `metric.threshold=0.8` est le fallback global — le threshold réel est dans `models.{model}.training.threshold` [v4, 14 valeurs calibrées, §2 P6 spécification projet].
- **[ROBUST-C] split mapping_level** : `dataset.split.heterogeneous_strategy: mapping_level` — split basé sur les composantes connexes du graphe de mappings (arêtes positives). Garantit qu'aucune entité n'est à la fois dans train ET test via des paires distinctes. Évite le leakage entity-level sur le dataset hétérogène Amazon.
- `numeric_to_str_columns: [price]` indispensable : `price` numérique doit être converti en chaîne avant tokenisation (sinon erreur de traitement texte).
- `temperature_init: 2.0` critique : avec t=5.0 (ancien) → frontière cosine 0.277 → ~851 FP cross-domain. Si la clé manque, fallback codé en dur à 5.0.
- `tuning.enabled: true` → `generate_configs.py` émet un warning (recommande false en dev).
- `tuning.n_startup_trials: 5` (S14, était 10) — TPE s'active dès le trial 6.
- Dataset hétérogène : `stratify_by_cluster` doit rester `false` (pas de cluster commun aux deux sources).

## 6. Notes utiles
- **`text_columns` réordonné** : `[name, manufacturer, description, price]` (correction S8) — les champs discriminants (name + manufacturer) sont placés en tête, AVANT la description bruitée. Cela améliore la qualité du signal une fois la séquence tronquée.
- **`max_len_char=192`** (correction S8 : 320→192) : capte name + manufacturer + un contexte de description, et coupe la queue de description bruitée. Cette même valeur 192 est reprise par dblp_acm pour cohérence cross-domain.
- Rôle pivot : amazon_google est le dataset source du transfert cross-domain — son vocab et ses modèles sont chargés par dblp_acm (holdout). Toute modification d'architecture ici impacte l'évaluation dblp.
- `batch_size` plus grand (32-64) car ~6400 paires.
