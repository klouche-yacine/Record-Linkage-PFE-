# Fiche Technique — dblp_acm.yaml

> Chemin : `config/dblp_acm.yaml` · Rôle : configuration du dataset dblp_acm en mode HOLDOUT cross-domain (jamais entraîné) · Statut : ✅ FINAL (v2.1)

## 1. Rôle
Ce fichier centralise les paramètres du dataset `dblp_acm` (appariement de publications académiques entre les bases DBLP et ACM). Contrairement aux deux autres datasets, dblp_acm est en mode **holdout pur** : 100% test, jamais d'entraînement. Les modèles et vocabulaires y sont chargés depuis amazon_google (et restaurants) pour mesurer la **généralisation cross-domain** — argument central pour le jury (MIT L2).

## 2. Place dans le pipeline
- **Dépend de / lu par :** ne dépend de rien comme fichier (couche 1), mais en exécution dépend des artefacts d'amazon_google et restaurants. Lu exclusivement par `core/config.py`. Validé par `config/generate_configs.py`.
- **Produit / utilisé par :** fournit la configuration de test holdout à `core/trainer.py` (qui détecte `global.mode: holdout` et saute la boucle d'entraînement) et à `viz/plots.py` (graphique G13 delta).

## 3. Déroulé — sections principales (dans l'ordre)
1. **global** — seed=42, device=cpu, `mode: holdout` (clé UNIQUE — signale au trainer : test uniquement).
2. **dataset** — 3 fichiers (dblp.csv, acm.csv, mapping), `columns.text=[title, authors, venue, year]`, label=`label`, `numeric_to_str_columns=[year]`, split `0.0/0.0/1.0`, dédup et semi-hard désactivés.
3. **preprocessor** — `text_columns` explicite, `max_len_char=192` (aligné amazon_google), params identiques. Vocab jamais reconstruit ici (chargé depuis amazon_google).
4. **cross_dataset** — section SPÉCIALE à dblp_acm : `source_dataset=amazon_google`, `source_vocab_dir`, `delta_log: true`, et `additional_sources` (restaurants) pour le delta multi-domaine.
5. **losses** — `enabled: []` VIDE (pas d'entraînement) ; params définis (focal alpha=0.80/gamma=1.5) mais inutilisés.
6. **training_defaults** — `enabled: false` ; section présente pour que `config.get()` ne plante jamais.
7. **metric** — composite 0.40/0.40/0.20, `threshold=0.8`, cibles abaissées (composite 0.70).
8. **mlflow / results** — expérience `record_linkage_dblp_acm`.
9. **plots** — courbes d'entraînement désactivées (`loss_curves`, `composite_curve`, `lr_curve`, `gap_evolution`, `4losses_comparison`, `convergence_speed` = false) ; `delta_generalization: true` UNIQUE à ce YAML.
10. **tuning** — `enabled: false` définitif, n_trials=0, storage=null.
11. **ensemble / validation / … / export** — phases futures ; `validation.required_sections` inclut `cross_dataset` et `training_defaults`.
12. **models** — 11 blocs modèles, mêmes hyperparamètres qu'amazon_google ; pas de clés epochs/patience (holdout).

## 4. Éléments clés

| Paramètre | Valeur | Rôle |
|-----------|--------|------|
| `global.mode` | holdout | clé UNIQUE → trainer en mode test only |
| `dataset.split` | 0.0 / 0.0 / 1.0 | 100% test |
| `dataset.pos_neg_ratio` | 1.0 | ignoré en holdout |
| `cross_dataset.source_dataset` | amazon_google | source primaire du vocab + modèle |
| `cross_dataset.additional_sources` | restaurants | delta multi-domaine (FIX-B8) |
| `cross_dataset.delta_log` | true | log delta = composite_dblp − composite_amazon |
| `losses.enabled` | `[]` | vide → aucun entraînement |
| `training_defaults.enabled` | false | aucun entraînement |
| `metric.targets.composite` | 0.70 | cible abaissée (cross-domain difficile) |
| `plots.delta_generalization` | true | graphique G13, unique à dblp_acm |
| `tuning.enabled` | false | jamais de tuning sur holdout |

## 5. Points d'attention / pièges
- **Valeurs immuables** identiques aux 3 YAML : `threshold=0.8`, `seed=42`, `device=cpu`.
- Poids composite immuables : 0.40×AUC + 0.40×F1 + 0.20×Recall.
- `losses.enabled` DOIT rester `[]` et `training_defaults.enabled` `false` : tout entraînement sur dblp_acm violerait le principe holdout (les données seraient « vues »).
- Toutes les sections/clés sont présentes même si inutilisées (training_defaults, losses params, tuning n_trials/timeout/storage) → `config.get()` ne plante JAMAIS.
- `generate_configs.py` traite `mode==holdout` : il SAUTE les clés epochs/patience dans la validation des modèles (`skip_keys`).
- `validate_critical_values` attend `pos_neg_ratio` null pour dblp_acm — la valeur 1.0 ici déclenche un warning (non bloquant) ; le commentaire YAML l'indique « ignoré en holdout ».
- `numeric_to_str_columns: [year]` indispensable : `year` numérique converti en chaîne avant tokenisation.

## 6. Notes utiles
- **Mode holdout + cross_dataset multi-source** : le trainer évalue dblp avec le modèle amazon_google ET le modèle restaurants (`additional_sources`) → preuve cross-domain renforcée pour le jury (MIT L2).
- `max_len_char=192` aligné sur amazon_google (correction S8) : indispensable car le modèle source vient d'amazon — toute divergence d'encodage casserait le transfert.
- `preprocessor.text_columns` ajouté explicitement (correction C9) et aligné sur `dataset.columns.text`.
- `char_transformer.emb_dim=128` (correction Y1, était 64) et `char_phonetic.vocab_type=text`/`emb_dim=0` (correction Y2, était char/64) : cohérence d'architecture avec les modèles sources, sinon échec du chargement de poids.
- `validation.required_sections` inclut `cross_dataset` (section spécifique holdout) — `generate_configs.py` la vérifie aussi explicitement dans `validate_critical_values`.
