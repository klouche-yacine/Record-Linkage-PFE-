# Fiche Technique — generate_configs.py

> Chemin : `config/generate_configs.py` · Rôle : valide les 3 YAML de configuration avant tout run · Statut : ✅ FINAL

## 1. Rôle
Script standalone qui valide les 3 fichiers YAML (`restaurants.yaml`, `amazon_google.yaml`, `dblp_acm.yaml`) avant toute exécution du pipeline. Il détecte les sections manquantes, les clés d'entraînement absentes, les modèles manquants, les valeurs critiques erronées et les incohérences entre les 3 fichiers. En cas d'erreur il termine avec `exit code 1`, ce qui bloque le pipeline ; sinon `exit code 0`.

## 2. Place dans le pipeline
- **Dépend de / lu par :** dépend des 3 fichiers `config/*.yaml`. N'est lu par aucun autre module (script standalone).
- **Produit / utilisé par :** produit un rapport console coloré et un code de sortie. Garde-fou en amont du pipeline — à lancer manuellement (ou en CI) avant tout run pour garantir des YAML valides et cohérents.

## 3. Déroulé — étapes d'exécution
1. **Parse des arguments** — `argparse` ; flag optionnel `--fix` active le mode verbose (affiche toutes les clés validées).
2. **Chargement** — `load_yaml()` charge chaque fichier ; `sys.exit(1)` immédiat si un fichier est introuvable.
3. **Validation par fichier** — pour chacun des 3 YAML :
   - `validate_sections()` — vérifie que toutes les sections de `validation.required_sections` sont présentes.
   - `validate_models()` — pour les 11 modèles : clés `REQUIRED_TRAINING_KEYS`, clés spécifiques `MODEL_SPECIFIC_KEYS`, clés TF-IDF dans `preprocessor`, cohérence hard mining / R-Drop / BOS-EOS, présence de `tuning_best`.
   - `validate_critical_values()` — `threshold==0.8`, `seed==42`, état de `tuning.enabled`, et pour dblp_acm : `pos_neg_ratio` null + section `cross_dataset` présente.
4. **Validation cross-YAML** — `validate_cross_yaml()` vérifie que `metric.threshold`, `global.seed`, `global.device` sont identiques dans les 3 fichiers, et que les 11 modèles sont présents partout.
5. **Rapport final** — `print_summary()` affiche par fichier le nombre d'erreurs/warnings et un verdict global.
6. **Exit code** — `sys.exit(0)` si zéro erreur, sinon `sys.exit(1)`.

## 4. Éléments clés

| Élément | Contenu / rôle |
|---------|----------------|
| `YAML_FILES` | dict des 3 chemins YAML (relatifs au dossier du script) |
| `REQUIRED_MODELS` | liste des 11 modèles attendus |
| `CROSS_YAML_IDENTICAL` | clés devant être identiques : `(metric,threshold)`, `(global,seed)`, `(global,device)` |
| `REQUIRED_TRAINING_KEYS` | 17 clés obligatoires dans chaque bloc `training` (dropout, lr, batch_size, epochs_*, patience_*, gradient_clip, warmup_*, nan_guard…) |
| `MODEL_SPECIFIC_KEYS` | clés propres à chaque modèle (ex. char_cnn : kernel_sizes, use_residual ; char_transformer : num_heads, dim_feedforward, use_bos_eos ; tfidf : hidden_dim, temperature_init, use_deep_mlp) |
| `PREPROCESSOR_TFIDF_KEYS` | 5 clés TF-IDF attendues dans `preprocessor` (pas dans `training`) |
| `HARD_MINING_MODELS` | `{rnn_attention, char_transformer}` |
| `RDROP_MODELS` | `{char_bilstm, ngram_bilstm}` |
| `BOS_EOS_MODELS` | `{char_transformer}` |
| `load_yaml / validate_sections / validate_models / validate_critical_values / validate_cross_yaml / print_summary / main` | fonctions principales |
| `ok / warn / err / info / title` | helpers d'affichage coloré (ANSI) |

## 5. Points d'attention / pièges
- **Distinction erreur vs warning** : seules les *erreurs* incrémentent `total_errors` et provoquent exit 1. Les *warnings* (ex. `tuning.enabled=true`, hard mining incohérent, `tuning_best` absent) sont informatifs et n'arrêtent pas le pipeline.
- **Bug historique C4** : `REQUIRED_TRAINING_KEYS` contenait `"learning_rate"` au lieu de `"lr"` (clé YAML réelle) → corrigé en `"lr"`.
- **Correction S8 — mode holdout** : `validate_models()` détecte `global.mode==holdout` et place les clés epochs/patience dans `skip_keys` → dblp_acm n'est pas pénalisé pour leur absence.
- **Correction S8 — tfidf** : les params du vectorizer (`tfidf_*`) vivent dans `preprocessor`, pas dans `training` ; `MODEL_SPECIFIC_KEYS["tfidf"]` ne liste que les vraies clés training, et `PREPROCESSOR_TFIDF_KEYS` est vérifié à part.
- **Correction S8 — compteur** : `model_errors` est un compteur PAR modèle ; auparavant l'affichage du `✓` utilisait le compteur global et était masqué après la 1re erreur.
- Le script ne corrige rien malgré le nom « generate » et le flag `--fix` : `--fix` est uniquement un mode verbose, il n'écrit aucun fichier.

## 6. Notes utiles
- Usage : `python config/generate_configs.py` (validation normale) ou `python config/generate_configs.py --fix` (verbose).
- Lien direct avec `core/config.py` : la classe `Config` effectue aussi une validation à l'init (`_validate()`), mais `generate_configs.py` est le garde-fou explicite cross-YAML à lancer avant un run complet.
- Les sections requises sont lues DANS chaque YAML (`validation.required_sections`) — le script ne code pas la liste en dur, ce qui permet à dblp_acm d'exiger `cross_dataset` sans toucher au script.
- À exécuter après toute modification d'un YAML : c'est la première barrière contre les incohérences de configuration (notamment les 3 valeurs immuables threshold/seed/device).
