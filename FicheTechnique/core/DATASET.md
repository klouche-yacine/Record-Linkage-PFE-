# Fiche Technique — dataset.py

> Chemin : `core/dataset.py` · Rôle : chargement CSV, split records (zéro leakage), génération des paires, DataLoaders PyTorch · Statut : ✅ FINAL (v1.2)

## 1. Rôle
`dataset.py` est le **chef d'orchestre du pipeline data**. Il charge les CSV bruts, découpe les records en train/val/test **avant** toute génération de paires (garantie zéro leakage), construit les paires positives et négatives (match / non-match), encode via les `Preprocessor`, et expose des `DataLoader` PyTorch prêts pour le `Trainer`. `PairDataset` retourne un dict de 11 clés par paire.

## 2. Place dans le pipeline
- **Dépend de / appelle :** `core/config.py` (`Config`), `core/preprocessor.py` (`Preprocessor`), `pandas`, `numpy`, `torch`, `sklearn.model_selection.StratifiedShuffleSplit`.
- **Utilisé par :** `core/trainer.py` (`get_train/val/test_loader`, `get_stats`).

## 3. Déroulé — les 7 étapes du `DatasetLoader.__init__`
1. **Chargement CSV** — selon `dataset_name` : `restaurants` (1 CSV, label `cluster`), `amazon_google` (3 CSV — Amazon + Google + mapping, hétérogène), `dblp_acm` (1 CSV, holdout total). Un `_record_id` est attribué à chaque record (préfixé `a_`/`g_` pour amazon_google → pas de collision).
2. **Split records** — `_split_records` (`StratifiedShuffleSplit`, seed=42) ou split cluster-level si `stratify_by_cluster=True` ; `_split_records_heterogeneous` (split indépendant par source). **[ROBUST-C]** Si `split.heterogeneous_strategy: mapping_level` (amazon_google) : `_split_records_mapping_level()` — composantes connexes du graphe de mappings, garantit qu'aucune entité n'est dans train ET test via des paires distinctes (leakage entity-level). `dblp_acm` → 100 % test. Le split précède la génération des paires → **zéro leakage**.
3. **Fit vocab** — `prep_char.build_vocab(df_train)` + `prep_ngram.build_vocab(df_train)` sur le **train uniquement**, puis `save_vocab()`. Pour `dblp_acm` (cross-dataset) le vocabulaire est chargé depuis `amazon_google`.
4. **Encode + cache `.pt`** — encodage de chaque split, sauvegarde en `results/{dataset}/cache/{split}_{type}_ids.pt`. Invalidation automatique via `vocab_hash`.
5. **Build paires** — `_build_pairs_homogeneous` (positifs = même cluster ; négatifs samplés selon `pos_neg_ratio` ; semi-hard ; dedup) ou `_build_pairs_heterogeneous` (positifs depuis le mapping filtré par split ; négatifs cross-source hors mapping). Cache CSV : `{split}_pairs.csv` + `pairs_hash.json`.
6. **Validation** — `_validate_pairs` : guards anti-crash (zéro NaN, label ∈ {0,1}, `id_a ≠ id_b`, colonnes requises présentes).
7. **DataLoaders** — construction des `PairDataset` puis exposition de `get_train/val/test_loader()` (`None` pour train/val si holdout) et `get_stats()` (dict 14 clés pour MLflow).

## 4. Éléments clés

| Élément | Rôle |
|---|---|
| `DatasetError` | Exception formatée (`═══`) |
| `worker_init_fn(worker_id)` | `seed = 42 + worker_id` → reproductibilité DataLoader |
| `PairDataset` | `Dataset` PyTorch ; `__getitem__` → dict 11 clés ; lookup cache `.pt` O(1) ou encode à la volée |
| `PairDataset.collate_fn` | Batche les tenseurs + gère `text_a`/`text_b` (strings) séparément |
| `_jaccard_sim` | Similarité Jaccard `|A∩B|/|A∪B|` |
| `_dedup_pairs` | Supprime les paires **négatives** trop similaires (Jaccard ≥ 0.95) |
| `_remove_symmetric_duplicates` | Élimine `(a,b)` et `(b,a)` (clé canonique min/max) |
| `_add_semi_hard` | Augmentation : non-match partageant un champ commun |
| `_add_cache_indices` | Ajoute `idx_char/ngram_a/b` pour lookup O(1) dans le cache |
| `_split_records_mapping_level` | **[ROBUST-C]** composantes connexes du graphe mappings → split entity-safe |
| `_pairs_hash` | MD5 de la config → invalide le cache CSV |
| `get_stats()` | 14 clés (n_pairs, pos_ratio, records, vocab_size...) pour MLflow |

**Les 11 clés de `PairDataset.__getitem__` :** `char_ids_a`, `char_mask_a`, `ngram_ids_a`, `ngram_mask_a`, `text_a`, `char_ids_b`, `char_mask_b`, `ngram_ids_b`, `ngram_mask_b`, `text_b`, `label`.

## 5. Points d'attention / pièges
- **Zéro leakage absolu :** le split se fait sur les **records** (étape 2) avant la génération des paires (étape 5) ; le vocabulaire est fitté sur le train uniquement (étape 3).
- **FIX-B1 :** split cluster-level (`stratify_by_cluster=True`, restaurants) — toutes les paires d'un cluster restent dans le même split, évite la perte de ~51 % des paires.
- **FIX-B2 :** `_record_id` préfixé `a_`/`g_` dans amazon_google — empêche les collisions d'ID entre sources.
- **FIX-B3 :** `text_columns` lu depuis `dataset.columns.text` (et non `preprocessor.text_columns`) ; warning `UserWarning` si absent.
- **FIX-B4 :** `_dedup_pairs()` ne déduplique **que les négatifs** — les matches vrais (restaurants) ont du texte très similaire et seraient supprimés à tort.
- **FIX-B5 :** `_add_cache_indices()` utilise `enumerate()` (index positionnel unique) et non l'index DataFrame, faussé par le `pd.concat` de deux sources.
- `_pairs_hash()` et `_vocab_hash()` (preprocessor) utilisent `hashlib.md5` — déterministe entre processus.
- Holdout : `get_train_loader()` / `get_val_loader()` renvoient `None` ; `get_test_loader()` est toujours disponible.
- DataLoader : `generator` seed=42, `drop_last=True` train / `False` val+test, `pin_memory=False`, `persistent_workers=False` (CPU).

## 6. MIT mapping
- **MIT L1 :** reproductibilité (seed=42 partout, `worker_init_fn`), similarité Jaccard, Mini-batch SGD (`DataLoader`), label binaire {0,1}, stabilité numérique (guards `_validate_pairs`).
- **MIT L2 :** zéro data leakage (split records avant paires), généralisation holdout (`dblp_acm` 100 % test), PAD mask exposé (char + ngram), semi-hard sampling, cross-domain vocab (`amazon_google → dblp_acm`).

## 7. Tests
Bloc `__main__` avec **13 tests** (T1→T13) : `_jaccard_sim` (T1), format `DatasetError` (T2), `worker_init_fn` (T3), `PairDataset` `__len__` (T4) et 11 clés `__getitem__` (T5), shapes des tenseurs (T6), absence NaN/Inf (T7), label ∈ {0,1} (T8), `text_a/b` strings (T9), `collate_fn` (T10), détection self-pair par `_validate_pairs` (T11), `_remove_symmetric_duplicates` (T12), `get_stats()` 14 clés (T13).
