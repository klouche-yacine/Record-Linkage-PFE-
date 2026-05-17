# Fiche Technique — preprocessor.py

> Chemin : `core/preprocessor.py` · Rôle : tokenisation char/ngram, construction du vocabulaire, encodage en tenseurs, cache disque · Statut : ✅ FINAL

## 1. Rôle
`preprocessor.py` transforme du texte brut en tenseurs PyTorch exploitables par les modèles neuronaux. Il nettoie le texte, le tokenise (caractères ou n-grammes), construit le vocabulaire à partir du **train uniquement** (zéro leakage), encode chaque texte en `(input_ids, pad_mask)` et gère un cache disque invalidé automatiquement si le vocabulaire change. Un seul fichier sert les 3 datasets — tous les paramètres viennent du YAML via `Config`.

## 2. Place dans le pipeline
- **Dépend de / appelle :** `core/config.py`, `pandas`, `torch`, `tqdm` (import défensif avec fallback), `re`, `unicodedata`, `hashlib`, `json`.
- **Utilisé par :** `core/dataset.py` (construit 1 `Preprocessor` char + 1 ngram), `models/*.py`, `viz/plots.py` (`decode()` pour l'error analysis).

## 3. Déroulé — ce qui se passe
1. **`__init__`** — lit depuis la section `preprocessor` du YAML : `max_len_{type}`, `{type}_vocab_size`, `ngram_range`, options de cache. Initialise `token2idx` avec les 4 tokens spéciaux. Si `cache.clear_on_start=True`, vide le cache.
2. **`build_vocab(df_train)`** — extrait les textes du `df_train` (`_texts_from_df`), nettoie (`_clean_text`), tokenise (`_tokenize`), compte les fréquences via `Counter`, garde les `top N` tokens (indices 4+, les 0-3 étant réservés). Construit `token2idx` / `idx2token`.
3. **`encode(text)`** — `_clean_text` → `_tokenize` → conversion en IDs (`_token_to_id`, UNK si inconnu) → troncature à `max_len` → ajout BOS/EOS si activé → padding à `_max_len_base`. Retourne `(ids, mask)` en `LongTensor`. `encode_batch()` empile les résultats en `Tensor(N, max_len)`.
4. **`save_cache(df, split)` / `load_cache(split)`** — encode et sauvegarde un `.pt` (`ids`, `masks`, `vocab_hash`, métadonnées). Au chargement, le `vocab_hash` est comparé : si différent, le cache est supprimé et reconstruit.
5. **`from_cross_dataset()`** — factory cross-domain : crée un `Preprocessor` puis charge le vocabulaire d'un dataset source (ex. `amazon_google → dblp_acm`).

## 4. Éléments clés

| Élément | Rôle |
|---|---|
| `PAD_IDX=0, UNK_IDX=1, BOS_IDX=2, EOS_IDX=3` | Tokens spéciaux ; `SPECIAL_TOKENS` = set pour lookup O(1) |
| `PreprocessorError` | Exception formatée (`═══`) cohérente avec `ConfigError` |
| `_clean_text` | Normalisation NFC Unicode → lowercase → strip → ponctuation en espace → collapse espaces ; garde les chiffres |
| `_tokenize` | `char` = `list(text)` ; `ngram` = bi+trigrammes selon `ngram_range` |
| `build_vocab` / `save_vocab` / `load_vocab` | Construction et persistance JSON du vocabulaire |
| `encode` / `encode_batch` | Texte → `(ids, mask)` |
| `save_cache` / `load_cache` | Cache `.pt` avec invalidation par `vocab_hash` |
| `decode(ids)` | IDs → tokens, filtre les tokens spéciaux (debug / error analysis) |
| Propriétés | `vocab_size`, `max_len` (−2 si BOS/EOS), `vocab_freq` |

## 5. Points d'attention / pièges
- **`_vocab_hash()` utilise désormais `hashlib.md5`** (correction S8) et non plus le `hash()` natif : `hash()` randomise les strings par processus (`PYTHONHASHSEED`), ce qui invaliderait le cache `.pt` à chaque run. `md5` est déterministe, cohérent avec `dataset._pairs_hash()`.
- **Zéro leakage :** `build_vocab()` ne reçoit que `df_train`. Les tokens absents (val/test) deviennent `UNK_IDX` — jamais de crash.
- `_token_to_id()` utilise `token2idx.get(token, UNK_IDX)` — garde-fou contre les tokens inconnus.
- `max_len` est réduit de 2 si `use_bos_eos=True` pour réserver la place de BOS/EOS.
- `load_cache()` utilise `torch.load(..., weights_only=False)` car le cache contient un dict + métadonnées, pas seulement des tenseurs.
- `_texts_from_df()` émet un warning et renvoie des chaînes vides si aucune colonne texte attendue n'est trouvée.
- `from_cross_dataset()` lève `PreprocessorError` si le dataset n'est pas cross-dataset ou si le vocabulaire source est introuvable.

## 6. MIT mapping
- **MIT L1 :** Empirical Loss — vocabulaire dérivé des données réelles `df_train` ; normalisation / text cleaning pour un vocabulaire propre.
- **MIT L2 :** PAD mask (`PAD=0`, mask 1/0) ; `UNK=1`, `BOS=2`, `EOS=3` ; vocabulaire `df_train` uniquement → zéro data leakage ; cache encodings (évite la re-tokenisation) ; cross-domain via `from_cross_dataset()`.

## 7. Tests
Pas de bloc `__main__` de tests unitaires dans ce fichier. Le preprocessor est validé indirectement par les tests de `core/dataset.py` (encodage, shapes, masks) et par les tests des modèles.
