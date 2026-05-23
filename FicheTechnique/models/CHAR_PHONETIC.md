# Fiche Technique — char_phonetic.py

> Chemin : `models/char_phonetic.py` · Rôle : encodeur dual-path EmbeddingBag char ‖ EmbeddingBag phonétique (Soundex/Metaphone via jellyfish) · Statut : ✅ FINAL v1.0 (20/20 tests)

## 1. Rôle

`char_phonetic.py` définit `CharPhoneticEncoder` [26/27], le seul modèle du projet exploitant des features phonétiques. Architecture dual-path : `EmbeddingBag` de caractères (précision lexicale) concaténé à un `EmbeddingBag` phonétique (classes Soundex, robustesse aux fautes d'orthographe). Les prototypes phonétiques sont initialisés depuis jellyfish (Soundex/Metaphone) puis fine-tunés par gradient descent. `vocab_type="text"` (entrée texte brut, comme TF-IDF). `forward()` non overridé. `needs_fit=False`.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `models/base.py`, `core/config.py`, `core/trainer.py`, `core/dataset.py`, `core/tracker.py`, `core/evaluator.py`. Importe `jellyfish` (soundex/metaphone) à l'init.
- **Utilisé par :** `core/trainer.py`, `models/__init__.py`, `main.py`. CLI [0-8]. `jellyfish` requis dans l'environnement (v1.2.1 — voir `requirements.txt`).

## 3. Déroulé — ce qui se passe

**`_build_phonetic_map(vocab_size)`** (fonction module-level) :
- Valide jellyfish : `jellyfish.metaphone("Smith") == jellyfish.metaphone("Smyth")` (assertion MIT L1).
- Construit un `[vocab_size]` LongTensor : `char_idx → phonetic_class (0-7)`.
  - 0=PAD/spéciaux · 1=voyelles+HWY · 2=BFPV · 3=CGJKQSXZ · 4=DT · 5=L · 6=MN · 7=R.
- Heuristique char→classe via `chr(97+(idx-4)%26)` pour les indices hors spéciaux.

**`_build_phonetic_prototypes(phonetic_dim)`** :
- 8 vecteurs gaussiens normalisés, `seed=42`, amplitude ×0.1 → proto quasi-orthogonaux.
- Initialise `phonetic_bag.weight` avant l'entraînement.

**`encode(ids, mask)`** :
1. `ids` `[batch, max_len_char]` — IDs caractères.
2. `char_emb = char_bag(ids, offsets)` → `[batch, char_dim=hidden//2=64]` (EmbeddingBag mean).
3. `phon_ids = phonetic_map[ids]` → `[batch, seq_len]` classes phonétiques.
4. `phonetic_emb = phonetic_bag(phon_ids, offsets)` → `[batch, phonetic_dim=hidden//2=64]`.
5. `x = cat([char_emb, phonetic_emb], dim=1)` → `[batch, hidden=128]`.
6. `proj = Linear(128→128)` + `F.relu` + `dropout`.
7. `F.normalize(proj, p=2, dim=1)` → `[batch, 128]` [R01].

**`forward()`** — NON overridé : `score = (cosine+1)/2`.

## 4. Éléments clés

| Élément | Description |
|---------|-------------|
| `CharPhoneticEncoder(SiameseBase)` | `nn.Module.__init__` direct |
| `char_bag` | `nn.EmbeddingBag(char_vocab_size, char_dim=hidden//2, mode='mean', padding_idx=0)` |
| `phonetic_bag` | `nn.EmbeddingBag(8, phonetic_dim=hidden//2, mode='mean')` — 8 classes Soundex |
| `phonetic_map` | `register_buffer` `[char_vocab_size]` LongTensor — char_idx → phonetic_class |
| `proj` | `Linear(hidden_dim, hidden_dim)` — combine les deux paths |
| `_build_phonetic_map(vocab_size)` | jellyfish Soundex → LookupTable, build-time |
| `_build_phonetic_prototypes(dim)` | 8 protos quasi-orthogonaux seed=42 → init phonetic_bag |
| `PAD_IDX=0, UNK_IDX=1, BOS_IDX=2, EOS_IDX=3` | constantes module-level — ordre FIXE |
| `_NUM_PHONETIC_CLASSES=8` | 8 groupes Soundex (0-7) |

**Unique dans le projet :** seul modèle utilisant `nn.EmbeddingBag` (pooling intégré, plus efficace qu'Embedding+pool) et jellyfish phonétique. `vocab_type="text"` (entrée texte comme TF-IDF, pas d'IDs char indexés via `PairDataset`).

**Thresholds v4 :** restaurants=0.70 · amazon=0.75.

## 5. Points d'attention / pièges

- **`register_buffer` phonetic_map** : sauvegardé dans `state_dict`, se déplace avec `model.to(device)`, mais pas un `nn.Parameter` → pas de gradient. Fixe au build-time, puis les POIDS `phonetic_bag.weight` sont appris.
- **`nn.EmbeddingBag` vs `nn.Embedding`** : EmbeddingBag calcule directement la moyenne (ou sum/max) des embeddings d'un bag de tokens — pas d'intermédiaire `[batch, seq_len, dim]`. Plus efficace mémoire. `offsets` nécessaires en mode batch non uniforme.
- **Soundex sur char isolé** : `jellyfish.soundex('b')='B000'` → digit='0' (conçu pour des mots entiers). On utilise la TABLE Soundex directement pour les chars isolés, et `jellyfish.metaphone()` pour valider les paires de mots en assertion.
- **Heuristique char→classe** : `chr(97+(idx-4)%26)` mappe les index vocab char aux lettres a-z cycliquement. Approximation valide car le vocab est construit alphabétiquement par le préprocesseur.
- **HNM activé (v4)** : `hard_negative_mining: true`, `mining_start_epoch: 10` (amazon, collapses contrastive/triplet multiples). L'attention explicite sur les paires difficiles compense la représentation phonétique lissée.
- **jellyfish absent** : fallback soft (warning) → groupes Soundex hard-coded. Le modèle tourne même sans jellyfish.

## 6. MIT mapping

- **MIT L1** : EmbeddingBag (mean pooling efficace), Soundex/Metaphone (jellyfish — phonetic feature engineering), Dual-path architecture (char ‖ phonétique), Dropout, Xavier init, Early Stopping, seed=42, feature engineering (knowledge transfer phonétique).
- **MIT L2** : Architecture multi-path (deux représentations complémentaires — précision + robustesse), `phonetic_map` register_buffer (connaissance linguistique encodée), `F.normalize(p=2)` metric learning, Siamese poids partagés, Hard Negative Mining (HNM), cross-domain holdout + delta, phonétique → robustesse typos noms propres.

## 7. Tests

20 tests (T01→T20). Couverture : `ModelError`, `__init__` (vocab_type="text", char_dim=hidden//2, phonetic_dim=hidden//2), `_build_phonetic_map` 8 classes, constante `_NUM_PHONETIC_CLASSES=8`, `phonetic_map` register_buffer non-paramètre, `_build_phonetic_prototypes` shape `[8, dim]` normalisé, `char_bag` EmbeddingBag présent, `phonetic_bag` EmbeddingBag présent, `encode()` shape, L2-norme, `forward()` ∈ [0,1], identiques → élevé, discriminant, `encode(mask=None)`, classes phonétiques 0-7 exhaustives, `reset_parameters(42)`, reproductibilité seed, `get_model_info()`, `from_config()`, jellyfish assertion (Smith=Smyth), PAD/UNK/BOS/EOS ordre FIXE.
