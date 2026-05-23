# Fiche Technique — ngram_cnn.py

> Chemin : `models/ngram_cnn.py` · Rôle : encodeur CNN multi-kernel sur embeddings de n-grammes · Statut : ✅ FINAL v1.0 (19/19 tests)

## 1. Rôle

`ngram_cnn.py` définit `NgramCNNEncoder`, clone direct de `CharCNNEncoder` [18/27] avec un vocabulaire n-grammes (trigrammes de caractères) au lieu de caractères isolés. L'architecture est identique : Conv1D multi-kernel [2,3,4,5], mix pooling, projection résiduelle, temperature scaling. La différence clé est `vocab_type="ngram"` et `emb_dim=128` (vs 64 pour char) : le vocabulaire n-gramme est plus riche sémantiquement et exige un espace d'embedding plus grand. `forward()` overridé avec temperature scaling. `needs_fit=False`.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `models/base.py` (`SiameseBase`, `ModelError`), `core/config.py` (`Config`), `core/trainer.py`, `core/dataset.py`, `core/tracker.py`, `core/evaluator.py`.
- **Utilisé par :** `core/trainer.py`, `models/__init__.py`, `main.py` via `build_model()` / `run_ngram_cnn()`. CLI embarqué (`main_menu`) avec options [0-8] (tests, entraînements, holdout, Optuna, device).

## 3. Déroulé — ce qui se passe

**`encode(ids, mask)`** — pipeline étape par étape :
1. `ids` `[batch, max_len_ngram=64]` LongTensor → `embedding(ids)` → `[batch, 64, 128]` (`padding_idx=0`).
2. `permute(0,2,1)` → `[batch, 128, 64]` (format Conv1d).
3. Pour chaque kernel `k ∈ [2,3,4,5]` :
   - `conv(x)` → `[batch, num_kernels=64, 64-k+1]`.
   - `_mix_pool_cnn` (max + mean sur `dim=2`) → `[batch, 128]`.
   - `bn_k` (BatchNorm1d per-Conv) → `[batch, 128]`.
   - `F.relu`.
4. `cat(4 kernels, dim=1)` → `[batch, concat_dim=512]`.
5. `bn` (BatchNorm1d global) → `[batch, 512]`.
6. `proj = Linear(512→128)` ; si `use_residual` : `proj += skip(out)`.
7. `F.relu` → `dropout` → `nan_to_num`.
8. `F.normalize(proj, p=2, dim=1)` → `[batch, 128]` [R01].

**`forward(ids_a, mask_a, ids_b, mask_b)`** — overridé (temperature scaling) :
1. `emb_a = encode(...)`, `emb_b = encode(...)` — poids partagés.
2. `cosine = F.cosine_similarity(emb_a, emb_b)`.
3. `t = temperature.clamp(0.1, 5.0)`.
4. `score = sigmoid(t × cosine)` ∈ (0,1).

## 4. Éléments clés

| Élément | Description |
|---------|-------------|
| `NgramCNNEncoder(SiameseBase)` | `nn.Module.__init__` direct |
| `embedding` | `nn.Embedding(ngram_vocab_size, emb_dim=128, padding_idx=0)` |
| `convs` | `nn.ModuleList` de 4 `Conv1d(128, 64, k)` — `kernel_sizes=[2,3,4,5]` |
| `conv_bns` | `nn.ModuleList` de `BatchNorm1d(num_kernels×2=128)` — un BN per-Conv |
| `bn` | `BatchNorm1d(concat_dim=512)` — BN global après concat |
| `proj` / `skip` | `Linear(512→128)` + skip résiduel `Linear(512→128, bias=False)` si `use_residual` |
| `temperature` | `nn.Parameter`, init `temperature_init` (YAML), clamp [0.1,5.0] |
| `_mix_pool_cnn(x)` | max+mean sur `dim=2` (conv_len) → `[batch, num_kernels×2]` |
| `_init_weights()` | Kaiming Normal (Conv1d) + Xavier Normal (Linear) + BN weight=1 bias=0 |

**Différences vs char_cnn :** `vocab_type="ngram"`, `emb_dim=128` (vs 64), vocab `ngram_vocab_size` (vs `char_vocab_size`), `max_len_ngram=64` (vs 128), `num_kernels×2=128` (vs identique mais espace embedding double).

**Thresholds v4 :** restaurants=0.75 · amazon=0.70.

## 5. Points d'attention / pièges

- **Clone char_cnn** : même architecture à deux différences (vocab_type + emb_dim). Tout bug corrigé dans char_cnn doit être appliqué ici aussi.
- **`forward()` overridé** [exception R02] : temperature scaling calibre le score — cosine_min = ln(4)/t (seuil implicite). Seuil YAML per-modèle 0.75/0.70.
- **`max_len_ngram=64`** : deux fois plus court que `max_len_char=128` (les n-grammes sont plus informatifs par token → séquence plus compacte).
- **`emb_dim=128` obligatoire** : espace sémantique ngram plus riche que char (5000 n-grammes vs ~42 chars) — emb_dim=64 provoquait UNDERFIT sur amazon (§10 char_cnn amazon fix).
- **Per-Conv BatchNorm** : `conv_bns[k].num_features = num_kernels×2 = 128` car mix_pool double la dimension. Incompatible avec les helpers `_mean_pool`/`_max_pool` de `SiameseBase` (format différent).
- **Pooling sur `dim=2`** : spécifique Conv1d — PAS `dim=1` (format LSTM).
- **Guard NaN/Inf** : `nan_to_num` avant la L2-norme.

## 6. MIT mapping

- **MIT L1** : CNN (Conv1D multi-kernel — N-gram features morphologiques), N-grammes (trigrammes char — robustesse typos), `nn.Embedding(padding_idx=0)`, BatchNorm1d (per-Conv + global), ReLU, Mix Pooling (max+mean), Skip Connection, Kaiming Normal init, Temperature Scaling, Early Stopping, seed=42.
- **MIT L2** : PAD gradient nul (`padding_idx=0`), `F.normalize(p=2)` metric learning, Siamese poids partagés, cross-domain holdout dblp_acm + delta.

## 7. Tests

19 tests (T01→T19) dans `_run_tests()`. Couverture : `ModelError`, `__init__` (vocab_type="ngram", emb_dim=128, needs_fit=False), `encode()` shape, L2-norme ≈ 1.0, `forward()` score ∈ [0,1], identiques → score élevé, discriminant same > diff, `encode(mask=None)`, `_mix_pool_cnn` dim et max≥mean, per-Conv BN + BN global, `nn.ModuleList` Conv1d, `use_residual`, `reset_parameters(42)`, reproductibilité seed=42, `get_model_info()` clés, `from_config()`, `temperature` nn.Parameter, clamp [0.1,5.0], `vocab_type="ngram"` confirmé.
