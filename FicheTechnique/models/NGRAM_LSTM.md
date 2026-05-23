# Fiche Technique — ngram_lstm.py

> Chemin : `models/ngram_lstm.py` · Rôle : encodeur LSTM unidirectionnel sur embeddings de n-grammes · Statut : ✅ FINAL v1.0 (19/19 tests)

## 1. Rôle

`ngram_lstm.py` définit `NgramLSTMEncoder`, clone de `CharLSTMEncoder` [20/27] avec un vocabulaire n-grammes (trigrammes de caractères) au lieu de caractères. L'architecture LSTM est identique mais avec `vocab_type="ngram"` et `emb_dim=128` : les n-grammes capturent les morphèmes et préfixes/suffixes → robustesse accrue aux typos vs char seul. `forward()` non overridé — score `(cosine+1)/2`. `needs_fit=False`.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `models/base.py` (`SiameseBase`, `ModelError`), `core/config.py` (`Config`), `core/trainer.py`, `core/dataset.py`, `core/tracker.py`, `core/evaluator.py`.
- **Utilisé par :** `core/trainer.py`, `models/__init__.py`, `main.py` via `build_model()` / `run_ngram_lstm()`. CLI embarqué [0-8].

## 3. Déroulé — ce qui se passe

**`encode(ids, mask)`** — pipeline :
1. `ids` `[batch, max_len_ngram=64]` LongTensor → `embedding(ids)` → `[batch, 64, 128]` (`padding_idx=0`).
2. `nn.LSTM(128, hidden=128, num_layers=2, batch_first=True, bidirectional=False)` → `out` `[batch, 64, 128]`.
3. `_concat_mean_max(out, mask)` (identique à char_lstm) → `[batch, 256]`.
4. `proj = Linear(256→128)` + `F.relu` + `dropout`.
5. `F.normalize(proj, p=2, dim=1)` → `[batch, 128]` [R01].

**`forward()`** — NON overridé (SiameseBase) : `score = (cosine+1)/2`.

## 4. Éléments clés

| Élément | Description |
|---------|-------------|
| `NgramLSTMEncoder(SiameseBase)` | `nn.Module.__init__` direct |
| `embedding` | `nn.Embedding(ngram_vocab_size, emb_dim=128, padding_idx=0)` |
| `lstm` | `nn.LSTM(128, 128, num_layers=2, batch_first=True, bidirectional=False)` |
| `proj` | `Linear(256, 128)` — réduit concat_mean_max |
| `_concat_mean_max(out, mask)` | max+mean sur dim=1 (seq_len) → `[batch, 256]` |
| `_init_weights()` | Xavier Uniform + Orthogonal (weight_hh) + forget_gate_bias=1.0 |

**Différences vs char_lstm :** `vocab_type="ngram"`, `emb_dim=128` (vs 64), `input_size=128` dans LSTM (vs 64), `max_len_ngram=64` (vs 128), `vocab_size=ngram_vocab_size` (vs char_vocab_size).

**Différences vs ngram_cnn :** architecture LSTM séquentielle (vs CNN parallèle), `forward()` non overridé (vs temperature scaling), pool sur `dim=1` (vs `dim=2`).

**Thresholds v4 :** restaurants=0.85 · amazon=0.75.

## 5. Points d'attention / pièges

- **Clone char_lstm** : toute correction (garde NaN, forget bias, etc.) doit être dupliquée ici.
- **emb_dim=128 = hidden_dim** : l'embedding ngram est déjà dans l'espace Siamese final — pas de réduction dimensionnelle dans le LSTM lui-même (input_size=hidden_size=128).
- **`_concat_mean_max` sur `dim=1`** : incompatible avec `_mix_pool_cnn` de ngram_cnn (dim=2 Conv1d).
- **BPTT sur séquences de 64 tokens** : séquences plus courtes que char_lstm (128) → rétropropagation plus efficace, moins de vanishing gradient.
- **v4 corrections** : `dropout` 0.25→0.30, `weight_decay` 1e-5→5e-5 (amazon OVERFIT, gap_tv bce +0.14).

## 6. MIT mapping

- **MIT L1** : LSTM + Gates, N-grammes (sous-lexical, morphèmes), `nn.Embedding(padding_idx=0)`, Dropout, Xavier/Orthogonal init, forget_gate_bias=1.0, Early Stopping, seed=42.
- **MIT L2** : BPTT, PAD mask [R06] dans `_concat_mean_max`, `F.normalize(p=2)` metric learning, Siamese poids partagés, cross-domain holdout + delta, N-grammes → robustesse typos (transfert).

## 7. Tests

19 tests (T01→T19). Couverture : `ModelError`, `__init__` (vocab_type="ngram", emb_dim=128), `encode()` shape, L2-norme, `forward()` ∈ [0,1], identiques → élevé, discriminant, `encode(mask=None)`, `_concat_mean_max` shape, LSTM présent, `bidirectional=False`, `reset_parameters(42)`, reproductibilité seed, `get_model_info()`, `from_config()`, `num_layers=2`, forget_gate_bias=1.0, guard -inf, vocab_type="ngram" confirmé.
