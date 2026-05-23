# Fiche Technique — char_lstm.py

> Chemin : `models/char_lstm.py` · Rôle : encodeur LSTM unidirectionnel sur embeddings de caractères · Statut : ✅ FINAL v1.0 (19/19 tests)

## 1. Rôle

`char_lstm.py` définit `CharLSTMEncoder`, première architecture séquentielle (RNN) du projet [19/27]. Contrairement aux CNN qui capturent des n-grammes locaux, le LSTM traite la séquence entière dans l'ordre gauche→droite via ses gates (forget/input/output/cell), capturant les dépendances à long terme. Pipeline : Embedding char → LSTM(2 layers) → concat_mean_max pooling → projection → L2-norm. `forward()` non overridé — score `(cosine+1)/2` de `SiameseBase`. `needs_fit=False`.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `models/base.py` (`SiameseBase`, `ModelError`), `core/config.py` (`Config`), `core/trainer.py`, `core/dataset.py`, `core/tracker.py`, `core/evaluator.py`.
- **Utilisé par :** `core/trainer.py`, `models/__init__.py`, `main.py` via `build_model()` / `run_char_lstm()`. CLI embarqué [0-8].

## 3. Déroulé — ce qui se passe

**`encode(ids, mask)`** — pipeline étape par étape :
1. `ids` `[batch, max_len_char=128]` LongTensor → `embedding(ids)` → `[batch, 128, 64]` (`padding_idx=0`).
2. `nn.LSTM(64, hidden=128, num_layers=2, batch_first=True, bidirectional=False)` → `out` `[batch, 128, 128]`, `(h_n, c_n)`.
3. `_concat_mean_max(out, mask)` :
   - `mask_f` `[batch, seq_len, 1]` ; `lengths = mask_f.sum(dim=1).clamp(min=1e-9)` [R06].
   - `mean_pool = (out × mask_f).sum(dim=1) / lengths` → `[batch, 128]`.
   - `max_pool = out.masked_fill(mask_f==0, -inf).max(dim=1).values` → `[batch, 128]` (guard -inf si tout PAD).
   - `concat([mean_pool, max_pool], dim=1)` → `[batch, 256]`.
4. `proj = Linear(256→128)` + `F.relu` + `dropout`.
5. `F.normalize(proj, p=2, dim=1)` → `[batch, 128]` [R01].

**`forward(ids_a, mask_a, ids_b, mask_b)`** — NON overridé (SiameseBase) :
- `score = (F.cosine_similarity(emb_a, emb_b) + 1) / 2` ∈ [0,1] (pas de temperature scaling).

## 4. Éléments clés

| Élément | Description |
|---------|-------------|
| `CharLSTMEncoder(SiameseBase)` | `nn.Module.__init__` direct |
| `embedding` | `nn.Embedding(char_vocab_size, emb_dim=64, padding_idx=0)` |
| `lstm` | `nn.LSTM(64, 128, num_layers=2, batch_first=True, bidirectional=False)` |
| `proj` | `Linear(hidden_dim*2=256, hidden_dim=128)` — réduit concat_mean_max |
| `dropout` | `nn.Dropout(dropout_rate)` |
| `_concat_mean_max(out, mask)` | max+mean sur dim=1 (seq_len) → `[batch, hidden×2]` — LSTM format |
| `_init_weights()` | Xavier Uniform (Linear, Embedding) + Orthogonal (LSTM weight_hh) + forget_gate_bias=1.0 |
| `reset_parameters(42)` | `torch.manual_seed(42)` + reset modules + `_is_fitted=False` |

**Différences vs char_cnn :** pas de Conv1d, pas de temperature scaling, `forward()` non overridé, pool sur `dim=1` (seq_len) pas `dim=2`, `proj = Linear(hidden×2, hidden)` (vs Linear(512, 128)).

**Thresholds v4 :** restaurants=0.85 · amazon=0.65 (scores comprimés — seuil bas nécessaire).

## 5. Points d'attention / pièges

- **BPTT (MIT L2)** : le gradient remonte à travers toutes les étapes temporelles → les gates (forget/input/output) résolvent le vanishing gradient des RNN simples.
- **`_concat_mean_max` sur `dim=1`** : INCOMPATIBLE avec `_mix_pool_cnn` de char_cnn (qui pool sur `dim=2`). Le format LSTM est `[batch, seq_len, hidden]` vs Conv1d `[batch, channels, conv_len]`.
- **Guard -inf** : `max_pool.masked_fill(-inf)` → `torch.where(isinf, 0, max_pool)` — cas limite séquence entièrement PAD.
- **`lstm_dropout=0.0` si `num_layers=1`** : PyTorch lève un warning si dropout > 0 avec une seule couche.
- **Forget gate bias=1.0** : initialisation classique LSTM — favorise la mémorisation en début d'entraînement (Jozefowicz et al. 2015).
- **threshold=0.65 (amazon)** : seuil bas car `(cosine+1)/2` comprime les scores vs sigmoid — un cosine=0.30 donne score=0.65. Calibré depuis `_find_best_threshold` du diagnostic.
- **v4 corrections** : `epochs_triplet` 40→60, `patience_triplet` 10→20 (amazon UNDERFIT — ep★=3, convergence instable).

## 6. MIT mapping

- **MIT L1** : LSTM (Long Short-Term Memory), Gates (input/forget/output/cell), Embedding (`padding_idx=0`), Dropout, Xavier init, Orthogonal init (LSTM recurrent), Early Stopping (patience+min_delta), seed=42.
- **MIT L2** : BPTT (gradient sur toute la séquence), PAD mask (`_concat_mean_max` mask=None guard div0 [R06]), `F.normalize(p=2)` metric learning, Siamese poids partagés (`forward()` hérité, score `(cosine+1)/2`), cross-domain holdout dblp_acm + delta.

## 7. Tests

19 tests (T01→T19) dans `_run_tests()`. Couverture : `ModelError`, `__init__` (vocab_type="char", emb_dim=64, bidirectional=False), `encode()` shape `[batch, 128]`, L2-norme ≈ 1.0, `forward()` score ∈ [0,1], score identiques → élevé, discriminant same > diff, `encode(mask=None)` sans crash, `_concat_mean_max` shape et mean≤max, `nn.LSTM` présent (non GRU), `bidirectional=False`, `reset_parameters(42)` → `_is_fitted=False`, reproductibilité seed=42, `get_model_info()` clés, `from_config()`, `num_layers=2`, forget_gate_bias=1.0, guard -inf (séquence PAD), forget_gate_bias dans les couches LSTM.
