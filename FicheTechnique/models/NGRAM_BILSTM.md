# Fiche Technique — ngram_bilstm.py

> Chemin : `models/ngram_bilstm.py` · Rôle : encodeur BiLSTM bidirectionnel sur n-grammes + R-Drop + gradient accumulation · Statut : ✅ FINAL v1.0 (19/19 tests)

## 1. Rôle

`ngram_bilstm.py` définit `NgramBiLSTMEncoder` [22/27], clone de `CharBiLSTMEncoder` avec vocabulaire n-grammes et `emb_dim=128`. Combine la richesse des trigrammes (morphèmes, robustesse typos) avec la puissance du BiLSTM bidirectionnel, R-Drop α=0.1 et gradient accumulation ×4. `forward()` non overridé. `needs_fit=False`.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `models/base.py`, `core/config.py`, `core/trainer.py`, `core/dataset.py`, `core/tracker.py`, `core/evaluator.py`.
- **Utilisé par :** `core/trainer.py`, `models/__init__.py`, `main.py`. CLI [0-8].

## 3. Déroulé — ce qui se passe

**`encode(ids, mask)`** :
1. `ids` `[batch, max_len_ngram=64]` → `embedding(ids)` → `[batch, 64, 128]` (`padding_idx=0`).
2. `nn.LSTM(128, 128, num_layers=2, batch_first=True, bidirectional=True)` → `out` `[batch, 64, 256]`.
3. `_concat_mean_max(out, mask)` → `[batch, 512=128×4]`.
4. `proj = Linear(512→128)` + `F.relu` + `dropout` → `[batch, 128]`.
5. `F.normalize(proj, p=2, dim=1)` → `[batch, 128]` [R01].

**R-Drop** : identique à char_bilstm — deux passes encode() avec dropout → KL symétrique, α=0.1.

**`forward()`** — NON overridé : `score = (cosine+1)/2`.

## 4. Éléments clés

| Élément | Description |
|---------|-------------|
| `NgramBiLSTMEncoder(SiameseBase)` | `nn.Module.__init__` direct |
| `embedding` | `nn.Embedding(ngram_vocab_size, emb_dim=128, padding_idx=0)` |
| `lstm` | `nn.LSTM(128, 128, num_layers=2, batch_first=True, bidirectional=True)` |
| `proj` | `Linear(hidden_dim*4=512, hidden_dim=128)` |
| `rdrop_alpha` | 0.1 — KL symétrique (identique à char_bilstm) |
| `_concat_mean_max(out, mask)` | dim=1 → `[batch, 512]` (BiLSTM ngram) |
| `rdrop_loss(emb1, emb2)` | KL symétrique |

**Différences vs char_bilstm :** `vocab_type="ngram"`, `emb_dim=128` (vs 64), `input_size=128` LSTM, `max_len_ngram=64` (vs 128).

**Différences vs ngram_lstm :** `bidirectional=True`, R-Drop, grad_accum, `proj=Linear(512,128)` (vs `Linear(256,128)`).

**Thresholds v4 :** restaurants=0.75 · amazon=0.75.

## 5. Points d'attention / pièges

- **Clone char_bilstm** : même architecture, seuls vocab_type et emb_dim changent.
- **`input_size=128` dans LSTM** : contrairement à char_bilstm (`input_size=64`), l'embedding ngram est directement en 128 — pas de bottleneck à l'entrée du LSTM.
- **`out` `[batch, 64, 256]`** (seq_len=64 vs 128 pour char, hidden×2=256) : `_concat_mean_max` → `[batch, 512]` comme char_bilstm malgré la séquence deux fois plus courte.
- **HNM activé (v4)** : `hard_negative_mining: true`, `mining_start_epoch: 5` (restaurants, bce/focal UNDERFIT avec sous-prédiction FN=6). Les hard negatives sont générés après `mining_start_epoch` pour stabiliser l'entraînement.
- **Pas de température** : score = (cosine+1)/2, threshold YAML per-modèle 0.75 utilisé par Evaluator.

## 6. MIT mapping

- **MIT L1** : N-grammes (trigrammes char — morphèmes + robustesse typos), BiLSTM bidirectionnel, Dropout, Xavier/Orthogonal init, Early Stopping, seed=42.
- **MIT L2** : BPTT bidirectionnel, R-Drop KL symétrique, Gradient Accumulation ×4, PAD mask [R06], `F.normalize(p=2)`, Siamese poids partagés, Hard Negative Mining (HNM), cross-domain holdout + delta.

## 7. Tests

19 tests (T01→T19). Couverture identique à char_bilstm avec : vocab_type="ngram", emb_dim=128, bidirectional=True, `_concat_mean_max` → `[batch, 512]`, R-Drop KL ≥ 0, rdrop_alpha, `reset_parameters(42)`, reproductibilité, `get_model_info()`, `from_config()`, HNM activable.
