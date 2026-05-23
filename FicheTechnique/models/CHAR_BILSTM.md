# Fiche Technique — char_bilstm.py

> Chemin : `models/char_bilstm.py` · Rôle : encodeur BiLSTM bidirectionnel sur caractères + R-Drop + gradient accumulation · Statut : ✅ FINAL v1.0 (19/19 tests)

## 1. Rôle

`char_bilstm.py` définit `CharBiLSTMEncoder` [21/27], extension de `CharLSTMEncoder` avec bidirectionnalité (contexte gauche+droite simultané), R-Drop (régularisation KL entre deux passes dropout, α=0.1) et gradient accumulation ×4 (simule un batch effectif 4× plus grand sur CPU). Architecture la plus expressive de la famille char-séquentielle. `forward()` non overridé (score `(cosine+1)/2`). `needs_fit=False`.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `models/base.py`, `core/config.py`, `core/trainer.py`, `core/dataset.py`, `core/tracker.py`, `core/evaluator.py`.
- **Utilisé par :** `core/trainer.py` (gère R-Drop via `rdrop_loss()` et grad_accum via `_apply_rdrop`/`_apply_grad_accum`), `models/__init__.py`, `main.py`. CLI [0-8].

## 3. Déroulé — ce qui se passe

**`encode(ids, mask)`** — pipeline :
1. `ids` `[batch, max_len_char=128]` → `embedding(ids)` → `[batch, 128, 64]` (`padding_idx=0`).
2. `nn.LSTM(64, 128, num_layers=2, batch_first=True, bidirectional=True)` → `out` `[batch, 128, 256=128×2]`.
3. `_concat_mean_max(out, mask)` (dim=1) → `[batch, 512=128×4]` (BiLSTM double → concat 4 vecteurs de 128).
4. `proj = Linear(512→128)` + `F.relu` + `dropout` → `[batch, 128]`.
5. `F.normalize(proj, p=2, dim=1)` → `[batch, 128]` [R01].

**R-Drop (MIT L2)** — appelé par `trainer._apply_rdrop` pendant l'entraînement :
- `emb1 = encode(ids, mask)` (dropout actif).
- `emb2 = encode(ids, mask)` (dropout actif, tirage différent).
- `r_loss = rdrop_alpha × (KL(emb1||emb2) + KL(emb2||emb1)) / 2` pénalité de cohérence.
- Total loss = task_loss + r_loss.

**Gradient Accumulation ×4** — `grad_accumulation_steps=4` lu du YAML. Le trainer accumule les gradients sur 4 micro-batches avant `optimizer.step()`.

**`forward()`** — NON overridé [R02] : `score = (cosine+1)/2`.

## 4. Éléments clés

| Élément | Description |
|---------|-------------|
| `CharBiLSTMEncoder(SiameseBase)` | `nn.Module.__init__` direct |
| `embedding` | `nn.Embedding(char_vocab_size, emb_dim=64, padding_idx=0)` |
| `lstm` | `nn.LSTM(64, 128, num_layers=2, batch_first=True, bidirectional=True)` |
| `proj` | `Linear(hidden_dim*4=512, hidden_dim=128)` — BiLSTM double concat |
| `rdrop_alpha` | 0.1 — KL symétrique entre deux passes dropout |
| `_concat_mean_max(out, mask)` | dim=1 → `[batch, hidden×4=512]` (BiLSTM format) |
| `rdrop_loss(emb1, emb2)` | KL symétrique pénalité de cohérence |
| `_init_weights()` | Xavier Uniform + Orthogonal (weight_hh_l* pour all layers) |

**Différences vs char_lstm :** `bidirectional=True` → output `hidden×2`, `_concat_mean_max` → `[batch, hidden×4]`, `proj=Linear(hidden×4, hidden)`, R-Drop α=0.1, grad_accum×4.

**Thresholds v4 :** restaurants=0.85 · amazon=0.70.

## 5. Points d'attention / pièges

- **BiLSTM output `hidden×2`** : `out` `[batch, seq_len, 256]` (forward+backward concaténés). `_concat_mean_max` → `[batch, 512=256×2]`. `proj = Linear(512, 128)` (vs 256→128 pour char_lstm unidirectionnel).
- **R-Drop vs inference** : R-Drop actif uniquement en mode `model.train()` (deux passes avec dropout). En `model.eval()`, les deux passes donnent le même résultat → pas utilisé (mode single-pass standard).
- **grad_accum ≠ grad_clip** : grad_accum accumule avant le step ; gradient_clip est appliqué APRÈS accumulation mais AVANT le step → ordre : accumulate → clip → step → zero_grad.
- **v4 corrections (amazon OVERFIT)** : `dropout` 0.25→**0.35**, `weight_decay` 1e-5→**5e-5** — gap_tv focal +0.30.
- **v4 corrections (amazon UNDERFIT contrastive)** : `epochs_contrastive` 50→**80**, `patience` 20→**30** — ep★=4.
- **R-Drop leakage interdit** : les deux passes doivent utiliser le MÊME batch (pas deux batches différents) → cohérence des représentations du MÊME input sous dropout stochastique.

## 6. MIT mapping

- **MIT L1** : BiLSTM (bidirectionnel, gates forward+backward), `nn.Embedding(padding_idx=0)`, Dropout, Xavier/Orthogonal init, Early Stopping, seed=42, Overfitting gap.
- **MIT L2** : BPTT bidirectionnel (contexte gauche+droite), R-Drop KL symétrique (régularisation MIT L2), Gradient Accumulation ×4 (batch effectif augmenté), PAD mask [R06] `_concat_mean_max`, `F.normalize(p=2)` metric learning, Siamese poids partagés, cross-domain holdout + delta.

## 7. Tests

19 tests (T01→T19). Couverture : `ModelError`, `__init__` (vocab_type="char", emb_dim=64, bidirectional=True), `encode()` shape `[batch, 128]`, L2-norme, `forward()` ∈ [0,1], identiques → élevé, discriminant, `encode(mask=None)`, `_concat_mean_max` shape `[batch, 512]`, `bidirectional=True` dans lstm, `reset_parameters(42)`, reproductibilité seed, `get_model_info()`, `from_config()`, R-Drop `rdrop_loss()` ∈ [0,+inf], R-Drop KL symétrique (loss(a,b)≈loss(b,a)), `rdrop_alpha` lu config, grad_accum attribut présent, forget_gate_bias=1.0.
