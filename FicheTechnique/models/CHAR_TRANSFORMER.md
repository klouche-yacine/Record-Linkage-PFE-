# Fiche Technique — char_transformer.py

> Chemin : `models/char_transformer.py` · Rôle : encodeur Transformer (Pre-LN) + PE sinusoïdale + CLS pooling + HNM sur caractères · Statut : ✅ FINAL v1.0 (20/20 tests)

## 1. Rôle

`char_transformer.py` définit `CharTransformerEncoder` [25/27], le modèle le plus expressif du projet (★★★★★). Architecture : `SinusoidalPositionalEncoding` + `TransformerEncoder` (Pre-LN, `norm_first=True`) + CLS token pooling (BERT-style) + HNM. Contrairement aux RNN, le Transformer calcule l'attention entre TOUS les tokens en parallèle — aucun biais de récence. BOS=2/EOS=3 délimitent la séquence. `emb_dim=hidden_dim=128` (unique dans le projet). `forward()` non overridé. `needs_fit=False`.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `models/base.py`, `core/config.py`, `core/trainer.py`, `core/dataset.py`, `core/tracker.py`, `core/evaluator.py`. Importe `math` pour la PE.
- **Utilisé par :** `core/trainer.py` (HNM via `hnm_loss()`), `models/__init__.py`, `main.py`. CLI [0-8].

## 3. Déroulé — ce qui se passe

**`SinusoidalPositionalEncoding.__init__`** :
- `PE(pos, 2i) = sin(pos / 10000^(2i/d_model))` ; `PE(pos, 2i+1) = cos(...)`.
- `register_buffer("pe", ...)` — fixe, pas de paramètre appris, généralisable à des longueurs non vues.
- `max_len = max_len_char + 4` (CLS + buffer + BOS/EOS).

**`encode(ids, mask)`** :
1. `ids` `[batch, max_len_char]` → `embedding(ids)` → `[batch, seq_len, 128]` (`padding_idx=0`).
2. `pe.forward(x)` : `x = x + pe[:, :seq_len, :]` + dropout.
3. **CLS token** : `cls_tokens` `[batch, 1, 128]` (learnable `nn.Parameter`) → `cat([cls, x], dim=1)` → `[batch, 1+seq_len, 128]`.
4. **PAD mask** : `src_key_padding_mask` `[batch, 1+seq_len]` booléen — `True` = ignoré. Position 0 (CLS) toujours active (False).
5. `TransformerEncoder` (num_layers=2, num_heads=4, dim_ff=256, `norm_first=True`) → `[batch, 1+seq_len, 128]`.
6. **CLS pooling** : `out[:, 0, :]` → `[batch, 128]` (état du token CLS = représentation globale).
7. `proj = Linear(128→128)` + `F.relu` + `dropout`.
8. `F.normalize(proj, p=2, dim=1)` → `[batch, 128]` [R01].

**Hard Negative Mining `hnm_loss(anchors, positives, negatives)`** :
- Identique à `rnn_attention` — triplet avec hardest negative intra-batch.

**`forward()`** — NON overridé : `score = (cosine+1)/2`.

## 4. Éléments clés

| Élément | Description |
|---------|-------------|
| `SinusoidalPositionalEncoding` | Module séparé — PE fixe, `register_buffer("pe")` |
| `CharTransformerEncoder(SiameseBase)` | `nn.Module.__init__` direct |
| `embedding` | `nn.Embedding(char_vocab_size, emb_dim=128, padding_idx=0)` |
| `pe` | `SinusoidalPositionalEncoding(d_model=128, max_len=max_len+4)` |
| `cls_token` | `nn.Parameter(torch.zeros(1, 1, 128))` — learnable, initialisé Xavier |
| `transformer` | `nn.TransformerEncoder(layer, num_layers=2)` — `norm_first=True` (Pre-LN) |
| `transformer_layer` | `nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_ff=256, norm_first=True)` |
| `proj` | `Linear(128, 128)` — projection finale (espace Siamese) |
| `hnm_loss(anchors, positives, negatives)` | Hard Negative Mining triplet |
| `PAD_IDX=0, UNK_IDX=1, BOS_IDX=2, EOS_IDX=3` | constantes module-level — ordre FIXE |

**Unique dans le projet :** `emb_dim=hidden_dim=128` — le Transformer opère dans un espace unifié depuis l'embedding jusqu'à la sortie, sans changement de dimension. Toute modification doit respecter `emb_dim % num_heads == 0`.

**Thresholds v4 :** restaurants=0.85 · amazon=0.75.

## 5. Points d'attention / pièges

- **`emb_dim % num_heads == 0` OBLIGATOIRE** : `ModelError` levée à l'init si `128 % num_heads ≠ 0`. Seuls `num_heads ∈ {1, 2, 4, 8}` sont valides.
- **`norm_first=True` (Pre-LN)** : normalisation AVANT l'attention et le feedforward (vs Post-LN standard). Entraînement plus stable, gradient moins susceptible d'exploser.
- **CLS token masqué à False** : `src_key_padding_mask[:, 0] = False` même si `mask[:, 0] = 0` — le CLS DOIT recevoir toute l'attention pour agréger la séquence entière.
- **BOS/EOS** : le préprocesseur les insère si `use_bos_eos=True` (YAML) → `+2` tokens de délimitation → `max_len+4` dans PE. Ordre immuable : PAD=0, UNK=1, BOS=2, EOS=3.
- **`register_buffer` PE** : sauvegardé dans `state_dict` mais pas un `nn.Parameter` → ne reçoit pas de gradient, pas dans `optimizer.param_groups`. Se déplace avec `model.to(device)`.
- **v4 corrections (restaurants collapse)** : `contrastive.margin` global 1.2→**2.0** (score_gap=0.03, FP=22).
- **v4 corrections (amazon UNDERFIT)** : `epochs_contrastive` 50→**80**, `patience` 20→**30** (ep★=4).

## 6. MIT mapping

- **MIT L1** : Transformer (MultiheadAttention QKV, num_heads=4), PE sinusoïdale (Vaswani 2017), CLS token (BERT-style), `nn.Embedding(padding_idx=0)`, Pre-LN, Dropout, Xavier init, Early Stopping, seed=42, BOS/EOS.
- **MIT L2** : Self-Attention (attention globale, pas de biais de récence), `src_key_padding_mask` [R06] (PAD ignoré dans attention), Hard Negative Mining (HNM), BOS/EOS délimiteurs, `F.normalize(p=2)` metric learning, Siamese poids partagés, cross-domain holdout + delta, `register_buffer` (PE généralisable).

## 7. Tests

20 tests (T01→T20). Couverture : `ModelError` (emb_dim%num_heads), `__init__` (vocab_type="char", emb_dim=128=hidden_dim, BOS/EOS constantes), `SinusoidalPositionalEncoding` shape et valeurs sin/cos, `register_buffer` PE non-paramètre, `cls_token` nn.Parameter, `encode()` shape, L2-norme, `forward()` ∈ [0,1], identiques → élevé, discriminant, `encode(mask=None)`, CLS mask toujours False, `src_key_padding_mask` inversé correct, `norm_first=True`, HNM `hnm_loss()` ≥ 0, `reset_parameters(42)`, reproductibilité, `get_model_info()`, `from_config()`, PAD/UNK/BOS/EOS ordre FIXE.
