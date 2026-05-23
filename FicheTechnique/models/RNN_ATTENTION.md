# Fiche Technique — rnn_attention.py

> Chemin : `models/rnn_attention.py` · Rôle : encodeur BiGRU + self-attention (MultiheadAttention) + Hard Negative Mining sur n-grammes · Statut : ✅ FINAL v1.0 (19/19 tests)

## 1. Rôle

`rnn_attention.py` définit `RNNAttentionEncoder` [24/27] : BiGRU bidirectionnel dont les sorties sont pondérées par un mécanisme de self-attention (MultiheadAttention, Q=K=V). Chaque token reçoit un poids d'attention appris en fonction de TOUS les autres tokens — représentation contextuelle globale de la séquence. Inclut Hard Negative Mining (HNM) via `hnm_loss()`. Plus expressif que `NgramBiLSTM` (attention ajoutée) mais différent de `CharTransformer` (GRU en entrée vs Transformer pur). `forward()` non overridé. `needs_fit=False`.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `models/base.py`, `core/config.py`, `core/trainer.py`, `core/dataset.py`, `core/tracker.py`, `core/evaluator.py`.
- **Utilisé par :** `core/trainer.py` (HNM via `hnm_loss()`), `models/__init__.py`, `main.py`. CLI [0-8].

## 3. Déroulé — ce qui se passe

**`encode(ids, mask)`** :
1. `ids` `[batch, max_len_ngram]` → `embedding(ids)` → `[batch, seq_len, 128]` (`padding_idx=0`).
2. `nn.GRU(128, hidden=128, num_layers=2, batch_first=True, bidirectional=True)` → `gru_out` `[batch, seq_len, 256=128×2]`.
3. **MultiheadAttention (self-attention)** : `Q=K=V=gru_out`, `num_heads=4`, `embed_dim=256`.
   - `key_padding_mask` : `mask==0` → tokens PAD ignorés dans le calcul d'attention [R06].
   - `attn_out` `[batch, seq_len, 256]` (même shape que gru_out).
   - Résidu : `attn_out = attn_out + gru_out` + `LayerNorm(attn_dim=256)`.
4. `_mean_pool(attn_out, mask)` (dim=1, SiameseBase helper) → `[batch, 256]`.
5. `proj = Linear(256→128)` + `F.relu` + `dropout`.
6. `F.normalize(proj, p=2, dim=1)` → `[batch, 128]` [R01].

**Hard Negative Mining via `hnm_loss(anchors, positives, negatives)`** :
- Pour chaque ancre, sélectionne le négatif le plus difficile (cosine similarity max parmi les négatifs du batch).
- Evite le mode "easy negative collapse" des triplets aléatoires.
- Méthode séparée (pas dans `forward()`) [R02].

**`forward()`** — NON overridé : `score = (cosine+1)/2`.

## 4. Éléments clés

| Élément | Description |
|---------|-------------|
| `RNNAttentionEncoder(SiameseBase)` | `nn.Module.__init__` direct |
| `embedding` | `nn.Embedding(ngram_vocab_size, emb_dim=128, padding_idx=0)` |
| `gru` | `nn.GRU(128, 128, num_layers=2, batch_first=True, bidirectional=True)` |
| `attention` | `nn.MultiheadAttention(embed_dim=256, num_heads=4, batch_first=True)` |
| `attn_norm` | `nn.LayerNorm(256)` — post-attention (add & norm) |
| `proj` | `Linear(attn_dim=256, hidden=128)` |
| `hnm_loss(anchors, positives, negatives)` | Hard Negative Mining — triplet hardest neg |
| `key_padding_mask` | `(mask==0)` booléen — PAD ignoré dans attention |
| `_mean_pool(attn_out, mask)` | pool SiameseBase sur dim=1 (seq_len) |

**Différences vs ngram_bilstm :** GRU (vs LSTM), MultiheadAttention ajoutée, HNM, mean_pool (vs concat_mean_max) — l'attention fournit déjà la pondération donc concat max/mean est redondant.

**Différences vs char_transformer :** architecture hybride GRU+attention (vs Transformer pur), pas de CLS token, pas de PE sinusoïdale, vocab ngram (vs char).

**Thresholds v4 :** restaurants=0.85 · amazon=0.70.

## 5. Points d'attention / pièges

- **key_padding_mask boolean inversé** : `key_padding_mask = (mask == 0)` — PyTorch MHA attend `True` = ignoré (PAD), `False` = actif (token réel). Inversion fréquente source de bug.
- **`attn_dim = hidden_dim × 2`** : BiGRU output est `hidden×2=256` — MultiheadAttention opère en 256, pas en 128. `num_heads=4` → `head_dim=64`. Si `hidden_dim × 2` n'est pas divisible par `num_heads` → `ModelError`.
- **Résidu post-attention** : `attn_out = attn_out + gru_out` (add & norm style Transformer) → stable et rapide à converger.
- **`_mean_pool` (pas `_concat_mean_max`)** : l'attention pondère déjà chaque token — faire un max pooling supplémentaire écraserait les nuances apprises. Mean pool suffit.
- **HNM start epoch** : dans le YAML, `hard_negative_mining.mining_start_epoch` évite le mining au tout début (embeddings non calibrés → tous les négatifs sont "durs" par hasard).
- **v4 corrections (amazon UNDERFIT)** : `epochs_bce` 60→**100**, `patience_bce` 30→**40** (ep★=5, composite < cible 0.75).

## 6. MIT mapping

- **MIT L1** : BiGRU (bidirectionnel, reset/update gates), N-grammes, `nn.Embedding(padding_idx=0)`, MultiheadAttention (QKV — MIT L1 attention mécanism), LayerNorm, Dropout, Xavier/Orthogonal init, Early Stopping.
- **MIT L2** : Self-Attention (Q=K=V) — pondération contextuelle globale apprise, `key_padding_mask` — PAD ignoré dans attention [R06], Hard Negative Mining (HNM) — triplet semi-hard, BPTT (BiGRU), `F.normalize(p=2)`, Siamese poids partagés, cross-domain holdout + delta.

## 7. Tests

19 tests (T01→T19). Couverture : `ModelError`, `__init__` (vocab_type="ngram", num_heads=4, attn_dim=256), `encode()` shape, L2-norme, `forward()` ∈ [0,1], identiques → élevé, discriminant, `encode(mask=None)`, `_mean_pool` shape, `nn.MultiheadAttention` présent, `bidirectional=True` dans gru, `key_padding_mask` inversé correct, `attn_norm` LayerNorm, HNM `hnm_loss()` ≥ 0, `reset_parameters(42)`, reproductibilité, `get_model_info()`, `from_config()`, `num_heads % embed_dim == 0`.
