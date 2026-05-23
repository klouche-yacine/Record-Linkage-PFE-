# Fiche Technique — ngram_rnn.py

> Chemin : `models/ngram_rnn.py` · Rôle : encodeur GRU léger (2 layers, unidirectionnel) sur n-grammes · Statut : ✅ FINAL v1.0 (19/19 tests)

## 1. Rôle

`ngram_rnn.py` définit `NgramRNNEncoder` [23/27], variante allégée de `NgramLSTMEncoder` remplaçant le LSTM par un GRU (Gated Recurrent Unit) : 2 gates (reset + update) au lieu de 3 (forget/input/output) + pas de cell state → moins de paramètres, convergence plus rapide, moins sujet à l'overfitting sur petits datasets. `forward()` non overridé. `needs_fit=False`.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `models/base.py`, `core/config.py`, `core/trainer.py`, `core/dataset.py`, `core/tracker.py`, `core/evaluator.py`.
- **Utilisé par :** `core/trainer.py`, `models/__init__.py`, `main.py`. CLI [0-8].

## 3. Déroulé — ce qui se passe

**`encode(ids, mask)`** :
1. `ids` `[batch, max_len_ngram=64]` → `embedding(ids)` → `[batch, 64, 128]` (`padding_idx=0`).
2. `nn.GRU(128, hidden=128, num_layers=2, batch_first=True, bidirectional=False)` → `out` `[batch, 64, 128]`, `h_n`.
3. `_concat_mean_max(out, mask)` (dim=1) → `[batch, 256]`.
4. `proj = Linear(256→128)` + `F.relu` + `dropout`.
5. `F.normalize(proj, p=2, dim=1)` → `[batch, 128]` [R01].

**GRU vs LSTM :**
- `reset gate` : quelle partie de l'état précédent garder pour calculer le candidat.
- `update gate` : combien de l'ancien état conserver (fusion mémoire, remplace forget+input du LSTM).
- Pas de `cell state` séparé → état caché unique `h_t`.

**`forward()`** — NON overridé : `score = (cosine+1)/2`.

## 4. Éléments clés

| Élément | Description |
|---------|-------------|
| `NgramRNNEncoder(SiameseBase)` | `nn.Module.__init__` direct |
| `embedding` | `nn.Embedding(ngram_vocab_size, emb_dim=128, padding_idx=0)` |
| `gru` | `nn.GRU(128, 128, num_layers=2, batch_first=True, bidirectional=False)` |
| `proj` | `Linear(hidden_dim*2=256, hidden_dim=128)` |
| `_concat_mean_max(out, mask)` | dim=1 → `[batch, 256]` (GRU, unidirectionnel) |
| `_init_weights()` | Xavier Uniform (Linear) + Orthogonal (weight_hh) — Pas de forget_gate_bias (GRU n'a pas de cell) |

**Différences vs ngram_lstm :** `nn.GRU` (vs `nn.LSTM`), pas de cell state, pas de forget_gate_bias, 2 gates au lieu de 3, même output format car unidirectionnel.

**Différences vs ngram_bilstm :** `bidirectional=False`, pas de R-Drop, pas de grad_accum, GRU (vs LSTM).

**Thresholds v4 :** restaurants=0.80 · amazon=0.75.

## 5. Points d'attention / pièges

- **GRU pas de forget_gate_bias** : contrairement au LSTM (`forget_gate_bias=1.0`), le GRU n'a pas de gate d'oubli séparé → pas d'initialisation spéciale de bias (Xavier Uniform suffit).
- **`_concat_mean_max` identique à ngram_lstm** : pool sur `dim=1` (seq_len), format `[batch, seq_len, hidden]`. PAS `dim=2` (Conv1d).
- **`h_n` ignoré** : `_concat_mean_max` opère sur `out` (toutes les étapes), pas sur `h_n` (dernier état) — meilleure représentation de la séquence entière.
- **v4 corrections (restaurants collapse)** : `triplet.margin` global 0.5→**0.8** (score_gap=0.03, FP=22, ep★=8 — séparation insuffisante). C'est un changement YAML global (restaurants.yaml), pas per-modèle.
- **Atout GRU** : sur les petits datasets (38 paires test restaurants), le GRU surmonte moins l'overfitting que le LSTM complet — plus robuste en généralisation.

## 6. MIT mapping

- **MIT L1** : GRU (Gated Recurrent Unit — reset gate + update gate), N-grammes (sous-lexical), `nn.Embedding(padding_idx=0)`, Dropout, Xavier/Orthogonal init, Early Stopping, seed=42.
- **MIT L2** : BPTT (gradient sur séquence), PAD mask [R06] `_concat_mean_max`, `F.normalize(p=2)` metric learning, Siamese poids partagés, GRU vs LSTM (convergence speed / capacité), cross-domain holdout + delta.

## 7. Tests

19 tests (T01→T19). Couverture : `ModelError`, `__init__` (vocab_type="ngram", emb_dim=128), `encode()` shape, L2-norme, `forward()` ∈ [0,1], identiques → élevé, discriminant, `encode(mask=None)`, `_concat_mean_max` shape, `nn.GRU` présent (pas LSTM), `bidirectional=False`, `reset_parameters(42)`, reproductibilité, `get_model_info()`, `from_config()`, `num_layers=2`, pas de forget_gate_bias (GRU), guard -inf, vocab_type="ngram".
