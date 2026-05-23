# Fiche Technique — char_cnn.py

> Chemin : `models/char_cnn.py` · Rôle : encodeur CNN multi-kernel sur embeddings de caractères · Statut : ✅ FINAL v1.0 (15/15 tests)

## 1. Rôle

`char_cnn.py` définit `CharCNNEncoder`, premier encodeur neuronal discret du projet [17/27] après la baseline TF-IDF. Il encode une séquence de caractères via un embedding appris, puis des convolutions 1D multi-kernel (tailles [2,3,4,5] → bi/tri/tétra/penta-grammes), un mix pooling (max+mean), une concaténation et une projection résiduelle vers l'espace siamois. `forward()` est overridé avec temperature scaling pour calibrer le score autour du threshold per-modèle (v4 : 0.70 restaurants & amazon). `needs_fit=False` — pas de fit préalable.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `models/base.py` (`SiameseBase`, `ModelError`), `core/config.py` (`Config`), `core/trainer.py` (`Trainer`), `core/dataset.py`, `core/tracker.py`, `core/evaluator.py`.
- **Utilisé par :** `core/trainer.py`, `models/__init__.py`, `main.py` via `build_model()` / `run_char_cnn()`. Le fichier embarque aussi un CLI interactif (`main_menu`) avec 7 options (tests, entraînements, holdout, Optuna).

## 3. Déroulé — ce qui se passe

**`encode(ids, mask)`** — pipeline étape par étape :
1. `ids` `[batch, 128]` LongTensor → `embedding(ids)` → `[batch, 128, emb_dim=64]` (`padding_idx=0` → embed(PAD)=0).
2. `permute(0,2,1)` → `[batch, 64, 128]` (format Conv1d `[batch, in_channels, seq_len]`).
3. Pour chaque kernel `k ∈ [2,3,4,5]` :
   - `conv(x)` → `[batch, num_kernels=64, 128-k+1]`.
   - `_mix_pool_cnn` (max + mean sur `dim=2`) → `[batch, 128]` (= `num_kernels×2`).
   - `bn_k` (BatchNorm1d per-Conv) → `[batch, 128]`.
   - `F.relu` → ordre Conv → pool → BN → ReLU.
4. `cat(4 kernels, dim=1)` → `[batch, concat_dim=512]` (= `64×2×4`).
5. `bn` (BatchNorm1d global) → `[batch, 512]`.
6. `proj = Linear(512→128)` ; si `use_residual` : `proj += skip(out)` (`skip` Linear 512→128, bias=False).
7. `F.relu` → `dropout` → guard NaN/Inf (`nan_to_num`).
8. `F.normalize(proj, p=2, dim=1)` → `[batch, 128]` sur hypersphère unité.

**`forward(ids_a, mask_a, ids_b, mask_b)`** — overridé :
1. `emb_a = encode(...)`, `emb_b = encode(...)` — poids partagés.
2. `cosine = F.cosine_similarity(emb_a, emb_b)` ∈ [-1,1].
3. `t = temperature.clamp(0.1, 5.0)`.
4. `score = sigmoid(t × cosine)` ∈ (0,1).

## 4. Éléments clés

| Élément | Description |
|---------|-------------|
| `CharCNNEncoder(SiameseBase)` | `nn.Module.__init__` direct (compat dict brut tests) |
| `embedding` | `nn.Embedding(vocab_size, emb_dim=64, padding_idx=0)` |
| `convs` | `nn.ModuleList` de 4 `Conv1d(emb_dim, num_kernels=64, k)` — `kernel_sizes=[2,3,4,5]` |
| `conv_bns` | `nn.ModuleList` de `BatchNorm1d(num_kernels×2)` — un BN per-Conv (S8) |
| `bn` | `BatchNorm1d(concat_dim=512)` — BN global après concat |
| `proj` / `skip` | `Linear(512→128)` + skip résiduel `Linear(512→128, bias=False)` si `use_residual` |
| `temperature` | `nn.Parameter`, init `temperature_init` (YAML, défaut 2.0), clamp [0.1,5.0] |
| `_mix_pool_cnn(x)` | max+mean sur `dim=2` (conv_len) → `[batch, num_kernels×2]` |
| `_init_weights()` | Kaiming Normal (`fan_out`, `relu`) pour Conv1d ; Xavier Normal pour Linear ; BN weight=1 bias=0 |
| `reset_parameters(42)` | reset cohérent avec `_init_weights` + temperature → `_temperature_init` |
| `get_model_info()` | 17 clés (8 SiameseBase + `num_kernels`, `kernel_sizes`, `use_residual`, `concat_dim`, `vocab_size`, `temperature_init/current`, `mit_l1/l2`) |
| CLI | `main_menu` 7 options, `_run_tests`, `_run_training`, `_run_holdout`, `_run_optuna_and_tuned` |

## 5. Points d'attention / pièges

- **Contrat `SiameseBase`** : `encode()` termine bien par `F.normalize(p=2, dim=1)` [R01] ; `padding_idx=0` dans l'embedding [R04] ; `reset_parameters(42)` reproductible.
- **`forward()` overridé** : exception légitime à [R02] pour le temperature scaling — calibre le score autour du threshold per-modèle (v4 : **0.70** restaurants & amazon, `cosine_min = ln(4)/t` avec t appris).
- **Per-Conv BatchNorm (S8)** : ajout d'un BN par kernel APRÈS pooling (ordre ResNet Conv→pool→BN→ReLU) — `conv_bns[k].num_features = num_kernels×2` car le mix pool double la dimension. Complète le BN global → normalisation à 2 niveaux.
- **`temperature.clamp(0.1, 5.0)`** : aligné sur `tfidf.py` (S8, anciennement max=10) — empêche saturation/effondrement du gradient.
- **Pooling sur `dim=2`** : `_mix_pool_cnn` pool sur `conv_len`, PAS sur `dim=1` — les helpers `_max_pool`/`_mean_pool` de `SiameseBase` (format `[batch, seq_len, hidden]`) sont incompatibles avec la sortie Conv1d.
- **Mask non utilisé explicitement** : `padding_idx=0` gère les PAD (embed PAD = vecteur nul) ; `encode(mask=None)` accepté sans crash.
- **Guard NaN/Inf** : `nan_to_num` appliqué avant la L2-norme.
- Pas de padding dans Conv1d : `seq_len=128`, `k≤5` → `conv_len ≥ 124 > 0`, valide.

## 6. MIT mapping

- **MIT L1** : CNN (Conv1d multi-kernel — features n-grammes), `nn.Embedding(padding_idx=0)`, BatchNorm1d (per-Conv + global), ReLU, Mix Pooling (max+mean), Skip Connection (`use_residual` — gradient stable), Kaiming Normal init (He 2015, optimal ReLU), Temperature Scaling (calibration apprise), Early Stopping, reproductibilité `seed=42`.
- **MIT L2** : Embedding `padding_idx=0` (gradient nul sur PAD), `F.normalize(p=2)` metric learning hypersphère, Siamese poids partagés (`forward` hérité dans l'esprit de `SiameseBase`), cross-domain holdout dblp_acm + delta généralisation.

## 7. Tests

15 tests (T01→T15) dans `_run_tests()`, validés avant tout entraînement (Phase C). Couverture : `ModelError` (T01), `__init__` (`needs_fit=False`, `vocab_size`, `temperature` nn.Parameter) (T02), `encode()` shape `[batch, hidden]` (T03), `encode()` L2-norme ≈ 1.0 (T04), `forward()` score ∈ [0,1] (T05), identiques → score ≥ 0.85 (T06), discriminant same > diff (T07), `encode(mask=None)` sans crash (T08), `_mix_pool_cnn` dim et max≥mean (T09), per-Conv BN + BN global présents (T10), `nn.ModuleList` de Conv1d (T11), `use_residual` → skip Linear / `False` → skip None (T12), `reset_parameters(42)` → `_is_fitted=False` + temperature reset (T13), reproductibilité `seed=42` sur Conv1d (T14), `get_model_info()` 17 clés + `from_config()` (T15).
