# Session 1 — Résumé Complet

**Date :** Mardi 05 Mai 2026 → Mercredi 06 Mai 2026
**Projet :** Record Linkage / Entity Resolution — Master Thesis
**Objectif :** Construire le pipeline complet [27 fichiers]
**État :** 6/27 fichiers FINAUX — 7ème en cours

---

## Environnement Technique

| Élément | Version |
|---|---|
| Python | 3.11.9 |
| PyTorch | 2.11.0 (CPU) |
| MLflow | 3.12.0 |
| Optuna | 4.8.0 |
| scikit-learn | 1.8.0 |
| pandas | 2.3.3 |
| jellyfish | 1.2.1 |
| notebook | 7.5.6 |

**Packages à installer :**

```bash
pip install pyyaml numpy matplotlib seaborn tqdm phonetics colorama
```

> **Note Python :** 3.14 trop récent → 3.11.9 recommandé pour stabilité MLflow stable + PyTorch wheels + Stack Overflow.

---

## Structure Projet

```
project/
├── config/
│   ├── restaurants.yaml       ✅ [1/27] v2.1 FINAL
│   ├── amazon_google.yaml     ✅ [2/27] v2.1 FINAL
│   ├── dblp_acm.yaml          ✅ [3/27] v2.1 FINAL
│   └── generate_configs.py    ✅ [4/27] FINAL
├── core/
│   ├── config.py              ✅ [5/27] v1.2 FINAL
│   ├── preprocessor.py        ✅ [6/27] v1.2 FINAL
│   ├── dataset.py             🔄 [7/27] EN COURS
│   ├── losses.py              ⏳ [8/27]
│   ├── trainer.py             ⏳ [9/27]
│   ├── evaluator.py           ⏳ [10/27]
│   └── tracker.py             ⏳ [11/27]
├── models/
│   ├── tfidf.py               ⏳ [12/27]
│   ├── char_cnn.py            ⏳ [13/27]
│   ├── ngram_cnn.py           ⏳ [14/27]
│   ├── char_lstm.py           ⏳ [15/27]
│   ├── ngram_lstm.py          ⏳ [16/27]
│   ├── char_bilstm.py         ⏳ [17/27]
│   ├── ngram_bilstm.py        ⏳ [18/27]
│   ├── ngram_rnn.py           ⏳ [19/27]
│   ├── rnn_attention.py       ⏳ [20/27]
│   ├── char_transformer.py    ⏳ [21/27]
│   └── char_phonetic.py       ⏳ [22/27]
├── viz/
│   └── plots.py               ⏳ [23/27]
├── notebooks/
│   └── results_analysis.ipynb ⏳ [24/27]
├── tests/
│   ├── test_core.py           ⏳ [25/27]
│   ├── test_models.py         ⏳ [26/27]
│   └── test_pipeline.py       ⏳ [27/27]
├── data/
│   ├── restaurants/
│   ├── amazon_google/
│   └── dblp_acm/
└── results/
    ├── restaurants/
    │   ├── normal/
    │   └── tuned/
    ├── amazon_google/
    │   ├── normal/
    │   └── tuned/
    └── dblp_acm/
        └── normal/
```

---

## Datasets

### Restaurants

- **Source :** 1 CSV `data/restaurants/restaurants.csv`
- **Colonnes texte :** `[name, address, city, phone, category]`
- **Label :** `cluster`
- **Records :** ~900
- **Split :** 70% train / 15% val / 15% test
- **pos_neg_ratio :** 1.0 (équilibré)
- **semi_hard_sampling.field :** `category`
- **Focal :** alpha=0.75, gamma=1.0

### Amazon Google

- **Source :** 3 CSV (Amazon.csv + Google.csv + mapping.csv)
- **Colonnes texte :** `[name, description, manufacturer, price]`
- **Label :** mapping (idAmazon → idGoogle)
- **Records :** ~4589
- **Split :** 70% / 15% / 15%
- **pos_neg_ratio :** 2.0 (déséquilibré)
- **semi_hard_sampling.field :** `manufacturer`
- **Focal :** alpha=0.85, gamma=2.0

### DBLP-ACM

- **Source :** 1 CSV `data/dblp_acm/dataset.csv`
- **Colonnes texte :** `[title, authors, venue, year]`
- **Label :** cluster
- **Split :** 0% / 0% / 100% (holdout total)
- **pos_neg_ratio :** null
- **semi_hard_sampling :** disabled
- **cross_dataset :** vocab chargé depuis results/amazon_google/cache/
- **Focal :** alpha=0.80, gamma=1.5
- **Rôle :** mesure généralisation cross-domain → argument jury

---

## Modèles (11)

| # | Fichier | MIT | Spécificités |
|---|---|---|---|
| 1 | tfidf.py | L1 | Baseline, char_wb, ngram[2,4] |
| 2 | char_cnn.py | L1+L2 | Conv1D, mix_pool, use_residual=true |
| 3 | ngram_cnn.py | L1+L2 | idem + vocab ngram |
| 4 | char_lstm.py | L2 | BPTT, PAD mask, CosineAnnealing |
| 5 | ngram_lstm.py | L2 | idem + vocab ngram |
| 6 | char_bilstm.py | L2 | BiLSTM, R-Drop α=0.1, grad_accum×4 |
| 7 | ngram_bilstm.py | L2 | idem + vocab ngram |
| 8 | ngram_rnn.py | L2 | GRU, variant léger, num_layers=2 |
| 9 | rnn_attention.py | L2 | BiLSTM + Self-Attention, HNM, num_heads=4 |
| 10 | char_transformer.py | L2 | Multi-Head, BOS/EOS, HNM, dim_feedforward=256 |
| 11 | char_phonetic.py | L1 | Soundex + Metaphone |

---

## Fichiers Complétés

---

### [1/27] config/restaurants.yaml — v2.1 FINAL

**22 sections complètes :**

1. `global` — seed=42, device=cpu
2. `dataset` — pos_neg_ratio=1.0, split 70/15/15, dedup Jaccard 0.95, semi_hard category
3. `preprocessing` — char (max_len=128, vocab_size=200) + ngram (max_len=64, vocab_size=5000), special_tokens PAD/UNK/BOS/EOS, cache activé
4. `losses` — bce, focal (alpha=0.75, gamma=1.0), contrastive (margin=1.0), triplet (margin=0.5)
5. `training_defaults` — batch_size=32, epochs=100, lr=1e-3, early_stopping patience=30/20/10, AdamW, weight_decay=1e-5, grad_clip=1.0, warmup, CosineAnnealing T0=20
6. `metric` — composite, threshold=0.8, confidence (low=0.20, high=0.80), targets composite=0.82, auc=0.85
7. `mlflow` — tracking_uri, experiment_name
8. `results` — normal_dir + tuned_dir
9. `viz` — 13 graphiques configurés
10. `tuning` — Optuna disabled (restaurants), n_trials=50, storage sqlite
11. `ensemble` — Phase 1 préparé
12. `validation` — cross_val config
13. `blocking` — Phase 2
14. `comparison` — Phase 2
15. `scoreboard` — Phase 2
16. `active_learning` — Phase 3
17. `explainability` — Phase 3
18. `api` — Phase 4
19. `dashboard` — Phase 4
20. `export` — ONNX Phase 4
21. `models` — 11 modèles complets avec training params

**Fixes v2.1 appliqués :**

- `confidence_threshold: null` dans chaque modèle → hérite metric.confidence si null
- Header MIT L1 "Confidence Score" ajouté
- `normal_dir` + `tuned_dir` dans results

---

### [2/27] config/amazon_google.yaml — v2.1 FINAL

**Différences vs restaurants :**

| Paramètre | Restaurants | Amazon Google |
|---|---|---|
| pos_neg_ratio | 1.0 | 2.0 |
| focal.alpha | 0.75 | 0.85 |
| focal.gamma | 1.0 | 2.0 |
| batch_size | 16-32 | 32-64 |
| tuning timeouts | 300/240/150s | 600/480/300s |
| targets.composite | 0.82 | 0.75 |
| targets.auc | 0.85 | 0.78 |
| semi_hard.field | category | manufacturer |
| gap_max | 0.10 | 0.12 |

---

### [3/27] config/dblp_acm.yaml — v2.1 FINAL

**Différences critiques :**

| Paramètre | Valeur | Raison |
|---|---|---|
| split.train | 0.0 | holdout total |
| split.val | 0.0 | holdout total |
| split.test | 1.0 | tous les records |
| pos_neg_ratio | null | pas de génération paires |
| semi_hard_sampling | disabled | holdout |
| tuning.enabled | false définitif | pas de tuning |
| cross_dataset | présent | vocab depuis amazon_google |
| metric.targets.gap_max | null | pas de train/val |

**Graphiques désactivés pour dblp_acm :**

```yaml
curves_train_val: false
composite_evolution: false
lr_schedule: false
optuna_trials: false
optuna_importance: false
```

---

### [4/27] config/generate_configs.py — FINAL

**Rôle :** Valide les 3 YAML avant tout run. Exit code 1 si erreur → bloque le pipeline.

**Validations :**

- Sections obligatoires présentes
- 11 modèles présents
- threshold = 0.8 obligatoire
- seed = 42 obligatoire
- pos_neg_ratio = null pour dblp_acm
- cross_dataset présent pour dblp_acm
- Clés training obligatoires par modèle
- Clés spécifiques : use_residual (char_cnn, ngram_cnn), num_layers (lstm/bilstm/rnn), num_heads (rnn_attention), dim_feedforward (char_transformer)
- Hard mining = true uniquement modèles 9 et 10
- R-Drop = true uniquement modèles 6 et 7
- BOS/EOS = true uniquement modèle 10
- Cross-YAML : threshold/seed/device identiques dans les 3 fichiers

```bash
python config/generate_configs.py        # validation normale
python config/generate_configs.py --fix  # mode verbose
```

---

### [5/27] core/config.py — v1.2 FINAL

**Rôle :** Seul fichier qui lit les YAML. Tous les autres passent par lui.

**Constantes :**

```python
VALID_DATASETS     = ["restaurants", "amazon_google", "dblp_acm"]
VALID_LOSSES       = ["bce", "focal", "contrastive", "triplet"]
LOSS_TO_TUNING_KEY = {
    "bce": "bce_focal", "focal": "bce_focal",
    "contrastive": "contrastive", "triplet": "triplet"
}
```

**Classes :**

- `ConfigError(Exception)` — message + fichier + conseil (affichage ══════)

**23 méthodes publiques + 3 privées :**

```
Init :
  __init__(dataset_name, strict=True)
  _load_yaml()
  _validate()          # seed=42 + threshold=0.8 + sections + models
  _resolve_dot()       # "char.max_len" → 128

Propriétés (5) :
  @property dataset_name
  @property output_dir
  @property mlflow_experiment
  @property seed          # 42
  @property device        # "cpu"

Lecture :
  get(section, key, default=None)      # dot notation
  get_model_list()                     # 11 modèles

Modèles — hiérarchie 3 niveaux :
  get_training(model, key, loss=None, default=None)
    # 1. models.<model>.training.<key>
    # 2. training_defaults.<key>
    # 3. default
  get_tuned(model, key, loss, default=None)
    # tuning_best → fallback get_training() sans boucle infinie

Chemins résultats :
  get_output_dir(model, loss, mode="normal", makedirs=False)
  get_model_path(model, loss, mode="normal", makedirs=False)
  get_metrics_path(model, loss, mode="normal", makedirs=False)
  get_graphs_dir(model, loss, mode="normal", makedirs=False)

Losses :
  get_enabled_losses()        # ["bce","focal","contrastive","triplet"]
  get_loss_params(loss_name)  # {"alpha":0.75, "gamma":1.0, ...}

Flags :
  is_enabled(section)         # blocking, tuning, ensemble...
  is_holdout()                # split.train == 0.0
  is_cross_dataset()          # "cross_dataset" in cfg

Confidence :
  get_confidence(model_name=None)
    # null → hérite global {"low":0.20,"high":0.80}
    # 0.15 → override symétrique {"low":0.15,"high":0.85}

Cache / Viz :
  get_cache_dir()             # results/<dataset>/cache/
  get_viz_plots()             # filtre les False
  get_cross_dataset_info()    # {} si absent

Debug :
  __repr__  → Config(dataset='restaurants', strict=True, models=11, holdout=False)
```

**Fixes v1.2 :**

- `get_tuned()` : fallback `get_training()` sans boucle infinie
- `get_confidence()` : override symétrique si float
- `__repr__` : ajout holdout flag

---

### [6/27] core/preprocessor.py — v1.2 FINAL

**Rôle :** Construit vocab, tokenise textes, génère PAD masks, cache encodings.
Un seul fichier pour les 3 datasets — paramètres depuis YAML via Config.

**Constantes globales :**

```python
PAD_IDX = 0  # padding
UNK_IDX = 1  # token inconnu
BOS_IDX = 2  # début séquence (char_transformer uniquement)
EOS_IDX = 3  # fin séquence (char_transformer uniquement)
SPECIAL_TOKENS = {0, 1, 2, 3}  # set → lookup O(1)
```

**Classes :**

- `PreprocessorError(Exception)` — message + hint (cohérent ConfigError)
- `Preprocessor`

**Interface complète :**

```python
# Init
__init__(cfg, vocab_type="char", use_bos_eos=False)
  # vocab_type : "char" | "ngram"
  # use_bos_eos : True uniquement char_transformer (BOS=2, EOS=3)
  # clear_on_start géré ici si YAML cache.clear_on_start=True

# Privées (9)
_clean_text(text)        # regex [^\w\s]→espace, lower, strip, collapse
_concat_columns(row)     # gère None, joint colonnes selon cfg
_texts_from_df(df)       # vectorisé — remplace encode_df()
_tokenize(text)          # char=liste chars, ngram=bi+trigrams [2,3]
_token_to_id(token)      # vocab.get(token, UNK=1) jamais crash
_cache_path(split)       # results/.../cache/train_char_ids.pt
_vocab_path()            # results/.../cache/vocab_char.json
_vocab_hash()            # hash(sorted(token2idx.items()))
_clear_cache()           # supprime *.pt + vocab_*.json

# Vocab (MIT L2 : df_train UNIQUEMENT — zéro leakage)
build_vocab(df_train)    # Counter → top N → token2idx + idx2token + _vocab_freq
                         # _vocab_built = True
save_vocab()             # JSON {token2idx, vocab_freq, vocab_type, dataset}
load_vocab(path)         # reconstruit token2idx + idx2token depuis JSON
decode(ids)              # LongTensor → tokens, filtre SPECIAL_TOKENS

# Encoding
encode(text)             # → (LongTensor(max_len), LongTensor(max_len))
                         # clean → tokenize → truncate → BOS/EOS → PAD → mask
                         # guard _vocab_built obligatoire
encode_batch(texts, show_progress=False)  # tqdm optionnel
                         # guard liste vide → Tensor(0, max_len)

# Cache
save_cache(df, split)    # encode + torch.save {ids, masks, vocab_hash, n_records}
                         # mkdir automatique
load_cache(split)        # vérifie vocab_hash → None si invalidé → unlink
                         # weights_only=False (commenté : dict + metadata)

# Propriétés (3)
@property vocab_size     # len(token2idx) réel (inclut tokens spéciaux)
@property max_len        # _max_len_base - 2 si use_bos_eos (réserve BOS+EOS)
@property vocab_freq     # dict token→fréquence (pour MLflow tracking)

# Factory cross-dataset
@classmethod from_cross_dataset(cfg, vocab_type="char", use_bos_eos=False)
  # charge vocab depuis results/amazon_google/cache/vocab_*.json
  # _vocab_built = True automatiquement
  # PreprocessorError si vocab source absent + conseil

# Debug
__repr__  → Preprocessor(dataset='restaurants', type='char',
                         vocab_size=102, max_len=128,
                         bos_eos=False, built=True)
```

**Points MIT implémentés :**

| Concept | Implémentation |
|---|---|
| MIT L1 — Empirical vocab | build_vocab(df_train) sur données réelles |
| MIT L1 — Text normalization | _clean_text() regex propre |
| MIT L2 — PAD mask | encode() → mask 1=token, 0=PAD |
| MIT L2 — UNK fallback | _token_to_id() → UNK=1 jamais crash |
| MIT L2 — BOS/EOS | use_bos_eos=True → [2, tokens..., 3] |
| MIT L2 — max_len -2 | @property max_len → base-2 si BOS/EOS |
| MIT L2 — Zéro leakage | build_vocab(df_train) UNIQUEMENT |
| MIT L2 — Cross-domain | from_cross_dataset() vocab amazon→dblp |
| MIT L2 — ngram_range | [2,3] lu depuis YAML dans _tokenize() |
| MIT L2 — Cache invalidation | vocab_hash dans save/load_cache() |

**Fixes v1.2 appliqués :**

1. `torch.load(weights_only=False)` → commentaire explicatif ajouté
2. `_texts_from_df()` → `str(cell)` avant `_clean_text()` → évite double conversion
3. Import `tqdm` défensif avec fallback passthrough si absent

**Imports :**

```python
import re, json, logging
from pathlib import Path
from collections import Counter
from typing import Optional
import torch
import pandas as pd
# tqdm — import défensif
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    def tqdm(iterable, **kwargs): return iterable
from core.config import Config
```

---

## En Cours — [7/27] core/dataset.py

### 10 Décisions Validées

| # | Décision | Détail |
|---|---|---|
| Q1 | `_load_*()` dédié par dataset | restaurants/dblp → 1 CSV, amazon_google → 3 CSV |
| Q2 | Split RECORDS d'abord | règle absolue — zéro data leakage |
| Q3 | Génération paires | pos_neg_ratio + dedup Jaccard 0.95 + semi-hard |
| Q4 | `PairDataset(Dataset)` | retourne dict char+ngram+text_brut+label |
| Q5 | dblp_acm holdout | get_train_loader()=None, get_val_loader()=None |
| Q6 | Classe `DatasetLoader` | état partagé, plus propre que fonctions |
| Q7 | Un DataLoader par split | batch_size passé en paramètre |
| Q8 | Semi-hard en PLUS | augmentation, pas remplacement des paires normales |
| Q9 | Cache paires CSV | avec pairs_hash pour invalidation |
| Q10 | Un DataLoader contient tout | char_ids + ngram_ids + text_brut → chaque modèle prend ce qu'il faut |

### Structure PairDataset (validée)

```python
def __getitem__(self, idx):
    return {
        "char_ids_a":   Tensor(128,),    # char input record A
        "char_mask_a":  Tensor(128,),    # PAD mask record A
        "ngram_ids_a":  Tensor(64,),     # ngram input record A
        "ngram_mask_a": Tensor(64,),     # PAD mask record A
        "text_a":       str,             # texte brut pour tfidf
        "char_ids_b":   Tensor(128,),    # idem record B
        "char_mask_b":  Tensor(128,),
        "ngram_ids_b":  Tensor(64,),
        "ngram_mask_b": Tensor(64,),
        "text_b":       str,
        "label":        Tensor(1,)       # 1=match, 0=non-match
    }
```

### Prochaine action

→ Vérifier oublis → Générer `core/dataset.py`

---

## Principes Architecturaux

### Règles Absolues

```
✅ threshold = 0.8      → seule valeur fixe — jamais modifiée
✅ seed = 42            → reproductibilité totale
✅ Split sur RECORDS    → zéro data leakage absolu
✅ Vocab df_train ONLY  → build_vocab(df_train) uniquement
✅ Un seul config.py    → tous passent par Config
✅ normal/ + tuned/     → deux dossiers résultats séparés
✅ dblp_acm = holdout   → généralisation cross-domain jury
```

### MIT L1 — Concepts Implémentés

| Concept | Fichier |
|---|---|
| BCE Loss | config/*.yaml, losses.py (à venir) |
| Focal Loss alpha/gamma par dataset | config/*.yaml |
| Label Smoothing 0.005 | training_defaults |
| Dropout 0.3 | models/*.py (à venir) |
| Weight Decay 1e-5 | training_defaults |
| Early Stopping patience 30/20/10 | training_defaults |
| AdamW optimizer | training_defaults |
| Seed=42 | config.py, preprocessor.py |
| Empirical vocab | preprocessor.py |
| Confidence Score (±0.20) | config.py |
| Soundex/Metaphone | char_phonetic.py (à venir) |

### MIT L2 — Concepts Implémentés

| Concept | Fichier |
|---|---|
| PAD mask 0/1 | preprocessor.py ✅ |
| Contrastive Loss margin=1.0 | config/*.yaml, losses.py (à venir) |
| Triplet Loss margin=0.5 | config/*.yaml, losses.py (à venir) |
| Warmup + CosineAnnealing T0=20 | training_defaults |
| Gradient Clipping 1.0 | training_defaults |
| Gradient Accumulation ×4 BiLSTM | config/*.yaml |
| R-Drop KL alpha=0.1 | char_bilstm, ngram_bilstm |
| Hard Negative Mining | rnn_attention, char_transformer |
| Semi-Hard Sampling par field | dataset.py (en cours) |
| BOS=2/EOS=3 | preprocessor.py ✅ |
| Cross-domain generalisation | preprocessor.py ✅ (from_cross_dataset) |
| Dedup Jaccard 0.95 | dataset.py (en cours) |

---

## Phases du Projet

| Phase | Contenu | État |
|---|---|---|
| Phase 1 | Entraînement + évaluation 11 modèles × 3 datasets | 🔄 EN COURS |
| Phase 2 | Blocking + Comparison + Scoreboard | ⏳ |
| Phase 3 | Active Learning + Explainability | ⏳ |
| Phase 4 | API FastAPI + Dashboard + Export ONNX | ⏳ |

---

## Git Commits à Faire

```bash
git add config/restaurants.yaml config/amazon_google.yaml config/dblp_acm.yaml
git commit -m "feat: config [1-3/27] v2.1 — confidence_threshold + header MIT"

git add config/generate_configs.py
git commit -m "feat: config/generate_configs.py [4/27] — validation YAML complète"

git add core/config.py
git commit -m "feat: core/config.py [5/27] v1.2 — Config class 23 méthodes FINAL"

git add core/preprocessor.py
git commit -m "feat: core/preprocessor.py [6/27] v1.2 — Preprocessor FINAL"
```

---

## Reprendre en Session 2

```
1. core/dataset.py [7/27]
   → Vérifier oublis (10 décisions validées, structure PairDataset validée)
   → Générer le fichier complet

2. core/losses.py [8/27]
3. core/trainer.py [9/27]
4. core/evaluator.py [10/27]
5. core/tracker.py [11/27]
6. models/*.py [12-22/27]
7. viz/plots.py [23/27]
8. tests/ [25-27/27]
```

---

## Compléments Audit — Éléments Manquants

### generate_configs.py — Validation hard_mining

- Hard mining cohérence : `hard_mining: true` autorisé **uniquement** modèles 9 (`rnn_attention`) et 10 (`char_transformer`)
- Tout autre modèle avec `hard_mining: true` → `ConfigError` + conseil

### preprocessor.py — ngram tokenisation

- `_tokenize()` en mode ngram produit **bigrammes** (n=2) ET **trigrammes** (n=3) selon `ngram_range=[2,3]` lu depuis YAML
- Texte court `"ab"` → bigramme `["ab"]` uniquement, trigramme vide → pas de crash

### preprocessor.py — Chemins cache complets

```
results/<dataset>/cache/
  vocab_char.json       ← vocab char (token2idx + vocab_freq)
  vocab_ngram.json      ← vocab ngram (token2idx + vocab_freq)
  train_char_ids.pt     ← encodings char train
  train_ngram_ids.pt    ← encodings ngram train
  val_char_ids.pt
  val_ngram_ids.pt
  test_char_ids.pt
  test_ngram_ids.pt
```

### preprocessor.py — cross_dataset config key

```python
# cfg.get_cross_dataset_info() retourne :
{
    "source_dataset":   "amazon_google",
    "source_vocab_dir": "results/amazon_google/cache/",
    "reason":           "holdout generalization test"
}
# from_cross_dataset() lit source_vocab_dir pour construire le path
```

### dataset.py — Cache paires CSV

```
results/<dataset>/cache/
  train_pairs.csv       ← paires train (id_a, id_b, label)
  val_pairs.csv         ← paires val
  test_pairs.csv        ← paires test
  pairs_hash.json       ← hash config paires (pos_neg_ratio, seed, dedup)
```

### config YAML v2.1 — force_loss

```yaml
# Dans section tuning de chaque modèle :
force_loss: null    # null → toutes les losses testées en tuning
                    # "bce" → force tuning sur bce uniquement
                    # Utilisé pour accélérer Optuna si besoin
```
