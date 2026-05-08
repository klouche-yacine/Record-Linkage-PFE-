Voici `session3.md` complet et corrigé — avec `viz/plots.py` FINAL. [perplexity](https://www.perplexity.ai/search/83e06f85-5208-4a7a-b8e1-3d50df884f6b)

***

```markdown
# session3.md — Résumé Complet Session 3
# Projet PFE — Record Linkage with Deep Learning
# Yacine Nobicho — Master 2 — Université d'Oran 1
# Vendredi 8 Mai 2026

---

## En-tête

- Session       : 3
- Date          : Vendredi 8 Mai 2026
- Durée         : ~2h
- Fichiers FINAL début session : 14/27 (config.py, errors.py,
  losses.py, metrics.py, preprocessor.py, dataset.py, evaluator.py,
  tracker.py, tuner.py, trainer.py, base.py + viz/plots.py — 3 YAML v0 non encore corrigés)
- Fichiers FINAL fin session   : 15/27 (idem + 3 YAML v1 corrigés)
- Fichiers EN COURS fin session :  1/27 (tfidf.py — Phase A done)
- Fichiers À FAIRE fin session  : 11/27
- Global fin session            : ~55%

---

## 1 — Rappel Session 2

| Fichier | Statut | Tests |
|---|---|---|
| core/dataset.py [7/27] | ✅ FINAL | 13/13 |
| core/losses.py [8/27] | ✅ FINAL | 12/12 |
| core/trainer.py [9/27] | ✅ FINAL | 15/15 |
| core/evaluator.py [10/27] | ✅ FINAL | 20/20 |
| core/tracker.py [11/27] | ✅ FINAL | 19/19 |
| core/tuner.py [12/27] | ✅ FINAL | validé |
| models/base.py [13/27] | ✅ FINAL | 18/18 |
| viz/plots.py [14/27] | ✅ FINAL | validé |

5 commits propres sur main — Session 2 terminée ✅

---

## 2 — Audit restaurants.yaml — 17 Corrections I1→I17

### I1 — Section `preprocessing` → `preprocessor`
- Renommage section complète
- Clés plates : `char_vocab_size`, `max_len_char`, `ngram_vocab_size`, `max_len_ngram`
- Params TF-IDF migrés depuis models.tfidf :
  `tfidf_vocab_size: 10000`, `tfidf_analyzer: char_wb`,
  `tfidf_ngram_range: [2,4]`, `tfidf_min_df: 2`, `tfidf_sublinear_tf: true`

### I2 — `training_defaults` clés renommées
- `learning_rate` → `lr`
- `T0` → `cosine_T0`
- `T_mult` → `cosine_T_mult`

### I3 — `models.*.training` — 11 modèles
- `learning_rate` → `lr` dans TOUS les modèles

### I4 — Section `viz.plots` → `plots` racine
- 15 clés exactes de `_skip_if_disabled()` dans viz/plots.py :
  `loss_curves`, `composite_curve`, `roc_curve`, `pr_curve`,
  `confusion_matrix`, `score_distribution`, `threshold_analysis`,
  `4losses_comparison`, `convergence_speed`, `near_misses`,
  `confidence_analysis`, `dataset_stats`, `delta_generalization`,
  `lr_curve`, `gap_evolution`

### I5+I6 — `tuning` restructuré
- `n_trials` dict → scalaire `50`
- `timeout` sous-dict → clés plates `timeout_bce_focal/contrastive/triplet`
- Ajout : `n_startup_trials: 10`, `direction: maximize`
- `storage: sqlite:///results/restaurants/optuna.db`
- `force_loss: null`

### I7 — `gap_max`
- Supprimé de `training_defaults`
- Gardé uniquement dans `metric.targets.gap_max: 0.10`

### I8 — Params TF-IDF déplacés
- De `models.tfidf.training` → `preprocessor`

### I9 — `char_transformer` head check
- `hidden_dim: 128`, `num_heads: 4` → 128 % 4 = 0 ✅

### I10 — `ngram_rnn` type explicite
- Ajout `rnn_type: gru`

### I11 — `vocab_type` dans 11 modèles
- `tfidf` → `text`
- `char_cnn/lstm/bilstm/rnn_attention/char_transformer` → `char`
- `ngram_cnn/lstm/bilstm/rnn` → `ngram`
- `char_phonetic` → `text`

### I12 — `emb_dim` dans 11 modèles
- `tfidf` → `0` (pas d'embedding discret)
- `char_*` → `64`
- `ngram_*` → `128`
- `char_transformer` → `128` (= hidden_dim obligatoire)
- `char_phonetic` → `0`

### I13 — Duplication epochs/patience
- Décision : garder duplication EXPLICITE (philosophie deepcopy)
- Chaque modèle 100% autonome — pas de merge implicite

### I14 — `results` chemins
- Cohérents avec `get_output_dir()` ✅

### I15 — `losses.enabled`
- Cohérent avec `config.get_enabled_losses()` ✅

### I16 — `char_phonetic.phonetic_methods`
- Cohérent ✅ — `jellyfish` ajouté dans requirements.txt :
  ```bash
  pip install jellyfish   # Metaphone/Soundex pour char_phonetic
  git add requirements.txt
  git commit -m "chore requirements jellyfish char_phonetic"
  ```

### I17 — `validation.required_sections`
- `preprocessing` → `preprocessor`
- `viz` → `plots`
- Ajout : `training_defaults`, `models`

---

## 3 — amazon_google.yaml — Corrections Supplémentaires

### A1 — `dataset.files` restructuré
- `source: amazon_google.csv` → format Magellan/DeepMatcher :
  `source_a: data/amazon_google/amazon.csv`
  `source_b: data/amazon_google/google.csv`
  `matches:  data/amazon_google/perfect_mapping.csv`

### A2 — `dataset.numeric_to_str_columns`
- Ajout : `[price]` (numérique → string avant concat)

### A3 — `dataset.stratify_by_cluster`
- `false` ✅ (pas de cluster dans amazon_google)

### A4 — `losses.focal` plus agressif
- `alpha: 0.75 → 0.85` (dataset plus déséquilibré)
- `gamma: 1.0 → 2.0` (focus fort sur hard examples)

### A5 — `losses.contrastive.margin`
- `1.0 → 0.8` (paires plus ambiguës)

### A6 — `training_defaults.min_delta`
- Ajout : `1.0e-4`

### Sync I1→I17 appliquée
- `tuning.enabled: true` (Optuna activé sur amazon_google)
- `metric.targets.composite: 0.75` (plus difficile)
- `batch_size: 64` pour la plupart (dataset plus grand)
- `epochs_bce: 80`, `patience_bce: 20`
- `warmup_epochs: 15` pour `char_transformer`
- `use_bos_eos: false` dans tous sauf `char_transformer`
- `semi_hard_sampling.field: manufacturer`

---

## 4 — dblp_acm.yaml — Holdout 100% Test

### Principe MIT L2 Cross-domain
- Modèles entraînés sur restaurants + amazon_google
- Testés sur dblp_acm SANS jamais l'avoir vu
- Zéro entraînement ici → évaluation uniquement

### Corrections spécifiques holdout

| # | Clé | Valeur | Raison |
|---|---|---|---|
| D1 | `global.mode` | `holdout` | trainer skip loop |
| D2 | `dataset.files` | source_a/b + matches | Format Magellan |
| D3 | `dataset.columns.text` | [title, authors, venue, year] | DBLP-ACM |
| D4 | `dataset.numeric_to_str_columns` | [year] | year → string |
| D5 | `dataset.split` | 0/0/100 | holdout pur |
| D6 | `dataset.dedup.enabled` | false | pas de dedup |
| D7 | `dataset.semi_hard_sampling.enabled` | false | pas de sampling |
| D8 | `losses.enabled` | [] | zéro training |
| D9 | `training_defaults.enabled` | false | trainer skip |
| D10 | `tuning.enabled` | false | jamais sur holdout |
| D11 | `tuning.n_trials` | 0 | zéro trials |
| D12 | `tuning.storage` | null | pas de DB |
| D13 | `metric.targets.composite` | 0.70 | cross-domain difficile |
| D14 | `metric.targets.auc` | 0.73 | |
| D15 | `metric.targets.f1` | 0.68 | |
| D16 | `metric.targets.recall` | 0.65 | |
| D17→D22 | `plots.*_curves` | false | pas de training |
| D23 | `plots.delta_generalization` | **true** | UNIQUE dblp_acm MIT L2 |
| D24 | `mlflow.experiment_name` | record_linkage_dblp_acm | |
| D25 | `results.*_dir` | results/dblp_acm/... | |
| D26 | `preprocessor.cache_dir` | results/dblp_acm/cache/ | |

### MIT L2 — delta_targets
- `excellent:  -0.05`  → delta vs best source ≤ -0.05
- `acceptable: -0.15`  → delta ≤ -0.15

---

## 5 — Grep Validation Finale — 3 YAML

```bash
for f in restaurants.yaml amazon_google.yaml dblp_acm.yaml; do
  echo "=== $f ==="
  grep -n "learning_rate\|preprocessing:\|  viz:\| T0:\| T_mult:\|n_trials:" \
    "/Applications/Yacine_PFE /PROJECT PFE /config/$f"
done
```

Résultat obtenu :

```
=== restaurants.yaml ===
→ cosine_T0/cosine_T_mult uniquement ✅

=== amazon_google.yaml ===
→ cosine_T0/cosine_T_mult uniquement ✅

=== dblp_acm.yaml ===
→ n_trials: 0 (holdout) ✅
```

Aucun résiduel `learning_rate / T0: / T_mult: / preprocessing: / viz:` ✅

---

## 6 — Phase A — Audit models/tfidf.py [15/27]

### Rôle

- Premier encodeur — baseline de référence
- `needs_fit = True` → vectorizer sklearn
- Le seul modèle avec `fit()` non no-op
- Le seul modèle avec `save_fitted_state()` / `load_fitted_state()` actifs

### Pipeline encode()

```
text (string)
→ TfidfVectorizer.transform() [1, tfidf_vocab_size]
→ todense() → FloatTensor [batch, tfidf_vocab_size]
→ Linear(tfidf_vocab_size → hidden_dim)
→ BatchNorm1d(hidden_dim)
→ ReLU()
→ Dropout(dropout_rate)
→ Linear(hidden_dim → hidden_dim)
→ F.normalize(p=2, dim=1)
→ embedding [batch, hidden_dim]
```

### Règles Absolues

- R01 : `needs_fit = True` dans `__init__`
- R02 : `fit()` sur train UNIQUEMENT — zéro leakage val/test
- R03 : `encode()` → `F.normalize(p=2)` OBLIGATOIRE
- R04 : `save_fitted_state()` → pickle vectorizer
- R05 : `reset_parameters(42)` → `_is_fitted = False`
- R06 : zéro valeur en dur → `config.get()`

### 15 Tests Prévus Phase B

```
T1  ModelError héritée correcte
T2  needs_fit=True après __init__
T3  fit() → _is_fitted=True + vectorizer fitted
T4  encode() après fit() → Tensor [batch, hidden_dim]
T5  encode() L2-normalisé → norm=1.0
T6  forward() score ∈ [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/9f044095-b39a-4477-8dab-7860fe37314d/Methode_travail.md)
T7  score texte identique → 1.0
T8  score texte différent → < 1.0
T9  reset_parameters(42) → _is_fitted=False
T10 save/load_fitted_state() → vectorizer persistent
T11 encode() strings vides → pas de crash
T12 get_model_info() → needs_fit=True
T13 MIT L1 — fit train only → zéro leakage
T14 MLP layers → Linear+BN+ReLU+Dropout+Linear
T15 BatchNorm1d dimensions correctes
```

### MIT Mapping

| Concept MIT | Implémentation |
|---|---|
| L1 Feature Engineering | TF-IDF char_wb bigrammes→quadrigrammes |
| L1 MLP forward pass | Linear→BN→ReLU→Dropout→Linear |
| L1 No leakage | fit() sur train uniquement |
| L1 Baseline | TF-IDF = calibration référence |
| L2 Metric Learning | F.normalize hérité de base.py |
| L2 Siamese Network | forward() hérité de base.py |
| L2 Généralisation | tfidf_min_df=2 ignore termes rares |

---

## 7 — Avancement Complet Fin Session 3

| # | Fichier | Statut | Session |
|---|---|---|---|
| 1 | config/restaurants.yaml | ✅ FINAL | S3 |
| 2 | config/amazon_google.yaml | ✅ FINAL | S3 |
| 3 | config/dblp_acm.yaml | ✅ FINAL | S3 |
| 4 | core/config.py | ✅ FINAL | S1 |
| 5 | core/errors.py | ✅ FINAL | S1 |
| 6 | core/losses.py | ✅ FINAL | S1 |
| 7 | core/metrics.py | ✅ FINAL | S1 |
| 8 | core/preprocessor.py | ✅ FINAL | S1 |
| 9 | core/dataset.py | ✅ FINAL | S2 |
| 10 | core/evaluator.py | ✅ FINAL | S2 |
| 11 | core/tracker.py | ✅ FINAL | S2 |
| 12 | core/tuner.py | ✅ FINAL | S2 |
| 13 | core/trainer.py | ✅ FINAL | S2 |
| 14 | models/base.py | ✅ FINAL | S2 |
| 15 | viz/plots.py | ✅ FINAL | S1/S2 |
| 16 | models/tfidf.py | ⏳ EN COURS | S3 — Phase A done |
| 17 | models/char_cnn.py | ⬜ À FAIRE | — |
| 18 | models/ngram_cnn.py | ⬜ À FAIRE | — |
| 19 | models/char_lstm.py | ⬜ À FAIRE | — |
| 20 | models/ngram_lstm.py | ⬜ À FAIRE | — |
| 21 | models/char_bilstm.py | ⬜ À FAIRE | — |
| 22 | models/ngram_bilstm.py | ⬜ À FAIRE | — |
| 23 | models/ngram_rnn.py | ⬜ À FAIRE | — |
| 24 | models/rnn_attention.py | ⬜ À FAIRE | — |
| 25 | models/char_transformer.py | ⬜ À FAIRE | — |
| 26 | models/char_phonetic.py | ⬜ À FAIRE | — |
| 27 | main.py | ⬜ À FAIRE | — |

**Total : 15/27 FINAL · 1 EN COURS · 11 À FAIRE · ~55% global**

---

## 8 — Git Commits Session 3

```bash
# Config Layer terminée
git add config/restaurants.yaml config/amazon_google.yaml config/dblp_acm.yaml
git commit -m "fix config/ 3 YAML — 17 corrections I1→I17 sync holdout FINAL"

# Docs session
git add progress/session3.md
git commit -m "docs progress session3 — 3 YAML FINAL tfidf Phase A"
```

---

## 9 — Prochaine Étape

```
models/tfidf.py [16/27]
├── Phase B : Code complet + 15 tests
├── Phase C : Tests sur machine
└── Phase E : git commit
```

```

***

**`session3.md` complet et corrigé — `viz/plots.py` FINAL intégré, `15/27 FINAL`. On code `models/tfidf.py` Phase B ?**
