# Record Linkage with Siamese Neural Networks

**Deciding whether two database records describe the same real-world entity — benchmarked across 11 deep-learning architectures, 3 datasets, and 4 loss functions.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Optuna](https://img.shields.io/badge/Optuna-4.8-1B5E20)](https://optuna.org/)
[![MLflow](https://img.shields.io/badge/MLflow-3.12-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-FF7C00)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

MSc thesis project (Master 2, Information Systems & Web Technologies) — Université d'Oran 1 Ahmed Ben Bella.

---

## The problem

The same entity is rarely written the same way twice.

| Source A | Source B | Same thing? |
|---|---|---|
| `Katsu Japanese Restaurant, 1972 N Hillhurst Ave` | `Katsu, 1972 Hillhurst Avenue, Los Angeles` | ✅ yes |
| `Adobe Photoshop Elements 4.0` | `Adobe Photoshop Elements 4.0 Upgrade` | ❌ no |

Merge two customer databases, deduplicate a product catalogue, or consolidate bibliographic records and you hit the same wall: **no shared identifier**. Names are abbreviated, addresses are formatted differently, fields are missing, and typos are everywhere. Exact string matching fails, and a naive fuzzy threshold produces either a flood of false positives or silently drops real matches.

This is the **record linkage** (or *entity resolution*) problem. This project treats it as a **learned similarity** task: instead of hand-tuning string-distance rules, train a Siamese network to embed records into a vector space where matching pairs land close together and non-matching pairs land far apart.

## Approach

Both records go through the **same encoder** (shared weights — that's what makes it *Siamese*), producing L2-normalised embeddings whose cosine similarity becomes the match score.

```
record A ─┐
          ├─► shared encoder ─► L2-normalised embedding ─┐
record B ─┘                                              ├─► cosine ─► score ∈ [0,1] ─► threshold ─► MATCH / NO-MATCH
                                                         ┘
```

The research question is **what to put inside that encoder**, so the pipeline is built as a controlled comparison holding everything else constant (`seed=42`, identical splits, identical evaluation):

**1 — Preprocessing.** Unicode NFC normalisation, lowercasing, HTML stripping, phone-number normalisation. Three vocabulary families are compared: **character**-level, **character n-gram** (n ∈ [2,3]), and **word-level TF-IDF**.

**2 — Pair generation without leakage.** Records are split **before** pairs are built (70/15/15), so no entity appears in both train and test through different pairs. On the heterogeneous Amazon–Google dataset the split runs on **connected components** of the mapping graph. Vocabulary is fitted on the training split only.

**3 — Eleven encoder architectures.** TF-IDF+MLP baseline · CNN (char / n-gram) · LSTM (char / n-gram) · BiLSTM (char / n-gram) · GRU · GRU+self-attention · Transformer · phonetic hybrid (Soundex/Metaphone alongside character embeddings).

**4 — Four loss functions**, each trained independently per model: **BCE** and **Focal** (classification) versus **Contrastive** and **Triplet** (metric learning, with hard-negative mining).

**5 — Hyperparameter optimisation.** Optuna TPE with median pruning, up to 80 trials per model × loss family, with fANOVA importance analysis to identify which knobs actually matter.

**6 — Evaluation.** A single decision metric, fixed up front to prevent metric shopping:

```
composite = 0.40 × AUC + 0.40 × F1 + 0.20 × Recall
```

reported alongside stratified **bootstrap confidence intervals** (n=1000), **6-fold cross-validation**, and a per-loss decision threshold calibrated in [0.70, 0.95].

**7 — Cross-domain holdout.** Models trained on restaurants/products are evaluated on **DBLP–ACM bibliographic records they have never seen**, re-encoded with the source vocabulary. This measures genuine generalisation rather than in-domain memorisation.

## Datasets

| Dataset | Type | Records | Test pairs | Role |
|---|---|---|---|---|
| **Fodors–Zagat restaurants** | homogeneous, 1 source | 864 (752 clusters) | 38 | short text, clean |
| **Amazon–Google products** | heterogeneous, 2 sources + 1 300 ground-truth mappings | 1 363 + 3 226 | 588 | long noisy descriptions — the hard case |
| **DBLP–ACM publications** | cross-domain holdout | 4 910 | 4 448 | **never trained on** — generalisation test |

## Results

**44 complete runs** (11 models × {baseline, tuned} × 2 training datasets, plus both holdout modes).

### Champion vs. baseline

`ngram_cnn` — character n-gram CNN, contrastive loss, Optuna-tuned — is the best all-round model. The TF-IDF+MLP model is the reference baseline.

| Model | Dataset | Composite | AUC | F1 | Precision | Recall | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| **ngram_cnn** (tuned) | Amazon–Google | **0.9494** | 0.9847 | 0.9219 | 0.9104 | 0.9337 | 0.9473 |
| TF-IDF baseline (tuned) | Amazon–Google | 0.8954 | 0.9560 | 0.8386 | 0.7945 | 0.8878 | 0.8861 |
| **ngram_cnn** | **DBLP–ACM (holdout)** | **0.9880** | 0.9979 | 0.9765 | 0.9624 | 0.9910 | 0.9762 |
| TF-IDF baseline | DBLP–ACM (holdout) | 0.9635 | 0.9882 | 0.9491 | 0.9554 | 0.9429 | 0.9494 |

On the hardest dataset the learned n-gram encoder beats the TF-IDF baseline by **+5.4 points of composite and +8.3 points of F1** — and it holds up on a domain it was never trained on.

### Best per dataset

| Dataset | Best model | Composite | Note |
|---|---|---:|---|
| Amazon–Google | `ngram_lstm` (triplet, tuned) | 0.9502 | `ngram_cnn` at 0.9494 — statistically tied |
| DBLP–ACM holdout | `ngram_cnn` (contrastive) | 0.9880 | best transfer in the project |
| Restaurants | several models ≈ 1.00 | — | **not significant** — 38 test pairs, decided by 6-fold CV instead |

### What the comparison actually showed

- **Token granularity beats network depth.** Character-level LSTM and BiLSTM both collapse on long product descriptions (precision drops to 0.33 — the model scores everything as a match). Swapping the *vocabulary* to character n-grams, with the architecture untouched, fixes it. Making the network bidirectional does not.
- **Global attention is the other fix.** The Transformer is the only character-level model that never collapses on long text: attention sees the whole sequence at once.
- **Feature engineering is domain-bound.** Phonetic encoding (Soundex/Metaphone) gives the single best restaurant-name score in the project (0.9856) and *hurts* on product descriptions (precision < 0.80). More trials do not rescue it — it is a structural mismatch, not a hyperparameter.
- **Tuning only helps when it actually runs.** Studies that reached ≥ 8 trials (TPE active) gained up to +0.090 composite; studies that timed out at 3–7 trials degenerated into random search, and one *lost* 0.120. Search budget is a first-class hyperparameter.
- **A high composite can hide a dead model.** Bootstrap CIs stay narrow on a collapsed model, so they cannot detect the failure. Only the **score gap** — mean(match) − mean(non-match) — exposes it. Every run is screened on both.

Full per-model analysis: [`resultats/`](resultats/) (11 model reports + [`BILAN.md`](resultats/BILAN.md), the cross-model comparison). Auto-generated ranking: `results/{device}/comparison_master.md`.

## Visual results

| ROC — Amazon–Google | Score separation |
|---|---|
| ![ROC curve](slides/assets/roc_amazon.png) | ![Score distribution](slides/assets/scoredist_amazon.png) |

*Left: AUC = 0.98 on the hardest dataset. Right: the separation that actually matters — matched pairs (green) and non-matched pairs (red) form distinct modes, with the decision threshold sitting in the gap.*

| Which hyperparameters matter (fANOVA) | Cross-domain transfer |
|---|---|
| ![fANOVA importance](slides/assets/fanova_importance.png) | ![Cross-domain degradation](slides/assets/holdout_G18_metric_degradation.png) |

*Left: the decision threshold explains 57.5 % of performance variance — more than learning rate, dropout, and architecture size combined. Right: per-metric performance on the never-seen DBLP–ACM holdout.*

## Tech stack

| Layer | Tools |
|---|---|
| **Deep learning** | PyTorch 2.11 — Siamese encoders, custom losses, hard-negative mining |
| **Classical ML** | scikit-learn 1.8 (TF-IDF, metrics), NumPy, pandas |
| **Hyperparameter search** | Optuna 4.8 — TPE sampler + median pruner + fANOVA |
| **Experiment tracking** | MLflow 3.12 — nested parent/child runs, per-epoch tracing, model logging |
| **String / phonetic matching** | jellyfish, phonetics — Jaro-Winkler, Levenshtein, Soundex, Metaphone |
| **Visualisation** | matplotlib, seaborn — 20 automated plots per run |
| **Interfaces** | Gradio — results dashboard + live inference & active-learning app |
| **Config** | PyYAML — every hyperparameter externalised, no magic numbers in code |

## Installation

```bash
git clone https://github.com/klouche-yacine/Record-Linkage-PFE-.git
cd Record-Linkage-PFE-

python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Datasets are included under [`data/`](data/) — no external download required.

## Usage

```bash
# Interactive menu (model, dataset, device)
python main.py

# Train one model
python main.py --model ngram_cnn --dataset amazon_google --mode normal

# Optuna hyperparameter search
python main.py --model ngram_cnn --dataset amazon_google --mode tuned

# Cross-domain holdout evaluation (evaluation only — no training)
python main.py --model ngram_cnn --dataset dblp_acm

# 6-fold cross-validation
python main.py --model all --dataset restaurants --mode cv --k-folds 6

# List all 11 models
python main.py --list

# Integration smoke test (11 models × 2 datasets)
python main.py --smoke
```

**Interactive apps**

```bash
python dashboard/app.py        # results dashboard      → http://127.0.0.1:7860
python dashboard/live_app.py   # live A/B matching demo → http://127.0.0.1:7861
```

`live_app.py` loads all 11 trained models for deterministic inference: type in two records and see the cosine geometry, a string-similarity breakdown, calibration against the real score distribution, and an active-learning loop (uncertainty sampling → oracle labelling → fine-tuning) evaluated on a frozen holdout.

**Experiment tracking**

```bash
mlflow ui --backend-store-uri mlruns/cpu
```

## Project structure

```
├── config/              # YAML config per dataset + generator/validator
│   ├── restaurants.yaml         amazon_google.yaml    dblp_acm.yaml
├── core/                # pipeline — one responsibility per module
│   ├── config.py                sole YAML reader, threshold resolution
│   ├── preprocessor.py          text cleaning, vocab, tokenisation (char/n-gram/word)
│   ├── dataset.py               leakage-free splits, pair generation, mapping-level split
│   ├── losses.py                BCE · Focal · Contrastive · Triplet
│   ├── trainer.py               training loop, warmup, R-Drop, hard-negative mining
│   ├── evaluator.py             30 metrics, bootstrap CI, status detection
│   ├── tuner.py                 Optuna TPE studies
│   ├── tracker.py               MLflow runs + structured logs
│   └── build_comparison.py      auto-generated cross-model ranking
├── models/              # 11 architectures, all inheriting SiameseBase
│   ├── base.py                  shared contract (L2 norm, seeded reset, from_config)
│   ├── tfidf.py                 baseline
│   ├── char_cnn.py              ngram_cnn.py
│   ├── char_lstm.py             ngram_lstm.py
│   ├── char_bilstm.py           ngram_bilstm.py
│   ├── ngram_rnn.py             rnn_attention.py
│   └── char_transformer.py      char_phonetic.py
├── viz/plots.py         # 20 plots (ROC, PR, confusion, thresholds, holdout deltas…)
├── dashboard/           # Gradio apps — results audit + live matching & active learning
├── data/                # the 3 datasets (raw + cleaned)
├── notebook/            # data-cleaning notebooks
├── resultats/           # 11 model reports + BILAN.md comparison + SYNTHESE.md
├── tests/smoke_test.py  # integration test: 11 models × 2 datasets
└── main.py              # CLI + interactive menu
```

## Methodology notes

Reproducibility and honest evaluation were treated as first-class requirements:

- **`seed = 42`** everywhere; the composite formula was fixed before any run and never changed.
- **Zero leakage**: records split before pairs; vocabulary fitted on the training split only; the holdout dataset is evaluated with the source vocabulary and never trained on.
- **Small test sets are flagged, not hidden**: the 38-pair restaurant test produces several composites ≈ 1.00, reported as *not significant* and decided by 6-fold cross-validation instead.
- **Known limitations are documented** in [`resultats/BILAN.md`](resultats/BILAN.md) §8 — including three under-budgeted Optuna studies and one model whose holdout comparison covers a single source.

> Technical documentation under [`doc/`](doc/), [`FicheTechnique/`](FicheTechnique/) and [`resultats/`](resultats/) is written in French.

## License

[MIT](LICENSE)

## Contact

**Klouche Yacine** — MSc Information Systems & Web Technologies, Université d'Oran 1 Ahmed Ben Bella
GitHub: [@klouche-yacine](https://github.com/klouche-yacine)
