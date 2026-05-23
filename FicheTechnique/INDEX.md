# FicheTechnique — Index

> Projet : PFE Master 2 Record Linkage · Yacine Nobicho · Université d'Oran 1
> 27 fichiers FINAL · Config v4 · 2026-05-23

---

## Config (4 fichiers YAML + générateur)

| Fiche | Fichier source | Rôle |
|-------|---------------|------|
| [RESTAURANTS_YAML.md](config/RESTAURANTS_YAML.md) | `config/restaurants.yaml` | Dataset homogène, référence (22 sections, 11 modèles) |
| [AMAZON_GOOGLE_YAML.md](config/AMAZON_GOOGLE_YAML.md) | `config/amazon_google.yaml` | Dataset hétérogène 3 CSV, ROBUST-C mapping_level |
| [DBLP_ACM_YAML.md](config/DBLP_ACM_YAML.md) | `config/dblp_acm.yaml` | Holdout cross-domain, mode=holdout 100% test |
| [GENERATE_CONFIGS.md](config/GENERATE_CONFIGS.md) | `config/generate_configs.py` | Validation croisée des 3 YAML, vérification immuables |

---

## Core (8 modules)

| Fiche | Fichier source | Rôle |
|-------|---------------|------|
| [CONFIG.md](core/CONFIG.md) | `core/config.py` | Seul lecteur YAML, API typée, ROBUST-B cv_fold |
| [PREPROCESSOR.md](core/PREPROCESSOR.md) | `core/preprocessor.py` | Tokenisation char/ngram/text, build_vocab, cache .pt |
| [DATASET.md](core/DATASET.md) | `core/dataset.py` | Split records, pairs, DataLoaders, ROBUST-C mapping_level |
| [LOSSES.md](core/LOSSES.md) | `core/losses.py` | BCE, Focal, Contrastive, Triplet Loss |
| [TRAINER.md](core/TRAINER.md) | `core/trainer.py` | Chef d'orchestre, 4 losses, holdout multi-source, P16b |
| [EVALUATOR.md](core/EVALUATOR.md) | `core/evaluator.py` | ~30 métriques, threshold per-modèle [v4], ROBUST-A CI |
| [TRACKER.md](core/TRACKER.md) | `core/tracker.py` | MLflow parent/child, LoggedModel, Tracing, logs |
| [TUNER.md](core/TUNER.md) | `core/tuner.py` | Optuna TPE, 3 stratégies, tuning_best per-stratégie |

---

## Modèles (11 encodeurs Siamese)

| # | Fiche | Fichier source | Vocab | Spécificité | ★ |
|---|-------|---------------|-------|-------------|---|
| 1 | [TFIDF.md](models/TFIDF.md) | `models/tfidf.py` | text | Baseline needs_fit, MLP résiduel, temperature | ★ |
| 2 | [CHAR_CNN.md](models/CHAR_CNN.md) | `models/char_cnn.py` | char | Conv1D [2,3,4,5], mix_pool, per-BN, temperature | ★★ |
| 3 | [NGRAM_CNN.md](models/NGRAM_CNN.md) | `models/ngram_cnn.py` | ngram | Clone char_cnn, emb_dim=128, n-grammes | ★★ |
| 4 | [CHAR_LSTM.md](models/CHAR_LSTM.md) | `models/char_lstm.py` | char | LSTM unidirectionnel, BPTT, concat_mean_max | ★★★ |
| 5 | [NGRAM_LSTM.md](models/NGRAM_LSTM.md) | `models/ngram_lstm.py` | ngram | Clone char_lstm, emb_dim=128, n-grammes | ★★★ |
| 6 | [CHAR_BILSTM.md](models/CHAR_BILSTM.md) | `models/char_bilstm.py` | char | BiLSTM, R-Drop α=0.1, grad_accum×4 | ★★★★ |
| 7 | [NGRAM_BILSTM.md](models/NGRAM_BILSTM.md) | `models/ngram_bilstm.py` | ngram | Clone char_bilstm, emb_dim=128, HNM | ★★★★ |
| 8 | [NGRAM_RNN.md](models/NGRAM_RNN.md) | `models/ngram_rnn.py` | ngram | GRU léger 2 layers, 2 gates, léger/rapide | ★★★ |
| 9 | [RNN_ATTENTION.md](models/RNN_ATTENTION.md) | `models/rnn_attention.py` | ngram | BiGRU + MultiheadAttention, HNM | ★★★★ |
| 10 | [CHAR_TRANSFORMER.md](models/CHAR_TRANSFORMER.md) | `models/char_transformer.py` | char | TransformerEncoder, PE sinusoïdale, CLS, BOS/EOS | ★★★★★ |
| 11 | [CHAR_PHONETIC.md](models/CHAR_PHONETIC.md) | `models/char_phonetic.py` | text | Dual-path EmbeddingBag char ‖ Soundex jellyfish | ★★★★★ |

---

## Base, entrypoint, viz (3 fichiers)

| Fiche | Fichier source | Rôle |
|-------|---------------|------|
| [BASE.md](models/BASE.md) | `models/base.py` | Classe abstraite SiameseBase, contrat R01-R07, ModelError |
| [PLOTS.md](viz/PLOTS.md) | `viz/plots.py` | 15 graphiques G01-G15, diagnostic visuel |

---

## Fiche hyperparamètres

| Fiche | Contenu |
|-------|---------|
| [fiche_hyperparametre.md](fiche_hyperparametre.md) | Tous les hyperparamètres des 11 modèles × 2 datasets — ROBUST-A/B/C, thresholds v4 calibrés |

---

## Légende statuts

- ✅ FINAL — fichier complet, smoke test 22/22 PASS, config v4
- ⏳ — en cours (ne doit plus apparaître — tous les fichiers sont FINAL depuis 2026-05-23)

## Points immuables (ne jamais modifier)

```
seed = 42                              # partout
composite = 0.40×AUC + 0.40×F1 + 0.20×Recall  # jamais modifié
PAD_IDX=0  UNK_IDX=1  BOS_IDX=2  EOS_IDX=3    # ordre FIXE
threshold fallback global = 0.8        # metric.threshold YAML
```

## Thresholds per-modèle v4 (source de vérité : CLAUDE.md §2 P6)

| Modèle | Restaurants | Amazon |
|--------|------------|--------|
| tfidf | 0.80 | 0.75 |
| char_cnn | 0.70 | 0.70 |
| ngram_cnn | 0.75 | 0.70 |
| char_lstm | 0.85 | 0.65 |
| ngram_lstm | 0.85 | 0.75 |
| char_bilstm | 0.85 | 0.70 |
| ngram_bilstm | 0.75 | 0.75 |
| ngram_rnn | 0.80 | 0.75 |
| rnn_attention | 0.85 | 0.70 |
| char_transformer | 0.85 | 0.75 |
| char_phonetic | 0.70 | 0.75 |
