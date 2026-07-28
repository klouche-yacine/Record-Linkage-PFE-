# FicheTechnique — Index

> Projet : PFE Master 2 Record Linkage · Yacine Nobicho · Université d'Oran 1
> 28 fichiers FINAL · Config v4 · MàJ 2026-06-04 (threshold per-loss · ci_status · build_comparison · 25 skills audit)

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
| [EVALUATOR.md](core/EVALUATOR.md) | `core/evaluator.py` | ~34 métriques, threshold PER-LOSS [v5], ci_status, drift C8, ROBUST-A CI |
| [TRACKER.md](core/TRACKER.md) | `core/tracker.py` | MLflow parent/child, hyperparams filtrés [v1.7], bloc JSON, comparison_master auto |
| [TUNER.md](core/TUNER.md) | `core/tuner.py` | Optuna TPE, 3 stratégies, tuning_best per-stratégie |
| [BUILD_COMPARISON.md](core/BUILD_COMPARISON.md) | `core/build_comparison.py` | **[nouveau]** Génère comparison_master.md (ranking+CI, normal vs tuned, K-fold, holdout) |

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
threshold PER-LOSS ∈ [0.70, 0.95]      # config.get_threshold(model, loss)
```

## Thresholds PER-LOSS × PER-DATASET v5 (source de vérité : spécification projet §2 P6)

`config.get_threshold(model, loss)` résout `threshold_{loss}` → `threshold` per-modèle → global → défaut per-loss, clampé **[0.70, 0.95]**. 88 valeurs (11×4×2) à calibrer depuis `best_threshold_info` (C8 data-driven, drift>0.05 → réaligner). Valeurs proposées : `plan/threshold_perloss_proposed.md`. Tant qu'absent du YAML : fallback per-modèle (rétro-compatible).

## Audit des résultats — 25 skills + comparison_master.md

- **Méthode** : `plan/plan_action_audit.md` (14 critères · 4 méthodes : NORMAL/TUNED/HOLDOUT-NORMAL/HOLDOUT-TUNED).
- **Vue d'ensemble** : `results/{device}/comparison_master.md` (auto). **Lire en premier.**
- **Skills** : `audit-{normal,tuned,holdout-normal,holdout-tuned}-*` + `audit-model-complet` + `test-direct-ab`.
- **Fiches d'analyse** : `resultats/{model}.md` (supprimées 2026-06-04, à refaire avec les nouvelles skills).
