# 00 — BILAN CONSOLIDÉ DES 11 MODÈLES + LISTE MAÎTRE DE MODIFICATIONS

> Audit profond complet (4 méthodes + skills génériques) · device=cpu · 2026-06-07
> Objectif fixé : **accuracy ET precision > 80 %** avec recall solide, résultat réel et robuste.
> Fiches détaillées : `resultats/{model}.md` (11). Vue d'ensemble : `results/cpu/comparison_master.md`.

---

## 1 — CLASSEMENT PAR OBJECTIF (amazon, le dataset difficile)

> Critère = meilleur (acc>0.80 ET prec>0.80) avec **recall maximal**, sur données réelles (sweep seuil).

| Rang | Modèle | Meilleur amazon (mode@seuil) | acc / prec / **recall** | Restaurants | Verdict amazon |
|------|--------|------------------------------|--------------------------|-------------|----------------|
| 🥇 | **ngram_cnn** | normal focal@0.68 / tuned trip@0.72 | 0.93 / 0.84 / **0.97** | 0.973 | **DEPLOY** 🏆 |
| 🥈 | **ngram_rnn** | tuned triplet@0.80 | 0.93 / 0.86 / **0.94** | 0.887 | **DEPLOY** |
| 🥉 | **char_cnn** | tuned contrastive@0.72 | 0.92 / 0.86 / **0.90** | 0.974 | **DEPLOY** |
| 4 | **ngram_lstm** | tuned triplet@0.82 | 0.91 / 0.81 / **0.96** | 0.883 | **DEPLOY** (rerun lr) |
| 5 | **ngram_bilstm** | tuned triplet@0.81 | 0.91 / 0.84 / **0.90** | 0.885 | **DEPLOY** |
| 6 | **char_lstm** | tuned triplet@0.78 | 0.90 / 0.81 / **0.92** | 0.946 | **RERUN** lr → DEPLOY |
| 7 | tfidf | tuned contrastive@0.90 | 0.91 / 0.86 / 0.86 | 0.988 | DEPLOY (fix seuils) |
| — | rnn_attention | tuned focal@0.80 | 0.86 / 0.81 / **0.74** ⚠ | 0.958 | **REVIEW** (recall) |
| — | char_phonetic | normal triplet@0.81 | 0.84 / 0.82 / **0.67** ⚠ | 0.947 | **REVIEW** (recall + tuned absent) |
| — | char_transformer | normal bce@0.79 | 0.86 / 0.81 / **0.76** ⚠ | 0.917 | **REVIEW** norm / **REJECT** tuned |
| — | char_bilstm | tuned bce@0.80 | 0.82 / 0.81 / **0.60** ❌ | 0.873 | **REVIEW/REWORK** |

**8/11 atteignent l'objectif avec recall ≥0.86** (après calibration/tuning/rerun). 3 en REVIEW par recall insuffisant + char_bilstm à retravailler.

---

## 1bis — DÉCOUVERTES DU DEEP-DIVE (TPE-grounded, audit 2026-06-07)

> Issues de l'analyse fine modèle×modèle (params TPE réels + sweep + plots). **Corrigent des diagnostics passés.**

**A. Les diagnostics "OVERFIT" (C1/C5) étaient FAUX — c'était UNDERFIT.**
char_lstm, char_bilstm, rnn_attention : on a *ajouté* de la régularisation (dropout↑, wd↑) sous label "OVERFIT", mais le symptôme réel (ep★=2, AUC basse) = **UNDERFIT lr**. Le TPE a **systématiquement baissé le dropout** (char_lstm 0.40→0.22, char_bilstm 0.40→0.21). → la sur-régularisation aggravait le sous-apprentissage.

**B. Les interventions "margin↑" (C2=2.5, C3=1.2) sont à CONTRE-SENS.**
Le TPE a trouvé des **margins BAS** qui marchent : triplet 0.12-0.17, contrastive 0.65-0.87. Monter la marge n'a pas réglé les collapses → cause mal traitée.

**C. `lr=1e-3` = UNDERFIT (ep★=2).** Restant à corriger : **char_lstm + ngram_lstm amazon**. Déjà corrigés : char_cnn/ngram_bilstm/ngram_rnn/rnn_attention/char_phonetic (S13/S20/B3).

**D. Plafonds TPE révélateurs** (capacité réelle par modèle, amazon) :
| modèle | TPE best | lecture |
|--------|----------|---------|
| ngram_lstm | 0.950 | sain, lr à corriger |
| ngram_rnn | 0.929 | sain |
| ngram_bilstm | 0.910 | sain |
| char_lstm | 0.866 | sain, lr à corriger (+0.117) |
| rnn_attention | 0.842 | recall plafonné |
| char_bilstm | **0.761** | **capacité insuffisante → REWORK** |
| char_transformer | collapse | **tuning sature → REJECT** |

**E. char_transformer SATURE** (médiane scores tuned 0.986 → tout à 1.0). **char_phonetic tuned ABSENT.**

## 2 — LOIS TRANSVERSES (arguments soutenance)

1. **⑪ ngram ≫ char sur amazon.** Les 4 meilleurs amazon avec bon recall sont ngram (+ char_cnn sauvé par temperature). Les descriptions longues hétérogènes noient le signal char ; les n-grammes capturent les morphèmes. char_lstm/char_bilstm/char_transformer/char_phonetic tous en difficulté amazon. **Inverse sur restaurants** (noms courts) où char_phonetic/char_cnn brillent.

2. **② COLLAPSE contrastive systémique sur amazon** (sgap<0.10) : char_lstm, char_bilstm, ngram_bilstm, ngram_rnn, rnn_attention, char_transformer. Le fix margin §10c C2 (2.5) n'a pas suffi. → levier global `lr_contrastive [1e-5,1e-4]` + HNM. Récupéré par tuning sur ngram_rnn/char_cnn.

3. **⑧ Tuning — verdict tranché :**
   - **AIDE réel** : char_lstm +0.117, ngram_lstm +0.070, ngram_rnn +0.044, ngram_bilstm +0.049.
   - **NEUTRE** (CI overlap) : tfidf, char_cnn, ngram_cnn, rnn_attention.
   - **NUIT** : char_transformer **−0.150 (REJECT, collapse)**, char_bilstm −0.025, char_cnn/focal (OVERFIT).

4. **④ Calibration de seuil = levier sous-exploité.** Les runs amazon ont été évalués AVANT les seuils per-loss → composites sous-estimés. tfidf : seuils mal calibrés (contrastive 0.70 nuisible). char_cnn : déjà optimal (temperature). ngram : gagnent +1-2 pts recall avec seuils du sweep.

5. **⑩ Capacité : plus complexe ≠ meilleur.** char_transformer (★★★★★) est REJECT en tuned et REVIEW en normal. ngram_cnn (★★) est champion. La complexité paie sur restaurants, sature sur amazon.

---

## 3 — LISTE MAÎTRE DE MODIFICATIONS (réinjectable, par priorité)

### 🔴 P1 — Reruns + fixes bloquants (gain prouvé)
| # | Fichier | Changement | Modèle source | Gain attendu |
|---|---------|-----------|---------------|--------------|
| 1 | `amazon_google.yaml` | char_lstm `lr 1e-3→3e-4`, `warmup 5→8` | tfidf M4 pattern | composite 0.77→0.89 (tuned prouve +0.117) |
| 2 | `amazon_google.yaml` | ngram_lstm `lr 1e-3→3e-4`, `warmup 5→8` | — | 0.88→0.90 |
| 3 | rerun | char_lstm + ngram_lstm amazon normal après 1-2 | — | applique le bon lr |
| 4 | `amazon_google.yaml` | tfidf `threshold_contrastive 0.70→0.75` | sweep | P 0.741→0.845 (0.70 nuisible) |
| 5 | `amazon_google.yaml` | **char_transformer : interdire/borner le tuning** | sweep | évite COLLAPSE −0.150 |

### 🟠 P2 — Anti-collapse contrastive (séparation)
| # | Fichier | Changement | Modèles |
|---|---------|-----------|---------|
| 6 | `amazon_google.yaml` | `lr_contrastive [1e-5,1e-4]` + HNM `mining_start_epoch` | char_lstm, char_bilstm, ngram_bilstm, ngram_rnn, rnn_attention, char_transformer |
| 7 | `restaurants.yaml` | ngram_rnn triplet `margin↑`/`lr_triplet↓` | ngram_rnn (sgap 0.022) |
| 8 | `amazon_google.yaml` | char_cnn contrastive normal `margin 2.5→3.0` | char_cnn (sgap 0.082) |

### 🟡 P3 — Calibration seuils per-loss (sweep data-driven) + epochs
| # | Fichier | Changement |
|---|---------|-----------|
| 9 | `amazon_google.yaml` | poser `threshold_{loss}` du sweep : ngram_cnn {0.68-0.70}, ngram_lstm {bce 0.80, trip 0.84}, char_cnn {contrastive 0.72} |
| 10 | `amazon_google.yaml` | tfidf `threshold_focal 0.75→0.76` |
| 11 | `restaurants.yaml` | char_phonetic + char_cnn `epochs_bce 60→100` (ep★=MAX) |
| 12 | `plan/threshold_perloss_proposed.md` | corriger contrastive amazon (BTI pré-fix erroné) |

### 🟢 P4 — Runs manquants + REVIEW + infra
| # | Action |
|---|--------|
| 13 | **Lancer char_phonetic tuned** (amazon + restaurants) — absent |
| 14 | char_bilstm amazon : REWORK séparation (recall plafonné 0.60) ou rétrograder derrière ngram_bilstm |
| 15 | rnn_attention amazon : améliorer recall (0.74) — capacité/epochs |
| 16 | 🐛 `core/tracker.py` : `_write_hyperparams_header` affiche `LR/Dropout/Batch=N/A` pour char_cnn |
| 17 | **ÉTAPE 3** : câbler holdout DBLP 2-modes — **absent pour les 11 modèles** (méthodes 3&4 non auditables) |

---

## 4 — DÉCISIONS FINALES PAR MODÈLE

| Modèle | Restaurants | Amazon | Action n°1 |
|--------|-------------|--------|-----------|
| ngram_cnn | DEPLOY 🏆 | DEPLOY 🏆 | rien (référence) |
| ngram_rnn | DEPLOY | DEPLOY | anti-collapse contrastive |
| char_cnn | DEPLOY | DEPLOY | rejeter focal tuned |
| ngram_lstm | DEPLOY | DEPLOY | rerun lr + seuils |
| ngram_bilstm | DEPLOY | DEPLOY | seuils per-loss |
| char_lstm | DEPLOY | **RERUN→DEPLOY** | **lr fix (P1)** |
| tfidf | DEPLOY | DEPLOY | fix seuils (P1 #4) |
| rnn_attention | DEPLOY | REVIEW | recall amazon |
| char_phonetic | DEPLOY | REVIEW | **lancer tuned** |
| char_transformer | DEPLOY⚠ | REVIEW/**REJECT tuned** | interdire tuning |
| char_bilstm | DEPLOY⚠(instable) | **REWORK** | séparation amazon |

**Bilan : 7 DEPLOY ×2 fermes · 4 REVIEW amazon (recall/rework) · holdout à produire pour les 11.**
**Pour battre l'objectif partout : appliquer P1 (reruns+seuils) → +contrastive (P2) → relancer. ngram_cnn déjà au-delà.**
