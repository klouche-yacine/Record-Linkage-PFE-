# Fiche d'audit — char_cnn (Conv1D multi-kernel + temperature ★★)

> Audit MASTER (4 méthodes + génériques) · device=cpu · données disque 2026-05-24/27
> Skills : `audit-model-complet` → `evaluating-models` + `analyzing-errors` + `audit-normal-visuals` (plots ouverts) + sweep seuil.
> Objectif : **accuracy ET precision > 80 %**, recall solide, résultat réel et robuste.
> Source : metrics.json + run_report.json + **logs run_{loss}.log** + **plots PNG (ouverts)** + cv_report.json.

---

## 0 — SYNTHÈSE & DÉCISION

| Dataset | best_loss (composite) | **Meilleur réel objectif (acc+prec>80%)** | Décision |
|---------|----------------------|-------------------------------------------|----------|
| Restaurants | focal 0.974 | bce/focal/contrastive ✅ (prec 0.88-0.94) | **DEPLOY** — K-fold 0.955±0.015 STABLE |
| Amazon | bce 0.891 (normal) · contrastive 0.917 (tuned) | **contrastive tuned @0.72 : P=0.863 R=0.903 acc=0.920** | **DEPLOY** |

**Verdict clé** : char_cnn **bat la baseline tfidf sur amazon** (0.920 vs 0.908) et — contrairement à tfidf — ses seuils sont **déjà bien calibrés** (la temperature auto-calibre). 3/4 losses normal atteignent l'objectif au seuil stocké, **sans aucune modification**. Le seul vrai problème : **le tuning a cassé la loss focal** (OVERFIT).

---

## 1 — MÉTHODE NORMAL (`audit-normal-complet`)

### Restaurants — normal (test 38 : 16 pos / 22 neg)

| loss | comp | auc | f1 | rec | prec | acc | FP | FN | gap | sgap | ep★/max | conv | statut |
|------|------|-----|----|----|------|-----|----|----|----|------|---------|------|--------|
| bce | 0.947 | 0.989 | 0.909 | 0.938 | 0.882 | 0.921 | 2 | 1 | 0.043 | 0.195 | **60/60** | slow | GOOD |
| focal ★ | 0.974 | 0.994 | 0.941 | 1.000 | 0.889 | 0.947 | 2 | 0 | 0.006 | 0.195 | 53/60 | slow | GOOD |
| contrastive | 0.959 | 0.991 | 0.938 | 0.938 | 0.938 | 0.947 | 1 | 1 | 0.015 | 0.199 | 50/50 | normal | GOOD |
| triplet | 0.937 | 1.000 | 0.842 | 1.000 | **0.727** | 0.842 | 6 | 0 | -0.114 | 0.147 | 2 | fast | GOOD |

- ① **Convergence** : bce atteint **ep★=60/60 (MAX)** + conv=slow → encore en montée, coupé. focal 53/60 idem. Levier : `epochs_bce` ↑.
- ④ triplet : prec **0.727** (6 FP), seuil 0.70 trop bas (BTI=0.75). Mais triplet ≠ best_loss → impact faible.
- **Objectif acc+prec>80% : atteint sur bce/focal/contrastive** (triplet rate par seuil).

### Amazon — normal (test 588 : 196 pos / 392 neg)

| loss | comp | auc | f1 | rec | prec | acc | FP | FN | gap | sgap | ep★/max | statut |
|------|------|-----|----|----|------|-----|----|----|----|------|---------|--------|
| bce ★ | 0.891 | 0.957 | 0.837 | 0.867 | 0.810 | 0.888 | 40 | 26 | 0.081 | 0.143 | 48/100 | GOOD |
| focal | 0.872 | 0.949 | 0.827 | 0.806 | 0.849 | 0.888 | 28 | 38 | 0.051 | 0.120 | 39/60 | GOOD |
| contrastive | 0.749 | 0.838 | 0.709 | 0.653 | 0.776 | 0.821 | 37 | 68 | -0.052 | **0.082** | 9/50 | GOOD⚠ |
| triplet | 0.887 | 0.951 | 0.833 | 0.867 | 0.802 | 0.884 | 42 | 26 | -0.001 | 0.126 | 37/40 | GOOD |

- **Objectif atteint au seuil stocké (0.70) sur bce / focal / triplet** : P=0.81/0.85/0.80, acc=0.888/0.888/0.884. ✅
- ② **contrastive = maillon faible** : sgap **0.082** (near-collapse, malgré margin C2=2.5), composite 0.749 **sous la cible 0.75**, recall 0.653 (68 FN). conv=fast ep★=9 → UNDERFIT séparation.

---

## 2 — LOGS (`run_{loss}.log` — lecture détaillée)

- **🐛 Bug logging** : le bloc HYPERPARAMÈTRES affiche **`LR : N/A · Dropout : N/A · Batch : N/A · WDecay : N/A · Warmup : N/A`** pour char_cnn (seuls EmbDim/MaxEpoch/Patience/GradClip remplis). Traçabilité incomplète → `tracker._write_hyperparams_header` ne mappe pas ces clés pour char_cnn. **À corriger** (M6).
- **amazon bce** (log) : *« Score gap 0.1426 → séparabilité faible — seuil difficile à calibrer »* · *« Seuil optimal post-hoc 0.70 ← aligné ✓ »* · near-FN=[0.65,0.70[ (109), near-FP=[0.70,0.75] (69) → **178 paires near-miss** dans la zone de décision. Décision log = DEPLOY.
- **amazon tuned focal** (log) : auto-diagnostic **`❌ REJECT`** — *« Gap train/val 0.2464 ⚠ overfit »*, *« Score gap 0.0941 distributions quasi-confondues — problème structurel »*, *« seuil post-hoc 0.65 désalignement >0.05 »*. recall effondré 0.459 (106 FN).

## 3 — PLOTS (ouverts — `audit-normal-visuals`)

| Plot | Lecture visuelle |
|------|------------------|
| `score_distribution` bce amazon | scores **comprimés [0.52–0.89]** (temperature), négatifs ~0.6 / positifs ~0.8, **seuil 0.70 pile dans la vallée** → bien placé |
| `threshold_analysis` bce amazon | F1 culmine à 0.70, **croisement Precision/Recall exactement à 0.70** → seuil F1-optimal, temperature auto-calibre |
| `4losses_comparison` amazon | bce 0.891 · focal 0.872 · **contrastive 0.749 (orange, sous cible)** · triplet 0.887 |
| `score_distribution` focal **tuned** | positifs/négatifs **fusionnés** dans [0.6–0.8] → confirme visuellement le collapse OVERFIT |

→ Les plots **confirment** les chiffres : seuils normal bien calibrés, contrastive faible, tuned focal cassé.

## 4 — ANALYSE D'ERREURS + SWEEP (`evaluating-models` + `analyzing-errors`)

**Différence structurelle vs tfidf** : char_cnn bce FP@0.70 → 85 % dans [0.70-0.75], MAIS 0.70 est **déjà F1-optimal** (les TP y vivent aussi). Monter le seuil tuerait le recall. → FP = **vrais cas-frontière** (chevauchement), pas erreur de calibration. tfidf avait ses seuils *sous* l'optimal (récupérables) ; char_cnn est *au* max → seul levier = meilleure séparation.

**Seuil objectif-optimal (sweep données réelles) :**

| | loss | seuil | P | R | F1 | acc | note |
|---|------|-------|---|---|----|----|------|
| Amazon NORMAL | bce/focal/triplet | 0.70 | 0.81/0.85/0.80 | 0.87/0.81/0.87 | 0.84/0.83/0.83 | 0.888 | ✅ déjà optimal |
| | contrastive | — | <0.81 | 0.58-0.69 | — | 0.82 | ❌ séparation insuffisante (sgap 0.082) |
| **Amazon TUNED** | **contrastive** | **0.72** | **0.863** | **0.903** | **0.883** | **0.920** | ★ meilleur global |
| | bce | 0.70 | 0.876 | 0.862 | 0.869 | 0.913 | ✅ (run@0.72 → R 0.781, baisser à 0.70) |
| | triplet | 0.71 | 0.852 | 0.821 | 0.836 | 0.893 | ✅ |
| | focal | — | — | — | — | 0.871 | ❌ OVERFIT, à rejeter |

## 5 — TUNED + K-FOLD

- **Tuned amazon best_loss = contrastive 0.917** (récupère sgap 0.082→0.138). Δ vs normal contrastive **+0.168** = gain réel énorme (la contrastive normale était cassée). **bce tuned** : prec 0.929 acc 0.912, excellent.
- **🔴 focal tuned cassé** : composite 0.707, OVERFIT gap 0.246, recall 0.459. Le TPE a sur-optimisé → réduit la régularisation → overfit. **À rejeter ou re-tuner avec ↑dropout/wd.**
- **Restaurants tuned** : bce/focal/contrastive → 1.000 (test 38, plafond optimiste, CI overlap = non significatif).
- **K-fold restaurants (5 folds)** : bce 0.956±0.013 · focal 0.955±0.016 · contrastive 0.957±0.014 · triplet 0.954±0.018 → **tous STABLE**, confirme la solidité hors petit test.

## 6 — HOLDOUT DBLP — **données absentes** (ÉTAPE 3 non câblée). À produire.

## 7 — CROSS-DATASET (⑪⑭)

| | Restaurants | Amazon | Lecture |
|---|---|---|---|
| best composite | 0.974 | 0.891 (n) / 0.920 (t) | écart 0.05-0.08 |
| sgap | ~0.19 | 0.08-0.14 | séparation chute sur descriptions longues amazon |

→ Robuste mais data-dépendant. La temperature + Conv multi-kernel donnent une **bonne calibration native** (avantage vs tfidf). char_cnn **dépasse la baseline** sur amazon (premier modèle neuronal à le faire nettement).

---

## 8 — TABLE D'ACTIONS HYPERPARAMÈTRES (réinjectable YAML)

| # | Fichier | Modèle·loss | Changement A→B | Critère | Preuve | MIT |
|---|---------|-------------|----------------|---------|--------|-----|
| **M1** 🔴 | `amazon_google.yaml` | char_cnn · **focal tuned** | **rejeter tuned focal** OU re-tuner avec `dropout↑/wd↑` (TPE a sous-régularisé) | ③⑧ | gap 0.246, recall 0.459, composite 0.707 REJECT | L1 |
| **M2** 🟡 | `amazon_google.yaml` | char_cnn · contrastive | `threshold_contrastive: → 0.72` | ④ | sweep tuned : 0.72→acc **0.920** P=0.863 R=0.903 (run@0.70 P=0.777 rate) | L1 |
| **M3** 🟠 | `amazon_google.yaml` | char_cnn · contrastive **normal** | séparation : `margin↑` (2.5→3.0) OU HNM `mining_start_epoch` | ② | sgap 0.082 near-collapse, composite 0.749<cible, recall 0.653 | L2 |
| **M4** 🟡 | `restaurants.yaml` | char_cnn · bce/focal | `epochs_bce: 60 → 100` (+ `epochs_focal`) | ① | ep★=60/60 MAX, conv=slow → encore en montée | L1 |
| **M5** 🟢 | `restaurants.yaml` | char_cnn · triplet | `threshold` triplet 0.70→0.75 | ④ | prec 0.727 (6 FP), BTI=0.75 (impact faible, triplet≠best) | L1 |
| **M6** 🐛 | `core/tracker.py` | logging | `_write_hyperparams_header` : mapper lr/dropout/batch/wd/warmup pour char_cnn (affiche N/A) | ⑦ | traçabilité soutenance | — |
| M7 ℹ️ | — | bce tuned amazon | seuil 0.72→0.70 (équilibre R 0.781→0.862) | ④ | sweep F1opt | L1 |

---

## 9 — DÉCISION FINALE

- **Restaurants : DEPLOY** ✅ — K-fold STABLE, objectif atteint (3/4 losses). Headroom mineur (M4 epochs).
- **Amazon : DEPLOY** ✅ — objectif atteint **sans modif** sur bce/focal/triplet normal (acc 0.888). Pic à **acc 0.920** via contrastive tunée (M2). 1 alerte : **tuned focal à rejeter** (M1), contrastive normale faible (M3).
- **Holdout : EN ATTENTE.**

> **char_cnn > tfidf sur amazon** (0.920 vs 0.908) et mieux calibré nativement (temperature). Progression neuronale validée. Le plafond est désormais la **séparation de la contrastive normale** (sgap 0.082), pas le seuil.
