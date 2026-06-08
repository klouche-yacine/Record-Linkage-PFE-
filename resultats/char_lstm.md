# Fiche d'audit — char_lstm (LSTM unidirectionnel + BPTT ★★★)

> Audit MASTER · device=cpu. Objectif acc+prec>80%. Cas d'école **UNDERFIT lr** sur amazon.

## 0 — SYNTHÈSE & DÉCISION

| Dataset | best_loss | Meilleur réel objectif | Décision |
|---------|-----------|------------------------|----------|
| Restaurants | focal 0.946 (P=1.000) | bce/focal ✅ | **DEPLOY** — CV 0.944±0.033 STABLE |
| Amazon **normal** | focal 0.772 ⚠ | **aucun** (AUC 0.78-0.84, collapse) | **RERUN requis** |
| Amazon **tuned** | triplet 0.889 | **triplet@0.78 P0.81/R0.92/acc0.90** ✅ | DEPLOY (tuné) |

**Diagnostic central : amazon normal est en UNDERFIT lr.** Le tuning (qui trouve un meilleur lr) le RÉPARE → preuve que le rerun CLAUDE.md §12 est justifié.

## 1 — NORMAL
- **Restaurants** : focal 0.946★ (P=1.000, sgap 0.289 fort). bce 0.864. ⚠ contrastive (P=0.667, 7 FP) et triplet (P=0.714, 6 FP) **ratent l'objectif** — seuil 0.85 trop haut/séparation. Mais focal=best → DEPLOY.
- **Amazon normal = cassé** : focal 0.772 mais **P=0.465** (213 FP), bce P=0.428 (257 FP), **contrastive COLLAPSE** (sgap 0.022, P=0.333, 392 FP), triplet P=0.376. **ep★=1-2/60, AUC 0.78-0.84, threshold 0.65 (vieille valeur)**.

## 2 — PLOTS + LOG (ouverts)
- `score_distribution` bce amazon : positifs ET négatifs **étalés sur tout [0.5–1.0]**, fortement mêlés → séparation insuffisante (pas un collapse de saturation, un sous-entraînement). 
- Log : `ep★=2`, `threshold=0.65`, AUC 0.805 → **UNDERFIT lr=1e-3 : le modèle converge avant d'apprendre** (MIT L1).

## 3 — SWEEP OBJECTIF (amazon)
- **normal : AUCUN seuil n'atteint acc+prec>80%** (AUC trop basse, plage scores écrasée pour contrastive rng=0.16). Irrécupérable par seuil → **besoin d'un vrai rerun**.
- **tuned : bce@0.71 ✅, focal@0.78 ✅, triplet@0.78 P0.81/R0.92/acc0.90 ✅** (contrastive reste ✗). Le bon lr débloque AUC 0.95.

## 4 — TUNED + K-FOLD
- Tuned restaurants : contrastive 0.976, bce 0.975 (récupèrent les FP du normal). 
- Tuned amazon : triplet 0.889 (Δ vs normal **+0.117** = plus gros gain tuning du projet, `comparison_master` §2). Prouve que l'archi est saine, c'est le lr normal qui était faux.
- K-fold restaurants : focal 0.944±0.033 STABLE.

## 5 — HOLDOUT — absent.

## 6 — CAUSE RACINE — config auto-contradictoire (preuve TPE)

La config normale amazon a été "corrigée" sous l'étiquette **C1 = OVERFIT** (`dropout 0.25→0.40`, `wd 1e-5→1e-4`). Mais le symptôme réel (**ep★=2, AUC 0.80, threshold_analysis plat à F1~0.63**) est un **UNDERFIT lr** : `lr=1e-3` converge avant d'apprendre, et la régularisation empilée par-dessus l'aggrave.

**Le TPE (gain +0.117) a inversé C1** — params gagnants vs normal :

| param | normal (C1) | TPE gagnant (best_params) | sens |
|-------|-------------|---------------------------|------|
| lr | 1.0e-3 | **3.1e-4 (bce) / 5.1e-4 (trip)** | ÷2 à ÷3 |
| dropout | 0.40 | **0.247 / 0.225** | ÷~1.7 (≠ overfit) |
| weight_decay | 1.0e-4 | **9e-4 (bce) / 4e-5 (trip)** | allégé sur le best |
| warmup | 5 | **7 / 11** | ×2 |
| scheduler | cosine | plateau (bce) / cosine (trip) | — |
| threshold | 0.70 | 0.75 (bce) / 0.81 (trip) | recalibré post-conv |

→ Le tuning a **retiré la sur-régularisation que C1 avait ajoutée**. C1 = mauvais diagnostic.

## 7 — TABLE D'ACTIONS (rerun data-driven, calé sur le TPE)

```yaml
# amazon_google.yaml — char_lstm.training
lr:            1.0e-3 → 4.0e-4     # UNDERFIT ep★=2 (TPE 3-5e-4)
dropout:       0.40   → 0.25       # C1 mal diagnostiqué (TPE 0.22-0.25)
weight_decay:  1.0e-4 → 5.0e-5     # alléger L2 (TPE 4e-5)
warmup_epochs: 5      → 8          # conv progressive (TPE 7-11)
# per-loss threshold post-rerun : threshold_bce 0.75 · threshold_triplet 0.81
```

| # | Cible | Changement | Pourquoi | Prio |
|---|-------|-----------|----------|------|
| **M1** | 🔴 `amazon` char_lstm | les 4 lignes ci-dessus (lr/dropout/wd/warmup) | UNDERFIT, TPE prouve +0.117 | 🔴 P1 |
| **M2** | 🔴 rerun | char_lstm amazon normal après M1 | composite 0.77→~0.89, acc→0.90 | 🔴 P1 |
| **M3** | `restaurants` char_lstm | contrastive/triplet seuil 0.85 mal placé (P 0.667/0.714) | sweep | 🟠 |
| M4 | `amazon` char_lstm | post-rerun : poser threshold_bce 0.75 / threshold_triplet 0.81 | TPE | 🟡 |

## 7 — DÉCISION
- **Restaurants : DEPLOY** (focal, CV stable).
- **Amazon : RERUN (M1) puis DEPLOY** — l'objectif est atteignable (tuned triplet acc 0.90), bloqué par le lr normal. **Cas le plus net du projet pour la valeur du rerun.**
