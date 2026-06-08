# Fiche d'audit — ngram_bilstm (BiLSTM n-grammes + R-Drop + HNM ★★★★)

> Audit MASTER · device=cpu. Objectif acc+prec>80%. Clone char_bilstm, vocab ngram + HNM.

## 0 — SYNTHÈSE & DÉCISION

| Dataset | best_loss | Meilleur réel objectif | Décision |
|---------|-----------|------------------------|----------|
| Restaurants | bce 0.885 | bce/triplet ✅ | **DEPLOY** — CV 0.930±0.029 STABLE |
| Amazon **normal** | focal 0.861 (P=0.913) ✅ | focal ✅ (acc 0.893) | **DEPLOY** |
| Amazon **tuned** | triplet 0.910 | **triplet@0.81 P0.84/R0.90/acc0.91** ✅ | **DEPLOY** |

**Nettement supérieur à son clone char_bilstm sur amazon** (vocab ngram + HNM stabilisent). Objectif atteint, STABLE.

## 1 — NORMAL
- **Restaurants** : bce 0.885★ (P=0.824), triplet 0.880 (sgap 0.283 fort). ⚠ focal OVERFIT (gap), contrastive P=0.765. bce=best → OK.
- **Amazon normal** : **focal 0.861★ atteint l'objectif directement** (P=0.913, R=0.750, acc=0.893). bce P=0.708, **contrastive COLLAPSE** (sgap 0.080, 337 FP), triplet P=0.724.

## 2 — SWEEP OBJECTIF (amazon)
- normal : bce@0.77 P0.80/R0.78 · focal@0.68 **P0.83/R0.85/acc0.89** · cont@0.86 P0.85/R0.68 · trip@0.80 P0.81/R0.71 — **tous atteignables**.
- tuned : triplet@0.81 **P0.84/R0.90/acc0.91** · bce@0.82 · focal@0.83 · cont@0.90 P0.83/R0.76. → tous ✅.

## 3 — TUNED + K-FOLD
- Tuned amazon : triplet 0.910 (Δ **+0.049 gain réel**, `comparison_master` §2). P=0.881 R=0.872 — solide. ⚠ bce/focal tuned sgap faible (0.096-0.098) mais GOOD au seuil.
- K-fold restaurants : focal 0.930±0.029 STABLE.

## 4 — HOLDOUT — absent.

## 5 — DIAGNOSTIC PAR LOSS (amazon) + PLOTS

| loss | normal | tuned | TPE | lecture |
|------|--------|-------|-----|---------|
| bce | 0.843 (P 0.708) | 0.824 | 0.833 | médiocre |
| focal★ | **0.861 (P 0.913 ✅)** | 0.833 | — | objectif direct |
| contrastive | 0.779 collapse (337 FP) | 0.854 | 0.840 | faible normal, tuned récupère |
| triplet | 0.816 (P 0.724) | **0.910★** | 0.910 | meilleur (tuned) |

- **`focal` normal** : séparation nette (négatifs piqués 0.5, positifs 0.6-1.0), P=0.913 au seuil 0.75, queue FN en [0.6-0.75] → seuil→0.68 récupère le recall.
- **`contrastive` normal** : chevauchement partiel (sgap 0.080, 337 FP), seuil 0.75 dans la zone — collapse partiel, tuned récupère.
- **lr déjà corrigé (B3 : 5e-4→3e-4, warmup→8)** → pas d'UNDERFIT ep★=2. **TPE plafond 0.910** (archi saine).

## 6 — TABLE D'ACTIONS

```yaml
# amazon_google.yaml — ngram_bilstm
threshold_focal:   0.75 → 0.68    # recall 0.75→0.85 (loss forte normale, sweep @0.68 P0.83/R0.85)
threshold_triplet: 0.75 → 0.81    # tuned triplet 0.910 (deploy)
```

| # | Cible | Changement | Pourquoi | Prio |
|---|-------|-----------|----------|------|
| M1 | 🔴 `amazon` ngram_bilstm | `threshold_focal 0.75→0.68`, `threshold_triplet→0.81` | recall optimal, deploy triplet tuned | 🔴 |
| M2 | 🟠 `amazon` ngram_bilstm | contrastive : `margin` local 0.87 (TPE) vs global 2.5, ou `lr_contrastive↓` | collapse partiel sgap 0.080 (≠ best) | 🟠 |
| M3 | 🟢 `restaurants` ngram_bilstm | focal : `dropout↑/wd↑` (OVERFIT) | gap | 🟢 |

## 6 — DÉCISION : **DEPLOY ×2** — objectif atteint (amazon focal normal direct, triplet tuned 0.91). Choix recommandé sur la famille BiLSTM (>> char_bilstm). Seule faiblesse résiduelle : contrastive normale (non bloquant, ≠ best_loss).
