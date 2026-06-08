# Fiche d'audit — ngram_rnn (GRU léger 2 couches ★★★)

> Audit MASTER · device=cpu. Objectif acc+prec>80%. GRU (2 gates, sans cell state) — léger/rapide.

## 0 — SYNTHÈSE & DÉCISION

| Dataset | best_loss | Meilleur réel objectif | Décision |
|---------|-----------|------------------------|----------|
| Restaurants | focal 0.887 | bce/focal ✅ | **DEPLOY** — CV 0.924±0.008 STABLE (très serré) |
| Amazon **normal** | focal 0.885 (P=0.882) ✅ | focal ✅ (acc 0.908) | **DEPLOY** |
| Amazon **tuned** | triplet 0.929 | **triplet@0.80 P0.86/R0.94/acc0.93** ✅ | **DEPLOY** |

GRU léger mais **efficace** : focal normal atteint déjà l'objectif sur amazon, tuned excellent (acc 0.93). CV le plus resserré après ngram_cnn.

## 1 — NORMAL
- **Restaurants** : focal 0.887★ (P=0.875 équilibré), bce 0.825. ⚠ **triplet COLLAPSE** (sgap 0.022, 22 FP, P=0.421 — connu §10 fix margin) et contrastive P=0.632. focal=best → OK.
- **Amazon normal** : **focal 0.885★ atteint l'objectif** (P=0.882, R=0.837, acc=0.908). bce P=0.760, **contrastive COLLAPSE total** (sgap 0.011, 392 FP), triplet P=0.640.

## 2 — SWEEP OBJECTIF (amazon)
- normal : bce@0.77 P0.81/R0.85 · focal@0.72 P0.81/R0.86/acc0.89 · **contrastive ✗ (rng 0.05 collapse irrécupérable)** · trip@0.79 P0.83/R0.72.
- tuned : **tous ✅** — triplet@0.80 **P0.86/R0.94/acc0.93** · contrastive@0.86 P0.82/R0.89 · bce@0.83 · focal@0.83.

## 3 — TUNED + K-FOLD
- Tuned amazon : triplet 0.929 (Δ **+0.044 gain réel**), contrastive 0.909 (récupère le collapse normal). 
- K-fold restaurants : focal 0.924±0.008 STABLE — **2e plus serré des 11** (GRU léger = peu de variance).

## 4 — HOLDOUT — absent.

## 5 — DIAGNOSTIC PAR LOSS (amazon) + insight margins

| loss | normal | tuned | TPE | lecture |
|------|--------|-------|-----|---------|
| bce | 0.863 (P 0.760) | 0.810 | 0.853 | médiocre |
| focal★ | **0.885 (P 0.882 ✅)** | 0.853 | — | objectif direct |
| contrastive | 0.760 COLLAPSE (sgap 0.011) | 0.909 | 0.894 | tuned récupère |
| triplet | 0.846 (P 0.640) | **0.929★** | 0.929 | meilleur (tuned) |

- **lr déjà corrigé (S20 : 1e-3→5e-4)**, TPE plafond **0.929**, CV **0.924±0.008** (2e plus stable).
- `focal normal` plot : séparation nette (P 0.882). `tuned triplet` : seuil 0.79 dans la vallée.
- **Insight transverse** : restaurants triplet COLLAPSE (sgap 0.022) persiste malgré `margin 1.2` (C3). **TPE a trouvé margin 0.12 (BAS)** → les "margin↑" (C2/C3) vont à contre-sens.

## 6 — TABLE D'ACTIONS

```yaml
# amazon_google.yaml — ngram_rnn
threshold_triplet: 0.75 → 0.79    # tuned 0.929 (sweep @0.80 P0.86/R0.94/acc0.93)
# contrastive normal : lr_contrastive↓ (TPE margin 0.70)
# restaurants.yaml triplet margin 1.2 → tester BAS (TPE 0.12) au lieu de monter
```

| # | Cible | Changement | Pourquoi | Prio |
|---|-------|-----------|----------|------|
| **M1** | 🔴 `amazon` ngram_rnn | `threshold_triplet 0.75→0.79` | tuned acc 0.93 | 🔴 |
| **M2** | 🟠 `amazon` ngram_rnn contrastive | `lr_contrastive↓` (TPE margin 0.70, ≠ 2.5) | COLLAPSE sgap 0.011 (récupéré tuning) | 🟠 |
| **M3** | 🟠 `restaurants` ngram_rnn triplet | margin global 1.2 → **BAS** (TPE 0.12) | COLLAPSE sgap 0.022 ; margin↑ contre-productif | 🟠 |

## 6 — DÉCISION : **DEPLOY ×2** — focal robuste sur les 2 datasets, tuned triplet excellent (0.93). Bon compromis efficacité/performance (GRU léger, CV serré). Collapses contrastive/triplet à corriger (M1/M2) mais ≠ best_loss → non bloquant.
