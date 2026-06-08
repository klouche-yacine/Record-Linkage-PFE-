# Fiche d'audit — ngram_cnn (Conv1D n-grammes + temperature ★★) 🏆

> Audit MASTER · device=cpu · skills : audit-model-complet + evaluating-models + analyzing-errors + audit-normal-visuals + sweep.
> Objectif : accuracy ET precision > 80 %. **Clone de char_cnn avec vocab ngram + emb_dim=128.**

## 0 — SYNTHÈSE & DÉCISION — 🏆 CHAMPION

| Dataset | best_loss | Meilleur réel objectif | Décision |
|---------|-----------|------------------------|----------|
| Restaurants | triplet 0.973 (n) · 1.000 (t) | toutes ✅ | **DEPLOY** — CV **0.976±0.004** (le + stable des 11) |
| Amazon | triplet 0.950 (n & t) | normal focal@0.68 P0.87/R0.94/**acc0.93** · tuned triplet@0.72 P0.84/R0.97/**acc0.93** | **DEPLOY** 🏆 |

**Meilleur modèle du projet sur amazon.** Les 4 losses atteignent l'objectif **dans les 2 modes** — seul modèle dans ce cas. Le vocab ngram capte les morphèmes des descriptions longues là où le char dilue.

## 1 — NORMAL
- **Restaurants** : triplet 0.973 (P=1.000), contrastive 0.946 (P=1.000), bce/focal 0.932. Tous GOOD, objectif atteint. ep★ sains.
- **Amazon** : triplet 0.950★ (R=0.959), bce 0.943, focal 0.926, contrastive 0.913 — **les 4 ≥0.91, aucun collapse** (contrairement à tous les autres modèles amazon). sgap 0.127-0.160 sains.

## 2 — PLOTS (ouverts)
`score_distribution` triplet amazon : **séparation bimodale nette** — négatifs ~0.6, positifs ~0.9, vallée franche, seuil 0.75 bien placé. C'est la référence visuelle du GOOD. (vs collapses des autres modèles char).

## 3 — SWEEP OBJECTIF (amazon, données réelles)
Tous seuils-optimaux atteignent acc+prec>80% avec **recall élevé (0.88-0.98)** :
- normal : bce@0.69 P0.81/R0.96 · focal@0.68 P0.87/R0.94 · cont@0.69 P0.86/R0.88 · trip@0.69 P0.82/R0.97
- tuned : trip@0.72 **P0.84/R0.97/acc0.93** · cont@0.68 P0.81/R0.98 · bce@0.66 · focal@0.69
- ⓘ Seuils stockés (0.70-0.78) légèrement hauts vs optimal (0.66-0.72) → calibration per-loss apporterait +1-2 pts recall.

## 4 — TUNED + K-FOLD
- Tuned amazon : triplet 0.951, **sgap montés à 0.31-0.33** (séparation renforcée). Δ vs normal ≈0 → tuning **neutre** (déjà saturé), CI overlap.
- **K-fold restaurants : triplet 0.976±0.004 — le PLUS STABLE des 11 modèles.** Solidité maximale.

## 5 — HOLDOUT — absent (ÉTAPE 3).

## 6 — TABLE D'ACTIONS

| # | Cible | Changement | Pourquoi | Prio |
|---|-------|-----------|----------|------|
| M1 | `amazon` ngram_cnn | poser `threshold_{loss}` ≈ {bce 0.69, focal 0.68, cont 0.69, trip 0.70} | sweep : +1-2 pts recall vs seuils actuels (0.70-0.78) | 🟢 |
| M2 | méthodo | **modèle de référence DEPLOY** — baseline neuronale à battre | champion amazon+resto, CV le + stable | ✅ |

## 7 — DÉCISION : **DEPLOY ×2** 🏆 — robuste, stable, objectif atteint sur les 4 losses/2 modes. Aucune faiblesse. Le modèle à déployer en priorité sur amazon.
