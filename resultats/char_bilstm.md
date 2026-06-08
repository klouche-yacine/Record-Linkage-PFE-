# Fiche d'audit — char_bilstm (BiLSTM + R-Drop + grad_accum ★★★★)

> Audit MASTER · device=cpu. Objectif acc+prec>80%. **Modèle le plus faible sur amazon + seul INSTABLE en CV.**

## 0 — SYNTHÈSE & DÉCISION

| Dataset | best_loss | Meilleur réel objectif | Décision |
|---------|-----------|------------------------|----------|
| Restaurants | focal 0.873 | bce/focal/contrastive ✅ | DEPLOY ⚠ **CV 0.934±0.047 INSTABLE** |
| Amazon **normal** | focal 0.789 ⚠ | bce@0.87 mais R=0.62 (faible) | **REVIEW / REWORK** |
| Amazon **tuned** | contrastive 0.764 ⚠ | bce@0.80 R=0.60 seulement | **REVIEW** (tuning régresse −0.025) |

**Le maillon faible.** Amazon : aucune loss n'atteint acc+prec>80% **avec un recall correct**. Le tuning n'aide pas (régression). Seul modèle **INSTABLE** au K-fold.

## 1 — NORMAL
- **Restaurants** : focal 0.873★, contrastive 0.871, bce 0.848 (P=1.000) — objectif OK. triplet P=0.737 rate. 
- **Amazon normal** : focal 0.789★ (P=0.697 ❌), bce P=0.596 (108 FP), **contrastive COLLAPSE total** (sgap 0.012, 392 FP), triplet collapse (sgap 0.068). Seul bce isolé atteint l'objectif au sweep mais **recall 0.62** (insuffisant en record linkage).

## 2 — SWEEP OBJECTIF (amazon) — révèle la faiblesse
- normal : bce@0.87 P0.84/**R0.62** seulement ✅(faible) · focal ✗ · contrastive ✗(rng 0.14 collapse) · triplet ✗.
- tuned : bce@0.80 P0.81/**R0.60** · focal/cont/trip **✗**. → **plafond recall ~0.60-0.62** = char_bilstm ne sépare pas assez sur amazon.

## 3 — TUNED + K-FOLD
- Tuned amazon : contrastive 0.764 (Δ **−0.025 régression**, `comparison_master` §2 → tuning **inutile**). focal tuned collapse (sgap 0.070).
- **K-fold restaurants : bce 0.934±0.047 INSTABLE** (le seul des 11). BiLSTM lourd + R-Drop + grad_accum → variance élevée sur petit dataset.

## 4 — HOLDOUT — absent.

## 5 — DIAGNOSTIC (⑩⑪ capacité × dataset)
Archi la plus lourde (BiLSTM bidir + R-Drop α=0.1 + grad_accum×4) mais **sur-paramétrée pour le signal disponible** : instable en CV (restaurants), sous-séparante en amazon (recall plafonné). Le char vocab + la complexité ne paient pas ici.

## 6 — DIAGNOSTIC PAR LOSS (amazon) + PLAFOND TPE

| loss | normal | tuned | lecture |
|------|--------|-------|---------|
| bce | 0.787 (P 0.596, 108 FP) | 0.742 (P 0.81/R 0.60) | underfit, P&R≥0.80 impossible |
| focal | 0.789★ (P 0.697) | **0.701 COLLAPSE** | best normal <obj ; tuning casse |
| contrastive | **0.693 COLLAPSE** AUC 0.733 | 0.764★ (P 0.605) | embedding effondré (pic unique ~1.0) |
| triplet | 0.713 (P 0.348) | 0.761 (P 0.571) | near-collapse |

**Plafond TPE (80 trials/stratégie)** : bce_focal **0.701** · contrastive **0.759** · triplet **0.761**.
→ Même optimisé à fond, **char_bilstm plafonne à 0.76** (vs char_lstm 0.89, ngram_lstm 0.95). **Problème de CAPACITÉ/séparation, pas de config.** Le `4losses tuned` montre bce+focal devenus orange (tuning régresse).

Cause : "C1 OVERFIT" = faux diagnostic. 4 régularisations empilées (dropout 0.40 + wd 1e-4 + R-Drop 0.1 + grad_accum×4) sur un modèle **UNDERFIT** → BiLSTM bidir + R-Drop sur-lisse → collapse contrastive (AUC 0.73).

## 7 — TABLE D'ACTIONS (REWORK honnête, plafond ~0.80)

```yaml
# amazon_google.yaml — char_bilstm.training (si conservé)
dropout:     0.40 → 0.30     # dé-régulariser (TPE 0.21-0.35)
rdrop_alpha: 0.1  → 0.0      # retirer le sur-lissage (cause collapse contrastive)
threshold:   0.70 → 0.80     # TPE 0.80-0.82
```

| # | Cible | Changement | Pourquoi | Prio |
|---|-------|-----------|----------|------|
| **M1** | 🔴 méthodo | **amazon → déployer ngram_bilstm à la place** (0.91 vs 0.79) | dominé par son clone ngram | 🔴 |
| **M2** | 🟠 `amazon` char_bilstm | dé-régulariser (dropout↓, R-Drop off) si conservé | UNDERFIT mal diagnostiqué, TPE plafond 0.76 | 🟠 |
| **M3** | 🔴 `amazon` char_bilstm | **ne pas déployer le tuné** (régresse −0.025, casse bce+focal) | 4losses tuned | 🔴 |
| **M4** | 🟠 `restaurants` char_bilstm | variance CV : simplifier (R-Drop/grad_accum) | seul INSTABLE 0.047 | 🟠 |
| M5 | 📌 `CLAUDE.md §8` | corriger "amazon char_bilstm DEPLOY 0.7888" → REVIEW | precision 0.70 < objectif | 🟡 |

## 7 — DÉCISION
- **Restaurants : DEPLOY avec réserve** (focal OK mais CV instable — toujours rapporter ±0.047).
- **Amazon : REVIEW / REWORK** — n'atteint pas l'objectif avec recall correct. Recommandation : privilégier **ngram_bilstm** (clone supérieur). Si conservé, M1 obligatoire.
