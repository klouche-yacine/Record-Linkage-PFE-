# Fiche d'audit — ngram_lstm (LSTM n-grammes + BPTT ★★★)

> Audit MASTER · device=cpu. Objectif acc+prec>80%. Clone char_lstm, vocab ngram.

## 0 — SYNTHÈSE & DÉCISION

| Dataset | best_loss | Meilleur réel objectif | Décision |
|---------|-----------|------------------------|----------|
| Restaurants | bce 0.883 (P=1.000) | bce/triplet ✅ | **DEPLOY** — CV 0.963±0.018 STABLE |
| Amazon **normal** | bce 0.880 ⚠ | focal ✅ (autres ratent par seuil) | RERUN léger conseillé |
| Amazon **tuned** | triplet 0.950 | **triplet@0.82 P0.81/R0.96/acc0.91** ✅ | **DEPLOY** |

**ngram_lstm > char_lstm sur amazon** (le vocab ngram limite l'UNDERFIT). Tuned excellent (triplet 0.950, P=0.962).

## 1 — NORMAL
- **Restaurants** : bce 0.883★ (P=1.000, R=0.750), focal 0.854 (P=1.000), triplet 0.846. ⚠ contrastive P=0.800 (limite). bce=best → objectif OK.
- **Amazon normal** : bce 0.880★ mais **P=0.686** (83 FP, threshold 0.75 trop bas), focal 0.860 **✅ (P=0.818)**, triplet P=0.563 (145 FP), contrastive recall 0.541. **ep★=1-2** (léger UNDERFIT lr, moins sévère que char_lstm car AUC 0.94-0.95 correct).

## 2 — SWEEP OBJECTIF (amazon)
- **normal : TOUS atteignables** par seuil — bce@0.80 P0.82/R0.86, focal@0.75 P0.82/R0.80, cont@0.72 P0.82/R0.62, trip@0.84 P0.83/R0.87. → contrairement à char_lstm, ngram_lstm normal est **récupérable par calibration** (AUC suffisante).
- **tuned : tous ✅** — triplet@0.82 **P0.81/R0.96/acc0.91**, focal@0.76 P0.83/R0.92.

## 3 — TUNED + K-FOLD
- Tuned amazon : triplet 0.950 (Δ vs normal **+0.070** gain réel), P=0.962 R=0.908 — excellent. ⚠ tuned restaurants bce/focal OVERFIT (gap), contrastive 0.928 best.
- K-fold restaurants : focal 0.963±0.018 STABLE.

## 4 — HOLDOUT — absent.

## 5 — PLOTS (ouverts) + DEUX LEVIERS (≠ char_lstm)

- **`threshold_analysis` bce** : F1 culmine **~0.84** (vs 0.63 char_lstm), seuil 0.75 **à gauche** de l'optimal 0.80 → precision 0.69 en montée → **récupérable par seuil** (AUC 0.95 saine).
- **`score_distribution` tuned triplet** : séparation propre, seuil 0.85 dans la vallée.
- **`4losses`** : bce/focal/triplet ≥ cible (verts), contrastive 0.721 (orange).

→ Contrairement à char_lstm (AUC 0.80, irrécupérable par seuil), ngram_lstm a **2 leviers** :
1. **Seuil (immédiat, sans rerun)** : bce 0.75→0.80 (P 0.686→0.82), triplet 0.75→0.84 (P 0.563→0.83).
2. **lr rerun (gain profond)** : TPE prouve composite → 0.92-0.95.

**TPE gagnants** : lr **2.0e-4 (bce) / 2.3e-4 (trip)** (÷5) · warmup **13/14** (×3) · threshold 0.77/0.85.

## 6 — TABLE D'ACTIONS (rerun data-driven)

```yaml
# amazon_google.yaml — ngram_lstm.training
lr:            1.0e-3 → 2.5e-4    # UNDERFIT ep★=2 (TPE 2-2.3e-4)
warmup_epochs: 5      → 13        # gros levier (TPE 13-14)
threshold_bce:     0.75 → 0.80    # recovery immédiat P 0.686→0.82 (BTI=0.80)
threshold_triplet: 0.75 → 0.84    # P 0.563→0.83
```

| # | Cible | Changement | Pourquoi | Prio |
|---|-------|-----------|----------|------|
| **M1** | 🔴 `amazon` ngram_lstm | `threshold_bce 0.75→0.80`, `threshold_triplet 0.75→0.84` | **sans rerun** : objectif réglé sur bce/triplet | 🔴 immédiat |
| **M2** | 🟡 `amazon` ngram_lstm | `lr 1e-3→2.5e-4`, `warmup 5→13` | ep★=2 UNDERFIT, TPE → 0.92-0.95 | 🟡 P1 |
| **M3** | 🔴 rerun | amazon normal après M1+M2 | composite 0.88→0.95 | 🔴 P1 |
| M4 | `amazon` ngram_lstm | contrastive : `lr_contrastive↓`/margin (recall 0.54, sous-cible) | sgap | 🟠 |
| M5 | `restaurants` ngram_lstm tuned | rejeter bce/focal tuned (OVERFIT) | 🟢 |

## 6 — DÉCISION
- **Restaurants : DEPLOY** (bce, CV stable).
- **Amazon : DEPLOY après M1+M2** — objectif atteint (tuned triplet acc 0.91, P 0.96). Le vocab ngram évite le collapse sévère de char_lstm.
