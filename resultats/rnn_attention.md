# Fiche d'audit — rnn_attention (BiGRU + self-attention + HNM ★★★★)

> Audit MASTER · device=cpu. Objectif acc+prec>80%. Fort sur resto, faible sur amazon.

## 0 — SYNTHÈSE & DÉCISION

| Dataset | best_loss | Meilleur réel objectif | Décision |
|---------|-----------|------------------------|----------|
| Restaurants | triplet 0.958 | triplet/focal ✅ | **DEPLOY** — CV 0.950±0.029 STABLE |
| Amazon **normal** | focal 0.825 ⚠ | bce/focal ✅ mais R~0.72-0.74 | **REVIEW** |
| Amazon **tuned** | focal 0.830 ⚠ | focal@0.80 ✅, cont@0.94 ✅ R0.67 | **REVIEW** (tuning ≈ neutre) |

Excellent sur restaurants (triplet 0.958), mais **recall plafonné ~0.74 sur amazon** → REVIEW. L'attention aide peu sur descriptions longues hétérogènes.

## 1 — NORMAL
- **Restaurants** : triplet 0.958★ (R=1.000, sgap 0.235), focal 0.915, contrastive 0.805 (P=1.000) — tous OK, objectif atteint.
- **Amazon normal** : focal 0.825★ (P=0.769 ❌ au seuil), bce OVERFIT (P=0.707), **contrastive COLLAPSE** (sgap 0.019, 392 FP), triplet collapse (sgap 0.089). 

## 2 — SWEEP OBJECTIF (amazon) — recall plafonné
- normal : bce@0.79 P0.80/**R0.72** · focal@0.72 P0.81/**R0.74** · cont ✗ · trip ✗. 
- tuned : focal@0.80 P0.81/**R0.74** · cont@0.94 P0.81/**R0.67** · bce/trip ✗. → l'objectif acc+prec passe mais **recall 0.67-0.74 médiocre**.

## 3 — TUNED + K-FOLD
- Tuned amazon : focal 0.830 (Δ **+0.004 ≈ neutre**, CI overlap). focal tuned OVERFIT (gap), pas d'amélioration réelle.
- K-fold restaurants : focal 0.950±0.029 STABLE.

## 4 — HOLDOUT — absent.

## 5 — DIAGNOSTIC PAR LOSS (amazon) + cause du plateau

| loss | normal | tuned | recall max @P>0.80 | lecture |
|------|--------|-------|--------------------|---------|
| bce | 0.822 OVERFIT (P 0.707) | 0.726 | R 0.72 | plateau |
| focal★ | 0.825 (P 0.769) | 0.830 OVERFIT | R 0.74 | best, plateau |
| contrastive | 0.721 COLLAPSE (sgap 0.019) | 0.817 (P 0.524) | R 0.67 | faible |
| triplet | 0.742 collapse | 0.755 | ✗ | faible |

**TPE plafond 0.842 · recall plafonne 0.72-0.74 partout.**

**Plots** : `focal` amazon → pic négatifs à 0.5 (HNM les écrase) + **bloc de positifs durs coincés en [0.5-0.8]** = irrécupérables → plafond recall visualisé. `triplet` restaurants → positifs tous à 0.85-1.0 (R=1.0).

**Cause** : HNM + focal sur-séparent les négatifs mais n'aident pas les positifs durs des descriptions longues ; attention+mean_pool perd le signal. `epochs_bce=100` déjà essayé → structurel, pas du sous-entraînement. Fort texte court (resto), limité texte long (amazon).

## 6 — TABLE D'ACTIONS
```yaml
# amazon_google.yaml — rnn_attention
hard_negative_mining: true → false   # HNM échange recall↔precision → ↑recall
dropout:              0.35 → 0.27     # C5 "OVERFIT" mal diagnostiqué (TPE 0.27)
threshold_focal:      0.70 → 0.72
```

| # | Cible | Changement | Pourquoi | Prio |
|---|-------|-----------|----------|------|
| M1 | 🟠 `amazon` rnn_attention | **HNM off** + `dropout 0.35→0.27` | recall plafonné 0.74 (HNM le bride) | 🟠 |
| M2 | 🔴 méthodo | amazon → préférer ngram_bilstm/ngram_rnn | recall structurellement limité | 🔴 |
| M3 | 🟡 `amazon` rnn_attention | rejeter focal tuned (OVERFIT) ; contrastive/triplet `lr_contrastive↓` | CI overlap + collapse | 🟡 |

## 6 — DÉCISION
- **Restaurants : DEPLOY** (triplet 0.958, fort).
- **Amazon : REVIEW** — atteint acc+prec mais **recall insuffisant** (0.74) pour du record linkage. Moins bon que les modèles ngram. À retravailler (M1/M2) ou rétrograder derrière ngram_bilstm/ngram_rnn.
