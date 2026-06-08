# Fiche d'audit — char_phonetic (dual-path char ‖ Soundex/Metaphone ★★★★★)

> Audit MASTER · device=cpu. Objectif acc+prec>80%. Seul modèle phonétique. **Pas de run tuned.**

## 0 — SYNTHÈSE & DÉCISION

| Dataset | best_loss | Meilleur réel objectif | Décision |
|---------|-----------|------------------------|----------|
| Restaurants | bce 0.947 (P=0.938) ✅ | bce/focal ✅ | **DEPLOY** — CV 0.947±0.027 STABLE |
| Amazon **normal** | triplet 0.834 ⚠ | tous ✅ mais **R 0.59-0.67** | **REVIEW** (recall limité) |
| Amazon **tuned** | — | **absent** | À LANCER |

Fort sur restaurants (noms propres → la phonétique aide). Sur amazon : precision OK mais **recall plafonné ~0.65** (les features phonétiques perdent l'info sur descriptions longues). **Aucun tuned sur disque.**

## 1 — NORMAL
- **Restaurants** : bce 0.947★ (P=0.938, R=0.938, sgap 0.328 le + fort), focal 0.920. ⚠ **contrastive COLLAPSE** (F1 0.593, 22 FP, P=0.421), triplet P=0.789. ⚠ bce **ep★=60/60 MAX** (encore en montée). bce=best → objectif OK.
- **Amazon normal** : triplet 0.834★ (P=0.633 ❌ au seuil), bce P=0.570 (131 FP), focal P=0.735, contrastive P=0.675. sgap faibles 0.13-0.14.

## 2 — SWEEP OBJECTIF (amazon) — recall plafonné
- normal : bce@0.82 P0.81/**R0.63** · focal@0.77 P0.81/**R0.64** · cont@0.80 P0.81/**R0.59** · trip@0.81 P0.82/**R0.67**. → tous atteignent acc+prec>80% mais **recall ≤0.67** = beaucoup de matches manqués.

## 3 — TUNED + K-FOLD
- **Tuned : ABSENT** (jamais lancé — `comparison_master` §2 le confirme). → audit tuned/holdout-tuned impossible.
- K-fold restaurants : focal 0.947±0.027 STABLE.

## 4 — HOLDOUT — absent.

## 5 — DIAGNOSTIC (⑪ archi × dataset)
Dual-path char+phonétique **brille sur les noms courts** (restaurants : "McDonald"/"MacDonald" → même Soundex, sgap 0.328). Sur amazon (descriptions produit longues), le canal phonétique (réduit à 25 % via `phonetic_ratio` §10c C7) capte peu → recall faible. Adéquation archi×dataset défavorable sur l'hétérogène.

## 6 — DIAGNOSTIC PAR LOSS + PLOTS

| loss | restaurants | amazon (R max @P>0.80) | lecture |
|------|-------------|------------------------|---------|
| bce | **0.947★ (P 0.938 ✅)** | 0.812 (P 0.570) · R 0.63 | fort resto / recall limité amz |
| focal | 0.920 (P 0.933 ✅) | 0.785 (P 0.735) · R 0.64 | idem |
| contrastive | COLLAPSE (F1 0.593) | 0.800 (P 0.675) · R 0.59 | collapse resto |
| triplet | 0.916 (P 0.789) | **0.834★ (P 0.633)** · R 0.67 | best amz, recall limité |

- **`bce` resto** : pic négatifs à 0.5, positifs **tous 0.8-1.0**, vide entre → **sgap 0.328 (le + fort des 11)**. Phonétique brille sur noms.
- **`triplet` amazon** : négatifs ~0.68 / positifs ~0.82 **chevauchés**, bloc de positifs à gauche du seuil → **recall plafonné 0.67**. Canal phonétique (0.25, C7) ne sépare pas le texte long.
- lr déjà corrigé (S20→1e-4). **Tuned ABSENT** → audit tuned/holdout-tuned impossible.

## 7 — TABLE D'ACTIONS

```yaml
# 1. LANCER le tuned (amazon + restaurants) — manquant
# restaurants.yaml — char_phonetic
epochs_bce: 60 → 100              # ep★=60/60 MAX
# amazon_google.yaml — char_phonetic
threshold_triplet: → 0.81         # best loss amz (sweep)
```

| # | Cible | Changement | Pourquoi | Prio |
|---|-------|-----------|----------|------|
| **M1** | 🔴 run | **lancer le tuned amazon + restaurants** | audit incomplet, comparaison impossible | 🔴 |
| **M2** | 🟡 `restaurants` char_phonetic | `epochs_bce: 60→100` | ep★=60/60 MAX | 🟡 |
| **M3** | 🟠 `amazon` char_phonetic | recall : mismatch structurel (phonétique↔texte long) — REVIEW | recall plafonné 0.65 | 🟠 |
| M4 | 🟢 char_phonetic | contrastive resto : margin/HNM (collapse F1 0.593) | sgap | 🟢 |

## 7 — DÉCISION
- **Restaurants : DEPLOY** (bce 0.947, la phonétique paie sur les noms). M2 pour headroom.
- **Amazon : REVIEW + LANCER TUNED** — atteint acc+prec mais recall trop bas (0.65). Audit à compléter (M1). Bon argument soutenance : **symbolique vs neural** (limites des features non-apprises sur texte long).
