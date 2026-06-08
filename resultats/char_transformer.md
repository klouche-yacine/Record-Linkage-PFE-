# Fiche d'audit — char_transformer (Transformer Pre-LN + CLS + PE ★★★★★)

> Audit MASTER · device=cpu. Objectif acc+prec>80%. Modèle le + complexe — **tuning catastrophique**.

## 0 — SYNTHÈSE & DÉCISION

| Dataset | best_loss | Meilleur réel objectif | Décision |
|---------|-----------|------------------------|----------|
| Restaurants | bce 0.917 | ⚠ aucun au seuil (P<0.80) | DEPLOY avec réserve — CV 0.907±0.021 |
| Amazon **normal** | bce 0.841 ⚠ | bce/focal ✅ (R~0.76) | **REVIEW** |
| Amazon **tuned** | bce 0.692 💥 | **COLLAPSE total** | **REJECT** |

**Le tuning DÉTRUIT le modèle** (composite 0.84→0.69, −0.150). Sur-paramétré pour le signal : attention char saturée.

## 1 — NORMAL
- **Restaurants** : bce 0.917★ (R=0.938) mais **P=0.789 ❌** (4 FP, seuil 0.85), focal P=0.750, contrastive faible 0.667, triplet P=0.571. **Aucune loss n'atteint prec>0.80 au seuil stocké** — composite élevé masque une precision limite.
- **Amazon normal** : bce 0.841★ (P=0.773 ❌), focal **✅ (P=0.811)**, **contrastive COLLAPSE** (sgap 0.078), triplet (sgap 0.184, P=0.500).

## 2 — PLOTS (ouverts) — collapse visuel
`score_distribution` bce **tuned** : positifs ET négatifs **écrasés à ~1.0** (spike unique), seuil 0.83 à gauche de tout → **tout prédit positif** (P=0.333, 392 FP). Saturation totale du Transformer. sgap=0.009.

## 3 — SWEEP OBJECTIF (amazon)
- normal : bce@0.79 P0.81/R0.76 ✅ · focal@0.74 P0.80/R0.78 ✅ · cont ✗ · trip ✗.
- **tuned : bce ✗ (rng 0.10, P0.35 COLLAPSE) · focal ✗ (rng 0.34)** → tuned irrécupérable.

## 4 — TUNED + K-FOLD
- **Tuned amazon = REJECT** : bce 0.692 / focal 0.687, COLLAPSE (sgap 0.009-0.030). Δ **−0.150** (pire régression du projet, `comparison_master` §2). TPE a poussé le Transformer en saturation.
- K-fold restaurants : bce 0.907±0.021 STABLE (mais moyenne la + basse des 11).

## 5 — HOLDOUT — absent.

## 6 — DIAGNOSTIC (⑩ capacité)
Transformer (num_heads, num_layers déjà réduits §10c C6 : 4→2, 2→1) reste **sur-capacité** pour vocab char + petits datasets. Score saturé (restaurants scores ~0.9-1.0, plage écrasée). L'attention pure char n'apporte pas vs CNN/ngram ici.

## 7 — DIAGNOSTIC PAR LOSS + SATURATION (mesurée)

| loss | normal | tuned | note |
|------|--------|-------|------|
| bce★ | 0.841 (P 0.773) | **0.692 COLLAPSE** | tuned saturé |
| focal | **0.834 (P 0.811 ✅)** | 0.687 COLLAPSE | normal = objectif |
| contrastive | 0.652 COLLAPSE (sgap 0.078) | — | faible |
| triplet | 0.751 (P 0.500) | — | faible |

**Saturation mesurée** (médiane scores) : tuned bce **0.986** (min 0.897 → tout ~1.0 = collapse) · restaurants bce 0.86 (négatifs montent à 0.88 → 4 FP → P 0.789) · amazon normal focal 0.62 (OK, P 0.811). Transformer **sur-confiant** ; tuné → embeddings alignés → scores→1.0 → collapse. Plots confirment.

**Leçon** : ★★★★★ battu par ngram_cnn ★★. Capacité déjà réduite (C6) mais sature. Sur-paramétré.

## 8 — TABLE D'ACTIONS

```yaml
# amazon_google.yaml — char_transformer
# 1. INTERDIRE tuning (ou borner TPE : lr_max 1e-3, dropout_min 0.3) → tuning sature/collapse
label_smoothing: 0.05 → 0.10     # anti-saturation ; idéal = temperature scaling (code)
threshold_focal: 0.75 → 0.72     # focal normal = meilleure loss objectif
```

| # | Cible | Changement | Pourquoi | Prio |
|---|-------|-----------|----------|------|
| **M1** | 🔴 `amazon` char_transformer | **interdire/borner le tuning** | tuned COLLAPSE saturation −0.150 | 🔴 |
| **M2** | 🟠 both char_transformer | `label_smoothing 0.05→0.10` (anti-saturation) | médiane scores 0.86-0.99, precision limitée | 🟠 |
| **M3** | 🔴 méthodo | **normal focal uniquement** (P 0.811), jamais tuned | REJECT | 🔴 |
| M4 | 📌 `CLAUDE.md §8` | char_transformer tuned = REJECT | collapse | 🟡 |

## 9 — DÉCISION
- **Restaurants : DEPLOY avec réserve** (bce 0.917 mais P 0.789 < objectif — saturation, annoter).
- **Amazon : DEPLOY normal focal (P 0.811 ✅) · REJECT tuned** (collapse −0.150). Le plus complexe ≠ le plus performant — limite de la capacité (soutenance MIT L1).
