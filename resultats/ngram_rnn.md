# Résultats — ngram_rnn

> PFE Record Linkage · vocab=ngram · MIT L2 · emb_dim=128 · hidden_dim=128
> Statut : restaurants ✅ · amazon ✅ · dblp holdout ⏳

---

## 0. Identité & architecture

**Spécificité (§6 CLAUDE.md)** : GRU léger sur n-grams de mots ★★★ — `num_layers=2`, architecture plus légère que les BiLSTM.

**Architecture** : `nn.Embedding(vocab_size_ngram, 128) → GRU(128, 128, num_layers=2) → _mean_pool(hidden_states, mask) → F.normalize`. Le GRU (Gated Recurrent Unit) est plus léger que le LSTM — une seule porte de mise à jour + porte de remise à zéro au lieu de la cellule mémoire LSTM. Deux couches empilées (num_layers=2) compensent la capacité réduite par couche. Le vocabulaire n-gram (5000 tokens) capture bigrammes + unigrammes.

**Score** : `(cosine + 1) / 2` → [0, 1] linéaire (SiameseBase standard).

**Référence MIT** : GRU (MIT L2 : variante LSTM sans cellule mémoire, gradient flow plus direct) · N-gram tokenization (MIT L1 : feature engineering) · Mean pooling (MIT L2 : agrégation) · Weight decay (MIT L1 : régularisation L2).

---

## 1. Restaurants — normal

### 1.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| bce | 0.8245 | 0.8864 | 0.8000 | 0.7500 | 0.8571 | 0.8421 | −0.035 | 2/4 | GOOD | DEPLOY |
| **focal ★** | **0.8875** | **0.9062** | **0.8750** | **0.8750** | **0.8750** | **0.8947** | **−0.139** | **2/2** | **GOOD** | **DEPLOY** |
| contrastive | 0.7481 | 0.8097 | 0.6857 | 0.7500 | 0.6316 | 0.7105 | −0.375 | 7/4 | GOOD | REVIEW |
| triplet | 0.8314 | 0.9858 | 0.5926 | 1.0000 | 0.4211 | 0.4211 | −0.532 | 22/0 | GOOD* | REVIEW |

*triplet : sgap=0.022 (<0.05 critique) — COLLAPSE structurel masqué par guard AUC=0.986 (B1 §10c). FP=22 = tous les négatifs sur-seuil.

Jeu de test : 38 paires · pos=16 · neg=22 · threshold=0.80

### 1.2 Interprétation bilan

- **focal** (best_loss) : Prec=Recall=0.875 — **équilibre parfait**. FP=2/FN=2. Gap=−0.139 : val >> train → généralisation native. score_gap=0.226 (>0.20). ep★=28 : convergence normale.
- **bce** : sgap=0.201 (>0.20 borderline sain). FP=2/FN=4 — légèrement moins bon recall. Composite=0.825 sous focal.
- **contrastive** : Composite=0.748 (sous la cible 0.75), FP=7, seuil opt=0.90 vs YAML=0.80 (drift=0.10). REVIEW — le GRU n-gram a du mal à séparer les restaurants similaires avec la loss contrastive et margin=2.0.
- **triplet ⚠ COLLAPSE structurel** : sgap=0.022 (<0.05 critique), FP=22/FN=0, ep★=4 (trop rapide). AUC=0.986 élevé → guard B1 (§10c) a évité le label COLLAPSE, mais les symptômes sont présents : margin=1.2 (C3) insuffisant pour séparer les restaurants similaires avec la loss triplet GRU. Documenté dans §10c.
- **Observation** : bce et focal ont des gaps négatifs (−0.035/−0.139) — le GRU léger avec n-gram généralise naturellement sur restaurants.

### 1.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| bce | [0.661, 0.955] | 0.294 | Large — Recall=0.75 faible |
| **focal ★** | **[0.764, 0.988]** | **0.224** | **Modéré — attendu n=38** |
| contrastive | [0.585, 0.888] | 0.303 | Large — REVIEW confirmé |
| triplet | [0.817, 0.837] | 0.020 | Très étroit — COLLAPSE (Recall=1.0 invariant) |

### 1.4 Lecture des plots

**G06 Score Distribution (focal)** : Positifs groupés [0.80–0.96], négatifs dans [0.55–0.80]. Seuil 0.80 au croisement. Les 2 FP dans [0.80–0.85], les 2 FN dans [0.75–0.79]. Séparation nette — le GRU n-gram crée deux clusters compacts.

**G15 Gap Evolution (focal)** : Gap négatif dès ep=1 et reste stable (−0.14). Le GRU n-gram ne mémorise pas les patterns restaurants — généralisation instantanée. ep★=28 : convergence progressive et stable.

**G06 triplet (COLLAPSE)** : Tous les scores [0.75–1.0] — les positifs ET les négatifs sont compressés vers le haut. Seuil 0.80 laisse tout passer → FP=22 = tous les 22 négatifs classifiés positifs.

### 1.5 score_gap & erreurs

- focal : score_gap=0.226 (**>0.20** — sain). FP=2, FN=2. Équilibre Prec/Recall parfait (0.875/0.875).
- bce : score_gap=0.201 (>0.20 borderline). FP=2/FN=4.
- triplet : score_gap=**0.022** → COLLAPSE (< 0.05 critique). Confirmé §10c B1.
- Drift contrastive : bti=0.90 vs YAML=0.80 (drift=0.10 — non best_loss, C8 non appliqué).

### 1.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.80 | 0.80 | 0.00 | ✅ aligné |
| focal | 0.80 | 0.80 | 0.00 | ✅ aligné |
| contrastive | 0.80 | 0.90 | 0.10 | ⚠ Non best_loss — REVIEW |
| triplet | 0.80 | 0.80 | 0.00 | ✅ (COLLAPSE — threshold non pertinent) |

→ bce et focal parfaitement alignés. Aucune action C8 immédiate.

### 1.7 Décision + MIT

**DEPLOY** ✅ — composite 0.8875 >> cible 0.82.

**MIT L2** : Le GRU léger (MIT L2 : variante LSTM, gradient flow plus direct sans cellule mémoire) + n-grams crée une représentation efficace sur restaurants. Gap négatif (−0.139) prouve la généralisation native : le GRU à 2 couches ne sur-apprend pas les patterns restaurants. Focal loss (MIT L1) + équilibre Prec/Recall parfait → focus optimal sur les 4 near-misses (FP=FN=2).

---

## 2. Amazon-Google — normal

### 2.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| bce | 0.8627 | 0.9224 | 0.8058 | 0.8571 | 0.7602 | 0.8622 | +0.031 | 53/28 | GOOD | DEPLOY |
| **focal ★** | **0.8849** | **0.9353** | **0.8586** | **0.8367** | **0.8817** | **0.9082** | **−0.035** | **22/32** | **GOOD** | **DEPLOY** |
| contrastive | 0.7596 | 0.8991 | 0.5000 | 1.0000 | 0.3333 | 0.3333 | −0.499 | 392/0 | COLLAPSE | REJECT |
| triplet | 0.8459 | 0.9184 | 0.7473 | 0.8980 | 0.6400 | 0.7976 | −0.491 | 99/20 | GOOD | DEPLOY |

Jeu de test : 588 paires · pos=196 · neg=392 · threshold=0.75

### 2.2 Interprétation bilan

- **focal★** (best_loss) : **gap=−0.035 négatif sur Amazon** — exceptionnel, l'un des rares modèles de l'audit à afficher un gap négatif sur Amazon. FP=22/FN=32. Prec=0.882 (excellent). score_gap=0.247 (>0.20). ep★=39 : convergence stable.
- **bce** : sgap=0.262 (>0.20 — meilleur sgap de toutes les losses). Recall=0.857 plus élevé que focal (FN=28 vs 32). FP=53. Composite=0.863 proche de focal.
- **contrastive COLLAPSE** : sgap=0.011 (<0.05 critique), FP=392/FN=0, ep=2. REJECT. Même pattern systématique GRU/LSTM sur Amazon (lr_contrastive=5e-4 + margin=2.5 → effondrement ep=2).
- **triplet** : sgap=0.134 (<0.20 — séparation suffisante mais pas saine), ep=4 UNDERFIT, FP=99 — la loss triplet + GRU converge prématurément sur Amazon. Composite=0.846 (>cible 0.75 → DEPLOY).

### 2.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| bce | [0.831, 0.891] | 0.060 | Fiable |
| **focal ★** | **[0.851, 0.915]** | **0.064** | **Fiable — performances reproductibles** |
| contrastive | [0.748, 0.769] | 0.021 | Très étroit — COLLAPSE (déterministe) |
| triplet | [0.816, 0.873] | 0.057 | Fiable |

### 2.4 Lecture des plots

**G06 Score Distribution (focal)** : Négatifs pic [0.55–0.72], positifs pic [0.75–0.92]. Seuil 0.75 bien positionné. FP=22 dans [0.75–0.82] — négatifs aux bigrammes très similaires. FN=32 dans [0.60–0.74] — produits similaires avec descriptions légèrement différentes. Séparation nette par rapport aux modèles char.

**G15 Gap Evolution (focal)** : **Gap négatif tout au long** — démarre légèrement négatif (−0.02 ep=1) et reste stable (−0.04 ep=39). Aucune remontée. Le GRU n-gram est naturellement régularisé sur Amazon — architecture bien dimensionnée pour ce domaine.

**G06 contrastive** : COLLAPSE confirmé — scores concentrés [0.92–1.00] pour négatifs ET positifs. AUC=0.899 (encore) mais threshold=0.75 laisse tout passer → FP=392 = 100% des négatifs classifiés positifs.

### 2.5 score_gap & erreurs

- focal : score_gap=0.247 (**>0.20** — excellent). FP=22, FN=32.
- bce : score_gap=0.262 (>0.20 — le meilleur de toutes les losses). FP=53 — seuil 0.75 trop permissif pour bce (bti=0.80, drift=0.05).
- contrastive : score_gap=**0.011** → COLLAPSE (< 0.05 critique).
- triplet : score_gap=0.134 (<0.20 — séparation insuffisante). ep=4 UNDERFIT.

### 2.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.75 | 0.80 | 0.05 | Borderline — Optuna explorera |
| focal | 0.75 | 0.75 | 0.00 | ✅ aligné |
| contrastive | 0.75 | 0.75 | 0.00 | COLLAPSE — non pertinent |
| triplet | 0.75 | 0.80 | 0.05 | Borderline — non best_loss |

→ Focal parfaitement aligné. Bce borderline (bti=0.80 vs 0.75 — 5 pts). Aucune action C8 immédiate.

### 2.7 Décision + MIT

**DEPLOY** ✅ — composite 0.8849 >> cible 0.75.

**MIT L2** : Le GRU léger (moins de paramètres que le BiLSTM) évite l'overfit sur Amazon là où les BiLSTM saturent. Gap=−0.035 négatif : preuve que l'architecture GRU num_layers=2 est bien calibrée pour les descriptions Amazon. La légèreté architecturale (MIT L2 : régularisation implicite par la capacité réduite) est un avantage ici — moins de paramètres → moins de mémorisation.

---

## 3. DBLP-ACM — holdout

⏳ À réaliser après le run holdout [4] post-tuned.

---

## 4. K-fold CV (ROBUST-B)

> Restaurants uniquement · cv_fold0 disponible · folds suivants ⏳

### 4.1 Comparaison cv_fold0 vs normal

| Loss | cv_fold0 | normal | Delta |
|------|----------|--------|-------|
| bce | 0.8283 | 0.8245 | **+0.0038** |
| **focal ★** | **0.9321** | **0.8875** | **+0.0446** |
| contrastive | 0.8899 | 0.7481 | **+0.1417** |
| triplet | 0.8373 | 0.8314 | **+0.0059** |

### 4.2 Interprétation fold 0

- **focal** : +4.46 pts (0.8875 → 0.9321) — la redistribution des données du fold permet au GRU n-gram de voir plus de paires positives variées en validation → meilleure généralisation. Confirme que le run normal (0.8875) est **conservateur** : le modèle peut aller plus haut.
- **contrastive** : +14.17 pts (0.7481 → 0.8899) — le collapse restaurants est **fold-dépendant** ! Avec un split différent, contrastive arrive à 0.89, proche de focal. Indique que le collapse triplet/contrastive sur le run normal était lié au split train/val spécifique (paires faciles en val, dures en train).
- **bce / triplet** : +0.38 / +0.59 pts — gains marginaux, comportement stable. Le triplet reste sujet au collapse (COLLAPSE structurel confirmé §1.2) mais le cv_fold0 donne 0.837 > 0.831 normal.
- **Observation clé** : la variance inter-fold pour focal sera révélatrice. Si cv_fold1/fold2/… maintiennent ~0.93, la fiabilité ROBUST-B sera confirmée.

### 4.3 Résultats K-fold complets

| Fold | bce | focal | contrastive | triplet |
|------|-----|-------|-------------|---------|
| fold0 | 0.8283 | 0.9321 | 0.8899 | 0.8373 |
| fold1 | ⏳ | ⏳ | ⏳ | ⏳ |
| fold2 | ⏳ | ⏳ | ⏳ | ⏳ |
| fold3 | ⏳ | ⏳ | ⏳ | ⏳ |
| fold4 | ⏳ | ⏳ | ⏳ | ⏳ |
| **mean ± std** | ⏳ | ⏳ | ⏳ | ⏳ |

> ROBUST-B complet après menu [6] → cv · ngram_rnn · 5 folds.

---

## 5. Tuned (après Optuna)

⏳ À remplir après run tuned [5][6].

| Dataset | best_loss normal | composite normal | composite tuned | delta | Params modifiés |
|---------|-----------------|-----------------|----------------|-------|----------------|
| restaurants | focal | 0.8875 | ⏳ | ⏳ | ⏳ — triplet margin ↑ (collapse structurel) |
| amazon | focal | 0.8849 | ⏳ | ⏳ | ⏳ — lr_contrastive ↓, triplet lr ↓ |

---

## 6. Synthèse

### Avantages

- **DEPLOY sur les 2 datasets** avec **gap négatif sur Amazon** (−0.035) — rare dans l'audit.
- **Équilibre parfait focal restaurants** : Prec=Recall=0.875 — exactement sur la diagonale du tradeoff.
- **score_gap >0.20 sur les 2 datasets** (0.226 restaurants · 0.247 amazon) — séparation métrique saine.
- **Architecture légère GRU** : moins de paramètres que le BiLSTM → régularisation implicite, moins d'overfit sur Amazon.
- **CI amazon fiable** : [0.851, 0.915] — performances stables et reproductibles.

### Limites

- **Triplet restaurants COLLAPSE** : sgap=0.022, FP=22 — margin=1.2 insuffisant pour GRU n-gram restaurants. Loss triplet incompatible avec cette architecture sur datasets homogènes.
- **Contrastive Amazon COLLAPSE** : sgap=0.011, FP=392 — pattern systématique. lr_contrastive=5e-4 + margin=2.5 → effondrement ep=2.
- **Triplet Amazon UNDERFIT** : ep=4 trop rapide, sgap=0.134 (<0.20).
- **Composite restaurants (0.888)** : moins élevé que ngram_cnn (0.974) — le CNN multi-échelle reste supérieur sur les données restaurants homogènes.

### Best loss & pourquoi (MIT)

| Dataset | Best loss | Justification MIT |
|---------|-----------|------------------|
| Restaurants | **focal** | Focal loss (MIT L1) + GRU léger (MIT L2) : Prec=Recall=0.875 (équilibre parfait), gap négatif (−0.139). Le GRU à 2 couches n-gram généralise naturellement. |
| Amazon | **focal** | Gap=−0.035 (négatif sur Amazon — exceptionnel). Prec=0.882, score_gap=0.247 (>0.20). La légèreté GRU (MIT L2) évite l'overfit sur les descriptions longues. |

### Verdict final par dataset

| Dataset | Composite | vs Cible | CI 95% | Décision | Commentaire |
|---------|-----------|---------|--------|---------|-------------|
| Restaurants | 0.8875 | +6.75 pts | [0.764, 0.988] | **DEPLOY** ✅ | Prec=Recall parfait — gap négatif |
| Amazon | 0.8849 | +13.5 pts | [0.851, 0.915] | **DEPLOY** ✅ | Gap négatif sur Amazon — rare dans l'audit |
| DBLP holdout | ⏳ | — | ⏳ | — | — |

**Actions post-audit :**
- ✅ Aucun C8 immédiat (focal aligné sur les 2 datasets)
- ⏳ Optuna : triplet margin ↑ [1.5, 2.5] restaurants, lr_contrastive ↓ [1e-5, 2e-4] amazon, triplet lr ↓ amazon (UNDERFIT)
