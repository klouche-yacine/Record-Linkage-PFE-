# Résultats — ngram_cnn

> PFE Record Linkage · vocab=ngram · MIT L1+L2 · emb_dim=128 · hidden_dim=128
> Statut : restaurants ✅ · amazon ✅ · dblp holdout ⏳

---

## 0. Identité & architecture

**Spécificité (§6 CLAUDE.md)** : Clone de char_cnn avec vocabulaire n-gram de mots ★★ — même architecture Conv1D [2,3,4,5] + per-Conv BatchNorm + mixed pooling + skip connection + temperature, mais sur tokens n-gram (unigrammes + bigrammes) au lieu de caractères.

**Vocabulaire** : n-grams de mots (1-gram, 2-grams) → vocab_size=5000. Capture les cooccurrences de termes adjacents — plus efficace pour les noms composés et descriptions produits que les n-grams de caractères.

**Score** : `sigmoid(temperature × cosine)` — temperature ∈ [0.1, 5.0] apprise.

**Référence MIT** : Conv1D multi-échelle (MIT L1) · BatchNorm per-Conv (MIT L1) · N-gram tokenization (MIT L1 : feature engineering) · Mixed pooling (MIT L1 : aggregation) · Triplet loss (MIT L2 : metric learning).

---

## 1. Restaurants — normal

### 1.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| bce | 0.9317 | 0.9886 | 0.9032 | 0.8750 | 0.9333 | 0.9211 | −0.128 | 1/2 | GOOD | DEPLOY |
| focal | 0.9317 | 0.9886 | 0.9032 | 0.8750 | 0.9333 | 0.9211 | −0.051 | 1/2 | GOOD | DEPLOY |
| contrastive | 0.9461 | 0.9943 | 0.9333 | 0.8750 | 1.0000 | 0.9474 | −0.120 | 0/2 | GOOD | DEPLOY |
| **triplet ★** | **0.9735** | **0.9972** | **0.9677** | **0.9375** | **1.0000** | **0.9737** | **−0.204** | **0/1** | **GOOD** | **DEPLOY** |

Jeu de test : 38 paires · pos=16 · neg=22 · threshold=0.75

### 1.2 Interprétation bilan

- **triplet** (best_loss) : FP=**0** (Précision parfaite), FN=1. ep★=2 ultra-rapide. Gap=−0.204 : la validation surpasse nettement le train → généralisation exemplaire. Le vocabulaire n-gram structure immédiatement l'espace métrique pour les données restaurants.
- **contrastive** : FP=0 également (Prec=1.0), FN=2. score_gap=0.182 — très sain.
- **bce/focal** : résultats identiques (composite=0.9317, même FP/FN=1/2) — les deux losses convergent vers le même optimum sur ce dataset.
- Tous les gaps négatifs (val > train) : signe que le n-gram CNN généralise mieux qu'il n'apprend les patterns d'entraînement — excellent signe sur un dataset aussi petit (38 paires test).

### 1.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| bce | [0.844, 1.00] | 0.156 | Fiable |
| focal | [0.846, 1.00] | 0.154 | Fiable |
| contrastive | [0.863, 1.00] | 0.137 | Fiable |
| **triplet ★** | **[0.914, 1.00]** | **0.086** | **Très fiable — IC étroit** |

### 1.4 Lecture des plots

**G06 Score Distribution (triplet)** : Séparation remarquable. Négatifs densément groupés dans [0.57–0.73], positifs dans [0.73–0.90]. Seuil 0.75 parfaitement positionné au croisement — 0 négatif dépasse le seuil (FP=0). Le n-gram CNN crée des clusters très compacts.

**G15 Gap Evolution (triplet)** : ep★=2 → convergence en 2 epochs, pas de gap évolution significative à afficher (quasi nul dès le départ).

### 1.5 score_gap & erreurs

- triplet : score_gap=0.156, FP=0, FN=1. Near-misses non critiques.
- contrastive : score_gap=0.182 — le meilleur parmi toutes les losses. La loss contrastive structure exceptionnellement bien l'espace n-gram pour les restaurants.
- Zéro FP sur triplet et contrastive : les restaurants négatifs sont naturellement distincts dans l'espace n-gram.

### 1.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.75 | 0.75 | 0.00 | ✅ aligné |
| focal | 0.75 | 0.70 | 0.05 | Borderline |
| contrastive | 0.75 | 0.75 | 0.00 | ✅ aligné |
| triplet | 0.75 | 0.75 | 0.00 | ✅ aligné |

→ 3/4 losses parfaitement alignées. Focal : drift 0.05 borderline, surveiller post-tuned.

### 1.7 Décision + MIT

**DEPLOY** ✅ — composite 0.9735 >> cible 0.82.

**MIT L1+L2** :
- N-gram Conv1D (MIT L1 : feature engineering) : les bigrammes de mots (ex. "the kitchen", "mac book") discriminent bien les restaurants par nom et catégorie.
- Triplet loss (MIT L2 : metric learning) + ep★=2 ultra-rapide : le vocabulaire n-gram est naturellement adapté aux données restaurants — l'optimisation converge immédiatement. gap=−0.204 confirme la généralisation native.

---

## 2. Amazon-Google — normal

### 2.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| bce | 0.9430 | 0.9794 | 0.9086 | 0.9388 | 0.8804 | 0.9371 | 0.043 | 25/12 | GOOD | DEPLOY |
| focal | 0.9260 | 0.9764 | 0.9024 | 0.8724 | 0.9344 | 0.9371 | 0.022 | 12/25 | GOOD | DEPLOY |
| contrastive | 0.9127 | 0.9659 | 0.8848 | 0.8622 | 0.9086 | 0.9252 | −0.068 | 17/27 | GOOD | DEPLOY |
| **triplet ★** | **0.9498** | **0.9799** | **0.9148** | **0.9592** | **0.8744** | **0.9405** | **−0.008** | **27/8** | **GOOD** | **DEPLOY** |

Jeu de test : 588 paires · pos=196 · neg=392 · threshold=0.70

> ⭐ **MEILLEUR composite Amazon de l'audit (0.9498)** — surpasse tfidf (0.882) et char_cnn (0.891).

### 2.2 Interprétation bilan

- **triplet** (best_loss) : Recall=0.959 (188/196 matchs détectés), FN=8 seulement. Gap=−0.008 quasi nul → généralisation parfaite. ep★=35 — convergence normale et stable.
- **bce** : composite=0.943, Recall=0.939 — excellent. Gap=0.043 faible. FN=12 seulement.
- **focal** : composite=0.926 — encore au-dessus de 0.90. Meilleure précision (0.934) mais plus de FN (25).
- **contrastive** : composite=0.913 — le "moins bon" est encore à 0.91 ! Recall=0.862, FN=27.
- **Cohérence remarquable** : toutes les 4 losses ≥ 0.91 → le ngram_cnn est robuste à la fonction de perte.

### 2.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| bce | [0.921, 0.963] | 0.042 | Très fiable |
| focal | [0.899, 0.951] | 0.052 | Très fiable |
| contrastive | [0.882, 0.939] | 0.057 | Très fiable |
| **triplet ★** | **[0.930, 0.966]** | **0.036** | **Très fiable — IC le plus étroit** |

**Tous les CI sont dans la plage [0.88, 0.97]** — performances robustes et reproductibles.

### 2.4 Lecture des plots

**G06 Score Distribution (triplet)** : Séparation nettement supérieure à tfidf et char_cnn. Négatifs pic [0.55–0.70], positifs pic [0.72–0.88]. Seuil 0.70 bien positionné. Le chevauchement [0.65–0.75] est réduit par rapport aux modèles précédents.

**G15 Gap Evolution (triplet)** : **Décroissance monotone exemplaire.** Démarre à 0.14, descend régulièrement jusqu'à ~0.005 à ep=35. Aucune remontée. Gap final quasi nul (−0.008 au bilan). C'est la courbe de gap evolution la plus propre parmi les 3 premiers modèles audités.

### 2.5 score_gap & erreurs

- triplet : score_gap=0.160 (excellent, >0.15). FP=27, FN=8. 0 FP high-confidence (non reporté).
- bce : score_gap=0.159. FP=25, FN=12 — FP légèrement plus nombreux mais Recall plus élevé.
- contrastive : score_gap=0.127 (le plus faible mais toujours >0.10).

### 2.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.70 | 0.70 | 0.00 | ✅ aligné |
| focal | 0.70 | 0.70 | 0.00 | ✅ aligné |
| contrastive | 0.70 | 0.70 | 0.00 | ✅ aligné |
| triplet | 0.70 | 0.70 | 0.00 | ✅ aligné |

→ Tous les seuils Amazon parfaitement alignés à 0.70. Aucune action C8.

### 2.7 Décision + MIT

**DEPLOY** ✅ — composite 0.9498 >> cible 0.75 (+19.98 pts — meilleur écart à la cible).

**MIT L1+L2** :
- N-gram tokenization (MIT L1 : feature engineering) : les bigrammes de mots (ex. "apple macbook", "gaming laptop", "8gb ram") capturent les patterns produit Amazon mieux que les n-grams de caractères — chaque bigramme est une "signature" du produit.
- Triplet loss (MIT L2 : metric learning) + gap quasi nul (−0.008) : la loss triplet structure parfaitement l'espace n-gram pour Amazon — les produits similaires (même marque, même catégorie) sont proches dans l'espace embedding.
- 4/4 losses DEPLOY : indépendance à la fonction de perte → robustesse architecturale native du n-gram CNN.

---

## 3. DBLP-ACM — holdout

⏳ À réaliser après le run holdout [4] post-tuned.

---

## 4. K-fold CV (ROBUST-B)

⏳ À réaliser (restaurants uniquement).

---

## 5. Tuned (après Optuna)

⏳ À remplir après run tuned [5][6].

| Dataset | best_loss normal | composite normal | composite tuned | delta | Params modifiés |
|---------|-----------------|-----------------|----------------|-------|----------------|
| restaurants | triplet | 0.9735 | ⏳ | ⏳ | ⏳ |
| amazon | triplet | 0.9498 | ⏳ | ⏳ | ⏳ |

---

## 6. Synthèse

### Avantages

- **Meilleur score Amazon** (0.9498) parmi les 3 premiers modèles audités — surpasse tfidf (+6.8%) et char_cnn (+5.9%).
- **4/4 losses DEPLOY** sur les 2 datasets — robustesse exceptionnelle à la fonction de perte.
- **Gap evolution monotone Amazon** : décroissance parfaite 0.14→0.005, zéro overfit.
- **Précision parfaite restaurants** (Prec=1.0 sur triplet et contrastive) : zéro faux positif.
- **CI très étroits Amazon** : [0.930, 0.966] pour triplet → performance statistiquement fiable.

### Limites

- **Convergence variable** : ep★=2 (triplet restaurants) vs ep★=46 (focal amazon) — comportement très différent selon la loss.
- **FP=27 amazon triplet** : malgré l'excellent composite, 27 non-matchs identifiés à tort — Recall privilégié sur Précision (0.959 vs 0.874).
- **Vocabulaire n-gram** : sensible au bruit lexical (fautes de frappe, abréviations non vues à l'entraînement) — moins robuste que les n-grams de caractères sur ce point.

### Best loss & pourquoi (MIT)

| Dataset | Best loss | Justification MIT |
|---------|-----------|------------------|
| Restaurants | **triplet** | Metric learning (MIT L2) : FP=0, Prec=1.0. Les n-grams de mots restaurant créent des clusters compacts → la loss triplet les sépare parfaitement avec margin=1.2. ep★=2 confirme la capacité native du vocabulaire. |
| Amazon | **triplet** | Metric learning (MIT L2) : Recall=0.959 (FN=8 seulement). Le gap quasi nul (−0.008) prouve que la loss triplet généralise naturellement sur Amazon — les bigrammes produit (marque+modèle) sont des descripteurs sémantiques naturels. |

### Verdict final par dataset

| Dataset | Composite | vs Cible | CI 95% | Décision | Commentaire |
|---------|-----------|---------|--------|---------|-------------|
| Restaurants | 0.9735 | +15.4 pts | [0.914, 1.00] | **DEPLOY** ✅ | FP=0, généralisation parfaite |
| Amazon | 0.9498 | +19.98 pts | [0.930, 0.966] | **DEPLOY** ✅ ⭐ | **Meilleur composite Amazon** — modèle surprise de l'audit |
| DBLP holdout | ⏳ | — | ⏳ | — | — |
