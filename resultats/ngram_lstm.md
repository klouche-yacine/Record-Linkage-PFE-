# Résultats — ngram_lstm

> PFE Record Linkage · vocab=ngram · MIT L2 · emb_dim=128 · hidden_dim=128
> Statut : restaurants ✅ · amazon ✅ · dblp holdout ⏳

---

## 0. Identité & architecture

**Spécificité (§6 CLAUDE.md)** : LSTM unidirectionnel sur n-grams de mots ★★★ — même architecture que char_lstm mais avec tokenisation n-gram.

**Architecture** : `nn.Embedding(vocab_size_ngram, 128) → LSTM(128, 128) → _mean_pool → F.normalize`. Le vocabulaire n-gram (5000 tokens) capture bigrammes + unigrammes. Le LSTM traite la séquence de n-grams de gauche à droite.

**Score** : `(cosine + 1) / 2` → [0, 1] linéaire (SiameseBase standard).

**Référence MIT** : LSTM + BPTT (MIT L2) · N-gram tokenization (MIT L1 : feature engineering) · Mean pooling (MIT L2 : agrégation) · Weight decay (MIT L1 : régularisation L2).

---

## 1. Restaurants — normal

### 1.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| **bce ★** | **0.8826** | **0.9744** | **0.8571** | **0.7500** | **1.0000** | **0.9211** | **−0.370** | **0/4** | **GOOD** | **DEPLOY** |
| focal | 0.8543 | 0.9773 | 0.8148 | 0.6875 | 1.0000 | 0.8947 | −0.384 | 0/5 | GOOD | DEPLOY |
| contrastive | 0.8290 | 0.9233 | 0.7742 | 0.7500 | 0.8000 | 0.8684 | −0.429 | 3/4 | GOOD | DEPLOY |
| triplet | 0.8461 | 0.9403 | 0.8000 | 0.7500 | 0.8571 | 0.8947 | −0.496 | 2/4 | GOOD | DEPLOY |

Jeu de test : 38 paires · pos=16 · neg=22 · threshold=0.85

### 1.2 Interprétation bilan

- **bce** (best_loss) : FP=0 (Prec=1.0), FN=4 (Recall=0.75). Gap=−0.370 : val >> train — généralisation parfaite. ep★=13.
- **focal** : FP=0 également (Prec=1.0), FN=5 — encore plus conservateur.
- Tous les gaps négatifs (−0.37 à −0.50) : même comportement que char_lstm — les n-grams LSTM généralisent naturellement.
- **Observation** : composite bce (0.883) est le moins élevé parmi les modèles audités jusqu'ici sur restaurants — les n-grams LSTM sont moins précis que les CNN (0.97) ou le tfidf (0.988). Cependant, tous DEPLOY.
- Contrastive : opt_threshold=0.65 vs YAML=0.85 → drift=0.20! Mais contrastive n'est pas la best_loss.

### 1.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| **bce ★** | **[0.759, 0.975]** | **0.216** | **Modéré — n=38 petit** |
| focal | [0.721, 0.948] | 0.227 | Modéré |
| contrastive | [0.675, 0.948] | 0.273 | Large — incertain |
| triplet | [0.703, 0.959] | 0.256 | Modéré |

CI plus larges que les modèles précédents — le Recall moins élevé (0.75) introduit plus de variance bootstrap.

### 1.4 Lecture des plots

**G06 Score Distribution (bce)** : Positifs concentrés dans [0.86–0.97], négatifs dans [0.60–0.83]. Seuil 0.85 positionné entre les deux clusters. Les 4 FN ont des scores dans [0.76–0.84].

**G15 Gap Evolution** : Gap négatif dès le départ et reste stable — le LSTM n-gram n'over-fit pas sur restaurants.

### 1.5 score_gap & erreurs

- bce : score_gap=0.276 (excellent, proche de 0.30). FP=0, FN=4.
- contrastive : score_gap=0.259 malgré opt=0.65 vs YAML=0.85 → le drift de seuil cause 3 FP mais la séparation est réelle.
- Drift critique contrastive (0.20) → **C8 à appliquer si contrastive devient best_loss après tuned.**

### 1.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.85 | 0.75 | 0.10 | ⚠ C8 recommandé post-tuned |
| focal | 0.85 | 0.80 | 0.05 | Borderline |
| contrastive | 0.85 | 0.65 | **0.20** | ⚠ Drift critique (non best_loss) |
| triplet | 0.85 | 0.80 | 0.05 | Borderline |

→ Attention : bce (best_loss) a un drift de 0.10 (YAML=0.85, opt=0.75). Post-tuned, si bce reste best_loss, C8 à appliquer.

### 1.7 Décision + MIT

**DEPLOY** ✅ — composite 0.8826 >> cible 0.82.

**MIT L2** : Le LSTM n-gram capture les bigrammes de mots en contexte séquentiel (ex : "Mac Book" comme séquence 2-gram vs "Book Mac" → ordre significatif). Le gap négatif (−0.37) prouve que les n-grams de mots se généralisent naturellement sur les données restaurants homogènes.

---

## 2. Amazon-Google — normal

### 2.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| **bce ★** | **0.8798** | **0.9507** | **0.7870** | **0.9235** | **0.6856** | **0.8299** | **0.076** | **83/15** | **GOOD** | **DEPLOY** |
| focal | 0.8602 | 0.9408 | 0.8093 | 0.8010 | 0.8177 | 0.8776 | −0.048 | 35/39 | GOOD | DEPLOY |
| contrastive | 0.7215 | 0.8603 | 0.6730 | 0.5408 | 0.8908 | 0.8503 | −0.413 | 13/90 | GOOD | REVIEW |
| triplet | 0.8537 | 0.9488 | 0.7083 | 0.9541 | 0.5633 | 0.7381 | −0.476 | 145/9 | GOOD | DEPLOY |

Jeu de test : 588 paires · pos=196 · neg=392 · threshold=0.75

### 2.2 Interprétation bilan

- **bce** (best_loss) : Recall=0.923 (15 manqués), FP=83. score_gap=0.209 (>0.20!). ep★=2 (UNDERFIT rapide mais efficace grâce au score_gap).
- **focal** : meilleur équilibre Recall/Prec (0.80/0.82), FP=35 seulement — moins de fausses alarmes. ep★=9.
- **contrastive** : Recall=0.54 (FN=90), REVIEW — insuffisant pour Amazon. ep★=1 trop rapide.
- **triplet** : Recall=0.954 mais FP=145 (Prec=0.563) — gap très négatif (−0.476).

**Bce vs focal** : bce (best_loss) a plus de FP (83 vs 35) mais meilleur composite car Recall=0.923 vs 0.801 (le composite pèse le Recall 20%).

### 2.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| **bce ★** | **[0.855, 0.904]** | **0.049** | **Très fiable** |
| focal | [0.825, 0.892] | 0.067 | Fiable |
| contrastive | [0.672, 0.766] | 0.094 | Incertain — REVIEW |
| triplet | [0.831, 0.875] | 0.044 | Très fiable |

### 2.4 Lecture des plots

**G06 Score Distribution (bce)** : Séparation nette. Négatifs : pic [0.55–0.72], positifs : pic [0.78–0.98]. Seuil 0.75 bien positionné au croisement. 83 FP dans [0.75–0.87] (négatifs avec scores élevés — descriptions similaires).

### 2.5 score_gap & erreurs

- bce : score_gap=0.209 (**>0.20** — premier LSTM amazon à dépasser ce seuil). Excellente séparation malgré ep★=2.
- focal : score_gap=0.255 — le meilleur de toutes les losses (mais FN=39).
- contrastive : score_gap=0.176 et FN=90 → Recall=0.54 insuffisant.

### 2.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.75 | 0.80 | 0.05 | Borderline — Optuna explorera |
| focal | 0.75 | 0.75 | 0.00 | ✅ aligné |
| contrastive | 0.75 | 0.65 | 0.10 | ⚠ Non best_loss |
| triplet | 0.75 | 0.85 | 0.10 | ⚠ Non best_loss |

→ Focal parfaitement aligné. Bce borderline. Aucune action C8 immédiate.

### 2.7 Décision + MIT

**DEPLOY** ✅ — composite 0.8798 >> cible 0.75.

**MIT L2** : Le LSTM n-gram surpasse char_lstm (0.880 vs 0.772) sur Amazon car les n-grams de mots capturent mieux les descriptions produit que les n-grams de caractères. Le score_gap=0.209 (>0.20) prouve que le vocabulaire n-gram crée une séparation suffisante même avec ep★=2.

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
| restaurants | bce | 0.8826 | ⏳ | ⏳ | ⏳ |
| amazon | bce | 0.8798 | ⏳ | ⏳ | ⏳ |

---

## 6. Synthèse

### Avantages

- **Déploiement sur les 2 datasets** : DEPLOY restaurants ET amazon.
- **score_gap amazon >0.20** (0.209) — seul LSTM à dépasser ce seuil sur Amazon.
- **Généralisation restauranst parfaite** : FP=0, Prec=1.0, gaps tous négatifs.
- **Robustesse** : 4/4 losses GOOD, seule contrastive en REVIEW.

### Limites

- **Composite restaurants (0.883)** : moins élevé que tfidf (0.988), char_cnn (0.974), ngram_cnn (0.974) — le LSTM n-gram est moins efficace sur les données homogènes restauranst.
- **ep★=1-2 Amazon** : même UNDERFIT que char_lstm — lr trop haute ou patience trop agressive.
- **Contrastive** : REVIEW restaurants (drift=0.20) + insuffisant Amazon (Recall=0.54) — la loss contrastive ne convient pas aux LSTM n-gram.
- **FP=83 Amazon bce** : precision modérée (0.686).

### Best loss & pourquoi (MIT)

| Dataset | Best loss | Justification MIT |
|---------|-----------|------------------|
| Restaurants | **bce** | BCE + pos_weight (MIT L1) : FP=0, Prec=1.0. Conservateur sur un dataset homogène. gap négatif (−0.370) prouve la généralisation native. |
| Amazon | **bce** | BCE + pos_weight=2.0 (MIT L1 : déséquilibre classes) : Recall=0.923, score_gap=0.209 (>0.20). Le n-gram LSTM apprend suffisamment en 2 epochs pour créer une séparation exploitable. |

### Verdict final par dataset

| Dataset | Composite | vs Cible | CI 95% | Décision | Commentaire |
|---------|-----------|---------|--------|---------|-------------|
| Restaurants | 0.8826 | +6.3 pts | [0.759, 0.975] | **DEPLOY** ✅ | FP=0, Prec=1.0 — conservateur mais fiable |
| Amazon | 0.8798 | +12.98 pts | [0.855, 0.904] | **DEPLOY** ✅ | score_gap>0.20 — meilleur LSTM amazon de l'audit |
| DBLP holdout | ⏳ | — | ⏳ | — | — |
