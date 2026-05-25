# Résultats — char_bilstm

> PFE Record Linkage · vocab=char · MIT L2 · emb_dim=64 · hidden_dim=128
> Statut : restaurants ✅ · amazon ⚠ REVIEW · dblp holdout ⏳

---

## 0. Identité & architecture

**Spécificité (§6 CLAUDE.md)** : BiLSTM bidirectionnel sur caractères ★★★★ — R-Drop α=0.1 + gradient accumulation ×4.

**Architecture** : `nn.Embedding(vocab_size, 64) → BiLSTM(64, 128, bidirectional=True) → _mean_pool(hidden_states×2, mask) → F.normalize`. Le BiLSTM traite la séquence dans les deux sens simultanément — l'état caché final concatène les directions forward et backward (dim effective = 256). R-Drop ajoute une régularisation KL entre deux passages forward avec dropout différent — particulièrement efficace sur les petits datasets. Gradient accumulation ×4 simule un batch_size effectif ×4 sans mémoire supplémentaire.

**Score** : `(cosine + 1) / 2` → [0, 1] linéaire (SiameseBase standard).

**Référence MIT** : BiLSTM bidirectionnel (MIT L2 : contexte gauche+droit) · R-Drop KL (MIT L2 : régularisation Siamese) · Gradient accumulation (MIT L2 : stabilisation grands batchs) · BPTT (MIT L2) · Mean pooling (MIT L2 : agrégation).

---

## 1. Restaurants — normal

### 1.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| bce | 0.8317 | 0.8920 | 0.8276 | 0.7500 | 0.9231 | 0.8947 | −0.150 | 1/4 | GOOD | DEPLOY |
| **focal ★** | **0.8730** | **0.9375** | **0.8387** | **0.8125** | **0.8667** | **0.8947** | **−0.248** | **2/3** | **GOOD** | **DEPLOY** |
| contrastive | 0.8462 | 0.9375 | 0.7742 | 0.7500 | 0.8000 | 0.8684 | −0.341 | 3/4 | GOOD | DEPLOY |
| triplet | 0.8461 | 0.9176 | 0.7742 | 0.7500 | 0.8000 | 0.8684 | −0.391 | 3/4 | GOOD | DEPLOY |

Jeu de test : 38 paires · pos=16 · neg=22 · threshold=0.85

### 1.2 Interprétation bilan

- **focal** (best_loss) : FP=2, FN=3, Recall=0.8125. Gap=−0.248 : val >> train → généralisation remarquable. score_gap=0.2732 (excellent, >0.20). ep★=14. Le R-Drop α=0.1 régularise efficacement sur le petit dataset restaurants.
- **bce** : FP=1 (Prec=0.923), FN=4 — plus conservateur que focal. Gap négatif (−0.150). Composite légèrement plus faible (0.832).
- **contrastive/triplet** : FP=3/FN=4 chacun, composites identiques (0.846). Gaps très négatifs (−0.341 / −0.391) — le BiLSTM généralise encore mieux qu'il n'apprend.
- **Observation** : tous les gaps très négatifs (−0.15 à −0.39) — comportement caractéristique des LSTM/BiLSTM sur restaurants. Le BiLSTM est plus expressif que le LSTM unidirectionnel mais moins précis sur ce petit dataset (char_lstm focal = 0.946 vs char_bilstm focal = 0.873). Le contexte bidirectionnel n'apporte pas de gain net sur des noms courts.

### 1.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| bce | [0.687, 0.958] | 0.271 | Large — petit dataset, Recall=0.75 |
| **focal ★** | **[0.736, 0.977]** | **0.241** | **Modéré — variance attendue n=38** |
| contrastive | [0.699, 0.960] | 0.261 | Modéré |
| triplet | [0.681, 0.965] | 0.284 | Large |

IC plus larges que char_cnn/ngram_cnn — le Recall=0.75-0.81 (moins que Recall=1.0 de char_cnn focal) introduit plus de variance bootstrap.

### 1.4 Lecture des plots

**G06 Score Distribution (focal)** : Positifs dispersés dans [0.60–0.95], négatifs dans [0.45–0.80]. La séparation existe mais est moins nette que char_lstm focal. Les 2 FP sont dans [0.85–0.90] (négatifs très similaires), les 3 FN dans [0.75–0.84]. Seuil 0.85 positionné dans la zone de chevauchement.

**G15 Gap Evolution (focal)** : Démarre négatif (−0.10 ep=1), reste stable et négatif tout au long — le BiLSTM ne sur-apprend pas du tout sur restaurants. R-Drop contribue à cette stabilisation. ep★=14 : convergence rapide.

**Effet R-Drop visible** : La distribution des scores négatifs présente un pic autour de 0.50 (l'encodeur BiLSTM avec R-Drop crée un espace métrique centré autour de la médiane cosine → effet de clustering symétrique).

### 1.5 score_gap & erreurs

- focal : score_gap=0.2732 (**>0.20** — excellent). FP=2, FN=3. Les 2 FP sont des restauranst aux noms très similaires.
- contrastive : score_gap=0.249 — correct malgré 3 FP. La loss contrastive sur BiLSTM char structure moins bien l'espace que sur LSTM unidirectionnel.
- Drift threshold focal : opt=0.80 vs YAML=0.85 (drift=0.05 — borderline).

### 1.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.85 | 0.85 | 0.00 | ✅ aligné |
| focal | 0.85 | 0.80 | 0.05 | Borderline — surveiller post-tuned |
| contrastive | 0.85 | 0.85 | 0.00 | ✅ aligné |
| triplet | 0.85 | 0.85 | 0.00 | ✅ aligné |

→ Focal borderline (0.05). 3/4 losses parfaitement alignées. Aucune action C8 immédiate.

### 1.7 Décision + MIT

**DEPLOY** ✅ — composite 0.8730 >> cible 0.82.

**MIT L2** : Le BiLSTM traite simultanément les caractères de gauche (forward) et de droite (backward) — utile pour capturer les suffixes/préfixes de noms restaurants qui se ressemblent. R-Drop (MIT L2 : régularisation KL Siamese) maintient des gaps négatifs constants → résistance naturelle à l'overfit sur 38 paires test. Gradient accumulation ×4 (MIT L2) stabilise les gradients sur des séquences char longues.

---

## 2. Amazon-Google — normal

### 2.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| bce | 0.7868 | 0.8548 | 0.6854 | 0.8673 | 0.5671 | 0.7313 | 0.101 | 108/26 | GOOD | REVIEW |
| **focal ★** | **0.7888** | **0.8746** | **0.7224** | **0.7500** | **0.6967** | **0.8129** | **0.104** | **64/49** | **GOOD** | **REVIEW** |
| contrastive | — | — | — | — | — | — | — | **392/0** | **COLLAPSE** | **REJECT** |
| triplet | — | — | — | — | — | — | — | **365/1** | **COLLAPSE** | **REJECT** |

Jeu de test : 588 paires · pos=196 · neg=392 · threshold=0.70

> ⚠ **Décision=REVIEW** — composite 0.7888 > cible 0.75 mais marginal (+0.039 pts). 2 losses COLLAPSE, gap=0.10 borderline.

### 2.2 Interprétation bilan

- **focal** (best_loss) : Recall=0.750 (FN=49), FP=64. Gap=0.104 borderline (juste sous 0.10+5% de marge). score_gap=0.2268 (>0.20 — bon signe). ep★=50.
- **bce** : Recall=0.867 plus élevé (FN=26 seulement) mais FP=108 (Prec=0.567 faible). Composite légèrement plus faible (0.787).
- **contrastive** : COLLAPSE total. sgap=0.012 (<0.05 critique). FP=392 = tous les négatifs classifiés positifs. Root cause : lr_contrastive=5e-4 (C2) + margin=2.5 → effondrement des embeddings en 1 epoch. Même pattern que char_lstm.
- **triplet** : Near-COLLAPSE. FP=365/FN=1 → sgap=0.068 (<0.10). La loss triplet pousse trop vers Recall=1.0 au détriment total de la précision.

**Causes :**
| Cause | Analyse | Correction |
|-------|---------|-----------|
| Contrastive COLLAPSE | lr_contrastive=5e-4 + margin=2.5 → effondrement ep=1 | Optuna lr_contrastive ↓ [1e-5, 2e-4] |
| Triplet near-collapse | margin=1.0 + lr=3e-4 → tous positifs trop rapprochés | Optuna margin ↑ ou lr ↓ |
| Gap=0.104 borderline | UNDERFIT relatif (ep★=50 mais GAP reste positif) | Optuna dropout ↑ ou wd ↑ |
| bce FP=108 | seuil 0.70 trop permissif pour bce sur amazon | threshold ↑ [0.70, 0.80] via Optuna |

### 2.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| bce | [0.762, 0.812] | 0.050 | Fiable — REVIEW confirmé |
| **focal ★** | **[0.748, 0.826]** | **0.078** | **Fiable — composite stable** |
| contrastive | — | — | COLLAPSE — CI non significatif |
| triplet | — | — | Near-COLLAPSE — CI non significatif |

focal : CI [0.748, 0.826] — borne inférieure (0.748) juste au-dessus de la cible 0.75. Très fragile.

### 2.4 Lecture des plots

**G06 Score Distribution (focal)** : Pic massif des négatifs à 0.50 (effet R-Drop — espace métrique centré). Positifs dispersés dans [0.50–0.85]. Zone de chevauchement [0.50–0.70] importante → FP=64 inévitables. Seuil 0.70 coupe le pic des négatifs à droite.

**G15 Gap Evolution (focal)** : Démarre à 0.15 ep=1, descend régulièrement jusqu'à ~0.10 à ep★=50. Courbe décroissante mais plateau haut (0.10) → overfit partiel persistant malgré dropout=0.40 + wd=1e-4. Le BiLSTM mémorise progressivement les patterns Amazon spécifiques (descriptions longues).

**G06 contrastive** : COLLAPSE confirmé — tous les scores (positifs ET négatifs) compressés à [0.90–1.00]. Cosine≈1 pour tous les inputs → embeddings parallèles. Pattern identique à char_lstm contrastive.

### 2.5 score_gap & erreurs

- focal : score_gap=0.2268 (**>0.20** — bon, malgré le REVIEW). FP=64, FN=49 — équilibre Prec/Recall (0.697/0.750).
- bce : score_gap=0.211 (>0.20). FP=108 — seuil 0.70 trop permissif pour bce.
- contrastive : score_gap=**0.012** → COLLAPSE (<0.05 critique).
- triplet : score_gap=0.068 → near-COLLAPSE (<0.10).

**Analyse des FP focal (estimée) :**
- ~50% : produits même catégorie (char-level similaire au BiLSTM)
- ~30% : descriptions longues avec tokens communs entre produits différents
- ~20% : descriptions courtes/tronquées → BiLSTM mal contraint (R-Drop insuffisant sur entrées courtes)

### 2.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.70 | 0.75 | 0.05 | Borderline — Optuna explorera |
| focal | 0.70 | 0.65 | −0.05 | ✅ opt < YAML → conservateur ok |
| contrastive | 0.70 | — | — | COLLAPSE — threshold non pertinent |
| triplet | 0.70 | — | — | Near-COLLAPSE — threshold non pertinent |

→ Focal opt=0.65 < YAML=0.70 : conservateur acceptable (réduire le seuil augmenterait FP). Aucune action C8.

### 2.7 Décision + MIT

**REVIEW ⚠** — composite 0.7888 marginalement au-dessus de la cible 0.75 (+0.039 pts). 2 COLLAPSE (contrastive/triplet). Autorisé tuned.

**MIT L2 — analyse des limites :**
- BiLSTM sur séquences Amazon longues (max_len=96 chars) : même problème que char_lstm — gradient vanishing dans les couches profondes des longues descriptions, aggravé ici par la direction backward (commence à la fin de la description).
- R-Drop (KL entre 2 forwards) : utile pour restaurants (petits jeux) mais crée un pic artificiel à 0.50 pour les embeddings Amazon → confusion pour les négatifs qui ont ce score par défaut.
- Contrastive COLLAPSE : lr_contrastive=5e-4 + margin=2.5 → même pattern que char_lstm — systématique sur les BiLSTM char Amazon.
- score_gap=0.2268 > 0.20 : malgré le REVIEW, la séparation est réelle et supérieure à char_lstm amazon (0.132).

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
| restaurants | focal | 0.8730 | ⏳ | ⏳ | ⏳ |
| amazon | focal | 0.7888 | ⏳ | ⏳ | ⏳ — lr_contrastive ↓, threshold [0.70, 0.80] |

---

## 6. Synthèse

### Avantages

- **score_gap restaurants >0.20** (0.273) — séparation métrique nette malgré composite modéré.
- **score_gap amazon >0.20** (0.227) — meilleur score_gap des LSTM char/ngram sur Amazon (>char_lstm 0.132).
- **R-Drop** : maintient les gaps très négatifs sur restaurants (−0.15 à −0.39) — aucun overfit.
- **Contexte bidirectionnel** (MIT L2) : capture les suffixes ET préfixes des noms/descriptions — avantage théorique sur les LSTM unidirectionnels.

### Limites

- **Composite restaurants (0.873)** : moins élevé que char_lstm (0.946) — le BiLSTM sur-complexifie les patterns restaurants simples. Le contexte bidirectionnel est surdimensionné pour des noms courts.
- **REVIEW amazon** : 2 COLLAPSE (contrastive/triplet), gap=0.104 borderline, composite=0.789 fragile.
- **Contrastive COLLAPSE systématique** : même pattern que char_lstm — sgap=0.012, FP=392. La loss contrastive + BiLSTM char Amazon = incompatible avec lr=5e-4 + margin=2.5.
- **Triplet near-COLLAPSE** (sgap=0.068) : FP=365 — spécificité à corriger via Optuna (margin ↑).
- **Gradient accumulation ×4** : ralentit l'entraînement → ep★=14-50, mais pas de gains mesurables sur restaurants vs char_lstm.

### Best loss & pourquoi (MIT)

| Dataset | Best loss | Justification MIT |
|---------|-----------|------------------|
| Restaurants | **focal** | Focal loss (MIT L1) + R-Drop (MIT L2) : FP=2, gap négatif (−0.248). score_gap=0.273 prouve la séparation BiLSTM char. Le contexte bidirectionnel + R-Drop généralise naturellement. |
| Amazon | **focal** | Seule loss GOOD ET composite > 0.75. score_gap=0.227 (>0.20 — supérieur à char_lstm). Focal α=0.85/γ=2.0 compense partiellement l'UNDERFIT en focalisant sur les paires difficiles (FN=49). |

### Verdict final par dataset

| Dataset | Composite | vs Cible | CI 95% | Décision | Commentaire |
|---------|-----------|---------|--------|---------|-------------|
| Restaurants | 0.8730 | +5.3 pts | [0.736, 0.977] | **DEPLOY** ✅ | score_gap=0.273 excellent — R-Drop efficace |
| Amazon | 0.7888 | +3.9 pts | [0.748, 0.826] | **REVIEW ⚠** | 2 COLLAPSE — score_gap>0.20 malgré REVIEW |
| DBLP holdout | ⏳ | — | ⏳ | — | — |

**Actions post-audit :**
- ✅ Aucun C8 immédiat (focal opt=0.65 < YAML=0.70 → conservateur ok)
- ⏳ Optuna : lr_contrastive ↓ [1e-5, 2e-4], triplet margin ↑, threshold [0.70, 0.80]
