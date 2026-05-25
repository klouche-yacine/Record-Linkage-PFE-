# Résultats — tfidf

> PFE Record Linkage · vocab=text · MIT L1 · emb_dim=0 (TF-IDF) · hidden_dim=256 (restaurants) / 128 (amazon)
> Statut : restaurants ✅ · amazon ✅ · dblp holdout ⏳

---

## 0. Identité & architecture

**Spécificité (§6 CLAUDE.md)** : Modèle baseline ★ — TF-IDF + MLP résiduel lazy.
Seul modèle `needs_fit=True` (fit_transform sur paires d'entraînement, transform sur val/test).
Aucune embedding apprise : les vecteurs sont des représentations TF-IDF sparse projetées par un MLP.

**Amazon** : `tfidf_use_dual=true` — deux vectorizers concaténés (char_wb n-gram + word), ce qui capture à la fois les similarités sub-lexicales (orthographe, variations de casse) et les similarités lexicales (tokens entiers). Conçu pour les descriptions hétérogènes Amazon-Google.

**Score** : `sigmoid(temperature × cosine)` — temperature ∈ [0.1, 5.0] apprise (MIT L1 : temperature scaling).
Le MLP résiduel (Linear + ReLU + skip connection) est construit de façon lazy lors du premier forward.

**Référence MIT L1** : Baseline TF-IDF (cours 1) · Feature engineering (char_wb) · Temperature scaling · Skip connection · AUC/ROC · Early stopping.

---

## 1. Restaurants — normal

### 1.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| bce | 0.9461 | 0.9943 | 0.9333 | 0.8750 | 1.0000 | 0.9474 | 0.051 | 0/2 | GOOD | DEPLOY |
| focal | 0.9746 | 1.0000 | 0.9677 | 0.9375 | 1.0000 | 0.9737 | 0.025 | 0/1 | GOOD | DEPLOY |
| contrastive | 0.8612 | 0.9943 | 0.8148 | 0.6875 | 1.0000 | 0.8684 | 0.136 | 0/5 | OVERFIT | DEPLOY |
| **triplet ★** | **0.9879** | **1.0000** | **0.9697** | **1.0000** | **0.9412** | **0.9737** | −0.055 | 1/0 | GOOD | DEPLOY |

Jeu de test : 38 paires · pos=16 · neg=22 · threshold=0.80

### 1.2 Interprétation bilan

- **triplet** (best_loss) : Recall parfait (16/16 matchs détectés), 1 seul FP. Convergence rapide (ep★=4). Score négatif du gap (−0.055) indique que la val surpasse légèrement le train — signe d'une très bonne généralisation sur ce petit dataset.
- **focal** : quasi-parfait (1 FN), AUC=1.0, ep★=2 — convergence ultra-rapide, stabilisation immédiate.
- **bce** : 2 FN, ep★=2, précision parfaite (0 FP) — très conservateur.
- **contrastive** : OVERFIT — FN=5 (Recall=0.6875 faible), seuil optimal 0.70 vs YAML 0.80, drift 0.10. Margin=2.0 (restauré après fix collapse) mais les paires négatives de restaurants sont très similaires (même ville, même catégorie) ce qui rend la loss contrastive plus sensible.

### 1.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| bce | [0.86, 1.00] | 0.14 | Fiable malgré n=38 |
| focal | [0.92, 1.00] | 0.08 | Très fiable |
| **triplet ★** | **[0.97, 1.00]** | **0.03** | **Très fiable — IC étroit** |
| contrastive | [0.76, 0.97] | 0.21 | Plus incertain — OVERFIT |

Le CI triplet [0.9657, 1.0] est le plus étroit — confirmation que le score 0.9879 est robuste.

### 1.4 Lecture des plots

**G03 ROC (triplet)** : Courbe parfaitement collée au coin supérieur gauche, AUC=1.0. Le TF-IDF est discriminant sur les restaurants (données homogènes, noms/adresses très spécifiques).

**G06 Score Distribution (triplet)** : Négatifs groupés [0.60–0.80], positifs groupés [0.80–0.90]. Séparation nette au seuil 0.80. 1 négatif dépasse 0.80 (le FP), 0 positif sous 0.80 (Recall=1.0). Zone de confusion [0.70–0.90] : 17 near-misses mais tous bien classifiés.

**G15 Gap Evolution (triplet)** : Gap démarre à ~0.57 (train loin de val en début), descend sous 0.10 à epoch ~17, puis oscille autour de 0.10–0.25. Pas d'explosion — converge proprement. Statut GOOD confirmé.

**G08 4 Losses Comparison** : Les 4 bars dépassent la cible 0.82 (ligne violette). triplet domine (0.988), focal proche (0.975), contrastive nettement plus bas (0.861).

### 1.5 score_gap & erreurs

- triplet : score_gap=0.108 (>0.10 sain). 1 FP high-confidence, 0 FN.
- contrastive : score_gap=0.206 (bonne séparation) mais OVERFIT — les FN sont des paires positives dont le score tombe à 0.65–0.75, sous le seuil 0.80.
- near-misses triplet : 17 paires (10 near-FN + 7 near-FP) — toutes dans [0.75, 0.85], très proches du seuil.

### 1.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.80 | 0.75 | 0.05 | Borderline — surveiller |
| focal | 0.80 | 0.80 | 0.00 | ✅ aligné |
| contrastive | 0.80 | 0.70 | **0.10** | ⚠ À recalibrer après tuned |
| triplet | 0.80 | 0.80 | 0.00 | ✅ aligné |

→ Contrastive : threshold 0.80 → 0.70 améliorerait le Recall (5 FN récupérés). À valider post-tuned.

### 1.7 Décision + MIT

**DEPLOY** ✅ — composite 0.9879 >> cible 0.82.

**MIT L1 — justification** :
- TF-IDF baseline confirme que les features textuelles brutes (n-grams + tokens) suffisent sur données homogènes (restaurants : noms propres courts, adresses standardisées).
- Early stopping (ep★=4 triplet) évite le sur-apprentissage malgré la faible taille de test (38 paires).
- Triplet loss (MIT L2 : metric learning) structure l'espace embedding mieux que la simple BCE sur ce dataset : Recall=1.0 vs 0.875 pour bce.

---

## 2. Amazon-Google — normal

### 2.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| bce | 0.8570 | 0.9395 | 0.7183 | 0.9694 | 0.5706 | 0.7466 | 0.137 | 143/6 | OVERFIT | DEPLOY |
| **focal ★** | **0.8817** | **0.9502** | **0.8256** | **0.8571** | **0.7962** | **0.8793** | **0.103** | **43/28** | **GOOD** | **DEPLOY** |
| contrastive | 0.7748 | 0.8913 | 0.7267 | 0.6378 | 0.8446 | 0.8401 | 0.155 | 23/71 | OVERFIT | REVIEW |
| triplet | 0.8604 | 0.9483 | 0.7154 | 0.9745 | 0.5651 | 0.7415 | 0.080 | 147/5 | GOOD | DEPLOY |

Jeu de test : 588 paires · pos=196 · neg=392 · pos_ratio=1/3 · threshold=0.75

### 2.2 Interprétation bilan

- **focal** (best_loss) : Meilleur équilibre Recall/Precision (0.857/0.796). F1=0.826. ep★=6, convergence rapide. Focal loss α=0.85/γ=2.0 (paramètres Amazon) down-weight les exemples faciles → le modèle se concentre sur les paires ambiguës (descriptions hétérogènes).
- **bce** : OVERFIT — 143 FP (trop permissif, Prec=0.57). Le pos_weight=2.0 pousse vers le Recall (0.969) au détriment de la précision.
- **triplet** : Recall très élevé (0.974) mais FP=147 — même problème que bce : seuil de décision trop bas à 0.75 pour Amazon (best_threshold=0.80).
- **contrastive** : OVERFIT — Recall=0.638 (71 FN). La margin=1.5 (Amazon) est insuffisante pour séparer les descriptions longues et hétérogènes Amazon-Google.

### 2.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| bce | [0.8365, 0.8756] | 0.039 | Fiable (n=588) |
| **focal ★** | **[0.8517, 0.9084]** | **0.057** | **Fiable — IC modéré** |
| contrastive | [0.7293, 0.8181] | 0.089 | Plus incertain — OVERFIT |
| triplet | [0.8402, 0.8791] | 0.039 | Fiable |

Tous les CI sont raisonnables grâce à la taille plus grande du test Amazon (588 vs 38 paires restaurants).

### 2.4 Lecture des plots

**G03 ROC (focal)** : AUC=0.9502. Courbe bien au-dessus de la diagonale, coude prononcé à TPR~0.90/FPR~0.20. Le TF-IDF discrimine bien mais laisse ~20% de FPR avant de couvrir tous les positifs — conséquence des descriptions Amazon longues et noisy.

**G06 Score Distribution (focal)** : Chevauchement significatif des négatifs et positifs dans la zone [0.60–0.80]. Les positifs ont un pic autour de [0.78–0.87], les négatifs [0.55–0.78]. Le seuil 0.75 est bien positionné au croisement des distributions. 222 near-misses (37.8% du test) reflètent la difficulté intrinsèque du dataset Amazon hétérogène.

**G15 Gap Evolution (focal)** : Gap démarre à 0.53, pic à 0.63 epoch 2, descend jusqu'à ~0.03 epoch 20 (convergence), puis remonte doucement jusqu'à 0.19 à l'époch finale (46). Dérive tardive légère — normale pour TF-IDF qui se complexifie avec les epochs. Statut GOOD confirmé.

### 2.5 score_gap & erreurs

- focal : score_gap=0.135 (OK, >0.10). 5 FP high-confidence (prob >0.85 alors que labels négatifs) — produits très similaires (même marque, catégorie voisine).
- near-misses focal : 222 paires dont 114 near-FN [0.70–0.75[ et 108 near-FP [0.75–0.80]. Ces 222 paires sont à la frontière — le TF-IDF ne peut pas les discriminer sans information sémantique.
- contrastive : 102 near-misses mais FN=71 → la loss contrastive pousse les positifs vers score<0.75 (effondrement partiel de la séparation sur Amazon).

### 2.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.75 | 0.80 | **0.05** | ⚠ À recalibrer si bce utilisée |
| focal | 0.75 | 0.75 | 0.00 | ✅ aligné |
| contrastive | 0.75 | 0.70 | 0.05 | Borderline |
| triplet | 0.75 | 0.80 | **0.05** | ⚠ À recalibrer si triplet utilisée |

→ Focal : parfaitement aligné (0.75 = optimal). Pas d'action C8 sur la best_loss.

### 2.7 Décision + MIT

**DEPLOY** ✅ — composite 0.8817 >> cible 0.75.

**MIT L1 — justification** :
- Focal loss (MIT L1 : down-weighting easy examples) est la meilleure loss sur Amazon car les paires faciles (très similaires ou très différentes) sont nombreuses (pos_neg_ratio=2.0). Focal se concentre sur les paires ambiguës.
- Dual vectorizer TF-IDF (char_wb + word, MIT L1 : feature engineering) capture les variations orthographiques Amazon (abréviations, unités, codes produit) que le TF-IDF word seul manquerait.
- 222 near-misses révèlent la limite structurelle du TF-IDF : sans représentation sémantique profonde, les produits similaires mais avec noms différents ne peuvent pas être séparés. → Justifie les modèles neuronaux suivants (MIT L2 : metric learning).

---

## 3. DBLP-ACM — holdout

⏳ À réaliser après le run holdout [4] post-tuned.

---

## 4. K-fold CV (ROBUST-B)

✅ Validé en amont (session précédente) :

| Mode | Folds | Composite mean ± std | Loss dominante |
|------|-------|---------------------|---------------|
| restaurants 3-fold | K=3 | **0.9756 ± 0.023** | bce |

Le CV confirme la robustesse du tfidf sur restaurants : l'écart-type de 0.023 est faible sur 3 folds, le composite moyen (0.976) est cohérent avec le run ponctuel (0.988).

---

## 5. Tuned (après Optuna)

⏳ À remplir après run tuned [5][6].

| Dataset | best_loss normal | composite normal | composite tuned | delta | Params modifiés |
|---------|-----------------|-----------------|----------------|-------|----------------|
| restaurants | triplet | 0.9879 | ⏳ | ⏳ | ⏳ |
| amazon | focal | 0.8817 | ⏳ | ⏳ | ⏳ |

---

## 6. Synthèse

### Avantages

- **Convergence ultra-rapide** : ep★=2–6 sur tous les datasets — pas de risque d'overfit temporel.
- **Interprétabilité** : les features TF-IDF sont lisibles (n-grams importants identifiables).
- **Robustesse restaurants** : composite=0.988, CI=[0.966, 1.0] — performance quasi-parfaite sur données homogènes.
- **Dual vectorizer amazon** : char_wb capture les variations orthographiques, word capture le vocabulaire produit.
- **Baseline utile** : définit le plancher de performance pour tous les modèles neuronaux.

### Limites

- **Near-misses Amazon** : 222/588 paires (37.8%) à la frontière — limite structurelle du TF-IDF sans représentation sémantique.
- **Contrastive instable** : OVERFIT sur les 2 datasets — metric learning nécessite plus de capacité pour structurer l'espace embedding que le MLP TF-IDF ne peut offrir.
- **Score distribution Amazon** : chevauchement important négatifs/positifs [0.60–0.80] → précision modérée (0.796) même sur la best_loss.
- **Généralisation cross-domain** : à évaluer sur DBLP (mismatch domaine texte scientifique vs commercial).

### Best loss & pourquoi (MIT)

| Dataset | Best loss | Justification MIT |
|---------|-----------|------------------|
| Restaurants | **triplet** | Metric learning (MIT L2) : Recall=1.0 — 0 FN critiques sur données homogènes. La loss triplet structure mieux les embeddings que BCE sur un espace TF-IDF compact. |
| Amazon | **focal** | Focal loss (MIT L1) : down-weight les paires faciles, focus sur les 222 paires ambiguës. Seule loss à équilibrer Recall et Precision sur Amazon hétérogène. |

### Verdict final par dataset

| Dataset | Composite | vs Cible | CI 95% | Décision | Commentaire |
|---------|-----------|---------|--------|---------|-------------|
| Restaurants | 0.9879 | +16.8 pts | [0.966, 1.00] | **DEPLOY** ✅ | Performance quasi-parfaite — référence baseline |
| Amazon | 0.8817 | +13.2 pts | [0.852, 0.908] | **DEPLOY** ✅ | Bon résultat pour un baseline — 222 near-misses à surveiller |
| DBLP holdout | ⏳ | — | ⏳ | — | — |
