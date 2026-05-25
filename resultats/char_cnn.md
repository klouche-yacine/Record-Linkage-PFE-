# Résultats — char_cnn

> PFE Record Linkage · vocab=char · MIT L1+L2 · emb_dim=64 (restaurants) / 128 (amazon) · hidden_dim=128
> Statut : restaurants ✅ · amazon ✅ · dblp holdout ⏳

---

## 0. Identité & architecture

**Spécificité (§6 CLAUDE.md)** : Encodeur CNN sur caractères ★★ — Conv1D multi-échelle [2,3,4,5] + per-Conv BatchNorm + mixed pooling + skip connection + temperature scaling.

**Architecture** : 4 filtres de convolution parallèles (kernel_size=2,3,4,5) capturent des n-grams de longueur variable au niveau caractère. Chaque bloc Conv→BN→ReLU→pool est suivi d'un skip vers la sortie. Mixed pooling = concat(max_pool, avg_pool) pour préserver à la fois les features saillantes et la distribution globale. Temperature apprise (comme tfidf).

**Amazon** : emb_dim augmenté 64→128 (fix C1 §10 : UNDERFIT capacité sur descriptions longues).

**Score** : `sigmoid(temperature × cosine)` — temperature ∈ [0.1, 5.0] apprise.

**Référence MIT** : Conv1D (MIT L1 : feature maps locales) · BatchNorm (MIT L1 : stabilisation gradients) · Skip connection (MIT L1 : résiduel) · Temperature scaling (MIT L1 : calibration).

---

## 1. Restaurants — normal

### 1.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| bce | 0.9466 | 0.9886 | 0.9091 | 0.9375 | 0.8824 | 0.9211 | 0.043 | 2/1 | GOOD | DEPLOY |
| **focal ★** | **0.9742** | **0.9943** | **0.9412** | **1.0000** | **0.8889** | **0.9474** | **0.006** | **2/0** | **GOOD** | **DEPLOY** |
| contrastive | 0.9591 | 0.9915 | 0.9375 | 0.9375 | 0.9375 | 0.9474 | 0.015 | 1/1 | GOOD | DEPLOY |
| triplet | 0.9368 | 1.0000 | 0.8421 | 1.0000 | 0.7273 | 0.8421 | −0.114 | 6/0 | GOOD | DEPLOY |

Jeu de test : 38 paires · pos=16 · neg=22 · threshold=0.70

### 1.2 Interprétation bilan

- **focal** (best_loss) : Recall parfait (16/16), 2 FP seulement. Gap=0.006 — quasi nul, convergence parfaite sans overfit. ep★=53 (slow) avec plateau_start=28 : le CNN converge lentement mais stablement.
- **contrastive** : proche du best avec F1=Recall=Prec=0.9375 — excellent équilibre. ep★=50, score_gap=0.199.
- **bce** : 1 FN, 2 FP — légèrement moins performant. ep★=60 (max), convergence lente.
- **triplet** : AUC=1.0 mais FP=6 (Prec=0.727 faible) et ep★=2 (trop rapide, underfit partiel). Gap négatif (−0.114) : val surpasse train → modèle pas assez entraîné.

### 1.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| bce | [0.870, 1.00] | 0.13 | Fiable |
| **focal ★** | **[0.941, 1.00]** | **0.06** | **Très fiable — IC étroit** |
| contrastive | [0.891, 1.00] | 0.11 | Fiable |
| triplet | [0.905, 0.977] | 0.07 | Fiable — borne sup < 1.0 confirme FP |

### 1.4 Lecture des plots

**G06 Score Distribution (focal)** : Séparation très nette. Négatifs groupés dans [0.55–0.70], positifs groupés dans [0.70–0.90]. Le seuil 0.70 est positionné exactement au croisement des distributions. Les 2 FP sont dans [0.70–0.75] — très proches de la frontière.

**G15 Gap Evolution (focal)** : **Exceptionnel.** Gap démarre à 0.10 ep=1, pique brièvement à 0.12 ep=2, puis descend DÉFINITIVEMENT sous 0.10 dès ep=3. Oscille autour de 0.01–0.05 pendant tout l'entraînement (ep 3→53). Aucune explosion d'overfit — le char_CNN est naturellement régularisé par ses BatchNorm + dropout.

### 1.5 score_gap & erreurs

- focal : score_gap=0.195 (proche de 0.20 = "très sain"). 0 FP high-confidence, 0 FN high-confidence.
- near-misses focal : 10 paires (8 near-FN + 2 near-FP) — tous dans [0.65–0.75]. Peu nombreux, clustering serré.
- Contrastive : score_gap=0.199 — meilleur score_gap de toutes les losses. Confirme que l'espace métrique char est bien structuré sur restaurants.

### 1.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.70 | 0.75 | 0.05 | Borderline |
| focal | 0.70 | 0.70 | 0.00 | ✅ aligné |
| contrastive | 0.70 | 0.70 | 0.00 | ✅ aligné |
| triplet | 0.70 | 0.75 | 0.05 | Borderline |

→ Focal et contrastive parfaitement alignés. bce/triplet : surveiller post-tuned.

### 1.7 Décision + MIT

**DEPLOY** ✅ — composite 0.9742 >> cible 0.82.

**MIT L1+L2** :
- Conv1D multi-échelle (MIT L1 : local feature maps) capture les n-grams de caractères critiques (nom, adresse) qui distinguent les restaurants — chaque filtre de taille 2–5 capture des motifs de longueur différente.
- BatchNorm per-Conv (MIT L1 : normalisation) stabilise l'entraînement sur le petit dataset restaurants (38 paires test).
- Focal loss (MIT L1 : down-weighting) focus sur les 10 near-misses proches du seuil 0.70.

---

## 2. Amazon-Google — normal

### 2.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| **bce ★** | **0.8911** | **0.9565** | **0.8374** | **0.8673** | **0.8095** | **0.8878** | **0.081** | **40/26** | **GOOD** | **DEPLOY** |
| focal | 0.8719 | 0.9495 | 0.8272 | 0.8061 | 0.8495 | 0.8878 | 0.051 | 28/38 | GOOD | DEPLOY |
| contrastive | 0.7494 | 0.8379 | 0.7091 | 0.6531 | 0.7758 | 0.8214 | −0.052 | 37/68 | GOOD | REJECT |
| triplet | 0.8871 | 0.9507 | 0.8333 | 0.8673 | 0.8019 | 0.8844 | −0.001 | 42/26 | GOOD | DEPLOY |

Jeu de test : 588 paires · pos=196 · neg=392 · threshold=0.70

### 2.2 Interprétation bilan

- **bce** (best_loss) : Meilleur composite (0.891), équilibre Recall/Prec (0.867/0.810). ep★=48 avec plateau_start=49. Gap=0.081 — inférieur à 0.10, signe de bonne généralisation. Meilleure loss grâce au pos_weight=2.0 qui compense l'asymétrie Amazon.
- **triplet** : très proche (0.887), Recall=0.867 identique, gap quasi nul (−0.001). Meilleur score_gap=0.126 parmi les losses GOOD.
- **focal** : légèrement en dessous, Recall plus faible (0.806) → focal γ=2.0 pousse trop vers la précision sur Amazon.
- **contrastive** : REJECT — composite=0.749 (en dessous de la cible 0.75), Recall=0.653, FN=68. La loss métrique pure avec marge=1.5 est insuffisante pour Amazon (descriptions hétérogènes longues).

### 2.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| **bce ★** | **[0.861, 0.918]** | **0.057** | **Fiable** |
| focal | [0.837, 0.903] | 0.066 | Fiable |
| contrastive | [0.702, 0.796] | 0.094 | Moins fiable — REJECT confirmé |
| triplet | [0.856, 0.914] | 0.058 | Fiable |

### 2.4 Lecture des plots

**G06 Score Distribution (bce)** : Chevauchement dans [0.60–0.80]. Négatifs : pic [0.58–0.70] ; positifs : pic [0.72–0.88]. Le seuil 0.70 est au début de la zone positive. 178 near-misses (30.3%) reflètent la difficulté Amazon.

**G15 Gap Evolution (bce)** : Démarre à 0.15, descend à ~0.002 epoch 20 (convergence minimale), puis **remonte graduellement** jusqu'à 0.10 aux epochs 48–90. Overfit tardif très progressif — caractéristique du CNN qui mémorise progressivement. La sélection par early stopping (ep★=48) a limité le dégât.

### 2.5 score_gap & erreurs

- bce : score_gap=0.143. 0 FP high-confidence, 0 FN high-confidence. 178 near-misses dont 109 near-FN [0.65–0.70[ — des vrais positifs qui se font évaluer juste sous le seuil.
- contrastive : score_gap=0.082 (sous 0.10 → risque collapse) — confirmé par le mauvais Recall (0.653). 239 near-misses. 4 FP high-confidence.
- triplet : score_gap=0.126 — le meilleur parmi les losses GOOD.

### 2.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.70 | 0.70 | 0.00 | ✅ aligné |
| focal | 0.70 | 0.70 | 0.00 | ✅ aligné |
| contrastive | 0.70 | 0.70 | 0.00 | ✅ aligné |
| triplet | 0.70 | 0.70 | 0.00 | ✅ aligné |

→ Tous les seuils Amazon parfaitement alignés à 0.70. Aucune action C8.

### 2.7 Décision + MIT

**DEPLOY** ✅ — composite 0.8911 >> cible 0.75.

**MIT L1+L2** :
- emb_dim 64→128 (fix capacité, MIT L1 : dimensionnalité) : les descriptions Amazon (title, manufacturer, description) nécessitent plus de dimensions pour encoder la variété lexicale.
- BCE + pos_weight=2.0 (MIT L1 : gestion déséquilibre classes) : compense le ratio 1:2 positifs/négatifs Amazon.
- Overfit tardif bce (gap 0.10 à ep★) : signal que le CNN commence à mémoriser les patterns Amazon spécifiques → Optuna pourra augmenter dropout ou weight_decay.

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
| restaurants | focal | 0.9742 | ⏳ | ⏳ | ⏳ |
| amazon | bce | 0.8911 | ⏳ | ⏳ | ⏳ |

---

## 6. Synthèse

### Avantages

- **Gap evolution exemplaire restaurants** : stabilisé sous 0.10 dès ep=3 — le CNN est naturellement régularisé par ses BatchNorm sans hyperparamètre supplémentaire.
- **Score_gap excellent restaurants** : 0.195–0.199 (proche 0.20 sain) — séparation métrique très propre sur données homogènes.
- **Multi-échelle Conv** [2,3,4,5] : capte les bi-grams à penta-grams de caractères — efficace pour noms courts et adresses (restaurants) et codes produit (Amazon).
- **Seuils Amazon alignés** : tous best_threshold=0.70=YAML — calibration parfaite.

### Limites

- **Convergence lente** : ep★=39–60 sur les 2 datasets — le CNN nécessite plus d'epochs que un LSTM ou TF-IDF.
- **Contrastive Amazon REJECT** : composite=0.749 sous la cible. La loss contrastive pure manque de capacité pour Amazon (descriptions longues > 30 tokens).
- **Overfit tardif Amazon bce** : gap remonte progressivement de 0.002 à 0.10 entre ep 20 et 90 → à corriger via Optuna (dropout, weight_decay).
- **178 near-misses Amazon** (30.3%) : chevauchement résiduel autour de 0.70.

### Best loss & pourquoi (MIT)

| Dataset | Best loss | Justification MIT |
|---------|-----------|------------------|
| Restaurants | **focal** | Focal loss (MIT L1) : down-weight les paires faciles (négatifs très différents [0.55–0.60]) → focus sur les 10 near-misses. Convergence lente mais stable grâce aux BatchNorm. |
| Amazon | **bce** | BCE + pos_weight=2.0 (MIT L1 : gestion déséquilibre) : meilleur équilibre Recall/Precision sur le dataset déséquilibré (1:2). gap=0.081 < focal (0.051) mais meilleur composite grâce au rappel plus élevé. |

### Verdict final par dataset

| Dataset | Composite | vs Cible | CI 95% | Décision | Commentaire |
|---------|-----------|---------|--------|---------|-------------|
| Restaurants | 0.9742 | +15.4 pts | [0.941, 1.00] | **DEPLOY** ✅ | Très performant — gap evolution exemplaire |
| Amazon | 0.8911 | +14.1 pts | [0.861, 0.918] | **DEPLOY** ✅ | Bon résultat — overfit tardif à corriger via Optuna |
| DBLP holdout | ⏳ | — | ⏳ | — | — |
