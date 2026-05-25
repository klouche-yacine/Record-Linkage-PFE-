# Résultats — char_transformer

> PFE Record Linkage · vocab=char · MIT L2 · emb_dim=128 · hidden_dim=128
> Statut : restaurants ✅ · amazon ✅ · dblp holdout ⏳

---

## 0. Identité & architecture

**Spécificité (§6 CLAUDE.md)** : MultiheadAttention + BOS/EOS + HNM + SinusoidalPE ★★★★★ — l'architecture la plus complexe de l'audit.

**Architecture** : `nn.Embedding(vocab_size, 128) → SinusoidalPositionalEncoding → [BOS] seq [EOS] → TransformerEncoderLayer(num_heads=2, num_layers=1) → _mean_pool(out, mask) → F.normalize`. BOS/EOS (Begin/End Of Sequence) encadrent la séquence pour ancrer la représentation. Le PE sinusoïdal encode la position absolue des caractères. Hard Negative Mining actif.

**C6 (§10c)** : `num_heads: 4→2`, `num_layers: 2→1` — capacité réduite pour éviter l'overfit sur petits datasets (restaurants/amazon). Fix validé : gaps négatifs obtenus sans dégradation de composite.

**Score** : `(cosine + 1) / 2` → [0, 1] linéaire (SiameseBase standard).

**Référence MIT** : MultiheadAttention (MIT L2 : mécanisme d'attention multi-têtes) · Positional Encoding (MIT L2 : encodage positionnel sinusoïdal) · BOS/EOS (MIT L2 : tokens spéciaux délimiteurs) · HNM (MIT L2 : active learning) · Temperature scaling (MIT L1 : calibration, via SiameseBase).

---

## 1. Restaurants — normal

### 1.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| **bce ★** | **0.9167** | **0.9659** | **0.8571** | **0.9375** | **0.7895** | **0.8684** | **−0.587** | **4/1** | **GOOD** | **DEPLOY** |
| focal | 0.9083 | 0.9688 | 0.8333 | 0.9375 | 0.7500 | 0.8421 | −0.556 | 5/1 | GOOD | DEPLOY |
| contrastive | 0.6667 | 0.6875 | 0.6667 | 0.6250 | 0.7143 | 0.7368 | −0.381 | 4/6 | GOOD | REJECT |
| triplet | 0.8443 | 0.8835 | 0.7273 | 1.0000 | 0.5714 | 0.6842 | −0.535 | 12/0 | GOOD | REVIEW |

Jeu de test : 38 paires · pos=16 · neg=22 · threshold=0.85

### 1.2 Interprétation bilan

- **bce** (best_loss) : gap=−0.587 — second gap le plus négatif de l'audit restaurants (après rnn_attention triplet −0.608). Recall=0.9375 (FN=1 seulement). FP=4. sgap=0.193 (juste sous 0.20 — borderline, mais compensé par le gap très négatif). ep★=15 : convergence rapide. La capacité réduite C6 (num_heads=2, num_layers=1) génère une régularisation implicite → généralisation sans overfit.
- **focal** : sgap=0.310 — **meilleur score_gap de toutes les losses char_transformer**. gap=−0.556. Composite=0.908 légèrement sous bce. AUC légèrement supérieur (0.969 vs 0.966) mais F1 inférieur (0.833 vs 0.857). FP=5/FN=1.
- **contrastive ⚠ sous-performance sévère** : composite=0.667 (bien en dessous de la cible 0.75). AUC=0.688 (très faible pour un transformer). sgap=0.109 (<0.20). Le char_transformer avec contrastive margin=2.0 ne crée pas d'espace métrique suffisant sur les caractères — l'attention char est insensible aux marges contrastives sur données homogènes restaurants. REJECT.
- **triplet** : Recall=1.0 (FN=0) mais FP=12 (Prec=0.571 — trop de fausses alarmes). REVIEW. L'attention triplet favorise trop le rappel au détriment de la précision sur restaurants — seuil=0.85 laisse passer 12 négatifs aux patterns char similaires.
- **Observation** : tous les gaps très négatifs (−0.38 à −0.59) sauf contrastive (−0.381) — le char_transformer généralize naturellement. C6 a réussi sa mission : pas d'overfit malgré la complexité de l'architecture.

### 1.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| **bce ★** | **[0.826, 0.986]** | **0.160** | **Fiable** |
| focal | [0.821, 0.977] | 0.156 | Fiable |
| contrastive | [0.469, 0.845] | 0.376 | Très large — sous-performance confirmée |
| triplet | [0.786, 0.901] | 0.115 | Modéré — FP=12 pénalise |

### 1.4 Lecture des plots

**G06 Score Distribution (bce)** : Positifs concentrés dans [0.86–0.98], négatifs dans [0.55–0.84]. 4 FP dans [0.85–0.90] — négatifs aux n-grams de caractères similaires. 1 FN dans [0.82–0.84] — positif borderline. Séparation nette malgré sgap borderline.

**G15 Gap Evolution (bce)** : Gap démarre immédiatement très négatif (−0.40 ep=1) et descend régulièrement jusqu'à −0.587 à ep★=15. Aucune remontée — la capacité réduite C6 empêche totalement l'overfit. Courbe monotone exemplaire.

**G06 focal** : score_gap=0.310 — séparation remarquable. Les distributions positifs/négatifs sont nettement plus compactes et séparées que bce. Focal se concentre sur les near-misses et resserre les clusters.

### 1.5 score_gap & erreurs

- bce : score_gap=0.193 (borderline <0.20). FP=4, FN=1. Gap=−0.587 (très négatif — compensatoire).
- focal : score_gap=0.310 — **meilleur score_gap** de l'audit char_transformer. FP=5, FN=1.
- contrastive : score_gap=0.109 (<0.20). Composite=0.667 → sous-performance structurelle.
- triplet : score_gap=0.203 (>0.20). FP=12 → threshold mal calibré ou margin insuffisante.

### 1.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.85 | 0.90 | 0.05 | Borderline — surveiller post-tuned |
| focal | 0.85 | 0.90 | 0.05 | Borderline — surveiller |
| contrastive | 0.85 | 0.85 | 0.00 | ✅ aligné (REJECT — non pertinent) |
| triplet | 0.85 | 0.90 | 0.05 | Borderline — non best_loss |

→ bce (best_loss) drift=0.05 borderline (bti=0.90 vs YAML=0.85). Optuna explorera threshold [0.85, 0.92]. Aucune action C8 immédiate.

### 1.7 Décision + MIT

**DEPLOY** ✅ — composite 0.9167 >> cible 0.82.

**MIT L2** :
- SinusoidalPE + BOS/EOS (MIT L2 : encodage positionnel) : chaque caractère est ancré à sa position dans le nom restaurant → "Burger King" ≠ "King Burger" (l'encodage positionnel distingue l'ordre).
- C6 — capacité réduite (MIT L1 : régularisation par architecture) : num_heads=2, num_layers=1 → régularisation implicite → gap=−0.587 sans aucun overfit.
- Gap très négatif (−0.587) : le transformer réduit ne mémorise pas les patterns restaurants — généralisation native.

---

## 2. Amazon-Google — normal

### 2.1 Tableau 4 losses

| Loss | Composite | AUC | F1 | Recall | Precision | Accuracy | Gap | FP/FN | Statut | Décision |
|------|-----------|-----|-----|--------|-----------|----------|-----|-------|--------|---------|
| **bce ★** | **0.8413** | **0.9157** | **0.7870** | **0.8010** | **0.7734** | **0.8554** | **−0.064** | **46/39** | **GOOD** | **DEPLOY** |
| focal | 0.8341 | 0.9152 | 0.7874 | 0.7653 | 0.8108 | 0.8622 | −0.143 | 35/46 | GOOD | DEPLOY |
| contrastive | 0.6517 | 0.7182 | 0.5232 | 0.7755 | 0.3948 | 0.5289 | −0.453 | 233/44 | GOOD | REJECT |
| triplet | 0.7514 | 0.7988 | 0.6384 | 0.8827 | 0.5000 | 0.6667 | −0.421 | 173/23 | GOOD | REVIEW |

Jeu de test : 588 paires · pos=196 · neg=392 · threshold=0.75

### 2.2 Interprétation bilan

- **bce★** (best_loss) : **gap=−0.064 négatif sur Amazon** — exceptionnel pour un transformer sur ce dataset. FP=46/FN=39 équilibré (Prec=0.773/Recall=0.801). sgap=0.265 (>0.20). CI [0.807, 0.876] fiable. ep★=40 : convergence normale et stable. La capacité réduite C6 empêche l'overfit même sur les 588 paires Amazon.
- **focal** : gap=−0.143 (encore plus négatif que bce — focal + attention char génèrent une régularisation plus forte). FP=35 (moins que bce) mais FN=46 (Recall=0.765). Composite=0.834. AUC quasiment identique (0.915).
- **contrastive near-collapse** : sgap=0.078 (<0.10 → seuil critique), FP=233, ep=2 UNDERFIT. REJECT. Pattern systématique sur Amazon — l'attention char avec contrastive s'effondre rapidement.
- **triplet REVIEW** : composite=0.751 (juste au-dessus de la cible 0.75), FP=173/FN=23, sgap=0.184 (<0.20), ep=7 UNDERFIT. La loss triplet + char_transformer Amazon converge prématurément avec une précision insuffisante (Prec=0.500).

### 2.3 Bootstrap CI (ROBUST-A)

| Loss | CI composite 95% | Largeur | Interprétation |
|------|-----------------|---------|---------------|
| **bce ★** | **[0.807, 0.876]** | **0.069** | **Fiable** |
| focal | [0.798, 0.870] | 0.072 | Fiable |
| contrastive | [0.604, 0.693] | 0.089 | Incertain — REJECT confirmé |
| triplet | [0.718, 0.784] | 0.066 | Fiable — REVIEW |

### 2.4 Lecture des plots

**G06 Score Distribution (bce)** : Négatifs pic [0.55–0.72], positifs pic [0.76–0.92]. Seuil 0.75 positionné au croisement. FP=46 dans [0.75–0.83] — zone de chevauchement réduite par rapport aux LSTM chars. FN=39 dans [0.60–0.74] — descriptions suffisamment différentes pour rester sous le seuil.

**G15 Gap Evolution (bce)** : Démarre légèrement positif (+0.05 ep=1), descend régulièrement et passe **négatif** à ep≈10 puis reste à −0.064. Décroissance monotone sur 40 epochs — le char_transformer réduit n'overfit jamais Amazon. Comparaison : bce char_cnn remontait de 0.002→0.10 entre ep 20 et 90 (overfit tardif) — ici pas de remontée.

**G06 focal** : score_gap=0.248 (>0.20). Distributions légèrement plus compactes que bce — focal resserre les clusters positifs dans [0.77–0.95].

### 2.5 score_gap & erreurs

- bce : score_gap=0.265 (>0.20 — excellent). FP=46, FN=39. Équilibre Prec/Recall sain.
- focal : score_gap=0.248 (>0.20). FP=35 — moins de FP mais plus de FN. gap=−0.143 (plus négatif que bce).
- contrastive : score_gap=0.078 (<0.10 → near-collapse). FP=233 = 59% des négatifs classifiés positifs.
- triplet : score_gap=0.184 (<0.20 mais >0.10). FP=173 — précision trop faible pour Amazon.

### 2.6 Recalibration seuil (C8)

| Loss | Seuil YAML | best_threshold_info | Drift | Action C8 |
|------|-----------|-------------------|-------|-----------|
| bce | 0.75 | 0.75 | 0.00 | ✅ aligné |
| focal | 0.75 | 0.70 | −0.05 | ✅ opt < YAML → conservateur ok |
| contrastive | 0.75 | 0.85 | 0.10 | ⚠ near-collapse — non pertinent |
| triplet | 0.75 | 0.80 | 0.05 | Borderline — non best_loss |

→ bce (best_loss) parfaitement aligné. Aucune action C8 immédiate.

### 2.7 Décision + MIT

**DEPLOY** ✅ — composite 0.8413 >> cible 0.75.

**MIT L2** :
- SinusoidalPE + BOS/EOS (MIT L2 : encodage positionnel) : positionne chaque caractère dans la description Amazon → "8GB RAM" vs "RAM 8GB" sont distincts (ordre préservé). Sur les longues descriptions Amazon (max_len=96), l'encodage positionnel est crucial.
- C6 — capacité réduite (MIT L1 : régularisation) : num_heads=2 au lieu de 4 → l'attention apprend 2 patterns discriminants au lieu de 4 → moins de sur-spécialisation sur Amazon.
- Gap=−0.064 négatif : le transformer réduit généralise sur Amazon là où un transformer complet aurait over-fit (cf. history pre-C6 avec gap > 0.10).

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
| restaurants | bce | 0.9167 | ⏳ | ⏳ | ⏳ — threshold [0.85, 0.92] (drift=0.05) |
| amazon | bce | 0.8413 | ⏳ | ⏳ | ⏳ — lr_contrastive ↓ (near-collapse), triplet lr ↓ |

---

## 6. Synthèse

### Avantages

- **DEPLOY sur les 2 datasets avec gaps négatifs** (−0.587 restaurants, −0.064 amazon) — rare et remarquable.
- **C6 validé** : num_heads=2, num_layers=1 → régularisation implicite → pas d'overfit malgré la complexité transformer.
- **score_gap focal >0.30** (0.310 restaurants) — meilleur score_gap de l'audit char_transformer.
- **Gap amazon négatif (−0.064)** : le char_transformer réduit est l'un des rares modèles à généraliser sur Amazon (avec ngram_rnn et ngram_cnn).
- **SinusoidalPE + BOS/EOS** (MIT L2) : encodage positionnel explicite — avantage sur tous les LSTM/GRU qui dépendent uniquement du BPTT.

### Limites

- **Contrastive sous-performance** : comp=0.667 restaurants (bien sous cible), comp=0.652 amazon (sous cible). La loss contrastive est incompatible avec l'attention char — les marges n-grams caractères et les embeddings attention ne collaborent pas.
- **Triplet REVIEW amazon** : FP=173/Prec=0.500 — précision trop faible. ep=7 UNDERFIT.
- **sgap bce restaurants borderline** (0.193 <0.20) : séparation proche du seuil critique. À surveiller post-tuned.
- **2/4 losses sous-performantes** sur les 2 datasets (contrastive/triplet) — le char_transformer est moins robuste à la fonction de perte que le ngram_cnn (4/4 losses DEPLOY).

### Best loss & pourquoi (MIT)

| Dataset | Best loss | Justification MIT |
|---------|-----------|------------------|
| Restaurants | **bce** | BCE + pos_weight (MIT L1) : Recall=0.9375 (FN=1), gap=−0.587. C6 (MIT L1 : régularisation par réduction capacité) génère une généralisation native. SinusoidalPE (MIT L2) positionne précisément les caractères des noms. |
| Amazon | **bce** | BCE + C6 réduit (MIT L1) : gap=−0.064 NÉGATIF sur Amazon. sgap=0.265 (>0.20). L'attention char réduite (2 têtes) apprend 2 patterns discriminants sans sur-spécialisation. |

### Verdict final par dataset

| Dataset | Composite | vs Cible | CI 95% | Décision | Commentaire |
|---------|-----------|---------|--------|---------|-------------|
| Restaurants | 0.9167 | +9.7 pts | [0.826, 0.986] | **DEPLOY** ✅ | gap=−0.587, C6 validé |
| Amazon | 0.8413 | +9.1 pts | [0.807, 0.876] | **DEPLOY** ✅ | gap négatif sur Amazon — C6 efficace |
| DBLP holdout | ⏳ | — | ⏳ | — | — |

**Actions post-audit :**
- ✅ Aucun C8 immédiat (bce aligned 2 datasets)
- ⏳ Optuna : threshold [0.85, 0.92] restaurants bce (drift=0.05), lr_contrastive ↓ [1e-5, 1e-4] amazon (near-collapse), triplet lr ↓ amazon (UNDERFIT ep=7)
