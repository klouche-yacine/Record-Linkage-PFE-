# Bilan Comparatif — 11 Modèles · Record Linkage PFE

> PFE Master 2 · Yacine Nobicho · Université d'Oran 1 Ahmed Ben Bella
> Audit normal complet : 2026-05-24 · Config v4.1 · CPU · seed=42
> composite = 0.40×AUC + 0.40×F1 + 0.20×Recall (IMMUABLE)

---

## 1. Ranking normal — Restaurants

Cible : composite ≥ 0.82 · threshold par modèle (§6 CLAUDE.md)

| # | Modèle | Best loss | Composite | vs Cible | score_gap | CI 95% | Gap tv | FP/FN | Décision |
|---|--------|-----------|-----------|----------|-----------|--------|--------|-------|---------|
| 1 | **ngram_cnn** | triplet | **0.9735** | +15.4 pts | 0.156 | [0.914, 1.00] | −0.204 | 0/1 | **DEPLOY** ✅ |
| 2 | **char_cnn** | focal | **0.9742** | +15.4 pts | 0.195 | [0.941, 1.00] | +0.006 | 2/0 | **DEPLOY** ✅ |
| 3 | **char_phonetic** | bce | **0.9466** | +12.7 pts | 0.328 | [0.848, 1.00] | −0.040 | 1/1 | **DEPLOY** ✅ |
| 4 | **rnn_attention** | triplet | **0.9578** | +13.8 pts | 0.235 | [0.912, 1.00] | −0.608 | 3/0 | **DEPLOY** ✅ |
| 5 | **char_transformer** | bce | **0.9167** | +9.7 pts | 0.193 | [0.826, 0.986] | −0.587 | 4/1 | **DEPLOY** ✅ |
| 6 | **char_lstm** | focal | **0.9461** | +12.6 pts | 0.289 | [0.860, 1.00] | −0.327 | 0/2 | **DEPLOY** ✅ |
| 7 | **rnn_attention focal** | focal | 0.9148 | +9.5 pts | 0.234 | [0.821, 0.988] | −0.373 | 2/2 | DEPLOY ✅ |
| 8 | **ngram_bilstm** | bce | **0.8848** | +6.5 pts | 0.232 | [0.773, 0.973] | −0.042 | 3/2 | **DEPLOY** ✅ |
| 9 | **ngram_rnn** | focal | **0.8875** | +6.75 pts | 0.226 | [0.764, 0.988] | −0.139 | 2/2 | **DEPLOY** ✅ |
| 10 | **ngram_lstm** | bce | **0.8826** | +6.3 pts | 0.276 | [0.759, 0.975] | −0.370 | 0/4 | **DEPLOY** ✅ |
| 11 | **char_bilstm** | focal | **0.8730** | +5.3 pts | 0.273 | [0.736, 0.977] | −0.248 | 2/3 | **DEPLOY** ✅ |
| 12 | **tfidf** | triplet | **0.9879** | +16.8 pts | 0.108 | [0.966, 1.00] | — | 1/0 | **DEPLOY** ✅ |

**Tous les 11 modèles DEPLOY restaurants** — la cible 0.82 est largement atteinte.

### Observations restaurants

- **tfidf** : composite=0.9879 (le plus élevé) — baseline TF-IDF imbattable sur données homogènes restaurants. Preuve que la complexité architecturale n'est pas toujours nécessaire.
- **Gaps très négatifs** : TOUS les modèles ont des gaps négatifs sur restaurants (sauf char_cnn focal +0.006 quasi nul) — caractéristique universelle : les modèles généralisent naturellement sur les données restauranst homogènes.
- **score_gap >0.20** : la majorité des modèles. Exceptions : tfidf (0.108) et char_transformer bce (0.193 borderline).
- **FP=0** : tfidf (triplet), char_lstm (focal), ngram_lstm (bce), ngram_cnn (triplet), rnn_attention (contrastive) — Précision=1.0 sur plusieurs modèles.
- **Recall=1.0** : char_cnn (focal), triplet (rnn_attention), char_phonetic contrastive (collapse-like) — tous les matchs trouvés.
- **Meilleur score_gap** : char_phonetic bce = 0.328, char_lstm focal = 0.289, ngram_lstm bce = 0.276.

---

## 2. Ranking normal — Amazon-Google

Cible : composite ≥ 0.75 · threshold=0.75 pour la plupart

| # | Modèle | Best loss | Composite | vs Cible | score_gap | CI 95% | Gap tv | FP/FN | Décision |
|---|--------|-----------|-----------|----------|-----------|--------|--------|-------|---------|
| 1 | **ngram_cnn** | triplet | **0.9498** | +19.98 pts | 0.160 | [0.930, 0.966] | −0.008 | 27/8 | **DEPLOY** ✅ ⭐ |
| 2 | **ngram_bilstm** | focal | **0.8611** | +11.1 pts | 0.258 | [0.828, 0.893] | +0.026 | 14/49 | **DEPLOY** ✅ |
| 3 | **ngram_rnn** | focal | **0.8849** | +13.5 pts | 0.247 | [0.851, 0.915] | −0.035 | 22/32 | **DEPLOY** ✅ |
| 4 | **tfidf** | focal | **0.8817** | +13.2 pts | 0.135 | [0.852, 0.908] | — | 43/28 | **DEPLOY** ✅ |
| 5 | **ngram_lstm** | bce | **0.8798** | +12.98 pts | 0.209 | [0.855, 0.904] | +0.076 | 83/15 | **DEPLOY** ✅ |
| 6 | **char_cnn** | bce | **0.8911** | +14.1 pts | 0.143 | [0.861, 0.918] | +0.081 | 40/26 | **DEPLOY** ✅ |
| 7 | **char_phonetic** | triplet | **0.8338** | +8.4 pts | 0.136 | [0.803, 0.862] | −0.465 | 101/22 | **DEPLOY** ✅ |
| 8 | **char_transformer** | bce | **0.8413** | +9.1 pts | 0.265 | [0.807, 0.876] | −0.064 | 46/39 | **DEPLOY** ✅ |
| 9 | **rnn_attention** | focal | **0.8253** | +7.5 pts | 0.242 | [0.787, 0.860] | +0.046 | 45/46 | **DEPLOY** ✅ |
| 10 | **char_bilstm** | focal | **0.7888** | +3.9 pts | 0.227 | [0.748, 0.826] | +0.104 | 64/49 | **REVIEW ⚠** |
| 11 | **char_lstm** | focal | **0.7724** | +2.2 pts | 0.132 | [0.746, 0.797] | −0.081 | 213/11 | **REVIEW ⚠** |

### Observations Amazon

- **ngram_cnn ⭐ CHAMPION AMAZON** : composite=0.9498 — surpasse tous les autres de 6+ pts. Gap quasi nul (−0.008), 4/4 losses DEPLOY, CI très étroit [0.930, 0.966]. Architecture surprise de l'audit.
- **REVIEW** : char_bilstm et char_lstm — composite marginalement au-dessus de 0.75 mais avec FP massifs et 2 COLLAPSE losses. Autorisés tuned.
- **Modèles avec gap négatif Amazon** : ngram_cnn, ngram_rnn, char_phonetic (4/4!), char_transformer, char_lstm. Remarquable.
- **score_gap >0.20** : ngram_bilstm (0.258), rnn_attention (0.242), ngram_rnn (0.247), char_transformer (0.265), ngram_lstm (0.209).
- **COLLAPSE contrastive systématique** : char_lstm, char_bilstm, ngram_rnn, rnn_attention — tous en COLLAPSE sur Amazon contrastive (sgap<0.05). La loss contrastive + lr=5e-4 + margin=2.5 → effondrement ep=1-2. À corriger via Optuna (lr_contrastive ↓).
- **Modèles avec FP massifs** : tfidf (143 FP), ngram_lstm (83 FP), char_phonetic (101 FP).

---

## 3. Patterns transversaux

### 3.1 Comportement par architecture

| Architecture | Restaurants | Amazon | Pattern clé |
|-------------|-------------|--------|------------|
| TF-IDF | 0.9879 ✅ (le meilleur) | 0.8817 ✅ | Baseline imbattable restaurants |
| CNN (char/ngram) | 0.974/0.974 ✅ | 0.891/0.950 ✅ | Meilleur sur Amazon — ngram_cnn ⭐ |
| LSTM unidirectionnel | 0.946/0.883 ✅ | REVIEW/0.880 ✅ | char_lstm fragile Amazon |
| BiLSTM | 0.873/0.885 ✅ | REVIEW/0.861 ✅ | ngram_bilstm corrige char_bilstm |
| GRU (ngram_rnn) | 0.888 ✅ | 0.885 ✅ | Léger et efficace — gap négatif Amazon |
| GRU+Attention | 0.958 ✅ | 0.825 ✅ | Recall=1.0 restaurants (HNM) |
| Transformer | 0.917 ✅ | 0.841 ✅ | Gap négatif Amazon (C6 validé) |
| Phonétique | 0.947 ✅ | 0.834 ✅ | 4/4 gaps négatifs Amazon — unique |

### 3.2 Vocabulary : char vs ngram

| Vocab | Restaurants (meilleur modèle) | Amazon (meilleur modèle) | Avantage |
|-------|------------------------------|--------------------------|---------|
| char | char_cnn 0.974 | char_cnn 0.891 | Restaurants OK · Amazon limité |
| ngram | ngram_cnn 0.974 | **ngram_cnn 0.950** | **Amazon : ngram domine** |
| text | tfidf **0.988** | tfidf 0.882 | Baseline homogène |

**Conclusion** : le vocabulaire n-gram est supérieur sur Amazon (+6% vs char équivalent). Sur restaurants, char et ngram sont équivalents.

### 3.3 Loss function dominante par dataset

| Dataset | Loss qui gagne | Fréquence | Pattern |
|---------|---------------|-----------|---------|
| Restaurants | triplet, focal, bce | quasi-équitable | Toutes les losses marchent |
| Amazon | focal | 7/11 modèles | Focal α=0.85/γ=2.0 — gestion déséquilibre |
| Amazon | bce | 3/11 modèles | pos_weight=2.0 compense |
| Partout | contrastive | 0/11 (best_loss) | COLLAPSE systématique Amazon |

### 3.4 Collapses identifiés (Amazon)

| Modèle | Loss | sgap | Cause | Statut |
|--------|------|------|-------|--------|
| char_lstm | contrastive | 0.022 | lr=5e-4 + margin=2.5 → ep=1 | COLLAPSE |
| char_bilstm | contrastive | 0.012 | idem | COLLAPSE |
| char_bilstm | triplet | 0.068 | near-collapse | REJECT |
| ngram_rnn | contrastive | 0.011 | idem | COLLAPSE |
| rnn_attention | contrastive | 0.019 | idem | COLLAPSE |
| rnn_attention | triplet | 0.089 | near-collapse | REJECT |
| char_transformer | contrastive | 0.078 | near-collapse ep=2 | REJECT |
| char_phonetic | — | — | Contrastive STABLE (phon. régularise) | GOOD |

**Fix Optuna prioritaire** : `lr_contrastive` ↓ [1e-5, 1e-4] pour tous les modèles LSTM/GRU/attention.

---

## 4. C8 — Recalibrages appliqués

| Modèle | Dataset | Loss | Ancien threshold | Nouveau | Motif |
|--------|---------|------|-----------------|---------|-------|
| char_lstm | amazon | (global) | 0.65 | **0.70** | focal best_threshold=0.70, drift=0.05 |

**Tous les autres thresholds restent inchangés** — la plupart des best_loss sont parfaitement alignés (drift=0.00) ou borderline (drift=0.05 → Optuna explorera).

---

## 5. Score gap — Vue d'ensemble

| Zone | Modèles | Interprétation |
|------|---------|---------------|
| **sgap > 0.25** | char_phonetic rest(0.328), char_lstm rest(0.289), ngram_lstm rest(0.276), char_bilstm rest(0.273), triplet rest(0.271), ngram_bilstm amz(0.258), char_transformer amz(0.265), ngram_rnn amz(0.247), rnn_attention amz(0.242) | ✅ Excellent — espace métrique très sain |
| **sgap 0.20–0.25** | Majorité des modèles | ✅ Sain — séparation suffisante |
| **sgap 0.15–0.20** | ngram_cnn rest(0.156), char_cnn rest(0.195), char_transformer rest(0.193) | ⚠ Borderline — surveillé |
| **sgap 0.10–0.15** | tfidf(0.108/0.135), char_phonetic amz(0.13x) | ⚠ Acceptable — amélioration souhaitée |
| **sgap <0.10** | Collapses (contrastive Amazon) | ❌ COLLAPSE / near-collapse |

---

## 6. Actions tuned — Priorités Optuna

### 6.1 Priorité HAUTE (REVIEW → viser DEPLOY)

| Modèle | Dataset | Décision normale | Cible tuned | Levier principal |
|--------|---------|-----------------|-------------|-----------------|
| char_lstm | amazon | REVIEW (0.772) | DEPLOY | lr ↓, lr_contrastive ↓ |
| char_bilstm | amazon | REVIEW (0.789) | DEPLOY | lr_contrastive ↓, dropout/wd ↑ |

### 6.2 Priorité NORMALE (DEPLOY → améliorer composite)

| Modèle | Dataset | Composite normal | Levier |
|--------|---------|-----------------|--------|
| ngram_cnn | restaurants | 0.974 | triplet margin, lr |
| char_cnn | amazon | 0.891 | dropout ↑ (overfit tardif), threshold |
| rnn_attention | amazon | 0.825 | bce dropout (OVERFIT), contrastive lr ↓ |
| char_phonetic | restaurants | 0.947 | epochs_bce ↑ (max=60), phonetic_ratio |
| char_phonetic | amazon | 0.834 | threshold [0.75, 0.82], phonetic_ratio [0.15, 0.40] |

### 6.3 Correction systématique — COLLAPSE contrastive Amazon

**Pour tous les modèles LSTM/GRU/attention** : `lr_contrastive ∈ [1e-5, 1e-4]` (vs actuel 5e-4).
Appliqué via Optuna sur chaque modèle dans la stratégie `contrastive`.

---

## 7. Résultats tuned (⏳ — à remplir)

| Modèle | Rest. normal | Rest. tuned | Delta rest. | Amz normal | Amz tuned | Delta amz |
|--------|-------------|------------|------------|------------|----------|----------|
| tfidf | 0.9879 | ⏳ | ⏳ | 0.8817 | ⏳ | ⏳ |
| char_cnn | 0.9742 | ⏳ | ⏳ | 0.8911 | ⏳ | ⏳ |
| ngram_cnn | 0.9735 | ⏳ | ⏳ | 0.9498 | ⏳ | ⏳ |
| char_lstm | 0.9461 | ⏳ | ⏳ | 0.7724 | ⏳ | ⏳ |
| ngram_lstm | 0.8826 | ⏳ | ⏳ | 0.8798 | ⏳ | ⏳ |
| char_bilstm | 0.8730 | ⏳ | ⏳ | 0.7888 | ⏳ | ⏳ |
| ngram_bilstm | 0.8848 | ⏳ | ⏳ | 0.8611 | ⏳ | ⏳ |
| ngram_rnn | 0.8875 | ⏳ | ⏳ | 0.8849 | ⏳ | ⏳ |
| rnn_attention | 0.9578 | ⏳ | ⏳ | 0.8253 | ⏳ | ⏳ |
| char_transformer | 0.9167 | ⏳ | ⏳ | 0.8413 | ⏳ | ⏳ |
| char_phonetic | 0.9466 | ⏳ | ⏳ | 0.8338 | ⏳ | ⏳ |

---

## 8. K-fold CV — ROBUST-B (⏳ — à remplir)

Restaurants uniquement (menu [6] main.py). 5 folds recommandés.

| Modèle | Composite ponctuel | CV mean±std | Décision ROBUST-B |
|--------|-------------------|------------|------------------|
| tfidf | 0.9879 | 0.9756±0.023 ✅ | DEPLOY (validé) |
| char_cnn | 0.9742 | ⏳ | ⏳ |
| ngram_cnn | 0.9735 | ⏳ | ⏳ |
| char_lstm | 0.9461 | ⏳ | ⏳ |
| ngram_lstm | 0.8826 | ⏳ | ⏳ |
| char_bilstm | 0.8730 | ⏳ | ⏳ |
| ngram_bilstm | 0.8848 | ⏳ | ⏳ |
| ngram_rnn | 0.8875 | fold0=0.9321 focal · ⏳ mean±std | ⏳ folds 1-4 manquants |
| rnn_attention | 0.9578 | ⏳ | ⏳ |
| char_transformer | 0.9167 | ⏳ | ⏳ |
| char_phonetic | 0.9466 | ⏳ | ⏳ |

#### ngram_rnn cv_fold0 — détail par loss

| Loss | cv_fold0 | normal | Delta |
|------|----------|--------|-------|
| bce | 0.8283 | 0.8245 | +0.0038 |
| **focal ★** | **0.9321** | **0.8875** | **+0.0446** |
| contrastive | 0.8899 | 0.7481 | +0.1417 |
| triplet | 0.8373 | 0.8314 | +0.0059 |

> **Note** : contrastive +14 pts en fold0 → le collapse restaurants est fold-dépendant (split favorable). Focal +4.5 pts → le run normal sous-estimait le potentiel du modèle.

---

## 9. Delta cross-domain — DBLP holdout (⏳ — à remplir)

Après run holdout [4]. delta = composite(dblp) − composite(source).

| Modèle | Source rest. | Source amz | comp(dblp/rest) | comp(dblp/amz) | delta/rest | delta/amz |
|--------|-------------|-----------|----------------|----------------|-----------|----------|
| tfidf | 0.9879 | 0.8817 | ⏳ | ⏳ | ⏳ | ⏳ |
| char_cnn | 0.9742 | 0.8911 | ⏳ | ⏳ | ⏳ | ⏳ |
| ngram_cnn | 0.9735 | 0.9498 | ⏳ | ⏳ | ⏳ | ⏳ |
| … | … | … | ⏳ | ⏳ | ⏳ | ⏳ |

---

## 10. Verdict global — Recommandation déploiement

### Par dataset

**Restaurants :** `tfidf` (composite=0.9879) si vitesse de déploiement prioritaire. `ngram_cnn` ou `char_cnn` (0.974) si représentation neuronale requise. `rnn_attention` (0.958) si Recall=1.0 indispensable.

**Amazon :** `ngram_cnn` ⭐ (composite=0.9498, 4/4 losses DEPLOY, CI [0.930, 0.966]) — modèle de référence. Backup : `ngram_rnn` (0.885, gap négatif) ou `char_cnn` (0.891).

**Multi-dataset (restaurants + amazon) :** `ngram_cnn` — le seul modèle avec composite >0.97 restaurants ET >0.94 amazon. Architecture CNN n-gram robuste à la fonction de perte.

### Résumé des décisions normales

| Décision | Restaurants | Amazon | Commentaire |
|---------|------------|--------|------------|
| **DEPLOY** | 11/11 ✅ | 9/11 ✅ | Toutes cibles atteintes |
| **REVIEW** | 0/11 | 2/11 ⚠ | char_lstm + char_bilstm amazon — marginaux |
| **REJECT** | 0/11 | 0/11 | Aucun modèle rejeté sur best_loss |

*Dernière mise à jour : 2026-05-24 — Audit normal 11/11 modèles complété.*
