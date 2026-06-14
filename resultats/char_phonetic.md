---
model: char_phonetic
complexite: ★★★★★
mit: L1+L2
vocab: text
score_formula: (cosine(A,B) + 1) / 2
champion_loss_objectif: focal   # focal (resto) ; amazon : aucune loss ne tient prec>0.80 (phonétique bruite)
objectif: "accuracy>0.80 ET precision>0.80, recall max"
datasets:
  restaurants:
    decision: DEPLOY
    best_loss: focal
    composite: 0.9204
    auc: 0.9600
    f1: 0.9030
    recall: 0.8750
    prec: 0.9330
    acc: 0.9210
    objectif_atteint: true          # focal (prec 0.933) · bce (prec 0.933) ✓ — le canal phonétique aide sur les NOMS
    ci_status: SUSPECT              # test 38 (w≈0.19) MAIS K-fold bce/focal STABLE (std 0.026-0.035)
    tuned: true
    tuned_best_loss: focal
    tuned_composite: 0.9856
    tuning_verdict: AIDE            # focal +0.065 (0.920→0.986) · contrastive +0.122 (collapse réparé) · triplet +0.023 · bce −0.001
    tuned_metrics:                  # 4 losses complètes (test 38) — pour dashboard
      bce:         {comp: 0.9200, auc: 0.997, f1: 0.897, prec: 1.000, recall: 0.812, acc: 0.921, sgap: 0.319, ep: 14, statut: GOOD, delta: -0.001}
      focal:       {comp: 0.9856, auc: 0.994, f1: 0.970, prec: 0.941, recall: 1.000, acc: 0.974, sgap: 0.284, ep: 11, statut: GOOD, delta: +0.065}
      contrastive: {comp: 0.9580, auc: 0.989, f1: 0.938, prec: 0.938, recall: 0.938, acc: 0.947, sgap: 0.281, ep: 30, statut: GOOD, delta: +0.122}
      triplet:     {comp: 0.9386, auc: 0.969, f1: 0.909, prec: 0.882, recall: 0.938, acc: 0.921, sgap: 0.277, ep: 13, statut: GOOD, delta: +0.023}
  amazon_google:
    decision: REVIEW              # composite-DEPLOY (≥0.75) mais OBJECTIF non tenu : prec<0.80 sur les 4 losses (phonétique bruite)
    best_loss: triplet
    composite: 0.8487
    auc: 0.9180
    f1: 0.7870
    recall: 0.8320
    prec: 0.7480
    acc: 0.8500
    objectif_atteint: false         # AUCUNE loss ne tient prec>0.80 (triplet 0.748, focal 0.735, bce 0.57, contrastive 0.546)
    ci_status: SOLIDE               # test 588 (w≈0.07)
    tuned: true
    tuned_best_loss: triplet
    tuned_composite: 0.8503
    tuning_verdict: NEUTRE          # triplet +0.002 · focal +0.064 · contrastive +0.007 · bce −0.017 — mais prec reste <0.80
    tuned_metrics:                  # 4 losses complètes (test 588) — pour dashboard
      bce:         {comp: 0.7951, auc: 0.886, f1: 0.722, recall: 0.760, prec: 0.687, acc: 0.804, sgap: 0.128, ep: 4,  statut: GOOD, delta: -0.017}
      focal:       {comp: 0.8493, auc: 0.913, f1: 0.792, recall: 0.837, prec: 0.752, acc: 0.854, sgap: 0.140, ep: 6,  statut: GOOD, delta: +0.064}
      contrastive: {comp: 0.8138, auc: 0.892, f1: 0.678, recall: 0.929, prec: 0.534, acc: 0.706, sgap: 0.105, ep: 11, statut: GOOD, delta: +0.007}
      triplet:     {comp: 0.8503, auc: 0.918, f1: 0.777, recall: 0.862, prec: 0.707, acc: 0.835, sgap: 0.126, ep: 8,  statut: GOOD, delta: +0.002}
  dblp_holdout:
    decision: ROBUSTE
    best_loss: triplet
    composite: 0.9276
    acc: 0.8400
    prec: 0.7070
    recall: 1.0000
    n_sources: 2                    # DBLP évalué via vocab amazon ET vocab restaurants
    delta_normal: 0.079000          # composite(dblp triplet 0.9276) − composite(source amazon triplet 0.8487)
    delta_tuned: 0.102300           # composite(dblp tuned focal 0.9517) − composite(source amazon focal tuned 0.8493)
    tuning_holdout_verdict: AIDE_PARTIEL  # bce/focal montent (G22 +0.028/+0.031) ; contrastive/triplet régressent (−0.017/−0.038)
    source_dataset: amazon_google
    verdict: ROBUSTE                # composite haut MAIS sur-prédiction systématique (prec 0.59-0.71) — phonétique bruite en cross-domain
    sources:                        # 2-source holdout — delta par source × loss
      amazon_google:
        bce:         {dblp: 0.8952, src: 0.8122, delta: +0.083}
        focal:       {dblp: 0.9205, src: 0.7852, delta: +0.135}
        contrastive: {dblp: 0.8919, src: 0.8065, delta: +0.085}   # prec 0.595 — sur-prédit
        triplet:     {dblp: 0.9276, src: 0.8487, delta: +0.079}   # prec 0.707 — sur-prédit
      restaurants:
        bce:         {dblp: 0.8755, src: 0.9107, delta: -0.035}
        focal:       {dblp: 0.8699, src: 0.9204, delta: -0.051}   # source focal resto forte → headroom
        contrastive: {dblp: 0.8618, src: 0.8359, delta: +0.026}
        triplet:     {dblp: 0.8581, src: 0.9156, delta: -0.058}
    sources_tuned:                  # 2-source holdout TUNED (poids + vocab source TUNÉS)
      amazon_google:
        bce:         {dblp: 0.9236, src: 0.7951, delta: +0.129}   # prec 0.684 — sur-prédit
        focal:       {dblp: 0.9517, src: 0.8493, delta: +0.102}
        contrastive: {dblp: 0.8748, src: 0.8138, delta: +0.061}   # prec 0.537 — sur-prédit
        triplet:     {dblp: 0.8899, src: 0.8503, delta: +0.040}
      restaurants:
        bce:         {dblp: 0.8429, src: 0.9200, delta: -0.077}
        focal:       {dblp: 0.8471, src: 0.9856, delta: -0.139}   # source focal resto tunée quasi parfaite (0.986) → headroom
        contrastive: {dblp: 0.8531, src: 0.9580, delta: -0.105}
        triplet:     {dblp: 0.8629, src: 0.9386, delta: -0.076}
    delta_tuned_vs_normal:          # G22 — composite(dblp tuned) − composite(dblp normal), source amazon
      bce: +0.0284
      focal: +0.0311
      contrastive: -0.0170
      triplet: -0.0377
    champion_cross_source: focal    # meilleur compromis composite/prec en tuné (DBLP 0.9517, prec 0.789) ; metric losses sur-prédisent
champion_par_dataset:
  restaurants: focal
  amazon_google: triplet            # best composite (REVIEW — prec <0.80)
  dblp_holdout: focal               # tuned (normal best triplet sur-prédit)
tuning:
  disponible: [amazon_google, restaurants]
  manquant: []
  optuna_trials:
    amazon_google: {bce_focal: 60, contrastive: 80, triplet: 80}   # TPE actif partout (gros budgets)
    restaurants:   {bce_focal: 42, contrastive: 80, triplet: 76}
  tpe_actif: true                  # tous ≥ 8 trials (tuning très propre)
runs_disponibles:
  restaurants: {normal: true, tuned: true, cv: true}
  amazon_google: {normal: true, tuned: true, cv: false}
  dblp_acm: {holdout_normal: true, holdout_tuned: true}
date_audit: 2026-06-13
---

# char_phonetic — Char + Phonetic Dual-Path Siamese (★★★★★ · MIT L1+L2)

> **Encodeur** : architecture **dual-path** — `EmbeddingBag` sur les caractères ‖ canal **phonétique**
> (**Soundex/Metaphone** via `jellyfish`, prototypes en `register_buffer` au build) → **concaténation** (pondérée par
> `phonetic_ratio`) → projection → `F.normalize` L2 → **score = `(cosine(A,B)+1)/2`**. Vocab **text** (mots), emb_dim 64.
> Knob **`phonetic_ratio`** : 0.5 par défaut (restaurants), **réduit à 0.25 sur amazon** (fix C7 — le canal phonétique
> bruite les descriptions produit). Seul modèle du projet à injecter une **connaissance phonétique explicite** (MIT L1).
>
> **Comment lire cette fiche** : §1.0 = *comment* le texte traverse le modèle · §1 = ce qu'il *apprend* ·
> §2 = résultats *réels* test · §3 = *robustes* (CI + K-fold) · §4 = seuil objectif · §5 = le *tuning* aide-t-il ·
> §6 = *généralise*-t-il (holdout 2 sources) · §7 = actions · §8 = décision.
>
> **Thèse de la fiche — le feature engineering phonétique est une arme à DOUBLE TRANCHANT (MIT L1).**
> char_phonetic ajoute un canal phonétique (Soundex/Metaphone) au char : deux mots qui *sonnent* pareil
> (« Smith »/« Smyth », « Joe's »/« Joes ») ont le même code. **Sur restaurants** (noms propres, variations
> orthographiques), c'est un atout majeur : focal 0.9204 normal → **0.9856 tuné** (le meilleur restaurants tuné du
> projet), bce/focal prec 0.933. **Sur amazon** (descriptions produit longues), c'est **contre-productif** : le canal
> phonétique fait matcher des produits différents qui partagent des sons génériques → **precision < 0.80 sur les 4
> losses** (triplet 0.748, bce 0.57) → **REVIEW**. Le knob `phonetic_ratio` réduit à 0.25 (C7) atténue mais ne
> supprime pas le problème. **Leçon de clôture du projet : une feature ne vaut que pour le domaine qui la justifie** —
> le phonétique est fait pour les noms, pas pour les références produit. En cross-domain (dblp), le composite est haut
> (triplet 0.9276) mais la **sur-prédiction phonétique persiste** (prec 0.71).

---

## §1.0 — ARCHITECTURE PAS-À-PAS (comment une paire traverse le modèle)

> Trace du forward réel (`models/char_phonetic.py` `encode()` → `SiameseBase.forward()`), dimensions pour
> `emb_dim=64`, `hidden_dim=128`, `phonetic_ratio=0.25` (amazon). La colonne **pourquoi** est ancrée sur une preuve de CET audit.

| # | Étape (code) | Transformation des dimensions | Pourquoi (preuve audit) |
|---|--------------|-------------------------------|--------------------------|
| 1 | **clean** `_clean_text` | `"Joe's Café"` → `"joe's cafe"` | NFC + lowercase ; amazon `strip_html` + `min_token=2` |
| 2a | **char path** `EmbeddingBag` | tokens char → `[batch, 64]` | EmbeddingBag = mean-pooling efficace sur le sac de caractères (MIT L1) |
| 2b | **phonetic path** Soundex/Metaphone | mots → codes phonétiques → `[batch, phon_dim]` | `jellyfish` encode chaque mot par son SON (`register_buffer`). **« smith »/« smyth » → même code** — c'est l'atout restaurants (§2) et le bruit amazon |
| 3 | **concat pondérée** `phonetic_ratio` | `[batch, 64] ‖ [batch, phon_dim]` → `[batch, 64+phon_dim]` | `phon_dim = round(hidden × phonetic_ratio)`. **0.5 resto · 0.25 amazon (C7)** : réduit le poids phonétique là où il bruite |
| 4 | **projection** `Linear → hidden` | → `[batch, 128]` | fusionne char + phonétique dans l'espace Siamese |
| 5 | **dropout** | `[batch, 128]` | 0.30 (MIT L1) |
| 6 | **F.normalize** `p=2, dim=1` [R01] | `[batch, 128]` → `[batch, 128]` sur l'hypersphère | metric learning : distance angulaire (cosine) — contrat R01 |
| 7 | **forward Siamese** [R02] | `encode(A), encode(B)` → `cosine` → `(cosine+1)/2` | poids **partagés** A/B ; score ∈ [0,1] |

**Pourquoi le canal phonétique (ancré sur le contraste resto/amazon).** Sur **restaurants**, les paires positives
diffèrent souvent par l'orthographe d'un même nom (« Art's »/« Arts », « Café »/« Cafe ») → le code phonétique les
rapproche → focal prec 0.933, 0.9856 tuné. Sur **amazon**, les descriptions produit partagent des sons génériques
(« pro », « deluxe », « edition ») sans être le même produit → le phonétique génère des **faux positifs** (§2 : triplet
55 FP) → prec 0.748. Le knob `phonetic_ratio=0.25` (C7) **réduit** le canal sur amazon mais ne le neutralise pas.
**C'est la démonstration MIT L1 que le feature engineering est domaine-dépendant.**

---

## §0 — SYNTHÈSE & DÉCISION

| Dataset | Décision | best_loss (composite) | champion objectif (acc&prec>0.80) | En une phrase |
|---------|----------|-----------------------|-----------------------------------|---------------|
| **restaurants** | **DEPLOY** | focal 0.9204 (acc 0.921 / prec 0.933 / rec 0.875) | **focal, bce** ✓ (prec 0.933) | le phonétique **aide sur les noms** → focal 0.986 tuné (meilleur resto tuné du projet) |
| **amazon_google** | **REVIEW** | triplet 0.8487 (acc 0.850 / prec 0.748 / rec 0.832) | **aucune** (prec < 0.80 partout) | le phonétique **bruite les descriptions produit** → precision plafonne sous 0.80 |
| **dblp (holdout)** | **ROBUSTE** | triplet 0.9276 · Δ_amz=+0.079 | focal tuné (prec 0.789) | composite haut MAIS **sur-prédiction phonétique** (prec 0.71) ; tuning AIDE bce/focal |

**Verdict modèle.** char_phonetic est le modèle le plus **spécialisé** du projet : il injecte une connaissance phonétique
explicite (Soundex/Metaphone), inédite parmi les 11. Son comportement est **dicté par le domaine** — c'est la leçon de
clôture. Sur **restaurants** (noms propres, variations orthographiques), le canal phonétique est un atout net : focal
0.9204 → **0.9856 tuné** (le meilleur restaurants tuné du projet), bce/focal prec 0.933, K-fold stable. Sur **amazon**
(descriptions produit), il est **contre-productif** : le phonétique apparie des produits différents aux sons communs →
**precision < 0.80 sur les 4 losses** (triplet 0.748, bce 0.57) → **REVIEW**, malgré un composite > 0.75 (porté par le
recall). Le `phonetic_ratio` réduit à 0.25 (C7) atténue sans résoudre. En **cross-domain**, le composite est élevé
(triplet 0.9276) mais la **sur-prédiction persiste** (prec 0.71) → robuste au sens composite, fragile au sens precision.
Le tuning est **très propre** (TPE actif, 42-80 trials) et **AIDE fort sur restaurants** (focal +0.065, contrastive
collapse réparé +0.122).

### Rang parmi les 11 modèles (source `comparison_master.md`)

| Dataset | Rang char_phonetic | composite (best_loss) | lecture |
|---------|--------------------|------------------------|---------|
| restaurants | **haut de grille (tuné)** | 0.9204 → **0.9856** focal tuné | le phonétique excelle sur les noms — meilleur resto tuné |
| amazon_google | **bas de grille (REVIEW)** | 0.8487 triplet | la feature phonétique nuit aux descriptions produit |

---

## §1 — CE QUE LE MODÈLE APPREND (dynamique train → val → test)

> Source : `run_{loss}.log` PARTIE 1/2/3 + `convergence_speed`/`best_epoch`/`gap`/`score_gap` du run_report.

### Synthèse de l'apprentissage — 4 losses × 2 datasets (normal)

| Dataset | Loss | ep★ | gap (train−val) | score_gap | ce qu'il apprend |
|---------|------|-----|------------------|-----------|------------------|
| resto | **focal ★** | 16 | +0.011 | 0.293 | **bien séparé** (sgap 0.293), prec 0.933 — le phonétique aide |
| resto | bce | 64 | +0.034 | 0.319 | apprend lentement (ep 64, epochs_bce=100), prec 0.933 |
| resto | triplet | 8 | −0.441 | 0.271 | prec 0.789, recall 0.938 |
| resto | contrastive | 2 | −0.348 | 0.154 | ⚠ converge ep 2 → collapse (prec 0.421, 22 FP) |
| amazon | **triplet ★** | 27 | −0.478 | 0.146 | best composite mais **prec 0.748** (phonétique = FP) |
| amazon | bce | 9 | −0.223 | 0.127 | prec 0.57 — beaucoup de FP phonétiques |
| amazon | contrastive | 8 | −0.490 | 0.122 | prec 0.546 — sur-prédit |
| amazon | focal | 9 | −0.230 | 0.141 | prec 0.735 (le moins mauvais en precision) |

**Lecture.** Le contraste domaine est net. Sur **restaurants**, focal/bce séparent bien (sgap 0.29-0.32, prec 0.933) —
le phonétique rapproche les variantes de noms. Sur **amazon**, **toutes les losses ont une precision faible** (0.55-0.75)
car le canal phonétique génère des faux positifs sur les descriptions produit (sons génériques partagés). contrastive
restaurants collapse (ep 2, prec 0.421) — réparé au tuning (§5).

---

## §2 — RÉSULTATS RÉELS SUR TEST (4 losses × normal/tuned)

### Restaurants — NORMAL (test : 38 paires · 16 pos / 22 neg · seuil 0.70)

| Loss | composite | AUC | F1 | prec | recall | acc | score_gap | statut |
|------|-----------|-----|----|----|--------|-----|-----------|--------|
| **focal ★** | **0.9204** | 0.960 | 0.903 | 0.933 | 0.875 | 0.921 | 0.293 | GOOD |
| triplet | 0.9156 | 0.963 | 0.857 | 0.789 | 0.938 | 0.868 | 0.271 | GOOD |
| bce | 0.9107 | 0.936 | 0.903 | 0.933 | 0.875 | 0.921 | 0.319 | GOOD |
| contrastive | 0.8359 | 0.997 | 0.593 | 0.421 | 1.000 | 0.421 | 0.154 | ⚠ collapse (22 FP) |

### Restaurants — TUNED — 4 losses (test 38 paires)

| Loss | composite | AUC | F1 | prec | recall | acc | ep★ | Δ vs normal | statut |
|------|-----------|-----|----|----|--------|-----|-----|-------------|--------|
| **focal ★** | **0.9856** | 0.994 | 0.970 | 0.941 | 1.000 | 0.974 | 11 | +0.065 | GOOD |
| contrastive | 0.9580 | 0.989 | 0.938 | 0.938 | 0.938 | 0.947 | 30 | +0.122 (collapse réparé) | GOOD |
| triplet | 0.9386 | 0.969 | 0.909 | 0.882 | 0.938 | 0.921 | 13 | +0.023 | GOOD |
| bce | 0.9200 | 0.997 | 0.897 | 1.000 | 0.812 | 0.921 | 14 | −0.001 | GOOD |

→ **Tuning AIDE fort restaurants** : focal 0.9204 → **0.9856** (prec 0.941, rec 1.0 — meilleur resto tuné du projet),
contrastive sort du collapse (+0.122). 4/4 losses ≥ 0.92.

### Amazon-Google — NORMAL (test : 588 paires · 196 pos / 392 neg · seuil 0.75)

| Loss | composite | AUC | F1 | prec | recall | acc | score_gap | statut |
|------|-----------|-----|----|----|--------|-----|-----------|--------|
| **triplet ★** | **0.8487** | 0.918 | 0.787 | 0.748 | 0.832 | 0.850 | 0.146 | GOOD (prec < 0.80) |
| bce | 0.8122 | 0.892 | 0.695 | 0.570 | 0.888 | 0.740 | 0.127 | GOOD (prec 0.57) |
| contrastive | 0.8065 | 0.884 | 0.681 | 0.546 | 0.903 | 0.718 | 0.122 | GOOD (prec 0.55) |
| focal | 0.7852 | 0.886 | 0.722 | 0.735 | 0.709 | 0.818 | 0.141 | GOOD (prec 0.735) |

> **Aucune loss ne tient l'objectif precision** (0.55-0.75) : le canal phonétique génère des faux positifs sur les
> descriptions produit → REVIEW.

### Amazon-Google — TUNED — 4 losses (test 588 paires)

| Loss | composite | AUC | F1 | prec | recall | acc | ep★ | Δ vs normal | statut |
|------|-----------|-----|----|----|--------|-----|-----|-------------|--------|
| **triplet ★** | **0.8503** | 0.918 | 0.777 | 0.707 | 0.862 | 0.835 | 8  | +0.002 | GOOD |
| focal | 0.8493 | 0.913 | 0.792 | 0.752 | 0.837 | 0.854 | 6  | +0.064 | GOOD |
| contrastive | 0.8138 | 0.892 | 0.678 | 0.534 | 0.929 | 0.706 | 11 | +0.007 | GOOD |
| bce | 0.7951 | 0.886 | 0.722 | 0.687 | 0.760 | 0.804 | 4  | −0.017 | GOOD |

→ Le tuning **améliore focal** (+0.064) et maintient triplet, **mais la precision reste < 0.80** (triplet 0.707, focal
0.752) → **amazon reste REVIEW** : le tuning ne corrige pas le bruit *structurel* de la feature phonétique sur ce domaine.

### DBLP-ACM — HOLDOUT (source = amazon_google · 4448 paires · aucun entraînement)

| Loss | composite | prec | recall | score_gap | lecture |
|------|-----------|------|--------|-----------|---------|
| **triplet ★** | **0.9276** | 0.707 | 1.000 | 0.216 | composite haut mais **sur-prédit** (prec 0.707) |
| focal | 0.9205 | 0.697 | 0.996 | 0.213 | idem sur-prédiction |
| bce | 0.8952 | 0.606 | 0.999 | 0.179 | sur-prédit fortement (prec 0.61) |
| contrastive | 0.8919 | 0.595 | 1.000 | 0.174 | sur-prédit (prec 0.60) |

### Erreurs réelles — paires concrètes (extraites de `predictions_{loss}.csv`)

- **amazon / triplet (55 FP, 33 FN)** : FP s=0.758 `apple mac os x tiger 10.4.6 (mac dvd)…` vs `architecture-centric
  software project mana…` — produits sans rapport, mais sons partagés (« software », « centric ») → **faux positif
  phonétique**. C'est la signature du bruit phonétique sur amazon. FN s=0.695 `imsi turbocad designer v.11…` vs
  `imsi turbocad designer 11…` (« v.11 » vs « 11 »).
- **resto / focal (1 FP, 2 FN)** : FN s=0.663 `les celebrites 160 central park s…` vs `les celebrites 155 w. 58th st…`
  (même restaurant, adresse différente). FP unique → le phonétique est **précis sur les noms** de restaurants.

---

## §3 — RÉSULTATS ROBUSTES (Bootstrap CI + K-fold 6 folds)

### Bootstrap CI (n=1000, IC 95 %, stratifié — ROBUST-A)

| Cellule | composite | IC 95 % | largeur | solidité |
|---------|-----------|---------|---------|----------|
| resto / focal ★ | 0.9204 | [0.812 – 1.000] | 0.188 | SUSPECT (test 38) — K-fold confirme |
| resto / focal tuné | 0.9856 | [0.956 – 1.000] | 0.044 | bon (proche plafond) |
| amazon / triplet ★ | 0.8487 | [0.815 – 0.882] | 0.067 | **SOLIDE** (test 588) mais prec < 0.80 |
| dblp / triplet ★ | 0.9276 | — | étroit | TRÈS SOLIDE (composite) mais prec 0.707 |

### K-fold 6 folds (restaurants — ROBUST-B) — les 4 losses

| Loss | composite mean ± std | min – max | stabilité |
|------|----------------------|-----------|-----------|
| bce | 0.9318 ± 0.026 | 0.898 – 0.977 | **TRÈS STABLE ✓** |
| triplet | 0.9309 ± 0.048 | 0.860 – 0.978 | stable |
| focal | 0.9265 ± 0.035 | 0.866 – 0.967 | **STABLE ✓** |
| contrastive | 0.8366 ± 0.007 | 0.822 – 0.841 | ⚠ très stable **au niveau du collapse** (~0.84, prec 0.42) |

→ Le K-fold **confirme bce/focal/triplet comme solides sur restaurants** (mean ≈ 0.93, std 0.03-0.05) → le phonétique
est un atout robuste sur les noms. contrastive est « stable » à 0.837 mais c'est la **stabilité d'un collapse**
(std 0.007, prec 0.42) — à ne lire qu'avec le score_gap.

---

## §4 — SWEEP SEUIL OBJECTIF (acc&prec>0.80, recall max · sur predictions réelles)

| Dataset | Loss | seuil YAML | best_threshold_info | drift C8 | action |
|---------|------|-----------|---------------------|----------|--------|
| resto | focal ★ | 0.70 | 0.70 | 0.00 | **aligné** (prec 0.933) |
| resto | contrastive | 0.70 | 0.90 | **0.20** | collapse — aucun seuil ne sauve |
| amazon | triplet ★ | 0.75 | 0.75 | 0.00 | aligné mais **prec 0.748 < objectif** (limite structurelle) |
| amazon | bce | 0.75 | 0.80 | 0.05 | relever n'amène pas prec ≥ 0.80 (bruit phonétique) |

→ Sur amazon, **le problème n'est pas le seuil** (drift 0.00 pour triplet) : la precision plafonne sous 0.80 à cause de
la feature phonétique elle-même. Aucun re-seuil ne corrige un bruit *structurel* — il faudrait baisser encore
`phonetic_ratio` ou désactiver le canal sur amazon (action §7).

---

## §5 — LE TUNING AIDE-T-IL ? (Optuna · fANOVA · logs console)

### Bilan : tuning **PROPRE** (TPE actif, 42-80 trials) — AIDE FORT resto, NEUTRE amazon

| Étude | Trials | Δ best | Verdict | Pourquoi (fANOVA) |
|-------|--------|--------|---------|-------------------|
| resto bce_focal | 42 | focal +0.065 | **AIDE FORT** | **hidden_dim (0.60)** domine — capacité + focal_γ |
| resto contrastive | 80 | +0.122 (collapse réparé) | **AIDE** | **threshold (0.25)**, lr (0.19) — recalibrage sort du collapse |
| resto triplet | 76 | +0.023 | confirme | **batch_size (0.22)**, margin (0.21), threshold (0.20) |
| amazon bce_focal | 60 | focal +0.064 / bce −0.017 | AMBIVALENT | **focal_α (0.38)**, lr (0.23) — focal monte, bce casse (étude partagée) |
| amazon contrastive | 80 | +0.007 | neutre | **margin (0.24)**, lr (0.19) — prec reste 0.53 (bruit phonétique) |
| amazon triplet | 80 | +0.002 | neutre | **threshold (0.30)**, margin (0.22) — prec reste 0.71 |

### 📜 Best params Optuna (extraits de `optuna_{strategy}.json`)

- **resto focal** (→ 0.9856) : `hidden_dim=64 · focal_γ=1.46 · lr=2.2e-3 · threshold=0.830`. capacité (fANOVA 0.60) =
  levier #1 ; le phonétique sur noms courts n'a pas besoin de plus.
- **amazon triplet** (best, +0.002) : `margin=0.199 · HNM=true · mining_start=7 · threshold=0.802`. Tuning bien réglé,
  mais **prec 0.707 plafonne** — la limite n'est pas l'optimisation, c'est la **feature phonétique** sur descriptions.
- **amazon bce** (−0.017) : étude `bce_focal` partagée — focal monte (+0.064), bce descend (−0.017). Récurrence projet.

> **Constat clé :** sur amazon, le tuning est **propre et bien réglé** (80 trials, TPE actif) mais **ne lève pas le
> REVIEW** — preuve que la limite est **structurelle (la feature)**, pas une question d'hyperparamètres. Contraste avec
> ngram_rnn (#8) où le tuning réparait un collapse de *dynamique*. Ici, aucun réglage ne corrige un *mauvais biais de
> feature* sur le domaine produit.

---

## §6 — GÉNÉRALISATION CROSS-DOMAIN (holdout DBLP — **2 SOURCES**)

> **DBLP-ACM est un holdout évalué depuis 2 sources distinctes** (cf. §5 — protocole datasets). Chaque source
> **ré-encode DBLP avec SON vocabulaire et SES poids** → **2 deltas indépendants** par loss. `delta = composite(dblp via
> vocab source) − composite(source sur son test)`. `run_report.json` : `delta_generalization` = source amazon ;
> `delta_restaurants` + `composite_restaurants_ref` = source restaurants. DBLP évalué en **2 modes** : HOLDOUT-NORMAL
> **et** HOLDOUT-TUNED (poids tunés) — comparés via G22.

### Les 2 sources côte à côte (vocab amazon text · vocab restaurants text)

> *robuste 2 sources* = Δ positif depuis amazon **ET** restaurants.

| Loss | DBLP·amz | src amz | **Δ_amz** | DBLP·rest | src rest | **Δ_rest** | robuste 2 sources ? |
|------|----------|---------|-----------|-----------|----------|------------|---------------------|
| **triplet ★** | **0.9276** | 0.8487 | **+0.079** | 0.8581 | 0.9156 | −0.058 | non (headroom resto + prec 0.707) |
| focal | 0.9205 | 0.7852 | **+0.135** | 0.8699 | 0.9204 | −0.051 | non (prec 0.697) |
| bce | 0.8952 | 0.8122 | +0.083 | 0.8755 | 0.9107 | −0.035 | non (prec 0.606) |
| contrastive | 0.8919 | 0.8065 | +0.085 | 0.8618 | 0.8359 | +0.026 | ✓ (mais prec 0.595 — sur-prédit) |

**Interprétation 2-sources :**
- **Δ_amz tous positifs, Δ_rest tous négatifs/nuls** : depuis amazon (source faible 0.78-0.85) DBLP monte ; depuis
  restaurants (source forte 0.91-0.92) c'est du **headroom** (impossible de progresser au-dessus). Pattern « source
  forte = peu de marge » déjà vu (char_bilstm, rnn_attention).
- **MAIS la sur-prédiction phonétique pollue le holdout** : toutes les losses ont une **precision 0.59-0.71** sur DBLP
  (recall ≈ 1.0). Le composite (0.89-0.93) est porté par le recall et l'AUC, pas par une décision fiable. **À lire avec
  la precision, pas le composite seul.** Le phonétique sur des titres académiques (DBLP) génère encore des faux positifs.
- **triplet/focal = meilleur composite** mais prec 0.70 → utilisable seulement si le recall prime sur la precision.

### HOLDOUT-TUNED — le tuning aide-t-il à généraliser ? (poids des sources TUNÉS · G22 complet)

| Loss | DBLP·amz tuned | src amz tuned | **Δ_amz** | DBLP·rest tuned | src rest tuned | **Δ_rest** | Δ vs normal (amz) |
|------|----------------|---------------|-----------|-----------------|----------------|------------|-------------------|
| **focal ★** | 0.9517 | 0.8493 | **+0.102** | 0.8471 | 0.9856 | −0.139 | **+0.031** |
| bce | 0.9236 | 0.7951 | +0.129 | 0.8429 | 0.9200 | −0.077 | **+0.028** |
| contrastive | 0.8748 | 0.8138 | +0.061 | 0.8531 | 0.9580 | −0.105 | −0.017 |
| triplet | 0.8899 | 0.8503 | +0.040 | 0.8629 | 0.9386 | −0.076 | −0.038 |

**Verdict HOLDOUT-TUNED : AIDE PARTIEL (bce/focal montent, metric losses régressent).**
- **focal devient le meilleur holdout tuné** (DBLP 0.9517, prec 0.789 — la **meilleure precision holdout** du modèle) et
  **progresse vs normal** (G22 +0.031). Le tuning qui a calibré focal intra-domaine améliore aussi son transfert.
- **bce gagne aussi** (G22 +0.028) mais reste sur-prédicteur (prec 0.684).
- **contrastive/triplet régressent** en tuné (G22 −0.017/−0.038) — leur sur-prédiction s'aggrave.
- **Δ_rest tous fortement négatifs** : les sources restaurants tunées sont quasi parfaites (focal 0.9856) → headroom
  maximal, deltas négatifs **trompeurs** (lire le composite DBLP absolu, ~0.85).
- **Bilan** : holdout char_phonetic = **focal TUNÉ** (0.9517, prec 0.789) — meilleur compromis composite/precision.
  C'est le seul cas du modèle où la precision holdout approche un seuil utilisable.

### Graphiques holdout DBLP (G18-G22 — générés sur disque)

| | |
|---|---|
| ![G18 dégradation par métrique](../results/cpu/dblp_acm/char_phonetic/normal/plots/G18_metric_degradation.png) | ![G19 décalage des scores source→DBLP](../results/cpu/dblp_acm/char_phonetic/normal/plots/G19_score_shift.png) |
| **G18** — dégradation par métrique | **G19** — décalage de distribution : recall élevé mais precision basse (sur-prédiction phonétique) |
| ![G20 transfert de seuil](../results/cpu/dblp_acm/char_phonetic/normal/plots/G20_threshold_transfer.png) | ![G21 delta par source/loss](../results/cpu/dblp_acm/char_phonetic/normal/plots/G21_delta_by_source_loss.png) |
| **G20** — drift du seuil cross-domain | **G21** — delta par source × loss : Δ+ depuis amazon, headroom depuis restaurants |
| ![G22 delta normal vs tuned](../results/cpu/dblp_acm/char_phonetic/tuned/plots/G22_delta_normal_vs_tuned.png) | |
| **G22** — généralisation normal vs tuned (COMPLET) : bce/focal montent (+0.03), contrastive/triplet baissent → AIDE partiel | |

---

## §7 — TABLE D'ACTIONS YAML (réinjectable)

| Cible | Action | Preuve | Source | Gain attendu | Statut | MIT |
|-------|--------|--------|--------|--------------|--------|-----|
| amazon `phonetic_ratio` | **0.25 → 0.10 ou 0** (tester) | prec < 0.80 sur les 4 losses (bruit phonétique) | §2/§5 | prec ↑ vers 0.80 | 🟠 à tester | L1 |
| `losses.bce_focal` (étude) | **scinder en 2** | bce amazon −0.017 au tuning | §5 | bce tuné ≥ normal | 🟡 à faire | L1 |
| resto `contrastive.threshold` | recalibrer (collapse normal) | drift C8 = 0.20, sgap 0.154 | §4 | tuning le répare déjà (+0.122) | 🟢 prouvé | L2 |
| production resto : **focal** | déployer (0.986 tuné, prec 0.941) | meilleur resto tuné | §2 | objectif tenu | 🟢 prouvé | L1 |
| amazon : **ne pas déployer en l'état** | REVIEW (prec < 0.80) | §2/§5 | — | 🔴 attention | L1 |
| dblp holdout : **focal tuné** (prec 0.789) | si recall prioritaire | §6 | — | 🟡 attention | L2 |

---

## §8 — DÉCISION FINALE + MÉTHODOLOGIE

### Décision par dataset
| Dataset | Décision | Loss de production | Condition |
|---------|----------|--------------------|-----------|
| restaurants | **DEPLOY** | **focal** (normal 0.9204 prec 0.933 · tuné 0.9856 prec 0.941) | le phonétique excelle sur les noms ; K-fold stable (≈0.93) |
| amazon_google | **REVIEW** | triplet/focal (~0.85, prec < 0.80) | **feature phonétique structurellement bruitée** → baisser `phonetic_ratio` ou désactiver le canal avant déploiement |
| dblp (holdout) | **ROBUSTE (composite) / FRAGILE (precision)** | **focal tuné** (0.9517, prec 0.789) | sur-prédiction phonétique ; utilisable si recall prioritaire |

### Verdict de recherche (la question posée en intro)
**Le feature engineering phonétique est domaine-dépendant (MIT L1) — c'est la leçon de clôture des 11 modèles.**
char_phonetic injecte une connaissance phonétique explicite (Soundex/Metaphone), unique dans le projet. Sur
**restaurants** (noms propres, variations orthographiques), c'est un atout décisif : focal 0.9856 tuné, le meilleur
restaurants du projet, prec 0.941. Sur **amazon** (descriptions produit), la même feature **nuit** : elle apparie des
produits différents aux sons génériques communs → precision < 0.80 partout → REVIEW, et **le tuning (pourtant propre,
80 trials) ne lève pas la limite** car elle est *structurelle*, pas hyperparamétrique. En cross-domain, le composite est
haut mais la sur-prédiction phonétique persiste (prec 0.71). **Conclusion** : une feature ne vaut que pour le domaine
qui la justifie — le phonétique est fait pour les entités nommées (restaurants, auteurs), pas pour les références
produit. C'est le complément MIT L1 des arcs « vocab » (char→ngram) et « architecture » (récurrence→attention) :
**les trois leviers — feature, vocabulaire, architecture — doivent matcher le domaine.**

### Limites / à compléter
- **amazon REVIEW structurel** : tester `phonetic_ratio` 0.25 → 0.10/0 avant tout déploiement amazon ; le tuning seul
  ne suffit pas (limite de feature, pas d'hyperparamètre).
- **contrastive restaurants collapse normal** (prec 0.421) réparé au tuning (+0.122) — déployer le tuné.
- **sur-prédiction holdout** : toutes les losses prec 0.59-0.71 sur DBLP (composite porté par recall) → lire la precision.
- **holdout-tuned : FAIT** → §6 Δ_tuned rempli (focal 0.9517 prec 0.789, AIDE partiel), G22 complet ; production
  cross-domain = focal tuné. Δ_rest négatifs gonflés par sources restaurants tunées quasi parfaites (lire l'absolu).