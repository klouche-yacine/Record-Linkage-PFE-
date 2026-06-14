---
model: char_lstm
complexite: ★★★
mit: L2
vocab: char
score_formula: (cosine(A,B) + 1) / 2
champion_loss_objectif: focal
objectif: "accuracy>0.80 ET precision>0.80, recall max"
datasets:
  restaurants:
    decision: DEPLOY
    best_loss: focal
    composite: 1.0000
    auc: 1.0000
    f1: 1.0000
    recall: 1.0000
    prec: 1.0000
    acc: 1.0000
    objectif_atteint: true       # focal parfait ; bce/contrastive/triplet passent aussi acc&prec
    ci_status: TRÈS SOLIDE        # focal w=0 (parfait) MAIS bce/contrastive/triplet SUSPECT (w 0.18-0.28) · K-fold contrastive le plus stable
    tuned: true
    tuned_best_loss: triplet
    tuned_composite: 1.0000
    tuning_verdict: AMBIVALENT    # triplet +0.090 (→1.0) · bce +0.068 · contrastive +0.062 · MAIS focal −0.108 (étude bce_focal casse le focal parfait)
    tuned_metrics:               # 4 losses complètes (test 38) — pour dashboard
      bce:         {comp: 0.9753, auc: 0.9972, f1: 0.9412, prec: 0.889, recall: 1.000, acc: 0.947, sgap: 0.310, ep: 12, thr: 0.770, statut: GOOD,        delta: +0.068}
      focal:       {comp: 0.8921, auc: 0.9574, f1: 0.8667, prec: 0.929, recall: 0.813, acc: 0.895, sgap: 0.305, ep: 37, thr: 0.770, statut: RÉGRESSION, delta: -0.108}
      contrastive: {comp: 0.8848, auc: 0.9091, f1: 0.8966, prec: 1.000, recall: 0.813, acc: 0.921, sgap: 0.286, ep: 50, thr: 0.790, statut: GOOD,        delta: +0.062}
      triplet:     {comp: 1.0000, auc: 1.0000, f1: 1.0000, prec: 1.000, recall: 1.000, acc: 1.000, sgap: 0.250, ep: 13, thr: 0.840, statut: GOOD,        delta: +0.090}
  amazon_google:
    decision: REVIEW
    best_loss: focal
    composite: 0.8471
    auc: 0.9269
    f1: 0.7979
    recall: 0.7857
    prec: 0.8105
    acc: 0.8673
    objectif_atteint: partiel    # SEUL focal tient acc&prec>0.80 (prec 0.811 de justesse) ; bce/triplet prec<0.80 ; contrastive COLLAPSE
    ci_status: SOLIDE
    tuned: true
    tuned_best_loss: triplet
    tuned_composite: 0.8336       # < focal normal 0.8471 → le tuning N'améliore PAS le meilleur résultat amazon
    tuning_verdict: NUIT_NEUTRE   # triplet +0.022 · contrastive +0.095 (répare partiel) · bce −0.008 · focal −0.024 ; best tuned 0.8336 < best normal 0.8471
    tuned_metrics:              # 4 losses complètes (test 588) — pour dashboard
      bce:         {comp: 0.8163, auc: 0.9046, f1: 0.7738, recall: 0.7245, prec: 0.8304, acc: 0.8588, sgap: 0.270, ep: 47, statut: GOOD,        delta: -0.008}
      focal:       {comp: 0.8227, auc: 0.9127, f1: 0.7562, recall: 0.7755, prec: 0.7379, acc: 0.8333, sgap: 0.259, ep: 32, statut: OVERFIT,     delta: -0.024}
      contrastive: {comp: 0.8092, auc: 0.8918, f1: 0.6619, recall: 0.9388, prec: 0.5111, acc: 0.6803, sgap: 0.129, ep: 38, statut: COLLAPSE*,   delta: +0.095}
      triplet:     {comp: 0.8336, auc: 0.9158, f1: 0.7704, recall: 0.7959, prec: 0.7464, acc: 0.8418, sgap: 0.147, ep: 11, statut: GOOD,        delta: +0.022}
  dblp_holdout:
    decision: ROBUSTE_PARTIEL    # bce/focal ROBUSTES (~0.95) · contrastive/triplet COLLAPSE cross-domain
    best_loss: focal
    composite: 0.9543
    acc: 0.8885
    prec: 0.8229
    recall: 0.9901
    n_sources: 2
    delta_normal: 0.107188        # composite(dblp focal 0.9543) − composite(source amazon focal 0.8471)
    delta_tuned: 0.140867         # composite(dblp tuned bce 0.9572) − composite(source amazon bce tuned 0.8163)
    tuning_holdout_verdict: NEUTRE   # best tuné bce DBLP 0.9572 ≈ 0.9543 normal focal (+0.003) ; G22 quasi nul (±0.01)
    source_dataset: amazon_google
    verdict: ROBUSTE_PARTIEL
    sources:                      # 2-source holdout — delta par source × loss
      amazon_google:
        bce:         {dblp: 0.9534, src: 0.8241, delta: +0.129}
        focal:       {dblp: 0.9543, src: 0.8471, delta: +0.107}
        contrastive: {dblp: 0.8636, src: 0.7145, delta: +0.149}   # part d'un collapse, reste à prec 0.50
        triplet:     {dblp: 0.9027, src: 0.8118, delta: +0.091}   # prec 0.614 — sur-prédit
      restaurants:
        bce:         {dblp: 0.9311, src: 0.9075, delta: +0.024}
        focal:       {dblp: 0.9203, src: 1.0000, delta: -0.080}   # focal resto parfait → ne peut que descendre
        contrastive: {dblp: 0.9355, src: 0.8225, delta: +0.113}
        triplet:     {dblp: 0.9213, src: 0.9102, delta: +0.011}
    sources_tuned:                # 2-source holdout TUNED (poids + vocab source TUNÉS)
      amazon_google:
        bce:         {dblp: 0.9572, src: 0.8163, delta: +0.141}
        focal:       {dblp: 0.9456, src: 0.8227, delta: +0.123}
        contrastive: {dblp: 0.8666, src: 0.8092, delta: +0.057}   # reste collapse prec 0.50
        triplet:     {dblp: 0.8927, src: 0.8336, delta: +0.059}   # prec 0.58 — sur-prédit
      restaurants:
        bce:         {dblp: 0.9136, src: 0.9753, delta: -0.062}
        focal:       {dblp: 0.9321, src: 0.8921, delta: +0.040}
        contrastive: {dblp: 0.9552, src: 0.8848, delta: +0.070}
        triplet:     {dblp: 0.9029, src: 1.0000, delta: -0.097}
    delta_tuned_vs_normal:        # G22 — composite(dblp tuned) − composite(dblp normal), source amazon
      bce: +0.0038
      focal: -0.0087
      contrastive: +0.0029
      triplet: -0.0101
    champion_cross_source: bce   # normal : bce seul Δ+ propre 2 sources ; tuned : bce devient best (DBLP 0.9572) mais Δ− depuis resto
champion_par_dataset:
  restaurants: focal
  amazon_google: focal
  dblp_holdout: focal
tuning:
  disponible: [amazon_google, restaurants]
  manquant: []
  optuna_trials:
    amazon_google: {bce_focal: 11, contrastive: 18, triplet: 10}
    restaurants:   {bce_focal: 35, contrastive: 47, triplet: 40}
  tpe_actif: true              # tous ≥ 8 trials
runs_disponibles:
  restaurants: {normal: true, tuned: true, cv: true}
  amazon_google: {normal: true, tuned: true, cv: false}
  dblp_acm: {holdout_normal: true, holdout_tuned: true}
date_audit: 2026-06-13
---

# char_lstm — LSTM unidirectionnel Siamese (★★★ · MIT L2)

> **Encodeur** : `nn.Embedding(vocab_char, 64, padding_idx=0)` → **LSTM unidirectionnel** (hidden_dim=128) →
> `_mean_pool()` (masqué, guard div0) → `F.normalize` L2 → **score = `(cosine(A,B)+1)/2`**. Premier modèle
> **purement récurrent** : il traite la chaîne de caractères token par token (BPTT — backpropagation through time).
> Pas de temperature.
>
> **Comment lire cette fiche** : §1 = ce que le modèle *apprend* · §2 = résultats *réels* sur test · §3 = *robustesse*
> (CI + K-fold) · §4 = seuil objectif · §5 = le *tuning* · §6 = *généralisation* (holdout) · §7 = actions · §8 = décision.

---

## §1.0 — ARCHITECTURE PAS-À-PAS (comment une paire traverse le modèle)

> Trace du forward réel (`models/char_lstm.py` `encode()`). LSTM **unidirectionnel** (lit gauche→droite seulement),
> `emb_dim=64`, `hidden_dim=128`, 2 couches. La colonne **pourquoi** est ancrée sur l'échec central de CE modèle.

| # | Étape (code) | Transformation des dimensions | Pourquoi (preuve audit) |
|---|--------------|-------------------------------|--------------------------|
| 1 | **clean + tokenize char** | `"katsu"` → `[k,a,t,s,u]` | vocab **caractère** — c'est le maillon faible sur texte long |
| 2 | **Embedding** `nn.Embedding(V,64,pad=0)` | `[batch, seq]` → `[batch, seq, 64]` | vecteur 64-d par caractère, from scratch |
| 3 | **LSTM unidir** `nn.LSTM(64,128,2 couches)` | `[batch, seq, 64]` → `[batch, seq, 128]` | lit **gauche→droite seulement** : la fin du texte influence peu le début (MIT L2 BPTT, gates) |
| 4 | **mean_pool masqué** `_mean_pool` | `[batch, seq, 128]` → `[batch, 128]` | moyenne sur les non-PAD (guard div0 [R06]) — pas de max ici (vs char_bilstm) |
| 5 | **Linear(128→128) + ReLU + dropout** | `[batch, 128]` | projection |
| 6 | **F.normalize** `p=2, dim=1` [R01] | `[batch, 128]` hypersphère | metric learning angulaire |
| 7 | **forward Siamese** [R02] | `(cosine + 1)/2` | score linéaire (pas de temperature) |

**Pourquoi cette architecture s'effondre sur amazon (preuve §2 — le cœur de la fiche).** Le LSTM unidirectionnel sur
**caractères** doit encoder une description de 96 caractères en lisant un symbole à la fois, sans sens lexical par
token. Sur amazon, contrastive **collapse irrécupérablement** (prec 0.333, sgap 0.022, 392 FP, sweep §4 = aucun seuil
ne sépare). Deux causes cumulées : (1) le **grain char** dilue le signal sur texte long ; (2) l'**unidirectionnalité**
empêche le token de fin de remonter l'information. char_lstm est #1 resto (texte court, 1.0000) mais #8 amazon — c'est
ce contraste qui **motive char_bilstm** (#6, ajoute la bidirectionnalité) et **ngram_lstm** (#5, change le vocab).

---

## §0 — SYNTHÈSE & DÉCISION

| Dataset | Décision | best_loss (composite) | champion objectif (acc&prec>0.80) | En une phrase |
|---------|----------|-----------------------|-----------------------------------|---------------|
| **restaurants** | **DEPLOY** | focal **1.0000** (parfait) | **les 4 losses** ✓ (focal parfait) | **#1 du projet** — le LSTM excelle sur texte court |
| **amazon_google** | **REVIEW** ⚠ | focal 0.8471 (acc 0.867 / prec 0.811 / rec 0.786) | **focal seule** (de justesse) — contrastive **COLLAPSE** | Le LSTM unidir. **peine sur les descriptions longues** |
| **dblp (holdout)** | **ROBUSTE (partiel)** | focal 0.9543 · Δ=**+0.107** | bce / focal ✓ — contrastive/triplet **collapse** | bce/focal transfèrent ; les losses metric **s'effondrent** ; **tuning NEUTRE** (bce tuné 0.9572) |

**Verdict modèle.** **char_lstm est le modèle le plus "à deux visages" du projet.** Sur **restaurants** (noms/adresses
courts), le LSTM unidirectionnel + mean_pool capture parfaitement la séquence de caractères → **focal atteint 1.0000,
#1 du projet**. Sur **amazon** (descriptions produits longues), la **même architecture s'effondre** : la propagation
BPTT sur de longues séquences sature, et la **contrastive COLLAPSE totalement** (prédit *tout* positif : prec 0.333,
392 FP, sgap 0.022) — un collapse **structurel, irrécupérable par re-seuillage** (sweep §4 = aucune solution). Le
meilleur résultat amazon n'est que **focal 0.8471 (prec 0.811, à 1 point de l'objectif)** → décision **REVIEW**. Le
tuning **n'aide pas amazon** (best tuné 0.8336 < best normal 0.8471) et **casse focal sur les 2 datasets** (−0.108 resto,
−0.024 amazon) via l'étude `bce_focal` partagée (même piège que tfidf). **Loss de production unique : `focal`** — la
seule fiable sur les 3 datasets ; les losses metric (contrastive/triplet) sont **fragiles sur cette architecture**
(collapse amazon + DBLP, CI SUSPECT restaurants).

### Rang de char_lstm parmi les 11 modèles (source `comparison_master.md` §1)

| Dataset | Rang char_lstm | composite (best_loss) | position |
|---------|----------------|------------------------|----------|
| restaurants | **#1 / 11** 🏆 | **1.0000** focal | **champion du projet** |
| amazon_google | **#8 / 11** ⚠ | 0.8471 focal | bas de tableau (devant rnn_attention, ngram_rnn, char_bilstm) |

**Lecture du rang — l'écart le plus violent du projet.** char_lstm passe de **#1 sur restaurants** à **#8 sur amazon**.
Aucun autre modèle n'a un tel écart de rang entre les deux datasets. C'est la **signature d'une architecture sensible à
la longueur de séquence** : le LSTM unidirectionnel est idéal pour le texte court (restaurants, ~30 caractères) mais
perd l'information des premiers tokens sur le texte long (amazon, descriptions de 96 caractères).

### Pourquoi le LSTM unidirectionnel s'effondre sur amazon (MIT L2)

1. **BPTT sur longues séquences.** Le LSTM lit la chaîne caractère par caractère dans **un seul sens**. Sur une
   description amazon de 96 caractères, l'information des premiers tokens (souvent la marque) est diluée par le gradient
   qui se propage en arrière → mean_pool sur des états saturés.
2. **Collapse de la contrastive metric learning.** Sur amazon, la contrastive **converge en 1 epoch** (ep★=1) vers une
   solution dégénérée : tous les embeddings deviennent quasi-identiques (cosine ≈ 1 partout) → prédit tout positif
   (sgap=0.022, prec 0.333). C'est le **collapse classique du metric learning** quand la séparation échoue (MIT L2).
3. **Pourquoi restaurants marche.** Séquences courtes → BPTT stable, mean_pool informatif, la séparation s'établit
   (focal sgap 0.287, AUC 1.0). Le LSTM **mémorise** les 864 enregistrements courts sans peine.
4. **Conséquence pratique.** Sur amazon, **seule focal résiste** (la modulation focal force le modèle à se concentrer
   sur les exemples durs) — mais à un niveau modeste (0.8471). bce sous-précis (0.787), triplet sous-précis (0.759).

---

## §1 — CE QUE LE MODÈLE APPREND (dynamique train → val → test)

> Source : `run_{loss}.log` PARTIE 1/2/3. Le dashboard affiche ces logs complets, déroulables. Ici : la lecture experte.

### Exemple détaillé — amazon / contrastive (le COLLAPSE, `ep★=1/50`)

| Phase | Ce qu'on observe dans le log | Interprétation MIT |
|-------|------------------------------|--------------------|
| **ep 0** | warmup, F1.train ≈ 0 | normal en début de metric learning |
| **ep 1** | composite "pique" à 0.71, `Status=COLLAPSE` | **convergence dégénérée** : le modèle minimise la loss en rendant tous les embeddings identiques |
| **test** | prec **0.333**, recall **1.000**, 392 FP, sgap **0.022** | prédit **tout positif** — la frontière n'existe pas (MIT L2 collapse) |
| **scores** | matches ET non-matches scorent ~0.98 | l'espace s'est effondré en un point |

**Interprétation.** Le collapse contrastive amazon est l'**exemple-école** de l'échec du metric learning (MIT L2) :
faute de séparer, le modèle triche en rendant la distance nulle partout (cosine≈1) → recall parfait (tout est "match")
mais précision catastrophique. **Aucun seuil ne le répare** (§4 = None) car les scores n'ont aucun pouvoir
discriminant (AUC 0.786, le plus bas du projet).

### Synthèse de l'apprentissage — les 4 losses × 3 datasets

| Dataset | Loss | ep★/max | convergence | gap train/val | score_gap | ce qu'il apprend |
|---------|------|---------|-------------|---------------|-----------|------------------|
| resto | bce | 22/60 | normale | −0.332 | 0.317 | prec 1.0 mais 3 FN, CI SUSPECT (micro-test) |
| resto | **focal ★** | 16/60 | rapide | −0.417 | 0.287 | **parfait (1.0)** — sépare totalement |
| resto | contrastive | 50/50 (MAX) | lente | −0.429 | 0.287 | prec 1.0 mais recall 0.69 (sous-prédit), MAX_EPOCHS |
| resto | triplet | 17/40 | **no_conv** | −0.526 | 0.206 | équilibré 0.875 mais ne converge pas proprement |
| amazon | bce | 20/60 | normale | +0.048 | 0.248 | prec 0.787 (<0.80), 40 FP |
| amazon | **focal ★** | 42/60 | normale | +0.084 | 0.249 | **seul à tenir l'objectif** (prec 0.811) |
| amazon | contrastive | **1/50** | **COLLAPSE** | −0.309 | **0.022** | **prédit tout positif** (prec 0.333) |
| amazon | triplet | 7/60 | rapide | −0.430 | 0.174 | prec 0.759 (<0.80), sous-précis |
| dblp | (holdout) | — | pas d'entraînement | — | 0.04-0.35 | bce/focal transfèrent ; contrastive reste collapsé |

**Loi char_lstm :** la qualité dépend **entièrement de la longueur de séquence**. Texte court (resto) → focal parfait.
Texte long (amazon) → focal survit, bce/triplet sous-précis, **contrastive collapse**. Les gros gaps train/val négatifs
sur restaurants (−0.33 à −0.53) ne sont **pas** du sur-apprentissage classique mais l'effet du micro-test (val 6 paires)
combiné à un LSTM qui mémorise les séquences courtes — confirmé par le K-fold (§3).

---

## §2 — RÉSULTATS RÉELS SUR TEST (4 losses × normal/tuned, par dataset)

### Restaurants — NORMAL (test : 38 paires · 16 pos / 22 neg)

| Loss | comp | auc | f1 | recall | prec | acc | FP | FN | sgap | ep★/max | ci_width | statut |
|------|------|-----|----|--------|------|-----|----|----|------|---------|----------|--------|
| bce | 0.9075 | 0.9659 | 0.8966 | 0.8125 | **1.000** | 0.9211 | 0 | 3 | 0.317 | 22/60 | 0.202 SUSPECT | GOOD |
| **focal ★** | **1.0000** | 1.0000 | 1.0000 | 1.000 | **1.000** | 1.0000 | 0 | 0 | 0.287 | 16/60 | **0.000 TRÈS SOLIDE** | GOOD |
| contrastive | 0.8225 | 0.8977 | 0.8148 | 0.6875 ⚠ | 1.000 | 0.8684 | 0 | 5 | 0.287 | 50/50 | 0.278 SUSPECT | GOOD |
| triplet | 0.9102 | 0.9631 | 0.8750 | 0.8750 | 0.8750 | 0.8947 | 2 | 2 | 0.206 | 17/40 | 0.182 SUSPECT | GOOD |

**Lecture.** focal est **parfait (1.0000, CI width=0)** — #1 du projet. Mais **3 losses sur 4 sont en CI SUSPECT**
(w 0.18-0.28) : sur 38 paires, le LSTM est **volatil** (bce rate 3 matches, contrastive 5). Seule focal est nette. Le
K-fold (§3) révèle que cette volatilité est réelle, pas un artefact.

### Restaurants — TUNED — métriques complètes des 4 losses (test 38 paires)

| Loss | comp | recall | prec | acc | sgap | ep★ | thr | statut | Δ vs normal | interprétation |
|------|------|--------|------|-----|------|-----|-----|--------|-------------|----------------|
| bce | 0.9753 | 1.000 | 0.889 | 0.947 | 0.310 | 12 | 0.770 | GOOD | **+0.068** ✓ | réparé : recall 0.813→1.000 |
| **focal** | 0.8921 | 0.813 | 0.929 | 0.895 | 0.305 | 37 | 0.770 | **RÉGRESSION** 🔴 | **−0.108** | **cassé** : le focal parfait (1.0) tombe à 0.892 (rate 3 matches) — étude `bce_focal` |
| contrastive | 0.8848 | 0.813 | **1.000** | 0.921 | 0.286 | 50 | 0.790 | GOOD | +0.062 | prec 1.0 mais toujours sous-prédit (recall 0.813) |
| **triplet ★** | **1.0000** | 1.000 | 1.000 | 1.000 | 0.250 | 13 | 0.840 | GOOD | **+0.090** ✓ | **parfait** — meilleur tuné |

**Lecture tuned restaurants.** Le tuning **aide 3 losses** (triplet →1.0, bce +0.068, contrastive +0.062) **mais casse
focal** (1.0000 → 0.8921, **−0.108**). C'est le **même piège que tfidf** : focal était *déjà parfait* au normal, et
l'étude `bce_focal` partagée lui applique un best bce-orienté (seuil 0.770) → focal perd 3 matches. **Tuner une loss déjà
parfaite ne peut que la dégrader.**

### Amazon-Google — NORMAL (test : 588 paires · 196 pos / 392 neg) — ⚠ REVIEW

| Loss | comp | auc | f1 | recall | prec | acc | sgap | ep★/max | statut |
|------|------|-----|----|--------|------|-----|------|---------|--------|
| bce | 0.8241 | 0.9119 | 0.7708 | 0.7551 | 0.7872 ⚠ | 0.8503 | 0.248 | 20/60 | GOOD (prec<0.80) |
| **focal ★** | **0.8471** | 0.9269 | 0.7979 | 0.7857 | 0.8105 | 0.8673 | 0.249 | 42/60 | GOOD |
| contrastive | 0.7145 | 0.7864 | 0.5000 | 1.000 | **0.3333** 🔴 | 0.3333 | **0.022** | **1/50** | **COLLAPSE** |
| triplet | 0.8118 | 0.8948 | 0.7570 | 0.7551 | 0.7590 ⚠ | 0.8384 | 0.174 | 7/60 | GOOD (prec<0.80) |

**Lecture.** **focal est la SEULE loss à tenir l'objectif** (prec 0.811, de justesse). bce/triplet sous-précis (0.79/0.76).
**contrastive COLLAPSE total** (prec 0.333, prédit tout positif, AUC 0.786). → décision **REVIEW** : le meilleur résultat
(0.8471) est correct mais fragile, et 3 losses sur 4 sont sous l'objectif ou effondrées.

| | | |
|---|---|---|
| ![distribution des scores focal](../results/cpu/amazon_google/char_lstm/normal/focal/plots/focal/score_distribution.png) | ![courbe ROC focal](../results/cpu/amazon_google/char_lstm/normal/focal/plots/focal/roc_curve.png) | ![matrice de confusion focal](../results/cpu/amazon_google/char_lstm/normal/focal/plots/focal/confusion_matrix.png) |
| **Distribution** focal : sgap=0.249 (correcte) | **ROC** focal : AUC 0.927 | **Confusion** focal au seuil 0.70 (TP 154 / FP 36 / FN 42) |

### Amazon-Google — TUNED — métriques complètes des 4 losses (test 588 paires)

| Loss | comp | auc | f1 | recall | prec | acc | sgap | ep★ | statut | Δ vs normal | interprétation |
|------|------|-----|----|--------|------|-----|------|-----|--------|-------------|----------------|
| bce | 0.8163 | 0.9046 | 0.7738 | 0.7245 | 0.8304 | 0.8588 | 0.270 | 47 | GOOD | −0.008 | prec passe 0.80 mais composite baisse |
| focal | 0.8227 | 0.9127 | 0.7562 | 0.7755 | 0.7379 | 0.8333 | 0.259 | 32 | **OVERFIT** 🔴 | **−0.024** | cassé : prec 0.811→0.738 (étude `bce_focal`) |
| contrastive | 0.8092 | 0.8918 | 0.6619 | 0.9388 | 0.5111 🔴 | 0.6803 | 0.129 | 38 | COLLAPSE* | **+0.095** | **répare partiellement** le collapse (sgap 0.022→0.129) mais prec reste 0.511 |
| **triplet ★** | **0.8336** | 0.9158 | 0.7704 | 0.7959 | 0.7464 | 0.8418 | 0.147 | 11 | GOOD | +0.022 | meilleur tuné, mais prec 0.746 < 0.80 |

**Lecture détaillée tuned (objectif acc&prec>0.80) :**
- **Le meilleur résultat tuné (triplet 0.8336) est INFÉRIEUR au meilleur normal (focal 0.8471).** Le tuning **n'élève pas
  le plafond amazon** — c'est une **limite architecturale**, pas d'hyperparamètres.
- **Seul bce tuné tient l'objectif** (prec 0.830) mais en sacrifiant le recall (0.725) et le composite (−0.008).
- **contrastive : le tuning sort à demi du collapse** (sgap 0.022→0.129, composite +0.095) mais reste inutilisable
  (prec 0.511, 176 FP) — la séparation ne s'établit jamais vraiment sur cette architecture.
- **focal tuné OVERFIT** (gap 0.127, prec 0.738) → même régression `bce_focal` que sur restaurants.
- **Verdict tuned amazon : NEUTRE à NUISIBLE.** Aucun gain net ; le tuning déplace le compromis sans dépasser le normal.

### DBLP-ACM — HOLDOUT (source = amazon_google · 4448 paires · aucun entraînement)

| Loss | comp | auc | f1 | recall | prec | acc | sgap | Δ vs source amz | statut |
|------|------|-----|----|--------|------|-----|------|-----------------|--------|
| bce | 0.9534 | 0.9935 | 0.8928 | 0.9942 | 0.8102 | 0.8806 | 0.353 | +0.129 | GOOD |
| **focal ★** | **0.9543** | 0.9918 | 0.8988 | 0.9901 | 0.8229 | 0.8885 | 0.346 | +0.107 | GOOD |
| contrastive | 0.8636 | 0.9924 | 0.6667 | 1.000 | **0.5000** 🔴 | 0.5000 | 0.042 | +0.149 | **COLLAPSE persiste** |
| triplet | 0.9027 | 0.9960 | 0.7610 | 0.9996 | 0.6144 ⚠ | 0.6862 | 0.244 | +0.091 | GOOD (sur-prédit) |

**bce/focal transfèrent bien** (composite ~0.95, prec 0.81-0.82) — fait notable : ils généralisent **mieux** que leur
source amazon (Δ +0.11 à +0.13) car DBLP est plus propre. Mais **contrastive reste collapsé cross-domain** (prec 0.50,
AUC 0.99 pourtant — le ranking est sain mais le seuil n'existe pas) et **triplet sur-prédit** (prec 0.614). → ROBUSTE
**partiel** : déployable en holdout **uniquement avec bce ou focal**.

### Erreurs réelles — paires concrètes mal classées (extraites de `predictions_{loss}.csv`)

**Amazon — contrastive COLLAPSE (392 FP, seuil 0.70) — scores ~0.99 pour des paires totalement étrangères :**

| score | enregistrement A | enregistrement B | pourquoi |
|-------|------------------|------------------|----------|
| 0.988 | `american idol extreme music creator sony media…` | `yamaha vision of love - hits of mariah carey…` | **collapse** : tout score ~0.99, aucune discrimination |
| 0.988 | `kids power fun for little ones topics…` | `national geographic: forces of nature…` | idem — l'espace d'embedding s'est effondré |

**Amazon — focal (faux négatifs : vrais matches ratés, sous 0.70) — abréviations + LSTM perd les premiers tokens :**

| score | A | B | pourquoi raté |
|-------|---|---|---------------|
| 0.501 | `portfolio media kit be syst recovery 7.0 win…` | `symantec 11859201 be sys recovery 7.0 win sbs…` | « be syst » vs « be sys » + n° SKU → l'éditeur (symantec) en fin de chaîne A est noyé |
| 0.506 | `quickbooks premier manufacturer and wholesale…` | `intuit inc 299529 qb prem mfg & whlesle 07…` | **abréviations lourdes** (« qb prem mfg & whlesle ») cassent la séquence char |

→ **Signature d'erreur char_lstm** : (1) **collapse contrastive** (scores indifférenciés ~0.99) — défaut structurel
metric learning sur longues séquences ; (2) **faux négatifs** quand le signal discriminant (marque/éditeur) est **en fin
de chaîne** — le LSTM unidirectionnel l'a "oublié". Un **BiLSTM** (modèle #6) corrige précisément ce point en lisant
dans les deux sens.

---

## §3 — RÉSULTATS ROBUSTES & RÉELS (Bootstrap CI + K-fold)

> « Résultat fort » = pas un coup de chance. Deux preuves : CI bootstrap (incertitude sur CE test) + K-fold (variance).

### Bootstrap CI (n=1000, IC 95 %, stratifié — ROBUST-A)

| Cellule | composite [IC 95 %] | width | solidité |
|---------|---------------------|-------|----------|
| resto / focal ★ | 1.0000 [1.000–1.000] | 0.000 | **TRÈS SOLIDE** (parfait) |
| resto / bce | 0.9075 [≈0.71–0.91] | 0.202 | **SUSPECT** |
| resto / contrastive | 0.8225 [≈0.61–0.89] | 0.278 | **SUSPECT** |
| amazon / focal ★ | 0.8471 [0.811–0.880] | 0.069 | SOLIDE |
| amazon / contrastive | 0.7145 [collapse] | 0.034 | TRÈS SOLIDE* (mais collapse) |
| dblp / focal ★ | 0.9543 [≈0.945–0.964] | ≈0.010 | **TRÈS SOLIDE** (4448 paires) |

\* le CI étroit de la contrastive amazon est **trompeur** : il est étroit parce que le modèle prédit tout pareil (pas de
variance), pas parce qu'il est bon. **Le CI seul ne détecte pas le collapse** — c'est le score_gap (0.022) et la prec
(0.333) qui le révèlent. Leçon méthodo : croiser CI + score_gap + precision.

### K-fold 6 folds (restaurants — ROBUST-B) : la vraie épreuve — **les 4 losses**

| Loss | composite mean ± std | min / max | recall ±std | stabilité |
|------|----------------------|-----------|-------------|-----------|
| bce | 0.9031 ± **0.0610** | 0.799 / 0.989 | 0.881 ±0.089 | **INSTABLE** ⚠ |
| **focal** | 0.9079 ± **0.0682** | **0.810** / 0.979 | 0.916 ±0.088 | **INSTABLE (le pire)** ⚠ |
| **contrastive** | **0.9199 ± 0.0296** | 0.895 / 0.977 | 0.849 ±0.055 | **STABLE (le meilleur)** ✓ |
| triplet | 0.9233 ± **0.0599** | 0.831 / 0.988 | 0.891 ±0.092 | **INSTABLE** ⚠ |

**Per-fold composite (les 6 folds) :**

| Loss | f0 | f1 | f2 | f3 | f4 | f5 | amplitude |
|------|----|----|----|----|----|----|-----------|
| bce | 0.879 | **0.799** | 0.896 | 0.962 | 0.989 | 0.894 | 0.190 |
| focal | 0.904 | **0.810** | 0.959 | 0.970 | 0.979 | 0.825 | 0.169 |
| contrastive | 0.941 | 0.895 | 0.895 | 0.905 | 0.977 | 0.907 | **0.082** ✓ |
| triplet | 0.967 | 0.919 | 0.976 | 0.860 | 0.988 | **0.831** | 0.157 |

**Analyse K-fold — le paradoxe focal.** **focal est champion single-split (1.0000) mais le PIRE en K-fold** (std 0.068,
chute à 0.810 sur un fold). Le 1.0000 du §2 était donc **un coup de chance du découpage** — sur d'autres folds, focal
rate des matches. **contrastive est paradoxalement le plus stable** (std 0.0296) bien qu'il ait le composite ponctuel le
plus bas. **Pour char_lstm, aucune loss n'est à la fois championne ET robuste** sur restaurants — c'est cohérent avec la
volatilité observée en CI (§2). Le LSTM mémorise bien mais **généralise de façon instable** d'un découpage à l'autre.

---

## §4 — SWEEP SEUIL OBJECTIF (acc&prec>0.80, recall max · sur predictions_{loss}.csv réels)

| Dataset / mode | Loss | seuil opt | acc | prec | recall | FP | FN | effet |
|----------------|------|-----------|-----|------|--------|----|----|-------|
| resto normal | **focal** | 0.82 | 0.921 | 0.842 | **1.000** | 3 | 0 | objectif tenu (parfait à 0.85) |
| amaz normal | **focal** | 0.70 | 0.867 | 0.811 | 0.786 | 36 | 42 | **seul à tenir l'objectif** |
| amaz normal | bce | 0.76 | 0.854 | 0.812 | 0.730 | 33 | 53 | tient au prix du recall |
| amaz normal | **contrastive** | — | — | — | — | — | — | **AUCUN seuil ne marche** (collapse) 🔴 |
| amaz tuned | triplet | 0.83 | 0.862 | 0.825 | 0.745 | 31 | 50 | tient mais recall faible |
| amaz tuned | contrastive | 0.88 | 0.833 | 0.802 | 0.663 | 32 | 66 | récupérable au prix fort (seuil 0.88, recall 0.66) |
| dblp | focal | 0.70 | 0.888 | 0.823 | 0.990 | 474 | 22 | objectif tenu |
| dblp | **contrastive** | — | — | — | — | — | — | **AUCUN seuil** (collapse persiste) 🔴 |

**Conclusion §4 (preuve forte ET limite).** Sur les cellules saines, l'objectif est atteignable (focal partout). **Mais
la contrastive amazon ET dblp ne sont récupérables par AUCUN seuil** (sweep = None) : c'est un **collapse structurel**,
pas un mis-seuil — la **première vraie limite irréparable du projet** (à comparer aux "faux collapse" de tfidf, eux
récupérables). Confirme que **les losses metric learning sont à proscrire sur char_lstm/amazon**.

---

## §5 — LE TUNING AIDE-T-IL ? (Optuna TPE · fANOVA · logs console embarqués)

> Tuned disponible : **amazon_google ET restaurants**. 3 études Optuna par dataset. TPE actif partout (tous ≥ 8 trials).

### Bilan : tuning **AMBIVALENT** (resto) et **NEUTRE/NUISIBLE** (amazon — limite architecturale)

| Étude (amazon) | Trials | Best trial (val) | Test normal → tuned | Verdict | Pourquoi (fANOVA) |
|----------------|--------|------------------|---------------------|---------|-------------------|
| **bce_focal** | 11 | #6 = 0.8418 (gap −0.038) | bce −0.008 · focal **−0.024** 🔴 | **NUIT (focal)** | `weight_decay 24%` + focal_alpha 14% ; sur-régularise focal |
| **contrastive** | 18 | #15 = 0.8174 (gap −0.469 ⚠) | **+0.095** (répare partiel) | **AIDE PARTIEL** | `weight_decay 23%` + warmup 22% ; sort à demi du collapse |
| **triplet** | 10 | #6 = 0.8336 (gap −0.464 ⚠) | +0.022 | **NEUTRE** | `margin 18%` + scheduler 15% ; plafond architectural |

**Insight clé.** **Le tuning ne peut pas réparer une limite d'architecture.** Sur amazon, le meilleur trial de chaque
étude reste bloqué sous 0.85 (le LSTM unidir. n'a pas la capacité de séparer les longues séquences). Le best tuné global
(triplet 0.8336) est **sous** le best normal (focal 0.8471) → **le tuning amazon est une perte de temps pour ce modèle**.
À l'inverse, sur restaurants, le tuning **aide** mais **casse focal** (piège `bce_focal`).

**fANOVA amazon :** `weight_decay` domine (23-24 % bce/contrastive) → le tuning cherche surtout à **régulariser contre
l'overfit**, signe que le modèle peine à généraliser (cohérent avec K-fold INSTABLE §3).

### 📜 Logs Optuna console — amazon `bce_focal` (11 trials · 2 h 07)

```
🏆 BEST TRIAL — #6   composite=0.8418  gap=-0.0380 ✅
🔧 BEST : lr=3.10e-4  batch=64  wd=9.3e-4  warmup=7  scheduler=plateau  hidden_dim=128  dropout=0.247  threshold=0.751
         focal_alpha=0.851  focal_gamma=0.535  pos_weight=2.218  label_smoothing=0.0178
📊 TOP 5 : #6 0.8418(lr0.00031) · #7 0.8080(lr0.00013) · #1 0.7850(lr0.00112) · #8 0.7744(lr0.00035) · #5 0.7628(lr0.00098)
📉 PIRE : #3 = 0.7176
💡 fANOVA : weight_decay 24% │ focal_alpha 14% │ batch_size 12% │ dropout 12% │ focal_gamma 10% │ label_smoothing 8%
```

### 📜 Logs Optuna console — amazon `contrastive` (18 trials · 1 h 22)

```
🏆 BEST TRIAL — #15  composite=0.8174  gap=-0.4690 ⚠️ (collapse partiel)
🔧 BEST : lr=2.73e-3  batch=128  wd=2e-5  warmup=15  scheduler=cosine  hidden_dim=128  dropout=0.336  threshold=0.802  margin=1.061
📊 TOP 5 : #15 0.8174(lr0.00273) · #9 0.8132(lr0.00387) · #11 0.7989(lr0.00544) · #10 0.7923(lr0.00525) · #12 0.7697(lr0.00333)
📉 PIRE : #8 = 0.5217
💡 fANOVA : weight_decay 23% │ warmup_epochs 22% │ threshold 18% │ margin 14% │ lr 8% │ dropout 7%
```

### 📜 Logs Optuna console — amazon `triplet` (10 trials · 1 h 01)

```
🏆 BEST TRIAL — #6   composite=0.8336  gap=-0.4640 ⚠️
🔧 BEST : lr=1.0e-4  batch=32  wd=1.2e-4  warmup=8  scheduler=cosine  hidden_dim=64  dropout=0.331  threshold=0.815  margin=1.668  HNM=True  mining_start=9
📊 TOP 5 : #6 0.8336(lr0.00010) · #4 0.8168(lr0.00014) · #8 0.7801(lr0.00030) · #7 0.7787(lr0.00045) · #9 0.7568(lr0.00168)
📉 PIRE : #2 = 0.7365
💡 fANOVA : margin 18% │ scheduler 15% │ lr 14% │ dropout 13% │ hidden_dim 11% │ threshold 9%
```

*(Logs complets — train/val par epoch + QUOI AMÉLIORER — visibles dans le dashboard, onglet Détail → Amazon tuned.)*

### Restaurants tuned — aide bce/contrastive/triplet, **casse focal** (piège `bce_focal`)

| Étude | Trials | Best trial (val) | Test normal → tuned | Verdict | Pourquoi (fANOVA) |
|-------|--------|------------------|---------------------|---------|-------------------|
| **bce_focal** | 35 | #18 = 0.9879 (gap −0.023) | bce +0.068 · **focal −0.108** 🔴 | **AMBIVALENT** | `lr 48%` domine ; best bce-orienté casse le focal parfait |
| **contrastive** | 47 | #24 = 1.0000 (gap −0.604) | +0.062 | **AIDE** | `warmup 32%` + dropout 24% → recall ↑ |
| **triplet** | 40 | #24 = 1.0000 (gap −0.608) | **+0.090** ✓ | **AIDE** | `lr 26%` + mining_start 15% → triplet parfait |

**Insight restaurants.** Comme tfidf, char_lstm **casse focal au tuning** (1.0000 → 0.8921, −0.108) : focal était déjà
parfait, l'étude `bce_focal` partagée lui impose un best bce-orienté → 3 FN. **Action §7 : ne pas tuner focal quand le
normal est déjà à 1.0** (ou study `focal` dédié). Le tuning *aide* triplet (→1.0) et bce (+0.068).

### 📜 Logs Optuna console — restaurants `bce_focal` (35 trials · 1 h 01)

```
🏆 BEST TRIAL — #18  composite=0.9879  gap=-0.0230 ✅
🔧 BEST : lr=1.8e-4  batch=32  wd=4.9e-4  warmup=8  scheduler=plateau  hidden_dim=128  dropout=0.162  threshold=0.770
         focal_alpha=0.802  focal_gamma=0.827  pos_weight=2.073  label_smoothing=0.0436
📊 TOP 5 : #18 0.9879(lr0.00018) · #22 0.9879(lr0.00019) · #32 0.9856(lr0.00024) · #28 0.9845(lr0.00014) · #29 0.9811(lr0.00043)
📉 PIRE : #2 = 0.8443
💡 fANOVA : lr 48% │ warmup_epochs 11% │ label_smoothing 8% │ dropout 6% │ threshold 5% │ focal_alpha 4%
```

### 📜 Logs Optuna console — restaurants `contrastive` (47 trials · 0 h 40)

```
🏆 BEST TRIAL — #24  composite=1.0000  gap=-0.6040 ✅
🔧 BEST : lr=1.7e-4  batch=16  wd=4.7e-4  warmup=11  scheduler=cosine  hidden_dim=128  dropout=0.371  threshold=0.790  margin=1.508
📊 TOP 5 : #24 1.0000(lr0.00017) · #26 1.0000(lr0.00028) · #32 1.0000(lr0.00025) · #46 1.0000(lr0.00014) · #33 0.9879(lr0.00025)
📉 PIRE : #18 = 0.8122
💡 fANOVA : warmup_epochs 32% │ dropout 24% │ batch_size 13% │ threshold 13% │ margin 5% │ lr 5%
```

### 📜 Logs Optuna console — restaurants `triplet` (40 trials · 0 h 30)

```
🏆 BEST TRIAL — #24  composite=1.0000  gap=-0.6080 ✅
🔧 BEST : lr=2.6e-4  batch=32  wd=2.2e-4  warmup=9  scheduler=cosine  hidden_dim=128  dropout=0.301  threshold=0.840  margin=1.804  HNM=False  mining_start=3
📊 TOP 5 : #24 1.0000(lr0.00026) · #32 1.0000(lr0.00028) · #5 0.9879(lr0.00023) · #27 0.9879(lr0.00030) · #38 0.9879(lr0.00026)
📉 PIRE : #3 = 0.7467
💡 fANOVA : lr 26% │ mining_start_epoch 15% │ dropout 12% │ weight_decay 12% │ threshold 11% │ margin 9%
```

*(Logs complets — train/val par epoch + QUOI AMÉLIORER — visibles dans le dashboard, onglet Détail → Restaurants tuned.)*

---

## §6 — GÉNÉRALISATION CROSS-DOMAIN (holdout DBLP — **2 SOURCES**)

> **DBLP-ACM évalué depuis 2 sources** (cf. §5 — protocole datasets). `delta = composite(dblp via vocab source) −
> composite(source)`. `run_report.json` : `delta_generalization` = amazon ; `delta_restaurants` +
> `composite_restaurants_ref` = restaurants. DBLP évalué en **2 modes** : HOLDOUT-NORMAL **et** HOLDOUT-TUNED (G22).

### Les 2 sources côte à côte (vocab amazon char · vocab restaurants char)

> composite(DBLP·vocab rest) = `composite_restaurants_ref + delta_restaurants` (exact, run_report.json).

| Loss | DBLP·amz | src amz | **Δ_amz** | DBLP·rest | src rest | **Δ_rest** | robuste 2 sources ? |
|------|----------|---------|-----------|-----------|----------|------------|---------------------|
| **bce** | 0.9534 | 0.8241 | **+0.129** | 0.9311 | 0.9075 | **+0.024** | **✓ OUI** |
| **focal ★** | 0.9543 | 0.8471 | **+0.107** | 0.9203 | 1.0000 | **−0.080** | non (focal resto parfait → ne peut que descendre) |
| contrastive | 0.8636 | 0.7145 | +0.149 | 0.9355 | 0.8225 | +0.113 | **non — prec 0.50 (collapse persiste)** 🔴 |
| triplet | 0.9027 | 0.9118… | +0.091 | 0.9213 | 0.9102 | +0.011 | non (prec 0.614, sur-prédit) |

**Interprétation 2-sources :**
- **bce est le SEUL vraiment robuste cross-source** (Δ+ depuis les 2 vocabulaires, sans collapse, prec 0.81). C'est le
  choix holdout le plus sûr pour char_lstm.
- **focal** est excellent depuis amazon (+0.107, 0.9543) mais **descend depuis restaurants** (−0.080) — non par faiblesse
  mais parce que **focal restaurants était déjà parfait (1.0)** : impossible de "généraliser au-dessus" de 1.0.
- **contrastive : le collapse amazon SE PROPAGE à DBLP** (prec 0.50, prédit tout positif) — la composite "0.8636" est
  trompeuse (AUC 0.99 mais aucun seuil utilisable). Ne jamais déployer la contrastive char_lstm en cross-domain.
- **triplet sur-prédit** (prec 0.614). → **ROBUSTE partiel : holdout char_lstm = bce ou focal uniquement.**
### HOLDOUT-TUNED — le tuning aide-t-il à généraliser ? (poids des sources TUNÉS · G22 complet)

| Loss | DBLP·amz tuned | src amz tuned | **Δ_amz** | DBLP·rest tuned | src rest tuned | **Δ_rest** | Δ vs normal (amz) |
|------|----------------|---------------|-----------|-----------------|----------------|------------|-------------------|
| **bce ★ (tuned)** | 0.9572 | 0.8163 | **+0.141** | 0.9136 | 0.9753 | −0.062 | +0.004 |
| focal | 0.9456 | 0.8227 | **+0.123** | 0.9321 | 0.8921 | **+0.040** | −0.009 |
| contrastive | 0.8666 | 0.8092 | +0.057 | 0.9552 | 0.8848 | **+0.070** | +0.003 |
| triplet | 0.8927 | 0.8336 | +0.059 | 0.9029 | 1.0000 | −0.097 | −0.010 |

**Verdict HOLDOUT-TUNED : NEUTRE.** Le tuning ne change pas le diagnostic cross-domain :
- **bce devient le meilleur holdout tuné** (DBLP 0.9572) — quasi identique au 0.9543 de focal normal (+0.003 composite,
  G22 +0.004). Le tuning ne fait que confirmer bce/focal comme losses transférables.
- **Le collapse contrastive char persiste en tuned** : DBLP 0.8666 avec prec ≈ 0.50 (tout prédit positif). Le tuning ne
  répare PAS le collapse char amazon — c'est cohérent avec l'arc narratif du projet (seul le vocab **ngram** le sauve,
  cf. ngram_lstm). G22 contrastive ≈ 0 (+0.003) : ni mieux ni pire.
- **focal reste asymétrique** (amazon +0.123, restaurants +0.040 cette fois positif car la source focal restaurants tunée
  est descendue de 1.0 à 0.892 → marge de généralisation rétablie).
- **Bilan** : holdout char_lstm = **bce ou focal**, tuné ou non (équivalents) ; jamais contrastive/triplet.

### Graphiques holdout DBLP (G18-G22 — générés sur disque)

| | |
|---|---|
| ![G18 dégradation par métrique](../results/cpu/dblp_acm/char_lstm/normal/plots/G18_metric_degradation.png) | ![G19 décalage des scores source→DBLP](../results/cpu/dblp_acm/char_lstm/normal/plots/G19_score_shift.png) |
| **G18** — dégradation par métrique | **G19** — décalage de distribution (bce/focal : matches DBLP > 0.85 ; contrastive : tout collapsé) |
| ![G20 transfert de seuil](../results/cpu/dblp_acm/char_lstm/normal/plots/G20_threshold_transfer.png) | ![G21 delta par source/loss](../results/cpu/dblp_acm/char_lstm/normal/plots/G21_delta_by_source_loss.png) |
| **G20** — drift du seuil cross-domain | **G21** — delta par source × loss : bce robuste 2 sources, contrastive/triplet fragiles |
| ![G22 delta normal vs tuned](../results/cpu/dblp_acm/char_lstm/tuned/plots/G22_delta_normal_vs_tuned.png) | |
| **G22** — généralisation normal vs tuned (COMPLET) : barres quasi égales (±0.01) → tuning NEUTRE ; collapse contrastive persiste | |

---

## §7 — TABLE D'ACTIONS YAML (réinjectable)

| Modèle·loss·dataset | A → B | Critère | Preuve | Impact chiffré | Confiance | MIT |
|---------------------|-------|---------|--------|----------------|-----------|-----|
| **char_lstm·contrastive·amazon** | **proscrire la contrastive** (ou passer au BiLSTM #6) | COLLAPSE structurel | sweep §4 = None, sgap 0.022, prec 0.333 | irréparable par seuil | 🟢 prouvé | L2 |
| **char_lstm·focal·resto (tuned)** | **ne pas tuner focal** (normal déjà 1.0) ou study `focal` dédié | régression −0.108 | best `bce_focal` casse focal | garder normal 1.0 | 🟢 prouvé | L1 |
| **char_lstm·focal·amazon (tuned)** | séparer focal de `bce_focal` | régression −0.024 (OVERFIT) | gap 0.127, prec 0.811→0.738 | restaure 0.8471 | 🟢 prouvé | L1 |
| char_lstm·*·amazon | **REVIEW : envisager BiLSTM** (lit les 2 sens) | limite archi (longues séq.) | best tuné 0.8336 < best normal 0.8471 | +capacité séquentielle | 🟡 estimé | L2 |
| char_lstm·bce·resto | `threshold_bce: 0.85 → 0.80` | C8 drift=0.05, 3 FN | sweep : recall ↑ | recall 0.813→1.0 | 🟢 prouvé | L1 |
| char_lstm·*·dblp | **holdout = bce ou focal uniquement** | contrastive/triplet collapse | §6 : prec 0.50/0.61 | bce robuste 2 sources | 🟢 prouvé | L2 |

---

## §8 — DÉCISION FINALE + MÉTHODOLOGIE

### Décision par dataset
| Dataset | Décision | Loss de production | Condition |
|---------|----------|--------------------|-----------|
| restaurants | **DEPLOY** | focal (normal 1.0 — **ne pas tuner**) | surveiller K-fold INSTABLE (volatilité 38 paires) |
| amazon_google | **REVIEW** ⚠ | focal (0.8471, seul à tenir l'objectif) | **proscrire contrastive** ; envisager BiLSTM pour le texte long |
| dblp (holdout) | **ROBUSTE (partiel)** | bce (tuné DBLP 0.9572) ou focal (depuis amazon) | **jamais** contrastive/triplet en cross-domain ; tuning NEUTRE |

### Méthodologie d'analyse (4 niveaux)
1. **NORMAL** : apprentissage (§1, dont le collapse contrastive amazon), résultats test (§2), seuil objectif (§4),
   CI/K-fold (§3), plots. Analyse d'erreurs systématique (collapse + FN abréviations).
2. **TUNED** : TPE actif (10-47 trials), Δ normal→tuned, fANOVA, logs console (§5) — montre la limite architecturale.
3. **HOLDOUT-NORMAL (2 sources)** : delta par loss × 2 vocabulaires (§6), plots G18-G22 — bce robuste, contrastive
   collapsé cross-domain.
4. **HOLDOUT-TUNED (2 sources)** : FAIT — Δtuned par loss × 2 vocabulaires (§6), G22 complet, verdict NEUTRE
   (bce tuné DBLP 0.9572 ≈ focal normal 0.9543 ; collapse contrastive char persiste).

### Limites / à compléter
- **amazon = REVIEW** : limite **architecturale** (LSTM unidir. sur longues séquences) — non corrigeable par tuning.
  Le BiLSTM (#6) et le transformer (#10) sont les pistes pour le texte long.
- **contrastive = collapse structurel irréparable** sur amazon ET dblp (1ère vraie limite irrécupérable du projet).
- **focal cassée au tuning** sur les 2 datasets (piège `bce_focal`) → action §7.
- **K-fold INSTABLE** sur restaurants (focal champion ponctuel mais std 0.068) : le 1.0000 est partiellement chanceux.
- **holdout-tuned : FAIT** → §6 Δtuned rempli (bce tuné DBLP 0.9572, NEUTRE), G22 complet. Le tuning ne répare pas le
  collapse contrastive char (prec 0.50 sur DBLP) → confirme que seul le vocab ngram le corrige (cf. ngram_lstm).

---
*Sources disque : metrics.json · predictions_{loss}.csv · run_{loss}.log (train/val/test) · bilan_4losses.log ·
optuna_{strategy}.json · best_params_{strategy}.json · cv_report.json · run_report.json. Audit 2026-06-13.*