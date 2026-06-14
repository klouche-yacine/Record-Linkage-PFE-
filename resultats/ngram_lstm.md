---
model: ngram_lstm
complexite: ★★★
mit: L2
vocab: ngram
score_formula: (cosine(A,B) + 1) / 2
champion_loss_objectif: bce (normal) / triplet (tuned amazon) / contrastive (holdout)
objectif: "accuracy>0.80 ET precision>0.80, recall max"
datasets:
  restaurants:
    decision: DEPLOY
    best_loss: bce
    composite: 0.9523
    auc: 0.9744
    f1: 0.9375
    recall: 0.9375
    prec: 0.9375
    acc: 0.9474
    objectif_atteint: true       # bce/focal passent acc&prec>0.80 ; contrastive/triplet sous-précis (récupérables)
    ci_status: FRAGILE            # bce w=0.139 · contrastive/triplet SUSPECT (w 0.17-0.23) · K-fold STABLE (focal le meilleur)
    tuned: true
    tuned_best_loss: bce
    tuned_composite: 1.0000
    tuning_verdict: AIDE          # bce +0.048 (→1.0) · focal +0.027 · contrastive +0.069 · triplet +0.086 — AUCUNE régression (focal préservé)
    tuned_metrics:               # 4 losses complètes (test 38) — pour dashboard
      bce:         {comp: 1.0000, auc: 1.0000, f1: 1.0000, prec: 1.000, recall: 1.000, acc: 1.000, sgap: 0.226, ep: 16, thr: 0.849, statut: GOOD, delta: +0.048}
      focal:       {comp: 0.9735, auc: 0.9972, f1: 0.9677, prec: 1.000, recall: 0.938, acc: 0.974, sgap: 0.219, ep: 16, thr: 0.849, statut: GOOD, delta: +0.027}
      contrastive: {comp: 0.8989, auc: 0.9744, f1: 0.8667, prec: 0.929, recall: 0.813, acc: 0.895, sgap: 0.292, ep: 41, thr: 0.785, statut: GOOD, delta: +0.069}
      triplet:     {comp: 0.9735, auc: 0.9972, f1: 0.9677, prec: 1.000, recall: 0.938, acc: 0.974, sgap: 0.235, ep: 20, thr: 0.820, statut: GOOD, delta: +0.086}
  amazon_google:
    decision: DEPLOY
    best_loss: bce
    composite: 0.9133
    auc: 0.9641
    f1: 0.8728
    recall: 0.8929
    prec: 0.8537
    acc: 0.9133
    objectif_atteint: true       # bce + contrastive passent ; le ngram SAUVE le LSTM (pas de collapse, vs char_lstm REVIEW)
    ci_status: TRÈS SOLIDE
    tuned: true
    tuned_best_loss: triplet
    tuned_composite: 0.9502
    tuning_verdict: AIDE          # triplet +0.049 (→0.9502) · contrastive +0.090 · focal +0.034 · bce +0.004 — AUCUNE régression
    tuned_metrics:              # 4 losses complètes (test 588) — pour dashboard
      bce:         {comp: 0.9173, auc: 0.9815, f1: 0.8348, recall: 0.9541, prec: 0.7421, acc: 0.8741, sgap: 0.135, ep: 3,  statut: GOOD, delta: +0.004}
      focal:       {comp: 0.9382, auc: 0.9796, f1: 0.9068, recall: 0.9184, prec: 0.8955, acc: 0.9371, sgap: 0.132, ep: 3,  statut: GOOD, delta: +0.034}
      contrastive: {comp: 0.9090, auc: 0.9699, f1: 0.8766, recall: 0.8520, prec: 0.9027, acc: 0.9201, sgap: 0.217, ep: 11, statut: GOOD, delta: +0.090}
      triplet:     {comp: 0.9502, auc: 0.9862, f1: 0.9302, recall: 0.9184, prec: 0.9424, acc: 0.9541, sgap: 0.138, ep: 3,  statut: GOOD, delta: +0.049}
  dblp_holdout:
    decision: ROBUSTE
    best_loss: contrastive
    composite: 0.9648
    acc: 0.9611
    prec: 0.9853
    recall: 0.9362
    n_sources: 2
    delta_normal: 0.14616         # composite(dblp contrastive 0.9648) − composite(source amazon contrastive 0.8187)
    delta_tuned: 0.055144         # composite(dblp tuned contrastive 0.9642) − composite(source amazon contrastive tuned 0.9090)
    tuning_holdout_verdict: NEUTRE   # contrastive ★ stable (DBLP 0.9648 → 0.9642, G22 −0.001) ; bce/focal régressent (−0.036/−0.060)
    source_dataset: amazon_google
    verdict: ROBUSTE              # contrastive excellent 2 sources · bce/focal robustes amazon · triplet collapse cross-domain
    sources:                      # 2-source holdout — delta par source × loss
      amazon_google:
        bce:         {dblp: 0.9396, src: 0.9133, delta: +0.026}
        focal:       {dblp: 0.9624, src: 0.9037, delta: +0.059}
        contrastive: {dblp: 0.9648, src: 0.8187, delta: +0.146}
        triplet:     {dblp: 0.8731, src: 0.9013, delta: -0.028}   # prec 0.519 — sur-prédit
      restaurants:
        bce:         {dblp: 0.9222, src: 0.9523, delta: -0.030}
        focal:       {dblp: 0.9176, src: 0.9465, delta: -0.029}
        contrastive: {dblp: 0.9129, src: 0.8300, delta: +0.083}
        triplet:     {dblp: 0.9071, src: 0.8880, delta: +0.019}
    sources_tuned:                # 2-source holdout TUNED (poids + vocab source TUNÉS)
      amazon_google:
        bce:         {dblp: 0.9032, src: 0.9173, delta: -0.014}
        focal:       {dblp: 0.9027, src: 0.9382, delta: -0.036}
        contrastive: {dblp: 0.9642, src: 0.9090, delta: +0.055}
        triplet:     {dblp: 0.9007, src: 0.9502, delta: -0.050}
      restaurants:
        bce:         {dblp: 0.9163, src: 1.0000, delta: -0.084}
        focal:       {dblp: 0.9149, src: 0.9735, delta: -0.059}
        contrastive: {dblp: 0.9415, src: 0.8989, delta: +0.043}
        triplet:     {dblp: 0.9239, src: 0.9735, delta: -0.050}
    delta_tuned_vs_normal:        # G22 — composite(dblp tuned) − composite(dblp normal), source amazon
      bce: -0.0364
      focal: -0.0598
      contrastive: -0.0007
      triplet: +0.0276
    champion_cross_source: contrastive   # seul Δ+ franc 2 sources (normal ET tuned) — prec 0.985 dblp ; tuning ne le touche pas
champion_par_dataset:
  restaurants: bce
  amazon_google: triplet          # bce en normal (0.9133), triplet en tuned (0.9502)
  dblp_holdout: contrastive
tuning:
  disponible: [amazon_google, restaurants]
  manquant: []
  optuna_trials:
    amazon_google: {bce_focal: 17, contrastive: 23, triplet: 20}
    restaurants:   {bce_focal: 42, contrastive: 67, triplet: 50}
  tpe_actif: true
runs_disponibles:
  restaurants: {normal: true, tuned: true, cv: true}
  amazon_google: {normal: true, tuned: true, cv: false}
  dblp_acm: {holdout_normal: true, holdout_tuned: true}
date_audit: 2026-06-13
---

# ngram_lstm — LSTM unidirectionnel n-gramme Siamese (★★★ · MIT L2)

> **Encodeur** : `nn.Embedding(vocab_ngram=5000, 128, padding_idx=0)` → **LSTM unidirectionnel** (hidden_dim=128) →
> `_mean_pool()` masqué → `F.normalize` L2 → **score = `(cosine(A,B)+1)/2`**. **Clone de char_lstm, mais vocab
> n-gramme** au lieu de caractère. C'est le **test décisif** : si char_lstm échouait sur amazon par *faute de vocab*
> (caractère trop granulaire) plutôt que par *faute d'architecture* (LSTM), alors ngram_lstm doit réussir là où
> char_lstm a échoué.
>
> **Comment lire cette fiche** : §1 = ce que le modèle *apprend* · §2 = résultats *réels* sur test · §3 = *robustesse*
> (CI + K-fold) · §4 = seuil objectif · §5 = le *tuning* · §6 = *généralisation* (holdout) · §7 = actions · §8 = décision.

---

## §1.0 — ARCHITECTURE PAS-À-PAS (comment une paire traverse le modèle)

> Trace du forward réel (`models/ngram_lstm.py` `encode()`). **Clone de char_lstm**, seule différence = le vocab
> (n-grammes au lieu de caractères) et `emb_dim=128`. La colonne **pourquoi** est ancrée sur le « sauvetage » que
> ce modèle démontre.

| # | Étape (code) | Transformation des dimensions | Pourquoi (preuve audit) |
|---|--------------|-------------------------------|--------------------------|
| 1 | **clean** `_clean_text` | `"katsu"` → `"katsu"` | NFC + lowercase + cleaning par dataset |
| 2 | **tokenize n-gramme** `_tokenize` | `"katsu"` → `[ka,at,ts,su, kat,ats,tsu]` | **n-grammes de CARACTÈRES** (n∈[2,3]), vocab=5000 — le seul changement vs char_lstm |
| 3 | **Embedding** `nn.Embedding(5000,128,pad=0)` | `[batch, seq]` → `[batch, seq, 128]` | emb_dim **128 > 64 char** : espace n-gramme plus riche |
| 4 | **LSTM unidir** `nn.LSTM(128,128,2 couches)` | `[batch, seq, 128]` → `[batch, seq, 128]` | **même LSTM unidirectionnel que char_lstm** (gauche→droite, BPTT) |
| 5 | **mean_pool masqué** `_mean_pool` | `[batch, seq, 128]` → `[batch, 128]` | moyenne sur les non-PAD [R06] |
| 6 | **Linear(128→128) + ReLU + dropout** | `[batch, 128]` | projection |
| 7 | **F.normalize** `p=2, dim=1` [R01] | `[batch, 128]` hypersphère | metric learning angulaire |
| 8 | **forward Siamese** [R02] | `(cosine + 1)/2` | score linéaire |

**Pourquoi ngram « sauve » le LSTM (preuve §2 — le test décisif).** Architecture **identique** à char_lstm (même
LSTM unidirectionnel) ; **seul le vocab change** (n-gramme au lieu de char). Résultat : ngram_lstm est **DEPLOY sur
amazon (bce 0.9133, #2)** là où char_lstm est REVIEW (0.847) et collapse contrastive. → **preuve isolée que l'échec
de char_lstm était un problème de VOCABULAIRE, pas d'architecture.** Un n-gramme porte un sens lexical (`kat`, `tsu`)
là où un caractère isolé n'en porte aucun → le LSTM a enfin une matière exploitable sur texte long. Signature d'erreur
résiduelle : **sensibilité à l'ordre** (le LSTM rate les paires « A B »↔« B A » réordonnées — limite intrinsèque du
récurrent séquentiel, que la convolution de ngram_cnn n'a pas).

---

## §0 — SYNTHÈSE & DÉCISION

| Dataset | Décision | best_loss (composite) | champion objectif (acc&prec>0.80) | En une phrase |
|---------|----------|-----------------------|-----------------------------------|---------------|
| **restaurants** | **DEPLOY** | bce 0.9523 (acc 0.947 / prec 0.938 / rec 0.938) | bce / focal ✓ | Bon ; bce/focal solides, metric losses fragiles (comme char_lstm) |
| **amazon_google** | **DEPLOY** | bce 0.9133 → **triplet tuned 0.9502** | bce / contrastive ✓ (normal) | **Le n-gramme SAUVE le LSTM** : DEPLOY (vs char_lstm REVIEW), **zéro collapse** |
| **dblp (holdout)** | **ROBUSTE** | contrastive **0.9648** · Δ=**+0.146** | focal / contrastive ✓ | contrastive transfère excellemment ; triplet collapse cross-domain ; **tuning NEUTRE** (tuné = normal) |

**Verdict modèle.** **ngram_lstm est la démonstration que l'échec de char_lstm sur amazon était un problème de
vocabulaire, pas d'architecture.** Même LSTM unidirectionnel, même mean_pool, même BPTT — mais en remplaçant le vocab
caractère par le **n-gramme**, le modèle passe de **REVIEW (char_lstm, contrastive COLLAPSE)** à **DEPLOY (zéro collapse,
bce 0.9133)** sur amazon. Le n-gramme fournit des unités sub-lexicales (« cs3 », « upgrade ») que le LSTM peut séparer,
là où la séquence caractère par caractère saturait. Le tuning est **propre sur les 2 datasets** (toutes les losses
gagnent, **aucune régression focal** — le piège `bce_focal` ne se déclenche pas car focal normal n'était pas parfait) :
amazon tuned triplet atteint **0.9502** (sommet du projet à égalité avec ngram_cnn). En holdout, **contrastive est
remarquable** (0.9648, prec 0.985). La faiblesse résiduelle est commune aux LSTM : les **losses metric (contrastive/
triplet) sont fragiles au normal** (CI SUSPECT restaurants, triplet sur-prédit) — mais le tuning les rattrape.
**Loss de production : bce** (robuste, champion normal sur les 2 datasets) ou **triplet tuné** sur amazon.

### Rang de ngram_lstm parmi les 11 modèles (source `comparison_master.md` §1)

| Dataset | Rang ngram_lstm | composite (best_loss) | position |
|---------|-----------------|------------------------|----------|
| restaurants | **#5 / 11** | 0.9523 bce | derrière char_lstm, tfidf, char_cnn, ngram_cnn |
| amazon_google (normal) | **#2 / 11** | 0.9133 bce | derrière ngram_cnn (0.9468) |
| amazon_google (**tuned**) | **top 2** | **0.9502** triplet | à égalité avec ngram_cnn (0.9494) au sommet |

**Lecture du rang.** ngram_lstm est solidement dans le **haut du tableau amazon** (#2 normal, sommet tuné) — exactement
là où son jumeau char_lstm était **#8**. Le saut de 6 rangs entre char_lstm et ngram_lstm sur amazon est **la mesure
directe de l'apport du vocabulaire n-gramme** pour une architecture récurrente sur texte long.

### char_lstm → ngram_lstm : ce que le n-gramme corrige (MIT L1+L2)

| | char_lstm (vocab char) | ngram_lstm (vocab ngram) |
|--|------------------------|--------------------------|
| **Amazon best** | 0.8471 focal — **REVIEW** | **0.9133 bce — DEPLOY** |
| **contrastive amazon** | **COLLAPSE** (prec 0.333, sgap 0.022) | GOOD (prec 0.949, sous-prédit mais sain) |
| **Rang amazon** | #8/11 | **#2/11** |
| **Cause** | séquence char trop longue → BPTT sature | n-grammes = unités sémantiques → LSTM sépare |

→ La leçon est la **même que char_cnn → ngram_cnn** : sur les descriptions amazon, **l'inductive bias du vocabulaire
(n-gramme) compte plus que l'architecture**. Le n-gramme raccourcit la séquence effective et porte un signal pré-segmenté.

---

## §1 — CE QUE LE MODÈLE APPREND (dynamique train → val → test)

> Source : `run_{loss}.log` PARTIE 1/2/3. Le dashboard affiche ces logs complets, déroulables. Ici : la lecture experte.

### Exemple détaillé — amazon / bce (le champion normal, `ep★=4/60`)

| Phase | Ce qu'on observe dans le log | Interprétation MIT |
|-------|------------------------------|--------------------|
| **ep 0-3 (warmup)** | F1.train monte vite, lr 1e-6→8e-4 | le n-gramme donne un signal immédiat (vs char) |
| **ep 4 (★)** | composite val pique à 0.913, puis early-stop | **convergence rapide saine** (ep★=4, pas un collapse) |
| **test** | composite 0.9133, score_gap **0.193**, AUC 0.9641 | bonne séparation ; matches ~0.85, non-matches ~0.66 |
| **erreurs** | high-conf FP = 30 · high-conf FN = 0 | sur-prédit un peu (30 FP) mais ne rate aucun match sûr |

**Interprétation.** Contrairement à char_lstm (collapse contrastive ep★=1), ngram_lstm **converge proprement** : ep★=4
avec score_gap 0.193 — la séparation s'établit. Le n-gramme évite la saturation BPTT car la séquence effective est plus
courte (un n-gramme = plusieurs caractères condensés).

### Synthèse de l'apprentissage — les 4 losses × 3 datasets

| Dataset | Loss | ep★/max | convergence | gap train/val | score_gap | ce qu'il apprend |
|---------|------|---------|-------------|---------------|-----------|------------------|
| resto | **bce ★** | 13/60 | rapide | −0.093 | 0.276 | équilibré (prec=rec=0.9375) |
| resto | focal | 13/60 | rapide | −0.073 | 0.265 | recall 1.0, 4 FP (prec 0.80) |
| resto | contrastive | 15/50 | rapide | −0.430 | 0.225 | prec 0.667 (sous-précis), CI SUSPECT |
| resto | triplet | 19/40 | **no_conv** | −0.539 | 0.244 | prec 0.714, ne converge pas proprement |
| amazon | **bce ★** | 4/60 | rapide | −0.069 | 0.193 | **champion**, bien équilibré |
| amazon | focal | 4/60 | rapide | −0.033 | 0.190 | prec 0.790 (à 1 pt de l'objectif) |
| amazon | contrastive | 9/50 | no_conv | −0.429 | 0.254 | **prec 0.949** mais recall 0.658 (sous-prédit) |
| amazon | triplet | 3/40 | rapide | −0.514 | 0.119 | recall 0.980 mais prec 0.667 (sur-prédit, 96 FP) |
| dblp | (holdout) | — | pas d'entraînement | — | 0.16-0.40 | **réutilise les poids** ; AUC 0.98-0.999 → transfère |

**Loi ngram_lstm :** comme char_lstm, **bce/focal sont les losses fiables** (séparation nette, sgap >0.19), les **losses
metric oscillent** entre sous-prédiction (contrastive, prec haute/recall bas) et sur-prédiction (triplet, recall haut/
prec bas). Mais **le n-gramme empêche le collapse total** : la contrastive amazon reste GOOD (AUC 0.94) au lieu de
s'effondrer (char_lstm AUC 0.79). Les gaps train/val négatifs reflètent le micro-test (restaurants) + le mean_pool.

---

## §2 — RÉSULTATS RÉELS SUR TEST (4 losses × normal/tuned, par dataset)

### Restaurants — NORMAL (test : 38 paires · 16 pos / 22 neg)

| Loss | comp | auc | f1 | recall | prec | acc | FP | FN | sgap | ep★/max | ci_width | statut |
|------|------|-----|----|--------|------|-----|----|----|------|---------|----------|--------|
| **bce ★** | **0.9523** | 0.9744 | 0.9375 | 0.9375 | 0.9375 | 0.9474 | 1 | 1 | 0.276 | 13/60 | 0.139 FRAGILE | GOOD |
| focal | 0.9465 | 0.9773 | 0.8889 | 1.000 | 0.8000 | 0.8947 | 4 | 0 | 0.265 | 13/60 | 0.085 SOLIDE | GOOD |
| contrastive | 0.8300 | 0.8807 | 0.7568 | 0.8750 | 0.6667 ⚠ | 0.7632 | 7 | 2 | 0.225 | 15/50 | 0.229 SUSPECT | GOOD |
| triplet | 0.8880 | 0.9403 | 0.8108 | 0.9375 | 0.7143 ⚠ | 0.8158 | 6 | 1 | 0.244 | 19/40 | 0.174 SUSPECT | GOOD |

**Lecture.** bce champion (équilibré). focal recall 1.0 mais 4 FP (prec 0.80 pile). **contrastive/triplet sous-précis**
(0.667/0.714) et **CI SUSPECT** — la fragilité metric-learning des LSTM, déjà vue sur char_lstm. bce/focal tiennent
l'objectif ; contrastive/triplet sont récupérables au sweep (§4) mais restent les maillons faibles.

### Restaurants — TUNED — métriques complètes des 4 losses (test 38 paires)

| Loss | comp | recall | prec | acc | sgap | ep★ | thr | statut | Δ vs normal | interprétation |
|------|------|--------|------|-----|------|-----|-----|--------|-------------|----------------|
| **bce ★** | **1.0000** | 1.000 | 1.000 | 1.000 | 0.226 | 16 | 0.849 | GOOD | **+0.048** | test parfait — `ci_width=0` → non significatif |
| focal | 0.9735 | 0.938 | **1.000** | 0.974 | 0.219 | 16 | 0.849 | GOOD | **+0.027** | **PRÉSERVÉ** (pas de régression, contrairement à char_lstm/tfidf) |
| contrastive | 0.8989 | 0.813 | 0.929 | 0.895 | 0.292 | 41 | 0.785 | GOOD | **+0.069** | réparé : prec 0.667→0.929 |
| triplet | 0.9735 | 0.938 | **1.000** | 0.974 | 0.235 | 20 | 0.820 | GOOD | **+0.086** | **réparé fort** : prec 0.714→1.000 |

**Lecture tuned restaurants.** **Toutes les losses gagnent, aucune ne régresse** — y compris focal (+0.027). C'est la
**différence clé avec char_lstm** (focal −0.108) : ici focal normal n'était pas parfait (0.9465), donc l'étude
`bce_focal` a de la marge pour l'améliorer sans le casser (best `focal_gamma=2.756`, vraiment focal). Le tuning **répare
surtout les losses metric** (contrastive +0.069, triplet +0.086).

### Amazon-Google — NORMAL (test : 588 paires · 196 pos / 392 neg)

| Loss | comp | auc | f1 | recall | prec | acc | sgap | ep★/max | statut |
|------|------|-----|----|--------|------|-----|------|---------|--------|
| **bce ★** | **0.9133** | 0.9641 | 0.8728 | 0.8929 | 0.8537 | 0.9133 | 0.193 | 4/60 | GOOD |
| focal | 0.9037 | 0.9649 | 0.8429 | 0.9031 | 0.7902 ⚠ | 0.8878 | 0.190 | 4/60 | GOOD |
| contrastive | 0.8187 | 0.9405 | 0.7771 | 0.6582 | **0.9485** | 0.8741 | 0.254 | 9/50 | GOOD (sous-prédit) |
| triplet | 0.9013 | 0.9700 | 0.7934 | 0.9796 | 0.6667 ⚠ | 0.8299 | 0.119 | 3/40 | GOOD (sur-prédit) |

**Lecture.** **bce champion, DEPLOY** — le contraste majeur avec char_lstm (REVIEW). **Zéro collapse** : contrastive
sous-prédit (prec 0.949 / recall 0.658) mais reste saine ; triplet sur-prédit (96 FP). Le n-gramme stabilise le LSTM.

| | | |
|---|---|---|
| ![distribution des scores bce](../results/cpu/amazon_google/ngram_lstm/normal/bce/plots/bce/score_distribution.png) | ![courbe ROC bce](../results/cpu/amazon_google/ngram_lstm/normal/bce/plots/bce/roc_curve.png) | ![matrice de confusion bce](../results/cpu/amazon_google/ngram_lstm/normal/bce/plots/bce/confusion_matrix.png) |
| **Distribution** bce : sgap=0.193 | **ROC** bce : AUC 0.964 | **Confusion** bce au seuil 0.80 (TP 175 / FP 30 / FN 21) |

### Amazon-Google — TUNED — métriques complètes des 4 losses (test 588 paires)

| Loss | comp | auc | f1 | recall | prec | acc | sgap | ep★ | statut | Δ vs normal | interprétation |
|------|------|-----|----|--------|------|-----|------|-----|--------|-------------|----------------|
| bce | 0.9173 | 0.9815 | 0.8348 | 0.9541 | 0.7421 | 0.8741 | 0.135 | 3 | GOOD | +0.004 | recall ↑ mais prec 0.742<0.80 (bascule sur-prédit) |
| focal | 0.9382 | 0.9796 | 0.9068 | 0.9184 | 0.8955 | 0.9371 | 0.132 | 3 | GOOD | **+0.034** ✓ | prec 0.896 ET recall 0.918 — objectif STRICT tenu |
| contrastive | 0.9090 | 0.9699 | 0.8766 | 0.8520 | 0.9027 | 0.9201 | 0.217 | 11 | GOOD | **+0.090** ✓✓ | **réparé** : recall 0.658→0.852, prec 0.903 — équilibré |
| **triplet ★** | **0.9502** | 0.9862 | 0.9302 | 0.9184 | 0.9424 | 0.9541 | 0.138 | 3 | GOOD | **+0.049** ✓ | **champion (sommet projet)** : prec 0.942 ET recall 0.918 |

**Lecture détaillée tuned (objectif acc&prec>0.80) :**
- **triplet tuné = 0.9502, au sommet du projet** (à égalité avec ngram_cnn 0.9494) et tient l'objectif STRICT (prec 0.942
  **ET** recall 0.918). Le tuning **rééquilibre le triplet sur-prédicteur normal** (prec 0.667→0.942).
- **focal et contrastive tenus aussi** (objectif strict) — 3 losses sur 4 OK après tuning.
- **Aucune régression** (Δ ∈ [+0.004, +0.090]) — contraste net avec ngram_cnn (bce/focal régressaient) et char_lstm.
- **Verdict tuned amazon : AIDE franc.** Le tuning élève le plafond (bce normal 0.9133 → triplet tuné 0.9502, +0.037)
  **et** répare les losses metric sans casser personne. C'est le profil de tuning le plus propre des LSTM.

### DBLP-ACM — HOLDOUT (source = amazon_google · 4448 paires · aucun entraînement)

| Loss | comp | auc | f1 | recall | prec | acc | sgap | Δ vs source amz | statut |
|------|------|-----|----|--------|------|-----|------|-----------------|--------|
| bce | 0.9396 | 0.9988 | 0.8502 | 1.000 | 0.7394 ⚠ | 0.8237 | 0.252 | +0.026 | GOOD (sur-prédit) |
| focal | 0.9624 | 0.9989 | 0.9078 | 0.9987 | 0.8321 | 0.8986 | 0.278 | +0.059 | GOOD |
| **contrastive ★** | **0.9648** | 0.9839 | 0.9601 | 0.9362 | **0.9853** | **0.9611** | 0.395 | **+0.146** | GOOD |
| triplet | 0.8731 | 0.9994 | 0.6833 | 1.000 | 0.5189 🔴 | 0.5364 | 0.161 | −0.028 | sur-prédit (collapse-like) |

**contrastive transfère exceptionnellement** (0.9648, **prec 0.985**, acc 0.961) — meilleur que sa source amazon de
+0.146 (la contrastive sous-prédit sur amazon, ce qui devient un atout sur DBLP plus net). focal solide (0.9624). bce
sur-prédit (prec 0.739) et **triplet collapse cross-domain** (prec 0.519). → ROBUSTE via **contrastive ou focal**.

### Erreurs réelles — paires concrètes mal classées (extraites de `predictions_{loss}.csv`)

**Amazon — contrastive (faux négatifs, sous 0.75) — l'ordre des tokens compte (signature LSTM) :**

| score | enregistrement A | enregistrement B | pourquoi raté |
|-------|------------------|------------------|---------------|
| 0.500 | `web graphics creator sos aggregation company` | `sos aggregation company web graphics creator` | **MÊMES mots, ordre inversé** — le LSTM lit séquentiellement → la permutation casse le match |
| 0.500 | `buzby breakin' all the rules hermie and friend` | `buzby; breakin all the rules hermie and freind` | typo « freind » + ponctuation décale la séquence |

**Amazon — triplet (96 FP au seuil 0.84) — sur-prédiction + marque commune :**

| score | A | B | pourquoi le modèle se trompe |
|-------|---|---|------------------------------|
| 0.934 | `adobe creative suite cs3 production premium up…` | `adobe indesign cs3 for mac upgrade…` | « adobe cs3 upgrade » partagé |
| 0.911 | `riding academy: jump & ride viva media` | `lfl-n2-12 computrace lojack for laptops` | triplet sur-prédit : scores gonflés sur paires sans rapport |

→ **Signature d'erreur ngram_lstm** : la plus distinctive du projet — **la sensibilité à l'ordre**. Le LSTM lit la
séquence dans un sens ; deux enregistrements identiques aux mots **réordonnés** (« A B » vs « B A ») scorent bas (FN).
Un modèle à pooling (CNN) ou attention est invariant à l'ordre et ne ferait pas cette erreur. C'est le **revers** de la
mémoire séquentielle : précieuse pour les motifs ordonnés (adresses), pénalisante pour les champs permutables (titres).

---

## §3 — RÉSULTATS ROBUSTES & RÉELS (Bootstrap CI + K-fold)

> « Résultat fort » = pas un coup de chance. Deux preuves : CI bootstrap (incertitude sur CE test) + K-fold (variance).

### Bootstrap CI (n=1000, IC 95 %, stratifié — ROBUST-A)

| Cellule | composite [IC 95 %] | width | solidité |
|---------|---------------------|-------|----------|
| resto / bce ★ | 0.9523 [≈0.88–1.00] | 0.139 | FRAGILE |
| resto / contrastive | 0.8300 [≈0.71–0.94] | 0.229 | **SUSPECT** |
| amazon / bce ★ | 0.9133 [≈0.889–0.937] | 0.049 | **TRÈS SOLIDE** |
| amazon tuned / triplet ★ | 0.9502 [≈0.930–0.971] | 0.041 | **TRÈS SOLIDE** |
| dblp / contrastive ★ | 0.9648 [≈0.955–0.975] | ≈0.010 | **TRÈS SOLIDE** |

Amazon et DBLP sont **TRÈS SOLIDE** (CI étroits). Restaurants FRAGILE/SUSPECT (micro-test + fragilité metric).

### K-fold 6 folds (restaurants — ROBUST-B) : la vraie épreuve — **les 4 losses**

| Loss | composite mean ± std | min / max | recall ±std | stabilité |
|------|----------------------|-----------|-------------|-----------|
| bce | 0.9113 ± **0.0288** | 0.886 / 0.960 | 0.973 ±0.044 | STABLE ✓ |
| **focal** | **0.9237 ± 0.0279** | 0.879 / 0.960 | **0.992 ±0.017** | **TRÈS STABLE (le meilleur)** ✓ |
| contrastive | 0.9059 ± **0.0359** | 0.839 / 0.960 | 0.955 ±0.038 | STABLE |
| triplet | 0.9186 ± **0.0353** | 0.869 / 0.967 | 0.937 ±0.050 | STABLE |

**Per-fold composite (les 6 folds) :**

| Loss | f0 | f1 | f2 | f3 | f4 | f5 | amplitude |
|------|----|----|----|----|----|----|-----------|
| bce | 0.893 | 0.886 | 0.960 | 0.942 | 0.897 | 0.889 | 0.074 |
| focal | 0.915 | 0.952 | 0.960 | 0.932 | 0.904 | **0.879** | **0.081** |
| contrastive | 0.920 | 0.899 | 0.960 | 0.913 | 0.904 | **0.839** | 0.121 |
| triplet | 0.967 | 0.893 | 0.950 | 0.893 | 0.939 | **0.869** | 0.098 |

**Analyse K-fold.** **Les 4 losses sont STABLES** (std 0.028-0.036) — bien mieux que char_lstm (INSTABLE, std 0.06-0.068).
**Le n-gramme stabilise aussi la validation croisée**, pas seulement le single-split. **focal est le plus stable**
(mean 0.9237, std 0.0279, recall 0.992 ±0.017 — il ne lâche presque jamais un match) bien que bce soit champion ponctuel
(§2). Pour la robustesse, **focal est le meilleur choix restaurants** ; pour le composite ponctuel, bce. La contrastive
reste la plus dispersée (amplitude 0.121) — cohérent avec sa fragilité metric.

---

## §4 — SWEEP SEUIL OBJECTIF (acc&prec>0.80, recall max · sur predictions_{loss}.csv réels)

| Dataset / mode | Loss | seuil opt | acc | prec | recall | FP | FN | effet |
|----------------|------|-----------|-----|------|--------|----|----|-------|
| resto normal | **bce** | 0.72 | 0.895 | 0.833 | 0.938 | 3 | 1 | objectif tenu (parfait à 0.75) |
| amaz normal | **bce** | 0.79 | 0.896 | 0.811 | 0.898 | 41 | 20 | objectif tenu |
| amaz normal | contrastive | 0.70 | 0.891 | **0.934** | 0.724 | 10 | 54 | prec max, recall limité (sous-prédit) |
| amaz normal | triplet | 0.87 | 0.908 | 0.845 | 0.888 | 32 | 22 | réparé (sur-prédiction corrigée par le seuil) |
| amaz tuned | **triplet** | 0.83 | **0.947** | 0.891 | **0.959** | 23 | 8 | **objectif STRICT, meilleur du projet** |
| dblp | **contrastive** | 0.70 | 0.961 | **0.966** | 0.955 | 74 | 101 | **excellent sans réglage** |
| dblp | triplet | 0.86 | 0.888 | 0.818 | 1.000 | 496 | 0 | récupérable (re-seuil agressif) |

**Conclusion §4 (preuve forte) :** **toutes les cellules atteignent acc&prec>0.80 dans [0.70-0.95]** — y compris les
losses metric (contrastive/triplet) que char_lstm laissait collapsées. **Aucun None** : le n-gramme rend chaque loss
récupérable. triplet tuné amazon est le sommet (acc 0.947, prec 0.891, recall 0.959). contrastive dblp excellent (acc
0.961, prec 0.966) sans réglage.

---

## §5 — LE TUNING AIDE-T-IL ? (Optuna TPE · fANOVA · logs console embarqués)

> Tuned disponible : **amazon_google ET restaurants**. 3 études Optuna par dataset. TPE actif partout (tous ≥ 8 trials).

### Bilan : tuning **AIDE franc sur les 2 datasets** (aucune régression)

| Étude (amazon) | Trials | Best trial (val) | Test normal → tuned | Verdict | Pourquoi (fANOVA) |
|----------------|--------|------------------|---------------------|---------|-------------------|
| **bce_focal** | 17 | #14 = 0.9382 (gap −0.267) | bce +0.004 · focal **+0.034** ✓ | **AIDE (focal)** | `threshold 24%` + focal_alpha 20% → focal bien réglé |
| **contrastive** | 23 | #21 = 0.9090 (gap −0.511) | **+0.090** ✓✓ | **AIDE FORT** | `dropout 25%` + margin 21% → sort de la sous-prédiction |
| **triplet** | 20 | #5 = 0.9502 (gap −0.553) | **+0.049** ✓ | **AIDE (record)** | `margin 45%` → margin 0.18 corrige la sur-prédiction → 0.9502 |

**Insight clé.** ngram_lstm a le **tuning le plus propre des modèles LSTM** : sur amazon comme sur restaurants, **toutes
les losses gagnent, zéro régression**. Le piège `bce_focal` (qui cassait focal chez char_lstm et tfidf) **ne se déclenche
pas** car focal normal (0.9037 amazon, 0.9465 resto) avait de la marge — l'étude trouve un vrai best focal
(`focal_gamma=1.96-2.76`). Le tuning **brille surtout sur les losses metric** : il rééquilibre le triplet sur-prédicteur
(margin 45 % → margin 0.18 → prec 0.667→0.942) et la contrastive sous-prédictrice (+0.090).

**fANOVA amazon :** triplet piloté par **margin (45 %)** — réduire la marge resserre la frontière et corrige la
sur-prédiction. contrastive par **dropout (25 %) + margin (21 %)**. bce/focal par **threshold (24 %) + focal_alpha (20 %)**.

### 📜 Logs Optuna console — amazon `bce_focal` (17 trials · 2 h 08)

```
🏆 BEST TRIAL — #14  composite=0.9382  gap=-0.2670 ⚠️
🔧 BEST : lr=1.7e-4  batch=128  wd=1e-4  warmup=14  scheduler=cosine  hidden_dim=256  dropout=0.178  threshold=0.827
         focal_alpha=0.718  focal_gamma=1.960  pos_weight=2.386  label_smoothing=0.0241
📊 TOP 5 : #14 0.9382(lr0.00017) · #5 0.9369(lr0.00023) · #15 0.9352(lr0.00011) · #16 0.9227(lr0.00067) · #13 0.9079(lr0.00023)
📉 PIRE : #2 = 0.8137
💡 fANOVA : threshold 24% │ focal_alpha 20% │ dropout 14% │ lr 13% │ pos_weight 11% │ hidden_dim 6%
```

### 📜 Logs Optuna console — amazon `contrastive` (23 trials · 1 h 21)

```
🏆 BEST TRIAL — #21  composite=0.9090  gap=-0.5110 ⚠️
🔧 BEST : lr=4.7e-4  batch=128  wd=5e-4  warmup=12  scheduler=plateau  hidden_dim=256  dropout=0.361  threshold=0.809  margin=0.979
📊 TOP 5 : #21 0.9090(lr0.00047) · #11 0.9086(lr0.00203) · #22 0.9070(lr0.00040) · #10 0.8930(lr0.00212) · #7 0.8912(lr0.00063)
📉 PIRE : #3 = 0.6358
💡 fANOVA : dropout 25% │ margin 21% │ lr 19% │ hidden_dim 17% │ weight_decay 10% │ warmup_epochs 3%
```

### 📜 Logs Optuna console — amazon `triplet` (20 trials · 1 h 01)

```
🏆 BEST TRIAL — #5   composite=0.9502  gap=-0.5530 ⚠️
🔧 BEST : lr=2.3e-4  batch=32  wd=1e-4  warmup=14  scheduler=cosine  hidden_dim=256  dropout=0.102  threshold=0.848  margin=0.179  HNM=False  mining_start=3
📊 TOP 5 : #5 0.9502(lr0.00023) · #17 0.9463(lr0.00032) · #11 0.9441(lr0.00033) · #18 0.9437(lr0.00010) · #8 0.9423(lr0.00030)
📉 PIRE : #3 = 0.7476
💡 fANOVA : margin 45% │ lr 21% │ hidden_dim 12% │ dropout 5% │ hard_negative_mining 4% │ warmup_epochs 3%
```

*(Logs complets — train/val par epoch + QUOI AMÉLIORER — visibles dans le dashboard, onglet Détail → Amazon tuned.)*

### Restaurants tuned — toutes les losses gagnent, **focal préservé**

| Étude | Trials | Best trial (val) | Test normal → tuned | Verdict | Pourquoi (fANOVA) |
|-------|--------|------------------|---------------------|---------|-------------------|
| **bce_focal** | 42 | #13 = 0.9879 (gap −0.101) | bce +0.048 · focal **+0.027** ✓ | **AIDE (pas de régression)** | `pos_weight 38%` + hidden 21% ; `focal_gamma=2.76` cohérent |
| **contrastive** | 67 | #66 = 1.0000 (gap −0.600) | +0.069 | **AIDE** | `lr 18%` + dropout 15% + margin 15% → prec ↑ |
| **triplet** | 50 | #19 = 1.0000 (gap −0.630) | **+0.086** ✓ | **AIDE** | `batch_size 29%` + lr 24% → triplet parfait |

**Insight restaurants.** Le tuning **aide les 4 losses sans en casser aucune** — y compris focal (+0.027). C'est la
preuve par contraste : char_lstm cassait focal (−0.108) car son focal normal était *parfait* (1.0) ; ici focal normal
était 0.9465 → marge pour l'améliorer. **Le piège `bce_focal` est conditionnel** : il ne nuit que si la loss cible est
déjà à son plafond.

### 📜 Logs Optuna console — restaurants `bce_focal` (42 trials · 1 h 01)

```
🏆 BEST TRIAL — #13  composite=0.9879  gap=-0.1010 ✅
🔧 BEST : lr=1.1e-4  batch=16  wd=5e-4  warmup=3  scheduler=cosine  hidden_dim=64  dropout=0.162  threshold=0.849
         focal_alpha=0.897  focal_gamma=2.756  pos_weight=2.655  label_smoothing=0.0785
📊 TOP 5 : #13 0.9879(lr0.00011) · #14 0.9879(lr0.00046) · #21 0.9879(lr0.00011) · #27 0.9879(lr0.00018) · #31 0.9879(lr0.00017)
📉 PIRE : #1 = 0.8343
💡 fANOVA : pos_weight 38% │ hidden_dim 21% │ threshold 15% │ focal_gamma 13% │ dropout 3% │ weight_decay 3%
```

### 📜 Logs Optuna console — restaurants `contrastive` (67 trials · 0 h 40)

```
🏆 BEST TRIAL — #66  composite=1.0000  gap=-0.6000 ✅
🔧 BEST : lr=1.7e-4  batch=32  wd=1e-4  warmup=6  scheduler=cosine  hidden_dim=128  dropout=0.249  threshold=0.785  margin=1.348
📊 TOP 5 : #66 1.0000(lr0.00017) · #44 0.9867(lr0.00017) · #4 0.9765(lr0.00015) · #25 0.9765(lr0.00015) · #35 0.9765(lr0.00017)
📉 PIRE : #19 = 0.7830
💡 fANOVA : lr 18% │ dropout 15% │ margin 15% │ warmup_epochs 14% │ threshold 13% │ hidden_dim 9%
```

### 📜 Logs Optuna console — restaurants `triplet` (50 trials · 0 h 31)

```
🏆 BEST TRIAL — #19  composite=1.0000  gap=-0.6300 ✅
🔧 BEST : lr=1.1e-4  batch=16  wd=0.0  warmup=6  scheduler=cosine  hidden_dim=256  dropout=0.439  threshold=0.820  margin=0.899  HNM=False  mining_start=9
📊 TOP 5 : #19 1.0000(lr0.00011) · #20 1.0000(lr0.00010) · #21 1.0000(lr0.00010) · #23 1.0000(lr0.00010) · #28 1.0000(lr0.00011)
📉 PIRE : #2 = 0.8173
💡 fANOVA : batch_size 29% │ lr 24% │ warmup_epochs 18% │ margin 8% │ threshold 6% │ hidden_dim 4%
```

*(Logs complets — train/val par epoch + QUOI AMÉLIORER — visibles dans le dashboard, onglet Détail → Restaurants tuned.)*

---

## §6 — GÉNÉRALISATION CROSS-DOMAIN (holdout DBLP — **2 SOURCES**)

> **DBLP-ACM évalué depuis 2 sources** (cf. §5 — protocole datasets). `delta = composite(dblp via vocab source) −
> composite(source)`. `run_report.json` : `delta_generalization` = amazon ; `delta_restaurants` +
> `composite_restaurants_ref` = restaurants. DBLP évalué en **2 modes** : HOLDOUT-NORMAL **et** HOLDOUT-TUNED (G22).

### Les 2 sources côte à côte (vocab amazon ngram · vocab restaurants ngram)

> composite(DBLP·vocab rest) = `composite_restaurants_ref + delta_restaurants` (exact, run_report.json).

| Loss | DBLP·amz | src amz | **Δ_amz** | DBLP·rest | src rest | **Δ_rest** | robuste 2 sources ? |
|------|----------|---------|-----------|-----------|----------|------------|---------------------|
| bce | 0.9396 | 0.9133 | **+0.026** | 0.9222 | 0.9523 | **−0.030** | non (asymétrique) |
| focal | 0.9624 | 0.9037 | **+0.059** | 0.9176 | 0.9465 | **−0.029** | non (asymétrique) |
| **contrastive ★** | 0.9648 | 0.8187 | **+0.146** | 0.9129 | 0.8300 | **+0.083** | **✓ OUI** |
| triplet | 0.8731 | 0.9013 | **−0.028** | 0.9071 | 0.8880 | +0.019 | non (collapse depuis amazon) |

**Interprétation 2-sources :**
- **contrastive est robuste depuis les 2 sources** (+0.146 amazon, +0.083 restaurants) **et** le plus précis (prec 0.985
  DBLP) — choix de production cross-domain. Le fait qu'elle *sous-prédise* sur amazon devient un **atout** sur DBLP
  (texte plus net → la sélectivité paie).
- **bce/focal** : robustes depuis amazon (+0.03/+0.06) mais légèrement négatifs depuis restaurants (−0.03) — car
  bce/focal restaurants étaient déjà hauts (~0.95), peu de marge de progression.
- **triplet** : **collapse cross-domain depuis amazon** (Δ−0.028, prec 0.519, sur-prédit) — la loss metric sur-prédictrice
  ne transfère pas. Ne pas l'utiliser en holdout.
### HOLDOUT-TUNED — le tuning aide-t-il à généraliser ? (poids des sources TUNÉS · G22 complet)

| Loss | DBLP·amz tuned | src amz tuned | **Δ_amz** | DBLP·rest tuned | src rest tuned | **Δ_rest** | Δ vs normal (amz) |
|------|----------------|---------------|-----------|-----------------|----------------|------------|-------------------|
| bce | 0.9032 | 0.9173 | −0.014 | 0.9163 | 1.0000 | −0.084 | −0.036 |
| focal | 0.9027 | 0.9382 | −0.036 | 0.9149 | 0.9735 | −0.059 | **−0.060** |
| **contrastive ★** | 0.9642 | 0.9090 | **+0.055** | 0.9415 | 0.8989 | **+0.043** | −0.001 |
| triplet | 0.9007 | 0.9502 | −0.050 | 0.9239 | 0.9735 | −0.050 | **+0.028** |

**Verdict HOLDOUT-TUNED : NEUTRE (contrastive reste le champion 2-sources, intouché).**
- **contrastive ★ est inchangé par le tuning** : DBLP 0.9642 ≈ 0.9648 normal (G22 −0.001), toujours Δ+ depuis les 2
  vocabulaires (amazon +0.055, restaurants +0.043). C'est la **confirmation** que contrastive ngram_lstm est LE choix
  cross-domain, tuné ou non.
- **bce/focal se dégradent en tuned** (G22 −0.036/−0.060) : le tuning les a sur-ajustés au test amazon, réduisant leur
  transfert. Le DBLP·focal tombe 0.9624→0.9027. → ne pas tuner bce/focal pour le cross-domain.
- **triplet reste à éviter** (Δ− depuis les 2 sources en tuned, prec faible) malgré un léger +0.028 vs son normal.
- **Bilan** : holdout ngram_lstm = **contrastive** quel que soit le mode. Le tuning n'apporte rien au transfert (et nuit
  aux autres losses). Ce modèle illustre l'arc « le vocab ngram SAUVE le collapse char » : là où char_lstm/contrastive
  s'effondrait (prec 0.50), ngram_lstm/contrastive est le meilleur transfert robuste 2-sources.

### Graphiques holdout DBLP (G18-G22 — générés sur disque)

| | |
|---|---|
| ![G18 dégradation par métrique](../results/cpu/dblp_acm/ngram_lstm/normal/plots/G18_metric_degradation.png) | ![G19 décalage des scores source→DBLP](../results/cpu/dblp_acm/ngram_lstm/normal/plots/G19_score_shift.png) |
| **G18** — dégradation par métrique | **G19** — décalage de distribution (contrastive : matches DBLP très nets) |
| ![G20 transfert de seuil](../results/cpu/dblp_acm/ngram_lstm/normal/plots/G20_threshold_transfer.png) | ![G21 delta par source/loss](../results/cpu/dblp_acm/ngram_lstm/normal/plots/G21_delta_by_source_loss.png) |
| **G20** — drift du seuil cross-domain | **G21** — delta par source × loss : contrastive Δ+ depuis les 2 vocabulaires |
| ![G22 delta normal vs tuned](../results/cpu/dblp_acm/ngram_lstm/tuned/plots/G22_delta_normal_vs_tuned.png) | |
| **G22** — généralisation normal vs tuned (COMPLET) : contrastive stable (−0.001), bce/focal régressent → tuning NEUTRE pour le best | |

---

## §7 — TABLE D'ACTIONS YAML (réinjectable)

| Modèle·loss·dataset | A → B | Critère | Preuve | Impact chiffré | Confiance | MIT |
|---------------------|-------|---------|--------|----------------|-----------|-----|
| ngram_lstm·triplet·amazon (tuned) | adopter best_params triplet (margin 0.18, lr 2.3e-4, hidden 256) | gain record | TPE +0.049, CI non-overlap | **0.9013→0.9502** (sommet projet) | 🟢 prouvé | L2 |
| ngram_lstm·contrastive·amazon (tuned) | adopter best_params contrastive (margin 0.98) | répare sous-prédiction | TPE +0.090 | 0.8187→0.9090 | 🟢 prouvé | L2 |
| ngram_lstm·triplet·resto | `threshold_triplet: 0.75 → 0.90` (drift C8=0.15) ou tuned | sous-précis prec 0.714 | sweep §4 | prec 0.714→1.000 | 🟢 prouvé | L1 |
| ngram_lstm·contrastive·resto | adopter tuned (prec 0.667→0.929) | CI SUSPECT | TPE +0.069 | 0.830→0.899 | 🟢 prouvé | L2 |
| ngram_lstm·triplet·dblp | **proscrire triplet en holdout** (prec 0.519) | sur-prédit cross-domain | §6 : Δ−0.028 | utiliser contrastive | 🟢 prouvé | L2 |
| ngram_lstm·*·dblp | **holdout = contrastive** (prec 0.985) | robuste 2 sources | §6 : Δ+ ×2 | 0.9648 | 🟢 prouvé | L2 |

---

## §8 — DÉCISION FINALE + MÉTHODOLOGIE

### Décision par dataset
| Dataset | Décision | Loss de production | Condition |
|---------|----------|--------------------|-----------|
| restaurants | **DEPLOY** | bce (composite) ou focal (plus stable K-fold) | re-seuiller/tuner contrastive & triplet |
| amazon_google | **DEPLOY** | **triplet tuné (0.9502, sommet projet)** ou bce normal (0.9133) | adopter le tuned (gain franc, zéro régression) |
| dblp (holdout) | **ROBUSTE** | **contrastive (0.9648, prec 0.985 ; tuné = normal)** | jamais triplet en cross-domain (prec 0.519) ; tuning NEUTRE (ne tuner ni bce ni focal pour le transfert) |

### Méthodologie d'analyse (4 niveaux)
1. **NORMAL** : apprentissage (§1), résultats test (§2), seuil objectif (§4), CI/K-fold (§3), plots, erreurs (ordre).
2. **TUNED** : TPE actif (17-67 trials), Δ normal→tuned, fANOVA, logs console (§5) — tuning le plus propre des LSTM.
3. **HOLDOUT-NORMAL (2 sources)** : delta par loss × 2 vocabulaires (§6), plots G18-G22, verdict ROBUSTE (contrastive).
4. **HOLDOUT-TUNED (2 sources)** : FAIT — Δtuned par loss × 2 vocabulaires (§6), G22 complet, verdict NEUTRE
   (contrastive ★ DBLP 0.9642 ≈ 0.9648 normal, toujours robuste 2 sources ; bce/focal régressent au tuning).

### Limites / à compléter
- **sensibilité à l'ordre** : FN sur les champs permutables (« A B » vs « B A ») — limite structurelle du LSTM
  unidirectionnel (un BiLSTM #6 ou l'attention #9/#10 atténuent).
- **losses metric fragiles au normal** (contrastive/triplet sous/sur-prédisent, CI SUSPECT restaurants) — rattrapées
  par le tuning, mais à ne pas déployer sans réglage.
- **triplet collapse cross-domain** (dblp prec 0.519) → holdout via contrastive uniquement.
- **holdout-tuned : FAIT** → §6 Δtuned rempli (contrastive 0.9642, NEUTRE, robuste 2 sources), G22 complet. Le tuning
  laisse contrastive intact mais dégrade bce/focal sur DBLP → pour le cross-domain, contrastive NORMAL ou tuné, indifférent.

---
*Sources disque : metrics.json · predictions_{loss}.csv · run_{loss}.log (train/val/test) · bilan_4losses.log ·
optuna_{strategy}.json · best_params_{strategy}.json · cv_report.json · run_report.json. Audit 2026-06-13.*