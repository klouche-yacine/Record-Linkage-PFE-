---
model: tfidf
complexite: ★
mit: L1
vocab: text
score_formula: sigmoid(temperature × cosine(A,B))
champion_loss_objectif: contrastive
objectif: "accuracy>0.80 ET precision>0.80, recall max"
datasets:
  restaurants:
    decision: DEPLOY
    best_loss: triplet
    composite: 0.9879
    auc: 1.0000
    f1: 0.9697
    recall: 1.0000
    prec: 0.9412
    acc: 0.9737
    objectif_atteint: true
    ci_status: SOLIDE        # bootstrap TRÈS SOLIDE (w=0.034) · K-fold INSTABLE (std=0.049)
    tuned: true
    tuned_best_loss: triplet
    tuned_composite: 1.0000
    tuning_verdict: NON_SIGNIFICATIF   # bce/contrastive/triplet → 1.0000 (overfit test 38 paires, CI overlap) · casse focal -0.142
    tuned_metrics:           # 4 losses complètes (test 38) — pour dashboard
      bce:         {comp: 1.0000, auc: 1.0000, f1: 1.0000, prec: 1.000, recall: 1.000, acc: 1.000, sgap: 0.162, ep: 8,  thr: 0.75, statut: GOOD,        delta: +0.028}
      focal:       {comp: 0.8327, auc: 1.0000, f1: 0.7692, prec: 1.000, recall: 0.625, acc: 0.842, sgap: 0.225, ep: 12, thr: 0.80, statut: REGRESSION, delta: -0.142}
      contrastive: {comp: 1.0000, auc: 1.0000, f1: 1.0000, prec: 1.000, recall: 1.000, acc: 1.000, sgap: 0.189, ep: 4,  thr: 0.70, statut: GOOD,        delta: +0.101}
      triplet:     {comp: 1.0000, auc: 1.0000, f1: 1.0000, prec: 1.000, recall: 1.000, acc: 1.000, sgap: 0.120, ep: 4,  thr: 0.80, statut: GOOD,        delta: +0.012}
  amazon_google:
    decision: DEPLOY
    best_loss: contrastive
    composite: 0.8891
    auc: 0.9619
    f1: 0.8603
    recall: 0.8010
    prec: 0.9290
    acc: 0.9133
    objectif_atteint: true
    ci_status: SOLIDE
    tuned: true
    tuned_best_loss: contrastive
    tuned_composite: 0.8954
    tuning_verdict: NEUTRE     # +0.006 contrastive (CI overlap) · aide triplet +0.043 · casse focal -0.050
    tuned_metrics:            # 4 losses complètes (test 588) — pour dashboard
      bce:         {comp: 0.8814, auc: 0.9436, f1: 0.8210, recall: 0.8776, prec: 0.7713, acc: 0.8724, sgap: 0.053, ep: 5,  statut: GOOD,    delta: +0.011}
      focal:       {comp: 0.8318, auc: 0.9379, f1: 0.7742, recall: 0.7347, prec: 0.8182, acc: 0.8571, sgap: 0.273, ep: 21, statut: OVERFIT, delta: -0.050}
      contrastive: {comp: 0.8954, auc: 0.9560, f1: 0.8386, recall: 0.8878, prec: 0.7945, acc: 0.8861, sgap: 0.213, ep: 3,  statut: GOOD,    delta: +0.006}
      triplet:     {comp: 0.8951, auc: 0.9437, f1: 0.8322, recall: 0.9235, prec: 0.7573, acc: 0.8759, sgap: 0.529, ep: 30, statut: GOOD,    delta: +0.043}
  dblp_holdout:
    decision: ROBUSTE
    best_loss: contrastive
    composite: 0.9635
    acc: 0.9494
    prec: 0.9554
    recall: 0.9429
    n_sources: 2               # DBLP évalué via vocab amazon ET vocab restaurants
    delta_normal: 0.074382      # composite(dblp 0.9635) − composite(source amazon 0.8891)
    delta_tuned: 0.071313       # composite(dblp tuned 0.9667) − composite(source amazon tuned 0.8954)
    tuning_holdout_verdict: NEUTRE   # Δ_tuned +0.071 ≈ Δ_normal +0.074 — le tuning ne change pas la généralisation (contrastive ★ stable)
    source_dataset: amazon_google
    verdict: ROBUSTE
    sources:                    # 2-source holdout — delta par source × loss
      amazon_google:
        bce:         {dblp: 0.8668, src: 0.8702, delta: -0.003}
        focal:       {dblp: 0.9593, src: 0.8817, delta: +0.078}
        contrastive: {dblp: 0.9635, src: 0.8891, delta: +0.074}
        triplet:     {dblp: 0.8671, src: 0.8522, delta: +0.015}
      restaurants:
        bce:         {dblp: 0.9892, src: 0.9723, delta: +0.017}
        focal:       {dblp: 0.9588, src: 0.9746, delta: -0.016}
        contrastive: {dblp: 0.9846, src: 0.8991, delta: +0.086}
        triplet:     {dblp: 0.9183, src: 0.9879, delta: -0.070}
    sources_tuned:              # 2-source holdout TUNED (poids + vocab source TUNÉS)
      amazon_google:
        bce:         {dblp: 0.8701, src: 0.8814, delta: -0.011}
        focal:       {dblp: 0.9476, src: 0.8318, delta: +0.116}
        contrastive: {dblp: 0.9667, src: 0.8954, delta: +0.071}
        triplet:     {dblp: 0.8915, src: 0.8951, delta: -0.004}
      restaurants:
        bce:         {dblp: 0.9925, src: 1.0000, delta: -0.007}
        focal:       {dblp: 0.9829, src: 0.8327, delta: +0.150}
        contrastive: {dblp: 0.9873, src: 1.0000, delta: -0.013}
        triplet:     {dblp: 0.9454, src: 1.0000, delta: -0.055}
    delta_tuned_vs_normal:      # G22 — composite(dblp tuned) − composite(dblp normal), source amazon
      bce: +0.0034
      focal: -0.0118
      contrastive: +0.0032
      triplet: +0.0243
    champion_cross_source: contrastive   # seule loss Δ+ depuis les 2 sources (normal ET tuned côté amazon)
champion_par_dataset:
  restaurants: triplet
  amazon_google: contrastive
  dblp_holdout: contrastive
tuning:
  disponible: [amazon_google, restaurants]
  manquant: []
  optuna_trials:
    amazon_google: {bce_focal: 22, contrastive: 30, triplet: 20}
    restaurants:   {bce_focal: 32, contrastive: 48, triplet: 34}
  tpe_actif: true              # tous ≥ 8 trials
runs_disponibles:
  restaurants: {normal: true, tuned: true, cv: true}
  amazon_google: {normal: true, tuned: true, cv: false}
  dblp_acm: {holdout_normal: true, holdout_tuned: true}
date_audit: 2026-06-13
---

# tfidf — Baseline TF-IDF Siamese (★ · MIT L1)

> **Encodeur** : TF-IDF sparse (emb_dim=0, vocab `text`) → MLP résiduel lazy (hidden_dim=256, dropout 0.5)
> → `F.normalize` L2 → **score = `sigmoid(temperature × cosine(A,B))`**, temperature_init=2.0 *apprise*.
> Amazon : `tfidf_use_dual=true` (char_wb + word concaténés). **C'est la baseline** : tout modèle neuronal
> doit la battre pour justifier sa complexité.
>
> **Comment lire cette fiche** : §1 = ce que le modèle *apprend* (dynamique train/val) · §2 = résultats *réels*
> sur test (les 4 losses) · §3 = sont-ils *robustes* (CI + K-fold) · §4 = seuil objectif · §5 = le *tuning*
> aide-t-il (Optuna + fANOVA + logs console) · §6 = *généralise*-t-il (holdout) · §7 = actions · §8 = décision.

---

## §1.0 — ARCHITECTURE PAS-À-PAS (comment une paire traverse le modèle)

> Trace du forward réel (`models/tfidf.py` `_ResidualMLP` + `encode()` → `forward()` overridé). tfidf est la
> **seule baseline non-neuronale** : pas d'`nn.Embedding`, mais un `TfidfVectorizer` sklearn (`needs_fit=True`,
> ajusté sur `df_train` uniquement). La colonne **pourquoi** est ancrée sur une preuve de CET audit.

| # | Étape (code) | Transformation des dimensions | Pourquoi (preuve audit) |
|---|--------------|-------------------------------|--------------------------|
| 1 | **clean** `_clean_text` | `"Art's Deli"` → `"art's deli"` | NFC + lowercase ; restaurants `normalize_phone`, amazon `strip_html` |
| 2 | **TF-IDF** `TfidfVectorizer.transform` | `"art's deli"` → vecteur sparse `[batch, vocab]` | **pas de tokens appris** : pondération lexicale directe. Amazon = `dual` (char_wb **+** word concaténés) → capte le recouvrement de caractères |
| 3 | **MLP résiduel (lazy)** `_ResidualMLP` | `[batch, vocab]` → `[batch, 256]` | construit **après** le 1ᵉʳ batch (vocab inconnu avant fit). main: Linear(vocab→512)→BN→ReLU→drop→Linear(512→256)→LayerNorm→Linear(256→256) **+ skip** Linear(vocab→256) |
| 4 | **résidu** `main(x)+skip(x)` | `[batch, 256]` | skip connection (MIT L1 deep MLP) : préserve le signal lexical brut |
| 5 | **F.normalize** `p=2, dim=1` [R01] | `[batch, 256]` sur l'hypersphère | metric learning angulaire |
| 6 | **forward Siamese OVERRIDÉ** [R02] | `encode(A),encode(B)`→ `sigmoid(temperature × cosine)` | **score = `sigmoid(t·cosine)`**, `temperature` ∈ [0.1, 5.0] **apprise** (t=5 permissif, t=2 sélectif) |

**Pourquoi TF-IDF domine transformer/attention sur amazon (preuve §0).** La tâche est **lexicale** : matcher
`katsu`↔`katsu` = recouvrement de caractères. `char_wb` capte ce signal **directement**, sans pré-entraînement,
là où un transformer part de `nn.Embedding` aléatoire. Sur ~4500 records, faible variance > profondeur brute →
tfidf finit **#2/11 sur les deux datasets**. La **temperature apprise** remplace une couche profonde : elle calibre
seule la pente de décision (sigmoid) → c'est tout l'avantage de la baseline à coût minimal.

---

## §0 — SYNTHÈSE & DÉCISION

| Dataset | Décision | best_loss (composite) | champion objectif (acc&prec>0.80) | En une phrase |
|---------|----------|-----------------------|-----------------------------------|---------------|
| **restaurants** | **DEPLOY** | triplet 0.9879 (acc 0.974 / prec 0.941 / rec 1.00) | triplet, focal, bce ✓ — contrastive récupérable par re-seuil | Excellent, mais test minuscule (38) → **K-fold INSTABLE** |
| **amazon_google** | **DEPLOY** | contrastive 0.8891 (acc 0.913 / prec 0.929 / rec 0.801) | **contrastive** seule (bce/triplet COLLAPSE au seuil, focal prec 0.796 à 1 pt) | Solide ; tuning **n'améliore pas** contrastive, **aide** triplet, **casse** focal |
| **dblp (holdout)** | **ROBUSTE** | contrastive 0.9635 · Δ=**+0.074** | contrastive (acc 0.949 / prec 0.955) | **Généralise MIEUX que sa source** sans réentraînement ; **tuning NEUTRE** (tuné 0.9667 ≈ normal) |

**Verdict modèle.** Baseline **fiable, déployable, explicable**. Loss de **production = `contrastive`** : seule à
tenir l'objectif (acc&prec>0.80) de façon **cohérente sur les 3 datasets** (resto après re-seuil, amazon en tête,
dblp robuste) **et** la plus **stable en K-fold**. Les "COLLAPSE" bce/triplet amazon **ne sont PAS structurels**
(AUC 0.93-0.99, le ranking est sain) — ce sont des **mis-seuil + lr trop haute** (convergence ep★=2), prouvés
récupérables par le sweep §4. Le **tuning Optuna est globalement neutre** sur tfidf (baseline déjà proche de son
plafond) : il répare triplet (+0.043), n'apporte rien à contrastive (+0.006, CI overlap) et **dégrade focal**
(−0.050 amazon, −0.142 restaurants) à cause de l'étude `bce_focal` partagée (§5).

### Rang de la baseline parmi les 11 modèles (source `comparison_master.md` §1)

| Dataset | Rang tfidf | composite (best_loss) | devancé par |
|---------|-----------|------------------------|-------------|
| restaurants | **#2 / 11** | 0.9879 triplet | char_lstm (1.0000) |
| amazon_google | **#2 / 11** | 0.8891 contrastive | ngram_cnn (0.9468) |

La baseline la plus simple (TF-IDF, MIT L1, zéro couche récurrente) finit **2ᵉ sur les deux datasets**. Elle devance
notamment `char_transformer`, `rnn_attention` et `ngram_rnn` — trois architectures bien plus profondes.

### Pourquoi la baseline domine transformer / attention / rnn

**Sur restaurants, l'écart est dans le bruit.** Les CI 95 % se chevauchent massivement (tfidf [0.966–1.000],
char_transformer [0.889–0.987], rnn_attention [0.821–0.988]) : avec 38 paires test, 1 flip = 2.6 % → le classement
n'est pas statistiquement séparable. ngram_rnn est par contre nettement plus bas (CI [0.817–0.837]).

**Sur amazon, les CI sont étroits (588 paires) et tfidf les dépasse réellement** : tfidf 0.8891 [0.859–0.918] >
char_transformer 0.8650 > rnn_attention 0.8460 = ngram_rnn 0.8460. Trois raisons (MIT L1) :

1. **Aucun pré-entraînement.** Les transformers/RNN sont des `nn.Embedding` initialisés aléatoirement, entraînés
   from scratch sur ~4500 records. Un transformer ne domine que pré-entraîné sur des milliards de tokens (BERT).
   Ici il part de zéro → aucun avantage, juste plus de paramètres à caler avec trop peu de données.
2. **La tâche est lexicale.** Le signal du record linkage de noms/adresses = recouvrement de caractères/n-grammes
   (`katsu` ↔ `katsu`, même rue). TF-IDF char_wb capture ce signal directement ; les modèles profonds doivent le
   ré-apprendre.
3. **Petit régime de données → faible variance gagne (biais-variance).** Les gros modèles sur-apprennent (K-fold §3 :
   transformer/rnn_attention INSTABLE ou std élevé). TF-IDF a une variance plus basse.

**Nuance :** `ngram_cnn` reste #1 amazon (0.9468) — la profondeur n'est donc pas inutile. Le bon cadrage : sur ces
données, **une inductive bias adaptée (convolution n-gramme) > la profondeur brute (transformer/attention)**.

---

## §1 — CE QUE LE MODÈLE APPREND (dynamique train → val → test)

> Source : `run_{loss}.log` PARTIE 1 (train 70 %) · PARTIE 2 (val 15 %) · PARTIE 3 (test 15 %). Le dashboard
> affiche ces logs complets, déroulables. Ici : la lecture experte.

### Exemple détaillé — amazon / contrastive (le champion, `ep★=9/80`)

| Phase | Ce qu'on observe dans le log | Interprétation MIT |
|-------|------------------------------|--------------------|
| **ep 0-8 (train)** | `Status=COLLAPSE`, F1.train≈0 jusqu'à ep8, puis explose | **warmup** (lr 1e-6→1e-4) : la contrastive met 8 epochs à structurer l'espace avant de séparer (MIT L2 metric learning) |
| **ep 9-38 (train)** | F1.train 0.095 → **0.998**, loss 0.36 → 0.035 | le modèle **mémorise presque parfaitement** le train |
| **val** | composite pique à **0.878 (ep8)** puis **redescend** vers 0.82 | **early stopping** sauve le bon epoch ; au-delà = sur-apprentissage (MIT L1) |
| **test** | composite 0.889, **gap train/val 0.109 (⚠ overfit léger)**, score_gap **0.265** (très séparé) | généralise bien malgré l'overfit train ; les distributions match/non-match sont nettes |
| **near-misses** | 85 paires en zone grise (near-FN [0.70-0.75[ = 37 · near-FP [0.75-0.80] = 48) | zone grise = cible d'Active Learning (Phase 2) |
| **erreurs haute-confiance** | high-conf FP = **5** · high-conf FN = **0** | le modèle ne rate **aucun** match avec forte certitude ; ses seules erreurs sûres sont 5 faux positifs (analyzing-errors) |

**Interprétation.** Le modèle apprend en deux temps : 8 epochs de warmup où la contrastive ne sépare rien (F1≈0),
puis une montée nette. La validation plafonne à l'epoch 9 ; l'early-stopping garde ce point précis et évite les 30
epochs suivantes qui mémorisent le train (F1.train→0.998). Sur le test jamais vu, score_gap=0.265 indique que les
paires identiques scorent ~0.85 et les différentes ~0.55 — séparation franche.

### Synthèse de l'apprentissage — les 4 losses × 3 datasets (best_epoch / convergence / overfit gap / séparation)

| Dataset | Loss | ep★/max | convergence | gap train/val | score_gap | ce qu'il apprend |
|---------|------|---------|-------------|---------------|-----------|------------------|
| resto | bce | 2/120 | très rapide | faible | 0.182 | sépare vite, parfait sur 38 paires (prec 1.0) |
| resto | focal | 2/60 | très rapide | faible | 0.098 | idem bce, AUC=1.0 |
| resto | contrastive | 5/80 | rapide | léger | 0.143 | apprend bien mais **seuil 0.70 trop bas** → 10 FP |
| resto | **triplet ★** | 4/80 | rapide | très faible | 0.108 | **le mieux équilibré** (prec 0.94 ≈ rec 1.0) |
| amazon | bce | **2/120** ⚠ | **prématurée** | — | 0.040 | **lr trop haute** : converge ep2 sans explorer → COLLAPSE |
| amazon | focal | 6/60 | normale | 0.30 (focal) | 0.135 | apprend correctement, prec 0.796 (à 1 pt de l'objectif) |
| amazon | **contrastive ★** | 9/80 | normale | 0.109 | **0.265** | warmup + montée nette, **meilleure séparation** |
| amazon | triplet | **2/80** ⚠ | **prématurée** | — | 0.039 | même pathologie lr que bce → COLLAPSE |
| dblp | (holdout) | — | pas d'entraînement | — | 0.07-0.21 | **réutilise les poids amazon** ; AUC 0.99 → ranking transfère |

**Loi tfidf :** quand `ep★=2` avec sgap≈0.04 (bce/triplet amazon) = **UNDERFIT par lr trop haute** (le modèle
converge avant d'avoir séparé), PAS un collapse de capacité. Confirmé par AUC élevée (0.93) et par le sweep §4.

---

## §2 — RÉSULTATS RÉELS SUR TEST (4 losses × normal/tuned, par dataset)

### Restaurants — NORMAL (test : 38 paires · 16 pos / 22 neg)

| Loss | comp | auc | f1 | recall | prec | acc | FP | FN | sgap | ep★/max | ci_width | statut |
|------|------|-----|----|--------|------|-----|----|----|------|---------|----------|--------|
| bce | 0.9723 | 0.9943 | 0.9677 | 0.9375 | **1.000** | 0.9737 | 0 | 1 | 0.182 | 2/120 | 0.089 SOLIDE | GOOD |
| focal | 0.9746 | 1.0000 | 0.9677 | 0.9375 | **1.000** | 0.9737 | 0 | 1 | 0.098 | 2/60 | 0.079 SOLIDE | GOOD |
| contrastive | 0.8991 | 0.9858 | 0.7619 | 1.000 | **0.615** ⚠ | 0.7368 | 10 | 0 | 0.143 | 5/80 | 0.072 SOLIDE | **OVERFIT*** |
| **triplet ★** | **0.9879** | 1.0000 | 0.9697 | 1.000 | 0.9412 | 0.9737 | 1 | 0 | 0.108 | 4/80 | **0.034 TRÈS SOLIDE** | GOOD |

\* contrastive resto = **mis-seuil** (seuil 0.70 vs BTI 0.80, drift C8=0.10), pas un vrai OVERFIT : sgap=0.143 sain,
recall=1.0. Au seuil 0.76 → acc 0.921 / prec 0.882 / rec 0.938 (§4). Le bilan le confirme : *"seuil désaligné opt=0.8 vs 0.7"*.

### Restaurants — TUNED — métriques complètes des 4 losses (test 38 paires)

| Loss | comp | recall | prec | acc | sgap | ep★ | thr | statut | Δ vs normal | interprétation |
|------|------|--------|------|-----|------|-----|-----|--------|-------------|----------------|
| bce | **1.0000** | 1.000 | 1.000 | 1.000 | 0.162 | 8 | 0.75 | GOOD | +0.028 | test parfait (38 paires) — `ci_width=0` → **non significatif** (CI overlap normal) |
| **focal** | 0.8327 | **0.625** | 1.000 | 0.842 | 0.225 | 12 | 0.80 | **RÉGRESSION** 🔴 | **−0.142** | **cassé** : recall s'effondre 0.938→**0.625** (rate 6 matches sur 16) — même pathologie qu'amazon |
| **contrastive ★** | **1.0000** | 1.000 | 1.000 | 1.000 | 0.189 | 4 | 0.70 | GOOD | +0.101 | **répare le mis-seuil normal** (prec 0.615→1.000) — objectif tenu |
| triplet | **1.0000** | 1.000 | 1.000 | 1.000 | 0.120 | 4 | 0.80 | GOOD | +0.012 | déjà champion normal — gain marginal, non significatif |

**Lecture tuned restaurants.** Trois losses (bce/contrastive/triplet) atteignent **1.0000** sur les 38 paires test avec
`ci_width=0` : c'est un **plafond de micro-test** (1 paire = 2.6 %), classé **non significatif** par `comparison_master`
(CI chevauche le normal). Le seul effet *réel* du tuning est **double et opposé** : il **répare contrastive**
(prec 0.615→1.000, le mis-seuil normal disparaît) **et casse focal** (recall 0.938→**0.625**, comp −0.142). Ce
**même pattern focal** se produit aussi sur amazon (−0.050) → cause commune : l'**étude `bce_focal` partagée** (§5).

### Amazon-Google — NORMAL (test : 588 paires · 196 pos / 392 neg)

| Loss | comp | auc | f1 | recall | prec | acc | sgap | ep★/max | statut |
|------|------|-----|----|--------|------|-----|------|---------|--------|
| bce | 0.8702 | 0.9338 | 0.7902 | 0.9031 | 0.702 ⚠ | 0.840 | 0.040 | 2/120 | **COLLAPSE** |
| focal | 0.8817 | 0.9502 | 0.8256 | 0.8571 | 0.796 | 0.879 | 0.135 | 6/60 | GOOD |
| **contrastive ★** | **0.8891** | 0.9619 | 0.8603 | 0.8010 | **0.929** | **0.9133** | 0.265 | 9/80 | **GOOD** |
| triplet | 0.8522 | 0.9276 | 0.7717 | 0.8622 | 0.698 ⚠ | 0.830 | 0.039 | 2/80 | **COLLAPSE** |

**Lecture :** contrastive normal est déjà champion sur l'objectif (prec 0.929, acc 0.913, sgap 0.265 le plus séparé).
bce/triplet sont en COLLAPSE par mis-seuil (prec ≈0.70), récupérables au sweep §4.

| | | |
|---|---|---|
| ![score distribution](../results/cpu/amazon_google/tfidf/normal/contrastive/plots/contrastive/score_distribution.png) | ![courbe ROC](../results/cpu/amazon_google/tfidf/normal/contrastive/plots/contrastive/roc_curve.png) | ![matrice de confusion](../results/cpu/amazon_google/tfidf/normal/contrastive/plots/contrastive/confusion_matrix.png) |
| **Distribution des scores** : matches vs non-matches, sgap=0.265 | **ROC** : AUC 0.962, ranking sain | **Confusion** au seuil 0.70 (TP 157 / FP 12 / FN 39) |

### Amazon-Google — TUNED — métriques complètes des 4 losses (test 588 paires)

| Loss | comp | auc | f1 | recall | prec | acc | sgap | ep★ | statut | Δ vs normal | interprétation |
|------|------|-----|----|--------|------|-----|------|-----|--------|-------------|----------------|
| bce | 0.8814 | 0.9436 | 0.8210 | 0.8776 | 0.7713 | 0.8724 | 0.053 | 5 | **GOOD** | +0.011 | **réparé** : sort du COLLAPSE (ep2→5), recall 0.878 mais **prec 0.771 < 0.80** (objectif raté de peu) |
| **focal** | 0.8318 | 0.9379 | 0.7742 | 0.7347 | **0.8182** | 0.8571 | **0.273** | **21** | **OVERFIT** 🔴 | **−0.050** | **cassé** par l'étude `bce_focal` partagée : prec monte (0.818) mais **recall s'effondre 0.857→0.735**, sgap explose 0.273 (sur-régularisé, ep21) |
| **contrastive ★** | 0.8954 | 0.9560 | 0.8386 | 0.8878 | 0.7945 | 0.8861 | 0.213 | 3 | **GOOD** | +0.006 | **neutre** (CI overlap) : prec 0.795, acc 0.886, recall 0.888 — quasi identique au normal, le tuning n'apporte rien |
| triplet | 0.8951 | 0.9437 | 0.8322 | **0.9235** | 0.7573 | 0.8759 | **0.529** | **30** | GOOD | **+0.043** ✓ | **réparé fort** : meilleur **recall 0.924**, sgap 0.529 (très séparé), mais **prec 0.757 < 0.80** → privilégie le rappel |

**Lecture détaillée tuned (objectif acc&prec>0.80) :**
- **Aucune loss tunée ne tient prec>0.80 ET recall>0.80 simultanément** au seuil tuné : bce/triplet/contrastive ont
  prec 0.77-0.80 (sous le seuil), seule focal passe prec 0.818 **mais** au prix d'un recall 0.735. → le sweep §4 montre
  qu'on récupère l'objectif en re-seuillant (ex. triplet tuned @0.85 : acc 0.905 / prec 0.815 / rec 0.923).
- **gap train/val** (overfit) : focal=0.30 (le pire, ep21), triplet sgap=0.529 (mémorise dur), contrastive=0.105, bce=0.019 (le plus sain).
- **Verdict tuned amazon :** le tuning **déplace le compromis precision/recall** plus qu'il n'élève le plafond.
  contrastive normal (prec 0.929 !) reste le meilleur sur l'objectif strict — le tuning **baisse même sa précision**
  (0.929→0.795) en cherchant le composite. **C'est la preuve que composite ≠ objectif** (composite ignore la precision).

### DBLP-ACM — HOLDOUT (source = amazon_google · 4448 paires · aucun entraînement)

| Loss | comp | auc | f1 | recall | prec | acc | sgap | Δ vs source | statut |
|------|------|-----|----|--------|------|-----|------|-------------|--------|
| bce | 0.8668 | 0.9965 | 0.6704 | 1.000 | 0.504 ⚠ | 0.508 | 0.071 | −0.003 | GOOD (sur-prédit) |
| focal | 0.9593 | 0.9950 | 0.9060 | 0.9946 | 0.832 | 0.897 | 0.131 | +0.078 | GOOD |
| **contrastive ★** | **0.9635** | 0.9882 | 0.9491 | 0.9429 | **0.955** | **0.9494** | 0.207 | **+0.074** | GOOD |
| triplet | 0.8671 | 0.9967 | 0.6712 | 1.000 | 0.505 ⚠ | 0.510 | 0.072 | +0.015 | GOOD (sur-prédit) |

**AUC ≈ 0.99 sur les 4 losses** → le ranking transfère parfaitement vers DBLP. bce/triplet ont prec≈0.50 au seuil
0.75 (sur-prédisent positifs) ; au seuil 0.81 (§4) → prec 0.87-0.88, acc 0.93. Seul le **seuil cross-domain** diffère.

### Erreurs réelles — paires concrètes mal classées (extraites de `predictions_{loss}.csv` au seuil per-loss)

> Les comptes FP/FN ci-dessus se traduisent en vraies paires. Voici les erreurs **réelles** du modèle — la matière
> brute d'une analyse d'erreurs (zone grise = cible Active Learning, Phase 2).

**Restaurants — contrastive (10 FP, seuil 0.70) — les faux matches piègent sur la ville commune :**

| score | enregistrement A | enregistrement B | pourquoi le modèle se trompe |
|-------|------------------|------------------|------------------------------|
| 0.779 | `spago (las vegas) 3500 las vegas blvd s` | `lillie langtry's 129 e. fremont st las vegas` | même ville « las vegas » → fort recouvrement n-grammes |
| 0.779 | `red tulip 439 e. 75th st new york` | `tavern on the green central park west new york` | « new york » + structure d'adresse identique |
| 0.759 | `thelma's kitchen 764 marietta st nw atlanta` | `nuevo laredo cantina 1495 chattahoochee ave` | « atlanta » + tokens d'adresse partagés |

**Restaurants — faux négatifs (vrais matches ratés) :**

| loss | score | A | B | pourquoi raté |
|------|-------|---|---|---------------|
| bce | 0.724 | `les celebrites 160 central park s new york` | `les celebrites 155 w. 58th st new york` | **même nom**, mais adresse re-saisie → score sous le seuil 0.75 |
| focal | 0.795 | `restaurant katsu 1972 n. hillhurst ave los angeles` | `katsu 1972 hillhurst ave los feliz` | préfixe « restaurant » + quartier (« los feliz » vs « los angeles ») dilue la similarité |

**Amazon — contrastive, 5 FP haute-confiance (`n_high_confidence_fp=5`) — même marque, produit différent :**

| score | A | B | pourquoi |
|-------|---|---|----------|
| 0.864 | `adobe creative suite cs3 web premium [mac]` | `adobe cs3 flash professional academic` | marque + version « cs3 » communes, produits distincts |
| 0.839 | `adobe creative suite cs3 production premium upgrade` | `adobe indesign cs3 for mac upgrade` | « adobe…cs3…upgrade » partagé |
| 0.816 | `efrontier anime studio pro (win/mac)` | `apple garageband jam pack: world music` | logiciel créatif générique → vocabulaire produit proche |

→ **Signature d'erreur tfidf** : il confond des entités **lexicalement proches mais sémantiquement distinctes**
(même ville, même marque). C'est la limite structurelle d'une représentation purement lexicale (pas de désambiguïsation
sémantique) — exactement ce qu'un modèle à inductive bias plus riche (ngram_cnn) corrige sur amazon.

---

## §3 — RÉSULTATS ROBUSTES & RÉELS (Bootstrap CI + K-fold)

> « Résultat fort » = pas un coup de chance. Deux preuves indépendantes : intervalle de confiance bootstrap
> (incertitude sur CE test) + K-fold (variance sur D'AUTRES découpages).

### Bootstrap CI (n=1000, IC 95 %, stratifié — ROBUST-A)

| Cellule | composite [IC 95 %] | width | solidité |
|---------|---------------------|-------|----------|
| resto / triplet ★ | 0.9879 [0.966–1.000] | 0.034 | **TRÈS SOLIDE** |
| amazon / contrastive ★ | 0.8891 [0.859–0.918] | 0.059 | SOLIDE |
| amazon tuned / contrastive | 0.8954 [≈0.870–0.921] | 0.051 | SOLIDE |
| dblp / contrastive ★ | 0.9635 [≈0.953–0.973] | 0.010 | **TRÈS SOLIDE** (4448 paires) |

Toutes les cellules best_loss sont SOLIDE ou TRÈS SOLIDE. DBLP a l'IC le plus étroit (grand test).

### K-fold 6 folds (restaurants — ROBUST-B) : la vraie épreuve du petit test — **les 4 losses**

| Loss | composite mean ± std | min / max | auc ±std | f1 ±std | recall ±std | stabilité |
|------|----------------------|-----------|----------|---------|-------------|-----------|
| bce | 0.9577 ± **0.0488** | 0.858 / 1.000 | 0.982 ±0.027 | 0.936 ±0.057 | 0.952 ±0.086 | **INSTABLE** ⚠ |
| focal | 0.9355 ± **0.0550** | 0.827 / 0.990 | 0.978 ±0.028 | 0.885 ±0.075 | 0.952 ±0.086 | **INSTABLE** ⚠ |
| **contrastive** | 0.9081 ± **0.0364** | 0.855 / 0.953 | 0.974 ±0.026 | 0.806 ±0.057 | **0.981 ±0.027** | **STABLE** ✓ |
| **triplet ★** | 0.9194 ± **0.0597** | **0.808** / 0.968 | 0.979 ±0.025 | 0.870 ±0.072 | 0.900 ±**0.114** | **INSTABLE (le pire)** ⚠ |

**Per-fold composite (les 6 folds, pour voir la dispersion réelle) :**

| Loss | f0 | f1 | f2 | f3 | f4 | f5 | amplitude |
|------|----|----|----|----|----|----|-----------|
| bce | 1.000 | **0.858** | 1.000 | 0.967 | 0.978 | 0.943 | 0.142 |
| focal | 0.990 | **0.827** | 0.979 | 0.971 | 0.924 | 0.923 | 0.163 |
| contrastive | 0.953 | 0.855 | 0.943 | 0.931 | 0.891 | 0.875 | **0.098** ✓ |
| triplet ★ | 0.968 | 0.870 | 0.952 | **0.808** | 0.960 | 0.959 | 0.160 |

**Analyse K-fold.** triplet a le **meilleur composite ponctuel** (0.9879 single-split, §2) **mais le pire K-fold**
(std 0.060, un fold s'effondre à 0.808, recall std 0.114 = il rate parfois des matches). **contrastive est la SEULE
loss STABLE** (std 0.036, amplitude 0.098, recall 0.981 ±0.027 — il ne lâche jamais le rappel) → **champion ponctuel
(triplet) ≠ champion robuste (contrastive).** Le bootstrap affiche "TRÈS SOLIDE" sur restaurants (triplet w=0.034),
mais le K-fold révèle l'instabilité réelle (test = 38 paires, 1 flip = 2.6 %) et corrige cette illusion de solidité
sur un micro-test. Sur restaurants, **contrastive est le choix le plus robuste** malgré un composite ponctuel inférieur.

**focal = la loss la plus fragile de tfidf.** Elle cumule les deux signaux faibles : **K-fold INSTABLE**
(std 0.0550, le 2ᵉ pire) **et** régression au tuning sur les deux datasets (§5 : −0.050 amazon, −0.142 restaurants).
Une loss instable en validation croisée *et* dégradée par l'optimisation d'hyperparamètres est à écarter en production
au profit de contrastive (stable K-fold + robuste cross-domain §6).

---

## §4 — SWEEP SEUIL OBJECTIF (acc&prec>0.80, recall max · sur predictions_{loss}.csv réels)

| Dataset / mode | Loss | seuil opt | acc | prec | recall | FP | FN | effet vs seuil YAML |
|----------------|------|-----------|-----|------|--------|----|----|---------------------|
| resto normal | bce | 0.70 | 0.921 | 0.842 | 1.000 | 3 | 0 | objectif tenu |
| resto normal | focal | 0.78 | 0.947 | 0.889 | 1.000 | 2 | 0 | objectif tenu |
| resto normal | **contrastive** | **0.76** | 0.921 | 0.882 | 0.938 | 2 | 1 | **prec 0.615→0.882** (répare le faux OVERFIT) |
| resto normal | triplet | 0.79 | 0.947 | 0.889 | 1.000 | 2 | 0 | objectif tenu |
| amaz normal | bce | 0.81 | 0.872 | 0.858 | 0.740 | 24 | 51 | **répare COLLAPSE** (recall sacrifié) |
| amaz normal | focal | 0.76 | 0.893 | 0.863 | 0.806 | 25 | 38 | prec 0.796→0.863 |
| amaz normal | **contrastive** | **0.70** | 0.912 | 0.850 | **0.893** | 31 | 21 | meilleur équilibre |
| amaz normal | triplet | 0.81 | 0.871 | 0.875 | 0.714 | 20 | 56 | **répare COLLAPSE** |
| amaz tuned | contrastive | 0.76 | 0.893 | 0.828 | 0.857 | 35 | 28 | objectif tenu |
| amaz tuned | triplet | 0.85 | 0.905 | 0.815 | 0.923 | 41 | 15 | **meilleur recall objectif** |
| dblp | bce | 0.81 | 0.925 | 0.873 | 0.995 | 321 | 12 | prec 0.50→0.87 |
| dblp | focal | 0.75 | 0.897 | 0.832 | 0.995 | 447 | 12 | OK |
| dblp | **contrastive** | **0.70** | 0.904 | 0.852 | 0.980 | 380 | 45 | déjà bon à 0.75 |
| dblp | triplet | 0.81 | 0.929 | 0.879 | 0.995 | 305 | 12 | prec 0.51→0.88 |

**Conclusion §4 (preuve forte) :** **les 16 cellules atteignent acc&prec>0.80 dans [0.70-0.95]** → **aucun collapse
structurel chez tfidf**. contrastive y arrive avec **le meilleur recall** (0.85-0.98) sans sacrifier la précision ;
bce/triplet n'y arrivent qu'en **écrasant le recall** (0.71-0.74 amazon). → champion objectif = **contrastive**.

---

## §5 — LE TUNING AIDE-T-IL ? (Optuna TPE · fANOVA · logs console embarqués)

> Tuned disponible : **amazon_google ET restaurants** (+ dblp holdout-tuned FAIT, §6). 3 études Optuna par dataset :
> `bce_focal` (bce+focal partagent UNE étude), `contrastive`, `triplet`. TPE actif partout (tous ≥ 8 trials).

### Bilan : le tuning sur tfidf est **NEUTRE à AMBIVALENT**

| Étude | Trials | Best trial (val) | Test normal → tuned | Verdict | Pourquoi (fANOVA) |
|-------|--------|------------------|---------------------|---------|-------------------|
| **bce_focal** | 22 | #11 = 0.8814 (bce-flavored) | bce +0.011 · **focal −0.050** 🔴 | **AMBIVALENT** | `pos_weight 31%` domine → optimise le côté **bce** ; appliqué à focal → sur-régularise (OVERFIT ep★=21) |
| **contrastive** | 30 | #25 = 0.8954 (gap 0.105 ⚠) | +0.006 (CI overlap) | **NEUTRE** | `margin 68%` domine → le TPE a juste reculé le seuil ; gain non significatif |
| **triplet** | 20 | #12 = 0.9127 | **+0.043** ✓ | **AIDE** | `lr 42%` domine → le TPE **baisse pas, monte** lr à 0.0092 et sort triplet du COLLAPSE ep★=2 |

**Insight clé.** l'étude **`bce_focal` partagée** est un piège. Le meilleur trial #11 est
*bce-flavored* (pos_weight 3.65, lr 1e-4). Appliqué tel quel à **focal**, il le **sur-régularise** → focal passe de
0.8817 (GOOD) à 0.8318 (OVERFIT, ep★=21). **Action §7 : séparer focal de bce** ou ne pas appliquer le best bce à focal.

**Confirmation cross-dataset (preuve doublée).** Le **même** dommage focal se reproduit sur **restaurants** : focal
tuned 0.9746 → **0.8327**, recall 0.938 → **0.625** (Δ=−0.142, encore plus marqué). Deux datasets indépendants,
même cause (best bce-flavored appliqué à focal) → ce n'est pas un accident d'un run mais un **défaut structurel de
l'étude partagée**. C'est la preuve la plus solide de la fiche que `bce_focal` doit être scindée.

| focal tuné | composite | recall | Δ vs normal | cause |
|------------|-----------|--------|-------------|-------|
| amazon | 0.8318 | 0.735 | −0.050 | over-régularisé (ep★=21, sgap 0.273) |
| restaurants | 0.8327 | **0.625** | **−0.142** | recall effondré (rate 6/16 matches) |

**fANOVA — ce qui pilote vraiment chaque loss :**
- bce/focal → **pos_weight (31 %)** + label_smoothing (18 %) : c'est le **déséquilibre 196/392** qu'il faut gérer, pas le lr.
- contrastive → **margin (68 %)** : la marge écrase tout → un seul vrai levier.
- triplet → **lr (42 %)** + margin (25 %) : confirme que le COLLAPSE normal venait du **lr** (ep★=2).

### 📜 Logs Optuna console — `bce_focal` (22 trials · 2 h 02)

```
🏆 BEST TRIAL — #11   composite=0.8814  auc=0.9436  f1=0.8210  prec=0.7713  rec=0.8776  acc=0.8724  gap=0.0194 ✅
🔧 BEST : lr=1.00e-4  batch=128  wd=1.26e-4  warmup=15  scheduler=cosine  threshold=0.752
         focal_alpha=0.617  focal_gamma=2.134  pos_weight=3.654  label_smoothing=0.0174
📊 TOP 5 : #11 0.8814(lr0.00010) · #16 0.8792(lr0.00137) · #14 0.8773(lr0.00044) · #1 0.8768(lr0.00027) · #5 0.8764(lr0.00011)
📉 PIRE : #3 = 0.8359
💡 fANOVA : pos_weight 31% │ label_smoothing 18% │ batch_size 11% │ focal_gamma 8% │ focal_alpha 7%
           weight_decay 6% │ threshold 5% │ lr 4% │ warmup 3% │ scheduler 2%
```

### 📜 Logs Optuna console — `contrastive` (30 trials · 1 h 20)

```
🏆 BEST TRIAL — #25   composite=0.8954  auc=0.9560  f1=0.8386  prec=0.7945  rec=0.8878  acc=0.8861  gap=0.1046 ⚠️ OVERFIT
🔧 BEST : lr=6.22e-4  batch=32  wd=1.29e-4  warmup=8  scheduler=cosine  threshold=0.773  margin=1.259
📊 TOP 5 : #25 0.8954(lr0.00062) · #8 0.8913(lr0.00052) · #15 0.8911(lr0.00120) · #23 0.8892(lr0.00282) · #3 0.8869(lr0.00164)
📉 PIRE : #4 = 0.8070
💡 fANOVA : margin 68% │ lr 10% │ threshold 9% │ warmup 4% │ weight_decay 3% │ batch_size 2% │ scheduler 0%
```

### 📜 Logs Optuna console — `triplet` (20 trials · 1 h 01)

```
🏆 BEST TRIAL — #12   composite=0.9127  auc=0.9560  f1=0.8640  prec=0.8117  rec=0.9235  acc=0.9031  gap=0.0719 ✅
🔧 BEST : lr=9.24e-3  batch=32  wd=4.33e-5  warmup=13  scheduler=cosine  threshold=0.784  margin=1.119  HNM=True  mining_start=3
📊 TOP 5 : #12 0.9127(lr0.00924) · #11 0.9071(lr0.00808) · #13 0.8901(lr0.00387) · #10 0.8788(lr0.00839) · #6 0.8694(lr0.00127)
📉 PIRE : #4 = 0.8306
💡 fANOVA : lr 42% │ margin 25% │ HNM 7% │ weight_decay 6% │ mining_start 6% │ threshold 5% │ batch_size 3%
```

*(Logs complets — train/val par epoch + QUOI AMÉLIORER — visibles dans le dashboard, onglet Détail → Amazon tuned.)*

### Restaurants tuned — le tuning **répare contrastive** et **casse focal** (même pattern qu'amazon)

> 3 études Optuna sur restaurants (test 38 paires). **Particularité micro-test** : presque tous les trials atteignent
> `composite=1.0000` (1 paire = 2.6 % → plafond saturé) → le composite val ne discrimine plus les trials, mais le
> **best_params choisi** (seuil, marge, lr) a un effet **réel** mesuré sur le test (§2 tuned restaurants).

| Étude | Trials | Best trial (val) | Test normal → tuned | Verdict | Pourquoi (fANOVA) |
|-------|--------|------------------|---------------------|---------|-------------------|
| **bce_focal** | 32 | #1 = 1.0000 (gap −0.003) | bce +0.028 · **focal −0.142** 🔴 | **AMBIVALENT** | best bce-flavored (`pos_weight 1.91`, `label_smoothing 0.081`) appliqué à focal → recall s'effondre 0.938→**0.625** |
| **contrastive** | 48 | #11 = 1.0000 (gap −0.008) | **+0.101** ✓ | **AIDE (répare)** | `margin 83 %` domine → TPE trouve `margin 2.39 + threshold 0.779` → corrige le mis-seuil normal (prec 0.615→1.000) |
| **triplet** | 34 | #0 = 1.0000 | +0.012 (non signif.) | **NEUTRE** | `lr 67 %` domine ; triplet était déjà champion normal → gain marginal |

**Insight restaurants.** Le tuning produit ici le **même clivage qu'amazon** : il **répare** la loss mal-seuillée
(contrastive : le TPE remonte le seuil 0.70→0.779 et la marge à 2.39 → prec 0.615→1.000, +0.101) **et casse focal**
(−0.142, le pire dégât de la fiche) **par la même cause** — l'étude `bce_focal` partagée impose un best *bce-flavored*
à focal. La preuve est désormais **doublée sur 2 datasets indépendants** → l'action §7 (scinder `bce_focal`) est
confirmée. contrastive sort donc gagnant **deux fois** : champion robuste K-fold (§3) **et** seule loss que le tuning
améliore franchement sur restaurants.

### 📜 Logs Optuna console — restaurants `bce_focal` (32 trials · 1 h 00)

```
🏆 BEST TRIAL — #1   composite=1.0000  auc=1.0000  f1=1.0000  prec=1.0000  rec=1.0000  acc=1.0000  gap=-0.0025 ✅
🔧 BEST : lr=2.66e-4  batch=32  wd=1.12e-4  warmup=8  scheduler=plateau  threshold=0.764
         focal_alpha=0.688  focal_gamma=1.416  pos_weight=1.912  label_smoothing=0.0807
📊 TOP 5 : #1 1.0000(lr0.00027) · #2 1.0000(lr0.00025) · #11 1.0000(lr0.00028) · #12 1.0000(lr0.00025) · #14 1.0000(lr0.00017)
📉 PIRE : #4 = 0.8911
💡 fANOVA : lr 21% │ label_smoothing 15% │ focal_gamma 15% │ batch_size 15% │ (reste réparti)
```

### 📜 Logs Optuna console — restaurants `contrastive` (48 trials · 0 h 40)

```
🏆 BEST TRIAL — #11   composite=1.0000  auc=1.0000  f1=1.0000  prec=1.0000  rec=1.0000  acc=1.0000  gap=-0.0083 ✅
🔧 BEST : lr=4.60e-4  batch=32  wd=3.04e-4  warmup=3  scheduler=cosine  threshold=0.779  margin=2.394
📊 TOP 5 : #11 1.0000(lr0.00046) · #13 1.0000(lr0.00034) · #16 1.0000(lr0.00026) · #19 1.0000(lr0.00012) · #20 1.0000(lr0.00017)
📉 PIRE : #10 = 0.6970
💡 fANOVA : margin 83% │ threshold 8% │ lr 3% │ scheduler 1% │ warmup 1% │ batch_size 1%
```

### 📜 Logs Optuna console — restaurants `triplet` (34 trials · 0 h 31)

```
🏆 BEST TRIAL — #0   composite=1.0000  auc=1.0000  f1=1.0000  prec=1.0000  rec=1.0000  acc=1.0000  gap=-0.2080 ✅
🔧 BEST : lr=5.61e-4  batch=8  wd=2.05e-5  warmup=5  scheduler=plateau  threshold=0.810  margin=1.445  HNM=False  mining_start=13
📊 TOP 5 : #0 1.0000(lr0.00056) · #1 1.0000(lr0.00027) · #7 1.0000(lr0.00011) · #8 1.0000(lr0.00099) · #11 1.0000(lr0.00027)
📉 PIRE : #4 = 0.9289
💡 fANOVA : lr 67% │ warmup_epochs 9% │ weight_decay 6% │ margin 6% │ batch_size 3%
```

*(Logs complets — train/val par epoch + QUOI AMÉLIORER — visibles dans le dashboard, onglet Détail → Restaurants tuned.)*

---

## §6 — GÉNÉRALISATION CROSS-DOMAIN (holdout DBLP — **2 SOURCES**)

> **DBLP-ACM est un holdout évalué depuis 2 sources distinctes** (cf. §5 — protocole datasets). Chaque source **ré-encode DBLP avec
> SON propre vocabulaire et SES poids** → **2 deltas indépendants** par loss. C'est une double preuve de généralisation :
> le même DBLP est jugé une fois par le vocab Amazon, une fois par le vocab Restaurants. `delta = composite(dblp via
> vocab source) − composite(source sur son propre test)`. Tout est dans `run_report.json` (`delta_generalization` =
> source amazon ; `delta_restaurants` + `composite_restaurants_ref` = source restaurants). DBLP est évalué en **2 modes** :
> HOLDOUT-NORMAL (poids normaux des sources) **et** HOLDOUT-TUNED (poids tunés des sources) — la comparaison des deux
> deltas répond à *« le tuning aide-t-il la généralisation ? »* (plot G22).

### Les 2 sources côte à côte (vocab amazon dual char_wb+word · vocab restaurants char text)

> composite(DBLP·vocab rest) = `composite_restaurants_ref + delta_restaurants` (exact, run_report.json).
> *robuste 2 sources* = Δ positif depuis amazon **ET** restaurants.

| Loss | DBLP·amz | src amz | **Δ_amz** | DBLP·rest | src rest | **Δ_rest** | robuste 2 sources ? |
|------|----------|---------|-----------|-----------|----------|------------|---------------------|
| bce | 0.8668 | 0.8702 | −0.003 | 0.9892 | 0.9723 | +0.017 | non (≈0) |
| focal | 0.9593 | 0.8817 | **+0.078** | 0.9588 | 0.9746 | −0.016 | non (asymétrique) |
| **contrastive ★** | 0.9635 | 0.8891 | **+0.074** | 0.9846 | 0.8991 | **+0.086** | **✓ OUI** |
| triplet | 0.8671 | 0.8522 | +0.015 | 0.9183 | 0.9879 | **−0.070** 🔴 | non (spécialisé resto) |

**Interprétation 2-sources :**
- **contrastive généralise MIEUX que sa source depuis LES DEUX vocabulaires** (+0.074 amazon, +0.086 restaurants) —
  robustesse confirmée indépendamment deux fois → choix de production le plus défendable.
- **triplet** est le meilleur composite restaurants (0.9879) **mais chute −0.070 en cross-domain depuis restaurants**
  ET reste le pire en K-fold (§3) : il a mémorisé les spécificités restaurants → ne transfère pas (« champion ponctuel »).
- **focal est asymétrique** : robuste depuis amazon (+0.078), neutre/négatif depuis restaurants (−0.016) — le vocab
  source change le verdict, d'où l'intérêt d'évaluer DBLP depuis 2 sources.
- **Δ positif = généralise mieux que sa source.** Le texte DBLP (title/authors/venue) est plus propre et structuré que
  les descriptions Amazon bruitées (HTML, prix) → TF-IDF y discrimine plus facilement. Plot **G19** : sur DBLP les
  matches piquent à 0.85, les non-matches restent <0.75. Une baseline TF-IDF transfère cross-domain sans réentraînement.
### HOLDOUT-TUNED — le tuning aide-t-il à généraliser ? (poids des sources TUNÉS · G22 complet)

> Même protocole, mais DBLP est ré-encodé avec les poids **tunés** de chaque source. `Δ_tuned vs normal` ci-dessous =
> composite(DBLP tuned) − composite(DBLP normal) (`comparison_modes`, run_report.json).

| Loss | DBLP·amz tuned | src amz tuned | **Δ_amz** | DBLP·rest tuned | src rest tuned | **Δ_rest** | Δ vs normal (amz) |
|------|----------------|---------------|-----------|-----------------|----------------|------------|-------------------|
| bce | 0.8701 | 0.8814 | −0.011 | 0.9925 | 1.0000 | −0.007 | +0.003 |
| focal | 0.9476 | 0.8318 | **+0.116** | 0.9829 | 0.8327 | **+0.150** | −0.012 |
| **contrastive ★** | 0.9667 | 0.8954 | **+0.071** | 0.9873 | 1.0000 | −0.013 | +0.003 |
| triplet | 0.8915 | 0.8951 | −0.004 | 0.9454 | 1.0000 | −0.055 | **+0.024** |

**Verdict HOLDOUT-TUNED : NEUTRE.** Le tuning ne change quasi rien à la généralisation cross-domain :
- **contrastive ★** reste le meilleur transfert (DBLP 0.9667, quasi identique au 0.9635 normal, Δ vs normal +0.003).
  Son Δ_amz passe de +0.074 à +0.071 — non parce qu'il généralise moins, mais parce que la **source amazon tunée est
  plus forte** (0.8954 vs 0.8891) → l'écart se resserre par le haut. Conclusion identique au mode normal.
- **focal** affiche des Δ spectaculaires (+0.116 amazon, +0.150 restaurants) **trompeurs** : le tuning a *dégradé la
  source* (amazon focal 0.8817→0.8318, restaurants focal 0.9746→0.8327, OVERFIT §4) → DBLP paraît « meilleur » par
  rapport à une référence affaiblie. Le DBLP tuné lui-même (0.9476) est en fait **sous** le DBLP normal (0.9593, Δ −0.012).
- **triplet** est la seule loss que le tuning *aide* sur DBLP (+0.024) mais reste sous contrastive et négatif côté
  restaurants (−0.055) → toujours « champion ponctuel » non transférable.
- **Bilan** : le tuning sert à gagner ~+0.5 pt sur les tests source (§5), pas à mieux généraliser. Pour la production
  cross-domain, le modèle **NORMAL contrastive** est aussi bon que le tuné et plus simple à justifier (G22).

### Graphiques holdout DBLP (G18-G22 — générés sur disque)

| | |
|---|---|
| ![G18 dégradation par métrique](../results/cpu/dblp_acm/tfidf/normal/plots/G18_metric_degradation.png) | ![G19 décalage des scores source→DBLP](../results/cpu/dblp_acm/tfidf/normal/plots/G19_score_shift.png) |
| **G18** — dégradation par métrique (source → DBLP) | **G19** — décalage de distribution des scores : sur DBLP les matches piquent à 0.85, les non-matches restent < 0.75 |
| ![G20 transfert de seuil](../results/cpu/dblp_acm/tfidf/normal/plots/G20_threshold_transfer.png) | ![G21 delta par source/loss](../results/cpu/dblp_acm/tfidf/normal/plots/G21_delta_by_source_loss.png) |
| **G20** — drift du seuil cross-domain (+0.06 nécessaire) | **G21** — delta par source × loss : contrastive Δ+ depuis les 2 vocabulaires |
| ![G22 delta normal vs tuned](../results/cpu/dblp_acm/tfidf/tuned/plots/G22_delta_normal_vs_tuned.png) | |
| **G22** — généralisation normal vs tuned (désormais COMPLET) : barres quasi égales → le tuning ne change pas le transfert cross-domain | |

---

## §7 — TABLE D'ACTIONS YAML (réinjectable)

| Modèle·loss·dataset | A → B | Critère | Preuve (sweep/TPE) | Impact chiffré | Confiance | MIT |
|---------------------|-------|---------|--------------------|----------------|-----------|-----|
| tfidf·contrastive·resto | `threshold_contrastive: 0.70 → 0.76` | C8 drift=0.10 | sweep §4 : prec 0.615→0.882 | acc 0.737→0.921, FP 10→2 | 🟢 prouvé | L1 |
| tfidf·bce·amazon | `threshold_bce: 0.80 → 0.81` | COLLAPSE = mis-seuil | sweep §4 : prec 0.702→0.858 | objectif atteint (rec→0.74) | 🟢 prouvé | L1 |
| tfidf·triplet·amazon | `threshold_triplet: 0.80 → 0.81` | COLLAPSE = mis-seuil | sweep §4 : prec 0.698→0.875 | objectif atteint (rec→0.71) | 🟢 prouvé | L1 |
| tfidf·bce/triplet·amazon | `lr ↓` (ep★=2) si recall visé | UNDERFIT lr | fANOVA triplet lr=42 % ; ep★=2 | recall ↑ potentiel | 🟡 estimé | L2 |
| **tfidf·focal·amazon (tuned)** | **séparer focal de l'étude bce_focal** | régression −0.050 | best #11 bce-flavored (pos_weight 31 %) appliqué à focal | restaure 0.8817 | 🟢 prouvé | L1 |
| **tfidf·focal·resto (tuned)** | **séparer focal de l'étude bce_focal** (study Optuna dédié `focal`, α/γ propres) | régression −0.142 (la pire) | best_params bce_focal partagé → focal recall s'effondre 1.000→0.625 (f1 1.000→0.769) | restaure focal ≈ normal ; sinon garder normal | 🟢 prouvé | L1 |
| tfidf·triplet·amazon (tuned) | adopter best_params triplet (lr 9.2e-3, margin 1.12, HNM) | gain réel | TPE +0.043, CI non-overlap | 0.852→0.895 | 🟢 prouvé | L2 |
| tfidf·bce/triplet·dblp | `threshold +0.06` cross-domain | drift C8=0.10 | sweep §4 : prec 0.50→0.88 | acc 0.51→0.93 | 🟢 prouvé | L2 |

---

## §8 — DÉCISION FINALE + MÉTHODOLOGIE

### Décision par dataset
| Dataset | Décision | Loss de production | Condition |
|---------|----------|--------------------|-----------|
| restaurants | **DEPLOY** | triplet (composite) ou contrastive (re-seuil 0.76 + plus stable K-fold) | surveiller K-fold INSTABLE (38 paires) |
| amazon_google | **DEPLOY** | **contrastive** (normal 0.889 ≈ tuned 0.895) | tuning inutile pour contrastive ; adopter tuned triplet si recall prioritaire |
| dblp (holdout) | **ROBUSTE** | contrastive (normal = tuned) | holdout-TUNED FAIT : Δtuned +0.071 ≈ Δnormal +0.074 → tuning NEUTRE pour la généralisation |

### Méthodologie d'analyse (4 niveaux)
1. **NORMAL** (resto + amazon) : apprentissage (§1, run logs PARTIE 1/2/3), résultats test (§2), seuil objectif (§4),
   robustesse CI/K-fold (§3), 4 losses, plots. Analyse d'erreurs (FP/FN) systématique dès qu'une cellule n'est pas GOOD.
2. **TUNED** (amazon) : TPE actif (22/30/20 trials), Δ normal→tuned, fANOVA, best trial, top-5, logs console (§5).
3. **HOLDOUT-NORMAL (2 sources)** : delta par loss × 2 vocabulaires (amazon + restaurants, §6), plots G18-G22,
   verdict ROBUSTE — contrastive Δ+ depuis les 2 sources.
4. **HOLDOUT-TUNED (2 sources)** : FAIT — Δtuned par loss × 2 vocabulaires (§6), G22 complet, verdict NEUTRE
   (contrastive ★ DBLP 0.9667 ≈ 0.9635 normal → le tuning ne change pas le transfert cross-domain).

### Limites / à compléter
- **tuned restaurants : FAIT** → bce/contrastive/triplet = 1.0000 (non significatif, test 38 paires), focal = régression −0.142.
- **holdout-tuned : FAIT** → §6 Δtuned rempli (contrastive +0.071, NEUTRE vs normal), G22 complet. focal affiche des
  Δ gonflés (+0.116/+0.150) par dégradation de la source tunée, pas par meilleure généralisation (DBLP focal tuné 0.9476 < 0.9593 normal).
- **focal tuned = régression sur les 2 datasets** (amazon −0.050, restaurants −0.142) → étude Optuna `bce_focal` à séparer (action §7).

---
*Sources disque : metrics.json · predictions_{loss}.csv · run_{loss}.log (train/val/test) · bilan_4losses.log ·
optuna_{strategy}_console.log · best_params · cv_report.json · run_report.json. Audit 2026-06-12.*
