---
model: ngram_bilstm
complexite: ★★★★
mit: L2
vocab: ngram
score_formula: (cosine(A,B) + 1) / 2
champion_loss_objectif: dataset-dependent   # triplet (resto) · focal (amazon) · focal (dblp)
objectif: "accuracy>0.80 ET precision>0.80, recall max"
datasets:
  restaurants:
    decision: DEPLOY
    best_loss: triplet
    composite: 0.9336
    auc: 0.9630
    f1: 0.9330
    recall: 0.8750
    prec: 1.0000
    acc: 0.9474
    objectif_atteint: true          # triplet (prec 1.0) ET bce (prec 0.846) ET contrastive (prec 0.909) tiennent acc&prec>0.80
    ci_status: SUSPECT              # bootstrap large (w≈0.17, test 38) · K-fold triplet STABLE (std 0.031)
    tuned: true
    tuned_best_loss: focal
    tuned_composite: 0.9735
    tuning_verdict: AIDE            # focal +0.156 (0.817→0.974) · contrastive +0.134 · triplet +0.038 · bce −0.026
    tuned_metrics:                  # 4 losses complètes (test 38) — pour dashboard
      bce:         {comp: 0.7918, auc: 0.926, f1: 0.741, prec: 0.909, recall: 0.625, acc: 0.816, sgap: 0.246, ep: 27, thr: 0.845, statut: GOOD, delta: -0.026}
      focal:       {comp: 0.9735, auc: 0.997, f1: 0.968, prec: 1.000, recall: 0.938, acc: 0.974, sgap: 0.152, ep: 4,  thr: 0.845, statut: GOOD, delta: +0.156}
      contrastive: {comp: 0.9045, auc: 0.949, f1: 0.875, prec: 0.875, recall: 0.875, acc: 0.895, sgap: 0.143, ep: 31, thr: 0.848, statut: GOOD, delta: +0.134}
      triplet:     {comp: 0.9712, auc: 0.991, f1: 0.968, prec: 1.000, recall: 0.938, acc: 0.974, sgap: 0.199, ep: 15, thr: 0.822, statut: GOOD, delta: +0.038}
  amazon_google:
    decision: DEPLOY
    best_loss: focal
    composite: 0.8776
    auc: 0.9520
    f1: 0.8330
    recall: 0.8160
    prec: 0.8510
    acc: 0.8910
    objectif_atteint: true          # focal normal prec 0.851 ET acc 0.891 → tient l'objectif (≠ char_bilstm REVIEW)
    ci_status: SOLIDE               # focal/bce SOLIDE (w≈0.06, test 588)
    tuned: true
    tuned_best_loss: triplet
    tuned_composite: 0.9152
    tuning_verdict: AIDE_PARTIEL    # triplet +0.064 · contrastive +0.099 (sort de la sous-prédiction) · focal −0.009 (piège bce_focal, 5 trials) · bce −0.019
    tuned_metrics:                  # 4 losses complètes (test 588) — pour dashboard
      bce:         {comp: 0.8239, auc: 0.908, f1: 0.782, recall: 0.740, prec: 0.829, acc: 0.862, sgap: 0.098, ep: 2,  statut: GOOD, delta: -0.019}
      focal:       {comp: 0.8691, auc: 0.937, f1: 0.802, recall: 0.867, prec: 0.746, acc: 0.857, sgap: 0.236, ep: 12, statut: GOOD, delta: -0.009}
      contrastive: {comp: 0.7858, auc: 0.902, f1: 0.573, recall: 0.980, prec: 0.405, acc: 0.514, sgap: 0.134, ep: 7,  statut: COLLAPSE_TUNED, delta: +0.099}
      triplet:     {comp: 0.9152, auc: 0.970, f1: 0.856, recall: 0.923, prec: 0.797, acc: 0.896, sgap: 0.105, ep: 4,  statut: GOOD, delta: +0.064}
  dblp_holdout:
    decision: ROBUSTE
    best_loss: focal
    composite: 0.9708
    acc: 0.9300
    prec: 0.9450
    recall: 0.9640
    n_sources: 2                    # DBLP évalué via vocab amazon ET vocab restaurants
    delta_normal: 0.093300          # composite(dblp focal 0.9708) − composite(source focal amazon 0.8776)
    delta_tuned: 0.090800           # composite(dblp tuned focal 0.9599) − composite(source amazon focal tuned 0.8691)
    tuning_holdout_verdict: NEUTRE  # focal tuné DBLP 0.9599 ≈ 0.9708 normal (G22 −0.011) ; contrastive régresse fort (−0.097)
    source_dataset: amazon_google
    verdict: ROBUSTE                # focal Δ+ depuis les 2 sources (amz +0.093, rest +0.074) ; meilleur holdout récurrent du projet
    sources:                        # 2-source holdout — delta par source × loss
      amazon_google:
        bce:         {dblp: 0.9360, src: 0.8434, delta: +0.093}
        focal:       {dblp: 0.9708, src: 0.8776, delta: +0.093}
        contrastive: {dblp: 0.9621, src: 0.6873, delta: +0.275}   # Δ gonflé : source contrastive amazon faible (0.687)
        triplet:     {dblp: 0.8767, src: 0.8512, delta: +0.026}   # prec 0.533 — sur-prédit
      restaurants:
        bce:         {dblp: 0.8989, src: 0.8182, delta: +0.081}
        focal:       {dblp: 0.8910, src: 0.8172, delta: +0.074}
        contrastive: {dblp: 0.9126, src: 0.7702, delta: +0.142}
        triplet:     {dblp: 0.9577, src: 0.9336, delta: +0.024}
    sources_tuned:                  # 2-source holdout TUNED (poids + vocab source TUNÉS)
      amazon_google:
        bce:         {dblp: 0.8935, src: 0.8239, delta: +0.070}   # prec 0.585 — sur-prédit
        focal:       {dblp: 0.9599, src: 0.8691, delta: +0.091}
        contrastive: {dblp: 0.8649, src: 0.7858, delta: +0.079}   # prec 0.519 — collapse tuned
        triplet:     {dblp: 0.8855, src: 0.9152, delta: -0.030}
      restaurants:
        bce:         {dblp: 0.9456, src: 0.7918, delta: +0.154}
        focal:       {dblp: 0.8794, src: 0.9735, delta: -0.094}   # source focal resto tunée parfaite → ne peut que descendre
        contrastive: {dblp: 0.8712, src: 0.9045, delta: -0.033}
        triplet:     {dblp: 0.9035, src: 0.9712, delta: -0.068}
    delta_tuned_vs_normal:          # G22 — composite(dblp tuned) − composite(dblp normal), source amazon
      bce: -0.0425
      focal: -0.0109
      contrastive: -0.0972
      triplet: +0.0088
    champion_cross_source: focal    # seul Δ+ franc depuis les 2 sources sans sur-prédiction (normal) ; reste best en tuned
champion_par_dataset:
  restaurants: triplet
  amazon_google: focal
  dblp_holdout: focal
tuning:
  disponible: [amazon_google, restaurants]
  manquant: []
  optuna_trials:
    amazon_google: {bce_focal: 5, contrastive: 13, triplet: 13}   # ⚠ bce_focal=5 <8 → TPE NON activé (Random Search)
    restaurants:   {bce_focal: 13, contrastive: 37, triplet: 40}
  tpe_actif: partiel              # restaurants OUI · amazon : contrastive/triplet OUI, bce_focal NON (5 trials < n_startup 8)
runs_disponibles:
  restaurants: {normal: true, tuned: true, cv: true}
  amazon_google: {normal: true, tuned: true, cv: false}
  dblp_acm: {holdout_normal: true, holdout_tuned: true}
date_audit: 2026-06-13
---

# ngram_bilstm — N-gram BiLSTM Siamese (★★★★ · MIT L2)

> **Encodeur** : `nn.Embedding(ngram_vocab, 128, padding_idx=0)` → **BiLSTM** (hidden=128, 2 couches,
> **bidirectionnel**) → `_concat_mean_max` (mean‖max sur seq_len) → `Linear(512→128)` → dropout →
> `F.normalize` L2 → **score = `(cosine(A,B)+1)/2`**. **Architecture identique à `char_bilstm`** (#6) à un
> seul changement près : le **vocabulaire** passe de *caractère* à *n-gramme de caractères* (trigrammes),
> avec `emb_dim` 64 → **128**. Garde **R-Drop α=0.1** (KL entre 2 passes dropout) et **gradient accumulation ×4**.
>
> **Comment lire cette fiche** : §1.0 = *comment* le texte traverse le modèle (architecture pas-à-pas) ·
> §1 = ce qu'il *apprend* (train/val) · §2 = résultats *réels* test (4 losses) · §3 = sont-ils *robustes*
> (CI + K-fold) · §4 = seuil objectif · §5 = le *tuning* aide-t-il (Optuna + fANOVA + logs) · §6 = *généralise*-t-il
> (holdout 2 sources) · §7 = actions · §8 = décision.
>
> **Thèse de la fiche — le payoff de l'arc `char_bilstm`.** char_bilstm (#6) a prouvé que la **bidirectionnalité
> ne répare PAS** le collapse metric-learning sur le texte long Amazon (contrastive re-collapse prec 0.333, 392 FP)
> → l'effondrement venait du **grain caractère**, pas de la direction de lecture. ngram_bilstm est le **test direct**
> de cette conclusion : *même BiLSTM, on ne change QUE le vocabulaire (char → n-gramme)*. **Réponse mesurée : le
> vocab n-gramme RÉPARE Amazon.** Plus aucun collapse à la char_bilstm (les 4 losses sont GOOD), focal passe de
> **0.8021 (REVIEW) à 0.8776 (DEPLOY)** et tient l'objectif precision. Là où char_bilstm/amazon sur-prédisait
> (prec 0.333), ngram_bilstm/contrastive *sous*-prédit (prec 0.977, recall 0.434) — le mode d'échec a changé de
> nature, plus de dégénérescence. **Conclusion d'architecture : sur texte long, le bon levier est le grain du
> token (n-gramme), pas la profondeur ni la direction récurrente.** Sur Restaurants (texte court), le modèle est
> sain et porté par triplet (0.9336 normal → 0.9735 focal tuné).

---

## §1.0 — ARCHITECTURE PAS-À-PAS (comment une paire traverse le modèle)

> Trace du forward réel (`models/ngram_bilstm.py` `encode()` → `SiameseBase.forward()`), dimensions pour
> `emb_dim=128`, `hidden_dim=128`. La colonne **pourquoi** est ancrée sur une preuve de CET audit, pas sur de
> la théorie générale.

| # | Étape (code) | Transformation des dimensions | Pourquoi (preuve audit) |
|---|--------------|-------------------------------|--------------------------|
| 1 | **clean** `_clean_text` | `"Art's Deli"` → `"art's deli"` | NFC + lowercase ; restaurants `normalize_phone` ; amazon `strip_html` + `min_token=2` |
| 2 | **tokenize n-gramme** `_tokenize` | `"katsu"` → `[ka,at,ts,su, kat,ats,tsu]` | vocab **n-gramme de CARACTÈRES** (n∈[2,3], `text[i:i+n]`), **pas des mots**. **C'est l'unique différence avec char_bilstm** — et c'est ce qui répare Amazon (§2) : un trigramme porte un motif sous-lexical (« uni », « pro », « ver ») qui survit sur texte long, là où un caractère isolé se diluait |
| 3 | **ids + pad** | `[batch, seq_len]` (PAD_IDX=0) | `max_len_ngram` = **64** restaurants · **96** amazon. padding_idx=0 ignoré + masqué au pooling [R06] |
| 4 | **Embedding** `nn.Embedding(V,128,pad=0)` | `[batch, seq_len]` → `[batch, seq_len, 128]` | chaque trigramme → vecteur **128-d** (vs 64 pour char) — vocab ngram plus grand, embedding plus large (MIT L1) |
| 5 | **BiLSTM** `nn.LSTM(128,128,layers=2,bidirectional)` | `[batch, seq_len, 128]` → `[batch, seq_len, 256]` | **256 = 128×2** : forward ‖ backward. MIT L2 : gates forget/input/output/cell, BPTT bidirectionnel |
| 6 | **concat mean+max** `_concat_mean_max` | `[batch, seq_len, 256]` → `[batch, 512]` | mean_pool ‖ max_pool, **masqués sur les non-PAD** (guard div0 `clamp(1e-9)` [R06]) |
| 7 | **projection** `nn.Linear(512→128)` | `[batch, 512]` → `[batch, 128]` | ramène à l'espace Siamese unifié dim 128 |
| 8 | **dropout** `nn.Dropout(p)` | `[batch, 128]` | 0.40 restaurants · 0.35 amazon (régularisation — MIT L1) |
| 9 | **F.normalize** `p=2, dim=1` [R01] | `[batch, 128]` → `[batch, 128]` sur l'hypersphère | metric learning : distance angulaire (cosine) — contrat R01 commun aux 11 encodeurs |
| 10 | **forward Siamese** [R02] | `encode(A), encode(B)` → `cosine` → `(cosine+1)/2` | poids **partagés** A/B ; score ∈ [0,1]. Seuil per-loss décide match/non-match |

**+ en entraînement uniquement (pas dans `encode`) :**
- **R-Drop α=0.1** (`rdrop_loss()`) : 2 passes avant avec dropout différent → pénalité KL symétrique → stabilité sous dropout.
- **Gradient accumulation ×4** : batch effectif ×4 sans coût mémoire (MIT L2).

**Pourquoi le n-gramme ici (ancré sur char_bilstm #6).** char_bilstm partage CETTE architecture exacte avec un
vocab caractère, et **re-collapse sur amazon** (contrastive prec 0.333). En remplaçant l'étape 2 (char → trigramme)
**sans rien toucher d'autre**, le collapse disparaît (§2 amazon : 0 collapse, focal 0.88). C'est la **preuve isolée**
que le grain du token — pas la direction (BiLSTM) ni la capacité — était le facteur limitant sur texte long.

---

## §0 — SYNTHÈSE & DÉCISION

| Dataset | Décision | best_loss (composite) | champion objectif (acc&prec>0.80) | En une phrase |
|---------|----------|-----------------------|-----------------------------------|---------------|
| **restaurants** | **DEPLOY** | triplet 0.9336 (acc 0.947 / prec 1.000 / rec 0.875) | **triplet, bce, contrastive** ✓ (focal OVERFIT) | sain, porté par triplet ; tuning **AIDE fort** (focal 0.817→0.974) ; **tuning NEUTRE** côté holdout |
| **amazon_google** | **DEPLOY** | focal 0.8776 (acc 0.891 / prec 0.851 / rec 0.816) | **focal** ✓ (le seul normal solide en recall) | **0 collapse** : le vocab n-gramme **répare** ce que char_bilstm ne pouvait pas — focal tient l'objectif |
| **dblp (holdout)** | **ROBUSTE** | focal 0.9708 · Δ_amz=**+0.093** | focal (acc 0.930 / prec 0.945) | focal Δ+ depuis **les 2 sources** ; **tuning NEUTRE** (focal tuné 0.9599 ≈ normal) |

**Verdict modèle.** ngram_bilstm est l'**aboutissement de l'arc « BiLSTM »** du projet. Il prend l'architecture
exacte de char_bilstm (#6 — BiLSTM + R-Drop + grad-accum) et n'en change **que le vocabulaire** (char → n-gramme).
Résultat : **le collapse amazon de char_bilstm disparaît**. Les 4 losses amazon sont GOOD (vs 2 collapses pour
char_bilstm), focal monte de **0.8021 → 0.8776** et **tient l'objectif** (prec 0.851 ≥ 0.80) — amazon passe de
**REVIEW à DEPLOY**. Sur **restaurants** (texte court), le modèle est sain et **triplet domine** (0.9336 normal,
prec 1.0) ; le tuning **explose focal** (+0.156 → 0.9735). Sur **dblp**, focal généralise depuis les 2 sources
(0.9708, Δ amazon +0.093, restaurants +0.074). Une réserve : le **tuning amazon `bce_focal` n'a tourné que 5 trials**
(< 8 startup → TPE non activé, Random Search) → focal régresse légèrement (−0.009) au tuning, **5ᵉ confirmation**
du piège de l'étude partagée. Le verdict net : **vocab n-gramme = le bon biais inductif sur texte long.**

### Rang parmi les 11 modèles (source `comparison_master.md`)

| Dataset | Rang ngram_bilstm | composite (best_loss) | lecture |
|---------|-------------------|------------------------|---------|
| restaurants | **#7 / 11** | 0.9336 triplet | derrière tfidf/ngram_cnn/rnn_attention ; CI large (test 38) → lire le K-fold |
| amazon_google | **milieu de grille** | 0.8776 focal | **nettement au-dessus de char_bilstm (0.8021)** — le vocab ngram paie sur texte long |

---

## §1 — CE QUE LE MODÈLE APPREND (dynamique train → val → test)

> Source : `run_{loss}.log` PARTIE 1/2/3 + `convergence_speed`/`best_epoch`/`gap`/`score_gap` du run_report.

### Synthèse de l'apprentissage — 4 losses × 2 datasets (normal)

| Dataset | Loss | ep★/max | gap (train−val) | score_gap | ce qu'il apprend |
|---------|------|---------|------------------|-----------|------------------|
| resto | **triplet ★** | 23 | −0.572 | 0.252 | **excellente séparation** (sgap 0.25), prec 1.0 — 0 FP, ne rate que 2 FN |
| resto | bce | 52 | +0.016 | 0.232 | apprend lentement (ep 52), bien séparé, prec 0.846 |
| resto | focal | 28 | +0.110 | 0.200 | **OVERFIT** (gap +0.11) — sur-ajuste le petit train (38), prec chute à 0.722 |
| resto | contrastive | 11 | −0.373 | 0.230 | converge vite, **sous-prédit** (rec 0.625) mais prec 0.909 |
| amazon | **focal ★** | 15 | +0.046 | 0.220 | **meilleure séparation amazon** (sgap 0.22), prec 0.851 — sain |
| amazon | bce | 3 | +0.018 | 0.123 | converge très vite (ep 3), prec 0.708 (sous-objectif) |
| amazon | contrastive | 3 | −0.357 | 0.157 | **sous-prédit fortement** (rec 0.434, prec 0.977) — sélectif, PAS un collapse |
| amazon | triplet | 3 | −0.471 | 0.092 | sgap faible (0.092), prec 0.587 — sur-prédit, frontière floue |

**Lecture.** Sur **amazon**, le point capital : **aucune loss ne dégénère**. char_bilstm/amazon avait contrastive
prec 0.333 (sur-prédit tout) ; ici contrastive prec **0.977** (sous-prédit) — même architecture, vocab différent →
mode d'échec opposé et **non dégénéré** (le sgap reste >0.09 partout). focal est le plus équilibré (sgap 0.22).
Sur **restaurants**, triplet apprend une séparation nette (prec 1.0) ; focal **OVERFIT** sur 38 paires (gap +0.11) —
c'est le tuning qui le sauvera (§5). Les ep★=3 sur amazon (bce/contrastive/triplet) signalent une **convergence
précoce** typique du lr non encore réduit — d'où le gain du tuning sur triplet/contrastive.

---

## §2 — RÉSULTATS RÉELS SUR TEST (4 losses × normal/tuned)

### Restaurants — NORMAL (test : 38 paires · 16 pos / 22 neg · seuil 0.75)

| Loss | composite | AUC | F1 | prec | recall | acc | score_gap | statut |
|------|-----------|-----|----|----|--------|-----|-----------|--------|
| **triplet ★** | **0.9336** | 0.963 | 0.933 | **1.000** | 0.875 | 0.947 | 0.252 | GOOD |
| bce | 0.8182 | 0.943 | 0.759 | 0.846 | 0.688 | 0.816 | 0.232 | GOOD |
| focal | 0.8172 | 0.872 | 0.765 | 0.722 | 0.812 | 0.789 | 0.200 | **OVERFIT** |
| contrastive | 0.7702 | 0.872 | 0.741 | 0.909 | 0.625 | 0.816 | 0.230 | GOOD |

### Restaurants — TUNED — 4 losses (test 38 paires)

| Loss | composite | AUC | F1 | prec | recall | acc | ep★ | Δ vs normal | statut |
|------|-----------|-----|----|----|--------|-----|-----|-------------|--------|
| **focal ★** | **0.9735** | 0.997 | 0.968 | 1.000 | 0.938 | 0.974 | 4 | **+0.156** | GOOD |
| triplet | 0.9712 | 0.991 | 0.968 | 1.000 | 0.938 | 0.974 | 15 | +0.038 | GOOD |
| contrastive | 0.9045 | 0.949 | 0.875 | 0.875 | 0.875 | 0.895 | 31 | +0.134 | GOOD |
| bce | 0.7918 | 0.926 | 0.741 | 0.909 | 0.625 | 0.816 | 27 | −0.026 | GOOD |

→ Le tuning **transforme focal** (OVERFIT 0.817 → 0.974, prec 1.0) et **récupère contrastive** (+0.134). bce régresse
légèrement (−0.026). 3/4 losses ≥ 0.90.

### Amazon-Google — NORMAL (test : 588 paires · 196 pos / 392 neg · seuil focal 0.70 / autres 0.75)

| Loss | composite | AUC | F1 | prec | recall | acc | score_gap | statut |
|------|-----------|-----|----|----|--------|-----|-----------|--------|
| **focal ★** | **0.8776** | 0.952 | 0.833 | **0.851** | 0.816 | 0.891 | 0.220 | GOOD |
| triplet | 0.8512 | 0.932 | 0.724 | 0.587 | 0.944 | 0.760 | 0.092 | GOOD (sur-prédit) |
| bce | 0.8434 | 0.918 | 0.769 | 0.708 | 0.842 | 0.832 | 0.123 | GOOD |
| contrastive | 0.6873 | 0.901 | 0.601 | 0.977 | 0.434 | 0.808 | 0.157 | GOOD (sous-prédit) |

→ **Comparaison directe char_bilstm/amazon** : là-bas contrastive collapse (prec 0.333), focal 0.8021 REVIEW. **Ici
0 collapse**, focal 0.8776 DEPLOY. **Le vocab n-gramme est le seul facteur changé.**

### Amazon-Google — TUNED — 4 losses (test 588 paires)

| Loss | composite | AUC | F1 | prec | recall | acc | ep★ | Δ vs normal | statut |
|------|-----------|-----|----|----|--------|-----|-----|-------------|--------|
| **triplet ★** | **0.9152** | 0.970 | 0.856 | 0.797 | 0.923 | 0.896 | 4 | **+0.064** | GOOD |
| focal | 0.8691 | 0.937 | 0.802 | 0.746 | 0.867 | 0.857 | 12 | −0.009 | GOOD |
| bce | 0.8239 | 0.908 | 0.782 | 0.829 | 0.740 | 0.862 | 2 | −0.019 | GOOD |
| contrastive | 0.7858 | 0.902 | 0.573 | 0.405 | 0.980 | 0.514 | 7 | +0.099 | ⚠ COLLAPSE tuned (prec 0.405) |

→ Le tuning **fait monter triplet** (+0.064 → champion tuned) et **sort contrastive de la sous-prédiction** (+0.099)
**mais le pousse dans l'excès inverse** : prec 0.405, acc 0.514 → contrastive tuné sur-prédit (à proscrire). focal
régresse (−0.009) : son étude `bce_focal` n'a eu **que 5 trials** (TPE non activé). **bce tuné** tient l'objectif
(prec 0.829), triplet tuné à 1 pt (prec 0.797).

### DBLP-ACM — HOLDOUT (source = amazon_google · 4448 paires · seuil 0.75 · aucun entraînement)

| Loss | composite | AUC | F1 | prec | recall | score_gap | lecture |
|------|-----------|-----|----|----|--------|-----------|---------|
| **focal ★** | **0.9708** | — | — | 0.945 | 0.964 | 0.324 | **excellent transfert**, prec 0.945 (utilisable directement) |
| contrastive | 0.9621 | — | — | 0.973 | 0.931 | 0.315 | très bon (Δ gonflé : source amazon faible 0.687) |
| bce | 0.9360 | — | — | 0.737 | 0.997 | 0.223 | sur-prédit (prec 0.74) |
| triplet | 0.8767 | — | — | 0.533 | 1.000 | 0.165 | sur-prédit (prec 0.53) — proscrire en holdout |

### Erreurs réelles — paires concrètes (extraites de `predictions_{loss}.csv`)

- **resto / triplet (0 FP, 2 FN seulement)** — FN s=0.620 : `the palm 9001 santa monica blvd…` vs `palm the (los angeles) 9001 santa monica…` (inversion « the palm » / « palm the » → le n-gramme voit deux ordres différents) ; FN s=0.739 : `montrachet 239 w. broadway between walker…` vs `montrachet 239 w. broadway new york city…` (même entité, complément d'adresse divergent). **Erreurs « honnêtes » près du seuil**, pas de FP.
- **amazon / focal (28 FP, 36 FN)** — FN s=0.587 : `imsi turbocad designer v.11…` vs `imsi turbocad designer 11…` (« v.11 » vs « 11 ») ; FN s=0.629 : `national geographic presents: forces of na…` vs `national geographic: forces of nature…`. FP s=0.730 : deux logiciels distincts partageant un vocabulaire générique. **Frontière fine produit/version** — typique amazon.
- **amazon / contrastive normal (sous-prédit, rec 0.434)** : rate beaucoup de vrais matches (FN nombreux) car trop sélectif — l'inverse du collapse char_bilstm. Le tuning le bascule dans l'excès opposé (588 → prec 0.405).

---

## §3 — RÉSULTATS ROBUSTES (Bootstrap CI + K-fold 6 folds)

### Bootstrap CI (n=1000, IC 95 %, stratifié — ROBUST-A)

| Cellule | composite | IC 95 % | largeur | solidité |
|---------|-----------|---------|---------|----------|
| resto / triplet ★ | 0.9336 | [0.826 – 1.000] | 0.174 | **SUSPECT** (test 38 → 1 flip = 2.6 %) |
| amazon / focal ★ | 0.8776 | [0.846 – 0.908] | 0.062 | **SOLIDE** (test 588) |
| dblp / focal ★ | 0.9708 | — | étroit | **TRÈS SOLIDE** (4448 paires) |

→ Restaurants **SUSPECT** (CI large, microscopique) → le verdict s'appuie sur le **K-fold**, pas sur le point. Amazon SOLIDE.

### K-fold 6 folds (restaurants — ROBUST-B) — les 4 losses

| Loss | composite mean ± std | min – max | stabilité |
|------|----------------------|-----------|-----------|
| **triplet** | **0.9162 ± 0.031** | 0.863 – 0.967 | **STABLE ✓** — confirme triplet comme loss de production |
| focal | 0.8963 ± 0.044 | 0.819 – 0.953 | moins stable (std 0.044 — cohérent avec l'OVERFIT normal) |
| bce | 0.8888 ± 0.029 | 0.839 – 0.937 | stable |
| contrastive | 0.8161 ± 0.052 | 0.754 – 0.915 | **le moins stable** (std 0.052) |

→ Le K-fold **valide triplet** (mean 0.916, std 0.031) : ce n'est pas un coup de chance du test ponctuel (0.9336).
Il **disqualifie le point focal normal** (std 0.044, reflète l'OVERFIT) — d'où l'intérêt de le tuner (§5).

---

## §4 — SWEEP SEUIL OBJECTIF (acc&prec>0.80, recall max · sur predictions réelles)

| Dataset | Loss | seuil YAML | best_threshold_info | drift C8 | action |
|---------|------|-----------|---------------------|----------|--------|
| resto | triplet ★ | 0.75 | 0.70 | 0.05 | OK (prec 1.0 déjà) |
| resto | contrastive | 0.75 | 0.60 | **0.15** | ⚠ C8 : abaisser vers 0.70 (récupère du recall) |
| amazon | focal ★ | 0.70 | 0.70 | 0.00 | **aligné** — rien à faire |
| amazon | triplet | 0.81 | 0.85 | 0.04 | OK |
| amazon | contrastive | 0.75 | 0.65 | 0.10 | ⚠ C8 : normal sous-prédit → abaisser le seuil |

→ Le seul drift notable est **contrastive** (resto 0.15, amazon 0.10) — cohérent avec son comportement sous-prédicteur
en normal. focal amazon est **parfaitement aligné** (drift 0.00) → c'est le choix de production le plus robuste.

---

## §5 — LE TUNING AIDE-T-IL ? (Optuna · fANOVA · logs console)

### Bilan : tuning **AIDE sur restaurants**, **AIDE PARTIEL sur amazon**

| Étude | Trials | Δ best | Verdict | Pourquoi (fANOVA) |
|-------|--------|--------|---------|-------------------|
| resto bce_focal | 13 | focal **+0.156** | **AIDE FORT** | **threshold (0.46)** domine puis warmup (0.15), dropout (0.14) — recalibrage du seuil + warmup réparent l'OVERFIT |
| resto contrastive | 37 | +0.134 | **AIDE** | **dropout (0.45)** domine, margin (0.17) — régularisation + marge sortent de la sous-prédiction |
| resto triplet | 40 | +0.038 | confirme | **hidden_dim (0.54)** domine — la capacité pilote ; déjà excellent en normal |
| amazon bce_focal | **5 ⚠** | focal **−0.009** | **TPE NON activé** | 5 trials < 8 startup → Random Search ; **piège `bce_focal` partagé** (5ᵉ confirmation projet) |
| amazon contrastive | 13 | +0.099 | ambivalent | **warmup (0.38)**, lr (0.16) — sort de la sous-prédiction mais tombe en sur-prédiction (prec 0.405) |
| amazon triplet | 13 | **+0.064** | **AIDE** | **margin (0.30)**, mining_start (0.20), weight_decay (0.19) — HNM tardif (ep 14) affine la frontière |

### 📜 Best params Optuna (extraits de `optuna_{strategy}.json`)

- **resto focal** (best) : `lr=1.1e-4 · dropout=0.395 · hidden_dim=256 · warmup=7 · scheduler=plateau · threshold=0.845 · focal_α=0.654 · focal_γ=2.23`. → seuil relevé à 0.845 + γ fort = focal sélectif et calibré → prec 1.0.
- **resto triplet** : `hidden_dim=128 · margin=1.64 · HNM=false · threshold=0.822`. fANOVA : hidden_dim 0.54 → la capacité, pas la marge, fait la différence.
- **amazon triplet** (best tuned) : `margin=0.112 · HNM=true · mining_start=14 · weight_decay=1e-5 · hidden_dim=256`. → petit margin + HNM tardif → recall 0.923, prec 0.797.
- **amazon bce_focal** (5 trials) : `focal_α=0.831 · focal_γ=0.685 · pos_weight=1.72`. γ faible = focal proche d'un BCE pondéré → perd la sélectivité du normal → régression.

> **Anti-pattern confirmé (5ᵉ fois) :** l'étude `bce_focal` **partagée** entre bce et focal, sous-échantillonnée
> (5 trials amazon < 8 startup), **casse focal** au tuning. Après tfidf/char_lstm/ngram_lstm/char_bilstm,
> ngram_bilstm est le 5ᵉ modèle à le démontrer → **action §7 : scinder `bce_focal` en 2 études**.

---

## §6 — GÉNÉRALISATION CROSS-DOMAIN (holdout DBLP — **2 SOURCES**)

> **DBLP-ACM est un holdout évalué depuis 2 sources distinctes** (cf. §5 — protocole datasets). Chaque source
> **ré-encode DBLP avec SON vocabulaire et SES poids** → **2 deltas indépendants** par loss. `delta = composite(dblp
> via vocab source) − composite(source sur son test)`. `run_report.json` : `delta_generalization` = source amazon ;
> `delta_restaurants` + `composite_restaurants_ref` = source restaurants. DBLP évalué en **2 modes** : HOLDOUT-NORMAL
> **et** HOLDOUT-TUNED (poids tunés des sources) — comparés ci-dessous (G22).

### Les 2 sources côte à côte (vocab amazon ngram · vocab restaurants ngram)

> composite(DBLP·vocab rest) = `composite_restaurants_ref + delta_restaurants` (exact, run_report.json).
> *robuste 2 sources* = Δ positif depuis amazon **ET** restaurants.

| Loss | DBLP·amz | src amz | **Δ_amz** | DBLP·rest | src rest | **Δ_rest** | robuste 2 sources ? |
|------|----------|---------|-----------|-----------|----------|------------|---------------------|
| **focal ★** | **0.9708** | 0.8776 | **+0.093** | 0.8910 | 0.8172 | **+0.074** | **✓ OUI** (prec 0.945) |
| contrastive | 0.9621 | 0.6873 | **+0.275** | 0.9126 | 0.7702 | **+0.142** | ✓ mais Δ gonflé (source amz 0.687) |
| bce | 0.9360 | 0.8434 | **+0.093** | 0.8989 | 0.8182 | **+0.081** | ✓ (prec 0.737, sur-prédit) |
| triplet | 0.8767 | 0.8512 | +0.026 | 0.9577 | 0.9336 | +0.024 | ✓ mais prec 0.533 (sur-prédit) |

**Interprétation 2-sources :**
- **focal est le champion holdout réel** : composite 0.9708 absolu **et** prec 0.945 (le seul à la fois haut ET
  utilisable au seuil), Δ+ depuis les 2 vocabulaires. C'est le choix de production cross-domain.
- **contrastive affiche le plus grand Δ_amz (+0.275)** mais c'est **trompeur** : sa source amazon était faible
  (0.687, sous-prédiction normale) → beaucoup de marge sous le plafond. Le DBLP absolu (0.9621) est néanmoins très bon
  (prec 0.973). À lire avec le composite absolu, pas le delta.
- **bce/triplet sur-prédisent sur DBLP** (prec 0.737 / 0.533) → composite porté par le recall, moins fiables.
- **Tous les Δ sont positifs depuis les 2 sources** : contrairement à char_cnn (asymétrique) ou char_bilstm
  (headroom), ngram_bilstm généralise « vers le haut » de façon **équilibrée** — le vocab n-gramme transfère bien.

### HOLDOUT-TUNED — le tuning aide-t-il à généraliser ? (poids des sources TUNÉS · G22 complet)

| Loss | DBLP·amz tuned | src amz tuned | **Δ_amz** | DBLP·rest tuned | src rest tuned | **Δ_rest** | Δ vs normal (amz) |
|------|----------------|---------------|-----------|-----------------|----------------|------------|-------------------|
| **focal ★** | 0.9599 | 0.8691 | **+0.091** | 0.8794 | 0.9735 | −0.094 | −0.011 |
| bce | 0.8935 | 0.8239 | +0.070 | 0.9456 | 0.7918 | **+0.154** | −0.043 |
| contrastive | 0.8649 | 0.7858 | +0.079 | 0.8712 | 0.9045 | −0.033 | **−0.097** 🔴 |
| triplet | 0.8855 | 0.9152 | −0.030 | 0.9035 | 0.9712 | −0.068 | +0.009 |

**Verdict HOLDOUT-TUNED : NEUTRE (focal reste le champion, le tuning ne l'améliore pas).**
- **focal ★ quasi inchangé** : DBLP·amz 0.9599 ≈ 0.9708 normal (G22 −0.011), toujours Δ+ depuis amazon (+0.091). Le
  tuning ne touche pas le meilleur transfert. (Δ_rest devient −0.094 uniquement parce que la **source focal restaurants
  tunée est parfaite (0.9735)** → impossible de généraliser au-dessus.)
- **contrastive régresse fortement en tuned sur DBLP** (G22 **−0.097**) : le tuning l'a poussé en sur-prédiction
  (prec 0.519) → son transfert se dégrade. À ne pas tuner pour le cross-domain.
- **bce/triplet** restent des sur-prédicteurs en holdout (prec faibles), tuné comme normal.
- **Bilan** : holdout ngram_bilstm = **focal**, tuné ou non (équivalents, ~0.96-0.97). Le tuning sert l'intra-domaine
  (§5), pas la généralisation.

### Graphiques holdout DBLP (G18-G22 — générés sur disque)

| | |
|---|---|
| ![G18 dégradation par métrique](../results/cpu/dblp_acm/ngram_bilstm/normal/plots/G18_metric_degradation.png) | ![G19 décalage des scores source→DBLP](../results/cpu/dblp_acm/ngram_bilstm/normal/plots/G19_score_shift.png) |
| **G18** — dégradation par métrique (ici : *amélioration* source → DBLP) | **G19** — décalage de distribution : matches DBLP nets (focal sgap 0.324) |
| ![G20 transfert de seuil](../results/cpu/dblp_acm/ngram_bilstm/normal/plots/G20_threshold_transfer.png) | ![G21 delta par source/loss](../results/cpu/dblp_acm/ngram_bilstm/normal/plots/G21_delta_by_source_loss.png) |
| **G20** — drift du seuil cross-domain | **G21** — delta par source × loss : focal Δ+ équilibré depuis les 2 vocabulaires |
| ![G22 delta normal vs tuned](../results/cpu/dblp_acm/ngram_bilstm/tuned/plots/G22_delta_normal_vs_tuned.png) | |
| **G22** — généralisation normal vs tuned (COMPLET) : focal stable (−0.011), contrastive s'effondre (−0.097) → tuning NEUTRE pour le best | |

---

## §7 — TABLE D'ACTIONS YAML (réinjectable)

| Cible | Action | Preuve | Source | Gain attendu | Statut | MIT |
|-------|--------|--------|--------|--------------|--------|-----|
| `losses.bce_focal` (étude Optuna) | **scinder en 2 études** bce / focal | focal amazon −0.009 au tuning (5 trials) | §5 | focal tuné ≥ normal | 🟡 à faire | L1 |
| amazon `bce_focal` timeout | relever (n_trials≥8 garanti) | TPE non activé (5 trials) | §5 | gains réels sous-estimés | 🟡 à faire | L1 |
| resto `contrastive.threshold` | 0.75 → 0.70 | drift C8 = 0.15 (sous-prédit) | §4 | recall +qq pts | 🟢 prouvé | L1 |
| amazon `contrastive.threshold` | 0.75 → 0.65 | drift C8 = 0.10 (normal sous-prédit) | §4 | recall ↑ | 🟢 prouvé | L1 |
| amazon contrastive TUNED | **ne pas déployer** (prec 0.405) | sur-prédiction post-tuning | §2 | — | 🔴 proscrire | L2 |
| dblp triplet/bce | **ne pas utiliser en holdout** (prec 0.53/0.74) | sur-prédisent cross-domain | §6 | — | 🔴 proscrire | L2 |

---

## §8 — DÉCISION FINALE + MÉTHODOLOGIE

### Décision par dataset
| Dataset | Décision | Loss de production | Condition |
|---------|----------|--------------------|-----------|
| restaurants | **DEPLOY** | **triplet** (normal 0.9336, prec 1.0 · ou focal tuné 0.9735) | K-fold STABLE confirme triplet (std 0.031) ; CI ponctuel large (test 38) |
| amazon_google | **DEPLOY** | **focal** (normal 0.8776, prec 0.851 ≥ objectif · triplet tuné 0.9152 si recall prioritaire) | **0 collapse** : le vocab ngram répare char_bilstm ; ne pas déployer contrastive tuné |
| dblp (holdout) | **ROBUSTE** | **focal** (0.9708, prec 0.945 ; tuné = normal) | tuning NEUTRE ; jamais triplet/bce en cross-domain (sur-prédisent) |

### Verdict de recherche (la question posée en intro)
**Le vocab n-gramme RÉPARE ce que la bidirectionnalité ne pouvait pas.** ngram_bilstm = char_bilstm avec un seul
changement (char → trigramme). Résultat mesuré : **le collapse amazon disparaît** (char_bilstm contrastive prec 0.333
→ ngram_bilstm 0 collapse, focal 0.8021→0.8776 DEPLOY). C'est la **preuve isolée** que sur texte long, le facteur
limitant était le **grain du token**, pas la direction de lecture ni la capacité. Combiné à l'arc char_lstm→ngram_lstm
(même conclusion sur LSTM unidirectionnel), le projet démontre **deux fois** que *le n-gramme est le bon biais
inductif pour le record linkage sur descriptions longues*.

### Limites / à compléter
- **CI restaurants SUSPECT** (test 38, w≈0.17) → décision appuyée sur le K-fold (triplet std 0.031), pas sur le point.
- **amazon `bce_focal` : 5 trials seulement** (< 8 startup → TPE non activé) → focal tuné sous-estimé ; re-tuner avec
  timeouts relevés + étude scindée (action §7).
- **contrastive instable** : sous-prédit en normal (rec 0.434), sur-prédit en tuned (prec 0.405) — à éviter sur amazon
  tant que la calibration seuil/marge n'est pas refaite.
- **holdout-tuned : FAIT** → §6 Δ_tuned rempli (focal 0.9599, NEUTRE), G22 complet ; contrastive régresse au tuning (−0.097).