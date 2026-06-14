---
model: rnn_attention
complexite: ★★★★
mit: L2
vocab: ngram
score_formula: (cosine(A,B) + 1) / 2
champion_loss_objectif: focal   # focal (resto + amazon + dblp) — la loss qui porte l'architecture
objectif: "accuracy>0.80 ET precision>0.80, recall max"
datasets:
  restaurants:
    decision: DEPLOY
    best_loss: focal
    composite: 0.9148
    auc: 0.9740
    f1: 0.8750
    recall: 0.8750
    prec: 0.8750
    acc: 0.8950
    objectif_atteint: true          # focal (prec 0.875) · bce (0.857) · contrastive (1.0) · triplet (0.923) — les 4 ✓
    ci_status: SUSPECT              # test 38 (w≈0.17) MAIS K-fold focal/bce TRÈS STABLE (std 0.028-0.034)
    tuned: true
    tuned_best_loss: bce
    tuned_composite: 0.9312
    tuning_verdict: AIDE_LEGER      # bce +0.077 (rec→1.0) · focal +0.016 · triplet +0.060 · contrastive +0.060
    tuned_metrics:                  # 4 losses complètes (test 38) — pour dashboard
      bce:         {comp: 0.9312, auc: 0.986, f1: 0.842, prec: 0.727, recall: 1.000, acc: 0.842, sgap: 0.187, ep: 4,  statut: GOOD, delta: +0.077}
      focal:       {comp: 0.9306, auc: 0.986, f1: 0.903, prec: 0.933, recall: 0.875, acc: 0.921, sgap: 0.239, ep: 7,  statut: GOOD, delta: +0.016}
      contrastive: {comp: 0.8878, auc: 0.974, f1: 0.839, prec: 0.867, recall: 0.812, acc: 0.868, sgap: 0.287, ep: 44, statut: GOOD, delta: +0.060}
      triplet:     {comp: 0.9249, auc: 0.972, f1: 0.903, prec: 0.933, recall: 0.875, acc: 0.921, sgap: 0.307, ep: 15, statut: GOOD, delta: +0.060}
  amazon_google:
    decision: REVIEW              # 2 collapses (contrastive prec 0.333, triplet 0.39) ; bce OVERFIT ; tuning DÉGÉNÉRÉ (3 trials)
    best_loss: bce
    composite: 0.8460
    auc: 0.9120
    f1: 0.7900
    recall: 0.8270
    prec: 0.7570
    acc: 0.8540
    objectif_atteint: false         # bce prec 0.757 · focal prec 0.775 — AUCUNE loss ne tient prec>0.80 (normal ni tuned)
    ci_status: SOLIDE               # bce/focal SOLIDE (w≈0.07) ; contrastive collapse TRÈS SOLIDE (illusion)
    tuned: true
    tuned_best_loss: focal
    tuned_composite: 0.8295
    tuning_verdict: ECHEC           # bce_focal=3 trials (TPE NON activé) → bce RÉGRESSE −0.120, focal −0.005 ; reste REVIEW
    tuned_metrics:                  # 4 losses complètes (test 588) — pour dashboard
      bce:         {comp: 0.7260, auc: 0.801, f1: 0.644, recall: 0.740, prec: 0.571, acc: 0.728, sgap: 0.134, ep: 4,  statut: RÉGRESSION, delta: -0.120}
      focal:       {comp: 0.8295, auc: 0.913, f1: 0.771, recall: 0.781, prec: 0.761, acc: 0.845, sgap: 0.263, ep: 22, statut: OVERFIT, delta: -0.005}
      contrastive: {comp: 0.8166, auc: 0.896, f1: 0.674, recall: 0.944, prec: 0.524, acc: 0.696, sgap: 0.144, ep: 10, statut: GOOD (sort du collapse), delta: +0.096}
      triplet:     {comp: 0.7749, auc: 0.850, f1: 0.633, recall: 0.908, prec: 0.486, acc: 0.650, sgap: 0.120, ep: 2,  statut: GOOD (sur-prédit), delta: +0.014}
  dblp_holdout:
    decision: ROBUSTE
    best_loss: focal
    composite: 0.9480
    acc: 0.9300
    prec: 0.8640
    recall: 0.9630
    n_sources: 2                    # DBLP évalué via vocab amazon ET vocab restaurants
    delta_normal: 0.114000          # composite(dblp focal 0.9480) − composite(source focal amazon 0.8340)
    delta_tuned: 0.094900           # composite(dblp tuned focal 0.9244) − composite(source amazon focal tuned 0.8295)
    tuning_holdout_verdict: NEUTRE  # focal tuné DBLP 0.9244 ≈ 0.9480 normal (G22 −0.024) ; bce +0.002, autres ≈0
    source_dataset: amazon_google
    verdict: ROBUSTE                # focal best composite (0.948, prec 0.864) ; bce seul Δ+ FRANC depuis les 2 sources
    sources:                        # 2-source holdout — delta par source × loss
      amazon_google:
        bce:         {dblp: 0.8921, src: 0.8460, delta: +0.046}
        focal:       {dblp: 0.9480, src: 0.8340, delta: +0.114}
        contrastive: {dblp: 0.8638, src: 0.7206, delta: +0.143}   # prec 0.50 — collapse propagé
        triplet:     {dblp: 0.8839, src: 0.7613, delta: +0.123}   # prec 0.565 — sur-prédit
      restaurants:
        bce:         {dblp: 0.8839, src: 0.8541, delta: +0.030}
        focal:       {dblp: 0.8826, src: 0.9148, delta: -0.032}   # source focal resto forte (0.9148) → headroom, ne peut monter
        contrastive: {dblp: 0.9142, src: 0.8276, delta: +0.087}
        triplet:     {dblp: 0.9276, src: 0.8651, delta: +0.062}
    sources_tuned:                  # 2-source holdout TUNED (poids + vocab source TUNÉS)
      amazon_google:
        bce:         {dblp: 0.8939, src: 0.7260, delta: +0.168}   # Δ gonflé : source bce tunée a régressé (0.726)
        focal:       {dblp: 0.9244, src: 0.8295, delta: +0.095}
        contrastive: {dblp: 0.8603, src: 0.8166, delta: +0.044}   # prec 0.513 — collapse persiste
        triplet:     {dblp: 0.8766, src: 0.7749, delta: +0.102}
      restaurants:
        bce:         {dblp: 0.8691, src: 0.9312, delta: -0.062}
        focal:       {dblp: 0.8920, src: 0.9306, delta: -0.039}
        contrastive: {dblp: 0.9142, src: 0.8878, delta: +0.026}
        triplet:     {dblp: 0.8947, src: 0.9249, delta: -0.030}
    delta_tuned_vs_normal:          # G22 — composite(dblp tuned) − composite(dblp normal), source amazon
      bce: +0.0017
      focal: -0.0236
      contrastive: -0.0035
      triplet: -0.0074
    champion_cross_source: bce      # seul Δ+ depuis les 2 sources SANS collapse ni headroom (focal best composite mais Δ_rest<0)
champion_par_dataset:
  restaurants: focal
  amazon_google: focal              # best (REVIEW) — aucune loss ne tient l'objectif
  dblp_holdout: focal
tuning:
  disponible: [amazon_google, restaurants]
  manquant: []
  optuna_trials:
    amazon_google: {bce_focal: 3, contrastive: 6, triplet: 9}    # ⚠ DÉGÉNÉRÉ : bce_focal=3, contrastive=6 < 8 startup → TPE NON activé
    restaurants:   {bce_focal: 17, contrastive: 35, triplet: 28}
  tpe_actif: partiel              # restaurants OUI · amazon NON (3-9 trials < n_startup 8 → Random Search)
runs_disponibles:
  restaurants: {normal: true, tuned: true, cv: true}
  amazon_google: {normal: true, tuned: true, cv: false}
  dblp_acm: {holdout_normal: true, holdout_tuned: true}
date_audit: 2026-06-13
---

# rnn_attention — BiGRU + Self-Attention Siamese (★★★★ · MIT L2)

> **Encodeur** : `nn.Embedding(ngram_vocab, 64, padding_idx=0)` → **BiGRU** (hidden=128, 2 couches,
> **bidirectionnel**) → **MultiheadAttention** (self-attention Q=K=V, **num_heads=4**, `key_padding_mask`) →
> pooling masqué → projection → `F.normalize` L2 → **score = `(cosine(A,B)+1)/2`**. Vocab **n-gramme**
> (trigrammes char, emb_dim **64**). Ajoute vs ngram_rnn : **bidirectionnalité + self-attention** (pondère les
> sorties BiGRU par importance contextuelle) + **Hard Negative Mining** (HNM, triplet, `mining_start_epoch=10`).
>
> **Comment lire cette fiche** : §1.0 = *comment* le texte traverse le modèle · §1 = ce qu'il *apprend* ·
> §2 = résultats *réels* test · §3 = *robustes* (CI + K-fold) · §4 = seuil objectif · §5 = le *tuning* aide-t-il ·
> §6 = *généralise*-t-il (holdout 2 sources) · §7 = actions · §8 = décision.
>
> **Thèse de la fiche — l'attention brille sur le texte court, échoue sur le long ; et un tuning DÉGÉNÉRÉ ne sauve
> rien.** rnn_attention est le modèle le plus « riche » côté encodeur (BiGRU + multi-head attention + HNM).
> Sur **restaurants** (texte court structuré), cette richesse paie : focal 0.9148, **4/4 losses GOOD**, et surtout
> **K-fold parmi les plus stables du projet** (focal 0.949±0.034, bce 0.944±0.028) → DEPLOY franc. Sur **amazon**
> (descriptions longues, bruitées), l'attention **ne prévient PAS le collapse metric-learning** : contrastive
> s'effondre totalement (**392 FP, prec 0.333, sgap 0.019, convergé en 1 époque**), triplet near-collapse (prec 0.39).
> Pire, le **HNM ne se déclenche jamais** (`mining_start_epoch=10` mais le collapse arrive à l'époque 1) → le garde-fou
> conçu pour ça est hors-jeu. Seuls bce/focal tiennent (~0.84) mais bce OVERFIT. **Et le tuning amazon est DÉGÉNÉRÉ**
> (`bce_focal` = 3 trials, TPE jamais activé → Random Search) → bce **régresse −0.120**, amazon reste **REVIEW**.
> C'est le **contre-exemple exact de ngram_rnn** (#8, tuning propre et décisif). En cross-domain, focal généralise
> bien (dblp 0.948).

---

## §1.0 — ARCHITECTURE PAS-À-PAS (comment une paire traverse le modèle)

> Trace du forward réel (`models/rnn_attention.py` `encode()` → `SiameseBase.forward()`), dimensions pour
> `emb_dim=64`, `hidden_dim=128`, `num_heads=4`. La colonne **pourquoi** est ancrée sur une preuve de CET audit.

| # | Étape (code) | Transformation des dimensions | Pourquoi (preuve audit) |
|---|--------------|-------------------------------|--------------------------|
| 1 | **clean** `_clean_text` | `"Art's Deli"` → `"art's deli"` | NFC + lowercase ; amazon `strip_html` + `min_token=2` |
| 2 | **tokenize n-gramme** `_tokenize` | `"katsu"` → `[ka,at,ts,su, kat,ats,tsu]` | vocab **n-gramme de CARACTÈRES** (n∈[2,3]), pas des mots |
| 3 | **ids + pad + mask** | `[batch, seq_len]` (PAD_IDX=0) + `key_padding_mask` | le masque PAD sert AUSSI à l'attention (étape 6) [R06] |
| 4 | **Embedding** `nn.Embedding(V,64,pad=0)` | `[batch, seq_len]` → `[batch, seq_len, 64]` | emb_dim **64** (plus petit que les autres ngram à 128) — l'attention compense la capacité |
| 5 | **BiGRU** `nn.GRU(64,128,layers=2,bidirectional)` | `[batch, seq_len, 64]` → `[batch, seq_len, 256]` | **256 = 128×2** : forward ‖ backward, 2 gates (reset/update). MIT L1/L2 : BPTT bidirectionnel |
| 6 | **Self-Attention** `nn.MultiheadAttention(256, heads=4)` | `[batch, seq_len, 256]` → `[batch, seq_len, 256]` pondéré | Q=K=V = sorties BiGRU ; **4 têtes** pondèrent les tokens par importance contextuelle ; `key_padding_mask` ignore les PAD. MIT L2 — c'est CE qui aide restaurants (texte court structuré) et **ne suffit pas** sur amazon (§2) |
| 7 | **pool masqué + projection** | `[batch, seq_len, 256]` → `[batch, 128]` | agrégation masquée des sorties d'attention → espace Siamese 128 |
| 8 | **F.normalize** `p=2, dim=1` [R01] | `[batch, 128]` → `[batch, 128]` sur l'hypersphère | metric learning : distance angulaire (cosine) — contrat R01 |
| 9 | **forward Siamese** [R02] | `encode(A), encode(B)` → `cosine` → `(cosine+1)/2` | poids **partagés** A/B ; score ∈ [0,1] |

**+ en entraînement uniquement :** **Hard Negative Mining (HNM)** sur triplet — sélectionne le négatif le plus dur,
**à partir de `mining_start_epoch=10`**. ⚠ **Preuve d'audit** : sur amazon, contrastive/triplet collapsent dès
l'**époque 1-2** (§1) → le HNM (prévu ep 10) **ne se déclenche jamais** → le garde-fou est inutile faute de timing.

**Pourquoi l'attention ici (ancré sur le contraste restaurants/amazon).** L'attention pondère les n-grammes
importants : sur **restaurants** (noms/adresses courts, structurés), elle isole les tokens discriminants → 4/4 GOOD,
K-fold le plus stable. Sur **amazon** (descriptions longues, bruitées HTML/prix), l'attention se disperse et **ne
remplace pas une marge metric-learning calibrée** → contrastive collapse (prec 0.333). L'attention ajoute du pouvoir
*représentationnel*, pas de la *robustesse de séparation* — comme la bidirectionnalité de char_bilstm (#6).

---

## §0 — SYNTHÈSE & DÉCISION

| Dataset | Décision | best_loss (composite) | champion objectif (acc&prec>0.80) | En une phrase |
|---------|----------|-----------------------|-----------------------------------|---------------|
| **restaurants** | **DEPLOY** | focal 0.9148 (acc 0.895 / prec 0.875 / rec 0.875) | **les 4 losses** ✓ | l'attention brille sur texte court : 4/4 GOOD, **K-fold le plus stable** (focal 0.949±0.034) |
| **amazon_google** | **REVIEW** | bce 0.8460 (acc 0.854 / prec 0.757 / rec 0.827) | **aucune** (bce 0.757, focal 0.775 < 0.80) | **2 collapses** (contrastive prec 0.333, triplet 0.39) ; **tuning DÉGÉNÉRÉ** (3 trials) → reste REVIEW |
| **dblp (holdout)** | **ROBUSTE** | focal 0.9480 · Δ_amz=+0.114 | focal (prec 0.864) | focal généralise bien ; bce seul Δ+ symétrique 2 sources ; **tuning NEUTRE** |

**Verdict modèle.** rnn_attention est l'encodeur le plus expressif du projet (BiGRU + self-attention 4 têtes + HNM),
et il illustre deux limites nettes. **(1) L'attention n'est pas un correctif de collapse** : sur amazon, contrastive
s'effondre totalement (392 FP, prec 0.333, sgap 0.019, **convergé en 1 époque**) et triplet near-collapse (prec 0.39).
Le **HNM censé y remédier ne se déclenche jamais** (`mining_start_epoch=10` vs collapse à l'ep 1). **(2) Un tuning
dégénéré ne sauve rien** : l'étude amazon `bce_focal` n'a tourné que **3 trials** (TPE non activé → Random Search), et
bce **régresse −0.120** → amazon reste **REVIEW**. C'est le miroir inverse de ngram_rnn (#8), où un tuning propre
(20-67 trials) réparait le collapse. **En revanche, sur restaurants (texte court), l'attention est excellente et la
plus STABLE en K-fold** (focal 0.949±0.034, bce 0.944±0.028) → DEPLOY franc, 4/4 losses tiennent l'objectif. Et le
holdout focal généralise très bien (0.948, prec 0.864).

### Rang parmi les 11 modèles (source `comparison_master.md`)

| Dataset | Rang rnn_attention | composite (best_loss) | lecture |
|---------|--------------------|------------------------|---------|
| restaurants | **haut de grille** | 0.9148 focal · K-fold 0.949 | l'un des plus stables — l'attention paie sur texte court |
| amazon_google | **bas de grille (REVIEW)** | 0.8460 bce | collapses metric + tuning dégénéré → pas déployable en l'état |

---

## §1 — CE QUE LE MODÈLE APPREND (dynamique train → val → test)

> Source : `run_{loss}.log` PARTIE 1/2/3 + `convergence_speed`/`best_epoch`/`gap`/`score_gap` du run_report.

### Synthèse de l'apprentissage — 4 losses × 2 datasets (normal)

| Dataset | Loss | ep★ | gap (train−val) | score_gap | ce qu'il apprend |
|---------|------|-----|------------------|-----------|------------------|
| resto | **focal ★** | 5 | −0.373 | 0.234 | converge vite, **bien séparé** (sgap 0.234), prec 0.875 — sain |
| resto | triplet | 22 | −0.525 | 0.284 | meilleure séparation (sgap 0.284), prec 0.923 |
| resto | contrastive | 4 | −0.435 | 0.283 | prec 1.0 (0 FP) mais recall 0.688 |
| resto | bce | 7 | −0.312 | 0.252 | prec 0.857, équilibré |
| amazon | bce (best) | 49 | **+0.136** | 0.292 | bien séparé MAIS **OVERFIT** (gap +0.136) — prec 0.757 |
| amazon | focal | 46 | +0.081 | 0.211 | prec 0.775 (sous-objectif), proche bce |
| amazon | **contrastive** | **1** | −0.375 | **0.019** | **COLLAPSE total** : converge ep 1 → tout à ~1.0 (prec 0.333, 392 FP) |
| amazon | triplet | **2** | −0.360 | 0.114 | near-collapse (prec 0.39) — sur-prédit, HNM jamais déclenché |

**Lecture.** Sur **restaurants**, l'attention donne 4/4 losses saines et bien séparées (sgap 0.23-0.28). Sur **amazon**,
le contraste est brutal : **contrastive converge en 1 époque vers un collapse** (sgap 0.019, distributions match/
non-match confondues) — la self-attention sur descriptions longues+bruitées n'isole pas de signal stable, et la marge
contrastive cède. triplet collapse aussi (ep 2). **Le HNM (`mining_start_epoch=10`) arrive trop tard** : à l'ep 10 le
modèle a déjà collapsé. Seuls bce/focal résistent mais bce OVERFIT (gap +0.136, ep 49).

---

## §2 — RÉSULTATS RÉELS SUR TEST (4 losses × normal/tuned)

### Restaurants — NORMAL (test : 38 paires · 16 pos / 22 neg · seuil 0.85)

| Loss | composite | AUC | F1 | prec | recall | acc | score_gap | statut |
|------|-----------|-----|----|----|--------|-----|-----------|--------|
| **focal ★** | **0.9148** | 0.974 | 0.875 | 0.875 | 0.875 | 0.895 | 0.234 | GOOD |
| triplet | 0.8651 | 0.960 | 0.828 | 0.923 | 0.750 | 0.868 | 0.284 | GOOD |
| contrastive | 0.8276 | 0.911 | 0.815 | 1.000 | 0.688 | 0.868 | 0.283 | GOOD (prec 1.0) |
| bce | 0.8541 | 0.960 | 0.800 | 0.857 | 0.750 | 0.842 | 0.252 | GOOD |

### Restaurants — TUNED — 4 losses (test 38 paires)

| Loss | composite | AUC | F1 | prec | recall | acc | ep★ | Δ vs normal | statut |
|------|-----------|-----|----|----|--------|-----|-----|-------------|--------|
| **bce ★** | **0.9312** | 0.986 | 0.842 | 0.727 | 1.000 | 0.842 | 4  | +0.077 | GOOD |
| focal | 0.9306 | 0.986 | 0.903 | 0.933 | 0.875 | 0.921 | 7  | +0.016 | GOOD |
| triplet | 0.9249 | 0.972 | 0.903 | 0.933 | 0.875 | 0.921 | 15 | +0.060 | GOOD |
| contrastive | 0.8878 | 0.974 | 0.839 | 0.867 | 0.812 | 0.868 | 44 | +0.060 | GOOD |

→ Tuning **AIDE modérément** (toutes ≥ 0). bce monte (recall→1.0) mais perd en precision (0.727) ; **focal tuné reste
le plus équilibré** (prec 0.933, acc 0.921). 4/4 losses ≥ 0.88.

### Amazon-Google — NORMAL (test : 588 paires · 196 pos / 392 neg · seuil 0.70)

| Loss | composite | AUC | F1 | prec | recall | acc | score_gap | statut |
|------|-----------|-----|----|----|--------|-----|-----------|--------|
| **bce ★** | **0.8460** | 0.912 | 0.790 | 0.757 | 0.827 | 0.854 | 0.292 | **OVERFIT** (gap +0.136) |
| focal | 0.8340 | 0.907 | 0.783 | 0.775 | 0.791 | 0.854 | 0.211 | GOOD |
| triplet | 0.7613 | 0.862 | 0.556 | 0.390 | 0.969 | 0.485 | 0.114 | near-collapse (prec 0.39) |
| contrastive | 0.7206 | 0.802 | 0.500 | **0.333** | 1.000 | 0.333 | **0.019** | ⚠ **COLLAPSE** (392 FP) |

### Amazon-Google — TUNED — 4 losses (test 588 paires) — ⚠ tuning dégénéré (3-9 trials)

| Loss | composite | AUC | F1 | prec | recall | acc | ep★ | Δ vs normal | statut |
|------|-----------|-----|----|----|--------|-----|-----|-------------|--------|
| **focal ★** | **0.8295** | 0.913 | 0.771 | 0.761 | 0.781 | 0.845 | 22 | −0.005 | **OVERFIT** |
| contrastive | 0.8166 | 0.896 | 0.674 | 0.524 | 0.944 | 0.696 | 10 | +0.096 | sort du collapse (prec 0.524) |
| triplet | 0.7749 | 0.850 | 0.633 | 0.486 | 0.908 | 0.650 | 2  | +0.014 | sur-prédit |
| bce | 0.7260 | 0.801 | 0.644 | 0.571 | 0.740 | 0.728 | 4  | **−0.120** | **RÉGRESSION** (Random Search) |

→ **Tuning ÉCHOUE sur amazon** : `bce_focal` n'a eu que **3 trials** (TPE jamais activé) → bce s'effondre −0.120
(mauvais tirage Random + piège `bce_focal`). contrastive sort partiellement du collapse (+0.096) mais reste à prec
0.524. **Aucune loss ne tient l'objectif** → amazon reste **REVIEW**. **Action §7 : re-tuner amazon avec timeouts
relevés** (n_trials ≥ 8 garanti).

### DBLP-ACM — HOLDOUT (source = amazon_google · 4448 paires · aucun entraînement)

| Loss | composite | prec | recall | score_gap | lecture |
|------|-----------|------|--------|-----------|---------|
| **focal ★** | **0.9480** | 0.864 | 0.963 | 0.317 | **excellent transfert**, prec 0.864 utilisable |
| triplet | 0.8839 | 0.565 | 1.000 | 0.193 | sur-prédit (prec 0.565) |
| bce | 0.8921 | 0.846 | 0.875 | 0.296 | sain, Δ+ symétrique |
| contrastive | 0.8638 | 0.500 | 1.000 | 0.032 | collapse propagé (prec 0.50) |

### Erreurs réelles — paires concrètes (extraites de `predictions_{loss}.csv`)

- **amazon / contrastive normal = COLLAPSE (392 FP, 0 FN)** : `print explosion deluxe 3.0 (mac)…` vs `upg conn sec
  shell 2007…` scoré **0.923** (FP) ; `ghostsurf platinum 2006…` vs `clifford the big red dog…` scoré 0.965. → produits
  totalement différents notés ~match : le modèle prédit **tout** positif (prec 0.333). Preuve visuelle du collapse.
- **resto / focal (2 FP, 2 FN seulement)** : FN s=0.835 `the palm 9001 santa monica…` vs `palm the (los angeles)…`
  (inversion « the palm »/« palm the ») ; FP s=0.882 `thelma's kitchen…` vs `nuevo laredo cantina…` (vocabulaire
  d'adresse partagé). **Erreurs fines près du seuil** — modèle sain.

---

## §3 — RÉSULTATS ROBUSTES (Bootstrap CI + K-fold 6 folds)

### Bootstrap CI (n=1000, IC 95 %, stratifié — ROBUST-A)

| Cellule | composite | IC 95 % | largeur | solidité |
|---------|-----------|---------|---------|----------|
| resto / focal ★ | 0.9148 | [0.821 – 0.988] | 0.167 | SUSPECT (test 38) — mais K-fold STABLE |
| amazon / bce ★ | 0.8460 | [0.812 – 0.878] | 0.066 | **SOLIDE** mais OVERFIT |
| amazon / contrastive | 0.7206 | [0.706 – 0.736] | 0.030 | CI étroit **sur un collapse** (prec 0.333) — CI ne le détecte pas |
| dblp / focal ★ | 0.9480 | — | étroit | **TRÈS SOLIDE** (4448 paires) |

### K-fold 6 folds (restaurants — ROBUST-B) — les 4 losses

| Loss | composite mean ± std | min – max | stabilité |
|------|----------------------|-----------|-----------|
| **focal** | **0.9493 ± 0.034** | 0.890 – 0.988 | **TRÈS STABLE ✓** — le plus haut + régulier |
| bce | 0.9439 ± 0.028 | 0.885 – 0.970 | **TRÈS STABLE ✓** |
| triplet | 0.9243 ± 0.033 | 0.892 – 0.987 | stable |
| contrastive | 0.8793 ± 0.052 | 0.813 – 0.975 | moins stable |

→ Le K-fold **confirme la solidité restaurants** : focal 0.949±0.034, bce 0.944±0.028 — **parmi les plus stables des
11 modèles**. L'attention sur texte court n'est pas un coup de chance du test ponctuel. → DEPLOY confiant.

---

## §4 — SWEEP SEUIL OBJECTIF (acc&prec>0.80, recall max · sur predictions réelles)

| Dataset | Loss | seuil YAML | best_threshold_info | drift C8 | action |
|---------|------|-----------|---------------------|----------|--------|
| resto | focal ★ | 0.85 | 0.85 | 0.00 | **aligné** (prec 0.875) |
| resto | bce | 0.85 | 0.70 | **0.15** | ⚠ abaisser (récupère recall) |
| amazon | bce ★ | 0.70 | 0.75 | 0.05 | OVERFIT — ne pas se fier |
| amazon | contrastive | 0.70 | 0.90 | **0.20** | collapse — aucun seuil ne sauve (prec 0.333) |
| amazon | triplet | 0.70 | 0.85 | **0.15** | near-collapse |

→ focal restaurants parfaitement aligné (drift 0.00). Sur amazon, les **collapses ne se corrigent pas par le seuil**
(contrastive drift 0.20 mais prec 0.333) — il faut re-tuner (marge/HNM), ce que le tuning dégénéré n'a pas pu faire.

---

## §5 — LE TUNING AIDE-T-IL ? (Optuna · fANOVA · logs console)

### Bilan : tuning **AIDE LÉGER sur restaurants**, **ÉCHOUE sur amazon (dégénéré)**

| Étude | Trials | Δ best | Verdict | Pourquoi (fANOVA) |
|-------|--------|--------|---------|-------------------|
| resto bce_focal | 17 | bce +0.077 | AIDE | **hidden_dim (0.18)**, threshold (0.15), focal_α (0.15) |
| resto contrastive | 35 | +0.060 | AIDE | **lr (0.46)** domine — calibration du lr stabilise |
| resto triplet | 28 | +0.060 | AIDE | **mining_start (0.45)** domine — le timing du HNM est LE levier |
| amazon bce_focal | **3 ⚠** | bce **−0.120** | **ÉCHEC** | TPE non activé (3 trials) → Random Search ; bce_focal partagé casse bce |
| amazon contrastive | **6 ⚠** | +0.096 | partiel | sort du collapse (prec 0.333→0.524) mais TPE non activé (6 < 8) |
| amazon triplet | 9 | +0.014 | marginal | 9 trials à peine — gains non fiables |

### 📜 Best params Optuna (extraits de `optuna_{strategy}.json`)

- **resto triplet** : `mining_start_epoch` pilote (fANOVA 0.45) — `margin=1.58 · HNM=false · threshold=0.825`. Confirme
  que le **timing du mining** est le levier #1 de cette architecture (cf. §1.0 : le HNM doit démarrer avant le collapse).
- **amazon triplet** (9 trials) : `HNM=true · mining_start=15 · margin=1.25`. Mais **mining_start=15 > collapse ep 2**
  → le HNM reste hors-jeu, d'où le gain marginal.
- **amazon bce_focal** (3 trials) : `lr=1.1e-3 · focal_γ=0.93`. 3 tirages aléatoires → bce −0.120.

> **Double anti-pattern confirmé :** (1) l'étude `bce_focal` partagée casse bce/focal au tuning (ici bce −0.120) —
> récurrence projet ; (2) **timeouts amazon trop courts** → 3-9 trials, **TPE jamais activé** = Random Search pur.
> **Action §7 : relever les timeouts amazon (n_trials ≥ 8) + scinder `bce_focal`.** ngram_rnn (#8, 20-67 trials)
> prouve que le tuning marche QUAND il tourne assez longtemps.

---

## §6 — GÉNÉRALISATION CROSS-DOMAIN (holdout DBLP — **2 SOURCES**)

> **DBLP-ACM est un holdout évalué depuis 2 sources distinctes** (cf. §5 — protocole datasets). Chaque source
> **ré-encode DBLP avec SON vocabulaire et SES poids** → **2 deltas indépendants** par loss. `delta = composite(dblp
> via vocab source) − composite(source sur son test)`. `run_report.json` : `delta_generalization` = source amazon ;
> `delta_restaurants` + `composite_restaurants_ref` = source restaurants. DBLP évalué en **2 modes** : HOLDOUT-NORMAL
> **et** HOLDOUT-TUNED (poids tunés des sources) — comparés ci-dessous (G22).

### Les 2 sources côte à côte (vocab amazon ngram · vocab restaurants ngram)

> *robuste 2 sources* = Δ positif depuis amazon **ET** restaurants.

| Loss | DBLP·amz | src amz | **Δ_amz** | DBLP·rest | src rest | **Δ_rest** | robuste 2 sources ? |
|------|----------|---------|-----------|-----------|----------|------------|---------------------|
| **focal ★** | **0.9480** | 0.8340 | **+0.114** | 0.8826 | 0.9148 | −0.032 | non (headroom : source resto forte 0.9148) |
| bce | 0.8921 | 0.8460 | +0.046 | 0.8839 | 0.8541 | +0.030 | **✓ OUI (symétrique, prec 0.846)** |
| contrastive | 0.8638 | 0.7206 | +0.143 | 0.9142 | 0.8276 | +0.087 | non — **prec 0.50 (collapse propagé)** 🔴 |
| triplet | 0.8839 | 0.7613 | +0.123 | 0.9276 | 0.8651 | +0.062 | non (prec 0.565, sur-prédit) |

**Interprétation 2-sources :**
- **focal = meilleur holdout absolu** (0.9480, prec 0.864) : transfère excellemment depuis amazon (Δ+0.114). Son
  Δ_rest −0.032 n'est PAS une faiblesse mais du **headroom** (sa source focal restaurants était déjà à 0.9148 → peu
  de marge au-dessus). C'est le choix de production cross-domain.
- **bce est le seul robuste SYMÉTRIQUE** (Δ+ depuis les 2 sources, +0.046/+0.030, prec 0.846, sans collapse) — le plus
  « sûr » si l'on veut une garantie indépendante du vocab source.
- **contrastive/triplet : le collapse amazon SE PROPAGE à DBLP** (prec 0.50/0.565) — composite trompeur (porté par
  l'AUC/recall). Ne jamais déployer les losses metric de rnn_attention en cross-domain.

### HOLDOUT-TUNED — le tuning aide-t-il à généraliser ? (poids des sources TUNÉS · G22 complet)

| Loss | DBLP·amz tuned | src amz tuned | **Δ_amz** | DBLP·rest tuned | src rest tuned | **Δ_rest** | Δ vs normal (amz) |
|------|----------------|---------------|-----------|-----------------|----------------|------------|-------------------|
| **focal ★** | 0.9244 | 0.8295 | **+0.095** | 0.8920 | 0.9306 | −0.039 | −0.024 |
| bce | 0.8939 | 0.7260 | **+0.168** | 0.8691 | 0.9312 | −0.062 | +0.002 |
| contrastive | 0.8603 | 0.8166 | +0.044 | 0.9142 | 0.8878 | +0.026 | −0.004 |
| triplet | 0.8766 | 0.7749 | +0.102 | 0.8947 | 0.9249 | −0.030 | −0.007 |

**Verdict HOLDOUT-TUNED : NEUTRE.** Le tuning ne change pas le diagnostic cross-domain :
- **focal reste le meilleur transfert** : DBLP·amz 0.9244 ≈ 0.9480 normal (G22 −0.024). Toujours la loss de production holdout.
- **bce affiche Δ_amz +0.168 TROMPEUR** : sa source amazon tunée a **régressé** (0.846→0.726, §2) → DBLP paraît
  « meilleur » par rapport à une référence affaiblie. Le DBLP·bce tuné (0.894) ≈ normal (0.892, G22 +0.002). **Lire le
  composite absolu, pas le delta** (même piège que char_bilstm/ngram_rnn).
- **contrastive reste un collapse** (prec 0.513) tuné comme normal.
- **Bilan** : holdout rnn_attention = **focal NORMAL** (0.948) ou bce (symétrique). Le tuning n'aide pas le transfert.

### Graphiques holdout DBLP (G18-G22 — générés sur disque)

| | |
|---|---|
| ![G18 dégradation par métrique](../results/cpu/dblp_acm/rnn_attention/normal/plots/G18_metric_degradation.png) | ![G19 décalage des scores source→DBLP](../results/cpu/dblp_acm/rnn_attention/normal/plots/G19_score_shift.png) |
| **G18** — dégradation par métrique | **G19** — décalage de distribution : focal matches DBLP nets (sgap 0.317) ; contrastive collapsé |
| ![G20 transfert de seuil](../results/cpu/dblp_acm/rnn_attention/normal/plots/G20_threshold_transfer.png) | ![G21 delta par source/loss](../results/cpu/dblp_acm/rnn_attention/normal/plots/G21_delta_by_source_loss.png) |
| **G20** — drift du seuil cross-domain | **G21** — delta par source × loss : focal/bce Δ+, contrastive/triplet fragiles |
| ![G22 delta normal vs tuned](../results/cpu/dblp_acm/rnn_attention/tuned/plots/G22_delta_normal_vs_tuned.png) | |
| **G22** — généralisation normal vs tuned (COMPLET) : barres quasi nulles (focal −0.024) → tuning NEUTRE pour le transfert | |

---

## §7 — TABLE D'ACTIONS YAML (réinjectable)

| Cible | Action | Preuve | Source | Gain attendu | Statut | MIT |
|-------|--------|--------|--------|--------------|--------|-----|
| amazon timeouts Optuna | **relever** (n_trials ≥ 8 garanti) | bce_focal=3, contrastive=6 → TPE non activé | §5 | tuning amazon fiable | 🔴 P1 | L1 |
| `losses.bce_focal` (étude) | **scinder en 2** | bce amazon −0.120 au tuning | §5 | bce/focal tunés ≥ normal | 🟡 à faire | L1 |
| amazon `mining_start_epoch` | **10 → 2-3** | collapse ep 1-2, HNM (ep 10) jamais déclenché | §1/§1.0 | HNM peut agir avant collapse | 🟠 à tester | L2 |
| amazon contrastive/triplet | **ne pas déployer** (collapse prec 0.333/0.39) | §2 | — | 🔴 proscrire | L2 |
| resto `bce.threshold` | 0.85 → 0.70 | drift C8 = 0.15 | §4 | recall ↑ | 🟢 prouvé | L1 |
| dblp : production = **focal NORMAL** | pas le tuné (G22 ≤ 0) | tuning neutre/négatif | §6 | — | 🟢 prouvé | L2 |

---

## §8 — DÉCISION FINALE + MÉTHODOLOGIE

### Décision par dataset
| Dataset | Décision | Loss de production | Condition |
|---------|----------|--------------------|-----------|
| restaurants | **DEPLOY** | **focal** (0.9148, prec 0.875 · K-fold 0.949±0.034) | l'un des plus stables du projet ; 4/4 losses tiennent l'objectif |
| amazon_google | **REVIEW** | bce/focal (~0.84, prec < 0.80) | **2 collapses metric** + **tuning dégénéré** (3 trials) → re-tuner (timeouts) avant tout déploiement |
| dblp (holdout) | **ROBUSTE** | **focal NORMAL** (0.948, prec 0.864) | tuning neutre ; jamais contrastive/triplet en cross-domain (collapse) |

### Verdict de recherche (la question posée en intro)
**L'attention enrichit la représentation mais ne crée pas de robustesse de séparation ; et un tuning sous-échantillonné
ne corrige rien.** rnn_attention est superbe sur **restaurants** (texte court : focal 0.9148, K-fold le plus stable) où
l'attention isole les tokens discriminants. Sur **amazon** (texte long bruité), l'attention se disperse et **les losses
metric collapsent** (contrastive prec 0.333, ep 1) — le **HNM ne se déclenche jamais** car le collapse précède
`mining_start_epoch=10`. Le **tuning aurait pu aider mais a été dégénéré** (3-9 trials, TPE non activé) → amazon reste
REVIEW. Deux enseignements : (1) un garde-fou anti-collapse (HNM) est inutile si son **timing** est mal réglé ;
(2) le tuning n'est utile que s'il **tourne assez** (cf. ngram_rnn #8, 20-67 trials, qui réussit là où rnn_attention échoue).

### Limites / à compléter
- **amazon REVIEW non levé** : re-tuner avec timeouts relevés (n_trials ≥ 8) + `mining_start_epoch` 10→2-3 + étude
  `bce_focal` scindée. Tant que ce n'est pas fait, ne pas déployer rnn_attention sur amazon.
- **collapses amazon contrastive/triplet** : invisibles au composite/CI (CI étroit sur une valeur fausse), révélés par
  le score_gap (0.019) → toujours croiser composite × sgap.
- **holdout-tuned : FAIT** → §6 Δ_tuned rempli (focal 0.9244, NEUTRE), G22 complet ; production cross-domain = focal NORMAL.
  Δ_amz bce tuné (+0.168) gonflé par régression de la source (lire l'absolu).