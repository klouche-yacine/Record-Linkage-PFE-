---
model: char_bilstm
complexite: ★★★★
mit: L2
vocab: char
score_formula: (cosine(A,B) + 1) / 2
champion_loss_objectif: bce
objectif: "accuracy>0.80 ET precision>0.80, recall max"
datasets:
  restaurants:
    decision: DEPLOY
    best_loss: bce
    composite: 0.8894
    auc: 0.9375
    f1: 0.8485
    recall: 0.8750
    prec: 0.8235
    acc: 0.8684
    objectif_atteint: true          # bce ET focal normal tiennent acc&prec>0.80
    ci_status: SUSPECT              # bootstrap SUSPECT (w≈0.19-0.25, test 38) · K-fold contrastive STABLE
    tuned: true
    tuned_best_loss: bce
    tuned_composite: 0.9510
    tuning_verdict: AIDE            # bce +0.062 (prec 0.82→0.80 rec→1.0) · triplet +0.050 · focal +0.017 · contrastive RÉGRESSE -0.048
    tuned_metrics:                  # 4 losses complètes (test 38) — pour dashboard
      bce:         {comp: 0.9510, auc: 0.9886, f1: 0.8889, prec: 0.800, recall: 1.000, acc: 0.895, sgap: 0.318, ep: 5,  thr: 0.752, statut: GOOD,        delta: +0.062}
      focal:       {comp: 0.8898, auc: 0.9517, f1: 0.8667, prec: 0.929, recall: 0.813, acc: 0.895, sgap: 0.265, ep: 5,  thr: 0.752, statut: GOOD,        delta: +0.017}
      contrastive: {comp: 0.8039, auc: 0.8722, f1: 0.7000, prec: 0.583, recall: 0.875, acc: 0.684, sgap: 0.201, ep: 17, thr: 0.785, statut: RÉGRESSION,  delta: -0.048}
      triplet:     {comp: 0.8905, auc: 0.9261, f1: 0.8000, prec: 0.667, recall: 1.000, acc: 0.789, sgap: 0.175, ep: 5,  thr: 0.828, statut: GOOD,        delta: +0.050}
  amazon_google:
    decision: REVIEW
    best_loss: focal
    composite: 0.8021
    auc: 0.8755
    f1: 0.7368
    recall: 0.7857
    prec: 0.6937
    acc: 0.8129
    objectif_atteint: false         # focal normal prec 0.694 < 0.80 ; SEUL le bce tuned (prec 0.848) tient l'objectif
    ci_status: SOLIDE               # bce/focal SOLIDE (w≈0.07) · contrastive collapse TRÈS SOLIDE (illusion)
    tuned: true
    tuned_best_loss: triplet
    tuned_composite: 0.8413
    tuning_verdict: AIDE_PARTIEL    # triplet +0.154 (sort du collapse) · bce +0.021 (prec 0.61→0.85) · focal RÉGRESSE -0.125 (piège bce_focal) · contrastive reste collapse
    tuned_metrics:                  # 4 losses complètes (test 588) — pour dashboard
      bce:         {comp: 0.8144, auc: 0.9091, f1: 0.7722, recall: 0.7092, prec: 0.848, acc: 0.861, sgap: 0.263, ep: 45, statut: GOOD,       delta: +0.021}
      focal:       {comp: 0.6773, auc: 0.7507, f1: 0.6032, recall: 0.6786, prec: 0.543, acc: 0.702, sgap: 0.117, ep: 7,  statut: RÉGRESSION, delta: -0.125}
      contrastive: {comp: 0.7135, auc: 0.7748, f1: 0.5778, recall: 0.8622, prec: 0.434, acc: 0.580, sgap: 0.098, ep: 2,  statut: COLLAPSE,   delta: +0.020}
      triplet:     {comp: 0.8413, auc: 0.9258, f1: 0.7642, recall: 0.8265, prec: 0.711, acc: 0.830, sgap: 0.148, ep: 13, statut: GOOD,       delta: +0.154}
  dblp_holdout:
    decision: DEPLOY
    best_loss: focal
    composite: 0.9474
    acc: 0.8719
    prec: 0.8001
    recall: 0.9915
    n_sources: 2                    # DBLP évalué via vocab amazon ET vocab restaurants
    delta_normal: 0.145322          # composite(dblp focal 0.9474) − composite(source focal amazon 0.8021)
    delta_tuned: 0.131236           # composite(dblp tuned bce 0.9456) − composite(source amazon bce tuned 0.8144)
    tuning_holdout_verdict: NEUTRE  # best tuné bce DBLP 0.9456 ≈ 0.9474 normal focal ; focal régresse fort sur DBLP (−0.074, G22)
    source_dataset: amazon_google
    verdict: ROBUSTE_PAR_HEADROOM   # tous Δ_amz positifs MAIS source amazon faible (REVIEW) → généralise vers le haut faute de plafond source
    sources:                        # 2-source holdout — delta par source × loss
      amazon_google:
        bce:         {dblp: 0.9333, src: 0.7934, delta: +0.140}
        focal:       {dblp: 0.9474, src: 0.8021, delta: +0.145}
        contrastive: {dblp: 0.8589, src: 0.6932, delta: +0.166}
        triplet:     {dblp: 0.8740, src: 0.6875, delta: +0.186}
      restaurants:
        bce:         {dblp: 0.8920, src: 0.8894, delta: +0.003}
        focal:       {dblp: 0.8778, src: 0.8730, delta: +0.005}
        contrastive: {dblp: 0.8851, src: 0.8523, delta: +0.033}
        triplet:     {dblp: 0.8722, src: 0.8402, delta: +0.032}
    sources_tuned:                  # 2-source holdout TUNED (poids + vocab source TUNÉS)
      amazon_google:
        bce:         {dblp: 0.9456, src: 0.8144, delta: +0.131}
        focal:       {dblp: 0.8731, src: 0.6773, delta: +0.196}   # source focal s'effondre (0.677) → Δ gonflé, DBLP descend
        contrastive: {dblp: 0.8695, src: 0.7135, delta: +0.156}   # collapse char (prec 0.52)
        triplet:     {dblp: 0.8875, src: 0.8413, delta: +0.046}
      restaurants:
        bce:         {dblp: 0.8951, src: 0.9510, delta: -0.056}
        focal:       {dblp: 0.8942, src: 0.8898, delta: +0.004}
        contrastive: {dblp: 0.8475, src: 0.8039, delta: +0.044}
        triplet:     {dblp: 0.8524, src: 0.8905, delta: -0.038}
    delta_tuned_vs_normal:          # G22 — composite(dblp tuned) − composite(dblp normal), source amazon
      bce: +0.0124
      focal: -0.0743
      contrastive: +0.0105
      triplet: +0.0135
    champion_cross_source: focal    # normal : focal best + Δ+ 2 sources ; tuned : bce devient best (focal régresse −0.074)
champion_par_dataset:
  restaurants: bce
  amazon_google: focal
  dblp_holdout: focal
tuning:
  disponible: [amazon_google, restaurants]
  manquant: []
  optuna_trials:
    amazon_google: {bce_focal: 7, contrastive: 7, triplet: 9}   # ⚠ <8 → TPE quasi pas activé (Random Search, timeouts)
    restaurants:   {bce_focal: 10, contrastive: 37, triplet: 21}
  tpe_actif: partiel              # restaurants OUI · amazon NON (bce_focal/contrastive = 7 trials < n_startup 8)
runs_disponibles:
  restaurants: {normal: true, tuned: true, cv: true}
  amazon_google: {normal: true, tuned: true, cv: false}
  dblp_acm: {holdout_normal: true, holdout_tuned: true}
date_audit: 2026-06-13
---

# char_bilstm — Char BiLSTM Siamese (★★★★ · MIT L2)

> **Encodeur** : `nn.Embedding(char_vocab, 64, padding_idx=0)` → **BiLSTM** (hidden=128, 2 couches,
> **bidirectionnel**) → `_concat_mean_max` (mean‖max sur seq_len) → `Linear(512→128)` → dropout →
> `F.normalize` L2 → **score = `(cosine(A,B)+1)/2`**. Ajoute vs `char_lstm` : **bidirectionnalité**,
> **R-Drop α=0.1** (KL entre 2 passes dropout, restaurants seulement — désactivé amazon) et
> **gradient accumulation ×4** (batch effectif ×4).
>
> **Comment lire cette fiche** : §1.0 = *comment* le texte traverse le modèle (architecture pas-à-pas) ·
> §1 = ce qu'il *apprend* (train/val) · §2 = résultats *réels* test (4 losses) · §3 = sont-ils *robustes*
> (CI + K-fold) · §4 = seuil objectif · §5 = le *tuning* aide-t-il (Optuna + fANOVA + logs) · §6 = *généralise*-t-il
> (holdout 2 sources) · §7 = actions · §8 = décision.
>
> **Thèse de la fiche.** char_bilstm est l'« upgrade bidirectionnel » de char_lstm (#4). Question de recherche :
> **la bidirectionnalité répare-t-elle l'effondrement metric-learning du char_lstm sur le texte long Amazon ?**
> Réponse mesurée : **NON.** Sur Amazon, char_bilstm **re-collapse exactement comme char_lstm**
> (contrastive prec 0.333, 392 FP — identique) → l'effondrement est un **problème de VOCABULAIRE (char sur
> texte long), pas de direction de lecture**. La bidirectionnalité ajoute de la *capacité*, pas le bon *biais
> inductif*. Le vrai correctif est le vocab n-gramme (→ `ngram_bilstm`). En revanche, sur Restaurants (texte
> court) la bidirectionnalité + R-Drop **stabilisent** : 4/4 losses GOOD, zéro collapse, champion bce.

---

## §1.0 — ARCHITECTURE PAS-À-PAS (comment une paire traverse le modèle)

> Trace du forward réel (`models/char_bilstm.py` `encode()` → `SiameseBase.forward()`), dimensions pour
> `emb_dim=64`, `hidden_dim=128`. La colonne **pourquoi** est ancrée sur une preuve de CET audit, pas sur de
> la théorie générale.

| # | Étape (code) | Transformation des dimensions | Pourquoi (preuve audit) |
|---|--------------|-------------------------------|--------------------------|
| 1 | **clean** `_clean_text` | `"Art's Deli"` → `"art's deli"` | NFC + lowercase ; restaurants `normalize_phone` (retire `()-. `) → le n° devient des chiffres bruts |
| 2 | **tokenize char** `_tokenize` | `"art's deli"` → `[a,r,t,',s, ,d,e,l,i]` | vocab **caractère** = ~42 symboles. **C'est ici que se joue l'échec Amazon** : un caractère isolé ne porte aucun sens lexical → sur descriptions longues (96 car.), le signal se dilue |
| 3 | **ids + pad** | `[batch, seq_len]` (PAD_IDX=0) | padding_idx=0 ignoré par l'embedding ET masqué au pooling [R06] |
| 4 | **Embedding** `nn.Embedding(V,64,pad=0)` | `[batch, seq_len]` → `[batch, seq_len, 64]` | chaque caractère → vecteur 64-d appris from scratch (aucun pré-entraînement — MIT L1) |
| 5 | **BiLSTM** `nn.LSTM(64,128,layers=2,bidirectional)` | `[batch, seq_len, 64]` → `[batch, seq_len, 256]` | **256 = 128×2** : forward (gauche→droite) ‖ backward (droite→gauche). **Différence clé vs char_lstm** (unidirectionnel, 128). MIT L2 : gates forget/input/output, BPTT |
| 6 | **concat mean+max** `_concat_mean_max` | `[batch, seq_len, 256]` → `[batch, 512]` | mean_pool ‖ max_pool, **chacun masqué sur les non-PAD** (guard div0 `clamp(1e-9)` [R06]). 512 = 256×2 — char_lstm ne fait QUE mean (128) |
| 7 | **projection** `nn.Linear(512→128)` | `[batch, 512]` → `[batch, 128]` | ramène à l'espace Siamese unifié de dim 128 |
| 8 | **dropout** `nn.Dropout(p)` | `[batch, 128]` | 0.40 restaurants · 0.35 amazon (régularisation — MIT L1) |
| 9 | **F.normalize** `p=2, dim=1` [R01] | `[batch, 128]` → `[batch, 128]` projeté sur l'hypersphère | metric learning : la distance devient angulaire (cosine) — contrat R01 commun aux 11 encodeurs |
| 10 | **forward Siamese** [R02] | `encode(A), encode(B)` → `cosine` → `(cosine+1)/2` | poids **partagés** A/B ; score ∈ [0,1] linéaire. Seuil per-loss décide match/non-match |

**+ en entraînement uniquement (pas dans `encode`) :**
- **R-Drop α=0.1** (`rdrop_loss()`) : 2 passes avant avec dropout différent → pénalité KL symétrique entre les
  2 sorties → force le modèle à être stable sous dropout. **Actif restaurants, désactivé amazon** (`rdrop_alpha=0.0`).
- **Gradient accumulation ×4** : accumule 4 batchs avant `optimizer.step()` → batch effectif ×4 sans coût mémoire (MIT L2).

**Pourquoi BiLSTM ici (ancré sur char_lstm #4).** char_lstm lit gauche→droite seulement : la fin du texte
(« …new york city ») influence peu le début. Le BiLSTM lit dans les deux sens → le token de fin remonte
l'information. **Sur restaurants ça aide** (4/4 GOOD vs char_lstm qui frôlait le collapse). **Sur amazon ça
n'aide pas** : la limite n'est pas la direction de lecture mais le **grain char** (étape 2) — d'où le re-collapse §2.

---

## §0 — SYNTHÈSE & DÉCISION

| Dataset | Décision | best_loss (composite) | champion objectif (acc&prec>0.80) | En une phrase |
|---------|----------|-----------------------|-----------------------------------|---------------|
| **restaurants** | **DEPLOY** | bce 0.8894 (acc 0.868 / prec 0.824 / rec 0.875) | **bce & focal** ✓ (focal prec 0.867) | 4/4 losses GOOD, **zéro collapse** : bidirectionnalité + R-Drop stabilisent le texte court |
| **amazon_google** | **REVIEW** | focal 0.8021 (acc 0.813 / prec 0.694 / rec 0.786) | **bce TUNED seul** (prec 0.848) — normal aucun | **2 collapses** (contrastive prec 0.333, triplet prec 0.395) : le char re-échoue sur texte long |
| **dblp (holdout)** | **DEPLOY** | focal 0.9474 · Δ_amz=**+0.145** | focal (acc 0.872 / prec 0.800) | composite haut depuis amazon, **mais Δ gonflé par une source faible** (headroom) ; **tuning NEUTRE** (bce tuné 0.9456 ; focal régresse) |

**Verdict modèle.** char_bilstm est **deux modèles selon le dataset**. Sur **restaurants** (texte court ≤64 car.),
la bidirectionnalité + R-Drop livrent un encodeur **sain et déployable** : champion bce 0.8894, 4/4 GOOD, aucun
collapse — le K-fold confirme contrastive comme la loss la plus *stable* (std 0.023). Sur **amazon** (descriptions
≤96 car.), le **grain caractère ré-échoue exactement comme char_lstm** : contrastive collapse total
(prec 0.333, 392 FP, tout prédit positif), triplet near-collapse (prec 0.395) ; seul focal tient (0.8021) mais
sous l'objectif precision. **C'est la preuve centrale de la fiche** : la bidirectionnalité (+ capacité) ne corrige
PAS un collapse causé par le **vocabulaire** — il faut changer le grain (n-gramme), pas la direction. Le **tuning
sauve triplet** (+0.154, sort du collapse) et **répare bce** (prec 0.61→0.85, seul à tenir l'objectif strict), mais
**casse focal** (−0.125) via le piège de l'étude `bce_focal` partagée — **4ᵉ modèle à le démontrer** après
tfidf/char_lstm/ngram_lstm.

### Rang parmi les 11 modèles (source `comparison_master.md`)

| Dataset | Rang char_bilstm | composite (best_loss) | lecture |
|---------|------------------|------------------------|---------|
| restaurants | **milieu de grille** | 0.8894 bce | sain mais derrière tfidf/char_lstm/rnn_attention (texte court favorise les modèles simples) |
| amazon_google | **bas de grille** | 0.8021 focal | REVIEW : la profondeur récurrente char ne paie pas sur texte long (cf. ngram_cnn #1) |

---

## §1 — CE QUE LE MODÈLE APPREND (dynamique train → val → test)

> Source : `run_{loss}.log` PARTIE 1/2/3 + `convergence_speed`/`best_epoch`/`gap` du run_report.

### Synthèse de l'apprentissage — 4 losses × 3 datasets

| Dataset | Loss | ep★/max | convergence | gap (train−val) | score_gap | ce qu'il apprend |
|---------|------|---------|-------------|------------------|-----------|------------------|
| resto | **bce ★** | 42/60 | normale | −0.273 | 0.290 | apprend lentement, **bien séparé** (sgap 0.29), prec 0.82 |
| resto | focal | 14/60 | rapide | −0.265 | 0.273 | meilleure precision (0.867), seulement 2 FP |
| resto | contrastive | 18/50 | no_conv | −0.452 | 0.271 | apprend mais ne « converge » pas proprement (early-stop sur plateau) |
| resto | triplet | 12/40 | rapide | −0.497 | 0.197 | rapide mais **8 high-conf FP** → prec 0.667 (sous-discrimine) |
| amazon | bce | 11/60 | rapide | +0.018 | 0.202 | sain en gap mais prec 0.609 (sur-prédit, 104 FP) |
| amazon | **focal ★** | 40/60 | normale | +0.105 | 0.212 | **le seul équilibré** : 40 epochs pour atteindre prec 0.694 |
| amazon | contrastive | **1/80** ⚠ | fast | −0.337 | **0.012** | **COLLAPSE dès ep1** : sgap 0.012, tout positif (392 FP) |
| amazon | triplet | **3/80** ⚠ | fast | −0.344 | 0.093 | near-collapse ep3 : prec 0.395 (266 FP) |
| dblp | (holdout) | — | pas d'entraînement | — | 0.03-0.33 | réutilise poids amazon ; AUC 0.94-0.99 → ranking transfère |

**Loi char_bilstm.** Sur amazon, `ep★≤3` + `sgap<0.10` = **collapse metric-learning identique à char_lstm**.
La bidirectionnalité ne change RIEN à ce pattern (contrastive amazon : char_lstm sgap 0.022 → char_bilstm sgap
0.012, *pire*). Sur restaurants, `ep★` plus tardifs (12-42) et `sgap≈0.27-0.29` (sains) → R-Drop force une
séparation stable. **Le diagnostic est dataset-dépendant, pas architecture-dépendant.**

---

## §2 — RÉSULTATS RÉELS SUR TEST (4 losses × normal/tuned)

### Restaurants — NORMAL (test : 38 paires · 16 pos / 22 neg · seuil 0.85)

| Loss | comp | auc | f1 | recall | prec | acc | FP | FN | sgap | ep★/max | ci_width | statut |
|------|------|-----|----|--------|------|-----|----|----|------|---------|----------|--------|
| **bce ★** | **0.8894** | 0.9375 | 0.8485 | 0.875 | 0.8235 | 0.8684 | 3 | 2 | 0.290 | 42/60 | 0.195 SUSPECT | GOOD |
| focal | 0.8730 | 0.9375 | 0.8387 | 0.8125 | **0.8667** | 0.8684 | 2 | 3 | 0.273 | 14/60 | 0.240 SUSPECT | GOOD |
| contrastive | 0.8523 | 0.9119 | 0.8125 | 0.8125 | 0.8125 | 0.8421 | 3 | 3 | 0.271 | 18/50 | 0.247 SUSPECT | GOOD |
| triplet | 0.8402 | 0.9062 | 0.7568 | 0.875 | 0.6667 ⚠ | 0.7632 | 7 | 2 | 0.197 | 12/40 | 0.211 SUSPECT | GOOD |

**Lecture.** 4/4 GOOD, **aucun collapse** — contraste net avec char_lstm. bce et focal tiennent l'objectif strict
(acc&prec>0.80). triplet sous-discrimine (7 FP → prec 0.667). Tous les CI sont **SUSPECT** (width 0.19-0.25) :
inévitable sur 38 paires (1 flip = 2.6 %) → le K-fold §3 tranche.

### Restaurants — TUNED — 4 losses (test 38 paires)

| Loss | comp | recall | prec | acc | sgap | ep★ | thr | statut | Δ vs normal | interprétation |
|------|------|--------|------|-----|------|-----|-----|--------|-------------|----------------|
| **bce ★** | **0.9510** | 1.000 | 0.800 | 0.895 | 0.318 | 5 | 0.752 | GOOD | **+0.062** ✓ | **gain réel** : recall→1.0, prec 0.80, CI passe SOLIDE (w 0.077) — la seule cellule resto solide |
| focal | 0.8898 | 0.813 | **0.929** | 0.895 | 0.265 | 5 | 0.752 | GOOD | +0.017 | precision excellente (1 seul FP), gain marginal |
| **contrastive** | 0.8039 | 0.875 | **0.583** ⚠ | 0.684 | 0.201 | 17 | 0.785 | **RÉGRESSION** 🔴 | **−0.048** | **sur-tuné sur val** (0.9555) → test s'effondre (10 FP, prec 0.583) |
| triplet | 0.8905 | 1.000 | 0.667 | 0.789 | 0.175 | 5 | 0.828 | GOOD | +0.050 | recall→1.0 mais prec 0.667 (8 FP) — privilégie le rappel |

**Lecture tuned restaurants.** bce est le **vrai gagnant** : +0.062, recall parfait, et **seule cellule resto qui
passe SOLIDE** (le tuning a abaissé le seuil 0.85→0.752, drift C8=0.098). **contrastive RÉGRESSE** : son best trial
val (0.9555) sur-ajuste les 38 paires de validation et **s'effondre en test** (prec 0.583) — illustration parfaite
du sur-apprentissage du tuning sur micro-validation.

### Amazon-Google — NORMAL (test : 588 paires · 196 pos / 392 neg · seuil 0.70)

| Loss | comp | auc | f1 | recall | prec | acc | FP | FN | sgap | ep★/max | statut |
|------|------|-----|----|--------|------|-----|----|----|------|---------|--------|
| bce | 0.7934 | 0.8690 | 0.7013 | 0.8265 | 0.609 ⚠ | 0.7653 | 104 | 34 | 0.202 | 11/60 | GOOD (sur-prédit) |
| **focal ★** | **0.8021** | 0.8755 | 0.7368 | 0.7857 | 0.694 | 0.8129 | 68 | 42 | 0.212 | 40/60 | GOOD |
| contrastive | 0.6932 | 0.7330 | 0.5000 | 1.000 | **0.333** 🔴 | 0.3333 | **392** | 0 | **0.012** | 1/80 | **COLLAPSE** |
| triplet | 0.6875 | 0.7277 | 0.5472 | 0.8878 | **0.395** 🔴 | 0.5102 | 266 | 22 | 0.093 | 3/80 | near-COLLAPSE |

**Lecture.** **Re-collapse char identique à char_lstm.** contrastive : **tout prédit positif** (392 FP / 0 TN,
prec 0.333 = ratio de base), sgap 0.012 → l'espace n'est pas séparé du tout. triplet : near-collapse (266 FP,
prec 0.395). focal tient (0.8021) au prix de 40 epochs, mais prec 0.694 < objectif. La bidirectionnalité **n'a pas
sauvé le grain char** sur texte long.

| | | |
|---|---|---|
| ![score distribution focal](../results/cpu/amazon_google/char_bilstm/normal/focal/plots/focal/score_distribution.png) | ![score distribution contrastive COLLAPSE](../results/cpu/amazon_google/char_bilstm/normal/contrastive/plots/contrastive/score_distribution.png) | ![matrice confusion focal](../results/cpu/amazon_google/char_bilstm/normal/focal/plots/focal/confusion_matrix.png) |
| **focal** : matches/non-matches partiellement séparés (sgap 0.21) | **contrastive COLLAPSE** : une seule masse de scores (sgap 0.012) → tout au-dessus du seuil | **confusion focal** (TP 154 / FP 68 / FN 42) |

### Amazon-Google — TUNED — 4 losses (test 588 paires)

| Loss | comp | auc | recall | prec | acc | sgap | ep★ | statut | Δ vs normal | interprétation |
|------|------|-----|--------|------|-----|------|-----|--------|-------------|----------------|
| bce | 0.8144 | 0.9091 | 0.7092 | **0.848** | 0.861 | 0.263 | 45 | GOOD | +0.021 | **répare la precision** (0.609→0.848) : **seule loss à tenir l'objectif strict** (acc 0.861, prec 0.848) |
| **focal** | 0.6773 | 0.7507 | 0.6786 | 0.543 | 0.702 | 0.117 | 7 | **RÉGRESSION** 🔴 | **−0.125** | **cassé par le piège `bce_focal`** : best bce-flavored appliqué à focal → prec s'effondre 0.694→0.543 |
| contrastive | 0.7135 | 0.7748 | 0.8622 | 0.434 | 0.580 | 0.098 | 2 | **COLLAPSE** | +0.020 | reste effondré (220 FP) malgré le tuning — le collapse char est irrécupérable par hyperparams |
| **triplet ★** | **0.8413** | 0.9258 | 0.8265 | 0.711 | 0.830 | 0.148 | 13 | GOOD | **+0.154** ✓ | **sauvé du collapse** : prec 0.395→0.711, AUC 0.728→0.926 — le plus gros gain de tuning de la fiche |

**Lecture tuned amazon.** Le tuning produit **trois effets opposés** : (1) il **sauve triplet** du collapse
(+0.154, le meilleur composite tuné), (2) il **répare bce** sur l'objectif (prec 0.848 — la seule cellule amazon
qui tient acc&prec>0.80), (3) il **casse focal** (−0.125). Mais **aucune loss tunée ne dépasse 0.842** : char sur
texte long reste plafonné. ⚠ **Caveat TPE** : les études amazon n'ont que **7-9 trials** (< n_startup=8) → TPE
**quasi pas activé**, c'est surtout du Random Search (timeouts atteints). Les gains sont donc **sous-estimés** et
re-tunables.

### DBLP-ACM — HOLDOUT (source = amazon_google · 4448 paires · seuil 0.70 · aucun entraînement)

| Loss | comp | auc | f1 | recall | prec | acc | sgap | Δ_amz | statut |
|------|------|-----|----|--------|------|-----|------|-------|--------|
| bce | 0.9333 | 0.9785 | 0.8600 | 0.9892 | 0.761 | 0.839 | 0.305 | +0.140 | GOOD (sur-prédit) |
| **focal ★** | **0.9474** | 0.9872 | 0.8855 | 0.9915 | **0.800** | **0.872** | 0.329 | +0.145 | GOOD |
| contrastive | 0.8589 | 0.9807 | 0.6667 | 1.000 | **0.500** 🔴 | 0.500 | 0.030 | +0.166 | **COLLAPSE** (2224 FP) |
| triplet | 0.8740 | 0.9446 | 0.7417 | 0.9973 | 0.590 | 0.653 | 0.180 | +0.186 | GOOD (sur-prédit) |

**Lecture holdout.** focal généralise **bien** (composite 0.9474, prec 0.800, acc 0.872) — AUC 0.987 → ranking
transfère. **Piège du composite** : contrastive affiche 0.8589 mais c'est une **illusion AUC** (AUC 0.981 mais
prec 0.50, **2224 FP = tout positif**, sgap 0.030) — le collapse amazon se **propage** au holdout. bce/triplet
sur-prédisent (prec 0.59-0.76) → récupérables au seuil 0.85 (drift C8=0.15). **Production holdout = focal uniquement.**

### Erreurs réelles — paires concrètes (extraites de `predictions_{loss}.csv`)

**Amazon — contrastive COLLAPSE (seuil 0.70) — tout scoré ≈0.99, aucune discrimination :**

| score | A | B | pourquoi |
|-------|---|---|----------|
| 0.989 | `business plan writer deluxe 8.0 2005 nova dev` | `macspeech ilisten software feature summary` | produits **totalement différents** scorés 0.99 — l'espace est effondré (sgap 0.012) |
| 0.988 | `ca antivirus 2007 computer associates` | `adobe premiere pro cs3 software with encore` | antivirus vs montage vidéo → 0.988 : le modèle ne sépare RIEN |

**Amazon — focal (le seul utilisable) — FP = même éditeur, FN = même produit re-saisi :**

| type | score | A | B | pourquoi |
|------|-------|---|---|----------|
| FP | 0.976 | `adobe creative suite cs3 master collection up` | `middle school advantage premier edition` | « premier/master…edition » + vocabulaire logiciel proche |
| FN | 0.502 | `poser 7 win … aladdin` | `allume poser 7 macintosh with powerpc` | **vrai match raté** : « poser 7 » identique mais OS/éditeur (aladdin/allume) diffèrent → score juste sous 0.70 |
| FN | 0.510 | `apple final cut studio 2 (mac)` | `apple final cut studio 2 final cut studio 2.` | même produit, formulation re-saisie → score 0.510 (le char dilue la correspondance) |

**Restaurants — bce champion (3 FP, 2 FN, seuil 0.85) — FP = ville commune, FN = adresse re-saisie :**

| type | score | A | B | pourquoi |
|------|-------|---|---|----------|
| FP | 0.947 | `tommy's 2575 beverly blvd. la` | `vince & eddie's 70 w. 68th st. new york` | structure d'adresse + chiffres → faux match malgré villes différentes |
| FN | 0.625 | `les celebrites 160 central park s new york` | `les celebrites 155 w. 58th st. new york` | **même nom**, adresse re-saisie → le char-BiLSTM rate (score 0.625) |
| FN | 0.805 | `union square cafe 21 e. 16th st. new york` | `union square cafe 21 e. 16th st. new york cit` | quasi identique tronqué « cit » → score 0.805, juste sous 0.85 |

→ **Signature char_bilstm** : (1) sur amazon collapse → confond tout ; (2) sur restaurants, **rate les matches
dont l'adresse est re-saisie** (`les celebrites` apparaît en FN sur bce ET triplet) — la même paire piège
plusieurs losses, c'est la limite du grain char face à une réécriture d'adresse.

---

## §3 — RÉSULTATS ROBUSTES (Bootstrap CI + K-fold 6 folds)

### Bootstrap CI (n=1000, IC 95 %, stratifié — ROBUST-A)

| Cellule | composite [IC 95 %] | width | solidité |
|---------|---------------------|-------|----------|
| resto / bce ★ (normal) | 0.8894 [0.777–0.972] | 0.195 | **SUSPECT** (38 paires) |
| resto / bce ★ (tuned) | 0.9510 [0.911–0.988] | 0.077 | **SOLIDE** (le tuning resserre l'IC) |
| amazon / focal ★ | 0.8021 [0.761–0.838] | 0.076 | **SOLIDE** |
| amazon / contrastive (collapse) | 0.6932 [0.675–0.711] | 0.036 | TRÈS SOLIDE *(illusion : solidement mauvais)* |
| dblp / focal ★ | 0.9474 [0.944–0.951] | 0.008 | **TRÈS SOLIDE** (4448 paires) |

**Note.** Un CI étroit ne signifie pas « bon » : le contrastive collapse a un IC TRÈS SOLIDE (0.036) parce que
le modèle prédit *systématiquement* positif → métrique stable mais inutilisable. **Toujours croiser CI × statut.**

### K-fold 6 folds (restaurants — ROBUST-B) — les 4 losses

| Loss | composite mean ± std | min / max | recall mean ±std | stabilité |
|------|----------------------|-----------|-------------------|-----------|
| bce ★ | 0.9345 ± **0.0541** | 0.830 / 1.000 | 0.943 ±0.067 | **INSTABLE** ⚠ |
| focal | 0.9347 ± **0.0462** | 0.859 / 1.000 | 0.924 ±0.091 | **INSTABLE** ⚠ |
| **contrastive** | 0.8912 ± **0.0230** | 0.860 / 0.921 | **0.810 ±0.035** | **STABLE** ✓ |
| triplet | 0.9178 ± 0.0328 | 0.870 / 0.954 | 0.946 ±0.032 | MODÉRÉ |

**Per-fold composite (dispersion réelle) :**

| Loss | f0 | f1 | f2 | f3 | f4 | f5 | amplitude |
|------|----|----|----|----|----|----|-----------|
| bce ★ | 0.911 | **0.830** | 1.000 | 0.964 | 0.939 | 0.964 | 0.170 |
| focal | 0.932 | **0.859** | 1.000 | 0.956 | 0.965 | 0.896 | 0.141 |
| contrastive | 0.892 | 0.860 | 0.918 | 0.921 | 0.889 | 0.867 | **0.061** ✓ |
| triplet | 0.953 | 0.893 | 0.942 | 0.896 | 0.954 | 0.870 | 0.084 |

**Analyse K-fold.** Même schéma que tfidf : le **champion ponctuel (bce 0.8894) est le plus INSTABLE** en K-fold
(std 0.054, un fold tombe à 0.830) tandis que **contrastive est la SEULE loss STABLE** (std 0.023, amplitude 0.061,
recall 0.810 ±0.035 — il ne lâche jamais). Mais ⚠ **nuance importante** : sur **restaurants** contrastive est stable,
alors que sur **amazon** la MÊME loss s'effondre totalement (§2). → La stabilité K-fold est **conditionnée au
dataset** : contrastive est fiable sur texte court, catastrophique sur texte long. **Production restaurants : bce
(composite) couvert par contrastive (stabilité) ; production amazon : ni l'un ni l'autre → triplet tuné.**

---

## §4 — SWEEP SEUIL OBJECTIF (acc&prec>0.80, recall max · sur predictions réelles)

| Dataset / mode | Loss | seuil opt (BTI) | acc | prec | recall | effet vs seuil YAML |
|----------------|------|-----------------|-----|------|--------|---------------------|
| resto normal | bce ★ | 0.85 (=YAML) | 0.868 | 0.824 | 0.875 | déjà aligné, objectif tenu |
| resto normal | focal | 0.90 | 0.868 | 0.867 | 0.813 | drift +0.05, objectif tenu |
| resto normal | triplet | 0.80→0.90 | ↑ | 0.667→↑ | — | besoin de monter le seuil (8 FP à 0.85) |
| amazon normal | focal ★ | 0.75 | ↑ | 0.694→↑ | — | drift +0.05 ; prec progresse mais reste < 0.80 |
| amazon normal | contrastive | **0.90** (collapse) | — | 0.333 | — | **irrécupérable** : sgap 0.012, aucun seuil ne sépare |
| amazon tuned | **bce** | 0.78 (=tuned) | **0.861** | **0.848** | 0.709 | **objectif tenu** (seule cellule amazon) |
| amazon tuned | triplet | 0.85 | 0.830 | 0.711 | 0.827 | prec sous 0.80 mais meilleur compromis composite |
| dblp | focal ★ | 0.85 | ↑ | 0.800→↑ | — | drift +0.15 cross-domain → prec ↑ |
| dblp | contrastive | 0.90 | — | 0.500 | — | **collapse propagé** : aucun seuil ne répare |

**Conclusion §4.** Le sweep **sépare nettement deux régimes** : (1) les cellules **GOOD** (resto bce/focal, amazon
bce-tuné/focal, dblp focal) **atteignent ou approchent l'objectif** par re-seuil ; (2) les **collapses** (contrastive
amazon & dblp, sgap < 0.03) sont **irrécupérables au seuil** — la distribution des scores est une masse unique.
**Preuve forte : un collapse metric-learning ne se répare PAS par le threshold** (≠ tfidf où les « collapses »
étaient de simples mis-seuils). C'est la différence entre un modèle mal calibré (tfidf) et un espace effondré (char_bilstm amazon).

---

## §5 — LE TUNING AIDE-T-IL ? (Optuna · fANOVA · logs console)

> Tuned disponible : amazon ET restaurants. 3 études/dataset : `bce_focal` (partagée), `contrastive`, `triplet`.

### Bilan : tuning **AIDE sur restaurants**, **AMBIVALENT sur amazon**

| Dataset · étude | Trials | TPE actif ? | best val | test normal→tuned | verdict | fANOVA (top) |
|-----------------|--------|-------------|----------|-------------------|---------|--------------|
| resto · bce_focal | 10 | ✓ (>8) | #6 = 0.9510 | bce **+0.062** · focal +0.017 | **AIDE (bce)** | focal_gamma 37% · warmup 14% · hidden 13% |
| resto · contrastive | 37 | ✓ | #17 = 0.9555 | **−0.048** 🔴 | **RÉGRESSION** | threshold 32% · dropout 29% · lr 15% |
| resto · triplet | 21 | ✓ | #8 = 0.9325 | **+0.050** | **AIDE** | margin 35% · warmup 18% · lr 15% |
| amazon · bce_focal | **7** | ✗ (<8) | #3 = 0.7856 | bce +0.021 · focal **−0.125** 🔴 | **AMBIVALENT** | weight_decay 23% · hidden 19% · pos_weight 15% |
| amazon · contrastive | **7** | ✗ | #6 = 0.7135 | +0.020 (reste collapse) | **NUL** | dropout 59% · lr 12% · warmup 11% |
| amazon · triplet | **9** | ✓ (limite) | #4 = 0.8088 | **+0.154** ✓ | **AIDE FORT** | lr 33% · mining_start 29% · margin 9% |

**Insight 1 — le piège `bce_focal` frappe une 4ᵉ fois.** Sur amazon, le best trial #3 est *bce-flavored*
(`pos_weight 2.66`, `lr 1.2e-3`) ; appliqué à **focal** il le **casse** (0.8021→0.6773, prec 0.694→0.543, Δ=−0.125).
C'est le **même défaut structurel** que tfidf (−0.050), char_lstm et ngram_lstm → **action §7 : scinder l'étude focal.**

**Insight 2 — le tuning sauve triplet mais pas contrastive.** triplet amazon +0.154 (le plus gros gain de la fiche) :
le TPE trouve `lr=3.6e-4` (vs collapse à lr trop haut) → sort de l'effondrement. Mais **contrastive reste collapse
même tuné** (+0.020, prec 0.434) → confirme que le collapse contrastive char est **irrécupérable par hyperparams**
(c'est le vocab, pas les HP).

**Insight 3 — contrastive resto sur-tune.** best val 0.9555 (37 trials) → test 0.8039 (−0.048) : le TPE sur-ajuste
les 38 paires de validation. **Leçon : sur micro-validation, plus de trials ≠ meilleur test.**

### 📜 Logs Optuna — restaurants `bce_focal` (10 trials)

```
🏆 BEST TRIAL — #6   composite=0.9510  auc=0.9886  f1=0.8889  prec=0.800  rec=1.000  acc=0.8947  gap=0.0340 ✅
🔧 BEST : lr=2.31e-3  batch=16  hid=128  wd=1.06e-5  warmup=3  scheduler=plateau  threshold=0.752
         focal_alpha=0.796  focal_gamma=1.819  pos_weight=2.031  label_smoothing=0.0141
📊 TOP 5 : #6 0.9510 · #4 0.9238 · #9 0.9190 · #1 0.9091 · #7 0.9088     │  📉 PIRE : #2 0.8670
💡 fANOVA : focal_gamma 37% │ warmup 14% │ hidden_dim 13% │ weight_decay 8% │ label_smoothing 8% │ focal_alpha 5%
```

### 📜 Logs Optuna — restaurants `contrastive` (37 trials — sur-tuning)

```
🏆 BEST TRIAL — #17  composite=0.9555  auc=0.9744  f1=0.9143  prec=0.842  rec=1.000  acc=0.9211  gap=-0.588 ⚠️
🔧 BEST : lr=3.55e-3  batch=16  hid=64  wd=9.6e-5  warmup=15  scheduler=plateau  threshold=0.785  margin=1.493
📊 TOP 5 : #17 0.9555 · #8 0.9455 · #22 0.9455 · #29 0.9420 · #27 0.9409  │  📉 PIRE : #0 0.7253
💡 fANOVA : threshold 32% │ dropout 29% │ lr 15% │ warmup 9% │ hidden_dim 6% │ margin 5%
   ⚠ best val 0.9555 → test 0.8039 (−0.048) : sur-apprentissage de la validation 38 paires
```

### 📜 Logs Optuna — amazon `triplet` (9 trials — sauvetage du collapse)

```
🏆 BEST TRIAL — #4   composite=0.8088  auc=0.8932  f1=0.6340  prec=0.466  rec=0.990  acc=0.6190  gap=-0.450
🔧 BEST : lr=3.65e-4  batch=64  hid=128  wd=2.5e-5  warmup=3  scheduler=cosine  threshold=0.823  margin=1.565  HNM=False  mining_start=4
📊 TOP 5 : #4 0.8088 · #3 0.7880 · #8 0.7790 · #1 0.7690 · #6 0.7646     │  📉 PIRE : #7 0.6906
💡 fANOVA : lr 33% │ mining_start_epoch 29% │ margin 9% │ dropout 7%
   → lr basse (3.6e-4) sort triplet du collapse (normal ep★=3 lr trop haut) ; test final 0.8413
```

### 📜 Logs Optuna — amazon `bce_focal` (7 trials — TPE NON activé, piège focal)

```
🏆 BEST TRIAL — #3   composite=0.7856  auc=0.8798  f1=0.7321  prec=0.762  rec=0.704  acc=0.8282  gap=-0.102
🔧 BEST : lr=1.24e-3  batch=32  hid=64  wd=6.98e-4  warmup=4  scheduler=cosine  threshold=0.783
         focal_alpha=0.717  focal_gamma=1.178  pos_weight=2.657  label_smoothing=0.0421
📊 TOP 5 : #3 0.7856 · #5 0.7568 · #0 0.7456 · #4 0.7443 · #1 0.7147     │  📉 PIRE : #6 0.7022
💡 fANOVA : weight_decay 23% │ hidden_dim 19% │ pos_weight 15% │ focal_alpha 9% │ warmup 8%
   ⚠ 7 trials < n_startup 8 → Random Search (timeout) ; best bce-flavored CASSE focal en test (−0.125)
```

*(Logs complets train/val par epoch — visibles dans le dashboard, onglet Détail.)*

---

## §6 — GÉNÉRALISATION CROSS-DOMAIN (holdout DBLP — 2 SOURCES)

> DBLP-ACM évalué depuis 2 sources, chacune ré-encode DBLP avec SON vocab + SES poids → 2 deltas/loss.
> `delta = composite(dblp via vocab source) − composite(source sur son test)`. DBLP évalué en **2 modes** :
> HOLDOUT-NORMAL **et** HOLDOUT-TUNED (poids tunés des sources) — comparés ci-dessous (G22).

### Les 2 sources côte à côte (vocab amazon char · vocab restaurants char)

| Loss | DBLP·amz | src amz | **Δ_amz** | DBLP·rest | src rest | **Δ_rest** | robuste 2 sources ? |
|------|----------|---------|-----------|-----------|----------|------------|---------------------|
| bce | 0.9333 | 0.7934 | **+0.140** | 0.8920 | 0.8894 | +0.003 | oui (asymétrique) |
| **focal ★** | 0.9474 | 0.8021 | **+0.145** | 0.8778 | 0.8730 | +0.005 | **oui** |
| contrastive | 0.8589 | 0.6932 | **+0.166** | 0.8851 | 0.8523 | +0.033 | **illusion** (collapse prec 0.50) |
| triplet | 0.8740 | 0.6875 | **+0.186** | 0.8722 | 0.8402 | +0.032 | oui (sur-prédit) |

**Interprétation 2-sources :**
- **Tous les Δ sont positifs** → char_bilstm généralise « vers le haut ». **MAIS attention au headroom** : depuis
  **amazon**, les Δ sont énormes (+0.14 à +0.19) **parce que la source amazon est faible** (REVIEW, 0.69-0.80) — il y
  a beaucoup de marge sous le plafond. Depuis **restaurants** (source forte 0.84-0.89), les Δ sont **petits**
  (+0.003 à +0.033) : pas de marge. → **un grand Δ_amz ne prouve pas une grande robustesse, juste une source médiocre.**
- **focal = champion holdout réel** : composite 0.9474 absolu **et** prec 0.800 (le seul à tenir l'objectif sur DBLP).
- **contrastive Δ_amz=+0.166 est trompeur** : DBLP composite 0.8589 mais **prec 0.50 (2224 FP, tout positif)** → le
  collapse amazon se propage. Le composite monte par l'AUC (0.981), pas par l'utilité. **Ne jamais déployer contrastive
  cross-domain pour ce modèle.**
### HOLDOUT-TUNED — le tuning aide-t-il à généraliser ? (poids des sources TUNÉS · G22 complet)

| Loss | DBLP·amz tuned | src amz tuned | **Δ_amz** | DBLP·rest tuned | src rest tuned | **Δ_rest** | Δ vs normal (amz) |
|------|----------------|---------------|-----------|-----------------|----------------|------------|-------------------|
| **bce ★ (tuned)** | 0.9456 | 0.8144 | **+0.131** | 0.8951 | 0.9510 | −0.056 | +0.012 |
| focal | 0.8731 | 0.6773 | **+0.196** | 0.8942 | 0.8898 | +0.004 | **−0.074** 🔴 |
| contrastive | 0.8695 | 0.7135 | **+0.156** | 0.8475 | 0.8039 | +0.044 | +0.011 |
| triplet | 0.8875 | 0.8413 | +0.046 | 0.8524 | 0.8905 | −0.038 | +0.014 |

**Verdict HOLDOUT-TUNED : NEUTRE — et le piège du « headroom » s'aggrave.**
- **bce devient le meilleur holdout tuné** (DBLP 0.9456), quasi égal au focal normal (0.9474) → le verdict de production
  ne change pas (G22 bce +0.012).
- **focal régresse fortement sur DBLP au tuning** (0.9474 → 0.8731, G22 **−0.074**) alors que son **Δ_amz GONFLE à +0.196**.
  C'est l'illustration parfaite du piège déjà signalé : le tuning a **effondré la source focal amazon** (0.8021 → 0.6773,
  l'étude partagée `bce_focal` casse focal, cf. §5) → le Δ explose artificiellement pendant que le DBLP réel descend.
  **Un grand Δ_tuned ne signifie pas mieux généraliser** — il faut lire le composite DBLP absolu, pas le delta.
- **contrastive reste une illusion** (DBLP 0.8695, prec ≈ 0.50, collapse char) en tuned comme en normal — le tuning ne le répare pas.
- **Bilan** : holdout char_bilstm = **bce** (tuné, DBLP 0.9456) ou **focal normal** (0.9474) ; contrastive interdit. Le tuning
  est NEUTRE sur le meilleur transfert et nuisible à focal → privilégier bce tuné ou focal non tuné.

### Graphiques holdout DBLP (G18-G22 — sur disque)

| | |
|---|---|
| ![G18 dégradation par métrique](../results/cpu/dblp_acm/char_bilstm/normal/plots/G18_metric_degradation.png) | ![G19 décalage des scores](../results/cpu/dblp_acm/char_bilstm/normal/plots/G19_score_shift.png) |
| **G18** — dégradation par métrique (source → DBLP) | **G19** — décalage de distribution des scores source vs DBLP |
| ![G20 transfert de seuil](../results/cpu/dblp_acm/char_bilstm/normal/plots/G20_threshold_transfer.png) | ![G21 delta par source/loss](../results/cpu/dblp_acm/char_bilstm/normal/plots/G21_delta_by_source_loss.png) |
| **G20** — drift du seuil cross-domain (+0.15 nécessaire) | **G21** — delta par source × loss : focal/bce Δ+ stables, contrastive trompeur |
| ![G22 delta normal vs tuned](../results/cpu/dblp_acm/char_bilstm/tuned/plots/G22_delta_normal_vs_tuned.png) | |
| **G22** — généralisation normal vs tuned (COMPLET) : bce stable, **focal s'effondre (−0.074)** car sa source tunée a collapsé | |

---

## §7 — TABLE D'ACTIONS YAML (réinjectable)

| Modèle·loss·dataset | A → B | Critère | Preuve | Impact chiffré | Confiance | MIT |
|---------------------|-------|---------|--------|----------------|-----------|-----|
| **char_bilstm·focal·amazon (tuned)** | **séparer focal de l'étude `bce_focal`** (study Optuna dédié) | régression −0.125 | best #3 bce-flavored (pos_weight) appliqué à focal → prec 0.694→0.543 | restaure focal ≈ 0.8021 | 🟢 prouvé | L1 |
| char_bilstm·contrastive·amazon | **vocab char → ngram** (passer à ngram_bilstm) ou désactiver contrastive | COLLAPSE sgap 0.012 | 392 FP, irrécupérable au seuil (§4), tuning ne répare pas (§5) | élimine le collapse | 🟢 prouvé | L2 |
| char_bilstm·triplet·amazon | adopter best_params tuné (lr 3.6e-4, margin 1.57) | sauvetage collapse | TPE +0.154, AUC 0.728→0.926 | 0.6875→0.8413 | 🟢 prouvé | L2 |
| char_bilstm·bce·amazon | adopter seuil tuné 0.78 + params | prec 0.609→0.848 | sweep §4 : seule cellule amazon objectif | objectif tenu | 🟢 prouvé | L1 |
| char_bilstm·bce·resto | adopter seuil tuné 0.752 (drift C8=0.098) | gain réel | tuned +0.062, CI SUSPECT→SOLIDE | 0.8894→0.951 | 🟢 prouvé | L1 |
| char_bilstm·contrastive·resto (tuned) | **NE PAS appliquer le best trial** (#17 sur-tune) | régression −0.048 | best val 0.9555 → test 0.8039 | garder le normal | 🟢 prouvé | L2 |
| char_bilstm·amazon (toutes études) | **augmenter n_trials ≥ 20** (timeouts) | TPE non activé (7-9 trials) | n_startup=8 jamais franchi sur bce_focal/contrastive | gains sous-estimés | 🟡 estimé | L2 |
| char_bilstm·triplet·resto | monter seuil 0.85→0.90 si prec visé | 8 FP à 0.85 | prec 0.667 | prec ↑ | 🟡 estimé | L1 |

---

## §8 — DÉCISION FINALE + MÉTHODOLOGIE

### Décision par dataset
| Dataset | Décision | Loss de production | Condition |
|---------|----------|--------------------|-----------|
| restaurants | **DEPLOY** | bce (composite, tuné 0.951) couvert par contrastive (stabilité K-fold) | surveiller CI SUSPECT (38 paires) ; ne pas tuner contrastive (sur-tune) |
| amazon_google | **REVIEW** | **bce tuné** (seul à tenir acc&prec>0.80) ou triplet tuné (composite) | **désactiver contrastive** (collapse irrécupérable) ; re-tuner avec ≥20 trials |
| dblp (holdout) | **DEPLOY** | **bce tuné (0.9456) ou focal normal (0.9474)** | contrastive INTERDIT cross-domain (prec 0.50) ; seuil +0.15 ; ne pas tuner focal (régresse −0.074) |

### Verdict de recherche (la question posée en intro)
**La bidirectionnalité ne corrige PAS le collapse char sur texte long.** char_bilstm re-collapse sur amazon
exactement comme char_lstm (contrastive prec 0.333 → 0.333, sgap 0.022 → 0.012). Elle **stabilise** le texte court
(restaurants 4/4 GOOD) mais c'est un gain de *capacité/régularisation* (R-Drop), pas le bon *biais inductif*. Le
correctif structurel est le **vocabulaire n-gramme** → comparaison directe attendue avec `ngram_bilstm` (#7).

### Limites / à compléter
- **TPE non activé sur amazon** (7-9 trials < 8 startup) → re-tuner avec timeouts relevés (les gains réels sont sous-estimés).
- **holdout-tuned : FAIT** → §6 Δ_tuned rempli (bce tuné DBLP 0.9456, NEUTRE), G22 complet. focal régresse sur DBLP
  (−0.074) car sa source tunée a collapsé → confirme le piège « grand Δ_tuned ≠ meilleure généralisation ».
- **focal tuned = régression amazon** (−0.125) → étude `bce_focal` à scinder (action §7, 4ᵉ confirmation projet).
- **Δ_amz gonflés par source faible** : interpréter la robustesse via Δ_rest (petite marge) + composite absolu, pas via Δ_amz seul.

---
*Sources disque : run_report.json · metrics.json · predictions_{loss}.csv · cv_report.json · optuna_{strategy}.json.
Audit 2026-06-13.*