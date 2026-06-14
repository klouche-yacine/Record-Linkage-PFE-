---
model: ngram_rnn
complexite: ★★★
mit: L2
vocab: ngram
score_formula: (cosine(A,B) + 1) / 2
champion_loss_objectif: dataset-dependent   # focal (resto normal) · triplet (tuned ×2) · contrastive/focal (dblp)
objectif: "accuracy>0.80 ET precision>0.80, recall max"
datasets:
  restaurants:
    decision: REVIEW              # normal : best_loss triplet 0.8314 est un COLLAPSE (prec 0.421) → tuned DEPLOY (triplet 0.9646)
    best_loss: triplet
    composite: 0.8314             # ⚠ ILLUSOIRE — collapse (sgap 0.022, prec 0.421, 22 FP). Best HONNÊTE normal = contrastive 0.7966
    auc: 0.9860
    f1: 0.5930
    recall: 1.0000
    prec: 0.4210
    acc: 0.4210
    objectif_atteint: false         # normal : focal (prec 0.846) seul propre mais acc 0.816 ; le best triplet collapse
    ci_status: SUSPECT              # test 38 + collapse triplet
    tuned: true
    tuned_best_loss: triplet
    tuned_composite: 0.9646
    tuning_verdict: AIDE_DECISIF    # tuning RÉPARE le collapse triplet (margin 1.25 → 0.83 collapse → 0.9646 sain) ; bce/focal OVERFIT
    tuned_metrics:                  # 4 losses complètes (test 38) — pour dashboard
      bce:         {comp: 0.7208, auc: 0.912, f1: 0.640, prec: 0.889, recall: 0.500, acc: 0.763, sgap: 0.188, ep: 57, statut: OVERFIT, delta: -0.004}
      focal:       {comp: 0.6629, auc: 0.855, f1: 0.583, prec: 0.875, recall: 0.438, acc: 0.737, sgap: 0.176, ep: 60, statut: OVERFIT, delta: -0.127}
      contrastive: {comp: 0.7974, auc: 0.940, f1: 0.741, prec: 0.909, recall: 0.625, acc: 0.816, sgap: 0.241, ep: 50, statut: GOOD,    delta: +0.001}
      triplet:     {comp: 0.9646, auc: 0.997, f1: 0.914, prec: 0.842, recall: 1.000, acc: 0.921, sgap: 0.220, ep: 7,  statut: GOOD,    delta: +0.133}
  amazon_google:
    decision: REVIEW              # normal focal 0.846 prec 0.794 < objectif → tuned DEPLOY (triplet 0.9362)
    best_loss: focal
    composite: 0.8460
    auc: 0.9120
    f1: 0.8000
    recall: 0.8060
    prec: 0.7940
    acc: 0.8660
    objectif_atteint: false         # focal normal prec 0.794 < 0.80 (à 0.6 pt) ; SEUL le triplet TUNED (prec 0.936) tient l'objectif
    ci_status: SOLIDE               # test 588 (w≈0.07)
    tuned: true
    tuned_best_loss: triplet
    tuned_composite: 0.9362
    tuning_verdict: AIDE_FORT       # triplet +0.111 (0.825→0.936, prec 0.936) · contrastive +0.205 (sort de sous-prédiction) · bce −0.014 · focal +0.007
    tuned_metrics:                  # 4 losses complètes (test 588) — pour dashboard
      bce:         {comp: 0.8101, auc: 0.892, f1: 0.743, recall: 0.781, prec: 0.708, acc: 0.820, sgap: 0.270, ep: 30, statut: GOOD, delta: -0.014}
      focal:       {comp: 0.8530, auc: 0.930, f1: 0.767, recall: 0.872, prec: 0.684, acc: 0.823, sgap: 0.250, ep: 15, statut: GOOD, delta: +0.007}
      contrastive: {comp: 0.9014, auc: 0.961, f1: 0.818, recall: 0.949, prec: 0.718, acc: 0.859, sgap: 0.101, ep: 14, statut: GOOD, delta: +0.205}
      triplet:     {comp: 0.9362, auc: 0.975, f1: 0.917, recall: 0.898, prec: 0.936, acc: 0.946, sgap: 0.149, ep: 8,  statut: GOOD, delta: +0.111}
  dblp_holdout:
    decision: ROBUSTE
    best_loss: contrastive
    composite: 0.9388
    acc: 0.9300
    prec: 0.9690
    recall: 0.8880
    n_sources: 2                    # DBLP évalué via vocab amazon ET vocab restaurants
    delta_normal: 0.242700          # composite(dblp contrastive 0.9388) − composite(source amazon contrastive 0.6961) — ⚠ Δ gonflé (source faible)
    delta_tuned: -0.002500          # composite(dblp tuned triplet 0.9337) − composite(source amazon triplet tuned 0.9362)
    tuning_holdout_verdict: NUIT_LEGER  # toutes les losses régressent un peu sur DBLP au tuning (G22 −0.003 à −0.072)
    source_dataset: amazon_google
    verdict: ROBUSTE                # focal Δ+ FRANC depuis les 2 sources sans collapse (amz +0.087, rest +0.141, prec 0.894)
    sources:                        # 2-source holdout — delta par source × loss
      amazon_google:
        bce:         {dblp: 0.9315, src: 0.8246, delta: +0.107}
        focal:       {dblp: 0.9333, src: 0.8460, delta: +0.087}
        contrastive: {dblp: 0.9388, src: 0.6961, delta: +0.243}   # Δ gonflé : source contrastive amazon faible (0.696)
        triplet:     {dblp: 0.9365, src: 0.8251, delta: +0.111}   # prec 0.736 — sur-prédit
      restaurants:
        bce:         {dblp: 0.8914, src: 0.7246, delta: +0.167}
        focal:       {dblp: 0.9310, src: 0.7898, delta: +0.141}
        contrastive: {dblp: 0.8772, src: 0.7966, delta: +0.081}
        triplet:     {dblp: 0.8651, src: 0.8314, delta: +0.034}   # source resto triplet = collapse (0.831 illusoire)
    sources_tuned:                  # 2-source holdout TUNED (poids + vocab source TUNÉS)
      amazon_google:
        bce:         {dblp: 0.8946, src: 0.8101, delta: +0.085}
        focal:       {dblp: 0.9143, src: 0.8530, delta: +0.061}
        contrastive: {dblp: 0.8667, src: 0.9014, delta: -0.035}   # prec 0.506 — collapse tuned
        triplet:     {dblp: 0.9337, src: 0.9362, delta: -0.003}
      restaurants:
        bce:         {dblp: 0.9358, src: 0.7208, delta: +0.215}
        focal:       {dblp: 0.9355, src: 0.6629, delta: +0.273}   # source focal resto tunée OVERFIT (0.663) → Δ gonflé
        contrastive: {dblp: 0.9117, src: 0.7974, delta: +0.114}
        triplet:     {dblp: 0.9660, src: 0.9646, delta: +0.001}
    delta_tuned_vs_normal:          # G22 — composite(dblp tuned) − composite(dblp normal), source amazon
      bce: -0.0368
      focal: -0.0190
      contrastive: -0.0720
      triplet: -0.0028
    champion_cross_source: focal    # seul Δ+ FRANC depuis les 2 sources sans collapse ni headroom trompeur (normal)
champion_par_dataset:
  restaurants: triplet              # tuné (normal triplet = collapse)
  amazon_google: triplet            # tuné (normal focal)
  dblp_holdout: contrastive
tuning:
  disponible: [amazon_google, restaurants]
  manquant: []
  optuna_trials:
    amazon_google: {bce_focal: 20, contrastive: 27, triplet: 28}   # TPE actif partout (≥8)
    restaurants:   {bce_focal: 39, contrastive: 67, triplet: 57}
  tpe_actif: true                  # tous ≥ 8 trials (≠ char_bilstm/ngram_bilstm)
runs_disponibles:
  restaurants: {normal: true, tuned: true, cv: true}
  amazon_google: {normal: true, tuned: true, cv: false}
  dblp_acm: {holdout_normal: true, holdout_tuned: true}
date_audit: 2026-06-13
---

# ngram_rnn — N-gram GRU Siamese (★★★ · MIT L2)

> **Encodeur** : `nn.Embedding(ngram_vocab, 128, padding_idx=0)` → **GRU** (hidden=128, 2 couches,
> **unidirectionnel**) → `_mean_pool` (masqué sur les non-PAD) → `F.normalize` L2 →
> **score = `(cosine(A,B)+1)/2`**. **Clone de `ngram_lstm` (#5) avec `nn.GRU` au lieu de `nn.LSTM`** :
> 2 gates (reset/update) au lieu de 3 (forget/input/output/cell) → **plus léger, converge plus vite**, pas
> de cell state. Même vocabulaire (trigrammes char, emb_dim 128).
>
> **Comment lire cette fiche** : §1.0 = *comment* le texte traverse le modèle · §1 = ce qu'il *apprend* ·
> §2 = résultats *réels* test · §3 = *robustes* (CI + K-fold) · §4 = seuil objectif · §5 = le *tuning*
> aide-t-il · §6 = *généralise*-t-il (holdout 2 sources) · §7 = actions · §8 = décision.
>
> **Thèse de la fiche — le modèle où le TUNING est DÉCISIF.** ngram_rnn est un GRU léger : en **normal** il a
> **deux faiblesses sévères**. (1) Sur **restaurants**, sa loss nominalement « meilleure » (triplet, composite 0.8314)
> est en réalité un **COLLAPSE total** : il prédit **toutes** les paires comme match (prec 0.421, **22 FP / 0 FN**,
> sgap 0.022). (2) Sur **amazon**, focal (0.846) reste **sous l'objectif** precision (0.794 < 0.80). Verdict normal :
> **REVIEW ×2**. Le **tuning renverse complètement le diagnostic** : il **répare le collapse triplet** (margin
> 0.5→1.25 → triplet 0.83 *illusoire* → **0.9646 SAIN**, prec 0.842, sgap 0.22) et **fait monter amazon en DEPLOY**
> (triplet 0.825→**0.9362**, prec 0.936). C'est le contre-exemple parfait de char_bilstm/ngram_bilstm (où le tuning
> était neutre) : **ici le tuning n'est pas un luxe, c'est ce qui rend le modèle déployable.** En cross-domain
> (dblp), le modèle généralise bien dès le normal (contrastive 0.9388, focal robuste 2 sources).

---

## §1.0 — ARCHITECTURE PAS-À-PAS (comment une paire traverse le modèle)

> Trace du forward réel (`models/ngram_rnn.py` `encode()` → `SiameseBase.forward()`), dimensions pour
> `emb_dim=128`, `hidden_dim=128`. La colonne **pourquoi** est ancrée sur une preuve de CET audit.

| # | Étape (code) | Transformation des dimensions | Pourquoi (preuve audit) |
|---|--------------|-------------------------------|--------------------------|
| 1 | **clean** `_clean_text` | `"Art's Deli"` → `"art's deli"` | NFC + lowercase ; restaurants `normalize_phone` ; amazon `strip_html` + `min_token=2` |
| 2 | **tokenize n-gramme** `_tokenize` | `"katsu"` → `[ka,at,ts,su, kat,ats,tsu]` | vocab **n-gramme de CARACTÈRES** (n∈[2,3]), pas des mots. Même vocab que ngram_lstm (#5) |
| 3 | **ids + pad** | `[batch, seq_len]` (PAD_IDX=0) | padding_idx=0 ignoré par l'embedding ET masqué au pooling [R06] |
| 4 | **Embedding** `nn.Embedding(V,128,pad=0)` | `[batch, seq_len]` → `[batch, seq_len, 128]` | chaque trigramme → vecteur 128-d appris from scratch (MIT L1) |
| 5 | **GRU** `nn.GRU(128,128,layers=2)` | `[batch, seq_len, 128]` → `[batch, seq_len, 128]` | **unidirectionnel** (gauche→droite). **2 gates (reset/update)** vs 3 pour LSTM → moins de paramètres, **convergence plus rapide** (ep★ souvent bas — §1). MIT L1/L2 : gates + BPTT |
| 6 | **mean pool** `_mean_pool` | `[batch, seq_len, 128]` → `[batch, 128]` | moyenne **masquée** sur les positions non-PAD (guard div0 `clamp(1e-9)` [R06]). Comme ngram_lstm — PAS de concat max (≠ bilstm) |
| 7 | **F.normalize** `p=2, dim=1` [R01] | `[batch, 128]` → `[batch, 128]` sur l'hypersphère | metric learning : distance angulaire (cosine) — contrat R01 commun aux 11 encodeurs |
| 8 | **forward Siamese** [R02] | `encode(A), encode(B)` → `cosine` → `(cosine+1)/2` | poids **partagés** A/B ; score ∈ [0,1]. Seuil per-loss décide match/non-match |

**Pourquoi un GRU léger ici (ancré sur le collapse triplet §2).** Le GRU converge vite (ep★=4 pour triplet normal
restaurants) — *trop* vite : avant que la marge triplet (0.5 d'origine) ne sépare les classes → l'espace s'effondre,
tous les scores montent à ~1.0 (sgap 0.022, 22 FP). **La légèreté du GRU amplifie ce risque** (moins de capacité de
régularisation interne qu'un LSTM). Le **tuning** corrige en augmentant la marge (→1.25) et en ralentissant la
convergence (warmup) → l'effondrement disparaît (§5). C'est l'inverse d'un problème de vocab (cf. char_lstm) : ici
le vocab ngram est bon, c'est la **dynamique d'entraînement** (marge + lr) qui devait être recalibrée.

---

## §0 — SYNTHÈSE & DÉCISION

| Dataset | Décision | best_loss (composite) | champion objectif (acc&prec>0.80) | En une phrase |
|---------|----------|-----------------------|-----------------------------------|---------------|
| **restaurants** | **REVIEW → DEPLOY (tuné)** | triplet 0.8314 ⚠ **COLLAPSE** (prec 0.421) | focal normal (prec 0.846) · **triplet tuné** (prec 0.842, acc 0.921) | normal : triplet **collapse** (22 FP) ; **tuning le RÉPARE** → triplet 0.9646 sain |
| **amazon_google** | **REVIEW → DEPLOY (tuné)** | focal 0.8460 (prec 0.794 < 0.80) | **triplet tuné** (prec 0.936) | normal focal à 0.6 pt de l'objectif ; **tuning fait monter triplet à 0.9362** |
| **dblp (holdout)** | **ROBUSTE** | contrastive 0.9388 · Δ=+0.243 | contrastive (prec 0.969) / focal (prec 0.894) | généralise bien dès le normal ; **tuning NUIT légèrement** (G22 toutes ≤0) |

**Verdict modèle.** ngram_rnn (GRU léger, 2 gates) est **le modèle du projet où le tuning fait la différence entre
échec et déploiement**. En **normal**, il est REVIEW sur les deux datasets entraînés : restaurants a un **collapse
triplet** (la « meilleure » composite 0.8314 cache prec 0.421, 22 FP — il prédit tout match), amazon a focal sous
l'objectif precision (0.794). Le **tuning renverse tout** : margin 0.5→1.25 + warmup **réparent le collapse triplet**
(0.83 illusoire → **0.9646** sain, prec 0.842) et **propulsent amazon** (triplet 0.825→**0.9362**, prec 0.936,
contrastive +0.205). Sur **dblp** le modèle est déjà robuste en normal (contrastive 0.9388, focal Δ+ depuis les 2
sources), et le tuning n'aide pas la généralisation (G22 toutes ≤ 0). Point fort méthodologique : Optuna a tourné
**proprement** ici (20-67 trials, TPE actif partout) — contrairement à char_bilstm/ngram_bilstm — donc les gains sont
**réels et fiables**, pas des artefacts de Random Search.

### Rang parmi les 11 modèles (source `comparison_master.md`)

| Dataset | Rang ngram_rnn | composite (best_loss) | lecture |
|---------|----------------|------------------------|---------|
| restaurants | **bas en normal, haut en tuné** | 0.8314 ⚠ → 0.9646 tuné | le normal est trompeur (collapse) ; lire le tuné |
| amazon_google | **milieu, haut en tuné** | 0.846 focal → 0.9362 triplet tuné | gain de tuning parmi les plus forts du projet (+0.090) |

---

## §1 — CE QUE LE MODÈLE APPREND (dynamique train → val → test)

> Source : `run_{loss}.log` PARTIE 1/2/3 + `convergence_speed`/`best_epoch`/`gap`/`score_gap` du run_report.

### Synthèse de l'apprentissage — 4 losses × 2 datasets (normal)

| Dataset | Loss | ep★ | gap (train−val) | score_gap | ce qu'il apprend |
|---------|------|-----|------------------|-----------|------------------|
| resto | triplet (best ⚠) | **4** | −0.532 | **0.022** | **COLLAPSE** : converge en 4 ep, marge 0.5 insuffisante → tout à ~1.0 (prec 0.421, 22 FP) |
| resto | contrastive | 15 | −0.405 | 0.221 | **le plus sain en normal** (sgap 0.22, prec 0.80) — loss de référence normale |
| resto | focal | 13 | −0.061 | 0.193 | prec 0.846 (le plus propre) mais recall 0.688 — sous-prédit |
| resto | bce | 13 | −0.002 | 0.216 | prec 1.0 mais recall 0.50 (rate la moitié des matches) |
| amazon | **focal ★** | 43 | −0.002 | 0.235 | **meilleure séparation** (sgap 0.235), prec 0.794 (à 0.6 pt de l'objectif) |
| amazon | triplet | **4** | −0.451 | 0.133 | converge trop vite (ep 4), sgap faible — sur-prédit (prec 0.81 mais frontière floue) |
| amazon | bce | 14 | +0.030 | 0.223 | prec 0.734, équilibré |
| amazon | contrastive | 31 | −0.316 | 0.170 | **sous-prédit** (rec 0.49, prec 0.881) — sélectif |

**Lecture.** Le **GRU converge très vite** (ep★=4 pour triplet sur les 2 datasets) — c'est sa signature (2 gates,
léger). Sur **restaurants/triplet**, cette vitesse est fatale : il s'effondre avant que la marge ne sépare les classes
(sgap 0.022 = distributions match/non-match confondues). Sur **amazon**, focal prend le temps (ep 43) et sépare bien
(sgap 0.235) mais reste à 0.6 pt de l'objectif precision. La leçon : **le GRU a besoin d'une marge forte + d'un
warmup** pour ne pas collapser — exactement ce que le tuning apporte (§5).

---

## §2 — RÉSULTATS RÉELS SUR TEST (4 losses × normal/tuned)

### Restaurants — NORMAL (test : 38 paires · 16 pos / 22 neg · seuil 0.80)

| Loss | composite | AUC | F1 | prec | recall | acc | score_gap | statut |
|------|-----------|-----|----|----|--------|-----|-----------|--------|
| triplet (best) | 0.8314 | 0.986 | 0.593 | **0.421** | 1.000 | 0.421 | **0.022** | ⚠ **COLLAPSE** (22 FP, prédit tout match) |
| **contrastive** | 0.7966 | 0.842 | 0.774 | 0.800 | 0.750 | 0.816 | 0.221 | GOOD (le plus sain normal) |
| focal | 0.7898 | 0.872 | 0.759 | 0.846 | 0.688 | 0.816 | 0.193 | GOOD (prec 0.846) |
| bce | 0.7246 | 0.895 | 0.667 | 1.000 | 0.500 | 0.789 | 0.216 | GOOD (sous-prédit, rec 0.50) |

> ⚠ **Le composite 0.8314 de triplet est un piège** : porté par l'AUC (0.986) alors que le seuil est inutilisable
> (prec 0.421). C'est le collapse documenté (margin triplet 0.5 trop faible). Le best **honnête** normal est
> **contrastive 0.7966**.

### Restaurants — TUNED — 4 losses (test 38 paires)

| Loss | composite | AUC | F1 | prec | recall | acc | ep★ | Δ vs normal | statut |
|------|-----------|-----|----|----|--------|-----|-----|-------------|--------|
| **triplet ★** | **0.9646** | 0.997 | 0.914 | 0.842 | 1.000 | 0.921 | 7 | **+0.133** (collapse RÉPARÉ) | GOOD |
| contrastive | 0.7974 | 0.940 | 0.741 | 0.909 | 0.625 | 0.816 | 50 | +0.001 | GOOD |
| bce | 0.7208 | 0.912 | 0.640 | 0.889 | 0.500 | 0.763 | 57 | −0.004 | **OVERFIT** (ep 57) |
| focal | 0.6629 | 0.855 | 0.583 | 0.875 | 0.438 | 0.737 | 60 | −0.127 | **OVERFIT** (ep 60, MAX) |

→ **Le tuning RÉPARE le collapse triplet** (margin 1.25 → prec 0.421→0.842, sgap 0.022→0.22, composite 0.9646). Mais
il **pousse bce/focal en OVERFIT** (ep 57/60 = MAX, gap +0.225/+0.291) : sur 38 paires, l'étude `bce_focal` longue
sur-ajuste. → **triplet est le choix de production tuné** ; ne pas déployer bce/focal tuné restaurants.

### Amazon-Google — NORMAL (test : 588 paires · 196 pos / 392 neg · seuil 0.75)

| Loss | composite | AUC | F1 | prec | recall | acc | score_gap | statut |
|------|-----------|-----|----|----|--------|-----|-----------|--------|
| **focal ★** | **0.8460** | 0.912 | 0.800 | 0.794 | 0.806 | 0.866 | 0.235 | GOOD (prec à 0.6 pt de l'objectif) |
| triplet | 0.8251 | 0.919 | 0.773 | 0.810 | 0.740 | 0.855 | 0.133 | GOOD |
| bce | 0.8246 | 0.895 | 0.766 | 0.734 | 0.801 | 0.837 | 0.223 | GOOD |
| contrastive | 0.6961 | 0.866 | 0.630 | 0.881 | 0.490 | 0.808 | 0.170 | GOOD (sous-prédit, rec 0.49) |

### Amazon-Google — TUNED — 4 losses (test 588 paires)

| Loss | composite | AUC | F1 | prec | recall | acc | ep★ | Δ vs normal | statut |
|------|-----------|-----|----|----|--------|-----|-----|-------------|--------|
| **triplet ★** | **0.9362** | 0.975 | 0.917 | **0.936** | 0.898 | 0.946 | 8 | **+0.111** | GOOD |
| contrastive | 0.9014 | 0.961 | 0.818 | 0.718 | 0.949 | 0.859 | 14 | **+0.205** | GOOD |
| focal | 0.8530 | 0.930 | 0.767 | 0.684 | 0.872 | 0.823 | 15 | +0.007 | GOOD |
| bce | 0.8101 | 0.892 | 0.743 | 0.708 | 0.781 | 0.820 | 30 | −0.014 | GOOD |

→ **Tuning AIDE FORT amazon** : triplet 0.825→**0.9362** (prec 0.936, tient l'objectif), contrastive sort de la
sous-prédiction (+0.205). Optuna a tourné 20-28 trials (TPE actif) → gains **fiables**. **triplet tuné = production amazon.**

### DBLP-ACM — HOLDOUT (source = amazon_google · 4448 paires · aucun entraînement)

| Loss | composite | prec | recall | score_gap | lecture |
|------|-----------|------|--------|-----------|---------|
| **contrastive ★** | **0.9388** | 0.969 | 0.888 | 0.329 | meilleur composite + prec 0.969 (Δ gonflé par source faible 0.696) |
| triplet | 0.9365 | 0.736 | 0.997 | 0.225 | sur-prédit (prec 0.736) |
| focal | 0.9333 | 0.894 | 0.922 | 0.312 | **le plus équilibré** — Δ+ franc depuis les 2 sources |
| bce | 0.9315 | 0.845 | 0.944 | 0.287 | sain |

### Erreurs réelles — paires concrètes (extraites de `predictions_{loss}.csv`)

- **resto / triplet normal = COLLAPSE (22 FP, 0 FN)** : `art's delicatessen 12224 ventura blvd…` vs `the palm 9001
  santa monica blvd…` scoré **0.969** (FP) — deux restaurants totalement différents. `art's…` vs `four seasons grill
  room…` scoré 0.976. → le modèle prédit **tout** comme match (recall 1.0, prec 0.421). Preuve visuelle du collapse.
- **amazon / focal (41 FP, 38 FN)** : FN s=0.702 `x-oom movie clone 3 gold…` vs `xoom movie clone 3 gold…` (« x-oom »
  vs « xoom » — espace/tiret) ; FP s=0.848 deux logiciels distincts partageant du vocabulaire générique. Frontière
  produit/version fine — typique amazon.

---

## §3 — RÉSULTATS ROBUSTES (Bootstrap CI + K-fold 6 folds)

### Bootstrap CI (n=1000, IC 95 %, stratifié — ROBUST-A)

| Cellule | composite | IC 95 % | largeur | solidité |
|---------|-----------|---------|---------|----------|
| resto / triplet normal | 0.8314 | [0.817 – 0.837] | 0.020 | CI étroit **mais collapse** (CI ne détecte pas le collapse — prec 0.421) |
| resto / triplet tuné ★ | 0.9646 | [0.928 – 1.000] | 0.072 | SUSPECT (test 38) |
| amazon / focal normal | 0.8460 | [0.809 – 0.880] | 0.071 | **SOLIDE** (test 588) |
| amazon / triplet tuné ★ | 0.9362 | [0.912 – 0.957] | 0.045 | **SOLIDE** |

> ⚠ Leçon : le **Bootstrap CI ne voit pas le collapse** (triplet normal a un CI très étroit [0.817-0.837] car le
> composite est stable… à une valeur trompeuse). C'est le **score_gap** (0.022) qui le révèle, pas le CI. Les deux
> métriques sont complémentaires (§3 méthodo).

### K-fold 6 folds (restaurants — ROBUST-B) — les 4 losses

| Loss | composite mean ± std | min – max | stabilité |
|------|----------------------|-----------|-----------|
| focal | 0.8852 ± 0.045 | 0.804 – 0.950 | le plus stable |
| bce | 0.8843 ± 0.060 | 0.787 – 0.977 | moyen |
| triplet | 0.8508 ± 0.046 | 0.826 – 0.954 | stable (le K-fold **lisse le collapse** du test ponctuel) |
| contrastive | 0.8473 ± 0.065 | 0.752 – 0.925 | le moins stable |

→ Le K-fold confirme que **focal/bce sont les losses les plus stables en normal** (mean ≈0.885). triplet à 0.851
en moyenne sur 6 folds — le collapse du test ponctuel (0.831, prec 0.421) ne se reproduit pas systématiquement,
mais la dispersion confirme une **loss fragile sans tuning**. → décision : déployer le **triplet TUNÉ** (réparé), pas le normal.

---

## §4 — SWEEP SEUIL OBJECTIF (acc&prec>0.80, recall max · sur predictions réelles)

| Dataset | Loss | seuil YAML | best_threshold_info | drift C8 | action |
|---------|------|-----------|---------------------|----------|--------|
| resto | triplet normal | 0.80 | 0.80 | 0.00 | **inutile** : collapse, aucun seuil ne sauve (prec 0.421) |
| resto | triplet TUNÉ ★ | 0.762 | 0.80 | 0.038 | OK (prec 0.842) |
| resto | bce tuné | 0.760 | 0.60 | **0.16** | ⚠ drift fort (OVERFIT) — ne pas déployer |
| amazon | focal normal | 0.75 | 0.75 | 0.00 | aligné |
| amazon | triplet TUNÉ ★ | 0.79 | 0.80 | 0.01 | aligné (prec 0.936) |
| amazon | contrastive normal | 0.75 | 0.60 | **0.15** | ⚠ sous-prédit → abaisser le seuil |

→ Le collapse triplet normal **ne se corrige PAS par le seuil** (drift 0.00 mais prec 0.421) — il faut **ré-entraîner
avec une marge plus forte** (tuning). Le triplet tuné et focal amazon sont bien alignés (drift ≤ 0.04).

---

## §5 — LE TUNING AIDE-T-IL ? (Optuna · fANOVA · logs console)

### Bilan : tuning **DÉCISIF** — répare le collapse restaurants ET fait monter amazon en DEPLOY

| Étude | Trials | Δ best | Verdict | Pourquoi (fANOVA) |
|-------|--------|--------|---------|-------------------|
| resto bce_focal | 39 | focal −0.127 | RÉGRESSE (OVERFIT) | **hidden_dim (0.78)** domine ; études longues → sur-ajuste 38 paires |
| resto contrastive | 67 | +0.001 | neutre | **hidden_dim (0.61)**, margin (0.20) — déjà sain en normal |
| resto triplet | 57 | **+0.133 (collapse RÉPARÉ)** | **AIDE DÉCISIF** | **hidden_dim (0.63)**, lr (0.07), **margin (1.25)** — la marge sort du collapse |
| amazon bce_focal | 20 | focal +0.007 | neutre | **focal_α (0.26)**, focal_γ (0.17) — TPE actif (≠ char_bilstm) |
| amazon contrastive | 27 | **+0.205** | **AIDE FORT** | **threshold (0.27)**, weight_decay (0.24) — sort de la sous-prédiction |
| amazon triplet | 28 | **+0.111** | **AIDE FORT** | **dropout (0.39)**, threshold (0.17), HNM (ep 6) → prec 0.936 |

### 📜 Best params Optuna (extraits de `optuna_{strategy}.json`)

- **resto triplet** (collapse réparé) : `margin=1.25 · lr=8e-4 · dropout=0.121 · warmup=13 · threshold=0.762`. → la
  **marge 1.25** (vs 0.5 d'origine) + warmup long forcent la séparation → sgap 0.022→0.22.
- **amazon triplet** (best tuned) : `margin=1.13 · HNM=true · mining_start=6 · dropout=0.298 · hidden_dim=256`. → HNM
  + dropout fort → prec 0.936, recall 0.898.
- **amazon contrastive** : `margin=0.636 · threshold=0.830 · weight_decay=1.3e-4`. → recalibrage seuil/marge sort de
  la sous-prédiction (rec 0.49→0.95).

> **Note positive (vs char_bilstm/ngram_bilstm) :** Optuna a tourné **proprement** sur ngram_rnn — toutes les études
> ≥ 20 trials, **TPE activé partout**. Les gains (+0.133 resto triplet, +0.111/+0.205 amazon) sont donc **réels**,
> pas du Random Search. C'est le modèle qui valide le mieux la chaîne de tuning du projet.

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
| **contrastive ★** | **0.9388** | 0.6961 | **+0.243** | 0.8772 | 0.7966 | **+0.081** | ✓ mais Δ_amz gonflé (source 0.696) |
| **focal** | 0.9333 | 0.8460 | **+0.087** | 0.9310 | 0.7898 | **+0.141** | **✓ OUI (le plus franc, prec 0.894)** |
| bce | 0.9315 | 0.8246 | +0.107 | 0.8914 | 0.7246 | +0.167 | ✓ (prec 0.845) |
| triplet | 0.9365 | 0.8251 | +0.111 | 0.8651 | 0.8314 | +0.034 | ✓ mais prec 0.736 (sur-prédit ; source resto = collapse) |

**Interprétation 2-sources :**
- **Tous les Δ sont positifs depuis les 2 sources** — ngram_rnn généralise « vers le haut » de façon équilibrée
  (comme ngram_lstm / ngram_bilstm : le vocab n-gramme transfère bien).
- **focal est le champion holdout réel** : Δ+ franc depuis les 2 vocabulaires (amz +0.087, rest +0.141) **sans
  artefact**, prec 0.894 (utilisable). contrastive a un composite légèrement supérieur (0.9388) mais son Δ_amz +0.243
  est **gonflé** par une source amazon faible (0.696, sous-prédiction normale).
- **triplet sur-prédit en holdout** (prec 0.736) et sa source restaurants est le collapse (0.8314) → Δ_rest peu
  informatif. À ne pas privilégier en cross-domain malgré un composite élevé.

### HOLDOUT-TUNED — le tuning aide-t-il à généraliser ? (poids des sources TUNÉS · G22 complet)

| Loss | DBLP·amz tuned | src amz tuned | **Δ_amz** | DBLP·rest tuned | src rest tuned | **Δ_rest** | Δ vs normal (amz) |
|------|----------------|---------------|-----------|-----------------|----------------|------------|-------------------|
| **triplet ★** | 0.9337 | 0.9362 | −0.003 | 0.9660 | 0.9646 | +0.001 | −0.003 |
| focal | 0.9143 | 0.8530 | +0.061 | 0.9355 | 0.6629 | +0.273 | −0.019 |
| bce | 0.8946 | 0.8101 | +0.085 | 0.9358 | 0.7208 | +0.215 | −0.037 |
| contrastive | 0.8667 | 0.9014 | −0.035 | 0.9117 | 0.7974 | +0.114 | **−0.072** 🔴 |

**Verdict HOLDOUT-TUNED : NUIT LÉGER.** Le tuning **dégrade un peu** la généralisation (G22 toutes ≤ 0, −0.003 à −0.072) :
- **contrastive régresse le plus** (G22 −0.072) : tuné, il sur-prédit (prec 0.506 sur DBLP, Δ_amz devient −0.035) →
  le tuning l'a sur-ajusté au test amazon au détriment du transfert.
- **triplet tuné est le meilleur holdout tuné** (0.9337) mais ne *progresse pas* vs normal (G22 −0.003) ; sa source
  amazon tunée (0.9362) a rattrapé DBLP → Δ_amz ≈ 0.
- Les **Δ_rest positifs gigantesques** (focal +0.273, bce +0.215) sont **trompeurs** : les sources restaurants tunées
  ont OVERFIT/régressé (focal 0.663, bce 0.721) → DBLP paraît « meilleur » par rapport à une référence affaiblie.
  **Lire le composite DBLP absolu, pas le delta** (même piège que char_bilstm).
- **Bilan** : pour le cross-domain, le **NORMAL généralise mieux ou autant** que le tuné. Production holdout =
  **focal NORMAL** (0.9333, prec 0.894, Δ+ franc 2 sources). Le tuning sert l'intra-domaine (§5), pas le transfert.

### Graphiques holdout DBLP (G18-G22 — générés sur disque)

| | |
|---|---|
| ![G18 dégradation par métrique](../results/cpu/dblp_acm/ngram_rnn/normal/plots/G18_metric_degradation.png) | ![G19 décalage des scores source→DBLP](../results/cpu/dblp_acm/ngram_rnn/normal/plots/G19_score_shift.png) |
| **G18** — dégradation par métrique (ici : *amélioration* source → DBLP) | **G19** — décalage de distribution : matches DBLP nets (focal sgap 0.312) |
| ![G20 transfert de seuil](../results/cpu/dblp_acm/ngram_rnn/normal/plots/G20_threshold_transfer.png) | ![G21 delta par source/loss](../results/cpu/dblp_acm/ngram_rnn/normal/plots/G21_delta_by_source_loss.png) |
| **G20** — drift du seuil cross-domain | **G21** — delta par source × loss : focal Δ+ équilibré depuis les 2 vocabulaires |
| ![G22 delta normal vs tuned](../results/cpu/dblp_acm/ngram_rnn/tuned/plots/G22_delta_normal_vs_tuned.png) | |
| **G22** — généralisation normal vs tuned (COMPLET) : les 4 barres tuned ≤ 0 (contrastive −0.072) → tuning NUIT légèrement au transfert | |

---

## §7 — TABLE D'ACTIONS YAML (réinjectable)

| Cible | Action | Preuve | Source | Gain attendu | Statut | MIT |
|-------|--------|--------|--------|--------------|--------|-----|
| resto `triplet.margin` | **0.5 → 1.25** (déjà appliqué au tuning) | collapse normal (sgap 0.022, 22 FP) | §2/§5 | 0.83 collapse → **0.9646** | 🟢 prouvé | L2 |
| resto `bce/focal` TUNED | **ne pas déployer** (OVERFIT ep 57/60) | gap +0.225/+0.291 | §2 | — | 🔴 proscrire | L1 |
| amazon : adopter **triplet tuné** | déployer (prec 0.936) | +0.111 vs normal | §2/§5 | objectif tenu | 🟢 prouvé | L2 |
| amazon `contrastive.threshold` | 0.75 → 0.65 (normal) | drift C8 = 0.15, sous-prédit | §4 | recall ↑ | 🟢 prouvé | L1 |
| dblp : production = **focal NORMAL** | pas le tuné (G22 ≤ 0) | tuning NUIT au transfert | §6 | — | 🟢 prouvé | L2 |
| dblp triplet/contrastive holdout | ne pas privilégier (prec 0.74 / collapse tuné) | sur-prédisent | §6 | — | 🟡 attention | L2 |

---

## §8 — DÉCISION FINALE + MÉTHODOLOGIE

### Décision par dataset
| Dataset | Décision | Loss de production | Condition |
|---------|----------|--------------------|-----------|
| restaurants | **DEPLOY (via tuned)** | **triplet TUNÉ** (0.9646, prec 0.842) | normal REVIEW (triplet collapse) → **le tuning est obligatoire** ; ne pas déployer bce/focal tuné (OVERFIT) |
| amazon_google | **DEPLOY (via tuned)** | **triplet TUNÉ** (0.9362, prec 0.936) | normal REVIEW (focal prec 0.794) → tuning fait monter à l'objectif |
| dblp (holdout) | **ROBUSTE** | **focal NORMAL** (0.9333, prec 0.894, Δ+ 2 sources) | tuning NUIT légèrement (G22 ≤ 0) → garder le normal |

### Verdict de recherche (la question posée en intro)
**ngram_rnn est le modèle qui démontre que le tuning peut être DÉCISIF, pas cosmétique.** En normal, le GRU léger
échoue deux fois (collapse triplet restaurants prec 0.421 ; focal amazon sous l'objectif) → REVIEW ×2. Le tuning
**répare le collapse** (margin 0.5→1.25, triplet 0.83 illusoire → 0.9646 sain) et **propulse amazon en DEPLOY**
(triplet 0.9362). Contrastement à char_bilstm/ngram_bilstm (tuning neutre), **ici le tuning change le verdict**.
Deux enseignements : (1) un **composite élevé peut cacher un collapse** (triplet 0.8314, prec 0.421) — toujours lire
le score_gap ; (2) un **collapse de dynamique** (marge/lr) se répare par le tuning, contrairement à un **collapse de
vocabulaire** (char_lstm) qui exige de changer le grain du token.

### Limites / à compléter
- **Collapse triplet normal restaurants** : composite 0.8314 trompeur (prec 0.421). Toujours croiser composite ×
  score_gap (le Bootstrap CI seul ne le détecte pas — CI étroit sur une valeur fausse).
- **bce/focal tuné restaurants OVERFIT** (ep 57/60 = MAX) : l'étude `bce_focal` longue sur-ajuste 38 paires →
  ne déployer que triplet tuné côté restaurants.
- **holdout-tuned : FAIT** → §6 Δ_tuned rempli (triplet 0.9337, NUIT léger), G22 complet ; pour le transfert,
  garder le **modèle NORMAL** (focal). Δ_rest tunés gonflés par dégradation des sources restaurants (lire l'absolu).