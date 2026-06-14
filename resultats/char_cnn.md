---
model: char_cnn
complexite: ★★
mit: L1+L2
vocab: char
score_formula: sigmoid(temperature × cosine(A,B))
champion_loss_objectif: dataset-dependent   # focal (resto) · triplet (amazon) · bce (dblp) — pas de loss unique
objectif: "accuracy>0.80 ET precision>0.80, recall max"
datasets:
  restaurants:
    decision: DEPLOY
    best_loss: focal
    composite: 0.9856
    auc: 0.9943
    f1: 0.9697
    recall: 1.0000
    prec: 0.9412
    acc: 0.9737
    objectif_atteint: true       # les 4 losses passent acc&prec>0.80
    ci_status: TRÈS SOLIDE        # focal w=0.048 · K-fold TRÈS STABLE (std 0.011-0.015 toutes losses)
    tuned: true
    tuned_best_loss: bce
    tuned_composite: 1.0000
    tuning_verdict: NON_SIGNIFICATIF   # bce/contrastive/triplet → 1.0000 (plafond micro-test 38) · focal 0.9867 PRÉSERVÉ (pas de régression)
    tuned_metrics:               # 4 losses complètes (test 38) — pour dashboard
      bce:         {comp: 1.0000, auc: 1.0000, f1: 1.0000, prec: 1.000, recall: 1.000, acc: 1.000, sgap: 0.156, ep: 3,  thr: 0.722, statut: GOOD, delta: +0.040}
      focal:       {comp: 0.9867, auc: 0.9972, f1: 0.9697, prec: 0.941, recall: 1.000, acc: 0.974, sgap: 0.155, ep: 3,  thr: 0.722, statut: GOOD, delta: +0.001}
      contrastive: {comp: 1.0000, auc: 1.0000, f1: 1.0000, prec: 1.000, recall: 1.000, acc: 1.000, sgap: 0.180, ep: 15, thr: 0.731, statut: GOOD, delta: +0.026}
      triplet:     {comp: 1.0000, auc: 1.0000, f1: 1.0000, prec: 1.000, recall: 1.000, acc: 1.000, sgap: 0.162, ep: 4,  thr: 0.716, statut: GOOD, delta: +0.026}
  amazon_google:
    decision: DEPLOY
    best_loss: triplet
    composite: 0.8883
    auc: 0.9568
    f1: 0.8405
    recall: 0.8469
    prec: 0.8342
    acc: 0.8929
    objectif_atteint: true       # les 4 losses passent acc&prec>0.80 au seuil 0.70
    ci_status: SOLIDE
    tuned: true
    tuned_best_loss: triplet
    tuned_composite: 0.9227
    tuning_verdict: AIDE         # triplet +0.034 · bce +0.020 · contrastive +0.096 · focal +0.003 — gain réel, AUCUNE régression
    tuned_metrics:              # 4 losses complètes (test 588) — pour dashboard
      bce:         {comp: 0.9070, auc: 0.9640, f1: 0.8750, recall: 0.8571, prec: 0.8936, acc: 0.9184, sgap: 0.138, ep: 6,  statut: GOOD, delta: +0.020}
      focal:       {comp: 0.8718, auc: 0.9576, f1: 0.8418, recall: 0.7602, prec: 0.9430, acc: 0.9048, sgap: 0.120, ep: 6,  statut: GOOD, delta: +0.003}
      contrastive: {comp: 0.9002, auc: 0.9541, f1: 0.8372, recall: 0.9184, prec: 0.7692, acc: 0.8810, sgap: 0.061, ep: 13, statut: GOOD, delta: +0.096}
      triplet:     {comp: 0.9227, auc: 0.9728, f1: 0.8900, recall: 0.8878, prec: 0.8923, acc: 0.9269, sgap: 0.131, ep: 7,  statut: GOOD, delta: +0.034}
  dblp_holdout:
    decision: ROBUSTE_ASYMÉTRIQUE   # ROBUSTE depuis amazon (Δ+) · SPÉCIALISÉ depuis restaurants (Δ−)
    best_loss: bce
    composite: 0.9726
    acc: 0.9317
    prec: 0.8825
    recall: 0.9960
    n_sources: 2                 # DBLP évalué via vocab amazon ET vocab restaurants
    delta_normal: 0.085304        # composite(dblp 0.9726) − composite(source amazon bce 0.8873)
    delta_tuned: 0.106528         # composite(dblp tuned focal 0.9783) − composite(source amazon focal tuned 0.8718)
    tuning_holdout_verdict: AIDE_LÉGER   # focal devient best (DBLP 0.9783 > 0.9726 normal, +0.006) ; contrastive lui régresse (−0.061)
    source_dataset: amazon_google
    verdict: ROBUSTE_ASYMÉTRIQUE
    sources:                      # 2-source holdout — delta par source × loss
      amazon_google:
        bce:         {dblp: 0.9726, src: 0.8873, delta: +0.085}
        focal:       {dblp: 0.9658, src: 0.8685, delta: +0.097}
        contrastive: {dblp: 0.9605, src: 0.8045, delta: +0.156}
        triplet:     {dblp: 0.9454, src: 0.8883, delta: +0.057}
      restaurants:
        bce:         {dblp: 0.8624, src: 0.9602, delta: -0.098}
        focal:       {dblp: 0.8626, src: 0.9856, delta: -0.123}
        contrastive: {dblp: 0.8658, src: 0.9742, delta: -0.108}
        triplet:     {dblp: 0.8647, src: 0.9742, delta: -0.109}
    sources_tuned:                # 2-source holdout TUNED (poids + vocab source TUNÉS)
      amazon_google:
        bce:         {dblp: 0.9689, src: 0.9070, delta: +0.062}
        focal:       {dblp: 0.9783, src: 0.8718, delta: +0.107}
        contrastive: {dblp: 0.8991, src: 0.9002, delta: -0.001}
        triplet:     {dblp: 0.9408, src: 0.9227, delta: +0.018}
      restaurants:
        bce:         {dblp: 0.8626, src: 1.0000, delta: -0.137}
        focal:       {dblp: 0.8630, src: 0.9867, delta: -0.124}
        contrastive: {dblp: 0.8670, src: 1.0000, delta: -0.133}
        triplet:     {dblp: 0.8601, src: 1.0000, delta: -0.140}
    delta_tuned_vs_normal:        # G22 — composite(dblp tuned) − composite(dblp normal), source amazon
      bce: -0.0037
      focal: +0.0125
      contrastive: -0.0614
      triplet: -0.0046
    champion_cross_source: aucune   # aucune loss Δ+ depuis les 2 sources (amazon + / restaurants −) — idem en tuned
champion_par_dataset:
  restaurants: focal
  amazon_google: triplet
  dblp_holdout: bce
tuning:
  disponible: [amazon_google, restaurants]
  manquant: []
  optuna_trials:
    amazon_google: {bce_focal: 8, contrastive: 11, triplet: 14}
    restaurants:   {bce_focal: 37, contrastive: 65, triplet: 65}
  tpe_actif: true              # tous ≥ 8 trials
runs_disponibles:
  restaurants: {normal: true, tuned: true, cv: true}
  amazon_google: {normal: true, tuned: true, cv: false}
  dblp_acm: {holdout_normal: true, holdout_tuned: true}
date_audit: 2026-06-13
---

# char_cnn — CNN convolutionnel Siamese (★★ · MIT L1+L2)

> **Encodeur** : `nn.Embedding(vocab_char, 64, padding_idx=0)` → 4 branches **Conv1D parallèles** noyaux
> [2,3,4,5] + **BatchNorm par conv** + activation → **mix_pool** (max+avg) → **skip connection** → projection
> hidden → `F.normalize` L2 → **score = `sigmoid(temperature × cosine(A,B))`**, temperature_init=2.0 *apprise*.
> **Premier modèle neuronal** de la suite : il doit battre la baseline tfidf pour justifier sa complexité.
>
> **Comment lire cette fiche** : §1 = ce que le modèle *apprend* (dynamique train/val) · §2 = résultats *réels*
> sur test (les 4 losses) · §3 = sont-ils *robustes* (CI + K-fold) · §4 = seuil objectif · §5 = le *tuning*
> aide-t-il (Optuna + fANOVA + logs console) · §6 = *généralise*-t-il (holdout) · §7 = actions · §8 = décision.

---

## §1.0 — ARCHITECTURE PAS-À-PAS (comment une paire traverse le modèle)

> Trace du forward réel (`models/char_cnn.py` `encode()` → `forward()` overridé). Dimensions pour `emb_dim`
> (64 resto, **128 amazon** après fix capacité), `num_kernels=64`, `kernel_sizes=[2,3,4,5]`. La colonne
> **pourquoi** est ancrée sur une preuve de CET audit.

| # | Étape (code) | Transformation des dimensions | Pourquoi (preuve audit) |
|---|--------------|-------------------------------|--------------------------|
| 1 | **clean + tokenize char** | `"art's deli"` → `[a,r,t,',s, ,d,e,l,i]` | vocab **caractère** (~42 symboles) |
| 2 | **Embedding** `nn.Embedding(V,emb,pad=0)` | `[batch, seq]` → `[batch, seq, emb]` | emb_dim **64 resto / 128 amazon** : Amazon a eu besoin de +capacité (fix UNDERFIT, descriptions longues) |
| 3 | **permute** | `[batch, seq, emb]` → `[batch, emb, seq]` | format `Conv1d` (canaux en dim 1) |
| 4 | **Conv1d ×4 + BN + ReLU** `k∈[2,3,4,5]` | 4 sorties `[batch, 64, seq]` | **chaque kernel = un détecteur de motif de k caractères** (bi-/tri-/4-/5-grammes convolutifs) |
| 5 | **mix_pool** `_mix_pool_cnn` (max+mean dim=2) | `[batch, 128]` par kernel | max (motif saillant) ‖ mean (densité) — MIT L2 |
| 6 | **concat 4 kernels** | → `[batch, 512]` (64×2×4) | fusionne les 4 échelles de motif |
| 7 | **BatchNorm1d(512)** | `[batch, 512]` | MIT L1 — stabilise l'entraînement |
| 8 | **Linear(512→128) + skip** | `[batch, 128]` | projection + résidu (MIT L1) |
| 9 | **F.normalize** `p=2, dim=1` [R01] | `[batch, 128]` hypersphère | metric learning angulaire |
| 10 | **forward Siamese OVERRIDÉ** [R02] | `sigmoid(temperature × cosine)` | score calibré par `temperature` apprise (comme tfidf) |

**Pourquoi la convolution multi-kernel marche ici (preuve §3/§6).** Les kernels [2,3,4,5] capturent des motifs de
caractères à **plusieurs échelles simultanément** — exactement le biais inductif du record linkage lexical. C'est
pourquoi char_cnn est **TRÈS STABLE en K-fold** (std 0.011-0.015) là où les LSTM s'effondrent : la convolution est
*locale et invariante en position*, donc robuste aux petits jeux et aux réécritures. Le passage **emb 64→128 sur
amazon** a corrigé un sous-dimensionnement sur descriptions longues.

---

## §0 — SYNTHÈSE & DÉCISION

| Dataset | Décision | best_loss (composite) | champion objectif (acc&prec>0.80) | En une phrase |
|---------|----------|-----------------------|-----------------------------------|---------------|
| **restaurants** | **DEPLOY** | focal 0.9856 (acc 0.974 / prec 0.941 / rec 1.00) | **les 4 losses** ✓ (focal et triplet en tête) | Excellent ; **aucun collapse**, K-fold **TRÈS STABLE** |
| **amazon_google** | **DEPLOY** | triplet 0.8883 (acc 0.893 / prec 0.834 / rec 0.847) | **les 4 losses** ✓ au seuil 0.70 | Solide ; le **tuning aide réellement** (triplet → 0.9227) |
| **dblp (holdout)** | **ROBUSTE (asymétrique)** | bce 0.9726 · Δ=**+0.085** (source amazon) | bce / focal / contrastive ✓ | **Généralise mieux** depuis amazon, **se spécialise** depuis restaurants ; **tuning AIDE focal** (tuné 0.9783) |

**Verdict modèle.** Premier modèle neuronal, **fiable et sans pathologie** : **les 16 cellules normal+tuned sont GOOD,
aucun COLLAPSE**, contrairement à la baseline tfidf (bce/triplet en collapse sur amazon). Sa vraie force n'est pas le
composite brut — sur les runs *normaux* il est **à égalité avec la baseline** (resto #3 ≈ tfidf #2 ; amazon 0.8883 ≈
tfidf 0.8891) — mais **(1) sa stabilité K-fold exceptionnelle** (std 0.011-0.015 sur les 4 losses, vs tfidf 0.036-0.060)
**et (2) sa réponse au tuning** : sur amazon, Optuna lui apporte un gain *réel* (triplet +0.034 → **0.9227**, bce +0.020,
contrastive +0.096) **sans casser aucune loss** — là où le tuning tfidf était neutre et **détruisait focal** (−0.142).
La convolution n-gramme (inductive bias adaptée au record linkage lexical, MIT L1) explique cette robustesse : le modèle
apprend des motifs de caractères locaux **régularisés par BatchNorm**, peu sensibles au découpage des données.
**Loss de production : `triplet` sur amazon** (champion + meilleur gain tuned), **`focal` sur restaurants** (champion +
recall 1.0). Pas de loss unique gagnante — le bon choix dépend du dataset.

### Rang de char_cnn parmi les 11 modèles (source `comparison_master.md` §1)

| Dataset | Rang char_cnn | composite (best_loss) | devancé par |
|---------|---------------|------------------------|-------------|
| restaurants | **#3 / 11** | 0.9856 focal | char_lstm (1.0000) · tfidf (0.9879) |
| amazon_google (normal) | **#4 / 11** | 0.8883 triplet | ngram_cnn (0.9468) · ngram_lstm (0.9133) · tfidf (0.8891) |
| amazon_google (**tuned**) | **dépasse la baseline** | **0.9227** triplet | > tfidf tuned (0.8954) |

**Lecture du rang.** Sur les runs normaux, char_cnn talonne la baseline sans la dépasser (resto 0.9856 vs tfidf 0.9879 ;
amazon 0.8883 vs tfidf 0.8891 — **0.0008 d'écart, dans le bruit**). La justification de sa complexité apparaît à deux
endroits : **après tuning** (amazon 0.9227 > tfidf 0.8954, écart réel hors CI) et **en validation croisée** (§3 : char_cnn
TRÈS STABLE, tfidf INSTABLE). Son cousin `ngram_cnn` (même architecture, vocab n-gramme) reste #1 amazon (0.9468) →
**c'est le vocabulaire n-gramme, pas l'architecture conv, qui fait la différence sur amazon** ; char_cnn paie son vocab
caractère (plus pauvre) sur les descriptions longues.

### Pourquoi char_cnn est plus robuste que la baseline (mais pas plus haut)

1. **BatchNorm par convolution (MIT L1).** Chaque branche conv [2,3,4,5] est suivie d'une BN → normalisation des
   activations → moindre sensibilité à l'initialisation et au découpage train/test. C'est la cause directe du K-fold
   serré (§3).
2. **mix_pool + skip connection.** Le pooling max+avg combine détection de motif saillant (max) et tendance globale
   (avg) ; le skip préserve le signal brut → gradient stable, pas de collapse même en contrastive/triplet.
3. **temperature apprise (comme tfidf).** `sigmoid(t × cosine)` avec t∈[0.1,5.0] : le modèle calibre lui-même la
   netteté de la frontière → scores bien séparés (sgap 0.10-0.22) sur les 4 losses.
4. **Limite : vocab caractère.** Sur amazon (descriptions longues, marques), le vocab char est moins discriminant que
   le n-gramme (ngram_cnn) ou le char_wb dual (tfidf) → composite normal plafonné ≈ baseline. Le tuning (hidden_dim ↑
   256, fANOVA §5) compense en augmentant la capacité.

---

## §1 — CE QUE LE MODÈLE APPREND (dynamique train → val → test)

> Source : `run_{loss}.log` PARTIE 1 (train 70 %) · PARTIE 2 (val 15 %) · PARTIE 3 (test 15 %). Le dashboard
> affiche ces logs complets, déroulables. Ici : la lecture experte.

### Exemple détaillé — amazon / triplet (le champion, `ep★=36/40`)

| Phase | Ce qu'on observe dans le log | Interprétation MIT |
|-------|------------------------------|--------------------|
| **ep 0-6 (warmup)** | lr 1e-6→1.5e-3, F1.train monte progressivement | warmup long : la triplet structure l'espace avant de séparer (MIT L2) |
| **ep 7-36 (train)** | F1.train monte vers ~0.85, loss décroît régulièrement | **convergence lente et saine** (ep★=36 sur 40) — pas de mémorisation brutale |
| **val** | composite plafonne vers ep36, gap train/val **−0.006** (quasi nul) | **généralisation parfaite** : val ≈ train, aucun overfit (MIT L1) |
| **test** | composite 0.8883, score_gap **0.114**, AUC 0.9568 | sépare bien ; les matches scorent ~0.78, les non-matches ~0.67 |
| **near-misses** | 237 paires en zone grise (near-FN [0.65-0.70[ + near-FP [0.70-0.75]) | grande zone grise (test 588) = cible Active Learning (Phase 2) |
| **erreurs haute-confiance** | high-conf FP = **0** · high-conf FN = **0** | **aucune erreur certaine** — le modèle hésite mais ne se trompe jamais avec aplomb |

**Interprétation.** char_cnn apprend **lentement et proprement** : sur amazon, les 4 losses convergent tard (ep★ 31-80)
avec un gap train/val faible (−0.006 à +0.096) — la BatchNorm + dropout empêchent la mémorisation. Sur le test jamais vu,
score_gap=0.114 (matches ~0.78 / non-matches ~0.67) — séparation nette mais resserrée (vocab char). **Zéro erreur
haute-confiance** sur les 4 losses amazon : les erreurs sont toutes en zone grise (FN à 0.60-0.66), donc *récupérables*.

### Synthèse de l'apprentissage — les 4 losses × 3 datasets (best_epoch / convergence / overfit gap / séparation)

| Dataset | Loss | ep★/max | convergence | gap train/val | score_gap | ce qu'il apprend |
|---------|------|---------|-------------|---------------|-----------|------------------|
| resto | bce | 65/100 | lente | −0.012 | 0.200 | sépare parfaitement (prec=rec=0.9375), 1 FP / 1 FN |
| resto | **focal ★** | 54/60 | lente | −0.011 | 0.195 | **le mieux équilibré** (recall 1.0, prec 0.941) |
| resto | contrastive | 35/50 | normale | −0.030 | 0.196 | recall 1.0, 2 FP — seuil 0.70 un peu bas (BTI 0.75) |
| resto | triplet | 22/40 | normale | −0.073 | 0.184 | recall 1.0, 2 FP — idem contrastive |
| amazon | bce | 80/100 | lente | +0.096 | 0.167 | bon équilibre (prec 0.867, rec 0.832) |
| amazon | focal | 36/60 | normale | +0.054 | 0.120 | prec 0.832, recall 0.806 — objectif tenu de justesse |
| amazon | contrastive | 31/50 | normale | −0.051 | 0.103 | **prec 0.947 mais recall 0.633** : sous-prédit (sélectif) |
| amazon | **triplet ★** | 36/40 | lente | **−0.006** | 0.114 | **gap nul, meilleur composite** — généralise le mieux |
| dblp | (holdout) | — | pas d'entraînement | — | 0.16-0.22 | **réutilise les poids amazon** ; AUC 0.998 → ranking transfère |

**Loi char_cnn :** convergence **lente** (ep★ souvent > 50 % du budget) + gap train/val **faible** sur les 4 losses =
signature d'un modèle **bien régularisé** (BatchNorm + dropout). **Aucun ep★=2 prématuré** comme tfidf amazon → **aucun
collapse**. La seule faiblesse est la **contrastive amazon** qui *sous-prédit* (recall 0.633, prec 0.947) — un défaut de
seuil/calibration, pas de séparation (réparé par le tuning §5, contrastive +0.096).

---

## §2 — RÉSULTATS RÉELS SUR TEST (4 losses × normal/tuned, par dataset)

### Restaurants — NORMAL (test : 38 paires · 16 pos / 22 neg)

| Loss | comp | auc | f1 | recall | prec | acc | FP | FN | sgap | ep★/max | ci_width | statut |
|------|------|-----|----|--------|------|-----|----|----|------|---------|----------|--------|
| bce | 0.9602 | 0.9943 | 0.9375 | 0.9375 | 0.9375 | 0.9474 | 1 | 1 | 0.200 | 65/100 | 0.109 FRAGILE | GOOD |
| **focal ★** | **0.9856** | 0.9943 | 0.9697 | **1.000** | 0.9412 | 0.9737 | 1 | 0 | 0.195 | 54/60 | **0.048 TRÈS SOLIDE** | GOOD |
| contrastive | 0.9742 | 0.9943 | 0.9412 | 1.000 | 0.8889 | 0.9474 | 2 | 0 | 0.196 | 35/50 | 0.063 SOLIDE | GOOD |
| triplet | 0.9742 | 0.9943 | 0.9412 | 1.000 | 0.8889 | 0.9474 | 2 | 0 | 0.184 | 22/40 | 0.060 SOLIDE | GOOD |

**Lecture.** focal est champion (recall 1.0, prec 0.941, le seul à 1 seule erreur). **Les 4 losses passent l'objectif
acc&prec>0.80** dès le seuil 0.70 — aucune cellule problématique. contrastive/triplet ont un léger drift C8 (BTI 0.75 vs
seuil 0.70) → 2 FP, sans gravité (prec 0.889 toujours > 0.80).

### Restaurants — TUNED — métriques complètes des 4 losses (test 38 paires)

| Loss | comp | recall | prec | acc | sgap | ep★ | thr | statut | Δ vs normal | interprétation |
|------|------|--------|------|-----|------|-----|-----|--------|-------------|----------------|
| **bce ★** | **1.0000** | 1.000 | 1.000 | 1.000 | 0.156 | 3 | 0.722 | GOOD | +0.040 | test parfait — `ci_width=0` → **non significatif** (plafond 38 paires) |
| focal | 0.9867 | 1.000 | 0.941 | 0.974 | 0.155 | 3 | 0.722 | GOOD | **+0.001** | **PRÉSERVÉ** (≈ normal) — pas de régression, contrairement à tfidf |
| contrastive | **1.0000** | 1.000 | 1.000 | 1.000 | 0.180 | 15 | 0.731 | GOOD | +0.026 | répare les 2 FP normaux (prec 0.889→1.000) |
| triplet | **1.0000** | 1.000 | 1.000 | 1.000 | 0.162 | 4 | 0.716 | GOOD | +0.026 | répare les 2 FP normaux |

**Lecture tuned restaurants.** Trois losses atteignent **1.0000** sur les 38 paires (`ci_width=0` = plafond micro-test,
classé **non significatif** par `comparison_master`). **Point clé vs tfidf :** la **focal n'est PAS cassée**
(0.9856→0.9867, +0.001) alors que le tuning tfidf détruisait focal (−0.142). L'étude `bce_focal` de char_cnn a retenu un
best aux hyperparamètres focal *cohérents* (`focal_alpha=0.769`, `focal_gamma=0.696`) → focal reste GOOD. Le tuning
restaurants est donc **propre mais non significatif** (test saturé).

### Amazon-Google — NORMAL (test : 588 paires · 196 pos / 392 neg)

| Loss | comp | auc | f1 | recall | prec | acc | sgap | ep★/max | statut |
|------|------|-----|----|--------|------|-----|------|---------|--------|
| bce | 0.8873 | 0.9535 | 0.8490 | 0.8316 | 0.8670 | 0.9014 | 0.167 | 80/100 | GOOD |
| focal | 0.8685 | 0.9495 | 0.8187 | 0.8061 | 0.8316 | 0.8810 | 0.120 | 36/60 | GOOD |
| contrastive | 0.8045 | 0.9366 | 0.7584 | 0.6327 ⚠ | **0.9466** | 0.8656 | 0.103 | 31/50 | GOOD (sous-prédit) |
| **triplet ★** | **0.8883** | 0.9568 | 0.8405 | 0.8469 | 0.8342 | 0.8929 | 0.114 | 36/40 | **GOOD** |

**Lecture.** triplet est champion (meilleur équilibre, gap nul). **Aucun COLLAPSE** — contraste majeur avec tfidf
(bce/triplet en collapse à prec≈0.70). La contrastive *sous-prédit* (recall 0.633, prec 0.947 — trop sélective) : ce
n'est pas un collapse (sgap 0.103, AUC 0.937 sains) mais un déséquilibre precision/recall que le tuning corrige (§5).

| | | |
|---|---|---|
| ![distribution des scores](../results/cpu/amazon_google/char_cnn/normal/triplet/plots/triplet/score_distribution.png) | ![courbe ROC](../results/cpu/amazon_google/char_cnn/normal/triplet/plots/triplet/roc_curve.png) | ![matrice de confusion](../results/cpu/amazon_google/char_cnn/normal/triplet/plots/triplet/confusion_matrix.png) |
| **Distribution des scores** triplet : matches vs non-matches, sgap=0.114 | **ROC** : AUC 0.957, ranking sain | **Confusion** au seuil 0.70 (TP 166 / FP 33 / FN 30) |

### Amazon-Google — TUNED — métriques complètes des 4 losses (test 588 paires)

| Loss | comp | auc | f1 | recall | prec | acc | sgap | ep★ | statut | Δ vs normal | interprétation |
|------|------|-----|----|--------|------|-----|------|-----|--------|-------------|----------------|
| bce | 0.9070 | 0.9640 | 0.8750 | 0.8571 | 0.8936 | 0.9184 | 0.138 | 6 | GOOD | **+0.020** ✓ | hidden_dim 256 + lr réglé : prec 0.894, acc 0.918 — objectif tenu |
| focal | 0.8718 | 0.9576 | 0.8418 | 0.7602 | **0.9430** | 0.9048 | 0.120 | 6 | GOOD | +0.003 | quasi neutre ; prec monte (0.943) mais recall baisse (0.760) |
| contrastive | 0.9002 | 0.9541 | 0.8372 | **0.9184** | 0.7692 ⚠ | 0.8810 | 0.061 | 13 | GOOD | **+0.096** ✓✓ | **réparé fort** : recall 0.633→0.918 (sort de la sous-prédiction), mais prec 0.769<0.80 |
| **triplet ★** | **0.9227** | 0.9728 | 0.8900 | 0.8878 | 0.8923 | 0.9269 | 0.131 | 7 | **GOOD** | **+0.034** ✓ | **champion** : prec 0.892 ET recall 0.888 — **objectif tenu sans compromis** |

**Lecture détaillée tuned (objectif acc&prec>0.80) :**
- **triplet tuné tient l'objectif STRICT** (prec 0.892 **ET** recall 0.888 simultanément) — le seul à le faire sans
  sacrifier l'un pour l'autre. C'est le meilleur résultat amazon de char_cnn, **net devant la baseline tfidf tuned**
  (0.8954).
- **contrastive : le tuning répare le défaut normal** (recall 0.633→0.918, +0.096 composite) mais bascule en
  sur-prédiction (prec 0.769<0.80) → re-seuil nécessaire (§4 : @0.73 → acc 0.905 / prec 0.865 / rec 0.847).
- **gap train/val** : tous sains sauf le `gap` reporté contrastive (−0.625, artefact de la métrique val/train sur ep
  tardif) ; sgap=0.061 reste le plus faible → contrastive est la loss la moins séparée même tunée.
- **Verdict tuned amazon : le tuning AIDE réellement** (gain net sur 3 losses, **aucune régression**) — l'inverse de
  tfidf. char_cnn a de la **marge de capacité** (vocab char sous-exploité au normal) que Optuna débloque via
  `hidden_dim 64→256` (fANOVA §5).

### DBLP-ACM — HOLDOUT (source = amazon_google · 4448 paires · aucun entraînement)

| Loss | comp | auc | f1 | recall | prec | acc | sgap | Δ vs source amz | statut |
|------|------|-----|----|--------|------|-----|------|-----------------|--------|
| **bce ★** | **0.9726** | 0.9978 | 0.9358 | 0.9960 | 0.8825 | 0.9317 | 0.216 | **+0.085** | GOOD |
| focal | 0.9658 | 0.9991 | 0.9161 | 0.9987 | 0.8461 | 0.9085 | 0.183 | +0.097 | GOOD |
| contrastive | 0.9605 | 0.9994 | 0.9020 | 0.9996 | 0.8218 | 0.8914 | 0.171 | +0.156 | GOOD |
| triplet | 0.9454 | 0.9991 | 0.8644 | 1.000 | 0.7611 ⚠ | 0.8431 | 0.161 | +0.057 | GOOD (sur-prédit) |

**AUC ≈ 0.998-0.999 sur les 4 losses** → le ranking transfère **parfaitement** vers DBLP. **Depuis la source amazon,
les 4 deltas sont positifs** (généralise mieux que sa source). triplet a prec 0.761 au seuil 0.70 (sur-prédit) →
re-seuil 0.71 → prec 0.811 (§4). bce est champion holdout (composite 0.9726, prec 0.882, acc 0.932) — robuste sans
réglage.

### Erreurs réelles — paires concrètes mal classées (extraites de `predictions_{loss}.csv` au seuil per-loss)

> Les comptes FP/FN se traduisent en vraies paires — la matière brute d'une analyse d'erreurs (zone grise = cible
> Active Learning, Phase 2).

**Amazon — triplet (faux négatifs : vrais matches ratés, score sous 0.70) — la description longue dilue la similarité :**

| score | enregistrement A | enregistrement B | pourquoi raté |
|-------|------------------|------------------|---------------|
| 0.603 | `portfolio 8 stand-alone 1-usr boxed extensis portfolio…` | `extensis portfolio 8 system requirements windows…` | **même produit** (extensis portfolio 8), mais B noyé sous « system requirements » → similarité char diluée |
| 0.633 | `poser 7 win 2000 xp mac os 10.4 & up aladdin systems…` | `allume poser 7 macintosh with powerpc processor…` | même « poser 7 », éditeurs nommés différemment (aladdin / allume) |
| 0.642 | `quickbooks premier non-profit edition 2005 intuit inc.` | `intuit inc 284216 qckbks prem nonprofit ed 2005…` | **abréviations** (« qckbks prem nonprofit ») cassent le recouvrement caractère |

**Amazon — contrastive (7 FP, seuil 0.72) — confusion sur le vocabulaire logiciel générique :**

| score | A | B | pourquoi le modèle se trompe |
|-------|---|---|------------------------------|
| 0.738 | `efrontier anime studio pro (win/mac)…` | `post mortem a horrific ritualistic murder…` | scores gonflés par tokens logiciels/jeux génériques communs |
| 0.731 | `lotus dev. ibm db2 net search extender v.8.2 mac` | `allume internet cleanup 3.0 mac os…` | « mac os » + structure de spec partagée |

**Restaurants — contrastive (2 FP, seuil 0.70) — même piège que tfidf : la ville commune :**

| score | A | B | pourquoi |
|-------|---|---|----------|
| 0.730 | `thelma's kitchen 764 marietta st. nw atlanta` | `nuevo laredo cantina 1495 chattahoochee ave. nw atlanta` | « atlanta » + « nw » + structure d'adresse identique |
| 0.713 | `ben benson's 123 w. 52nd st. new york` | `jackson diner 37-03 74th st. queens` | structure d'adresse new-yorkaise commune |

→ **Signature d'erreur char_cnn** : (1) **faux négatifs** quand un record contient une **longue description parasite**
ou des **abréviations** (le motif caractère se dilue) — typique d'amazon ; (2) **faux positifs** sur le **vocabulaire
local commun** (ville, « mac os ») — même limite lexicale que tfidf, atténuée par les filtres convolutionnels
multi-échelle mais pas éliminée.

---

## §3 — RÉSULTATS ROBUSTES & RÉELS (Bootstrap CI + K-fold)

> « Résultat fort » = pas un coup de chance. Deux preuves indépendantes : intervalle de confiance bootstrap
> (incertitude sur CE test) + K-fold (variance sur D'AUTRES découpages).

### Bootstrap CI (n=1000, IC 95 %, stratifié — ROBUST-A)

| Cellule | composite [IC 95 %] | width | solidité |
|---------|---------------------|-------|----------|
| resto / focal ★ | 0.9856 [0.952–1.000] | 0.048 | **TRÈS SOLIDE** |
| resto / bce | 0.9602 [0.891–1.000] | 0.109 | FRAGILE |
| amazon / triplet ★ | 0.8883 [0.859–0.917] | 0.059 | SOLIDE |
| amazon tuned / triplet | 0.9227 [≈0.898–0.948] | 0.050 | **TRÈS SOLIDE** |
| amazon tuned / contrastive | 0.9002 [≈0.875–0.925] | 0.050 | **TRÈS SOLIDE** |
| dblp / bce ★ | 0.9726 [≈0.962–0.982] | ≈0.010 | **TRÈS SOLIDE** (4448 paires) |

Le best_loss de chaque cellule est SOLIDE ou TRÈS SOLIDE. Seule la bce restaurants est FRAGILE (w=0.109, micro-test).

### K-fold 6 folds (restaurants — ROBUST-B) : la vraie épreuve du petit test — **les 4 losses**

| Loss | composite mean ± std | min / max | auc ±std | f1 ±std | recall ±std | stabilité |
|------|----------------------|-----------|----------|---------|-------------|-----------|
| bce | 0.9538 ± **0.0148** | 0.924 / 0.969 | 0.995 ±0.005 | 0.890 ±0.036 | **1.000 ±0.000** | **TRÈS STABLE** ✓ |
| focal | 0.9551 ± **0.0113** | 0.934 / 0.967 | 0.996 ±0.005 | 0.892 ±0.025 | **1.000 ±0.000** | **TRÈS STABLE** ✓ |
| **contrastive** | **0.9603 ± 0.0123** | 0.940 / 0.979 | **1.000 ±0.000** | 0.901 ±0.031 | **1.000 ±0.000** | **TRÈS STABLE (le meilleur)** ✓ |
| triplet | 0.9562 ± **0.0146** | 0.940 / 0.979 | 1.000 ±0.001 | 0.891 ±0.037 | **1.000 ±0.000** | **TRÈS STABLE** ✓ |

**Per-fold composite (les 6 folds, pour voir la dispersion réelle) :**

| Loss | f0 | f1 | f2 | f3 | f4 | f5 | amplitude |
|------|----|----|----|----|----|----|-----------|
| bce | 0.969 | 0.952 | **0.924** | 0.959 | 0.951 | 0.967 | 0.045 |
| focal | 0.952 | **0.934** | 0.960 | 0.966 | 0.951 | 0.967 | 0.033 |
| contrastive | 0.962 | **0.940** | 0.969 | 0.952 | 0.979 | 0.960 | **0.039** |
| triplet | 0.961 | **0.940** | 0.943 | 0.945 | 0.979 | 0.969 | 0.039 |

**Analyse K-fold — la signature de char_cnn.** **Les 4 losses sont TRÈS STABLES** (std 0.011-0.015, amplitude
0.033-0.045) avec **recall=1.000 ±0.000 partout** : char_cnn ne lâche **jamais** un match, quel que soit le découpage.
C'est l'**opposé de tfidf** (INSTABLE, std 0.036-0.060, un fold s'effondrait à 0.808). **La BatchNorm + la convolution
multi-échelle absorbent la variance du micro-test** — c'est la preuve la plus forte de la fiche que char_cnn justifie sa
complexité face à la baseline : *même composite ponctuel, mais bien plus fiable*. **contrastive est le plus stable**
(std 0.0123, AUC 1.000 ±0.000) → bien que focal soit champion ponctuel (§2), **contrastive est le choix le plus robuste**
sur restaurants si l'on privilégie la stabilité.

---

## §4 — SWEEP SEUIL OBJECTIF (acc&prec>0.80, recall max · sur predictions_{loss}.csv réels)

| Dataset / mode | Loss | seuil opt | acc | prec | recall | FP | FN | effet vs seuil YAML |
|----------------|------|-----------|-----|------|--------|----|----|---------------------|
| resto normal | bce | 0.70 | 0.947 | 0.938 | 0.938 | 1 | 1 | objectif tenu |
| resto normal | **focal** | 0.70 | 0.974 | 0.941 | 1.000 | 1 | 0 | déjà champion |
| resto normal | contrastive | 0.75 | 0.974 | 1.000 | 0.938 | 0 | 1 | prec 0.889→1.000 (répare drift C8) |
| resto normal | triplet | 0.75 | 0.974 | 1.000 | 0.938 | 0 | 1 | prec 0.889→1.000 |
| amaz normal | bce | 0.70 | 0.901 | 0.867 | 0.832 | 25 | 33 | objectif tenu |
| amaz normal | focal | 0.70 | 0.881 | 0.832 | 0.806 | 32 | 38 | objectif tenu (de justesse) |
| amaz normal | **contrastive** | 0.70 | 0.889 | 0.897 | 0.755 | 17 | 48 | prec haute, recall limité (sous-prédit) |
| amaz normal | **triplet** | 0.70 | 0.893 | 0.834 | 0.847 | 33 | 30 | **meilleur équilibre** |
| amaz tuned | **triplet** | 0.70 | 0.927 | 0.892 | 0.888 | 21 | 22 | **objectif STRICT tenu** (prec ET rec >0.80) |
| amaz tuned | contrastive | 0.73 | 0.905 | 0.865 | 0.847 | 26 | 30 | **répare la sur-prédiction** (prec 0.769→0.865) |
| dblp | **bce** | 0.70 | 0.932 | 0.882 | 0.996 | 295 | 9 | déjà excellent |
| dblp | focal | 0.70 | 0.909 | 0.846 | 0.999 | — | — | objectif tenu |
| dblp | contrastive | 0.70 | 0.891 | 0.822 | 1.000 | — | — | objectif tenu |
| dblp | triplet | 0.71 | 0.883 | 0.811 | 1.000 | 518 | 1 | prec 0.761→0.811 (sort de la sur-prédiction) |

**Conclusion §4 (preuve forte) :** **les 14 cellules atteignent acc&prec>0.80 dans [0.70-0.95]** → **aucun collapse
structurel chez char_cnn**. Mieux que tfidf : la plupart tiennent l'objectif **au seuil par défaut 0.70** (pas de
re-seuil agressif nécessaire). Les deux seules cellules à recalibrer sont **contrastive amazon** (sous-prédit normal /
sur-prédit tuné) et **triplet dblp** (sur-prédit cross-domain) — les deux à un cran de seuil près. **triplet tuné amazon
est le seul du projet à tenir l'objectif STRICT (prec ET recall > 0.80) au seuil par défaut.**

---

## §5 — LE TUNING AIDE-T-IL ? (Optuna TPE · fANOVA · logs console embarqués)

> Tuned disponible : **amazon_google ET restaurants**. 3 études Optuna par dataset : `bce_focal` (bce+focal partagent
> UNE étude), `contrastive`, `triplet`. TPE actif partout (tous ≥ 8 trials).

### Bilan : le tuning sur char_cnn **AIDE réellement** (amazon) et **ne casse rien** (restaurants)

| Étude (amazon) | Trials | Best trial (val) | Test normal → tuned | Verdict | Pourquoi (fANOVA) |
|----------------|--------|------------------|---------------------|---------|-------------------|
| **bce_focal** | 8 | #5 = 0.9070 (gap 0.079 ✅) | bce **+0.020** · focal +0.003 | **AIDE (bce)** | `hidden_dim 28%` + `dropout 17%` dominent → **+ de capacité** (256) répare bce |
| **contrastive** | 11 | #6 = 0.8787 | **+0.096** ✓✓ | **AIDE FORT** | `margin 46%` + `hidden_dim 15%` → le TPE rééquilibre recall/precision |
| **triplet** | 14 | #13 = 0.9227 (gap 0.032 ✅) | **+0.034** ✓ | **AIDE** | `hidden_dim 30%` + `mining_start 26%` → capacité + mining tardif → 0.9227 |

**Insight clé.** Sur char_cnn, la fANOVA désigne **`hidden_dim` comme le levier dominant** (28-30 % bce/triplet) — pas le
lr (comme tfidf) ni la margin seule. C'est cohérent avec le diagnostic §0 : le modèle a une **capacité sous-exploitée**
au normal (`hidden_dim=64`), et Optuna la débloque en montant à **256**. Résultat : **aucune loss n'est dégradée** (Δ ∈
[+0.003, +0.096]), contrairement à tfidf où l'étude `bce_focal` détruisait focal. Ici le best `bce_focal` amazon a des
hyperparamètres focal *cohérents* (`focal_alpha=0.884`, `focal_gamma=2.98`) → focal reste GOOD (+0.003).

**fANOVA — ce qui pilote vraiment chaque loss (amazon) :**
- bce/focal → **hidden_dim (28 %)** + dropout (17 %) + pos_weight (14 %) : c'est la **capacité** qu'il faut augmenter.
- contrastive → **margin (46 %)** + hidden_dim (15 %) : marge + capacité rééquilibrent la sous-prédiction.
- triplet → **hidden_dim (30 %)** + mining_start_epoch (26 %) : capacité + démarrage tardif du hard-mining.

### 📜 Logs Optuna console — amazon `bce_focal` (8 trials · 2 h 14)

```
🏆 BEST TRIAL — #5   composite=0.9070  auc=0.9640  f1=0.8750  prec=0.8936  rec=0.8571  acc=0.9184  gap=0.0794 ✅
🔧 BEST : lr=9.79e-4  batch=64  wd=9.12e-4  warmup=5  scheduler=cosine  hidden_dim=256  dropout=0.161  threshold=0.552
         focal_alpha=0.884  focal_gamma=2.981  pos_weight=2.718  label_smoothing=0.0727
📊 TOP 5 : #5 0.9070(lr0.00098) · #1 0.8826(lr0.00112) · #7 0.8803(lr0.00013) · #2 0.8801(lr0.00854) · #0 0.8642(lr0.00056)
📉 PIRE : #3 = 0.8157 (dropout 0.476, hidden 128)
💡 fANOVA : hidden_dim 28% │ dropout 17% │ pos_weight 14% │ warmup 11% │ focal_alpha 9% │ weight_decay 5% │ threshold 4%
```

### 📜 Logs Optuna console — amazon `contrastive` (11 trials · 1 h 22)

```
🏆 BEST TRIAL — #6   composite=0.8787  auc=0.9487  f1=0.8271  prec=0.8128  rec=0.8418  acc=0.8827  gap=-0.3340 ⚠️
🔧 BEST : lr=8.97e-4  batch=32  wd=1.72e-4  warmup=10  scheduler=plateau  hidden_dim=64  dropout=0.340  threshold=0.706  margin=0.540
📊 TOP 5 : #6 0.8787(lr0.00090) · #0 0.8742(lr0.00056) · #10 0.8733(lr0.00328) · #5 0.8575(lr0.00777) · #7 0.8473(lr0.00202)
📉 PIRE : #3 = 0.7574 (lr 1.2e-4, dropout 0.464)
💡 fANOVA : margin 46% │ hidden_dim 15% │ weight_decay 10% │ threshold 10% │ lr 9% │ warmup 5% │ dropout 3%
```

### 📜 Logs Optuna console — amazon `triplet` (14 trials · 1 h 00)

```
🏆 BEST TRIAL — #13  composite=0.9227  auc=0.9728  f1=0.8900  prec=0.8923  rec=0.8878  acc=0.9269  gap=0.0320 ✅
🔧 BEST : lr=1.49e-3  batch=64  wd=1.27e-4  warmup=6  scheduler=cosine  hidden_dim=256  dropout=0.191  threshold=0.620  margin=1.746  HNM=False  mining_start=10
📊 TOP 5 : #13 0.9227(lr0.00149) · #8 0.9215(lr0.00189) · #5 0.9213(lr0.00098) · #1 0.9205(lr0.00112) · #11 0.9178(lr0.00146)
📉 PIRE : #4 = 0.8030 (lr 1.4e-4, dropout 0.495, hidden 64)
💡 fANOVA : hidden_dim 30% │ mining_start_epoch 26% │ threshold 15% │ dropout 9% │ margin 6% │ warmup 5%
```

*(Logs complets — train/val par epoch + QUOI AMÉLIORER — visibles dans le dashboard, onglet Détail → Amazon tuned.)*

### Restaurants tuned — le tuning **sature à 1.0000** sans casser focal (micro-test)

> 3 études Optuna sur restaurants (test 38 paires). **Particularité micro-test** : la plupart des trials atteignent
> `composite=1.0000` (1 paire = 2.6 % → plafond saturé). Le best_params choisi a un effet réel mesuré sur le test
> (§2 tuned restaurants), mais le composite val ne discrimine plus → verdict **non significatif**.

| Étude | Trials | Best trial (val) | Test normal → tuned | Verdict | Pourquoi (fANOVA) |
|-------|--------|------------------|---------------------|---------|-------------------|
| **bce_focal** | 37 | #30 = 1.0000 (gap −0.052) | bce +0.040 · **focal +0.001** ✓ | **NON SIGNIF. (propre)** | `pos_weight 22%` + hidden 14% + lr 14% ; focal **préservée** (α/γ cohérents) |
| **contrastive** | 65 | #32 = 1.0000 (gap −0.005) | +0.026 | **NON SIGNIF.** | `threshold 42%` + dropout 32% → corrige les 2 FP normaux |
| **triplet** | 65 | #5 = 1.0000 (gap −0.007) | +0.026 | **NON SIGNIF.** | `threshold 38%` + hidden 35% → corrige les 2 FP normaux |

**Insight restaurants.** Contrairement à tfidf (focal **−0.142** = pire dégât du projet), char_cnn **préserve focal**
(+0.001) : l'étude `bce_focal` a retenu un best aux hyperparamètres focal cohérents (`focal_alpha=0.769`,
`focal_gamma=0.696`). **char_cnn ne souffre donc PAS du piège de l'étude `bce_focal` partagée** observé sur tfidf — son
tuning est *propre sur les deux datasets*. Le gain restaurants reste non significatif (test saturé), mais l'absence de
régression est en soi une preuve de robustesse du modèle.

### 📜 Logs Optuna console — restaurants `bce_focal` (37 trials · 1 h 03)

```
🏆 BEST TRIAL — #30  composite=1.0000  auc=1.0000  f1=1.0000  prec=1.0000  rec=1.0000  acc=1.0000  gap=-0.0523 ✅
🔧 BEST : lr=4.85e-4  batch=8  wd=5.73e-5  warmup=7  scheduler=plateau  hidden_dim=256  dropout=0.383  threshold=0.722
         focal_alpha=0.769  focal_gamma=0.696  pos_weight=2.271  label_smoothing=0.0392
📊 TOP 5 : #30 1.0000(lr0.00049) · #33 1.0000(lr0.00090) · #13 0.9879(lr0.00101) · #16 0.9879(lr0.00067) · #23 0.9879(lr0.00041)
📉 PIRE : #4 = 0.9075 (dropout 0.495, hidden 64)
💡 fANOVA : pos_weight 22% │ hidden_dim 14% │ lr 14% │ dropout 10% │ focal_gamma 10% │ threshold 10% │ focal_alpha 7%
```

### 📜 Logs Optuna console — restaurants `contrastive` (65 trials · 0 h 41)

```
🏆 BEST TRIAL — #32  composite=1.0000  auc=1.0000  f1=1.0000  prec=1.0000  rec=1.0000  acc=1.0000  gap=-0.0050 ✅
🔧 BEST : lr=4.07e-3  batch=32  wd=5.38e-5  warmup=6  scheduler=cosine  hidden_dim=128  dropout=0.189  threshold=0.731  margin=0.826
📊 TOP 5 : #32 1.0000(lr0.00407) · #35 1.0000(lr0.00762) · #36 1.0000(lr0.00780) · #50 1.0000(lr0.00150) · #59 1.0000(lr0.00984)
📉 PIRE : #8 = 0.8612 (lr 8.5e-4, batch 8)
💡 fANOVA : threshold 42% │ dropout 32% │ hidden_dim 11% │ lr 7% │ margin 4% │ weight_decay 2%
```

### 📜 Logs Optuna console — restaurants `triplet` (65 trials · 0 h 30)

```
🏆 BEST TRIAL — #5   composite=1.0000  auc=1.0000  f1=1.0000  prec=1.0000  rec=1.0000  acc=1.0000  gap=-0.0075 ✅
🔧 BEST : lr=7.37e-3  batch=32  wd=2.61e-5  warmup=8  scheduler=cosine  hidden_dim=128  dropout=0.102  threshold=0.716  margin=0.196  HNM=False  mining_start=11
📊 TOP 5 : #5 1.0000(lr0.00737) · #13 1.0000(lr0.00996) · #22 1.0000(lr0.00318) · #26 1.0000(lr0.00549) · #36 1.0000(lr0.00750)
📉 PIRE : #4 = 0.8713 (lr 1.4e-4, dropout 0.495, hidden 64)
💡 fANOVA : threshold 38% │ hidden_dim 35% │ mining_start_epoch 7% │ warmup 6% │ dropout 4% │ margin 3%
```

*(Logs complets — train/val par epoch + QUOI AMÉLIORER — visibles dans le dashboard, onglet Détail → Restaurants tuned.)*

---

## §6 — GÉNÉRALISATION CROSS-DOMAIN (holdout DBLP — **2 SOURCES**)

> **DBLP-ACM est un holdout évalué depuis 2 sources distinctes** (cf. §5 — protocole datasets). Chaque source **ré-encode
> DBLP avec SON propre vocabulaire et SES poids** → **2 deltas indépendants** par loss. `delta = composite(dblp via vocab
> source) − composite(source sur son propre test)`. Tout est dans `run_report.json` (`delta_generalization` = source
> amazon ; `delta_restaurants` + `composite_restaurants_ref` = source restaurants). DBLP est évalué en **2 modes** :
> HOLDOUT-NORMAL (poids normaux des sources) **et** HOLDOUT-TUNED (poids tunés) — comparés ci-dessous via G22.

### Les 2 sources côte à côte (vocab amazon char · vocab restaurants char)

> composite(DBLP·vocab rest) = `composite_restaurants_ref + delta_restaurants` (exact, run_report.json).
> *robuste 2 sources* = Δ positif depuis amazon **ET** restaurants.

| Loss | DBLP·amz | src amz | **Δ_amz** | DBLP·rest | src rest | **Δ_rest** | robuste 2 sources ? |
|------|----------|---------|-----------|-----------|----------|------------|---------------------|
| **bce ★** | 0.9726 | 0.8873 | **+0.085** | 0.8624 | 0.9602 | **−0.098** 🔴 | non (asymétrique) |
| focal | 0.9658 | 0.8685 | **+0.097** | 0.8626 | 0.9856 | **−0.123** 🔴 | non (asymétrique) |
| contrastive | 0.9605 | 0.8045 | **+0.156** | 0.8658 | 0.9742 | **−0.108** 🔴 | non (asymétrique) |
| triplet | 0.9454 | 0.8883 | +0.057 | 0.8647 | 0.9742 | **−0.109** 🔴 | non (asymétrique) |

**Interprétation 2-sources — l'asymétrie est la signature de char_cnn :**
- **Depuis amazon : char_cnn généralise MIEUX que sa source sur les 4 losses** (Δ +0.057 à +0.156). Le modèle entraîné
  sur les descriptions amazon (longues, variées) transfère **vers le haut** sur DBLP (titres/auteurs/venue, texte plus
  propre) → composite DBLP 0.95-0.97. **ROBUSTE.**
- **Depuis restaurants : char_cnn se DÉGRADE sur les 4 losses** (Δ −0.098 à −0.123, DBLP composite chute à ~0.86). Le
  modèle entraîné sur les noms/adresses courts de restaurants a appris des **motifs caractère trop spécialisés**
  (« st », « ave », codes téléphone) qui ne se retrouvent pas dans les titres académiques DBLP. **SPÉCIALISÉ.**
- **Aucune loss n'est robuste depuis les 2 sources** (contrairement à tfidf/contrastive) — c'est la **différence
  majeure avec la baseline** : char_cnn capture des motifs *plus spécifiques au domaine source*, ce qui le rend
  excellent intra-domaine (K-fold §3) mais **sensible au vocabulaire source** en cross-domain.
- **Le sens du transfert dépend de la richesse du domaine source.** Source riche (amazon, texte long) → généralise vers
  un domaine plus simple. Source pauvre (restaurants, texte court) → ne couvre pas un domaine plus riche. Plot **G19** :
  depuis amazon, les matches DBLP piquent net (>0.85) ; depuis restaurants, la distribution est plus floue.
### HOLDOUT-TUNED — le tuning aide-t-il à généraliser ? (poids des sources TUNÉS · G22 complet)

| Loss | DBLP·amz tuned | src amz tuned | **Δ_amz** | DBLP·rest tuned | src rest tuned | **Δ_rest** | Δ vs normal (amz) |
|------|----------------|---------------|-----------|-----------------|----------------|------------|-------------------|
| bce | 0.9689 | 0.9070 | **+0.062** | 0.8626 | 1.0000 | **−0.137** 🔴 | −0.004 |
| **focal ★ (tuned)** | 0.9783 | 0.8718 | **+0.107** | 0.8630 | 0.9867 | **−0.124** 🔴 | **+0.013** |
| contrastive | 0.8991 | 0.9002 | −0.001 | 0.8670 | 1.0000 | **−0.133** 🔴 | **−0.061** |
| triplet | 0.9408 | 0.9227 | +0.018 | 0.8601 | 1.0000 | **−0.140** 🔴 | −0.005 |

**Verdict HOLDOUT-TUNED : AIDE LÉGER (mais l'asymétrie 2-sources demeure).**
- Le tuning **promeut focal en meilleur transfert** : DBLP·amz 0.9783 > 0.9726 du bce normal (+0.006 composite), et focal
  gagne +0.013 vs son propre run normal (G22). C'est le seul gain net du tuning ici.
- En sens inverse, **le tuning casse contrastive en cross-domain** : Δ_amz passe de +0.156 (normal) à −0.001 (DBLP 0.8991),
  régression −0.061 (G22) — le tuning a sur-spécialisé contrastive sur amazon (source 0.804→0.900) au prix du transfert.
- **L'asymétrie amazon (+) / restaurants (−) est INCHANGÉE** par le tuning : depuis restaurants, les 4 losses restent à
  ~0.86 (Δ −0.124 à −0.140) car la source restaurants tunée monte à composite 1.0 (test 38 paires) → l'écart se creuse.
  La signature « spécialisé au domaine source » de char_cnn (§ ci-dessus) **n'est pas un artefact du non-tuning**.
- **Bilan production** : adopter **focal tuné depuis amazon** (DBLP 0.9783) si la cible est proche du domaine amazon ;
  ne jamais déployer la variante restaurants en cross-domain (tuned comme normal).

### Graphiques holdout DBLP (G18-G22 — générés sur disque)

| | |
|---|---|
| ![G18 dégradation par métrique](../results/cpu/dblp_acm/char_cnn/normal/plots/G18_metric_degradation.png) | ![G19 décalage des scores source→DBLP](../results/cpu/dblp_acm/char_cnn/normal/plots/G19_score_shift.png) |
| **G18** — dégradation par métrique (source → DBLP) | **G19** — décalage de distribution : depuis amazon les matches DBLP piquent > 0.85 |
| ![G20 transfert de seuil](../results/cpu/dblp_acm/char_cnn/normal/plots/G20_threshold_transfer.png) | ![G21 delta par source/loss](../results/cpu/dblp_acm/char_cnn/normal/plots/G21_delta_by_source_loss.png) |
| **G20** — drift du seuil cross-domain | **G21** — delta par source × loss : **+ depuis amazon, − depuis restaurants** (asymétrie) |
| ![G22 delta normal vs tuned](../results/cpu/dblp_acm/char_cnn/tuned/plots/G22_delta_normal_vs_tuned.png) | |
| **G22** — généralisation normal vs tuned (COMPLET) : focal monte (+0.013), contrastive chute (−0.061) | |

---

## §7 — TABLE D'ACTIONS YAML (réinjectable)

| Modèle·loss·dataset | A → B | Critère | Preuve (sweep/TPE) | Impact chiffré | Confiance | MIT |
|---------------------|-------|---------|--------------------|----------------|-----------|-----|
| char_cnn·contrastive·resto | `threshold_contrastive: 0.70 → 0.75` | C8 drift=0.05 | sweep §4 : prec 0.889→1.000 | 2 FP → 0, acc 0.947→0.974 | 🟢 prouvé | L1 |
| char_cnn·triplet·resto | `threshold_triplet: 0.70 → 0.75` | C8 drift=0.05 | sweep §4 : prec 0.889→1.000 | 2 FP → 0 | 🟢 prouvé | L1 |
| char_cnn·*·amazon (tuned) | adopter best_params triplet (hidden 256, lr 1.5e-3, margin 1.75) | gain réel | TPE +0.034, CI quasi non-overlap | 0.8883→0.9227 | 🟢 prouvé | L2 |
| char_cnn·bce·amazon (tuned) | adopter best_params bce (hidden 256) | gain réel | TPE +0.020 | 0.8873→0.9070 | 🟢 prouvé | L1 |
| char_cnn·contrastive·amazon | `threshold ↑` ou adopter tuned + re-seuil 0.73 | sous-prédit (rec 0.633) | sweep §4 tuned : prec 0.865/rec 0.847 | recall 0.633→0.847 | 🟢 prouvé | L2 |
| char_cnn·triplet·dblp | `threshold +0.01` cross-domain | sur-prédit (prec 0.761) | sweep §4 : prec 0.761→0.811 | acc 0.843→0.883 | 🟢 prouvé | L2 |
| char_cnn·*·dblp (source restaurants) | **ne PAS déployer le modèle restaurants en cross-domain** | Δ_rest −0.10 à −0.12 | §6 : 4 losses dégradées | utiliser source amazon | 🟢 prouvé | L2 |

---

## §8 — DÉCISION FINALE + MÉTHODOLOGIE

### Décision par dataset
| Dataset | Décision | Loss de production | Condition |
|---------|----------|--------------------|-----------|
| restaurants | **DEPLOY** | focal (composite + recall 1.0) ou contrastive (plus stable K-fold) | re-seuil contrastive/triplet à 0.75 |
| amazon_google | **DEPLOY** | **triplet** (normal 0.888 → **tuned 0.923**, objectif strict tenu) | adopter le tuned (gain réel) |
| dblp (holdout) | **ROBUSTE (asymétrique)** | **focal tuné** (source **amazon**, DBLP 0.9783) | **ne pas** utiliser le modèle restaurants en cross-domain ; tuning AIDE focal |

### Méthodologie d'analyse (4 niveaux)
1. **NORMAL** (resto + amazon) : apprentissage (§1, run logs PARTIE 1/2/3), résultats test (§2), seuil objectif (§4),
   robustesse CI/K-fold (§3), 4 losses, plots. Analyse d'erreurs (FP/FN) systématique.
2. **TUNED** (resto + amazon) : TPE actif (8-65 trials), Δ normal→tuned, fANOVA, best trial, top-5, logs console (§5).
3. **HOLDOUT-NORMAL (2 sources)** : delta par loss × 2 vocabulaires (amazon + restaurants, §6), plots G18-G22,
   verdict ROBUSTE asymétrique.
4. **HOLDOUT-TUNED (2 sources)** : FAIT — Δtuned par loss × 2 vocabulaires (§6), G22 complet, verdict AIDE LÉGER
   (focal tuné DBLP 0.9783 > 0.9726 normal ; asymétrie amazon+/restaurants− inchangée).

### Limites / à compléter
- **Asymétrie cross-domain** : robuste depuis amazon (Δ+), spécialisé depuis restaurants (Δ−) → documenter quelle source
  déployer selon le domaine cible. Aucune loss robuste depuis les 2 sources (vs tfidf/contrastive).
- **contrastive amazon sous-prédit** au normal (recall 0.633) → corrigé par le tuned (+0.096) ; à re-seuiller.
- **holdout-tuned : FAIT** → §6 Δtuned rempli (focal tuné DBLP 0.9783, AIDE +0.013 ; contrastive régresse −0.061), G22 complet.
  L'asymétrie 2-sources persiste en tuned (amazon + / restaurants −) → confirme que c'est structurel, pas un défaut de calibration.
- **vocab caractère** : plafonne le composite normal amazon ≈ baseline ; le n-gramme (ngram_cnn) fait mieux (#1 amazon).

---
*Sources disque : metrics.json · predictions_{loss}.csv · run_{loss}.log (train/val/test) · bilan_4losses.log ·
optuna_{strategy}.json · best_params_{strategy}.json · cv_report.json · run_report.json. Audit 2026-06-12.*