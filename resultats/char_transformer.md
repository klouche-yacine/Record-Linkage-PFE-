---
model: char_transformer
complexite: ★★★★★
mit: L2
vocab: char
score_formula: (cosine(A,B) + 1) / 2
champion_loss_objectif: focal   # focal porte l'architecture sur les 3 datasets
objectif: "accuracy>0.80 ET precision>0.80, recall max"
datasets:
  restaurants:
    decision: DEPLOY
    best_loss: focal
    composite: 0.9419
    auc: 0.9660
    f1: 0.8890
    recall: 1.0000
    prec: 0.8000
    acc: 0.8950
    objectif_atteint: true          # focal (prec 0.80) · contrastive (prec 0.917) ✓ ; bce 0.789 sous le seuil
    ci_status: SUSPECT              # test 38 (w≈0.10) MAIS K-fold bce TRÈS STABLE (std 0.032)
    tuned: true
    tuned_best_loss: bce
    tuned_composite: 1.0000
    tuning_verdict: AIDE            # bce +0.081 (→ 1.0 parfait test 38) · triplet +0.093 · contrastive +0.056 · focal −0.028
    tuned_metrics:                  # 4 losses complètes (test 38) — pour dashboard
      bce:         {comp: 1.0000, auc: 1.000, f1: 1.000, prec: 1.000, recall: 1.000, acc: 1.000, sgap: 0.232, ep: 9,  statut: GOOD, delta: +0.081}
      focal:       {comp: 0.9143, auc: 0.983, f1: 0.897, prec: 1.000, recall: 0.812, acc: 0.921, sgap: 0.340, ep: 25, statut: GOOD, delta: -0.028}
      contrastive: {comp: 0.8894, auc: 0.991, f1: 0.857, prec: 1.000, recall: 0.750, acc: 0.895, sgap: 0.275, ep: 38, statut: GOOD, delta: +0.056}
      triplet:     {comp: 0.9556, auc: 1.000, f1: 0.889, prec: 0.800, recall: 1.000, acc: 0.895, sgap: 0.196, ep: 25, statut: GOOD, delta: +0.093}
  amazon_google:
    decision: DEPLOY
    best_loss: focal
    composite: 0.8650
    auc: 0.9350
    f1: 0.8140
    recall: 0.8270
    prec: 0.8020
    acc: 0.8740
    objectif_atteint: true          # focal normal prec 0.802 ET acc 0.874 → tient l'objectif
    ci_status: SOLIDE               # focal/bce SOLIDE (w≈0.06, test 588)
    tuned: true
    tuned_best_loss: focal
    tuned_composite: 0.8772
    tuning_verdict: AIDE            # contrastive +0.159 · triplet +0.072 · focal +0.012 · bce −0.055 (piège bce_focal)
    tuned_metrics:                  # 4 losses complètes (test 588) — pour dashboard
      bce:         {comp: 0.7756, auc: 0.873, f1: 0.701, recall: 0.730, prec: 0.675, acc: 0.793, sgap: 0.264, ep: 45, statut: GOOD, delta: -0.055}
      focal:       {comp: 0.8772, auc: 0.944, f1: 0.823, recall: 0.852, prec: 0.795, acc: 0.878, sgap: 0.274, ep: 51, statut: GOOD, delta: +0.012}
      contrastive: {comp: 0.8031, auc: 0.880, f1: 0.727, recall: 0.801, prec: 0.665, acc: 0.799, sgap: 0.155, ep: 49, statut: GOOD, delta: +0.159}
      triplet:     {comp: 0.8288, auc: 0.900, f1: 0.754, recall: 0.837, prec: 0.686, acc: 0.818, sgap: 0.175, ep: 14, statut: GOOD, delta: +0.072}
  dblp_holdout:
    decision: ROBUSTE
    best_loss: focal
    composite: 0.9671
    acc: 0.9300
    prec: 0.8690
    recall: 0.9910
    n_sources: 1                    # ⚠ char_transformer : holdout AMAZON uniquement (source restaurants non produite sur disque)
    delta_normal: 0.102100          # composite(dblp focal 0.9671) − composite(source focal amazon 0.8650)
    delta_tuned: 0.091800           # composite(dblp tuned focal 0.9690) − composite(source amazon focal tuned 0.8772)
    tuning_holdout_verdict: NEUTRE  # focal tuné DBLP 0.9690 ≈ 0.9671 normal (G22 +0.002) ; metric losses +0.011/+0.013
    source_dataset: amazon_google
    verdict: ROBUSTE                # les 4 losses Δ+ depuis amazon (focal 0.9671 prec 0.869) — meilleur holdout transformer
    sources:                        # 1-source holdout (amazon) — restaurants absent sur disque
      amazon_google:
        bce:         {dblp: 0.9634, src: 0.8307, delta: +0.133}
        focal:       {dblp: 0.9671, src: 0.8650, delta: +0.102}
        contrastive: {dblp: 0.9227, src: 0.6447, delta: +0.278}   # Δ gonflé : source contrastive amazon faible (0.645)
        triplet:     {dblp: 0.9205, src: 0.7570, delta: +0.164}   # prec 0.718 — sur-prédit
    sources_tuned:                  # 1-source holdout TUNED (amazon)
      amazon_google:
        bce:         {dblp: 0.9430, src: 0.7756, delta: +0.167}   # Δ gonflé : source bce tunée régresse (0.776)
        focal:       {dblp: 0.9690, src: 0.8772, delta: +0.092}
        contrastive: {dblp: 0.9361, src: 0.8031, delta: +0.133}
        triplet:     {dblp: 0.9311, src: 0.8288, delta: +0.102}
    delta_tuned_vs_normal:          # G22 — composite(dblp tuned) − composite(dblp normal), source amazon
      bce: -0.0204
      focal: +0.0019
      contrastive: +0.0134
      triplet: +0.0106
    champion_cross_source: focal    # meilleur composite DBLP (0.9671) + prec 0.869 utilisable ; Δ+ stable normal & tuned
champion_par_dataset:
  restaurants: focal                # normal ; bce en tuned (1.0)
  amazon_google: focal
  dblp_holdout: focal
tuning:
  disponible: [amazon_google, restaurants]
  manquant: []
  optuna_trials:
    amazon_google: {bce_focal: 18, contrastive: 15, triplet: 40}   # TPE actif partout (≥8)
    restaurants:   {bce_focal: 43, contrastive: 67, triplet: 65}
  tpe_actif: true                  # tous ≥ 8 trials (tuning propre, comme ngram_rnn)
runs_disponibles:
  restaurants: {normal: true, tuned: true, cv: true}
  amazon_google: {normal: true, tuned: true, cv: false}
  dblp_acm: {holdout_normal: true, holdout_tuned: true}
date_audit: 2026-06-13
---

# char_transformer — Char Transformer Encoder Siamese (★★★★★ · MIT L2)

> **Encodeur** : `nn.Embedding(char_vocab, 128, padding_idx=0)` + **PositionalEncoding sinusoïdale** →
> **TransformerEncoder (Pre-LN, num_layers=1, num_heads=2)** avec `src_key_padding_mask` → **pooling par CLS token
> learnable** (style BERT) → `F.normalize` L2 → **score = `(cosine(A,B)+1)/2`**. Vocab **caractère** (emb_dim 128),
> délimiteurs **BOS=2/EOS=3**, **Hard Negative Mining** (HNM, triplet). C'est l'encodeur le **plus expressif** du
> projet (★★★★★). Capacité **volontairement réduite** (num_heads 4→2, num_layers 2→1, fix C6) pour ne pas sur-ajuster
> les petits datasets.
>
> **Comment lire cette fiche** : §1.0 = *comment* le texte traverse le modèle · §1 = ce qu'il *apprend* ·
> §2 = résultats *réels* test · §3 = *robustes* (CI + K-fold) · §4 = seuil objectif · §5 = le *tuning* aide-t-il ·
> §6 = *généralise*-t-il (holdout) · §7 = actions · §8 = décision.
>
> **Thèse de la fiche — l'attention GLOBALE répare le char sur texte long, là où la récurrence échouait.**
> char_transformer utilise le vocab **caractère** (comme char_lstm #4 et char_bilstm #6) MAIS, contrairement à eux,
> **il ne collapse PAS sur amazon**. Sur descriptions longues, contrastive char_lstm/char_bilstm s'effondraient
> (prec 0.333) ; ici contrastive est seulement *faible* (0.645, prec 0.58, sgap 0.163) — **non dégénéré** — et le
> tuning le redresse (+0.159). L'explication : la **self-attention globale** voit toute la séquence d'un coup (pas de
> goulot récurrent) + le **CLS token** agrège proprement + la **PE** garde l'ordre → le grain char devient gérable sur
> texte long. Résultat : **DEPLOY sur les 3 datasets** (focal 0.9419 resto, 0.8650 amazon, 0.9671 dblp), focal portant
> l'architecture partout. Le tuning est **propre** (TPE actif, 15-67 trials) et **aide** (bce → 1.0 sur restaurants).
> C'est, avec tfidf/char_cnn/ngram_cnn, l'un des rares modèles **déployables partout**.

---

## §1.0 — ARCHITECTURE PAS-À-PAS (comment une paire traverse le modèle)

> Trace du forward réel (`models/char_transformer.py` `encode()` → `SiameseBase.forward()`), dimensions pour
> `emb_dim=128`, `num_heads=2`, `num_layers=1`. La colonne **pourquoi** est ancrée sur une preuve de CET audit.

| # | Étape (code) | Transformation des dimensions | Pourquoi (preuve audit) |
|---|--------------|-------------------------------|--------------------------|
| 1 | **clean** `_clean_text` | `"Art's Deli"` → `"art's deli"` | NFC + lowercase ; amazon `strip_html` + `min_token=2` |
| 2 | **tokenize char + BOS/EOS** | `"art"` → `[BOS, a, r, t, EOS]` | vocab **caractère** (~42 symboles) + délimiteurs BOS=2/EOS=3 — bornent la séquence pour l'attention |
| 3 | **ids + pad + mask** | `[batch, seq_len]` (PAD_IDX=0) + `src_key_padding_mask` | le masque PAD est passé au TransformerEncoder [R06] |
| 4 | **Embedding** `nn.Embedding(V,128,pad=0)` | `[batch, seq_len]` → `[batch, seq_len, 128]` | chaque caractère → vecteur 128-d (MIT L1) |
| 5 | **Positional Encoding** (sin/cos) | `[batch, seq_len, 128]` (+ PE) | l'attention est **invariante à l'ordre** → la PE réinjecte la position (sinon « art » = « rta »). MIT L1 |
| 6 | **TransformerEncoder** (Pre-LN, L=1, H=2) | `[batch, seq_len, 128]` → `[batch, seq_len, 128]` | **self-attention globale** : chaque char voit TOUS les autres en 1 couche (pas de récurrence). **C'est ce qui gère le texte long char** sans collapse (§2 amazon, ≠ char_lstm/bilstm). MIT L2 : QKV multi-têtes |
| 7 | **CLS token pooling** | `[batch, seq_len, 128]` → `[batch, 128]` | un token CLS learnable agrège la séquence (style BERT) — meilleur qu'un mean_pool sur séquence longue |
| 8 | **F.normalize** `p=2, dim=1` [R01] | `[batch, 128]` → `[batch, 128]` sur l'hypersphère | metric learning : distance angulaire (cosine) — contrat R01 |
| 9 | **forward Siamese** [R02] | `encode(A), encode(B)` → `cosine` → `(cosine+1)/2` | poids **partagés** A/B ; score ∈ [0,1] |

**+ en entraînement uniquement :** **Hard Negative Mining (HNM)** sur triplet (`mining_start_epoch=10`).

**Pourquoi l'attention globale ici (ancré sur le contraste avec les RNN char).** char_lstm (#4) et char_bilstm (#6),
récurrents, traitent les caractères **séquentiellement** : sur 96 caractères amazon, le signal se dilue → collapse
metric-learning (prec 0.333). char_transformer voit **toute la séquence simultanément** (attention O(n²) globale) +
agrège via CLS → le grain char redevient exploitable. **Preuve §2** : contrastive amazon ne collapse PAS ici (0.645,
prec 0.58) alors qu'elle collapse sur char_lstm/char_bilstm — **même vocab char, architecture différente**. La capacité
réduite (1 couche, 2 têtes) évite le sur-ajustement sur les petits datasets (K-fold stable §3).

---

## §0 — SYNTHÈSE & DÉCISION

| Dataset | Décision | best_loss (composite) | champion objectif (acc&prec>0.80) | En une phrase |
|---------|----------|-----------------------|-----------------------------------|---------------|
| **restaurants** | **DEPLOY** | focal 0.9419 (acc 0.895 / prec 0.800 / rec 1.0) | **focal, contrastive** ✓ | sain ; tuning **AIDE** (bce → 1.0 sur test 38) |
| **amazon_google** | **DEPLOY** | focal 0.8650 (acc 0.874 / prec 0.802 / rec 0.827) | **focal** ✓ (tient l'objectif) | **pas de collapse** : l'attention globale gère le char long ; tuning relève les metric losses |
| **dblp (holdout)** | **ROBUSTE** | focal 0.9671 · Δ_amz=+0.102 | focal (prec 0.869) | meilleur holdout transformer ; **tuning NEUTRE** (focal 0.969 tuné ≈ normal) |

**Verdict modèle.** char_transformer est l'encodeur le plus expressif (★★★★★) et **l'un des rares déployables sur les
3 datasets** (avec tfidf, char_cnn, ngram_cnn). Sa contribution centrale : il **utilise le vocab caractère sans
collapser sur le texte long** — là où char_lstm/char_bilstm (récurrents, même vocab) s'effondraient sur amazon
(prec 0.333), l'**attention globale + CLS pooling + PE** rendent le grain char gérable (contrastive amazon faible
0.645 mais NON dégénérée, prec 0.58). focal **porte l'architecture sur les 3 datasets** (0.9419 / 0.8650 / 0.9671) et
tient l'objectif precision sur amazon (0.802). Le **tuning est propre** (TPE actif, 15-67 trials) et **aide** : bce →
1.0 sur restaurants (test 38, non significatif mais sain), contrastive amazon +0.159. Seule ombre récurrente : bce
amazon régresse au tuning (−0.055) via l'étude `bce_focal` partagée (énième confirmation). En cross-domain, focal
généralise excellemment (dblp 0.9671), tuning neutre.

### Rang parmi les 11 modèles (source `comparison_master.md`)

| Dataset | Rang char_transformer | composite (best_loss) | lecture |
|---------|----------------------|------------------------|---------|
| restaurants | **haut de grille** | 0.9419 focal (→ bce 1.0 tuné) | l'attention + CLS captent les noms/adresses courts |
| amazon_google | **milieu-haut** | 0.8650 focal | **le seul modèle char DEPLOY sur amazon** (pas de collapse) |

---

## §1 — CE QUE LE MODÈLE APPREND (dynamique train → val → test)

> Source : `run_{loss}.log` PARTIE 1/2/3 + `convergence_speed`/`best_epoch`/`gap`/`score_gap` du run_report.

### Synthèse de l'apprentissage — 4 losses × 2 datasets (normal)

| Dataset | Loss | ep★ | gap (train−val) | score_gap | ce qu'il apprend |
|---------|------|-----|------------------|-----------|------------------|
| resto | **focal ★** | 26 | −0.588 | 0.316 | **excellente séparation** (sgap 0.316), prec 0.80, recall 1.0 |
| resto | bce | 15 | −0.583 | 0.197 | prec 0.789, recall 0.938 |
| resto | triplet | 13 | −0.547 | 0.111 | recall 1.0 mais sgap faible (0.111), prec 0.615 |
| resto | contrastive | 9 | −0.486 | 0.272 | prec 0.917 (sélectif), recall 0.688 |
| amazon | **focal ★** | 52 | −0.104 | 0.260 | **meilleure séparation amazon** (sgap 0.26), prec 0.802 — tient l'objectif |
| amazon | bce | 54 | −0.066 | 0.267 | prec 0.782, équilibré |
| amazon | contrastive | 9 | −0.440 | 0.163 | **faible mais NON collapse** (prec 0.58, sgap 0.163) — ≠ char_lstm/bilstm |
| amazon | triplet | 7 | −0.410 | 0.225 | sur-prédit (prec 0.534) mais sgap 0.225 (pas de collapse) |

**Lecture.** Le point décisif est sur **amazon** : aucune loss ne dégénère. contrastive (sgap 0.163, prec 0.58) est
*faible* mais garde une séparation réelle — comparer à char_lstm/char_bilstm où contrastive s'effondrait (sgap <0.05,
prec 0.333). **L'attention globale + CLS empêchent l'effondrement sur le char long.** focal converge lentement (ep 52)
et sépare le mieux (sgap 0.26). Sur restaurants, focal (sgap 0.316) et contrastive (prec 0.917) sont saines.

---

## §2 — RÉSULTATS RÉELS SUR TEST (4 losses × normal/tuned)

### Restaurants — NORMAL (test : 38 paires · 16 pos / 22 neg · seuil 0.85)

| Loss | composite | AUC | F1 | prec | recall | acc | score_gap | statut |
|------|-----------|-----|----|----|--------|-----|-----------|--------|
| **focal ★** | **0.9419** | 0.966 | 0.889 | 0.800 | 1.000 | 0.895 | 0.316 | GOOD |
| bce | 0.9190 | 0.972 | 0.857 | 0.789 | 0.938 | 0.868 | 0.197 | GOOD |
| triplet | 0.8627 | 0.895 | 0.762 | 0.615 | 1.000 | 0.737 | 0.111 | GOOD (sur-prédit) |
| contrastive | 0.8336 | 0.955 | 0.786 | 0.917 | 0.688 | 0.842 | 0.272 | GOOD (sélectif) |

### Restaurants — TUNED — 4 losses (test 38 paires)

| Loss | composite | AUC | F1 | prec | recall | acc | ep★ | Δ vs normal | statut |
|------|-----------|-----|----|----|--------|-----|-----|-------------|--------|
| **bce ★** | **1.0000** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 9  | +0.081 | GOOD (parfait — test 38, non significatif) |
| triplet | 0.9556 | 1.000 | 0.889 | 0.800 | 1.000 | 0.895 | 25 | +0.093 | GOOD |
| focal | 0.9143 | 0.983 | 0.897 | 1.000 | 0.812 | 0.921 | 25 | −0.028 | GOOD |
| contrastive | 0.8894 | 0.991 | 0.857 | 1.000 | 0.750 | 0.895 | 38 | +0.056 | GOOD |

→ Tuning **AIDE** : bce atteint 1.0 (CI [1.0,1.0] — mais **test 38 = non significatif**, à lire avec le K-fold §3),
triplet +0.093. focal régresse légèrement (−0.028) mais reste à prec 1.0. 4/4 ≥ 0.89.

### Amazon-Google — NORMAL (test : 588 paires · 196 pos / 392 neg · seuil focal 0.72 / autres 0.75)

| Loss | composite | AUC | F1 | prec | recall | acc | score_gap | statut |
|------|-----------|-----|----|----|--------|-----|-----------|--------|
| **focal ★** | **0.8650** | 0.935 | 0.814 | **0.802** | 0.827 | 0.874 | 0.260 | GOOD (tient l'objectif) |
| bce | 0.8307 | 0.915 | 0.776 | 0.782 | 0.770 | 0.852 | 0.267 | GOOD |
| triplet | 0.7570 | 0.814 | 0.655 | 0.534 | 0.847 | 0.702 | 0.225 | GOOD (sur-prédit, pas collapse) |
| contrastive | 0.6447 | 0.766 | 0.568 | 0.580 | 0.556 | 0.718 | 0.163 | GOOD (faible mais NON collapse) |

> **Comparaison char_lstm/char_bilstm amazon** : là-bas contrastive collapsait (prec 0.333). **Ici contrastive est
> faible (0.645) mais a une vraie séparation (prec 0.58, sgap 0.163)** → l'attention globale évite l'effondrement char.

### Amazon-Google — TUNED — 4 losses (test 588 paires)

| Loss | composite | AUC | F1 | prec | recall | acc | ep★ | Δ vs normal | statut |
|------|-----------|-----|----|----|--------|-----|-----|-------------|--------|
| **focal ★** | **0.8772** | 0.944 | 0.823 | 0.795 | 0.852 | 0.878 | 51 | +0.012 | GOOD |
| triplet | 0.8288 | 0.900 | 0.754 | 0.686 | 0.837 | 0.818 | 14 | +0.072 | GOOD |
| contrastive | 0.8031 | 0.880 | 0.727 | 0.665 | 0.801 | 0.799 | 49 | **+0.159** | GOOD (redressée) |
| bce | 0.7756 | 0.873 | 0.701 | 0.675 | 0.730 | 0.793 | 45 | −0.055 | GOOD (régression bce_focal) |

→ Tuning **relève les losses metric** (contrastive +0.159, triplet +0.072) et **maintient focal** (best, +0.012). bce
régresse (−0.055) via l'étude `bce_focal` partagée. focal tuné prec 0.795 passe juste sous l'objectif → **focal NORMAL
(prec 0.802) reste le choix de production amazon.**

### DBLP-ACM — HOLDOUT (source = amazon_google · 4448 paires · aucun entraînement)

| Loss | composite | prec | recall | score_gap | lecture |
|------|-----------|------|--------|-----------|---------|
| **focal ★** | **0.9671** | 0.869 | 0.991 | 0.367 | **excellent transfert**, prec 0.869 utilisable |
| bce | 0.9634 | 0.858 | 0.990 | 0.365 | très bon, Δ+ |
| contrastive | 0.9227 | 0.757 | 0.974 | 0.303 | bon (Δ gonflé par source faible 0.645) |
| triplet | 0.9205 | 0.718 | 0.987 | 0.294 | sur-prédit (prec 0.718) |

> ⚠ **Holdout 1-source** : char_transformer n'a été évalué en holdout que depuis la **source amazon** (la source
> restaurants n'est pas sur disque). Les autres modèles ont 2 sources → comparaison cross-source partielle ici.

### Erreurs réelles — paires concrètes (extraites de `predictions_{loss}.csv`)

- **resto / focal (4 FP, 0 FN)** : FP s=0.940 `elias corner 24-02 31st st. queens…` vs `world wrapps 2257 chestnut st.
  san francisco…` (restaurants différents, vocabulaire d'adresse partagé). Aucun FN → le modèle ne rate aucun vrai match.
- **amazon / focal (40 FP, 34 FN)** : FN s=0.594 `mia's math adventure: just in time kutoka…` vs `kutoka interactive
  61208 mia's math adventure…` (même produit, ordre éditeur/titre inversé) ; FP s=0.745 deux logiciels distincts.
  Frontière produit/version fine — pas de collapse, erreurs « honnêtes ».

---

## §3 — RÉSULTATS ROBUSTES (Bootstrap CI + K-fold 6 folds)

### Bootstrap CI (n=1000, IC 95 %, stratifié — ROBUST-A)

| Cellule | composite | IC 95 % | largeur | solidité |
|---------|-----------|---------|---------|----------|
| resto / focal ★ | 0.9419 | [0.889 – 0.987] | 0.098 | SUSPECT (test 38) — K-fold confirme |
| resto / bce tuné | 1.0000 | [1.0 – 1.0] | 0.000 | ⚠ parfait sur 38 paires → **non significatif** (lire K-fold) |
| amazon / focal ★ | 0.8650 | [0.832 – 0.894] | 0.062 | **SOLIDE** (test 588) |
| dblp / focal ★ | 0.9671 | — | étroit | **TRÈS SOLIDE** (4448 paires) |

### K-fold 6 folds (restaurants — ROBUST-B) — les 4 losses

| Loss | composite mean ± std | min – max | stabilité |
|------|----------------------|-----------|-----------|
| bce | 0.8875 ± 0.032 | 0.842 – 0.930 | **STABLE ✓** |
| contrastive | 0.8725 ± 0.032 | 0.829 – 0.922 | STABLE |
| triplet | 0.8716 ± 0.032 | 0.807 – 0.908 | STABLE |
| focal | 0.8697 ± 0.030 | 0.832 – 0.923 | **le plus régulier** |

→ Le K-fold **ramène le bce 1.0 du test ponctuel à la réalité** (0.8875 ± 0.032 sur 6 folds) : le « parfait » était un
artefact des 38 paires. **Les 4 losses sont remarquablement stables** (std ≈ 0.03) → architecture saine et régulière,
malgré sa complexité (★★★★★). C'est la preuve que la **réduction de capacité (C6 : 1 couche, 2 têtes) a évité le sur-ajustement.**

---

## §4 — SWEEP SEUIL OBJECTIF (acc&prec>0.80, recall max · sur predictions réelles)

| Dataset | Loss | seuil YAML | best_threshold_info | drift C8 | action |
|---------|------|-----------|---------------------|----------|--------|
| resto | focal ★ | 0.85 | 0.85 | 0.00 | **aligné** (prec 0.80) |
| resto | contrastive | 0.85 | 0.75 | 0.10 | ⚠ abaisser (récupère recall) |
| amazon | focal ★ | 0.72 | 0.75 | 0.03 | quasi aligné (prec 0.802) |
| amazon | contrastive | 0.75 | 0.60 | **0.15** | ⚠ abaisser (faible) |
| amazon | triplet | 0.75 | 0.70 | 0.05 | OK |

→ focal **parfaitement aligné** sur les 2 datasets (drift 0.00-0.03) → le choix de production le plus robuste. Les
losses metric ont un drift modéré (contrastive 0.10-0.15) cohérent avec leur faiblesse normale.

---

## §5 — LE TUNING AIDE-T-IL ? (Optuna · fANOVA · logs console)

### Bilan : tuning **PROPRE et utile** (TPE actif partout, 15-67 trials)

| Étude | Trials | Δ best | Verdict | Pourquoi (fANOVA) |
|-------|--------|--------|---------|-------------------|
| resto bce_focal | 43 | bce +0.081 (→ 1.0) | AIDE | **warmup (0.24)**, dropout (0.15), threshold (0.13) |
| resto contrastive | 67 | +0.056 | AIDE | **batch_size (0.41)** domine — batch large stabilise |
| resto triplet | 65 | +0.093 | AIDE | **threshold (0.23)**, dropout (0.21), HNM (ep 13) |
| amazon bce_focal | 18 | focal +0.012 / bce −0.055 | AMBIVALENT | **focal_α (0.39)**, dropout (0.25) — focal monte, bce casse (étude partagée) |
| amazon contrastive | 15 | **+0.159** | **AIDE FORT** | **margin (0.585)** domine — la marge redresse contrastive |
| amazon triplet | 40 | +0.072 | AIDE | **dropout (0.41)**, batch_size (0.18) |

### 📜 Best params Optuna (extraits de `optuna_{strategy}.json`)

- **resto bce** (→ 1.0) : `warmup=15 · dropout=0.289 · hidden_dim=256 · threshold=0.843 · focal_γ=0.76`. warmup long
  (fANOVA 0.24) = la clé sur cette architecture (l'attention a besoin de chauffer avant d'apprendre).
- **amazon contrastive** (+0.159) : `margin=1.12 · hidden_dim=64 · warmup=15`. La **marge** (fANOVA 0.585) sort
  contrastive de sa faiblesse normale (0.645→0.803).
- **amazon focal** (best) : `focal_α=0.899 · focal_γ=2.65 · pos_weight=2.44`. γ fort = focal très sélectif sur les
  cas durs → maintient le composite.

> **Note positive (vs char_bilstm/rnn_attention) :** le tuning a tourné **proprement** (toutes études ≥ 15 trials, TPE
> actif). Les gains sont **réels**. Seule ombre : bce amazon −0.055 via l'étude `bce_focal` partagée (action §7).

---

## §6 — GÉNÉRALISATION CROSS-DOMAIN (holdout DBLP — source amazon)

> **DBLP-ACM est un holdout** : la source ré-encode DBLP avec SON vocabulaire et SES poids. `delta = composite(dblp via
> vocab source) − composite(source sur son test)`. ⚠ **Pour char_transformer, seule la source AMAZON est sur disque**
> (la source restaurants n'a pas été produite) → holdout **1-source**, contrairement aux autres modèles (2 sources).
> DBLP évalué en **2 modes** : HOLDOUT-NORMAL **et** HOLDOUT-TUNED (poids tunés) — comparés via G22.

### Source amazon — les 4 losses (vocab amazon char)

| Loss | DBLP·amz | src amz | **Δ_amz** | prec DBLP | lecture |
|------|----------|---------|-----------|-----------|---------|
| **focal ★** | **0.9671** | 0.8650 | **+0.102** | 0.869 | meilleur transfert, prec utilisable |
| bce | 0.9634 | 0.8307 | **+0.133** | 0.858 | très bon, sain |
| contrastive | 0.9227 | 0.6447 | **+0.278** | 0.757 | Δ gonflé (source faible 0.645) — lire l'absolu |
| triplet | 0.9205 | 0.7570 | +0.164 | 0.718 | sur-prédit (prec 0.718) |

**Interprétation :**
- **Les 4 losses généralisent vers le haut** (Δ+0.10 à +0.28) — DBLP (titres/auteurs propres) est plus facile à
  séparer que les descriptions amazon bruitées, et l'attention globale char transfère bien.
- **focal est le champion holdout** (0.9671, prec 0.869) : composite le plus haut **et** seuil utilisable. bce le suit
  (0.9634, prec 0.858). Ce sont les 2 losses de transfert.
- **contrastive Δ+0.278 trompeur** : sa source amazon était faible (0.645) → grande marge sous le plafond. Le DBLP
  absolu (0.9227, prec 0.757) reste bon mais à lire pour ce qu'il est, pas via le delta.

### HOLDOUT-TUNED — le tuning aide-t-il à généraliser ? (poids amazon TUNÉS · G22 complet)

| Loss | DBLP·amz tuned | src amz tuned | **Δ_amz** | Δ vs normal (amz) |
|------|----------------|---------------|-----------|-------------------|
| **focal ★** | 0.9690 | 0.8772 | +0.092 | +0.002 |
| bce | 0.9430 | 0.7756 | +0.167 (gonflé : source 0.776) | −0.020 |
| contrastive | 0.9361 | 0.8031 | +0.133 | **+0.013** |
| triplet | 0.9311 | 0.8288 | +0.102 | **+0.011** |

**Verdict HOLDOUT-TUNED : NEUTRE (légèrement positif pour les losses metric).**
- **focal reste le meilleur transfert** : DBLP 0.9690 ≈ 0.9671 normal (G22 +0.002). Stable, c'est la loss de production.
- **contrastive/triplet gagnent un peu en tuné** (G22 +0.013/+0.011) : le tuning qui les a redressées intra-domaine
  (§5) améliore aussi marginalement leur transfert. Mais elles restent derrière focal (prec plus faibles).
- **bce Δ+0.167 trompeur** : sa source amazon tunée a régressé (0.831→0.776) → DBLP paraît « meilleur » par rapport à
  une référence affaiblie (lire l'absolu : DBLP·bce tuné 0.943 ≈ 0.963 normal, G22 −0.020).
- **Bilan** : holdout char_transformer = **focal** (tuné ou normal, ~0.967-0.969). Tuning quasi sans effet sur le transfert.

### Graphiques holdout DBLP (G18-G22 — générés sur disque)

| | |
|---|---|
| ![G18 dégradation par métrique](../results/cpu/dblp_acm/char_transformer/normal/plots/G18_metric_degradation.png) | ![G19 décalage des scores source→DBLP](../results/cpu/dblp_acm/char_transformer/normal/plots/G19_score_shift.png) |
| **G18** — dégradation par métrique (ici : *amélioration* source → DBLP) | **G19** — décalage de distribution : focal matches DBLP très nets (sgap 0.367) |
| ![G20 transfert de seuil](../results/cpu/dblp_acm/char_transformer/normal/plots/G20_threshold_transfer.png) | ![G21 delta par source/loss](../results/cpu/dblp_acm/char_transformer/normal/plots/G21_delta_by_source_loss.png) |
| **G20** — drift du seuil cross-domain | **G21** — delta par loss (source amazon) : focal/bce les plus robustes |
| ![G22 delta normal vs tuned](../results/cpu/dblp_acm/char_transformer/tuned/plots/G22_delta_normal_vs_tuned.png) | |
| **G22** — généralisation normal vs tuned (COMPLET) : focal stable (+0.002), metric losses légèrement + → tuning NEUTRE | |

---

## §7 — TABLE D'ACTIONS YAML (réinjectable)

| Cible | Action | Preuve | Source | Gain attendu | Statut | MIT |
|-------|--------|--------|--------|--------------|--------|-----|
| `losses.bce_focal` (étude) | **scinder en 2** | bce amazon −0.055 au tuning | §5 | bce tuné ≥ normal | 🟡 à faire | L1 |
| holdout source restaurants | **produire** (1-source actuel) | §6 : seule amazon sur disque | §6 | comparaison 2-sources complète | 🟡 à faire | L2 |
| amazon `contrastive.threshold` | 0.75 → 0.60 (normal) | drift C8 = 0.15 | §4 | recall ↑ | 🟢 prouvé | L1 |
| production : **focal partout** | déployer focal (3 datasets) | best loss resto/amazon/dblp | §0/§2/§6 | objectif tenu | 🟢 prouvé | L1 |
| resto : adopter **bce tuné** avec prudence | 1.0 sur 38 = non significatif | lire K-fold (0.8875) | §3 | — | 🟡 attention | L2 |

---

## §8 — DÉCISION FINALE + MÉTHODOLOGIE

### Décision par dataset
| Dataset | Décision | Loss de production | Condition |
|---------|----------|--------------------|-----------|
| restaurants | **DEPLOY** | **focal** (0.9419, prec 0.80 · bce tuné 1.0 mais non significatif sur 38) | K-fold stable (≈0.87-0.89, std 0.03) |
| amazon_google | **DEPLOY** | **focal NORMAL** (0.8650, prec 0.802 ≥ objectif) | focal tuné prec 0.795 passe sous l'objectif → garder le normal |
| dblp (holdout) | **ROBUSTE** | **focal** (0.9671, prec 0.869 ; tuné = normal) | tuning neutre ; holdout 1-source (amazon) |

### Verdict de recherche (la question posée en intro)
**L'attention globale répare le vocab char sur le texte long, là où la récurrence échouait.** char_transformer utilise
le grain caractère (comme char_lstm/char_bilstm) mais **ne collapse PAS sur amazon** : contrastive y est faible (0.645)
sans être dégénérée (prec 0.58, sgap 0.163), et le tuning la redresse (+0.159). La cause : la self-attention voit toute
la séquence simultanément (pas de goulot récurrent) + le CLS token agrège proprement + la PE garde l'ordre. C'est la
**preuve d'architecture** complémentaire à l'arc ngram : (a) sur les RNN, le **vocab** était le levier (char→ngram) ;
(b) sur le char, l'**architecture** (récurrence→attention globale) l'est aussi. Résultat : char_transformer est
**déployable sur les 3 datasets** (focal partout), avec un tuning propre et un K-fold stable malgré sa complexité
(capacité réduite C6).

### Limites / à compléter
- **Holdout 1-source** : seule la source amazon est sur disque → produire la source restaurants pour une comparaison
  cross-source complète (action §7).
- **bce tuné restaurants = 1.0** : artefact du test 38 (CI [1.0,1.0] trompeur) → s'appuyer sur le K-fold (0.8875±0.032).
- **bce amazon −0.055 au tuning** : étude `bce_focal` partagée (énième confirmation) → scinder.
- **holdout-tuned : FAIT** → §6 Δ_tuned rempli (focal 0.9690, NEUTRE), G22 complet. Production cross-domain = focal.