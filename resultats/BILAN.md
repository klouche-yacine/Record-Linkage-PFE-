---
type: bilan
titre: "Bilan comparatif des 11 modèles Siamese — Record Linkage"
objectif: "accuracy>0.80 ET precision>0.80, recall max"
composite: "0.40·AUC + 0.40·F1 + 0.20·Recall"
datasets: [restaurants, amazon_google, dblp_acm]
n_modeles: 11
date: 2026-06-13
---

# 📊 Bilan comparatif — 11 modèles Siamese (Record Linkage)

**Métrique de décision** : `composite = 0.40·AUC + 0.40·F1 + 0.20·Recall`. **Objectif strict** (≠ composite) :
`accuracy > 0.80 ET precision > 0.80`, recall maximisé. **3 datasets** : restaurants (homogène, test 38 paires),
amazon_google (hétérogène, test 588), dblp_acm (holdout cross-domain, 4448 paires, jamais entraîné).

---

## §1 — TABLEAU MAÎTRE (11 modèles × 3 datasets)

> `composite (best_loss)` · **N** = normal, **T** = tuned. Décision : 🟢 DEPLOY · 🟡 REVIEW · holdout : ROBUSTE.

| # | Modèle | vocab | ★ | Resto N | Resto T | Amazon N | Amazon T | DBLP holdout | Déc. resto | Déc. amazon | Déc. dblp |
|---|--------|-------|---|---------|---------|----------|----------|--------------|-----------|------------|-----------|
| 1 | tfidf | text | ★ | 0.9879 triplet | 1.000* | 0.8891 contr | 0.8954 | 0.9635 contr | 🟢 | 🟢 | ROBUSTE |
| 2 | char_cnn | char | ★★ | 0.9856 focal | 1.000* | 0.8883 trip | **0.9227** | 0.9726 bce | 🟢 | 🟢 | ROBUSTE-asym |
| 3 | ngram_cnn | ngram | ★★ | 0.9735 trip | 1.000* | **0.9468** trip | **0.9494** | **0.9880** contr 🏆 | 🟢 | 🟢 | ROBUSTE |
| 4 | char_lstm | char | ★★★ | 1.000* focal | 1.000* | 0.8471 focal | 0.8336 | 0.9543 focal | 🟢 | 🟡 | ROBUSTE-part |
| 5 | ngram_lstm | ngram | ★★★ | 0.9523 bce | 1.000* | 0.9133 bce | **0.9502** 🏆 | 0.9648 contr | 🟢 | 🟢 | ROBUSTE |
| 6 | char_bilstm | char | ★★★★ | 0.8894 bce | 0.9510 | 0.8021 focal | 0.8413 | 0.9474 focal | 🟢 | 🟡 | DEPLOY |
| 7 | ngram_bilstm | ngram | ★★★★ | 0.9336 trip | 0.9735 | 0.8776 focal | 0.9152 | 0.9708 focal | 🟢 | 🟢 | ROBUSTE |
| 8 | ngram_rnn | ngram | ★★★ | 0.8314⚠ trip | **0.9646** | 0.846 focal | **0.9362** | 0.9388 contr | 🟡→🟢T | 🟡→🟢T | ROBUSTE |
| 9 | rnn_attention | ngram | ★★★★ | 0.9148 focal | 0.9312 | 0.846 bce | 0.8295 | 0.948 focal | 🟢 | 🔴 REVIEW | ROBUSTE |
| 10 | char_transformer | char | ★★★★★ | 0.9419 focal | 1.000* | 0.865 focal | 0.8772 | 0.9671 focal | 🟢 | 🟢 | ROBUSTE |
| 11 | char_phonetic | text | ★★★★★ | 0.9204 focal | **0.9856** | 0.8487 trip | 0.8503 | 0.9276 trip | 🟢 | 🔴 REVIEW | ROBUSTE* |

`*` composite restaurants ≈ 1.0 = **non significatif** (test 38) → lire le K-fold · `⚠` = collapse (ngram_rnn triplet resto, prec 0.421) ·
`→🟢T` = REVIEW en normal, DEPLOY après tuning · ROBUSTE* dblp = composite haut mais precision faible (sur-prédiction).

---

## §2 — PODIUMS PAR DATASET

### 🥇 Restaurants (test 38 — départager au K-fold, pas au composite ponctuel)
| Rang | Modèle | composite normal | K-fold (best loss) | lecture |
|------|--------|------------------|--------------------|---------|
| 1 | char_lstm | 1.000 focal | — | non significatif (38) |
| 2 | tfidf | 0.9879 triplet | tfidf bce 0.9577±0.049 (instable) | baseline solide au point, instable en K-fold |
| 3 | char_cnn | 0.9856 focal | stable | conv char efficace |
| … | char_transformer | 0.9419 | focal 0.870±0.030 | le plus régulier en K-fold |
| … | rnn_attention | 0.9148 | **focal 0.949±0.034** | **K-fold le plus stable du projet** |

> **Sur texte court, presque tous excellent** (composite 0.89-1.0). Le départage honnête est le **K-fold** : rnn_attention
> (0.949±0.034) et char_transformer (0.870±0.030) sont les plus *réguliers*. tfidf (baseline) reste imbattable de simplicité.

### 🥇 Amazon-Google (test 588 — fiable, CI étroit)
| Rang | Modèle | normal | tuned | lecture |
|------|--------|--------|-------|---------|
| 1 | **ngram_lstm** | 0.9133 | **0.9502** 🏆 | champion tuned |
| 2 | ngram_cnn | **0.9468** 🏆 | 0.9494 | champion normal, n-gramme roi |
| 3 | ngram_rnn | 0.846 | 0.9362 | tuning décisif (+0.090) |
| 4 | char_cnn | 0.8883 | 0.9227 | conv char solide |
| … | char_transformer | 0.865 | 0.8772 | seul **char** DEPLOY sur amazon |
| ⬇ | rnn_attention | 0.846 | 0.8295 | 🔴 REVIEW (collapse + tuning dégénéré) |
| ⬇ | char_phonetic | 0.8487 | 0.8503 | 🔴 REVIEW (phonétique bruite) |

> **Le n-gramme domine amazon** (ngram_cnn/lstm/rnn aux 3 premières places tuné). Le **char récurrent échoue** (char_lstm,
> char_bilstm REVIEW) SAUF char_transformer (attention globale). Phonétique et attention-bolt-on = REVIEW.

### 🥇 DBLP-ACM holdout (test 4448 — généralisation cross-domain)
| Rang | Modèle | composite | precision | lecture |
|------|--------|-----------|-----------|---------|
| 1 | **ngram_cnn** | **0.9880** 🏆 | 0.962 | meilleur transfert du projet, robuste 2 sources |
| 2 | ngram_bilstm | 0.9708 | 0.945 | excellent |
| 3 | char_transformer | 0.9671 | 0.869 | ⚠ holdout 1-source (amazon) |
| 4 | ngram_lstm | 0.9648 | 0.985 | contrastive robuste 2 sources |
| 5 | rnn_attention | 0.948 | 0.864 | focal |
| ⬇ | char_phonetic | 0.9276 | 0.707 | composite haut mais **sur-prédit** (prec 0.71) |

> **Tout le monde généralise « vers le haut »** (DBLP titres propres > descriptions bruitées). Mais lire la **precision** :
> ngram_cnn/lstm/bilstm gardent prec > 0.94 ; char_phonetic sur-prédit (prec 0.71). ngram_cnn = champion incontesté.

---

## §3 — LES 5 ARCS NARRATIFS TRANSVERSAUX (le cœur scientifique)

| # | Arc | Preuve (modèles) | Conclusion |
|---|-----|------------------|------------|
| **1** | **Vocabulaire** : char→ngram répare le collapse texte long | char_lstm (collapse amazon) → ngram_lstm (sauvé) · char_bilstm (re-collapse) → ngram_bilstm (0.80→0.88, DEPLOY) | le **grain du token** était le facteur limitant, pas la profondeur |
| **2** | **Architecture** : récurrence→attention globale répare aussi | char_transformer : **vocab char SANS collapse** amazon (contrastive 0.645, prec 0.58 ≠ 0.333) | l'attention globale voit toute la séquence → le char long redevient gérable |
| **3** | **Feature** : le phonétique est domaine-dépendant | char_phonetic : focal 0.9856 resto (top) MAIS prec<0.80 amazon (REVIEW) | une feature ne vaut que pour le domaine qui la justifie (noms ✓, produits ✗) |
| **4** | **Tuning** : décisif s'il tourne assez, inutile sinon | ngram_rnn (20-67 trials → répare collapse, +0.090) VS rnn_attention amazon (3 trials, TPE off → bce −0.120, reste REVIEW) | le tuning ≠ luxe : il faut **n_trials ≥ 8** (TPE) pour qu'il aide |
| **5** | **Piège `bce_focal` partagé** : casse focal/bce au tuning | tfidf, char_lstm, ngram_lstm, char_bilstm, ngram_bilstm, char_transformer, rnn_attention | étude Optuna `bce_focal` mutualisée → action récurrente : **scinder en 2** |

> **Synthèse des 3 leviers (MIT L1+L2)** : pour battre un collapse de record-linkage sur texte long, on peut agir sur le
> **vocabulaire** (arc 1), l'**architecture** (arc 2) ou la **feature** (arc 3) — mais chacun doit **matcher le domaine**.
> Les arcs 4-5 sont méthodologiques (qualité du tuning).

---

## §4 — CARTE DES COLLAPSES (composite trompeur : prec ≈ 0.33-0.42, score_gap < 0.05)

| Modèle | Dataset | Loss | Symptôme | Réparé par | Statut |
|--------|---------|------|----------|-----------|--------|
| char_lstm | amazon | contrastive | prec 0.50, sgap ~0.02 | vocab ngram (ngram_lstm) | structurel (vocab) |
| char_bilstm | amazon | contrastive | re-collapse prec 0.333 | vocab ngram (ngram_bilstm) | structurel (vocab) |
| rnn_attention | amazon | contrastive | prec 0.333, 392 FP, **ep 1** | — (HNM mining_start=10 jamais déclenché) | **non réparé** |
| ngram_rnn | restaurants | triplet | prec 0.421, 22 FP, ep 4 | **tuning** (margin 0.5→1.25 → 0.9646) | réparé (dynamique) |
| char_phonetic | restaurants | contrastive | prec 0.421, ep 2 | **tuning** (+0.122 → 0.958) | réparé (dynamique) |

> **Deux familles de collapse** : (a) **structurel** (vocab char sur texte long) → ne se répare PAS par le tuning, il faut
> changer le grain/l'archi ; (b) **dynamique** (marge/lr/convergence trop rapide) → se répare par le tuning (margin↑).
> **char_transformer ne collapse JAMAIS** (attention globale + capacité réduite C6). Le **Bootstrap CI ne détecte pas les
> collapses** (CI étroit sur valeur trompeuse) → seul le **score_gap** les révèle.

---

## §5 — EFFET DU TUNING (intra-domaine + holdout + qualité Optuna)

| Modèle | Tuning resto | Tuning amazon | Tuning holdout (G22) | n_trials amazon (TPE ?) |
|--------|--------------|---------------|----------------------|--------------------------|
| tfidf | non signif. | NEUTRE | NEUTRE | 22/30/20 ✓ |
| char_cnn | non signif. | **AIDE** (+0.034) | AIDE léger | 8/11/14 ✓ |
| ngram_cnn | non signif. | AMBIVALENT | **NUIT** (−0.030) | 13/27/26 ✓ |
| char_lstm | ambivalent | NUIT/NEUTRE | NEUTRE | 11/18/10 ✓ |
| ngram_lstm | AIDE | **AIDE** (+0.037) | NEUTRE | 17/23/20 ✓ |
| char_bilstm | AIDE | AIDE partiel | NEUTRE | **7**/7/9 ⚠ TPE off |
| ngram_bilstm | AIDE | AIDE partiel | NEUTRE | **5**/13/13 ⚠ TPE off |
| ngram_rnn | **AIDE décisif** | **AIDE fort** (+0.090) | NUIT léger | 20/27/28 ✓ |
| rnn_attention | AIDE léger | **ÉCHEC** (bce −0.120) | NEUTRE | **3**/6/9 🔴 TPE off |
| char_transformer | AIDE | AIDE | NEUTRE | 18/15/40 ✓ |
| char_phonetic | AIDE | NEUTRE | AIDE partiel | 60/80/80 ✓ |

> **Le tuning aide quand il tourne** (TPE actif ≥ 8 trials) : ngram_rnn, ngram_lstm, char_cnn, char_transformer, char_phonetic.
> **Il échoue/dégénère** sur 3 modèles dont l'étude amazon `bce_focal` a < 8 trials (char_bilstm, ngram_bilstm,
> rnn_attention) → **Random Search**, pas TPE. **Action prioritaire : relever les timeouts amazon** (n_trials ≥ 8 garanti).
> Côté **holdout, le tuning est majoritairement NEUTRE** : il sert l'intra-domaine, pas la généralisation. Piège récurrent :
> un **Δ_tuned gonflé** signale souvent une **source dégradée** (pas une meilleure généralisation) → lire le composite DBLP absolu.

---

## §6 — GÉNÉRALISATION CROSS-DOMAIN (holdout DBLP, 2 sources / 2 modes)

| Modèle | Verdict | best holdout | precision | robuste 2 sources ? |
|--------|---------|--------------|-----------|---------------------|
| ngram_cnn | **ROBUSTE** | 0.9880 contr | 0.962 | ✓ les 4 losses Δ+ 2 sources |
| ngram_bilstm | ROBUSTE | 0.9708 focal | 0.945 | partiel (focal Δ+) |
| char_transformer | ROBUSTE | 0.9671 focal | 0.869 | ⚠ 1 source (amazon) |
| ngram_lstm | ROBUSTE | 0.9648 contr | 0.985 | ✓ contrastive |
| rnn_attention | ROBUSTE | 0.948 focal | 0.864 | bce symétrique |
| char_cnn | **ASYMÉTRIQUE** | 0.9726 bce | 0.882 | amazon ✓ / restaurants − |
| char_bilstm | ROBUSTE (headroom) | 0.9474 focal | 0.800 | Δ gonflé (source amazon faible) |
| char_lstm | ROBUSTE-partiel | 0.9543 focal | 0.823 | bce/focal seulement |
| char_phonetic | composite✓/prec✗ | 0.9276 trip | **0.707** | sur-prédit (phonétique) |
| ngram_rnn | ROBUSTE | 0.9388 contr | 0.969 | focal Δ+ 2 sources |
| tfidf | ROBUSTE | 0.9635 contr | 0.955 | ✓ contrastive |

> **Tous DEPLOY/ROBUSTE en composite**, mais 3 nuances honnêtes : (1) **char_cnn asymétrique** (généralise depuis amazon,
> se spécialise depuis restaurants) ; (2) **char_phonetic sur-prédit** (prec 0.71, le phonétique bruite les titres) ;
> (3) **char_transformer 1-source** (restaurants absent du disque). Les **deltas positifs** sont normaux ici : le test DBLP
> (4448 paires équilibrées, titres propres) est plus *facile* à séparer que les sources bruitées — ce n'est pas une magie,
> c'est un effet de domaine, formulé tel quel dans les fiches.

---

## §7 — DÉCISION DE DÉPLOIEMENT CONSOLIDÉE

### Modèles DEPLOY sur les 3 datasets (polyvalents)
| Modèle | resto | amazon | dblp | Note |
|--------|-------|--------|------|------|
| **ngram_cnn** 🏆 | 🟢 | 🟢 (0.95) | 🟢 (0.988) | **champion polyvalent** : meilleur amazon ET dblp, robuste 2 sources |
| ngram_lstm | 🟢 | 🟢 (0.95) | 🟢 | champion amazon tuned |
| ngram_bilstm | 🟢 | 🟢 | 🟢 | solide partout |
| char_transformer | 🟢 | 🟢 | 🟢 | seul char polyvalent (attention globale) |
| char_cnn | 🟢 | 🟢 | 🟢* | dblp asymétrique (source amazon only) |
| tfidf | 🟢 | 🟢 | 🟢 | **baseline imbattable de simplicité** |

### Modèles à conditions
| Modèle | Restriction |
|--------|-------------|
| ngram_rnn | DEPLOY **uniquement tuné** (normal = collapse triplet / REVIEW) |
| char_lstm | amazon REVIEW (collapse contrastive) — resto/dblp OK |
| char_bilstm | amazon REVIEW — resto/dblp OK |
| rnn_attention | **amazon REVIEW non levé** (collapse + tuning dégénéré) — re-tuner d'abord |
| char_phonetic | amazon REVIEW (feature phonétique bruite) — excellent resto |

> **Recommandation production** : pour un déploiement **mono-modèle tous domaines**, **ngram_cnn** (meilleur amazon 0.95 +
> meilleur dblp 0.988 + resto solide, robuste 2 sources, tuning fiable). Pour une **baseline interprétable/légère**, **tfidf**.
> Pour le **texte court (noms)** spécifiquement, **char_phonetic** (focal 0.9856). **Loss de production dominante : focal**
> (best sur 6 modèles) puis triplet/contrastive selon dataset.

---

## §8 — MÉTHODOLOGIE & LIMITES HONNÊTES

- **composite ≠ objectif** : `composite` (0.4·AUC+0.4·F1+0.2·Recall) classe ; l'**objectif** (acc&prec>0.80) décide du
  déploiement réel. Plusieurs modèles ont composite ≥ 0.85 mais **precision < 0.80** (REVIEW) : char_phonetic/amazon,
  rnn_attention/amazon, char_lstm/amazon.
- **Test restaurants = 38 paires** : composites ≈ 1.0 **non significatifs** (CI large, SUSPECT) → décision via **K-fold
  6 folds** (ROBUST-B), pas via le point.
- **Le Bootstrap CI ne détecte pas les collapses** (CI étroit sur valeur trompeuse) → toujours croiser avec le **score_gap**.
- **Tuning dégénéré** sur 3 modèles (amazon `bce_focal` < 8 trials → Random Search) : char_bilstm, ngram_bilstm,
  rnn_attention → gains sous-estimés, à re-tuner avec timeouts relevés.
- **char_transformer holdout = 1 source** (amazon) : comparaison cross-source incomplète, à compléter.
- **Δ_tuned trompeurs** : un grand delta cross-domain en tuned reflète souvent une **source dégradée** par le tuning, pas
  une meilleure généralisation → lire le **composite DBLP absolu**.
- **Reproductibilité** : seed=42 partout, vocab sur df_train uniquement (zéro leakage), split records-avant-pairs,
  holdout DBLP jamais entraîné (évaluation pure, aucune époque d'apprentissage).

> **Conclusion générale.** Les 11 modèles couvrent 4 familles (CNN, RNN/LSTM, BiLSTM/attention, transformer) × 3 vocabulaires
> (char, ngram, text) × 1 feature spéciale (phonétique). Le projet **prouve expérimentalement** que sur le record linkage de
> texte long, le **n-gramme** (vocab) et l'**attention globale** (architecture) sont les leviers gagnants, que le **tuning
> n'aide que correctement budgété**, et que le **feature engineering doit matcher le domaine**. Champion polyvalent :
> **ngram_cnn**. Baseline imbattable de simplicité : **tfidf**.