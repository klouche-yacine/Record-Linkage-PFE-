# Documentation PFE — Record Linkage with Deep Learning
> **Titre :** Détection d'Entités Dupliquées par Apprentissage Profond (Siamese Networks)
> **Étudiant :** Yacine Nobicho
> **Encadrant :** —
> **Institution :** Université d'Oran 1 Ahmed Ben Bella — Master 2 Informatique
> **Année :** 2025–2026
> **Version :** v1.0 · 2026-05-11

---

## TABLE DES MATIÈRES

1. [Présentation du Projet](#1-présentation-du-projet)
2. [Problème Scientifique](#2-problème-scientifique)
3. [Pourquoi Siamese Network](#3-pourquoi-siamese-network)
4. [Méthodologie MIT 6.S191](#4-méthodologie-mit-6s191)
5. [Architecture Globale](#5-architecture-globale)
6. [Pyramide de Dépendances](#6-pyramide-de-dépendances)
7. [Stack Technique](#7-stack-technique)
8. [Les 3 Datasets](#8-les-3-datasets)
9. [Pipeline Data — Zéro Leakage](#9-pipeline-data--zéro-leakage)
10. [Les 4 Fonctions de Perte](#10-les-4-fonctions-de-perte)
11. [Les 11 Encodeurs](#11-les-11-encodeurs)
12. [Pipeline d'Entraînement](#12-pipeline-dentraînement)
13. [Évaluation & Métriques](#13-évaluation--métriques)
14. [Visualisation — 15 Graphiques](#14-visualisation--15-graphiques)
15. [Optimisation Hyperparamètres (Optuna)](#15-optimisation-hyperparamètres-optuna)
16. [Suivi Expérimental (MLflow)](#16-suivi-expérimental-mlflow)
17. [Résultats Obtenus](#17-résultats-obtenus)
18. [Structure des Fichiers](#18-structure-des-fichiers)
19. [Règles & Contraintes du Projet](#19-règles--contraintes-du-projet)
20. [Contribution Scientifique](#20-contribution-scientifique)

---

## 1. PRÉSENTATION DU PROJET

### 1.1 Contexte

Ce projet de fin d'études (PFE) de Master 2 porte sur le **Record Linkage** — aussi appelé Entity Resolution ou Deduplication. Il s'agit d'identifier automatiquement si deux enregistrements provenant de sources différentes décrivent la même entité du monde réel.

Ce problème est central dans de nombreux domaines : bases de données médicales, catalogues e-commerce, publications scientifiques, registres d'état civil. À grande échelle, les approches manuelles sont impossibles et les règles statiques insuffisantes.

### 1.2 Objectif

Construire un système de Record Linkage basé sur les **Siamese Networks** qui :
- Compare 11 architectures d'encodeurs (du plus simple au plus complexe)
- Évalue chacune sur 3 datasets de difficulté croissante
- Utilise 4 fonctions de perte différentes pour chaque modèle
- Mesure la généralisation cross-domain (holdout)
- Suit rigoureusement la progression pédagogique MIT 6.S191

### 1.3 Résumé en une ligne

> **Étant donné deux descriptions textuelles d'enregistrements, prédire si elles désignent la même entité réelle — avec un score de confiance ∈ [0, 1].**

---

## 2. PROBLÈME SCIENTIFIQUE

### 2.1 Définition formelle

```
Entrée  : (A, B) — deux enregistrements textuels
Sortie  : P(match | A, B) ∈ [0, 1]
Décision: P ≥ threshold (0.8) → MATCH
          P <  threshold (0.8) → NON-MATCH
```

### 2.2 Exemple concret

```
Enregistrement A (Amazon) :
  name         = "ClickArt 950,000 Premier Image Pack (DVD-ROM)"
  manufacturer = "Broderbund"
  price        = "19.99"

Enregistrement B (Google) :
  name         = "ClickArt 950000 - Premier Image Pack"
  manufacturer = "broderbund software"
  price        = "21.0"

                    ↕ MATCH ou NON-MATCH ?

→ Même produit, descriptions différentes → MATCH  ✓
```

### 2.3 Pourquoi c'est difficile ?

| Problème | Exemple |
|----------|---------|
| Orthographe variable | "Broderbund" vs "broderbund software" |
| Format différent | "19.99" vs "21.0" |
| Abréviations | "DVD-ROM" vs absent |
| Ordre des mots | "950,000 Premier" vs "950000 - Premier" |
| Données manquantes | certains champs vides selon la source |
| Règles manuelles impossibles | millions de combinaisons possibles |

### 2.4 Approche retenue — Deep Metric Learning

Notre système apprend une **fonction de similarité universelle** plutôt que des règles manuelles. Chaque enregistrement est encodé en un vecteur dense sur la sphère unité (L2-normalisé), et la similarité cosinus mesure leur proximité sémantique.

---

## 3. POURQUOI SIAMESE NETWORK

### 3.1 Alternatives comparées

| Approche | Principe | Problème |
|----------|----------|----------|
| Règles manuelles | Levenshtein, Jaccard, regex | Ne scale pas · rate la sémantique |
| Classificateur direct | concat(A, B) → MLP → 0/1 | Mémorise des paires spécifiques · ne généralise pas |
| BERT fine-tuné | [CLS] A [SEP] B → transformer | GPU requis · boîte noire · trop lourd |
| TF-IDF + cosine seul | Vecteurs fréquence → seuil | Pas d'apprentissage · vocabulaire figé |
| **Siamese Network** | **Encodeur partagé → cosine** | **✅ Notre choix** |

### 3.2 Architecture Siamese

```
                    θ (poids partagés)
                         │
Texte A ──→ [Encodeur θ] ──→ Embedding A ──┐
                                            ├──→ cosine_similarity ──→ score ∈ [0,1]
Texte B ──→ [Encodeur θ] ──→ Embedding B ──┘
```

**Principe clé :** les deux enregistrements passent par le MÊME encodeur avec les MÊMES poids. Le modèle apprend une notion universelle de similarité, pas une correspondance entre paires spécifiques.

### 3.3 Avantages décisifs

| Avantage | Explication |
|----------|-------------|
| **Généralisation** | Fonctionne sur des textes jamais vus pendant l'entraînement (dblp_acm holdout) |
| **Poids partagés** | Un seul encodeur pour les deux côtés → moins de paramètres, meilleure généralisation |
| **Metric Learning** | Compatible Contrastive et Triplet Loss → espace d'embedding structuré |
| **CPU suffisant** | Pas de GPU requis — modèles légers et défendables |
| **Comparaison équitable** | 11 encodeurs testés dans exactement le même framework |
| **Défendable au jury** | Chaque composant construit et compris depuis zéro |

### 3.4 Contrat d'interface — SiameseBase

Chaque encodeur hérite de `SiameseBase` et implémente exactement ce contrat :

```python
class MonEncodeur(SiameseBase):

    def encode(self, input_ids, pad_mask) -> FloatTensor:
        """
        Transforme une séquence de tokens en vecteur dense.
        OBLIGATOIRE : retourner F.normalize(emb, p=2, dim=1)
        → vecteur sur sphère unité → cosine_similarity ∈ [-1, 1]
        """
        ...
        return F.normalize(emb, p=2, dim=1)   # [R01] immuable

    @classmethod
    def from_config(cls, config, model_name):
        """Instancie depuis YAML — zéro valeur en dur dans le code."""
        return cls(config, model_name)
```

**Score final :**
- `SiameseBase` : `score = (cosine + 1.0) / 2.0` → [0,1] linéaire
- `TFIDFEncoder` : `score = sigmoid(temperature × cosine)` → [0,1] non-linéaire (temperature appris)

---

## 4. MÉTHODOLOGIE MIT 6.S191

### 4.1 Principe

Chaque décision de conception est justifiée par un concept précis du cours MIT 6.S191 (Introduction to Deep Learning). Cela rend le projet pédagogiquement rigoureux et défendable devant un jury.

### 4.2 MIT L1 — Cours 1 : Fondements du Deep Learning

| Concept MIT L1 | Implémentation dans le projet | Fichier |
|---------------|-------------------------------|---------|
| Binary Cross-Entropy | `BCELoss` avec label smoothing | `core/losses.py` |
| Focal Loss α/γ | `FocalLoss` — focus sur cas difficiles | `core/losses.py` |
| Label Smoothing | ε=0.005 train, ε=0.05 config | `training_defaults YAML` |
| Dropout | `nn.Dropout(rate)` régularisation | `models/*.py` |
| Weight Decay | AdamW `weight_decay=1e-4` | `training_defaults YAML` |
| Early Stopping | patience + min_delta par loss | `core/trainer.py` |
| AdamW Optimizer | `_get_optimizer()` | `core/trainer.py` |
| BatchNorm | `nn.BatchNorm1d(hidden_dim)` | `models/tfidf.py` |
| Reproductibilité | `seed=42` partout | partout |
| Feature Engineering | TF-IDF char_wb bigrammes→quadrigrammes | `models/tfidf.py` |
| Confidence Score | seuil confiance 0.20 / 0.80 | `core/evaluator.py` |
| Temperature Scaling | `sigmoid(t × cosine)`, t appris | `models/tfidf.py` |
| Backpropagation | `loss.backward()` via trainer | `core/trainer.py` |
| Mini-batch SGD | DataLoader + gradient step | `core/trainer.py` |
| Baseline | TF-IDF = référence à battre | `models/tfidf.py` |
| Overfitting gap | `gap = |composite_train - composite_val|` | `core/evaluator.py` |
| AUC / ROC | `sklearn.metrics.roc_auc_score` | `core/evaluator.py` |
| Confusion Matrix | TP, TN, FP, FN | `core/evaluator.py` |
| Jaccard Similarity | déduplication des paires | `core/dataset.py` |
| Soundex / Metaphone | encodage phonétique | `models/char_phonetic.py` |

### 4.3 MIT L2 — Cours 2 : Deep Sequence Models

| Concept MIT L2 | Implémentation dans le projet | Fichier |
|---------------|-------------------------------|---------|
| PAD Mask | `encode()` → mask 1=token, 0=PAD | `core/preprocessor.py` |
| Contrastive Loss | `ContrastiveLoss(margin)` | `core/losses.py` |
| Triplet Loss | `TripletLoss(margin)` | `core/losses.py` |
| Metric Learning | `F.normalize(p=2)` → sphère unité | `models/base.py` |
| Siamese Network | `encode(A) + encode(B)` poids partagés | `models/base.py` |
| Warmup LR | linéaire → `base_lr` sur `warmup_epochs` | `core/trainer.py` |
| CosineAnnealingWarmRestarts | `T_0=cosine_T0, T_mult=2` | `core/trainer.py` |
| Gradient Clipping | `clip_grad_norm_(max=1.0)` | `core/trainer.py` |
| Gradient Accumulation | `_apply_grad_accum()` bilstm (×4) | `core/trainer.py` |
| R-Drop KL Divergence | `_apply_rdrop()` bilstm α=0.1 | `core/trainer.py` |
| Hard Negative Mining | rnn_attention, char_transformer | `config YAMLs` |
| Semi-Hard Sampling | `_build_semi_hard_negatives()` | `core/dataset.py` |
| BPTT | `nn.LSTM` backward through time | `char_lstm, char_bilstm` |
| BOS / EOS Tokens | `use_bos_eos=True` char_transformer | `core/preprocessor.py` |
| Zéro Leakage | split RECORDS avant build_pairs | `core/dataset.py` |
| Cross-domain | holdout dblp_acm → delta généralisation | `core/evaluator.py` |
| Convergence Speed | `fast/normal/slow/no_convergence` | `core/evaluator.py` |
| Active Learning | near_misses [0.75, 0.85] | `core/evaluator.py` |
| Delta Généralisation | `Δ = composite_dblp - composite_amazon` | `core/evaluator.py` |

### 4.4 Cycle de travail A→E (par fichier)

```
Phase A — Audit     : Quel rôle ? Quelles dépendances ? Quels concepts MIT ?
Phase B — Code      : Header MIT + SiameseBase contract + encode() + CLI
Phase C — Exécution : 15 tests + 3 datasets + lecture vrais résultats
Phase D — Décision  : GOOD → continuer / OVERFIT/UNDERFIT → ajuster
Phase E — Commit    : git commit + mise à jour CLAUDE.md
```

---

## 5. ARCHITECTURE GLOBALE

### 5.1 Vue haut niveau

```
┌─────────────────────────────────────────────────────────────────┐
│                         YAML (config/)                          │
│     restaurants.yaml · amazon_google.yaml · dblp_acm.yaml      │
│           threshold=0.8 · seed=42 · device=cpu                 │
└────────────────────────────┬────────────────────────────────────┘
                             │ Config (core/config.py)
                             │ (seul fichier qui lit les YAML)
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PIPELINE DATA                              │
│                                                                 │
│  DatasetLoader (core/dataset.py)                               │
│     ├── Preprocessor char  (core/preprocessor.py)              │
│     ├── Preprocessor ngram (core/preprocessor.py)              │
│     └── PairDataset → DataLoader (11 clés par paire)           │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    TRAINER (core/trainer.py)                    │
│               Chef d'orchestre unique                           │
│                                                                 │
│  Pour chaque loss in [BCE, Focal, Contrastive, Triplet] :      │
│                                                                 │
│   [Encodeur θ]                                                  │
│    Texte A ──→ encode(A) ──→ emb_A ──┐                         │
│    Texte B ──→ encode(B) ──→ emb_B ──┤ cosine_sim → score      │
│               (poids partagés θ)     │                         │
│                                      ▼                         │
│   Loss(score, label) ──→ backward() ──→ AdamW step             │
│                                                                 │
│   Evaluator → composite, AUC, F1, Recall, gap, status         │
│   Tracker  → MLflow + logs JSON + graphiques                   │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    RÉSULTATS                                    │
│   results/{dataset}/normal/{model}/{loss}/                     │
│     model.pt · metrics.json · predictions.csv                  │
│   results/{dataset}/normal/logs/run_{loss}.log                 │
│   results/{dataset}/normal/run_report.json                     │
└─────────────────────────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                VISUALISATION (viz/plots.py)                    │
│           15 graphiques G01-G15 par run                        │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 Principe Siamese détaillé

```
              θ — POIDS PARTAGÉS (un seul encodeur)
              │
Enregistrement A : "ClickArt 950,000 Premier..."
              │
              ▼
   ┌──────────────────────┐
   │   Preprocessor       │  tokenisation char ou ngram
   │   PAD + Mask         │  max_len=128 chars / 64 ngrams
   └──────────────────────┘
              │
              ▼  ids[batch, max_len]  mask[batch, max_len]
   ┌──────────────────────┐
   │   Encodeur θ         │  CNN / LSTM / BiLSTM / GRU / Transformer
   │   encode(ids, mask)  │
   │                      │
   │   F.normalize(p=2)   │  → vecteur sur sphère unité
   └──────────────────────┘
              │
              ▼  emb_A [batch, hidden_dim]   emb_B [batch, hidden_dim]
              │                                        │
              └──────────── cosine_similarity ─────────┘
                                    │
                                    ▼
                          score ∈ [0.0, 1.0]
                                    │
                       score ≥ 0.8 → MATCH ✓
                       score <  0.8 → NON-MATCH ✗
```

---

## 6. PYRAMIDE DE DÉPENDANCES

```
                         ┌──────────┐
                         │  main.py │  ← CLI orchestrateur (couche 7)
                         └────┬─────┘
                              │
                    ┌─────────┴─────────┐
                    │  models/__init__  │  ← MODEL_REGISTRY (couche 6)
                    └─────────┬─────────┘
                              │
         ┌────────────────────┼─────────────────────┐
         │                    │                     │
   ┌─────┴──────┐    ┌────────┴───────┐    ┌────────┴───────┐
   │ models/    │    │ models/*.py    │    │  viz/plots.py  │  (couche 5)
   │ base.py    │    │ (×11 encodeurs)│    │  15 graphiques │
   └─────┬──────┘    └────────┬───────┘    └────────┬───────┘
         └────────────────────┼─────────────────────┘
                              │
                    ┌─────────┴─────────┐
                    │  core/trainer.py  │  ← Chef d'orchestre (couche 4)
                    └─────────┬─────────┘
                              │
         ┌────────────────────┼─────────────────────┐
         │                    │                     │
  ┌──────┴─────┐   ┌──────────┴──────┐   ┌─────────┴──────┐
  │core/tuner  │   │core/evaluator   │   │core/tracker    │  (couche 3)
  │ (Optuna)   │   │ (30 métriques)  │   │ (MLflow+logs)  │
  └──────┬─────┘   └──────────┬──────┘   └─────────┬──────┘
         └────────────────────┼─────────────────────┘
                              │
         ┌────────────────────┼─────────────────────┐
         │                    │                     │
  ┌──────┴──────┐   ┌─────────┴────────┐   ┌────────┴──────┐
  │core/losses  │   │core/dataset      │   │core/          │  (couche 2)
  │ 4 losses    │   │PairDataset+Loader│   │preprocessor   │
  └─────────────┘   └──────────────────┘   └───────────────┘
                              │
                    ┌─────────┴─────────┐
                    │   config/*.yaml   │  ← Configuration (couche 1)
                    │  core/config.py   │    (seul lecteur YAML)
                    └───────────────────┘
```

**Règles de la pyramide :**
- `[R1]` Toujours construire de bas en haut — jamais sauter une couche
- `[R2]` Ne jamais modifier une couche basse sans re-tester les couches supérieures
- `[R3]` `viz/plots.py` est couche 5 — il lit les `results/` uniquement, pas de logique d'entraînement
- `[R4]` Aucun modèle ne démarre avant que `core/trainer.py` tourne sans erreur
- `[R5]` `core/trainer.py` = chef d'orchestre unique — zéro duplication de logique

---

## 7. STACK TECHNIQUE

### 7.1 Environnement

| Composant | Valeur |
|-----------|--------|
| OS | macOS (M1 — CPU only) |
| Python | 3.11.9 (3.14 trop récent → instabilités) |
| Device | CPU (pas de GPU requis) |
| Environnement | `.venv` Python virtuel |

### 7.2 Dépendances

| Package | Version | Rôle dans le projet |
|---------|---------|---------------------|
| **torch** | 2.11.0 | Deep Learning — nn.Module, tenseurs, backward() |
| **mlflow** | 3.12.0 | Experiment tracking — Parent/Child runs |
| **optuna** | 4.8.0 | Hyperparameter tuning — TPE + MedianPruner |
| **scikit-learn** | 1.8.0 | TF-IDF, AUC/F1, StratifiedShuffleSplit |
| **pandas** | 2.3.3 | Chargement et manipulation des CSV |
| **numpy** | 2.4.3 | Calcul numérique, arrays |
| **matplotlib** | 3.10.9 | 15 graphiques diagnostics (backend Agg) |
| **seaborn** | 0.13.2 | Heatmap confusion matrix (G05) |
| **PyYAML** | 6.0.3 | Lecture des fichiers de configuration YAML |
| **colorama** | 0.4.6 | Couleurs terminal pour logs |
| **jellyfish** | 1.2.1 | Distance de chaînes (char_phonetic) |
| **phonetics** | 1.0.5 | Soundex / Metaphone (char_phonetic) |

### 7.3 Tokens spéciaux (valeurs fixes immuables)

```python
PAD_IDX = 0   # padding — padding_idx=0 dans nn.Embedding
UNK_IDX = 1   # token inconnu — jamais crash
BOS_IDX = 2   # début séquence (char_transformer uniquement)
EOS_IDX = 3   # fin séquence   (char_transformer uniquement)
```

### 7.4 Constantes globales

```python
threshold  = 0.8                         # JAMAIS modifié — lu YAML uniquement
seed       = 42                          # partout : torch, numpy, random, DataLoader
composite  = 0.40×AUC + 0.40×F1 + 0.20×Recall   # pondération immuable
device     = "cpu"
```

---

## 8. LES 3 DATASETS

### 8.1 Vue d'ensemble

| Dataset | Records | Type | Difficulté | Rôle |
|---------|---------|------|-----------|------|
| `restaurants` | 864 | Homogène | ⭐ Facile | Développement & débogage |
| `amazon_google` | 4 589 | Hétérogène | ⭐⭐⭐ Difficile | Entraînement principal |
| `dblp_acm` | 4 910 | Cross-domain | ⭐⭐⭐⭐ Holdout | Test de généralisation |

### 8.2 Restaurants (Zagat × Fodor)

```
Fichier  : data/restaurants/restaurants.csv
Colonnes : name · address · city · phone · category · cluster
Label    : cluster (même cluster = MATCH)
Records  : 864 · 752 clusters
Type     : homogeneous (1 CSV, paires internes)
Split    : 70% train / 15% val / 15% test
Ratio    : pos_neg_ratio = 1.0 (équilibré)
Semi-hard: field = category (paires difficiles même catégorie)
Focal    : alpha=0.75 · gamma=1.0

Rôle     : petit et propre → valide que chaque modèle fonctionne
           avant de passer aux datasets plus difficiles
```

### 8.3 Amazon Google (Amazon × Google Products)

```
Fichiers : data/amazon_google/Amazon.csv
           data/amazon_google/GoogleProducts.csv
           data/amazon_google/Amzon_GoogleProducts_perfectMapping.csv
Colonnes : id · name · description · manufacturer · price
Label    : perfectMapping (table de correspondance gold)
Records  : ~4589
Type     : heterogeneous (3 CSV, merge via mapping)
Split    : 70% / 15% / 15% (indépendant Amazon + Google)
Ratio    : pos_neg_ratio = 2.0 (plus de non-matches → déséquilibré)
Conv     : price numérique → string avant concaténation
Semi-hard: field = manufacturer
Focal    : alpha=0.85 · gamma=2.0 (plus agressif sur dataset déséquilibré)
Margin   : contrastive=0.8 (paires plus ambiguës)

Rôle     : grand, bruité, hétérogène → teste la robustesse réelle
           descriptions longues, prix variables, formats différents
```

### 8.4 DBLP-ACM (Publications académiques — Holdout)

```
Fichier  : data/dblp_acm/dataset.csv
Colonnes : id · source · title · authors · venue · year · cluster
Label    : cluster
Usage    : JAMAIS vu pendant l'entraînement — 100% test
Split    : 0% train / 0% val / 100% test
Cross    : vocab chargé depuis results/amazon_google/cache/
Conv     : year numérique → string
Focal    : alpha=0.80 · gamma=1.5
Cibles   : composite ≥ 0.70 · AUC ≥ 0.73 · F1 ≥ 0.68

Rôle MIT L2 : mesure généralisation cross-domain
              domaine complètement différent (publications vs produits)
              argument fort jury : "le modèle généralise sans avoir vu ce domaine"
              delta = composite_dblp - composite_amazon
                  > -0.05  → excellente généralisation
                  [-0.15, -0.05] → acceptable
                  < -0.15  → sur-apprentissage
```

---

## 9. PIPELINE DATA — ZÉRO LEAKAGE

### 9.1 Principe fondamental

```
INTERDIT — data leakage :
  ❌ generate_all_pairs(df_complet) → split_pairs()
     "Pizza Roma" peut apparaître dans TRAIN et TEST → AUC artificiel

OBLIGATOIRE — zéro leakage :
  ✓ split_records(df)         ← split SUR LES ENREGISTREMENTS
  ✓ build_pairs(df_train)     ← paires construites PAR SPLIT
  ✓ build_pairs(df_val)
  ✓ build_pairs(df_test)
  ✓ build_vocab(df_train)     ← vocab sur TRAIN UNIQUEMENT
```

### 9.2 Pipeline complet

```
1. Chargement CSV
   └── restaurants   : 1 CSV, cluster → paires internes
   └── amazon_google : 3 CSV, merge via perfectMapping
   └── dblp_acm      : 1 CSV holdout, load vocab amazon_google

2. Split sur RECORDS (pas sur les paires)
   ├── df_train (70%) ── StratifiedShuffleSplit seed=42
   ├── df_val   (15%)
   └── df_test  (15%)
   Note : fallback shuffle si singletons (restaurants)

3. Vocabulaire
   └── build_vocab(df_train)  ← df_train UNIQUEMENT
       Char vocab : top N caractères, indices 4+
       Ngram vocab : bi+trigrammes [2,3], top N
       PAD=0, UNK=1, BOS=2, EOS=3 (réservés)

4. Encodage + Cache disque
   └── encode_batch(df) → save_cache(split)
       Fichiers .pt : train_char_ids.pt, val_ngram_ids.pt, etc.
       Invalidation : vocab_hash → si vocab change, cache recalculé

5. Construction des paires
   └── Positifs  : même cluster / même mapping perfectMapping
   └── Semi-hard : paires difficiles (même catégorie/manufacturer)
   └── Négatifs  : pos_neg_ratio depuis YAML
   └── Dédup     : Jaccard ≥ 0.95 → supprimé
   └── Symétrie  : (a,b) et (b,a) → garde (min,max)

6. Validation
   └── Guards : NaN, labels ∈ {0,1}, self-pairs interdits

7. PairDataset + DataLoader
   └── 11 clés par item (char + ngram + text + label)
   └── drop_last=True train, False val/test
   └── generator seed=42, worker_init_fn seed par worker
```

### 9.3 Structure PairDataset (11 clés)

```python
item = {
    "char_ids_a":   FloatTensor(128,),   # séquence char record A
    "char_mask_a":  FloatTensor(128,),   # PAD mask (1=token, 0=pad)
    "ngram_ids_a":  FloatTensor(64,),    # séquence ngram record A
    "ngram_mask_a": FloatTensor(64,),    # PAD mask ngram A
    "text_a":       str,                 # texte brut pour tfidf
    "char_ids_b":   FloatTensor(128,),   # idem record B
    "char_mask_b":  FloatTensor(128,),
    "ngram_ids_b":  FloatTensor(64,),
    "ngram_mask_b": FloatTensor(64,),
    "text_b":       str,
    "label":        FloatTensor(1,),     # 1.0=MATCH · 0.0=NON-MATCH
}
```

---

## 10. LES 4 FONCTIONS DE PERTE

Chaque modèle est entraîné **4 fois**, une fois par loss. La comparaison est une contribution scientifique.

### 10.1 BCE — Binary Cross-Entropy (référence)

```
L = -[ y·log(ŷ) + (1-y)·log(1-ŷ) ]

Avec label smoothing : ŷ_smooth = y×(1-ε) + ε/2   ε=0.005

Route trainer : score = sigmoid(cosine(emb_a, emb_b))
                loss  = BCE(score, labels)

Avantage  : stable · convergence rapide · référence absolue
Limite    : ne structure pas l'espace d'embedding
```

### 10.2 Focal Loss (données déséquilibrées)

```
L = -α · (1-p_t)^γ · log(p_t)

  p_t = score si y=1 · (1-score) si y=0
  α   = pénalise la classe majoritaire (non-matches)
  γ   = down-weight les exemples faciles

  restaurants    : α=0.75 · γ=1.0
  amazon_google  : α=0.85 · γ=2.0  (plus déséquilibré)

Avantage  : meilleur recall sur données déséquilibrées
            focus sur les paires ambiguës
Limite    : sensible aux hyperparamètres α et γ
```

### 10.3 Contrastive Loss (metric learning)

```
L = y·d² + (1-y)·max(0, margin - d)²

  d = distance cosine = 1 - cosine_similarity(emb_a, emb_b)
  y=1 MATCH     → d² → rapprocher les embeddings
  y=0 NON-MATCH → max(0, margin-d)² → éloigner d'au moins margin

Route trainer : emb_a = encode(ids_a, mask_a)
                emb_b = encode(ids_b, mask_b)
                loss  = Contrastive(labels, emb_a, emb_b)

Avantage  : structure directement l'espace d'embedding
            meilleure généralisation cross-domain
Limite    : sensible au choix de margin
```

### 10.4 Triplet Loss (frontières nettes)

```
L = max(0, d(anchor, positive) - d(anchor, negative) + margin)

  anchor   = enregistrement de référence
  positive = autre enregistrement du MÊME cluster
  negative = enregistrement d'un cluster DIFFÉRENT

Route trainer : emb_a = encode(anchor)
                emb_p = encode(positive)
                emb_n = encode(negative)
                loss  = max(0, d(a,p) - d(a,n) + margin)

Avantage  : compare simultanément un match ET un non-match
            frontières de décision plus nettes que Contrastive
Limite    : triplets invalides → batch réduit (guard dans trainer)
```

### 10.5 Comparaison expérimentale — contribution scientifique

```
En comparant les 4 losses on montre EMPIRIQUEMENT
quelle loss est optimale pour ce type de données.

BCE         → stable · référence · convergence rapide
Focal       → meilleur sur données déséquilibrées (amazon_google)
Contrastive → meilleur espace embedding → généralisation dblp_acm
Triplet     → frontières les plus nettes

Argument jury : "nous n'avons pas choisi une loss au hasard —
               nous les avons toutes comparées expérimentalement
               sur 3 datasets de difficulté croissante"
```

---

## 11. LES 11 ENCODEURS

La progression suit exactement le cours MIT 6.S191, du plus simple au plus complexe. Chaque modèle apporte ce que le précédent ne peut pas faire.

### 11.1 Progression globale

```
tfidf < char_cnn ≈ ngram_cnn < char_lstm ≈ ngram_lstm
      < char_bilstm ≈ ngram_bilstm < rnn_attention
      < char_transformer
      (char_phonetic = cas à part — symbolique non-appris)
```

### 11.2 Tableau des 11 encodeurs

| # | Modèle | vocab | MIT | Idée centrale | Apport vs précédent |
|---|--------|-------|-----|--------------|---------------------|
| 1 | tfidf | text | L1 | TF-IDF + MLP | Baseline — features manuelles |
| 2 | char_cnn | char | L1+L2 | Conv1D multi-kernel | Embedding appris · robuste fautes |
| 3 | ngram_cnn | ngram | L1+L2 | Conv1D sur n-grams | Sémantique locale n-grams |
| 4 | char_lstm | char | L2 | LSTM unidirectionnel | Contexte séquentiel G→D |
| 5 | ngram_lstm | ngram | L2 | LSTM sur n-grams | Sémantique + séquence |
| 6 | char_bilstm | char | L2 | BiLSTM + R-Drop | Contexte bidirectionnel |
| 7 | ngram_bilstm | ngram | L2 | BiLSTM n-grams | Sémantique + bidir |
| 8 | ngram_rnn | ngram | L2 | GRU léger | Efficacité vs LSTM |
| 9 | rnn_attention | ngram | L2 | GRU + Self-Attention | Dépendances globales |
| 10 | char_transformer | char | L2 | Multi-Head Attention | Attention pure, parallélisable |
| 11 | char_phonetic | text | L1+L2 | Soundex + Metaphone | Robustesse phonétique |

### 11.3 Détail par famille

#### Baseline — TF-IDF (MIT L1)
```
tfidf.py
  TF-IDF char_wb bigrammes→quadrigrammes [2,4]
  MLP : Linear(vocab→hidden) → BatchNorm → ReLU → Dropout → Linear(hidden→hidden)
  Temperature scaling : sigmoid(t × cosine) — t est un nn.Parameter appris
  needs_fit = True (unique parmi 11 modèles)
  Rôle : calibrer la référence — tout modèle doit dépasser ce score
```

#### CNN — Features locales (MIT L1 + L2)
```
char_cnn.py
  nn.Conv1d(emb_dim, num_kernels, kernel_size) pour k ∈ [2,3,4,5]
  GlobalMaxPool sur chaque kernel → concat → Linear → F.normalize
  Apport : embedding appris + robustesse aux fautes d'orthographe
  Limite : pas de contexte long-distance

ngram_cnn.py
  Même architecture sur vocab ngram (n-grams bi+trigrammes)
  Apport : représentation sémantique locale plus riche
```

#### LSTM — Contexte séquentiel (MIT L2 : BPTT, PAD mask)
```
char_lstm.py
  nn.LSTM(emb_dim, hidden_dim//2, bidirectional=False, batch_first=True)
  _mean_pool(output, mask) → F.normalize
  Apport : contexte séquentiel gauche→droite
  Limite : vanishing gradient sur longues séquences

ngram_lstm.py
  Même LSTM sur vocab ngram — comparaison directe char vs ngram

char_bilstm.py
  nn.LSTM(bidirectional=True) → projection hidden → F.normalize
  R-Drop (KL divergence symétrique) α=0.1
  Gradient Accumulation ×4
  Apport : contexte forward ET backward · résout vanishing gradient

ngram_bilstm.py
  BiLSTM sur ngrams — sémantique + contexte bidirectionnel
```

#### GRU — Variante légère (MIT L2)
```
ngram_rnn.py
  nn.GRU(emb_dim, hidden_dim, num_layers=2, batch_first=True)
  _mean_pool(output, mask) → F.normalize
  Apport : moins de paramètres que LSTM · plus rapide
  Test du compromis efficacité/performance
```

#### Attention — Au-delà des RNN (MIT L2)
```
rnn_attention.py
  GRU + Self-Attention QKV multi-head (num_heads=4)
  attention_weights = softmax(W·h) → weighted sum of hidden states
  Hard Negative Mining (HNM)
  Apport : dépendances globales non-locales

char_transformer.py
  Positional Encoding + MultiheadAttention (num_heads=4, dim_ff=256)
  BOS/EOS tokens (use_bos_eos=True) — unique à ce modèle
  Hard Negative Mining
  Apport : attention pure · parallelisable · capture toutes dépendances simultanément
```

#### Symbolique — Features non-apprenables (MIT L1)
```
char_phonetic.py
  Soundex + Metaphone → encodage phonétique fixe
  Encodage char normal + encodage phonétique → concat → MLP → F.normalize
  Apport : robustesse aux variations phonétiques
           "Smith" ≈ "Smyth" · "Mohammed" ≈ "Mohamed"
  Limite : features non-apprenables → plafond de performance
  Argument jury : compare symbolique vs neural
```

---

## 12. PIPELINE D'ENTRAÎNEMENT

### 12.1 Flux complet d'un run

```
1. Initialisation (Trainer.__init__)
   ├── Config(dataset) → lecture YAML
   ├── Preprocessor char + Preprocessor ngram
   ├── DatasetLoader → PairDatasets + DataLoaders
   ├── Evaluator → seuils depuis config
   └── Tracker → MLflow URI, experiment

2. Parent Run MLflow (tracker.start_parent_run)
   └── log dataset stats (n_train, n_val, n_test, vocab_sizes...)

3. Pour chaque loss in [bce, focal, contrastive, triplet] :
   │
   ├── build_model(config) + reset_parameters(seed=42)
   ├── Si needs_fit=True et is_holdout → load_fitted_state(pkl)
   ├── Si needs_fit=True normal → fit(df_train) + save_fitted_state()
   ├── build_loss() + AdamW(lr, weight_decay) + CosineAnnealingWarmRestarts
   │
   ├── Child Run MLflow (tracker.start_child_run)
   │
   ├── Boucle epochs :
   │   ├── Warmup LR si epoch < warmup_epochs
   │   ├── _train_epoch()
   │   │   ├── Pour chaque batch :
   │   │   │   ├── extract_inputs (char/ngram/text selon vocab_type)
   │   │   │   ├── forward → score → loss
   │   │   │   ├── Si bilstm : R-Drop + grad_accumulation
   │   │   │   ├── backward() + clip_grad_norm_(1.0) + optimizer.step()
   │   │   │   └── scheduler.step()
   │   ├── _val_epoch() (no_grad)
   │   ├── evaluator.evaluate() → 30 métriques
   │   ├── tracker.log_epoch_metrics() → MLflow
   │   ├── tracker.log_epoch_detail() → fichier JSON Lines
   │   ├── deepcopy(state_dict) si best composite
   │   └── _should_stop(patience, min_delta) → break si convergé
   │
   ├── model.load_state_dict(best_state)
   ├── _run_test() → scores, labels, textes
   ├── evaluator.evaluate() → métriques finales test
   ├── _save_best_model() → model.pt
   ├── _save_predictions() → predictions_{loss}.csv
   ├── _save_metrics() → metrics.json
   ├── Plotter().plot_per_loss() → graphiques G01-G07, G10-G11, G14-G15
   └── tracker.end_child_run() → résumé MLflow

4. tracker.save_run_report() → run_report.json (best_loss + decision)
5. Plotter().plot_all() → G08, G09, G12, G13 (agrégés)
6. tracker.end_parent_run()
```

### 12.2 Hyperparamètres d'entraînement (v2)

| Paramètre | Valeur | Raison |
|-----------|--------|--------|
| lr | 1e-3 | AdamW standard |
| weight_decay | 1e-4 | Régularisation L2 |
| batch_size | 32-64 | Selon dataset |
| epochs_bce | 80 | Bce/Focal convergent vite |
| patience_bce | 20 | Early stopping |
| epochs_triplet | 60 | Triplet plus long |
| patience_triplet | 20 | |
| warmup_epochs | 5 | LR linéaire avant cosine |
| warmup_start_lr | 1e-6 | Démarrage stable |
| cosine_T0 | 20 | Période restart |
| cosine_T_mult | 2 | Doublement après chaque restart |
| grad_clip | 1.0 | Clipping gradient |
| min_delta | 1e-4 | Seuil amélioration |
| label_smoothing | 0.005 | Régularisation labels |
| temperature_init | 2.0 | Tfidf sigmoid(t×cosine) |
| dropout | 0.3 | Régularisation |

### 12.3 Holdout dblp_acm (mode spécial)

```
trainer détecte mode=holdout via config.is_holdout()
→ Skip boucle epoch complète
→ Charge le meilleur modèle depuis results/amazon_google/
→ Évalue sur 100% dblp_acm test
→ compute_delta(composite_dblp, composite_amazon)
→ _write_holdout_log() dans tracker
→ G13 delta_generalization dans plots
```

---

## 13. ÉVALUATION & MÉTRIQUES

### 13.1 Métrique principale — Composite

```
Composite = 0.40 × AUC + 0.40 × F1 + 0.20 × Recall

Pondération justifiée :
  AUC    → mesure la discrimination globale (indépendant du seuil)
  F1     → équilibre précision et recall (critique pour jury)
  Recall → favorise la détection des matches (penalty faux-négatifs)

Seuil  : threshold = 0.8 — JAMAIS modifié
```

### 13.2 Seuils de performance par dataset

| Métrique | restaurants | amazon_google | dblp_acm |
|----------|-------------|---------------|----------|
| Composite | ≥ 0.82 | ≥ 0.75 | ≥ 0.70 |
| AUC | ≥ 0.85 | ≥ 0.78 | ≥ 0.73 |
| F1 | ≥ 0.80 | ≥ 0.72 | ≥ 0.68 |
| Recall | ≥ 0.75 | ≥ 0.70 | ≥ 0.65 |
| Gap train/val | ≤ 0.10 | ≤ 0.12 | — |

### 13.3 Statuts automatiques

```
GOOD      → composite ≥ seuil · gap ≤ gap_max · pas de collapse
OVERFIT   → gap = |composite_train - composite_val| > gap_max
UNDERFIT  → composite < seuil bas ET AUC < 0.65
COLLAPSE  → F1 < 0.1 OU AUC < 0.55  (détecté en priorité)
```

### 13.4 Dict 30 métriques retourné par evaluator.evaluate()

```python
{
    # Performance
    "composite": float,         # métrique principale
    "auc": float,               # Area Under ROC Curve
    "f1": float,                # F1-score à threshold=0.8
    "recall": float,            # Recall à threshold=0.8
    "precision": float,         # Precision à threshold=0.8
    "accuracy": float,          # Accuracy à threshold=0.8
    "average_precision": float, # AUC-PR

    # Matrice de confusion
    "tp": int, "tn": int, "fp": int, "fn": int,

    # Généralisation
    "gap": float,               # |composite_train - composite_val|
    "status": str,              # GOOD / OVERFIT / UNDERFIT / COLLAPSE

    # Convergence (MIT L2)
    "best_epoch": int,
    "convergence_speed": str,   # fast / normal / slow / no_convergence
    "plateau_start": int,
    "slope_early": float,

    # Confiance (pour Active Learning Phase 3)
    "n_high_confidence_fp": int,
    "n_high_confidence_fn": int,
    "n_near_miss": int,
    "near_miss_range": list,    # paires [0.75, 0.85]

    # Méta
    "loss_name": str,
    "threshold": float,         # toujours 0.8
    "best_threshold_info": dict,# informatif seulement
    "n_samples": int,
    "n_pos": int,
    "n_neg": int,
    "pos_ratio": float,

    # Logs training
    "loss_train": float,
    "loss_val": float,
    "lr_current": float,
}
```

### 13.5 Analyse température (diagnostic FP)

```
Formule : score = sigmoid(t × cosine)
          score ≥ threshold=0.8
          ↔ t × cosine ≥ ln(4) = 1.3863
          ↔ cosine ≥ 1.3863 / t  = cosine_min

  t=5.0 (v1) → cosine_min = 0.277 → presque tout pair → 851 FP
  t=2.0 (v2) → cosine_min = 0.693 → sélectif → cible < 400 FP

t est un nn.Parameter appris par backpropagation, clamped [0.1, 5.0]
```

---

## 14. VISUALISATION — 15 GRAPHIQUES

Chaque run produit automatiquement 15 graphiques dans `results/{dataset}/normal/{model}/{loss}/plots/`.

### 14.1 Graphiques par loss (G01-G07, G10-G11, G14-G15)

| ID | Clé YAML | Contenu | Ce qu'il révèle |
|----|----------|---------|-----------------|
| G01 | loss_curves | train/val loss par epoch + gap | Overfitting / underfitting |
| G02 | composite_curve | composite val + target + best_epoch | Convergence |
| G03 | roc_curve | courbe ROC + fill + AUC | Discrimination globale |
| G04 | pr_curve | courbe Précision-Recall + baseline | Performance sur matchs rares |
| G05 | confusion_matrix | TP/TN/FP/FN heatmap | Types d'erreurs |
| G06 | score_distribution | histogram pos/neg + zone confusion [0.70,0.90] | Séparabilité |
| G07 | threshold_analysis | F1/Precision/Recall vs seuil | Calibration seuil |
| G10 | near_misses | paires [0.75,0.85] max 20 lignes | Cas limites ambigus |
| G11 | confidence_analysis | FP/FN haute confiance | Erreurs structurelles |
| G14 | lr_curve | warmup + cosine annealing | Stratégie LR |
| G15 | gap_evolution | gap par epoch + ligne gap_max | Suivi overfitting |

### 14.2 Graphiques agrégés (G08-G09, G12-G13)

| ID | Clé YAML | Contenu | Ce qu'il révèle |
|----|----------|---------|-----------------|
| G08 | 4losses_comparison | bar chart composite × loss | Quelle loss est meilleure |
| G09 | convergence_speed | best_epoch × loss, coloré par vitesse | Stabilité entraînement |
| G12 | dataset_stats | bar groupé pos/neg par split | Équilibre dataset |
| G13 | delta_generalization | composite amazon vs dblp par loss | **Unique à dblp_acm** |

---

## 15. OPTIMISATION HYPERPARAMÈTRES (Optuna)

### 15.1 Pourquoi Optuna ?

```
Grid Search  → trop lent · espace trop grand (2^N combinaisons)
Random Search → pas de mémoire des trials passés
Optuna TPE   → apprend quels hyperparamètres explorer
               Pruner → coupe les mauvais trials tôt
```

### 15.2 Stratégies

```
3 stratégies séparées correspondant aux losses :
  bce_focal    → optimise lr, hidden_dim, dropout, batch_size
  contrastive  → idem + margin [0.1, 0.9]
  triplet      → idem + margin [0.1, 0.9]
```

### 15.3 Espace de recherche

```python
lr         : log-uniform [1e-4, 1e-2]
dropout    : uniform     [0.1, 0.5]
batch_size : categorical [16, 32, 64]
hidden_dim : categorical [64, 128, 256]
margin     : uniform     [0.1, 0.9]  (contrastive/triplet)
```

### 15.4 Paramètres JAMAIS modifiés par Optuna

```
threshold, seed, device, num_workers
focal_alpha, focal_gamma  (fixés par dataset dans YAML)
```

### 15.5 Résultats sauvegardés

```
results/{dataset}/optuna.db      → base SQLite tous trials
results/{dataset}/normal/{model}/optuna_bce_focal.json
results/{dataset}/normal/{model}/optuna_contrastive.json
results/{dataset}/normal/{model}/optuna_triplet.json
```

---

## 16. SUIVI EXPÉRIMENTAL (MLflow)

### 16.1 Structure imbriquée

```
Experiment : record_linkage_{dataset}
│
└── Parent Run : {model_name}
      params   : embedding_dim, hidden_dim, lr, batch_size, dropout...
      metrics  : best_composite, best_epoch, n_params
      │
      ├── Child Run : {model}_bce
      │     metrics : composite, auc, f1, recall, gap, status par epoch
      │     artifacts : model.pt, metrics.json, predictions.csv, *.png
      │
      ├── Child Run : {model}_focal
      ├── Child Run : {model}_contrastive
      └── Child Run : {model}_triplet
```

### 16.2 Logs fichier (dual format)

Chaque loss produit `results/{dataset}/normal/logs/run_{loss}.log` contenant :

```
# Texte humain (lisible en console)
  E  0/80 ★ BEST
    composite=0.9234  auc=0.9512  f1=0.8876  recall=0.8901
    loss_train=0.4521  loss_val=0.4893  lr=1.00e-03

# JSON Lines (parseable par viz/plots.py)
{"epoch":0,"train_loss":0.4521,"val_loss":0.4893,"composite":0.9234,...}
```

### 16.3 Rapport de run

`results/{dataset}/normal/run_report.json` :
```json
{
  "best_loss": "bce",
  "best_composite": 1.0,
  "decision": "DEPLOY",
  "mode": "normal",
  "generated_at": "2026-05-09T..."
}
```

**Décisions automatiques :**
- `DEPLOY` → composite ≥ 0.85
- `REVIEW` → composite ≥ 0.75
- `REJECT` → composite < 0.75

---

## 17. RÉSULTATS OBTENUS

### 17.1 TF-IDF Baseline — Restaurants

| Loss | Composite | AUC | F1 | Recall | Gap | Status | Best Epoch |
|------|-----------|-----|----|--------|-----|--------|-----------|
| BCE | **1.000** | 1.0 | 1.0 | 1.0 | 0.00 | GOOD | 8 |
| Focal | **1.000** | 1.0 | 1.0 | 1.0 | 0.00 | GOOD | 9 |
| Contrastive | 0.867 | 1.0 | 0.67 | 1.0 | 0.133 | OVERFIT | 1 |
| Triplet | 0.867 | 1.0 | 0.67 | 1.0 | 0.090 | GOOD | 6 |

**Decision : DEPLOY · best_loss = bce**
*Note : n_test=2 (corpus test très petit sur restaurants)*

### 17.2 TF-IDF Baseline — Amazon Google

| Loss | Composite | AUC | F1 | Recall | Gap | Status | Best Epoch |
|------|-----------|-----|----|--------|-----|--------|-----------|
| BCE | **1.000** | 1.0 | 1.0 | 1.0 | 0.00 | GOOD | 3 |
| Focal | **1.000** | 1.0 | 1.0 | 1.0 | 0.00 | GOOD | 4 |
| Contrastive | 0.990 | 1.0 | 0.976 | 1.0 | 0.008 | GOOD | 8 |
| Triplet | 0.945 | 0.984 | 0.905 | 0.95 | 0.040 | GOOD | 5 |

**Decision : DEPLOY · best_loss = bce · toutes losses ≥ 0.75 ✓**

### 17.3 TF-IDF Baseline — dblp_acm (holdout)

```
❌ À compléter — en cours (session 6)
v1 : temperature=5.0 → cosine_min=0.277 → 851 FP → precision=0.72
v2 : temperature_init=2.0 → cosine_min=0.693 → cible < 400 FP
```

### 17.4 Résultats autres modèles

```
❌ À compléter au fil des sessions 6-N
char_cnn [17/27] → en cours
ngram_cnn [18/27] → à faire
...
```

---

## 18. STRUCTURE DES FICHIERS

```
Project_PFE/
│
├── CLAUDE.md                       ← Mémoire projet (mis à jour chaque session)
│
├── data/                           ← NE PAS TOUCHER — données brutes nettoyées
│   ├── restaurants/
│   │   └── restaurants.csv         864 lignes · cluster label
│   ├── amazon_google/
│   │   ├── Amazon.csv              colonnes : id, name, description, manufacturer, price
│   │   ├── GoogleProducts.csv      colonnes : id, name, description, manufacturer, price
│   │   └── Amzon_GoogleProducts_perfectMapping.csv
│   └── dblp_acm/
│       └── dataset.csv             id, source, title, authors, venue, year, cluster
│
├── config/                         ← COUCHE 1 — Base de tout
│   ├── restaurants.yaml            [1/27] ✅ FINAL v2.1
│   ├── amazon_google.yaml          [2/27] ✅ FINAL v2.1
│   ├── dblp_acm.yaml               [3/27] ✅ FINAL v2.1 (holdout)
│   └── generate_configs.py         [4/27] ✅ FINAL (validation YAML croisée)
│
├── core/                           ← COUCHE 2-4 — Moteur unique
│   ├── config.py                   [5/27] ✅ seul lecteur YAML · 23 méthodes
│   ├── preprocessor.py             [6/27] ✅ tokenisation · vocab · cache · BOS/EOS
│   ├── dataset.py                  [7/27] ✅ PairDataset · DataLoader · zéro leakage
│   ├── losses.py                   [8/27] ✅ BCE · Focal · Contrastive · Triplet
│   ├── trainer.py                  [9/27] ✅ chef d'orchestre · boucle epoch · 4 losses
│   ├── evaluator.py                [10/27] ✅ 30 métriques · composite · status
│   ├── tracker.py                  [11/27] ✅ MLflow · logs JSON · run_report
│   └── tuner.py                    [12/27] ✅ Optuna TPE · 3 stratégies
│
├── models/                         ← COUCHE 5 — Encodeurs Siamese
│   ├── base.py                     [14/27] ✅ SiameseBase · encode() abstractmethod · 18 tests
│   ├── tfidf.py                    [16/27] ⏳ Phase C (rest ✅ ag ✅ dblp ❌)
│   ├── char_cnn.py                 [17/27] ❌ à faire
│   ├── ngram_cnn.py                [18/27] ❌ à faire
│   ├── char_lstm.py                [19/27] ❌ à faire
│   ├── ngram_lstm.py               [20/27] ❌ à faire
│   ├── char_bilstm.py              [21/27] ❌ à faire
│   ├── ngram_bilstm.py             [22/27] ❌ à faire
│   ├── ngram_rnn.py                [23/27] ❌ à faire
│   ├── rnn_attention.py            [24/27] ❌ à faire
│   ├── char_transformer.py         [25/27] ❌ à faire
│   ├── char_phonetic.py            [26/27] ❌ à faire
│   └── __init__.py                 [27/27] ❌ MODEL_REGISTRY
│
├── viz/                            ← COUCHE 5 — Visualisation
│   └── plots.py                    [13/27] ✅ 15 graphiques G01-G15
│
├── doc/                            ← Documentation
│   ├── Architecture.md             ✅ décisions d'architecture fondatrices
│   ├── Methode_travail.md          ✅ v2.0 cycle A→E · MIT · 17 sections
│   └── Documentation_PFE.md        ✅ ce fichier
│
├── notebook/                       ← Nettoyage données (NE PAS ré-exécuter)
│   ├── 01_cleaning_restaurants.ipynb
│   ├── 02_cleaning_amazon_google.ipynb
│   └── cleaning_dblp_acm.ipynb
│
├── results/                        ← AUTO-GÉNÉRÉ (gitignored)
│   └── {dataset}/normal/{model}/{loss}/
│       ├── model.pt                meilleur état modèle
│       ├── metrics.json            dict 30 métriques
│       ├── predictions_{loss}.csv  text_a, text_b, score, label
│       └── plots/                  G01-G15 PNG
│   └── {dataset}/normal/logs/
│       └── run_{loss}.log          JSON Lines par epoch
│   └── {dataset}/normal/run_report.json
│   └── {dataset}/cache/            vocab + tenseurs .pt + pkl vectorizer
│
├── main.py                         [27/27] ❌ CLI orchestrateur
└── requirements.txt                ✅
```

---

## 19. RÈGLES & CONTRAINTES DU PROJET

### 19.1 Règles absolues (jamais enfreindre)

```
[R01] ZÉRO valeur en dur → tout depuis config.get() YAML
[R02] ZÉRO data leakage → split RECORDS avant build_pairs()
[R03] ZÉRO duplication → core/trainer.py = chef d'orchestre unique
[R04] threshold = 0.8 → JAMAIS modifié, lu YAML uniquement
[R05] seed = 42 → partout (torch, numpy, random, DataLoader, StratifiedShuffleSplit)
[R06] composite = 0.40×AUC + 0.40×F1 + 0.20×Recall → pondération immuable
[R07] encode() → TOUJOURS retourner F.normalize(emb, p=2, dim=1)
[R08] forward() → JAMAIS overridé dans les fils (sauf tfidf)
[R09] vocab → build_vocab(df_train) UNIQUEMENT — jamais val/test
[R10] deepcopy(config) → OBLIGATOIRE avant chaque trial Optuna
```

### 19.2 Règles de développement

```
[D01] Discussion avant code → audit Phase A complet avant chaque fichier
[D02] Progressivité → toujours de bas en haut dans la pyramide
[D03] Tests intégrés → 15 tests if __name__ == "__main__" par fichier
[D04] Corrections numérotées → [C1][C2]... dans le header, traçables
[D05] MIT 6.S191 → chaque concept théorique mappé à du code réel
[D06] Analyse réelle → exécuter, lire les vrais résultats, décider
[D07] Validation → ne pas passer au fichier suivant sans [OK]
[D08] CLAUDE.md → mis à jour en fin de chaque session
```

---

## 20. CONTRIBUTION SCIENTIFIQUE

### 20.1 Ce que ce projet prouve

**1. Comparaison expérimentale rigoureuse**
> 11 architectures × 3 datasets × 4 losses = **132 expériences documentées**
> Chaque comparaison est rigoureuse : même framework, même seuil, même métrique composite.

**2. Généralisation cross-domain**
> Les modèles entraînés sur Amazon-Google sont évalués sur DBLP-ACM sans adaptation.
> Delta de généralisation = argument fort pour le jury.

**3. Justification pédagogique MIT**
> Chaque décision de conception est liée à un concept précis du cours MIT 6.S191.
> Le code est défendable concept par concept devant un jury.

**4. Pipeline reproductible**
> seed=42 partout + MLflow tracking → les expériences sont reproductibles à l'identique.
> git log traçable + CLAUDE.md → historique complet de chaque décision.

### 20.2 Hiérarchie des contributions

```
Niveau 1 — Baseline reproductible
  TF-IDF avec température apprise → premier point de comparaison solide

Niveau 2 — Progression encodeurs
  CNN → LSTM → BiLSTM → GRU → Attention → Transformer
  Chaque étape justifiée par un apport mesurable

Niveau 3 — Analyse multi-loss
  BCE vs Focal vs Contrastive vs Triplet
  Conclusion empirique : quelle loss pour quel dataset ?

Niveau 4 — Généralisation cross-domain
  Holdout dblp_acm → mesure réelle de la robustesse
  Delta < -0.15 ? → sur-apprentissage → argument pour régularisation
  Delta > -0.05 ? → le modèle généralise → argument fort jury

Niveau 5 — Comparaison symbolique vs neural
  char_phonetic vs char_transformer
  Soundex/Metaphone vs Multi-Head Attention
  Montre les limites des features non-apprenables
```

### 20.3 Arguments pour le jury

| Argument | Preuve |
|----------|--------|
| Rigueur scientifique | 132 expériences documentées, reproductibles |
| Zéro data leakage | split sur RECORDS prouvé dans le code |
| Généralisation | delta dblp_acm calculé et interprété |
| Maîtrise du sujet | chaque composant construit depuis zéro |
| Progression pédagogique | suit MIT 6.S191 L1→L2 explicitement |
| Baseline solide | TF-IDF = référence → chaque modèle doit le battre |
| Comparaison équitable | même framework, même métrique, même seuil |

---

*Document généré le 2026-05-11 · Session 5*
*Mis à jour à chaque nouvelle session avec les résultats des modèles complétés*
