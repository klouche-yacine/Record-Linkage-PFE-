Voici le fichier complet — copie-colle directement dans `docs/ARCHITECTURE.md` :

***

```markdown
# ARCHITECTURE.md — Record Linkage with Deep Learning
> PFE Master 2 — Université d'Oran 1 Ahmed Ben Bella
> Étudiant    : Yacine Nobicho
> Créé le     : 04 Mai 2026
> Statut      : v1.0 — Architecture validée

---

## TABLE DES MATIÈRES

1. [Problème Résolu](#1-problème-résolu)
2. [Pourquoi Siamese Network](#2-pourquoi-siamese-network)
3. [Les 3 Datasets](#3-les-3-datasets)
4. [Les 4 Fonctions de Perte](#4-les-4-fonctions-de-perte)
5. [Les 11 Encodeurs](#5-les-11-encodeurs)
6. [Structure des Dossiers](#6-structure-des-dossiers)
7. [Pyramide de Dépendances](#7-pyramide-de-dépendances)
8. [Pipeline Data — Zéro Leakage](#8-pipeline-data--zéro-leakage)
9. [Métriques & Seuils](#9-métriques--seuils)
10. [Optuna + MLflow](#10-optuna--mlflow)
11. [Ordre de Développement](#11-ordre-de-développement)
12. [Règles du Projet](#12-règles-du-projet)

---

## 1. PROBLÈME RÉSOLU

```

Record Linkage = détecter si 2 enregistrements parlent de la même entité réelle.

  "ClickArt 950,000 Premier Image Pack (DVD-ROM)"
              ↕  MATCH ou NON-MATCH ?
  "ClickArt 950000 - Premier Image Pack"

```

### Pourquoi c'est difficile ?

- Les mêmes entités sont écrites différemment selon la source
- Les fautes d'orthographe, abréviations, formats différents trompent les règles manuelles
- Les approches classiques (Levenshtein, Jaccard) ne capturent pas la sémantique
- Aucune règle manuelle ne scale sur des millions d'enregistrements

### Ce que notre système fait

```

Entrée  : deux textes (champs concaténés d'un enregistrement)
Sortie  : P(match) ∈ [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/7753ec32-15cc-4b11-9b94-523896ab4261/DOCUMENTATION_COMPLETE.md)
Décision: P(match) ≥ threshold → MATCH, sinon NON-MATCH

```

---

## 2. POURQUOI SIAMESE NETWORK

### Alternatives comparées

| Approche | Principe | Pourquoi rejetée |
|---|---|---|
| Règles manuelles | Levenshtein, regex | Ne scale pas, rate la sémantique |
| Classification directe | concat(A,B) → MLP → 0/1 | Mémorise les paires, ne généralise pas |
| BERT fine-tuné | [CLS] A [SEP] B → BERT | Trop lourd (GPU requis), boîte noire |
| TF-IDF + cosine | Vecteurs fréquence → seuil | Pas d'apprentissage, pas de représentation profonde |
| **Siamese Network** | **Encodeur partagé → embedding → cosine** | **✅ Notre choix** |

### Architecture Siamese

```

Texte A ──→ [Encodeur θ] ──→ Embedding A ──┐
                                             ├──→ cosine_similarity ──→ sigmoid ──→ P(match)
Texte B ──→ [Encodeur θ] ──→ Embedding B ──┘
            (poids partagés θ)

```

### Pourquoi c'est le meilleur choix

```

POIDS PARTAGÉS      → le modèle apprend une notion universelle de similarité,
                      pas juste à reconnaître des paires spécifiques

GÉNÉRALISATION      → fonctionne sur des textes jamais vus (dblp_acm holdout)

LÉGER               → CPU suffisant, pas de GPU requis

COMPARAISON         → permet de tester 11 encodeurs différents avec
                      exactement le même framework d'évaluation

METRIC LEARNING     → compatible avec Contrastive et Triplet loss
                      qui structurent directement l'espace d'embedding

DÉFENDABLE          → le jury voit que tu construis et comprends
                      chaque composant depuis zéro

```

### Interface commune — contrat obligatoire

```python
# Chaque encodeur implémente exactement ce contrat :

class MonEncodeur(SiameseBase):

    def encode(self, input_ids, pad_mask) -> FloatTensor(batch, emb_dim):
        """Transforme une séquence de tokens en vecteur dense"""
        ...

    @classmethod
    def from_config(cls, config, model_name) -> "MonEncodeur":
        """Instancie depuis YAML — zéro valeur en dur"""
        ...
```

---

## 3. LES 3 DATASETS

### Vue d'ensemble

| Dataset | Records | Usage | Difficulté | Rôle |
|---|---|---|---|---|
| `restaurants` | 864 | Train + Val + Test | ⭐ Facile | Développement & débogage |
| `amazon_google` | 4589 | Train + Val + Test | ⭐⭐⭐ Difficile | Entraînement principal |
| `dblp_acm` | 4910 | **100% Holdout** | ⭐⭐⭐⭐ Cross-domain | Test de généralisation |

### Détail par dataset

#### restaurants

```
Source    : Zagat × Fodor
Colonnes  : name, address, city, phone, category, cluster
Label     : cluster (même cluster = MATCH)
Ratio     : pos_neg_ratio = 1.0 (équilibré)
Pourquoi  : petit et propre → valide que chaque modèle fonctionne
            avant de passer aux datasets difficiles
```

#### amazon_google

```
Source    : Amazon × Google Products
Colonnes  : id, name, description, manufacturer, price + perfectMapping
Label     : perfectMapping (table de correspondance)
Ratio     : pos_neg_ratio = 2.0 (plus de non-matches → déséquilibré)
Pourquoi  : grand, bruité, hétérogène → teste la robustesse réelle
            descriptions longues, prix variables, formats différents
```

#### dblp_acm

```
Source    : DBLP × ACM (publications académiques)
Colonnes  : id, source, title, authors, venue, year, cluster
Label     : cluster
Usage     : JAMAIS vu pendant l'entraînement
Pourquoi  : domaine complètement différent (publications vs produits)
            mesure la généralisation cross-domain
            argument fort pour le jury : "le modèle généralise"
```

### Fichiers de données — NE PAS TOUCHER

```
data/restaurants/restaurants.csv
data/amazon_google/Amazon.csv
data/amazon_google/GoogleProducts.csv
data/amazon_google/Amzon_GoogleProducts_perfectMapping.csv
data/dblp_acm/dataset.csv
```

### Split des données

```
Règle absolue : split sur les RECORDS, pas sur les paires

  df_train (70%) ──→ build_pairs() ──→ paires train
  df_val   (15%) ──→ build_pairs() ──→ paires val
  df_test  (15%) ──→ build_pairs() ──→ paires test

  Vocab construit depuis df_train UNIQUEMENT
  dblp_acm : charge le vocab de amazon_google
```

---

## 4. LES 4 FONCTIONS DE PERTE

On ne choisit pas une loss au hasard — on compare les 4 expérimentalement.
Chaque modèle est entraîné 4 fois, une fois par loss.

### BCE — Binary Cross Entropy

```
L = -[ y·log(ŷ) + (1-y)·log(1-ŷ) ]

Route trainer :
  score = sigmoid(cosine(emb_a, emb_b))
  loss  = BCE(score, labels)

Pourquoi : loss de classification standard, stable, référence absolue
Limite   : ne structure pas l'espace d'embedding
```

### Focal Loss

```
L = -α · (1-p)^γ · log(p)

  p_t = p si y=1, (1-p) si y=0
  α   = pénalise les classes majoritaires
  γ   = réduit le poids des exemples faciles (focus sur cas difficiles)

Route trainer : même que BCE

Pourquoi : amazon_google est déséquilibré (pos_neg_ratio=2.0)
           Focal down-weight les non-matches faciles
           Focus sur les paires ambiguës → meilleur recall
```

### Contrastive Loss

```
L = y·d² + (1-y)·max(0, margin - d)²

  d = distance cosine entre emb_a et emb_b
  y=1 (MATCH)     → minimise d (rapprocher)
  y=0 (NON-MATCH) → maximise d jusqu'à margin (éloigner)

Route trainer :
  emb_a = model.encode(ids_a, mask_a)
  emb_b = model.encode(ids_b, mask_b)
  loss  = Contrastive(labels, emb_a, emb_b)

Pourquoi : apprend directement dans l'espace d'embedding
           embeddings structurés → meilleure généralisation sur dblp_acm
```

### Triplet Loss

```
L = max(0, d(anchor, positive) - d(anchor, negative) + margin)

  anchor   = enregistrement de référence
  positive = autre enregistrement du MÊME cluster
  negative = enregistrement d'un cluster DIFFÉRENT

Route trainer :
  emb_a = model.encode(ids_anchor, mask_anchor)
  emb_p = model.encode(ids_pos,    mask_pos)
  emb_n = model.encode(ids_neg,    mask_neg)
  loss  = Triplet(emb_a, emb_p, emb_n)

Pourquoi : plus fort que Contrastive
           compare simultanément un match ET un non-match depuis le même anchor
           frontières de décision plus nettes
```

### Comparaison des 4 losses

```
Argument jury : en comparant les 4 on montre EMPIRIQUEMENT
                quelle loss est la meilleure pour ce problème
                → contribution scientifique réelle et défendable

BCE       → stable, référence
Focal     → meilleur sur données déséquilibrées
Contrastive → meilleur espace embedding
Triplet   → frontières les plus nettes
```

---

## 5. LES 11 ENCODEURS

La progression suit le cours MIT 6.S191 — du plus simple au plus complexe.
Chaque modèle apporte ce que le précédent n'a pas.

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BASELINE — pas de gradient, référence non-neurale
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  tfidf.py [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/7753ec32-15cc-4b11-9b94-523896ab4261/DOCUMENTATION_COMPLETE.md)
     TF-IDF + MLP linéaire
     Concept MIT L1 : perceptron, features manuelles
     Rôle : point de comparaison, tout modèle doit le battre
     Limite : pas d'embedding appris, vocabulaire fixe

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CNN — features locales (MIT L1 + L2)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  char_cnn.py [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/9b97eea3-2388-4dff-b746-becbc1f68fb9/METHODE_DE_TRAVAIL.md)
     Conv1D multi-kernel (k=2,3,4,5) sur caractères
     GlobalMaxPool → concat → BatchNorm → Linear → emb_dim
     Apporte vs  : embedding appris, robuste aux fautes d'orthographe [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/7753ec32-15cc-4b11-9b94-523896ab4261/DOCUMENTATION_COMPLETE.md)
     Limite : pas de contexte long-distance

  ngram_cnn.py
     Même architecture que char_cnn mais sur n-grams (vocab=5000)
     Apporte vs  : représentation sémantique locale plus riche [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/9b97eea3-2388-4dff-b746-becbc1f68fb9/METHODE_DE_TRAVAIL.md)
     Limite : même que char_cnn sur contexte long

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LSTM — contexte séquentiel (MIT L2 : BPTT, PAD mask)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  char_lstm.py
     LSTM unidirectionnel sur caractères
     Pooling : concat(mean, max, h_N)
     Apporte vs CNN : contexte séquentiel gauche→droite
     Limite : vanishing gradient sur longues séquences

  ngram_lstm.py
     Même LSTM sur n-grams
     Apporte vs  : sémantique + séquence combinées
     Comparaison directe char vs ngram pour LSTM

  char_bilstm.py
     BiLSTM bidirectionnel + projection
     R-Drop (KL divergence) + Gradient Accumulation (n_accum=4)
     Apporte vs  : contexte forward ET backward
     Résout le vanishing gradient (MIT L2)

  ngram_bilstm.py
     BiLSTM sur n-grams
     Apporte vs  : sémantique n-grams + contexte bidirectionnel

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GRU — variante légère du LSTM
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ngram_rnn.py
     GRU + attention légère sur n-grams
     Apporte vs LSTM : moins de paramètres, plus rapide
     Test du compromis efficacité/performance

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ATTENTION — dépasse les limites RNN (MIT L2)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  rnn_attention.py
     BiLSTM + Self-Attention QKV multi-head
     Apporte vs BiLSTM : dépendances globales, pas juste locales
     Hard negative mining pour Triplet

 char_transformer.py
     Multi-Head Attention + Positional Encoding
     Tokens BOS/EOS uniquement pour ce modèle
     Apporte vs  : attention pure, pas de récurrence
     Parallelisable, capture toutes les dépendances simultanément

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SYMBOLIQUE — features non-apprenables
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

 char_phonetic.py
     Soundex + Metaphone → encodage phonétique fixe → MLP
     Apporte : robustesse aux variations phonétiques
               "Smith" ≈ "Smyth", "Mohammed" ≈ "Mohamed"
     Limite  : features non-apprenables → plafond de performance
               Montre les limites des features manuelles
               Argument jury : compare symbolique vs neural
```

### Progression attendue des performances

```
tfidf < char_cnn ≈ ngram_cnn < char_lstm ≈ ngram_lstm
      < char_bilstm ≈ ngram_bilstm < rnn_attention
      < char_transformer
      (char_phonetic = cas à part)
```

---

## 6. STRUCTURE DES DOSSIERS

```
project/
│
├── data/                           ← NE PAS TOUCHER — déjà nettoyé
│   ├── restaurants/
│   │   └── restaurants.csv
│   ├── amazon_google/
│   │   ├── Amazon.csv
│   │   ├── GoogleProducts.csv
│   │   └── Amzon_GoogleProducts_perfectMapping.csv
│   └── dblp_acm/
│       └── dataset.csv
│
├── config/                         ← ÉTAPE 1 — BASE DE TOUT
│   ├── restaurants.yaml
│   ├── amazon_google.yaml
│   ├── dblp_acm.yaml
│   └── generate_configs.py         ← validations automatiques
│
├── core/                           ← ÉTAPE 2 — MOTEUR UNIQUE
│   ├── __init__.py
│   ├── losses.py                   BCE + Focal + Contrastive + Triplet
│   ├── preprocessor.py             Tokenizer char/ngram + Vocab
│   ├── dataset.py                  split_records + build_pairs + Dataset
│   ├── evaluator.py                AUC, F1, Recall, Composite, status
│   ├── tracker.py                  MLflow + Logger unifié
│   ├── tuner.py                    Optuna wrapper
│   └── trainer.py                  Boucle d'entraînement unique
│
├── models/                         ← ÉTAPE 3 — ENCODEURS PURS
│   ├── __init__.py                 MODEL_REGISTRY
│   ├── base.py                     SiameseBase (classe abstraite)
│   ├── tfidf.py                      Baseline [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/7753ec32-15cc-4b11-9b94-523896ab4261/DOCUMENTATION_COMPLETE.md)
│   ├── char_cnn.py                   Char CNN [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/9b97eea3-2388-4dff-b746-becbc1f68fb9/METHODE_DE_TRAVAIL.md)
│   ├── ngram_cnn.py                  N-gram CNN
│   ├── char_lstm.py                  Char LSTM
│   ├── ngram_lstm.py                 N-gram LSTM
│   ├── char_bilstm.py                BiLSTM
│   ├── ngram_bilstm.py               N-gram BiLSTM
│   ├── ngram_rnn.py                  GRU + attention
│   ├── rnn_attention.py              BiLSTM + Self-Attention
│   ├── char_transformer.py          Multi-Head Attention
│   └── char_phonetic.py             Phonetic + MLP
│
├── viz/                            ← ÉTAPE 4 — VISUALISATION
│   └── plots.py                    13 graphiques par run
│
├── results/                        ← AUTO-GÉNÉRÉ pendant les runs
│   └── {dataset}/{model}/
│       ├── best_model.pt
│       ├── vocab_char.json
│       ├── predictions_best.csv
│       ├── metrics_{loss}.json
│       └── *.png  (13 graphiques)
│
├── docs/                           ← DOCUMENTATION VIVANTE
│   ├── ARCHITECTURE.md             ← ce fichier
│   ├── METHODE_DE_TRAVAIL.md       ← cycle par modèle
│   └── PROGRESSION.md              ← suivi en temps réel
│
├── main.py                         ← ÉTAPE FINALE — CLI orchestrateur
└── requirements.txt
```

---

## 7. PYRAMIDE DE DÉPENDANCES

```
                        main.py                         [couche 7]
                           │
               models/__init__.py                       [couche 6]
        ┌──────────────────┼──────────────────┐
    models/base.py    models/*.py (×11)    viz/plots.py [couche 5]
        └──────────────────┼──────────────────┘
                   core/trainer.py                      [couche 4]
          ┌───────────────┬┴───────────────┐
    core/tuner.py  core/evaluator.py  core/tracker.py  [couche 3]
          └───────────────┬───────────────┘
    core/losses.py  core/dataset.py  core/preprocessor.py [couche 2]
                           │
                    config/*.yaml                       [couche 1]
```

### Règles absolues

```
[R1] Toujours construire de bas en haut — jamais sauter une couche
[R2] Ne jamais modifier une couche basse sans re-tester tout ce qui dépend
[R3] viz/plots.py est couche 5 — trainer l'importe, pas l'inverse
[R4] Aucun modèle ne démarre avant que core/trainer.py tourne sans erreur
[R5] core/trainer.py = chef d'orchestre UNIQUE — zéro duplication de logique
```

---

## 8. PIPELINE DATA — ZÉRO LEAKAGE

```
INTERDIT :
  generate_all_pairs(df_complet)  ← "il mulino" dans train ET test
  split_pairs()                   ← score artificiel, AUC faux → rejet jury

OBLIGATOIRE :
  ┌─────────────────────────────────────────┐
  │  df = load_dataset()                    │
  │  df_train, df_val, df_test =            │
  │       split_records(df)  ← SUR RECORDS  │
  │                                         │
  │  pairs_train = build_pairs(df_train)    │
  │  pairs_val   = build_pairs(df_val)      │
  │  pairs_test  = build_pairs(df_test)     │
  │                                         │
  │  vocab = build_vocab(df_train) ONLY     │
  │                                         │
  │  dblp_acm : charge vocab amazon_google  │
  └─────────────────────────────────────────┘
```

---

## 9. MÉTRIQUES & SEUILS

### Métrique principale

```
Composite = 0.40 × AUC + 0.40 × F1 + 0.20 × Recall
```

### Seuils par dataset

| Métrique | restaurants | amazon_google | dblp_acm holdout |
|---|---|---|---|
| Composite | ≥ 0.82 | ≥ 0.75 | ≥ 0.75 |
| AUC | ≥ 0.85 | ≥ 0.78 | ≥ 0.78 |
| F1 | ≥ 0.80 | ≥ 0.72 | ≥ 0.70 |
| Recall | ≥ 0.75 | ≥ 0.70 | ≥ 0.70 |
| Gap train/val | ≤ 0.10 | ≤ 0.12 | — |

### Statuts de détection automatique

```
GOOD      → aucune des conditions ci-dessous
OVERFIT   → gap (train_composite - val_composite) > 0.10
UNDERFIT  → best_epoch < 20 ET AUC < 0.70 ET F1 < 0.60
COLLAPSE  → F1 < 0.05 OU AUC < 0.55 OU composite < 0.30
```

---

## 10. OPTUNA + MLFLOW

### Optuna — Hyperparameter Tuning

```
Pourquoi pas grid search : trop lent, espace trop grand
Pourquoi Optuna          : TPE — apprend quels hyperparamètres explorer
                           Pruning — coupe les trials mauvais tôt

3 stratégies séparées :
  bce_focal    → optimise lr, hidden_dim, dropout, batch_size
  contrastive  → idem + margin
  triplet      → idem + margin

Paramètres JAMAIS modifiés par Optuna :
  threshold, seed, device, num_workers
  focal_alpha, focal_gamma  (fixés par dataset)

deepcopy(config) OBLIGATOIRE avant chaque trial

[S14] Trials en epochs réduits (x0.25) écrits dans models.{model}.training
      (sinon ignorés par get_training → timeout avant la phase TPE).
[S14] best_params → models.{model}.tuning_best.{stratégie}. Au run tuné,
      Trainer._apply_loss_tuning() applique l'entrée de CHAQUE loss
      (bce/focal->bce_focal, contrastive, triplet) — aucun écrasement.
```

### MLflow — Experiment Tracking

```
Structure imbriquée :
  Experiment : record_linkage_{dataset}
  │
  └── Parent Run : {model_name}
        params   : embedding_dim, hidden_dim, lr, ...
        metrics  : best_composite, best_epoch
        │
        ├── Child Run : {model}_bce
        ├── Child Run : {model}_focal
        ├── Child Run : {model}_contrastive
        └── Child Run : {model}_triplet

Pourquoi : reproductibilité totale + historique complet
           argument jury : "voici tous mes expériences"
```

---

## 11. ORDRE DE DÉVELOPPEMENT

### Phase 1 — Moteur + 11 Modèles

| # | Fichier | Statut |
|---|---|---|
| 1 | `config/restaurants.yaml` | ⏳ |
| 2 | `config/amazon_google.yaml` | ⏳ |
| 3 | `config/dblp_acm.yaml` | ⏳ |
| 4 | `config/generate_configs.py` | ⏳ |
| 5 | `core/losses.py` | ⏳ |
| 6 | `core/preprocessor.py` | ⏳ |
| 7 | `core/dataset.py` | ⏳ |
| 8 | `core/evaluator.py` | ⏳ |
| 9 | `core/tracker.py` | ⏳ |
| 10 | `core/tuner.py` | ⏳ |
| 11 | `core/trainer.py` | ⏳ |
| 12 | `viz/plots.py` | ⏳ |
| 13 | `models/base.py` | ⏳ |
| 14 | `models/tfidf.py` | ⏳ |
| 15 | `models/char_cnn.py` | ⏳ |
| 16 | `models/ngram_cnn.py` | ⏳ |
| 17 | `models/char_lstm.py` | ⏳ |
| 18 | `models/ngram_lstm.py` | ⏳ |
| 19 | `models/char_bilstm.py` | ⏳ |
| 20 | `models/ngram_bilstm.py` | ⏳ |
| 21 | `models/ngram_rnn.py` | ⏳ |
| 22 | `models/rnn_attention.py` | ⏳ |
| 23 | `models/char_transformer.py` | ⏳ |
| 24 | `models/char_phonetic.py` | ⏳ |
| 25 | `models/__init__.py` | ⏳ |
| 26 | `main.py` | ⏳ |
| 27 | `requirements.txt` | ⏳ |

### Phase 2 — Blocking + Comparison + Notebooks

### Phase 3 — Active Learning + Explainability

### Phase 4 — API + Dashboard + Tests

*(détaillées dans METHODE_DE_TRAVAIL.md)*

---

## 12. RÈGLES DU PROJET

```
[R01] ZÉRO valeur en dur → tout depuis config.get() YAML
[R02] ZÉRO data leakage → split RECORDS avant build_pairs()
[R03] ZÉRO duplication → core/trainer.py = chef d'orchestre unique
[R04] DISCUSSION avant code → audit complet avant chaque fichier
[R05] PROGRESSIVITÉ → fondations d'abord, toujours de bas en haut
[R06] TESTS intégrés → 15 tests if __name__ == "__main__" par fichier
[R07] CORRECTIONS numérotées → [C1][C2]... dans le header, traçables
[R08] MIT 6.S191 → chaque concept théorique mappé à du code réel
[R09] ANALYSE réelle → on exécute, on lit les vrais résultats, on décide
[R10] VALIDATION → on ne passe jamais au fichier suivant sans [OK]
```
