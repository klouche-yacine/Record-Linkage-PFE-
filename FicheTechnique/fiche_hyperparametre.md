# Fiche Hyperparamètres — Record Linkage PFE
> Yacine Nobicho · Master 2 · Université d'Oran 1
> **Référence technique complète** — chaque hyperparamètre, méthode et fonction appliqués dans le projet.
> Organisé par catégorie · Définition + Rôle + Valeur utilisée + Cours MIT associé.

---

## Table des matières

1. [Régularisation](#1--régularisation)
2. [Optimisation & Taux d'apprentissage](#2--optimisation--taux-dapprentissage)
3. [Arrêt précoce (Early Stopping)](#3--arrêt-précoce-early-stopping)
4. [Architecture des modèles](#4--architecture-des-modèles)
5. [Fonctions de perte (Losses)](#5--fonctions-de-perte-losses)
6. [Données & Prétraitement](#6--données--prétraitement)
7. [Sampling & Mines Négatives](#7--sampling--mines-négatives)
8. [Évaluation Robuste (ROBUST-A/B/C)](#8--évaluation-robuste-robust-abc)
9. [Métriques & Décision](#9--métriques--décision)
10. [MLflow & Tracking](#10--mlflow--tracking)

---

## 1 — Régularisation

La régularisation empêche le **surapprentissage (overfitting)** : le modèle mémorise les données d'entraînement au lieu de généraliser.

---

### 1.1 Dropout
| Champ | Contenu |
|-------|---------|
| **Définition** | Désactive aléatoirement une fraction `p` de neurones à chaque forward pass pendant l'entraînement. |
| **Rôle** | Empêche la co-dépendance entre neurones. Force le réseau à apprendre des représentations redondantes et robustes. |
| **Formule** | `output = input * mask / (1 - p)` avec `mask ~ Bernoulli(1-p)` |
| **Implémentation** | `nn.Dropout(p=dropout)` dans chaque encodeur (LSTM, BiLSTM, CNN, Transformer) |
| **Valeurs utilisées** | `0.25` (char_transformer restaurants) · `0.30` (ngram_lstm amazon) · `0.35` (char_bilstm amazon) · `0.40` (char_cnn, ngram_cnn) · `0.50` (tfidf) |
| **Symptôme sans** | Gap val−train > 0.20 → statut OVERFIT → augmenter dropout |
| **Cours MIT** | L1 — Régularisation |

---

### 1.2 Weight Decay (Régularisation L2)
| Champ | Contenu |
|-------|---------|
| **Définition** | Pénalise les poids trop grands en ajoutant `λ × ‖w‖²` à la loss. Dans AdamW, appliqué directement sur les poids (pas sur le gradient). |
| **Rôle** | Maintient les poids proches de zéro → modèle plus simple → meilleure généralisation. |
| **Formule** | `w ← w − lr × (∂L/∂w + λ × w)` |
| **Implémentation** | `optim.AdamW(params, weight_decay=wd)` dans `trainer.py` |
| **Valeurs utilisées** | `1e-5` (défaut) · `5e-5` (char_bilstm/ngram_lstm amazon — OVERFIT corrigé) · `1e-4` (char_phonetic, char_transformer) |
| **Cours MIT** | L1 — Régularisation |

---

### 1.3 Label Smoothing
| Champ | Contenu |
|-------|---------|
| **Définition** | Remplace les labels durs 0/1 par des valeurs adoucies : `y_smooth = y × (1 - ε) + ε/2` |
| **Rôle** | Empêche le modèle d'être trop confiant → réduit l'overfitting sur les exemples bruités du dataset. |
| **Formule** | `y_smooth ∈ [ε/2, 1 - ε/2]` au lieu de `{0, 1}` |
| **Implémentation** | Paramètre de `BCE` et `Focal` dans `trainer.py` · `losses.bce.label_smoothing` dans YAML |
| **Valeur utilisée** | `0.05` (les deux datasets) — corrigé de `0.005` (trop faible, inefficace) |
| **Cours MIT** | L1 — Empirical Loss |

---

### 1.4 Gradient Clipping
| Champ | Contenu |
|-------|---------|
| **Définition** | Tronque la norme du gradient global si elle dépasse un seuil : `g ← g × clip / ‖g‖` si `‖g‖ > clip`. |
| **Rôle** | Prévient l'**explosion du gradient** (problème classique dans les RNN/LSTM) → stabilise l'entraînement. |
| **Formule** | `nn.utils.clip_grad_norm_(params, max_norm=gradient_clip)` |
| **Implémentation** | `trainer.py` après `loss.backward()`, avant `optimizer.step()` |
| **Valeur utilisée** | `1.0` pour tous les modèles |
| **Symptôme sans** | Loss diverge (NaN) ou oscille violemment après quelques epochs |
| **Cours MIT** | L2 — Gradient Clipping |

---

### 1.5 Gradient Accumulation
| Champ | Contenu |
|-------|---------|
| **Définition** | Accumule les gradients sur plusieurs mini-batches avant d'appeler `optimizer.step()`. |
| **Rôle** | Simule un **batch effectif plus grand** sans augmenter la mémoire GPU. Stabilise les mises à jour sur les petits datasets. |
| **Formule** | `batch_effectif = batch_size × gradient_accumulation` |
| **Implémentation** | `trainer.py` — `loss /= accum_steps` puis `optimizer.step()` tous les `accum_steps` |
| **Valeur utilisée** | `4` (char_bilstm, ngram_bilstm) → batch effectif = 16 × 4 = 64 |
| **Cours MIT** | L2 — Optimisation avancée |

---

### 1.6 R-Drop (KL Divergence Regularization)
| Champ | Contenu |
|-------|---------|
| **Définition** | Passe deux fois le même batch dans le modèle (avec dropout actif → deux outputs différents) et minimise la divergence KL entre les deux distributions. |
| **Rôle** | Force le modèle à produire des prédictions **stables malgré le dropout** → régularisation implicite forte pour les architectures BiLSTM. |
| **Formule** | `L_total = L_task + α × KL(p1 ‖ p2)` |
| **Implémentation** | `trainer.py` — `_compute_rdrop_loss()` · paramètre `rdrop_alpha` dans YAML |
| **Valeur utilisée** | `α = 0.1` (char_bilstm, ngram_bilstm) |
| **Cours MIT** | L2 — Régularisation avancée |

---

## 2 — Optimisation & Taux d'apprentissage

---

### 2.1 Learning Rate (lr)
| Champ | Contenu |
|-------|---------|
| **Définition** | Contrôle l'amplitude du pas de mise à jour des poids : `w ← w − lr × gradient`. |
| **Rôle** | Trop grand → instabilité/divergence. Trop petit → convergence très lente ou blocage dans un minimum local. |
| **Valeurs utilisées** | `1e-3` (défaut · char_cnn · ngram_cnn · LSTM · BiLSTM · GRU) · `3e-4` (char_transformer) · `1e-4` (char_phonetic · tfidf) |
| **Cours MIT** | L1 — SGD, descente de gradient |

---

### 2.2 AdamW (Optimizer)
| Champ | Contenu |
|-------|---------|
| **Définition** | Variant d'Adam qui corrige le couplage entre weight decay et gradient adaptatif (contrairement à Adam classique). |
| **Rôle** | Adaptabilité d'Adam + régularisation L2 correcte → **meilleur optimizer pour les réseaux neuronaux profonds**. |
| **Formule** | Mise à jour avec moment du 1er ordre (m) et 2e ordre (v) + décroissance de poids découplée |
| **Implémentation** | `torch.optim.AdamW(params, lr=lr, weight_decay=wd)` dans `trainer.py` |
| **Valeur utilisée** | Optimizer unique pour tous les 11 modèles |
| **Cours MIT** | L1 — SGD & variantes |

---

### 2.3 Warmup LR (Linear Warmup)
| Champ | Contenu |
|-------|---------|
| **Définition** | Démarre l'entraînement avec un très petit learning rate et l'augmente linéairement jusqu'à `lr` cible pendant `warmup_epochs` epochs. |
| **Rôle** | Évite les grandes mises à jour au début quand les poids sont aléatoires → stabilise la convergence initiale. |
| **Formule** | `lr_t = warmup_start_lr + t/warmup_epochs × (lr - warmup_start_lr)` pour `t < warmup_epochs` |
| **Implémentation** | `trainer.py` — scheduler linéaire pendant les premières epochs |
| **Valeurs utilisées** | `warmup_start_lr = 1e-6` · `warmup_epochs = 5` (défaut) · `10` (char_transformer, char_phonetic) · `0` (tfidf) |
| **Cours MIT** | L2 — Warmup LR |

---

### 2.4 CosineAnnealingWarmRestarts (Scheduler)
| Champ | Contenu |
|-------|---------|
| **Définition** | Fait varier le learning rate selon une courbe cosinus entre `lr_min` et `lr_max`, avec des redémarrages périodiques tous les `T0` epochs. |
| **Rôle** | Permet d'**explorer différents minima** (grace aux restarts) tout en convergeant progressivement. Évite les plateaux. |
| **Formule** | `lr_t = lr_min + 0.5 × (lr_max - lr_min) × (1 + cos(π × t/T0))` |
| **Implémentation** | `torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=cosine_T0, T_mult=cosine_T_mult)` |
| **Valeurs utilisées** | `cosine_T0 = 40` · `cosine_T_mult = 2` (la période double à chaque restart) |
| **Cours MIT** | L2 — Schedulers LR |

---

### 2.5 ReduceLROnPlateau (Scheduler alternatif)
| Champ | Contenu |
|-------|---------|
| **Définition** | Réduit le learning rate d'un facteur fixe si la métrique de validation ne s'améliore pas pendant `patience` epochs. |
| **Rôle** | Adaptatif — utile quand le cosine ne convient pas. Exploré par Optuna dans l'espace `scheduler: ["cosine", "plateau"]`. |
| **Implémentation** | `torch.optim.lr_scheduler.ReduceLROnPlateau` dans `trainer.py` (mode tuned via Optuna) |
| **Cours MIT** | L1 — Early Stopping & Learning Rate |

---

### 2.6 Temperature Scaling (sigmoid temperature)
| Champ | Contenu |
|-------|---------|
| **Définition** | Paramètre appris `t ∈ [0.1, 5.0]` qui module la "dureté" de la sortie sigmoïde : `score = sigmoid(t × cosine_sim)`. |
| **Rôle** | Contrôle la **séparabilité des scores** sans changer l'architecture. `t` élevé → distribution plus bimodale (0 ou 1). `t` bas → scores plus centrés. |
| **Formule** | `score = σ(t × cos(a,b)) = 1 / (1 + exp(-t × cos(a,b)))` |
| **Implémentation** | `nn.Parameter(torch.tensor(temperature_init))` dans `tfidf.py` et `char_cnn.py` · `torch.clamp(self.temperature, 0.1, 5.0)` à chaque forward |
| **Valeur utilisée** | `temperature_init = 2.0` (tfidf, char_cnn, ngram_cnn) — était `5.0` puis réduit (trop de FP cross-domain) |
| **Cours MIT** | L1 — Temperature Scaling |

---

## 3 — Arrêt précoce (Early Stopping)

---

### 3.1 Patience
| Champ | Contenu |
|-------|---------|
| **Définition** | Nombre d'epochs consécutives sans amélioration de la métrique de validation avant d'arrêter l'entraînement. |
| **Rôle** | Evite l'overfitting dû à un entraînement trop long. Économise le temps de calcul. |
| **Implémentation** | `trainer.py` — `_patience_counter` incrémenté si `composite_val < best_composite + min_delta` |
| **Valeurs utilisées** | BCE: `30` défaut · Contrastive: `20` · Triplet: `10` · ajustés par modèle (ex: `patience_contrastive = 30` pour char_transformer) |
| **Cours MIT** | L1 — Early Stopping |

---

### 3.2 min_delta
| Champ | Contenu |
|-------|---------|
| **Définition** | Seuil minimal d'amélioration de la métrique pour ne pas incrémenter le compteur de patience. |
| **Rôle** | Ignore les améliorations négligeables (bruit numérique) → early stopping plus stable. |
| **Valeur utilisée** | `1e-4` pour tous les modèles |
| **Cours MIT** | L1 — Early Stopping |

---

### 3.3 epochs (max)
| Champ | Contenu |
|-------|---------|
| **Définition** | Nombre maximum d'epochs d'entraînement par loss. L'early stopping peut arrêter avant. |
| **Rôle** | Borne supérieure de l'entraînement. Ajusté si UNDERFIT détecté (ep★ = best_epoch trop bas). |
| **Valeurs utilisées** | BCE: `60` défaut · Contrastive: `50` · Triplet: `40` · certains modèles augmentés : `80`/`100`/`60` après diagnostic UNDERFIT |
| **Cours MIT** | L1 — Convergence |

---

## 4 — Architecture des modèles

---

### 4.1 emb_dim (Embedding Dimension)
| Champ | Contenu |
|-------|---------|
| **Définition** | Taille du vecteur de représentation de chaque token (caractère, n-gram ou mot). |
| **Rôle** | Capacité de représentation du vocabulaire. Trop petit → UNDERFIT (ne capte pas la sémantique). Trop grand → risque d'overfitting + coût mémoire. |
| **Implémentation** | `nn.Embedding(vocab_size, emb_dim, padding_idx=0)` — règle R04 SiameseBase |
| **Valeurs utilisées** | `0` (tfidf, features TF-IDF) · `64` (char_* sauf transformer · char_phonetic) · `128` (ngram_* · char_transformer · char_cnn amazon — augmenté de 64 pour corriger UNDERFIT) |
| **Cours MIT** | L1 — Feature Engineering / L2 — Metric Learning |

---

### 4.2 hidden_dim
| Champ | Contenu |
|-------|---------|
| **Définition** | Dimension des couches cachées (LSTM, BiLSTM, GRU, MLP, CNN). Détermine la capacité de représentation de l'encodeur. |
| **Rôle** | Trade-off capacité / généralisation. Plus grand → représentation plus riche mais plus d'overfitting possible. |
| **Valeurs utilisées** | `128` (standard pour tous les modèles neuronaux) · `256` (tfidf restaurants — MLP plus large) |
| **Cours MIT** | L1 — Deep Learning |

---

### 4.3 num_layers
| Champ | Contenu |
|-------|---------|
| **Définition** | Nombre de couches empilées dans le RNN/LSTM/BiLSTM/GRU. |
| **Rôle** | Profondeur de l'encodeur → représentations hiérarchiques. Mais augmente le risque d'overfitting et les problèmes de gradient. |
| **Valeur utilisée** | `2` (char_lstm, ngram_lstm, char_bilstm, ngram_bilstm, ngram_rnn, rnn_attention) |
| **Cours MIT** | L1 — Deep Neural Networks |

---

### 4.4 num_heads (Multi-Head Attention)
| Champ | Contenu |
|-------|---------|
| **Définition** | Nombre de "têtes" d'attention parallèles dans le Transformer ou dans l'attention GRU. Chaque tête apprend à se concentrer sur des patterns différents. |
| **Rôle** | Permet à l'attention de capturer **plusieurs types de dépendances** simultanément (locale, globale, syntaxique, sémantique). |
| **Contrainte** | `hidden_dim % num_heads == 0` obligatoire (sinon erreur PyTorch) |
| **Implémentation** | `nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads)` |
| **Valeurs utilisées** | `4` (rnn_attention, char_transformer) — `128 % 4 = 0 ✅` |
| **Cours MIT** | L2 — Attention Mechanism |

---

### 4.5 pool_type (Méthode de Pooling)
| Champ | Contenu |
|-------|---------|
| **Définition** | Méthode pour agréger les sorties de l'encodeur (séquence de vecteurs) en un seul vecteur de représentation. |
| **Rôle** | Transforme une séquence variable en vecteur fixe → comparaison cosine possible. |
| **Types appliqués** | |
| `mean_pool` | Moyenne des états cachés valides (masque PAD exclus) — standard SiameseBase |
| `mix_pool` | `(mean_pool + max_pool) / 2` — capture moyenne ET valeur max → char_cnn, ngram_cnn |
| `concat_mean_max` | `concat([mean_pool, max_pool])` → vecteur 2× plus grand — LSTM/BiLSTM/GRU |
| `attention` | Pooling pondéré par les scores d'attention — rnn_attention |
| `cls_token` | Utilise le token spécial BOS comme vecteur de représentation — char_transformer |
| **Cours MIT** | L2 — Représentation |

---

### 4.6 use_bos_eos (Tokens Spéciaux)
| Champ | Contenu |
|-------|---------|
| **Définition** | Ajout de tokens Begin-Of-Sequence (`BOS=2`) et End-Of-Sequence (`EOS=3`) en début et fin de chaque séquence. |
| **Rôle** | Permet au Transformer de détecter le début et la fin d'une entité. Le token BOS sert de **représentation globale** (cls_token pooling). |
| **Implémentation** | `preprocessor.py` — insertion avant tokenisation · `special_tokens: {PAD:0, UNK:1, BOS:2, EOS:3}` — ordre FIXE immuable |
| **Valeur utilisée** | `true` uniquement pour `char_transformer` · `false` pour tous les autres modèles |
| **Cours MIT** | L2 — BOS/EOS Sequence Modeling |

---

### 4.7 dim_feedforward (Transformer FFN)
| Champ | Contenu |
|-------|---------|
| **Définition** | Dimension de la couche Feed-Forward interne du Transformer (entre les couches d'attention). |
| **Rôle** | Augmente la capacité de traitement non-linéaire du Transformer sans changer la dimension d'attention. |
| **Valeur utilisée** | `256` (char_transformer, = 2 × hidden_dim = 2 × 128) |
| **Cours MIT** | L2 — Transformer Architecture |

---

### 4.8 SinusoidalPE (Positional Encoding)
| Champ | Contenu |
|-------|---------|
| **Définition** | Encodage de position basé sur des fonctions sinus/cosinus de fréquences différentes, ajouté aux embeddings pour indiquer la position de chaque token. |
| **Rôle** | Le Transformer n'a pas de notion d'ordre naturelle → PE injecte l'information de position sans paramètres appris. |
| **Formule** | `PE(pos, 2i) = sin(pos / 10000^(2i/d))` · `PE(pos, 2i+1) = cos(pos / 10000^(2i/d))` |
| **Implémentation** | `char_transformer.py` — classe `SinusoidalPositionalEncoding` |
| **Cours MIT** | L2 — Transformer / Positional Encoding |

---

### 4.9 BatchNorm (Normalisation par lot)
| Champ | Contenu |
|-------|---------|
| **Définition** | Normalise les activations de chaque couche sur le batch courant : `x_norm = (x - μ_batch) / σ_batch`. |
| **Rôle** | Stabilise l'entraînement, accélère la convergence, agit comme régularisateur implicite. |
| **Implémentation** | `nn.BatchNorm1d(out_channels)` après chaque couche Conv1D dans `char_cnn.py` et `ngram_cnn.py` (per-Conv BN) |
| **Cours MIT** | L1 — BatchNorm |

---

### 4.10 L2-Normalize (F.normalize)
| Champ | Contenu |
|-------|---------|
| **Définition** | Projette le vecteur d'embedding sur la sphère unité : `emb = emb / ‖emb‖₂`. |
| **Rôle** | Garantit que la **similarité cosine est bien définie** et que les distances sont comparables entre tous les modèles. Règle R01 de SiameseBase — obligatoire en fin d'`encode()`. |
| **Formule** | `F.normalize(emb, p=2, dim=1)` |
| **Implémentation** | Dernière ligne de chaque méthode `encode()` dans tous les modèles neuronaux |
| **Cours MIT** | L2 — Metric Learning |

---

### 4.11 Skip Connection (Résidu)
| Champ | Contenu |
|-------|---------|
| **Définition** | Ajoute l'entrée directement à la sortie d'une couche : `output = layer(input) + input`. |
| **Rôle** | Atténue le **problème de gradient qui disparaît** dans les réseaux profonds. Permet d'apprendre des corrections plutôt que des transformations complètes. |
| **Implémentation** | `tfidf.py` — MLP résiduel deep (`_build_mlp()`) · `char_cnn.py` — skip connection après les Conv1D |
| **Cours MIT** | L1 — ResNet / Skip Connection |

---

### 4.12 phonetic_methods (Encodage phonétique)
| Champ | Contenu |
|-------|---------|
| **Définition** | Algorithmes qui encodent les mots selon leur **prononciation** plutôt que leur orthographe. |
| **Rôle** | Rend le modèle robuste aux **fautes d'orthographe et variantes graphiques** du même nom (ex: "Smith" / "Smyth"). |
| **Méthodes utilisées** | |
| `Soundex` | Code alphanumérique à 4 caractères. Ex: "Smith" → "S530". Insensible aux voyelles après la 1ère lettre. |
| `Metaphone` | Plus précis que Soundex. Règles phonétiques anglaises. Ex: "Smith" → "SM0". |
| **Implémentation** | `char_phonetic.py` — encodage phonétique en parallèle de l'encodeur char → concat → MLP |
| **Librairies** | `jellyfish 1.2.1` (Soundex) · `phonetics 1.0.5` (Metaphone) |
| **Cours MIT** | L1 — Feature Engineering (Soundex/Metaphone) |

---

## 5 — Fonctions de perte (Losses)

---

### 5.1 BCE — Binary Cross-Entropy
| Champ | Contenu |
|-------|---------|
| **Définition** | Loss standard pour la classification binaire (match / non-match). Mesure la distance entre la probabilité prédite et le label réel. |
| **Rôle** | Baseline de référence. Simple, stable, interprétable. |
| **Formule** | `L = -[y × log(p) + (1-y) × log(1-p)]` |
| **Avec pos_weight** | `L = -[w × y × log(p) + (1-y) × log(1-p)]` — pénalise davantage les FN si classes déséquilibrées |
| **Implémentation** | `nn.BCEWithLogitsLoss(pos_weight=..., reduction="mean")` dans `trainer.py` |
| **Valeurs** | `pos_weight = null` (restaurants équilibré) · `3.5` (amazon déséquilibré — corrigé de `2.0`) |
| **Cours MIT** | L1 — BCE Loss |

---

### 5.2 Focal Loss
| Champ | Contenu |
|-------|---------|
| **Définition** | Extension de BCE qui réduit la contribution des exemples **faciles** et focalise l'entraînement sur les **cas difficiles**. |
| **Rôle** | Idéal pour les datasets déséquilibrés et les exemples durs (near-misses). Très utilisé en détection d'objets (RetinaNet). |
| **Formule** | `FL(p) = -α × (1 - p)^γ × log(p)` |
| **Paramètres** | `α` : poids de la classe positive · `γ` : facteur de mise au point (plus grand = plus de focus sur les cas durs) |
| **Implémentation** | `trainer.py` — `_compute_focal_loss()` |
| **Valeurs** | Restaurants: `α=0.75, γ=1.0` (équilibré léger) · Amazon: `α=0.85, γ=2.0` (déséquilibré fort) |
| **Cours MIT** | L1 — Focal Loss |

---

### 5.3 Contrastive Loss
| Champ | Contenu |
|-------|---------|
| **Définition** | Entraîne le modèle à rapprocher les paires positives et à éloigner les paires négatives dans l'espace d'embedding. |
| **Rôle** | Apprend une métrique de distance directement → meilleure séparation que BCE pour le record linkage. |
| **Formule** | `L = y × d² + (1-y) × max(0, margin - d)²` où `d = ‖e_a - e_b‖₂` |
| **Paramètre** | `margin` : distance minimale que le modèle doit maintenir entre paires négatives |
| **Valeurs** | `margin = 2.0` (restaurants — augmenté de 1.2 pour corriger COLLAPSE char_transformer) · `1.5` (amazon) |
| **Cours MIT** | L2 — Contrastive Loss / Metric Learning |

---

### 5.4 Triplet Loss
| Champ | Contenu |
|-------|---------|
| **Définition** | Prend des triplets (ancre, positif, négatif) et force `d(ancre, positif) + margin < d(ancre, négatif)`. |
| **Rôle** | Apprentissage de **ranking** : l'ancre doit être plus proche du positif que du négatif d'au moins `margin`. Plus expressif que contrastive car compare 3 points simultanément. |
| **Formule** | `L = max(0, d(a,p) - d(a,n) + margin)` |
| **Implémentation** | `trainer.py` — `_compute_triplet_batch()` |
| **Valeurs** | `margin = 0.8` (restaurants — augmenté de 0.5 pour corriger COLLAPSE ngram_rnn) · `1.0` (amazon) |
| **Cours MIT** | L2 — Triplet Loss / Metric Learning |

---

## 6 — Données & Prétraitement

---

### 6.1 batch_size
| Champ | Contenu |
|-------|---------|
| **Définition** | Nombre d'exemples traités simultanément avant une mise à jour des poids. |
| **Rôle** | Impacte la qualité du gradient (grand batch = gradient plus stable mais moins de bruit exploration) et l'utilisation mémoire. |
| **Valeurs utilisées** | `16` (tfidf restaurants · petit dataset) · `32` (char_cnn · char_lstm · char_bilstm) · `64` (char_phonetic · tfidf amazon) |
| **Cours MIT** | L1 — Mini-batch SGD |

---

### 6.2 pos_neg_ratio
| Champ | Contenu |
|-------|---------|
| **Définition** | Rapport entre le nombre de paires négatives et positives générées lors de la création du dataset. |
| **Rôle** | Contrôle l'équilibre des classes. `1.0` = parfaitement équilibré. `2.0` = 2× plus de négatifs → reflète le déséquilibre naturel dans Amazon-Google. |
| **Valeurs** | `1.0` (restaurants — homogène équilibré) · `2.0` (amazon — hétérogène déséquilibré) |
| **Cours MIT** | L1 — Class Imbalance |

---

### 6.3 vocab_size & ngram_range
| Champ | Contenu |
|-------|---------|
| **Définition** | `vocab_size` : nombre de tokens distincts dans le vocabulaire. `ngram_range` : plage des n-grammes générés pour représenter le texte. |
| **Rôle** | Contrôle la couverture lexicale. Les n-grammes capturent des **motifs partiels** → robustesse aux fautes de frappe. |
| **Valeurs** | `char_vocab_size = 100` · `ngram_vocab_size = 5000` · `tfidf_vocab_size = 10000` · `ngram_range = [2,3]` · `tfidf_ngram_range = [2,4]` |
| **Cours MIT** | L1 — Feature Engineering / Vocab |

---

### 6.4 max_len (Longueur maximale de séquence)
| Champ | Contenu |
|-------|---------|
| **Définition** | Longueur maximale de la séquence tokenisée. Les séquences plus longues sont tronquées, les plus courtes sont paddées. |
| **Rôle** | Contrôle la mémoire et le temps de calcul. Doit être assez grand pour capturer l'information pertinente. |
| **Valeurs** | `max_len_char = 128` (restaurants) · `192` (amazon — descriptions plus longues) · `max_len_ngram = 64` (restaurants) · `96` (amazon) |
| **Cours MIT** | L2 — PAD Masking |

---

### 6.5 PAD Masking
| Champ | Contenu |
|-------|---------|
| **Définition** | Mécanisme qui ignore les tokens de padding (`PAD_IDX=0`) lors du calcul des pertes et du pooling. |
| **Rôle** | Évite que les zéros de padding influencent les représentations. `_mean_pool()` utilise un masque booléen pour exclure les PAD. |
| **Implémentation** | `models/base.py` — `_mean_pool(emb, mask)` · `guard mask=None` + `clamp(min=1e-9)` pour div0 (règle R06) |
| **Cours MIT** | L2 — PAD Masking |

---

### 6.6 Deduplication (Jaccard)
| Champ | Contenu |
|-------|---------|
| **Définition** | Suppression des quasi-doublons du dataset en comparant la similarité de Jaccard sur les tokens. |
| **Rôle** | Empêche des paires quasi-identiques d'apparaître à la fois dans train et test → réduit le **data leakage**. |
| **Formule** | `Jaccard(A,B) = |A ∩ B| / |A ∪ B|` · doublon si `Jaccard ≥ threshold` |
| **Implémentation** | `dataset.py` · `dedup.enabled: true` · `jaccard_threshold: 0.95` |
| **Cours MIT** | L1 — Jaccard Similarity |

---

### 6.7 strip_html & normalize_phone
| Champ | Contenu |
|-------|---------|
| **Définition** | `strip_html` : supprime les balises HTML des descriptions. `normalize_phone` : normalise les numéros de téléphone (supprime parenthèses, tirets, espaces). |
| **Rôle** | Nettoyage spécifique au dataset → réduit le bruit textuel → meilleure qualité des embeddings. |
| **Valeurs** | `strip_html = true` (amazon seulement — descriptions avec HTML) · `normalize_phone = true` (restaurants seulement — numéros de téléphone clé) |
| **Cours MIT** | L1 — Feature Engineering |

---

### 6.8 tfidf_use_dual (Dual Vectorizer)
| Champ | Contenu |
|-------|---------|
| **Définition** | Concaténation de deux vectorizers TF-IDF : `char_wb [2,4]` (n-grammes de caractères) + `word [1,2]` (unigrammes et bigrammes de mots). |
| **Rôle** | Le vectorizer `char_wb` capte les motifs de caractères (fautes de frappe). Le vectorizer `word` capte la sémantique globale. Ensemble, ils récupèrent des FN que chacun rate seul (ex: "apple remote" / "delphi 2006"). |
| **Implémentation** | `tfidf.py` — `_build_dual_vectorizer()` → concat features → MLP |
| **Valeur** | `true` uniquement pour amazon-google · `false` pour restaurants (déjà excellent avec char seul) |
| **Cours MIT** | L1 — Feature Engineering |

---

### 6.9 Zéro Data Leakage (Split sur Records)
| Champ | Contenu |
|-------|---------|
| **Définition** | Le split train/val/test est effectué **sur les enregistrements (records)**, puis les paires sont générées à partir de chaque split — jamais à partir du dataset global. |
| **Rôle** | Garantit qu'aucun enregistrement n'apparaît dans deux splits différents → les métriques de validation reflètent la vraie généralisation. |
| **Anti-pattern interdit** | Générer toutes les paires puis splitter → les deux membres d'une paire test peuvent être dans train |
| **Implémentation** | `dataset.py` — `_split_records_*()` → `_generate_pairs(df_train)` + `_generate_pairs(df_val)` + `_generate_pairs(df_test)` séparément |
| **Règle spécification projet** | P8 — immuable |
| **Cours MIT** | L2 — Zero Data Leakage |

---

### 6.10 Cache Vocabulaire
| Champ | Contenu |
|-------|---------|
| **Définition** | Sauvegarde des IDs tokenisés (`.pt`) et du vectorizer TF-IDF (`.pkl`) pour éviter de recalculer à chaque run. |
| **Rôle** | Réduit le temps de démarrage de plusieurs minutes à quelques secondes. Partagé entre CPU/MPS/GPU. |
| **Implémentation** | `results/{ds}/cache/` — `preprocessor.py` · `clear_on_vocab_change: true` (régénère si vocab change) |
| **Règle** | ❌ Ne jamais supprimer `results/{ds}/cache/` — règle P22 spécification projet |

---

## 7 — Sampling & Mines Négatives

---

### 7.1 Hard Negative Mining (HNM)
| Champ | Contenu |
|-------|---------|
| **Définition** | Sélection des exemples **négatifs les plus difficiles** — ceux que le modèle confond presque avec des positifs (scores proches du seuil). |
| **Rôle** | Force le modèle à affiner ses frontières de décision → améliore le score_gap. Particulièrement utile quand le modèle collapse (score_gap < 0.10). |
| **Implémentation** | `trainer.py` — `_mine_hard_negatives()` · activé après `mining_start_epoch` epochs (laisser le modèle se stabiliser d'abord) |
| **Valeurs** | `mining_start_epoch = 5` (ngram_bilstm restaurants) · `10` (char_cnn · char_phonetic · char_transformer) |
| **Modèles concernés** | char_cnn (restaurants) · ngram_bilstm (restaurants) · char_phonetic (amazon) · char_transformer (amazon) · rnn_attention (amazon) |
| **Cours MIT** | L2 — Hard Negative Mining |

---

### 7.2 Semi-Hard Sampling
| Champ | Contenu |
|-------|---------|
| **Définition** | Sélection d'exemples négatifs qui partagent un attribut commun (même catégorie, même fabricant) → plus difficiles que les négatifs aléatoires mais pas les pires. |
| **Rôle** | Augmente la difficulté de l'entraînement de manière contrôlée → meilleure discrimination sur les cas ambigus. |
| **Implémentation** | `dataset.py` · `semi_hard_sampling.field` → stratification lors de la génération des paires |
| **Valeurs** | `field = "category"` (restaurants) · `field = "manufacturer"` (amazon) |
| **Cours MIT** | L2 — Semi-Hard Sampling |

---

### 7.3 seed = 42
| Champ | Contenu |
|-------|---------|
| **Définition** | Graine fixe pour tous les générateurs aléatoires : Python `random`, `numpy`, `torch`, `torch.cuda`. |
| **Rôle** | **Reproductibilité totale** — le même run produit exactement les mêmes résultats. Indispensable pour comparer des expériences. |
| **Implémentation** | `config.py` · `reset_parameters(seed=42)` dans SiameseBase (règle R03) · `torch.manual_seed(42)` partout |
| **Règle** | ❌ Modifier seed = bug — règle P5 + P22 spécification projet |
| **Cours MIT** | L1 — Reproductibilité |

---

## 8 — Évaluation Robuste (ROBUST-A/B/C)

Ces trois mécanismes adressent la **fragilité statistique** des petits jeux de test (38 paires restaurants, 60 paires amazon) où 1 paire flip = 2.6 % d'erreur.

---

### 8.1 ROBUST-A — Bootstrap CI (Confidence Interval)
| Champ | Contenu |
|-------|---------|
| **Définition** | Rééchantillonnage stratifié avec remise du jeu de test, n=1000 fois. Calcul du composite sur chaque échantillon → distribution empirique → IC 95 % par la méthode percentile. |
| **Rôle** | **Quantifie l'incertitude** de la métrique composite sur un petit jeu de test. Un score `0.95 [0.88, 0.98]` est plus informatif que `0.95` seul. |
| **Formule** | `CI_lower = percentile(composites_bootstrap, 2.5)` · `CI_upper = percentile(composites_bootstrap, 97.5)` |
| **Implémentation** | `evaluator.py` L354 — `compute_bootstrap_ci()` · activé par défaut (code default=True, aucun YAML requis) |
| **Sortie** | Champs dans `run_report.json` : `ci_composite`, `ci_lower`, `ci_upper`, `n_bootstrap=1000`, `ci_level=0.95` |
| **Cours MIT** | L2 — Bootstrap CI / Inférence statistique |

---

### 8.2 ROBUST-B — K-Fold Cross-Validation
| Champ | Contenu |
|-------|---------|
| **Définition** | Division du dataset en K parties égales. Entraîner K fois, chaque fois en utilisant K-1 parties pour l'entraînement et 1 pour la validation → résultat = `composite_mean ± std`. |
| **Rôle** | Remplace le score ponctuel par une **estimation plus stable**. Réduit la variance due à un split particulièrement favorable ou défavorable. |
| **Règle anti-leakage** | Le vocabulaire est construit uniquement sur `df_train` du fold courant. Cache isolé par fold. |
| **Implémentation** | `config.py` L101 — attributs runtime `cv_fold_idx` et `cv_n_folds` (injectés par le CV runner) · mode `cv_fold{k}` reconnu par Config |
| **Cache** | `results/{ds}/cache/cv{K}_fold{k}/` — isolé par fold |
| **Exemple** | tfidf restaurants → `CV 0.958 ± 0.025` sur 5 folds |
| **Cours MIT** | L2 — K-Fold Cross-Validation |

---

### 8.3 ROBUST-C — Mapping-Level Split (Amazon)
| Champ | Contenu |
|-------|---------|
| **Définition** | Split du dataset Amazon-Google basé sur les **composantes connexes du graphe de mappings** (arêtes = paires positives amazon↔google) plutôt qu'un split indépendant par source. |
| **Rôle** | Garantit qu'une entité Amazon ne peut pas être dans train ET dans test via deux paires différentes → **zéro leakage entité** sur le dataset hétérogène. |
| **Problème résolu** | L'ancien split `per_source` (70/15/15 indépendant par source) pouvait avoir amazon_A dans train via (amazon_A, google_B) et dans test via (amazon_A, google_C). |
| **Implémentation** | `dataset.py` L600 — `_split_records_heterogeneous()` · `split.heterogeneous_strategy: mapping_level` dans YAML |
| **Bénéfice quantifié** | ~196 positifs dans le test set au lieu de ~20 avec l'ancien split |
| **Cours MIT** | L2 — Leakage / Split hétérogène |

---

## 9 — Métriques & Décision

---

### 9.1 Composite Score (Métrique principale)
| Champ | Contenu |
|-------|---------|
| **Définition** | Combinaison linéaire pondérée de trois métriques : AUC, F1 et Recall. |
| **Formule** | **`composite = 0.40 × AUC + 0.40 × F1 + 0.20 × Recall`** |
| **Rôle** | Métrique de décision unique pour comparer les modèles et les losses. AUC mesure la capacité de ranking (indépendant du seuil). F1 mesure l'équilibre précision/rappel. Recall pénalise les FN (matches manqués critiques). |
| **Règle** | ❌ Formule IMMUABLE — modifier = bug (P5, P22 spécification projet) |
| **Cours MIT** | L1 — AUC/ROC · F1 · Recall |

---

### 9.2 AUC-ROC
| Champ | Contenu |
|-------|---------|
| **Définition** | Area Under the ROC Curve — probabilité que le modèle classe un positif aléatoire au-dessus d'un négatif aléatoire. |
| **Rôle** | Mesure la qualité de **ranking** du modèle, indépendante du seuil. `AUC=1.0` = parfait · `AUC=0.5` = aléatoire. |
| **Formule** | `AUC = P(score(match) > score(non-match))` |
| **Cours MIT** | L1 — AUC/ROC |

---

### 9.3 F1 Score
| Champ | Contenu |
|-------|---------|
| **Définition** | Moyenne harmonique de la précision et du rappel : `F1 = 2 × P × R / (P + R)`. |
| **Rôle** | Équilibre entre éviter les faux positifs (précision) et les faux négatifs (rappel). Métrique de choix pour les datasets déséquilibrés. |
| **Cours MIT** | L1 — Métriques de classification |

---

### 9.4 Threshold (Seuil de décision)
| Champ | Contenu |
|-------|---------|
| **Définition** | Valeur au-dessus de laquelle le score de similarité est classifié comme "match" (1) plutôt que "non-match" (0). |
| **Rôle** | Contrôle le trade-off Précision/Recall. Seuil élevé → plus précis mais plus de FN. Seuil bas → plus de recall mais plus de FP. |
| **Calibration** | Dérivé du `best_threshold_info` (seuil optimal F1 calculé post-hoc sur le test set). Enregistré dans le YAML par modèle et par dataset. |
| **Bug corrigé** | Était hardcodé à 0.80 global dans `evaluator.py` L114 — ignorait les YAML. Fix: `Evaluator(config, model_name)` lit `models.{model}.training.threshold`. |
| **Valeurs** | Plage `[0.65, 0.85]` selon modèle × dataset (voir §2 P6 spécification projet) |
| **Cours MIT** | L1 — Threshold Calibration |

---

### 9.5 Score Gap
| Champ | Contenu |
|-------|---------|
| **Définition** | Différence entre le score moyen sur les paires positives et le score moyen sur les paires négatives. |
| **Formule** | `score_gap = mean(scores | y=1) - mean(scores | y=0)` |
| **Rôle** | Indicateur de séparabilité de l'espace d'embedding. Signal d'alerte précoce avant le F1. |
| **Interprétation** | `> 0.20` → séparation saine ✅ · `< 0.10` → COLLAPSE imminent ⚠️ → activer HNM ou augmenter margin |
| **Cours MIT** | L2 — Metric Learning / Séparation |

---

### 9.6 Statuts GOOD / OVERFIT / UNDERFIT / COLLAPSE
| Statut | Condition | Action |
|--------|-----------|--------|
| **GOOD** | composite ≥ cible · gap < gap_max | Valider → passer en tuned |
| **OVERFIT** | gap val−train > 0.20 | ↑ dropout · ↑ weight_decay · ajouter scheduler · warmup |
| **UNDERFIT** | composite < cible · ep★ trop bas | ↑ epochs · ↑ lr · ↑ capacité (hidden_dim/emb_dim) |
| **COLLAPSE** | score_gap < 0.10 · F1 < 0.05 | ↑ margin · activer HNM · vérifier NaN/temperature |

---

### 9.7 Delta (Généralisation Cross-Domain)
| Champ | Contenu |
|-------|---------|
| **Définition** | Différence de performance entre le dataset source (restaurants ou amazon) et le dataset holdout DBLP-ACM. |
| **Formule** | `delta = composite(dblp) - composite(source)` |
| **Rôle** | Mesure la **généralisation cross-domain** — un modèle qui ne généralise pas a un delta très négatif. |
| **Interprétation** | `delta > -0.05` → excellent · `delta > -0.15` → acceptable · `delta < -0.15` → sur-spécialisé |
| **Cours MIT** | L2 — Cross-Domain Generalization |

---

### 9.8 Confidence Score
| Champ | Contenu |
|-------|---------|
| **Définition** | Mesure de certitude du modèle basée sur la distance du score au seuil de décision 0.5. |
| **Formule** | `confidence = |score - 0.5|` · seuils : `low < 0.20` (incertain) · `high > 0.80` (très confiant) |
| **Rôle** | Identifie les prédictions **near-misses** (incertaines) — cas limites qui nécessitent révision humaine ou active learning. |
| **Cours MIT** | L1 — Confidence / Active Learning |

---

## 10 — MLflow & Tracking

---

### 10.1 Hiérarchie Parent/Child Runs
| Champ | Contenu |
|-------|---------|
| **Définition** | Structure MLflow : 1 Parent Run par modèle (`{model}_{mode}`) contenant 4 Child Runs (`{model}_{loss}_{mode}`) — un par fonction de perte. |
| **Rôle** | Organise les expériences de manière lisible dans l'UI MLflow. Compare les 4 losses d'un même modèle en un coup d'œil. |
| **Implémentation** | `tracker.py` — `mlflow.start_run(run_name=parent_name)` → `with mlflow.start_run(nested=True)` pour chaque loss |

---

### 10.2 MLflow Tracing (E21)
| Champ | Contenu |
|-------|---------|
| **Définition** | Enregistrement de spans temporels par epoch dans MLflow, visibles dans l'onglet "Traces" de l'UI. |
| **Rôle** | Profiling de l'entraînement : identifier quelles epochs sont lentes, détecter les bottlenecks. |
| **Implémentation** | `tracker.py` · `mlflow.tracing: true` dans YAML |

---

### 10.3 LoggedModel (E23)
| Champ | Contenu |
|-------|---------|
| **Définition** | Entité MLflow 3 qui lie le modèle (artefact `.pt`) à ses métriques de performance et à son dataset d'évaluation. |
| **Rôle** | Traçabilité complète : quel modèle → quelles métriques → sur quel dataset. |
| **Implémentation** | `tracker.py` · `mlflow.logged_model: true` dans YAML |

---

### 10.4 Optuna — TPE + MedianPruner
| Champ | Contenu |
|-------|---------|
| **Définition** | **TPE (Tree-structured Parzen Estimator)** : algorithme Bayésien pour l'optimisation d'hyperparamètres. Modélise la distribution des bons hyperparamètres à partir des essais précédents. **MedianPruner** : arrête les trials sous-performants avant la fin (pruning). |
| **Rôle** | Trouve automatiquement les meilleurs hyperparamètres en `n_trials=80` essais, bien plus efficacement qu'une grid search. |
| **Implémentation** | `tuner.py` — `optuna.create_study(sampler=TPESampler, pruner=MedianPruner)` · `deepcopy(config)` par trial (isolation totale) |
| **Valeur** | `n_trials = 80` · résultats dans `results/{device}/{ds}/optuna.db` |
| **Cours MIT** | L1+L2 — Hyperparameter Optimization |

---

### 10.5 device_label (Isolation par device)
| Champ | Contenu |
|-------|---------|
| **Définition** | Label identifiant le device de calcul : `cpu` \| `mps` \| `gpu`. Injecté dans tous les chemins de sortie. |
| **Rôle** | Permet d'entraîner sur plusieurs machines simultanément sans conflit de fichiers. Les caches vocab sont partagés (ne dépendent pas du device). |
| **Chemins** | `results/{device}/{ds}/{model}/{mode}/` · `mlruns/{device}/` · `results/{device}/{ds}/optuna.db` |
| **Cache** | `results/{ds}/cache/` — partagé CPU/MPS/GPU (même vocab, même tokenisation) |

---

## Récapitulatif — Valeurs clés par dataset

| Hyperparamètre | Restaurants | Amazon-Google |
|----------------|-------------|---------------|
| seed | 42 | 42 |
| pos_neg_ratio | 1.0 | 2.0 |
| pos_weight (BCE) | null | 3.5 |
| focal α / γ | 0.75 / 1.0 | 0.85 / 2.0 |
| contrastive margin | **2.0** | 1.5 |
| triplet margin | **0.8** | 1.0 |
| label_smoothing | 0.05 | 0.05 |
| dropout défaut | 0.3–0.5 | 0.25–0.35 |
| lr défaut | 1e-3 | 1e-3 |
| weight_decay défaut | 1e-5 | 1e-5 |
| gradient_clip | 1.0 | 1.0 |
| warmup_epochs | 5 | 5–10 |
| cosine_T0 | 40 | 40 |
| max_len_char | 128 | 192 |
| max_len_ngram | 64 | 96 |
| batch_size défaut | 16–32 | 32–64 |
| epochs BCE | 60 | 60–100 |
| patience BCE | 30 | 30–40 |
| composite cible | 0.82 | 0.75 |
| score_gap cible | > 0.20 | > 0.20 |
| heterogeneous_strategy | — | mapping_level |
| tfidf_use_dual | false | true |
| strip_html | false | true |
| normalize_phone | true | false |

---

## 11 — Architecture détaillée par modèle

> Pour chaque modèle : pipeline encode() étape par étape · couches utilisées · technique clé · paramètres actifs · rôle de chaque choix d'architecture.

---

### Modèle 1 — TF-IDF (tfidf.py) ★
**Baseline · vocab=text · needs_fit=True · température apprise**

#### Pipeline encode()
```
Texte brut
  → TF-IDF vectorizer (char_wb [2,4] + word [1,2] si dual)    features creuses
  → concat([char_features, word_features])                      si dual=True
  → _ResidualMLP(in_dim → 2×hidden → hidden → hidden)          réduction dense
      ├─ main : Linear → LayerNorm → ReLU → Dropout
      │         Linear → LayerNorm → ReLU → Dropout
      │         Linear(hidden→hidden)
      └─ skip : Linear(in_dim→hidden, bias=False)
  → ReLU + Dropout
  → F.normalize(emb, p=2, dim=1)                                [batch, 128]
```

#### forward() — score final (override tfidf + char_cnn uniquement)
```
score = sigmoid(temperature × cosine(emb_a, emb_b))
  temperature ∈ [0.1, 5.0] — nn.Parameter appris par backprop
  (au lieu de (cosine+1)/2 des autres modèles)
```

#### Couches et techniques

| Couche / Technique | Classe PyTorch | Rôle |
|--------------------|---------------|------|
| TF-IDF char_wb [2,4] | `TfidfVectorizer(analyzer='char_wb')` | Extrait les n-grammes de caractères avec padding — robuste aux fautes de frappe |
| TF-IDF word [1,2] | `TfidfVectorizer(analyzer='word')` | Capture les unigrammes et bigrammes de mots — sémantique globale (amazon seulement) |
| sublinear_tf | param vectorizer | `tf → 1 + log(tf)` — atténue les termes très fréquents |
| Dual vectorizer | concat features | char_wb + word concaténés → `in_dim = 10000 + 8000 = 18000` (amazon) |
| Skip Connection | `nn.Linear(in_dim, hidden, bias=False)` | `out = main(x) + skip(x)` — gradient stable dans le MLP profond |
| LayerNorm | `nn.LayerNorm(dim)` | Normalise par feature (fonctionne avec batch_size=1, contrairement à BatchNorm) |
| ReLU | `nn.ReLU()` | Activation non-linéaire — introduit la capacité d'approximation universelle |
| Dropout | `nn.Dropout(0.5)` restaurants · `0.3` amazon | Régularisation — désactive des neurones aléatoirement à chaque forward |
| Temperature scaling | `nn.Parameter(torch.tensor(2.0))` + clamp[0.1,5.0] | Contrôle la netteté de la distribution cosine → score `σ(t×cos)` |

#### Paramètres clés
- `hidden_dim = 256` (restaurants) · `128` (amazon)
- `dropout = 0.5` (restaurants) · `0.3` (amazon)
- `temperature_init = 2.0`
- `lr = 1e-4` (le plus bas — MLP post-fit, convergence rapide)
- `warmup_epochs = 0` (pas de warmup — TF-IDF features déjà normalisées)

---

### Modèle 2 — Char-CNN (char_cnn.py) ★★
**Conv1D multi-kernel · char · mix_pool · température · BN per-Conv**

#### Pipeline encode()
```
ids [batch, 128]
  → Embedding(100, 64, padding_idx=0)            [batch, 128, 64]
  → permute(0,2,1)                                [batch, 64, 128]   format Conv1d
  Pour chaque kernel k ∈ {2, 3, 4, 5} :
    → Conv1d(64, 64, kernel_size=k) + ReLU        [batch, 64, 128-k+1]
    → _mix_pool_cnn()                             [batch, 128]
        max_pool = max(dim=2)                     [batch, 64]
        mean_pool = mean(dim=2, non-PAD)          [batch, 64]
        concat([max, mean])                       [batch, 128]
    → BatchNorm1d(128)                            normalise après mix_pool
  → concat(4 kernels)                             [batch, 512 = 64×2×4]
  → BatchNorm1d(512)                              normalise le concat global
  → Linear(512 → 128) + ReLU                     projection
  → skip : Linear(512 → 128, bias=False)          skip connection
  → out = proj(x) + skip(x)
  → Dropout(0.4)
  → F.normalize(emb, p=2, dim=1)                 [batch, 128]
```

#### Couches et techniques

| Couche / Technique | Classe PyTorch | Rôle |
|--------------------|---------------|------|
| Embedding | `nn.Embedding(100, 64, padding_idx=0)` | Vecteur dense par caractère — PAD=0 → gradient nul |
| Conv1d × 4 | `nn.Conv1d(64, 64, kernel_size=k)` k∈{2,3,4,5} | Capte les bi/tri/tétra/penta-grammes en parallèle — détection locale de motifs |
| Max Pooling | `torch.max(dim=2)` | Extrait la feature la plus saillante sur toute la séquence |
| Mean Pooling | `torch.mean(dim=2)` masqué | Représentation globale de la séquence (non-PAD) |
| Mix Pool (max+mean) | concat([max, mean]) | Capture à la fois l'activation maximale ET la distribution moyenne |
| Per-Conv BatchNorm1d | `nn.BatchNorm1d(128)` ×4 | Normalise chaque kernel indépendamment — stabilise le gradient entre kernels |
| Global BatchNorm1d | `nn.BatchNorm1d(512)` | Normalise les 512 features concaténées avant projection |
| Skip Connection | `nn.Linear(512, 128, bias=False)` | `out = proj + skip` — gradient stable, identité apprise facilement |
| Temperature scaling | `nn.Parameter(2.0)` clamp[0.1,5.0] | Score `σ(t×cos)` — remplace la formule base `(cos+1)/2` |
| Kaiming Normal init | `nn.init.kaiming_normal_` | Init optimale pour ReLU — variance calibrée par la profondeur |
| nn.ModuleList | conteneur des Conv + BN | Permet l'itération et le reset propre des 4 kernels |

#### Paramètres clés
- `emb_dim = 64` (restaurants) · **`128`** (amazon — augmenté pour corriger UNDERFIT score_gap=0.09)
- `num_kernels = 64` · `kernel_sizes = [2, 3, 4, 5]`
- `dropout = 0.4`
- `temperature_init = 2.0`
- `hard_negative_mining = true` (restaurants)

---

### Modèle 3 — Ngram-CNN (ngram_cnn.py) ★★
**Clone de char_cnn · vocab=ngram [2,3] · emb_dim=128**

#### Pipeline encode()
Identique à char_cnn avec :
- `Embedding(5000, 128)` au lieu de `Embedding(100, 64)` — trigrammes de caractères
- `max_len = 64` (restaurants) · `96` (amazon) — séquences ngram plus courtes
- `concat_dim = 128×2×4 = 1024` au lieu de 512

#### Différences vs char_cnn

| Point | char_cnn | ngram_cnn |
|-------|---------|---------|
| vocab | char · 100 tokens | n-gram · 5000 tokens |
| emb_dim | 64 (rest.) / 128 (amz) | 128 |
| tokens représentés | caractères individuels | bi/tri-grammes de char |
| robustesse | fautes char-à-char | motifs de sous-mots |
| concat_dim | 512 (rest.) / 1024 (amz) | 1024 |

---

### Modèle 4 — Char-LSTM (char_lstm.py) ★★★
**LSTM unidirectionnel · char · concat_mean_max · BPTT**

#### Pipeline encode()
```
ids [batch, 128]
  → Embedding(100, 64, padding_idx=0)             [batch, 128, 64]
  → nn.LSTM(64, 128, num_layers=2,
            batch_first=True, dropout=0.3)
      → out       [batch, 128, 128]   états cachés toutes positions
      → h_n       [2, batch, 128]     dernier état caché (non utilisé)
  → _concat_mean_max(out, mask)
      max_pool  = max(out, dim=1)                 [batch, 128]
      mean_pool = masked_mean(out, mask, dim=1)   [batch, 128]
      concat([max, mean])                          [batch, 256]
  → Linear(256 → 128) + ReLU
  → Dropout(0.3)
  → F.normalize(emb, p=2, dim=1)                  [batch, 128]
```

#### Couches et techniques

| Couche / Technique | Classe PyTorch | Rôle |
|--------------------|---------------|------|
| LSTM | `nn.LSTM(input=64, hidden=128, layers=2)` | Mémoire à long terme via gates : forget · input · output + cell state `c_t` |
| Forget Gate | `f_t = σ(W_f·[h_{t-1}, x_t] + b_f)` | Décide ce que le réseau oublie de la mémoire précédente |
| Input Gate | `i_t = σ(W_i·[h_{t-1}, x_t])` | Décide quelles nouvelles infos ajouter à la mémoire |
| Output Gate | `o_t = σ(W_o·[h_{t-1}, x_t])` | Décide quoi exposer comme état caché `h_t` |
| Cell State `c_t` | mémoire explicite | Vecteur de mémoire long-terme — transporte l'info sur toute la séquence |
| BPTT | Backpropagation Through Time | Gradient calculé sur la séquence temporelle entière — apprend les dépendances longues |
| num_layers=2 | couches empilées | LSTM profond — représentations hiérarchiques |
| Dropout inter-layers | param LSTM `dropout=0.3` | Régularisation entre les 2 couches LSTM |
| concat_mean_max | custom | Agrège séquence → vecteur fixe en capturant max ET moyenne |

#### Paramètres clés
- `emb_dim = 64` · `hidden_dim = 128` · `num_layers = 2`
- `epochs_triplet = 60` (amazon — augmenté UNDERFIT ep★=3)
- `patience_triplet = 20` (amazon)
- `threshold = 0.85` (restaurants) · `0.65` (amazon)

---

### Modèle 5 — Ngram-LSTM (ngram_lstm.py) ★★★
**Clone de char_lstm · vocab=ngram · emb_dim=128**

#### Différences vs char_lstm

| Point | char_lstm | ngram_lstm |
|-------|---------|---------|
| vocab | char · 100 tokens | n-gram · 5000 tokens |
| emb_dim | 64 | 128 |
| LSTM input | 64 | 128 |
| max_len | 128 / 192 | 64 / 96 |
| concat_dim | 256 | 256 (hidden=128 identique) |
| dropout amazon | 0.3 | **0.30** (↑ de 0.25 — OVERFIT corrigé) |
| weight_decay amazon | 1e-5 | **5e-5** (↑ — OVERFIT corrigé) |

Architecture LSTM identique (forget/input/output gates + cell state + BPTT).

---

### Modèle 6 — Char-BiLSTM (char_bilstm.py) ★★★★
**BiLSTM bidirectionnel · char · R-Drop · Gradient Accumulation**

#### Pipeline encode()
```
ids [batch, 128]
  → Embedding(100, 64, padding_idx=0)            [batch, 128, 64]
  → nn.LSTM(64, 128, num_layers=2,
            bidirectional=True, batch_first=True,
            dropout=0.3)
      Forward  LSTM : gauche → droite            [batch, 128, 128]
      Backward LSTM : droite → gauche            [batch, 128, 128]
      → concat                                   [batch, 128, 256]
  → _concat_mean_max(out, mask)
      max_pool  = max(dim=1)                     [batch, 256]
      mean_pool = masked_mean(dim=1)             [batch, 256]
      concat([max, mean])                         [batch, 512]
  → Linear(512 → 128) + ReLU
  → Dropout(0.35)
  → F.normalize(emb, p=2, dim=1)                [batch, 128]
```

#### Couches et techniques

| Couche / Technique | Classe PyTorch | Rôle |
|--------------------|---------------|------|
| BiLSTM | `nn.LSTM(bidirectional=True)` | Traite la séquence dans les deux sens → contexte passé ET futur pour chaque token |
| Forward LSTM | état gauche→droite | Capture les dépendances du passé (ce qui précède le token courant) |
| Backward LSTM | état droite→gauche | Capture les dépendances futures (ce qui suit) |
| concat forward+backward | dim=-1 | `[batch, seq, hidden*2]` — représentation complète bidirectionnelle |
| concat_mean_max | custom | Aggrège `[batch, seq, 256]` → `[batch, 512]` |
| R-Drop (KL) | `F.kl_div()` | Deux forwards avec dropout → KL(p1‖p2) ajouté à la loss — régularisation forte |
| rdrop_alpha=0.1 | param YAML | Poids de la pénalité KL dans la loss totale |
| Gradient Accumulation | `grad_accum=4` | `optimizer.step()` tous les 4 mini-batches → batch effectif = 16×4=64 |

#### Paramètres clés
- `emb_dim = 64` · `hidden_dim = 128` (projection `512→128`)
- `dropout = 0.35` (amazon — ↑ de 0.25 pour corriger OVERFIT gap_tv+0.30)
- `weight_decay = 5e-5` (amazon — ↑ de 1e-5)
- `epochs_contrastive = 80` (amazon — ↑ UNDERFIT ep★=4)
- `rdrop_alpha = 0.1` · `gradient_accumulation = 4`

---

### Modèle 7 — Ngram-BiLSTM (ngram_bilstm.py) ★★★★
**Clone de char_bilstm · vocab=ngram · emb_dim=128**

#### Différences vs char_bilstm

| Point | char_bilstm | ngram_bilstm |
|-------|-----------|------------|
| vocab | char · 100 | n-gram · 5000 |
| emb_dim | 64 | 128 |
| LSTM input | 64 | 128 |
| concat_dim proj | 512→128 | 512→128 (identique) |
| HNM restaurants | false | **true** + `mining_start_epoch=5` |
| threshold rest. | 0.85 | **0.75** (recalibré) |

Architecture BiLSTM + R-Drop + Gradient Accumulation identiques.

---

### Modèle 8 — Ngram-RNN / GRU (ngram_rnn.py) ★★★
**GRU léger · unidirectionnel · vocab=ngram · 2 couches**

#### Pipeline encode()
```
ids [batch, 64]
  → Embedding(5000, 128, padding_idx=0)            [batch, 64, 128]
  → nn.GRU(128, 128, num_layers=2,
            bidirectional=False, batch_first=True,
            dropout=0.3)
      → out    [batch, 64, 128]   états cachés toutes positions
  → _concat_mean_max(out, mask)
      max_pool  = max(dim=1)                       [batch, 128]
      mean_pool = masked_mean(dim=1)               [batch, 128]
      concat                                        [batch, 256]
  → Linear(256 → 128) + ReLU
  → Dropout(0.3)
  → F.normalize(emb, p=2, dim=1)                   [batch, 128]
```

#### GRU vs LSTM — différences fondamentales

| Aspect | LSTM | GRU (ce modèle) |
|--------|------|----------------|
| Gates | 3 : forget · input · output | 2 : reset · update |
| Cell state | Oui — `c_t` séparé | Non — tout dans `h_t` |
| Paramètres | Plus nombreux | **Moins nombreux** (~25% de moins) |
| Convergence | Plus lente | **Plus rapide** |
| Performance | Meilleure sur longues séquences | Comparable sur séquences courtes |
| Update Gate | — | `z_t = σ(W_z·[h_{t-1}, x_t])` — décide quelle fraction de l'ancien état conserver |
| Reset Gate | — | `r_t = σ(W_r·[h_{t-1}, x_t])` — décide quelle fraction oublier |

#### Paramètres clés
- `emb_dim = 128` · `hidden_dim = 128` · `num_layers = 2`
- `threshold = 0.80` (restaurants) · `0.75` (amazon)
- `triplet_margin = 0.8` (restaurants — ↑ de 0.5 pour corriger COLLAPSE sgap=0.03)

---

### Modèle 9 — RNN Attention / BiGRU+Attention (rnn_attention.py) ★★★★
**BiGRU + MultiheadAttention self-attention · vocab=ngram · HNM**

#### Pipeline encode()
```
ids [batch, 64]
  → Embedding(5000, 128, padding_idx=0)               [batch, 64, 128]
  → nn.GRU(128, 128, num_layers=2, bidirectional=True) [batch, 64, 256]
  → MultiheadAttention(embed_dim=256, num_heads=4,
                        key_padding_mask=pad_mask)
      Q = K = V = BiGRU_output                         self-attention
      → attn_out                                        [batch, 64, 256]
  → LayerNorm(256)                                     stabilise post-attention
  → _mean_pool(attn_out, mask)                         [batch, 256]
  → Linear(256 → 128) + ReLU
  → Dropout(0.3)
  → F.normalize(emb, p=2, dim=1)                       [batch, 128]
```

#### Couches et techniques

| Couche / Technique | Classe PyTorch | Rôle |
|--------------------|---------------|------|
| BiGRU | `nn.GRU(bidirectional=True)` | Contexte passé ET futur — représentation riche [batch, seq, 256] |
| MultiheadAttention (self) | `nn.MultiheadAttention(256, num_heads=4)` | Q=K=V : chaque token s'attend à tous les autres — pondération contextuelle |
| num_heads=4 | param attention | 4 sous-espaces d'attention parallèles → diversité des représentations apprises |
| key_padding_mask | masque booléen | Tokens PAD exclus de l'attention — pas d'influence sur les scores `(True=ignoré)` |
| LayerNorm post-attention | `nn.LayerNorm(256)` | Normalise la sortie de l'attention — stabilise l'entraînement |
| mean_pool | `_mean_pool(attn_out, mask)` | Agrège les sorties attention pondérées (attention fournit déjà la pondération) |
| HNM | `hard_negative_mining=true` | Mine les négatifs difficiles → améliore le score_gap |

#### Self-Attention QKV — formule
```
Attention(Q, K, V) = softmax( Q·K^T / √d_k ) · V
```
- `Q = K = V = BiGRU_output` → auto-attention : chaque token se compare à tous
- `√d_k` : facteur de normalisation (d_k = 256/4 = 64 par tête)
- `softmax` : distribution de poids normalisée → somme = 1

#### Paramètres clés
- `emb_dim = 128` · `hidden_dim = 128` · `num_heads = 4` · `num_layers = 2`
- `epochs_bce = 100` (amazon — ↑ UNDERFIT ep★=5)
- `patience_bce = 40` (amazon)
- `threshold = 0.85` (restaurants) · `0.70` (amazon)

---

### Modèle 10 — Char-Transformer (char_transformer.py) ★★★★★
**Transformer Pre-LN · char · BOS/EOS · CLS token · Sinusoidal PE**

#### Pipeline encode()
```
ids [batch, 130]  (128 + BOS + EOS)
  → Embedding(100, 128, padding_idx=0)               [batch, 130, 128]
  → SinusoidalPositionalEncoding(dropout=0.1)
      PE(pos, 2i)   = sin(pos / 10000^(2i/128))       fixe, register_buffer
      PE(pos, 2i+1) = cos(pos / 10000^(2i/128))
      x = emb + PE                                    [batch, 130, 128]
  → prepend cls_token (nn.Parameter)                  [batch, 131, 128]
  → TransformerEncoder(
        TransformerEncoderLayer(
          d_model=128, nhead=4,
          dim_feedforward=256,
          dropout=0.25,
          norm_first=True,         ← Pre-LN
          batch_first=True),
        num_layers=2,
        norm=LayerNorm(128))
      src_key_padding_mask = (ids == 0)               PAD masqué
      → [batch, 131, 128]
  → cls_token output [pos=0]                          [batch, 128]
  → Linear(128 → 128) + ReLU + Dropout
  → F.normalize(emb, p=2, dim=1)                      [batch, 128]
```

#### Couches et techniques

| Couche / Technique | Classe PyTorch | Rôle |
|--------------------|---------------|------|
| BOS / EOS tokens | indices 2 et 3 (FIXE) | Délimiteurs de séquence — le Transformer reconnaît début et fin |
| CLS token | `nn.Parameter(torch.zeros(1,1,128))` | Token appris prépendu — agrège la représentation globale de la séquence |
| Sinusoidal PE | `register_buffer("pe", pe)` | Encode la position de chaque token — fixe, pas de paramètre, généralise à longueurs inconnues |
| TransformerEncoderLayer | `nn.TransformerEncoderLayer` | 1 couche = Self-Attention + Feed-Forward + LayerNorm |
| Pre-LN (norm_first=True) | `norm_first=True` | LayerNorm AVANT l'attention (vs Post-LN) → gradient plus stable, entraînement plus fiable |
| src_key_padding_mask | masque `(ids==0)` | Tokens PAD ignorés dans tous les calculs d'attention |
| MultiheadAttention (4 têtes) | `nhead=4` | 4 projections parallèles — chaque tête capte un type de dépendance différent |
| dim_feedforward=256 | FFN interne | `Linear(128→256) + ReLU + Linear(256→128)` dans chaque couche |
| LayerNorm finale | `nn.LayerNorm(128)` | Normalise la sortie du stack de Transformers |
| cls_token pooling | `output[:, 0, :]` | Utilise le token CLS (position 0) comme représentation globale — pas de pooling |
| Xavier init | `nn.init.xavier_normal_` | Init optimale pour les Linear sans ReLU |

#### Paramètres clés
- `emb_dim = hidden_dim = 128` · `num_heads = 4` · `num_layers = 2`
- `dim_feedforward = 256` · `use_bos_eos = true` (unique dans les 11 modèles)
- `pool_type = cls_token`
- `epochs_contrastive = 80` (amazon — ↑ UNDERFIT ep★=4)
- `threshold = 0.85` (restaurants) · `0.75` (amazon)
- `warmup_epochs = 10` · `lr = 3e-4`

---

### Modèle 11 — Char-Phonetic (char_phonetic.py) ★★★★★
**EmbeddingBag dual-path · char + phonétique Soundex/Metaphone**

#### Pipeline encode()
```
ids [batch, max_len_char]
  ┌─────────────── PATH 1 : Char ───────────────────────────┐
  │ EmbeddingBag(100, 64, mode='mean', padding_idx=0)        │
  │   → mean de tous les char_emb de la séquence             │
  │   → char_emb [batch, 64]                                 │
  └─────────────────────────────────────────────────────────┘
  ┌─────────────── PATH 2 : Phonétique ────────────────────┐
  │ phonetic_map : char_idx → class Soundex (0-7)           │
  │   register_buffer (non appris, déterministe)             │
  │   classes : 1=voyelles · 2=labiales · 3=sifflantes       │
  │             4=dentales · 5=latérale · 6=nasales · 7=rhot.│
  │ phonetic_ids = phonetic_map[ids]                         │
  │ EmbeddingBag(8, 64, mode='mean', padding_idx=0)          │
  │   → mean des phonetic_emb de la séquence                 │
  │   → phonetic_emb [batch, 64]                             │
  └─────────────────────────────────────────────────────────┘
  → concat([char_emb, phonetic_emb])                 [batch, 128]
  → Linear(128 → 128) + ReLU + Dropout(0.3)
  → F.normalize(emb, p=2, dim=1)                     [batch, 128]
```

#### Couches et techniques

| Couche / Technique | Classe PyTorch | Rôle |
|--------------------|---------------|------|
| EmbeddingBag (char) | `nn.EmbeddingBag(100, 64, mode='mean')` | Bag-of-chars avec mean pooling intégré — représentation char sans ordre |
| phonetic_map | `register_buffer` LongTensor [100] | Table de correspondance char_idx → classe Soundex (0-7) — déterministe, non appris |
| EmbeddingBag (phonétique) | `nn.EmbeddingBag(8, 64, mode='mean')` | 8 embeddings — un par classe phonétique Soundex |
| Soundex groupes | groupes consonantiques | B/F/P/V → classe 2 · D/T → classe 4 · L → classe 5 · M/N → classe 6... |
| Prototypes Soundex init | `_build_phonetic_prototypes()` | Init les 8 phonetic embeddings avec des vecteurs orthogonaux → classes distinctes dès le départ |
| Metaphone | validation qualité | Utilisé pour vérifier que "Smith"/"Smyth" ont le même code — test unitaire |
| Dual path concat | `torch.cat([char, phonetic], dim=1)` | Fusionne représentation orthographique + phonétique → complémentaires |
| register_buffer | non-paramètre entraînable | phonetic_map sauvegardé dans state_dict mais non modifié par backprop |
| HNM amazon | `hard_negative_mining=true` | Exemples durs → améliore séparation phonétique sur noms similaires |

#### Avantage phonétique

```
"McDonald"  → Soundex M235  → phonetic_emb ≈ "McDonald"
"MacDonald" → Soundex M235  → phonetic_emb ≈ "McDonald"
  → similarité élevée même si orthographe différente
```

#### Paramètres clés
- `char_dim = phonetic_dim = hidden_dim // 2 = 64`
- `phonetic_methods = [soundex, metaphone]`
- `dropout = 0.3` · `lr = 1e-4` · `warmup_epochs = 10`
- `scheduler = cosine`
- `HNM = true` (amazon) + `mining_start_epoch = 10`
- `threshold = 0.70` (restaurants) · `0.75` (amazon)

---

## 12 — Vue synthétique : techniques par modèle

| Technique | tfidf | char_cnn | ngram_cnn | char_lstm | ngram_lstm | char_bilstm | ngram_bilstm | ngram_rnn | rnn_attn | char_transf | char_phon |
|-----------|:-----:|:--------:|:---------:|:---------:|:----------:|:-----------:|:------------:|:---------:|:--------:|:-----------:|:---------:|
| TF-IDF vectorizer | ✓ | — | — | — | — | — | — | — | — | — | — |
| Dual vectorizer | ✓(amz) | — | — | — | — | — | — | — | — | — | — |
| Skip Connection | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — |
| Conv1D multi-kernel | — | ✓ | ✓ | — | — | — | — | — | — | — | — |
| Max Pooling | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — |
| Mix Pool (max+mean) | — | ✓ | ✓ | — | — | — | — | — | — | — | — |
| concat_mean_max | — | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — |
| Mean Pool (masked) | — | — | — | — | — | — | — | — | ✓ | — | — |
| cls_token Pool | — | — | — | — | — | — | — | — | — | ✓ | — |
| EmbeddingBag | — | — | — | — | — | — | — | — | — | — | ✓ |
| Per-Conv BatchNorm | — | ✓ | ✓ | — | — | — | — | — | — | — | — |
| LayerNorm | ✓ | — | — | — | — | — | — | — | ✓ | ✓ | — |
| LSTM (uni) | — | — | — | ✓ | ✓ | — | — | — | — | — | — |
| LSTM (bi) | — | — | — | — | — | ✓ | ✓ | — | — | — | — |
| GRU (uni) | — | — | — | — | — | — | — | ✓ | — | — | — |
| GRU (bi) | — | — | — | — | — | — | — | — | ✓ | — | — |
| MultiheadAttention | — | — | — | — | — | — | — | — | ✓ | ✓ | — |
| Sinusoidal PE | — | — | — | — | — | — | — | — | — | ✓ | — |
| BOS / EOS tokens | — | — | — | — | — | — | — | — | — | ✓ | — |
| CLS token | — | — | — | — | — | — | — | — | — | ✓ | — |
| Pre-LN (norm_first) | — | — | — | — | — | — | — | — | — | ✓ | — |
| Temperature scaling | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — |
| Phonétique Soundex | — | — | — | — | — | — | — | — | — | — | ✓ |
| Phonétique Metaphone | — | — | — | — | — | — | — | — | — | — | ✓ |
| R-Drop (KL) | — | — | — | — | — | ✓ | ✓ | — | — | — | — |
| Grad. Accumulation | — | — | — | — | — | ✓(×4) | ✓(×4) | — | — | — | — |
| HNM activé | — | ✓ | — | — | — | — | ✓ | — | ✓ | ✓ | ✓(amz) |
| Kaiming init | — | ✓ | ✓ | — | — | — | — | — | — | — | — |
| Xavier init | — | — | — | — | — | — | — | — | — | ✓ | — |
| Orthogonal init | — | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — |

---

*Fiche générée le 2026-05-23 — PFE Record Linkage — config v4 complète · Section modèles ajoutée*
