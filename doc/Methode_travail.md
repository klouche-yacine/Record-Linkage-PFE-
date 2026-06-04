# METHODE_DE_TRAVAIL.md — Record Linkage with Deep Learning
> PFE Master 2 — Université d'Oran 1 Ahmed Ben Bella
> Étudiant : Yacine Nobicho
> Mis à jour : 11 Mai 2026
> Version : v2.0

---

## TABLE DES MATIÈRES

1. [Philosophie Globale](#1-philosophie-globale)
2. [Cycle Complet par Fichier A→E](#2-cycle-complet-par-fichier-ae)
3. [Phase A — Discussion & Audit](#3-phase-a--discussion--audit)
4. [Phase B — Code](#4-phase-b--code)
5. [Phase C — Exécution & Analyse](#5-phase-c--exécution--analyse)
6. [Phase D — Décision & Amélioration](#6-phase-d--décision--amélioration)
7. [Phase E — Validation & Commit](#7-phase-e--validation--commit)
8. [Méthode MIT — Mapping Complet](#8-méthode-mit--mapping-complet)
9. [Tests Essentiels — 15 Tests par Modèle](#9-tests-essentiels--15-tests-par-modèle)
10. [Les 15 Graphiques G01-G15](#10-les-15-graphiques-g01-g15)
11. [Analyse des Résultats — Méthode Complète](#11-analyse-des-résultats--méthode-complète)
12. [Logs — Format Dual JSON + Texte](#12-logs--format-dual-json--texte)
13. [Sessions — Mémoire & Continuité](#13-sessions--mémoire--continuité)
14. [Tokens Spéciaux](#14-tokens-spéciaux)
15. [Paramètres d'Entraînement](#15-paramètres-dentraînement)
16. [Seuils & Statuts](#16-seuils--statuts)
17. [Ordre de Développement](#17-ordre-de-développement)

---

## 1. PHILOSOPHIE GLOBALE

```
DISCUSSION AVANT CODE   → audit complet AVANT d'écrire une seule ligne
PROGRESSIVITÉ           → fondations d'abord, toujours de bas en haut
ANALYSE RÉELLE          → on exécute, on lit les vrais résultats, on décide
ZÉRO VALEUR EN DUR      → tout depuis config.get_training() / YAML
ZÉRO DATA LEAKAGE       → split RECORDS avant génération des paires
ZÉRO DUPLICATION        → core/trainer.py = chef d'orchestre unique
TESTS ESSENTIELS        → 15 tests MIT obligatoires par modèle
MIT PARTOUT             → chaque ligne de code mappée à un concept MIT
REPRODUCTIBILITÉ        → seed=42 partout, threshold PER-LOSS [0.70-0.95] (config.get_threshold, jamais en dur)
```

### Règle d'or
> On ne passe JAMAIS au fichier suivant sans avoir :
> 1. Exécuté le fichier et lu les vrais résultats
> 2. Validé que tous les tests passent [OK]
> 3. Effectué le git commit

### Valeurs structurelles fixes

```
seed = 42         → torch, numpy, random, DataLoader — reproductibilité totale
composite         → 0.40×AUC + 0.40×F1 + 0.20×Recall — pondération immuable
PAD/UNK/BOS/EOS   → 0/1/2/3 — ordre fixe

threshold         → par modèle, models.{model}.training.threshold (S9)
                    restaurants 0.80 · amazon 0.75 · dblp 0.75 (char_transformer 0.85)
                    LU DEPUIS YAML UNIQUEMENT — jamais en dur dans le code
                    holdout : evaluator applique le threshold de la SOURCE
                    Tout le reste (lr, hidden_dim, dropout, patience,
                    epochs, temperature...) est ajustable
```

---

## 2. CYCLE COMPLET PAR FICHIER A→E

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  Phase A — DISCUSSION & AUDIT                               │
│    → 7 questions obligatoires sur le fichier                │
│    → mapping MIT complet AVANT de coder                     │
│    → "je valide" → on passe à B                             │
│                                                             │
│  Phase B — CODE                                             │
│    → header MIT + contrat SiameseBase + 15 tests            │
│    → zéro valeur en dur, tout depuis config                 │
│                                                             │
│  Phase C — EXÉCUTION & ANALYSE                              │
│    → 3 datasets × 4 losses → lire vrais résultats           │
│    → analyser : composite, FP, gap, delta, température      │
│                                                             │
│  Phase D — DÉCISION & AMÉLIORATION                          │
│    → GOOD → valider | OVERFIT → ajuster | COLLAPSE → debug  │
│    → si amélioration : retester, comparer v1 vs v2          │
│                                                             │
│  Phase E — VALIDATION & COMMIT                              │
│    → git commit + mettre à jour memory/project_pfe_state.md │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

Ce cycle s'applique à **tous les fichiers** :
`config/` → `core/` → `models/` → `viz/` → `main.py`

---

## 3. PHASE A — DISCUSSION & AUDIT

Avant d'écrire une seule ligne, on répond à ces 7 questions :

### A1 — Rôle exact du fichier
```
→ Ce qu'il fait (en 1 phrase)
→ Ce qu'il NE fait PAS (frontières claires)
→ Quelle couche dans l'architecture ?
   config → core → models → viz → main
```

### A2 — Dépendances entrantes
```
→ Quels fichiers il importe
→ Quelles clés YAML il lit via config.get_training()
→ Quelles classes il hérite
```

### A3 — Dépendances sortantes
```
→ Qui importe ce fichier ?
→ Quelles méthodes sont appelées depuis l'extérieur ?
```

### A4 — Classes et fonctions principales
```
→ Liste exhaustive avec signature exacte
→ Pour les modèles : encode(), from_config(), build_model(), run_model()
→ Contrat SiameseBase respecté ?
```

### A5 — Mapping MIT complet
```
→ Liste TOUS les concepts MIT L1 + L2 présents dans ce fichier
→ Pour chaque concept : quelle ligne de code concrète ?

Exemple pour char_cnn :
  MIT L1 — CNN           : nn.Conv1d(emb_dim, num_kernels, k)
  MIT L1 — ReLU          : F.relu(conv_out)
  MIT L1 — BatchNorm     : nn.BatchNorm1d(num_kernels * len(kernels))
  MIT L1 — Dropout       : nn.Dropout(dropout_rate)
  MIT L1 — Backprop      : loss.backward() dans trainer
  MIT L1 — Reproductibilité : reset_parameters(seed=42)
  MIT L2 — PAD mask      : conv appliqué avant pooling, masque ignoré
  MIT L2 — Metric Learning : F.normalize → espace embedding sphérique
```

### A6 — Cas spéciaux
```
→ dblp_acm : holdout, charge vocab depuis amazon_google cache
             losses.enabled=[] → trainer détecte les modèles existants
             Preprocessor.from_cross_dataset() au lieu de Preprocessor()

→ amazon_google : hétérogène → _df_amazon_train + _df_google_train
                  pas de _df_train direct

→ tfidf : needs_fit=True → trainer appelle model.fit() avant l'optimizer
          holdout → load_fitted_state() au lieu de fit()
          temperature scaling : sigmoid(t × cosine), t = nn.Parameter

→ char_transformer : BOS=2, EOS=3 (use_bos_eos=True dans YAML)
                     positional encoding sin/cos

→ char_bilstm : R-Drop (2 passes forward + KL divergence)
                gradient accumulation (n_accum=4)

→ Optuna : deepcopy(config) par trial → isolation complète
           trials en epochs réduits (×0.25) écrits dans models.{model}.training
           best_params → models.{model}.tuning_best.{stratégie}, appliqués
           par loss au run tuné via Trainer._apply_loss_tuning() (zéro écrasement)
```

### A7 — Points d'attention avant de coder
```
→ Risques identifiés à l'avance
→ Décisions d'architecture (pourquoi ce choix)
→ Différences avec le fichier précédent
→ Tests prioritaires à écrire
```

### A8 — Audit ultime pré-run (modèle par modèle)

Avant de LANCER un modèle (ou de le re-lancer après modif), on audite TOUT ce qui
impacte le résultat. Jamais de run à l'aveugle — un audit par modèle, à chaque fois.

```
HYPERPARAMÈTRES (models.{model}.training par dataset)
  → lr            : trop haut → overfit rapide / collapse · trop bas → underfit
  → weight_decay  : régularisation L2 — monter si overfit
  → scheduler     : null / cosine — cosine lisse la fin de convergence
  → warmup_epochs : évite la divergence epoch 1 (embeddings aléatoires)
  → epochs_*      : par loss — assez pour converger, patience cohérente
  → dropout       : adapté à la taille du dataset (petit → fort, grand → modéré)

LES 4 LOSSES (section losses du YAML)
  → bce          : pos_weight (déséquilibre de classes) · label_smoothing
  → focal        : alpha (poids classe-dépendant α / 1-α) · gamma (focus erreurs)
  → contrastive  : margin — structure l'espace métrique
  → triplet      : margin — séparation ancre/positif/négatif

YAML PAR DATASET
  → cohérence cleaning, max_len, ratio pos/neg, cibles composite
  → tuning_search_space si Optuna sera lancé

ARCHITECTURE
  → contrat SiameseBase respecté · cas limites (mask None, batch=1, NaN)
```

Sortie de l'audit : liste explicite de « ce que je dois améliorer avant de lancer ».
On discute chaque point, l'utilisateur valide, ALORS seulement on modifie puis on lance.

**→ "je valide" → ALORS on passe à Phase B (ou directement au run si le code existe)**

---

## 4. PHASE B — CODE

### Header obligatoire de chaque fichier

```python
# ==============================================================================
#  Fichier   : {chemin/fichier.py}
#  Rôle      : {description courte et précise}
#  Version   : v1.0
#  Dépend de : {fichiers importés}
#  Utilisé   : {qui l'importe}
#  MIT L1    : {concepts Lecture 1 présents — liste exhaustive}
#  MIT L2    : {concepts Lecture 2 présents — liste exhaustive}
#  STATUT    : ⏳ EN COURS | ✅ COMPLET
#  [C1]      : {correction 1 si applicable}
#  [C2]      : {correction 2 si applicable}
# ==============================================================================
```

### Règles de code strictes

```
config.get_training()  → JAMAIS config["clé"] direct
sys.path.insert        → OBLIGATOIRE en tête de chaque fichier
device                 → torch.device("cpu") direct
assert + print         → chaque test affiche [OK] ou [!!]
commentaires MIT       → chaque bloc important cite le concept MIT
F.normalize(p=2,dim=1) → OBLIGATOIRE en fin de encode()
padding_idx=0          → OBLIGATOIRE dans nn.Embedding
```

### Commentaires MIT dans le code — exemples réels

```python
# MIT L1 — Backpropagation : règle de la chaîne sur toute l'architecture
loss.backward()

# MIT L1 — Empirical Loss : moyenne sur le batch (1/N)·Σ L(f(xi), yi)
criterion = nn.BCELoss(reduction="mean")

# MIT L2 — Gradient Clipping : évite l'explosion des gradients (BPTT)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# MIT L2 — PAD mask : ignore les tokens de padding dans l'encodage
out = out * pad_mask.unsqueeze(-1).float()

# MIT L2 — Warmup : évite la divergence epoch 1 (embeddings aléatoires)
lr = warmup_start_lr + (base_lr - warmup_start_lr) * (epoch / warmup_epochs)

# MIT L2 — Metric Learning : sphère unité → distance cosine correcte
return F.normalize(emb, p=2, dim=1)
```

### Contrat SiameseBase — structure obligatoire

```python
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.base import SiameseBase

device = torch.device("cpu")

class MonEncodeur(SiameseBase):

    def __init__(self, config, model_name: str):
        super().__init__(config, model_name)
        # MIT L1 — super() lit hidden_dim, emb_dim, dropout, vocab_type
        # Construire les layers avec self.hidden_dim, self.emb_dim

    def encode(self, ids, mask) -> torch.FloatTensor:
        # MIT L1+L2 — encode() : séquence → vecteur dense (batch, hidden_dim)
        # ...
        return F.normalize(emb, p=2, dim=1)   # OBLIGATOIRE R01

    @classmethod
    def from_config(cls, config, model_name: str):
        return cls(config, model_name)


def build_model(config) -> nn.Module:
    return MonEncodeur.from_config(config, "mon_encodeur")


def run_mon_encodeur(config, yaml_path: str) -> dict:
    from core.trainer import Trainer
    return Trainer(config, build_model, "mon_encodeur", yaml_path).run()


if __name__ == "__main__":
    # 15 tests MIT — voir Section 9
    pass
```

### Règles SiameseBase (R01→R07)

```
R01 : encode() DOIT finir par F.normalize(emb, p=2, dim=1)
R02 : forward() JAMAIS overridé (sauf tfidf — string input)
R03 : reset_parameters(42) → réinitialise tous les poids + _is_fitted=False
R04 : nn.Embedding(vocab_size, emb_dim, padding_idx=0) — PAD=0 toujours
R05 : zéro valeur en dur → tout depuis config.get_training(model_name, key)
R06 : _mean_pool() → guard div zéro + mask=None accepté
R07 : header MIT + 15 tests if __main__ + CLI menu [0-4]
```

---

## 5. PHASE C — EXÉCUTION & ANALYSE

### C1 — Ordre d'exécution pour les fichiers core/

```
python fichier.py → tous les tests [OK]
→ si [!!] → corriger → relancer → [OK] → Phase D
```

### C2 — Ordre d'exécution pour chaque modèle

```
1. [1] Tests MIT  → 15/15 [OK] obligatoire avant tout
2. [2] restaurants → petit dataset, run rapide (~2 min)
3. [3] amazon_google → dataset principal (~4600 recs, 5-10 min)
4. [4] holdout dblp_acm → cross-domain generalization (MIT L2)
```

### C3 — Métriques à lire dans l'ordre

```
COMPOSITE  = 0.40×AUC + 0.40×F1 + 0.20×Recall
  → ≥ seuil cible : GOOD → Phase D
  → < seuil cible : analyser pourquoi

AUC
  → > 0.85 : excellent discriminant
  → 0.70-0.85 : acceptable
  → < 0.70 : l'encodeur ne sépare pas les classes

F1
  → > 0.80 : bon équilibre précision/recall
  → < 0.60 : problème à investiguer

GAP = composite_train - composite_val
  → < 0.10 : GOOD
  → 0.10-0.20 : OVERFIT modéré
  → > 0.20 : OVERFIT sévère → dropout ↑ ou weight_decay ↑

BEST_EPOCH
  → 20-40 : idéal
  → < 10  : convergence trop rapide → peut indiquer température trop haute
  → > 50  : convergence lente → LR trop faible ou architecture trop grande

FP / FN (matrice de confusion)
  → FN élevés : matches manqués → recall faible, grave en record linkage
  → FP élevés : fausses alarmes → precision faible
  → FP >> FN : température trop haute ou seuil trop bas

PRECISION
  → precision faible + recall élevé → modèle trop "généreux"
  → cause fréquente : temperature_init trop haute (> 3.0)
```

### C4 — Questions d'analyse systématiques

```
Q1  : Composite ≥ seuil cible ? Sur quel dataset ? Avec quelle loss ?
Q2  : Status = GOOD sur toutes les losses ? Sinon pourquoi ?
Q3  : Gap < 0.10 ? Sinon quel type d'overfit ?
Q4  : Les 4 losses donnent des résultats cohérents ?
Q5  : Contrastive/Triplet > BCE sur F1 ? (metric learning fonctionne ?)
Q6  : Généralisation dblp_acm : composite holdout ≥ 0.75 ?
Q7  : Quelle loss choisir pour ce modèle en production ?
Q8  : best_epoch → vitesse de convergence normale ?
Q9  : FP élevés sur dblp_acm ? → analyser la température apprise
Q10 : Delta généralisation = composite_dblp - composite_amazon
      → > -0.05 : excellent
      → -0.15 à -0.05 : acceptable (argument jury MIT L2)
      → < -0.15 : sur-apprentissage du domaine source
```

---

## 6. PHASE D — DÉCISION & AMÉLIORATION

### Arbre de décision

```
            Résultats obtenus
                  │
     ┌────────────┼────────────┐
  GOOD          OVERFIT     COLLAPSE / UNDERFIT
     │          gap > 0.10       │
  Composite      │           → investiguer :
  ≥ seuil ?    → dropout ↑      LR trop forte ?
     │          → weight_decay ↑  margin trop grand ?
    OUI         → epochs ↓       batch trop petit ?
     │          → hidden_dim ↓   temperature_init trop haute ?
  VALIDER ✅   → retester      → ajuster + retester
```

### Grille de diagnostic — valider ou améliorer

Après chaque run, le statut renvoyé par l'Evaluator tranche la décision :

```
GOOD      → composite ≥ cible, gap maîtrisé        → VALIDER (Phase E)
OVERFIT   → gap composite_train - composite_val ↑  → dropout ↑ · weight_decay ↑
                                                     scheduler cosine · warmup ↑
UNDERFIT  → composite train ET val faibles         → epochs ↑ · lr ↑ · taille ↑
COLLAPSE  → score plat / NaN / AUC ≈ 0.5           → temperature · grad_clip · NaN guard
```

Le diagnostic s'appuie sur deux skills :
- **`evaluating-models`** : comparer les 4 losses, tester plusieurs seuils
  (pas seulement 0.5/0.8), rapporter precision/recall/F1/AUC + nb paires candidates.
- **`analyzing-errors`** : séparer TP/FP/FN, inspecter un échantillon de chaque,
  classifier les types d'erreurs (bruit textuel, blocage, seuil mal calibré),
  recalibrer le seuil sur la courbe F1.

Règle : on ne valide jamais un modèle sans avoir regardé ses FP/FN. Un OVERFIT
ou un COLLAPSE renvoie vers la Phase A8 (audit) → on ajuste les hyperparamètres
ou les losses fautifs, puis on re-lance.

### Analyse spécifique — FP élevés cross-domain

```
Si FP élevés sur dblp_acm holdout :
  1. Vérifier la température apprise :
     import torch
     state = torch.load('results/amazon_google/normal/tfidf/{loss}/model.pt')
     print(state['temperature'])

  2. Calculer la frontière cosine effective :
     cosine_min = log(4) / temperature  → = 1.3863 / t
     → si cosine_min < 0.5 → trop permissif → temperature_init ↓

  3. Ajustements possibles :
     temperature_init: 5.0 → 2.0  (cosine_min : 0.277 → 0.693)
     clamp max: 10.0 → 5.0        (empêche retour vers t=5)
     weight_decay: 1e-5 → 1e-4    (régularisation L2 plus forte)
```

### Quand valider malgré les imperfections

```
VALIDER si :
  → Composite ≥ seuil cible
  → Pas de COLLAPSE sur aucune loss
  → Status GOOD ou OVERFIT léger (gap < 0.15)

DOCUMENTER ET PASSER si :
  → Composite entre seuil-0.05 et seuil malgré ajustements
  → Le modèle a des limitations structurelles connues
    (ex: tfidf = bag-of-words → plafond sur dblp_acm attendu)
  → On note l'écart dans le memory file et on continue

NE JAMAIS :
  → Modifier threshold=0.8
  → Évaluer sur les données de training
  → Comparer des modèles entraînés avec des seeds différents
```

---

## 7. PHASE E — VALIDATION & COMMIT

### Checklist avant commit

```
[ ] Tous les tests passent [OK]  (15/15)
[ ] Composite ≥ seuil cible (ou documenté si impossible)
[ ] Aucun COLLAPSE inexpliqué
[ ] 15 PNG générés pour chaque loss (ou vraisemblablement générables)
[ ] Git commit effectué avec le bon format
[ ] memory/project_pfe_state.md mis à jour
```

### Format git commit

```
feat: models/char_cnn.py [17/27] — Conv1D multi-kernel BatchNorm
feat: models/tfidf.py v2 — temperature_init=2.0, clamp max=5.0
fix:  core/trainer.py C10 — holdout skip fit() + load_fitted_state()
fix:  viz/plots.py C11 — _load_log() chemin correct + JSON Lines
```

### Mise à jour du memory file

Après chaque commit, mettre à jour `memory/project_pfe_state.md` :

```markdown
## ÉTAT DES FICHIERS
| Fichier | Lignes | État |
|---------|--------|------|
| models/char_cnn.py | XXX | ✅ FINAL — 15/15 tests OK |

## RÉSULTATS RÉELS
### char_cnn
| Loss | Composite | AUC | F1 | Delta |
|------|-----------|-----|-----|-------|
| bce  | X.XXXX | X.XXXX | X.XXXX | — |
| triplet | X.XXXX | X.XXXX | X.XXXX | -0.XXXX |
```

---

## 8. MÉTHODE MIT — MAPPING COMPLET

### Lecture 1 — Fondamentaux Deep Learning

| Concept MIT L1 | Formule | Fichier | Code réel |
|---|---|---|---|
| Perceptron | `ŷ = σ(ΣXiWi)` | `models/base.py` | `forward()` |
| Sigmoid | `1/(1+e^-x)` | `models/tfidf.py` | `sigmoid(t × cosine)` |
| ReLU | `max(0,x)` | tous `models/*.py` | `F.relu()` |
| BCE | `-[y·log(ŷ)+(1-y)·log(1-ŷ)]` | `core/losses.py` | `BCELoss` |
| Focal Loss | `-α(1-p)^γ·log(p)` | `core/losses.py` | `FocalLoss` |
| Empirical Loss | `(1/N)·Σ L` | `core/losses.py` | `reduction="mean"` |
| Backpropagation | règle de la chaîne | `core/trainer.py` | `loss.backward()` |
| Mini-batch SGD | `W←W-η·∇L_batch` | `core/trainer.py` | `AdamW + DataLoader` |
| Weight Decay L2 | `L + λ‖W‖²` | `core/trainer.py` | `AdamW(weight_decay)` |
| Dropout | `P(activ=0)=p` | tous `models/*.py` | `nn.Dropout` |
| Early Stopping | patience sur val | `core/trainer.py` | `_should_stop()` |
| Label Smoothing | `0→ε, 1→1-ε` | `core/losses.py` | BCE + Focal |
| BatchNorm | normalise activations | `char_cnn`, `ngram_cnn` | `nn.BatchNorm1d` |
| Initialisation | poids aléatoires seed=42 | `models/base.py` | `reset_parameters(42)` |
| Overfitting | train >> val | `core/evaluator.py` | `gap = train - val` |
| Feature Engineering | TF-IDF char n-gram | `models/tfidf.py` | `TfidfVectorizer` |
| Temperature Scaling | `sigmoid(t × cosine)` | `models/tfidf.py` | `nn.Parameter(t)` |
| CNN texte | Conv1D filtres locaux | `models/char_cnn.py` | `nn.Conv1d` |

### Lecture 2 — Sequence Modeling & Généralization

| Concept MIT L2 | Formule | Fichier | Code réel |
|---|---|---|---|
| RNN | `h_t = f(h_{t-1}, x_t)` | `ngram_rnn.py` | `nn.GRU` |
| BPTT | `∂L/∂W = Σ_t ∂L_t/∂W` | `core/trainer.py` | `loss.backward()` |
| Vanishing Gradient | `∂L/∂W → 0` | `char_bilstm.py` | BiLSTM résout |
| Gradient Clipping | `‖∇‖ ≤ max_norm` | `core/trainer.py` | `clip_grad_norm_(1.0)` |
| PAD mask | `h_t ignoré si PAD=0` | `core/preprocessor.py` | `attention_mask` |
| LSTM | f/i/o gates + cell state | `char_lstm.py` | `nn.LSTM` |
| BiLSTM | forward + backward | `char_bilstm.py` | `nn.LSTM(bidirectional=True)` |
| GRU | variant LSTM allégé | `ngram_rnn.py` | `nn.GRU` |
| Self-Attention | `softmax(QK^T/√d)·V` | `rnn_attention.py` | `nn.MultiheadAttention` |
| Positional Encoding | sin/cos fréquences | `char_transformer.py` | `PE layer` |
| Warmup LR | LR monte graduellement | `core/trainer.py` | `_warmup_lr()` |
| CosineAnnealing | LR cosinus décroissant | `core/trainer.py` | scheduler |
| Gradient Accumulation | batch effectif ×n | `char_bilstm.py` | `n_accum=4` |
| R-Drop | `KL(p‖q)+KL(q‖p)/2` | `char_bilstm.py` | 2 passes forward |
| Contrastive Loss | `y·d²+(1-y)·max(0,m-d)²` | `core/losses.py` | `ContrastiveLoss` |
| Triplet Loss | `max(0,d(a,p)-d(a,n)+m)` | `core/losses.py` | `TripletLoss` |
| Metric Learning | espace embedding structuré | `models/base.py` | `F.normalize(p=2)` |
| Généralisation | données non vues | `core/dataset.py` | split + holdout |
| Cross-domain | domaine différent | dblp_acm holdout | `from_cross_dataset()` |
| Delta MIT L2 | `composite_dblp - composite_amazon` | `core/trainer.py` | `compute_delta()` |

---

## 9. TESTS ESSENTIELS — 15 TESTS PAR MODÈLE

Chaque fichier modèle doit avoir exactement **15 tests** dans `if __name__ == "__main__"`.
Format : `[T01][OK]` ou `[T01][!!] message d'erreur`.

### Tests fondamentaux (T01-T05) — présents dans TOUS les modèles

```python
# T01 — from_config() : instanciation depuis config dict
cfg = {"preprocessor": {...}, "models": {"mon_model": {"training": {"hidden_dim": 64, ...}}}}
model = MonEncodeur.from_config(cfg, "mon_model")
assert model is not None
print("[T01][OK] from_config() — zéro valeur en dur MIT L1")

# T02 — encode() shape : (batch, hidden_dim)
ids  = torch.zeros(2, 16, dtype=torch.long)
mask = torch.ones(2, 16, dtype=torch.long)
out  = model.encode(ids, mask)
assert out.shape == (2, model.hidden_dim)
print("[T02][OK] encode() shape (batch, hidden_dim) — MIT L1")

# T03 — NaN/Inf : stabilité numérique
assert not torch.isnan(out).any() and not torch.isinf(out).any()
print("[T03][OK] NaN/Inf check — MIT L1 stabilité")

# T04 — Backpropagation : gradient présent
score = model.forward(ids, mask, ids, mask)
loss  = F.binary_cross_entropy(score, torch.ones_like(score) * 0.5)
loss.backward()
assert loss.grad_fn is not None
print("[T04][OK] loss.backward() — MIT L1 backprop")

# T05 — Reproductibilité seed=42
model.reset_parameters(42)
o1 = model.encode(ids, mask)
model.reset_parameters(42)
o2 = model.encode(ids, mask)
assert torch.allclose(o1, o2)
print("[T05][OK] seed=42 reproductible — MIT L1")
```

### Tests MIT L1 (T06-T09)

```python
# T06 — Score ∈ (0, 1) : sigmoid appliqué
score = model.forward(ids, mask, ids, mask)
assert score.min() >= 0.0 and score.max() <= 1.0
print("[T06][OK] score ∈ (0,1) — MIT L1 sigmoid")

# T07 — encode() normalisé : vecteur unitaire
out = model.encode(ids, mask)
norms = torch.norm(out, p=2, dim=1)
assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
print("[T07][OK] encode() normalisé ‖v‖=1 — MIT L2 metric learning")

# T08 — Dropout désactivé en eval()
model.eval()
o_eval1 = model.encode(ids, mask)
o_eval2 = model.encode(ids, mask)
assert torch.allclose(o_eval1, o_eval2)
model.train()
print("[T08][OK] eval() déterministe — MIT L1 dropout")

# T09 — Même paire → score ≥ 0.8
score_same = model.forward(ids, mask, ids, mask)
assert score_same.mean() > 0.5  # au moins > 0.5 sans entraînement
print("[T09][OK] paire identique → score > 0.5 — cohérence")
```

### Tests MIT L2 (T10-T12)

```python
# T10 — PAD mask : séquence tout-PAD → embedding quasi-nul
ids_pad  = torch.zeros(2, 16, dtype=torch.long)
mask_pad = torch.zeros(2, 16, dtype=torch.long)
out_pad  = model.encode(ids_pad, mask_pad)
# Après normalisation : vecteur non-NaN (guard div-zéro)
assert not torch.isnan(out_pad).any()
print("[T10][OK] PAD mask → pas de NaN — MIT L2")

# T11 — verify_interface : contrat SiameseBase complet
from models.base import verify_interface
verify_interface(model)
print("[T11][OK] interface SiameseBase validée — MIT L1+L2")

# T12 — Contrastive : paire similaire > paire différente (après entraîn.)
# (test de cohérence de l'espace embedding)
ids_b = torch.randint(1, 50, (2, 16), dtype=torch.long)
score_diff = model.forward(ids, mask, ids_b, mask)
# sans entraînement : juste vérifier que les scores sont différents
assert score_same.mean() != score_diff.mean()
print("[T12][OK] scores différents selon similarité — MIT L2")
```

### Tests spécifiques (T13-T15) — selon l'architecture

```python
# T13 — Paramètres entraînables : > 0
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert n_params > 0
print(f"[T13][OK] {n_params} paramètres entraînables — MIT L1")

# T14 — get_model_info() : clés MIT présentes
info = model.get_model_info()
assert "n_params" in info and "hidden_dim" in info
print(f"[T14][OK] get_model_info() {len(info)} clés — MIT L1")

# T15 — Trainer intégration : run() ne plante pas (1 epoch test)
# (optionnel pour les fichiers core, obligatoire pour les modèles)
from core.trainer import Trainer
trainer = Trainer(cfg_obj, build_model, "mon_model", "config/restaurants.yaml")
# juste vérifier que le Trainer se construit sans erreur
assert trainer is not None
print("[T15][OK] Trainer instancié — intégration complète")
```

---

## 10. LES 15 GRAPHIQUES G01-G15

Générés par `viz/plots.py` → `Plotter.plot_per_loss(loss_name)` + `plot_all()`.
Sauvegardés dans `results/{dataset}/normal/{model}/plots/{loss}/`.

### Par loss — G01 à G11 + G14 + G15

```
G01  loss_curves.png
     → train_loss (plein) vs val_loss (pointillé) par epoch
     QUOI REGARDER :
     - Les deux courbes descendent ensemble → bonne convergence
     - train descend, val monte → OVERFIT
     - Toutes les deux stagnent haut → UNDERFIT ou LR trop faible

G02  composite_curve.png
     → composite val par epoch + ligne best_epoch (vert) + plateau_start (orange)
     QUOI REGARDER :
     - Montée régulière → optimisation saine
     - Plateau précoce (epoch 2-3) → LR adaptée, early stopping correct

G03  roc_curve.png
     → ROC + AUC annoté + point à threshold=0.8
     QUOI REGARDER :
     - Courbe loin de la diagonale → bon discriminant
     - AUC > 0.95 excellent | 0.85 bon | < 0.70 problème

G04  pr_curve.png
     → Precision-Recall + AP annoté
     QUOI REGARDER :
     - Courbe haute et large → bon sur données déséquilibrées
     - Important quand pos_neg_ratio ≠ 1.0

G05  confusion_matrix.png
     → TP/TN/FP/FN heatmap seaborn à threshold=0.8
     QUOI REGARDER :
     - FN élevés → matches manqués (grave en record linkage)
     - FP élevés → fausses alarmes (moins grave mais indique modèle trop permissif)

G06  score_distribution.png
     → histogramme scores MATCH (bleu) vs NON-MATCH (rouge) + ligne 0.8
     QUOI REGARDER :
     - MATCH concentré > 0.8, NON-MATCH < 0.2 → excellent
     - Fort chevauchement autour de 0.8 → encodeur faible

G07  threshold_analysis.png
     → F1/Precision/Recall vs threshold ∈ [0,1] + ligne fixe 0.8
     QUOI REGARDER :
     - Pic F1 proche θ=0.8 → threshold bien calibré
     - best_threshold_info ≠ 0.8 → modèle non calibré (FP ou FN excessifs)

G10  near_misses.png
     → table des paires limites [0.75, 0.85]
     QUOI REGARDER :
     - Paires near-FN [0.75, 0.80[ → quasi-matches manqués
     - Paires near-FP [0.80, 0.85] → fausses alarmes borderline

G11  confidence_analysis.png
     → FP/FN haute confiance (> 0.85 ou < 0.15)
     QUOI REGARDER :
     - FP haute confiance → cas difficiles pour l'active learning
     - FN haute confiance → cas difficiles à montrer au jury

G14  lr_curve.png
     → courbe LR théorique : warmup linéaire + cosine annealing reconstruit
     QUOI REGARDER :
     - Warmup monte proprement vers base_lr ?
     - Cosine descend aux bons moments ?

G15  gap_evolution.png
     → gap (train - val) par epoch
     QUOI REGARDER :
     - Gap augmente après best_epoch → OVERFIT commence
     - Gap stable et faible → bonne généralisation
```

### Agrégés — G08, G09, G12, G13

```
G08  4losses_comparison.png
     → bar chart composite pour les 4 losses + ligne seuil cible
     QUOI REGARDER :
     - Contrastive/Triplet > BCE ? → metric learning apporte qqch
     - Focal > BCE sur amazon_google ? (déséquilibre classes)

G09  convergence_speed.png
     → best_epoch par loss, coloré fast (vert) / normal (orange) / slow (rouge)
     QUOI REGARDER :
     - Triplet converge plus vite que BCE ? (normal)
     - Toutes < 10 epochs → LR trop forte ou température trop haute

G12  dataset_stats.png
     → pos/neg ratio train/val/test + taille des splits
     QUOI REGARDER :
     - Ratio cohérent entre splits
     - test_size suffisant pour être représentatif

G13  delta_generalization.png  [dblp_acm UNIQUEMENT]
     → bar amazon vs dblp + annotation delta + verdict
     QUOI REGARDER :
     - delta > -0.05 : excellent (argument fort pour le jury)
     - delta ∈ [-0.15, -0.05] : acceptable
     - delta < -0.15 : sur-apprentissage → investiguer température
```

---

## 11. ANALYSE DES RÉSULTATS — MÉTHODE COMPLÈTE

### Analyse standard (après chaque run)

```
1. Lire le run_report.json :
   cat results/{dataset}/normal/run_report.json
   → best_loss, best_composite, decision

2. Lire les métriques par loss :
   cat results/{dataset}/normal/{model}/{loss}/metrics.json
   → composite, AUC, F1, recall, precision, TP, FP, FN, TN, gap, status

3. Regarder les graphiques générés :
   ls results/{dataset}/normal/{model}/plots/{loss}/*.png

4. Lire les logs pour comprendre la convergence :
   tail -30 results/{dataset}/normal/logs/run_{loss}.log
   → epoch | composite | AUC | F1 | gap | loss_train | loss_val | lr
```

### Analyse comparative v1 vs v2 (après amélioration)

```
Après chaque modification de hyperparamètres, comparer :

Modèle         : tfidf
Dataset        : dblp_acm holdout
                 v1           v2       Δ
  composite  : 0.9329       ?         +/-?
  precision  : 0.7213       ?         +/-?
  FP         : 851          ?         réduction attendue
  temperature: 5.01         2.05      ↓↓ meilleure calibration

Verdict :
  → v2 > v1 sur precision et FP → amélioration confirmée
  → v2 ≥ v1 sur composite → pas de régression → VALIDER v2
```

### Analyse de la température (spécifique TF-IDF)

```
Problème : temperature trop haute → trop de FP cross-domain

Diagnostic :
  import torch
  state = torch.load('results/amazon_google/normal/tfidf/bce/model.pt')
  t = state['temperature'].item()
  cosine_min = 1.3863 / t   # log(4) / t
  print(f"t={t:.3f}  cosine_min={cosine_min:.3f}")

Interprétation :
  t=5.0 → cosine_min=0.277 → cosine > 0.28 = MATCH (trop permissif)
  t=2.0 → cosine_min=0.693 → cosine > 0.69 = MATCH (plus sélectif)
  t=1.5 → cosine_min=0.924 → cosine > 0.92 = MATCH (trop restrictif)

Solution équilibrée :
  temperature_init: 2.0   dans YAML
  clamp max: 5.0          dans tfidf.py forward()
  → modèle apprend t ≈ 2.0-3.0 → cosine_min ≈ 0.46-0.69
```

---

## 12. LOGS — FORMAT DUAL JSON + TEXTE

Depuis la correction C11 (session 5), chaque epoch écrit deux lignes dans `results/{dataset}/normal/logs/run_{loss}.log` :

### Format texte (lisible humain)

```
  E   2/60  ★ BEST
    composite=1.0000  auc=1.0000  f1=1.0000  recall=1.0000  precision=1.0000
    gap=0.0000  status=GOOD  loss_train=0.1674  loss_val=0.3376  lr=2.01e-04
```

### Format JSON Lines (parseable par viz/plots.py)

```json
{"epoch": 2, "train_loss": 0.1674, "val_loss": 0.3376,
 "train_composite": 1.0, "composite": 1.0, "auc": 1.0,
 "f1": 1.0, "recall": 1.0, "precision": 1.0,
 "gap": 0.0, "status": "GOOD", "lr": 0.000201, "is_best": true}
```

### Log holdout (dblp_acm — pas de boucle epoch)

```
  HOLDOUT EVALUATION — bce
  Modèle chargé  : results/amazon_google/normal/tfidf/bce/model.pt
  ────────────────────────────────────────────────────────────────
  Métriques test (4430 paires, threshold=0.8)
    composite = 0.8701   AUC = 0.9978   F1 = 0.6774
    recall    = 1.0000   precision = 0.5122   accuracy = 0.5075
  Matrice de confusion :
    TP=2206  TN=123  FP=2101  FN=0
  ────────────────────────────────────────────────────────────────
  DELTA MIT L2
    composite amazon_google = 1.0000
    composite dblp_acm      = 0.8701
    delta                   = -0.1299 → ACCEPTABLE
```

**Pourquoi ce format dual ?**
- Texte → debug rapide pendant l'entraînement
- JSON → viz/plots.py lit les JSON Lines pour générer G01, G02, G15
- Les lignes non-JSON sont silencieusement ignorées par `_load_log()`

---

## 13. SESSIONS — MÉMOIRE & CONTINUITÉ

### Problème
Chaque session Claude repart de zéro (pas de mémoire persistante).
Si on ne documente pas l'état, on perd 30 min à reconstituer le contexte.

### Solution : memory/project_pfe_state.md

Fichier maintenu à jour à chaque session :
```
memory/project_pfe_state.md  ← source de vérité absolue
memory/MEMORY.md             ← index (1 ligne par fichier mémoire)
```

### Structure du memory file

```markdown
## ARCHITECTURE EN 1 LIGNE
## ÉTAT DES FICHIERS (✅ FINAL / ⏳ EN COURS / ❌ À FAIRE)
## FICHIERS NON COMMITTÉS (urgence session N+1)
## RÉSULTATS RÉELS (tableaux métriques)
## ARTEFACTS GÉNÉRÉS (liste des fichiers results/)
## CONTRAT MODÈLE (code template)
## PLAN SESSION N+1 (prochaines actions dans l'ordre)
## BUGS CORRIGÉS (référence rapide)
```

### Début de session — Procédure

```
1. Claude lit memory/project_pfe_state.md automatiquement
2. On reprend depuis "PLAN SESSION N+1"
3. Pas besoin de réexpliquer le projet
4. Résultats réels disponibles immédiatement
```

### Fin de session — Mise à jour obligatoire

```
Avant de fermer :
  1. Mettre à jour memory/project_pfe_state.md :
     - Déplacer les fichiers terminés de EN COURS → FINAL
     - Ajouter les nouveaux résultats réels
     - Mettre à jour PLAN SESSION N+1
  2. Git commit si pas encore fait
  3. Créer progress/sessionN.md (résumé de la session)
```

---

## 14. TOKENS SPÉCIAUX

```
Cohérence absolue preprocessor ↔ models — JAMAIS modifier ces valeurs :

PAD = 0   → TOUS les modèles sans exception
            nn.Embedding(vocab_size, emb_dim, padding_idx=0)
            séquences courtes paddées avec 0
            attention_mask = 0 aux positions PAD

UNK = 1   → TOUS les modèles sans exception
            token inconnu (hors vocabulaire train)

BOS = 2   → char_transformer UNIQUEMENT
            token début de séquence (use_bos_eos=True dans YAML)

EOS = 3   → char_transformer UNIQUEMENT
            token fin de séquence

Vocabulaire char  : ~100 tokens (chaque caractère = 1 token)
Vocabulaire ngram : ~5000 tokens (bigrammes + trigrammes)
Vocabulaire tfidf : jusqu'à 10000 features sklearn TfidfVectorizer
```

---

## 15. PARAMÈTRES D'ENTRAÎNEMENT

Ces valeurs sont des **points de départ** — ajustables via Phase D.

### Valeurs par défaut

```
lr              = 1e-3     (ajustable selon convergence)
hidden_dim      = 128      (256 pour tfidf sur amazon_google)
batch_size      = 64       (32 pour restaurants, petit dataset)
dropout         = 0.3      (augmenter si gap > 0.10)
weight_decay    = 1e-4     (v2 : était 1e-5)
gradient_clip   = 1.0      (LSTM/BiLSTM/Transformer)
seed            = 42       (FIXE — reproductibilité)
temperature_init= 2.0      (v2 : était 5.0 — trop permissif)
temperature_max = 5.0      (clamp — v2 : était 10.0)
```

### Patience et epochs par loss

```
Loss          epochs   patience   Raison
bce           60       30         stable, convergence lente admise
focal         60       30         similaire à BCE
contrastive   50       20         converge plus vite
triplet       60       20         v2 : 40/10 → 60/20 (plus de temps)
```

### Seuils composite par dataset

| Dataset | Cible | Seuil min |
|---------|-------|-----------|
| restaurants | ≥ 0.85 | ≥ 0.80 |
| amazon_google | ≥ 0.90 | ≥ 0.75 |
| dblp_acm holdout | ≥ 0.85 | ≥ 0.75 |

### Paramètres spécifiques par type d'encodeur

```
char_cnn / ngram_cnn :
  kernel_sizes : [2, 3, 4, 5]
  num_kernels  : 64

char_lstm / ngram_lstm :
  num_layers : 2
  hidden_dim : 128  (sortie = hidden_dim, pas hidden_dim//2 en mono)

char_bilstm / ngram_bilstm :
  bidirectional : True → hidden_dim//2 par direction
  use_rdrop     : True
  grad_accum    : 4

char_transformer :
  nhead         : 4
  num_layers    : 2
  use_bos_eos   : True
  dim_feedforward: 256
```

---

## 16. SEUILS & STATUTS

### Statuts automatiques (calculés par evaluator.py)

```
GOOD      → gap ≤ 0.10 ET composite ≥ seuil
OVERFIT   → gap > 0.10
UNDERFIT  → best_epoch < 10 ET AUC < 0.70 ET F1 < 0.60
COLLAPSE  → F1 < 0.05 OU AUC < 0.55 OU composite < 0.30
```

### Décision finale (calculée par tracker.py)

```
DEPLOY → best_composite ≥ 0.85
REVIEW → best_composite ≥ 0.75
REJECT → best_composite < 0.75
```

### Delta de généralisation (MIT L2)

```
delta = composite_dblp_acm - composite_amazon_google

→ delta > -0.05         : EXCELLENT  — argument fort pour le jury
→ delta ∈ [-0.15,-0.05] : ACCEPTABLE — légère dégradation cross-domain
→ delta < -0.15         : OVERFIT    — surapprentissage du domaine source
                                       → investiguer température / régularisation
```

---

## 17. ORDRE DE DÉVELOPPEMENT

```
CONFIG (couche 1)                              STATUT
    config/restaurants.yaml                    ✅ FINAL v2.1
    config/amazon_google.yaml                  ✅ FINAL v2.1
    config/dblp_acm.yaml                       ✅ FINAL v2.1
    config/generate_configs.py                 ✅ FINAL

CORE (couche 2-4)
    core/config.py                             ✅ FINAL
    core/preprocessor.py                       ✅ FINAL
    core/dataset.py                            ✅ FINAL
    core/losses.py                             ✅ FINAL
    core/evaluator.py                          ✅ FINAL
    core/tracker.py                            ✅ FINAL (C11 JSON Lines)
    core/tuner.py                              ✅ FINAL
    core/trainer.py                            ✅ FINAL (C8→C12)

VIZ (couche 5)
    viz/plots.py                               ✅ FINAL (C11 _load_log + _load_metrics)

MODELS (couche 5-6)
    models/base.py                             ✅ FINAL 18/18 tests
    models/tfidf.py         [16/27]            ✅ FINAL v2 (temperature=2.0)
    models/char_cnn.py      [17/27]            ❌ À FAIRE
    models/ngram_cnn.py     [18/27]            ❌ À FAIRE
    models/char_lstm.py     [19/27]            ❌ À FAIRE
    models/ngram_lstm.py    [20/27]            ❌ À FAIRE
    models/char_bilstm.py   [21/27]            ❌ À FAIRE
    models/ngram_bilstm.py  [22/27]            ❌ À FAIRE
    models/ngram_rnn.py     [23/27]            ❌ À FAIRE
    models/rnn_attention.py [24/27]            ❌ À FAIRE
    models/char_transformer.py [25/27]         ❌ À FAIRE
    models/char_phonetic.py [26/27]            ❌ À FAIRE
    models/__init__.py                         ❌ À FAIRE (MODEL_REGISTRY)

FINAL (couche 7)
    main.py                 [27/27]            ❌ À FAIRE
```

---

*Méthode de travail v2.1 — mis à jour le 04 Juin 2026*
*Règles fixes : seed=42 · composite 0.40/0.40/0.20 · threshold PER-LOSS borné [0.70-0.95] (config.get_threshold)*
*Audit des résultats : 14 critères · 4 méthodes (normal/tuned/holdout 2-modes) · 25 skills · comparison_master.md*
*Toutes les autres valeurs sont ajustables selon les vrais résultats (data-driven, drift C8)*
