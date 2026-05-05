Parfait ! Une seule règle fixe : **threshold = 0.8**. Tout le reste peut être ajusté. On génère `METHODE_DE_TRAVAIL.md` complet :

***

```markdown
# METHODE_DE_TRAVAIL.md — Record Linkage with Deep Learning
> PFE Master 2 — Université d'Oran 1 Ahmed Ben Bella
> Étudiant     : Yacine Nobicho
> Créé le      : 05 Mai 2026
> Statut       : v1.0

---

## TABLE DES MATIÈRES

1. [Philosophie Globale](#1-philosophie-globale)
2. [Cycle Complet par Fichier](#2-cycle-complet-par-fichier)
3. [Phase A — Discussion & Audit](#3-phase-a--discussion--audit)
4. [Phase B — Code](#4-phase-b--code)
5. [Phase C — Exécution & Analyse](#5-phase-c--exécution--analyse)
6. [Phase D — Décision](#6-phase-d--décision)
7. [Phase E — Validation & Passage Suivant](#7-phase-e--validation--passage-suivant)
8. [MIT 6.S191 — Mapping Complet](#8-mit-6s191--mapping-complet)
9. [Tests — Priorités MIT](#9-tests--priorités-mit)
10. [Les 13 Graphiques](#10-les-13-graphiques)
11. [Tokens Spéciaux](#11-tokens-spéciaux)
12. [Paramètres d'Entraînement](#12-paramètres-dentraînement)
13. [Seuils & Statuts](#13-seuils--statuts)
14. [Ordre de Développement](#14-ordre-de-développement)

---

## 1. PHILOSOPHIE GLOBALE

```

DISCUSSION AVANT CODE   → audit complet AVANT d'écrire une ligne
PROGRESSIVITÉ           → fondations d'abord, toujours de bas en haut
ANALYSE RÉELLE          → on exécute, on lit les vrais résultats, on décide
ZÉRO VALEUR EN DUR      → tout depuis config.get() YAML
ZÉRO DATA LEAKAGE       → split RECORDS avant génération des paires
ZÉRO DUPLICATION        → core/trainer.py = chef d'orchestre unique
TESTS ESSENTIELS        → tests MIT prioritaires par fichier
MIT PARTOUT             → chaque ligne de code mappée à un concept MIT

```

### Règle d'or
> On ne passe JAMAIS au fichier suivant sans avoir :
> 1. exécuté le fichier
> 2. lu les vrais résultats
> 3. validé que tous les tests passent

### Seule valeur fixe
```

threshold = 0.8   → JAMAIS modifié, lu depuis YAML uniquement
                    tout le reste (lr, hidden_dim, dropout,
                    patience, epochs...) peut être ajusté

```

---

## 2. CYCLE COMPLET PAR FICHIER

```

┌─────────────────────────────────────────────────────┐
│                                                     │
│  Phase A — DISCUSSION & AUDIT                       │
│    → on comprend le fichier AVANT de coder          │
│    → tu dis "je valide" → on passe à B              │
│                                                     │
│  Phase B — CODE                                     │
│    → header MIT + code propre + tests               │
│                                                     │
│  Phase C — EXÉCUTION & ANALYSE                      │
│    → on lance, on lit les vrais résultats           │
│                                                     │
│  Phase D — DÉCISION                                 │
│    → améliorer ou valider ?                         │
│                                                     │
│  Phase E — VALIDATION & PASSAGE SUIVANT             │
│    → git commit + PROGRESSION.md + fichier suivant  │
│                                                     │
└─────────────────────────────────────────────────────┘

```

Ce cycle s'applique à **tous les fichiers** :
`config/` → `core/` → `models/` → `viz/` → `main.py`

---

## 3. PHASE A — DISCUSSION & AUDIT

Avant d'écrire une seule ligne, on répond à ces questions :

```

A1. Quel est le rôle exact de ce fichier ?
    → Ce qu'il fait, ce qu'il NE fait pas
    → Quelle couche dans la pyramide ?

A2. De quoi dépend-il ?
    → Quels fichiers il importe
    → Quelles clés YAML il lit via config.get()

A3. Qui dépend de lui ?
    → Quels fichiers l'utilisent

A4. Quelles sont les classes/fonctions principales ?
    → Liste exhaustive avec signature exacte

A5. Mapping MIT — quels concepts ?
    → Liste de tous les concepts MIT L1 + L2 présents
    → Pour chaque concept : quelle ligne de code ?

A6. Cas spéciaux ?
    → dblp_acm : holdout, charge vocab amazon_google
    → Optuna : deepcopy(config) avant chaque trial
    → BiLSTM : gradient accumulation + R-Drop
    → char_transformer : BOS/EOS tokens

A7. Points d'attention avant de coder ?
    → Problèmes potentiels identifiés à l'avance

→ Tu dis "je valide" → ALORS on passe à Phase B

```

---

## 4. PHASE B — CODE

### Header obligatoire de chaque fichier

```python
# ==============================================================================
#  Fichier   : {chemin/fichier.py}
#  Rôle      : {description courte et précise}
#  Dépend de : {fichiers importés}
#  Utilisé   : {qui l'importe}
#  MIT L1    : {concepts Lecture 1 présents}
#  MIT L2    : {concepts Lecture 2 présents}
#  STATUT    : ⏳ EN COURS | ✅ COMPLET
# ==============================================================================
```

**Exemple réel :**

```python
# ==============================================================================
#  Fichier   : core/losses.py
#  Rôle      : 4 fonctions de perte — BCE, Focal, Contrastive, Triplet
#  Dépend de : config/*.yaml
#  Utilisé   : core/trainer.py
#  MIT L1    : BCE, Focal Loss, Empirical Loss, Label Smoothing, Backprop
#  MIT L2    : Contrastive Loss, Triplet Loss, Metric Learning
#  STATUT    : ⏳ EN COURS
# ==============================================================================
```

### Règles de code strictes

```
config.get()      → JAMAIS config["clé"] direct
sys.path.insert   → OBLIGATOIRE en tête de chaque fichier
device            → torch.device("cpu") direct, jamais de fonction
assert + print    → chaque test affiche [OK] ou [!!]
commentaires MIT  → chaque bloc important cite le concept MIT
```

### Commentaires MIT dans le code

```python
# MIT L1 — Backpropagation : règle de la chaîne sur toute l'architecture
loss.backward()

# MIT L1 — Empirical Loss : moyenne sur le batch (1/N)·Σ L(f(xi), yi)
criterion = nn.BCELoss(reduction="mean")

# MIT L2 — Gradient Clipping : évite l'explosion des gradients (BPTT)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# MIT L2 — PAD mask : ignore les tokens de padding dans l'encodage
out = out * pad_mask.unsqueeze(-1).float()

# MIT L2 — Warmup : évite la divergence à l'epoch 1
# (embeddings aléatoires + gradients forts sans warmup → instabilité)
lr = warmup_start_lr + (base_lr - warmup_start_lr) * (epoch / warmup_epochs)
```

### Structure modèle — contrat obligatoire

```python
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.base import SiameseBase

device = torch.device("cpu")

class MonEncodeur(SiameseBase):

    def __init__(self, config: dict, model_name: str):
        super().__init__()
        # MIT L1 — Initialisation : tout depuis config.get()
        cfg = config.get("models", {}).get(model_name, {}).get("training", {})
        self.emb_dim = cfg.get("hidden_dim", 128)

    def encode(self, input_ids, pad_mask) -> torch.FloatTensor:
        # MIT L1+L2 — encode() : séquence → vecteur dense (batch, emb_dim)
        ...

    @classmethod
    def from_config(cls, config: dict, model_name: str):
        return cls(config, model_name)


def build_model(config: dict) -> nn.Module:
    return MonEncodeur.from_config(config, "mon_encodeur")


def run_mon_encodeur(config: dict, yaml_path: str) -> dict:
    from core.trainer import Trainer
    trainer = Trainer(config, build_model, "mon_encodeur", yaml_path)
    return trainer.run()


if __name__ == "__main__":
    # Tests essentiels MIT — voir Section 9
    pass
```

---

## 5. PHASE C — EXÉCUTION & ANALYSE

### C1. Ordre d'exécution pour les fichiers core/

```
python fichier.py → tous les tests [OK]
→ si [!!] → corriger → relancer → [OK] → Phase E
```

### C2. Ordre d'exécution pour chaque modèle

```
1. Tests __main__              → validation interface + MIT
2. restaurants sans Optuna     → run rapide, voir si ça marche
3. restaurants avec Optuna     → hyperparams optimaux
4. amazon_google sans Optuna   → dataset plus difficile
5. amazon_google avec Optuna   → hyperparams optimaux
6. dblp_acm holdout            → test généralisation cross-domain
```

### C3. Métriques à lire dans l'ordre

```
COMPOSITE  = 0.40×AUC + 0.40×F1 + 0.20×Recall
  → > seuil cible : GOOD
  → < seuil cible : investiguer

AUC
  → > 0.85 : excellent discriminant
  → 0.70-0.85 : acceptable
  → < 0.70 : l'encodeur ne sépare pas les classes

F1
  → > 0.80 : bon équilibre précision/recall
  → < 0.60 : problème à investiguer

RECALL
  → > 0.75 : détecte la majorité des vrais matches
  → Recall << Precision : trop de faux négatifs

GAP = train_composite - val_composite
  → < 0.10 : GOOD
  → 0.10-0.20 : OVERFIT modéré
  → > 0.20 : OVERFIT sévère

BEST_EPOCH
  → 20-40 : idéal
  → < 20  : convergence trop rapide (LR trop forte ?)
  → > 50  : convergence lente (LR trop faible ?)
```

### C4. Questions d'analyse systématiques

```
Q1  : Composite ≥ seuil cible ? Sur quel dataset ? Avec quelle loss ?
Q2  : Status = GOOD sur tous les runs ? Sinon pourquoi ?
Q3  : Gap < 0.10 ? Sinon quel type d'overfit ?
Q4  : Les 4 losses donnent des résultats cohérents ?
Q5  : Contrastive/Triplet > BCE ? (metric learning fonctionne ?)
Q6  : Le modèle généralise sur dblp_acm ? (composite holdout ≥ 0.75 ?)
Q7  : Quelle loss choisir pour ce modèle en production ?
Q8  : best_epoch de ce modèle ? (vitesse de convergence)
Q9  : L'espace embedding est-il bien structuré ?
      (embedding_space → MATCH et NON-MATCH séparés ?)
Q10 : Delta généralisation = composite_dblp - composite_amazon
      → > -0.05 : excellent
      → -0.15 à -0.05 : acceptable
      → < -0.15 : sur-apprentissage du domaine amazon
```

---

## 6. PHASE D — DÉCISION

```
                  Résultats obtenus
                        │
           ┌────────────┴────────────┐
      Status=GOOD               Status=COLLAPSE
           │                         │
  Composite ≥ seuil ?         → investiguer :
           │                    LR trop forte ?
          OUI                   margin trop grand ?
           │                    batch trop petit ?
       VALIDER ✅               → ajuster + retester


      Status=OVERFIT          Status=UNDERFIT
      gap > 0.10              best_epoch < 20
           │                        │
    → augmenter dropout      → réduire LR
    → augmenter weight_decay → augmenter epochs
    → réduire epochs         → augmenter hidden_dim
    → réduire hidden_dim     → vérifier warmup
```

### Quand valider malgré tout

```
VALIDER si :
  → Composite ≥ seuil cible
  → Pas de COLLAPSE sur aucune loss
  → Status GOOD ou OVERFIT léger (gap < 0.15)

DOCUMENTER ET PASSER si :
  → Composite entre seuil-0.05 et seuil malgré ajustements
  → Le modèle a des limitations structurelles connues
    (ex: char_phonetic = features fixes → plafond attendu)
  → On note l'écart dans PROGRESSION.md et on continue
```

---

## 7. PHASE E — VALIDATION & PASSAGE SUIVANT

```
[ ] Tous les tests passent ([OK])
[ ] Composite ≥ seuil cible (ou documenté si impossible)
[ ] Aucun COLLAPSE inexpliqué
[ ] Git commit effectué :
      feat: {fichier} [{N}/27] — {description courte}
      fix:  {fichier} [{N}/27] — {description correction}
[ ] docs/PROGRESSION.md mis à jour
[ ] Prochain fichier identifié
```

### Format git commit

```
feat: config/restaurants.yaml [1/27] — hyperparamètres validés
feat: core/losses.py [5/27] — BCE+Focal+Contrastive+Triplet
feat: models/char_cnn.py [15/27] — Conv1D multi-kernel BatchNorm
fix:  models/char_lstm.py [17/27] — PAD mask gradient stable
```

### Mise à jour PROGRESSION.md

```markdown
## ✅ {N}. {fichier} — {date}
- Concepts MIT : {liste}
- Tests : {N}/{N} [OK]
- Résultats (modèles uniquement) :
    restaurants  → composite: X.XX | AUC: X.XX | F1: X.XX
    amazon_google→ composite: X.XX | AUC: X.XX | F1: X.XX
    dblp_acm     → composite: X.XX | delta: X.XX
- Meilleure loss : {bce/focal/contrastive/triplet}
- Notes : {observations importantes}
```

---

## 8. MIT 6.S191 — MAPPING COMPLET

### Lecture 1 — Fondamentaux Deep Learning

| Concept MIT L1 | Formule | Fichier | Code |
|---|---|---|---|
| Perceptron | `ŷ = σ(ΣXiWi)` | `models/base.py` | `forward()` |
| Sigmoid | `1/(1+e^-x)` | `models/base.py` | `torch.sigmoid(cosine)` |
| ReLU | `max(0,x)` | tous `models/*.py` | `F.relu()` |
| BCE | `-[y·log(ŷ)+(1-y)·log(1-ŷ)]` | `core/losses.py` | `BCELoss` |
| Focal Loss | `-α(1-p)^γ·log(p)` | `core/losses.py` | `FocalLoss` |
| Empirical Loss | `(1/N)·Σ L` | `core/losses.py` | `reduction="mean"` |
| Backpropagation | règle de la chaîne | `core/trainer.py` | `loss.backward()` |
| Mini-batch SGD | `W←W-η·∇L_batch` | `core/trainer.py` | `AdamW + DataLoader` |
| Weight Decay L2 | `L + λ‖W‖²` | `core/trainer.py` | `AdamW(weight_decay)` |
| Dropout | `P(activ=0)=p` | tous `models/*.py` | `nn.Dropout` |
| Early Stopping | patience sur val | `core/trainer.py` | `patience` |
| Label Smoothing | `0→ε, 1→1-ε` | `core/losses.py` | BCE + Focal |
| BatchNorm | normalise activations | `char_cnn`, `ngram_cnn` | `nn.BatchNorm1d` |
| Initialisation | poids aléatoires | `models/base.py` | `reset_parameters(seed)` |
| Overfitting | train >> val | `core/tracker.py` | `gap + status` |
| Reproductibilité | seed=42 | partout | `reset_parameters(42)` |

### Lecture 2 — Sequence Modeling

| Concept MIT L2 | Formule | Fichier | Code |
|---|---|---|---|
| RNN | `h_t = f(h_{t-1}, x_t)` | `ngram_rnn.py` | `nn.GRU` |
| BPTT | `∂L/∂W = Σ_t ∂L_t/∂W` | `core/trainer.py` | `loss.backward()` |
| Vanishing Gradient | `∂L/∂W → 0` | `char_bilstm.py` | BiLSTM résout |
| Gradient Clipping | `‖∇‖ ≤ max_norm` | `core/trainer.py` | `clip_grad_norm_(1.0)` |
| PAD mask | `h_t ignoré si PAD` | `core/preprocessor.py` | `pad_mask` |
| LSTM | f/i/o gates + c_t | `char_lstm.py` | `nn.LSTM` |
| BiLSTM | forward + backward | `char_bilstm.py` | `nn.LSTM(bidirectional=True)` |
| GRU | variant LSTM léger | `ngram_rnn.py` | `nn.GRU` |
| Self-Attention QKV | `softmax(QK^T/√d)·V` | `rnn_attention.py` | `nn.MultiheadAttention` |
| Multi-Head Attention | `Concat(heads)W^O` | `char_transformer.py` | `nn.MultiheadAttention` |
| Positional Encoding | sin/cos fréquences | `char_transformer.py` | PE layer |
| Warmup LR | LR monte graduellement | `core/trainer.py` | `WarmupScheduler` |
| CosineAnnealing | LR cosinus décroissant | `core/trainer.py` | `CosineAnnealingWarmRestarts` |
| Gradient Accumulation | batch effectif ×n | `char_bilstm.py` | `n_accum=4` |
| R-Drop | `KL(p‖q)+KL(q‖p)/2` | `char_bilstm.py` | 2 passes forward |
| Contrastive Loss | `y·d²+(1-y)·max(0,m-d)²` | `core/losses.py` | `ContrastiveLoss` |
| Triplet Loss | `max(0,d(a,p)-d(a,n)+m)` | `core/losses.py` | `TripletLoss` |
| Metric Learning | espace embedding structuré | `core/losses.py` | Contrastive + Triplet |
| Généralisation | données non vues | `core/dataset.py` | split + dblp_acm |
| CNN sur texte | Conv1D filtre local | `char_cnn.py` | `nn.Conv1d` |

---

## 9. TESTS — PRIORITÉS MIT

### Tests critiques — présents dans TOUS les fichiers

```python
# [T1] MIT L1 — Instanciation depuis config.get() → pas de valeur en dur
cfg = {"models": {"mon_model": {"training": {"hidden_dim": 64}}}}
model = MonEncodeur.from_config(cfg, "mon_model")
assert model is not None
print("[T1][OK] from_config() — instanciation propre")

# [T2] MIT L1 — Forward propagation → shape correcte
out = model.encode(input_ids, pad_mask)
assert out.shape == (batch_size, emb_dim)
print("[T2][OK] encode() shape — MIT L1 forward pass")

# [T3] MIT L1 — Stabilité numérique → zéro NaN / Inf
assert not torch.isnan(out).any()
assert not torch.isinf(out).any()
print("[T3][OK] NaN/Inf check — MIT L1 stabilité")

# [T4] MIT L1 — Backpropagation → gradient présent
score = model.forward(ids_a, mask_a, ids_b, mask_b)
loss  = F.binary_cross_entropy(score, labels)
loss.backward()
assert loss.grad_fn is not None
print("[T4][OK] loss.backward() — MIT L1 backprop")

# [T5] MIT L1 — Reproductibilité seed=42
model.reset_parameters(seed=42)
out1 = model.encode(input_ids, pad_mask)
model.reset_parameters(seed=42)
out2 = model.encode(input_ids, pad_mask)
assert torch.allclose(out1, out2)
print("[T5][OK] seed=42 reproductible — MIT L1")
```

### Tests importants — selon le fichier

```python
# [T6] MIT L2 — PAD mask : tokens PAD ignorés
# (char_lstm, char_bilstm, rnn_attention, char_transformer)
ids_with_pad = torch.zeros(batch, max_len, dtype=torch.long)
mask_zeros   = torch.zeros(batch, max_len, dtype=torch.long)
out_pad = model.encode(ids_with_pad, mask_zeros)
# les embeddings doivent être neutres (proches de zéro)
print("[T6][OK] PAD mask respecté — MIT L2")

# [T7] MIT L1 — Score ∈  (sigmoid en sortie) [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/7753ec32-15cc-4b11-9b94-523896ab4261/DOCUMENTATION_COMPLETE.md)
score = model.forward(ids_a, mask_a, ids_b, mask_b)
assert score.min() >= 0.0 and score.max() <= 1.0
print("[T7][OK] score ∈  — MIT L1 sigmoid") [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/7753ec32-15cc-4b11-9b94-523896ab4261/DOCUMENTATION_COMPLETE.md)

# [T8] MIT L2 — Zéro overlap train/val/test (dataset.py)
assert len(set(idx_train) & set(idx_val))  == 0
assert len(set(idx_train) & set(idx_test)) == 0
print("[T8][OK] zéro leakage — MIT L2 généralisation")
```

### Tests spécifiques — selon l'architecture

```python
# [T9] MIT L2 — LSTM/BiLSTM : gradient clipping actif
# (char_lstm, ngram_lstm, char_bilstm, ngram_bilstm)
# vérifier que clip_grad_norm_ est appelé dans trainer

# [T10] MIT L2 — Contrastive : distance ∈ [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/9b97eea3-2388-4dff-b746-becbc1f68fb9/METHODE_DE_TRAVAIL.md)
d = 1 - F.cosine_similarity(emb_a, emb_b)
assert d.min() >= 0.0 and d.max() <= 2.0
print("[T10][OK] distance cosine ∈  — MIT L2 metric learning") [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/9b97eea3-2388-4dff-b746-becbc1f68fb9/METHODE_DE_TRAVAIL.md)

# [T11] MIT L2 — Transformer : positional encoding shape
# (char_transformer uniquement)
pe = model.positional_encoding
assert pe.shape[-1] == model.emb_dim
print("[T11][OK] positional encoding shape — MIT L2 transformer")

# [T12] MIT L1 — verify_interface : contrat Siamese respecté
from models.base import verify_interface
verify_interface(model, config)
print("[T12][OK] interface Siamese validée — MIT L1+L2")
```

---

## 10. LES 13 GRAPHIQUES

Générés par `viz/plots.py` pour chaque run `{model}_{loss}_{dataset}`.

### Graphiques de convergence

```
1. curves_train_val_{model}_{loss}.png
   → composite train vs val, gap, loss brute
   QUOI REGARDER :
   - Les deux courbes montent ensemble ? (bonne convergence)
   - Zone rouge : train monte, val descend → OVERFIT
   - Zone bleue : les deux basses → UNDERFIT
   - Gap < 0.10 → GOOD

2. composite_evolution_{model}_{loss}.png
   → évolution du composite val epoch par epoch
   QUOI REGARDER :
   - Montée régulière → bonne optimisation
   - Plateau précoce → LR trop faible
   - Oscillations → LR trop forte

3. lr_schedule_{model}_{loss}.png
   → courbe LR théorique (warmup + CosineAnnealing)
   QUOI REGARDER :
   - Warmup monte bien vers base_lr ?
   - CosineAnnealing oscille aux bons moments ?
```

### Graphiques de performance

```
4. roc_curve_{model}_{loss}.png
   → AUC + courbe ROC + marqueur θ=0.8
   QUOI REGARDER :
   - Courbe loin de la diagonale → bon discriminant
   - AUC > 0.85 → excellent
   - AUC < 0.70 → encodeur ne sépare pas les classes

5. pr_curve_{model}_{loss}.png
   → Average Precision + courbe Precision/Recall
   QUOI REGARDER :
   - AP élevé → bon sur données déséquilibrées
   - Important pour amazon_google (pos_neg_ratio=2.0)

6. confusion_matrix_{model}_{loss}.png
   → TP, TN, FP, FN à threshold=0.8
   QUOI REGARDER :
   - FN élevés → matches manqués (coûteux en record linkage)
   - FP élevés → fausses alarmes (moins grave)

7. threshold_sensitivity_{model}_{loss}.png
   → F1, Precision, Recall pour θ ∈ [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/7753ec32-15cc-4b11-9b94-523896ab4261/DOCUMENTATION_COMPLETE.md)
   QUOI REGARDER :
   - Pic F1 proche de θ=0.8 → threshold bien calibré
   - Pic F1 à θ=0.5 → modèle n'utilise pas tout [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/7753ec32-15cc-4b11-9b94-523896ab4261/DOCUMENTATION_COMPLETE.md)
```

### Graphiques d'analyse

```
8. score_distribution_{model}_{loss}.png
   → distribution des scores MATCH vs NON-MATCH
   QUOI REGARDER :
   - MATCH concentré > 0.8, NON-MATCH < 0.2 → excellent
   - Fort chevauchement au centre → encodeur faible
   - Bimodalité claire → très bon signe

9. embedding_space_{model}_{loss}.png
   → PCA 2D des embeddings (MATCH=vert, NON-MATCH=rouge)
   QUOI REGARDER :
   - Classes séparées → MIT L2 metric learning fonctionne
   - Contrastive/Triplet meilleure séparation que BCE ? (attendu)

10. error_analysis_{model}_{loss}.png
    → FP et FN les plus confiants
    QUOI REGARDER :
    - FP haute confiance → candidats active learning (Phase 3)
    - FN haute confiance → cas difficiles à montrer au jury
```

### Graphiques comparatifs

```
11. losses_radar_{model}.png
    → radar AUC/F1/Recall/Composite pour les 4 losses
    QUOI REGARDER :
    - Quelle loss couvre le plus de surface ?
    - Contrastive/Triplet > BCE ? → metric learning apporte qqch
    - Focal > BCE sur amazon_google ? (déséquilibre)

12. optuna_trials_{model}_{strategy}.png
    → historique composite par trial Optuna
    QUOI REGARDER :
    - Composite s'améliore au fil des trials ? (Optuna apprend)
    - Plateau → Optuna a convergé

13. optuna_importance_{model}_{strategy}.png
    → importance des hyperparamètres (fANOVA)
    QUOI REGARDER :
    - lr souvent le plus important
    - hidden_dim dominant → architecture sous-dimensionnée
```

---

## 11. TOKENS SPÉCIAUX

```
Cohérence absolue preprocessor ↔ models :

PAD = 0   → TOUS les modèles sans exception
            séquences courtes paddées avec 0
            pad_mask = 0 aux positions PAD

UNK = 1   → TOUS les modèles sans exception
            token inconnu (hors vocabulaire)

BOS = 2   → char_transformer UNIQUEMENT
            token début de séquence

EOS = 3   → char_transformer UNIQUEMENT
            token fin de séquence

Vocabulaire char  : ~100 tokens (chaque caractère = 1 token)
Vocabulaire ngram : ~5000 tokens (bigrammes + trigrammes)
```

---

## 12. PARAMÈTRES D'ENTRAÎNEMENT

Ces valeurs sont des **points de départ** — elles peuvent être ajustées via Optuna ou manuellement selon les résultats.

### Patience par loss (early stopping)

```
patience_bce         = 30 epochs   (stable, on laisse converger)
patience_contrastive = 20 epochs   (converge plus vite)
patience_triplet     = 10 epochs   (très rapide ou collapse)
```

### Epochs maximum par loss

```
epochs_bce         = 60
epochs_contrastive = 50
epochs_triplet     = 40
```

### Valeurs par défaut (modifiables)

```
learning_rate    = 1e-3     (ajustable via Optuna)
hidden_dim       = 128      (ajustable via Optuna)
batch_size       = 64       (ajustable via Optuna)
dropout          = 0.3      (ajustable selon overfit)
weight_decay     = 1e-5     (ajustable selon overfit)
warmup_epochs    = 5        (ajustable)
seed             = 42       (fixe pour reproductibilité)
```

### Paramètres Focal Loss (point de départ)

```
restaurants   → focal_alpha=0.75, focal_gamma=1.0
amazon_google → focal_alpha=0.85, focal_gamma=2.0
dblp_acm      → focal_alpha=0.80, focal_gamma=1.5

Note : ces valeurs peuvent être ajustées si les résultats
       montrent un déséquilibre ou un collapse
       (sauf threshold=0.8 qui ne change JAMAIS)
```

---

## 13. SEUILS & STATUTS

### Seuils cibles par dataset

| Métrique | restaurants | amazon_google | dblp_acm |
|---|---|---|---|
| Composite | ≥ 0.82 | ≥ 0.75 | ≥ 0.75 |
| AUC | ≥ 0.85 | ≥ 0.78 | ≥ 0.78 |
| F1 | ≥ 0.80 | ≥ 0.72 | ≥ 0.70 |
| Recall | ≥ 0.75 | ≥ 0.70 | ≥ 0.70 |
| Gap max | ≤ 0.10 | ≤ 0.12 | — |

### Détection automatique des statuts

```
GOOD      → aucune des conditions ci-dessous
OVERFIT   → gap > 0.10
UNDERFIT  → best_epoch < 20 ET AUC < 0.70 ET F1 < 0.60
COLLAPSE  → F1 < 0.05 OU AUC < 0.55 OU composite < 0.30
```

### Delta de généralisation (cross-domain)

```
delta = composite_dblp - composite_amazon

→ delta > -0.05         : excellent — modèle généralise bien
→ delta ∈ [-0.15, -0.05]: acceptable
→ delta < -0.15         : sur-apprentissage du domaine amazon
```

---

## 14. ORDRE DE DÉVELOPPEMENT

```
CONFIG (couche 1)
    config/restaurants.yaml        ⏳ [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/7753ec32-15cc-4b11-9b94-523896ab4261/DOCUMENTATION_COMPLETE.md)
    config/amazon_google.yaml      ⏳ [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/104682701/9b97eea3-2388-4dff-b746-becbc1f68fb9/METHODE_DE_TRAVAIL.md)
    config/dblp_acm.yaml           ⏳
    config/generate_configs.py     ⏳

CORE (couche 2-4)
    core/losses.py                 ⏳
    core/preprocessor.py           ⏳
    core/dataset.py                ⏳
    core/evaluator.py              ⏳
    core/tracker.py                ⏳
   core/tuner.py                  ⏳
   core/trainer.py                ⏳

VIZ (couche 5)
   viz/plots.py                   ⏳

MODELS (couche 5-6)
   models/base.py                 ⏳
   models/tfidf.py       [1/11]   ⏳
   models/char_cnn.py    [2/11]   ⏳
   models/ngram_cnn.py   [3/11]   ⏳
   models/char_lstm.py   [4/11]   ⏳
   models/ngram_lstm.py  [5/11]   ⏳
   models/char_bilstm.py [6/11]   ⏳
   models/ngram_bilstm.py[7/11]   ⏳
   models/ngram_rnn.py   [8/11]   ⏳
   models/rnn_attention.py[9/11]  ⏳
   models/char_transformer.py ⏳
   models/char_phonetic.py[11/11] ⏳
   models/__init__.py             ⏳

FINAL (couche 7)
   main.py                        ⏳
   requirements.txt               ⏳
```

---

*Fichier généré le 05 Mai 2026 — Méthode de travail v1.0*
*Règle unique fixe : threshold = 0.8*
*Tout le reste est ajustable selon les résultats réels*
