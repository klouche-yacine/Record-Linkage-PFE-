# PLAN D'ACTION — AUDIT ULTIME (source du DASHBOARD interactif)

> Document **VIVANT**. Méthode d'audit des 11 modèles — **4 méthodes** :
> NORMAL · TUNED · HOLDOUT-NORMAL · HOLDOUT-TUNED (spécification projet §3 P9b).
> **OBJECTIF DÉCISIF : résultats RÉELS, FORTS, SOLIDES — `accuracy ET precision > 80 %` + recall solide.**
> Le `composite` (0.40·AUC+0.40·F1+0.20·Recall) **ne contrôle PAS la precision** → toujours exposer
> les DEUX : best_loss(composite) ET la loss qui atteint l'objectif (acc&prec>80, recall max).
> **Sortie = fiches `resultats/{model}.md` parseables** (frontmatter YAML + §0–§8 fixes) qui
> **alimentent le dashboard Gradio** → format CONSTANT (voir §SORTIE) + `00_bilan.md` + "ce qui manque".
> ⛔ **LECTURE SEULE** : aucune modif code/YAML, aucun rerun, aucun commit sans "go" explicite.
> ⭐ **Lire EN PREMIER** : `results/{device}/comparison_master.md` (auto, vue d'ensemble).
> Profondeur = **3 axes imbriqués** : chaque (dataset × modèle × loss) est une cellule à diagnostiquer.
> PFE Record Linkage · Yacine Nobicho · Université d'Oran 1
> MàJ **2026-06-11** : objectif acc&prec>80 explicite · sortie = fiches parseables dashboard ·
> matrice réelle disque (holdout-normal VALIDE 11/11 · tuned amazon 6/11 · tuned-rest 0 · holdout-tuned 0).
> Antérieur 2026-06-04 : 8→14 critères · threshold per-loss [0.70-0.95] · ci_status · 25 skills · holdout 2-modes.

---

## §0 — DÉCISIONS ACTÉES

1. **Approche = MODÈLE PAR MODÈLE** à travers les 3 datasets (pas dataset-par-dataset).
   - **Raison décisive** : DBLP-ACM est un *holdout*, pas un dataset autonome. Sa seule métrique
     utile est le **delta cross-domain** = `composite(dblp) − composite(source)`, qui se calcule
     par modèle avec le vocab de SA source (restaurants ou amazon). Il faut donc avoir les 3
     datasets du même modèle en main au même moment.
   - Avantages : narration de soutenance cohérente (« même encodeur, 3 régimes de données »),
     un seul raisonnement MIT par fiche, diagnostic d'architecture côte-à-côte.
   - Le ranking inter-modèles (angle dataset-par-dataset) est déjà couvert par `00_bilan_comparatif.md`.

2. **Sortie = CRÉER des fiches `resultats/{model}.md` FRAÎCHES et PARSEABLES** (les anciennes ont été
   SUPPRIMÉES 2026-06-04, pré-fix). Chaque fiche = **frontmatter YAML** (lu par le dashboard Gradio) +
   sections fixes **§0–§8** (mêmes titres/colonnes partout — voir §SORTIE). Contenu :
   - les 14 critères appliqués **normal + tuned**, **par loss** (jamais seulement best_loss),
   - **objectif acc&prec>80** : champion_loss_objectif + objectif_atteint true/false par dataset,
   - **sweep seuil** sur `predictions.csv` [0.70-0.95] → seuil objectif-optimal par loss,
   - bloc cross-dataset (comportement architecture resto/amazon/dblp) + table d'actions YAML.

2bis. **L'objectif prime sur le composite.** `composite` ignore la precision : un modèle "DEPLOY" au
   composite peut rater acc&prec>80. La décision finale par dataset = **DEPLOY** ssi acc&prec>80 ET CI
   non-SUSPECT ; sinon **REVIEW** (récupérable par seuil/loss) ou **REJECT/REWORK** (échec structurel
   sur toutes les losses, ex. amazon char_bilstm/char_phonetic/rnn_attention).

3. **Ordre des modèles** : tfidf (baseline) → char_cnn → ngram_cnn → char_lstm → ngram_lstm →
   char_bilstm → ngram_bilstm → ngram_rnn → rnn_attention → char_transformer → char_phonetic.

4. **4 MÉTHODES distinctes (spécification projet §3 P9b)** — fichiers + questions différents :
   - **NORMAL** (critères ①-⑦ ⑩-⑭) : « apprend-il bien ? que corriger ? » → RERUN / TUNED / LIMITE.
   - **TUNED** (critère ⑧ + ⑨ fANOVA) : « le tuning a-t-il amélioré ? » → DEPLOY / DBLP READY / RERUN TUNED.
   - **HOLDOUT-NORMAL** : delta = composite(dblp) − composite(source_normal) → ROBUSTE / SPÉCIALISÉ / FRAGILE.
   - **HOLDOUT-TUNED** : delta_tuned vs delta_normal → TUNING AIDE / NEUTRE / NUIT.

5. **Infrastructure 2026-06-04** : threshold PER-LOSS [0.70-0.95] (`config.get_threshold`) ·
   `ci_status` SOLIDE/FRAGILE/SUSPECT · `c8_needed` drift auto · bloc `hyperparameters` dans run_report.json ·
   `comparison_master.md` régénéré auto · **25 skills audit** `audit-{normal,tuned,holdout-*}` + `test-direct-ab`.

6. **Tailles test (corrigées)** : restaurants **38 paires** (16 pos/22 neg → CI large, FRAGILE, K-fold utile) ·
   amazon **588 paires** (196 pos/392 neg → CI étroit, déjà SOLIDE).

---

## §1 — RÈGLES DE LA MÉTHODE

- Les 8 critères sont **séquentiels, pas parallèles** : si ① dit que le modèle ne converge pas,
  les critères ④+ sont du bruit. Ordre = fondations → santé interne → décision → fiabilité → synthèse.
- **Chaque jugement chiffré doit être confirmé par son plot** (critère ⑦). Désaccord chiffre/plot = creuser (bug).
- **Règle absolue §3 spécification projet** : jamais d'évaluation sans `evaluating-models` · jamais de FP/FN sans `analyzing-errors`.
- Chaque levier hyperparamètre cite son **ancrage MIT** (L1/L2) — exigence §3/P10 spécification projet.
- **Ne rien lancer / relancer sans ordre explicite.** L'audit lit les résultats sur disque uniquement.

---

## §2 — LES 8 CRITÈRES D'ANALYSE

> Pour ajouter un critère : insérer ici, numéroter, et reporter dans la grille §3 + le suivi §5.

### ① Convergence réelle — *« le modèle s'entraîne-t-il vraiment ? »*
| | |
|---|---|
| **Signal** | `best_epoch` (ep★) vs `max_epochs` |
| **Lecture** | ep★=2/60 → converge avant d'explorer = **UNDERFIT lr** · ep★=max → coupé en pleine montée · ep★ milieu + plateau → **sain** |
| **Levier** | `lr` ↓ · `warmup_epochs` ↑ · `max_epochs` ↑ · `patience` |
| **MIT** | L1 (SGD, early stopping) + L2 (warmup) |
| **Plots** | G01 loss_curves · G02 composite_curve · G09 convergence · G14 lr_curve |

### ② Séparation des classes — *« distingue-t-il vraiment match / non-match ? »*
| | |
|---|---|
| **Signal** | `score_gap` = mean(score\|match) − mean(score\|non-match) |
| **Lecture** | >0.20 sain · <0.10 collapse imminent · <0.05 **COLLAPSE** (peut coexister avec AUC élevée — invisible sans ce critère) |
| **Levier** | `margin` contrastive/triplet ↑ · `temperature` · HNM on · `lr_contrastive` ↓ |
| **MIT** | L2 (metric learning, F.normalize) |
| **Plots** | **G06 score_distribution (clé)** · G11 confidence |

### ③ Généralisation — *« résultat réel ou mémorisation ? »*
| | |
|---|---|
| **Signal** | `gap` / `gap_tv` (divergence train_loss ↔ val_loss) |
| **Lecture** | +0.15 → OVERFIT léger · +0.30 → OVERFIT franc |
| **Levier** | `dropout` ↑ · `weight_decay` ↑ · scheduler |
| **MIT** | L1 (régularisation, AdamW) |
| **Plots** | G01 loss_curves · G15 gap_evolution |

### ④ Décision au seuil — *« accuracy / precision / recall réellement fortes ? »*
| | |
|---|---|
| **Signal** | **SWEEP `predictions.csv` sur [0.70-0.95]** → seuil objectif-optimal (**acc&prec>0.80, recall max**) + `composite` vs cible + `threshold` PER-LOSS + `threshold_drift`/`c8_needed` (auto) |
| **Méthode** | Pour chaque loss : balayer t∈[0.70,0.95] sur les scores de `predictions_{loss}.csv` → retenir le t qui maximise recall **sous contrainte acc>0.80 ET prec>0.80**. Si aucun t ne satisfait → loss **échoue l'objectif** (exposer le meilleur prec atteignable). `drift = |t_optimal − threshold_YAML|` ; drift>0.05 → C8 à réaligner |
| **Lecture** | composite OK peut cacher recall effondré (seuil trop haut) ou precision effondrée (FP, seuil trop bas) ; `c8_needed=true` (drift>0.05) → réaligner `threshold_{loss}` vers le seuil objectif-optimal |
| **Levier** | `threshold_{loss}` [0.70-0.95] (réalignement C8 per-loss) · `pos_weight` BCE · focal `α/γ` |
| **MIT** | L1 (focal, confusion matrix, calibration per-loss) |
| **Plots** | G03 roc · G04 pr · G05 confusion · G07 threshold_analysis |
| **Skill** | `audit-normal-threshold` (lit threshold/BTI/drift par loss) |

### ⑤ Robustesse statistique — *« le chiffre fort est-il fiable ? »*
| | |
|---|---|
| **Signal** | `ci_composite`/`ci_width`/`ci_status` (Bootstrap CI, ROBUST-A) + K-fold `mean±std`/`stability` (ROBUST-B) |
| **Lecture** | `ci_status` : SOLIDE (<0.10) · FRAGILE (<0.15) · SUSPECT (≥0.15→K-fold). Resto 38 paires → souvent FRAGILE ; amazon 588 → SOLIDE. CI qui se chevauchent = modèles non départagés |
| **Levier** | Pas un hyperparam → K-fold CV (ROBUST-B, menu [6]) pour resserrer, ou assumer l'incertitude |
| **MIT** | L2 (Bootstrap CI, K-fold) |
| **Plots** | G16 CI (à venir) · G17 K-fold (à venir) |
| **Skill** | `audit-normal-robustesse` (CI + K-fold) |

### ⑥ Comparaison des 4 losses — *« quelle loss porte l'architecture ? »*
| | |
|---|---|
| **Signal** | `best_loss` + écart entre les 4 |
| **Lecture** | bce/focal gagnent et contrastive/triplet collapsent systématiquement → le metric learning ne prend pas sur cette archi/data |
| **Levier** | `lr_{loss}` par loss · `margin` · HNM · décision : ne garder que les losses qui tiennent |
| **MIT** | L2 (contrastive/triplet) |
| **Plots** | G08 4losses |

### ⑦ Preuve visuelle — *« le comportement se voit-il ? »*
| | |
|---|---|
| **Signal** | les 15 graphiques G01–G15 |
| **Lecture** | confirme/contredit ①–⑥ ; un COLLAPSE/OVERFIT se *voit* sur G01/G06 avant les chiffres |
| **Outil** | skill `plotting-matplotlib` (lecture + plots comparatifs cross-dataset) |
| **Plots** | tous + **G10 near_misses** (zone [0.70–0.85] → `analyzing-errors`) · **G13 delta** (généralisation DBLP) · G12 dataset_stats |

### ⑧ Vérification tuned — *« le tuning a-t-il vraiment marché et optimisé > normal ? »*
| Sous-question | Signal | Verdict |
|---|---|---|
| **TPE a-t-il tourné ?** | `n_trials` dans `optuna_*_console.log` | <8 trials = Random Search déguisé → tuning **invalide** |
| **A-t-il battu le normal ?** | `composite(tuned) − composite(normal)` | ≤0 = inutile/nuisible · >0 = gain réel |
| **Gain fiable ?** | IC tuned vs IC normal | chevauchement = gain non significatif |
| **Santé dégradée ?** | score_gap tuned vs normal | composite ↑ mais nouveau COLLAPSE = piège |
| **Validation** | — | tuned validé **ssi** TPE actif (≥8 trials) ET delta>0 ET pas de nouveau collapse |
| **MIT** | L1+L2 (tuning hyperparamètres) | |

### ⑨ Sensibilité hyperparamètres — *« quel param pilote la performance ? »* (TUNED)
| | |
|---|---|
| **Signal** | importance fANOVA dans `optuna_{strategy}.json` / `optuna.db` |
| **Lecture** | param dominant (ex lr pour LSTM, dropout pour BiLSTM) → à figer · faible importance → plage YAML resserrable |
| **MIT** | L1+L2 (tuning) · **Skill** `audit-tuned-fanova` |

### ⑩ Capacité architecturale — *« archi trop petite/grande pour ce dataset ? »*
| | |
|---|---|
| **Signal** | `emb_dim`/`hidden_dim`/`num_layers` (bloc `hyperparameters`) + composite + score_gap |
| **Lecture** | petit + composite bas + score_gap sain → SOUS-CAPACITÉ · layers élevé + OVERFIT → SUR-CAPACITÉ · UNDERFIT persistant → LIMITE ARCHI |
| **Levier** | `emb_dim` ↑ · `num_heads`/`num_layers` ↓ · MIT L1 · **Skill** `audit-normal-capacite` |

### ⑪ Adéquation archi × dataset — *« ce modèle est-il fait pour ces données ? »*
| | |
|---|---|
| **Lecture** | char vocab perd le contexte sur descriptions longues amazon → ngram/transformer mieux adaptés. Explique pourquoi un modèle fort sur resto faiblit sur amazon |
| **MIT** | L2 (généralisation) · intégré à `audit-normal-cross-dataset` |

### ⑫ Gain attendu par fix — *« combien de points si je change ce param ? »*
| | |
|---|---|
| **Signal** | patterns projet (spécification projet §8) + `comparison_master.md` |
| **Lecture** | ex char_lstm amazon lr fix → +0.117 confirmé (tuned). Table priorité P1/P2/Optuna avec gain estimé |
| **Skill** | `audit-normal-hyperparams` |

### ⑭ Cohérence cross-dataset — *« robuste ou data-dépendant ? »*
| | |
|---|---|
| **Signal** | composite resto vs amazon (`comparison_master.md` §1) |
| **Lecture** | `|gap resto↔amazon|` faible → ROBUSTE · grand → DATA-DÉPENDANT (spécialisé) |
| **MIT** | L2 · **Skill** `audit-normal-cross-dataset` |

### + Bloc cross-dataset (sortie par fiche)
- Synthèse « architecture **robuste** vs **data-dépendante** » : comparer le *même* encodeur sur
  resto (noms courts homogènes) vs amazon (descriptions longues hétérogènes) vs DBLP (holdout).
- **delta DBLP en 2 MODES** : `delta_normal` (source normal) ET `delta_tuned` (source tuned) →
  comparer = le tuning aide ou nuit à la généralisation (`audit-holdout-tuned-regression`).
- **Plots holdout dédiés (auto si is_holdout)** : G13 delta · **G18** dégradation par métrique ·
  **G19** distribution shift source/dblp · **G20** transfert de seuil (drift C8 cross-domain) ·
  **G21** delta par source×loss · **G22** delta_normal vs delta_tuned.
  Lancer : `python main.py --model {m} --dataset dblp_acm --mode {normal|tuned}` (jamais d'entraînement sur dblp).

### + Table d'actions hyperparamètres (sortie par fiche)
- Pour chaque problème détecté : `modèle · dataset · loss · critère déclencheur · changement YAML A→B · MIT`.
- Directement réinjectable dans `restaurants.yaml` / `amazon_google.yaml` pour rerun ou tuned.

---

## §SORTIE — FORMAT DES LIVRABLES (CONSTANT & PARSEABLE — source dashboard)

### SORTIE 1 — `resultats/{model}.md` (une par modèle, format FIXE)

**Frontmatter YAML en tête** (le dashboard Gradio le parse) :

```yaml
---
model: {name}
complexite: ★..★★★★★
datasets:
  restaurants:    {decision: DEPLOY|REVIEW|REJECT|REWORK, best_loss: x, composite: x, acc: x, prec: x, recall: x, objectif_atteint: true|false, ci_status: SOLIDE|FRAGILE|SUSPECT}
  amazon_google:  {decision: …, best_loss: x, composite: x, acc: x, prec: x, recall: x, objectif_atteint: …, ci_status: …}
  dblp_holdout:   {delta_normal: x, delta_tuned: x, verdict: ROBUSTE|FRAGILE|absent}
champion_loss_objectif: {loss}     # loss qui atteint acc&prec>80 avec recall max
---
```

**Puis sections FIXES (mêmes titres/colonnes dans les 11 fiches) :**
- **§0** Synthèse + décision par dataset
- **§1** Tableau 4 losses × normal/tuned : `composite, auc, f1, recall, prec, acc, FP, FN, sgap, ep★, ci_width, statut`
- **§2** Logs : extraits `QUOI AMÉLIORER` (run_{loss}.log) + `bilan_4losses.log`
- **§3** Plots ouverts (lecture, seulement les décisifs/flaggés)
- **§4** Sweep seuil objectif par loss (t-optimal, acc/prec/recall, drift C8)
- **§5** Robustesse : CI (ci_status) + K-fold mean±std
- **§6** Holdout 2-modes (delta_normal / delta_tuned)
- **§7** **Table d'actions YAML** : `modèle·loss · A→B · critère · preuve(TPE/sweep) · impact chiffré(composite/acc/prec) · 🟢prouvé/🟡estimé · MIT`
- **§8** Décision finale par dataset

### SORTIE 2 — `resultats/00_bilan.md`
Classement objectif (acc&prec>80, recall) amazon+resto · **lois transverses** (ngram≫char ? collapse
contrastive ? tuning aide/nuit ? capacité≠perf ?) · liste maître des modifs (priorité+impact) ·
décisions par modèle×dataset · **MATRICE DES TROUS** (runs manquants, voir §5).

### SORTIE 3 — "CE QUE TU AS OUBLIÉ" (proactif)
Runs absents · critères non-auditables faute de données · incohérences doc↔code · code mort ·
features jamais testées (ROBUST-A/B/C, MLflow LoggedModel/Tracing, plots G16/G17) · métriques
manquantes pour le dashboard. Pour chaque oubli : **pourquoi ça compte + proposition concrète**.

### SORTIE 4 — EXPLICATION ORALE DÉTAILLÉE
Par dataset × modèle × loss : ce qui marche, ce qui casse, pourquoi (logs/plots/CI), diagnostic.
**Puis on décide ENSEMBLE — rien appliqué avant "go".**

---

## §MÉTHODES — DÉROULÉ M1 → M5 (par modèle, dans l'ordre tfidf → … → char_phonetic)

> Pour chaque modèle : annoncer le modèle, dérouler M1→M5, ouvrir plots+logs+bilan_4losses,
> écrire la fiche parseable. **Ne jamais conclure "GOOD" sans `evaluating-models` + robustesse CI.**
> Point d'entrée : `audit-model-complet {model}` (orchestre) OU dérouler à la main ci-dessous.

### M1 — NORMAL (resto puis amazon) — skills `audit-normal-*` (les 4 losses)
① convergence · ② séparation/score_gap · ③ généralisation gap_tv · ④ **SWEEP `predictions.csv`**
[0.70-0.95] → seuil objectif-optimal (acc&prec>0.80, recall max) + drift C8 · ⑤ robustesse
`ci_composite`/`ci_precision` (Bootstrap) → SOLIDE/FRAGILE/SUSPECT + K-fold mean±std · ⑥ 4 losses
(objectif vs composite) · ⑦ **OUVRIR les PNG** (score_distribution, threshold_analysis, 4losses,
confusion, roc, near_misses) · ⑩ capacité · ⑪⑭ cross-dataset ngram/char · ⑫ table d'actions.
**LIRE** : `run_{loss}.log` (HYPERPARAMÈTRES, QUOI AMÉLIORER, near-misses, auto-verdict) +
`bilan_4losses.log`. `analyzing-errors` si ≠GOOD : bandes de score FP/FN → récupérable par seuil VS structurel.

### M2 — TUNED (resto puis amazon) — skills `audit-tuned-*`
⑧a **TPE actif** (`optuna_*.json` n_trials≥8 sinon STOP) · ⑧b⑧c delta + CI overlap · ⑧d régression/collapse ·
⑨ fANOVA · baseline. **Lire `best_params_{strategy}.json`** (vérité data-driven pour caler un rerun) +
plafond TPE (= capacité réelle). Verdict **VALIDE / INVALIDE / PARTIEL**.
> ⚠ Disque : tuned amazon **6/11** · tuned restaurants **0/11** → M2 partiel/absent (voir §5 matrice).

### M3 — HOLDOUT-NORMAL — skills `audit-holdout-normal-*`
delta = composite(dblp) − composite(source) par source×loss · plots G13/G18-G22 · **ROBUSTE / SPÉCIALISÉ / FRAGILE**.
> ✅ Disque : 11/11 valides (fix §10e).

### M4 — HOLDOUT-TUNED — skills `audit-holdout-tuned-*`
delta_tuned vs delta_normal → **TUNING AIDE / NEUTRE / NUIT**.
> ❌ Disque : **0/11** (source tunée purgée) → M4 NON auditable, G22 vide.

### M5 — `test-direct-ab` : paires réelles A↔B (vérif pratique, démo soutenance).

---

## §PIÈGES — À RECONTRÔLER (vérifiés à la dure)

- **Faux OVERFIT** : ep★=2 + AUC basse = **UNDERFIT lr** (le TPE baisse le dropout, ne l'augmente pas).
- **margins ↑ contre-productifs** (le TPE préfère bas).
- **Code mort** : grep le call-site d'un flag avant de croire qu'il agit (ex. `hard_negative_mining`).
- **Doc drift** : YAML/code = vérité, pas les fiches (vérifier `pos_neg_ratio`, `label_smoothing`,
  `vocab_type`, seuils). Ex. déjà vu : spécification projet §8 disait char_lstm resto 0.9461 → disque = 1.000.
- **Runs manquants** : dresser la MATRICE réelle model×dataset×mode (`find run_report.json`) — voir §5.
- **Composite ≠ objectif** : best_loss(composite) ≠ loss qui atteint acc&prec>80 → **exposer les deux**.
- **Perfect score = SUSPECT** : composite 1.000 sur 38 paires + K-fold instable → pas un champion.
- **recall=1.000 à precision basse** (holdout dblp, seuil trop bas) = predict-all-positive, pas une force.

---

## §3 — GRILLE CONSOLIDÉE

```
NORMAL (①-⑦ ⑩-⑭) :
① Convergence réelle    (ep★/max_epochs)      → lr, warmup, epochs          [G01,G02,G09,G14]   MIT L1+L2  audit-normal-convergence
② Séparation classes    (score_gap)           → margin, temp, HNM           [G06,G11]           MIT L2     audit-normal-separation
③ Généralisation        (gap_tv)              → dropout, wd, scheduler       [G01,G15]           MIT L1     audit-normal-generalization
④ Décision au seuil     (composite+P/R+drift) → threshold_{loss}, pos_w, α/γ [G03,G04,G05,G07]   MIT L1     audit-normal-threshold
⑤ Robustesse stat.      (ci_status + K-fold)  → K-fold [6]                   [G16,G17]           MIT L2     audit-normal-robustesse
⑥ Comparaison losses    (best_loss)           → lr_loss, margin, HNM         [G08]               MIT L2     audit-normal-losses
⑦ Preuve visuelle       (G01–G15)             → confirme ①–⑥                [tous]              —          audit-normal-visuals
⑩ Capacité archi        (emb/hidden/layers)   → emb_dim, num_heads/layers    [—]                 MIT L1     audit-normal-capacite
⑪ Archi × dataset       (vocab vs longueur)   → choix archi                  [G12]               MIT L2     audit-normal-cross-dataset
⑫ Gain attendu          (patterns projet)     → priorité P1/P2/Optuna        [—]                 MIT L1+L2  audit-normal-hyperparams
⑭ Cross-dataset         (resto↔amz)           → robuste vs data-dépendant    [—]                 MIT L2     audit-normal-cross-dataset

TUNED (⑧ ⑨) :
⑧ Vérification tuned    (n_trials, Δ, overlap)→ valide/invalide le tuning    [optuna console]    MIT L1+L2  audit-tuned-{tpe,delta,regression}
⑨ Sensibilité fANOVA    (importance params)   → quoi figer/explorer          [optuna.db]         MIT L1+L2  audit-tuned-fanova

HOLDOUT (NORMAL + TUNED) :
H  delta cross-domain    (dblp − source)       → ROBUSTE/SPÉCIALISÉ/FRAGILE   [G13]               MIT L2     audit-holdout-{normal,tuned}-*
   delta_tuned vs delta_normal → TUNING AIDE/NEUTRE/NUIT

+ table actions hyperparamètres → réinjectable YAML · + test-direct-ab (vérif pratique A↔B)
```

---

## §4 — SKILLS À INVOQUER

**Skills d'audit DÉDIÉES (25, créées 2026-06-04 — lecture disque, zéro impact code) :**

| Famille | Skills | Orchestrateur |
|---------|--------|---------------|
| **NORMAL** (11) | `audit-normal-{convergence,separation,generalization,threshold,robustesse,losses,visuals,capacite,hyperparams,cross-dataset}` | `audit-normal-complet` |
| **TUNED** (6) | `audit-tuned-{tpe,delta,regression,fanova,baseline}` | `audit-tuned-complet` |
| **HOLDOUT-NORMAL** (3) | `audit-holdout-normal-{delta,separation}` | `audit-holdout-normal-complet` |
| **HOLDOUT-TUNED** (3) | `audit-holdout-tuned-{delta,regression}` | `audit-holdout-tuned-complet` |
| **MASTER + E** | `test-direct-ab` (vérif A↔B) | `audit-model-complet` (les 4 méthodes, 1 modèle) |

**Skills génériques (existantes) :**

| Skill | Quand | Critères | Statut |
|---|---|---|---|
| `evaluating-models` | chaque modèle, jugement composite/losses/status | ④ ⑥ ⑧ | 🔴 **obligatoire §3** |
| `analyzing-errors` | dès OVERFIT/UNDERFIT ou FP/FN à inspecter (G05/G10) | ④ ⑦ | 🔴 **obligatoire §3** |
| `plotting-matplotlib` | lecture/interprétation G01–G15 + plots comparatifs | ⑦ | 🟢 systématique |
| `tracking-experiments` | comparer runs proprement (cross-dataset, nommage) | cross-dataset ⑧ | 🟡 utile |
| `writing-thesis-ml` | rédaction synthèse « comportement architecture » | synthèse | 🟡 sortie soutenance |
| `training-pytorch` | *si* modification d'une boucle pour rerun | levier ① ② | 🔵 conditionnel |
| `tuning-optuna` | analyse approfondie des best_params / fANOVA (critère ⑨) | ⑧ ⑨ | 🟡 phase tuned |

**Point d'entrée recommandé** : `audit-model-complet` (un modèle, 4 méthodes) → délègue aux skills atomiques.
**Lancés systématiquement** : `evaluating-models` + `plotting-matplotlib` ; `analyzing-errors` dès statut ≠ GOOD.

---

## §5 — SUIVI DE L'AUDIT + MATRICE RÉELLE (vérifiée disque **2026-06-11**)

> ⏳ à faire · 🔄 en cours · ✅ fiche écrite (frontmatter + §0–§8)
> Composites = `comparison_master.md §1` (rerun complet). **Objectif** = une loss atteint acc&prec>80
> (extraction `metrics.json` 2026-06-11). **OBJ resto/amz** : ✅ = au moins une loss passe · ❌ = aucune.
> **DBLP holdout-normal = VALIDE** (fix §10e spécification projet : vocab+poids source, 11/11 + 6 graphes).

| # | Modèle | Resto comp. | OBJ resto | Amz comp. | OBJ amz | Δ holdout-N | K-fold | Audit |
|---|--------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | tfidf | 0.988 | ✅ triplet | 0.889 | ✅ contrastive | 0.074 | INSTABLE | ⏳ |
| 2 | char_cnn | 0.986 | ✅ focal | 0.888 | ✅ triplet | 0.085 | STABLE | ⏳ |
| 3 | ngram_cnn | 0.973 | ✅ triplet | 0.947 🏆 | ✅ triplet | 0.062 | STABLE | ⏳ |
| 4 | char_lstm | **1.000** 🚩 | ✅ focal | 0.847 | ✅ focal | 0.107 | INSTABLE | ⏳ |
| 5 | ngram_lstm | 0.952 | ✅ bce | 0.913 | ✅ bce | 0.146 | STABLE | ⏳ |
| 6 | char_bilstm | 0.889 | ✅ bce | 0.802 | ❌ **REJECT** (p≤0.69) | 0.145 | INSTABLE | ⏳ |
| 7 | ngram_bilstm | 0.934 | ✅ triplet | 0.878 | ✅ focal | 0.093 | STABLE | ⏳ |
| 8 | ngram_rnn | 0.831 | ✅ focal¹ | 0.846 | ✅ triplet² | 0.243 | INSTABLE | ⏳ |
| 9 | rnn_attention | 0.915 | ✅ focal | 0.846 | ❌ **REJECT** (p≤0.78) | 0.114 | STABLE | ⏳ |
| 10 | char_transformer | 0.942 | ✅ contrastive³ | 0.865 | ✅ focal | 0.102 | STABLE | ⏳ |
| 11 | char_phonetic | 0.920 | ✅ focal | 0.849 | ❌ **REJECT** (p≤0.75) | 0.079 | STABLE | ⏳ |

¹²³ **best_loss(composite) ≠ loss objectif** : ngram_rnn resto (triplet collapse p=0.42 → objectif via focal) ·
ngram_rnn amz (focal échoue → triplet) · char_transformer resto (focal p=0.80 limite → contrastive p=0.92).

**MATRICE DES TROUS (SORTIE 2/3) — ce qui n'existe PAS sur disque :**
- **Tuned restaurants : 0/11** → méthode M2 NON auditable côté resto.
- **Tuned amazon : 6/11** (tfidf, char_cnn, ngram_cnn, char_lstm, ngram_lstm, char_bilstm) — 5 manquants
  (ngram_bilstm, ngram_rnn, rnn_attention, char_transformer, char_phonetic) — run PID 92310 en cours.
- **Holdout-TUNED : 0/11** → méthode M4 (tuning aide/nuit la généralisation ?) **NON auditable**, G22 vide.
- **3 REJECT amazon** : char_bilstm (p≤0.69), char_phonetic (p≤0.75), rnn_attention (p≤0.78) — échouent
  l'objectif sur **toutes** les losses. Tuning ne sauve pas char_bilstm (tuned 0.693 contrastive, régression).

**🚩 ANOMALIE À INVESTIGUER** : char_lstm restaurants = **composite 1.000** (acc/prec/recall/AUC tous parfaits)
sur **38 paires** de test + K-fold **INSTABLE ±0.060** → statistiquement **SUSPECT**, pas un champion.
Le master log le classe #1 — la fiche/dashboard doit le marquer SUSPECT et promouvoir tfidf/ngram_cnn.

**Tuned amazon (master §2) — gains rares :** seul **ngram_lstm +0.037 (gain réel, CI disjoints)** ;
char_cnn/tfidf/ngram_cnn « non significatifs » (CI overlap) ; char_lstm tuned **−0.013 (inutile)** ;
char_bilstm tuned **0.693 (régression)**. → loi transverse : **le tuning n'aide quasiment pas**.

---

## §6 — JOURNAL DES AJOUTS À LA MÉTHODE

> Tracer ici tout critère/règle ajouté en cours de route (date + quoi + pourquoi).

- *(2026-06-03)* Création du plan. 8 critères + bloc cross-dataset + table actions. Ajout du critère ⑦ (plots)
  et ⑧ (vérification tuned) sur demande utilisateur.
- *(2026-06-04)* **Extension majeure 8→14 critères + 4 méthodes.** Ajout ⑨ sensibilité fANOVA,
  ⑩ capacité architecturale, ⑪ adéquation archi×dataset, ⑫ gain attendu, ⑭ cohérence cross-dataset.
  Séparation en **4 méthodes** distinctes (NORMAL / TUNED / HOLDOUT-NORMAL / HOLDOUT-TUNED) — fichiers
  + questions + sorties différents. **Threshold PER-LOSS [0.70-0.95]** (`config.get_threshold`, validé) →
  critère ④ enrichi (drift C8 auto `c8_needed`). ⑤ enrichi : `ci_status` SOLIDE/FRAGILE/SUSPECT +
  K-fold stability. **Holdout en 2 modes** (delta_normal vs delta_tuned). Création de **25 skills d'audit**
  dédiées + `comparison_master.md` auto (lire en premier). Correction tailles test : amazon 60→**588**.
  Code : `config.py`/`evaluator.py`/`tracker.py` modifiés + `core/build_comparison.py` créé (smoke 11/11 ✅).
- *(2026-06-11)* **Réorientation OBJECTIF + sortie DASHBOARD.** Objectif décisif explicité : `acc&prec>80`
  (le composite ne contrôle pas la precision → exposer best_loss(composite) ET champion_loss_objectif).
  Sortie redéfinie : **fiches `resultats/{model}.md` FRAÎCHES et PARSEABLES** (frontmatter YAML + §0–§8)
  alimentant le **dashboard Gradio** + `00_bilan.md` + SORTIE 3 "ce qui manque" + SORTIE 4 oral.
  Critère ④ : **sweep explicite `predictions.csv` [0.70-0.95]** (recall max sous acc&prec>80).
  §5 remplacé par la **matrice réelle disque** : holdout-normal VALIDE 11/11 (fix §10e, l'ancien
  "INVALIDE" était caduc) · tuned amazon 6/11 · tuned-rest 0 · holdout-tuned 0. Flags : char_lstm resto
  1.000 SUSPECT · 3 REJECT amazon (char_bilstm/char_phonetic/rnn_attention) · tuning quasi inutile.
- *(2026-06-11)* **Ajout protocole M1→M5 + §PIÈGES + §PHASES AVAL.** Déroulé explicite des 4 méthodes
  (M1 normal, M2 tuned, M3 holdout-normal, M4 holdout-tuned, M5 test-direct-ab) avec leur état disque ·
  section pièges (faux overfit, code mort, doc drift, composite≠objectif, perfect=suspect) ·
  les SORTIE 1-4 déclarées **base de données du dashboard Gradio** (phases aval ci-dessous).

---

## §PHASES AVAL — LE DASHBOARD ET LE RESTE (deadline samedi)

> **Les SORTIE 1-4 de l'audit SONT la base de données du dashboard interactif.**
> Le dashboard ne recalcule rien : il **lit** les fiches `resultats/{model}.md` (frontmatter parseable)
> + `00_bilan.md` + `run_report.json` + plots `results/cpu/`. Donc **l'audit doit être fait d'abord**.

### PHASE 0 — Audit (ce document) → produit la base de données
Fiches parseables `resultats/{model}.md` (×11) + `00_bilan.md` + "ce qui manque" + oral. **LECTURE SEULE.**

### PHASE 1 — App Gradio (dashboard + démo), 1 fichier `app.py`, lit `results/cpu/` (pipeline intouché)
| Tab | Rôle | Source de données |
|-----|------|-------------------|
| **Tab 1 — Dashboard** | ranking 11 modèles, normal vs tuned + CI, holdout, viewer plots | **frontmatter des fiches** `resultats/*.md` + `comparison_master.md` + plots |
| **Tab 2 — Test A–B** | le jury saisit record A + B → dropdown modèle(11) + loss(4) → MATCH/NON-MATCH | `model.pt` + vocab source (réutilise `test-direct-ab`/holdout) |
| **Tab 3 — Active Learning** (Option 1, démo) | uncertainty sampling : paires near-miss [0.70-0.85] rangées par ambiguïté → "labelliser" → liste à annoter, **sans réentraînement** | `predictions.csv` + infra G10 near_misses |

Ordre de build : skeleton → Tab 2 (cœur démo) → Tab 1 → Tab 3 → smoke-test app.

### PHASE 2 — Présentation (en DERNIER)
Slides : app Gradio en live + screenshots de secours. Inclure **1 phrase honnête** : « hyperparamètres
sélectionnés via Optuna TPE → scores tuned = estimation haute » (limite assumée, voir §PIÈGES tuning).

### PARKÉ (décidé, pas avant samedi)
- Fix fuite tuning (Optuna optimise le test, pas la val) → phrase honnête en slides, **zéro rerun**.
- Tuned-rest (0/11) · holdout-tuned (0/11) · 5 amazon-tuned manquants → documentés comme trous (`00_bilan.md`).
- PID 92310 (tuning amazon en cours) → **décision différée**.
