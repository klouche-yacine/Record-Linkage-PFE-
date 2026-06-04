# PLAN D'ACTION — AUDIT DES RÉSULTATS

> Document **VIVANT**. Source de la méthode d'audit des 11 modèles — **4 méthodes** :
> NORMAL · TUNED · HOLDOUT-NORMAL · HOLDOUT-TUNED (CLAUDE.md §3 P9b).
> Mettre à jour le tableau de suivi (§5) après chaque modèle.
> **Pour ajouter un critère d'analyse : l'insérer dans §2 et incrémenter la numérotation.**
> ⭐ **Lire EN PREMIER** : `results/{device}/comparison_master.md` (auto, vue d'ensemble).
> PFE Record Linkage · Yacine Nobicho · Université d'Oran 1
> MàJ 2026-06-04 : 8→14 critères · threshold per-loss [0.70-0.95] · ci_status · 25 skills audit · holdout 2-modes.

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

2. **Sortie = enrichir les `resultats/{model}.md` existants** (11 fiches déjà créées) avec :
   - les 14 critères ci-dessous appliqués normal + tuned,
   - le bloc cross-dataset (synthèse comportement architecture),
   - une table d'actions hyperparamètres réinjectable en YAML.

3. **Ordre des modèles** : tfidf (baseline) → char_cnn → ngram_cnn → char_lstm → ngram_lstm →
   char_bilstm → ngram_bilstm → ngram_rnn → rnn_attention → char_transformer → char_phonetic.

4. **4 MÉTHODES distinctes (CLAUDE.md §3 P9b)** — fichiers + questions différents :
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
- **Règle absolue §3 CLAUDE.md** : jamais d'évaluation sans `evaluating-models` · jamais de FP/FN sans `analyzing-errors`.
- Chaque levier hyperparamètre cite son **ancrage MIT** (L1/L2) — exigence §3/P10 CLAUDE.md.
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
| **Signal** | `composite` vs cible **+ couple precision/recall** + `threshold` PER-LOSS + `threshold_drift`/`c8_needed` (auto) |
| **Lecture** | composite OK peut cacher recall effondré (seuil trop haut) ou precision effondrée (FP, seuil trop bas) ; `c8_needed=true` (drift>0.05) → réaligner `threshold_{loss}` vers `best_threshold_info` |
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
| **Signal** | patterns projet (CLAUDE.md §8) + `comparison_master.md` |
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

## §5 — SUIVI DE L'AUDIT

> ⏳ à faire · 🔄 en cours · ✅ fiche enrichie (14 critères + cross-dataset + actions)
> État vérifié via `comparison_master.md` (2026-06-04). DBLP `normal` = **INVALIDE** (vocab sur dblp = mémorisation).
> Tuned restaurants existe pour 5 modèles ; amazon tuned pour presque tous (voir §2 master).

| # | Modèle | Resto normal | Amz normal | DBLP holdout | Resto tuned | Amz tuned | Audit |
|---|--------|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | tfidf | ✅ 0.9879 | ✅ 0.8817 | ❌ invalide | ✅ 1.0000 | ✅ 0.9059 | ⏳ |
| 2 | char_cnn | ✅ 0.9742 | ✅ 0.8911 | ❌ invalide | ✅ 1.0000 | ✅ 0.9167 | ⏳ |
| 3 | ngram_cnn | ✅ 0.9735 | ✅ 0.9498 🏆 | ❌ invalide | ✅ 1.0000 | ✅ 0.9508 | ⏳ |
| 4 | char_lstm | ✅ 0.9461 | ✅ 0.7724 ⚠ | ❌ invalide | ✅ 0.9765 | ✅ 0.8894 (+0.117) | ⏳ |
| 5 | ngram_lstm | ✅ 0.8826 | ✅ 0.8798 | ❌ invalide | ✅ 0.9278 | ✅ 0.9499 | ⏳ |
| 6 | char_bilstm | ✅ 0.8730 | ✅ 0.7888 | ❌ invalide | ⏳ | ✅ 0.7641 (régress.) | ⏳ |
| 7 | ngram_bilstm | ✅ 0.8848 | ✅ 0.8611 | ❌ invalide | ⏳ | ✅ 0.9102 | ⏳ |
| 8 | ngram_rnn | ✅ 0.8875 | ✅ 0.8849 | ❌ invalide | ⏳ | ✅ 0.9288 | ⏳ |
| 9 | rnn_attention | ✅ 0.9578 | ✅ 0.8253 | ❌ invalide | ⏳ | ✅ 0.8295 | ⏳ |
| 10 | char_transformer | ✅ 0.9167 | ✅ 0.8413 | ❌ invalide | ⏳ | ⚠ 0.6916 (régress.) | ⏳ |
| 11 | char_phonetic | ✅ 0.9466 | ✅ 0.8338 | ❌ invalide | ⏳ | ⏳ absent | ⏳ |

**Notes runs (vérifiées via comparison_master.md §2) :**
- **DBLP « normal » sur disque = INVALIDE** (vocab construit sur dblp). Le vrai holdout 2-modes (ÉTAPE 3)
  n'est pas encore implémenté → colonnes DBLP holdout vides tant que `_run_holdout(source_mode)` non câblé.
- **Tuned non significatifs (CI overlap)** : tfidf, char_cnn, ngram_cnn restaurants (+ amazon faibles Δ).
- **Tuned gain réel** : char_lstm amazon **+0.117** · ngram_lstm amazon +0.070 · ngram_bilstm/ngram_rnn amazon.
- **Tuned RÉGRESSIONS** : char_transformer amazon −0.150 · char_bilstm amazon −0.025 (à rejeter).
- **K-fold restaurants** : 11/11 présents (char_bilstm INSTABLE ±0.047 ; reste STABLE).
- **Reste tuned restaurants** : char_bilstm, ngram_bilstm, ngram_rnn, rnn_attention, char_transformer, char_phonetic (6 non lancés).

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
