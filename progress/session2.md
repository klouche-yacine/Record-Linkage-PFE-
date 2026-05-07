# SESSION2.md — Résumé Complet Session 2

## Record Linkage with Deep Learning — PFE Master 2

## Université d'Oran 1 Ahmed Ben Bella — Yacine Nobicho

## Date : Jeudi 07 Mai 2026

## Statut : v2.0 (corrigé — 5 fichiers FINALS)

---

## FICHIERS TRAITÉS CETTE SESSION

| Fichier             | N°    | Statut         | Tests  |
|---------------------|-------|----------------|--------|
| core/dataset.py     | 7/27  | ✅ FINAL v1.1  | 12/12  |
| core/losses.py      | 8/27  | ✅ FINAL v1.0  | —      |
| core/trainer.py     | 9/27  | ✅ FINAL v1.0  | —      |
| core/evaluator.py   | 10/27 | ✅ FINAL v1.0  | 20/20  |
| core/tracker.py     | 11/27 | ✅ FINAL v1.2  | 27/27  |

---

## 1. core/dataset.py — 7/27 ✅ FINAL v1.1

### Rôle

Chef d'orchestre du pipeline data.

- Charge les CSV selon `dataset_name` (restaurants / amazongoogle / dblpacm)
- Split RECORDS (StratifiedShuffleSplit, seed=42) → zéro leakage absolu
- Fit vocab preprocessors sur `df_train` UNIQUEMENT
- Encode + sauvegarde cache `.pt`
- Build paires homogènes ou hétérogènes
- Valide les paires (guards anti-crash)
- Construit les `PairDataset` + `DataLoader`

### Classes / Fonctions

| Élément                       | Rôle                                               |
|-------------------------------|----------------------------------------------------|
| `DatasetError`                | Exception unifiée avec hint                        |
| `worker_init_fn(worker_id)`   | Seed par worker → reproductibilité                 |
| `PairDataset(Dataset)`        | Retourne dict 11 clés par paire                    |
| `DatasetLoader`               | Chef d'orchestre — 7 étapes internes dans `__init__` |
| `split_records()`             | StratifiedShuffleSplit seed=42 sur RECORDS         |
| `split_records_heterogeneous()`| Split Amazon ET Google séparément                 |
| `get_or_build_pairs(split)`   | Charge cache CSV ou recalcule                      |
| `build_pairs_homogeneous(df)` | Paires positives/négatives dataset homogène        |
| `build_pairs_heterogeneous()` | Merge via mapping amazongoogle                     |
| `sample_negatives_fast()`     | Négatifs aléatoires équilibrés                     |
| `build_semi_hard_negatives()` | Négatifs semi-hard par field (E13)                 |
| `jaccard_sim(a, b)`           | Similarité Jaccard pour dédup                      |
| `dedup_pairs(pairs)`          | Supprime paires quasi-identiques (seuil 0.95)      |
| `remove_symmetric_duplicates()`| Élimine (a,b) et (b,a) doublons                  |
| `concat_record_text(row)`     | Concatène colonnes texte → string brut             |
| `add_cache_indices(df, pairs)`| Index O(1) dans tenseur cache .pt                  |
| `validate_pairs(pairs, split)`| Guards : NaN, labels 0/1, self-pairs               |
| `pairs_hash()`                | Hash config → invalidation cache                   |
| `save_pairs_cache(pairs, split)`| Sauvegarde pairs.csv + hash.json                 |
| `load_pairs_cache(split)`     | Charge cache si hash valide                        |
| `clear_pairs_cache()`         | Vide pairs.csv si clear_on_start=True              |
| `make_loader(dataset, ...)`   | Factory DataLoader reproductible                   |
| `get_train_loader(batch_size)`| None si holdout (dblpacm)                          |
| `get_val_loader(batch_size)`  | None si holdout                                    |
| `get_test_loader(batch_size)` | Toujours présent                                   |
| `get_stats()`                 | 14 clés pour MLflow/tracker.py                     |

### PairDataset — dict retourné par `__getitem__`

```python
{
    "char_ids_a":   Tensor,
    "char_mask_a":  Tensor,
    "ngram_ids_a":  Tensor,
    "ngram_mask_a": Tensor,
    "text_a":       str,
    "char_ids_b":   Tensor,
    "char_mask_b":  Tensor,
    "ngram_ids_b":  Tensor,
    "ngram_mask_b": Tensor,
    "text_b":       str,
    "label":        Tensor,
}
```

### 10 Décisions validées

| # | Décision |
|---|----------|
| Q1 | Load dédié par dataset : restaurants/dblpacm 1 CSV, amazongoogle 3 CSV |
| Q2 | Split RECORDS d'abord — règle absolue zéro data leakage |
| Q3 | Génération paires : pos_neg_ratio + dédup Jaccard 0.95 + semi-hard |
| Q4 | PairDataset retourne dict 11 clés (char/ngram/text/label) |
| Q5 | dblpacm holdout → get_train_loader=None, get_val_loader=None |
| Q6 | Classe DatasetLoader — état partagé, plus propre que fonctions |
| Q7 | Un DataLoader par split, batch_size passé en paramètre |
| Q8 | Semi-hard en PLUS des paires normales, pas en remplacement |
| Q9 | Cache paires CSV avec pairs_hash pour invalidation |
| Q10 | Un DataLoader contient tout — chaque modèle prend ce qu'il veut |

### Corrections appliquées v1.1

- `C1` — `dedup_method` lu depuis YAML (jaccard uniquement pour l'instant)
- `C4` — `clear_on_start` vide pairs.csv aussi
- `C7` — `add_cache_indices()` index O(1) dans tenseur cache .pt
- `C8` — `text_a`/`text_b` inclus dans pairs.csv sauvegardé
- `C9` — generator seed=42 shuffle reproductible
- `C10` — `worker_init_fn` seed par worker
- `C11` — `drop_last=True` train, `False` val/test
- `C12` — `persistent_workers=False` CPU

### Concepts MIT implémentés

- **MIT L1** : Mini-batch SGD, Jaccard similarity, Label binaire 0/1,
              Reproductibilité seed=42, Stabilité NaN/Inf guard
- **MIT L2** : PAD mask lookup O(1), Zéro leakage split RECORDS,
              Généralisation holdout dblpacm, Semi-hard sampling,
              Cross-domain vocab (from_cross_dataset)

### Tests — 12/12 OK

| Test | Vérifie |
|------|---------|
| T1  | `jaccard_sim` MIT L1 similarity |
| T2  | `DatasetError` format cohérent |
| T3  | `worker_init_fn` reproductibilité |
| T4  | `PairDataset` len=2 |
| T5  | `PairDataset.__getitem__` 11 clés présentes |
| T6  | Shapes tenseurs char[128], label scalaire |
| T7  | Zéro NaN/Inf dans tenseurs |
| T8  | Labels ∈ {0.0, 1.0} |
| T9  | `text_a`/`text_b` sont des strings |
| T10 | `collate_fn` text strings + tenseurs batchés |
| T11 | `validate_pairs` détecte self-pair |
| T12 | `remove_symmetric_duplicates` élimine (a,b)/(b,a) |

### Git commit

```bash
git add core/dataset.py
git commit -m "feat core/dataset.py 7/27 v1.1 PairDataset DatasetLoader 12tests FINAL"
```

---

## 2. core/losses.py — 8/27 ✅ FINAL v1.0

### Rôle

Implémentation des 4 fonctions de loss du projet.

- `BCELoss` — Binary Cross-Entropy standard
- `FocalLoss` — Focus sur exemples difficiles (α, γ)
- `ContrastiveLoss` — Paires pos/neg dans espace embedding (MIT L2)
- `TripletLoss` — Anchor/Positive/Negative semi-hard (MIT L2)

### Git commit

```bash
git add core/losses.py
git commit -m "feat core/losses.py 8/27 v1.0 BCE Focal Contrastive Triplet FINAL"
```

---

## 3. core/trainer.py — 9/27 ✅ FINAL v1.0

### Rôle

Chef d'orchestre de l'entraînement — boucle epoch + intégration evaluator/tracker.

- Boucle train/val par epoch
- Appelle `evaluator.evaluate()` après chaque epoch
- Appelle `tracker.log_epoch_detail()` + `tracker.log_epoch_progress()`
- Gestion early stopping, gradient clipping (max_norm=1.0)
- Sauvegarde best model `.pt`

### Git commit

```bash
git add core/trainer.py
git commit -m "feat core/trainer.py 9/27 v1.0 boucle epoch evaluator tracker FINAL"
```

---

## 4. core/evaluator.py — 10/27 ✅ FINAL v1.0

### Rôle

Calcul de toutes les métriques pour chaque run modèle×loss.
Retourne un dict complet 30 clés utilisé par tracker.py et trainer.py.

### Classes / Méthodes

| Méthode | Rôle |
|---------|------|
| `EvaluatorError` | Exception unifiée avec hint — même pattern Config/Preprocessor/Dataset |
| `__init__(cfg)` | Tout depuis config.get — threshold, confidence, gap_max, targets |
| `evaluate()` | Dict 30 clés : AUC, F1, Recall, Precision, Composite, TP/TN/FP/FN, gap, status, convergence... |
| `compute_composite(auc, f1, recall)` | 0.40×AUC + 0.40×F1 + 0.20×Recall — MIT L1 |
| `compute_status(gap, best_epoch, ...)` | COLLAPSE > OVERFIT > UNDERFIT > GOOD |
| `compute_convergence_speed(history)` | fast / normal / slow / no_convergence — MIT L2 |
| `compute_delta(dblp, amazon)` | Delta généralisation cross-domain — MIT L2 |
| `_compute_confidence_counts()` | FP/FN haute confiance → Active Learning Phase 3 |
| `_detect_near_misses()` | Paires limites [0.75–0.80[ et [0.80–0.85] |
| `_find_best_threshold()` | Info calibration — threshold=0.8 jamais modifié |
| `_to_numpy()` | @staticmethod Tensor/ndarray → numpy float32 |

### dict 30 clés retourné par evaluate()

```
composite, auc, f1, recall, precision, accuracy, average_precision,
tp, tn, fp, fn, gap, status, best_epoch, convergence_speed,
plateau_start, slope_early, n_high_confidence_fp, n_high_confidence_fn,
n_near_miss, near_miss_range, loss_name, threshold, best_threshold_info,
n_samples, n_pos, n_neg, pos_ratio
```

### Règles absolues

- `threshold = 0.8` — JAMAIS modifié, lu depuis YAML uniquement
- Zéro valeur en dur — tout depuis `config.get()`
- Composite = `0.40×AUC + 0.40×F1 + 0.20×Recall` — pondération fixe Architecture.md

### Concepts MIT implémentés

- **MIT L1** : Overfitting gap, Empirical Loss, Confidence Score, Composite
- **MIT L2** : Généralisation cross-domain, Metric Learning AUC, Convergence LR

### Tests — 20/20 OK

| Tests | Vérifient |
|-------|-----------|
| T01 | Instanciation threshold=0.8 conf=0.20/0.80 gap_max=0.10 |
| T02 | compute_composite valeur exacte |
| T03 | Pondération 0.40/0.40/0.20 MIT L1 |
| T04 | Status GOOD |
| T05 | Status OVERFIT (gap > 0.10) |
| T06 | Status UNDERFIT |
| T07 | Status COLLAPSE (F1 < 0.05) |
| T08 | Status COLLAPSE (AUC < 0.55) |
| T09 | evaluate() dict 30 clés composite > 0.80 |
| T10 | threshold=0.8 jamais modifié |
| T11 | Guard classe unique → AUC=0.5 |
| T12 | _compute_confidence_counts FP=1 FN=2 |
| T13 | _detect_near_misses n=4 |
| T14 | Convergence fast (best_epoch < 20) |
| T15 | Convergence slow (best_epoch > 50) |
| T16 | Convergence normal (20 ≤ best_epoch ≤ 40) |
| T17 | No convergence (composite < 0.40) |
| T18 | compute_delta MIT L2 |
| T19 | Zéro valeur en dur |
| T20 | NaN guard → EvaluatorError |

### Git commit

```bash
git add core/evaluator.py
git commit -m "feat core/evaluator.py 10/27 v1.0 AUC F1 Composite convergence 20tests FINAL"
```

---

## 5. core/tracker.py — 11/27 ✅ FINAL v1.2

### Rôle

Logger unifié : MLflow + console + fichiers `.log`.
Aucune logique d'entraînement — pur tracking/affichage.

### Structure (~1335 lignes)

```
core/tracker.py v1.2 — ~1335 lignes
══════════════════════════════════════════════════════════════
  Header E1→E15 + MIT L1/L2 mapping
  ─────────────────────────────────────────────────────────
  Section 1 — Logger Python           run.log global
  Section 2 — MLflow Parent Run       START/DONE + timer global (E11)
  Section 3 — MLflow Child Runs       timer loss + résumé (E12)
  Section 4 — log_epoch_detail()      fichier run_{loss}.log (E4)
  Section 5 — Sauvegarde artifacts    metrics_{loss}.json / run_report.json
  Section 6 — print_loss_summary()    console propre fin loss
  Section 7 — Helpers privés          _open/_write/_close log (E3)
  Section 8 — Progress Bars           log_epoch_progress  \r (E13)
                                      log_batch_progress  \r (E14)
                                      start/log_trial/end_optuna (E15)
                                      _format_bar / _format_time / _compute_eta
                                      _save_optuna_json
  ─────────────────────────────────────────────────────────
  Tests T1→T27                        if __name__ == "__main__"
══════════════════════════════════════════════════════════════
```

### Méthodes complètes

| Méthode | Ligne | Rôle |
|---------|-------|------|
| `start_parent_run()` | L.211 | Timer global + bloc START console |
| `end_parent_run()` | L.245 | Bloc DONE + temps total + Best loss + Decision |
| `start_child_run()` | L.285 | Timer loss + `_open_loss_log()` |
| `end_child_run()` | L.319 | Résumé durée + `_close_loss_log()` |
| `_open_loss_log()` | L.875 | Crée `logs/run_{loss}.log` (E3) |
| `log_epoch_detail()` | L.893 | Bloc epoch complet + ★ BEST dans fichier (E4) |
| `_write_loss_log()` | L.926 | Écriture dans le handle ouvert |
| `_close_loss_log()` | L.933 | Ferme le handle proprement |
| `log_epoch_progress()` | L.552 | Barre `\r` console + ETA (E13) |
| `log_batch_progress()` | L.598 | Barre batch `\r` + ETA (E14) |
| `start_optuna()` | L.636 | Timer Optuna + header console |
| `log_trial_progress()` | L.680 | Barre trial `\r` + is_best ★ |
| `end_optuna()` | L.750 | Summary top5 + importance + JSON |
| `_format_bar()` | L.864 | Génère `█░` proportionnel |
| `_format_time()` | L.870 | `HH:MM:SS` ou `MM:SS` |
| `_compute_eta()` | L.873 | ETA linéaire depuis elapsed |
| `_save_optuna_json()` | L.880 | `optuna_{strategy}.json` complet |
| `save_run_report()` | L.457 | `run_report.json` agrégé |
| `print_loss_summary()` | L.490 | Tableau console propre fin loss |
| `_compute_decision()` | L.514 | Status GOOD/OVERFIT/UNDERFIT/COLLAPSE |

### Attributs `__init__` v1.2

```python
self.mode               # "normal" | "tuned"
self._results_dir       # Path résultats
self._all_results       # dict agrégé toutes losses
self._global_start      # time.time() timer modèle
self._loss_start        # time.time() timer loss courante
self._optuna_start      # time.time() timer Optuna
self._optuna_trials_log # liste tous les trials
self._total_losses      # n losses prévues (pour progress)
self._loss_index        # index loss courante (1..n)
self._log_handle        # file handle run_{loss}.log (E3)
```

### Corrections appliquées v1.2 (E1→E15)

| Code | Description |
|------|-------------|
| E1  | `logger.propagate = False` — zéro double log |
| E2  | Handler console supprimé si colorama actif |
| E3  | Log dédié `logs/run_{loss}.log` par loss |
| E4  | `log_epoch_detail()` — bloc epoch complet dans fichier |
| E5  | `save_run_report()` — JSON agrégé toutes losses |
| E6  | `print_loss_summary()` — tableau console propre |
| E7  | `_compute_decision()` — statuts automatiques |
| E8  | Métriques MLflow enrichies |
| E9  | Artifacts sauvegardés dans Child Run |
| E10 | `end_parent_run()` affiche best loss + decision |
| E11 | Timer global modèle (START/DONE) |
| E12 | Timer par loss (start/end child run) |
| E13 | `log_epoch_progress()` — barre `\r` console + ETA |
| E14 | `log_batch_progress()` — barre batch `\r` + ETA |
| E15 | `start/log_trial/end_optuna` + JSON + importance |

### Règles respectées

- ✅ Zéro valeur en dur — tout depuis `config.get()`
- ✅ `log_epoch_detail()` → fichier UNIQUEMENT (E4)
- ✅ `log_epoch_progress()` → console UNIQUEMENT, overwrite `\r` (E13)
- ✅ Les deux sont **indépendants** — zéro pollution fichier/console
- ✅ Avertissements réglés (copy, optuna, statuses)

### Concepts MIT implémentés

- **MIT L1** : Overfitting gap détecté, Empirical Loss moyenne,
              Reproductibilité seed=42, Confidence Score 0.20/0.80
- **MIT L2** : Généralisation delta cross-domain, Metric Learning
              espace embedding, Convergence best_epoch

### Tests — 27/27 OK

| Tests | Vérifient |
|-------|-----------|
| T1→T19 | Logger, MLflow, metrics, report, summary... |
| T20    | `_format_bar()` proportionnel correct |
| T21    | `_format_time()` format HH:MM:SS |
| T22    | `_compute_eta()` ETA linéaire |
| T23    | `log_epoch_progress()` overwrite `\r` |
| T24    | `log_batch_progress()` overwrite `\r` |
| T25    | `start_optuna()` timer initialisé |
| T26    | `log_trial_progress()` is_best ★ |
| T27    | `end_optuna()` JSON valide |

### Git commit

```bash
git add core/tracker.py
git commit -m "feat core/tracker.py 11/27 v1.2 progress bars ETA Optuna 27tests FINAL"
```

---

## ÉTAT DU PROJET — 07 Mai 2026

| N°    | Fichier                    | Statut         | Version |
|-------|----------------------------|----------------|---------|
| 1/27  | config/restaurants.yaml    | ✅ FINAL       | v2.1    |
| 2/27  | config/amazongoogle.yaml   | ✅ FINAL       | v2.1    |
| 3/27  | config/dblpacm.yaml        | ✅ FINAL       | v2.1    |
| 4/27  | config/generate_configs.py | ✅ FINAL       | —       |
| 5/27  | core/config.py             | ✅ FINAL       | v1.2    |
| 6/27  | core/preprocessor.py       | ✅ FINAL       | v1.2    |
| 7/27  | core/dataset.py            | ✅ FINAL       | v1.1    |
| 8/27  | core/losses.py             | ✅ FINAL       | v1.0    |
| 9/27  | core/trainer.py            | ✅ FINAL       | v1.0    |
| 10/27 | core/evaluator.py          | ✅ FINAL       | v1.0    |
| 11/27 | core/tracker.py            | ✅ FINAL       | v1.2    |
| 12/27 | core/tuner.py              | 🔜 PROCHAIN   | —       |
| 13–22/27 | models/                | ⏳ À FAIRE     | —       |
| 23/27 | viz/plots.py               | ⏳ À FAIRE     | —       |
| 24/27 | notebooks/                 | ⏳ À FAIRE     | —       |
| 25–27/27 | tests/ + main.py       | ⏳ À FAIRE     | —       |

**Progression : 11/27 fichiers FINALS ✅**

---

## PROCHAIN FICHIER — core/tuner.py [12/27]

### Phase A déjà validée — Points clés retenus

- Wrapper Optuna pur — **zéro logique d'entraînement**
- `deepcopy(config)` OBLIGATOIRE avant chaque trial
- 3 stratégies séparées : `bce_focal` / `contrastive` / `triplet`
- `force_loss` lu depuis YAML pour accélérer Optuna si besoin
- `storage = sqlite:///results/{dataset}/optuna.db`
- Paramètres **JAMAIS** modifiés par Optuna : `threshold`, `seed`,
  `device`, `num_workers`, `focal_alpha`, `focal_gamma`
- Pruning Optuna actif — coupe les trials mauvais tôt
- Résultats transmis au tracker via `tracker.log_trial_progress()`
- `get_best_params(strategy)` → JSON sauvegardé dans `results/`
- Interface : `Tuner(cfg, tracker)` + `run(model_fn, strategy)`

---

## RÈGLES ABSOLUES RAPPEL

| Règle | Description |
|-------|-------------|
| R01 | Zéro valeur en dur — tout depuis `config.get()` |
| R02 | Zéro data leakage — split RECORDS avant build_pairs |
| R03 | Zéro duplication — `core/trainer.py` chef d'orchestre |
| R04 | Discussion avant code — audit complet avant chaque fichier |
| R05 | Progressivité — fondations d'abord |
| R06 | Tests intégrés — 15+ tests `if __name__ == "__main__"` |
| R07 | Corrections numérotées C1, C2... dans le header |
| R08 | MIT 6.S191 — chaque concept théorique mappé au code |
| R09 | Analyse réelle — on exécute, on lit les vrais résultats |
| R10 | Validation — on ne passe jamais au fichier suivant sans OK |
| FIXE | `threshold = 0.8` — JAMAIS modifié, lu depuis YAML uniquement |

---

*Fichier généré le 07 Mai 2026 — Session 2 complète*
*Prochain : core/tuner.py 12/27 — Phase B dès confirmation*
