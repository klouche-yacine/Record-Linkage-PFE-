# Fiche Technique — build_comparison.py

> Chemin : `core/build_comparison.py` · Rôle : générateur du LOG MASTER de comparaison `comparison_master.md` · Statut : ✅ FINAL v1.0 (2026-06-04)

## 1. Rôle

`build_comparison.py` lit **tous** les `run_report.json` + `cv_report.json` sur disque pour un device et agrège une vue d'ensemble unique : `results/{device}/comparison_master.md`. C'est le document **à lire en premier** avant tout audit modèle. Il répond d'un coup d'œil à : qui est le meilleur ? le tuning a-t-il aidé ? les résultats sont-ils solides (CI) ? stables (K-fold) ? généralisent-ils (holdout) ?

## 2. Place dans le pipeline

- **Dépend de :** les `run_report.json` (produits par `tracker.save_run_report`) et `cv_report.json` (produits par `main._run_cross_validation`). Lecture seule — aucune dépendance lourde (json, pathlib).
- **Appelé par :** `core/tracker.py` → `save_run_report()` en fin de run (hors trial Optuna), via `try/except` (jamais bloquant). Aussi en CLI : `python core/build_comparison.py --device cpu`.

## 3. Déroulé

1. `build_comparison(device)` → scanne `results/{device}/{dataset}/{model}/{mode}/run_report.json` + `{model}/cv/cv_report.json`.
2. Agrège en 6 sections markdown :
   - **§1 Ranking NORMAL** : composite best_loss + Bootstrap CI 95 % par dataset, trié.
   - **§2 Normal vs Tuned** : Δ composite + CI overlap → verdict (gain réel / non significatif / inutile).
   - **§3 K-fold stability** : mean±std + stabilité (STABLE/INSTABLE) par modèle (restaurants).
   - **§4 Bootstrap CI solidité** : buckets TRÈS SOLIDE / SOLIDE / FRAGILE / SUSPECT (via `ci_status`).
   - **§5 Holdout DBLP** : delta_normal vs delta_tuned → tuning AIDE / NEUTRE / NUIT.
   - **§6 Décisions** : DEPLOY / REVIEW / REJECT par composite vs cible dataset.
3. Écrit `results/{device}/comparison_master.md` + §7 légende.

## 4. Éléments clés

| Fonction | Rôle |
|----------|------|
| `build_comparison(device, results_dir)` | Point d'entrée — robuste (retourne None si erreur, ne lève jamais) |
| `_scan_runs(root)` | Charge tous les run_report + cv_report en mémoire |
| `_best(report)` | (best_loss, best_composite) |
| `_ci_str` / `_ci_overlap` | Formatage CI + détection chevauchement (gain non significatif) |
| `_section_*` | Génère chaque section §1–§6 |

**Seuils** : K-fold STABLE std<0.04 · INSTABLE <0.06 · TRÈS INSTABLE ≥0.06. CI via `ci_status` evaluator. Cibles `_TARGETS` = restaurants 0.82 · amazon 0.75 · dblp 0.70.

## 5. Points d'attention / pièges

- **Jamais bloquant** : tout est dans `try/except` → un run_report corrompu ou un champ manquant ne casse ni le master ni le run en cours.
- **§4 vide sur anciens runs** : `ci_status` est un champ [v5 evaluator] — les run_reports antérieurs ne l'ont pas → section vide tant que les modèles ne sont pas relancés. Normal.
- **DBLP `normal` = invalide** : les deltas holdout ne sont significatifs qu'avec le vrai holdout 2-modes (vocab+poids source). Tant que `_run_holdout(source_mode)` n'est pas câblé, §5 reste partiel.
- **Régénération manuelle** : `python core/build_comparison.py --device {cpu|mps|gpu}`.

## 6. MIT mapping

- **L1** : Reproductibilité (vue d'ensemble unique, traçable, de tous les runs).
- **L2** : Généralisation (holdout 2-modes : delta_tuned vs delta_normal = preuve que le tuning généralise ou non).

## 7. Tests

Pas de bloc `__main__` de tests unitaires. Validé end-to-end : génère `comparison_master.md` sur les résultats réels (ranking, normal vs tuned, K-fold, décisions) sans erreur.
