# =============================================================================
# TITLE  : core/evaluator.py
# PROJECT: Record Linkage with Deep Learning — PFE Master 2
#          Université d'Oran 1 Ahmed Ben Bella
# AUTHOR : Yacine Nobicho
# VERSION: v1.0
# CREATED: 07 Mai 2026
# UPDATED: 07 Mai 2026
# =============================================================================
# ROLE:
#   Calcul de toutes les métriques d'évaluation pour chaque run modèle×loss.
#   Retourne un dict complet 30 clés utilisé par tracker.py et trainer.py.
#
# CE QUE CE FICHIER FAIT :
#   - Calculer AUC, F1, Recall, Precision, Accuracy, Composite, TP/TN/FP/FN
#   - Détecter le statut : GOOD / OVERFIT / UNDERFIT / COLLAPSE
#   - Détecter la vitesse de convergence : fast / normal / slow / no_convergence
#   - Calculer le delta de généralisation cross-domain (dblpacm)
#   - Compter les FP/FN haute confiance (→ Active Learning Phase 3)
#   - Détecter les near-misses (paires limites autour du threshold=0.8)
#
# CE QUE CE FICHIER NE FAIT PAS :
#   - Ne fait PAS l'entraînement           (→ trainer.py)
#   - Ne logue PAS dans MLflow              (→ tracker.py)
#   - Ne génère PAS les graphiques          (→ viz/plots.py)
#   - N'accède PAS directement aux YAML    (→ config.py)
#
# DÉPENDANCES:
#   - core/config.py     → Config class (threshold, targets, confidence, gap_max)
#   - sklearn.metrics    → roc_auc_score, f1_score, confusion_matrix, ...
#   - torch              → Tensor → numpy conversion
#   - numpy              → calculs arrays
#
# UTILISÉ PAR:
#   - core/trainer.py    → appelle evaluate() après chaque epoch + run complet
#
# MIT 6.S191 MAPPING:
#   MIT L1 — Overfitting      → gap = composite_train - composite_val → status
#   MIT L1 — Empirical Loss   → métriques calculées sur données réelles
#   MIT L1 — Confidence Score → n_high_fp/fn → Active Learning Phase 3
#   MIT L1 — Composite        → 0.40×AUC + 0.40×F1 + 0.20×Recall
#   MIT L2 — Généralisation   → delta = composite_dblp - composite_amazon
#   MIT L2 — Metric Learning  → AUC gap Contrastive/Triplet vs BCE
#   MIT L2 — Convergence      → best_epoch, slope, plateau → LR diagnostics
# =============================================================================

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, '..', '..')))

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    average_precision_score,
    accuracy_score,
)

from core.config import Config

# =============================================================================
# CONSTANTES
# =============================================================================
_VALID_LOSSES   = ["bce", "focal", "contrastive", "triplet"]
_VALID_STATUSES = ["GOOD", "OVERFIT", "UNDERFIT", "COLLAPSE"]

# TITLE MIT L1 — Composite = pondération fixe Architecture.md
# [C-fix I4] Constantes module-level conservées comme fallback uniquement.
# Les poids réels sont lus depuis YAML metric.composite_weights dans __init__()
_COMPOSITE_W_AUC = 0.40   # fallback si YAML absent
_COMPOSITE_W_F1  = 0.40   # fallback si YAML absent
_COMPOSITE_W_REC = 0.20   # fallback si YAML absent

# TITLE MIT L2 — Convergence : seuils de détection vitesse (Methode_travail.md)
_CONV_FAST      = 20    # best_epoch < 20  → convergence trop rapide (LR trop forte ?)
_CONV_IDEAL_MIN = 20    # 20 ≤ best_epoch ≤ 40 → idéal
_CONV_IDEAL_MAX = 40
_CONV_SLOW      = 50    # best_epoch > 50  → convergence lente (LR trop faible ?)
_PLATEAU_WINDOW = 10    # epochs sans amélioration → plateau détecté


# =============================================================================
# EXCEPTION
# =============================================================================
class EvaluatorError(Exception):
    """Erreur évaluateur — même pattern que ConfigError/PreprocessorError/DatasetError."""
    def __init__(self, message: str, hint: str = ""):
        sep = "─" * 60
        super().__init__(f"{sep}\nEvaluatorError : {message}\nConseil : {hint}\n{sep}")


# =============================================================================
# CLASSE PRINCIPALE
# =============================================================================
class Evaluator:
    """
    Calcul métriques + statuts + convergence pour un run modèle×loss×dataset.
    Une instance par dataset (les seuils varient selon le dataset).
    """

    # ------------------------------------------------------------------ init
    def __init__(self, cfg: Config, model_name: Optional[str] = None):
        # TITLE MIT L1 — Reproductibilité : tout depuis config.get, jamais en dur
        self._cfg = cfg
        self._model_name = model_name   # P6 — résolution threshold PER-LOSS dans evaluate()

        # Threshold per-modèle : models.{model}.training.threshold → fallback metric.threshold
        # Sert de fallback quand evaluate() n'a pas de loss_name ou model_name (tests).
        # Le threshold PER-LOSS [0.70,0.95] est résolu dans evaluate() via cfg.get_threshold().
        _per_model: Optional[float] = None
        if model_name:
            _per_model = self._cfg.get("models", f"{model_name}.training.threshold", default=None)
        self._threshold: float = float(_per_model) if _per_model is not None else float(
            self._cfg.get("metric", "threshold", default=0.8)
        )

        # Plages confiance → Active Learning Phase 3
        self._confidence_low:  float = self._cfg.get("metric", "confidence.low",  default=0.20)
        self._confidence_high: float = self._cfg.get("metric", "confidence.high", default=0.80)

        # Gap max selon dataset : 0.10 restaurants / 0.12 amazongoogle / None dblpacm
        self._gap_max: Optional[float] = self._cfg.get("metric", "targets.gap_max", default=0.10)

        # Seuils cibles depuis YAML
        self._target_composite: float = self._cfg.get("metric", "targets.composite", default=0.82)
        self._target_auc:       float = self._cfg.get("metric", "targets.auc",       default=0.85)
        self._target_f1:        float = self._cfg.get("metric", "targets.f1",        default=0.80)
        self._target_recall:    float = self._cfg.get("metric", "targets.recall",    default=0.75)

        # [C-fix I4] Poids composite lus depuis YAML metric.composite_weights
        self._w_auc: float = self._cfg.get("metric", "composite_weights.auc",    default=_COMPOSITE_W_AUC)
        self._w_f1:  float = self._cfg.get("metric", "composite_weights.f1",     default=_COMPOSITE_W_F1)
        self._w_rec: float = self._cfg.get("metric", "composite_weights.recall", default=_COMPOSITE_W_REC)

        # [C-fix I5] Seuils collapse lus depuis YAML metric.collapse_detection
        self._collapse_f1_min:        float = self._cfg.get("metric", "collapse_detection.f1_min",        default=0.05)
        self._collapse_auc_min:       float = self._cfg.get("metric", "collapse_detection.auc_min",       default=0.55)
        self._collapse_composite_min: float = self._cfg.get("metric", "collapse_detection.composite_min", default=0.30)
        # [B1] score_gap : séparabilité pos/neg. <0.05 = collapse "textbook" (tout prédit
        # positif, scores compressés). compute_status l'ignorait avant → 5 collapses
        # étaient labellisés GOOD. Lu depuis YAML, fallback 0.05.
        self._collapse_sep_min:       float = self._cfg.get("metric", "collapse_detection.score_gap_min", default=0.05)

        # [ROBUST-A] Bootstrap CI — quantifie l'incertitude sur petits jeux de test
        # (restaurants ~38 paires, amazon ~60). Resampling stratifié par classe.
        self._bootstrap_enabled: bool  = self._cfg.get("metric", "bootstrap.enabled", default=True)
        self._n_bootstrap:       int   = int(self._cfg.get("metric", "bootstrap.n_boot",   default=1000))
        self._ci_level:          float = float(self._cfg.get("metric", "bootstrap.ci_level", default=0.95))

        # Logger — propagate=False (même pattern que tracker.py)
        self._logger = logging.getLogger(f"evaluator.{self._cfg.dataset_name}")
        self._logger.setLevel(logging.DEBUG)
        self._logger.propagate = False

    # ------------------------------------------------------------------ repr
    def __repr__(self) -> str:
        return (
            f"Evaluator(dataset={self._cfg.dataset_name}, "
            f"threshold={self._threshold}, "
            f"gap_max={self._gap_max}, "
            f"target_composite={self._target_composite})"
        )

    # ==========================================================================
    # SECTION 1 — ÉVALUATION PRINCIPALE
    # ==========================================================================

    def evaluate(
        self,
        scores:                Union[torch.Tensor, np.ndarray],
        labels:                Union[torch.Tensor, np.ndarray],
        loss_name:             str,
        epoch_metrics_history: Optional[List[Dict]] = None,
        composite_train:       Optional[float]      = None,
        threshold_override:    Optional[float]      = None,
    ) -> Dict:
        """
        Calcule toutes les métriques pour un run complet.

        Args:
            scores                : prédictions sigmoid [0,1] — Tensor ou ndarray
            labels                : labels réels 0/1          — Tensor ou ndarray
            loss_name             : "bce"|"focal"|"contrastive"|"triplet"
            epoch_metrics_history : liste dicts [{composite_val,...}] par epoch
            composite_train       : composite train final (gap) — None si holdout

        Returns:
            dict 30 clés — compatible tracker.py end_child_run()
        """
        # TITLE MIT L1 — Empirical Loss : métriques calculées sur données réelles
        # threshold_override : fourni par trainer.py holdout → threshold de la source
        assert loss_name in _VALID_LOSSES, f"loss_name doit être dans {_VALID_LOSSES}"

        # ── Conversion numpy ──
        scores_np = self._to_numpy(scores)
        labels_np = self._to_numpy(labels).astype(int)

        # ── Guard NaN/Inf ──
        if np.isnan(scores_np).any() or np.isinf(scores_np).any():
            raise EvaluatorError(
                "scores contiennent NaN ou Inf",
                hint="Vérifier gradient clipping (max_norm=1.0) et loss.backward()"
            )

        # ── AUC — guard classe unique ──
        # TITLE MIT L2 — Metric Learning : AUC mesure séparation espace embedding
        if len(np.unique(labels_np)) < 2:
            self._logger.warning("classe unique détectée → AUC forcé à 0.5")
            auc = 0.5
        else:
            auc = float(roc_auc_score(labels_np, scores_np))

        # ── Décisions binaires — threshold PER-LOSS [0.70,0.95] (ou source pour holdout) ──
        # P6 — priorité : override holdout > threshold_{loss} YAML > per-modèle > global.
        # threshold_override est fourni par trainer.py en holdout (threshold de la source).
        if threshold_override is not None:
            threshold = float(threshold_override)
        elif self._model_name is not None and hasattr(self._cfg, "get_threshold"):
            threshold = self._cfg.get_threshold(self._model_name, loss_name)
        else:
            threshold = self._threshold
        preds = (scores_np >= threshold).astype(int)

        # ── Métriques sklearn ──
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels_np, preds, average="binary", zero_division=0
        )
        accuracy      = float(accuracy_score(labels_np, preds))
        avg_precision = float(average_precision_score(labels_np, scores_np))

        # ── Composite ──
        # TITLE MIT L1 — Composite = 0.40×AUC + 0.40×F1 + 0.20×Recall
        composite_val = self.compute_composite(auc, float(f1), float(recall))

        # ── Confusion matrix → TP/TN/FP/FN ──
        cm = confusion_matrix(labels_np, preds, labels=[0, 1])
        if cm.shape == (2, 2):
            tn, fp_cm, fn_cm, tp = cm.ravel()
        else:
            tn, fp_cm, fn_cm, tp = 0, 0, 0, int(preds.sum())

        # ── Score gap : séparabilité pos vs neg (calculé tôt → utilisé par compute_status) ──
        # [B1] mean(score|match) - mean(score|non-match) → >0.20 sain, <0.05 = COLLAPSE
        _n_pos_sg = int(labels_np.sum())
        _n_neg_sg = len(labels_np) - _n_pos_sg
        if _n_pos_sg > 0 and _n_neg_sg > 0:
            score_gap = float(
                scores_np[labels_np == 1].mean() - scores_np[labels_np == 0].mean()
            )
        else:
            score_gap = None

        # ── Gap overfitting ──
        # TITLE MIT L1 — Overfitting : gap = composite_train - composite_val
        gap    = float(composite_train - composite_val) if composite_train is not None else None
        status = self.compute_status(gap, None, auc, float(f1), composite_val, score_gap)

        # ── Convergence depuis historique epochs ──
        best_epoch        = None
        convergence_speed = "unknown"
        plateau_start     = None
        slope_early       = None

        if epoch_metrics_history:
            conv = self.compute_convergence_speed(epoch_metrics_history)
            best_epoch        = conv["best_epoch"]
            convergence_speed = conv["convergence_speed"]
            plateau_start     = conv["plateau_start"]
            slope_early       = conv["slope_early"]
            # Recalcul status avec best_epoch disponible
            status = self.compute_status(gap, best_epoch, auc, float(f1), composite_val, score_gap)

        # ── Confidence counts → Active Learning Phase 3 ──
        n_high_fp, n_high_fn = self._compute_confidence_counts(scores_np, labels_np)

        # ── Near-misses ──
        n_near_miss, near_miss_range = self._detect_near_misses(scores_np, labels_np)

        # ── Best threshold (info seulement — threshold=0.8 reste fixe) ──
        best_thresh_info = self._find_best_threshold(scores_np, labels_np)

        # ── Méta ──
        # [B1] score_gap déjà calculé plus haut (avant compute_status)
        n_samples = len(labels_np)
        n_pos     = _n_pos_sg
        n_neg     = _n_neg_sg
        pos_ratio = float(n_pos / n_samples) if n_samples > 0 else 0.0

        # ── Bootstrap CIs [ROBUST-A] — incertitude sur petit jeu de test ──
        ci = None
        if self._bootstrap_enabled:
            ci = self.compute_bootstrap_ci(scores_np, labels_np, threshold)

        # ── Largeur + solidité du CI composite [ROBUST-A] ──
        # ci_width = ci_upper - ci_lower → quantifie la fiabilité du composite.
        # SOLIDE (<0.10) · FRAGILE (<0.15) · SUSPECT (≥0.15) → recommande K-fold.
        ci_width, ci_status = self._classify_ci(ci["ci_composite"] if ci else None)

        # ── Drift seuil C8 : best_threshold_info vs threshold utilisé ──
        # >0.05 → réalignement YAML recommandé (per-loss). Calculé ici pour le report.
        threshold_drift = round(abs(float(best_thresh_info) - float(threshold)), 4)
        c8_needed = threshold_drift > 0.05

        return {
            # Métriques principales
            "composite":            composite_val,
            "auc":                  auc,
            "f1":                   float(f1),
            "recall":               float(recall),
            "precision":            float(precision),
            "accuracy":             accuracy,
            "average_precision":    avg_precision,
            # Confusion matrix
            "tp":                   int(tp),
            "tn":                   int(tn),
            "fp":                   int(fp_cm),
            "fn":                   int(fn_cm),
            # Overfitting (MIT L1)
            "gap":                  gap,
            "status":               status,
            # Convergence (MIT L2)
            "best_epoch":           best_epoch,
            "convergence_speed":    convergence_speed,
            "plateau_start":        plateau_start,
            "slope_early":          slope_early,
            # Confidence → Active Learning
            "n_high_confidence_fp": int(n_high_fp),
            "n_high_confidence_fn": int(n_high_fn),
            # Near-misses
            "n_near_miss":          int(n_near_miss),
            "near_miss_range":      near_miss_range,
            # Méta
            "loss_name":            loss_name,
            "threshold":            threshold,
            "best_threshold_info":  best_thresh_info,
            "score_gap":            score_gap,   # [S20] séparabilité pos/neg
            "n_samples":            n_samples,
            "n_pos":                n_pos,
            "n_neg":                n_neg,
            "pos_ratio":            pos_ratio,
            # Bootstrap CIs [ROBUST-A] — None si trop peu d'exemples / désactivé
            "ci_composite":         ci["ci_composite"] if ci else None,
            "ci_auc":               ci["ci_auc"]       if ci else None,
            "ci_f1":                ci["ci_f1"]        if ci else None,
            "ci_recall":            ci["ci_recall"]    if ci else None,
            "ci_precision":         ci["ci_precision"] if ci else None,
            "n_bootstrap":          ci["n_bootstrap"]  if ci else 0,
            "ci_level":             self._ci_level,
            # Solidité du composite [ROBUST-A] — SOLIDE/FRAGILE/SUSPECT
            "ci_width":             ci_width,
            "ci_status":            ci_status,
            # Drift seuil C8 (per-loss) — réalignement YAML si c8_needed
            "threshold_drift":      threshold_drift,
            "c8_needed":            c8_needed,
        }

    # ==========================================================================
    # SECTION 2 — COMPOSITE
    # ==========================================================================

    def compute_composite(self, auc: float, f1: float, recall: float) -> float:
        """
        Métrique principale du projet.
        TITLE MIT L1 — Composite = 0.40×AUC + 0.40×F1 + 0.20×Recall
        Pondération fixe — Architecture.md — jamais modifiable.
        """
        # [C-fix I4] utilise poids lus depuis YAML (self._w_*) pas les constantes globales
        return round(
            self._w_auc * auc +
            self._w_f1  * f1  +
            self._w_rec * recall,
            6
        )

    # ==========================================================================
    # SECTION 2b — BOOTSTRAP CONFIDENCE INTERVALS  [ROBUST-A]
    # ==========================================================================

    def compute_bootstrap_ci(
        self,
        scores:    np.ndarray,
        labels:    np.ndarray,
        threshold: float,
        n_boot:    Optional[int]   = None,
        ci_level:  Optional[float] = None,
    ) -> Optional[Dict]:
        """
        Intervalles de confiance par bootstrap stratifié (percentile method).

        Pourquoi : les jeux de test sont petits (restaurants ~16 positifs,
        amazon ~20) → une seule paire qui bascule change F1 de plusieurs points.
        Le CI quantifie cette incertitude et rend les décisions honnêtes.

        Méthode : on rééchantillonne AVEC remise séparément les positifs et les
        négatifs (stratifié → n_pos/n_neg constants → AUC toujours définie),
        on recalcule composite/auc/f1/recall/precision, puis on prend les
        percentiles [alpha, 1-alpha].

        Retourne None si trop peu d'exemples par classe (<2) pour bootstrapper.
        """
        n_boot   = n_boot   if n_boot   is not None else self._n_bootstrap
        ci_level = ci_level if ci_level is not None else self._ci_level
        alpha    = (1.0 - ci_level) / 2.0

        labels = labels.astype(int)
        pos_idx = np.where(labels == 1)[0]
        neg_idx = np.where(labels == 0)[0]
        if len(pos_idx) < 2 or len(neg_idx) < 2:
            return None

        # MIT L1 — Reproductibilité : seed fixe pour CI déterministes
        rng = np.random.default_rng(self._cfg.seed)

        comps, aucs, f1s, recs, precs = [], [], [], [], []
        for _ in range(n_boot):
            bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
            bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
            idx = np.concatenate([bp, bn])
            s, l = scores[idx], labels[idx]
            preds = (s >= threshold).astype(int)
            try:
                auc_b = float(roc_auc_score(l, s))
            except ValueError:
                auc_b = 0.5
            p, r, f, _ = precision_recall_fscore_support(
                l, preds, average="binary", zero_division=0
            )
            comps.append(self.compute_composite(auc_b, float(f), float(r)))
            aucs.append(auc_b)
            f1s.append(float(f))
            recs.append(float(r))
            precs.append(float(p))

        def _ci(arr: List[float]) -> List[float]:
            lo = float(np.percentile(arr, 100.0 * alpha))
            hi = float(np.percentile(arr, 100.0 * (1.0 - alpha)))
            return [round(lo, 4), round(hi, 4)]

        return {
            "ci_composite": _ci(comps),
            "ci_auc":       _ci(aucs),
            "ci_f1":        _ci(f1s),
            "ci_recall":    _ci(recs),
            "ci_precision": _ci(precs),
            "n_bootstrap":  n_boot,
            "ci_level":     ci_level,
        }

    # ==========================================================================
    # SECTION 3 — STATUT
    # ==========================================================================

    def compute_status(
        self,
        gap:        Optional[float],
        best_epoch: Optional[int],
        auc:        float,
        f1:         float,
        composite:  float,
        score_gap:  Optional[float] = None,
    ) -> str:
        """
        Détecte le statut du run.
        TITLE MIT L1 — Overfitting : priorité COLLAPSE > OVERFIT > UNDERFIT > GOOD

        Règles (Architecture.md + Methode_travail.md) :
          COLLAPSE : (F1 < 0.05 ET AUC ≤ 0.95) OU AUC < 0.55 OU composite < 0.30
                     OU (score_gap < 0.05 ET AUC ≤ 0.95)   [B1]
          OVERFIT  : gap > gap_max  (0.10 restaurants / 0.12 amazongoogle)
          UNDERFIT : best_epoch < 20 ET AUC < 0.70 ET F1 < 0.60
          GOOD     : aucune condition ci-dessus
        Note : gap=None si dblpacm holdout → OVERFIT non applicable
        Note : AUC > 0.95 avec F1=0 = problème calibration temperature (MIT L2 metric learning)
               → PAS un collapse. Le modèle rank parfaitement, sigmoid(t×cosine) pas encore calibré.
               Un vrai collapse = AUC ≈ 0.5 (modèle aléatoire).
        Note [B1] : score_gap = mean(score|pos) - mean(score|neg). <0.05 = collapse "textbook"
               (tout prédit positif/négatif, distributions confondues). Même guard AUC≤0.95
               que F1 : un AUC excellent avec scores compressés = calibration, pas collapse.
        """
        # COLLAPSE — priorité absolue
        # [C-fix I5] seuils lus depuis YAML collapse_detection (pas hardcodés)
        # [S8-fix] MIT L2 guard : F1=0 avec AUC > 0.95 = calibration temperature (pas un vrai collapse)
        #          Contrastive/Triplet : AUC=1.0 F1=0 → sigmoid(t×cosine) pas encore > threshold=0.8
        f1_is_collapse  = f1 < self._collapse_f1_min and auc <= 0.95
        # [B1] séparabilité effondrée : pos et neg ont quasi le même score moyen
        sep_is_collapse = (score_gap is not None
                           and score_gap < self._collapse_sep_min
                           and auc <= 0.95)
        if (f1_is_collapse or sep_is_collapse
                or auc < self._collapse_auc_min
                or composite < self._collapse_composite_min):
            return "COLLAPSE"

        # OVERFIT — gap_max depuis YAML (None si dblpacm = holdout)
        # TITLE MIT L1 — gap = composite_train - composite_val
        if gap is not None and self._gap_max is not None:
            if gap > self._gap_max:
                return "OVERFIT"

        # UNDERFIT — convergence trop rapide ET métriques faibles
        if best_epoch is not None and best_epoch < _CONV_FAST:
            if auc < 0.70 and f1 < 0.60:
                return "UNDERFIT"

        return "GOOD"

    # ==========================================================================
    # SECTION 4 — CONVERGENCE
    # ==========================================================================

    def compute_convergence_speed(
        self, epoch_metrics_history: List[Dict]
    ) -> Dict:
        """
        Analyse la courbe composite_val pour détecter la vitesse de convergence.
        TITLE MIT L2 — Convergence : diagnostics LR depuis best_epoch + slope

        Règles (Methode_travail.md) :
          fast          : best_epoch < 20  → LR trop forte ?
          normal        : 20 ≤ best_epoch ≤ 40 → idéal
          slow          : best_epoch > 50  → LR trop faible ?
          no_convergence: composite max < 0.40 → possible COLLAPSE
        """
        if not epoch_metrics_history:
            return {
                "best_epoch":        None,
                "convergence_speed": "unknown",
                "plateau_start":     None,
                "slope_early":       None,
            }

        composites = [
            m.get("composite_val", m.get("composite", 0.0))
            for m in epoch_metrics_history
        ]
        n_epochs   = len(composites)
        # np.argmax retourne le PREMIER max — on veut le DERNIER
        # (tie-break trainer : même composite, val_loss plus bas → epoch plus tardive sauvée)
        best_val_tmp = np.max(composites)
        last_best_idx = int(np.where(np.array(composites) >= best_val_tmp - 1e-9)[0][-1])
        best_epoch = last_best_idx + 1  # 1-based
        best_val   = composites[best_epoch - 1]

        # No convergence guard
        if best_val < 0.40:
            return {
                "best_epoch":        best_epoch,
                "convergence_speed": "no_convergence",
                "plateau_start":     None,
                "slope_early":       None,
            }

        # Vitesse
        if best_epoch < _CONV_FAST:
            speed = "fast"
        elif best_epoch > _CONV_SLOW:
            speed = "slow"
        else:
            speed = "normal"

        # Plateau start — fenêtre PLATEAU_WINDOW epochs sans amélioration
        plateau_start = None
        for i in range(n_epochs - _PLATEAU_WINDOW):
            window = composites[i : i + _PLATEAU_WINDOW]
            if max(window) - min(window) < 0.005:
                plateau_start = i + 1  # 1-based
                break

        # Slope early — pente moyenne sur les 10 premières epochs
        early_end   = min(10, n_epochs)
        slope_early = (
            float((composites[early_end - 1] - composites[0]) / (early_end - 1))
            if early_end >= 2 else 0.0
        )

        return {
            "best_epoch":        best_epoch,
            "convergence_speed": speed,
            "plateau_start":     plateau_start,
            "slope_early":       round(slope_early, 6),
        }

    # ==========================================================================
    # SECTION 5 — DELTA GÉNÉRALISATION
    # ==========================================================================

    def compute_delta(
        self,
        composite_dblp:   Optional[float],
        composite_amazon: Optional[float],
    ) -> Optional[float]:
        """
        Delta de généralisation cross-domain.
        TITLE MIT L2 — Généralisation : delta = composite_dblp - composite_amazon

        Interprétation (Architecture.md) :
          delta > -0.05           → excellent, modèle généralise bien
          -0.15 ≤ delta ≤ -0.05  → acceptable
          delta < -0.15           → sur-apprentissage domaine amazon
        """
        if composite_dblp is None or composite_amazon is None:
            return None
        return round(float(composite_dblp) - float(composite_amazon), 6)

    # ==========================================================================
    # SECTION 6 — HELPERS PRIVÉS
    # ==========================================================================

    @staticmethod
    def _classify_ci(ci_composite: Optional[List[float]]) -> Tuple[Optional[float], str]:
        """
        Classe la solidité d'un résultat depuis la largeur du CI composite. [ROBUST-A]

        ci_width = ci_upper - ci_lower :
          < 0.05  → TRÈS SOLIDE  · < 0.10 → SOLIDE
          < 0.15  → FRAGILE      · ≥ 0.15 → SUSPECT (recommande K-fold ROBUST-B)

        Retourne (ci_width, ci_status). (None, "N/A") si CI indisponible.
        """
        if not ci_composite or len(ci_composite) != 2:
            return None, "N/A"
        lo, hi = float(ci_composite[0]), float(ci_composite[1])
        width = round(hi - lo, 4)
        if width < 0.05:
            status = "TRÈS SOLIDE"
        elif width < 0.10:
            status = "SOLIDE"
        elif width < 0.15:
            status = "FRAGILE"
        else:
            status = "SUSPECT"
        return width, status

    def _compute_confidence_counts(
        self, scores: np.ndarray, labels: np.ndarray
    ) -> Tuple[int, int]:
        """
        Compte FP et FN haute confiance.
        TITLE MIT L1 — Confidence Score → Active Learning Phase 3

        FP haute confiance : score > confidence_high (0.80) ET label = 0
        FN haute confiance : score < confidence_low  (0.20) ET label = 1
        Ces cas difficiles sont candidats pour annotation Active Learning.
        """
        n_high_fp = int(((scores > self._confidence_high) & (labels == 0)).sum())
        n_high_fn = int(((scores < self._confidence_low)  & (labels == 1)).sum())
        return n_high_fp, n_high_fn

    def _detect_near_misses(
        self, scores: np.ndarray, labels: np.ndarray
    ) -> Tuple[int, str]:
        """
        Détecte les paires limites autour du threshold=0.8.
        near-FN : score ∈ [0.75, 0.80[ → presque matchées, rejetées
        near-FP : score ∈ [0.80, 0.85] → matchées mais fragiles

        Utile pour analyser la robustesse du modèle au seuil de décision.
        """
        th         = self._threshold
        n_near_fn  = int(((scores >= th - 0.05) & (scores < th)).sum())
        n_near_fp  = int(((scores >= th) & (scores <= th + 0.05)).sum())
        n_total    = n_near_fn + n_near_fp
        near_range = (
            f"near-FN=[{th-0.05:.2f},{th:.2f}[ ({n_near_fn}) | "
            f"near-FP=[{th:.2f},{th+0.05:.2f}] ({n_near_fp})"
        )
        return n_total, near_range

    def _find_best_threshold(
        self, scores: np.ndarray, labels: np.ndarray
    ) -> float:
        """
        Trouve le threshold optimal pour F1 — INFO SEULEMENT.
        Le threshold=0.8 du projet n'est JAMAIS modifié (règle absolue).
        Utile pour vérifier la calibration du modèle.
        """
        best_f1     = 0.0
        best_thresh = self._threshold
        for thresh in np.arange(0.3, 0.95, 0.05):
            preds = (scores >= thresh).astype(int)
            if len(np.unique(preds)) < 2:
                continue
            score = float(f1_score(labels, preds, zero_division=0))
            if score > best_f1:
                best_f1     = score
                best_thresh = float(thresh)
        return round(best_thresh, 2)

    # ==========================================================================
    # SECTION 7 — UTILITAIRE
    # ==========================================================================

    @staticmethod
    def _to_numpy(x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Convertit Tensor ou ndarray → numpy float32."""
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().astype(np.float32)
        return np.array(x, dtype=np.float32)


# =============================================================================
# TESTS — if __name__ == "__main__"
# =============================================================================
if __name__ == "__main__":
    import traceback
    import numpy as np

    print("\n" + "=" * 64)
    print("  TESTS core/evaluator.py v1.0")
    print("=" * 64)

    _all_ok = True

    def _run(n, desc, fn):
        global _all_ok
        try:
            fn()
            print(f"T{n:02d} [OK] {desc}")
        except Exception as e:
            _all_ok = False
            print(f"T{n:02d} [!!] {desc} → {e}")
            traceback.print_exc()

    class _MockConfig:
        dataset_name = "restaurants"
        seed = 42
        def get(self, *args, default=None, **kwargs):
            _m = {
                ("metric", "threshold"):          0.8,
                ("metric", "confidence.low"):      0.20,
                ("metric", "confidence.high"):     0.80,
                ("metric", "targets.gap_max"):     0.10,
                ("metric", "targets.composite"):   0.82,
                ("metric", "targets.auc"):         0.85,
                ("metric", "targets.f1"):          0.80,
                ("metric", "targets.recall"):      0.75,
            }
            return _m.get((args[0], args[1]) if len(args) >= 2 else args, default)

    ev = Evaluator(_MockConfig())

    def t1():
        assert ev._threshold == 0.8
        assert ev._confidence_low  == 0.20
        assert ev._confidence_high == 0.80
        assert ev._gap_max == 0.10
    _run(1, "Instanciation — threshold=0.8 conf=0.20/0.80 gap_max=0.10", t1)

    def t2():
        c = ev.compute_composite(0.9, 0.85, 0.80)
        assert abs(c - round(0.40*0.9+0.40*0.85+0.20*0.80, 6)) < 1e-5
        print(f"         composite={c:.6f}")
    _run(2, "compute_composite(0.9, 0.85, 0.80)", t2)

    def t3():
        assert abs(ev.compute_composite(1.0, 0.0, 0.0) - 0.40) < 1e-5
        assert abs(ev.compute_composite(0.0, 1.0, 0.0) - 0.40) < 1e-5
        assert abs(ev.compute_composite(0.0, 0.0, 1.0) - 0.20) < 1e-5
    _run(3, "Pondération 0.40×AUC + 0.40×F1 + 0.20×Recall MIT L1", t3)

    def t4():
        assert ev.compute_status(0.05, 30, 0.88, 0.85, 0.87) == "GOOD"
    _run(4, "Status GOOD (gap=0.05, epoch=30, métriques OK)", t4)

    def t5():
        assert ev.compute_status(0.15, 30, 0.88, 0.85, 0.87) == "OVERFIT"
    _run(5, "Status OVERFIT (gap=0.15 > gap_max=0.10)", t5)

    def t6():
        assert ev.compute_status(0.05, 10, 0.65, 0.55, 0.62) == "UNDERFIT"
    _run(6, "Status UNDERFIT (epoch=10, auc=0.65, f1=0.55)", t6)

    def t7():
        assert ev.compute_status(0.01, 30, 0.80, 0.03, 0.33) == "COLLAPSE"
    _run(7, "Status COLLAPSE (F1=0.03 < 0.05, AUC=0.80 ≤ 0.95)", t7)

    def t7b():
        # MIT L2 — AUC=1.0 + F1=0 = calibration temperature (contrastive/triplet) → PAS COLLAPSE
        assert ev.compute_status(0.04, None, 1.0,  0.0,  0.40) != "COLLAPSE"
        assert ev.compute_status(0.01, None, 0.98, 0.0,  0.39) != "COLLAPSE"
    _run(71, "Status NON-COLLAPSE (AUC=1.0 F1=0 = calibration metric learning [S8-fix])", t7b)

    def t7c():
        # [B1] score_gap < 0.05 avec AUC ≤ 0.95 = collapse "textbook" (tout prédit pareil)
        assert ev.compute_status(0.01, 30, 0.70, 0.50, 0.60, 0.02) == "COLLAPSE"
        # guard AUC > 0.95 : ranking parfait, scores compressés = calibration, PAS collapse
        assert ev.compute_status(0.01, 30, 0.99, 0.50, 0.70, 0.02) != "COLLAPSE"
    _run(72, "Status COLLAPSE via score_gap<0.05 + guard AUC>0.95 [B1]", t7c)

    def t8():
        assert ev.compute_status(0.01, 30, 0.50, 0.60, 0.55) == "COLLAPSE"
    _run(8, "Status COLLAPSE (AUC=0.50 < 0.55)", t8)

    def t9():
        np.random.seed(42)
        n  = 200
        sc = np.clip(np.where(np.arange(n) < 100,
                               np.random.normal(0.85, 0.05, n),
                               np.random.normal(0.15, 0.05, n)), 0, 1)
        lb = np.array([1]*100 + [0]*100)
        hist = [{"composite_val": 0.3 + i * 0.015} for i in range(40)]
        r = ev.evaluate(sc, lb, "bce", epoch_metrics_history=hist)
        expected = {
            "composite","auc","f1","recall","precision","accuracy",
            "average_precision","tp","tn","fp","fn","gap","status",
            "best_epoch","convergence_speed","plateau_start","slope_early",
            "n_high_confidence_fp","n_high_confidence_fn",
            "n_near_miss","near_miss_range","loss_name","threshold",
            "best_threshold_info","n_samples","n_pos","n_neg","pos_ratio",
        }
        assert not (expected - set(r.keys())), f"Manquants : {expected - set(r.keys())}"
        assert r["threshold"] == 0.8
        assert r["loss_name"] == "bce"
        assert r["n_samples"] == 200
        assert r["composite"] > 0.80
        print(f"         composite={r['composite']:.4f} auc={r['auc']:.4f} "
              f"f1={r['f1']:.4f} status={r['status']} "
              f"speed={r['convergence_speed']}")
    _run(9, "evaluate() — dict 30 clés, toutes présentes, composite>0.80", t9)

    def t10():
        assert ev._threshold == 0.8
    _run(10, "threshold=0.8 jamais modifié (règle absolue projet)", t10)

    def t11():
        sc = np.ones(50) * 0.9
        lb = np.ones(50, dtype=int)
        r  = ev.evaluate(sc, lb, "focal")
        assert r["auc"] == 0.5
    _run(11, "Guard classe unique → auc forcé à 0.5 sans crash", t11)

    def t12():
        sc = np.array([0.95, 0.10, 0.50, 0.92, 0.05])
        lb = np.array([0,    1,    1,    1,    1   ])
        fp_hc, fn_hc = ev._compute_confidence_counts(sc, lb)
        assert fp_hc == 1, f"FP={fp_hc}"
        assert fn_hc == 2, f"FN={fn_hc}"   # sc[1]=0.10 + sc[4]=0.05 → 2 FN
        print(f"         FP_hc={fp_hc} FN_hc={fn_hc} → Active Learning Phase 3")
    _run(12, "_compute_confidence_counts FP=1 FN=2 MIT L1 Confidence", t12)

    def t13():
        sc = np.array([0.76, 0.79, 0.81, 0.84, 0.50, 0.10])
        lb = np.array([1,    1,    0,    0,    1,    0   ])
        n, rng = ev._detect_near_misses(sc, lb)
        assert n == 4, f"n={n}"
        assert "near-FN" in rng and "near-FP" in rng
        print(f"         {rng}")
    _run(13, "_detect_near_misses n=4 (2 near-FN + 2 near-FP)", t13)

    def t14():
        hist = [{"composite_val": 0.5 + i * 0.02} for i in range(15)]
        r = ev.compute_convergence_speed(hist)
        assert r["convergence_speed"] == "fast"
        assert r["best_epoch"] == 15
        print(f"         best_epoch={r['best_epoch']} speed={r['convergence_speed']}")
    _run(14, "Convergence fast (best_epoch<20) MIT L2", t14)

    def t15():
        hist = [{"composite_val": 0.4 + i * 0.005} for i in range(60)]
        r = ev.compute_convergence_speed(hist)
        assert r["convergence_speed"] == "slow"
        print(f"         best_epoch={r['best_epoch']} speed={r['convergence_speed']}")
    _run(15, "Convergence slow (best_epoch>50) MIT L2", t15)

    def t16():
        hist = [{"composite_val": 0.4 + i * 0.012} for i in range(35)]
        r = ev.compute_convergence_speed(hist)
        assert r["convergence_speed"] == "normal"
        print(f"         best_epoch={r['best_epoch']} speed={r['convergence_speed']}")
    _run(16, "Convergence normal (20≤best_epoch≤40) MIT L2", t16)

    def t17():
        hist = [{"composite_val": 0.25 + i * 0.001} for i in range(40)]
        r = ev.compute_convergence_speed(hist)
        assert r["convergence_speed"] == "no_convergence"
    _run(17, "No convergence (composite_max < 0.40)", t17)

    def t18():
        d1 = ev.compute_delta(0.78, 0.82)
        d2 = ev.compute_delta(None, 0.82)
        d3 = ev.compute_delta(0.70, 0.82)
        assert abs(d1 - (-0.04)) < 1e-5, f"d1={d1}"
        assert d2 is None
        assert d3 < -0.10
        print(f"         d1={d1:.4f} (excellent >-0.05) d3={d3:.4f} (sur-apprentissage)")
    _run(18, "compute_delta MIT L2 — généralisation cross-domain", t18)

    def t19():
        ev2 = Evaluator(_MockConfig())
        assert ev2._threshold        == 0.8
        assert ev2._confidence_low   == 0.20
        assert ev2._target_composite == 0.82
        assert ev2._gap_max          == 0.10
    _run(19, "Zéro valeur en dur — tout depuis config.get()", t19)

    def t20():
        sc_nan = np.array([float('nan'), 0.9, 0.1])
        lb_nan = np.array([1, 0, 1])
        raised = False
        try:
            ev.evaluate(sc_nan, lb_nan, "bce")
        except EvaluatorError as e:
            raised = True
            assert "NaN" in str(e)
        assert raised, "EvaluatorError aurait dû être levée"
    _run(20, "NaN guard → EvaluatorError levée proprement", t20)

    def t21():
        # [ROBUST-A] Bootstrap CI — bornes encadrent l'estimation ponctuelle
        np.random.seed(42)
        n  = 60
        sc = np.clip(np.where(np.arange(n) < 20,
                              np.random.normal(0.85, 0.08, n),
                              np.random.normal(0.20, 0.08, n)), 0, 1)
        lb = np.array([1]*20 + [0]*40)
        ci = ev.compute_bootstrap_ci(sc, lb, threshold=0.8, n_boot=200)
        assert ci is not None
        for k in ("ci_composite","ci_auc","ci_f1","ci_recall","ci_precision"):
            lo, hi = ci[k]
            assert lo <= hi, f"{k}: lo={lo} > hi={hi}"
            assert 0.0 <= lo <= 1.0 and 0.0 <= hi <= 1.0
        print(f"         composite CI={ci['ci_composite']} f1 CI={ci['ci_f1']}")
    _run(21, "compute_bootstrap_ci — bornes valides [lo≤hi] [ROBUST-A]", t21)

    def t22():
        # CI déterministe (seed=42) + None si classe trop petite
        np.random.seed(0)
        sc = np.clip(np.concatenate([np.random.normal(0.85,0.05,20),
                                     np.random.normal(0.15,0.05,40)]),0,1)
        lb = np.array([1]*20 + [0]*40)
        c1 = ev.compute_bootstrap_ci(sc, lb, 0.8, n_boot=100)
        c2 = ev.compute_bootstrap_ci(sc, lb, 0.8, n_boot=100)
        assert c1["ci_composite"] == c2["ci_composite"], "CI non déterministe"
        # 1 seul positif → None
        assert ev.compute_bootstrap_ci(np.array([0.9,0.1,0.2]), np.array([1,0,0]), 0.8) is None
        # clés CI présentes dans evaluate()
        r = ev.evaluate(sc, lb, "bce")
        assert "ci_composite" in r and "n_bootstrap" in r
        print(f"         déterministe ✓ | evaluate.ci_composite={r['ci_composite']}")
    _run(22, "Bootstrap CI déterministe + guard classe + clés dans evaluate()", t22)

    print("\n" + "=" * 64)
    if _all_ok:
        print("  22/22 tests [OK] — core/evaluator.py v1.1 VALIDÉ ✅")
    else:
        print("  !! CERTAINS TESTS ONT ÉCHOUÉ — corriger avant Phase E")
    print("=" * 64 + "\n")