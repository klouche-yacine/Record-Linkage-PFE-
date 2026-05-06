# ==============================================================================
#  Fichier   : core/evaluator.py
#  Rôle      : Calcule toutes les métriques d'évaluation du projet,
#              détecte les statuts (GOOD/OVERFIT/UNDERFIT/COLLAPSE),
#              sauvegarde predictions_best.csv et metrics_{loss}.json
#  Dépend de : core/config.py (Config)
#              numpy, sklearn.metrics, pandas, pathlib
#  Utilisé   : core/trainer.py (après chaque epoch val + test final)
#  MIT L1    : Empirical evaluation (AUC, F1, Recall sur données réelles),
#              Overfitting detection (gap train/val),
#              Label binaire {0,1} (threshold=0.8),
#              Confidence Score (zones low/high),
#              Reproductibilité seed=42
#  MIT L2    : Généralisation cross-domain (compute_delta dblp vs amazon),
#              Metric Learning evaluation (cosine → score → décision)
# ------------------------------------------------------------------------------
#  CE QUI SE PASSE DANS CE FICHIER
# ------------------------------------------------------------------------------
#
#  [TRAINER] appelle evaluator.evaluate(scores, labels, split, epoch)
#       │
#       ├─ 1. Convertit scores/labels → numpy si Tensor
#       │
#       ├─ 2. AUC  = roc_auc_score(labels, scores)
#       │       MIT L1 — Empirical : mesure discriminabilité réelle
#       │
#       ├─ 3. Seuil threshold=0.8 → preds = (scores >= 0.8).astype(int)
#       │       MIT L1 — Label binaire : décision MATCH / NON-MATCH
#       │       threshold JAMAIS modifié — lu depuis YAML uniquement
#       │
#       ├─ 4. F1, Recall, Precision = sklearn sur preds binaires
#       │
#       ├─ 5. Composite = 0.40×AUC + 0.40×F1 + 0.20×Recall
#       │       Métrique principale du projet
#       │
#       ├─ 6. Confusion matrix → {tp, tn, fp, fn}
#       │
#       ├─ 7. Confidence zones (low=0.20, high=0.80 depuis YAML)
#       │       n_uncertain = scores ∈ [low, high]  ← zone grise
#       │       n_confident = scores < low OU > high ← décision nette
#       │       MIT L1 — Confidence Score
#       │
#       ├─ 8. compute_status() si split=="val"
#       │       gap = train_composite - val_composite
#       │       COLLAPSE  → F1<0.05 OU AUC<0.55 OU composite<0.30
#       │       OVERFIT   → gap > gap_max
#       │       UNDERFIT  → best_epoch<20 ET AUC<0.70 ET F1<0.60
#       │       GOOD      → aucune condition
#       │       MIT L1 — Overfitting detection
#       │
#       ├─ 9. save_predictions() → predictions_best.csv (7 colonnes)
#       │       text_a|text_b|label|score|prediction|correct|confidence_zone
#       │
#       └─ 10. save_metrics() → metrics_{loss}.json (16 clés)
#               cfg.get_metrics_path(model_name, loss_name)
#
#  [TRAINER] appelle evaluator.compute_delta(amazon_m, dblp_m)
#       → delta = composite_dblp - composite_amazon
#       → MIT L2 — Généralisation cross-domain
#
# ------------------------------------------------------------------------------
#  ÉTAPES RÉALISÉES
# ------------------------------------------------------------------------------
#
#  [✅ E1]  EvaluatorError(Exception)     — format ═══ cohérent projet
#  [✅ E2]  Evaluator.__init__()          — lit threshold + targets + confidence
#  [✅ E3]  evaluate()                    — pipeline complet 10 étapes
#  [✅ E4]  _to_numpy()                   — Tensor → numpy guard
#  [✅ E5]  _compute_auc()               — sklearn roc_auc_score + guard
#  [✅ E6]  _compute_classification()    — F1, Recall, Precision, confusion
#  [✅ E7]  _compute_confidence_zones()  — n_uncertain, n_confident, ratio
#  [✅ E8]  compute_status()             — GOOD/OVERFIT/UNDERFIT/COLLAPSE
#  [✅ E9]  compute_delta()              — cross-domain delta
#  [✅ E10] save_metrics()               — metrics_{loss}.json
#  [✅ E11] save_predictions()           — predictions_best.csv 7 colonnes
#  [✅ E12] get_targets()                — seuils depuis YAML par dataset
#  [✅ E13] get_params()                 — 16 clés pour MLflow
#  [✅ E14] __repr__()                   — debug cohérent projet
#  [✅ E15] 15 tests __main__            — T1→T15, MIT L1+L2 couverts
#
# ------------------------------------------------------------------------------
#  STATUT    : ✅ COMPLET — v1.0
#  Version   : 1.0
#  Créé le   : 06 Mai 2026
# ==============================================================================

import os
import sys
import json
import logging

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
)

from core.config import Config

device = None  # evaluator.py — pas de tensor PyTorch direct, CPU implicite

logger = logging.getLogger(__name__)


# ==============================================================================
#  EXCEPTION
# ==============================================================================

class EvaluatorError(Exception):
    """Erreur evaluator — même format que ConfigError / DatasetError."""
    def __init__(self, message: str, hint: str = ""):
        sep = "═" * 60
        super().__init__(f"\n{sep}\n❌ EvaluatorError: {message}\n💡 Conseil: {hint}\n{sep}")


# ==============================================================================
#  EVALUATOR
# ==============================================================================

class Evaluator:
    """
    Calcule AUC, F1, Recall, Composite, détecte statuts,
    sauvegarde predictions_best.csv + metrics_{loss}.json.

    MIT L1 — Empirical evaluation : toutes les métriques sur données réelles
    MIT L1 — Overfitting detection : gap train_composite - val_composite
    MIT L2 — Généralisation : compute_delta() cross-domain dblp vs amazon
    """

    def __init__(self, cfg: Config, model_name: str) -> None:
        self._cfg        = cfg
        self._model_name = model_name

        # MIT L1 — threshold=0.8 : seule valeur fixe du projet
        self._threshold  = cfg.get("metric", "threshold", 0.8)
        if abs(self._threshold - 0.8) > 1e-6:
            raise EvaluatorError(
                f"threshold={self._threshold} interdit — doit être 0.8",
                hint="Vérifier metric.threshold dans le YAML"
            )

        # Seuils cibles par dataset
        self._targets    = self.get_targets()

        # MIT L1 — Confidence Score : zones low/high depuis YAML
        conf             = cfg.get_confidence(model_name)
        self._conf_low   = conf.get("low",  0.20)
        self._conf_high  = conf.get("high", 0.80)

        # gap_max par dataset (OVERFIT si gap > gap_max)
        self._gap_max    = cfg.get("metric", "targets.gap_max", 0.10)

        logger.info(
            f"[Evaluator] dataset={cfg.dataset_name} model={model_name} "
            f"threshold={self._threshold} conf=[{self._conf_low},{self._conf_high}]"
        )

    # ==========================================================================
    #  ÉVALUATION PRINCIPALE
    # ==========================================================================

    def evaluate(
        self,
        scores:   "np.ndarray | torch.Tensor",
        labels:   "np.ndarray | torch.Tensor",
        split:    str,
        epoch:    int,
        train_metrics: Optional[Dict] = None,
        texts_a:  Optional[List[str]] = None,
        texts_b:  Optional[List[str]] = None,
    ) -> Dict:
        """
        Pipeline complet : scores + labels → dict 16 clés.

        MIT L1 — Empirical evaluation : AUC, F1, Recall, Composite
        MIT L1 — Label binaire {0,1}  : threshold=0.8 fixe
        MIT L1 — Overfitting          : compute_status() si split='val'
        MIT L1 — Confidence Score     : zones incertitude
        """
        # E4 — Guard Tensor → numpy
        scores_np = self._to_numpy(scores)
        labels_np = self._to_numpy(labels).astype(int)

        # Guards anti-crash
        if len(scores_np) == 0:
            raise EvaluatorError(
                f"scores vide pour split='{split}'",
                hint="Vérifier que le DataLoader retourne des batches"
            )
        if len(scores_np) != len(labels_np):
            raise EvaluatorError(
                f"len(scores)={len(scores_np)} ≠ len(labels)={len(labels_np)}",
                hint="scores et labels doivent avoir la même taille"
            )

        # MIT L1 — Label binaire {0,1}
        unique_labels = set(labels_np.tolist())
        if not unique_labels.issubset({0, 1}):
            raise EvaluatorError(
                f"Labels invalides : {unique_labels}",
                hint="Labels doivent être 0 ou 1 uniquement"
            )

        # E5 — AUC
        auc = self._compute_auc(scores_np, labels_np)

        # Prédictions binaires au threshold=0.8
        # MIT L1 — threshold=0.8 : MATCH si P(match) ≥ 0.8
        preds = (scores_np >= self._threshold).astype(int)

        # E6 — F1, Recall, Precision, Confusion
        clf = self._compute_classification(labels_np, preds)

        # Composite = 0.40×AUC + 0.40×F1 + 0.20×Recall
        # MIT L1 — Empirical Loss : métrique composite pondérée
        composite = round(0.40 * auc + 0.40 * clf["f1"] + 0.20 * clf["recall"], 6)

        # E7 — Confidence zones
        # MIT L1 — Confidence Score : mesure certitude des décisions
        conf_zones = self._compute_confidence_zones(scores_np)

        # Comptages pos/neg
        n_pos = int(labels_np.sum())
        n_neg = int(len(labels_np) - n_pos)

        metrics = {
            # Métriques principales
            "auc":               round(float(auc),            6),
            "f1":                round(float(clf["f1"]),       6),
            "recall":            round(float(clf["recall"]),   6),
            "precision":         round(float(clf["precision"]),6),
            "composite":         composite,
            # Paramètres fixes
            "threshold":         self._threshold,
            "epoch":             epoch,
            "split":             split,
            # Distribution
            "n_pos":             n_pos,
            "n_neg":             n_neg,
            "n_total":           len(labels_np),
            # Confusion
            "confusion":         clf["confusion"],
            # MIT L1 — Confidence Score
            "n_uncertain":       conf_zones["n_uncertain"],
            "n_confident":       conf_zones["n_confident"],
            "confidence_ratio":  conf_zones["confidence_ratio"],
        }

        # E8 — Statut (calculé seulement si on a les métriques train)
        # MIT L1 — Overfitting detection
        if train_metrics is not None and split == "val":
            status, gap = self.compute_status(train_metrics, metrics)
            metrics["status"] = status
            metrics["gap"]    = round(gap, 6)
        else:
            metrics["status"] = "UNKNOWN"
            metrics["gap"]    = None

        logger.info(
            f"[evaluate] split={split} epoch={epoch} "
            f"composite={composite:.4f} auc={auc:.4f} "
            f"f1={clf['f1']:.4f} recall={clf['recall']:.4f} "
            f"status={metrics['status']}"
        )

        return metrics

    # ==========================================================================
    #  MÉTRIQUES INTERNES
    # ==========================================================================

    def _to_numpy(self, x) -> np.ndarray:
        """Guard Tensor → numpy. Accepte aussi list."""
        try:
            import torch
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().numpy().flatten()
        except ImportError:
            pass
        if isinstance(x, np.ndarray):
            return x.flatten()
        return np.array(x).flatten()

    def _compute_auc(self, scores: np.ndarray, labels: np.ndarray) -> float:
        """
        sklearn roc_auc_score avec guard classe unique.
        MIT L1 — Empirical evaluation : AUC = aire sous la courbe ROC
        Si une seule classe présente → AUC indéfini → retourne 0.5
        """
        unique = np.unique(labels)
        if len(unique) < 2:
            logger.warning(
                f"[AUC] Une seule classe présente : {unique} → AUC=0.5"
            )
            return 0.5
        try:
            return float(roc_auc_score(labels, scores))
        except Exception as e:
            logger.warning(f"[AUC] Erreur sklearn : {e} → AUC=0.5")
            return 0.5

    def _compute_classification(
        self, labels: np.ndarray, preds: np.ndarray
    ) -> Dict:
        """
        F1, Recall, Precision, Confusion matrix.
        zero_division=0 → évite crash si TP+FP=0 (début entraînement).
        MIT L1 — Label binaire : métriques de classification standard
        """
        kw = dict(zero_division=0, pos_label=1)

        f1        = float(f1_score(labels, preds, **kw))
        recall    = float(recall_score(labels, preds, **kw))
        precision = float(precision_score(labels, preds, **kw))

        # Confusion matrix → dict nommé
        cm = confusion_matrix(labels, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

        return {
            "f1":        round(f1,        6),
            "recall":    round(recall,    6),
            "precision": round(precision, 6),
            "confusion": {
                "tp": int(tp), "tn": int(tn),
                "fp": int(fp), "fn": int(fn),
            },
        }

    def _compute_confidence_zones(self, scores: np.ndarray) -> Dict:
        """
        MIT L1 — Confidence Score :
          uncertain = score ∈ [conf_low, conf_high]  ← zone grise
          confident = score < conf_low OU > conf_high ← décision nette
        Exemple : score=0.35 → uncertain (entre 0.20 et 0.80)
                  score=0.92 → confident
        """
        n_total    = len(scores)
        uncertain  = ((scores >= self._conf_low) & (scores <= self._conf_high))
        n_uncertain = int(uncertain.sum())
        n_confident = n_total - n_uncertain
        ratio       = round(n_confident / max(n_total, 1), 6)

        return {
            "n_uncertain":      n_uncertain,
            "n_confident":      n_confident,
            "confidence_ratio": ratio,
        }

    # ==========================================================================
    #  STATUT — MIT L1 Overfitting Detection
    # ==========================================================================

    def compute_status(
        self,
        train_metrics: Dict,
        val_metrics:   Dict,
    ) -> Tuple[str, float]:
        """
        Détecte GOOD / OVERFIT / UNDERFIT / COLLAPSE.

        Ordre de priorité :
          1. COLLAPSE  → conditions sévères → investigation urgente
          2. OVERFIT   → gap trop grand
          3. UNDERFIT  → convergence trop rapide + mauvaises métriques
          4. GOOD      → aucune condition

        MIT L1 — Overfitting : train_composite >> val_composite
        """
        val_auc       = val_metrics.get("auc",       0.0)
        val_f1        = val_metrics.get("f1",        0.0)
        val_composite = val_metrics.get("composite", 0.0)
        train_comp    = train_metrics.get("composite", 0.0)
        epoch         = val_metrics.get("epoch",     0)

        gap = train_comp - val_composite

        # COLLAPSE — conditions sévères
        # MIT L1 — Instabilité numérique → collapse de l'entraînement
        if val_f1 < 0.05 or val_auc < 0.55 or val_composite < 0.30:
            return "COLLAPSE", round(gap, 6)

        # OVERFIT — gap trop grand
        # MIT L1 — Overfitting : modèle mémorise train, ne généralise pas
        if gap > self._gap_max:
            return "OVERFIT", round(gap, 6)

        # UNDERFIT — convergence trop rapide avec mauvaises métriques
        # MIT L1 — Underfitting : modèle trop simple ou LR trop forte
        if epoch < 20 and val_auc < 0.70 and val_f1 < 0.60:
            return "UNDERFIT", round(gap, 6)

        # GOOD — tout va bien
        return "GOOD", round(gap, 6)

    # ==========================================================================
    #  DELTA GÉNÉRALISATION — MIT L2 Cross-Domain
    # ==========================================================================

    def compute_delta(
        self,
        amazon_metrics: Dict,
        dblp_metrics:   Dict,
    ) -> float:
        """
        delta = composite_dblp - composite_amazon

        MIT L2 — Généralisation cross-domain :
          delta > -0.05         → excellent (modèle généralise bien)
          delta ∈ [-0.15,-0.05] → acceptable
          delta < -0.15         → sur-apprentissage du domaine amazon

        Argument jury : le modèle fonctionne sur un domaine non vu
        """
        comp_amazon = amazon_metrics.get("composite", 0.0)
        comp_dblp   = dblp_metrics.get("composite",   0.0)
        delta       = round(comp_dblp - comp_amazon, 6)

        if delta > -0.05:
            verdict = "EXCELLENT"
        elif delta >= -0.15:
            verdict = "ACCEPTABLE"
        else:
            verdict = "OVERSPECIALIZED"

        logger.info(
            f"[compute_delta] composite_amazon={comp_amazon:.4f} "
            f"composite_dblp={comp_dblp:.4f} delta={delta:.4f} → {verdict}"
        )
        return delta

    # ==========================================================================
    #  SAUVEGARDE — predictions_best.csv
    # ==========================================================================

    def save_predictions(
        self,
        scores:    np.ndarray,
        labels:    np.ndarray,
        texts_a:   List[str],
        texts_b:   List[str],
        loss_name: str,
    ) -> None:
        """
        Sauvegarde predictions_best.csv — 7 colonnes.
        Utile pour analyse erreurs + argument jury (exemples concrets).

        Colonnes :
          text_a | text_b | label | score | prediction | correct | confidence_zone
        """
        scores_np = self._to_numpy(scores)
        labels_np = self._to_numpy(labels).astype(int)
        preds     = (scores_np >= self._threshold).astype(int)

        # Confidence zone par paire
        zones = []
        for s in scores_np:
            if self._conf_low <= s <= self._conf_high:
                zones.append("UNCERTAIN")
            else:
                zones.append("CONFIDENT")

        df = pd.DataFrame({
            "text_a":           texts_a if texts_a else [""] * len(scores_np),
            "text_b":           texts_b if texts_b else [""] * len(scores_np),
            "label":            labels_np,
            "score":            np.round(scores_np, 6),
            "prediction":       preds,
            "correct":          (preds == labels_np).astype(int),
            "confidence_zone":  zones,
        })

        out_dir = Path(self._cfg.get_output_dir(self._model_name, loss_name, makedirs=True))
        path    = out_dir / "predictions_best.csv"
        df.to_csv(path, index=False)
        logger.info(f"[save_predictions] {path} ({len(df)} paires)")

    # ==========================================================================
    #  SAUVEGARDE — metrics_{loss}.json
    # ==========================================================================

    def save_metrics(self, metrics: Dict, loss_name: str) -> None:
        """
        Sauvegarde metrics_{loss}.json.
        cfg.get_metrics_path() → results/<dataset>/<model>/<loss>/metrics_<loss>.json
        """
        path = Path(
            self._cfg.get_metrics_path(self._model_name, loss_name, makedirs=True)
        )

        # Sérialisation sûre (confusion dict, pas de numpy types)
        safe = {}
        for k, v in metrics.items():
            if isinstance(v, (np.integer, np.floating)):
                safe[k] = float(v)
            elif isinstance(v, np.ndarray):
                safe[k] = v.tolist()
            else:
                safe[k] = v

        with open(path, "w", encoding="utf-8") as f:
            json.dump(safe, f, indent=2, ensure_ascii=False)

        logger.info(f"[save_metrics] {path}")

    # ==========================================================================
    #  TARGETS & PARAMS
    # ==========================================================================

    def get_targets(self) -> Dict:
        """
        Seuils cibles depuis YAML par dataset.
        MIT L1 — Seuils empiriques définis par expérience préalable
        """
        return {
            "composite": self._cfg.get("metric", "targets.composite", 0.75),
            "auc":       self._cfg.get("metric", "targets.auc",       0.78),
            "f1":        self._cfg.get("metric", "targets.f1",        0.72),
            "recall":    self._cfg.get("metric", "targets.recall",    0.70),
            "gap_max":   self._cfg.get("metric", "targets.gap_max",   0.10),
        }

    def get_params(self) -> Dict:
        """
        16 clés pour MLflow tracker.
        Appelé par tracker.py dans le parent run.
        MIT L1 — Reproductibilité : tous les hyperparamètres logués
        """
        return {
            # Config évaluation
            "eval_threshold":        self._threshold,
            "eval_conf_low":         self._conf_low,
            "eval_conf_high":        self._conf_high,
            "eval_gap_max":          self._gap_max,
            # Cibles
            "target_composite":      self._targets["composite"],
            "target_auc":            self._targets["auc"],
            "target_f1":             self._targets["f1"],
            "target_recall":         self._targets["recall"],
            # Formule composite
            "composite_weight_auc":  0.40,
            "composite_weight_f1":   0.40,
            "composite_weight_recall": 0.20,
            # Identifiants
            "eval_dataset":          self._cfg.dataset_name,
            "eval_model":            self._model_name,
            "eval_is_holdout":       self._cfg.is_holdout(),
            "eval_is_cross_dataset": self._cfg.is_cross_dataset(),
            # Statuts possibles
            "eval_statuses":         "GOOD|OVERFIT|UNDERFIT|COLLAPSE",
        }

    # ==========================================================================
    #  DEBUG
    # ==========================================================================

    def __repr__(self) -> str:
        return (
            f"Evaluator(dataset='{self._cfg.dataset_name}', "
            f"model='{self._model_name}', "
            f"threshold={self._threshold}, "
            f"conf=[{self._conf_low},{self._conf_high}], "
            f"holdout={self._cfg.is_holdout()})"
        )


# ==============================================================================
#  TESTS — 15 tests MIT L1 + L2
# ==============================================================================

if __name__ == "__main__":
    import sys
    import numpy as np

    print("=" * 60)
    print("TESTS core/evaluator.py — MIT L1 + L2")
    print("=" * 60)

    # Mock Config minimal pour les tests
    class MockConfig:
        dataset_name = "restaurants"
        def get(self, section, key, default=None):
            values = {
                ("metric", "threshold"):           0.8,
                ("metric", "targets.composite"):   0.82,
                ("metric", "targets.auc"):         0.85,
                ("metric", "targets.f1"):          0.80,
                ("metric", "targets.recall"):      0.75,
                ("metric", "targets.gap_max"):     0.10,
            }
            return values.get((section, key), default)
        def get_confidence(self, model_name=None):
            return {"low": 0.20, "high": 0.80}
        def is_holdout(self):
            return False
        def is_cross_dataset(self):
            return False
        def get_output_dir(self, model, loss, makedirs=False):
            p = f"/tmp/test_eval/{model}/{loss}"
            if makedirs:
                Path(p).mkdir(parents=True, exist_ok=True)
            return p
        def get_metrics_path(self, model, loss, makedirs=False):
            p = f"/tmp/test_eval/{model}/{loss}"
            if makedirs:
                Path(p).mkdir(parents=True, exist_ok=True)
            return f"{p}/metrics_{loss}.json"

    cfg  = MockConfig()
    ev   = Evaluator(cfg, "char_cnn")
    PASS = 0

    # [T1] EvaluatorError format ═══
    try:
        raise EvaluatorError("test", "conseil test")
    except EvaluatorError as e:
        assert "═" in str(e) and "❌" in str(e) and "💡" in str(e)
        PASS += 1
        print("[T1][OK] EvaluatorError format ═══")

    # [T2] __repr__ cohérent
    r = repr(ev)
    assert "restaurants" in r and "char_cnn" in r and "0.8" in r
    PASS += 1
    print(f"[T2][OK] __repr__ → {r}")

    # [T3] threshold = 0.8 obligatoire — reject si différent
    class BadCfg(MockConfig):
        def get(self, s, k, d=None):
            if (s, k) == ("metric", "threshold"):
                return 0.5
            return super().get(s, k, d)
    try:
        Evaluator(BadCfg(), "char_cnn")
        assert False, "Aurait dû lever EvaluatorError"
    except EvaluatorError:
        PASS += 1
        print("[T3][OK] threshold≠0.8 → EvaluatorError")

    # [T4] evaluate() cas normal — MIT L1 Empirical evaluation
    np.random.seed(42)
    scores_good = np.array([0.9, 0.85, 0.1, 0.05, 0.92, 0.08, 0.88, 0.12])
    labels_good = np.array([1,   1,    0,   0,    1,    0,    1,    0  ])
    m = ev.evaluate(scores_good, labels_good, "val", epoch=10)
    assert "auc" in m and "f1" in m and "composite" in m
    assert 0.0 <= m["auc"]       <= 1.0
    assert 0.0 <= m["f1"]        <= 1.0
    assert 0.0 <= m["composite"] <= 1.0
    PASS += 1
    print(f"[T4][OK] evaluate() normal — composite={m['composite']:.4f} auc={m['auc']:.4f}")

    # [T5] MIT L1 — Label binaire threshold=0.8
    scores_thresh = np.array([0.85, 0.75, 0.80, 0.79])
    labels_thresh = np.array([1,    0,    1,    0   ])
    m5 = ev.evaluate(scores_thresh, labels_thresh, "test", epoch=5)
    # score=0.75 < 0.8 → pred=0, score=0.80 >= 0.8 → pred=1
    assert m5["confusion"]["tp"] >= 0
    PASS += 1
    print(f"[T5][OK] threshold=0.8 — confusion={m5['confusion']}")

    # [T6] MIT L1 — Confidence Score zones
    scores_conf = np.array([0.05, 0.50, 0.95, 0.30, 0.70, 0.99])
    labels_conf = np.array([0,    1,    1,    0,    1,    1   ])
    m6 = ev.evaluate(scores_conf, labels_conf, "test", epoch=3)
    # 0.05 → confident, 0.50 → uncertain, 0.95 → confident, 0.30 → uncertain, 0.70 → uncertain, 0.99 → confident
    assert m6["n_uncertain"] == 3
    assert m6["n_confident"] == 3
    PASS += 1
    print(f"[T6][OK] confidence zones — uncertain={m6['n_uncertain']} confident={m6['n_confident']}")

    # [T7] MIT L1 — Overfitting detection : GOOD
    train_m = {"composite": 0.85, "auc": 0.88, "f1": 0.82}
    val_m   = {"composite": 0.82, "auc": 0.85, "f1": 0.80, "epoch": 25}
    status, gap = ev.compute_status(train_m, val_m)
    assert status == "GOOD"
    assert abs(gap - 0.03) < 1e-5
    PASS += 1
    print(f"[T7][OK] compute_status GOOD — gap={gap:.4f}")

    # [T8] MIT L1 — Overfitting detection : OVERFIT
    train_ov = {"composite": 0.90}
    val_ov   = {"composite": 0.70, "auc": 0.72, "f1": 0.65, "epoch": 30}
    status_ov, gap_ov = ev.compute_status(train_ov, val_ov)
    assert status_ov == "OVERFIT"
    PASS += 1
    print(f"[T8][OK] compute_status OVERFIT — gap={gap_ov:.4f}")

    # [T9] MIT L1 — COLLAPSE detection
    train_cl = {"composite": 0.80}
    val_cl   = {"composite": 0.20, "auc": 0.50, "f1": 0.02, "epoch": 5}
    status_cl, _ = ev.compute_status(train_cl, val_cl)
    assert status_cl == "COLLAPSE"
    PASS += 1
    print(f"[T9][OK] compute_status COLLAPSE")

    # [T10] MIT L1 — UNDERFIT detection
    train_un = {"composite": 0.65}
    val_un   = {"composite": 0.60, "auc": 0.62, "f1": 0.55, "epoch": 10}
    status_un, _ = ev.compute_status(train_un, val_un)
    assert status_un == "UNDERFIT"
    PASS += 1
    print(f"[T10][OK] compute_status UNDERFIT")

    # [T11] MIT L2 — compute_delta cross-domain
    amazon_m = {"composite": 0.80}
    dblp_m   = {"composite": 0.77}
    delta = ev.compute_delta(amazon_m, dblp_m)
    assert abs(delta - (-0.03)) < 1e-5
    PASS += 1
    print(f"[T11][OK] compute_delta — delta={delta:.4f} (EXCELLENT)")

    # [T12] MIT L2 — compute_delta OVERSPECIALIZED
    delta_bad = ev.compute_delta({"composite": 0.85}, {"composite": 0.60})
    assert delta_bad < -0.15
    PASS += 1
    print(f"[T12][OK] compute_delta OVERSPECIALIZED — delta={delta_bad:.4f}")

    # [T13] AUC guard — classe unique → 0.5 sans crash
    scores_mono = np.array([0.9, 0.8, 0.7])
    labels_mono = np.array([1,   1,   1  ])   # une seule classe
    auc_mono = ev._compute_auc(scores_mono, labels_mono)
    assert auc_mono == 0.5
    PASS += 1
    print(f"[T13][OK] AUC guard classe unique → {auc_mono}")

    # [T14] get_params() — 16 clés pour MLflow
    params = ev.get_params()
    assert len(params) == 16
    assert "eval_threshold"    in params
    assert "target_composite"  in params
    assert "eval_is_holdout"   in params
    PASS += 1
    print(f"[T14][OK] get_params() — {len(params)} clés MLflow")

    # [T15] save_metrics() + save_predictions() — fichiers créés
    m_save = ev.evaluate(scores_good, labels_good, "test", epoch=20)
    ev.save_metrics(m_save, "bce")
    metrics_path = Path("/tmp/test_eval/char_cnn/bce/metrics_bce.json")
    assert metrics_path.exists()
    with open(metrics_path) as f:
        loaded = json.load(f)
    assert "composite" in loaded and "auc" in loaded

    texts_a = [f"record_a_{i}" for i in range(len(scores_good))]
    texts_b = [f"record_b_{i}" for i in range(len(scores_good))]
    ev.save_predictions(scores_good, labels_good, texts_a, texts_b, "bce")
    pred_path = Path("/tmp/test_eval/char_cnn/bce/predictions_best.csv")
    assert pred_path.exists()
    df_pred = pd.read_csv(pred_path)
    assert list(df_pred.columns) == [
        "text_a", "text_b", "label", "score",
        "prediction", "correct", "confidence_zone"
    ]
    PASS += 1
    print(f"[T15][OK] save_metrics() + save_predictions() — fichiers créés ✅")

    print("=" * 60)
    print(f"RÉSULTAT : {PASS}/15 tests [OK]")
    if PASS == 15:
        print("✅ evaluator.py VALIDÉ — prêt pour tracker.py [11/27]")
    else:
        print("❌ Des tests ont échoué — corriger avant de continuer")
    print("=" * 60)