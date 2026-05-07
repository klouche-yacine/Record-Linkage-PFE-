# =============================================================================
# TITLE  : core/tracker.py
# PROJECT: Record Linkage with Deep Learning — PFE Master 2
#          Université d'Oran 1 Ahmed Ben Bella
# AUTHOR : Yacine Nobicho
# VERSION: v1.1
# CREATED: 05 Mai 2026
# UPDATED: 06 Mai 2026
# =============================================================================
# ROLE:
#   Logger unifié + MLflow Tracking pour tous les runs d'entraînement.
#   Gère 3 niveaux de logging :
#     1. Console colorama  → affichage temps réel propre (1 ligne par message)
#     2. run.log global    → journal chronologique du projet
#     3. logs/run_{loss}.log → détail epoch par epoch par loss
#   + MLflow : params, métriques, artifacts, structure Parent/Child runs
#   + run_report.json : tableau comparatif final 4 losses
#
# CE QUE CE FICHIER FAIT :
#   - Ouvrir/fermer les runs MLflow (parent + 4 child)
#   - Logger les hyperparamètres depuis config.get (JAMAIS en dur)
#   - Logger les métriques par epoch (step=epoch) dans MLflow
#   - Écrire les détails epoch dans logs/run_{loss}.log
#   - Générer metrics_{loss}.json et run_report.json
#   - Afficher console propre : epoch en cours + résumé fin de loss
#
# CE QUE CE FICHIER NE FAIT PAS :
#   - Ne calcule PAS les métriques (→ evaluator.py)
#   - Ne fait PAS l'entraînement (→ trainer.py)
#   - Ne génère PAS les graphiques (→ viz/plots.py)
#   - N'accède PAS directement aux YAML (→ config.py)
#
# DÉPENDANCES:
#   - core/config.py   → Config class (config.get)
#   - mlflow           → tracking URI depuis YAML
#   - colorama         → console colorée (optionnel, fallback print)
#   - logging          → fichiers log
#   - json, pathlib    → sauvegarde artifacts
#
# UTILISÉ PAR:
#   - core/trainer.py  → appelle toutes les méthodes publiques
#
# MIT 6.S191 MAPPING:
#   MIT L1 — Overfitting         → gap = composite_train - composite_val → status
#   MIT L1 — Empirical Loss      → loss_train loggée par epoch
#   MIT L1 — Reproductibilité    → seed=42 dans run_report.json
#   MIT L1 — Confidence Score    → n_high_confidence_fp/fn → Active Learning
#   MIT L2 — Généralisation      → delta = composite_dblp - composite_amazon
#   MIT L2 — Metric Learning     → Contrastive/Triplet → embedding space
#
# CORRECTIONS v1.1:
#   C1 — logger.propagate = False → supprime triple affichage console
#   C2 — Handler console supprimé si colorama disponible → 1 ligne par message
#   C3 — start_child_run() → ouvre logs/run_{loss}.log dédié
#   C4 — log_epoch_detail() → écrit bloc epoch complet + marqueur ★ BEST
#   C5 — save_run_report() → run_report.json avec 4 losses + decision + mode
#   C6 — print_loss_summary() → console propre fin de chaque loss
#   C7 — confidence_score loggé (n_high_fp/fn → Active Learning Phase 3)
#   C8 — label_smoothing loggé dans hyperparams
#   C9 — vocab_size_char/ngram loggés dans MLflow params
#   C10 — mode (normal/tuned) + results_dir dans run_report.json
# =============================================================================

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, '..', '..')))

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import mlflow

try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
    _COLORAMA = True
except ImportError:
    _COLORAMA = False

from core.config import Config

# =============================================================================
# CONSTANTES
# =============================================================================
_LOG_FORMAT  = "%(asctime)s %(levelname)-5s [%(name)s] %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_SEP_THICK = "═" * 64
_SEP_THIN  = "─" * 64

_VALID_LOSSES  = ["bce", "focal", "contrastive", "triplet"]
_VALID_MODES   = ["normal", "tuned"]
_VALID_SOURCES = ["yaml_normal", "optuna_best"]


# =============================================================================
# CLASSE PRINCIPALE
# =============================================================================
class Tracker:
    """
    Logger unifié + MLflow Tracking.
    Une instance par run (model × dataset × mode).
    """

    # ------------------------------------------------------------------ init
    def __init__(self, cfg: Config, model_name: str, mode: str = "normal"):
        # TITLE MIT L1 — Reproductibilité : tout depuis config.get, jamais en dur
        assert mode in _VALID_MODES, f"mode doit être dans {_VALID_MODES}"

        self._cfg        = cfg
        self._model_name = model_name
        self._dataset    = cfg.dataset_name
        self._mode       = mode

        # État MLflow
        self._parent_run_id: Optional[str] = None
        self._child_run_id:  Optional[str] = None
        self._current_loss:  Optional[str] = None

        # Accumulation résultats pour run_report.json
        self._all_results: dict = {}

        # Logger Python (run.log global)
        self._logger = self._build_logger()

        # Handler fichier dédié à la loss courante (ouvert dans start_child_run)
        self._loss_file_handler: Optional[logging.FileHandler] = None
        self._loss_logger: Optional[logging.Logger] = None

        # Chemin base résultats
        self._results_dir = Path(
            self._cfg.get("results", f"{mode}_dir",
                          default=f"results/{self._dataset}/{mode}")
        ) / model_name
        self._results_dir.mkdir(parents=True, exist_ok=True)

        # Dossier logs
        self._logs_dir = self._results_dir / "logs"
        self._logs_dir.mkdir(parents=True, exist_ok=True)

        # MLflow setup
        tracking_uri = self._cfg.get("mlflow", "tracking_uri", default="mlruns")
        mlflow.set_tracking_uri(tracking_uri)
        experiment_name = self._cfg.get("mlflow", "experiment_name",
                                        default=f"record_linkage_{self._dataset}")
        mlflow.set_experiment(experiment_name)

        self.info(f"Tracker initialisé — dataset={self._dataset} "
                  f"model={self._model_name} mode={self._mode}")

    # ------------------------------------------------------------------ repr
    def __repr__(self) -> str:
        return (f"Tracker(dataset={self._dataset}, model={self._model_name}, "
                f"mode={self._mode}, "
                f"parent_run={'actif' if self._parent_run_id else 'inactif'}, "
                f"child_run={'actif' if self._child_run_id else 'inactif'})")

    # ==========================================================================
    # SECTION 1 — LOGGER PYTHON (run.log global)
    # ==========================================================================

    def _build_logger(self) -> logging.Logger:
        # TITLE MIT L1 — Reproductibilité : logger nommé = traçable par fichier
        logger = logging.getLogger(
            f"tracker.{self._dataset}.{self._model_name}"
        )
        logger.setLevel(logging.DEBUG)
        logger.propagate = False  # C1 : zéro propagation root logger

        if logger.handlers:
            return logger

        formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

        # Handler console : SEULEMENT si colorama absent (C2)
        if not _COLORAMA:
            ch = logging.StreamHandler()
            ch.setLevel(logging.DEBUG)
            ch.setFormatter(formatter)
            logger.addHandler(ch)

        # Handler fichier global run.log : TOUJOURS
        run_log_path = self._cfg.get(
            "results",
            f"{self._mode}_dir",
            default=f"results/{self._dataset}/{self._mode}"
        )
        run_log_dir = Path(run_log_path)
        run_log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(
            run_log_dir / "run.log", encoding="utf-8"
        )
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        return logger

    def info(self, msg: str) -> None:
        if _COLORAMA:
            print(Fore.GREEN + f"[INFO]  {msg}")
        self._logger.info(msg)

    def warning(self, msg: str) -> None:
        if _COLORAMA:
            print(Fore.YELLOW + f"[WARN]  {msg}")
        self._logger.warning(msg)

    def error(self, msg: str) -> None:
        if _COLORAMA:
            print(Fore.RED + f"[ERROR] {msg}")
        self._logger.error(msg)

    # ==========================================================================
    # SECTION 2 — MLflow : PARENT RUN
    # ==========================================================================

    def start_parent_run(
        self,
        hyperparams: dict,
        params_source: str = "yaml_normal",
        vocab_size_char: int = 0,
        vocab_size_ngram: int = 0,
    ) -> str:
        """
        Démarre le Parent Run MLflow pour ce modèle.
        Logue tous les hyperparamètres + métadonnées.

        Args:
            hyperparams     : dict depuis config.get (lr, hidden_dim, dropout, ...)
            params_source   : "yaml_normal" ou "optuna_best"
            vocab_size_char : depuis preprocessor.vocab_size (char)
            vocab_size_ngram: depuis preprocessor.vocab_size (ngram)

        Returns:
            run_id du parent
        """
        # TITLE MIT L1 — Reproductibilité : tous les hyperparams tracés
        assert params_source in _VALID_SOURCES, \
            f"params_source doit être dans {_VALID_SOURCES}"

        run_name = f"{self._model_name}_{self._mode}"
        with mlflow.start_run(run_name=run_name) as run:
            self._parent_run_id = run.info.run_id

            # Tags
            mlflow.set_tags({
                "model":         self._model_name,
                "dataset":       self._dataset,
                "mode":          self._mode,
                "params_source": params_source,
                "version":       "v1.1",
            })

            # Hyperparamètres du modèle
            mlflow.log_params(hyperparams)

            # Métadonnées vocab (C9)
            mlflow.log_params({
                "vocab_size_char":  vocab_size_char,
                "vocab_size_ngram": vocab_size_ngram,
            })

            # Métadonnées fixes
            mlflow.log_params({
                "threshold": self._cfg.get("metric", "threshold", default=0.8),
                "seed":      self._cfg.get("global",  "seed",      default=42),
                "dataset":   self._dataset,
                "mode":      self._mode,
            })

        self.info(f"Parent run démarré → run_id={self._parent_run_id[:8]}... "
                  f"params_source={params_source}")
        return self._parent_run_id

    def end_parent_run(self) -> None:
        """Ferme le Parent Run MLflow."""
        if self._parent_run_id:
            self.info(f"Parent run terminé → run_id={self._parent_run_id[:8]}...")
            self._parent_run_id = None

    # ==========================================================================
    # SECTION 3 — MLflow : CHILD RUNS (×4 losses)
    # ==========================================================================

    def start_child_run(self, loss_name: str) -> str:
        """
        Démarre un Child Run MLflow pour UNE loss.
        Ouvre également logs/run_{loss}.log dédié. (C3)

        Args:
            loss_name : "bce" | "focal" | "contrastive" | "triplet"

        Returns:
            run_id du child
        """
        # TITLE MIT L1 — Empirical Loss : chaque loss est un run séparé traçable
        assert loss_name in _VALID_LOSSES, \
            f"loss_name doit être dans {_VALID_LOSSES}"
        assert self._parent_run_id is not None, \
            "start_parent_run() doit être appelé avant start_child_run()"

        self._current_loss = loss_name

        run_name = f"{self._model_name}_{loss_name}"
        with mlflow.start_run(
            run_name=run_name,
            nested=True,
            parent_run_id=self._parent_run_id
        ) as run:
            self._child_run_id = run.info.run_id
            mlflow.set_tags({
                "loss":    loss_name,
                "model":   self._model_name,
                "dataset": self._dataset,
                "mode":    self._mode,
            })

        # Ouvrir logs/run_{loss}.log dédié (C3)
        self._open_loss_log(loss_name)

        self.info(f"Child run démarré — loss={loss_name} "
                  f"run_id={self._child_run_id[:8]}...")
        self._write_loss_log(f"{'='*64}")
        self._write_loss_log(
            f"  RUN START — model={self._model_name} | loss={loss_name} "
            f"| dataset={self._dataset} | mode={self._mode}"
        )
        self._write_loss_log(
            f"  Date : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        self._write_loss_log(f"{'='*64}\n")

        return self._child_run_id

    def end_child_run(self, final_metrics: dict) -> None:
        """
        Ferme le Child Run MLflow.
        Écrit le résumé final dans logs/run_{loss}.log.
        Sauvegarde metrics_{loss}.json.

        Args:
            final_metrics : dict complet depuis evaluator.py
        """
        loss_name = self._current_loss

        # Sauvegarder metrics_{loss}.json
        self._save_metrics_json(final_metrics, loss_name)

        # Résumé dans le log dédié
        self._write_loss_log(f"\n{'─'*64}")
        self._write_loss_log(f"  RUN END — loss={loss_name}")
        self._write_loss_log(f"  Composite  : {final_metrics.get('composite', 0):.4f}")
        self._write_loss_log(f"  AUC        : {final_metrics.get('auc', 0):.4f}")
        self._write_loss_log(f"  F1         : {final_metrics.get('f1', 0):.4f}")
        self._write_loss_log(f"  Recall     : {final_metrics.get('recall', 0):.4f}")
        self._write_loss_log(f"  Precision  : {final_metrics.get('precision', 0):.4f}")
        self._write_loss_log(f"  Accuracy   : {final_metrics.get('accuracy', 0):.4f}")
        self._write_loss_log(f"  GAP        : {final_metrics.get('gap', 0):.4f}")
        self._write_loss_log(f"  Status     : {final_metrics.get('status', 'N/A')}")
        self._write_loss_log(f"  Best Epoch : {final_metrics.get('best_epoch', 'N/A')}")
        self._write_loss_log(
            f"  Confusion  : TP={final_metrics.get('tp','?')} "
            f"TN={final_metrics.get('tn','?')} "
            f"FP={final_metrics.get('fp','?')} "
            f"FN={final_metrics.get('fn','?')}"
        )
        self._write_loss_log(
            f"  High-conf FP : {final_metrics.get('n_high_confidence_fp', 0)} "
            f"| FN : {final_metrics.get('n_high_confidence_fn', 0)}"
        )
        self._write_loss_log(f"{'='*64}\n")

        # Fermer le handler fichier dédié
        self._close_loss_log()

        # Log métriques finales dans MLflow child
        if self._child_run_id:
            with mlflow.start_run(run_id=self._child_run_id, nested=True):
                mlflow.log_metrics({
                    k: v for k, v in final_metrics.items()
                    if isinstance(v, (int, float))
                })
                metrics_path = self._results_dir / f"metrics_{loss_name}.json"
                mlflow.log_artifact(str(metrics_path))

        self.info(
            f"Child run terminé — loss={loss_name} "
            f"composite={final_metrics.get('composite', 0):.4f} "
            f"status={final_metrics.get('status', 'N/A')}"
        )

        # Accumuler pour run_report.json
        self._all_results[loss_name] = final_metrics
        self._child_run_id  = None
        self._current_loss  = None

    # ==========================================================================
    # SECTION 4 — LOGGING EPOCH PAR EPOCH
    # ==========================================================================

    def log_epoch_detail(
        self,
        epoch: int,
        epoch_max: int,
        metrics: dict,
        is_best: bool = False,
    ) -> None:
        """
        Logue une epoch complète :
          1. Dans logs/run_{loss}.log (bloc lisible)
          2. Dans MLflow (step=epoch)

        Args:
            epoch     : numéro d'epoch courant (1-based)
            epoch_max : nombre max d'epochs
            metrics   : dict avec toutes les métriques de l'epoch
            is_best   : True si c'est la meilleure epoch jusqu'ici

        Métriques attendues dans metrics :
            loss_train, loss_val,
            composite_train, composite_val,
            auc_val, f1_val, recall_val, precision_val, accuracy_val,
            gap, status, lr_current
        """
        # TITLE MIT L1 — Overfitting : gap = composite_train - composite_val
        best_marker = " ★ BEST" if is_best else ""
        epoch_str   = f"EPOCH {epoch:>3}/{epoch_max}{best_marker}"

        # ── Écriture dans logs/run_{loss}.log ──
        self._write_loss_log(f"{'─'*64}")
        self._write_loss_log(f"  {epoch_str}")
        self._write_loss_log(
            f"  loss       train={metrics.get('loss_train', 0):.4f}  "
            f"val={metrics.get('loss_val', 0):.4f}"
        )
        self._write_loss_log(
            f"  composite  train={metrics.get('composite_train', 0):.4f}  "
            f"val={metrics.get('composite_val', 0):.4f}"
        )
        self._write_loss_log(
            f"  auc_val={metrics.get('auc_val', 0):.4f}  "
            f"f1_val={metrics.get('f1_val', 0):.4f}  "
            f"recall_val={metrics.get('recall_val', 0):.4f}"
        )
        self._write_loss_log(
            f"  precision_val={metrics.get('precision_val', 0):.4f}  "
            f"accuracy_val={metrics.get('accuracy_val', 0):.4f}"
        )
        self._write_loss_log(
            f"  gap={metrics.get('gap', 0):.4f}  "
            f"status={metrics.get('status', 'N/A')}  "
            f"lr={metrics.get('lr_current', 0):.6f}"
        )
        if is_best:
            self._write_loss_log(f"  ★ NOUVEAU BEST EPOCH = {epoch}")

        # ── Écriture dans MLflow (step=epoch) ──
        if self._child_run_id:
            mlflow_metrics = {
                k: v for k, v in metrics.items()
                if isinstance(v, (int, float))
            }
            mlflow_metrics["is_best"] = int(is_best)
            with mlflow.start_run(run_id=self._child_run_id, nested=True):
                mlflow.log_metrics(mlflow_metrics, step=epoch)

        # ── Console temps réel (1 ligne par epoch) ──
        gap_color = Fore.GREEN if metrics.get("gap", 1) < 0.10 else Fore.YELLOW
        if _COLORAMA:
            print(
                Fore.CYAN   + f"  [{self._current_loss}] "
                + f"E{epoch:>3}/{epoch_max}"
                + (" ★" if is_best else "  ")
                + f"  composite={metrics.get('composite_val', 0):.4f}"
                + f"  auc={metrics.get('auc_val', 0):.4f}"
                + f"  f1={metrics.get('f1_val', 0):.4f}"
                + gap_color + f"  gap={metrics.get('gap', 0):.4f}"
                + f"  {metrics.get('status', '')}"
            )
        else:
            self._logger.info(
                f"[{self._current_loss}] E{epoch}/{epoch_max}"
                f" composite={metrics.get('composite_val', 0):.4f}"
                f" status={metrics.get('status', '')}"
            )

    # ==========================================================================
    # SECTION 5 — SAUVEGARDE ARTIFACTS
    # ==========================================================================

    def _save_metrics_json(self, metrics: dict, loss_name: str) -> None:
        """Sauvegarde metrics_{loss}.json avec toutes les métriques finales."""
        # TITLE MIT L1 — Reproductibilité : résultats sauvegardés par loss
        enriched = {
            **metrics,
            "loss_name":       loss_name,
            "model":           self._model_name,
            "dataset":         self._dataset,
            "mode":            self._mode,
            "threshold":       self._cfg.get("metric", "threshold",        default=0.8),
            "params_source":   metrics.get("params_source", "yaml_normal"),
            "confidence_low":  self._cfg.get("metric", "confidence.low",  default=0.20),
            "confidence_high": self._cfg.get("metric", "confidence.high", default=0.80),
        }
        path = self._results_dir / f"metrics_{loss_name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(enriched, f, indent=2, ensure_ascii=False)
        self.info(f"metrics_{loss_name}.json sauvegardé → {path}")

    def save_run_report(
        self,
        hyperparams: dict,
        params_source: str        = "yaml_normal",
        optuna_info: Optional[dict] = None,
        vocab_size_char: int      = 0,
        vocab_size_ngram: int     = 0,
        delta: Optional[float]    = None,
    ) -> Path:
        """
        Génère run_report.json — tableau comparatif final des 4 losses.
        Appelé par trainer.py après les 4 child runs.

        Args:
            hyperparams      : dict hyperparamètres du run
            params_source    : "yaml_normal" ou "optuna_best"
            optuna_info      : {"trial_n": int, "composite": float, "params": dict} ou None
            vocab_size_char  : depuis preprocessor
            vocab_size_ngram : depuis preprocessor
            delta            : composite_dblp - composite_amazon (Q10) ou None

        Returns:
            Path du fichier run_report.json
        """
        # TITLE MIT L2 — Généralisation : delta cross-domain argument jury
        best_loss = max(
            self._all_results,
            key=lambda l: self._all_results[l].get("composite", 0),
            default=None
        ) if self._all_results else None

        best_composite = (
            self._all_results[best_loss].get("composite", 0)
            if best_loss else 0.0
        )

        status_summary = {
            loss: self._all_results[loss].get("status", "N/A")
            for loss in self._all_results
        }

        decision = self._compute_decision(best_composite, status_summary)

        report = {
            "model":          self._model_name,
            "dataset":        self._dataset,
            "mode":           self._mode,                          # C10
            "results_dir":    str(self._results_dir),              # C10
            "generated_at":   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "params_source":  params_source,
            "optuna_enabled": optuna_info is not None,
            "optuna_best":    optuna_info,
            "hyperparams": {
                **hyperparams,
                "label_smoothing": self._cfg.get(                  # C8
                    "training_defaults", "label_smoothing", default=0.005
                ),
                "vocab_size_char":  vocab_size_char,               # C9
                "vocab_size_ngram": vocab_size_ngram,              # C9
                "threshold": self._cfg.get(
                    "metric", "threshold", default=0.8
                ),
                "seed": self._cfg.get("global", "seed", default=42),
            },
            "losses":         self._all_results,
            "best_loss":      best_loss,
            "best_composite": best_composite,
            "status_summary": status_summary,
            "delta":          delta,
            "decision":       decision,
        }

        path = self._results_dir / "run_report.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        if self._parent_run_id:
            with mlflow.start_run(run_id=self._parent_run_id):
                mlflow.log_artifact(str(path))
                if best_composite:
                    mlflow.log_metrics({"best_composite": best_composite})

        self.info(f"run_report.json sauvegardé → {path}")
        return path

    def log_artifact(self, file_path: str) -> None:
        """Log un fichier artifact dans le child run courant ou le parent."""
        run_id = self._child_run_id or self._parent_run_id
        if run_id:
            with mlflow.start_run(run_id=run_id, nested=True):
                mlflow.log_artifact(file_path)

    # ==========================================================================
    # SECTION 6 — AFFICHAGE CONSOLE
    # ==========================================================================

    def print_loss_summary(self, metrics: dict, loss_name: str) -> None:
        """
        Affiche un résumé console propre à la fin d'un child run. (C6)
        Appelé par trainer.py après chaque loss.
        """
        # TITLE MIT L1 — Overfitting : statut affiché clairement
        status = metrics.get("status", "N/A")
        gap    = metrics.get("gap", 0.0)
        comp   = metrics.get("composite", 0.0)
        target = self._cfg.get("metric", "targets.composite", default=0.82)

        target_str = f"✅ ≥ {target}" if comp >= target else f"❌ < {target}"

        if _COLORAMA:
            c_ok  = Fore.GREEN
            c_bad = Fore.RED
            c_hdr = Fore.CYAN
            reset = Style.RESET_ALL
        else:
            c_ok = c_bad = c_hdr = reset = ""

        print(f"\n{_SEP_THICK}")
        print(
            c_hdr +
            f"  LOSS SUMMARY — {self._model_name} | {loss_name} | {self._dataset}"
            + reset
        )
        print(_SEP_THICK)
        print(f"  Composite  : {comp:.4f}  {target_str}")
        print(f"  AUC        : {metrics.get('auc', 0):.4f}")
        print(f"  F1         : {metrics.get('f1', 0):.4f}")
        print(f"  Recall     : {metrics.get('recall', 0):.4f}")
        print(f"  Precision  : {metrics.get('precision', 0):.4f}")
        print(f"  Accuracy   : {metrics.get('accuracy', 0):.4f}")
        print(f"  {_SEP_THIN}")
        print(
            (c_ok if gap < 0.10 else c_bad) +
            f"  Gap        : {gap:.4f}  {'✅ GOOD' if gap < 0.10 else '⚠️  OVERFIT'}"
            + reset
        )
        print(f"  Status     : {status}")
        print(f"  Best Epoch : {metrics.get('best_epoch', 'N/A')}")
        print(f"  {_SEP_THIN}")
        print(
            f"  Confusion  : TP={metrics.get('tp','?')}  "
            f"TN={metrics.get('tn','?')}  "
            f"FP={metrics.get('fp','?')}  "
            f"FN={metrics.get('fn','?')}"
        )
        print(
            f"  High-conf  : FP={metrics.get('n_high_confidence_fp',0)}  "
            f"FN={metrics.get('n_high_confidence_fn',0)}"
            f"  (→ Active Learning)"
        )
        print(f"  {_SEP_THIN}")
        print(f"  Avg Prec   : {metrics.get('average_precision', 0):.4f}")
        print(f"  MLflow ID  : {self._child_run_id or 'N/A'}")
        print(_SEP_THICK + "\n")

        self.info(
            f"LOSS SUMMARY {self._model_name}|{loss_name} → "
            f"composite={comp:.4f} status={status}"
        )

    # ==========================================================================
    # SECTION 7 — HELPERS PRIVÉS
    # ==========================================================================

    def _open_loss_log(self, loss_name: str) -> None:
        """Ouvre logs/run_{loss}.log en mode append."""
        log_path = self._logs_dir / f"run_{loss_name}.log"
        self._loss_logger = logging.getLogger(
            f"losslog.{self._dataset}.{self._model_name}.{loss_name}"
        )
        self._loss_logger.setLevel(logging.DEBUG)
        self._loss_logger.propagate = False  # C1

        self._loss_logger.handlers.clear()

        self._loss_file_handler = logging.FileHandler(
            log_path, mode="a", encoding="utf-8"
        )
        self._loss_file_handler.setLevel(logging.DEBUG)
        self._loss_file_handler.setFormatter(
            logging.Formatter("%(message)s")
        )
        self._loss_logger.addHandler(self._loss_file_handler)

    def _write_loss_log(self, msg: str) -> None:
        """Écrit une ligne dans logs/run_{loss}.log."""
        if self._loss_logger:
            self._loss_logger.info(msg)

    def _close_loss_log(self) -> None:
        """Ferme le handler fichier de la loss courante."""
        if self._loss_file_handler and self._loss_logger:
            self._loss_logger.removeHandler(self._loss_file_handler)
            self._loss_file_handler.close()
            self._loss_file_handler = None
            self._loss_logger       = None

    def _compute_decision(
        self, best_composite: float, status_summary: dict
    ) -> str:
        """
        Calcule la décision Phase D automatiquement.
        TITLE MIT L1 — Overfitting : décision basée sur composite + status
        """
        target   = self._cfg.get("metric", "targets.composite", default=0.82)
        statuses = list(status_summary.values())

        if "COLLAPSE" in statuses:
            return "COLLAPSE ❌ — vérifier LR, margin, batch_size"
        if best_composite >= target:
            overfit_count = statuses.count("OVERFIT")
            if overfit_count == 0:
                return "VALIDER ✅ — composite ≥ cible, status GOOD"
            elif overfit_count <= 2:
                return (f"VALIDER ✅ avec note — composite ≥ cible, "
                        f"{overfit_count} loss(es) OVERFIT")
            else:
                return "AJUSTER ⚠️ — composite OK mais OVERFIT majoritaire"
        elif best_composite >= target - 0.05:
            return (f"DOCUMENTER ET PASSER ⚠️ — composite={best_composite:.4f} "
                    f"proche de {target}, limitations structurelles possibles")
        else:
            return (f"AJUSTER ❌ — composite={best_composite:.4f} "
                    f"< {target}, investiguer UNDERFIT/LR/architecture")


# =============================================================================
# TESTS — if __name__ == "__main__"
# =============================================================================
if __name__ == "__main__":
    import json

    class _MockConfig:
        dataset_name = "restaurants"
        def get(self, *args, default=None, **kwargs):
            mapping = {
                ("mlflow",  "tracking_uri"):              "mlruns",
                ("mlflow",  "experiment_name"):           "record_linkage_restaurants",
                ("results", "normal_dir"):                "results/restaurants/normal",
                ("results", "tuned_dir"):                 "results/restaurants/tuned",
                ("metric",  "threshold"):                 0.8,
                ("metric",  "confidence.low"):            0.20,
                ("metric",  "confidence.high"):           0.80,
                ("metric",  "targets.composite"):         0.82,
                ("global",  "seed"):                      42,
                ("training_defaults", "label_smoothing"): 0.005,
            }
            key = (args[0], args[1]) if len(args) >= 2 else args
            return mapping.get(key, default)

    cfg = _MockConfig()

    print("\n" + "="*64)
    print("  TESTS tracker.py v1.1")
    print("="*64)

    # T1 — Instanciation
    tracker = Tracker(cfg, model_name="char_cnn", mode="normal")
    assert tracker is not None
    print("T1  [OK] Instanciation Tracker propre")

    # T2 — __repr__
    r = repr(tracker)
    assert "char_cnn" in r and "restaurants" in r
    print(f"T2  [OK] __repr__ → {r}")

    # T3 — info/warning/error sans crash
    tracker.info("test info")
    tracker.warning("test warning")
    tracker.error("test error")
    print("T3  [OK] info / warning / error sans crash")

    # T4 — start_parent_run
    hyperparams = {
        "lr": 0.001, "hidden_dim": 128, "dropout": 0.3,
        "batch_size": 32, "warmup_epochs": 5,
        "weight_decay": 1e-5, "grad_clip": 1.0,
        "epochs_bce": 60, "epochs_focal": 60,
        "epochs_contrastive": 50, "epochs_triplet": 40,
    }
    run_id = tracker.start_parent_run(
        hyperparams=hyperparams,
        params_source="yaml_normal",
        vocab_size_char=102,
        vocab_size_ngram=5000,
    )
    assert run_id is not None and len(run_id) > 8
    print(f"T4  [OK] start_parent_run → run_id={run_id[:8]}...")

    # T5 — start_child_run crée logs/run_bce.log
    child_id = tracker.start_child_run("bce")
    assert child_id is not None
    log_path = Path("results/restaurants/normal/char_cnn/logs/run_bce.log")
    assert log_path.exists(), f"!! logs/run_bce.log non créé : {log_path}"
    print("T5  [OK] start_child_run → run_bce.log créé sur disque")

    # T6 — log_epoch_detail écrit dans le log
    epoch_metrics = {
        "loss_train": 0.693, "loss_val": 0.689,
        "composite_train": 0.512, "composite_val": 0.498,
        "auc_val": 0.531, "f1_val": 0.487,
        "recall_val": 0.474, "precision_val": 0.501,
        "accuracy_val": 0.623, "gap": 0.014,
        "status": "UNDERFIT", "lr_current": 0.001,
    }
    tracker.log_epoch_detail(1, 60, epoch_metrics, is_best=True)
    content = log_path.read_text(encoding="utf-8")
    assert "EPOCH" in content and "★ BEST" in content
    assert "composite" in content and "gap" in content
    print("T6  [OK] log_epoch_detail → bloc epoch + ★ BEST dans run_bce.log")

    # T7 — end_child_run
    final_metrics = {
        "composite": 0.872, "auc": 0.893, "f1": 0.851,
        "recall": 0.815, "precision": 0.889, "accuracy": 0.901,
        "average_precision": 0.867,
        "tp": 142, "tn": 198, "fp": 17, "fn": 33,
        "gap": 0.031, "status": "GOOD", "best_epoch": 23,
        "n_high_confidence_fp": 5, "n_high_confidence_fn": 8,
    }
    tracker.end_child_run(final_metrics)
    metrics_path = Path("results/restaurants/normal/char_cnn/metrics_bce.json")
    assert metrics_path.exists(), "!! metrics_bce.json non créé"
    with open(metrics_path) as f:
        saved = json.load(f)
    assert saved["composite"] == 0.872
    assert saved["loss_name"] == "bce"
    assert saved["mode"] == "normal"
    print("T7  [OK] end_child_run → metrics_bce.json créé et valide")

    # T8 — print_loss_summary sans crash
    tracker.print_loss_summary(final_metrics, "bce")
    print("T8  [OK] print_loss_summary → console propre sans crash")

    # T9 — Simuler 3 autres losses
    for loss in ["focal", "contrastive", "triplet"]:
        tracker.start_child_run(loss)
        m = {**final_metrics,
             "composite": 0.84 - ["focal","contrastive","triplet"].index(loss)*0.02}
        tracker.end_child_run(m)
    print("T9  [OK] 3 autres child runs simulés (focal/contrastive/triplet)")

    # T10 — save_run_report
    report_path = tracker.save_run_report(
        hyperparams=hyperparams,
        params_source="yaml_normal",
        optuna_info=None,
        vocab_size_char=102,
        vocab_size_ngram=5000,
        delta=None,
    )
    assert report_path.exists(), "!! run_report.json non créé"
    with open(report_path) as f:
        report = json.load(f)
    assert "bce" in report["losses"]
    assert report["best_loss"] == "bce"
    assert report["mode"] == "normal"
    assert report["decision"].startswith("VALIDER")
    print(f"T10 [OK] save_run_report → run_report.json valide")
    print(f"         best_loss={report['best_loss']}  "
          f"best_composite={report['best_composite']:.4f}")
    print(f"         decision={report['decision']}")

    # T11 — label_smoothing (C8)
    assert report["hyperparams"]["label_smoothing"] == 0.005
    print("T11 [OK] label_smoothing dans hyperparams (C8)")

    # T12 — vocab_size (C9)
    assert report["hyperparams"]["vocab_size_char"] == 102
    assert report["hyperparams"]["vocab_size_ngram"] == 5000
    print("T12 [OK] vocab_size_char/ngram dans hyperparams (C9)")

    # T13 — confidence_score (C7)
    assert saved["confidence_low"] == 0.20
    assert saved["confidence_high"] == 0.80
    assert "n_high_confidence_fp" in saved
    print("T13 [OK] confidence_score dans metrics_bce.json (C7)")

    # T14 — mode + results_dir (C10)
    assert report["mode"] == "normal"
    assert "results_dir" in report
    print("T14 [OK] mode + results_dir dans run_report.json (C10)")

    # T15 — propagate = False (C1)
    assert tracker._logger.propagate == False
    print("T15 [OK] logger.propagate=False → zéro propagation (C1)")

    # T16 — run_bce.log complet (C3)
    assert log_path.exists()
    content = log_path.read_text(encoding="utf-8")
    assert "RUN START" in content and "RUN END" in content and "EPOCH" in content
    print("T16 [OK] run_bce.log contient RUN START + EPOCH + RUN END (C3)")

    # T17 — ★ BEST marker (C4)
    assert "★ BEST" in content or "★ NOUVEAU BEST" in content
    print("T17 [OK] marqueur ★ BEST dans run_bce.log (C4)")

    # T18 — run_report 4 losses + decision + status_summary (C5)
    assert len(report["losses"]) == 4
    assert "status_summary" in report
    assert "decision" in report
    print("T18 [OK] run_report.json — 4 losses + decision + status_summary (C5)")

    # T19 — end_parent_run
    tracker.end_parent_run()
    assert tracker._parent_run_id is None
    print("T19 [OK] end_parent_run → parent_run_id=None")

    print("\n" + "="*64)
    print("  19/19 tests [OK] — tracker.py v1.1 VALIDÉ ✅")
    print("="*64 + "\n")