# ==============================================================================
#  Fichier   : core/tracker.py
#  Rôle      : Interface unique MLflow — parent/child runs, log params/metrics/
#              artifacts/figures, logger unifié console + fichier run.log
#  Version   : v1.5
#  Dépend de : core/config.py, mlflow, logging, pathlib, colorama (optionnel)
#  Utilisé   : core/trainer.py  ← seul appelant (PAS tuner.py)
#  MIT L1    : Reproductibilité (run_id unique tracé), Empirical evaluation
#              (métriques loguées par epoch), Early Stopping (best_epoch logué),
#              Overfitting SUIVI (gap logué — calculé par evaluator.py)
#  MIT L2    : Généralisation cross-domain (delta logué), nested runs MLflow
#  Note      : device non utilisé — tracker.py ne manipule pas de tenseurs
#  STATUT    : ✅ FINAL v1.6
#  [C1] tracker ≠ tuner — zéro dépendance (couche 3 indépendants)
#  [C2] run.log → results/{dataset}/{model}/{mode}/run.log (propre à chaque modèle×mode)
#  [C3] finally: end_child_run() obligatoire dans trainer.py (validé T11)
#  [C4] get_params() → 5 clés tracker exactes définies
#  [C5] Tracker LOGUE le gap — evaluator.py le CALCULE (doc MIT corrigée)
# ETAPES v1.2:
#   E1  — logger.propagate = False → supprime triple affichage console
#   E2  — Handler console supprimé si colorama disponible → 1 ligne par message
#   E3  — start_child_run() → ouvre logs/run_{loss}.log dédié
#   E4  — log_epoch_detail() → écrit bloc epoch complet + marqueur ★ BEST
#   E5  — save_run_report() → run_report.json avec 4 losses + decision + mode
#   E6  — print_loss_summary() → console propre fin de chaque loss
#   E7  — confidence_score loggé (n_high_fp/fn → Active Learning Phase 3)
#   E8  — label_smoothing loggé dans hyperparams
#   E9  — vocab_size_char/ngram loggés dans MLflow params
#   E10 — mode (normal/tuned) + results_dir dans run_report.json
#   E11 — start/end_parent_run → timer global + affichage START/DONE modèle
#   E12 — start/end_child_run  → timer par loss + résumé durée
#   E13 — log_epoch_progress() → barre epoch overwrite \r + ETA
#   E14 — log_batch_progress() → barre batch overwrite \r + ETA
#   E15 — start/log_trial/end_optuna → barre + summary trial + summary final
# ETAPES v1.4 (S10):
#   E16 — MLflow run names : parent={model}_{mode}, child={model}_{loss}_{mode}
#          → normal vs tuned clairement visibles dans l'UI MLflow
#   E17 — log_epoch_metrics() : train_accuracy/precision/f1/composite loggués
#          avec préfixe train_ → courbes comparatives train/val dans MLflow
#   E18 — Log structuré en 3 parties séquentielles dans run_{loss}.log :
#          PARTIE 1 — ENTRAÎNEMENT  : table Ep|L.train|Acc|Prec|F1|LR|Status
#          PARTIE 2 — VALIDATION    : table Ep|Composite|AUC|F1|Rec|Prec|Acc|Lval|Gap|Status
#          PARTIE 3 — TEST          : bloc final composite/AUC/F1/confusion/gap/décision
#   E19 — log_test_section() : nouvelle méthode appelée par trainer.py après
#          évaluation test — close PARTIE 1, flush PARTIE 2, write PARTIE 3
#   E20 — print_loss_summary() : summary enrichi avec tableau final structuré
# ETAPES v1.5 (S15):
#   E23 — MLflow 3 LoggedModel (logged_model: true dans YAML) :
# ETAPES v1.6:
#   E24 — _save_bilan_log()         → bilan_4losses.log dans results/{device}/{ds}/{model}/{mode}/
#          Appelé à la fin de print_all_losses_summary() — plain text, no ANSI.
#          Contient : table 4 losses (composite/AUC/F1/Recall/Prec/Acc/Gap/FP-FN/Decision) +
#          section interprétation par loss + résumé DONE.
#   E25 — _append_dataset_results() → dataset_results.log dans results/{device}/{ds}/
#          Appelé à la fin de save_run_report() — fichier cumulatif (append) par dataset.
#          Contient : 1 entrée par modèle×mode avec toutes les métriques + interprétation.
#          start_child_run()    → mlflow.initialize_logged_model() → _current_model_id
#          log_epoch_metrics()  → mlflow.log_metrics(..., model_id=_current_model_id)
#          log_final_run_metrics() → mlflow.log_metrics(..., model_id=_current_model_id)
#          log_mlflow_evaluation() → mlflow.data.from_pandas(eval_df, name="test_{ds}")
#                                    + mlflow.log_metrics(..., model_id=, dataset=)
#                                    + mlflow.log_input(test_dataset, context="test")
#          end_child_run()      → _current_model_id = None
#          Onglets MLflow 3 : "Models" (entités LoggedModel) + "Datasets" (test linkage)
#          Silencieux si logged_model: false ou si trial Optuna (trial_{n})
# ==============================================================================

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

import builtins
import logging
import json
import platform
import re
import socket
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, List

import mlflow
import mlflow.pytorch

from core.config import Config

try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
    _COLORAMA = True
except ImportError:
    _COLORAMA = False



# ──────────────────────────────────────────────────────────────────────────────
#  Constantes
# ──────────────────────────────────────────────────────────────────────────────

_LOG_FORMAT  = "%(asctime)s %(levelname)-7s [Tracker] %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_SEP       = "═" * 60
_SEP_THICK = "═" * 64

_VALID_LOSSES  = ("bce", "focal", "contrastive", "triplet")
_VALID_SOURCES = ("normal", "tuned")

_BAR_WIDTH  = 20
_BAR_FULL   = "█"
_BAR_EMPTY  = "░"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mKGJ]")


# ──────────────────────────────────────────────────────────────────────────────
#  TrackerError
# ──────────────────────────────────────────────────────────────────────────────

class TrackerError(Exception):
    """Erreur Tracker — format ═══ cohérent projet."""

    def __init__(self, message: str, hint: str = ""):
        self.message = message
        self.hint    = hint
        full = (
            f"\n{_SEP}\n"
            f"  TrackerError\n"
            f"  {message}\n"
            + (f"  → {hint}\n" if hint else "")
            + f"{_SEP}"
        )
        super().__init__(full)


# ──────────────────────────────────────────────────────────────────────────────
#  Tracker
# ──────────────────────────────────────────────────────────────────────────────

class Tracker:
    """
    Interface unique entre le projet et MLflow.

    Règles :
      - ZÉRO dépendance vers tuner.py / evaluator.py / models/*.py
      - trainer.py appelle Tracker ET Tuner séparément (couche 3 indépendants)
      - Tracker LOGUE le gap, il ne le calcule PAS (evaluator.py le calcule)
      - run.log écrit dans results/{dataset}/run.log (pas dans normal/ tuned/)
    """

    def __init__(
        self,
        cfg:           Config,
        model_name:    str,
        mode:          str = "normal",
        trial_number:  Optional[int] = None,   # S18 — Optuna trial context (None = run normal)
    ) -> None:
        self._cfg          = cfg
        self._model_name   = model_name
        self._dataset      = cfg.dataset_name
        self._mode         = mode
        self._device_label = cfg.device_label   # "cpu" | "mps" | "gpu"
        # S18 — Quand Tuner orchestre l'étude, il a démarré un parent run unique
        # ({model}_tuned_{strategy}_{device}). Les trials NE doivent PAS créer leur
        # propre parent — ils créent uniquement un child {model}_{loss}_trial_{N}_{device}.
        self._trial_number = trial_number

        # C_device — mlflow_tracking_uri injecte le device_label (cpu/gpu/mps)
        # mlruns/cpu/ | mlruns/gpu/ | mlruns/mps/
        self._tracking_uri    = cfg.mlflow_tracking_uri
        self._experiment_name = cfg.get("mlflow", "experiment_name", default=f"record_linkage_{self._dataset}")

        # C_device — cfg.output_dir inclut déjà le device_label via la propriété Config
        # results/{device}/{dataset}/{model}/{mode}/
        # NE PAS lire results.output_dir brut depuis le YAML — contourne le device_label
        self._results_dir = cfg.output_dir / model_name / mode
        self._results_dir.mkdir(parents=True, exist_ok=True)

        # État runs
        self._parent_run_id:  Optional[str] = None
        self._child_run_id:   Optional[str] = None
        self._current_loss:   Optional[str] = None
        self._all_results:    dict          = {}

        # E11/E12/E15 — timers
        self._global_start:       Optional[float] = None
        self._loss_start:         Optional[float] = None
        self._optuna_start:       Optional[float] = None
        self._optuna_trials_log:  List[dict]       = []
        # Enabled losses depuis YAML — pour numérotation 1/N correcte
        try:
            self._enabled_losses = cfg.get_enabled_losses()
        except Exception:
            self._enabled_losses = list(_VALID_LOSSES)
        self._total_losses        = len(self._enabled_losses) if self._enabled_losses else len(_VALID_LOSSES)
        self._loss_index          = 0

        # E3 — fichier log dédié par loss (handle ouvert entre start/end_child_run)
        self._console_log_fh:     Optional[object] = None  # miroir terminal complet
        self._loss_log_fh:        Optional[object] = None
        self._loss_jsonl_fh:      Optional[object] = None   # JSON Lines séparé → viz/plots.py

        # E18 — Buffers et état pour les 3 sections du log structuré
        self._val_rows_buffer:          list = []   # lignes val accumulées jusqu'à log_test_section()
        self._epoch_tables_initialized: bool = False  # True dès le 1er appel à log_epoch_detail()
        self._train_table_closed:       bool = False  # True après écriture de TBL_TRAIN_BOT
        self._test_section_written:     bool = False  # True après écriture de PARTIE 3

        # E21 — MLflow Tracing : spans par epoch (onglet Traces de l'UI)
        self._tracing_enabled:  bool = bool(cfg.get("mlflow", "tracing",    default=False))
        self._loss_trace_cm:    Optional[object] = None   # context manager du span racine
        self._loss_trace_span:  Optional[object] = None   # LiveSpan racine

        # E22 — MLflow Evaluation : mlflow.evaluate() après test
        self._evaluation_enabled: bool = bool(cfg.get("mlflow", "evaluation", default=False))

        # E23 — MLflow 3 LoggedModel : 1 entité LoggedModel par loss
        #   → métriques epoch + test liées à l'entité via model_id
        #   → dataset de test lié via mlflow.log_input() dans log_mlflow_evaluation()
        self._logged_model_enabled: bool = bool(cfg.get("mlflow", "logged_model", default=False))
        self._current_model_id:     Optional[str] = None

        # Logger unifié
        self._logger = self._build_logger()

        # MLflow setup
        mlflow.set_tracking_uri(self._tracking_uri)
        mlflow.set_experiment(self._experiment_name)

        self.info(f"Tracker initialisé — dataset={self._dataset} model={self._model_name} mode={self._mode}")
        self.info(f"MLflow tracking_uri={self._tracking_uri} experiment={self._experiment_name}")


    # ── Logger unifié ─────────────────────────────────────────────────────────

    def _build_logger(self) -> logging.Logger:
        """Logger fichier (results/{dataset}/{model}/{mode}/run.log) + console."""
        logger = logging.getLogger(f"tracker.{self._dataset}.{self._model_name}.{self._mode}")
        logger.setLevel(logging.DEBUG)
        logger.propagate = False  # E1

        if logger.handlers:
            return logger

        formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

        # Handler console — supprimé si colorama (E2)
        if not _COLORAMA:
            ch = logging.StreamHandler()
            ch.setLevel(logging.DEBUG)
            ch.setFormatter(formatter)
            logger.addHandler(ch)

        # Handler fichier — results/{dataset}/{model}/{mode}/run.log
        # Chaque modèle×mode a son propre run.log, zéro écrasement entre modèles.
        self._results_dir.mkdir(parents=True, exist_ok=True)
        log_path = self._results_dir / "run.log"

        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        return logger

    def info(self, msg: str) -> None:
        """Log INFO — vert console si colorama."""
        if _COLORAMA:
            self._tee(Fore.GREEN + f"[INFO]  {msg}")
        self._logger.info(msg)

    def warning(self, msg: str) -> None:
        """Log WARNING — jaune console si colorama."""
        if _COLORAMA:
            self._tee(Fore.YELLOW + f"[WARN]  {msg}")
        self._logger.warning(msg)

    def error(self, msg: str) -> None:
        """Log ERROR — rouge console si colorama."""
        if _COLORAMA:
            self._tee(Fore.RED + f"[ERROR] {msg}")
        self._logger.error(msg)

    def _tee(self, *args, **kwargs) -> None:
        """self._tee() + miroir dans terminal_{model}_{mode}.log (sans codes ANSI)."""
        builtins.print(*args, **kwargs)
        if self._console_log_fh is not None:
            text = kwargs.get("sep", " ").join(str(a) for a in args)
            end  = kwargs.get("end", "\n")
            clean = _ANSI_RE.sub("", text)
            try:
                self._console_log_fh.write(clean + end)
                self._console_log_fh.flush()
            except Exception:
                pass

    # ── Parent Run ────────────────────────────────────────────────────────────

    def start_parent_run(self) -> str:
        """
        Crée le parent run MLflow pour ce modèle.
        MIT L1 — Reproductibilité : chaque run a un ID unique tracé.

        Returns:
            run_id (str) — ID unique MLflow du parent run
        """
        # E11 — timer global + affichage START
        # [C-fix I9] epochs_focal n'existe pas dans YAML → utiliser bce/contrastive/triplet
        self._global_start = time.time()

        # Ouvre le miroir terminal (tout ce qui est printé ↔ sauvegardé)
        # results/{dataset}/{model}/{mode}/terminal.log — propre à chaque modèle×mode
        try:
            self._results_dir.mkdir(parents=True, exist_ok=True)
            _console_path = self._results_dir / "terminal.log"
            self._console_log_fh = open(_console_path, "w", encoding="utf-8")
        except Exception as _e:
            self._console_log_fh = None
        _epoch_keys = {"bce": "epochs_bce", "focal": "epochs_bce",
                       "contrastive": "epochs_contrastive", "triplet": "epochs_triplet"}
        n_epochs = sum(
            self._cfg.get("training_defaults", _epoch_keys[l], default=60)
            for l in _VALID_LOSSES
        )
        if _COLORAMA:
            self._tee(Fore.CYAN + Style.BRIGHT + "\n" + _SEP_THICK)
            self._tee(f"  🚀 START — {self._model_name} | {self._dataset} | {self._mode}")
            self._tee(f"  4 losses × ~{n_epochs} epochs total")
            self._tee(f"  Démarré : {datetime.now().strftime('%H:%M:%S')}")
            self._tee(_SEP_THICK + Style.RESET_ALL)
        else:
            self._tee(f"\n{'='*64}")
            self._tee(f"  START — {self._model_name} | {self._dataset} | {self._mode}")
            self._tee(f"{'='*64}")
        self._logger.info(
            f"START {self._model_name}|{self._dataset}|{self._mode} "
            f"→ {datetime.now().strftime('%H:%M:%S')}"
        )

        # S18 — Mode trial Optuna : réutiliser le parent run unique démarré par
        # Tuner ({model}_tuned_{strategy}). NE PAS fermer les runs actifs (ce
        # serait fermer le parent global). Le child run sera nested dessous.
        if self._trial_number is not None:
            active = mlflow.active_run()
            if active is None:
                raise TrackerError(
                    f"trial_number={self._trial_number} mais aucun parent MLflow actif",
                    hint="Tuner.run() doit ouvrir un mlflow.start_run() avant study.optimize()"
                )
            self._parent_run_id = active.info.run_id
            self.info(
                f"Trial {self._trial_number} attaché au parent "
                f"(run_id={self._parent_run_id[:8]}...)"
            )
            return self._parent_run_id

        # [S8-fix] garde — un run resté actif (trial Optuna précédent crashé,
        # exception non rattrapée) ferait échouer ou imbriquer start_run().
        while mlflow.active_run() is not None:
            mlflow.end_run()
        # E16 — run_name = {model}_{mode}_{device} → distingue cpu/mps/gpu dans l'UI MLflow
        run = mlflow.start_run(run_name=f"{self._model_name}_{self._mode}_{self._device_label}")
        self._parent_run_id = run.info.run_id
        # P0 — machine tags : distingue Mac CPU vs Dell GPU dans l'UI MLflow
        _device_used = os.getenv("TORCH_DEVICE",
                                 self._cfg.get("global", "device", "cpu"))
        try:
            mlflow.set_tags({
                "machine.hostname": socket.gethostname(),
                "machine.platform": platform.system(),
                "machine.device":   _device_used,
                "machine.python":   platform.python_version(),
            })
        except Exception:
            pass
        self.info(
            f"Parent run démarré : {self._model_name}_{self._mode} "
            f"(run_id={self._parent_run_id[:8]}...) "
            f"[{socket.gethostname()}·{_device_used}]"
        )
        return self._parent_run_id

    def end_parent_run(self) -> None:
        """Ferme le parent run MLflow proprement.
        S18 — En mode trial Optuna, le parent appartient à Tuner → ne pas le fermer ici.
        """
        if self._trial_number is None:
            mlflow.end_run()
            self.info(f"Parent run terminé : {self._model_name}")
        else:
            self.info(f"Trial {self._trial_number} terminé (parent global conservé)")
        if self._console_log_fh is not None:
            try:
                self._console_log_fh.close()
            except Exception:
                pass
            self._console_log_fh = None

        # [S20] Bilan comparatif 4 losses avant DONE
        self.print_all_losses_summary()

        # E11 — temps total + DONE
        elapsed = time.time() - self._global_start if self._global_start else 0.0
        best_loss = max(
            self._all_results,
            key=lambda l: self._all_results[l].get("composite", 0),
            default="N/A"
        ) if self._all_results else "N/A"
        best_comp = self._all_results[best_loss].get("composite", 0) if best_loss != "N/A" else 0.0
        decision  = self._compute_decision(
            best_comp,
            {l: self._all_results[l].get("status", "N/A") for l in self._all_results}
        ) if self._all_results else "N/A"

        if _COLORAMA:
            self._tee(Fore.GREEN + Style.BRIGHT + "\n" + _SEP_THICK)
            self._tee(f"  ✅ DONE — {self._model_name} | {self._dataset} | {self._mode}")
            self._tee(f"  Temps total  : {self._format_time(elapsed)}")
            self._tee(f"  Best loss    : {best_loss}  composite={best_comp:.4f}")
            self._tee(f"  Decision     : {decision}")
            self._tee(_SEP_THICK + Style.RESET_ALL)
        else:
            self._tee(f"\n{'='*64}")
            self._tee(f"  DONE — {self._model_name} | Temps: {self._format_time(elapsed)}")
            self._tee(f"  Best: {best_loss} composite={best_comp:.4f}")
            self._tee(f"{'='*64}")
        self._logger.info(
            f"DONE {self._model_name} → total={self._format_time(elapsed)} "
            f"best={best_loss} composite={best_comp:.4f}"
        )
        self._global_start  = None
        self._parent_run_id = None


    # ── Child Run (×4 losses ou trial Optuna) ─────────────────────────────────

    def start_child_run(self, loss_name: str) -> str:
        """
        Crée un child run MLflow imbriqué dans le parent.
        nested=True CRITIQUE — sans ça, child run indépendant dans l'UI.

        Args:
            loss_name : "bce" | "focal" | "contrastive" | "triplet"
                        | "holdout" (dblp_acm)
                        | "trial_{n}" (Optuna — appelé par trainer.py)

        Returns:
            run_id (str) — ID unique MLflow du child run
        """
        if self._parent_run_id is None:
            raise TrackerError(
                "start_child_run() appelé sans parent run actif",
                hint="Appeler start_parent_run() d'abord"
            )

        self._current_loss = loss_name

        # E12 — timer par loss
        self._loss_start = time.time()
        # Numérotation 1-based depuis liste enabled_losses → bce=1, focal=2, ...
        if loss_name in self._enabled_losses:
            self._loss_index = self._enabled_losses.index(loss_name) + 1
        else:
            self._loss_index += 1   # holdout ou trial Optuna : incrémente simplement

        # E3 — ouvre logs/run_{loss}.log dédié
        self._open_loss_log(loss_name)

        # [S8-fix] ferme un child run resté ouvert (loss précédente crashée)
        # sans toucher au parent — sinon start_run(nested) s'empile.
        active = mlflow.active_run()
        if active is not None and active.info.run_id != self._parent_run_id:
            mlflow.end_run()

        # E16 — run_name = {model}_{loss}_{mode}_{device}
        # S18 — En mode trial Optuna, naming = {model}_{loss}_trial_{N}_{device}
        # → tous les trials regroupés sous le parent unique {model}_tuned_{strategy}_{device}.
        if self._trial_number is not None:
            run_name = f"{self._model_name}_{loss_name}_trial_{self._trial_number}_{self._device_label}"
        else:
            run_name = f"{self._model_name}_{loss_name}_{self._mode}_{self._device_label}"
        run = mlflow.start_run(run_name=run_name, nested=True)
        self._child_run_id = run.info.run_id
        self.info(f"  Child run démarré : {run_name} (run_id={self._child_run_id[:8]}...)")

        # E23 — LoggedModel entity : 1 entité par loss (hors trial Optuna)
        self._current_model_id = None
        if self._logged_model_enabled and not loss_name.startswith("trial_"):
            try:
                lm = mlflow.initialize_logged_model(
                    name=f"{self._model_name}_{loss_name}",
                    source_run_id=self._child_run_id,
                    model_type="siamese_encoder",
                    tags={
                        "dataset": self._dataset,
                        "loss":    loss_name,
                        "mode":    self._mode,
                    },
                )
                self._current_model_id = lm.model_id
                self.info(
                    f"  LoggedModel créé : {lm.name} "
                    f"(model_id={self._current_model_id[:8]}...)"
                )
            except Exception as _exc:
                self.warning(f"  [E23] initialize_logged_model() ignoré : {_exc}")
                self._current_model_id = None

        return self._child_run_id

    def end_child_run(self, loss_name: str = "", final_metrics: Optional[dict] = None) -> None:
        """
        Ferme le child run MLflow.
        [C3] — trainer.py DOIT appeler cette méthode dans un bloc finally:
               pour garantir la fermeture même en cas d'exception.
        """
        if final_metrics is None:
            final_metrics = {}

        # E12 — temps loss affiché
        elapsed_loss = time.time() - self._loss_start if self._loss_start else 0.0
        name = loss_name or self._current_loss or ""
        if _COLORAMA:
            self._tee(
                Fore.YELLOW
                + f"  ── {name} ✅ ──  "
                + f"{self._format_time(elapsed_loss)}  "
                + f"composite={final_metrics.get('composite', 0):.4f}  "
                + f"{final_metrics.get('status', 'N/A')}  "
                + f"★ epoch={final_metrics.get('best_epoch', 'N/A')}"
                + Style.RESET_ALL
            )
        self._logger.info(
            f"LOSS {name} → {self._format_time(elapsed_loss)} "
            f"composite={final_metrics.get('composite', 0):.4f}"
        )
        self._loss_start = None

        # E3 — ferme le log dédié loss
        self._close_loss_log()

        # E23 — reset model_id (loss terminée)
        self._current_model_id = None

        mlflow.end_run()
        self.info(f"  Child run terminé")
        self._child_run_id = None


    # ── Log Paramètres ────────────────────────────────────────────────────────

    def log_params(self, params: dict) -> None:
        """
        Logue les hyperparamètres dans le run courant (parent ou child).
        Chunked par blocs de 100 — limite MLflow = 100 clés par appel.

        MIT L1 — Reproductibilité : tous les hyperparamètres tracés.
        """
        if not params:
            return

        safe_params = {
            str(k): (str(v) if not isinstance(v, (int, float, bool)) else v)
            for k, v in params.items()
        }

        items = list(safe_params.items())
        n_chunks = (len(items) + 99) // 100
        for i in range(0, len(items), 100):
            chunk = dict(items[i:i + 100])
            mlflow.log_params(chunk)

        if n_chunks > 1:
            self.info(f"  log_params() : {len(items)} clés loguées en {n_chunks} chunks")
        else:
            self.info(f"  log_params() : {len(items)} clés loguées")

    def log_summary_metrics(self, metrics: dict) -> None:
        """
        Logue les métriques finales sur le run courant (parent ou child — pas de step=).
        MIT L1 — Early Stopping : best_epoch tracé
        MIT L2 — Généralisation : delta cross-domain tracé
        """
        safe = {}
        for k, v in metrics.items():
            if v is None:
                continue
            try:
                safe[str(k)] = float(v)
            except (ValueError, TypeError):
                pass  # ignore non-numériques (status, loss_name, etc.)
        if safe:
            mlflow.log_metrics(safe)
        self.info(f"  log_summary_metrics() : {list(safe.keys())}")

    def log_final_run_metrics(self, loss_name: str, final_metrics: dict) -> None:
        """
        Logue le résumé complet d'un child run après la boucle d'entraînement.
        Inclut : composite/auc/f1/recall/precision/accuracy finaux (sur test),
                 tp/tn/fp/fn, best_epoch, gap, delta, status, convergence_speed.

        MIT L1 — Reproductibilité : tous les résultats finaux tracés
        MIT L2 — Généralisation : delta cross-domain tracé si disponible
        """
        summary = {}

        # Métriques finales test (préfixe 'test_' pour distinguer des val)
        for key in ("composite", "auc", "f1", "recall", "precision", "accuracy",
                    "average_precision"):
            v = final_metrics.get(key)
            if v is not None:
                try:
                    summary[f"test_{key}"] = float(v)
                except (ValueError, TypeError):
                    pass

        # Bootstrap CIs [ROBUST-A] — bornes scalaires pour MLflow
        for key in ("ci_composite", "ci_auc", "ci_f1"):
            ci = final_metrics.get(key)
            if isinstance(ci, (list, tuple)) and len(ci) == 2:
                try:
                    summary[f"test_{key}_lo"] = float(ci[0])
                    summary[f"test_{key}_hi"] = float(ci[1])
                except (ValueError, TypeError):
                    pass

        # Confusion matrix
        for key in ("tp", "tn", "fp", "fn", "n_samples", "n_pos", "n_neg",
                    "n_near_miss", "n_high_confidence_fp", "n_high_confidence_fn"):
            v = final_metrics.get(key)
            if v is not None:
                try:
                    summary[key] = float(v)
                except (ValueError, TypeError):
                    pass

        # Dynamiques
        for key in ("best_epoch", "convergence_speed"):
            v = final_metrics.get(key)
            if v is not None and key != "convergence_speed":
                try:
                    summary[key] = float(v)
                except (ValueError, TypeError):
                    pass

        # Gap + delta
        gap = final_metrics.get("gap")
        if gap is not None:
            try:
                summary["final_gap"] = float(gap)
            except (ValueError, TypeError):
                pass

        delta = final_metrics.get("delta_generalization")
        if delta is not None:
            try:
                summary["delta_generalization"] = float(delta)
            except (ValueError, TypeError):
                pass

        if summary:
            # E23 — lie les métriques finales (test) à l'entité LoggedModel
            if self._logged_model_enabled and self._current_model_id:
                mlflow.log_metrics(summary, model_id=self._current_model_id)
            else:
                mlflow.log_metrics(summary)
        self.info(f"  log_final_run_metrics({loss_name}) : {len(summary)} clés")


    # ── Log Métriques par Epoch ───────────────────────────────────────────────

    def log_epoch_metrics(self, metrics: dict, epoch: int) -> None:
        """
        Logue les métriques d'évaluation à chaque epoch dans le child run.
        step=epoch → MLflow trace la courbe dans le temps.

        MIT L1 — Empirical evaluation : métriques réelles par epoch
        MIT L1 — Overfitting tracking : gap logué (calculé par evaluator.py)
        E17     — train_ métriques loggués pour comparaison train/val dans MLflow

        Args:
            metrics : dict enrichi par trainer.py — val + train_ + loss/lr
            epoch   : epoch courante (step MLflow)
        """
        log_dict = {}

        # ── Métriques de validation (suffixe _val) ────────────────────────
        for key in ("composite", "auc", "f1", "recall", "precision", "accuracy"):
            if key in metrics and metrics[key] is not None:
                log_dict[f"{key}_val"] = float(metrics[key])

        # ── Métriques d'entraînement (préfixe train_) (E17) ──────────────
        # Permet de tracer les courbes train vs val côte à côte dans MLflow.
        for key in ("train_composite", "train_accuracy", "train_precision", "train_f1"):
            if key in metrics and metrics[key] is not None:
                try:
                    log_dict[key] = float(metrics[key])
                except (ValueError, TypeError):
                    pass

        # ── Overfitting gap (MIT L1) ──────────────────────────────────────
        if "gap" in metrics and metrics["gap"] is not None:
            log_dict["gap"] = float(metrics["gap"])

        # ── Dynamiques d'entraînement ─────────────────────────────────────
        # loss_val / loss_train — courbes de convergence
        for key in ("loss_val", "loss_train"):
            if key in metrics and metrics[key] is not None:
                log_dict[key] = float(metrics[key])

        # lr_current — warmup + cosine schedule visible dans MLflow
        if "lr_current" in metrics and metrics["lr_current"] is not None:
            log_dict["lr"] = float(metrics["lr_current"])

        if log_dict:
            # E23 — lie les métriques epoch à l'entité LoggedModel si activé
            if self._logged_model_enabled and self._current_model_id:
                mlflow.log_metrics(log_dict, step=epoch, model_id=self._current_model_id)
            else:
                mlflow.log_metrics(log_dict, step=epoch)


    # ── Log Artifacts ─────────────────────────────────────────────────────────

    def log_artifact(self, path: str) -> None:
        """Logue un fichier artifact dans le run courant."""
        p = Path(path)
        if not p.exists():
            self.warning(f"  log_artifact() : fichier introuvable → {path}")
            return
        mlflow.log_artifact(str(p))
        self.info(f"  log_artifact() : {p.name}")

    def log_figure(self, fig_path: str) -> None:
        """Logue un fichier PNG (1 graphique parmi les 13)."""
        p = Path(fig_path)
        if not p.exists():
            self.warning(f"  log_figure() : fichier introuvable → {fig_path}")
            return
        mlflow.log_artifact(str(p))
        self.info(f"  log_figure() : {p.name}")

    def log_all_figures(self, graphs_dir: str) -> None:
        """
        Logue tous les PNG d'un dossier (les 13 graphiques d'un run).
        Guard : dossier vide ou inexistant → warning, pas de crash.
        """
        gdir = Path(graphs_dir)
        if not gdir.exists():
            self.warning(f"  log_all_figures() : dossier inexistant → {graphs_dir}")
            return

        pngs = sorted(gdir.glob("*.png"))
        if not pngs:
            self.warning(f"  log_all_figures() : aucun PNG trouvé dans {graphs_dir}")
            return

        for png in pngs:
            mlflow.log_artifact(str(png))
        self.info(f"  log_all_figures() : {len(pngs)} PNG loggués depuis {graphs_dir}")


    # ── Run Report (E5/E10) ───────────────────────────────────────────────────

    def save_run_report(self, results: dict) -> None:
        """
        Sauvegarde run_report.json avec 4 losses + decision + mode. (E5/E10)
        MIT L1 — Reproductibilité : résultats complets archivés.
        """
        self._all_results.update(results)
        best_loss = max(
            results,
            key=lambda l: results[l].get("composite", 0),
            default="N/A"
        ) if results else "N/A"
        best_comp = results[best_loss].get("composite", 0) if best_loss != "N/A" else 0.0
        decision  = self._compute_decision(
            best_comp,
            {l: results[l].get("status", "N/A") for l in results}
        )

        report = {
            "model":          self._model_name,
            "dataset":        self._dataset,
            "mode":           self._mode,
            "results_dir":    str(self._results_dir),
            "generated_at":   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "best_loss":      best_loss,
            "best_composite": best_comp,
            "decision":       decision,
            # P17b — bloc hyperparamètres par loss (reproductibilité complète)
            "hyperparameters": self._build_hyperparams_block(results),
            "losses":         results,
        }
        # [S20] Bilan normal vs tuned : si l'autre mode existe, ajoute comparison
        other_mode  = "tuned" if self._mode == "normal" else "normal"
        other_report_path = self._results_dir.parent / other_mode / "run_report.json"
        if other_report_path.exists():
            try:
                with open(other_report_path, encoding="utf-8") as _f:
                    other = json.load(_f)
                comparison = {}
                for loss in results:
                    cur_comp   = results[loss].get("composite", 0) or 0
                    other_comp = (other.get("losses", {}).get(loss, {}).get("composite", 0) or 0)
                    comparison[loss] = {
                        self._mode:  round(cur_comp,   4),
                        other_mode:  round(other_comp, 4),
                        "delta":     round(cur_comp - other_comp, 4),
                    }
                report["comparison_modes"] = comparison
                report["comparison_note"] = f"{self._mode} vs {other_mode} — delta={self._mode}-{other_mode}"
            except Exception:
                pass

        path = self._results_dir / "run_report.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        self.info(f"run_report.json sauvegardé → {path}")

        # E25 — entrée détaillée dans dataset_results.log (niveau dataset)
        self._append_dataset_results(results, decision, best_loss, best_comp)

        # P17b — comparison_master.md AUTO (vue d'ensemble tous modèles/datasets)
        # Robuste : build_comparison() ne lève jamais → sûr en fin de run.
        if self._trial_number is None:   # pas pendant les trials Optuna
            try:
                from core.build_comparison import build_comparison
                mp = build_comparison(device=self._device_label)
                if mp:
                    self.info(f"comparison_master.md régénéré → {mp}")
            except Exception as _exc:
                self.warning(f"build_comparison() ignoré : {_exc}")

    def _build_hyperparams_block(self, results: dict) -> dict:
        """
        P17b — Construit le bloc hyperparamètres par loss pour run_report.json.
        Lit depuis config.get_training()/get_threshold() — filtré par loss × modèle.
        Permet de reconstituer les conditions exactes d'un run sans relire le YAML.
        """
        def _gt(key, loss, default=None):
            try:
                return self._cfg.get_training(self._model_name, key, loss=loss, default=default)
            except Exception:
                return default

        block = {}
        for loss in results:
            if loss not in _VALID_LOSSES:
                continue
            try:
                thr = self._cfg.get_threshold(self._model_name, loss)
            except Exception:
                thr = _gt("threshold", loss, 0.80)
            hp = {
                "threshold":     thr,
                "lr":            _gt("lr", loss),
                "dropout":       _gt("dropout", loss),
                "weight_decay":  _gt("weight_decay", loss),
                "batch_size":    _gt("batch_size", loss),
                "hidden_dim":    _gt("hidden_dim", loss),
                "emb_dim":       _gt("emb_dim", loss),
                "warmup_epochs": _gt("warmup_epochs", loss),
                "cosine_T0":     _gt("cosine_T0", loss),
                "scheduler":     _gt("scheduler", loss, _gt("scheduler_type", loss)),
                "max_epochs":    _gt(f"epochs_{loss}", loss),
                "patience":      _gt(f"patience_{loss}", loss),
            }
            # Filtrés par loss
            if loss == "focal":
                hp.update({"focal_alpha": _gt("focal_alpha", loss),
                           "focal_gamma": _gt("focal_gamma", loss),
                           "label_smoothing": _gt("label_smoothing", loss)})
            elif loss == "bce":
                hp.update({"pos_weight": _gt("pos_weight", loss),
                           "label_smoothing": _gt("label_smoothing", loss)})
            elif loss == "contrastive":
                hp.update({"margin": _gt("margin_contrastive", loss, _gt("margin", loss)),
                           "lr_contrastive": _gt("lr_contrastive", loss)})
            elif loss == "triplet":
                hp.update({"margin": _gt("margin_triplet", loss, _gt("margin", loss))})
            # Filtrés par modèle
            if self._model_name == "char_phonetic":
                hp["phonetic_ratio"] = _gt("phonetic_ratio", loss)
            if self._model_name in ("tfidf", "char_cnn"):
                hp["temperature_init"] = _gt("temperature_init", loss)
            if self._model_name in ("rnn_attention", "char_transformer", "ngram_rnn"):
                hp["num_layers"] = _gt("num_layers", loss)
            if self._model_name in ("rnn_attention", "char_transformer"):
                hp["num_heads"] = _gt("num_heads", loss)
            if self._model_name == "char_bilstm":
                hp["rdrop_alpha"] = _gt("rdrop_alpha", loss)
                hp["gradient_accumulation"] = _gt("gradient_accumulation", loss)
            # Nettoyage : retire les None pour ne garder que l'applicable
            block[loss] = {k: v for k, v in hp.items() if v is not None}
        return block

    def print_loss_summary(self, loss_name: str, metrics: dict) -> None:
        """Tableau structuré fin de chaque loss. (E6/E20) — [S20] table + interprétation"""
        comp   = float(metrics.get("composite", 0) or 0)
        auc    = float(metrics.get("auc",       0) or 0)
        f1     = float(metrics.get("f1",        0) or 0)
        recall = float(metrics.get("recall",    0) or 0)
        prec   = float(metrics.get("precision", 0) or 0)
        acc    = float(metrics.get("accuracy",  0) or 0)
        gap    = float(metrics.get("gap",       0) or 0)
        stat   = str(metrics.get("status", "N/A") or "N/A")
        best   = metrics.get("best_epoch", "N/A")
        tp     = metrics.get("tp", "?")
        tn     = metrics.get("tn", "?")
        fp     = metrics.get("fp", "?")
        fn     = metrics.get("fn", "?")
        n_pos  = metrics.get("n_pos", "?")
        n_neg  = metrics.get("n_neg", "?")
        n_near = int(metrics.get("n_near_miss", 0) or 0)
        near_r = metrics.get("near_miss_range", "")
        speed  = metrics.get("convergence_speed", "")
        delta  = metrics.get("delta_generalization")
        thr      = metrics.get("threshold", "?")
        best_thr = metrics.get("best_threshold_info")
        score_gap = metrics.get("score_gap")
        max_ep    = metrics.get("max_epochs")

        # Decision
        if comp >= 0.85:
            decision = "DEPLOY ✅"
        elif comp >= 0.75:
            decision = "REVIEW ⚠"
        else:
            decision = "REJECT ❌"

        # Gap explication
        if gap < 0:
            gap_exp = "test>train (dataset petit)"
        elif gap > 0.10:
            gap_exp = "⚠ OVERFIT train>>val"
        else:
            gap_exp = "✓ équilibre train/val"

        # Auto-interprétation
        interp = self._interpret_metrics(comp, prec, recall, f1, gap, stat, best_thr, thr)

        # ── Table métriques ────────────────────────────────────────────────
        title = (f"  RÉSULTATS TEST ─ {loss_name.upper()} │ "
                 f"{self._model_name} │ {self._dataset} │ {self._mode}")
        t_top  = "  ┌───────────┬──────────┬──────────┬──────────┬───────────┬──────────┬────────────┐"
        t_hd   = "  │ Composite │   AUC    │    F1    │  Recall  │ Precision │ Accuracy │   Status   │"
        t_sep  = "  ├───────────┼──────────┼──────────┼──────────┼───────────┼──────────┼────────────┤"
        t_data = (f"  │{comp:>11.4f}│{auc:>10.4f}│{f1:>10.4f}│{recall:>10.4f}"
                  f"│{prec:>11.4f}│{acc:>10.4f}│{stat:^12}│")
        t_bot  = "  └───────────┴──────────┴──────────┴──────────┴───────────┴──────────┴────────────┘"
        formula = (f"  Composite = 0.40×AUC({auc:.4f}) + 0.40×F1({f1:.4f}) "
                   f"+ 0.20×Recall({recall:.4f})  =  {comp:.4f}")
        confusion = f"  TP={tp}  TN={tn}  FP={fp}  FN={fn}  │  pos={n_pos}  neg={n_neg}"
        gap_line  = f"  Gap={gap:.4f} ({gap_exp})  │  Best epoch={best}  │  Conv.={speed}"
        thr_line  = (f"  Seuil utilisé={thr}"
                     + (f"  │  Seuil optimal post-hoc={best_thr}"
                        f"{'  ⚠ désalignement — ajuster threshold' if best_thr is not None and abs(float(best_thr) - float(thr)) > 0.05 else ''}"
                        if best_thr is not None else ""))
        # Score gap + efficiency
        sgap_str = ""
        if score_gap is not None:
            sgap_hint = ("✓ séparé" if score_gap >= 0.20
                         else ("faible" if score_gap >= 0.10 else "⚠ quasi-confondu"))
            sgap_str = f"  Score gap (pos−neg) = {score_gap:.4f}  [{sgap_hint}]"
        eff_str = ""
        if best is not None and best != "N/A" and max_ep:
            try:
                eff = round(int(best) / int(max_ep) * 100, 1)
                eff_str = f"  Efficacité entraînement : epoch★={best}/{max_ep} ({eff}%)"
            except (ValueError, TypeError):
                pass
        dec_line  = f"  Décision : {decision}   │   Interprétation : {interp}"

        if _COLORAMA:
            cc = Fore.GREEN if comp >= 0.85 else (Fore.YELLOW if comp >= 0.75 else Fore.RED)
            sc = Fore.GREEN if stat == "GOOD" else (Fore.RED if stat in ("COLLAPSE", "OVERFIT") else Fore.YELLOW)
            gc = Fore.GREEN if abs(gap) < 0.10 else Fore.YELLOW
            self._tee(Fore.CYAN + f"\n{title}")
            self._tee(Fore.WHITE + t_top)
            self._tee(Fore.WHITE + t_hd)
            self._tee(Fore.WHITE + t_sep)
            self._tee(cc + t_data + Style.RESET_ALL)
            self._tee(Fore.WHITE + t_bot)
            self._tee(Fore.WHITE + formula)
            self._tee(Fore.WHITE + confusion)
            self._tee(gc + gap_line + Style.RESET_ALL)
            if sgap_str:
                sgc = Fore.GREEN if score_gap >= 0.20 else (Fore.YELLOW if score_gap >= 0.10 else Fore.RED)
                self._tee(sgc + sgap_str + Style.RESET_ALL)
            if eff_str:
                self._tee(Fore.WHITE + eff_str + Style.RESET_ALL)
            if best_thr is not None:
                thr_c = Fore.YELLOW if abs(float(best_thr) - float(thr)) > 0.05 else Fore.WHITE
                self._tee(thr_c + thr_line + Style.RESET_ALL)
            if n_near > 0:
                self._tee(Fore.YELLOW + f"  Near-misses={n_near}  {near_r}  ← zone critique [0.75,0.85]" + Style.RESET_ALL)
            if delta is not None:
                dc = Fore.GREEN if delta >= -0.05 else (Fore.YELLOW if delta >= -0.15 else Fore.RED)
                dv = "EXCELLENT" if delta >= -0.05 else ("ACCEPTABLE" if delta >= -0.15 else "SURAPPRENTISSAGE")
                self._tee(dc + f"  Delta MIT L2 : {delta:+.4f}  → {dv}" + Style.RESET_ALL)
            self._tee(cc + dec_line + Style.RESET_ALL)
        else:
            self._tee(f"\n{title}")
            self._tee(t_top); self._tee(t_hd); self._tee(t_sep); self._tee(t_data); self._tee(t_bot)
            self._tee(formula)
            self._tee(confusion)
            self._tee(gap_line)
            if sgap_str:
                self._tee(sgap_str)
            if eff_str:
                self._tee(eff_str)
            if best_thr is not None:
                self._tee(thr_line)
            if n_near > 0:
                self._tee(f"  Near-misses={n_near}  {near_r}")
            if delta is not None:
                dv = "EXCELLENT" if delta >= -0.05 else ("ACCEPTABLE" if delta >= -0.15 else "SURAPPRENTISSAGE")
                self._tee(f"  Delta MIT L2 : {delta:+.4f}  → {dv}")
            self._tee(dec_line)

        self._logger.info(
            f"SUMMARY {loss_name}: composite={comp:.4f} [{decision}] | "
            f"auc={auc:.4f} f1={f1:.4f} recall={recall:.4f} prec={prec:.4f} acc={acc:.4f} | "
            f"TP={tp} FP={fp} FN={fn} | gap={gap:.4f} ({gap_exp}) | "
            f"status={stat} best_epoch={best} best_thr={best_thr}"
        )

    def print_all_losses_summary(self) -> None:
        """
        Tableau comparatif des 4 losses après un run complet. [S20]
        Appelé par end_parent_run() — bilan final un seul coup d'œil.
        """
        if not self._all_results:
            return
        losses = [l for l in _VALID_LOSSES if l in self._all_results]
        if not losses:
            return

        best_loss = max(losses, key=lambda l: self._all_results[l].get("composite", 0))

        title = (f"BILAN {len(losses)} LOSSES ─ {self._model_name} │ "
                 f"{self._dataset} │ {self._mode}")

        # Table principale : métriques par loss
        t_top  = ("  ┌──────────────┬───────────┬──────────┬──────────┬──────────"
                  "┬───────────┬──────────┬──────────┬─────────┬────────────┐")
        t_hd   = ("  │    Loss      │ Composite │   AUC    │    F1    │  Recall  "
                  "│ Precision │ Accuracy │   Gap    │  FP/FN  │  Decision  │")
        t_sep  = ("  ├──────────────┼───────────┼──────────┼──────────┼──────────"
                  "┼───────────┼──────────┼──────────┼─────────┼────────────┤")
        t_bot  = ("  └──────────────┴───────────┴──────────┴──────────┴──────────"
                  "┴───────────┴──────────┴──────────┴─────────┴────────────┘")

        rows = []
        for loss in losses:
            m     = self._all_results[loss]
            comp  = float(m.get("composite", 0) or 0)
            auc   = float(m.get("auc",       0) or 0)
            f1    = float(m.get("f1",        0) or 0)
            rec   = float(m.get("recall",    0) or 0)
            prec  = float(m.get("precision", 0) or 0)
            acc   = float(m.get("accuracy",  0) or 0)
            gap   = float(m.get("gap",       0) or 0)
            stat  = str(m.get("status", "N/A") or "N/A")
            fp    = m.get("fp", "?")
            fn    = m.get("fn", "?")
            bep   = m.get("best_epoch", "?")
            bthr  = m.get("best_threshold_info")
            thr   = m.get("threshold", "?")
            star  = "★" if loss == best_loss else " "
            dec   = "DEPLOY" if comp >= 0.85 else ("REVIEW" if comp >= 0.75 else "REJECT")
            interp = self._interpret_metrics(comp, prec, rec, f1, gap, stat, bthr, thr)
            rows.append((loss, star, comp, auc, f1, rec, prec, acc, gap, stat,
                         fp, fn, bep, bthr, thr, dec, interp))

        if _COLORAMA:
            self._tee(Fore.CYAN + Style.BRIGHT + f"\n  ╔══{'═'*74}╗")
            self._tee(f"  ║  {title:<74}║")
            self._tee(f"  ╚══{'═'*74}╝" + Style.RESET_ALL)
            self._tee(Fore.WHITE + t_top)
            self._tee(Fore.WHITE + t_hd)
            self._tee(Fore.WHITE + t_sep)
            for (loss, star, comp, auc, f1, rec, prec, acc, gap, stat,
                 fp, fn, bep, bthr, thr, dec, interp) in rows:
                cc = Fore.GREEN if comp >= 0.85 else (Fore.YELLOW if comp >= 0.75 else Fore.RED)
                fpfn = f"{fp}/{fn}"
                ls   = f"{loss}{star}"
                row  = (f"  │{ls:<14}│{comp:>11.4f}│{auc:>10.4f}│{f1:>10.4f}│{rec:>10.4f}"
                        f"│{prec:>11.4f}│{acc:>10.4f}│{gap:>10.4f}│{fpfn:>9}│{dec:^12}│")
                self._tee(cc + row + Style.RESET_ALL)
            self._tee(Fore.WHITE + t_bot)
            # Section interprétation par loss
            self._tee(Fore.WHITE + "\n  Interprétation par loss :")
            for (loss, star, comp, auc, f1, rec, prec, acc, gap, stat,
                 fp, fn, bep, bthr, thr, dec, interp) in rows:
                sc  = Fore.GREEN if stat == "GOOD" else (Fore.RED if stat in ("COLLAPSE", "OVERFIT") else Fore.YELLOW)
                thr_hint = (f"  [seuil opt={bthr} vs {thr}{'⚠' if bthr is not None and abs(float(bthr)-float(thr)) > 0.05 else ''}]"
                            if bthr is not None else "")
                self._tee(sc + f"  {loss+star:<13} stat={stat:<12} epoch★={str(bep):<5}{thr_hint}  {interp}" + Style.RESET_ALL)
        else:
            self._tee(f"\n  {title}")
            self._tee(t_top); self._tee(t_hd); self._tee(t_sep)
            for (loss, star, comp, auc, f1, rec, prec, acc, gap, stat,
                 fp, fn, bep, bthr, thr, dec, interp) in rows:
                fpfn = f"{fp}/{fn}"
                ls   = f"{loss}{star}"
                self._tee(f"  │{ls:<14}│{comp:>11.4f}│{auc:>10.4f}│{f1:>10.4f}│{rec:>10.4f}"
                          f"│{prec:>11.4f}│{acc:>10.4f}│{gap:>10.4f}│{fpfn:>9}│{dec:^12}│")
            self._tee(t_bot)
            self._tee("\n  Interprétation par loss :")
            for (loss, star, comp, auc, f1, rec, prec, acc, gap, stat,
                 fp, fn, bep, bthr, thr, dec, interp) in rows:
                thr_hint = (f" [opt={bthr} vs {thr}]" if bthr is not None else "")
                self._tee(f"  {loss+star:<13} {stat:<12} epoch={str(bep):<5}{thr_hint}  {interp}")

        # [S20] Bilan normal vs tuned côte à côte si l'autre mode existe
        other_mode = "tuned" if self._mode == "normal" else "normal"
        other_report = self._results_dir.parent / other_mode / "run_report.json"
        if other_report.exists():
            try:
                with open(other_report, encoding="utf-8") as _f:
                    _other = json.load(_f)
                other_losses = _other.get("losses", {})
                ct_top  = ("  ┌──────────────┬────────────────────┬────────────────────┬──────────┐")
                ct_hd   = (f"  │    Loss      │     {self._mode:<18}│     {other_mode:<18}│  Delta   │")
                ct_sep  = ("  ├──────────────┼────────────────────┼────────────────────┼──────────┤")
                ct_bot  = ("  └──────────────┴────────────────────┴────────────────────┴──────────┘")
                if _COLORAMA:
                    self._tee(Fore.CYAN + f"\n  Comparaison {self._mode} vs {other_mode} :")
                    self._tee(Fore.WHITE + ct_top); self._tee(Fore.WHITE + ct_hd); self._tee(Fore.WHITE + ct_sep)
                    for loss in losses:
                        cur  = self._all_results[loss].get("composite", 0) or 0
                        oth  = other_losses.get(loss, {}).get("composite", 0) or 0
                        dlt  = cur - oth
                        dc   = Fore.GREEN if dlt >= 0 else Fore.RED
                        self._tee(Fore.WHITE + f"  │{loss:<14}│" + f"{cur:>20.4f}│" + f"{oth:>20.4f}│"
                                  + dc + f"{dlt:>+10.4f}" + Fore.WHITE + "│" + Style.RESET_ALL)
                    self._tee(Fore.WHITE + ct_bot)
                else:
                    self._tee(f"\n  Comparaison {self._mode} vs {other_mode} :")
                    self._tee(ct_top); self._tee(ct_hd); self._tee(ct_sep)
                    for loss in losses:
                        cur = self._all_results[loss].get("composite", 0) or 0
                        oth = other_losses.get(loss, {}).get("composite", 0) or 0
                        self._tee(f"  │{loss:<14}│{cur:>20.4f}│{oth:>20.4f}│{cur-oth:>+10.4f}│")
                    self._tee(ct_bot)
            except Exception:
                pass

        self._logger.info(
            f"BILAN {self._model_name}|{self._dataset}|{self._mode} → "
            + " | ".join(f"{r[0]}={r[2]:.4f}[{r[15]}]" for r in rows)
            + f" | best={best_loss}"
        )

        # E24 — sauvegarde plain-text dans bilan_4losses.log
        self._save_bilan_log(rows, best_loss)


    # ── Utils ──────────────────────────────────────────────────────────────────

    def _interpret_metrics(
        self,
        comp: float,
        prec: float,
        recall: float,
        f1: float,
        gap: float,
        stat: str,
        best_thr=None,
        thr_used=None,
    ) -> str:
        """
        Interprétation automatique des métriques pour diagnostic rapide. [S20]
        Retourne une chaîne courte lisible en un coup d'œil.
        """
        parts = []
        # Statut structurel
        if stat == "OVERFIT":
            parts.append("OVERFIT → ↑dropout/wd/scheduler")
        elif stat == "COLLAPSE":
            parts.append("COLLAPSE → vérifier temp/clip/NaN")
        elif stat == "UNDERFIT":
            parts.append("UNDERFIT → ↑epochs/lr/capacité")

        # Équilibre precision/recall
        if recall >= 0.95 and prec < 0.65:
            parts.append(f"sur-prédit positifs (Prec={prec:.2f}) → ↑threshold")
        elif prec >= 0.95 and recall < 0.65:
            parts.append(f"sous-prédit positifs (Rec={recall:.2f}) → ↓threshold")
        elif abs(prec - recall) < 0.06 and f1 >= 0.75:
            parts.append(f"Prec≈Recall ({prec:.2f}≈{recall:.2f}) équilibré ✓")

        # Seuil mal calibré
        if best_thr is not None and thr_used is not None:
            try:
                delta_thr = abs(float(best_thr) - float(thr_used))
                if delta_thr > 0.10:
                    parts.append(f"seuil désaligné (opt={best_thr} vs actuel={thr_used})")
            except (TypeError, ValueError):
                pass

        # Qualité globale (fallback si rien de spécifique)
        if not parts:
            if comp >= 0.92:
                parts.append("excellent — prêt à déployer")
            elif comp >= 0.85:
                parts.append("bon résultat")
            elif comp >= 0.75:
                parts.append("résultat moyen — ajustements conseillés")
            else:
                parts.append("résultat insuffisant — revoir architecture/hyperparams")

        return "  │  ".join(parts)

    def _build_improvement_hint(self, metrics: dict, loss_name: str) -> str:
        """
        P17b — "QUOI AMÉLIORER" : action concrète + ancrage MIT, dérivée du
        statut + score_gap + gap + drift C8. Réinjectable en YAML.
        """
        status    = str(metrics.get("status", "GOOD") or "GOOD")
        score_gap = metrics.get("score_gap")
        gap       = metrics.get("gap")
        best_thr  = metrics.get("best_threshold_info")
        thr       = metrics.get("threshold")
        c8        = metrics.get("c8_needed", False)
        ci_status = metrics.get("ci_status")
        lines = []

        if status == "UNDERFIT":
            lines.append(f"  • UNDERFIT → lr ↓ (ex: 1e-3→3e-4) · warmup_epochs ↑ · epochs_{loss_name} ↑   [MIT L1]")
        elif status == "OVERFIT":
            lines.append("  • OVERFIT → dropout ↑ · weight_decay ↑ · scheduler cosine   [MIT L1]")
        elif status == "COLLAPSE":
            lines.append(f"  • COLLAPSE → margin ↑ · HNM on · lr_{loss_name} ↓ · vérifier temperature/NaN   [MIT L2]")

        if score_gap is not None and score_gap < 0.10 and status != "COLLAPSE":
            lines.append(f"  • Séparation faible (score_gap={score_gap:.3f}) → margin ↑ / HNM   [MIT L2]")

        if c8 and best_thr is not None:
            lines.append(f"  • Drift seuil C8 → threshold_{loss_name}: {thr} → {best_thr} (BTI empirique)   [MIT L1]")

        if ci_status == "SUSPECT":
            lines.append("  • CI large → lancer K-fold (menu [6]) pour resserrer l'incertitude   [ROBUST-B]")

        if not lines:
            lines.append("  • Aucune action — résultat sain. Prochaine étape : tuned [5] pour affiner.")
        return "\n".join(lines)

    def _compute_decision(self, best_comp: float, statuses: dict) -> str:  # noqa: ARG002
        """Décision finale basée sur composite + statuts."""
        if best_comp >= 0.85:
            return "DEPLOY"
        if best_comp >= 0.75:
            return "REVIEW"
        return "REJECT"

    # ── E24 — Bilan 4 losses plain-text ───────────────────────────────────────

    def _save_bilan_log(self, rows: list, best_loss: str) -> None:
        """
        Sauvegarde le bilan 4 losses en plain text dans bilan_4losses.log. [E24]
        Path : results/{device}/{ds}/{model}/{mode}/bilan_4losses.log
        Contenu : table métriques + interprétation + résumé DONE.
        """
        path = self._results_dir / "bilan_4losses.log"
        now  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        n    = len(rows)

        best_comp = max((r[2] for r in rows), default=0.0)
        decision  = self._compute_decision(best_comp, {})

        lines = []
        lines.append(f"# BILAN {n} LOSSES — {self._model_name} | {self._dataset} | {self._mode}")
        lines.append(f"# Généré : {now}")
        lines.append("")

        # Cadre titre
        title = f"BILAN {n} LOSSES ─ {self._model_name} │ {self._dataset} │ {self._mode}"
        w = max(len(title) + 4, 76)
        lines.append("╔" + "═" * w + "╗")
        lines.append(f"║  {title:<{w - 2}}║")
        lines.append("╚" + "═" * w + "╝")
        lines.append("")

        # Table métriques
        lines.append("  ┌──────────────┬───────────┬──────────┬──────────┬──────────"
                      "┬───────────┬──────────┬──────────┬─────────┬────────────┐")
        lines.append("  │    Loss      │ Composite │   AUC    │    F1    │  Recall  "
                      "│ Precision │ Accuracy │   Gap    │  FP/FN  │  Decision  │")
        lines.append("  ├──────────────┼───────────┼──────────┼──────────┼──────────"
                      "┼───────────┼──────────┼──────────┼─────────┼────────────┤")
        for (loss, star, comp, auc, f1, rec, prec, acc, gap, stat,
             fp, fn, bep, bthr, thr, dec, interp) in rows:
            fpfn = f"{fp}/{fn}"
            ls   = f"{loss}{star}"
            lines.append(
                f"  │{ls:<14}│{comp:>11.4f}│{auc:>10.4f}│{f1:>10.4f}│{rec:>10.4f}"
                f"│{prec:>11.4f}│{acc:>10.4f}│{gap:>10.4f}│{fpfn:>9}│{dec:^12}│"
            )
        lines.append("  └──────────────┴───────────┴──────────┴──────────┴──────────"
                      "┴───────────┴──────────┴──────────┴─────────┴────────────┘")
        lines.append("")

        # Section interprétation
        lines.append("  Interprétation par loss :")
        for (loss, star, comp, auc, f1, rec, prec, acc, gap, stat,
             fp, fn, bep, bthr, thr, dec, interp) in rows:
            thr_hint = ""
            if bthr is not None:
                warn = "⚠" if abs(float(bthr) - float(thr)) > 0.05 else ""
                thr_hint = f"  [seuil opt={bthr} vs {thr}{warn}]"
            lines.append(
                f"  {(loss + star):<13} stat={stat:<12} epoch★={str(bep):<5}"
                f"{thr_hint}  {interp}"
            )
        lines.append("")

        # Résumé DONE
        lines.append("=" * 64)
        lines.append(f"  ✅ DONE — {self._model_name} | {self._dataset} | {self._mode}")
        lines.append(f"  Best loss    : {best_loss}  composite={best_comp:.4f}")
        lines.append(f"  Decision     : {decision}")
        lines.append("=" * 64)

        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            self.info(f"bilan_4losses.log sauvegardé → {path}")
        except Exception as exc:
            self.warning(f"_save_bilan_log() échoué : {exc}")

    # ── E25 — Dataset results cumulatif ───────────────────────────────────────

    _DS_TARGETS = {
        "restaurants":   0.82,
        "amazon_google": 0.75,
        "dblp_acm":      0.70,
    }

    def _append_dataset_results(
        self,
        results:   dict,
        decision:  str,
        best_loss: str,
        best_comp: float,
    ) -> None:
        """
        Ajoute une entrée détaillée dans dataset_results.log au niveau dataset. [E25]
        Path  : results/{device}/{ds}/dataset_results.log  (append)
        Format : 1 bloc par modèle×mode — composite/AUC/F1/Recall/Prec/Acc/Gap/FP-FN
                 + epoch★ + convergence + seuil + interprétation par loss.
        """
        # results/{device}/{ds}/dataset_results.log
        ds_dir = self._results_dir.parent.parent
        path   = ds_dir / "dataset_results.log"
        now    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        target = self._DS_TARGETS.get(self._dataset, 0.75)

        lines = []
        lines.append("")
        lines.append("━" * 80)
        lines.append(
            f"  {self._model_name.upper():<22} │ {self._dataset.upper():<16}"
            f"│ {self._mode.upper():<8} │ {now}"
        )
        delta_str = f"{best_comp - target:+.4f}" if target else ""
        lines.append(
            f"  Decision : {decision:<8}  Best : {best_loss:<12}"
            f"  Composite={best_comp:.4f}  Cible={target:.2f}  Δ={delta_str}"
        )
        lines.append("  " + "─" * 76)

        # En-tête table
        lines.append(
            f"  {'Loss':<14} {'Composite':>10} {'AUC':>8} {'F1':>8}"
            f" {'Recall':>8} {'Precision':>10} {'Accuracy':>10} {'Gap':>8} {'FP/FN':>7}  Status"
        )
        lines.append(
            f"  {'─'*14} {'─'*10} {'─'*8} {'─'*8}"
            f" {'─'*8} {'─'*10} {'─'*10} {'─'*8} {'─'*7}  {'─'*8}"
        )

        for loss in ("bce", "focal", "contrastive", "triplet"):
            if loss not in results:
                continue
            m     = results[loss]
            comp  = float(m.get("composite", 0) or 0)
            auc   = float(m.get("auc",       0) or 0)
            f1    = float(m.get("f1",        0) or 0)
            rec   = float(m.get("recall",    0) or 0)
            prec  = float(m.get("precision", 0) or 0)
            acc   = float(m.get("accuracy",  0) or 0)
            gap   = float(m.get("gap",       0) or 0)
            stat  = str(m.get("status",  "N/A") or "N/A")
            fp    = m.get("fp", "?")
            fn    = m.get("fn", "?")
            bep   = m.get("best_epoch", "?")
            bthr  = m.get("best_threshold_info")
            thr   = m.get("threshold", "?")
            conv  = m.get("convergence_speed", "?")
            star  = "★" if loss == best_loss else " "
            mark  = "✓" if comp >= target else " "
            fpfn  = f"{fp}/{fn}"
            interp = self._interpret_metrics(comp, prec, rec, f1, gap, stat, bthr, thr)

            lines.append(
                f"  {(star + loss):<14} {comp:>10.4f} {auc:>8.4f} {f1:>8.4f}"
                f" {rec:>8.4f} {prec:>10.4f} {acc:>10.4f} {gap:>8.4f} {fpfn:>7}  {stat}{mark}"
            )
            thr_hint = ""
            if bthr is not None:
                warn = " ⚠" if abs(float(bthr) - float(thr)) > 0.05 else ""
                thr_hint = f"  seuil opt={bthr} vs {thr}{warn}"
            lines.append(
                f"  {'':14}   epoch★={bep}  conv={conv}{thr_hint}"
            )
            lines.append(f"  {'':14}   ↳ {interp}")
            lines.append("")

        lines.append("━" * 80)

        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            self.info(f"dataset_results.log mis à jour → {path}")
        except Exception as exc:
            self.warning(f"_append_dataset_results() échoué : {exc}")

    def get_params(self) -> dict:
        """
        Retourne les 5 clés tracker pour le parent run.
        [C4] : clés exactes définies explicitement
        """
        return {
            "tracker_tracking_uri":   self._tracking_uri,
            "tracker_experiment":     self._experiment_name,
            "tracker_model_name":     self._model_name,
            "tracker_dataset":        self._dataset,
            "tracker_mlflow_version": mlflow.__version__,
        }

    def get_run_id(self) -> Optional[str]:
        """Retourne le parent run_id courant (None si pas démarré)."""
        return self._parent_run_id

    def __repr__(self) -> str:
        return (
            f"Tracker(dataset='{self._dataset}', "
            f"model='{self._model_name}', "
            f"experiment='{self._experiment_name}', "
            f"parent_active={self._parent_run_id is not None})"
        )


    # ==========================================================================
    # SECTION 8 — PROGRESS BARS (E13/E14/E15)
    # ==========================================================================

    def log_epoch_progress(
        self,
        epoch: int,
        epoch_max: int,
        elapsed: float,
        metrics: dict,
        is_best: bool = False,
    ) -> None:
        """
        Affiche 1 ligne overwrite \\r — barre epoch + ETA.
        Console UNIQUEMENT — rien dans les fichiers log. (E13)
        MIT L1 — Overfitting : gap visible en temps réel.
        """
        bar  = self._format_bar(epoch, epoch_max)
        pct  = int(epoch / epoch_max * 100)
        eta  = self._compute_eta(elapsed, epoch, epoch_max)
        best = " ★" if is_best else "  "
        gap  = metrics.get("gap", 0) or 0
        comp = metrics.get("composite_val", 0) or metrics.get("composite", 0) or 0
        stat = metrics.get("status", "")
        # [S8] détails supplémentaires : AUC + recall + f1 + precision + accuracy
        auc  = metrics.get("auc", 0) or 0
        rec  = metrics.get("recall", 0) or 0
        f1   = metrics.get("f1", 0) or 0
        prec = metrics.get("precision", 0) or 0
        acc  = metrics.get("accuracy", 0) or 0

        # [S8] Détection calibration metric learning : AUC ↑ mais seuil pas encore atteint
        _is_calibrating = (auc > 0.90 and f1 == 0.0 and
                           self._current_loss in ("contrastive", "triplet"))
        _hint = "  ⚡calibration" if _is_calibrating else ""

        if _COLORAMA:
            gap_c  = Fore.GREEN if gap < 0.10 else Fore.YELLOW
            auc_c  = Fore.GREEN if auc >= 0.85 else Fore.YELLOW
            rec_c  = Fore.GREEN if rec >= 0.70 else Fore.YELLOW
            hint_c = Fore.MAGENTA if _is_calibrating else ""
            line = (
                Fore.CYAN
                + f"  [{self._current_loss} {self._loss_index}/{self._total_losses}]"
                + f"  E{epoch:>3}/{epoch_max}{best}"
                + f"  {bar} {pct:>3}%"
                + f"  comp={comp:.4f}"
                + auc_c + f"  auc={auc:.4f}" + Fore.CYAN
                + rec_c + f"  rec={rec:.4f}" + Fore.CYAN
                + f"  f1={f1:.4f}"
                + f"  prec={prec:.4f}"
                + f"  acc={acc:.4f}"
                + gap_c + f"  gap={gap:.4f} {stat}"
                + hint_c + _hint
                + Fore.WHITE
                + f"  Elapsed:{self._format_time(elapsed)}"
                + f"  ETA:{self._format_time(eta)}"
                + Style.RESET_ALL
            )
            self._tee(line, end="\r", flush=True)
            if epoch == epoch_max or is_best:
                self._tee()
        else:
            if epoch % 10 == 0 or is_best:
                self._tee(
                    f"  [{self._current_loss}] E{epoch}/{epoch_max} "
                    f"{pct}% comp={comp:.4f} auc={auc:.4f} rec={rec:.4f} f1={f1:.4f} "
                    f"prec={prec:.4f} acc={acc:.4f} "
                    f"gap={gap:.4f} {stat}{_hint} "
                    f"Elapsed:{self._format_time(elapsed)} ETA:{self._format_time(eta)}"
                )

    def log_batch_progress(
        self,
        batch: int,
        batch_max: int,
        epoch: int,
        epoch_max: int,
        loss_val: float,
        elapsed_batch: float,
    ) -> None:
        """
        Affiche 1 ligne overwrite \\r — barre batch dans l'epoch.
        Console UNIQUEMENT — rien dans les fichiers log. (E14)
        MIT L1 — Mini-batch SGD : progression visible par batch.
        """
        bar = self._format_bar(batch, batch_max)
        pct = int(batch / batch_max * 100)
        eta = self._compute_eta(elapsed_batch, batch, batch_max)

        if _COLORAMA:
            line = (
                Fore.WHITE
                + f"  Epoch {epoch:>3}/{epoch_max}"
                + f"  Batch [{batch:>4}/{batch_max}]"
                + f"  {bar} {pct:>3}%"
                + f"  loss={loss_val:.4f}"
                + f"  ETA:{self._format_time(eta)}"
                + Style.RESET_ALL
            )
            self._tee(line, end="\r", flush=True)
            if batch == batch_max:
                self._tee()
        else:
            if batch == batch_max:
                self._tee(
                    f"  Epoch {epoch}/{epoch_max} Batch {batch}/{batch_max} "
                    f"loss={loss_val:.4f}"
                )

    def start_optuna(
        self,
        strategy: str,
        n_trials: int,
        timeout: int,
        search_space: dict,
    ) -> None:
        """
        Affiche header Optuna + espace de recherche. (E15)
        MIT L1 — Hyperparameter Search : espace exploré visible.
        """
        self._optuna_start      = time.time()
        self._optuna_trials_log = []

        if _COLORAMA:
            self._tee(Fore.MAGENTA + Style.BRIGHT + "\n" + _SEP_THICK)
            self._tee(f"  🔍 OPTUNA — {self._model_name} | {strategy} | {n_trials} trials | timeout={timeout}s")
            self._tee(f"  Espace de recherche :")
            for param, bounds in search_space.items():
                self._tee(f"    {param:<14}: {bounds}")
            self._tee(f"  Démarré : {datetime.now().strftime('%H:%M:%S')}")
            self._tee(_SEP_THICK + Style.RESET_ALL)
        else:
            self._tee(f"\nOPTUNA — {self._model_name} | {strategy} | {n_trials} trials")
            for param, bounds in search_space.items():
                self._tee(f"  {param}: {bounds}")

        self._logger.info(
            f"OPTUNA START {self._model_name}|{strategy} "
            f"n_trials={n_trials} timeout={timeout}s"
        )

    def log_trial_progress(
        self,
        trial_n: int,
        n_trials: int,
        metrics: dict,
        params: dict,
        is_best: bool,
        elapsed: float,
        best_so_far: float,
    ) -> None:
        """
        Barre overwrite \\r pendant le trial.
        Summary fixe (box si best, ligne sinon) après chaque trial. (E15)
        MIT L1 — Reproductibilité : chaque trial tracé.
        """
        bar = self._format_bar(trial_n, n_trials)
        pct = int(trial_n / n_trials * 100)
        eta = self._compute_eta(elapsed, trial_n, n_trials)

        if _COLORAMA:
            line = (
                Fore.MAGENTA
                + f"  Trial [{trial_n:>3}/{n_trials}]"
                + f"  {bar} {pct:>3}%"
                + f"  best={best_so_far:.4f}"
                + f"  current={metrics.get('composite', 0):.4f}"
                + f"  Elapsed:{self._format_time(elapsed)}"
                + f"  ETA:{self._format_time(eta)}"
                + Style.RESET_ALL
            )
            self._tee(line, end="\r", flush=True)
            self._tee()

        comp      = metrics.get("composite", 0)
        auc       = metrics.get("auc", 0)
        f1        = metrics.get("f1", 0)
        precision = metrics.get("precision", 0)
        gap       = metrics.get("gap", 0)
        status    = metrics.get("status", "N/A")
        lr        = params.get("lr", 0)
        hd        = params.get("hidden_dim", 0)
        dr        = params.get("dropout", 0)
        bs        = params.get("batch_size", 0)

        if is_best:
            if _COLORAMA:
                self._tee(Fore.GREEN + Style.BRIGHT
                      + f"  ┌─ Trial {trial_n:>3} ── ★ NEW BEST ─────────────────────────────┐")
                self._tee(f"  │  composite={comp:.4f}  auc={auc:.4f}  f1={f1:.4f}  precision={precision:.4f}  │")
                self._tee(f"  │  lr={lr:.5f}  hidden_dim={hd}  dropout={dr:.2f}  batch={bs}      │")
                self._tee(f"  │  Status: {status:<8}  gap={gap:.4f}                              │")
                self._tee("  └─────────────────────────────────────────────────────────────┘"
                      + Style.RESET_ALL)
            else:
                self._tee(f"  ★ Trial {trial_n} NEW BEST composite={comp:.4f} "
                      f"lr={lr:.5f} hidden={hd} drop={dr:.2f} batch={bs}")
        else:
            if _COLORAMA:
                self._tee(
                    Fore.WHITE
                    + f"  ── Trial {trial_n:>3}  composite={comp:.4f}  "
                    + f"lr={lr:.5f}  hidden={hd}  drop={dr:.2f}  batch={bs}  "
                    + f"gap={gap:.4f}  {status}  (best={best_so_far:.4f})"
                    + Style.RESET_ALL
                )
            else:
                self._tee(f"  Trial {trial_n} composite={comp:.4f} "
                      f"lr={lr:.5f} hidden={hd} (best={best_so_far:.4f})")

        self._optuna_trials_log.append({
            "trial_n":   trial_n,
            "is_best":   is_best,
            "composite": comp,
            "auc":       auc,
            "f1":        f1,
            "precision": precision,
            "gap":       gap,
            "status":    status,
            "params":    params,
        })
        self._logger.info(
            f"Trial {trial_n}/{n_trials} composite={comp:.4f} "
            f"best={best_so_far:.4f} {'★ BEST' if is_best else ''}"
        )

    def end_optuna(
        self,
        best_trial: dict,
        importance: Optional[dict],
        strategy: str,
        n_pruned: int = 0,
    ) -> None:
        """
        Affiche summary complet Optuna : best + Top 5 + fANOVA.
        Sauvegarde optuna_{strategy}.json. (E15)
        MIT L2 — Généralisation : best params validés sur val uniquement.
        """
        elapsed  = time.time() - self._optuna_start if self._optuna_start else 0.0
        n_trials = len(self._optuna_trials_log)

        top5 = sorted(
            self._optuna_trials_log,
            key=lambda t: t["composite"],
            reverse=True
        )[:5]

        worst = min(
            self._optuna_trials_log,
            key=lambda t: t["composite"],
            default=None
        )

        best_params = best_trial.get("params", {})
        best_comp   = best_trial.get("composite", 0)
        best_n      = best_trial.get("trial_n", "?")

        if _COLORAMA:
            M = Fore.MAGENTA
            G = Fore.GREEN
            W = Fore.WHITE
            R = Style.RESET_ALL
            B = Style.BRIGHT
            Y = Fore.YELLOW

            self._tee(M + B + "\n" + _SEP_THICK)
            self._tee(f"  ✅ OPTUNA DONE — {self._model_name} | {strategy}")
            self._tee(f"  Trials : {n_trials}  |  Pruned : {n_pruned}  |  Durée : {self._format_time(elapsed)}")
            self._tee("  " + "═"*60)
            self._tee(G + B + f"  🏆 BEST TRIAL — #{best_n}")
            self._tee(W + f"     composite  = {best_comp:.4f}")
            self._tee(f"     auc        = {best_trial.get('auc', 0):.4f}")
            self._tee(f"     f1         = {best_trial.get('f1', 0):.4f}")
            self._tee(f"     precision  = {best_trial.get('precision', 0):.4f}")
            self._tee(f"     recall     = {best_trial.get('recall', 0):.4f}")
            self._tee(f"     accuracy   = {best_trial.get('accuracy', 0):.4f}")
            g  = best_trial.get("gap", 0)
            gc = Fore.GREEN if g < 0.10 else Fore.YELLOW
            self._tee(gc + f"     gap        = {g:.4f}  {'✅ GOOD' if g < 0.10 else '⚠️ OVERFIT'}" + W)
            self._tee(W + "  " + "─"*60)
            self._tee(G + "  🔧 BEST HYPERPARAMÈTRES :")
            for k, v in best_params.items():
                self._tee(W + f"     {k:<14} = {v}")
            self._tee(W + "  " + "─"*60)
            self._tee(Y + "  📊 TOP 5 TRIALS :")
            for t in top5:
                p = t["params"]
                self._tee(W + f"     #{t['trial_n']:<3}  composite={t['composite']:.4f}"
                      f"  lr={p.get('lr', 0):.5f}"
                      f"  hidden={p.get('hidden_dim', 0)}"
                      f"  drop={p.get('dropout', 0):.2f}"
                      f"  batch={p.get('batch_size', 0)}")
            if worst:
                self._tee(W + "  " + "─"*60)
                self._tee(Fore.RED + f"  📉 PIRE TRIAL : #{worst['trial_n']}"
                      f"  composite={worst['composite']:.4f}" + W)
            if importance:
                self._tee(W + "  " + "─"*60)
                self._tee(Y + "  💡 IMPORTANCE HYPERPARAMÈTRES (fANOVA) :")
                max_imp = max(importance.values()) if importance else 1
                for k, v in sorted(importance.items(), key=lambda x: -x[1]):
                    filled = int(v / max_imp * _BAR_WIDTH)
                    bar = _BAR_FULL * filled + _BAR_EMPTY * (_BAR_WIDTH - filled)
                    self._tee(W + f"     {k:<14} {bar}  {int(v*100)}%")
            self._tee(M + _SEP_THICK + R)
        else:
            self._tee(f"\nOPTUNA DONE — {self._model_name} | {strategy}")
            self._tee(f"Durée: {self._format_time(elapsed)} | Trials: {n_trials} | Pruned: {n_pruned}")
            self._tee(f"BEST #{best_n} composite={best_comp:.4f}")
            for k, v in best_params.items():
                self._tee(f"  {k} = {v}")

        self._logger.info(
            f"OPTUNA DONE {self._model_name}|{strategy} → "
            f"best=#{best_n} composite={best_comp:.4f} "
            f"durée={self._format_time(elapsed)}"
        )

        self._save_optuna_json(
            strategy=strategy,
            best_trial=best_trial,
            top5=top5,
            worst=worst,
            importance=importance,
            n_trials=n_trials,
            n_pruned=n_pruned,
            duration_s=int(elapsed),
            all_trials=self._optuna_trials_log,
        )
        self._save_optuna_console_log(
            strategy=strategy,
            best_trial=best_trial,
            best_n=best_n,
            best_comp=best_comp,
            best_params=best_params,
            top5=top5,
            worst=worst,
            importance=importance,
            n_trials=n_trials,
            n_pruned=n_pruned,
            elapsed=elapsed,
        )
        self._optuna_start      = None
        self._optuna_trials_log = []


    # ==========================================================================
    # SECTION 7 — MÉTHODES PRIVÉES UTILITAIRES
    # ==========================================================================

    # ── E3/E4 — Log dédié par loss ────────────────────────────────────────────

    # ── Constantes sections et tables (E18) ──────────────────────────────────
    _SEC_DIVIDER = "  " + "━" * 78 + "\n"

    # PARTIE 1 — Entraînement (train metrics par epoch)
    # Colonnes : Ep | L.train | Acc.train | Prec.train | F1.train | LR | Status
    _TBL_TRAIN_TOP = (
        "  ┌───────┬──────────┬───────────┬────────────"
        "┬──────────┬──────────┬────────────┐\n"
    )
    _TBL_TRAIN_HEAD = (
        "  │  Ep   │ L.train  │ Acc.train │ Prec.train"
        " │ F1.train │    LR    │   Status   │\n"
    )
    _TBL_TRAIN_SEP = (
        "  ├───────┼──────────┼───────────┼────────────"
        "┼──────────┼──────────┼────────────┤\n"
    )
    _TBL_TRAIN_BOT = (
        "  └───────┴──────────┴───────────┴────────────"
        "┴──────────┴──────────┴────────────┘\n"
    )

    # PARTIE 2 — Validation (val metrics par epoch)
    # Colonnes : Ep | Composite | AUC | F1 | Recall | Precision | Accuracy | L.val | Gap | Status
    _TBL_VAL_TOP = (
        "  ┌───────┬───────────┬───────┬───────┬────────"
        "┬───────────┬──────────┬──────────┬─────────┬────────────┐\n"
    )
    _TBL_VAL_HEAD = (
        "  │  Ep   │ Composite │  AUC  │  F1   │ Recall "
        "│ Precision │ Accuracy │  L.val   │   Gap   │   Status   │\n"
    )
    _TBL_VAL_SEP = (
        "  ├───────┼───────────┼───────┼───────┼────────"
        "┼───────────┼──────────┼──────────┼─────────┼────────────┤\n"
    )
    _TBL_VAL_BOT = (
        "  └───────┴───────────┴───────┴───────┴────────"
        "┴───────────┴──────────┴──────────┴─────────┴────────────┘\n"
    )

    def _open_loss_log(self, loss_name: str) -> None:
        """
        Ouvre logs/run_{loss}.log dédié pour ce child run. (E3)
        Crée le dossier logs/ si absent.
        E18 — Log structuré 3 parties : header + hyperparams, puis sections
              PARTIE 1/2/3 écrites dynamiquement (log_epoch_detail + log_test_section).
        """
        # [S13] logs/ directement sous _results_dir = results/{ds}/{model}/normal/
        # Plus de sous-dossier model_name (déjà dans le chemin)
        logs_dir = self._results_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / f"run_{loss_name}.log"
        self._loss_log_fh = open(log_path, "w", encoding="utf-8")
        self._loss_log_fh.write(
            f"\n{'═'*80}\n"
            f"  {loss_name.upper()} — {self._model_name} | {self._dataset} | {self._mode}"
            f"        Démarré : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"{'═'*80}\n"
        )
        # Tableau hyperparamètres structuré (E18 — avant les sections)
        self._write_hyperparams_header(loss_name)
        self._loss_log_fh.flush()
        self._logger.info(f"  Loss log ouvert : {log_path}")

        # Fichier JSON Lines séparé → lu par viz/plots.py _load_log()
        # [S8-1] mode "w" — sinon les epochs s'accumulent entre runs successifs
        jsonl_path = logs_dir / f"run_{loss_name}.jsonl"
        self._loss_jsonl_fh = open(jsonl_path, "w", encoding="utf-8")

        # Réinitialise l'état des 3 sections pour cette loss
        self._val_rows_buffer          = []
        self._epoch_tables_initialized = False
        self._train_table_closed       = False
        self._test_section_written     = False

    def _write_hyperparams_header(self, loss_name: str) -> None:
        """
        [FIX-B7] Tableau structuré des hyperparamètres en tête de chaque log loss.
        Lit les valeurs depuis config.get_training() — zéro valeur en dur.

        Format :
          HYPERPARAMÈTRES
          ┌──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┐
          │    LR    │  Dropout │  Batch   │  WDecay  │ HiddenDm │ GradClip │ MaxEpoch │ Patience │
          ├──────────┼──────────┼──────────┼──────────┼──────────┼──────────┼──────────┼──────────┤
          │  3.00e-4 │   0.300  │    32    │  1.00e-4 │    256   │    1.00  │    80    │    20    │
          └──────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┘
        """
        if self._loss_log_fh is None:
            return

        def _gt(key, default=None):
            try:
                return self._cfg.get_training(self._model_name, key, loss=loss_name, default=default)
            except Exception:
                return default

        # Récupère les hyperparamètres clés
        lr          = _gt("lr", 1e-3)
        dropout     = _gt("dropout", 0.3)
        batch_size  = _gt("batch_size", 32)
        weight_decay= _gt("weight_decay", 1e-4)
        hidden_dim  = _gt("hidden_dim", 128)
        grad_clip   = _gt("gradient_clip", 1.0)
        vocab_type  = _gt("vocab_type", "char")
        emb_dim     = _gt("emb_dim", 64)
        warmup_ep   = _gt("warmup_epochs", 5)

        # Epochs et patience selon la loss courante
        epochs_key   = f"epochs_{loss_name}"   if loss_name in ("bce","focal","contrastive","triplet") else "epochs_bce"
        patience_key = f"patience_{loss_name}" if loss_name in ("bce","focal","contrastive","triplet") else "patience_bce"
        max_epochs  = _gt(epochs_key, 80)
        patience    = _gt(patience_key, 20)

        # P6 — Threshold PER-LOSS [0.70,0.95] : valeur réellement appliquée par Evaluator
        try:
            threshold_eff = self._cfg.get_threshold(self._model_name, loss_name)
        except Exception:
            threshold_eff = _gt("threshold", 0.80)

        # ── Hyperparamètres FILTRÉS par loss × modèle (spécification projet §9 P17b) ──
        # On n'affiche QUE ce qui s'applique : pas de "N/A" inutile.
        extra_rows = []

        # Threshold per-loss — TOUJOURS affiché en tête des extras
        extra_rows.append(
            f"  │ threshold_{loss_name:<11} : {threshold_eff:<6}  ← per-loss [0.70-0.95]"
            f"{' ' * 24}│\n"
        )

        # Scheduler — cosine_T0 + warmup (universels mais souvent ignorés)
        cosine_t0 = _gt("cosine_T0", None)
        scheduler = _gt("scheduler", _gt("scheduler_type", None))
        if cosine_t0 is not None or scheduler is not None:
            extra_rows.append(
                f"  │ CosineT0  : {str(cosine_t0):<8}  │ Scheduler  : {str(scheduler):<8} │\n"
            )

        # Filtrés par LOSS
        if loss_name == "focal":
            fa = _gt("focal_alpha", None); fg = _gt("focal_gamma", None)
            ls = _gt("label_smoothing", None)
            if fa is not None or fg is not None:
                extra_rows.append(f"  │ Focal α   : {str(fa):<8}  │ Focal γ    : {str(fg):<8} │\n")
            if ls is not None:
                extra_rows.append(f"  │ LabelSmooth: {str(ls):<7}  │ {'':<22}│\n")
        elif loss_name == "bce":
            pw = _gt("pos_weight", None); ls = _gt("label_smoothing", None)
            if pw is not None or ls is not None:
                extra_rows.append(f"  │ PosWeight : {str(pw):<8}  │ LabelSmooth: {str(ls):<8} │\n")
        elif loss_name == "contrastive":
            mc = _gt("margin_contrastive", _gt("margin", None))
            lrc = _gt("lr_contrastive", None)
            if mc is not None:
                extra_rows.append(f"  │ Margin_C  : {str(mc):<8}  │ lr_contr   : {str(lrc):<8} │\n")
        elif loss_name == "triplet":
            mt = _gt("margin_triplet", _gt("margin", None))
            if mt is not None:
                extra_rows.append(f"  │ Margin_T  : {str(mt):<8}  │ {'':<22}│\n")

        # Filtrés par MODÈLE
        if self._model_name in ("tfidf", "char_cnn"):
            ti = _gt("temperature_init", None)
            if ti is not None:
                extra_rows.append(f"  │ TempInit  : {str(ti):<8}  │ {'':<22}│\n")
        if self._model_name == "char_phonetic":
            pr = _gt("phonetic_ratio", None)
            if pr is not None:
                extra_rows.append(f"  │ PhonRatio : {str(pr):<8}  │ {'':<22}│\n")
        if self._model_name in ("rnn_attention", "char_transformer", "ngram_rnn"):
            nl = _gt("num_layers", None)
            if nl is not None:
                extra_rows.append(f"  │ NumLayers : {str(nl):<8}  │ {'':<22}│\n")

        rdrop_alpha = _gt("rdrop_alpha", None)
        grad_accum  = _gt("gradient_accumulation", None)
        if rdrop_alpha is not None:
            extra_rows.append(f"  │ R-Drop α  : {rdrop_alpha:<8}  │ Grad accum : {grad_accum or 1:<8} │\n")
        num_heads   = _gt("num_heads", None)
        if num_heads is not None:
            extra_rows.append(f"  │ Num heads : {num_heads:<8}  │ Vocab type : {vocab_type:<8} │\n")

        # HNM — mining_start_epoch si activé
        hnm = _gt("hard_negative_mining", _gt("use_hnm", None))
        mining_ep = _gt("mining_start_epoch", None)
        if hnm and mining_ep is not None:
            extra_rows.append(f"  │ HNM start : ep {str(mining_ep):<5} │ {'':<22}│\n")

        # Formatage des valeurs
        lr_s   = f"{float(lr):.2e}"      if lr    is not None else "N/A"
        dr_s   = f"{float(dropout):.3f}" if dropout is not None else "N/A"
        bs_s   = f"{int(batch_size)}"    if batch_size is not None else "N/A"
        wd_s   = f"{float(weight_decay):.2e}" if weight_decay is not None else "N/A"
        hd_s   = f"{int(hidden_dim)}"    if hidden_dim is not None else "N/A"
        gc_s   = f"{float(grad_clip):.2f}" if grad_clip is not None else "N/A"
        ep_s   = f"{int(max_epochs)}"    if max_epochs is not None else "N/A"
        pa_s   = f"{int(patience)}"      if patience is not None else "N/A"
        em_s   = f"{int(emb_dim)}"       if emb_dim is not None else "N/A"
        wu_s   = f"{int(warmup_ep)}"     if warmup_ep is not None else "N/A"

        # Construction du tableau
        sep_line = "  " + "─" * 78 + "\n"
        self._loss_log_fh.write(
            f"\n  HYPERPARAMÈTRES\n"
            f"  ┌─────────────────────────────────────────────────────────────────────────┐\n"
            f"  │  LR        : {lr_s:<10}  │  Dropout   : {dr_s:<10}  │  Batch     : {bs_s:<6} │\n"
            f"  │  WDecay    : {wd_s:<10}  │  HiddenDim : {hd_s:<10}  │  EmbDim    : {em_s:<6} │\n"
            f"  │  GradClip  : {gc_s:<10}  │  MaxEpoch  : {ep_s:<10}  │  Patience  : {pa_s:<6} │\n"
            f"  │  Warmup    : {wu_s:<10}  │  VocabType : {vocab_type:<10}  │  Loss      : {loss_name:<6} │\n"
        )
        for xr in extra_rows:
            self._loss_log_fh.write(xr)
        # E18 — ferme le bloc hyperparamètres ; les sections PARTIE 1/2/3
        #       sont ajoutées dynamiquement par log_epoch_detail / log_test_section.
        self._loss_log_fh.write(
            f"  └─────────────────────────────────────────────────────────────────────────┘\n"
        )
        self._loss_log_fh.flush()

    def log_epoch_detail(
        self,
        epoch: int,
        epoch_max: int,
        metrics: dict,
        is_best: bool = False,
        train_metrics: Optional[dict] = None,
    ) -> None:
        """
        Écrit ligne epoch dans PARTIE 1 (train) et bufferise une ligne pour
        PARTIE 2 (val). Fichier UNIQUEMENT — console gérée par log_epoch_progress.

        MIT L1 — Empirical evaluation : trace complète par epoch dans fichier.
        E18     — Log 3 sections : train écrit en direct, val bufferisé, test après.

        Args:
            epoch         : epoch courante (1-based)
            epoch_max     : nombre total d'epochs
            metrics       : dict évaluation val depuis evaluator.evaluate()
                            (enrichi par trainer : loss_train/val, lr_current,
                             train_composite, train_accuracy, train_precision, train_f1)
            is_best       : True si meilleur checkpoint
            train_metrics : dict evaluator.evaluate() sur données train (optionnel)
        """
        if self._loss_log_fh is None:
            return

        # ── Extraction métriques validation ──────────────────────────────────
        comp   = float(metrics.get("composite", 0) or 0)
        auc    = float(metrics.get("auc",       0) or 0)
        f1     = float(metrics.get("f1",        0) or 0)
        recall = float(metrics.get("recall",    0) or 0)
        prec   = float(metrics.get("precision", 0) or 0)
        acc    = float(metrics.get("accuracy",  0) or 0)
        gap_v  = float(metrics.get("gap",       0) or 0)
        status = str(metrics.get("status", "N/A") or "N/A")
        loss_v = float(metrics.get("loss_val",   0) or 0)
        loss_t = float(metrics.get("loss_train", 0) or 0)
        lr_cur = float(metrics.get("lr_current", 0) or 0)

        # ── Extraction métriques train (depuis train_metrics ou metrics) ────
        _tm     = train_metrics or {}
        acc_t   = float(_tm.get("accuracy",  metrics.get("train_accuracy",  0)) or 0)
        prec_t  = float(_tm.get("precision", metrics.get("train_precision", 0)) or 0)
        f1_t    = float(_tm.get("f1",        metrics.get("train_f1",        0)) or 0)
        status_t = str(_tm.get("status", status) or status)  # fallback sur val status

        star = "★" if is_best else " "

        # ── PARTIE 1 — Initialisation au premier epoch ────────────────────────
        if not self._epoch_tables_initialized:
            self._write_loss_log(
                f"\n{self._SEC_DIVIDER}"
                f"  PARTIE 1 ─ ENTRAÎNEMENT (TRAIN — 70 %)\n"
                f"{self._SEC_DIVIDER}\n"
            )
            self._write_loss_log(self._TBL_TRAIN_TOP)
            self._write_loss_log(self._TBL_TRAIN_HEAD)
            self._write_loss_log(self._TBL_TRAIN_SEP)
            self._epoch_tables_initialized = True

        # ── PARTIE 1 — Ligne train ────────────────────────────────────────────
        # Colonnes : Ep(7) | L.train(10) | Acc.train(11) | Prec.train(12) | F1.train(10) | LR(10) | Status(12)
        ep_str    = f"{epoch:>4} {star}"   # 6 chars
        lt_str    = f"{loss_t:.4f}"        # "0.6028"
        acc_t_str = f"{acc_t:.4f}"         # "0.8200"
        prc_t_str = f"{prec_t:.4f}"        # "0.8100"
        f1_t_str  = f"{f1_t:.4f}"          # "0.8000"
        lr_str    = f"{lr_cur:.2e}"        # "3.00e-04"
        stat_t_str = str(status_t)

        train_row = (
            f"  │{ep_str:>7}│{lt_str:>10}│{acc_t_str:>11}│{prc_t_str:>12}"
            f"│{f1_t_str:>10}│{lr_str:>10}│{stat_t_str:^12}│\n"
        )
        self._write_loss_log(train_row)

        # ── PARTIE 2 — Ligne val (bufferisée, écrite par log_test_section) ───
        # Colonnes : Ep(7) | Composite(11) | AUC(7) | F1(7) | Recall(8) | Precision(11) | Accuracy(10) | L.val(10) | Gap(9) | Status(12)
        comp_str = f"{comp:.4f}"
        auc_str  = f"{auc:.3f}"
        f1_str   = f"{f1:.3f}"
        rec_str  = f"{recall:.3f}"
        prec_str = f"{prec:.4f}"
        acc_str  = f"{acc:.4f}"
        lv_str   = f"{loss_v:.4f}"
        gap_str  = f"{gap_v:.4f}"
        stat_str = str(status)

        val_row = (
            f"  │{ep_str:>7}│{comp_str:>11}│{auc_str:>7}│{f1_str:>7}"
            f"│{rec_str:>8}│{prec_str:>11}│{acc_str:>10}│{lv_str:>10}"
            f"│{gap_str:>9}│{stat_str:^12}│\n"
        )
        self._val_rows_buffer.append(val_row)

        # ── JSON line → fichier séparé run_{loss}.jsonl (viz/plots.py) ────────
        import json as _json
        json_record = {
            "epoch":           epoch,
            "train_loss":      loss_t,
            "val_loss":        loss_v,
            "train_composite": float(metrics.get("train_composite", 0) or 0),
            "train_accuracy":  acc_t,
            "train_precision": prec_t,
            "train_f1":        f1_t,
            "composite":       comp,
            "auc":             auc,
            "f1":              f1,
            "recall":          recall,
            "precision":       prec,
            "accuracy":        acc,
            "gap":             gap_v,
            "status":          status,
            "lr":              lr_cur,
            "is_best":         is_best,
        }
        self._write_jsonl(json_record)

    # ── E19 — log_test_section (appelé par trainer.py après évaluation test) ──

    def log_test_section(self, loss_name: str, final_metrics: dict) -> None:
        """
        Clôture PARTIE 1, écrit PARTIE 2 (val buffered), écrit PARTIE 3 (test).
        Doit être appelé par trainer.py AVANT end_child_run() pour que le
        fichier log soit encore ouvert.

        E19 — Séquence log structuré :
          PARTIE 1 fermée (TBL_TRAIN_BOT)
          PARTIE 2 flushée depuis _val_rows_buffer
          PARTIE 3 écrite depuis final_metrics (test)

        Args:
            loss_name     : "bce" | "focal" | "contrastive" | "triplet"
            final_metrics : dict depuis evaluator.evaluate() sur test
        """
        if self._loss_log_fh is None:
            return

        # ── Fermer la table PARTIE 1 ─────────────────────────────────────────
        if self._epoch_tables_initialized and not self._train_table_closed:
            self._write_loss_log(self._TBL_TRAIN_BOT)
            self._train_table_closed = True

        # ── Écrire PARTIE 2 — VALIDATION ────────────────────────────────────
        if self._val_rows_buffer:
            self._write_val_section()

        # ── Écrire PARTIE 3 — TEST ───────────────────────────────────────────
        self._write_test_block(loss_name, final_metrics)
        self._test_section_written = True

    def _write_val_section(self) -> None:
        """Écrit la section PARTIE 2 depuis _val_rows_buffer et vide le buffer."""
        if not self._val_rows_buffer:
            return
        self._write_loss_log(
            f"\n{self._SEC_DIVIDER}"
            f"  PARTIE 2 ─ VALIDATION (VAL — 15 %)\n"
            f"{self._SEC_DIVIDER}\n"
        )
        self._write_loss_log(self._TBL_VAL_TOP)
        self._write_loss_log(self._TBL_VAL_HEAD)
        self._write_loss_log(self._TBL_VAL_SEP)
        for row in self._val_rows_buffer:
            self._write_loss_log(row)
        self._write_loss_log(self._TBL_VAL_BOT)
        self._val_rows_buffer.clear()

    def _write_test_block(self, loss_name: str, metrics: dict) -> None:
        """
        Écrit la section PARTIE 3 — TEST avec un tableau de métriques finales,
        la matrice de confusion et la décision.

        MIT L1 — Empirical evaluation : résultats complets sur données test.
        MIT L2 — delta cross-domain loggué si disponible.
        """
        comp   = float(metrics.get("composite", 0) or 0)
        auc    = float(metrics.get("auc",       0) or 0)
        f1     = float(metrics.get("f1",        0) or 0)
        recall = float(metrics.get("recall",    0) or 0)
        prec   = float(metrics.get("precision", 0) or 0)
        acc    = float(metrics.get("accuracy",  0) or 0)
        gap    = float(metrics.get("gap",       0) or 0)
        status = str(metrics.get("status", "N/A") or "N/A")
        best   = metrics.get("best_epoch", "N/A")
        tp     = metrics.get("tp", "?")
        tn     = metrics.get("tn", "?")
        fp     = metrics.get("fp", "?")
        fn     = metrics.get("fn", "?")
        n_pos  = metrics.get("n_pos", "?")
        n_neg  = metrics.get("n_neg", "?")
        n_samp = metrics.get("n_samples", "?")
        thr    = metrics.get("threshold", 0.8)
        n_near = int(metrics.get("n_near_miss", 0) or 0)
        near_r = metrics.get("near_miss_range", "")
        speed  = metrics.get("convergence_speed", "")
        delta  = metrics.get("delta_generalization")

        # Décision locale
        if comp >= 0.85:
            decision = "✅ DEPLOY"
        elif comp >= 0.75:
            decision = "⚠  REVIEW"
        else:
            decision = "❌ REJECT"

        # Gap explication
        if gap < 0:
            gap_exp = "test > train val : dataset petit"
        elif gap > 0.10:
            gap_exp = "⚠ overfit : train >> val"
        else:
            gap_exp = "✓ bon équilibre train/val"

        # ── Tableau métriques test ────────────────────────────────────────────
        tbl_top  = "  ┌───────────┬──────────┬──────────┬──────────┬───────────┬──────────┬────────────┐\n"
        tbl_head = "  │ Composite │   AUC    │    F1    │  Recall  │ Precision │ Accuracy │   Status   │\n"
        tbl_sep  = "  ├───────────┼──────────┼──────────┼──────────┼───────────┼──────────┼────────────┤\n"
        tbl_data = (
            f"  │{comp:>11.4f}│{auc:>10.4f}│{f1:>10.4f}│{recall:>10.4f}"
            f"│{prec:>11.4f}│{acc:>10.4f}│{status:^12}│\n"
        )
        tbl_bot  = "  └───────────┴──────────┴──────────┴──────────┴───────────┴──────────┴────────────┘\n"
        tbl_formula = (f"  Composite = 0.40×AUC({auc:.4f}) + 0.40×F1({f1:.4f}) "
                       f"+ 0.20×Recall({recall:.4f})  =  {comp:.4f}\n")

        self._write_loss_log(
            f"\n{self._SEC_DIVIDER}"
            f"  PARTIE 3 ─ TEST (15 %)\n"
            f"{self._SEC_DIVIDER}\n"
            f"  Métriques finales — données test jamais vues pendant l'entraînement\n"
            f"  n_samples={n_samp}  threshold={thr}  loss={loss_name}\n\n"
        )
        self._write_loss_log(tbl_top + tbl_head + tbl_sep + tbl_data + tbl_bot + tbl_formula)
        self._write_loss_log(
            f"\n"
            f"  Matrice de confusion :\n"
            f"    TP={tp}  TN={tn}  FP={fp}  FN={fn}  (positifs={n_pos}, négatifs={n_neg})\n"
        )
        if n_near > 0:
            self._write_loss_log(
                f"  Near-misses : {n_near}  {near_r}  ← zone [0.75, 0.85] à améliorer\n"
            )
        # Seuil optimal post-hoc (info seule — threshold config non modifié)
        best_thr   = metrics.get("best_threshold_info")
        score_gap  = metrics.get("score_gap")
        max_ep     = metrics.get("max_epochs")
        thr_line = ""
        if best_thr is not None:
            misalign = abs(float(best_thr) - float(thr)) > 0.05
            thr_line = (f"  Seuil optimal post-hoc : {best_thr}"
                        f"{'  ← ⚠ désalignement >0.05 — envisager ajustement threshold' if misalign else '  ← aligné ✓'}\n")

        # Efficacité training : best_epoch / max_epochs %
        eff_line = ""
        if best is not None and best != "N/A" and max_ep:
            try:
                eff = round(int(best) / int(max_ep) * 100, 1)
                eff_hint = ("convergence rapide ✓" if eff <= 50
                            else ("convergence normale" if eff <= 80
                                  else "converge tard — patience peut être réduite"))
                eff_line = f"  Efficacité     : epoch★={best}/{max_ep} ({eff}%)  ← {eff_hint}\n"
            except (ValueError, TypeError):
                pass

        # Score gap (séparabilité distributions pos vs neg)
        sgap_line = ""
        if score_gap is not None:
            sgap_hint = ("distributions bien séparées ✓" if score_gap >= 0.20
                         else ("séparabilité faible — seuil difficile à calibrer" if score_gap >= 0.10
                               else "⚠ distributions quasi-confondues — problème structurel"))
            sgap_line = f"  Score gap      : {score_gap:.4f}  ← {sgap_hint}\n"

        # Robustesse statistique [ROBUST-A] — solidité du composite
        ci_width  = metrics.get("ci_width")
        ci_status = metrics.get("ci_status")
        ci_comp   = metrics.get("ci_composite")
        ci_line = ""
        if ci_status and ci_status != "N/A":
            ci_line = (f"  Robustesse     : CI 95%={ci_comp} width={ci_width} "
                       f"→ {ci_status}"
                       f"{'  ← K-fold recommandé' if ci_status == 'SUSPECT' else ''}\n")

        # Auto-interprétation
        interp = self._interpret_metrics(comp, prec, recall, f1, gap, status, best_thr, thr)

        self._write_loss_log(
            f"\n"
            f"  Statut         : {status}   Best epoch : {best}   Convergence : {speed}\n"
            f"  Gap train/val  : {gap:.4f}  ({gap_exp})\n"
        )
        if eff_line:
            self._write_loss_log(eff_line)
        if sgap_line:
            self._write_loss_log(sgap_line)
        if ci_line:
            self._write_loss_log(ci_line)
        if thr_line:
            self._write_loss_log(thr_line)
        self._write_loss_log(
            f"  Interprétation : {interp}\n"
            f"  Décision       : {decision}   (0.40×AUC + 0.40×F1 + 0.20×Recall)\n"
        )

        # ── QUOI AMÉLIORER — action concrète dérivée du statut + drift C8 ──
        reco = self._build_improvement_hint(metrics, loss_name)
        if reco:
            self._write_loss_log(f"\n  ── QUOI AMÉLIORER ──\n{reco}\n")
        if delta is not None:
            delta_rest = metrics.get("delta_restaurants")
            if delta >= -0.05:
                delta_v = "✅ EXCELLENT — généralise très bien"
            elif delta >= -0.15:
                delta_v = "⚠  ACCEPTABLE — légère dégradation cross-domain"
            else:
                delta_v = "❌ SURAPPRENTISSAGE — domaine source sur-spécialisé"
            self._write_loss_log(
                f"  Delta MIT L2   : {delta:+.4f}  {delta_v}\n"
            )
            if delta_rest is not None:
                dr_v = ("✅ bon" if delta_rest >= -0.05 else ("⚠ acceptable" if delta_rest >= -0.15 else "❌ sur-spécialisé"))
                self._write_loss_log(f"  Δ restaurants  : {delta_rest:+.4f}  {dr_v}\n")
        self._write_loss_log(f"\n")

    def _write_loss_log(self, msg: str) -> None:
        """Écrit une ligne dans le fichier log dédié loss courant. (E3)"""
        if self._loss_log_fh is None:
            return
        self._loss_log_fh.write(msg)
        self._loss_log_fh.flush()

    def _write_jsonl(self, record: dict) -> None:
        """Écrit un dict JSON dans run_{loss}.jsonl — lu par viz/plots.py."""
        if self._loss_jsonl_fh is None:
            return
        import json as _json
        self._loss_jsonl_fh.write(_json.dumps(record) + "\n")
        self._loss_jsonl_fh.flush()

    def _write_holdout_log(
        self,
        loss_name: str,
        metrics: dict,
        model_path: str,
        amazon_composite: float = None,
        delta: float = None,
    ) -> None:
        """
        C11 — Écrit un résumé détaillé dans run_{loss}.log pour le holdout.
        Le holdout n'a pas de boucle epoch → le log serait vide sans ce bloc.
        """
        if self._loss_log_fh is None:
            return

        import json as _json

        comp   = metrics.get("composite", 0) or 0
        auc    = metrics.get("auc",       0) or 0
        f1     = metrics.get("f1",        0) or 0
        rec    = metrics.get("recall",    0) or 0
        prec   = metrics.get("precision", 0) or 0
        acc    = metrics.get("accuracy",  0) or 0
        tp     = metrics.get("tp", 0)
        tn     = metrics.get("tn", 0)
        fp     = metrics.get("fp", 0)
        fn     = metrics.get("fn", 0)
        n_samp = metrics.get("n_samples", 0)
        hcfp   = metrics.get("n_high_confidence_fp", 0)
        hcfn   = metrics.get("n_high_confidence_fn", 0)
        near   = metrics.get("near_miss_range", "n/a")
        thr    = metrics.get("threshold", 0.8)

        # ── Tableau métriques holdout (même format que _write_test_block) ──────
        tbl_top  = "  ┌───────────┬──────────┬──────────┬──────────┬───────────┬──────────┐\n"
        tbl_head = "  │ Composite │   AUC    │    F1    │  Recall  │ Precision │ Accuracy │\n"
        tbl_sep  = "  ├───────────┼──────────┼──────────┼──────────┼───────────┼──────────┤\n"
        tbl_data = (f"  │{comp:>11.4f}│{auc:>10.4f}│{f1:>10.4f}│{rec:>10.4f}"
                    f"│{prec:>11.4f}│{acc:>10.4f}│\n")
        tbl_bot  = "  └───────────┴──────────┴──────────┴──────────┴───────────┴──────────┘\n"
        formula  = (f"  Composite = 0.40×AUC({auc:.4f}) + 0.40×F1({f1:.4f}) "
                    f"+ 0.20×Recall({rec:.4f})  =  {comp:.4f}\n")

        if comp >= 0.85:
            decision = "DEPLOY ✅"
        elif comp >= 0.75:
            decision = "REVIEW ⚠"
        else:
            decision = "REJECT ❌"

        self._write_loss_log(
            f"\n{'━'*80}\n"
            f"  HOLDOUT EVALUATION — {loss_name.upper()} │ DBLP-ACM │ source={model_path.split('/')[-4] if '/' in model_path else '?'}\n"
            f"  Modèle chargé  : {model_path}\n"
            f"  n_samples={n_samp}   threshold={thr}\n"
            f"{'━'*80}\n\n"
        )
        self._write_loss_log(tbl_top + tbl_head + tbl_sep + tbl_data + tbl_bot + formula)
        self._write_loss_log(
            f"\n"
            f"  Matrice de confusion :\n"
            f"    TP={tp}  TN={tn}  FP={fp}  FN={fn}\n"
            f"  Erreurs haute confiance : FP_hc={hcfp}  FN_hc={hcfn}\n"
            f"  Near-misses : {near}\n"
            f"  Décision    : {decision}\n"
        )
        if amazon_composite is not None and delta is not None:
            verdict = (
                "✅ EXCELLENT (généralise très bien)"   if delta > -0.05  else
                "⚠  ACCEPTABLE (légère dégradation)"   if delta > -0.15  else
                "❌ SURAPPRENTISSAGE domaine source"
            )
            # Tableau delta cross-domain
            self._write_loss_log(
                f"\n  {'─'*64}\n"
                f"  DELTA MIT L2 — Généralisation cross-domain\n"
                f"  ┌────────────────────────┬──────────┬──────────┬──────────┐\n"
                f"  │ Dataset                │Composite │  Source  │  Delta   │\n"
                f"  ├────────────────────────┼──────────┼──────────┼──────────┤\n"
                f"  │ Amazon-Google (source) │{amazon_composite:>10.4f}│  amazon  │          │\n"
                f"  │ DBLP-ACM (holdout)     │{comp:>10.4f}│  dblp    │{delta:>+10.4f}│\n"
                f"  └────────────────────────┴──────────┴──────────┴──────────┘\n"
                f"  {verdict}\n"
            )
        self._write_loss_log(f"  {'─'*64}\n\n")

        # ── JSON line pour viz/plots.py G13 → fichier séparé .jsonl ────────
        json_record = {
            "holdout":         True,
            "loss_name":       loss_name,
            "composite":       comp,
            "auc":             auc,
            "f1":              f1,
            "recall":          rec,
            "precision":       prec,
            "accuracy":        acc,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "n_samples":       n_samp,
            "delta":           delta,
            "amazon_composite": amazon_composite,
        }
        self._write_jsonl(json_record)

    def _close_loss_log(self) -> None:
        """
        Ferme les fichiers log (.log + .jsonl) et remet les handles à None. (E3)
        E18 — Guards : si log_test_section() n'a pas été appelé (ex: exception
              pendant training, holdout sans epochs), on ferme proprement sans crash.
        """
        if self._loss_log_fh is not None:
            # Guard PARTIE 1 : fermer la table train si ouverte
            if self._epoch_tables_initialized and not self._train_table_closed:
                self._loss_log_fh.write(self._TBL_TRAIN_BOT)
                self._train_table_closed = True

            # Guard PARTIE 2 : flusher le buffer val si non vidé
            if self._val_rows_buffer:
                self._write_val_section()

            # Pied de page du fichier
            self._loss_log_fh.write(
                f"\n{'═'*80}\n"
                f"  Terminé : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"{'═'*80}\n\n"
            )
            self._loss_log_fh.close()
            self._loss_log_fh = None

        if self._loss_jsonl_fh is not None:
            self._loss_jsonl_fh.close()
            self._loss_jsonl_fh = None

        # Réinitialise l'état des sections
        self._val_rows_buffer          = []
        self._epoch_tables_initialized = False
        self._train_table_closed       = False
        self._test_section_written     = False

    # ==========================================================================
    # SECTION 9 — MLflow TRACING (E21) + EVALUATION (E22)
    # ==========================================================================

    # ── E21 — MLflow Tracing ──────────────────────────────────────────────────

    def start_loss_trace(self, loss_name: str) -> None:
        """
        Ouvre le span racine MLflow Tracing pour la loss courante. (E21)
        Chaque loss obtient sa propre trace dans l'onglet Traces de l'UI.
        Le span reste ouvert jusqu'à end_loss_trace() — les epoch_spans
        s'imbriquent dedans automatiquement.

        MIT L1 — Reproductibilité : exécution tracée avec inputs/outputs.
        Désactivé si tracing=false dans le YAML mlflow.
        """
        if not self._tracing_enabled:
            return
        try:
            self._loss_trace_cm = mlflow.start_span(
                name=f"{self._model_name}/{loss_name}/{self._mode}",
                span_type="CHAIN",
                attributes={
                    "model":   self._model_name,
                    "loss_fn": loss_name,
                    "dataset": self._dataset,
                    "mode":    self._mode,
                },
            )
            self._loss_trace_span = self._loss_trace_cm.__enter__()
            self._loss_trace_span.set_inputs({
                "model":   self._model_name,
                "loss_fn": loss_name,
                "dataset": self._dataset,
                "mode":    self._mode,
            })
            self.info(f"  [Tracing] span ouvert : {self._model_name}/{loss_name}/{self._mode}")
        except Exception as _exc:
            self.warning(f"  [Tracing] start_loss_trace() ignoré : {_exc}")
            self._loss_trace_cm  = None
            self._loss_trace_span = None

    def log_epoch_span(
        self,
        epoch: int,
        loss_name: str,
        train_loss: float,
        val_metrics: dict,
        is_best: bool = False,
    ) -> None:
        """
        Ajoute un sous-span par epoch dans le trace de la loss. (E21)
        Inputs  : epoch, train_loss, loss_fn
        Outputs : val_composite, AUC, F1, recall, precision, gap, status

        MIT L1 — Empirical evaluation : chaque epoch est observable dans l'UI.
        Appel silencieux si tracing=false ou span racine absent.
        """
        if not self._tracing_enabled or self._loss_trace_span is None:
            return
        try:
            with mlflow.start_span(
                name=f"epoch_{epoch:04d}",
                span_type="RETRIEVER" if is_best else "LLM",
                attributes={"best": str(is_best), "epoch": str(epoch)},
            ) as ep_span:
                ep_span.set_inputs({
                    "epoch":      epoch,
                    "train_loss": round(float(train_loss), 6),
                    "loss_fn":    loss_name,
                })
                ep_span.set_outputs({
                    "val_composite": round(float(val_metrics.get("composite", 0) or 0), 6),
                    "val_auc":       round(float(val_metrics.get("auc",       0) or 0), 6),
                    "val_f1":        round(float(val_metrics.get("f1",        0) or 0), 6),
                    "val_recall":    round(float(val_metrics.get("recall",    0) or 0), 6),
                    "val_precision": round(float(val_metrics.get("precision", 0) or 0), 6),
                    "val_accuracy":  round(float(val_metrics.get("accuracy",  0) or 0), 6),
                    "val_loss":      round(float(val_metrics.get("loss_val",  0) or 0), 6),
                    "gap":           round(float(val_metrics.get("gap",       0) or 0), 6),
                    "status":        str(val_metrics.get("status", "N/A")),
                })
        except Exception as _exc:
            self.warning(f"  [Tracing] log_epoch_span() epoch={epoch} ignoré : {_exc}")

    def end_loss_trace(self, loss_name: str, final_metrics: dict) -> None:
        """
        Ferme le span racine de la loss avec les métriques finales test. (E21)
        Toujours appelé dans trainer.py — silencieux si tracing=false.
        """
        if not self._tracing_enabled or self._loss_trace_cm is None:
            return
        try:
            if self._loss_trace_span is not None:
                self._loss_trace_span.set_outputs({
                    "test_composite": round(float(final_metrics.get("composite", 0) or 0), 6),
                    "test_auc":       round(float(final_metrics.get("auc",       0) or 0), 6),
                    "test_f1":        round(float(final_metrics.get("f1",        0) or 0), 6),
                    "test_recall":    round(float(final_metrics.get("recall",    0) or 0), 6),
                    "test_precision": round(float(final_metrics.get("precision", 0) or 0), 6),
                    "test_accuracy":  round(float(final_metrics.get("accuracy",  0) or 0), 6),
                    "best_epoch":     str(final_metrics.get("best_epoch", "N/A")),
                    "status":         str(final_metrics.get("status", "N/A")),
                })
            self._loss_trace_cm.__exit__(None, None, None)
            self.info(f"  [Tracing] span fermé : {self._model_name}/{loss_name}/{self._mode}")
        except Exception as _exc:
            self.warning(f"  [Tracing] end_loss_trace() ignoré : {_exc}")
        finally:
            self._loss_trace_cm   = None
            self._loss_trace_span = None

    # ── E22 — MLflow Evaluation ───────────────────────────────────────────────

    def log_mlflow_evaluation(
        self,
        loss_name: str,
        test_scores: list,
        test_labels: list,
        threshold: float = 0.8,
    ) -> None:
        """
        Évalue formellement le modèle via mlflow.evaluate(). (E22)
        Génère automatiquement dans l'UI MLflow :
          - Métriques classifier sklearn (accuracy, f1, precision, recall, roc_auc)
          - Métrique composite personnalisée (0.40×AUC + 0.40×F1 + 0.20×Recall)
          - Artefacts : confusion_matrix.png, roc_curve.png, shap_feature_importance

        MIT L1 — Empirical evaluation : évaluation formelle reproductible.
        Désactivé si evaluation=false dans le YAML mlflow.

        Args:
            loss_name   : identifiant de la loss ("bce" | "focal" | ...)
            test_scores : liste de scores bruts [0,1] du modèle sur le test set
            test_labels : liste d'étiquettes binaires 0/1
            threshold   : seuil de décision (default=0.8, lu depuis YAML trainer)
        """
        if not self._evaluation_enabled:
            return
        if not test_scores or not test_labels:
            self.warning(f"  [Eval] log_mlflow_evaluation({loss_name}) : données vides — skippé")
            return
        if len(test_scores) != len(test_labels):
            self.warning(f"  [Eval] log_mlflow_evaluation({loss_name}) : longueurs différentes — skippé")
            return

        import pandas as pd
        from mlflow.metrics import make_metric, MetricValue

        try:
            from sklearn.metrics import roc_auc_score
        except ImportError:
            self.warning("  [Eval] sklearn absent — log_mlflow_evaluation() skippé")
            return

        # ── Préparation des données ──────────────────────────────────────────
        scores_f = [float(s) for s in test_scores]
        labels_i = [int(l) for l in test_labels]
        preds    = [1 if s >= threshold else 0 for s in scores_f]

        # ROC AUC calculé manuellement (besoin des scores continus — non fourni
        # par le classifier evaluator MLflow quand on passe des prédictions binaires)
        try:
            roc_auc_val = roc_auc_score(labels_i, scores_f) if len(set(labels_i)) > 1 else 0.0
        except Exception:
            roc_auc_val = 0.0

        eval_df = pd.DataFrame({
            "score":      scores_f,
            "label":      labels_i,
            "prediction": preds,
        })

        # ── Métrique composite personnalisée ─────────────────────────────────
        # Figée : 0.40×AUC + 0.40×F1 + 0.20×Recall — spécification projet §3
        # MLflow 3.x — utilise builtin_metrics (classifier evaluator: f1, recall, precision)
        # roc_auc_val capturé depuis la fermeture (outer scope).
        def _composite_eval_fn(eval_df: pd.DataFrame, builtin_metrics: dict) -> MetricValue:
            try:
                f1   = float(builtin_metrics.get("f1_score",     0.0))
                rec  = float(builtin_metrics.get("recall_score", 0.0))
                comp = round(0.40 * roc_auc_val + 0.40 * f1 + 0.20 * rec, 6)
            except Exception:
                comp = 0.0
            return MetricValue(aggregate_results={"composite": comp})

        composite_metric = make_metric(
            eval_fn=_composite_eval_fn,
            greater_is_better=True,
            name="composite",
        )

        # ── mlflow.evaluate() dans le child run courant ───────────────────────
        try:
            eval_result = mlflow.evaluate(
                data=eval_df,
                targets="label",
                predictions="prediction",
                model_type="classifier",
                extra_metrics=[composite_metric],
                evaluator_config={"log_model_explainability": False},
            )
            comp_val = float(eval_result.metrics.get("composite", 0.0))
            f1_val   = float(eval_result.metrics.get("f1_score",  0.0))
            self.info(
                f"  [Eval] mlflow.evaluate({loss_name}) → "
                f"composite={comp_val:.4f}  roc_auc={roc_auc_val:.4f}  "
                f"f1={f1_val:.4f}  "
                f"TP={eval_result.metrics.get('true_positives', '?')}  "
                f"FP={eval_result.metrics.get('false_positives', '?')}  "
                f"FN={eval_result.metrics.get('false_negatives', '?')}"
            )

            # E23 — LoggedModel : lie ROC AUC + dataset de test à l'entité modèle
            if self._logged_model_enabled and self._current_model_id:
                try:
                    test_dataset = mlflow.data.from_pandas(
                        eval_df,
                        name=f"test_{self._dataset}",
                        targets="label",
                    )
                    # Lien métriques → LoggedModel → dataset (comme l'exemple MLflow 3)
                    mlflow.log_metrics(
                        {"eval_roc_auc": roc_auc_val, "eval_composite": comp_val},
                        model_id=self._current_model_id,
                        dataset=test_dataset,
                    )
                    # Enregistre le dataset dans l'onglet Datasets de l'UI MLflow
                    mlflow.log_input(test_dataset, context="test")
                    self.info(
                        f"  [E23] LoggedModel lié au dataset test_{self._dataset} "
                        f"(model_id={self._current_model_id[:8]}...)"
                    )
                except Exception as _exc_lm:
                    self.warning(f"  [E23] log_input/log_metrics dataset ignoré : {_exc_lm}")
                    # fallback : log ROC AUC sans liaison
                    mlflow.log_metric(f"eval_{loss_name}_roc_auc", roc_auc_val)
            else:
                # Pas de LoggedModel — log classique
                mlflow.log_metric(f"eval_{loss_name}_roc_auc", roc_auc_val)

        except Exception as _exc:
            self.warning(f"  [Eval] mlflow.evaluate({loss_name}) échoué : {_exc}")

    # ── Barres & temps ────────────────────────────────────────────────────────

    def _format_bar(self, done: int, total: int, width: int = _BAR_WIDTH) -> str:
        """Génère une barre de blocs ASCII."""
        if total == 0:
            return _BAR_EMPTY * width
        filled = int(done / total * width)
        return _BAR_FULL * filled + _BAR_EMPTY * (width - filled)

    def _format_time(self, seconds: float) -> str:
        """Formate secondes → 'HH:MM:SS'."""
        seconds = int(max(0, seconds))
        h = seconds // 3600
        m = (seconds % 3600) // 60
        s = seconds % 60
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _compute_eta(self, elapsed: float, done: int, total: int) -> float:
        """
        Calcule ETA en secondes.
        ETA = elapsed / done * (total - done)
        """
        if done <= 0:
            return 0.0
        return elapsed / done * (total - done)

    def _save_optuna_console_log(
        self,
        strategy: str,
        best_trial: dict,
        best_n,
        best_comp: float,
        best_params: dict,
        top5: list,
        worst: Optional[dict],
        importance: Optional[dict],
        n_trials: int,
        n_pruned: int,
        elapsed: float,
    ) -> None:
        """Sauvegarde le résumé final Optuna en plain text dans logs/optuna_{strategy}_console.log."""
        _W = 20
        lines = []
        lines.append("═" * 64)
        lines.append(f"  ✅ OPTUNA DONE — {self._model_name} | {strategy}")
        lines.append(f"  Trials : {n_trials}  |  Pruned : {n_pruned}  |  Durée : {self._format_time(int(elapsed))}")
        lines.append("  " + "═" * 60)
        lines.append(f"  🏆 BEST TRIAL — #{best_n}")
        lines.append(f"     composite  = {best_comp:.4f}")
        lines.append(f"     auc        = {best_trial.get('auc', 0):.4f}")
        lines.append(f"     f1         = {best_trial.get('f1', 0):.4f}")
        lines.append(f"     precision  = {best_trial.get('precision', 0):.4f}")
        lines.append(f"     recall     = {best_trial.get('recall', 0):.4f}")
        lines.append(f"     accuracy   = {best_trial.get('accuracy', 0):.4f}")
        g = best_trial.get("gap", 0)
        lines.append(f"     gap        = {g:.4f}  {'✅ GOOD' if g < 0.10 else '⚠️ OVERFIT'}")
        lines.append("  " + "─" * 60)
        lines.append("  🔧 BEST HYPERPARAMÈTRES :")
        for k, v in best_params.items():
            lines.append(f"     {k:<22} = {v}")
        lines.append("  " + "─" * 60)
        lines.append("  📊 TOP 5 TRIALS :")
        for t in top5:
            p = t["params"]
            lines.append(
                f"     #{t['trial_n']:<3}  composite={t['composite']:.4f}"
                f"  lr={p.get('lr', 0):.5f}"
                f"  hidden={p.get('hidden_dim', 0)}"
                f"  drop={p.get('dropout', 0):.2f}"
                f"  batch={p.get('batch_size', 0)}"
            )
        if worst:
            lines.append("  " + "─" * 60)
            lines.append(f"  📉 PIRE TRIAL : #{worst['trial_n']}  composite={worst['composite']:.4f}")
        if importance:
            lines.append("  " + "─" * 60)
            lines.append("  💡 IMPORTANCE HYPERPARAMÈTRES (fANOVA) :")
            max_imp = max(importance.values()) if importance else 1
            for k, v in sorted(importance.items(), key=lambda x: -x[1]):
                filled = int(v / max_imp * _W)
                bar = "█" * filled + "░" * (_W - filled)
                lines.append(f"     {k:<22} {bar}  {int(v * 100)}%")
        lines.append("═" * 64)

        logs_dir = self._results_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / f"optuna_{strategy}_console.log"
        try:
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            self.info(f"optuna_{strategy}_console.log sauvegardé → {log_path}")
        except Exception as exc:
            self.warning(f"Impossible de sauvegarder optuna_{strategy}_console.log : {exc}")

    def _save_optuna_json(
        self,
        strategy: str,
        best_trial: dict,
        top5: list,
        worst: Optional[dict],
        importance: Optional[dict],
        n_trials: int,
        n_pruned: int,
        duration_s: int,
        all_trials: list,
    ) -> None:
        """Sauvegarde optuna_{strategy}.json dans results_dir. (E15)"""
        data = {
            "model":        self._model_name,
            "dataset":      self._dataset,
            "mode":         self._mode,
            "strategy":     strategy,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "n_trials":     n_trials,
            "n_pruned":     n_pruned,
            "duration_s":   duration_s,
            "best_trial":   best_trial,
            "top5":         top5,
            "worst_trial":  worst,
            "importance":   importance,
            "all_trials":   all_trials,
        }
        path = self._results_dir / f"optuna_{strategy}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        self.info(f"optuna_{strategy}.json sauvegardé → {path}")


# ══════════════════════════════════════════════════════════════════════════════
#  TESTS — MIT L1 + L2
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import tempfile
    import shutil

    print("=" * 60)
    print("TESTS core/tracker.py — MIT L1 + L2")
    print("=" * 60)

    cfg    = Config("restaurants")
    errors = []

    # ── T1 — TrackerError format ═══ ──────────────────────────────────────────
    try:
        try:
            raise TrackerError("test message", hint="test conseil")
        except TrackerError as e:
            msg = str(e)
            assert "═" in msg
            assert "TrackerError" in msg
            assert "test conseil" in msg
            print("[T1][OK] TrackerError format ═══")
    except Exception as e:
        print(f"[T1][!!] {e}"); errors.append("T1")

    # ── T2 — __repr__ ─────────────────────────────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        r = repr(tracker)
        assert "restaurants" in r
        assert "char_cnn" in r
        assert "parent_active=False" in r
        print(f"[T2][OK] __repr__ → {r}")
    except Exception as e:
        print(f"[T2][!!] {e}"); errors.append("T2")

    # ── T3 — start_parent_run() → run_id str non vide ────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        run_id  = tracker.start_parent_run()
        assert isinstance(run_id, str) and len(run_id) > 0
        assert tracker.get_run_id() == run_id
        print(f"[T3][OK] start_parent_run() → run_id={run_id[:8]}...")
        tracker.end_parent_run()
    except Exception as e:
        print(f"[T3][!!] {e}"); errors.append("T3")

    # ── T4 — start_child_run() nested=True ───────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        tracker.start_parent_run()
        child_id = tracker.start_child_run("bce")
        assert isinstance(child_id, str) and len(child_id) > 0
        assert child_id != tracker.get_run_id()
        print(f"[T4][OK] start_child_run('bce') → child_id={child_id[:8]}...")
        tracker.end_child_run()
        tracker.end_parent_run()
    except Exception as e:
        print(f"[T4][!!] {e}"); errors.append("T4")

    # ── T5 — start_child_run() sans parent → TrackerError ────────────────────
    try:
        tracker2 = Tracker(cfg, "char_cnn")
        raised = False
        try:
            tracker2.start_child_run("bce")
        except TrackerError:
            raised = True
        assert raised
        print("[T5][OK] start_child_run() sans parent → TrackerError")
    except Exception as e:
        print(f"[T5][!!] {e}"); errors.append("T5")

    # ── T6 — log_params() clés normales ──────────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        tracker.start_parent_run()
        params = {"lr": 1e-3, "hidden_dim": 128, "dropout": 0.3}
        tracker.log_params(params)
        print(f"[T6][OK] log_params() → {len(params)} clés loguées")
        tracker.end_parent_run()
    except Exception as e:
        print(f"[T6][!!] {e}"); errors.append("T6")

    # ── T7 — log_params() chunked > 100 clés ─────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        tracker.start_parent_run()
        big_params = {f"param_{i}": i for i in range(150)}
        tracker.log_params(big_params)
        print(f"[T7][OK] log_params() chunked — 150 clés sans crash")
        tracker.end_parent_run()
    except Exception as e:
        print(f"[T7][!!] {e}"); errors.append("T7")

    # ── T8 — log_epoch_metrics() step=epoch ──────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        tracker.start_parent_run()
        tracker.start_child_run("bce")
        metrics_ep = {
            "composite": 0.85, "auc": 0.88, "f1": 0.82,
            "recall": 0.80, "gap": 0.03, "loss_val": 0.25
        }
        tracker.log_epoch_metrics(metrics_ep, epoch=10)
        print("[T8][OK] log_epoch_metrics() — step=epoch sans crash")
        tracker.end_child_run()
        tracker.end_parent_run()
    except Exception as e:
        print(f"[T8][!!] {e}"); errors.append("T8")

    # ── T9 — log_summary_metrics() sur parent run ─────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        tracker.start_parent_run()
        tracker.log_summary_metrics({
            "best_composite": 0.87,
            "best_epoch": 23,
            "delta": -0.03
        })
        print("[T9][OK] log_summary_metrics() — best_composite + delta logués")
        tracker.end_parent_run()
    except Exception as e:
        print(f"[T9][!!] {e}"); errors.append("T9")

    # ── T10 — log_artifact() fichier JSON ────────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        tracker.start_parent_run()
        tracker.start_child_run("bce")

        with tempfile.NamedTemporaryFile(suffix=".json", mode="w",
                                         delete=False) as f:
            json.dump({"composite": 0.87, "auc": 0.88}, f)
            tmp_path = f.name

        tracker.log_artifact(tmp_path)
        os.unlink(tmp_path)
        print("[T10][OK] log_artifact() — fichier JSON logué")
        tracker.end_child_run()
        tracker.end_parent_run()
    except Exception as e:
        print(f"[T10][!!] {e}"); errors.append("T10")

    # ── T11 — end_child_run() même si exception (finally pattern) ────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        tracker.start_parent_run()
        crashed = False
        try:
            tracker.start_child_run("focal")
            raise RuntimeError("crash simulé training")
        except RuntimeError:
            crashed = True
        finally:
            tracker.end_child_run()

        assert crashed
        assert tracker._child_run_id is None
        print("[T11][OK] end_child_run() dans finally — child fermé malgré exception")
        tracker.end_parent_run()
    except Exception as e:
        print(f"[T11][!!] {e}"); errors.append("T11")

    # ── T12 — log_all_figures() dossier vide → warning pas crash ─────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        tracker.start_parent_run()
        tracker.start_child_run("contrastive")
        tracker.log_all_figures("/dossier/inexistant/")
        print("[T12][OK] log_all_figures() dossier inexistant → warning sans crash")
        tracker.end_child_run()
        tracker.end_parent_run()
    except Exception as e:
        print(f"[T12][!!] {e}"); errors.append("T12")

    # ── T13 — log_all_figures() avec PNG réels ────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        tracker.start_parent_run()
        tracker.start_child_run("triplet")

        tmp_dir = Path(tempfile.mkdtemp())
        for name in ["roc_curve.png", "confusion_matrix.png", "score_dist.png"]:
            (tmp_dir / name).write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

        tracker.log_all_figures(str(tmp_dir))
        shutil.rmtree(tmp_dir)
        print("[T13][OK] log_all_figures() — 3 PNG loggués sans crash")
        tracker.end_child_run()
        tracker.end_parent_run()
    except Exception as e:
        print(f"[T13][!!] {e}"); errors.append("T13")

    # ── T14 — get_params() → 5 clés exactes ──────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        params  = tracker.get_params()
        expected_keys = {
            "tracker_tracking_uri",
            "tracker_experiment",
            "tracker_model_name",
            "tracker_dataset",
            "tracker_mlflow_version",
        }
        assert set(params.keys()) == expected_keys, f"Clés manquantes : {expected_keys - set(params.keys())}"
        assert params["tracker_model_name"] == "char_cnn"
        assert params["tracker_dataset"]    == "restaurants"
        print(f"[T14][OK] get_params() — 5 clés exactes : {list(params.keys())}")
    except Exception as e:
        print(f"[T14][!!] {e}"); errors.append("T14")

    # ── T15 — dblp_acm holdout → child run "holdout" ────────────────────────
    try:
        cfg_dblp     = Config("dblp_acm")
        tracker_dblp = Tracker(cfg_dblp, "char_cnn")
        assert cfg_dblp.is_holdout()

        tracker_dblp.start_parent_run()
        child_id = tracker_dblp.start_child_run("holdout")
        assert isinstance(child_id, str)

        tracker_dblp.log_epoch_metrics(
            {"composite": 0.79, "auc": 0.82, "f1": 0.76, "recall": 0.74},
            epoch=0
        )
        tracker_dblp.log_summary_metrics({"delta": -0.04})
        tracker_dblp.end_child_run()
        tracker_dblp.end_parent_run()
        print("[T15][OK] dblp_acm holdout → child 'holdout' + epoch=0 + delta logué")
    except Exception as e:
        print(f"[T15][!!] {e}"); errors.append("T15")

    # ── T16 — mode="tuned" → _mode attribut correct ──────────────────────────
    try:
        tracker_t = Tracker(cfg, "char_cnn", mode="tuned")
        assert tracker_t._mode == "tuned"
        assert "tuned" in str(tracker_t._results_dir)
        print(f"[T16][OK] mode='tuned' → _mode={tracker_t._mode}  results_dir={tracker_t._results_dir}")
    except Exception as e:
        print(f"[T16][!!] {e}"); errors.append("T16")

    # ── T17 — save_run_report() → run_report.json créé ───────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn", mode="normal")
        results = {
            "bce":         {"composite": 0.87, "auc": 0.89, "status": "GOOD", "best_epoch": 24},
            "focal":       {"composite": 0.83, "auc": 0.85, "status": "GOOD", "best_epoch": 31},
            "contrastive": {"composite": 0.79, "auc": 0.81, "status": "WARN", "best_epoch": 18},
            "triplet":     {"composite": 0.81, "auc": 0.83, "status": "GOOD", "best_epoch": 27},
        }
        tracker.save_run_report(results)
        rp = tracker._results_dir / "run_report.json"
        assert rp.exists(), f"run_report.json non créé : {rp}"
        with open(rp) as f:
            data = json.load(f)
        assert data["best_loss"]   == "bce"
        assert data["mode"]        == "normal"
        assert data["model"]       == "char_cnn"
        assert "results_dir" in data
        print(f"[T17][OK] save_run_report() → run_report.json  best_loss={data['best_loss']}  decision={data['decision']}")
    except Exception as e:
        print(f"[T17][!!] {e}"); errors.append("T17")

    # ── T18 — print_loss_summary() sans crash ────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        tracker.print_loss_summary("bce", {
            "composite": 0.87, "auc": 0.89, "f1": 0.85,
            "gap": 0.04, "status": "GOOD", "best_epoch": 24,
        })
        print("[T18][OK] print_loss_summary() sans crash")
    except Exception as e:
        print(f"[T18][!!] {e}"); errors.append("T18")

    # ── T19 — _compute_decision() seuils ─────────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        assert tracker._compute_decision(0.90, {}) == "DEPLOY"
        assert tracker._compute_decision(0.80, {}) == "REVIEW"
        assert tracker._compute_decision(0.60, {}) == "REJECT"
        print("[T19][OK] _compute_decision() → DEPLOY / REVIEW / REJECT")
    except Exception as e:
        print(f"[T19][!!] {e}"); errors.append("T19")

    # ── T20 — _format_bar ─────────────────────────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        bar = tracker._format_bar(40, 100)
        assert len(bar) == _BAR_WIDTH
        assert bar.count(_BAR_FULL) == 8   # 40% de 20
        print(f"[T20][OK] _format_bar(40,100) → {bar}")
    except Exception as e:
        print(f"[T20][!!] {e}"); errors.append("T20")

    # ── T21 — _format_time ────────────────────────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        assert tracker._format_time(742)  == "00:12:22"
        assert tracker._format_time(3661) == "01:01:01"
        print("[T21][OK] _format_time(742)→00:12:22  _format_time(3661)→01:01:01")
    except Exception as e:
        print(f"[T21][!!] {e}"); errors.append("T21")

    # ── T22 — _compute_eta ────────────────────────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        eta = tracker._compute_eta(elapsed=100.0, done=40, total=100)
        assert abs(eta - 150.0) < 0.1
        print(f"[T22][OK] _compute_eta(100, 40, 100) → {eta:.1f}s  (attendu 150.0)")
    except Exception as e:
        print(f"[T22][!!] {e}"); errors.append("T22")

    # ── T23 — log_epoch_progress sans crash ───────────────────────────────────
    try:
        tracker2 = Tracker(cfg, "char_cnn", mode="normal")
        tracker2._current_loss = "bce"
        tracker2._loss_index   = 1
        tracker2._total_losses = 4
        ep_metrics = {
            "composite_val": 0.821, "auc_val": 0.847,
            "f1_val": 0.819, "gap": 0.028, "status": "GOOD",
        }
        tracker2.log_epoch_progress(
            epoch=24, epoch_max=60,
            elapsed=252.0, metrics=ep_metrics, is_best=False
        )
        print("[T23][OK] log_epoch_progress() sans crash + \\r overwrite")
    except Exception as e:
        print(f"[T23][!!] {e}"); errors.append("T23")

    # ── T24 — log_batch_progress sans crash ───────────────────────────────────
    try:
        tracker2.log_batch_progress(
            batch=128, batch_max=312,
            epoch=24, epoch_max=60,
            loss_val=0.312, elapsed_batch=18.4
        )
        print("[T24][OK] log_batch_progress() sans crash")
    except Exception as e:
        print(f"[T24][!!] {e}"); errors.append("T24")

    # ── T25 — start_optuna sans crash ─────────────────────────────────────────
    try:
        search_space = {
            "lr":         "[1e-4 → 1e-2] log",
            "hidden_dim": "[64, 96, 128, 192, 256]",
            "dropout":    "[0.1 → 0.5]",
            "batch_size": "[16, 32, 48, 64]",
        }
        tracker2.start_optuna(
            strategy="bce_focal", n_trials=50,
            timeout=300, search_space=search_space
        )
        print("[T25][OK] start_optuna() → header + espace de recherche affiché")
    except Exception as e:
        print(f"[T25][!!] {e}"); errors.append("T25")

    # ── T26 — log_trial_progress is_best=True → box détaillée ────────────────
    try:
        trial_metrics = {
            "composite": 0.831, "auc": 0.847, "f1": 0.819,
            "precision": 0.834, "gap": 0.028, "status": "GOOD",
        }
        trial_params = {"lr": 0.00042, "hidden_dim": 192, "dropout": 0.25, "batch_size": 48}
        tracker2.log_trial_progress(
            trial_n=21, n_trials=50, metrics=trial_metrics,
            params=trial_params, is_best=True,
            elapsed=494.0, best_so_far=0.831
        )
        assert len(tracker2._optuna_trials_log) == 1
        assert tracker2._optuna_trials_log[0]["is_best"] == True
        print("[T26][OK] log_trial_progress is_best=True → box + accumulé dans _optuna_trials_log")
    except Exception as e:
        print(f"[T26][!!] {e}"); errors.append("T26")

    # ── T27 — end_optuna → optuna_bce_focal.json créé et valide ──────────────
    try:
        best_trial_data = {
            "trial_n": 21, "composite": 0.863, "auc": 0.881,
            "f1": 0.849, "precision": 0.862, "recall": 0.837,
            "accuracy": 0.901, "gap": 0.024, "params": trial_params,
        }
        importance_data = {"lr": 0.89, "hidden_dim": 0.61, "dropout": 0.31, "batch_size": 0.14}
        tracker2.end_optuna(
            best_trial=best_trial_data, importance=importance_data,
            strategy="bce_focal", n_pruned=3
        )
        optuna_path = tracker2._results_dir / "optuna_bce_focal.json"
        assert optuna_path.exists(), f"!! optuna_bce_focal.json non créé"
        with open(optuna_path) as f:
            opt_data = json.load(f)
        assert opt_data["best_trial"]["composite"] == 0.863
        assert opt_data["strategy"]   == "bce_focal"
        assert "top5"       in opt_data
        assert "importance" in opt_data
        assert "all_trials" in opt_data
        print("[T27][OK] end_optuna() → optuna_bce_focal.json valide + top5 + importance")
    except Exception as e:
        print(f"[T27][!!] {e}"); errors.append("T27")

    # ── Résultat ──────────────────────────────────────────────────────────────
    n_ok = 27 - len(errors)
    print("=" * 64)
    if not errors:
        print(f"RÉSULTAT : 27/27 tests [OK]")
        print("✅ tracker.py v1.2 VALIDÉ ✅")
    else:
        print(f"RÉSULTAT : {n_ok}/27 tests [OK]  —  échecs : {errors}")
        print("❌ Corriger avant de continuer")
    print("=" * 64)
