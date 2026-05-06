# ==============================================================================
#  Fichier   : core/tracker.py
#  Rôle      : Interface unique MLflow — parent/child runs, log params/metrics/
#              artifacts/figures, logger unifié console + fichier run.log
#  Version   : v1.0
#  Dépend de : core/config.py, mlflow, logging, pathlib, colorama (optionnel)
#  Utilisé   : core/trainer.py  ← seul appelant (PAS tuner.py)
#  MIT L1    : Reproductibilité (run_id unique tracé), Empirical evaluation
#              (métriques loguées par epoch), Early Stopping (best_epoch logué),
#              Overfitting SUIVI (gap logué — calculé par evaluator.py)
#  MIT L2    : Généralisation cross-domain (delta logué), nested runs MLflow
#  Note      : device non utilisé — tracker.py ne manipule pas de tenseurs
#  STATUT    : ✅ COMPLETED
#  [C1] tracker ≠ tuner — zéro dépendance (couche 3 indépendants)
#  [C2] run.log → results/{dataset}/run.log (pas dans normal/ ni tuned/)
#  [C3] finally: end_child_run() obligatoire dans trainer.py (validé T11)
#  [C4] get_params() → 5 clés tracker exactes définies
#  [C5] Tracker LOGUE le gap — evaluator.py le CALCULE (doc MIT corrigée)
# ==============================================================================

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

import logging
import json
from pathlib import Path
from typing import Optional

import mlflow
import mlflow.pytorch

from core.config import Config

# MIT L1 — Reproductibilité : colorama import défensif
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

_SEP = "═" * 60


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

    def __init__(self, cfg: Config, model_name: str) -> None:
        self._cfg         = cfg
        self._model_name  = model_name
        self._dataset     = cfg.dataset_name

        # MIT L1 — Reproductibilité : tracking_uri depuis YAML via Config
        self._tracking_uri    = cfg.get("mlflow", "tracking_uri",    default="./mlruns")
        self._experiment_name = cfg.get("mlflow", "experiment_name", default=f"record_linkage_{self._dataset}")

        # État runs
        self._parent_run_id: Optional[str] = None
        self._child_run_id:  Optional[str] = None

        # Logger unifié
        self._logger = self._build_logger()

        # MLflow setup
        mlflow.set_tracking_uri(self._tracking_uri)
        mlflow.set_experiment(self._experiment_name)

        self.info(f"Tracker initialisé — dataset={self._dataset} model={self._model_name}")
        self.info(f"MLflow tracking_uri={self._tracking_uri} experiment={self._experiment_name}")


    # ── Logger unifié ─────────────────────────────────────────────────────────

    def _build_logger(self) -> logging.Logger:
        """Logger fichier (results/{dataset}/run.log) + console."""
        logger = logging.getLogger(f"tracker.{self._dataset}.{self._model_name}")
        logger.setLevel(logging.DEBUG)

        if logger.handlers:
            return logger

        formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

        # Handler console
        ch = logging.StreamHandler()
        ch.setLevel(logging.DEBUG)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        # Handler fichier — results/{dataset}/run.log
        # [C2] : run.log dans results/{dataset}/, pas dans normal/ ni tuned/
        log_dir = Path(self._cfg.get("results", "normal_dir", default=f"results/{self._dataset}/normal"))
        log_dir = log_dir.parent          # remonte à results/{dataset}/
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "run.log"

        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        return logger

    def info(self, msg: str) -> None:
        """Log INFO — vert console si colorama."""
        if _COLORAMA:
            print(Fore.GREEN + f"[INFO]  {msg}")
        self._logger.info(msg)

    def warning(self, msg: str) -> None:
        """Log WARNING — jaune console si colorama."""
        if _COLORAMA:
            print(Fore.YELLOW + f"[WARN]  {msg}")
        self._logger.warning(msg)

    def error(self, msg: str) -> None:
        """Log ERROR — rouge console si colorama."""
        if _COLORAMA:
            print(Fore.RED + f"[ERROR] {msg}")
        self._logger.error(msg)


    # ── Parent Run ────────────────────────────────────────────────────────────

    def start_parent_run(self) -> str:
        """
        Crée le parent run MLflow pour ce modèle.
        MIT L1 — Reproductibilité : chaque run a un ID unique tracé.

        Returns:
            run_id (str) — ID unique MLflow du parent run
        """
        run = mlflow.start_run(run_name=self._model_name)
        self._parent_run_id = run.info.run_id
        self.info(f"Parent run démarré : {self._model_name} (run_id={self._parent_run_id[:8]}...)")
        return self._parent_run_id

    def end_parent_run(self) -> None:
        """Ferme le parent run MLflow proprement."""
        mlflow.end_run()
        self.info(f"Parent run terminé : {self._model_name}")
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

        run_name = f"{self._model_name}_{loss_name}"
        # MIT L2 — nested=True : child rattaché au parent dans l'UI
        run = mlflow.start_run(run_name=run_name, nested=True)
        self._child_run_id = run.info.run_id
        self.info(f"  Child run démarré : {run_name} (run_id={self._child_run_id[:8]}...)")
        return self._child_run_id

    def end_child_run(self) -> None:
        """
        Ferme le child run MLflow.
        [C3] — trainer.py DOIT appeler cette méthode dans un bloc finally:
               pour garantir la fermeture même en cas d'exception.
        """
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

        # Convertir toutes les valeurs en str (MLflow exige str ou numérique)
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
        Logue les métriques finales sur le parent run (pas de step=).
        Typiquement : best_composite, best_epoch, delta (généralisation).

        MIT L1 — Early Stopping : best_epoch tracé
        MIT L2 — Généralisation : delta cross-domain tracé
        """
        safe = {k: float(v) for k, v in metrics.items() if v is not None}
        mlflow.log_metrics(safe)
        self.info(f"  log_summary_metrics() : {list(safe.keys())}")


    # ── Log Métriques par Epoch ───────────────────────────────────────────────

    def log_epoch_metrics(self, metrics: dict, epoch: int) -> None:
        """
        Logue les métriques d'évaluation à chaque epoch dans le child run.
        step=epoch → MLflow trace la courbe dans le temps.

        MIT L1 — Empirical evaluation : métriques réelles par epoch
        MIT L1 — Overfitting tracking : gap logué (calculé par evaluator.py)
        [C5] : Tracker LOGUE le gap — evaluator.py le CALCULE

        Args:
            metrics : dict depuis evaluator.evaluate()
                      clés attendues : composite, auc, f1, recall,
                                       gap (float|None), loss_val (float|None)
            epoch   : epoch courante (step MLflow)
        """
        log_dict = {}

        # Métriques principales
        for key in ("composite", "auc", "f1", "recall", "precision"):
            if key in metrics and metrics[key] is not None:
                log_dict[f"{key}_val"] = float(metrics[key])

        # Gap train/val — MIT L1 Overfitting
        if "gap" in metrics and metrics["gap"] is not None:
            log_dict["gap"] = float(metrics["gap"])

        # Loss brute si disponible
        if "loss_val" in metrics and metrics["loss_val"] is not None:
            log_dict["loss_val"] = float(metrics["loss_val"])

        if log_dict:
            # step=epoch → courbe temporelle dans MLflow UI
            mlflow.log_metrics(log_dict, step=epoch)


    # ── Log Artifacts ─────────────────────────────────────────────────────────

    def log_artifact(self, path: str) -> None:
        """
        Logue un fichier artifact dans le run courant.
        Utilisation : metrics_{loss}.json, predictions_best.csv
        """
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

        viz/plots.py génère les 13 PNG → trainer appelle log_all_figures()
        MIT L1 — Reproductibilité : tous les graphiques archivés par run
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


    # ── Utils ──────────────────────────────────────────────────────────────────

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


# ══════════════════════════════════════════════════════════════════════════════
#  TESTS — MIT L1 + L2
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import tempfile
    import shutil

    print("=" * 60)
    print("TESTS core/tracker.py — MIT L1 + L2")
    print("=" * 60)

    # ── Setup : Config restaurants ────────────────────────────────────────────
    cfg = Config("restaurants")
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
        run_id = tracker.start_parent_run()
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
        assert child_id != tracker.get_run_id()   # child ≠ parent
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
        tracker.log_params(params)   # ne doit pas crasher
        print(f"[T6][OK] log_params() → {len(params)} clés loguées")
        tracker.end_parent_run()
    except Exception as e:
        print(f"[T6][!!] {e}"); errors.append("T6")

    # ── T7 — log_params() chunked > 100 clés ─────────────────────────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        tracker.start_parent_run()
        big_params = {f"param_{i}": i for i in range(150)}
        tracker.log_params(big_params)   # 2 chunks → pas de crash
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
        tracker.log_epoch_metrics(metrics_ep, epoch=10)   # pas de crash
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
        # [C3] : valide que end_child_run() ferme proprement même après crash
        tracker = Tracker(cfg, "char_cnn")
        tracker.start_parent_run()
        crashed = False
        try:
            tracker.start_child_run("focal")
            raise RuntimeError("crash simulé training")
        except RuntimeError:
            crashed = True
        finally:
            tracker.end_child_run()   # DOIT toujours s'exécuter

        assert crashed
        assert tracker._child_run_id is None   # child bien fermé
        print("[T11][OK] end_child_run() dans finally — child fermé malgré exception")
        tracker.end_parent_run()
    except Exception as e:
        print(f"[T11][!!] {e}"); errors.append("T11")

    # ── T12 — log_all_figures() dossier vide → warning pas crash ─────────────
    try:
        tracker = Tracker(cfg, "char_cnn")
        tracker.start_parent_run()
        tracker.start_child_run("contrastive")
        tracker.log_all_figures("/dossier/inexistant/")   # warning, pas crash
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
        params = tracker.get_params()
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
        cfg_dblp = Config("dblp_acm")
        tracker_dblp = Tracker(cfg_dblp, "char_cnn")
        assert cfg_dblp.is_holdout()

        tracker_dblp.start_parent_run()
        child_id = tracker_dblp.start_child_run("holdout")
        assert isinstance(child_id, str)

        # Pour dblp_acm : epoch=0 (test unique, pas de boucle training)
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

    # ── Résultat ──────────────────────────────────────────────────────────────
    n_ok = 15 - len(errors)
    print("=" * 60)
    if not errors:
        print(f"RÉSULTAT : 15/15 tests [OK]")
        print("✅ tracker.py VALIDÉ — prêt pour tuner.py [11/27]")
    else:
        print(f"RÉSULTAT : {n_ok}/15 tests [OK]  —  échecs : {errors}")
        print("❌ Corriger avant de continuer")
    print("=" * 60)