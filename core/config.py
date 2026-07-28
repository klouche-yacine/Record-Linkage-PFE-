# ==============================================================================
#  Fichier    : core/config.py
#  Rôle       : Charge un YAML dataset et expose TOUTES les valeurs
#               via des méthodes typées — SEUL fichier qui lit les YAML
#               Tous les autres fichiers core/ + models/ passent par lui
#  Dépend de  : config/*.yaml (couche 1)
#  Utilisé par: core/preprocessor.py, core/dataset.py, core/losses.py,
#               core/trainer.py, core/evaluator.py, core/tracker.py,
#               models/*.py, viz/plots.py
#  MIT L1     : seed=42, threshold par modèle, Confidence Score,
#               Empirical Loss, Early Stopping, Dropout, Weight Decay
#  MIT L2     : PAD mask, Contrastive, Triplet, Hard Mining, R-Drop,
#               Gradient Clipping, Gradient Accumulation, Warmup,
#               CosineAnnealing, BOS/EOS, Cross-domain, Semi-hard
#  STATUT     : ✅ COMPLET
#  CORRECTIONS: C_device — output_dir injecte device_label (cpu/gpu/mps)
#                    results/cpu/restaurants/ | results/gpu/... | results/mps/...
#                    cache_dir reste indépendant du device (vocab partagé)
#               C3 — get_viz_plots() lit "plots" directement à la racine YAML
#                    (pas sous "viz" — section inexistante dans les YAML)
# ==============================================================================

import os
import yaml
from pathlib import Path
from typing import Any, Optional


# ──────────────────────────────────────────────────────────────────────────────
# EXCEPTION CUSTOM
# Message clair → clé + section + fichier + conseil
# ──────────────────────────────────────────────────────────────────────────────
class ConfigError(Exception):
    """
    Levée quand une clé ou section est absente dans le YAML.
    Message clair → évite les KeyError silencieux.
    """
    def __init__(self, message: str, yaml_file: str = "", hint: str = ""):
        full = f"\n{'═'*60}\n"
        full += f"  ConfigError : {message}\n"
        if yaml_file:
            full += f"  Fichier     : {yaml_file}\n"
        if hint:
            full += f"  Conseil     : {hint}\n"
        full += f"{'═'*60}"
        super().__init__(full)


# ──────────────────────────────────────────────────────────────────────────────
# CONFIG DIR
# ──────────────────────────────────────────────────────────────────────────────
CONFIG_DIR = Path(__file__).parent.parent / "config"

VALID_DATASETS = ["restaurants", "amazon_google", "dblp_acm"]

VALID_LOSSES = ["bce", "focal", "contrastive", "triplet"]

# mapping loss → clé tuning_best
LOSS_TO_TUNING_KEY = {
    "bce":         "bce_focal",
    "focal":       "bce_focal",
    "contrastive": "contrastive",
    "triplet":     "triplet",
}

# P6 — Threshold PER-LOSS × PER-DATASET, plage [0.70, 0.95] (spécification projet).
# Bornes dures : toute valeur YAML hors plage est refusée par _validate().
THRESHOLD_MIN = 0.70
THRESHOLD_MAX = 0.95

# Défauts per-loss si threshold_{loss} absent du YAML.
# BCE/focal → scores calibrés (seuil haut) · contrastive/triplet → scores
# comprimés (seuil bas). Utilisés seulement en dernier recours (fallback final).
THRESHOLD_DEFAULTS_BY_LOSS = {
    "bce":         0.80,
    "focal":       0.78,
    "contrastive": 0.72,
    "triplet":     0.72,
}


# ──────────────────────────────────────────────────────────────────────────────
# SÉLECTION DEVICE — helper PARTAGÉ (main.py + tous les models/*.py)
# Source de vérité unique : injecte TORCH_DEVICE + TORCH_NUM_WORKERS dans l'env.
# Le device_label en découle → mlruns/{device} + results/{device} cohérents,
# que le run soit lancé depuis main.py ou depuis models/<model>.py directement.
# ──────────────────────────────────────────────────────────────────────────────
def select_device_interactive(force: bool = False) -> str:
    """
    Demande cpu / cuda / mps et écrit TORCH_DEVICE + TORCH_NUM_WORKERS dans os.environ.

    À appeler AVANT toute instanciation de Config() ou de modèle.

    Choix :
      [1] cpu  → TORCH_DEVICE=cpu,  TORCH_NUM_WORKERS=0  (Mac M1 — stable)
      [2] cuda → TORCH_DEVICE=cuda, TORCH_NUM_WORKERS=4  (Dell GPU)
      [3] mps  → TORCH_DEVICE=mps,  TORCH_NUM_WORKERS=0  (Mac M1 GPU)

    Parameters
    ----------
    force : bool
        False → si TORCH_DEVICE déjà défini, ne redemande pas (skip).
        True  → redemande même si déjà défini.

    Returns
    -------
    str : le device choisi ("cpu" | "cuda" | "mps").
    """
    if not force and "TORCH_DEVICE" in os.environ:
        return os.environ["TORCH_DEVICE"]

    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        mps_ok  = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
    except Exception:
        cuda_ok = mps_ok = False

    print()
    print("─" * 50)
    print("  SÉLECTION MACHINE / DEVICE")
    print("─" * 50)
    print("  [1] CPU   — Mac M1 / usage général (stable, num_workers=0)")
    print(f"  [2] CUDA  — Dell GPU ({'✅ disponible' if cuda_ok else '❌ non disponible'}, num_workers=4)")
    print(f"  [3] MPS   — Mac M1 GPU ({'✅ disponible' if mps_ok else '❌ non disponible'}, num_workers=0)")
    print("─" * 50)

    device_map = {"1": ("cpu", "0"), "2": ("cuda", "4"), "3": ("mps", "0")}
    try:
        choice = input("  → Votre choix [1/2/3, défaut=1] : ").strip() or "1"
    except (KeyboardInterrupt, EOFError):
        choice = "1"

    dev, nw = device_map.get(choice, ("cpu", "0"))
    os.environ["TORCH_DEVICE"]      = dev
    os.environ["TORCH_NUM_WORKERS"] = nw
    print(f"  → TORCH_DEVICE={dev}  TORCH_NUM_WORKERS={nw}")
    print("─" * 50)
    return dev


# ──────────────────────────────────────────────────────────────────────────────
# CLASSE CONFIG
# ──────────────────────────────────────────────────────────────────────────────
class Config:
    """
    Charge un YAML dataset et expose toutes les valeurs.

    Usage :
        cfg = Config("restaurants")
        lr  = cfg.get_training("char_cnn", "learning_rate")
        thr = cfg.get("metric", "threshold")
    """

    def __init__(self, dataset_name: str, strict: bool = True):
        """
        Parameters
        ----------
        dataset_name : str
            "restaurants" | "amazon_google" | "dblp_acm"
        strict : bool
            True  → valide required_sections + required_models
            False → charge sans valider (tests unitaires)
        """
        if dataset_name not in VALID_DATASETS:
            raise ConfigError(
                f"dataset '{dataset_name}' inconnu",
                hint=f"Valeurs valides : {VALID_DATASETS}"
            )

        self._dataset_name = dataset_name
        self._strict       = strict
        self._yaml_path    = CONFIG_DIR / f"{dataset_name}.yaml"
        self._cfg          = {}

        # [ROBUST-B] État k-fold (runtime, posé par le CV runner — pas dans le YAML).
        # cv_fold_idx=None → split unique normal. int → split du fold k sur K folds.
        self.cv_fold_idx: Optional[int] = None
        self.cv_n_folds:  Optional[int] = None

        self._load_yaml()

        if strict:
            self._validate()

    # ──────────────────────────────────────────────────────────────────────────
    # MÉTHODES PRIVÉES
    # ──────────────────────────────────────────────────────────────────────────
    def _load_yaml(self) -> None:
        """Charge le YAML depuis config/. Lève ConfigError si absent."""
        if not self._yaml_path.exists():
            raise ConfigError(
                f"Fichier YAML introuvable : {self._yaml_path}",
                hint="Lancer generate_configs.py pour valider"
            )
        with open(self._yaml_path, "r", encoding="utf-8") as f:
            self._cfg = yaml.safe_load(f)

        if not self._cfg:
            raise ConfigError(
                f"YAML vide : {self._yaml_path}",
                hint="Vérifier le contenu du fichier"
            )

    def _validate(self) -> None:
        """
        Valide required_sections et required_models.
        MIT L1 : reproductibilité → seed=42 obligatoire
        """
        required_sections = (
            self._cfg.get("validation", {})
            .get("required_sections", [])
        )
        required_models = (
            self._cfg.get("validation", {})
            .get("required_models", [])
        )

        # Sections
        missing_sections = [
            s for s in required_sections
            if s not in self._cfg
        ]
        if missing_sections:
            raise ConfigError(
                f"Sections manquantes : {missing_sections}",
                yaml_file=str(self._yaml_path),
                hint="Lancer : python config/generate_configs.py"
            )

        # Modèles
        models = self._cfg.get("models", {})
        missing_models = [
            m for m in required_models
            if m not in models
        ]
        if missing_models:
            raise ConfigError(
                f"Modèles manquants : {missing_models}",
                yaml_file=str(self._yaml_path),
                hint="Lancer : python config/generate_configs.py"
            )

        # MIT L1 : seed=42 obligatoire
        seed = self._cfg.get("global", {}).get("seed")
        if seed != 42:
            raise ConfigError(
                f"global.seed = {seed} → doit être 42",
                yaml_file=str(self._yaml_path),
                hint="MIT L1 : seed=42 → reproductibilité totale"
            )

        # metric.threshold présent et numérique
        threshold = self._cfg.get("metric", {}).get("threshold")
        if threshold is None:
            raise ConfigError(
                "metric.threshold absent",
                yaml_file=str(self._yaml_path),
                hint="Ajouter metric.threshold (ex: 0.8) dans le YAML"
            )
        if not isinstance(threshold, (int, float)):
            raise ConfigError(
                f"metric.threshold = {threshold!r} → doit être un nombre",
                yaml_file=str(self._yaml_path),
                hint="Valeurs typiques : 0.75, 0.80, 0.85"
            )

        # P6 — Validation thresholds PER-LOSS [0.70, 0.95] (spécification projet)
        # Tout threshold (per-modèle ou threshold_{loss}) doit être dans la plage.
        for m_name, m_cfg in models.items():
            training = m_cfg.get("training", {})
            for key, val in training.items():
                if key != "threshold" and not key.startswith("threshold_"):
                    continue
                if val is None:
                    continue
                if not isinstance(val, (int, float)):
                    raise ConfigError(
                        f"models.{m_name}.training.{key} = {val!r} → doit être un nombre",
                        yaml_file=str(self._yaml_path),
                        hint="threshold per-loss : nombre dans [0.70, 0.95]"
                    )
                if not (THRESHOLD_MIN <= float(val) <= THRESHOLD_MAX):
                    raise ConfigError(
                        f"models.{m_name}.training.{key} = {val} hors plage [0.70, 0.95]",
                        yaml_file=str(self._yaml_path),
                        hint="P6 spécification projet : threshold per-loss obligatoirement dans [0.70, 0.95]"
                    )

    def _resolve_dot(self, data: dict, key: str, default: Any = None) -> Any:
        """
        Résout une clé dot notation dans un dict.
        "char.max_len" → data["char"]["max_len"]
        """
        try:
            for part in key.split("."):
                data = data[part]
            return data
        except (KeyError, TypeError):
            return default

    # ──────────────────────────────────────────────────────────────────────────
    # PROPRIÉTÉS DIRECTES
    # MIT L1 : seed, device, dataset_name → accès direct sans get()
    # ──────────────────────────────────────────────────────────────────────────
    @property
    def dataset_name(self) -> str:
        """Nom du dataset : 'restaurants' | 'amazon_google' | 'dblp_acm'"""
        return self._dataset_name

    @property
    def device_label(self) -> str:
        """
        Label court du device pour les sous-dossiers de résultats.
        cpu → 'cpu'  |  cuda / cuda:0 → 'gpu'  |  mps → 'mps'
        Permet de séparer les runs Mac CPU / Mac MPS / Dell GPU dans results/.
        """
        dev = self.device.lower()
        if dev.startswith("cuda"):
            return "gpu"
        if dev == "mps":
            return "mps"
        return "cpu"

    @property
    def output_dir(self) -> Path:
        """
        Dossier racine des résultats avec sous-dossier device.
        results/cpu/restaurants/  |  results/gpu/restaurants/  |  results/mps/restaurants/
        base.parent / device_label / base.name — préserve la hiérarchie YAML.
        """
        base = Path(self._cfg["results"]["output_dir"])
        return base.parent / self.device_label / base.name

    @property
    def mlflow_tracking_uri(self) -> str:
        """
        URI MLflow isolé par device.
        mlruns/cpu/  |  mlruns/gpu/  |  mlruns/mps/
        base lue depuis YAML mlflow.tracking_uri + sous-dossier device_label.
        """
        base = self._cfg.get("mlflow", {}).get("tracking_uri", "./mlruns").rstrip("/")
        return f"{base}/{self.device_label}"

    @property
    def mlflow_experiment(self) -> str:
        """Nom expérience MLflow : 'record_linkage_restaurants'"""
        return self._cfg["mlflow"]["experiment_name"]

    @property
    def seed(self) -> int:
        """MIT L1 : seed=42 → reproductibilité totale"""
        return self._cfg["global"]["seed"]

    @property
    def device(self) -> str:
        """'cpu' | 'cuda' | 'mps' — env var TORCH_DEVICE override le YAML (multi-machine)"""
        return os.getenv("TORCH_DEVICE", self._cfg["global"]["device"])

    @property
    def num_workers(self) -> int:
        """
        DataLoader num_workers — env var TORCH_NUM_WORKERS override le YAML.
        Mac M1 (spawn) → 0  ·  Dell CUDA (fork) → 4
        MIT L1 : reproductibilité — 0 évite les aléas multiprocess
        """
        default = self._cfg.get("global", {}).get("num_workers", 0)
        return int(os.getenv("TORCH_NUM_WORKERS", str(default)))

    # ──────────────────────────────────────────────────────────────────────────
    # LECTURE GÉNÉRIQUE
    # ──────────────────────────────────────────────────────────────────────────
    def get(self, section: str, key: str, default: Any = None) -> Any:
        """
        Lit une valeur depuis le YAML.
        Supporte dot notation : cfg.get("preprocessor", "cache.enabled")

        Parameters
        ----------
        section : str  Section YAML (ex: "metric", "preprocessor")
        key     : str  Clé simple ou dot notation (ex: "char.max_len")
        default : Any  Valeur retournée si absent

        Returns
        -------
        Valeur ou default
        """
        section_data = self._cfg.get(section)
        if section_data is None:
            if default is not None:
                return default
            raise ConfigError(
                f"Section '{section}' absente",
                yaml_file=str(self._yaml_path),
                hint="Lancer : python config/generate_configs.py"
            )
        return self._resolve_dot(section_data, key, default)

    def get_model_list(self) -> list:
        """
        Retourne la liste des 11 modèles définis dans models:.
        ['tfidf', 'char_cnn', 'ngram_cnn', ...]
        """
        return list(self._cfg.get("models", {}).keys())

    # ──────────────────────────────────────────────────────────────────────────
    # LECTURE MODÈLES — HIÉRARCHIE 3 NIVEAUX
    # MIT L1 : training_defaults → fallback global
    # ──────────────────────────────────────────────────────────────────────────
    def get_training(
        self,
        model_name: str,
        key: str,
        loss: Optional[str] = None,
        default: Any = None
    ) -> Any:
        """
        Lit un paramètre d'entraînement avec hiérarchie 3 niveaux :
          1. models.<model>.training.<key>       ← spécifique modèle
          2. training_defaults.<key>             ← défaut global
          3. default                             ← fallback final

        Si loss fourni → cherche d'abord dans tuning_best.<loss_key>
        MIT L1 : hiérarchie garantit que training_defaults sert de base

        Parameters
        ----------
        model_name : str  Nom du modèle (ex: "char_cnn")
        key        : str  Paramètre (ex: "learning_rate")
        loss       : str  Loss optionnelle → cherche tuning_best d'abord
        default    : Any  Fallback final
        """
        models = self._cfg.get("models", {})
        if model_name not in models:
            raise ConfigError(
                f"Modèle '{model_name}' absent dans models:",
                yaml_file=str(self._yaml_path),
                hint=f"Modèles disponibles : {list(models.keys())}"
            )

        training = models[model_name].get("training", {})
        defaults = self._cfg.get("training_defaults", {})

        # Si loss fourni → cherche tuning_best d'abord
        if loss is not None:
            tuning_key = LOSS_TO_TUNING_KEY.get(loss)
            if tuning_key:
                tuning_best = (
                    models[model_name]
                    .get("tuning_best", {})
                    .get(tuning_key, {})
                )
                if tuning_best and key in tuning_best:
                    return tuning_best[key]

        # Niveau 1 → training spécifique modèle
        if key in training:
            return training[key]

        # Niveau 2 → training_defaults
        if key in defaults:
            return defaults[key]

        # Niveau 3 → fallback
        return default

    def get_tuned(
        self,
        model_name: str,
        key: str,
        loss: str,
        default: Any = None
    ) -> Any:
        """
        Lit un paramètre depuis tuning_best si disponible.
        Fallback automatique vers get_training() si tuning_best vide.

        MIT L2 : après Optuna → tuning_best écrase training
        Utilisé par trainer.py en mode tuned

        Parameters
        ----------
        model_name : str  Nom du modèle
        key        : str  Paramètre
        loss       : str  "bce" | "focal" | "contrastive" | "triplet"
        default    : Any  Fallback final
        """
        tuning_key = LOSS_TO_TUNING_KEY.get(loss)
        if tuning_key is None:
            return self.get_training(model_name, key, default=default)

        models = self._cfg.get("models", {})
        if model_name not in models:
            return default

        tuning_best = (
            models[model_name]
            .get("tuning_best", {})
            .get(tuning_key, {})
        )

        # tuning_best non vide → retourne valeur si présente
        if tuning_best and key in tuning_best:
            return tuning_best[key]

        # Fallback → get_training sans loss (évite boucle infinie)
        return self.get_training(model_name, key, default=default)

    def get_threshold(self, model_name: str, loss: Optional[str] = None) -> float:
        """
        P6 — Threshold PER-LOSS × PER-DATASET, plage [0.70, 0.95].

        Hiérarchie de résolution :
          1. models.{model}.training.threshold_{loss}   ← per-loss (nouveau système)
          2. models.{model}.training.threshold          ← per-modèle (rétro-compat)
          3. metric.threshold                            ← global YAML
          4. THRESHOLD_DEFAULTS_BY_LOSS[loss]            ← défaut per-loss
          5. 0.80                                        ← fallback absolu

        La valeur retournée est garantie dans [0.70, 0.95] (clampée + warning si
        désalignement YAML — la validation dure est faite par _validate()).

        MIT L1 — Calibration : chaque loss a sa distribution de scores propre
        (BCE/focal calibrés ~0.78-0.85, contrastive/triplet comprimés ~0.70-0.75).

        Parameters
        ----------
        model_name : str  Nom du modèle (ex: "char_lstm")
        loss       : str  "bce"|"focal"|"contrastive"|"triplet" — None → per-modèle
        """
        models = self._cfg.get("models", {})
        training = models.get(model_name, {}).get("training", {})

        val = None
        # Niveau 1 — threshold_{loss}
        if loss is not None:
            val = training.get(f"threshold_{loss}")
        # Niveau 2 — threshold per-modèle
        if val is None:
            val = training.get("threshold")
        # Niveau 3 — global
        if val is None:
            val = self._cfg.get("metric", {}).get("threshold")
        # Niveau 4 — défaut per-loss
        if val is None and loss is not None:
            val = THRESHOLD_DEFAULTS_BY_LOSS.get(loss)
        # Niveau 5 — fallback absolu
        if val is None:
            val = 0.80

        val = float(val)
        # Clamp défensif (la validation dure est dans _validate())
        if val < THRESHOLD_MIN:
            val = THRESHOLD_MIN
        elif val > THRESHOLD_MAX:
            val = THRESHOLD_MAX
        return val

    # ──────────────────────────────────────────────────────────────────────────
    # CHEMINS RÉSULTATS
    # Structure : results/<dataset>/<model>/normal|tuned/<loss>/
    # ──────────────────────────────────────────────────────────────────────────
    def _build_run_dir(
        self,
        model_name: str,
        loss: str,
        mode: str
    ) -> Path:
        """
        Construit le chemin de base pour un run.
        mode = "normal" | "tuned" | "cv_fold{k}"

        Nouvelle structure (S13) : model en premier, puis mode.
          results/{dataset}/{model}/normal/{loss}/
          results/{dataset}/{model}/tuned/{loss}/
          results/{dataset}/{model}/cv_fold0/{loss}/

        Pour dblp_acm (holdout) : mode="tuned" est permis —
        cela indique que la source (amazon_google) est le modèle tuned,
        pas un entraînement sur dblp_acm lui-même.
        """
        import re as _re
        if mode not in ("normal", "tuned") and not _re.fullmatch(r"cv_fold\d+", mode):
            raise ConfigError(
                f"mode='{mode}' invalide → 'normal', 'tuned' ou 'cv_fold{{k}}'",
                hint="mode='tuned' uniquement après Optuna"
            )
        if loss not in VALID_LOSSES:
            raise ConfigError(
                f"loss='{loss}' invalide",
                hint=f"Valeurs valides : {VALID_LOSSES}"
            )
        return self.output_dir / model_name / mode / loss

    def get_output_dir(
        self,
        model_name: str,
        loss: str,
        mode: str = "normal",
        makedirs: bool = False
    ) -> Path:
        """
        results/restaurants/normal/char_cnn/bce/
        results/restaurants/tuned/char_cnn/bce/
        """
        path = self._build_run_dir(model_name, loss, mode)
        if makedirs:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def get_model_path(
        self,
        model_name: str,
        loss: str,
        mode: str = "normal",
        makedirs: bool = False
    ) -> Path:
        """
        results/restaurants/normal/char_cnn/bce/model.pt
        Utilisé par trainer.py pour sauvegarder le modèle
        """
        path = self._build_run_dir(model_name, loss, mode) / "model.pt"
        if makedirs:
            path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def get_metrics_path(
        self,
        model_name: str,
        loss: str,
        mode: str = "normal",
        makedirs: bool = False
    ) -> Path:
        """
        results/restaurants/normal/char_cnn/bce/metrics.json
        Utilisé par evaluator.py pour sauvegarder les métriques
        """
        path = self._build_run_dir(model_name, loss, mode) / "metrics.json"
        if makedirs:
            path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def get_graphs_dir(
        self,
        model_name: str,
        loss: str,
        mode: str = "normal",
        makedirs: bool = False
    ) -> Path:
        """
        results/restaurants/normal/char_cnn/bce/plots/
        [S8-fix] "plots" et non "graphs" — cohérent avec trainer.py et plots.py.
        """
        path = self._build_run_dir(model_name, loss, mode) / "plots"
        if makedirs:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def get_logs_dir(self, mode: str = "normal", model_name: str = None,
                     makedirs: bool = False) -> Path:
        """
        Nouvelle structure (S13) :
          results/{dataset}/{model}/normal|tuned/logs/
        model_name=None → results/{dataset}/{mode}/logs/ (fallback interne sans modèle).
        """
        if model_name:
            path = self.output_dir / model_name / mode / "logs"
        else:
            path = self.output_dir / mode / "logs"
        if makedirs:
            path.mkdir(parents=True, exist_ok=True)
        return path

    # ──────────────────────────────────────────────────────────────────────────
    # LOSSES
    # MIT L1 : BCE, Focal | MIT L2 : Contrastive, Triplet
    # ──────────────────────────────────────────────────────────────────────────
    def get_enabled_losses(self) -> list:
        """
        Retourne la liste des losses actives depuis losses.enabled.
        ['bce', 'focal', 'contrastive', 'triplet']
        Utilisé par trainer.py pour itérer les 4 phases
        """
        return self._cfg.get("losses", {}).get("enabled", [])

    def get_loss_params(self, loss_name: str) -> dict:
        """
        Retourne les paramètres d'une loss.
        cfg.get_loss_params("focal")
        → {"alpha": 0.75, "gamma": 1.0, "label_smoothing": 0.005}

        MIT L1 : Focal Loss params
        MIT L2 : Contrastive/Triplet margin, l2_normalize

        Parameters
        ----------
        loss_name : str  "bce" | "focal" | "contrastive" | "triplet"
        """
        losses = self._cfg.get("losses", {})
        if loss_name not in losses:
            raise ConfigError(
                f"Loss '{loss_name}' absente dans losses:",
                yaml_file=str(self._yaml_path),
                hint=f"Losses disponibles : {list(losses.keys())}"
            )
        params = losses.get(loss_name, {})
        return params if params else {}

    # ──────────────────────────────────────────────────────────────────────────
    # PHASES / FLAGS
    # ──────────────────────────────────────────────────────────────────────────
    def is_enabled(self, section: str) -> bool:
        """
        Vérifie si une section phase est activée.
        cfg.is_enabled("blocking")      → False
        cfg.is_enabled("tuning")        → False
        cfg.is_enabled("active_learning") → False
        cfg.is_enabled("ensemble")      → False

        Parameters
        ----------
        section : str  Nom de la section YAML
        """
        return bool(
            self._cfg.get(section, {}).get("enabled", False)
        )

    def is_holdout(self) -> bool:
        """
        True si dataset = holdout total (split.train == 0.0).
        MIT L2 : dblp_acm → généralisation cross-domain
        Utilisé par trainer.py pour skip entraînement
        Utilisé par evaluator.py pour skip gap train/val
        """
        train_split = (
            self._cfg.get("dataset", {})
            .get("split", {})
            .get("train", 1.0)
        )
        return train_split == 0.0

    def is_cross_dataset(self) -> bool:
        """
        True si section cross_dataset présente.
        Différent de is_holdout() :
          is_holdout()       → pas d'entraînement
          is_cross_dataset() → vocab chargé depuis autre dataset
        Utilisé par preprocessor.py pour charger vocab amazon_google
        """
        return "cross_dataset" in self._cfg

    def get_cross_dataset_info(self) -> dict:
        """
        Retourne les infos cross_dataset si présentes.
        {} si section absente (restaurants, amazon_google).
        MIT L2 : généralisation cross-domain dblp_acm
        Utilisé par preprocessor.py pour charger vocab amazon_google
        """
        return self._cfg.get("cross_dataset", {})

    # ──────────────────────────────────────────────────────────────────────────
    # CONFIDENCE
    # MIT L1 : Confidence Score → certitude prédiction
    # ──────────────────────────────────────────────────────────────────────────
    def get_confidence(
        self,
        model_name: Optional[str] = None
    ) -> dict:
        """
        Retourne les seuils de confidence.

        Si model_name=None → retourne le seuil global
        Si model_name fourni → vérifie confidence_threshold du modèle
          null → hérite du global
          0.15 → override : {"low": 0.15, "high": 0.85}

        MIT L1 : |score - 0.5| < low  → incertain → active learning
                 score > high          → confiant  → décision ferme

        Parameters
        ----------
        model_name : str optionnel  Nom du modèle
        """
        global_conf = self._cfg.get("metric", {}).get("confidence", {})
        global_low  = global_conf.get("low",  0.20)
        global_high = global_conf.get("high", 0.80)

        if model_name is None:
            return {"low": global_low, "high": global_high}

        # Vérifie confidence_threshold du modèle
        models = self._cfg.get("models", {})
        if model_name not in models:
            return {"low": global_low, "high": global_high}

        model_threshold = (
            models[model_name]
            .get("training", {})
            .get("confidence_threshold")
        )

        # null → hérite du global
        if model_threshold is None:
            return {"low": global_low, "high": global_high}

        # Override → symétrique autour de 0.5
        return {
            "low":  model_threshold,
            "high": 1.0 - model_threshold
        }

    # ──────────────────────────────────────────────────────────────────────────
    # CACHE
    # MIT L2 : cache encodings → évite re-tokenisation à chaque run
    # ──────────────────────────────────────────────────────────────────────────
    def get_cache_dir(self) -> Path:
        """
        Retourne le dossier cache des encodings.
        results/restaurants/cache/
        Utilisé par preprocessor.py
        MIT L2 : clear_on_vocab_change → cohérence vocab/cache
        """
        cache_dir = (
            self._cfg.get("preprocessor", {})
            .get("cache", {})
            .get("cache_dir", f"results/{self._dataset_name}/cache/")
        )
        cache_dir = Path(cache_dir)
        # [ROBUST-B] En CV, chaque fold a un cache .pt isolé : les encodings sont
        # indexés par POSITION dans le df du split → un cache partagé entre folds
        # corromprait les indices. Sous-dossier fold_k → zéro collision.
        if self.cv_fold_idx is not None:
            cache_dir = cache_dir / f"cv{self.cv_n_folds}_fold{self.cv_fold_idx}"
        return cache_dir

    # ──────────────────────────────────────────────────────────────────────────
    # VIZ
    # ──────────────────────────────────────────────────────────────────────────
    def get_viz_plots(self) -> list:
        """
        Retourne la liste des plots activés (filtre les False).
        ["roc_curve", "pr_curve", "confusion_matrix", ...]
        Utilisé par viz/plots.py pour savoir quoi générer

        dblp_acm → retourne liste partielle (curves_train_val=False etc.)
        """
        # Section "plots" directement à la racine du YAML (pas sous "viz")
        plots = self._cfg.get("plots", {})
        return [name for name, enabled in plots.items() if enabled]

    # ──────────────────────────────────────────────────────────────────────────
    # REPR
    # ──────────────────────────────────────────────────────────────────────────
    def __repr__(self) -> str:
        return (
            f"Config(dataset='{self._dataset_name}', "
            f"strict={self._strict}, "
            f"models={len(self.get_model_list())}, "
            f"holdout={self.is_holdout()})"
        )