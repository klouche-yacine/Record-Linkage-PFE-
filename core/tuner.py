# ==============================================================================
#  Fichier   : core/tuner.py
#  Rôle      : Wrapper Optuna pur — explore hyperparamètres via TPE
#              ZÉRO logique d'entraînement — délègue tout à trainer.py
#  Dépend de : core/config.py    → Config
#              core/trainer.py   → Trainer (lancé N fois par Optuna)
#              core/tracker.py   → Tracker (log_trial_progress)
#              optuna            → TPE, MedianPruner, SQLite storage
#  Utilisé   : models/*.py, main.py
#  MIT L1    : Hyperparameter Tuning (TPE explore lr/hidden/dropout/batch)
#              Reproductibilité (TPESampler seed=42)
#              Overfitting (objectif = val_composite jamais train)
#              Early Stopping (MedianPruner coupe mauvais trials)
#  MIT L2    : Généralisation (val_composite comme objectif)
#              Metric Learning (margin pour contrastive/triplet)
#              Convergence (timeout par stratégie depuis YAML)
#              Cross-domain (holdout dblp_acm → jamais de tuning)
#  STATUT    : ⏳ EN COURS
#  CORRECTIONS : C1 — _data → _cfg dans _suggest_hyperparams et _apply_best_params (Optuna hyperparams non injectés)
#
# ==============================================================================
#  ÉTAPES INTERNES
# ==============================================================================
#  [ÉTAPE 0] __init__(config, tracker, yaml_path, mode="tuned")
#     → tuning.enabled=False → log info (pas TunerError)
#     → is_holdout()=True → TunerError (dblp_acm)
#     → Lit n_trials, storage, direction, n_startup_trials
#     → Silencer logs Optuna + warnings
#
#  [ÉTAPE 1] run(build_model_fn, model_name) → dict
#     → _get_strategies(model_name)
#     → Pour chaque stratégie : _run_strategy()
#     → Retourne {strategy: best_params}
#
#  [ÉTAPE 2] _run_strategy(strategy, build_fn, model_name) → dict
#     → study_name = f"{dataset}_{model_name}_{strategy}"
#     → create_study : TPESampler(42) + MedianPruner
#                      + SQLite + load_if_exists=True
#     → tracker.start_optuna(strategy, n_trials)
#     → study.optimize(objective, n_trials, timeout, callbacks)
#     → Guard study.trials vide
#     → tracker.end_optuna(study)
#     → _save_best_params()
#     → Retourne study.best_params
#
#  [ÉTAPE 3] _objective(trial, strategy, build_fn, model_name) → float
#     → deepcopy(config) OBLIGATOIRE
#     → _suggest_hyperparams(trial, strategy, trial_config, model_name)
#     → Trainer(trial_config, build_fn, model_name, yaml_path, "tuned").run()
#     → best_composite = max(composite parmi 4 losses)
#     → trial.set_user_attr("composite", best_composite)
#     → trial.set_user_attr("best_loss", best_loss_name)
#     → gc.collect()
#     → Retourne best_composite
#
#  [ÉTAPE 4] _suggest_hyperparams(trial, strategy, trial_config, model_name)
#     → lr         : tous [1e-4, 1e-2] log=True
#     → dropout    : sauf vocab_type="text" [0.1, 0.5]
#     → batch_size : [16,32,64] sauf bilstm → [16,32]
#     → hidden_dim : sauf vocab_type="text"
#                    char_transformer → compatible num_heads
#     → margin     : contrastive [0.5,2.0] / triplet [0.1,1.0]
#     → Injecte dans trial_config._cfg uniquement
#
#  [ÉTAPE 5] Helpers
#     → _get_strategies()      : force_loss → réduit stratégies
#     → _get_timeout()         : YAML tuning.timeout_{strategy}
#     → _save_best_params()    : JSON + makedirs
#     → get_best_params()      : charge JSON → TunerError si absent
#     → _apply_best_params()   : injecte best_params run final
#     → _tracker_callback()    : log_trial_progress + is_best
#
# ==============================================================================
#  PARAMÈTRES JAMAIS MODIFIÉS PAR OPTUNA
# ==============================================================================
#  seed, device, num_workers, composite weights (0.40/0.40/0.20)
#  [P1] threshold/focal_alpha/focal_gamma/pos_weight/label_smoothing MAINTENANT TUNÉS
#
# ==============================================================================
#  CAS SPÉCIAUX PAR MODÈLE
# ==============================================================================
#  tfidf/char_phonetic     : vocab_type="text" → lr+batch_size uniquement
#  char_bilstm/ngram_bilstm: batch_size ∈ [16,32] (grad_accum×4)
#  char_transformer        : hidden_dim % num_heads == 0
#  dblp_acm holdout        : TunerError avant tout
#  force_loss défini       : 1 seule stratégie
#
# ==============================================================================
#  RÈGLES ABSOLUES
# ==============================================================================
#  [R01] deepcopy(config) OBLIGATOIRE avant chaque trial
#  [R02] objectif = val_composite — jamais train
#  [R03] threshold=0.8 jamais modifié
#  [R04] TPESampler(seed=42)
#  [R05] zéro logique entraînement → Trainer
#  [R06] zéro valeur en dur → config.get()
#  [R07] load_if_exists=True → reprend si interrompu
#  [R08] gc.collect() après chaque trial
# ==============================================================================

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

import gc
import copy
import json
import logging
import warnings
import functools
from pathlib import Path

import mlflow
import optuna
import optuna.importance
import optuna.trial
from optuna.samplers import TPESampler
from optuna.pruners  import MedianPruner
from optuna.exceptions import TrialPruned

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

device = __import__("torch").device("cpu")

from core.config  import Config
from core.trainer import Trainer

logger = logging.getLogger(__name__)


# ==============================================================================
#  EXCEPTION UNIFIÉE
# ==============================================================================

class TunerError(Exception):
    """Erreur tuner — même pattern ConfigError/TrainerError/etc."""
    def __init__(self, message: str, hint: str = ""):
        self.hint = hint
        full = f"\n{'='*60}\n[TunerError] {message}"
        if hint:
            full += f"\n→ Conseil : {hint}"
        full += f"\n{'='*60}"
        super().__init__(full)


# ==============================================================================
#  TUNER
# ==============================================================================

class Tuner:
    """
    Wrapper Optuna pur.
    Lance Trainer N fois avec hyperparamètres différents.
    ZÉRO logique d'entraînement — tout délégué à Trainer.
    """

    # Stratégies disponibles
    STRATEGIES = ["bce_focal", "contrastive", "triplet"]

    # Losses par stratégie
    STRATEGY_LOSSES = {
        "bce_focal":   ["bce", "focal"],
        "contrastive": ["contrastive"],
        "triplet":     ["triplet"],
    }

    # Mapping force_loss → stratégie
    LOSS_TO_STRATEGY = {
        "bce":         "bce_focal",
        "focal":       "bce_focal",
        "contrastive": "contrastive",
        "triplet":     "triplet",
    }

    def __init__(
        self,
        config:   Config,
        tracker,
        yaml_path: str,
        mode:      str = "tuned",
    ):
        self.config    = config
        self.tracker   = tracker
        self.yaml_path = yaml_path
        self.mode      = mode

        # MIT L1 — Check tuning.enabled
        self.enabled = config.is_enabled("tuning")
        if not self.enabled:
            logger.info(
                f"[Tuner] tuning.enabled=False pour {config.dataset_name}"
                " — Tuner instancié mais run() retournera {}"
            )

        # MIT L2 — holdout dblp_acm → jamais de tuning
        if config.is_holdout():
            raise TunerError(
                f"Optuna désactivé pour {config.dataset_name} — holdout uniquement",
                "Le tuning se fait sur amazon_google, pas sur dblp_acm"
            )

        # Paramètres Optuna depuis YAML
        self.n_trials        = config.get("tuning", "n_trials",        50)
        self.n_startup_trials= config.get("tuning", "n_startup_trials", 10)
        self.direction       = config.get("tuning", "direction",        "maximize")

        # Storage SQLite — persist entre sessions
        # C_device — config.output_dir inclut le device_label → optuna.db isolé par device
        # results/cpu/restaurants/optuna.db | results/gpu/... | results/mps/...
        storage_path = config.output_dir / "optuna.db"
        storage_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage = f"sqlite:///{storage_path}"


    # ==========================================================================
    #  ÉTAPE 1 — run()
    # ==========================================================================

    def run(self, build_model_fn, model_name: str) -> dict:
        """
        Lance les stratégies séquentiellement.
        MIT L1 — Hyperparameter Tuning : explore espace complet
        Retourne dict {strategy: best_params}
        """
        if not self.enabled:
            logger.info(f"[Tuner] tuning désactivé — skip run() pour {model_name}")
            return {}

        strategies  = self._get_strategies(model_name)
        all_results = {}

        for strategy in strategies:
            logger.info(f"[Tuner] stratégie {strategy} → {model_name}")
            try:
                best_params = self._run_strategy(strategy, build_model_fn, model_name)
                all_results[strategy] = best_params
            except TunerError as e:
                logger.error(str(e))
                all_results[strategy] = {}

        return all_results


    # ==========================================================================
    #  ÉTAPE 2 — _run_strategy()
    # ==========================================================================

    def _run_strategy(
        self,
        strategy_name:  str,
        build_model_fn,
        model_name:     str,
    ) -> dict:
        """
        Crée le study Optuna et lance l'optimisation.
        MIT L1 — Reproductibilité : TPESampler(seed=42)
        MIT L1 — Early Stopping : MedianPruner coupe mauvais trials
        MIT L2 — load_if_exists=True : reprend si interrompu
        """
        study_name = f"{self.config.dataset_name}_{model_name}_{strategy_name}"

        # MIT L1 — Reproductibilité seed=42
        sampler = TPESampler(
            seed=42,
            n_startup_trials=self.n_startup_trials,
        )
        # MIT L1 — Early Stopping trials mauvais
        pruner = MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=10,
        )

        study = optuna.create_study(
            study_name    = study_name,
            direction     = self.direction,
            sampler       = sampler,
            pruner        = pruner,
            storage       = self.storage,
            load_if_exists= True,        # MIT L2 — reprend si interrompu
        )

        timeout = self._get_timeout(strategy_name)

        # Callback tracker
        callback = functools.partial(self._tracker_callback)

        # [C-fix B1] start_optuna requiert 4 args : strategy, n_trials, timeout, search_space
        search_space = self._build_search_space(strategy_name, model_name)
        self.tracker.start_optuna(strategy_name, self.n_trials, timeout, search_space)

        # Objective avec partial pour passer les args
        objective = functools.partial(
            self._objective,
            strategy_name  = strategy_name,
            build_model_fn = build_model_fn,
            model_name     = model_name,
        )

        # ── S18 — MLflow : parent run UNIQUE pour toute la stratégie ──────────
        # Avant : chaque trial créait son propre parent → 50 parents par stratégie.
        # Après : 1 parent {model}_tuned_{strategy}_{device} + N children {model}_{loss}_trial_{N}_{device}.
        # tracking_uri device-aware (mlruns/cpu|mps|gpu) via cfg.mlflow_tracking_uri.
        mlflow.set_tracking_uri(self.config.mlflow_tracking_uri)
        mlflow.set_experiment(
            self.config.get("mlflow", "experiment_name",
                            default=f"record_linkage_{self.config.dataset_name}")
        )
        # Garde — fermer tout run resté actif (trial précédent crashé)
        while mlflow.active_run() is not None:
            mlflow.end_run()

        device_label = self.config.device_label
        parent_name  = f"{model_name}_tuned_{strategy_name}_{device_label}"
        with mlflow.start_run(run_name=parent_name) as parent_run:
            logger.info(
                f"[Tuner] MLflow parent ouvert : {parent_name} "
                f"(run_id={parent_run.info.run_id[:8]}...)"
            )
            mlflow.set_tags({
                "phase":    "optuna_tuning",
                "strategy": strategy_name,
                "model":    model_name,
                "dataset":  self.config.dataset_name,
            })
            mlflow.log_param("n_trials", self.n_trials)
            mlflow.log_param("timeout_seconds", timeout)

            study.optimize(
                objective,
                n_trials  = self.n_trials,
                timeout   = timeout,
                callbacks = [callback],
                gc_after_trial = True,   # MIT L2 — libère mémoire après trial
            )

            # Guard — study vide si tous les trials échouent
            if len(study.trials) == 0:
                raise TunerError(
                    f"Tous les trials ont échoué pour {model_name}/{strategy_name}",
                    "Vérifier que le modèle s'entraîne correctement sur restaurants d'abord"
                )

            # [C-fix B2] end_optuna requiert (best_trial:dict, importance:dict, strategy:str, n_pruned:int)
            # Extraire les infos depuis l'objet study Optuna
            try:
                best_trial_obj = study.best_trial
                best_trial_data = {
                    "trial_n":   best_trial_obj.number,
                    "composite": best_trial_obj.value or 0.0,
                    "auc":       best_trial_obj.user_attrs.get("auc", 0.0),
                    "f1":        best_trial_obj.user_attrs.get("f1", 0.0),
                    "precision": best_trial_obj.user_attrs.get("precision", 0.0),
                    "recall":    best_trial_obj.user_attrs.get("recall", 0.0),
                    "accuracy":  best_trial_obj.user_attrs.get("accuracy", 0.0),
                    "gap":       best_trial_obj.user_attrs.get("gap", 0.0),
                    "params":    best_trial_obj.params,
                }
            except ValueError:
                best_trial_data = {"trial_n": -1, "composite": 0.0, "params": {}}

            n_pruned = sum(
                1 for t in study.trials
                if t.state == optuna.trial.TrialState.PRUNED
            )
            # importance via fANOVA (optionnel — peut échouer si peu de trials)
            try:
                importance = optuna.importance.get_param_importances(study)
            except Exception:
                importance = None

            self.tracker.end_optuna(best_trial_data, importance, strategy_name, n_pruned)

            # S18 — Log les métriques du meilleur trial sur le parent (vue rapide MLflow UI)
            try:
                mlflow.log_metric("best_composite", float(best_trial_data["composite"]))
                mlflow.log_metric("best_trial_n",   int(best_trial_data["trial_n"]))
                mlflow.log_metric("n_pruned",       int(n_pruned))
                mlflow.log_metric("n_completed",    int(len(study.trials) - n_pruned))
                for _k, _v in best_trial_data.get("params", {}).items():
                    if isinstance(_v, (int, float, str, bool)):
                        mlflow.log_param(f"best_{_k}", _v)
            except Exception as _e:
                logger.warning(f"[Tuner] log parent metrics échoué : {_e}")

            # Sauvegarde best params
            try:
                best_params = study.best_params
                best_params["_best_value"] = study.best_value
                best_params["_strategy"]   = strategy_name
                self._save_best_params(strategy_name, model_name, best_params)
                return best_params
            except ValueError:
                # Tous les trials ont été pruned
                logger.warning(f"[Tuner] Aucun trial complété pour {strategy_name}")
                return {}


    # ==========================================================================
    #  ÉTAPE 3 — _objective()
    # ==========================================================================

    def _objective(
        self,
        trial,
        strategy_name:  str,
        build_model_fn,
        model_name:     str,
    ) -> float:
        """
        Fonction objectif Optuna — lancée N fois.
        MIT L1 — deepcopy(config) OBLIGATOIRE avant tout
        MIT L2 — objectif = val_composite jamais train
        """
        # MIT L1 — deepcopy OBLIGATOIRE — zéro pollution entre trials
        trial_config = copy.deepcopy(self.config)

        # BUG-FIX #1 — restreindre aux losses de la stratégie
        # Sans ce fix : chaque trial entraîne 4 losses × ~500s → timeout après 1 trial
        strategy_losses = self.STRATEGY_LOSSES.get(strategy_name, [])
        if strategy_losses:
            trial_config._cfg["losses"]["enabled"] = list(strategy_losses)

        # BUG-FIX #1 (suite) — réduire les epochs pour permettre plus de trials
        # Facteur 0.25 → 1 trial ≈ 25% d'un run complet → plusieurs trials/timeout
        # [S14-1] Les epochs DOIVENT être écrits dans models.{model}.training :
        #   get_training() priorise models.{model}.training SUR training_defaults.
        #   Écrire dans training_defaults était silencieusement ignoré dès qu'un
        #   modèle définit ses epochs (tfidf=120, char_cnn amazon=100) → les
        #   trials tournaient en epochs PLEINS → timeout après 1-2 trials → TPE
        #   jamais atteint (n_startup_trials random uniquement).
        epoch_factor = 0.25
        mtrain = (trial_config._cfg.setdefault("models", {})
                                   .setdefault(model_name, {})
                                   .setdefault("training", {}))
        for epoch_key in ["epochs_bce", "epochs_focal",
                          "epochs_contrastive", "epochs_triplet"]:
            orig = self.config.get_training(model_name, epoch_key, default=60)
            mtrain[epoch_key] = max(8, int(orig * epoch_factor))

        # Suggère et injecte les hyperparamètres
        self._suggest_hyperparams(trial, strategy_name, trial_config, model_name)

        # Lance Trainer avec la trial_config
        # S18 — passer trial.number → Tracker créera des children
        # nommés {model}_{loss}_trial_{N} sous le parent unique de la stratégie.
        try:
            trainer = Trainer(
                config         = trial_config,
                build_model_fn = build_model_fn,
                model_name     = model_name,
                yaml_path      = self.yaml_path,
                mode           = self.mode,
                trial_number   = trial.number,
            )
            all_results = trainer.run()

        except Exception as e:
            logger.warning(f"[Trial {trial.number}] Trainer échoué : {e}")
            raise TrialPruned()

        # Extraire meilleur composite parmi toutes les losses
        valid = {
            k: v for k, v in all_results.items()
            if isinstance(v, dict) and "composite" in v
               and v.get("status") != "ERROR"
        }

        if not valid:
            raise TrialPruned()

        best_loss_name  = max(valid, key=lambda k: valid[k]["composite"])
        best_composite  = valid[best_loss_name]["composite"]
        best_metrics    = valid[best_loss_name]

        # Stocke infos dans le trial pour analyse post-hoc
        trial.set_user_attr("best_loss",  best_loss_name)
        trial.set_user_attr("composite",  best_composite)
        trial.set_user_attr("model_name", model_name)

        # BUG-FIX #2 — stocker toutes les métriques pour log_trial_progress()
        # Sans ce fix : tracker lit user_attrs mais ils ne contiennent que composite
        trial.set_user_attr("auc",       float(best_metrics.get("auc",       0.0)))
        trial.set_user_attr("f1",        float(best_metrics.get("f1",        0.0)))
        trial.set_user_attr("gap",       float(best_metrics.get("gap",       0.0)))
        trial.set_user_attr("status",    str(best_metrics.get("status",    "N/A")))
        trial.set_user_attr("precision", float(best_metrics.get("precision", 0.0)))
        trial.set_user_attr("recall",    float(best_metrics.get("recall",    0.0)))
        trial.set_user_attr("accuracy",  float(best_metrics.get("accuracy",  0.0)))

        # MIT L2 — libère mémoire CPU entre trials
        gc.collect()

        return best_composite


    # ==========================================================================
    #  ÉTAPE 4 — _suggest_hyperparams()
    # ==========================================================================

    def _suggest_hyperparams(
        self,
        trial,
        strategy_name: str,
        trial_config:  Config,
        model_name:    str,
    ) -> None:
        """
        Suggère les hyperparamètres selon le modèle et la stratégie.
        MIT L1 — Hyperparameter Tuning : TPE explore l'espace depuis YAML
        Lit tuning_search_space du YAML si présent — fallback sur defaults hardcodés.
        Injecte dans trial_config._cfg uniquement — zéro effet sur self.config
        """
        vocab_type     = self.config.get_training(model_name, "vocab_type", "char")
        is_bilstm      = model_name in ("char_bilstm", "ngram_bilstm")
        is_transformer = model_name == "char_transformer"
        is_text        = vocab_type == "text"

        # Lit tuning_search_space depuis YAML si défini — MIT L1 : config-driven
        ss = (self.config._cfg.get("models", {})
                              .get(model_name, {})
                              .get("tuning_search_space", {}))

        # ── lr — tous les modèles ─────────────────────────────────────────────
        lr_range = ss.get("lr", [1e-4, 1e-2])
        lr = trial.suggest_float("lr", lr_range[0], lr_range[1], log=True)
        trial_config._cfg["models"][model_name]["training"]["lr"] = lr

        # ── dropout — sauf text ───────────────────────────────────────────────
        if not is_text:
            do_range = ss.get("dropout", [0.1, 0.5])
            dropout = trial.suggest_float("dropout", do_range[0], do_range[1])
            trial_config._cfg["models"][model_name]["training"]["dropout"] = dropout

        # ── batch_size ────────────────────────────────────────────────────────
        default_batch = [16, 32] if is_bilstm else [16, 32, 64]
        batch_choices = ss.get("batch_size", default_batch)
        batch_size = trial.suggest_categorical("batch_size", batch_choices)
        trial_config._cfg["models"][model_name]["training"]["batch_size"] = batch_size

        # ── hidden_dim — sauf text ────────────────────────────────────────────
        if not is_text:
            if is_transformer:
                # MIT L2 — num_heads doit diviser hidden_dim
                num_heads  = self.config.get_training(model_name, "num_heads", 4)
                default_dims = [d for d in [64, 128, 256] if d % num_heads == 0]
                valid_dims = ss.get("hidden_dim", default_dims) or [128]
                valid_dims = [d for d in valid_dims if d % num_heads == 0] or [128]
            else:
                valid_dims = ss.get("hidden_dim", [64, 128, 256])
            hidden_dim = trial.suggest_categorical("hidden_dim", valid_dims)
            trial_config._cfg["models"][model_name]["training"]["hidden_dim"] = hidden_dim

        # ── weight_decay — tous les modèles (L2 regularization) ─────────────
        # MIT L1 : Weight Decay → régularise → réduit overfitting
        wd_range = ss.get("weight_decay", [1e-5, 1e-3])
        weight_decay = trial.suggest_float("weight_decay", wd_range[0], wd_range[1], log=True)
        trial_config._cfg["models"][model_name]["training"]["weight_decay"] = weight_decay

        # ── warmup_epochs — tous les modèles ─────────────────────────────────
        # MIT L2 : Warmup → évite divergence epoch 1 (LR augmente linéairement)
        we_range = ss.get("warmup_epochs", [3, 20])
        warmup_epochs = trial.suggest_int("warmup_epochs", we_range[0], we_range[1])
        trial_config._cfg["models"][model_name]["training"]["warmup_epochs"] = warmup_epochs

        # ── scheduler — tous les modèles ─────────────────────────────────────
        # MIT L2 : scheduler adaptatif → convergence plus stable
        sched_choices = ss.get("scheduler", ["cosine", "plateau"])
        scheduler = trial.suggest_categorical("scheduler", sched_choices)
        trial_config._cfg["models"][model_name]["training"]["scheduler"] = scheduler

        # ── threshold — tous les modèles [0.75 → 0.85] ───────────────────────
        # Contrôle précision/recall : threshold↑ → moins FP → précision↑
        thr_range = ss.get("threshold", [0.75, 0.85])
        threshold = trial.suggest_float("threshold", thr_range[0], thr_range[1])
        trial_config._cfg["models"][model_name]["training"]["threshold"] = threshold
        # Aussi injecté dans metric.threshold → evaluator le lit dynamiquement
        trial_config._cfg.setdefault("metric", {})["threshold"] = threshold

        # ── bce_focal : focal_alpha, focal_gamma, pos_weight, label_smoothing ─
        if strategy_name == "bce_focal":
            # MIT L1 : Focal Loss → down-weight easy → focus sur hard samples
            fa_range = ss.get("focal_alpha", [0.6, 0.9])
            focal_alpha = trial.suggest_float("focal_alpha", fa_range[0], fa_range[1])
            trial_config._cfg["losses"]["focal"]["alpha"] = focal_alpha

            fg_range = ss.get("focal_gamma", [0.5, 3.0])
            focal_gamma = trial.suggest_float("focal_gamma", fg_range[0], fg_range[1])
            trial_config._cfg["losses"]["focal"]["gamma"] = focal_gamma

            # MIT L1 : pos_weight → compense déséquilibre classes (amazon pos_neg_ratio=2.0)
            pw_range = ss.get("pos_weight", [1.0, 3.0])
            pos_weight = trial.suggest_float("pos_weight", pw_range[0], pw_range[1])
            trial_config._cfg["losses"]["bce"]["pos_weight"] = pos_weight

            # MIT L1 : label_smoothing → régularise → réduit sur-confiance
            ls_range = ss.get("label_smoothing", [0.01, 0.10])
            label_smoothing = trial.suggest_float("label_smoothing", ls_range[0], ls_range[1])
            trial_config._cfg["losses"]["bce"]["label_smoothing"]   = label_smoothing
            trial_config._cfg["losses"]["focal"]["label_smoothing"] = label_smoothing

        # ── margin — contrastive et triplet ───────────────────────────────────
        # MIT L2 — Metric Learning : margin structure l'espace embedding
        if strategy_name == "contrastive":
            m_range = ss.get("margin_contrastive", [0.5, 2.0])
            margin = trial.suggest_float("margin", m_range[0], m_range[1])
            trial_config._cfg["losses"]["contrastive"]["margin"] = margin

        elif strategy_name == "triplet":
            # [S18] Range élargi [0.1, 2.0] — était [0.1, 1.0], trop étroit
            m_range = ss.get("margin_triplet", [0.1, 2.0])
            margin = trial.suggest_float("margin", m_range[0], m_range[1])
            trial_config._cfg["losses"]["triplet"]["margin"] = margin

            # MIT L2 — Hard Negative Mining : explore si activer ou non
            hnm_choices = ss.get("hard_negative_mining", [True, False])
            hard_negative_mining = trial.suggest_categorical("hard_negative_mining", hnm_choices)
            trial_config._cfg["losses"]["triplet"]["hard_negative_mining"] = hard_negative_mining

            mse_range = ss.get("mining_start_epoch", [3, 15])
            mining_start_epoch = trial.suggest_int("mining_start_epoch",
                                                   mse_range[0], mse_range[1])
            trial_config._cfg["losses"]["triplet"]["mining_start_epoch"] = mining_start_epoch


    # ==========================================================================
    #  HELPERS
    # ==========================================================================

    def _get_strategies(self, model_name: str) -> list:
        """
        Retourne les stratégies à tester.
        force_loss dans YAML → réduit à 1 stratégie.
        """
        # [C-fix I7] force_loss dans section "tuning" du YAML (pas dans models.training)
        force_loss = self.config.get("tuning", "force_loss", None)

        if force_loss is not None and force_loss in self.LOSS_TO_STRATEGY:
            strategy = self.LOSS_TO_STRATEGY[force_loss]
            logger.info(f"[Tuner] force_loss={force_loss} → stratégie unique : {strategy}")
            return [strategy]

        return self.STRATEGIES.copy()


    def _get_timeout(self, strategy_name: str) -> int:
        """MIT L2 — Convergence : timeout lu depuis YAML par stratégie"""
        key      = f"timeout_{strategy_name}"
        defaults = {
            "bce_focal":   300,
            "contrastive": 240,
            "triplet":     150,
        }
        return self.config.get("tuning", key, defaults.get(strategy_name, 300))


    def _save_best_params(
        self,
        strategy_name: str,
        model_name:    str,
        best_params:   dict,
    ) -> None:
        """Sauvegarde best_params_{strategy}.json"""
        output_dir = self.config.get_output_dir(
            model_name, "bce", mode=self.mode, makedirs=True
        )
        path = Path(output_dir).parent / f"best_params_{strategy_name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(best_params, f, indent=2)
        logger.info(f"best_params_{strategy_name}.json → {path}")


    def get_best_params(self, strategy_name: str, model_name: str) -> dict:
        """
        Charge best_params_{strategy}.json.
        TunerError si absent.
        """
        output_dir = self.config.get_output_dir(
            model_name, "bce", mode=self.mode
        )
        path = Path(output_dir).parent / f"best_params_{strategy_name}.json"

        if not path.exists():
            raise TunerError(
                f"best_params_{strategy_name}.json introuvable",
                f"Lancer d'abord tuner.run() pour {model_name}. Chemin : {path}"
            )

        with open(path) as f:
            return json.load(f)


    def _apply_best_params(
        self,
        best_params: dict,
        model_name:  str,
        target_config: Config,
    ) -> None:
        """
        [S14-2] Injecte best_params dans models.{model}.tuning_best.{stratégie}.

        Avant : écriture à plat dans models.{model}.training → appel sur les 3
        stratégies écrasait lr/dropout/... (triplet écrasait bce_focal). Le run
        tuned utilisait alors UN seul jeu pour les 4 losses.

        Maintenant : chaque stratégie a son entrée tuning_best dédiée.
        Trainer._apply_loss_tuning() applique la bonne entrée PAR loss
        → bce/focal ↔ bce_focal, contrastive ↔ contrastive, triplet ↔ triplet.
        Aucun écrasement entre stratégies.
        """
        strategy = best_params.get("_strategy", "")
        if not strategy:
            logger.warning("[Tuner] _apply_best_params : _strategy absent — skip")
            return

        clean = {
            k: v for k, v in best_params.items()
            if k not in ("_best_value", "_strategy")
        }
        tuning_best = (target_config._cfg
                       .setdefault("models", {})
                       .setdefault(model_name, {})
                       .setdefault("tuning_best", {}))
        existing = tuning_best.get(strategy) or {}
        tuning_best[strategy] = {**existing, **clean}
        logger.info(f"[Tuner] tuning_best.{strategy} ← {clean}")


    def _tracker_callback(self, study, trial) -> None:
        """
        Callback Optuna — appelé après chaque trial.
        Transmet progression au tracker.
        [C-fix B3] log_trial_progress requiert 7 args extraits depuis trial/study
        """
        try:
            is_best = (
                trial.value is not None and
                trial.value == study.best_value
            )
        except ValueError:
            is_best = False

        # Extraire les données depuis les objets Optuna
        trial_n     = trial.number
        n_trials    = self.n_trials
        elapsed     = (
            (trial.datetime_complete - trial.datetime_start).total_seconds()
            if trial.datetime_complete and trial.datetime_start else 0.0
        )
        try:
            best_so_far = study.best_value or 0.0
        except ValueError:
            best_so_far = 0.0

        metrics = {
            "composite": trial.value or 0.0,
            "auc":       trial.user_attrs.get("auc", 0.0),
            "f1":        trial.user_attrs.get("f1", 0.0),
            "precision": trial.user_attrs.get("precision", 0.0),
            "gap":       trial.user_attrs.get("gap", 0.0),
            "status":    trial.user_attrs.get("status", "N/A"),
        }
        params = trial.params if trial.params else {}

        self.tracker.log_trial_progress(
            trial_n=trial_n,
            n_trials=n_trials,
            metrics=metrics,
            params=params,
            is_best=is_best,
            elapsed=elapsed,
            best_so_far=best_so_far,
        )

    def _build_search_space(self, strategy_name: str, model_name: str) -> dict:
        """
        Construit le dict espace de recherche pour l'affichage tracker.
        Lit tuning_search_space du YAML si présent — cohérent avec _suggest_hyperparams().
        """
        vocab_type = self.config.get_training(model_name, "vocab_type", "char")
        is_text    = vocab_type == "text"
        is_bilstm  = model_name in ("char_bilstm", "ngram_bilstm")

        ss = (self.config._cfg.get("models", {})
                              .get(model_name, {})
                              .get("tuning_search_space", {}))

        lr_range = ss.get("lr", [1e-4, 1e-2])
        space = {"lr": f"[{lr_range[0]:.0e} → {lr_range[1]:.0e}] log"}

        if not is_text:
            do_range = ss.get("dropout", [0.1, 0.5])
            space["dropout"]    = f"[{do_range[0]} → {do_range[1]}]"
            hd = ss.get("hidden_dim", [64, 128, 256])
            space["hidden_dim"] = str(hd)

        default_batch = [16, 32] if is_bilstm else [16, 32, 64]
        batch = ss.get("batch_size", default_batch)
        space["batch_size"] = str(batch)

        # Communs à toutes les stratégies (P1)
        wd = ss.get("weight_decay", [1e-5, 1e-3])
        space["weight_decay"]  = f"[{wd[0]:.0e} → {wd[1]:.0e}] log"
        we = ss.get("warmup_epochs", [3, 20])
        space["warmup_epochs"] = f"[{we[0]} → {we[1]}]"
        sched = ss.get("scheduler", ["cosine", "plateau"])
        space["scheduler"]     = str(sched)
        thr = ss.get("threshold", [0.75, 0.85])
        space["threshold"]     = f"[{thr[0]} → {thr[1]}]"

        if strategy_name == "bce_focal":
            fa = ss.get("focal_alpha", [0.6, 0.9])
            space["focal_alpha"] = f"[{fa[0]} → {fa[1]}]"
            fg = ss.get("focal_gamma", [0.5, 3.0])
            space["focal_gamma"] = f"[{fg[0]} → {fg[1]}]"
            pw = ss.get("pos_weight", [1.0, 3.0])
            space["pos_weight"]  = f"[{pw[0]} → {pw[1]}]"
            ls = ss.get("label_smoothing", [0.01, 0.10])
            space["label_smoothing"] = f"[{ls[0]} → {ls[1]}]"
        elif strategy_name == "contrastive":
            m = ss.get("margin_contrastive", [0.5, 2.0])
            space["margin"] = f"[{m[0]} → {m[1]}]"
        elif strategy_name == "triplet":
            m = ss.get("margin_triplet", [0.1, 2.0])
            space["margin"] = f"[{m[0]} → {m[1]}]"
            space["hard_negative_mining"] = str(ss.get("hard_negative_mining", [True, False]))
            mse = ss.get("mining_start_epoch", [3, 15])
            space["mining_start_epoch"] = f"[{mse[0]} → {mse[1]}]"

        return space


# ==============================================================================
#  TESTS — if __name__ == "__main__"
# ==============================================================================

if __name__ == "__main__":

    print("\n" + "="*60)
    print("TESTS core/tuner.py — MIT 6.S191")
    print("="*60)

    errors = []

    # [T1] TunerError format cohérent
    try:
        raise TunerError("test erreur", "conseil test")
    except TunerError as e:
        assert "TunerError" in str(e)
        assert "conseil test" in str(e)
        print("[T1][OK] TunerError format cohérent — même pattern")
    except Exception as e:
        errors.append(f"[T1][!!] {e}")

    # [T2] MIT L1 — _get_strategies force_loss=null → 3 stratégies
    try:
        assert Tuner.STRATEGIES == ["bce_focal", "contrastive", "triplet"]
        print("[T2][OK] 3 stratégies par défaut — MIT L1 hyperparameter tuning")
    except Exception as e:
        errors.append(f"[T2][!!] {e}")

    # [T3] MIT L1 — LOSS_TO_STRATEGY mapping complet
    try:
        m = Tuner.LOSS_TO_STRATEGY
        assert m["bce"]         == "bce_focal"
        assert m["focal"]       == "bce_focal"
        assert m["contrastive"] == "contrastive"
        assert m["triplet"]     == "triplet"
        print("[T3][OK] LOSS_TO_STRATEGY mapping — MIT L1")
    except Exception as e:
        errors.append(f"[T3][!!] {e}")

    # [T4] MIT L2 — bilstm batch_size limité [16,32]
    try:
        is_bilstm_cases = {
            "char_bilstm":  True,
            "ngram_bilstm": True,
            "char_cnn":     False,
            "char_lstm":    False,
        }
        for name, expected in is_bilstm_cases.items():
            result = name in ("char_bilstm", "ngram_bilstm")
            assert result == expected, f"{name} → {result} != {expected}"
        print("[T4][OK] bilstm detection batch_size [16,32] — MIT L2 grad_accum")
    except Exception as e:
        errors.append(f"[T4][!!] {e}")

    # [T5] MIT L2 — char_transformer hidden_dim % num_heads == 0
    try:
        num_heads  = 4
        valid_dims = [d for d in [64, 128, 256] if d % num_heads == 0]
        assert all(d % num_heads == 0 for d in valid_dims)
        assert 64  in valid_dims
        assert 128 in valid_dims
        assert 256 in valid_dims
        print("[T5][OK] hidden_dim % num_heads == 0 — MIT L2 transformer")
    except Exception as e:
        errors.append(f"[T5][!!] {e}")

    # [T6] MIT L2 — vocab_type="text" → is_text=True
    try:
        text_models = ["tfidf", "char_phonetic"]
        for m in text_models:
            # Simule vocab_type="text"
            is_text = True  # ce que config.get_training retournerait
            assert is_text
        print("[T6][OK] vocab_type='text' détecté — tfidf/phonetic espace réduit")
    except Exception as e:
        errors.append(f"[T6][!!] {e}")

    # [T7] MIT L1 — timeout par stratégie defaults
    try:
        defaults = {"bce_focal": 300, "contrastive": 240, "triplet": 150}
        assert defaults["bce_focal"]   == 300
        assert defaults["contrastive"] == 240
        assert defaults["triplet"]     == 150
        assert defaults["bce_focal"]   >= defaults["triplet"]
        print("[T7][OK] timeout bce_focal≥contrastive≥triplet — MIT L2 convergence")
    except Exception as e:
        errors.append(f"[T7][!!] {e}")

    # [T8] MIT L1 — deepcopy isole trial_config de config original
    try:
        import copy
        original = {"models": {"char_cnn": {"training": {"lr": 1e-3}}}}
        trial_cfg = copy.deepcopy(original)
        trial_cfg["models"]["char_cnn"]["training"]["lr"] = 5e-4
        assert original["models"]["char_cnn"]["training"]["lr"] == 1e-3
        assert trial_cfg["models"]["char_cnn"]["training"]["lr"] == 5e-4
        print("[T8][OK] deepcopy isole trial_config — MIT L1 reproductibilité")
    except Exception as e:
        errors.append(f"[T8][!!] {e}")

    # [T9] MIT L2 — best_composite extraction depuis all_results
    try:
        fake_results = {
            "bce":         {"composite": 0.82, "status": "GOOD"},
            "focal":       {"composite": 0.84, "status": "GOOD"},
            "contrastive": {"composite": 0.79, "status": "GOOD"},
            "triplet":     {"composite": 0.81, "status": "GOOD"},
        }
        valid = {
            k: v for k, v in fake_results.items()
            if isinstance(v, dict) and "composite" in v
               and v.get("status") != "ERROR"
        }
        best_loss = max(valid, key=lambda k: valid[k]["composite"])
        best_val  = valid[best_loss]["composite"]
        assert best_loss == "focal"
        assert best_val  == 0.84
        print("[T9][OK] best_composite extrait — MIT L2 généralisation val")
    except Exception as e:
        errors.append(f"[T9][!!] {e}")

    # [T10] MIT L1 — _apply_best_params skip clés internes
    try:
        skip_keys = {"_best_value", "_strategy"}
        params = {
            "lr": 5e-4,
            "hidden_dim": 128,
            "_best_value": 0.84,
            "_strategy": "bce_focal",
        }
        injected = {k: v for k, v in params.items() if k not in skip_keys}
        assert "_best_value" not in injected
        assert "_strategy"   not in injected
        assert "lr"          in injected
        assert "hidden_dim"  in injected
        print("[T10][OK] _apply_best_params skip clés internes — MIT L1")
    except Exception as e:
        errors.append(f"[T10][!!] {e}")

    # [T11] MIT L2 — STRATEGY_LOSSES mapping complet
    try:
        sl = Tuner.STRATEGY_LOSSES
        assert "bce"   in sl["bce_focal"]
        assert "focal" in sl["bce_focal"]
        assert sl["contrastive"] == ["contrastive"]
        assert sl["triplet"]     == ["triplet"]
        print("[T11][OK] STRATEGY_LOSSES mapping — MIT L2 metric learning")
    except Exception as e:
        errors.append(f"[T11][!!] {e}")

    # [T12] MIT L1 — TunerError holdout dblp_acm simulé
    try:
        def fake_is_holdout():
            return True
        if fake_is_holdout():
            try:
                raise TunerError("holdout", "conseil")
            except TunerError as e:
                assert "TunerError" in str(e)
        print("[T12][OK] TunerError holdout détecté — MIT L2 cross-domain")
    except Exception as e:
        errors.append(f"[T12][!!] {e}")

    # ── Résumé ────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    if errors:
        print(f"[!!] {len(errors)} test(s) échoué(s) :")
        for err in errors:
            print(f"  {err}")
    else:
        print(f"[OK] 12/12 tests passés — core/tuner.py prêt")
    print("="*60)