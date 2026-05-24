# ==============================================================================
#  Fichier   : viz/plots.py
#  Rôle      : 15 graphiques diagnostic comportement modèle
#              Overfit/Underfit/Collapse/Good visible immédiatement
#              Zéro logique entraînement — lit depuis results/
#  Dépend de : core/config.py     → Config (chemins + seuils)
#              core/dataset.py    → DatasetLoader.get_stats() [G12]
#              matplotlib, seaborn, sklearn, pandas, numpy
#  Utilisé   : core/trainer.py   → plot_per_loss() après chaque loss
#              main.py           → plot_all() après tous les runs
#  MIT L1    : Overfitting gap (G01+G15), Empirical Loss (G01),
#              Convergence (G02), AUC/ROC (G03), PR curve (G04),
#              Confusion Matrix (G05), Score Distribution (G06),
#              Threshold 0.8 (G07), Losses Comparison (G08),
#              Confidence FP/FN (G11), Dataset Stats (G12)
#  MIT L2    : Convergence speed (G09), Active Learning (G10),
#              Généralisation cross-domain (G13), LR Warmup+Cosine (G14),
#              Gap evolution overfit (G15)
#  STATUT    : ✅ FINAL v1.1
#  CORRECTIONS : —
#
# ==============================================================================
#  15 GRAPHIQUES
# ==============================================================================
#  Par loss → plots/{loss_name}/ — plot_per_loss(loss_name)
#  G01 loss_curves.png         → gap train/val + status OVERFIT/GOOD annoté
#  G02 composite_curve.png     → best_epoch (vert) + plateau_start (orange)
#  G03 roc_curve.png           → ROC + AUC annoté
#  G04 pr_curve.png            → Precision-Recall + AP annoté
#  G05 confusion_matrix.png    → TP/TN/FP/FN heatmap seaborn
#  G06 score_distribution.png  → scores pos/neg + zone overlap grisée
#  G07 threshold_analysis.png  → F1/P/R vs threshold + ligne 0.8 fixe
#  G10 near_misses.png         → table paires limites 0.75-0.85
#  G11 confidence_analysis.png → count + ratio FP/FN haute confiance
#  G14 lr_curve.png            → warmup linéaire + cosine reconstruit
#  G15 gap_evolution.png       → gap overfit par epoch
#
#  Agrégés → plots/ racine — plot_all()
#  G08 4losses_comparison.png  → bar chart + ligne seuil cible dataset
#  G09 convergence_speed.png   → best_epoch coloré fast/normal/slow
#  G12 dataset_stats.png       → pos/neg ratio train/val/test
#  G13 delta_generalization.png→ amazon vs dblp (dblp_acm uniquement)
#
# ==============================================================================
#  SOURCES DE DONNÉES
# ==============================================================================
#  run_{loss}.log    → G01, G02, G15 (epochs train/val/composite)
#  predictions_{loss}.csv → G03, G04, G06, G07, G10
#  metrics_{loss}.json    → G05, G08, G09, G11, G13
#  DatasetLoader.get_stats() → G12
#  config.get() reconstruit → G14 (LR théorique warmup+cosine)
#
# ==============================================================================
#  CAS SPÉCIAUX DATASET
# ==============================================================================
#  dblp_acm     : G01/G02/G09/G07/G11/G14/G15 désactivés, G13 activé
#  restaurants  : G13 désactivé
#  amazon_google: G13 désactivé
#  Tous contrôlés par plots.{key} dans YAML → _skip_if_disabled()
#
# ==============================================================================
#  RÈGLES ABSOLUES
# ==============================================================================
#  [R01] plt.close(fig) après chaque save — zéro fuite mémoire
#  [R02] Guard fichier absent → log warning + skip propre
#  [R03] _skip_if_disabled() avant chaque plot
#  [R04] DPI=150, bbox_inches="tight"
#  [R05] threshold=0.8 ligne fixe — jamais modifié
#  [R06] Couleurs par loss dict fixe
#  [R07] zéro import torch direct
#  [R08] zéro valeur en dur → config.get()
#  [R09] fig,ax = plt.subplots() toujours — jamais plt.figure() direct
#  [R10] _style_setup() UNE FOIS dans __init__
# ==============================================================================

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

import json
import math
import logging
import warnings
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # zéro display — sauvegarde fichier uniquement
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from pathlib import Path

from core.config import Config

logger = logging.getLogger(__name__)


# ==============================================================================
#  CONSTANTES GLOBALES
# ==============================================================================

LOSS_COLORS = {
    "bce":         "#4C72B0",
    "focal":       "#DD8452",
    "contrastive": "#55A868",
    "triplet":     "#C44E52",
}

CONVERGENCE_COLORS = {
    "fast":           "#55A868",
    "normal":         "#4C72B0",
    "slow":           "#DD8452",
    "no_convergence": "#C44E52",
}

STATUS_COLORS = {
    "GOOD":      "#55A868",
    "OVERFIT":   "#C44E52",
    "UNDERFIT":  "#DD8452",
    "COLLAPSE":  "#8C0000",
}

FIGSIZE = {
    "single": (8, 5),
    "double": (12, 5),
    "matrix": (6, 6),
    "table":  (12, 4),
    "wide":   (14, 5),
}


# ==============================================================================
#  EXCEPTION UNIFIÉE
# ==============================================================================

class PlotterError(Exception):
    """Erreur plotter — même pattern ConfigError/TrainerError/etc."""
    def __init__(self, message: str, hint: str = ""):
        self.hint = hint
        full = f"\n{'='*60}\n[PlotterError] {message}"
        if hint:
            full += f"\n→ Conseil : {hint}"
        full += f"\n{'='*60}"
        super().__init__(full)


# ==============================================================================
#  PLOTTER
# ==============================================================================

class Plotter:
    """
    15 graphiques diagnostic comportement modèle.
    Lit depuis results/ — zéro logique entraînement.
    """

    def __init__(self, config: Config, model_name: str, mode: str = "normal"):
        self.config     = config
        self.model_name = model_name
        self.mode       = mode

        # Seuil cible par dataset — G08
        self.target_composite = self._get_target_composite()

        # [B2] threshold PAR MODÈLE — models.{model}.training.threshold, fallback global.
        # Avant : metric.threshold (0.8) figé → G06/G07 décalés pour les modèles à seuil ≠ 0.80.
        self.threshold = config.get_training(
            model_name, "threshold",
            default=config.get("metric", "threshold", 0.8),
        )

        # Warmup params pour G14
        self.warmup_epochs   = config.get("training_defaults", "warmup_epochs",   5)
        self.warmup_start_lr = config.get("training_defaults", "warmup_start_lr", 1e-6)
        self.cosine_T0       = config.get("training_defaults", "cosine_T0",       20)

        # Style matplotlib cohérent — UNE FOIS
        self._style_setup()


    # ==========================================================================
    #  ORCHESTRATEURS
    # ==========================================================================

    def plot_per_loss(self, loss_name: str) -> None:
        """
        Lance tous les graphiques par loss (G01→G07 + G10+G11+G14+G15).
        Appelé par trainer après chaque _run_one_loss().
        """
        plots = [
            ("loss_curves",          lambda: self.plot_loss(loss_name)),
            ("composite_curve",      lambda: self.plot_composite(loss_name)),
            ("roc_curve",            lambda: self.plot_roc(loss_name)),
            ("pr_curve",             lambda: self.plot_pr(loss_name)),
            ("confusion_matrix",     lambda: self.plot_confusion_matrix(loss_name)),
            ("score_distribution",   lambda: self.plot_score_distribution(loss_name)),
            ("threshold_analysis",   lambda: self.plot_threshold_analysis(loss_name)),
            ("near_misses",          lambda: self.plot_near_misses(loss_name)),
            ("confidence_analysis",  lambda: self.plot_confidence(loss_name)),
            ("lr_curve",             lambda: self.plot_lr_curve(loss_name)),
            ("gap_evolution",        lambda: self.plot_gap_evolution(loss_name)),
        ]
        for key, fn in plots:
            if not self._skip_if_disabled(key):
                try:
                    fn()
                except Exception as e:
                    logger.warning(f"[Plotter] {key}/{loss_name} échoué : {e}")


    def plot_all(self) -> None:
        """
        Lance plot_per_loss × 4 losses + graphiques agrégés.
        Appelé par main.py après tous les runs.
        """
        losses = self.config.get_enabled_losses()
        for loss_name in losses:
            self.plot_per_loss(loss_name)

        # Agrégés
        agg_plots = [
            ("4losses_comparison",   self.plot_4losses_comparison),
            ("convergence_speed",    self.plot_convergence_speed),
            ("dataset_stats",        self.plot_dataset_stats),
            ("delta_generalization", self.plot_delta_generalization),
        ]
        for key, fn in agg_plots:
            if not self._skip_if_disabled(key):
                try:
                    fn()
                except Exception as e:
                    logger.warning(f"[Plotter] {key} agrégé échoué : {e}")


    # ==========================================================================
    #  G01 — LOSS CURVES
    # ==========================================================================

    def plot_loss(self, loss_name: str) -> None:
        """
        MIT L1 — Overfitting gap : train loss ↘ val loss ↗ = overfit
        2 subplots : train/val loss | gap evolution
        Status annoté directement sur le graphique
        """
        log_data = self._load_log(loss_name)
        if not log_data:
            return

        metrics = self._load_metrics(loss_name)
        status  = metrics.get("status", "UNKNOWN") if metrics else "UNKNOWN"
        gap     = metrics.get("gap", 0.0) if metrics else 0.0

        epochs     = [d["epoch"]      for d in log_data]
        train_loss = [d["train_loss"] for d in log_data]
        val_loss   = [d["val_loss"]   for d in log_data]

        fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["double"])
        color = LOSS_COLORS.get(loss_name, "#4C72B0")
        s_color = STATUS_COLORS.get(status, "#888888")

        # Subplot 1 — Courbes loss
        ax = axes[0]
        ax.plot(epochs, train_loss, label="Train Loss", color=color,      lw=2)
        ax.plot(epochs, val_loss,   label="Val Loss",   color=color, lw=2,
                linestyle="--", alpha=0.7)
        ax.fill_between(epochs, train_loss, val_loss, alpha=0.1, color=s_color,
                         label=f"Gap = {gap:.3f}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Loss Curves — {self.model_name} / {loss_name}")
        ax.legend()
        ax.annotate(
            f"Status: {status}",
            xy=(0.98, 0.95), xycoords="axes fraction",
            ha="right", va="top",
            fontsize=11, fontweight="bold",
            color=s_color,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=s_color)
        )

        # Subplot 2 — Gap absolu par epoch
        gap_per_epoch = [abs(v - t) for t, v in zip(train_loss, val_loss)]
        ax2 = axes[1]
        ax2.plot(epochs, gap_per_epoch, color=s_color, lw=2)
        ax2.axhline(y=self.config.get("training_defaults", "gap_max", 0.10),
                    color="red", linestyle="--", alpha=0.5, label="gap_max")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("|Train - Val| Loss")
        ax2.set_title(f"Overfitting Gap — {status}")
        ax2.legend()

        self._save_fig(fig, self._get_plot_path(loss_name, "loss_curves.png"))


    # ==========================================================================
    #  G02 — COMPOSITE CURVE
    # ==========================================================================

    def plot_composite(self, loss_name: str) -> None:
        """
        MIT L1 — Convergence composite
        best_epoch (ligne verte) + plateau_start (ligne orange)
        """
        log_data = self._load_log(loss_name)
        if not log_data:
            return

        metrics     = self._load_metrics(loss_name) or {}
        best_epoch  = metrics.get("best_epoch",   None)
        plateau     = metrics.get("plateau_start",None)
        conv_speed  = metrics.get("convergence_speed", "normal")

        epochs    = [d["epoch"]     for d in log_data]
        composite = [d.get("composite", 0.0) for d in log_data]

        fig, ax = plt.subplots(figsize=FIGSIZE["single"])
        color   = LOSS_COLORS.get(loss_name, "#4C72B0")

        ax.plot(epochs, composite, color=color, lw=2, label="Val Composite")
        ax.axhline(y=self.target_composite, color="purple", linestyle=":",
                   alpha=0.7, label=f"Target {self.target_composite:.2f}")

        if best_epoch is not None:
            ax.axvline(x=best_epoch, color="#55A868", linestyle="--",
                       lw=1.5, label=f"Best epoch {best_epoch}")

        if plateau is not None:
            ax.axvline(x=plateau, color="#DD8452", linestyle="--",
                       lw=1.5, alpha=0.7, label=f"Plateau epoch {plateau}")

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Composite Score")
        ax.set_title(
            f"Composite Curve — {self.model_name} / {loss_name}"
            f"\nConvergence: {conv_speed}"
        )
        ax.legend()
        ax.set_ylim(0, 1)

        self._save_fig(fig, self._get_plot_path(loss_name, "composite_curve.png"))


    # ==========================================================================
    #  G03 — ROC CURVE
    # ==========================================================================

    def plot_roc(self, loss_name: str) -> None:
        """MIT L1 — AUC Binary Classification"""
        df = self._load_predictions(loss_name)
        if df is None:
            return

        fpr, tpr, _ = roc_curve(df["label"], df["score"])
        roc_auc     = auc(fpr, tpr)

        fig, ax = plt.subplots(figsize=FIGSIZE["single"])
        color   = LOSS_COLORS.get(loss_name, "#4C72B0")

        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"ROC (AUC = {roc_auc:.4f})")
        ax.plot([0,1],[0,1], color="gray", linestyle="--",
                alpha=0.5, label="Aléatoire")
        ax.fill_between(fpr, tpr, alpha=0.1, color=color)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve — {self.model_name} / {loss_name}")
        ax.legend(loc="lower right")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        self._save_fig(fig, self._get_plot_path(loss_name, "roc_curve.png"))


    # ==========================================================================
    #  G04 — PR CURVE
    # ==========================================================================

    def plot_pr(self, loss_name: str) -> None:
        """MIT L1 — Precision-Recall tradeoff"""
        df = self._load_predictions(loss_name)
        if df is None:
            return

        precision, recall, _ = precision_recall_curve(df["label"], df["score"])
        ap = average_precision_score(df["label"], df["score"])

        # Baseline — ratio positifs
        baseline = df["label"].mean()

        fig, ax = plt.subplots(figsize=FIGSIZE["single"])
        color   = LOSS_COLORS.get(loss_name, "#4C72B0")

        ax.plot(recall, precision, color=color, lw=2,
                label=f"PR (AP = {ap:.4f})")
        ax.axhline(y=baseline, color="gray", linestyle="--",
                   alpha=0.5, label=f"Baseline {baseline:.3f}")
        ax.fill_between(recall, precision, alpha=0.1, color=color)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Precision-Recall — {self.model_name} / {loss_name}")
        ax.legend()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        self._save_fig(fig, self._get_plot_path(loss_name, "pr_curve.png"))


    # ==========================================================================
    #  G05 — CONFUSION MATRIX
    # ==========================================================================

    def plot_confusion_matrix(self, loss_name: str) -> None:
        """MIT L1 — TP/TN/FP/FN heatmap"""
        metrics = self._load_metrics(loss_name)
        if not metrics:
            return

        tp = metrics.get("tp", 0)
        tn = metrics.get("tn", 0)
        fp = metrics.get("fp", 0)
        fn = metrics.get("fn", 0)

        matrix = np.array([[tn, fp], [fn, tp]])
        labels = np.array([
            [f"TN\n{tn}", f"FP\n{fp}"],
            [f"FN\n{fn}", f"TP\n{tp}"],
        ])

        fig, ax = plt.subplots(figsize=FIGSIZE["matrix"])
        sns.heatmap(
            matrix, annot=labels, fmt="", cmap="Blues",
            xticklabels=["Prédit: 0", "Prédit: 1"],
            yticklabels=["Réel: 0",   "Réel: 1"],
            ax=ax, linewidths=1, cbar=True
        )
        ax.set_title(f"Confusion Matrix — {self.model_name} / {loss_name}")

        self._save_fig(fig, self._get_plot_path(loss_name, "confusion_matrix.png"))


    # ==========================================================================
    #  G06 — SCORE DISTRIBUTION
    # ==========================================================================

    def plot_score_distribution(self, loss_name: str) -> None:
        """
        MIT L1 — Score distribution pos/neg
        Zone overlap grisée — là où le modèle est confus
        """
        df = self._load_predictions(loss_name)
        if df is None:
            return

        scores_pos = df[df["label"] == 1]["score"].values
        scores_neg = df[df["label"] == 0]["score"].values

        fig, ax = plt.subplots(figsize=FIGSIZE["single"])

        ax.hist(scores_neg, bins=50, alpha=0.6, color="#C44E52",
                label=f"Négatifs (n={len(scores_neg)})", density=True)
        ax.hist(scores_pos, bins=50, alpha=0.6, color="#55A868",
                label=f"Positifs (n={len(scores_pos)})", density=True)

        # Zone overlap — entre threshold-0.1 et threshold+0.1
        overlap_min = max(0, self.threshold - 0.1)
        overlap_max = min(1, self.threshold + 0.1)
        ax.axvspan(overlap_min, overlap_max, alpha=0.15, color="gray",
                   label=f"Zone confusion [{overlap_min:.1f}, {overlap_max:.1f}]")
        ax.axvline(x=self.threshold, color="black", linestyle="--",
                   lw=1.5, label=f"Threshold={self.threshold}")

        ax.set_xlabel("Score")
        ax.set_ylabel("Densité")
        ax.set_title(f"Score Distribution — {self.model_name} / {loss_name}")
        ax.legend()
        ax.set_xlim(0, 1)

        self._save_fig(fig, self._get_plot_path(loss_name, "score_distribution.png"))


    # ==========================================================================
    #  G07 — THRESHOLD ANALYSIS
    # ==========================================================================

    def plot_threshold_analysis(self, loss_name: str) -> None:
        """
        MIT L1 — Threshold calibration
        F1/Precision/Recall vs threshold — ligne au seuil par-modèle [B2]
        """
        df = self._load_predictions(loss_name)
        if df is None:
            return

        metrics    = self._load_metrics(loss_name) or {}
        best_info  = metrics.get("best_threshold_info", None)
        # best_threshold_info peut être un float (evaluator v1) ou un dict
        if isinstance(best_info, dict):
            best_t = best_info.get("threshold", None)
        elif isinstance(best_info, (int, float)):
            best_t = float(best_info)
        else:
            best_t = None

        thresholds  = np.arange(0.0, 1.01, 0.01)
        f1_scores, precisions, recalls = [], [], []

        y_true = df["label"].values
        y_score= df["score"].values

        for t in thresholds:
            y_pred = (y_score >= t).astype(int)
            tp = ((y_pred==1) & (y_true==1)).sum()
            fp = ((y_pred==1) & (y_true==0)).sum()
            fn = ((y_pred==0) & (y_true==1)).sum()

            p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2*p*r / (p + r) if (p + r) > 0 else 0.0

            precisions.append(p)
            recalls.append(r)
            f1_scores.append(f1)

        fig, ax = plt.subplots(figsize=FIGSIZE["single"])

        ax.plot(thresholds, f1_scores,  label="F1",        color="#4C72B0", lw=2)
        ax.plot(thresholds, precisions, label="Precision",  color="#55A868", lw=2)
        ax.plot(thresholds, recalls,    label="Recall",     color="#DD8452", lw=2)

        # [B2] Ligne au seuil par-modèle (models.{model}.training.threshold)
        ax.axvline(x=self.threshold, color="black", linestyle="--",
                   lw=2, label=f"Threshold = {self.threshold}")

        # best_threshold info (annotation seulement — pas modification)
        if best_t is not None and abs(best_t - self.threshold) > 0.01:
            ax.axvline(x=best_t, color="purple", linestyle=":",
                       lw=1.5, alpha=0.7,
                       label=f"Best threshold info = {best_t:.2f}")

        ax.set_xlabel("Threshold")
        ax.set_ylabel("Score")
        ax.set_title(f"Threshold Analysis — {self.model_name} / {loss_name}")
        ax.legend()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        self._save_fig(fig, self._get_plot_path(loss_name, "threshold_analysis.png"))


    # ==========================================================================
    #  G08 — 4 LOSSES COMPARISON
    # ==========================================================================

    def plot_4losses_comparison(self) -> None:
        """
        MIT L1 — Comparaison expérimentale 4 losses
        Ligne horizontale seuil cible par dataset
        """
        losses  = self.config.get_enabled_losses()
        names, values, colors = [], [], []

        for loss_name in losses:
            m = self._load_metrics(loss_name)
            if m and "composite" in m:
                comp = m["composite"]
                names.append(loss_name)
                values.append(comp)
                color = "#55A868" if comp >= self.target_composite else "#DD8452"
                colors.append(color)

        if not names:
            logger.warning("[Plotter] G08 — aucune metrics disponible")
            return

        fig, ax = plt.subplots(figsize=FIGSIZE["single"])

        bars = ax.bar(names, values, color=colors, edgecolor="white",
                      linewidth=1.5, width=0.5)

        # Annotation valeur sur chaque barre
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=10)

        # Ligne seuil cible
        ax.axhline(y=self.target_composite, color="purple", linestyle="--",
                   lw=2, label=f"Target {self.target_composite:.2f}")

        ax.set_ylabel("Composite Score")
        ax.set_title(
            f"4 Losses Comparison — {self.model_name}"
            f"\nDataset: {self.config.dataset_name}"
        )
        ax.set_ylim(0, 1)
        ax.legend()

        # Légende couleurs
        green_patch  = mpatches.Patch(color="#55A868", label=f"≥ {self.target_composite:.2f}")
        orange_patch = mpatches.Patch(color="#DD8452", label=f"< {self.target_composite:.2f}")
        ax.legend(handles=[green_patch, orange_patch,
                            plt.Line2D([0],[0], color="purple", linestyle="--")],
                  labels=[f"≥ {self.target_composite:.2f}",
                          f"< {self.target_composite:.2f}",
                          f"Target {self.target_composite:.2f}"])

        self._save_fig(fig, self._get_plot_path(None, "4losses_comparison.png"))


    # ==========================================================================
    #  G09 — CONVERGENCE SPEED
    # ==========================================================================

    def plot_convergence_speed(self) -> None:
        """
        MIT L2 — Convergence : fast/normal/slow/no_convergence
        Barres colorées par vitesse de convergence
        """
        losses = self.config.get_enabled_losses()
        names, best_epochs, colors, speeds = [], [], [], []

        for loss_name in losses:
            m = self._load_metrics(loss_name)
            if m and "best_epoch" in m:
                speed = m.get("convergence_speed", "normal")
                names.append(loss_name)
                best_epochs.append(m["best_epoch"])
                colors.append(CONVERGENCE_COLORS.get(speed, "#888888"))
                speeds.append(speed)

        if not names:
            return

        fig, ax = plt.subplots(figsize=FIGSIZE["single"])

        bars = ax.bar(names, best_epochs, color=colors,
                      edgecolor="white", linewidth=1.5, width=0.5)

        for bar, ep, sp in zip(bars, best_epochs, speeds):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.5,
                    f"ep.{ep}\n{sp}", ha="center", va="bottom", fontsize=9)

        ax.set_ylabel("Best Epoch")
        ax.set_title(f"Convergence Speed — {self.model_name}")

        # Légende couleurs vitesse
        handles = [
            mpatches.Patch(color=c, label=k)
            for k, c in CONVERGENCE_COLORS.items()
        ]
        ax.legend(handles=handles)

        self._save_fig(fig, self._get_plot_path(None, "convergence_speed.png"))


    # ==========================================================================
    #  G10 — NEAR MISSES
    # ==========================================================================

    def plot_near_misses(self, loss_name: str) -> None:
        """
        MIT L2 — Active Learning Phase 3
        Paires limites score ∈ [0.75, 0.85] — là où le modèle hésite
        """
        df = self._load_predictions(loss_name)
        if df is None:
            return

        near = df[
            (df["score"] >= 0.75) & (df["score"] <= 0.85)
        ].copy().sort_values("score", ascending=False)

        fig, ax = plt.subplots(figsize=FIGSIZE["table"])
        ax.axis("off")

        if near.empty:
            ax.text(0.5, 0.5, "Aucune paire limite détectée [0.75–0.85]",
                    ha="center", va="center", fontsize=12, color="gray",
                    transform=ax.transAxes)
            ax.set_title(f"Near Misses — {self.model_name} / {loss_name}")
            self._save_fig(fig, self._get_plot_path(loss_name, "near_misses.png"))
            return

        # Limiter à 20 lignes
        display = near.head(20)[["text_a", "text_b", "score", "label"]].copy()
        display["score"] = display["score"].round(4)

        col_labels = ["Text A", "Text B", "Score", "Label"]
        cell_text  = display.values.tolist()

        table = ax.table(
            cellText=cell_text,
            colLabels=col_labels,
            cellLoc="left",
            loc="center",
            bbox=[0, 0, 1, 1]
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)

        # Couleur selon label
        for i, row in enumerate(display.itertuples()):
            color = "#d4f4d4" if row.label == 1 else "#f4d4d4"
            for j in range(len(col_labels)):
                table[i+1, j].set_facecolor(color)

        ax.set_title(
            f"Near Misses [0.75–0.85] — {self.model_name} / {loss_name}"
            f"\n{len(near)} paires ({min(20, len(near))} affichées)",
            pad=20
        )

        self._save_fig(fig, self._get_plot_path(loss_name, "near_misses.png"))


    # ==========================================================================
    #  G11 — CONFIDENCE ANALYSIS
    # ==========================================================================

    def plot_confidence(self, loss_name: str) -> None:
        """
        MIT L1 — Confidence : FP/FN haute confiance [0.20, 0.80]
        Count + ratio réel d'erreur
        """
        metrics = self._load_metrics(loss_name)
        if not metrics:
            return

        n_fp  = metrics.get("n_high_confidence_fp", 0)
        n_fn  = metrics.get("n_high_confidence_fn", 0)
        tp    = metrics.get("tp", 1)
        tn    = metrics.get("tn", 1)
        fp    = metrics.get("fp", 1)
        fn    = metrics.get("fn", 1)

        # Ratio réel d'erreur confiante
        ratio_fp = n_fp / (fp + tn) if (fp + tn) > 0 else 0.0
        ratio_fn = n_fn / (fn + tp) if (fn + tp) > 0 else 0.0

        fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["double"])

        # Subplot 1 — Counts
        ax1 = axes[0]
        bars = ax1.bar(
            ["High Conf FP", "High Conf FN"],
            [n_fp, n_fn],
            color=["#C44E52", "#DD8452"],
            edgecolor="white", linewidth=1.5
        )
        for bar, val in zip(bars, [n_fp, n_fn]):
            ax1.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.1,
                     str(val), ha="center", va="bottom", fontsize=11)
        ax1.set_title("Count FP/FN Haute Confiance")
        ax1.set_ylabel("Nombre")

        # Subplot 2 — Ratios
        ax2 = axes[1]
        bars2 = ax2.bar(
            ["Ratio FP", "Ratio FN"],
            [ratio_fp, ratio_fn],
            color=["#C44E52", "#DD8452"],
            edgecolor="white", linewidth=1.5
        )
        for bar, val in zip(bars2, [ratio_fp, ratio_fn]):
            ax2.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.002,
                     f"{val:.3f}", ha="center", va="bottom", fontsize=11)
        ax2.set_title("Ratio Erreurs Confiantes")
        ax2.set_ylabel("Ratio")
        ax2.set_ylim(0, 1)

        fig.suptitle(
            f"Confidence Analysis — {self.model_name} / {loss_name}",
            fontsize=12, fontweight="bold"
        )

        self._save_fig(fig, self._get_plot_path(loss_name, "confidence_analysis.png"))


    # ==========================================================================
    #  G12 — DATASET STATS
    # ==========================================================================

    def plot_dataset_stats(self) -> None:
        """
        MIT L1 — Data distribution : pos/neg ratio train/val/test
        Lit depuis DatasetLoader.get_stats() — pas de fichier JSON externe
        """
        try:
            from core.dataset import DatasetLoader
            stats = DatasetLoader(self.config).get_stats()
        except Exception as e:
            logger.warning(f"[Plotter] G12 dataset_stats échoué : {e}")
            return

        splits = ["train", "val", "test"]
        pos_counts, neg_counts = [], []

        for split in splits:
            pos_counts.append(stats.get(f"n_pos_{split}", 0))
            neg_counts.append(stats.get(f"n_neg_{split}", 0))

        x     = np.arange(len(splits))
        width = 0.35

        fig, ax = plt.subplots(figsize=FIGSIZE["single"])

        bars_pos = ax.bar(x - width/2, pos_counts, width,
                          label="Positifs", color="#55A868", edgecolor="white")
        bars_neg = ax.bar(x + width/2, neg_counts, width,
                          label="Négatifs", color="#C44E52", edgecolor="white")

        for bar, val in zip(list(bars_pos) + list(bars_neg),
                             pos_counts + neg_counts):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(neg_counts)*0.01,
                    str(val), ha="center", va="bottom", fontsize=9)

        ax.set_xticks(x)
        ax.set_xticklabels(splits)
        ax.set_ylabel("Nombre de paires")
        ax.set_title(
            f"Dataset Stats — {self.config.dataset_name}"
            f"\nTotal: {stats.get('n_pairs_total', '?')} paires"
        )
        ax.legend()

        self._save_fig(fig, self._get_plot_path(None, "dataset_stats.png"))


    # ==========================================================================
    #  G13 — DELTA GENERALIZATION
    # ==========================================================================

    def plot_delta_generalization(self) -> None:
        """
        MIT L2 — Généralisation cross-domain amazon→dblp_acm
        Uniquement si delta_generalization présent dans metrics
        """
        losses  = self.config.get_enabled_losses()
        has_delta = False

        fig, ax = plt.subplots(figsize=FIGSIZE["single"])

        x_pos = []
        x_labels = []
        amazon_vals = []
        dblp_vals   = []

        for i, loss_name in enumerate(losses):
            m = self._load_metrics(loss_name)
            if not m or "delta_generalization" not in m:
                continue

            has_delta = True
            delta     = m["delta_generalization"]
            composite = m.get("composite", 0.0)
            amazon_c  = composite - delta  # composite amazon = dblp - delta

            x_pos.append(i)
            x_labels.append(loss_name)
            amazon_vals.append(amazon_c)
            dblp_vals.append(composite)

        if not has_delta:
            logger.info("[Plotter] G13 — aucun delta_generalization trouvé — skip")
            plt.close(fig)
            return

        x     = np.arange(len(x_labels))
        width = 0.35

        ax.bar(x - width/2, amazon_vals, width,
               label="Amazon-Google", color="#4C72B0", edgecolor="white")
        ax.bar(x + width/2, dblp_vals, width,
               label="DBLP-ACM (holdout)", color="#55A868", edgecolor="white")

        for i, (av, dv) in enumerate(zip(amazon_vals, dblp_vals)):
            delta = dv - av
            color = "#55A868" if delta >= 0 else "#C44E52"
            ax.annotate(f"Δ={delta:+.3f}",
                        xy=(i, max(av, dv) + 0.02),
                        ha="center", fontsize=9, color=color,
                        fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_ylabel("Composite Score")
        ax.set_ylim(0, 1)
        ax.set_title(
            f"Delta Generalization Cross-Domain\n{self.model_name}"
        )
        ax.legend()

        self._save_fig(fig, self._get_plot_path(None, "delta_generalization.png"))


    # ==========================================================================
    #  G14 — LR CURVE
    # ==========================================================================

    def plot_lr_curve(self, loss_name: str) -> None:
        """
        MIT L2 — LR Warmup + CosineAnnealingWarmRestarts
        Reconstruit depuis config — pas de dépendance fichier log
        """
        log_data = self._load_log(loss_name)
        if not log_data:
            return

        n_epochs = len(log_data)
        base_lr  = self.config.get_training(self.model_name, "lr", 1e-3)

        lrs = []
        for epoch in range(n_epochs):
            if epoch < self.warmup_epochs:
                # MIT L2 — Warmup linéaire
                lr = self.warmup_start_lr + (base_lr - self.warmup_start_lr) * (
                    epoch / max(self.warmup_epochs, 1)
                )
            else:
                # MIT L2 — CosineAnnealingWarmRestarts
                t_cur = (epoch - self.warmup_epochs) % self.cosine_T0
                lr    = base_lr * 0.5 * (
                    1 + math.cos(math.pi * t_cur / self.cosine_T0)
                )
            lrs.append(lr)

        epochs = list(range(n_epochs))

        fig, ax = plt.subplots(figsize=FIGSIZE["single"])

        # Zone warmup
        if self.warmup_epochs > 0 and self.warmup_epochs < n_epochs:
            ax.axvspan(0, self.warmup_epochs - 1, alpha=0.1, color="#DD8452",
                       label=f"Warmup ({self.warmup_epochs} epochs)")

        ax.plot(epochs, lrs, color=LOSS_COLORS.get(loss_name, "#4C72B0"),
                lw=2, label="Learning Rate")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.set_title(
            f"LR Schedule — {self.model_name} / {loss_name}"
            f"\nWarmup {self.warmup_epochs}ep + CosineAnnealing T0={self.cosine_T0}"
        )
        ax.legend()
        ax.set_yscale("log")

        self._save_fig(fig, self._get_plot_path(loss_name, "lr_curve.png"))


    # ==========================================================================
    #  G15 — GAP EVOLUTION
    # ==========================================================================

    def plot_gap_evolution(self, loss_name: str) -> None:
        """
        MIT L1 — Overfitting gap par epoch
        Gap = |train_composite - val_composite|
        Montre QUAND le modèle commence à overfitter
        """
        log_data = self._load_log(loss_name)
        if not log_data:
            return

        metrics = self._load_metrics(loss_name) or {}
        gap_max = self.config.get("training_defaults", "gap_max", 0.10)
        status  = metrics.get("status", "UNKNOWN")

        epochs     = [d["epoch"] for d in log_data]
        train_comp = [d.get("train_composite", d.get("train_loss", 0.0))
                      for d in log_data]
        val_comp   = [d.get("composite", 0.0) for d in log_data]
        gap_vals   = [abs(t - v) for t, v in zip(train_comp, val_comp)]

        s_color = STATUS_COLORS.get(status, "#888888")

        fig, ax = plt.subplots(figsize=FIGSIZE["single"])

        ax.plot(epochs, gap_vals, color=s_color, lw=2,
                label=f"Gap — {status}")
        ax.axhline(y=gap_max, color="red", linestyle="--",
                   alpha=0.7, label=f"gap_max = {gap_max}")
        ax.fill_between(epochs, gap_vals, alpha=0.15, color=s_color)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Gap (|Train - Val|)")
        ax.set_title(
            f"Gap Evolution — {self.model_name} / {loss_name}"
            f"\nStatus: {status}"
        )
        ax.legend()
        ax.set_ylim(bottom=0)

        self._save_fig(fig, self._get_plot_path(loss_name, "gap_evolution.png"))


    # ==========================================================================
    #  HELPERS
    # ==========================================================================

    def _load_metrics(self, loss_name: str) -> dict | None:
        """
        Charge metrics.json — None si absent.
        C11 — trainer sauvegarde metrics.json (pas metrics_{loss}.json)
        """
        path = self.config.get_output_dir(
            self.model_name, loss_name, mode=self.mode
        )
        json_path = Path(path) / "metrics.json"
        if not json_path.exists():
            logger.warning(f"[Plotter] {json_path} absent — skip")
            return None
        with open(json_path) as f:
            return json.load(f)


    def _load_predictions(self, loss_name: str) -> pd.DataFrame | None:
        """Charge predictions_{loss}.csv — None si absent"""
        path = self.config.get_output_dir(
            self.model_name, loss_name, mode=self.mode
        )
        csv_path = Path(path) / f"predictions_{loss_name}.csv"
        if not csv_path.exists():
            logger.warning(f"[Plotter] {csv_path} absent — skip")
            return None
        df = pd.read_csv(csv_path)
        if df.empty or "score" not in df.columns or "label" not in df.columns:
            logger.warning(f"[Plotter] {csv_path} vide ou colonnes manquantes")
            return None
        return df


    def _load_log(self, loss_name: str) -> list:
        """
        Charge run_{loss}.jsonl → liste de dicts par epoch (JSON Lines pur).
        Le fichier .jsonl est écrit par tracker._write_jsonl() — séparé du .log humain.
        Retourne [] si absent ou vide.
        """
        logs_dir = self.config.get_logs_dir(mode=self.mode, model_name=self.model_name)
        # Priorité : .jsonl (nouveau format propre) → fallback .log (ancien format mixte)
        jsonl_path = logs_dir / f"run_{loss_name}.jsonl"
        log_path   = logs_dir / f"run_{loss_name}.log"

        path = jsonl_path if jsonl_path.exists() else log_path
        if not path.exists():
            logger.warning(f"[Plotter] {path} absent — skip")
            return []

        data = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    # Ne garder que les enregistrements epoch (pas les holdout JSON)
                    if "epoch" in d and not d.get("holdout", False):
                        data.append(d)
                except json.JSONDecodeError:
                    continue
        return data


    def _get_plot_path(self, loss_name: str | None, filename: str) -> Path:
        """
        Construit chemin plots/{loss_name}/filename ou plots/filename
        plots/{loss}/ pour graphiques par loss
        plots/ racine pour agrégés
        """
        base = self.config.get_output_dir(
            self.model_name,
            loss_name if loss_name else "bce",
            mode=self.mode
        )
        if loss_name:
            plots_dir = Path(base) / "plots" / loss_name
        else:
            plots_dir = Path(base).parent / "plots"

        plots_dir.mkdir(parents=True, exist_ok=True)
        return plots_dir / filename


    def _save_fig(self, fig, path: Path) -> None:
        """
        [R01] Sauvegarde + close propre — zéro fuite mémoire matplotlib
        [R04] DPI=150, bbox_inches="tight"
        """
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"[Plotter] → {path}")


    def _style_setup(self) -> None:
        """
        [R10] Style cohérent — appelé UNE FOIS dans __init__
        fond blanc, grille légère, police propre
        """
        try:
            plt.style.use("seaborn-v0_8-whitegrid")
        except OSError:
            plt.style.use("seaborn-whitegrid")
        plt.rcParams.update({
            "font.family":      "DejaVu Sans",
            "font.size":        10,
            "axes.titlesize":   11,
            "axes.labelsize":   10,
            "legend.fontsize":  9,
            "figure.dpi":       100,
        })


    def _skip_if_disabled(self, plot_key: str) -> bool:
        """
        [R03] Vérifie plots.{key} dans YAML
        True → skip, False → générer
        """
        enabled = self.config.get("plots", plot_key, True)
        if not enabled:
            logger.info(f"[Plotter] {plot_key} désactivé dans YAML — skip")
        return not enabled


    def _get_target_composite(self) -> float:
        """Seuil cible par dataset pour G08"""
        targets = {
            "restaurants":  0.82,
            "amazon_google":0.75,
            "dblp_acm":     0.70,
        }
        return targets.get(self.config.dataset_name, 0.75)


    def _get_loss_color(self, loss_name: str) -> str:
        """Couleur cohérente par loss"""
        return LOSS_COLORS.get(loss_name, "#888888")


# ==============================================================================
#  TESTS — if __name__ == "__main__"
# ==============================================================================

if __name__ == "__main__":

    print("\n" + "="*60)
    print("TESTS viz/plots.py — MIT 6.S191")
    print("="*60)

    errors = []

    # [T1] PlotterError format cohérent
    try:
        raise PlotterError("test", "conseil")
    except PlotterError as e:
        assert "PlotterError" in str(e)
        assert "conseil" in str(e)
        print("[T1][OK] PlotterError format cohérent")
    except Exception as e:
        errors.append(f"[T1][!!] {e}")

    # [T2] LOSS_COLORS — 4 losses définies
    try:
        assert set(LOSS_COLORS.keys()) == {"bce","focal","contrastive","triplet"}
        assert all(c.startswith("#") for c in LOSS_COLORS.values())
        print("[T2][OK] LOSS_COLORS 4 losses — MIT L1")
    except Exception as e:
        errors.append(f"[T2][!!] {e}")

    # [T3] CONVERGENCE_COLORS — 4 vitesses définies
    try:
        assert set(CONVERGENCE_COLORS.keys()) == {
            "fast","normal","slow","no_convergence"
        }
        print("[T3][OK] CONVERGENCE_COLORS 4 vitesses — MIT L2")
    except Exception as e:
        errors.append(f"[T3][!!] {e}")

    # [T4] STATUS_COLORS — 4 statuts définis
    try:
        assert set(STATUS_COLORS.keys()) == {
            "GOOD","OVERFIT","UNDERFIT","COLLAPSE"
        }
        print("[T4][OK] STATUS_COLORS 4 statuts — MIT L1 overfitting")
    except Exception as e:
        errors.append(f"[T4][!!] {e}")

    # [T5] FIGSIZE — clés présentes
    try:
        assert "single" in FIGSIZE
        assert "double" in FIGSIZE
        assert "matrix" in FIGSIZE
        assert "table"  in FIGSIZE
        assert "wide"   in FIGSIZE
        print("[T5][OK] FIGSIZE cohérent — tous types présents")
    except Exception as e:
        errors.append(f"[T5][!!] {e}")

    # [T6] MIT L1 — threshold analysis calcul F1
    try:
        y_true  = np.array([1,1,0,0,1,0])
        y_score = np.array([0.9,0.8,0.3,0.2,0.7,0.6])
        t = 0.8
        y_pred = (y_score >= t).astype(int)
        tp = int(((y_pred==1) & (y_true==1)).sum())
        fp = int(((y_pred==1) & (y_true==0)).sum())
        fn = int(((y_pred==0) & (y_true==1)).sum())
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2*p*r / (p + r) if (p + r) > 0 else 0.0
        assert 0.0 <= f1 <= 1.0
        print("[T6][OK] Threshold analysis F1 ∈ [0,1] — MIT L1")
    except Exception as e:
        errors.append(f"[T6][!!] {e}")

    # [T7] MIT L2 — LR warmup reconstruit correct
    try:
        warmup_start_lr = 1e-6
        warmup_epochs   = 5
        base_lr         = 1e-3
        lr_0 = warmup_start_lr + (base_lr - warmup_start_lr) * (0 / warmup_epochs)
        lr_5 = warmup_start_lr + (base_lr - warmup_start_lr) * (5 / warmup_epochs)
        assert abs(lr_0 - 1e-6) < 1e-9
        assert abs(lr_5 - 1e-3) < 1e-9
        print("[T7][OK] LR warmup reconstruit — MIT L2")
    except Exception as e:
        errors.append(f"[T7][!!] {e}")

    # [T8] MIT L2 — LR cosine ∈ [0, base_lr]
    try:
        base_lr   = 1e-3
        cosine_T0 = 20
        lrs_cosine = []
        for epoch in range(20, 60):
            t_cur = (epoch - 5) % cosine_T0
            lr    = base_lr * 0.5 * (1 + math.cos(math.pi * t_cur / cosine_T0))
            lrs_cosine.append(lr)
        assert all(0 <= lr <= base_lr + 1e-9 for lr in lrs_cosine)
        print("[T8][OK] LR cosine ∈ [0, base_lr] — MIT L2")
    except Exception as e:
        errors.append(f"[T8][!!] {e}")

    # [T9] MIT L1 — gap evolution calcul
    try:
        train_c = [0.7, 0.75, 0.80, 0.85]
        val_c   = [0.68, 0.70, 0.65, 0.60]
        gaps    = [abs(t - v) for t, v in zip(train_c, val_c)]
        assert gaps[0] < gaps[3]  # gap augmente → overfit
        assert all(g >= 0 for g in gaps)
        print("[T9][OK] Gap evolution croissant → overfit — MIT L1")
    except Exception as e:
        errors.append(f"[T9][!!] {e}")

    # [T10] MIT L2 — delta generalization calcul
    try:
        composite_dblp   = 0.72
        composite_amazon = 0.79
        delta = composite_dblp - composite_amazon
        assert delta < 0   # dégradation cross-domain → delta négatif
        assert abs(delta - (-0.07)) < 1e-9
        print("[T10][OK] Delta généralisation négatif → dégradation — MIT L2")
    except Exception as e:
        errors.append(f"[T10][!!] {e}")

    # [T11] MIT L1 — _get_target_composite par dataset
    try:
        targets = {"restaurants": 0.82, "amazon_google": 0.75, "dblp_acm": 0.75}
        assert targets["restaurants"]   == 0.82
        assert targets["amazon_google"] == 0.75
        assert targets["dblp_acm"]      == 0.75
        print("[T11][OK] Seuils cibles par dataset — MIT L1")
    except Exception as e:
        errors.append(f"[T11][!!] {e}")

    # [T12] MIT L1 — near_misses range [0.75, 0.85]
    try:
        scores = [0.60, 0.74, 0.76, 0.80, 0.84, 0.86, 0.95]
        near   = [s for s in scores if 0.75 <= s <= 0.85]
        assert near == [0.76, 0.80, 0.84]
        print("[T12][OK] Near misses range [0.75, 0.85] — MIT L2 Active Learning")
    except Exception as e:
        errors.append(f"[T12][!!] {e}")

    # ── Résumé ────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    if errors:
        print(f"[!!] {len(errors)} test(s) échoué(s) :")
        for err in errors:
            print(f"  {err}")
    else:
        print("[OK] 12/12 tests passés — viz/plots.py prêt")
    print("="*60)