# ==============================================================================
#  Fichier   : core/losses.py
#  Rôle      : 4 fonctions de perte indépendantes pour le Siamese Network
#              BCE, Focal, Contrastive, Triplet — comparaison expérimentale
#  Dépend de : core/config.py (VALID_LOSSES)
#  Utilisé   : core/trainer.py  (via build_loss)
#  MIT L1    : BCE, Focal Loss, Empirical Loss (reduction=mean),
#              Label Smoothing, Stabilité numérique (clamp), Backpropagation
#  MIT L2    : Contrastive Loss, Triplet Loss, Metric Learning,
#              Distance cosine, Normalisation L2 embeddings
# ------------------------------------------------------------------------------
#  CE QUI SE PASSE DANS CE FICHIER
# ------------------------------------------------------------------------------
#
#  1. trainer.py appelle cfg.get_loss_params(loss_name)      ← lit le YAML
#  2. trainer.py appelle build_loss(loss_name, params)       ← factory ici
#  3. Pour BCE / Focal :
#       emb_a  = model.encode(ids_a, mask_a)                 ← dans trainer
#       emb_b  = model.encode(ids_b, mask_b)                 ← dans trainer
#       score  = sigmoid(cosine(emb_a, emb_b))               ← dans trainer
#       loss   = criterion(score, labels)                    ← ici
#  4. Pour Contrastive :
#       loss   = criterion(labels, emb_a, emb_b)             ← ici
#               = y·d² + (1-y)·max(0, margin-d)²
#               d = 1 - cosine(normalize(emb_a), normalize(emb_b))
#  5. Pour Triplet :
#       loss   = criterion(emb_a, emb_p, emb_n)              ← ici
#               = max(0, d(a,p) - d(a,n) + margin)
#  6. criterion.get_params()  → dict envoyé à MLflow tracker ← ici
#
# ------------------------------------------------------------------------------
#  ÉTAPES RÉALISÉES
# ------------------------------------------------------------------------------
#
#  [✅ E1] LossError(Exception)     — format ═══ cohérent ConfigError
#  [✅ E2] BCELoss(nn.Module)       — label_smoothing + pos_weight + clamp
#  [✅ E3] FocalLoss(nn.Module)     — alpha (class-dépendant α_t) /gamma + label_smoothing
#  [✅ E4] ContrastiveLoss(nn.Module)— cosine distance + normalisation L2
#  [✅ E5] TripletLoss(nn.Module)   — cosine distance + guard shapes
#  [✅ E6] build_loss(name, params) — factory stateless → nn.Module
#  [✅ E7] get_params() × 4        — dict pour MLflow sur chaque classe
#  [✅ E8] __repr__() × 4          — debug cohérent avec le projet
#  [✅ E9] 10 tests __main__        — T1→T10, MIT L1 + L2 couverts
#
# ------------------------------------------------------------------------------
#  STATUT    : ✅ COMPLET — v1.0
#  Version   : 1.0
#  Créé le   : 06 Mai 2026
# ==============================================================================# ==============================================================================

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from core.config import VALID_LOSSES


# ──────────────────────────────────────────────────────────────────────────────
#  Exception
# ──────────────────────────────────────────────────────────────────────────────

class LossError(Exception):
    """Erreur dédiée à losses.py — format cohérent avec ConfigError."""

    def __init__(self, message: str, hint: str = ""):
        bar = "═" * 60
        lines = [f"\n{bar}", f"  LossError : {message}"]
        if hint:
            lines.append(f"  Conseil   : {hint}")
        lines.append(bar)
        super().__init__("\n".join(lines))


# ──────────────────────────────────────────────────────────────────────────────
#  1. BCELoss
# ──────────────────────────────────────────────────────────────────────────────

class BCELoss(nn.Module):
    """
    MIT L1 — Binary Cross Entropy avec Label Smoothing et pos_weight optionnel.

    Formule (sans smoothing) :
        L = -[ y·log(ŷ) + (1-y)·log(1-ŷ) ]

    Formule (avec smoothing ε) :
        y_smooth = y·(1-ε) + ε/2
        L = -[ y_s·log(ŷ) + (1-y_s)·log(1-ŷ) ]

    Attend :
        scores : FloatTensor(batch,) — sigmoid déjà appliqué dans le modèle
        labels : FloatTensor(batch,) ou (batch, 1) — 0.0 ou 1.0
    """

    def __init__(
        self,
        label_smoothing: float = 0.0,
        pos_weight: Optional[float] = None,
        reduction: str = "mean",
    ):
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise LossError(
                f"reduction='{reduction}' invalide",
                hint="Valeurs acceptées : 'mean', 'sum', 'none'"
            )
        if not (0.0 <= label_smoothing < 0.5):
            raise LossError(
                f"label_smoothing={label_smoothing} hors [0, 0.5)",
                hint="Valeur recommandée : 0.005"
            )
        self.label_smoothing = label_smoothing
        self.pos_weight      = pos_weight
        self.reduction       = reduction

    def forward(self, scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # MIT L1 — guard dtype : BCE exige float32
        scores = scores.view(-1).float()
        labels = labels.view(-1).float()

        # MIT L1 — Stabilité numérique : évite log(0) = -inf → NaN
        scores = torch.clamp(scores, min=1e-7, max=1.0 - 1e-7)

        # MIT L1 — Label Smoothing : 0 → ε/2 , 1 → 1 - ε/2
        if self.label_smoothing > 0.0:
            labels = labels * (1.0 - self.label_smoothing) + self.label_smoothing / 2.0

        # MIT L1 — BCE : L = -[ y·log(ŷ) + (1-y)·log(1-ŷ) ]
        loss = -(labels * torch.log(scores) + (1.0 - labels) * torch.log(1.0 - scores))

        # MIT L1 — pos_weight : compense le déséquilibre de classes (amazon_google)
        if self.pos_weight is not None:
            w    = torch.where(labels > 0.5,
                               torch.full_like(labels, self.pos_weight),
                               torch.ones_like(labels))
            loss = loss * w

        # MIT L1 — Empirical Loss : (1/N)·Σ L(f(xi), yi)
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss  # "none" → trainer.py gère la réduction

    def get_params(self) -> dict:
        return {
            "loss":            "bce",
            "label_smoothing": self.label_smoothing,
            "pos_weight":      self.pos_weight,
            "reduction":       self.reduction,
        }

    def __repr__(self) -> str:
        return (f"BCELoss(label_smoothing={self.label_smoothing}, "
                f"pos_weight={self.pos_weight}, reduction={self.reduction})")


# ──────────────────────────────────────────────────────────────────────────────
#  2. FocalLoss
# ──────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    MIT L1 — Focal Loss avec Label Smoothing.

    Formule :
        p_t = ŷ     si y=1
              1-ŷ   si y=0
        α_t = α     si y=1   (positif)      ← [S13] class-dépendant
              1-α   si y=0   (négatif)
        L = -α_t · (1 - p_t)^γ · log(p_t)

    γ=0 → α_t·BCE pondéré par classe (test T4 vérifie γ=0)
    γ>0 → down-weight les exemples faciles, focus sur les cas difficiles
    α   → équilibrage de classe : α haut favorise les positifs (recall)

    Paramètres par dataset (depuis YAML via build_loss) :
        restaurants   : alpha=0.75, gamma=1.0   (équilibré → α modéré)
        amazon_google : alpha=0.85, gamma=2.0   ← déséquilibré pos_neg=2.0
        dblp_acm      : alpha=0.80, gamma=1.5

    Attend :
        scores : FloatTensor(batch,) — sigmoid déjà appliqué dans le modèle
        labels : FloatTensor(batch,) ou (batch, 1) — 0.0 ou 1.0
    """

    def __init__(
        self,
        alpha: float = 0.75,
        gamma: float = 1.0,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise LossError(
                f"reduction='{reduction}' invalide",
                hint="Valeurs acceptées : 'mean', 'sum', 'none'"
            )
        if gamma < 0.0:
            raise LossError(
                f"gamma={gamma} invalide — doit être ≥ 0",
                hint="gamma=0 → BCE pur | gamma>0 → Focal"
            )
        if not (0.0 <= label_smoothing < 0.5):
            raise LossError(
                f"label_smoothing={label_smoothing} hors [0, 0.5)",
                hint="Valeur recommandée : 0.005"
            )
        self.alpha           = alpha
        self.gamma           = gamma
        self.label_smoothing = label_smoothing
        self.reduction       = reduction

    def forward(self, scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # MIT L1 — guard dtype
        scores = scores.view(-1).float()
        labels = labels.view(-1).float()

        # MIT L1 — Stabilité numérique
        scores = torch.clamp(scores, min=1e-7, max=1.0 - 1e-7)

        # MIT L1 — Label Smoothing
        if self.label_smoothing > 0.0:
            labels = labels * (1.0 - self.label_smoothing) + self.label_smoothing / 2.0

        # MIT L1 — p_t : probabilité de la classe correcte
        # p_t = ŷ si y=1 (MATCH), 1-ŷ si y=0 (NON-MATCH)
        p_t = torch.where(labels > 0.5, scores, 1.0 - scores)

        # MIT L1 — Focal Loss : -α_t·(1-p_t)^γ·log(p_t)
        # [S13] α class-dépendant : α_t = α si y=1, (1-α) si y=0
        #   → c'est le VRAI class-balancing de Focal Loss (Lin et al. 2017).
        #   Avant : α constant → ne faisait que scaler la loss, zéro équilibrage.
        #   amazon α=0.85 → positifs 0.85, négatifs 0.15 → favorise le recall.
        alpha_t      = torch.where(labels > 0.5, self.alpha, 1.0 - self.alpha)
        log_pt       = torch.log(p_t)                     # stabilisé par clamp
        focal_weight = (1.0 - p_t).pow(self.gamma)        # down-weight faciles
        loss         = -alpha_t * focal_weight * log_pt

        # MIT L1 — Empirical Loss
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

    def get_params(self) -> dict:
        return {
            "loss":            "focal",
            "alpha":           self.alpha,
            "gamma":           self.gamma,
            "label_smoothing": self.label_smoothing,
            "reduction":       self.reduction,
        }

    def __repr__(self) -> str:
        return (f"FocalLoss(alpha={self.alpha}, gamma={self.gamma}, "
                f"label_smoothing={self.label_smoothing}, reduction={self.reduction})")


# ──────────────────────────────────────────────────────────────────────────────
#  3. ContrastiveLoss
# ──────────────────────────────────────────────────────────────────────────────

class ContrastiveLoss(nn.Module):
    """
    MIT L2 — Contrastive Loss (Metric Learning) avec distance cosine.

    Formule :
        d   = 1 - cosine_similarity(emb_a, emb_b)    ∈ [0, 2]
        L   = y · d²  +  (1-y) · max(0, margin - d)²

        y=1 (MATCH)     → minimise d  → rapproche les embeddings
        y=0 (NON-MATCH) → maximise d jusqu'à margin → éloigne les embeddings

    Pourquoi cosine et pas euclidienne :
        - Cohérent avec sigmoid(cosine) du Siamese Network
        - Invariante à la norme → stable même si embeddings non normalisés
        - L'espace embedding est structuré par ANGLE → défendable au jury

    Normalisation L2 dans forward() :
        - Guard-fou : si un modèle oublie de normaliser → loss reste stable
        - eps=1e-8 → évite division par zéro sur vecteur nul

    Attend :
        labels : FloatTensor(batch,)  — 1.0=MATCH, 0.0=NON-MATCH
        emb_a  : FloatTensor(batch, emb_dim)
        emb_b  : FloatTensor(batch, emb_dim)
    """

    def __init__(self, margin: float = 1.0, reduction: str = "mean"):
        super().__init__()
        if margin <= 0.0:
            raise LossError(
                f"margin={margin} invalide — doit être > 0",
                hint="Valeur recommandée : margin=1.0"
            )
        if reduction not in ("mean", "sum", "none"):
            raise LossError(
                f"reduction='{reduction}' invalide",
                hint="Valeurs acceptées : 'mean', 'sum', 'none'"
            )
        self.margin    = margin
        self.reduction = reduction

    def forward(
        self,
        labels: torch.Tensor,
        emb_a:  torch.Tensor,
        emb_b:  torch.Tensor,
    ) -> torch.Tensor:
        labels = labels.view(-1).float()

        # MIT L2 — Normalisation L2 : stabilise la distance cosine
        # eps=1e-8 → évite division par zéro sur vecteur nul
        emb_a = F.normalize(emb_a, p=2, dim=1, eps=1e-8)
        emb_b = F.normalize(emb_b, p=2, dim=1, eps=1e-8)

        # MIT L2 — Distance cosine : d = 1 - cos(a, b)  ∈ [0, 2]
        # Cohérent avec sigmoid(cosine) de l'architecture Siamese
        cos = F.cosine_similarity(emb_a, emb_b, dim=1)   # ∈ [-1, 1]
        d   = 1.0 - cos                                   # ∈ [ 0, 2]

        # MIT L2 — Contrastive Loss : y·d² + (1-y)·max(0, m-d)²
        loss_pos = labels         * d.pow(2)
        loss_neg = (1.0 - labels) * F.relu(self.margin - d).pow(2)
        loss     = loss_pos + loss_neg

        # MIT L1 — Empirical Loss
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

    def get_params(self) -> dict:
        return {
            "loss":      "contrastive",
            "margin":    self.margin,
            "reduction": self.reduction,
        }

    def __repr__(self) -> str:
        return f"ContrastiveLoss(margin={self.margin}, reduction={self.reduction})"


# ──────────────────────────────────────────────────────────────────────────────
#  4. TripletLoss
# ──────────────────────────────────────────────────────────────────────────────

class TripletLoss(nn.Module):
    """
    MIT L2 — Triplet Loss (Metric Learning) avec distance cosine.

    Formule :
        d(a, b) = 1 - cosine_similarity(a, b)
        L = max(0,  d(anchor, positive) - d(anchor, negative) + margin)

        anchor   = enregistrement de référence
        positive = autre enregistrement du MÊME cluster
        negative = enregistrement d'un cluster DIFFÉRENT

    Plus fort que Contrastive :
        - Compare simultanément un MATCH ET un NON-MATCH depuis le même anchor
        - Frontières de décision plus nettes dans l'espace embedding
        - Mining (hard negative) fait dans trainer.py — TripletLoss reçoit
          des tenseurs déjà sélectionnés (modèles 9 et 10)

    Normalisation L2 dans forward() :
        - Même raison que ContrastiveLoss — guard-fou + eps=1e-8

    Attend :
        emb_a : FloatTensor(batch, emb_dim) — anchor
        emb_p : FloatTensor(batch, emb_dim) — positive
        emb_n : FloatTensor(batch, emb_dim) — negative
    """

    def __init__(self, margin: float = 0.5, reduction: str = "mean"):
        super().__init__()
        if margin <= 0.0:
            raise LossError(
                f"margin={margin} invalide — doit être > 0",
                hint="Valeur recommandée : margin=0.5"
            )
        if reduction not in ("mean", "sum", "none"):
            raise LossError(
                f"reduction='{reduction}' invalide",
                hint="Valeurs acceptées : 'mean', 'sum', 'none'"
            )
        self.margin    = margin
        self.reduction = reduction

    def forward(
        self,
        emb_a: torch.Tensor,
        emb_p: torch.Tensor,
        emb_n: torch.Tensor,
    ) -> torch.Tensor:
        # MIT L2 — guard shapes : les 3 tenseurs doivent avoir le même shape
        if not (emb_a.shape == emb_p.shape == emb_n.shape):
            raise LossError(
                f"Triplet shapes mismatch : {emb_a.shape} / {emb_p.shape} / {emb_n.shape}",
                hint="Vérifier que trainer.py envoie 3 tenseurs de même taille"
            )

        # MIT L2 — Normalisation L2
        emb_a = F.normalize(emb_a, p=2, dim=1, eps=1e-8)
        emb_p = F.normalize(emb_p, p=2, dim=1, eps=1e-8)
        emb_n = F.normalize(emb_n, p=2, dim=1, eps=1e-8)

        # MIT L2 — Distances cosine
        d_pos = 1.0 - F.cosine_similarity(emb_a, emb_p, dim=1)  # anchor ↔ positive
        d_neg = 1.0 - F.cosine_similarity(emb_a, emb_n, dim=1)  # anchor ↔ negative

        # MIT L2 — Triplet Loss : max(0, d(a,p) - d(a,n) + margin)
        loss = F.relu(d_pos - d_neg + self.margin)

        # MIT L1 — Empirical Loss
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

    def get_params(self) -> dict:
        return {
            "loss":      "triplet",
            "margin":    self.margin,
            "reduction": self.reduction,
        }

    def __repr__(self) -> str:
        return f"TripletLoss(margin={self.margin}, reduction={self.reduction})"


# ──────────────────────────────────────────────────────────────────────────────
#  Factory
# ──────────────────────────────────────────────────────────────────────────────

def build_loss(loss_name: str, params: dict) -> nn.Module:
    """
    Factory stateless — construit la loss depuis son nom et ses params YAML.

    Appelé par trainer.py :
        params = cfg.get_loss_params(loss_name)   # lit le YAML
        criterion = build_loss(loss_name, params)

    Args:
        loss_name : "bce" | "focal" | "contrastive" | "triplet"
        params    : dict lu depuis config.get_loss_params()

    Returns:
        nn.Module prêt à l'emploi

    Raises:
        LossError si loss_name inconnu
    """
    if loss_name == "bce":
        return BCELoss(
            label_smoothing = params.get("label_smoothing", 0.0),
            pos_weight      = params.get("pos_weight",      None),
            reduction       = params.get("reduction",       "mean"),
        )

    if loss_name == "focal":
        return FocalLoss(
            alpha           = params.get("alpha",           0.75),
            gamma           = params.get("gamma",           1.0),
            label_smoothing = params.get("label_smoothing", 0.0),
            reduction       = params.get("reduction",       "mean"),
        )

    if loss_name == "contrastive":
        return ContrastiveLoss(
            margin    = params.get("margin",    1.0),
            reduction = params.get("reduction", "mean"),
        )

    if loss_name == "triplet":
        return TripletLoss(
            margin    = params.get("margin",    0.5),
            reduction = params.get("reduction", "mean"),
        )

    raise LossError(
        f"loss_name='{loss_name}' inconnu",
        hint=f"Valeurs valides : {VALID_LOSSES}"
    )


# ──────────────────────────────────────────────────────────────────────────────
#  Tests MIT — if __name__ == "__main__"
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import math

    print("\n" + "═" * 60)
    print("  core/losses.py — Tests MIT")
    print("═" * 60)

    B   = 8    # batch size
    DIM = 64   # embedding dim

    # ── T1 : BCELoss — valeur numérique connue ────────────────────────────────
    bce = BCELoss(label_smoothing=0.0)
    s   = torch.tensor([0.9])
    l   = torch.tensor([1.0])
    val = bce(s, l).item()
    expected = -math.log(0.9)
    assert abs(val - expected) < 1e-5, f"[!!] T1 valeur : {val:.6f} ≠ {expected:.6f}"
    print(f"[T1][OK] BCELoss valeur numérique : {val:.6f} ≈ -log(0.9)={expected:.6f}  — MIT L1 BCE")

    # ── T2 : BCELoss — label smoothing change la valeur ──────────────────────
    bce_sm  = BCELoss(label_smoothing=0.1)
    val_sm  = bce_sm(s, l).item()
    assert abs(val_sm - val) > 1e-5, "[!!] T2 label_smoothing n'a pas d'effet"
    print(f"[T2][OK] BCELoss label_smoothing : {val:.6f} → {val_sm:.6f} (différents)  — MIT L1 Label Smoothing")

    # ── T3 : BCELoss — gradient présent ──────────────────────────────────────
    scores_g = torch.tensor([0.7, 0.3, 0.8, 0.2], requires_grad=True)
    labels_g = torch.tensor([1.0, 0.0, 1.0, 0.0])
    loss_g   = BCELoss()(scores_g, labels_g)
    loss_g.backward()
    assert scores_g.grad is not None, "[!!] T3 gradient absent"
    assert not torch.isnan(scores_g.grad).any(), "[!!] T3 gradient NaN"
    print(f"[T3][OK] BCELoss gradient présent et non-NaN  — MIT L1 Backprop")

    # ── T4 : FocalLoss — gamma=0, alpha=0.5 ≡ 0.5·BCE ────────────────────────
    # [S13] α class-dépendant : avec α=0.5 → α_t=0.5 pour les 2 classes (neutre)
    #   → Focal(γ=0, α=0.5) = 0.5·BCE par élément. γ=0 retire la modulation focale.
    scores_f = torch.rand(B).clamp(0.01, 0.99)
    labels_f = torch.randint(0, 2, (B,)).float()
    val_focal0 = FocalLoss(alpha=0.5, gamma=0.0)(scores_f, labels_f).item()
    val_bce0   = BCELoss()(scores_f, labels_f).item()
    assert abs(val_focal0 - 0.5 * val_bce0) < 1e-4, \
        f"[!!] T4 Focal(gamma=0, alpha=0.5) ≠ 0.5·BCE : {val_focal0:.5f} vs {0.5*val_bce0:.5f}"
    print(f"[T4][OK] FocalLoss(gamma=0, alpha=0.5) ≡ 0.5·BCE : {val_focal0:.5f} ≈ {0.5*val_bce0:.5f}  — MIT L1 Focal")

    # ── T5 : FocalLoss — gamma=2 down-weight exemple facile ──────────────────
    focal2 = FocalLoss(alpha=1.0, gamma=2.0)
    focal0 = FocalLoss(alpha=1.0, gamma=0.0)
    s_easy = torch.tensor([0.95])   # modèle très confiant → exemple facile
    l_easy = torch.tensor([1.0])
    loss_g2 = focal2(s_easy, l_easy).item()
    loss_g0 = focal0(s_easy, l_easy).item()
    assert loss_g2 < loss_g0, f"[!!] T5 gamma=2 devrait down-weight : {loss_g2:.5f} >= {loss_g0:.5f}"
    print(f"[T5][OK] FocalLoss gamma=2 down-weight faciles : {loss_g2:.5f} < {loss_g0:.5f}  — MIT L1 Focal")

    # ── T6 : ContrastiveLoss — MATCH → loss faible si emb proches ────────────
    contr = ContrastiveLoss(margin=1.0)
    emb_same = torch.randn(1, DIM)
    loss_match = contr(torch.tensor([1.0]), emb_same, emb_same).item()
    assert loss_match < 1e-4, f"[!!] T6 loss MATCH emb identiques trop élevée : {loss_match}"
    print(f"[T6][OK] ContrastiveLoss MATCH emb identiques : {loss_match:.6f} ≈ 0  — MIT L2 Metric Learning")

    # ── T7 : ContrastiveLoss — NON-MATCH → loss faible si emb éloignés ───────
    emb_a_far = F.normalize(torch.randn(1, DIM), dim=1)
    emb_b_far = F.normalize(-emb_a_far, dim=1)   # vecteurs opposés → d ≈ 2
    loss_nonmatch = contr(torch.tensor([0.0]), emb_a_far, emb_b_far).item()
    assert loss_nonmatch < 1e-3, f"[!!] T7 loss NON-MATCH emb opposés trop élevée : {loss_nonmatch}"
    print(f"[T7][OK] ContrastiveLoss NON-MATCH emb opposés : {loss_nonmatch:.6f} ≈ 0  — MIT L2 Metric Learning")

    # ── T8 : TripletLoss — anchor≈pos, anchor≠neg → loss ≈ 0 ────────────────
    triplet   = TripletLoss(margin=0.5)
    anchor    = F.normalize(torch.randn(1, DIM), dim=1)
    positive  = anchor.clone()                              # même embedding
    negative  = F.normalize(-anchor, dim=1)                # opposé
    loss_trip = triplet(anchor, positive, negative).item()
    assert loss_trip < 1e-4, f"[!!] T8 Triplet loss trop élevée : {loss_trip}"
    print(f"[T8][OK] TripletLoss anchor=pos, anchor≠neg : {loss_trip:.6f} ≈ 0  — MIT L2 Triplet")

    # ── T9 : TripletLoss — gradient présent ──────────────────────────────────
    ea = torch.randn(B, DIM, requires_grad=True)
    ep = torch.randn(B, DIM, requires_grad=True)
    en = torch.randn(B, DIM, requires_grad=True)
    lt = TripletLoss()(ea, ep, en)
    lt.backward()
    assert ea.grad is not None and not torch.isnan(ea.grad).any(), "[!!] T9 gradient NaN/absent"
    print(f"[T9][OK] TripletLoss gradient présent et non-NaN  — MIT L2 Backprop")

    # ── T10 : build_loss — 4 losses + LossError sur nom inconnu ──────────────
    params_bce  = {"label_smoothing": 0.005}
    params_foc  = {"alpha": 0.75, "gamma": 1.0, "label_smoothing": 0.005}
    params_cont = {"margin": 1.0}
    params_trip = {"margin": 0.5}
    l1 = build_loss("bce",         params_bce)
    l2 = build_loss("focal",       params_foc)
    l3 = build_loss("contrastive", params_cont)
    l4 = build_loss("triplet",     params_trip)
    assert isinstance(l1, BCELoss),         "[!!] T10 build_loss bce"
    assert isinstance(l2, FocalLoss),       "[!!] T10 build_loss focal"
    assert isinstance(l3, ContrastiveLoss), "[!!] T10 build_loss contrastive"
    assert isinstance(l4, TripletLoss),     "[!!] T10 build_loss triplet"
    try:
        build_loss("mse", {})
        assert False, "[!!] T10 LossError non levée"
    except LossError:
        pass
    assert l1.get_params()["loss"] == "bce",         "[!!] T10 get_params bce"
    assert l2.get_params()["loss"] == "focal",        "[!!] T10 get_params focal"
    assert l3.get_params()["loss"] == "contrastive",  "[!!] T10 get_params contrastive"
    assert l4.get_params()["loss"] == "triplet",      "[!!] T10 get_params triplet"
    assert "alpha"  in l2.get_params(), "[!!] T10 alpha absent de focal"
    assert "margin" in l3.get_params(), "[!!] T10 margin absent de contrastive"
    print(f"[T10][OK] build_loss 4 losses + LossError + get_params() — factory + MLflow")

    # ── Résumé ────────────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  __repr__ des 4 losses :")
    print(f"  {l1}")
    print(f"  {l2}")
    print(f"  {l3}")
    print(f"  {l4}")
    print("─" * 60)
    print("  get_params() :")
    for loss in (l1, l2, l3, l4):
        print(f"  {loss.get_params()}")
    print("─" * 60)
    print("  ✅ 10/10 tests [OK] — core/losses.py COMPLET")
    print("═" * 60 + "\n")