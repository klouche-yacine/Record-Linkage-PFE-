# ==============================================================================
#  Fichier    : models/ngram_cnn.py
#  Rôle       : Encodeur NgramCNN — Siamese Network [18/27]
#               Conv1D multi-kernel sur embeddings de n-grammes (bigrams/trigrams).
#               Clone direct de char_cnn avec vocab ngram au lieu de char.
#  Dépend de  : models/base.py     — SiameseBase, ModelError
#               core/config.py     — Config (lecture YAML)
#               core/trainer.py    — Trainer (boucle epoch + tracker)
#               core/dataset.py    — DatasetLoader
#               core/tracker.py    — MLflow + logs
#               core/evaluator.py  — métriques 30 clés
#  Utilisé par: core/trainer.py, models/__init__.py, main.py
#  MIT L1     : CNN (Conv1D multi-kernel [2,3,4,5] — N-gram features sur n-grams)
#               Embedding nn.Embedding(ngram_vocab_size, emb_dim=128, padding_idx=0)
#               BatchNorm1d (per-Conv BN + global BN)
#               ReLU, Dropout, Skip Connection, Kaiming Normal init
#               Temperature Scaling sigmoid(t×cosine), t appris — calibration
#  MIT L2     : PAD mask (padding_idx=0), Mix Pooling (max+mean dim=2)
#               F.normalize(p=2, dim=1) — metric learning hypersphère
#               Siamese poids partagés, cross-domain holdout dblp_acm
#  STATUT     : ✅ Phase B — FINAL v1.0
# ==============================================================================

import os
import sys
import logging
import time

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

from models.base import SiameseBase, ModelError

logger = logging.getLogger(__name__)

# MIT L1 — Device : CPU direct, M1 Mac
device = torch.device("cpu")


# ==============================================================================
#  HELPERS CONFIG — compatibles Config object ET dict brut (tests)
# ==============================================================================

def _cfg_prep(config, key: str, default):
    """Lit une clé preprocessor — compatible Config object et dict brut."""
    try:
        return config.get("preprocessor", key, default)
    except TypeError:
        return config.get("preprocessor", {}).get(key, default)


def _cfg_train(config, model_name: str, key: str, default):
    """Lit un hyperparamètre training modèle — compatible Config object et dict brut."""
    try:
        return config.get_training(model_name, key, default=default)
    except (AttributeError, TypeError):
        return (config.get("models", {})
                      .get(model_name, {})
                      .get("training", {})
                      .get(key, default))


# ==============================================================================
#  CLASSE PRINCIPALE — NgramCNNEncoder
# ==============================================================================

class NgramCNNEncoder(SiameseBase):
    """
    Encodeur CNN multi-kernel sur embeddings de n-grammes.

    Clone de CharCNNEncoder avec vocab_type='ngram' et emb_dim=128.

    Pipeline encode() :
      ids   [batch, max_len_ngram=64]  LongTensor (ngram_ids depuis preprocessor)
        → Embedding(ngram_vocab_size, emb_dim=128, padding_idx=0) [batch, 64, 128]
        → permute(0,2,1)                                          [batch, 128, 64]
        → Conv1d(128, 64, k) + ReLU × 4 kernels [2,3,4,5]
        → _mix_pool_cnn() (max+mean dim=2)        [batch, 128] par kernel
        → cat(4 kernels)                          [batch, 512=64×2×4]
        → BatchNorm1d(512)
        → Linear(512→128) + skip                  [batch, 128]
        → ReLU + Dropout
        → F.normalize(p=2, dim=1)                 [batch, 128]    [R01]

    forward() OVERRIDÉ — Temperature Scaling :
        score = sigmoid(t × cosine), t appris, clamped [0.1, 5.0]
    """

    def __init__(self, config, model_name: str = "ngram_cnn"):
        # nn.Module.__init__() direct — permet raw dict en config pour les tests
        nn.Module.__init__(self)

        # ── Attributs SiameseBase standard ───────────────────────────────────
        self.model_name   = model_name
        self._config      = config

        self.hidden_dim   = int(_cfg_train(config, model_name, "hidden_dim",  128))
        self.emb_dim      = int(_cfg_train(config, model_name, "emb_dim",     128))  # ngram : 128
        self.dropout_rate = float(_cfg_train(config, model_name, "dropout",   0.3))
        self.vocab_type   = str(_cfg_train(config, model_name, "vocab_type", "ngram"))

        self._is_fitted = False
        self.needs_fit  = False

        # ── Attributs spécifiques NgramCNN ────────────────────────────────────
        self.num_kernels  = int(_cfg_train(config, model_name, "num_kernels",  64))
        self.kernel_sizes = list(_cfg_train(config, model_name, "kernel_sizes", [2, 3, 4, 5]))
        self.use_residual = bool(_cfg_train(config, model_name, "use_residual", True))
        self.pool_type    = str(_cfg_train(config, model_name, "pool_type", "mix_pool"))

        if self.pool_type != "mix_pool":
            logger.warning(f"[{model_name}] pool_type='{self.pool_type}' → fallback 'mix_pool'")
            self.pool_type = "mix_pool"

        # ── Embedding n-gram — R04 : padding_idx=0 ──────────────────────────
        vocab_size = int(_cfg_prep(config, "ngram_vocab_size", 5000))
        self.embedding = nn.Embedding(vocab_size, self.emb_dim, padding_idx=0)

        # ── Conv1D multi-kernel ───────────────────────────────────────────────
        self.convs = nn.ModuleList([
            nn.Conv1d(self.emb_dim, self.num_kernels, kernel_size=k)
            for k in self.kernel_sizes
        ])

        # ── Per-Conv BatchNorm1d (MIT L1 S8) ─────────────────────────────────
        self.conv_bns = nn.ModuleList([
            nn.BatchNorm1d(self.num_kernels * 2)   # *2 car mix_pool (max+mean)
            for _ in self.kernel_sizes
        ])

        self._concat_dim = self.num_kernels * 2 * len(self.kernel_sizes)

        # ── BatchNorm1d global ────────────────────────────────────────────────
        self.bn = nn.BatchNorm1d(self._concat_dim)

        # ── Projection concat_dim → hidden_dim ───────────────────────────────
        self.proj = nn.Linear(self._concat_dim, self.hidden_dim)

        # ── Skip connection (use_residual) ────────────────────────────────────
        if self.use_residual:
            self.skip = nn.Linear(self._concat_dim, self.hidden_dim, bias=False)
        else:
            self.skip = None

        self.dropout = nn.Dropout(self.dropout_rate)

        # ── Temperature Scaling : sigmoid(t × cosine) ─────────────────────────
        temperature_init = float(_cfg_train(config, model_name, "temperature_init", 2.0))
        self.temperature = nn.Parameter(torch.tensor(temperature_init))
        self._temperature_init = temperature_init

        self._init_weights()
        self.to(device)

    # ==========================================================================
    #  MIX POOLING — dim=2 (Conv1d output format)
    # ==========================================================================

    def _mix_pool_cnn(self, x: torch.Tensor) -> torch.Tensor:
        """
        Mix pooling sur dim=2 (conv_len) — spécifique Conv1d.

        MIT L1 : max+mean → représentation riche (présence + fréquence)
        IMPORTANT : Conv1d produit [batch, out_channels, conv_len] → pool sur dim=2.

        Args:
            x : [batch, num_kernels, conv_len]
        Returns:
            [batch, num_kernels * 2]
        """
        max_pool  = x.max(dim=2).values
        mean_pool = x.mean(dim=2)
        return torch.cat([max_pool, mean_pool], dim=1)

    # ==========================================================================
    #  INIT WEIGHTS — Kaiming Normal pour Conv1d
    # ==========================================================================

    def _init_weights(self) -> None:
        """Kaiming Normal (Conv1d) + Xavier Normal (Linear). MIT L1."""
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

        for bn_k in self.conv_bns:
            nn.init.ones_(bn_k.weight)
            nn.init.zeros_(bn_k.bias)

        nn.init.xavier_normal_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

        if self.skip is not None:
            nn.init.xavier_normal_(self.skip.weight)

    # ==========================================================================
    #  encode() — [R01] OBLIGATOIRE
    # ==========================================================================

    def encode(self, ids: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Encode un batch de séquences ngram → embedding L2-normalisé.

        MIT L1 : Embedding → permute → Conv1d×4 + mix_pool → BN → Linear + skip
        MIT L2 : padding_idx=0 → gradient nul sur PAD (R04)

        Args:
            ids  : [batch, max_len_ngram] LongTensor
            mask : [batch, max_len_ngram] (optionnel — PAD géré par padding_idx)
        Returns:
            [batch, hidden_dim] FloatTensor L2-normalisé [R01]
        """
        x = self.embedding(ids)               # [batch, seq_len, emb_dim]
        x = x.permute(0, 2, 1)               # [batch, emb_dim, seq_len]

        pooled = []
        for conv, bn_k in zip(self.convs, self.conv_bns):
            c = conv(x)                       # [batch, num_kernels, seq_len-k+1]
            p = self._mix_pool_cnn(c)         # [batch, num_kernels*2]
            p = bn_k(p)                       # Per-Conv BN [S8]
            p = F.relu(p)
            pooled.append(p)

        out = torch.cat(pooled, dim=1)         # [batch, concat_dim]
        out = self.bn(out)                     # BatchNorm global

        proj = self.proj(out)
        if self.skip is not None:
            proj = proj + self.skip(out)       # Skip connection résiduelle
        proj = F.relu(proj)
        proj = self.dropout(proj)

        # Guard NaN/Inf
        if torch.isnan(proj).any() or torch.isinf(proj).any():
            proj = torch.nan_to_num(proj, nan=0.0, posinf=1.0, neginf=-1.0)

        return F.normalize(proj, p=2, dim=1)   # [R01] MIT L2 metric learning

    # ==========================================================================
    #  forward() — OVERRIDE — Temperature Scaling [MIT L1]
    # ==========================================================================

    def forward(self, ids_a: torch.Tensor, mask_a: torch.Tensor,
                ids_b: torch.Tensor, mask_b: torch.Tensor) -> torch.Tensor:
        """
        Override SiameseBase.forward() avec Temperature Scaling.

        MIT L1 : score = sigmoid(t × cosine), t appris par backprop
        Calibre le score autour de threshold=0.8 :
          t=2.0 → cosine_min = ln(4)/2.0 = 0.693

        Returns: [batch] FloatTensor ∈ (0, 1)
        """
        if self.needs_fit and not self._is_fitted:
            raise ModelError(
                f"[{self.model_name}] forward() appelé sans fit()",
                hint="ngram_cnn.needs_fit=False — cette erreur ne devrait pas arriver"
            )
        emb_a = self.encode(ids_a, mask_a)
        emb_b = self.encode(ids_b, mask_b)
        cosine = F.cosine_similarity(emb_a, emb_b, dim=1)
        t = self.temperature.clamp(0.1, 5.0)
        self.temperature.data.clamp_(0.1, 5.0)
        return torch.sigmoid(t * cosine)

    # ==========================================================================
    #  reset_parameters() — reproductibilité Optuna [R03]
    # ==========================================================================

    def reset_parameters(self, seed: int = 42) -> None:
        """
        Reset TOUS les paramètres. MIT L1 : seed=42 → déterminisme total.
        Appelé par Trainer avant chaque loss (4 resets par run).
        """
        torch.manual_seed(seed)

        self.embedding.reset_parameters()

        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

        for bn_k in self.conv_bns:
            bn_k.reset_parameters()

        self.bn.reset_parameters()

        nn.init.xavier_normal_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

        if self.skip is not None:
            nn.init.xavier_normal_(self.skip.weight)

        self.temperature.data.fill_(self._temperature_init)
        self._is_fitted = False

        logger.debug(
            f"[{self.model_name}] reset_parameters(seed={seed}) — "
            f"{self.count_parameters():,} params réinitialisés"
        )

    # ==========================================================================
    #  get_model_info()
    # ==========================================================================

    def get_model_info(self) -> dict:
        """Dict complet pour tracker.log_model_info() — MLflow params."""
        return {
            "model_name":          self.model_name,
            "hidden_dim":          self.hidden_dim,
            "emb_dim":             self.emb_dim,
            "dropout":             self.dropout_rate,
            "vocab_type":          self.vocab_type,
            "n_params":            self.count_parameters(),
            "needs_fit":           self.needs_fit,
            "is_fitted":           self._is_fitted,
            "num_kernels":         self.num_kernels,
            "kernel_sizes":        self.kernel_sizes,
            "use_residual":        self.use_residual,
            "pool_type":           self.pool_type,
            "concat_dim":          self._concat_dim,
            "vocab_size":          self.embedding.num_embeddings,
            "temperature_init":    self._temperature_init,
            "temperature_current": float(self.temperature.data.clamp(0.1, 5.0).item()),
            "mit_l1": "Conv1d multi-kernel, BatchNorm1d, ReLU, Kaiming init, Skip, Temperature Scaling",
            "mit_l2": "PAD mask (padding_idx=0), mix_pool dim=2, L2-normalize, Siamese poids partagés",
        }

    # ==========================================================================
    #  Helpers SiameseBase overridés
    # ==========================================================================

    def get_vocab_size(self) -> int:
        return self.embedding.num_embeddings

    def get_embedding_dim(self) -> int:
        return self.hidden_dim

    def get_emb_dim(self) -> int:
        return self.emb_dim

    def get_max_len(self) -> int:
        """max_len_ngram depuis preprocessor config."""
        return int(_cfg_prep(self._config, "max_len_ngram", 64))

    def get_pad_idx(self) -> int:
        return 0

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ==========================================================================
    #  Factory
    # ==========================================================================

    @classmethod
    def from_config(cls, config, model_name: str = "ngram_cnn") -> "NgramCNNEncoder":
        """Factory — crée un NgramCNNEncoder depuis un Config ou dict brut."""
        return cls(config, model_name)


# ==============================================================================
#  MODULE-LEVEL FUNCTIONS — appelées par Trainer et main.py
# ==============================================================================

def build_model(config) -> NgramCNNEncoder:
    """Factory function appelée par Trainer et MODEL_REGISTRY."""
    return NgramCNNEncoder.from_config(config, "ngram_cnn")


def run_ngram_cnn(config, yaml_path: str, mode: str = "normal") -> dict:
    """
    Lance l'entraînement complet via core/trainer.py.

    Le Trainer gère : boucle epoch, MLflow parent/child, logs, evaluator,
    torch.save(model.pt), viz/plots.py G01-G15.

    Returns:
        dict { loss_name → dict métriques (30 clés evaluator) }
    """
    from core.trainer import Trainer
    trainer = Trainer(config, build_model, "ngram_cnn", yaml_path, mode=mode)
    return trainer.run()


# ==============================================================================
#  CLI — UTILITAIRES D'AFFICHAGE
# ==============================================================================

_W = 64

def _sep(char: str = "═") -> str:
    return char * _W


def _print_header() -> None:
    print()
    print(_sep())
    print("  models/ngram_cnn.py [18/27] — NgramCNN Siamese")
    print("  Record Linkage — Yacine Nobicho — Université d'Oran 1")
    print(f"  {'─' * (_W - 2)}")
    print("  MIT L1 : Conv1d multi-kernel + BatchNorm + Kaiming init + Skip")
    print("  MIT L2 : PAD mask + Mix Pool + L2-normalize + Siamese (ngram vocab)")
    print(_sep())


def _print_results_table(results: dict, dataset_name: str,
                          targets: dict = None) -> None:
    print()
    print(_sep())
    print(f"  RÉSULTATS ngram_cnn — {dataset_name.upper()}")
    print(_sep())

    col = (f"  {'Loss':<15} │ {'Composite':>9} │ {'AUC':>6} │ "
           f"{'F1':>6} │ {'Recall':>7} │ {'Precision':>9} │ Status")
    div = (f"  {'─'*15}─┼─{'─'*9}─┼─{'─'*6}─┼─"
           f"{'─'*6}─┼─{'─'*7}─┼─{'─'*9}─┼─{'─'*9}")
    print(col)
    print(div)

    best_loss = None
    best_comp = -1.0

    for loss_name, metrics in results.items():
        if not isinstance(metrics, dict):
            continue
        comp   = metrics.get("composite", 0.0)
        auc    = metrics.get("auc",       0.0)
        f1     = metrics.get("f1",        0.0)
        recall = metrics.get("recall",    0.0)
        prec   = metrics.get("precision", 0.0)
        status = metrics.get("status",    "—")
        flag   = "✅" if status == "GOOD" else ("❌" if status == "COLLAPSE" else "⚠️ ")
        print(f"  {loss_name:<15} │ {comp:>9.4f} │ {auc:>6.4f} │ "
              f"{f1:>6.4f} │ {recall:>7.4f} │ {prec:>9.4f} │ {flag} {status}")
        if comp > best_comp:
            best_comp = comp
            best_loss = loss_name

    if targets:
        print(div)
        t_c = targets.get("composite", "—")
        t_a = targets.get("auc",       "—")
        t_f = targets.get("f1",        "—")
        t_r = targets.get("recall",    "—")
        print(f"  {'Seuil cible':<15} │ {f'≥{t_c}':>9} │ {f'≥{t_a}':>6} │ "
              f"{f'≥{t_f}':>6} │ {f'≥{t_r}':>7} │ {'—':>9} │")

    print(_sep())
    if best_loss:
        print(f"  → Meilleure loss : {best_loss}  (composite = {best_comp:.4f})")
    print(_sep())


def _delta_verdict(delta: float) -> str:
    if delta > -0.05:
        return "EXCELLENT    — généralise très bien cross-domain"
    elif delta >= -0.15:
        return "ACCEPTABLE   — légère perte cross-domain"
    else:
        return "SURAPPRENTISSAGE — perte trop forte"


def _print_delta(composite_amazon: float, composite_dblp: float,
                 composite_restaurants: float = None) -> None:
    delta_amazon = composite_dblp - composite_amazon
    print()
    print(_sep())
    print("  DELTA GÉNÉRALISATION — MIT L2 Cross-Domain")
    print(_sep())
    print(f"  composite dblp_acm      : {composite_dblp:.4f}")
    print(f"  vs amazon_google        : {composite_amazon:.4f}  →  delta {delta_amazon:+.4f}")
    print(f"  verdict                 : {_delta_verdict(delta_amazon)}")
    if composite_restaurants is not None:
        delta_rest = composite_dblp - composite_restaurants
        print(f"  vs restaurants          : {composite_restaurants:.4f}  →  delta {delta_rest:+.4f}")
        print(f"  verdict                 : {_delta_verdict(delta_rest)}")
    print(_sep())


def _print_logs_info(dataset_name: str) -> None:
    base = f"results/{dataset_name}/normal/ngram_cnn"
    print()
    print(_sep('─'))
    print("  FICHIERS SAUVEGARDÉS :")
    print(f"  logs/     → results/{dataset_name}/normal/logs/run_bce.log")
    print(f"  métriques → {base}/{{loss}}/metrics.json")
    print(f"  run report→ results/{dataset_name}/normal/run_report.json")
    print(f"  best model→ {base}/{{loss}}/model.pt")
    print(f"  graphiques→ {base}/{{loss}}/plots/*.png")
    print(f"  MLflow    → http://localhost:5000  (record_linkage_{dataset_name})")
    print(_sep('─'))


def _has_mode(dataset: str, mode: str) -> bool:
    return any(
        Path(f"results/{dataset}/ngram_cnn/{mode}/{loss}/model.pt").exists()
        for loss in ["bce", "focal", "contrastive", "triplet"]
    )


def _best_composite_for_mode(dataset: str, mode: str) -> float:
    import json as _json
    best = 0.0
    for loss in ["bce", "focal", "contrastive", "triplet"]:
        mp = Path(f"results/{dataset}/ngram_cnn/{mode}/{loss}/metrics.json")
        if mp.exists():
            try:
                with open(mp) as f:
                    best = max(best, _json.load(f).get("composite", 0.0))
            except Exception:
                pass
    return best


# ==============================================================================
#  CLI — 15 TESTS MIT (T01→T15)
# ==============================================================================

def _run_tests() -> bool:
    """
    15 tests MIT — validés avant tout entraînement (Phase B).

    Retourne True si tous passent, False sinon.
    """
    print()
    print(_sep('─'))
    print("  TESTS T01→T15 — MIT L1 + L2  (ngram_cnn)")
    print(_sep('─'))

    passed = 0
    failed = 0

    # Config minimale — dropout=0.0 → encode() déterministe en eval
    cfg = {
        "preprocessor": {
            "ngram_vocab_size": 500,
            "max_len_ngram":    16,
        },
        "models": {
            "ngram_cnn": {
                "training": {
                    "hidden_dim":       32,
                    "emb_dim":          16,
                    "dropout":          0.0,
                    "num_kernels":      8,
                    "kernel_sizes":     [2, 3],
                    "use_residual":     True,
                    "vocab_type":       "ngram",
                    "temperature_init": 2.0,
                }
            }
        },
    }

    # Tenseurs réutilisables (batch=2, seq_len=16)
    ids_a = torch.randint(1, 500, (2, 16))
    ids_b = torch.randint(1, 500, (2, 16))
    mask  = torch.ones(2, 16, dtype=torch.long)

    def ok(n: int, msg: str) -> None:
        nonlocal passed
        passed += 1
        print(f"  [T{n:02d}][OK] {msg}")

    def fail(n: int, msg: str, err: Exception) -> None:
        nonlocal failed
        failed += 1
        print(f"  [T{n:02d}][!!] {msg}")
        print(f"         Erreur : {err}")

    # ── T01 — ModelError héritée ────────────────────────────────────────────
    try:
        err = ModelError("message test ngram_cnn", hint="conseil test")
        assert "message test ngram_cnn" in str(err)
        ok(1, "ModelError héritée — message + hint correct")
    except Exception as e:
        fail(1, "ModelError héritée", e)

    # ── T02 — __init__ : needs_fit=False + vocab_size + emb_dim ─────────────
    try:
        model = NgramCNNEncoder.from_config(cfg)
        assert model.needs_fit is False,       "needs_fit devrait être False"
        assert model._is_fitted is False,      "_is_fitted devrait être False"
        assert model.get_vocab_size() == 500,  f"vocab_size={model.get_vocab_size()} ≠ 500"
        assert model.emb_dim == 16,            f"emb_dim={model.emb_dim} ≠ 16"
        assert model.hidden_dim == 32,         f"hidden_dim={model.hidden_dim} ≠ 32"
        assert model.vocab_type == "ngram",    f"vocab_type='{model.vocab_type}' ≠ 'ngram'"
        assert isinstance(model.temperature, nn.Parameter), "temperature n'est pas nn.Parameter"
        assert abs(model._temperature_init - 2.0) < 1e-6, f"_temperature_init ≠ 2.0"
        ok(2, f"__init__ : needs_fit=False + vocab_size=500 + vocab_type='ngram' — MIT L1")
    except Exception as e:
        fail(2, "__init__ attributs", e)

    # ── T03 — encode() → shape [batch, hidden_dim] ──────────────────────────
    try:
        model = NgramCNNEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a, mask)
        expected = (2, 32)
        assert out.shape == expected, f"Shape {tuple(out.shape)} ≠ {expected}"
        ok(3, f"encode() → Tensor{list(out.shape)} [batch, hidden_dim] — MIT L1 CNN")
    except Exception as e:
        fail(3, "encode() shape", e)

    # ── T04 — encode() L2-normalisé → normes ≈ 1.0 ──────────────────────────
    try:
        model = NgramCNNEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a, mask)
        norms = out.norm(p=2, dim=1)
        assert torch.allclose(norms, torch.ones(2), atol=1e-5), \
            f"Normes ≠ 1.0 : {norms.tolist()}"
        ok(4, f"encode() L2-normalisé — norms={[f'{n:.4f}' for n in norms.tolist()]} ≈ 1.0 — [R01]")
    except Exception as e:
        fail(4, "encode() L2-normalisé [R01]", e)

    # ── T05 — forward() → score ∈ [0,1] ────────────────────────────────────
    try:
        model = NgramCNNEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score = model(ids_a, mask, ids_b, mask)
        assert score.shape == (2,),              f"Shape score {score.shape} ≠ (2,)"
        assert score.min().item() >= 0.0 - 1e-6, f"score < 0 : {score.min().item()}"
        assert score.max().item() <= 1.0 + 1e-6, f"score > 1 : {score.max().item()}"
        ok(5, f"forward() → score ∈ [0,1] : {score.tolist()} — MIT L2 Siamese")
    except Exception as e:
        fail(5, "forward() score [0,1]", e)

    # ── T06 — forward() identiques → score ≈ sigmoid(t×1.0) ≥ 0.85 ─────────
    try:
        model = NgramCNNEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score = model(ids_a, mask, ids_a, mask)   # identiques
        # sigmoid(2.0 × 1.0) = 0.8808 avec t_init=2.0
        assert score.min().item() >= 0.85, \
            f"Score identique < 0.85 : {score.min().item():.4f}"
        ok(6, f"forward() identiques → score≥0.85 : {[f'{s:.4f}' for s in score.tolist()]} — Temperature [MIT L1]")
    except Exception as e:
        fail(6, "forward() identiques → score≥0.85", e)

    # ── T07 — forward() same > diff ─────────────────────────────────────────
    try:
        model = NgramCNNEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score_same = model(ids_a, mask, ids_a, mask)
            score_diff = model(ids_a, mask, ids_b, mask)
        assert score_same.mean().item() > score_diff.mean().item(), \
            f"same={score_same.mean():.4f} ≤ diff={score_diff.mean():.4f}"
        ok(7, f"same={score_same.mean():.4f} > diff={score_diff.mean():.4f} — MIT L1 discriminant")
    except Exception as e:
        fail(7, "forward() discriminant same > diff", e)

    # ── T08 — encode() mask=None → pas de crash ──────────────────────────────
    try:
        model = NgramCNNEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a, mask=None)
        assert out.shape == (2, 32), f"Shape {tuple(out.shape)} ≠ (2, 32)"
        assert not torch.isnan(out).any(), "NaN détecté avec mask=None"
        ok(8, f"encode(mask=None) → shape{list(out.shape)}, zéro NaN — [R06] guard")
    except Exception as e:
        fail(8, "encode() mask=None", e)

    # ── T09 — _mix_pool_cnn() dim correcte ──────────────────────────────────
    try:
        model = NgramCNNEncoder.from_config(cfg)
        # [batch, num_kernels, conv_len] → Conv1d output format
        x_conv = torch.randn(2, 8, 14)
        with torch.no_grad():
            out = model._mix_pool_cnn(x_conv)
        assert out.shape == (2, 16), \
            f"_mix_pool_cnn shape {tuple(out.shape)} ≠ (2, 16=8×2)"
        max_part  = out[:, :8]
        mean_part = out[:, 8:]
        assert (max_part >= mean_part - 1e-5).all(), "max < mean — logique mix pool"
        ok(9, f"_mix_pool_cnn() → shape{list(out.shape)} [batch, num_k×2] — MIT L1 dim=2")
    except Exception as e:
        fail(9, "_mix_pool_cnn() dim=2", e)

    # ── T10 — Per-Conv BN + BN global présents ───────────────────────────────
    try:
        model = NgramCNNEncoder.from_config(cfg)
        assert hasattr(model, "conv_bns"), "conv_bns absent — per-Conv BN manquant [S8]"
        assert len(model.conv_bns) == len(model.kernel_sizes), \
            f"conv_bns count {len(model.conv_bns)} ≠ kernel_sizes {len(model.kernel_sizes)}"
        expected_per_conv = 8 * 2     # num_kernels × 2
        assert model.conv_bns[0].num_features == expected_per_conv, \
            f"conv_bns[0].num_features={model.conv_bns[0].num_features} ≠ {expected_per_conv}"
        expected_concat = 8 * 2 * 2   # num_kernels × 2 × len([2,3])
        assert model.bn.num_features == expected_concat, \
            f"bn.num_features={model.bn.num_features} ≠ {expected_concat}"
        ok(10, f"Per-Conv BN({expected_per_conv})×{len(model.conv_bns)} + BN global({expected_concat}) — MIT L1 [S8]")
    except Exception as e:
        fail(10, "BatchNorm1d présents", e)

    # ── T11 — nn.ModuleList Conv1d ───────────────────────────────────────────
    try:
        model = NgramCNNEncoder.from_config(cfg)
        assert isinstance(model.convs, nn.ModuleList), "convs n'est pas nn.ModuleList"
        assert len(model.convs) == 2, f"len(convs)={len(model.convs)} ≠ 2"
        for i, (conv, k) in enumerate(zip(model.convs, [2, 3])):
            assert isinstance(conv, nn.Conv1d),   f"convs[{i}] n'est pas Conv1d"
            assert conv.kernel_size == (k,),      f"convs[{i}].kernel_size ≠ ({k},)"
            assert conv.in_channels == 16,        f"convs[{i}].in_channels ≠ 16"
            assert conv.out_channels == 8,        f"convs[{i}].out_channels ≠ 8"
        ok(11, f"nn.ModuleList {len(model.convs)} Conv1d kernels=[2,3] — MIT L1 CNN")
    except Exception as e:
        fail(11, "nn.ModuleList Conv1d", e)

    # ── T12 — use_residual → skip Linear ────────────────────────────────────
    try:
        model = NgramCNNEncoder.from_config(cfg)
        assert model.use_residual is True, "use_residual devrait être True"
        assert model.skip is not None,     "skip devrait être un Linear"
        assert isinstance(model.skip, nn.Linear), "skip n'est pas nn.Linear"
        assert model.skip.bias is None,    "skip.bias devrait être None (bias=False)"
        expected_in  = 8 * 2 * 2   # concat_dim
        expected_out = 32          # hidden_dim
        assert model.skip.in_features  == expected_in,  f"skip.in={model.skip.in_features} ≠ {expected_in}"
        assert model.skip.out_features == expected_out, f"skip.out={model.skip.out_features} ≠ {expected_out}"

        # use_residual=False → skip=None
        cfg_no_res = {
            "preprocessor": {"ngram_vocab_size": 500},
            "models": {"ngram_cnn": {"training": {
                "hidden_dim": 32, "emb_dim": 16, "dropout": 0.0,
                "num_kernels": 8, "kernel_sizes": [2, 3], "use_residual": False,
            }}}
        }
        model_no = NgramCNNEncoder.from_config(cfg_no_res)
        assert model_no.skip is None, "skip devrait être None si use_residual=False"
        ok(12, f"use_residual=True → skip Linear({expected_in}→{expected_out}) — MIT L1 Skip")
    except Exception as e:
        fail(12, "use_residual skip Linear", e)

    # ── T13 — reset_parameters(42) → _is_fitted=False + temperature reset ──
    try:
        model = NgramCNNEncoder.from_config(cfg)
        t_init = model._temperature_init
        model._is_fitted = True
        model.temperature.data.fill_(9.9)
        model.reset_parameters(42)
        assert model._is_fitted is False, "_is_fitted devrait être False après reset"
        t_after = model.temperature.data.item()
        assert abs(t_after - t_init) < 1e-6, \
            f"temperature non reset : {t_after:.4f} ≠ {t_init}"
        ok(13, f"reset_parameters(42) → _is_fitted=False + temperature={t_after:.1f} — [R03]")
    except Exception as e:
        fail(13, "reset_parameters → _is_fitted=False", e)

    # ── T14 — reset_parameters(42) × 2 → mêmes poids Conv1d ────────────────
    try:
        model = NgramCNNEncoder.from_config(cfg)
        model.reset_parameters(42)
        w1 = model.convs[0].weight.data.clone()
        model.reset_parameters(42)
        w2 = model.convs[0].weight.data.clone()
        assert torch.allclose(w1, w2), "Poids Conv1d[0] différents après même seed"
        ok(14, "reset_parameters(42) × 2 → poids Conv1d[0] identiques — MIT L1 seed=42")
    except Exception as e:
        fail(14, "reproductibilité seed=42 Conv1d", e)

    # ── T15 — get_model_info() + from_config() ───────────────────────────────
    try:
        model = NgramCNNEncoder.from_config(cfg, "ngram_cnn")
        assert isinstance(model, NgramCNNEncoder), "from_config ne retourne pas NgramCNNEncoder"
        info  = model.get_model_info()
        required_keys = [
            "model_name", "hidden_dim", "emb_dim", "dropout",
            "vocab_type", "n_params", "needs_fit", "is_fitted",
            "num_kernels", "kernel_sizes", "use_residual", "concat_dim",
            "vocab_size", "temperature_init", "temperature_current",
            "mit_l1", "mit_l2",
        ]
        for key in required_keys:
            assert key in info, f"Clé '{key}' absente de get_model_info()"
        assert info["model_name"] == "ngram_cnn"
        assert info["vocab_type"] == "ngram"
        assert info["needs_fit"]  is False
        n_p = info["n_params"]
        ok(15, f"get_model_info() {len(info)} clés — {n_p:,} params — from_config() OK")
    except Exception as e:
        fail(15, "get_model_info() + from_config()", e)

    # ── Bilan ──────────────────────────────────────────────────────────────
    print(_sep('─'))
    total = passed + failed
    if failed == 0:
        print(f"  ✅  {passed}/{total} tests passés — ngram_cnn.py validé Phase B")
        print(f"  → Tu peux lancer l'entraînement [2] restaurants")
    else:
        print(f"  ⚠️   {passed}/{total} passés — {failed} échec(s)")
        print(f"  → Corriger les [!!] avant d'entraîner")
    print(_sep('─'))

    return failed == 0


# ==============================================================================
#  CLI — ENTRAÎNEMENT
# ==============================================================================

def _run_training(dataset_name: str) -> dict:
    """Lance l'entraînement complet via core/trainer.py."""
    from core.config import Config

    yaml_map = {
        "restaurants":   "config/restaurants.yaml",
        "amazon_google": "config/amazon_google.yaml",
    }

    if dataset_name not in yaml_map:
        print(f"  [!!] Dataset inconnu : {dataset_name}")
        return {}

    yaml_path = yaml_map[dataset_name]

    print()
    print(_sep())
    print(f"  ENTRAÎNEMENT ngram_cnn — {dataset_name.upper()}")
    print(f"  Config : {yaml_path}")
    print(f"  MIT L1 : Conv1d multi-kernel + BN + Kaiming + Skip + Temperature Scaling")
    print(f"  MIT L2 : PAD mask + Mix Pool dim=2 + L2-normalize + Siamese (ngram)")
    print(_sep())

    t0 = time.time()
    try:
        cfg     = Config(dataset_name)
        results = run_ngram_cnn(cfg, yaml_path)
        elapsed = time.time() - t0

        targets = {
            "composite": cfg.get("metric", "targets.composite"),
            "auc":       cfg.get("metric", "targets.auc"),
            "f1":        cfg.get("metric", "targets.f1"),
            "recall":    cfg.get("metric", "targets.recall"),
        }
        _print_results_table(results, dataset_name, targets)
        _print_logs_info(dataset_name)
        print(f"  Durée totale : {elapsed:.1f}s")

        if dataset_name == "amazon_google":
            print(f"  → Lance [4] pour le holdout dblp_acm (delta MIT L2)")

        return results

    except FileNotFoundError as e:
        print(f"\n  [!!] Fichier YAML introuvable : {e}")
        return {}
    except Exception as e:
        print(f"\n  [!!] Erreur entraînement : {e}")
        import traceback; traceback.print_exc()
        return {}


# ==============================================================================
#  CLI — OPTUNA + TUNED TRAINING
# ==============================================================================

def _run_optuna_and_tuned(dataset_name: str) -> None:
    """Phase D optionnelle : Optuna HPO → entraînement final avec best params."""
    from core.config  import Config
    from core.tracker import Tracker
    from core.tuner   import Tuner, TunerError

    yaml_map = {
        "restaurants":   "config/restaurants.yaml",
        "amazon_google": "config/amazon_google.yaml",
    }
    if dataset_name not in yaml_map:
        print(f"  [!!] Dataset inconnu : {dataset_name}")
        return

    yaml_path = yaml_map[dataset_name]

    print()
    print(_sep())
    print(f"  OPTUNA HPO — ngram_cnn — {dataset_name.upper()}")
    print(f"  Objectif  : composite = 0.40×AUC + 0.40×F1 + 0.20×Recall")
    print(f"  Stratégies: bce_focal / contrastive / triplet")
    print(_sep())

    t0 = time.time()
    try:
        cfg     = Config(dataset_name)
        tracker = Tracker(cfg, "ngram_cnn", mode="tuned")
        tuner   = Tuner(cfg, tracker, yaml_path, mode="tuned")

        print("  Démarrage Optuna...")
        best_params = tuner.run(build_model, "ngram_cnn")

        if best_params:
            print("\n  Optuna terminé — meilleurs paramètres :")
            for strategy, params in best_params.items():
                print(f"    {strategy}: {params}")

        print()
        print(_sep())
        print(f"  ENTRAÎNEMENT TUNÉ — ngram_cnn — {dataset_name.upper()}")
        print(_sep())

        cfg_tuned = Config(dataset_name)
        if best_params:
            for strategy_name, params in best_params.items():
                if params:
                    tuner._apply_best_params(params, "ngram_cnn", cfg_tuned)

        results = run_ngram_cnn(cfg_tuned, yaml_path, mode="tuned")
        elapsed = time.time() - t0

        targets = {
            "composite": cfg_tuned.get("metric", "targets.composite"),
            "auc":       cfg_tuned.get("metric", "targets.auc"),
            "f1":        cfg_tuned.get("metric", "targets.f1"),
            "recall":    cfg_tuned.get("metric", "targets.recall"),
        }
        _print_results_table(results, dataset_name, targets)
        print(f"  Durée totale : {elapsed:.1f}s")

    except Exception as e:
        print(f"\n  [!!] Erreur Optuna : {e}")
        import traceback; traceback.print_exc()


# ==============================================================================
#  CLI — HOLDOUT DBLP-ACM
# ==============================================================================

def _run_holdout() -> None:
    """Holdout dblp_acm — delta généralisation MIT L2 cross-domain."""
    has_normal_ag = _has_mode("amazon_google", "normal")
    has_tuned_ag  = _has_mode("amazon_google", "tuned")

    print()
    print(_sep())
    print("  HOLDOUT dblp_acm — MIT L2 Cross-Domain · ngram_cnn")
    print(_sep('─'))
    print(f"  amazon normal : {'✅ disponible' if has_normal_ag else '❌ manquant — lance [3]'}")
    print(f"  amazon tuned  : {'✅ disponible' if has_tuned_ag  else '❌ manquant — lance [6]'}")
    print(_sep())

    if not has_normal_ag and not has_tuned_ag:
        print("  [!!] Aucun modèle amazon_google trouvé — lance d'abord [3]")
        return

    ref_amazon_normal = _best_composite_for_mode("amazon_google", "normal")
    ref_amazon_tuned  = _best_composite_for_mode("amazon_google", "tuned")
    targets_holdout   = {"composite": 0.70, "auc": 0.73, "f1": 0.68, "recall": 0.65}
    results_normal    = None
    results_tuned     = None
    t0 = time.time()

    try:
        from core.config import Config

        if has_normal_ag:
            print("\n  [1/2] Évaluation NORMAL")
            cfg_n = Config("dblp_acm")
            results_normal = run_ngram_cnn(cfg_n, "config/dblp_acm.yaml", mode="normal")
            _print_results_table(results_normal, "dblp_acm (normal)", targets_holdout)

        if has_tuned_ag:
            print("\n  [2/2] Évaluation TUNED")
            cfg_t = Config("dblp_acm")
            results_tuned = run_ngram_cnn(cfg_t, "config/dblp_acm.yaml", mode="tuned")
            _print_results_table(results_tuned, "dblp_acm (tuned)", targets_holdout)

        def _best_comp(res: dict) -> float:
            return max(
                (v.get("composite", 0.0) for v in (res or {}).values() if isinstance(v, dict)),
                default=0.0
            )

        if results_normal and ref_amazon_normal > 0:
            _print_delta(ref_amazon_normal, _best_comp(results_normal))
        if results_tuned and ref_amazon_tuned > 0:
            _print_delta(ref_amazon_tuned, _best_comp(results_tuned))

        elapsed = time.time() - t0
        _print_logs_info("dblp_acm")
        print(f"  Durée totale : {elapsed:.1f}s")

    except Exception as e:
        print(f"\n  [!!] Erreur holdout : {e}")
        import traceback; traceback.print_exc()


# ==============================================================================
#  CLI — MENU PRINCIPAL
# ==============================================================================


def _device_label() -> str:
    """Label court du device courant pour l'affichage (cpu | mps | gpu)."""
    dev = os.environ.get("TORCH_DEVICE", "cpu").lower()
    if dev.startswith("cuda"):
        return "gpu"
    return "mps" if dev == "mps" else "cpu"


def _run_full_sequence() -> None:
    """
    [7] Séquence complète dans l'ordre canonique CLAUDE.md :

        restaurants normal → restaurants tuned →
        amazon_google normal → amazon_google tuned →
        dblp_acm holdout (normal, vocab source)

    dblp_acm reste en NORMAL uniquement (P22).
    """
    print()
    print(_sep())
    print(f"  ▶  SÉQUENCE COMPLÈTE ngram_cnn  ·  device={_device_label()}")
    print("  restaurants(normal→tuned) → amazon(normal→tuned) → dblp holdout")
    print(_sep())

    steps = [
        ("restaurants · normal",      lambda: _run_training("restaurants")),
        ("restaurants · tuned",       lambda: _run_optuna_and_tuned("restaurants")),
        ("amazon_google · normal",    lambda: _run_training("amazon_google")),
        ("amazon_google · tuned",     lambda: _run_optuna_and_tuned("amazon_google")),
        ("dblp_acm · holdout normal", lambda: _run_holdout()),
    ]
    for i, (label, fn) in enumerate(steps, 1):
        print()
        print(_sep('─'))
        print(f"  ÉTAPE {i}/{len(steps)} — {label}")
        print(_sep('─'))
        try:
            fn()
        except Exception as exc:
            print(f"  [!!] Étape '{label}' échouée : {exc}")
            import traceback; traceback.print_exc()

    print()
    print(_sep())
    print(f"  ✅  SÉQUENCE ngram_cnn terminée  ·  MLflow → mlruns/{_device_label()}")
    print(_sep())


def main_menu() -> None:
    """
    Menu interactif CLI — Cycle A→E (Methode_travail.md).

    Ordre recommandé :
      [1] Tests → tous [OK] ?
      [2] Restaurants → rapide, vérifie le pipeline
      [3] Amazon Google → entraînement principal
      [4] Holdout dblp_acm → delta MIT L2 cross-domain
      [5] Optuna restaurants
      [6] Optuna amazon_google
      [0] Quitter → Phase E commit
    """
    _print_header()

    # Sélection device — injecte TORCH_DEVICE avant toute instanciation de Config
    from core.config import select_device_interactive
    select_device_interactive()

    while True:
        dev = _device_label()
        print()
        print(_sep('─'))
        print("  MENU — ngram_cnn [18/27]")
        print(_sep('─'))
        print("  [1]  Lancer les 15 tests MIT (T01→T15)     ← commencer ici")
        print("  [2]  Entraîner sur restaurants              (rapide)")
        print("  [3]  Entraîner sur amazon_google            (principal)")
        print("  [4]  Holdout dblp_acm — delta MIT L2        (prérequis : [3])")
        print("  [5]  Optuna + tuned restaurants")
        print("  [6]  Optuna + tuned amazon_google")
        print("  [7]  SÉQUENCE COMPLÈTE (rest n+t → amazon n+t → dblp holdout)")
        print(f"  [8]  Changer de device                      (actuel : {dev})")
        print("  [0]  Quitter → Phase D décision + git commit")
        print(_sep('─'))
        print(f"  Logs   : results/{dev}/{{dataset}}/ngram_cnn/{{mode}}/run.log  |  terminal.log")
        print(f"  MLflow : mlruns/{dev}   →   mlflow ui --backend-store-uri mlruns/{dev}")
        print(_sep('─'))

        choice = input("  Choix [0-8] : ").strip()

        if choice == "0":
            print()
            print(_sep())
            print("  Phase D — Décision :")
            print("  → Composite ≥ 0.82 (restaurants) / ≥ 0.75 (amazon) ?")
            print("  → Status GOOD sur toutes les losses ?")
            print("  → Delta > -0.05 (excellent cross-domain) ?")
            print()
            print("  Si tout OK → Phase E :")
            print("  git add models/ngram_cnn.py")
            print('  git commit -m "feat models/ngram_cnn.py [18/27] — NgramCNN FINAL"')
            print("  → Prochain : models/char_lstm.py [19/27]")
            print(_sep())
            break

        elif choice == "1":
            all_ok = _run_tests()
            if all_ok:
                print("\n  → Phase B validée ✅ — lance [2] restaurants")
            else:
                print("\n  → Corriger les [!!] avant d'entraîner")

        elif choice == "2":
            results = _run_training("restaurants")
            if results:
                print("\n  → Composite ≥ 0.82 ? Lance [3] amazon ou [5] Optuna.")

        elif choice == "3":
            results = _run_training("amazon_google")
            if results:
                print("\n  → Composite ≥ 0.75 ? Lance [4] holdout dblp_acm.")

        elif choice == "4":
            _run_holdout()

        elif choice == "5":
            _run_optuna_and_tuned("restaurants")

        elif choice == "6":
            _run_optuna_and_tuned("amazon_google")
        elif choice == "7":
            _run_full_sequence()

        elif choice == "8":
            select_device_interactive(force=True)


        else:
            print("  [!!] Choix invalide — entrer 0 à 8")


# ==============================================================================
#  ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    main_menu()
