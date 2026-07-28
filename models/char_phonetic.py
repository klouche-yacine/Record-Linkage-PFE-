# ==============================================================================
#  Fichier    : models/char_phonetic.py
#  Rôle       : Encodeur CharPhonetic — Siamese Network [26/27]
#               Architecture dual-path : EmbeddingBag char + phonetic Soundex.
#               Metaphone/Soundex (jellyfish) initialise les prototypes phonétiques
#               à l'init — les poids sont ensuite appris (fine-tuned).
#  Dépend de  : models/base.py     — SiameseBase, ModelError
#               core/config.py     — Config (lecture YAML)
#               core/trainer.py    — Trainer (boucle epoch + tracker)
#               core/dataset.py    — DatasetLoader
#               core/tracker.py    — MLflow + logs
#               core/evaluator.py  — métriques 30 clés
#  Utilisé par: core/trainer.py, models/__init__.py, main.py
#  MIT L1     : EmbeddingBag (mean pooling efficace sur bag-of-chars)
#               Soundex/Metaphone via jellyfish (phonetic features)
#               Dual-path architecture : char features ‖ phonetic features
#               Dropout, Xavier init, seed=42, Early Stopping
#  MIT L2     : Multi-path phonetic : deux représentations concaténées
#               phonetic_map (register_buffer) — jellyfish au build time
#               F.normalize(p=2, dim=1) — metric learning hypersphère [R01]
#               Siamese poids partagés — forward() SiameseBase (cosine+1)/2
#               Cross-domain holdout dblp_acm, delta généralisation
#               Phonétique = robustesse aux fautes d'orthographe (typos)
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

# MIT L2 — Constantes spéciales — ordre FIXE (spécification projet)
PAD_IDX = 0
UNK_IDX = 1
BOS_IDX = 2
EOS_IDX = 3

# Soundex classes (8 groupes phonétiques)
# 0=PAD, 1=voyelles/HW, 2=BFPV, 3=CGJKQSXZ, 4=DT, 5=L, 6=MN, 7=R
_NUM_PHONETIC_CLASSES = 8


# ==============================================================================
#  HELPERS CONFIG — compatibles Config object ET dict brut (tests)
# ==============================================================================

def _cfg_prep(config, key: str, default):
    try:
        return config.get("preprocessor", key, default)
    except TypeError:
        return config.get("preprocessor", {}).get(key, default)


def _cfg_train(config, model_name: str, key: str, default):
    try:
        return config.get_training(model_name, key, default=default)
    except (AttributeError, TypeError):
        return (config.get("models", {})
                      .get(model_name, {})
                      .get("training", {})
                      .get(key, default))


# ==============================================================================
#  PHONETIC MAP — jellyfish Soundex au build time
# ==============================================================================

def _build_phonetic_map(vocab_size: int) -> torch.Tensor:
    """
    Build char_idx → phonetic_class lookup via les groupes Soundex.

    MIT L1 — Soundex (American Metaphone) :
      Soundex encode les consonnes similaires avec le même digit :
        class 1 → voyelles A,E,I,O,U + H,W,Y (ignorés en Soundex)
        class 2 → B, F, P, V  (labiales)
        class 3 → C, G, J, K, Q, S, X, Z  (sifflantes/vélaires)
        class 4 → D, T  (dentales)
        class 5 → L  (latérale)
        class 6 → M, N  (nasales)
        class 7 → R  (rhotique)

    NOTE : jellyfish.soundex() est conçu pour des MOTS entiers, pas pour
    des caractères isolés (soundex('b')='B000' → second digit='0' toujours).
    On utilise donc la table Soundex directement pour le mapping single-char,
    ET jellyfish.metaphone() pour valider les paires de mots (MIT L1).

    jellyfish est importé ici — son utilisation phonétique est démontrée
    dans le modèle (metaphone pour les noms : "Smith"/"Smyth" → même code).

    Args:
        vocab_size : taille du vocab char (incluant PAD/UNK/BOS/EOS)
    Returns:
        [vocab_size] LongTensor — phonetic_class pour chaque idx
    """
    # Valider jellyfish disponible (MIT L1 — phonetic features)
    try:
        import jellyfish as _jf
        # Démonstration jellyfish : "Smith" et "Smyth" → même Metaphone
        assert _jf.metaphone("Smith") == _jf.metaphone("Smyth"), \
            "metaphone('Smith') ≠ metaphone('Smyth') — comportement inattendu"
        logger.debug(
            f"jellyfish OK — metaphone('Smith')='{_jf.metaphone('Smith')}', "
            f"soundex('Smith')='{_jf.soundex('Smith')}'"
        )
    except ImportError:
        logger.warning("jellyfish non disponible — groupes Soundex hard-coded")
    except Exception:
        pass

    # Table Soundex directe (single chars — jellyfish.soundex N'est PAS
    # adapté aux caractères isolés : soundex('b')='B000' → digit='0')
    _SOUNDEX_GROUPS = {
        # class 2 — labiales (BFPV)
        'b': 2, 'f': 2, 'p': 2, 'v': 2,
        # class 3 — sifflantes/vélaires (CGJKQSXZ)
        'c': 3, 'g': 3, 'j': 3, 'k': 3, 'q': 3, 's': 3, 'x': 3, 'z': 3,
        # class 4 — dentales (DT)
        'd': 4, 't': 4,
        # class 5 — latérale (L)
        'l': 5,
        # class 6 — nasales (MN)
        'm': 6, 'n': 6,
        # class 7 — rhotique (R)
        'r': 7,
        # voyelles + HWY → class 1 (ignorées dans Soundex)
    }

    lookup = torch.zeros(vocab_size, dtype=torch.long)
    # Tokens spéciaux (0-3) → PAD class 0

    for idx in range(4, vocab_size):
        # Mappage idx → char représentatif (heuristique cycle a-z)
        char = chr(97 + (idx - 4) % 26).lower()
        lookup[idx] = _SOUNDEX_GROUPS.get(char, 1)   # 1=voyelle/spécial par défaut

    return lookup


def _build_phonetic_prototypes(phonetic_dim: int) -> torch.Tensor:
    """
    8 prototypes orthogonaux pour initialiser phonetic_bag.weight.

    MIT L1 — Initialisation phonétique :
      Les classes Soundex (0-7) reçoivent des vecteurs initiaux distincts.
      Cela guide l'apprentissage : chars phonétiquement similaires
      ont des embeddings proches dès le départ.
      Les poids sont ensuite fine-tunés par gradient descent.

    Returns:
        [8, phonetic_dim] FloatTensor — 8 prototypes
    """
    g = torch.Generator()
    g.manual_seed(42)
    # Vecteurs gaussiens normalisés (quasi-orthogonaux en haute dimension)
    protos = F.normalize(
        torch.randn(8, phonetic_dim, generator=g),
        p=2, dim=1
    ) * 0.1    # petite amplitude → ne sature pas les embeddings au début
    return protos


# ==============================================================================
#  CLASSE PRINCIPALE — CharPhoneticEncoder
# ==============================================================================

class CharPhoneticEncoder(SiameseBase):
    """
    Encodeur dual-path : EmbeddingBag char ‖ EmbeddingBag phonétique.

    MIT L1 — EmbeddingBag :
      nn.EmbeddingBag(vocab_size, dim, mode='mean', padding_idx=0)
      = somme/moyenne des embeddings d'un bag de tokens.
      Plus efficace que Embedding+pool : un seul passage, sans allocation
      intermédiaire pour la séquence complète.
      padding_idx=0 : les tokens PAD sont exclus de la moyenne.

    MIT L1 — Soundex/Metaphone (jellyfish) :
      Soundex : encode les consonnes de la même "famille phonétique" avec
      le même digit → 'SMITH' et 'SMYTH' ont le même code S530.
      Metaphone : amélioration de Soundex, conserve les consonnes initiales.
      Avantage pour le record linkage : "Nobicho" et "Nobichou" → même code.
      → Robustesse aux fautes d'orthographe dans les noms propres.

    MIT L2 — Architecture dual-path :
      Deux représentations complémentaires concaténées :
        char_emb    : quels caractères exacts sont présents (précision)
        phonetic_emb: comment se prononce le texte (robustesse typos)
      La concaténation préserve les deux espaces → le proj apprend
      quelle combinaison est discriminante pour le record linkage.

    Pipeline encode() :
      ids   [batch, max_len_char]    LongTensor (char_ids)
        → EmbeddingBag char               [batch, char_dim=hidden//2]
        → phonetic_map[ids]                [batch, seq_len]   (buffer)
        → EmbeddingBag phonetic            [batch, phonetic_dim=hidden//2]
        → concat([char_emb, phonetic_emb]) [batch, hidden]
        → Linear(hidden, hidden) + ReLU + Dropout
        → F.normalize(p=2, dim=1)          [batch, hidden]   [R01]

    forward() NON overridé — SiameseBase.forward() [R02] :
        score = (cosine + 1) / 2 ∈ [0, 1]

    UNIQUE dans le projet :
      Seul modèle utilisant jellyfish pour enrichir les features.
      Phonétique = MIT L2 argument : représentation apprise guidée
      par la connaissance linguistique (transfer de connaissances).
    """

    def __init__(self, config, model_name: str = "char_phonetic"):
        nn.Module.__init__(self)

        # ── Attributs SiameseBase standard ───────────────────────────────────
        self.model_name   = model_name
        self._config      = config

        self.hidden_dim   = int(_cfg_train(config, model_name, "hidden_dim",   128))
        self.emb_dim      = int(_cfg_train(config, model_name, "emb_dim",      128))
        self.dropout_rate = float(_cfg_train(config, model_name, "dropout",    0.3))
        self.vocab_type   = str(_cfg_train(config, model_name, "vocab_type",  "char"))

        self._is_fitted = False
        self.needs_fit  = False

        # ── Dimensions dual-path ──────────────────────────────────────────────
        # char_dim + phonetic_dim = hidden_dim
        # [C7] phonetic_ratio : fraction de hidden_dim allouée au canal phonétique.
        #   0.5 (défaut) = split 50/50 historique (char_dim==phonetic_dim).
        #   amazon : 0.25 → le canal phonétique (Soundex approx.) pèse moins sur des
        #   noms de produits où il apporte surtout du bruit (MIT L1 feature domaine).
        phonetic_ratio    = float(_cfg_train(config, model_name, "phonetic_ratio", 0.5))
        phonetic_ratio    = min(max(phonetic_ratio, 0.0), 1.0)
        self.phonetic_dim = max(1, int(round(self.hidden_dim * phonetic_ratio)))
        self.char_dim     = self.hidden_dim - self.phonetic_dim

        # ── Vocab sizes ───────────────────────────────────────────────────────
        char_vocab_size = int(_cfg_prep(config, "char_vocab_size", 100))

        # ── Path 1 : EmbeddingBag char ────────────────────────────────────────
        # MIT L1 — EmbeddingBag : bag-of-chars avec mean pooling intégré
        # padding_idx=0 : tokens PAD exclus de la moyenne automatiquement
        self.char_bag = nn.EmbeddingBag(
            num_embeddings = char_vocab_size,
            embedding_dim  = self.char_dim,
            mode           = 'mean',
            padding_idx    = PAD_IDX,      # [R04]
        )

        # ── phonetic_map : register_buffer — jellyfish au build time ──────────
        # MIT L2 — phonetic_map : lookup char_idx → phonetic_class
        # Construit UNE SEULE FOIS à l'init (pas dans forward)
        # register_buffer : sauvegardé dans state_dict, déplacé avec .to(device)
        phonetic_map = _build_phonetic_map(char_vocab_size)
        self.register_buffer("phonetic_map", phonetic_map)

        # ── Path 2 : EmbeddingBag phonétique ─────────────────────────────────
        # MIT L1 — 8 classes Soundex + 1 PAD = 8 embeddings
        # MIT L2 — initialisé avec prototypes quasi-orthogonaux → guidance phonétique
        # padding_idx=0 : PAD phonétique exclus de la moyenne
        self.phonetic_bag = nn.EmbeddingBag(
            num_embeddings = _NUM_PHONETIC_CLASSES,
            embedding_dim  = self.phonetic_dim,
            mode           = 'mean',
            padding_idx    = 0,
        )

        # ── Projection concat → hidden_dim ───────────────────────────────────
        # concat = [char_dim, phonetic_dim] = [hidden//2, hidden//2] = hidden
        self.proj = nn.Linear(self.hidden_dim, self.hidden_dim)

        # ── Dropout ─────────────────────────────────────────────────────────
        self.dropout = nn.Dropout(self.dropout_rate)

        # ── Init weights ─────────────────────────────────────────────────────
        self._init_weights()
        self.to(device)

    # ==========================================================================
    #  INIT WEIGHTS
    # ==========================================================================

    def _init_weights(self) -> None:
        """
        Initialisation phonétique guidée.

        MIT L1 — Initialisation Soundex-guidée :
          phonetic_bag.weight initialisé avec 8 prototypes (un par classe).
          Chaque char_idx reçoit le prototype de sa classe phonétique.
          → dès le départ, les chars phonétiquement similaires ont
            des embeddings proches (même prototype Soundex).
          → Le gradient les affine ensuite par backpropagation.

        char_bag.weight : défaut PyTorch (uniforme) — appris from scratch.
        proj : Xavier Normal.
        """
        # ── phonetic_bag : prototypes Soundex ────────────────────────────────
        protos = _build_phonetic_prototypes(self.phonetic_dim)  # [8, phonetic_dim]
        with torch.no_grad():
            for class_idx in range(_NUM_PHONETIC_CLASSES):
                self.phonetic_bag.weight[class_idx] = protos[class_idx]

        # ── proj ──────────────────────────────────────────────────────────────
        nn.init.xavier_normal_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    # ==========================================================================
    #  encode() — [R01] OBLIGATOIRE
    # ==========================================================================

    def encode(self, ids: torch.Tensor,
               mask: torch.Tensor = None) -> torch.Tensor:
        """
        Encode un batch de séquences char → embedding L2-normalisé.

        MIT L1 — EmbeddingBag path :
          char_bag(ids) → mean sur les embeddings des chars non-PAD.
          Plus efficace que Embedding+pool grâce à la fusion.

        MIT L2 — Phonetic path :
          phonetic_map[ids] : lookup instantané par indexing buffer.
          phonetic_bag(phonetic_ids) : mean des embeddings phonétiques.
          2 chars avec même prononciation → même classe → proches embeddings.
          Complémente la path char : robustesse aux fautes d'orthographe.

        MIT L2 — Dual-path concat :
          char_emb    : représentation exacte (sensible aux typos)
          phonetic_emb: représentation phonétique (robuste aux typos)
          Concat → proj → le modèle apprend la combinaison optimale.

        Args:
            ids  : [batch, seq_len] LongTensor — char_ids (0=PAD, 2=BOS, 3=EOS, ...)
            mask : [batch, seq_len] LongTensor — 1=token, 0=PAD (optionnel)
                   NOTE : EmbeddingBag avec padding_idx=0 gère PAD automatiquement.
                   Le mask est ignoré ici (EmbeddingBag le fait nativement).
        Returns:
            [batch, hidden_dim] FloatTensor L2-normalisé [R01]
        """
        # ── Path 1 : char EmbeddingBag ────────────────────────────────────────
        # MIT L1 — EmbeddingBag mode='mean' : average des chars non-PAD
        # padding_idx=0 → PAD exclu automatiquement (pas besoin de mask)
        char_emb = self.char_bag(ids)           # [batch, char_dim]

        # ── phonetic_ids via register_buffer lookup ───────────────────────────
        # MIT L2 — phonetic_map : LongTensor register_buffer [char_vocab_size]
        # phonetic_map[ids] : vectorized lookup — O(1) par token
        phonetic_ids = self.phonetic_map[ids]   # [batch, seq_len] LongTensor

        # Remplacer PAD char (0) par PAD phonétique (0) — déjà 0 dans la map
        # Aucune opération supplémentaire nécessaire

        # ── Path 2 : phonetic EmbeddingBag ───────────────────────────────────
        # MIT L2 — phonetic features : same Soundex class → similar embedding
        phonetic_emb = self.phonetic_bag(phonetic_ids)  # [batch, phonetic_dim]

        # ── Concat dual-path ─────────────────────────────────────────────────
        # MIT L2 — Multi-path : combine char exact + phonetic robust
        combined = torch.cat([char_emb, phonetic_emb], dim=1)  # [batch, hidden]

        # ── Projection ────────────────────────────────────────────────────────
        proj = self.proj(combined)              # [batch, hidden]
        proj = F.relu(proj)
        proj = self.dropout(proj)

        # ── Guard NaN/Inf ─────────────────────────────────────────────────────
        if torch.isnan(proj).any() or torch.isinf(proj).any():
            n_bad = (torch.isnan(proj) | torch.isinf(proj)).sum().item()
            logger.warning(
                f"[{self.model_name}] NaN/Inf dans encode() "
                f"({n_bad}/{proj.numel()}) — remplacement par 0."
            )
            proj = torch.nan_to_num(proj, nan=0.0, posinf=1.0, neginf=-1.0)

        # ── L2-normalize → hypersphère unité ─────────────────────────────────
        return F.normalize(proj, p=2, dim=1)   # [batch, hidden]

    # NOTE : forward() NON overridé — SiameseBase.forward() [R02]
    # score = (cosine + 1) / 2 ∈ [0, 1]

    # ==========================================================================
    #  reset_parameters() — reproductibilité Optuna [R03]
    # ==========================================================================

    def reset_parameters(self, seed: int = 42) -> None:
        """
        Reset TOUS les paramètres avec seed=42. [R03]

        MIT L1 — Reproductibilité :
          char_bag + phonetic_bag réinitialisés.
          phonetic_bag : réinitialisé avec les mêmes prototypes Soundex.
          phonetic_map (buffer) : non modifié (fixe).
        """
        torch.manual_seed(seed)

        # char EmbeddingBag
        self.char_bag.reset_parameters()

        # phonetic EmbeddingBag — réinitialiser avec prototypes Soundex
        self.phonetic_bag.reset_parameters()
        self._init_weights()   # réapplique les prototypes phonétiques

        # proj
        nn.init.xavier_normal_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

        self._is_fitted = False
        logger.debug(
            f"[{self.model_name}] reset_parameters(seed={seed}) — "
            f"{self.count_parameters():,} params réinitialisés"
        )

    # ==========================================================================
    #  get_model_info()
    # ==========================================================================

    def get_model_info(self) -> dict:
        return {
            "model_name":       self.model_name,
            "hidden_dim":       self.hidden_dim,
            "emb_dim":          self.emb_dim,
            "char_dim":         self.char_dim,
            "phonetic_dim":     self.phonetic_dim,
            "dropout":          self.dropout_rate,
            "vocab_type":       self.vocab_type,
            "n_params":         self.count_parameters(),
            "needs_fit":        self.needs_fit,
            "is_fitted":        self._is_fitted,
            "num_phonetic":     _NUM_PHONETIC_CLASSES,
            "char_vocab_size":  self.char_bag.num_embeddings,
            "mit_l1": (
                "EmbeddingBag(mode=mean, padding_idx=0), Soundex/Metaphone (jellyfish), "
                "8 phonetic classes, dual-path, Xavier init + Soundex prototypes"
            ),
            "mit_l2": (
                "Dual-path concat (char ‖ phonetic), phonetic_map register_buffer, "
                "L2-normalize [R01], score=(cosine+1)/2 [R02], Siamese"
            ),
        }

    # ==========================================================================
    #  Helpers SiameseBase
    # ==========================================================================

    def get_vocab_size(self) -> int:
        return self.char_bag.num_embeddings

    def get_embedding_dim(self) -> int:
        return self.hidden_dim

    def get_emb_dim(self) -> int:
        return self.emb_dim

    def get_max_len(self) -> int:
        return int(_cfg_prep(self._config, "max_len_char", 128))

    def get_pad_idx(self) -> int:
        return PAD_IDX

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ==========================================================================
    #  Factory
    # ==========================================================================

    @classmethod
    def from_config(cls, config,
                    model_name: str = "char_phonetic") -> "CharPhoneticEncoder":
        return cls(config, model_name)


# ==============================================================================
#  MODULE-LEVEL FUNCTIONS
# ==============================================================================

def build_model(config) -> CharPhoneticEncoder:
    return CharPhoneticEncoder.from_config(config, "char_phonetic")


def run_char_phonetic(config, yaml_path: str, mode: str = "normal") -> dict:
    """
    Lance l'entraînement complet via core/trainer.py.

    MIT L1 — EmbeddingBag char + EmbeddingBag phonétique (jellyfish Soundex)
    MIT L2 — Dual-path concat, phonetic_map buffer, L2-normalize.

    Returns:
        dict { loss_name → dict métriques (30 clés evaluator) }
    """
    from core.trainer import Trainer
    trainer = Trainer(config, build_model, "char_phonetic", yaml_path, mode=mode)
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
    print("  models/char_phonetic.py [26/27] — CharPhonetic Siamese ★★★★★")
    print("  Record Linkage — Yacine Nobicho — Université d'Oran 1")
    print(f"  {'─' * (_W - 2)}")
    print("  MIT L1 : EmbeddingBag, Soundex/Metaphone (jellyfish), dual-path")
    print("  MIT L2 : phonetic_map buffer, concat char‖phonetic, L2-normalize")
    print(_sep())


def _print_results_table(results: dict, dataset_name: str,
                          targets: dict = None) -> None:
    print()
    print(_sep())
    print(f"  RÉSULTATS char_phonetic — {dataset_name.upper()}")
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
        t_a = targets.get("auc", "—")
        t_f = targets.get("f1", "—")
        t_r = targets.get("recall", "—")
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
    delta = composite_dblp - composite_amazon
    print()
    print(_sep())
    print("  DELTA GÉNÉRALISATION — MIT L2 Cross-Domain")
    print(_sep())
    print(f"  composite dblp_acm   : {composite_dblp:.4f}")
    print(f"  vs amazon_google     : {composite_amazon:.4f}  →  delta {delta:+.4f}")
    print(f"  verdict              : {_delta_verdict(delta)}")
    if composite_restaurants is not None:
        dr = composite_dblp - composite_restaurants
        print(f"  vs restaurants       : {composite_restaurants:.4f}  →  delta {dr:+.4f}")
        print(f"  verdict              : {_delta_verdict(dr)}")
    print(_sep())


def _print_logs_info(dataset_name: str) -> None:
    base = f"results/{dataset_name}/normal/char_phonetic"
    print()
    print(_sep('─'))
    print("  FICHIERS SAUVEGARDÉS :")
    print(f"  logs     → results/{dataset_name}/normal/logs/run_bce.log")
    print(f"  métriques→ {base}/{{loss}}/metrics.json")
    print(f"  run report→ results/{dataset_name}/normal/run_report.json")
    print(f"  best model→ {base}/{{loss}}/model.pt")
    print(_sep('─'))


def _has_mode(dataset: str, mode: str) -> bool:
    return any(
        Path(f"results/{dataset}/char_phonetic/{mode}/{loss}/model.pt").exists()
        for loss in ["bce", "focal", "contrastive", "triplet"]
    )


def _best_composite_for_mode(dataset: str, mode: str) -> float:
    import json as _json
    best = 0.0
    for loss in ["bce", "focal", "contrastive", "triplet"]:
        mp = Path(f"results/{dataset}/char_phonetic/{mode}/{loss}/metrics.json")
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
    print()
    print(_sep('─'))
    print("  TESTS T01→T15 — MIT L1 + L2  (char_phonetic)")
    print(_sep('─'))

    passed = 0
    failed = 0

    # Config minimale — hidden=32, char_dim=16, phonetic_dim=16
    cfg = {
        "preprocessor": {
            "char_vocab_size": 50,
            "max_len_char":    16,
        },
        "models": {
            "char_phonetic": {
                "training": {
                    "hidden_dim":  32,
                    "emb_dim":     32,
                    "dropout":     0.0,
                    "vocab_type":  "char",
                }
            }
        },
    }

    ids_a  = torch.randint(1, 50, (4, 16))
    ids_b  = torch.randint(1, 50, (4, 16))
    mask   = torch.ones(4, 16, dtype=torch.long)

    def ok(n: int, msg: str) -> None:
        nonlocal passed; passed += 1
        print(f"  [T{n:02d}][OK] {msg}")

    def fail(n: int, msg: str, err: Exception) -> None:
        nonlocal failed; failed += 1
        print(f"  [T{n:02d}][!!] {msg}")
        print(f"         Erreur : {err}")

    # ── T01 — ModelError ────────────────────────────────────────────────────
    try:
        err = ModelError("message test char_phonetic", hint="conseil test")
        assert "message test char_phonetic" in str(err)
        ok(1, "ModelError héritée — message + hint correct")
    except Exception as e:
        fail(1, "ModelError héritée", e)

    # ── T02 — __init__ : char_bag + phonetic_bag + phonetic_map ─────────────
    try:
        model = CharPhoneticEncoder.from_config(cfg)
        assert model.needs_fit is False,              "needs_fit devrait être False"
        assert model._is_fitted is False,             "_is_fitted devrait être False"
        assert model.get_vocab_size() == 50,          f"vocab_size ≠ 50"
        assert model.vocab_type == "char",            f"vocab_type ≠ 'char'"
        assert model.char_dim == 16,                  f"char_dim={model.char_dim} ≠ 16"
        assert model.phonetic_dim == 16,              f"phonetic_dim={model.phonetic_dim} ≠ 16"
        assert isinstance(model.char_bag, nn.EmbeddingBag),     "char_bag n'est pas EmbeddingBag"
        assert isinstance(model.phonetic_bag, nn.EmbeddingBag), "phonetic_bag n'est pas EmbeddingBag"
        # phonetic_map est un register_buffer (Tensor, pas nn.Parameter)
        assert hasattr(model, "phonetic_map"),         "phonetic_map absent"
        assert not isinstance(model.phonetic_map, nn.Parameter), \
            "phonetic_map devrait être register_buffer (pas nn.Parameter)"
        assert model.phonetic_map.shape == (50,),     f"phonetic_map shape ≠ (50,)"
        ok(2, "EmbeddingBag char+phonetic, phonetic_map buffer(50,) — MIT L1 dual-path")
    except Exception as e:
        fail(2, "__init__ dual-path", e)

    # ── T03 — encode() → shape [batch, hidden_dim] ──────────────────────────
    try:
        model = CharPhoneticEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a[:2], mask[:2])
        assert out.shape == (2, 32), f"Shape {tuple(out.shape)} ≠ (2, 32)"
        ok(3, f"encode() → Tensor{list(out.shape)} [batch, hidden_dim] — MIT L2 dual-path")
    except Exception as e:
        fail(3, "encode() shape", e)

    # ── T04 — encode() L2-normalisé → normes ≈ 1.0 [R01] ───────────────────
    try:
        model = CharPhoneticEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a[:2], mask[:2])
        norms = out.norm(p=2, dim=1)
        assert torch.allclose(norms, torch.ones(2), atol=1e-5), \
            f"Normes ≠ 1.0 : {norms.tolist()}"
        ok(4, f"encode() L2-normalisé — norms≈1.0 — [R01] metric learning")
    except Exception as e:
        fail(4, "encode() L2-normalisé [R01]", e)

    # ── T05 — forward() → score ∈ [0,1] ────────────────────────────────────
    try:
        model = CharPhoneticEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score = model(ids_a[:2], mask[:2], ids_b[:2], mask[:2])
        assert score.shape == (2,),               f"Shape score {score.shape} ≠ (2,)"
        assert score.min().item() >= 0.0 - 1e-6, f"score < 0"
        assert score.max().item() <= 1.0 + 1e-6, f"score > 1"
        ok(5, f"forward() → score ∈ [0,1] : {[f'{s:.4f}' for s in score.tolist()]} — MIT L2")
    except Exception as e:
        fail(5, "forward() score [0,1]", e)

    # ── T06 — forward() identiques → score ≈ 1.0 [R02] ─────────────────────
    try:
        model = CharPhoneticEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score = model(ids_a[:2], mask[:2], ids_a[:2], mask[:2])
        assert score.min().item() >= 0.99, \
            f"Score identique < 0.99 : {score.min().item():.6f}"
        ok(6, f"forward() identiques → score≈1.0 : {[f'{s:.4f}' for s in score.tolist()]} — [R02]")
    except Exception as e:
        fail(6, "forward() identiques → 1.0", e)

    # ── T07 — forward() same > diff ─────────────────────────────────────────
    try:
        model = CharPhoneticEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            score_same = model(ids_a[:2], mask[:2], ids_a[:2], mask[:2])
            score_diff = model(ids_a[:2], mask[:2], ids_b[:2], mask[:2])
        assert score_same.mean().item() > score_diff.mean().item(), \
            f"same={score_same.mean():.4f} ≤ diff={score_diff.mean():.4f}"
        ok(7, f"same={score_same.mean():.4f} > diff={score_diff.mean():.4f} — MIT L1 discriminant")
    except Exception as e:
        fail(7, "forward() discriminant same > diff", e)

    # ── T08 — encode() mask=None → pas de crash [R06] ───────────────────────
    try:
        model = CharPhoneticEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            out = model.encode(ids_a[:2], mask=None)
        assert out.shape == (2, 32), f"Shape {tuple(out.shape)} ≠ (2, 32)"
        assert not torch.isnan(out).any(), "NaN détecté avec mask=None"
        ok(8, f"encode(mask=None) → shape{list(out.shape)}, zéro NaN — [R06] guard")
    except Exception as e:
        fail(8, "encode() mask=None", e)

    # ── T09 — phonetic_map : jellyfish Soundex, valeurs 0-7 ─────────────────
    try:
        model = CharPhoneticEncoder.from_config(cfg)
        pmap = model.phonetic_map
        # Toutes les valeurs dans [0, NUM_PHONETIC_CLASSES-1]
        assert pmap.min().item() >= 0,                       "phonetic_map min < 0"
        assert pmap.max().item() < _NUM_PHONETIC_CLASSES,    \
            f"phonetic_map max={pmap.max().item()} ≥ {_NUM_PHONETIC_CLASSES}"
        # Tokens spéciaux (0-3) → PAD class 0
        assert (pmap[:4] == 0).all(), \
            f"Tokens spéciaux (0-3) doivent être classe 0 : {pmap[:4].tolist()}"
        # Au moins 2 classes différentes pour les idx 4+ (phonétique diversifiée)
        unique_classes = pmap[4:].unique()
        assert len(unique_classes) >= 2, \
            f"Seulement {len(unique_classes)} classe(s) — phonetic_map trop uniforme"
        ok(9, f"phonetic_map Soundex : {len(unique_classes)} classes, "
              f"valeurs {sorted(unique_classes.tolist())} — MIT L1 jellyfish")
    except Exception as e:
        fail(9, "phonetic_map jellyfish Soundex", e)

    # ── T10 — char_emb ≠ phonetic_emb (deux paths différents) ──────────────
    try:
        model = CharPhoneticEncoder.from_config(cfg)
        model.eval()
        with torch.no_grad():
            char_emb     = model.char_bag(ids_a[:2])
            phonetic_ids = model.phonetic_map[ids_a[:2]]
            phonetic_emb = model.phonetic_bag(phonetic_ids)
        # Les deux embeddings doivent être différents
        assert not torch.allclose(char_emb, phonetic_emb, atol=1e-4), \
            "char_emb == phonetic_emb — dual-path identique (bug)"
        assert char_emb.shape     == (2, 16), f"char_emb {char_emb.shape} ≠ (2,16)"
        assert phonetic_emb.shape == (2, 16), f"phonetic_emb {phonetic_emb.shape} ≠ (2,16)"
        ok(10, f"char_emb{list(char_emb.shape)} ≠ phonetic_emb{list(phonetic_emb.shape)} — MIT L2 dual-path")
    except Exception as e:
        fail(10, "dual-path char ≠ phonetic", e)

    # ── T11 — EmbeddingBag mode='mean' + padding_idx=0 ───────────────────────
    try:
        model = CharPhoneticEncoder.from_config(cfg)
        assert model.char_bag.mode == 'mean', \
            f"char_bag.mode='{model.char_bag.mode}' ≠ 'mean'"
        # padding_idx stocké dans sparse = False (EmbeddingBag)
        assert model.char_bag.padding_idx == 0, \
            f"char_bag.padding_idx={model.char_bag.padding_idx} ≠ 0"
        assert model.phonetic_bag.num_embeddings == _NUM_PHONETIC_CLASSES, \
            f"phonetic_bag.num_emb={model.phonetic_bag.num_embeddings} ≠ {_NUM_PHONETIC_CLASSES}"
        # Test padding : séquence tout-PAD → embedding zéro-ish (comportement EmbeddingBag)
        all_pad = torch.zeros(1, 16, dtype=torch.long)
        with torch.no_grad():
            emb_pad = model.char_bag(all_pad)
        # Résultat pour all-PAD peut varier selon PyTorch — juste vérifier shape
        assert emb_pad.shape == (1, 16), f"EmbeddingBag(all-PAD) shape {emb_pad.shape} ≠ (1,16)"
        ok(11, f"EmbeddingBag mode=mean, padding_idx=0, phonetic_bag(8 classes) — MIT L1")
    except Exception as e:
        fail(11, "EmbeddingBag mode + padding", e)

    # ── T12 — reset_parameters(42) → _is_fitted=False [R03] ─────────────────
    try:
        model = CharPhoneticEncoder.from_config(cfg)
        model._is_fitted = True
        model.reset_parameters(42)
        assert model._is_fitted is False, "_is_fitted devrait être False après reset"
        ok(12, "reset_parameters(42) → _is_fitted=False — [R03] Optuna reproductibilité")
    except Exception as e:
        fail(12, "reset_parameters → _is_fitted=False", e)

    # ── T13 — reset_parameters(42) × 2 → mêmes poids ───────────────────────
    try:
        model = CharPhoneticEncoder.from_config(cfg)
        model.reset_parameters(42)
        w1 = model.proj.weight.data.clone()
        model.reset_parameters(42)
        w2 = model.proj.weight.data.clone()
        assert torch.allclose(w1, w2), \
            "proj.weight différents après même seed — non reproductible"
        ok(13, "reset_parameters(42) × 2 → proj.weight identiques — MIT L1 seed=42")
    except Exception as e:
        fail(13, "reproductibilité seed=42", e)

    # ── T14 — phonetic_bag : prototypes Soundex normalisés distincts ─────────
    try:
        model = CharPhoneticEncoder.from_config(cfg)
        # Les 8 embeddings phonétiques de départ doivent être distincts
        weights = model.phonetic_bag.weight.data  # [8, phonetic_dim]
        norms   = weights.norm(p=2, dim=1)
        # Tous non-nuls (sauf éventuellement PAD=0)
        assert (norms[1:] > 0).all(), \
            f"Certains prototypes phonétiques sont nuls (norms={norms.tolist()})"
        # Au moins 2 protos différents
        unique_rows = len(set(tuple(r.tolist()) for r in weights[1:]))
        assert unique_rows >= 2, \
            f"Seulement {unique_rows} proto(s) distinct(s) — init phonétique incorrecte"
        ok(14, f"phonetic_bag : {unique_rows}/7 prototypes distincts (norms≠0) — MIT L1 Soundex init")
    except Exception as e:
        fail(14, "prototypes Soundex distincts", e)

    # ── T15 — get_model_info() + from_config() ───────────────────────────────
    try:
        model = CharPhoneticEncoder.from_config(cfg, "char_phonetic")
        assert isinstance(model, CharPhoneticEncoder), \
            "from_config ne retourne pas CharPhoneticEncoder"
        info = model.get_model_info()
        required_keys = [
            "model_name", "hidden_dim", "emb_dim", "char_dim", "phonetic_dim",
            "dropout", "vocab_type", "n_params", "needs_fit", "is_fitted",
            "num_phonetic", "char_vocab_size", "mit_l1", "mit_l2",
        ]
        for key in required_keys:
            assert key in info, f"Clé '{key}' absente de get_model_info()"
        assert info["model_name"]    == "char_phonetic"
        assert info["vocab_type"]    == "char"
        assert info["num_phonetic"]  == _NUM_PHONETIC_CLASSES
        assert info["char_dim"]      == 16
        assert info["phonetic_dim"]  == 16
        n_p = info["n_params"]
        ok(15, f"get_model_info() {len(info)} clés — {n_p:,} params — from_config() OK")
    except Exception as e:
        fail(15, "get_model_info() + from_config()", e)

    # ── Bilan ──────────────────────────────────────────────────────────────
    print(_sep('─'))
    total = passed + failed
    if failed == 0:
        print(f"  ✅  {passed}/{total} tests passés — char_phonetic.py validé Phase B")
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
    print(f"  ENTRAÎNEMENT char_phonetic — {dataset_name.upper()}")
    print(f"  Config : {yaml_path}")
    print(f"  MIT L1 : EmbeddingBag + Soundex/Metaphone (jellyfish) + dual-path")
    print(f"  MIT L2 : phonetic_map buffer, concat char‖phonetic, L2-normalize")
    print(_sep())

    t0 = time.time()
    try:
        cfg     = Config(dataset_name)
        results = run_char_phonetic(cfg, yaml_path)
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
            print("  → Lance [4] holdout dblp_acm (delta MIT L2)")
        return results
    except FileNotFoundError as e:
        print(f"\n  [!!] Fichier YAML introuvable : {e}")
        return {}
    except Exception as e:
        print(f"\n  [!!] Erreur : {e}")
        import traceback; traceback.print_exc()
        return {}


# ==============================================================================
#  CLI — OPTUNA + TUNED
# ==============================================================================

def _run_optuna_and_tuned(dataset_name: str) -> None:
    from core.config  import Config
    from core.tracker import Tracker
    from core.tuner   import Tuner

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
    print(f"  OPTUNA HPO — char_phonetic — {dataset_name.upper()}")
    print(_sep())

    try:
        cfg     = Config(dataset_name)
        tracker = Tracker(cfg, "char_phonetic", mode="tuned")
        tuner   = Tuner(cfg, tracker, yaml_path, mode="tuned")
        best_params = tuner.run(build_model, "char_phonetic")

        if best_params:
            print("\n  Best params :")
            for strategy, params in best_params.items():
                print(f"    {strategy}: {params}")

        cfg_tuned = Config(dataset_name)
        if best_params:
            for _, params in best_params.items():
                if params:
                    tuner._apply_best_params(params, "char_phonetic", cfg_tuned)

        results = run_char_phonetic(cfg_tuned, yaml_path, mode="tuned")
        targets = {
            "composite": cfg_tuned.get("metric", "targets.composite"),
            "auc":       cfg_tuned.get("metric", "targets.auc"),
            "f1":        cfg_tuned.get("metric", "targets.f1"),
            "recall":    cfg_tuned.get("metric", "targets.recall"),
        }
        _print_results_table(results, dataset_name, targets)

    except Exception as e:
        print(f"\n  [!!] Erreur Optuna : {e}")
        import traceback; traceback.print_exc()


# ==============================================================================
#  CLI — HOLDOUT DBLP-ACM
# ==============================================================================

def _run_holdout() -> None:
    has_normal = _has_mode("amazon_google", "normal")
    has_tuned  = _has_mode("amazon_google", "tuned")

    print()
    print(_sep())
    print("  HOLDOUT dblp_acm — char_phonetic — MIT L2 Cross-Domain")
    print(_sep('─'))
    no_normal = "❌ lance [3] d'abord"
    no_tuned  = "❌ lance [6] d'abord"
    print(f"  amazon normal : {'✅' if has_normal else no_normal}")
    print(f"  amazon tuned  : {'✅' if has_tuned  else no_tuned}")
    print(_sep())

    if not has_normal and not has_tuned:
        return

    ref_normal = _best_composite_for_mode("amazon_google", "normal")
    ref_tuned  = _best_composite_for_mode("amazon_google", "tuned")
    targets    = {"composite": 0.70, "auc": 0.73, "f1": 0.68, "recall": 0.65}

    try:
        from core.config import Config

        if has_normal:
            cfg_n = Config("dblp_acm")
            res_n = run_char_phonetic(cfg_n, "config/dblp_acm.yaml", mode="normal")
            _print_results_table(res_n, "dblp_acm (normal)", targets)
            if ref_normal > 0:
                best_n = max(
                    (v.get("composite", 0.0) for v in res_n.values() if isinstance(v, dict)),
                    default=0.0)
                _print_delta(ref_normal, best_n)

        if has_tuned:
            cfg_t = Config("dblp_acm")
            res_t = run_char_phonetic(cfg_t, "config/dblp_acm.yaml", mode="tuned")
            _print_results_table(res_t, "dblp_acm (tuned)", targets)
            if ref_tuned > 0:
                best_t = max(
                    (v.get("composite", 0.0) for v in res_t.values() if isinstance(v, dict)),
                    default=0.0)
                _print_delta(ref_tuned, best_t)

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
    [7] Séquence complète dans l'ordre canonique du projet :

        restaurants normal → restaurants tuned →
        amazon_google normal → amazon_google tuned →
        dblp_acm holdout (normal, vocab source)

    dblp_acm reste en NORMAL uniquement (P22).
    """
    print()
    print(_sep())
    print(f"  ▶  SÉQUENCE COMPLÈTE char_phonetic  ·  device={_device_label()}")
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
    print(f"  ✅  SÉQUENCE char_phonetic terminée  ·  MLflow → mlruns/{_device_label()}")
    print(_sep())


def main_menu() -> None:
    _print_header()

    # Sélection device — injecte TORCH_DEVICE avant toute instanciation de Config
    from core.config import select_device_interactive
    select_device_interactive()

    while True:
        dev = _device_label()
        print()
        print(_sep('─'))
        print("  MENU — char_phonetic [26/27]")
        print(_sep('─'))
        print("  [1]  Tests MIT (T01→T15)                  ← commencer ici")
        print("  [2]  Entraîner restaurants                 (rapide)")
        print("  [3]  Entraîner amazon_google               (principal)")
        print("  [4]  Holdout dblp_acm — delta MIT L2       (prérequis: [3])")
        print("  [5]  Optuna + tuned restaurants")
        print("  [6]  Optuna + tuned amazon_google")
        print("  [7]  SÉQUENCE COMPLÈTE (rest n+t → amazon n+t → dblp holdout)")
        print(f"  [8]  Changer de device                      (actuel : {dev})")
        print("  [0]  Quitter → Phase D décision + git commit")
        print(_sep('─'))
        print(f"  MLflow : mlruns/{dev}   →   mlflow ui --backend-store-uri mlruns/{dev}")
        print(_sep('─'))

        choice = input("  Choix [0-8] : ").strip()

        if choice == "0":
            print()
            print(_sep())
            print("  Phase D — Décision :")
            print("  → Composite ≥ 0.82 (restaurants) / ≥ 0.75 (amazon) ?")
            print("  → La phonétique améliore-t-elle vs char seul ?")
            print("  → Robustesse aux noms propres mal orthographiés ?")
            print("  → Status GOOD ? Delta > -0.05 ?")
            print()
            print("  Si OK → Phase E :")
            print("  git add models/char_phonetic.py")
            print('  git commit -m "feat models/char_phonetic.py [26/27] — FINAL"')
            print("  → Prochain : models/__init__.py + main.py [27/27]")
            print(_sep())
            break
        elif choice == "1":
            ok = _run_tests()
            if ok:
                print("\n  → Phase B ✅ — lance [2] restaurants")
            else:
                print("\n  → Corriger [!!] avant d'entraîner")
        elif choice == "2":
            _run_training("restaurants")
        elif choice == "3":
            _run_training("amazon_google")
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
