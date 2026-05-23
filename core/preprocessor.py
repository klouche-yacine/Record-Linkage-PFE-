# ==============================================================================
#  Fichier    : core/preprocessor.py
#  Rôle       : Construit le vocabulaire, tokenise les textes,
#               génère les PAD masks, gère le cache des encodings
#               Un seul fichier pour les 3 datasets — paramètres depuis YAML
#  Dépend de  : core/config.py, pandas, torch, tqdm
#  Utilisé par: core/dataset.py, models/*.py, viz/plots.py
#  MIT L1     : Empirical Loss → vocab depuis données réelles df_train
#               text_cleaning → normalisation → vocab propre
#  MIT L2     : PAD=0 mask, UNK=1, BOS=2, EOS=3
#               vocab df_train UNIQUEMENT → zéro data leakage
#               cross-domain → from_cross_dataset() vocab amazon→dblp
#               ngram_range [2,3], max_len -2 si BOS/EOS
#  STATUT     : ✅ COMPLET
# ==============================================================================

import re
import json
import hashlib
import logging
import unicodedata
from pathlib import Path
from collections import Counter
from typing import Optional

import torch
import pandas as pd
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    def tqdm(iterable, **kwargs):
        return iterable

from core.config import Config

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# EXCEPTION CUSTOM
# Cohérente avec ConfigError — message + conseil
# ──────────────────────────────────────────────────────────────────────────────
class PreprocessorError(Exception):
    """
    Levée quand le preprocessor est utilisé incorrectement.
    Cohérente avec ConfigError → message clair + conseil.
    """
    def __init__(self, message: str, hint: str = ""):
        full = f"\n{'═' * 60}\n"
        full += f"  PreprocessorError : {message}\n"
        if hint:
            full += f"  Conseil           : {hint}\n"
        full += f"{'═' * 60}"
        super().__init__(full)


# ──────────────────────────────────────────────────────────────────────────────
# TOKENS SPÉCIAUX
# MIT L2 : PAD=0, UNK=1, BOS=2, EOS=3
# ──────────────────────────────────────────────────────────────────────────────
PAD_IDX = 0
UNK_IDX = 1
BOS_IDX = 2
EOS_IDX = 3
SPECIAL_TOKENS = {PAD_IDX, UNK_IDX, BOS_IDX, EOS_IDX}

SPECIAL_TOKEN2IDX = {
    "<PAD>": PAD_IDX,
    "<UNK>": UNK_IDX,
    "<BOS>": BOS_IDX,
    "<EOS>": EOS_IDX,
}


# ──────────────────────────────────────────────────────────────────────────────
# CLASSE PREPROCESSOR
# ──────────────────────────────────────────────────────────────────────────────
class Preprocessor:
    """
    Construit le vocabulaire et tokenise les textes pour les 3 datasets.
    Paramètres lus depuis YAML via Config → un seul fichier pour tout.

    Usage standard :
        prep = Preprocessor(cfg, vocab_type="char")
        prep.build_vocab(df_train)
        prep.save_vocab()
        ids, mask = prep.encode("pizza hut los angeles")

    Usage cross-dataset (dblp_acm) :
        prep = Preprocessor.from_cross_dataset(cfg_dblp, vocab_type="char")
        ids, mask = prep.encode("record linkage neural network")
    """

    def __init__(
        self,
        cfg: Config,
        vocab_type: str = "char",
        use_bos_eos: bool = False
    ):
        """
        Parameters
        ----------
        cfg          : Config   Instance Config chargée
        vocab_type   : str      "char" | "ngram"
        use_bos_eos  : bool     True uniquement pour char_transformer
                                MIT L2 : BOS=2, EOS=3
        """
        if vocab_type not in ("char", "ngram"):
            raise PreprocessorError(
                f"vocab_type='{vocab_type}' invalide",
                hint="Valeurs valides : 'char' | 'ngram'"
            )

        self.cfg          = cfg
        self.vocab_type   = vocab_type
        self.use_bos_eos  = use_bos_eos

        # Vocab — initialisé avec tokens spéciaux
        self.token2idx: dict = dict(SPECIAL_TOKEN2IDX)
        self.idx2token: dict = {v: k for k, v in SPECIAL_TOKEN2IDX.items()}
        self._vocab_freq: dict = {}
        self._vocab_built: bool = False

        # Paramètres depuis YAML — section "preprocessor" (pas "preprocessing")
        self._max_len_base = cfg.get(
            "preprocessor", f"max_len_{vocab_type}"
        )
        self._vocab_size_target = cfg.get(
            "preprocessor", f"{vocab_type}_vocab_size"
        )
        self._ngram_range = tuple(
            cfg.get("preprocessor", "ngram_range", default=[2, 3])
        )
        self._columns = cfg.get("dataset", "columns.text", default=[])

        # Cleaning flags — dataset-spécifiques (MIT L1 : nettoyage adapté au contenu)
        self._normalize_phone  = cfg.get("preprocessor", "cleaning.normalize_phone",  default=False)
        self._strip_html       = cfg.get("preprocessor", "cleaning.strip_html",       default=False)
        self._min_token_length = cfg.get("preprocessor", "cleaning.min_token_length", default=1)

        # Cache
        self._cache_enabled = cfg.get(
            "preprocessor", "cache.enabled", default=True
        )
        self._clear_on_vocab_change = cfg.get(
            "preprocessor", "cache.clear_on_vocab_change", default=True
        )

        # clear_on_start → reset cache au démarrage si activé
        if cfg.get("preprocessor", "cache.clear_on_start", default=False):
            self._clear_cache()
            logger.info(
                f"[{cfg.dataset_name}] Cache vidé (clear_on_start=True)"
            )

    # ──────────────────────────────────────────────────────────────────────────
    # PROPRIÉTÉS
    # ──────────────────────────────────────────────────────────────────────────
    @property
    def vocab_size(self) -> int:
        """Taille réelle du vocabulaire incluant tokens spéciaux."""
        return len(self.token2idx)

    @property
    def max_len(self) -> int:
        """
        Longueur max des séquences.
        MIT L2 : -2 si use_bos_eos → réserve place BOS + EOS
        """
        if self.use_bos_eos:
            return self._max_len_base - 2
        return self._max_len_base

    @property
    def vocab_freq(self) -> dict:
        """
        Fréquences des tokens dans df_train.
        Utilisé par tracker.py pour MLflow logging.
        """
        return self._vocab_freq

    # ──────────────────────────────────────────────────────────────────────────
    # MÉTHODES PRIVÉES
    # ──────────────────────────────────────────────────────────────────────────
    def _clean_text(self, text) -> str:
        """
        Normalise un texte selon les flags dataset-spécifiques du YAML.
        MIT L1 : lowercase + NFC + ponctuation + cleaning flags par dataset
        Garde chiffres → "32GB" crucial pour amazon_google
        [FIX-B6] NFC Unicode → é/ñ/ü traités uniformément
        """
        if text is None:
            return ""
        text = str(text)

        # MIT L1 : NFC avant tout — évite fragmentation vocab char/ngram
        text = unicodedata.normalize("NFC", text)

        # Option : strip_html (amazon_google — descriptions peuvent avoir des balises)
        if self._strip_html:
            text = re.sub(r'<[^>]+>', ' ', text)

        text = text.lower().strip()

        # Option : normalize_phone (restaurants — "(800) 555-1234" → "8005551234")
        if self._normalize_phone:
            text = re.sub(r'[\(\)\-\.\s]', '', text)

        # Ponctuation → espace (garde lettres + chiffres + espace)
        text = re.sub(r'[^\w\s]', ' ', text)

        # Option : min_token_length — filtre tokens trop courts (bruit)
        if self._min_token_length > 1:
            tokens = text.split()
            text = ' '.join(t for t in tokens if len(t) >= self._min_token_length)
        else:
            text = re.sub(r'\s+', ' ', text).strip()

        return text.strip()

    def _concat_columns(self, row) -> str:
        """
        Concatène les colonnes texte d'une ligne.
        Gère None et valeurs vides proprement.
        restaurants  → [name, address, city, phone, category]
        amazon_google→ [name, description, manufacturer, price]
        dblp_acm     → [title, authors, venue, year]
        """
        parts = []
        for col in self._columns:
            val = row.get(col, "") if isinstance(row, dict) else getattr(row, col, "")
            cleaned = self._clean_text(val)
            if cleaned:
                parts.append(cleaned)
        return " ".join(parts)

    def _texts_from_df(self, df: pd.DataFrame) -> list:
        """
        Extrait et concatène les colonnes texte d'un DataFrame.
        Vectorisé → rapide sur grands datasets.
        Utilisé par dataset.py :
            texts = prep._texts_from_df(df)
            ids, masks = prep.encode_batch(texts)
        """
        existing_cols = [c for c in self._columns if c in df.columns]
        if not existing_cols:
            logger.warning(
                f"[{self.cfg.dataset_name}] Aucune colonne texte trouvée "
                f"dans le DataFrame. Colonnes attendues : {self._columns}"
            )
            return [""] * len(df)

        return (
            df[existing_cols]
            .fillna("")
            .apply(
                lambda row: " ".join(
                    v for v in (
                        self._clean_text(str(cell))
                        for cell in row
                    ) if v
                ),
                axis=1
            )
            .tolist()
        )

    def _tokenize(self, text: str) -> list:
        """
        Tokenise un texte selon vocab_type.
        char  → chaque caractère = 1 token
        ngram → bigrammes + trigrammes selon ngram_range depuis YAML
        MIT L2 : ngram_range=[2,3] → bi+trigrammes
        """
        if self.vocab_type == "char":
            return list(text)
        else:
            tokens = []
            n_min, n_max = self._ngram_range
            for n in range(n_min, n_max + 1):
                tokens += [
                    text[i:i + n]
                    for i in range(len(text) - n + 1)
                ]
            return tokens

    def _token_to_id(self, token: str) -> int:
        """
        MIT L2 : UNK=1 si token absent du vocab → jamais crash.
        Tokens absents du vocab train → UNK sur val/test.
        """
        return self.token2idx.get(token, UNK_IDX)

    def _cache_path(self, split: str) -> Path:
        """
        Construit le chemin du fichier cache.
        results/restaurants/cache/train_char_ids.pt
        """
        cache_dir = self.cfg.get_cache_dir()
        return cache_dir / f"{split}_{self.vocab_type}_ids.pt"

    def _vocab_path(self) -> Path:
        """
        Chemin du fichier vocab JSON.
        results/restaurants/cache/vocab_char.json
        """
        return self.cfg.get_cache_dir() / f"vocab_{self.vocab_type}.json"

    def _vocab_hash(self) -> str:
        """
        Hash du vocab actuel pour détecter changements.
        MIT L2 : cache invalide si vocab change → rebuild automatique

        [S8-fix] hashlib.md5 et NON hash() natif : hash() randomise les strings
        par processus (PYTHONHASHSEED) → le cache .pt serait invalidé à chaque
        run. md5 est déterministe — cohérent avec dataset._pairs_hash().
        """
        payload = str(sorted(self.token2idx.items())).encode("utf-8")
        return hashlib.md5(payload).hexdigest()

    def _clear_cache(self) -> None:
        """
        Supprime tous les fichiers cache (.pt + .json vocab).
        Appelé si clear_on_start=True ou vocab changé.
        """
        cache_dir = self.cfg.get_cache_dir()
        if cache_dir.exists():
            removed = 0
            for f in list(cache_dir.glob("*.pt")) + list(cache_dir.glob("vocab_*.json")):
                f.unlink()
                removed += 1
            if removed:
                logger.info(
                    f"[{self.cfg.dataset_name}] Cache vidé : "
                    f"{removed} fichier(s) supprimé(s)"
                )

    # ──────────────────────────────────────────────────────────────────────────
    # VOCAB
    # MIT L2 : vocab construit UNIQUEMENT sur df_train → zéro leakage
    # ──────────────────────────────────────────────────────────────────────────
    def build_vocab(self, df_train: pd.DataFrame) -> None:
        """
        Construit le vocabulaire depuis df_train UNIQUEMENT.
        MIT L2 : règle absolue → zéro data leakage
                 val/test → tokens inconnus → UNK=1

        Parameters
        ----------
        df_train : pd.DataFrame  Données d'entraînement uniquement
        """
        if df_train is None or len(df_train) == 0:
            logger.warning(
                f"[{self.cfg.dataset_name}] df_train vide → "
                f"vocab minimal (PAD+UNK+BOS+EOS uniquement)"
            )
            self._vocab_built = True
            return

        logger.info(
            f"[{self.cfg.dataset_name}] Construction vocab "
            f"{self.vocab_type} sur {len(df_train)} records..."
        )

        # Extraction textes depuis df_train
        texts = self._texts_from_df(df_train)

        # Comptage fréquences
        counter = Counter()
        for text in texts:
            tokens = self._tokenize(text)
            counter.update(tokens)

        self._vocab_freq = dict(counter)

        # Top N tokens par fréquence
        # Char  → vocab_size ≈ 100 (tous les chars présents)
        # Ngram → top 5000 bigrammes+trigrammes
        # _vocab_size_target = taille TOTALE de l'embedding (= nn.Embedding(vocab_size)
        # côté modèle). Les 4 tokens spéciaux (PAD/UNK/BOS/EOS) occupent les index 0-3,
        # donc on réserve leur place : sinon vocab réel = target + 4 > embedding → IndexError.
        n_special = len(SPECIAL_TOKEN2IDX)
        n_content = (
            max(0, self._vocab_size_target - n_special)
            if self._vocab_size_target is not None
            else None
        )
        top_tokens = [
            token for token, _ in counter.most_common(n_content)
        ]

        # Construction token2idx + idx2token
        # Index 0-3 réservés aux tokens spéciaux
        start_idx = len(SPECIAL_TOKEN2IDX)  # = 4
        for i, token in enumerate(top_tokens):
            idx = start_idx + i
            self.token2idx[token] = idx
            self.idx2token[idx]   = token

        self._vocab_built = True

        logger.info(
            f"[{self.cfg.dataset_name}] Vocab {self.vocab_type} construit : "
            f"{self.vocab_size} tokens "
            f"(target={self._vocab_size_target})"
        )

    def save_vocab(self) -> None:
        """
        Sauvegarde le vocab dans results/<dataset>/cache/vocab_<type>.json
        Utilisé par from_cross_dataset() pour charger vocab amazon→dblp
        """
        if not self._vocab_built:
            raise PreprocessorError(
                "Vocab non construit → appeler build_vocab() d'abord",
                hint="prep.build_vocab(df_train) avant prep.save_vocab()"
            )

        cache_dir = self.cfg.get_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)

        vocab_path = self._vocab_path()
        data = {
            "token2idx":  self.token2idx,
            "vocab_freq": self._vocab_freq,
            "vocab_type": self.vocab_type,
            "dataset":    self.cfg.dataset_name,
        }
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(
            f"[{self.cfg.dataset_name}] Vocab sauvegardé : {vocab_path}"
        )

    def load_vocab(self, path: Path) -> None:
        """
        Charge un vocab depuis un fichier JSON.
        Reconstruit token2idx + idx2token.

        Parameters
        ----------
        path : Path  Chemin vers vocab_char.json ou vocab_ngram.json
        """
        if not path.exists():
            raise PreprocessorError(
                f"Fichier vocab introuvable : {path}",
                hint="Lancer d'abord le run du dataset source"
            )

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.token2idx  = {k: int(v) for k, v in data["token2idx"].items()}
        self.idx2token  = {int(v): k for k, v in data["token2idx"].items()}
        self._vocab_freq = data.get("vocab_freq", {})
        self._vocab_built = True

        logger.info(
            f"[{self.cfg.dataset_name}] Vocab chargé depuis {path} "
            f"({self.vocab_size} tokens)"
        )

    def decode(self, ids: torch.Tensor) -> list:
        """
        Convertit des indices en tokens (debug + error analysis).
        Filtre PAD, UNK, BOS, EOS → tokens réels uniquement.
        Utilisé par viz/plots.py error_analysis

        Parameters
        ----------
        ids : LongTensor(max_len,)
        """
        return [
            self.idx2token.get(i.item(), "<UNK>")
            for i in ids
            if i.item() not in SPECIAL_TOKENS
        ]

    # ──────────────────────────────────────────────────────────────────────────
    # ENCODING
    # MIT L2 : PAD mask, truncation, BOS/EOS
    # ──────────────────────────────────────────────────────────────────────────
    def encode(self, text: str) -> tuple:
        """
        Encode un texte → (input_ids, pad_mask).
        MIT L2 : PAD mask → 1=vrai token, 0=PAD
                 Truncation à max_len avant padding

        Parameters
        ----------
        text : str  Texte à encoder

        Returns
        -------
        ids  : LongTensor(max_len,)   indices vocab
        mask : LongTensor(max_len,)   1=token, 0=PAD
        """
        if not self._vocab_built:
            raise PreprocessorError(
                "Vocab non construit → appeler build_vocab() d'abord",
                hint="prep.build_vocab(df_train) avant tout encode()"
            )

        text   = self._clean_text(text)
        tokens = self._tokenize(text)
        ids    = [self._token_to_id(t) for t in tokens]

        # Truncation à max_len (sans BOS/EOS)
        ids = ids[:self.max_len]

        # BOS/EOS uniquement pour char_transformer
        # MIT L2 : max_len -2 → place réservée
        if self.use_bos_eos:
            ids = [BOS_IDX] + ids + [EOS_IDX]

        # PAD mask → 1=vrai token, 0=PAD
        mask    = [1] * len(ids)
        pad_len = self._max_len_base - len(ids)
        ids    += [PAD_IDX] * pad_len
        mask   += [PAD_IDX] * pad_len

        return (
            torch.tensor(ids,  dtype=torch.long),
            torch.tensor(mask, dtype=torch.long)
        )

    def encode_batch(
        self,
        texts: list,
        show_progress: bool = False
    ) -> tuple:
        """
        Encode un batch de textes.
        MIT L2 : retourne Tensor(N, max_len) pour ids et masks

        Parameters
        ----------
        texts         : list[str]  Textes à encoder
        show_progress : bool       Affiche tqdm si True

        Returns
        -------
        ids   : LongTensor(N, max_len)
        masks : LongTensor(N, max_len)
        """
        if not texts:
            logger.warning(
                f"[{self.cfg.dataset_name}] encode_batch() appelé "
                f"avec liste vide"
            )
            return (
                torch.zeros(0, self._max_len_base, dtype=torch.long),
                torch.zeros(0, self._max_len_base, dtype=torch.long)
            )

        iterator = tqdm(
            texts,
            desc=f"Encoding {self.vocab_type} "
                 f"[{self.cfg.dataset_name}]",
            leave=False
        ) if show_progress else texts

        results = [self.encode(t) for t in iterator]
        ids   = torch.stack([r[0] for r in results])
        masks = torch.stack([r[1] for r in results])
        return ids, masks

    # ──────────────────────────────────────────────────────────────────────────
    # CACHE
    # MIT L2 : cache encodings → évite re-tokenisation à chaque run
    #          vocab_hash → invalide cache si vocab change
    # ──────────────────────────────────────────────────────────────────────────
    def save_cache(
        self,
        df: pd.DataFrame,
        split: str
    ) -> None:
        """
        Encode df et sauvegarde le cache .pt.
        MIT L2 : vocab_hash → détecte changement vocab → rebuild

        Parameters
        ----------
        df    : pd.DataFrame  Records à encoder
        split : str           "train" | "val" | "test"
        """
        if not self._cache_enabled:
            return

        if not self._vocab_built:
            raise PreprocessorError(
                "Vocab non construit → impossible de sauvegarder le cache",
                hint="prep.build_vocab(df_train) avant save_cache()"
            )

        cache_dir = self.cfg.get_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)

        texts      = self._texts_from_df(df)
        ids, masks = self.encode_batch(texts, show_progress=True)

        data = {
            "ids":        ids,
            "masks":      masks,
            "vocab_hash": self._vocab_hash(),
            "split":      split,
            "n_records":  len(df),
        }

        path = self._cache_path(split)
        torch.save(data, path)
        logger.info(
            f"[{self.cfg.dataset_name}] Cache {split} sauvegardé : "
            f"{path} ({len(df)} records)"
        )

    def load_cache(self, split: str) -> Optional[dict]:
        """
        Charge le cache .pt si valide.
        MIT L2 : vérifie vocab_hash → invalide si vocab changé

        Parameters
        ----------
        split : str  "train" | "val" | "test"

        Returns
        -------
        dict avec "ids" et "masks" si cache valide
        None si cache absent ou invalidé
        """
        if not self._cache_enabled:
            return None

        path = self._cache_path(split)
        if not path.exists():
            logger.info(
                f"[{self.cfg.dataset_name}] Cache {split} absent → "
                f"sera construit"
            )
            return None

        data = torch.load(path, weights_only=False)
        # weights_only=False → cache contient dict + metadata
        # pas seulement des tenseurs → obligatoire

        # Vérification vocab_hash
        if self._clear_on_vocab_change:
            saved_hash   = data.get("vocab_hash")
            current_hash = self._vocab_hash()
            if saved_hash != current_hash:
                logger.warning(
                    f"[{self.cfg.dataset_name}] Cache {split} invalidé "
                    f"(vocab changé) → rebuild"
                )
                path.unlink()
                return None

        logger.info(
            f"[{self.cfg.dataset_name}] Cache {split} chargé : "
            f"{data['n_records']} records"
        )
        return data

    # ──────────────────────────────────────────────────────────────────────────
    # FACTORY — CROSS DATASET
    # MIT L2 : dblp_acm → vocab chargé depuis amazon_google
    #          généralisation cross-domain → argument jury
    # ──────────────────────────────────────────────────────────────────────────
    @classmethod
    def from_cross_dataset(
        cls,
        cfg: Config,
        vocab_type: str = "char",
        use_bos_eos: bool = False,
        source_vocab_dir: str = None
    ) -> "Preprocessor":
        """
        Crée un Preprocessor avec vocab chargé depuis un autre dataset.
        MIT L2 : dblp_acm → vocab amazon_google
                 mesure généralisation cross-domain → argument jury

        Parameters
        ----------
        cfg          : Config   Config dblp_acm
        vocab_type   : str      "char" | "ngram"
        use_bos_eos  : bool     True uniquement char_transformer

        Returns
        -------
        Preprocessor prêt à encoder avec vocab source
        """
        if not cfg.is_cross_dataset():
            raise PreprocessorError(
                f"dataset '{cfg.dataset_name}' n'est pas cross-dataset",
                hint="from_cross_dataset() uniquement pour dblp_acm"
            )

        cross_info = cfg.get_cross_dataset_info()
        # [S8] source_vocab_dir explicite → holdout multi-source (chaque source
        # a son propre vocab ; encoder dblp avec le mauvais vocab = indices faux)
        source_dir = source_vocab_dir or cross_info.get("source_vocab_dir", "")
        vocab_path = Path(source_dir) / f"vocab_{vocab_type}.json"

        if not vocab_path.exists():
            raise PreprocessorError(
                f"Vocab source introuvable : {vocab_path}",
                hint=(
                    f"Lancer d'abord le run '{cross_info.get('source_dataset')}' "
                    f"→ save_vocab() génère ce fichier"
                )
            )

        prep = cls(cfg, vocab_type=vocab_type, use_bos_eos=use_bos_eos)
        prep.load_vocab(vocab_path)
        prep._vocab_built = True  # vocab chargé → prêt à encoder

        logger.info(
            f"[{cfg.dataset_name}] Cross-dataset vocab chargé depuis "
            f"{vocab_path} ({prep.vocab_size} tokens)"
        )
        return prep

    # ──────────────────────────────────────────────────────────────────────────
    # DEBUG
    # ──────────────────────────────────────────────────────────────────────────
    def __repr__(self) -> str:
        return (
            f"Preprocessor("
            f"dataset='{self.cfg.dataset_name}', "
            f"type='{self.vocab_type}', "
            f"vocab_size={self.vocab_size}, "
            f"max_len={self.max_len}, "
            f"bos_eos={self.use_bos_eos}, "
            f"built={self._vocab_built})"
        )