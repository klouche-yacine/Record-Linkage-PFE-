# ==============================================================================
#  Fichier   : core/dataset.py
#  Rôle      : Charge données brutes, split records, génère paires,
#              encode via Preprocessor, expose DataLoaders PyTorch
#  Dépend de : core/config.py (Config), core/preprocessor.py (Preprocessor)
#  Utilisé   : core/trainer.py  (get_train/val/test_loader, get_stats)
#  MIT L1    : Reproductibilité seed=42, Jaccard similarity,
#              Mini-batch SGD (DataLoader), Empirical data,
#              Label binaire {0,1}, Stabilité numérique (guards)
#  MIT L2    : Zéro data leakage (split records AVANT paires),
#              Généralisation holdout dblp_acm (100% test),
#              PAD mask exposé (char+ngram), Semi-hard sampling,
#              Cross-domain vocab (amazon_google → dblp_acm)
# ------------------------------------------------------------------------------
#  CE QUI SE PASSE DANS CE FICHIER
# ------------------------------------------------------------------------------
#
#  [TRAINER] appelle DatasetLoader(cfg, prep_char, prep_ngram)
#       │
#       ├─ 1. Charge CSV selon dataset_name
#       │       restaurants   → 1 CSV  (cluster label)
#       │       amazon_google → 3 CSV  (Amazon + Google + mapping)
#       │       dblp_acm      → 1 CSV  (holdout total)
#       │
#       ├─ 2. Split RECORDS — StratifiedShuffleSplit seed=42
#       │       70% train / 15% val / 15% test sur RECORDS
#       │       dblp_acm → 100% test (holdout)
#       │       MIT L2 — Zéro leakage : split AVANT génération paires
#       │
#       ├─ 3. Fit vocab sur df_train UNIQUEMENT
#       │       prep_char.build_vocab(df_train)
#       │       prep_ngram.build_vocab(df_train)
#       │       dblp_acm → vocab chargé depuis amazon_google (cross-domain)
#       │       MIT L2 — Zéro leakage : vocab jamais contaminé par val/test
#       │
#       ├─ 4. Encode + cache .pt (ids + masks par split)
#       │       results/<dataset>/cache/train_char_ids.pt ...
#       │       Invalidation automatique via vocab_hash
#       │
#       ├─ 5. Build paires (homogène OU hétérogène)
#       │       Positifs   : même cluster
#       │       Négatifs   : clusters différents × pos_neg_ratio
#       │       Semi-hard  : NON-MATCH même champ (augmentation)
#       │       Dedup      : Jaccard ≥ 0.95 supprimé
#       │       Cache CSV  : train_pairs.csv + pairs_hash.json
#       │       MIT L1 — Jaccard similarity : |A∩B|/|A∪B|
#       │       MIT L2 — Semi-hard : paires difficiles → frontières nettes
#       │
#       ├─ 6. Validate paires — guards anti-crash
#       │       Zéro NaN · label ∈ {0,1} · id_a ≠ id_b
#       │
#       └─ 7. Expose DataLoaders PyTorch
#               get_train_loader(batch_size) → DataLoader | None (holdout)
#               get_val_loader(batch_size)   → DataLoader | None (holdout)
#               get_test_loader(batch_size)  → DataLoader (toujours présent)
#               get_stats()                  → dict 14 clés pour MLflow
#
# ------------------------------------------------------------------------------
#  ÉTAPES RÉALISÉES
# ------------------------------------------------------------------------------
#
#  [✅ E1]  DatasetError(Exception)             — format ═══ cohérent projet
#  [✅ E2]  worker_init_fn(worker_id)           — seed=42+id reproductibilité
#  [✅ E3]  PairDataset(Dataset)                — 11 clés __getitem__ + cache
#  [✅ E4]  PairDataset._get_encoding()         — lookup O(1) .pt ou fallback
#  [✅ E5]  PairDataset.collate_fn()            — strings + tenseurs batchés
#  [✅ E6]  DatasetLoader.__init__()            — pipeline 7 étapes complet
#  [✅ E7]  _load_restaurants()                — 1 CSV + guard colonnes
#  [✅ E8]  _load_amazon_google()              — 3 CSV + _source tag
#  [✅ E9]  _load_dblp_acm()                  — 1 CSV holdout
#  [✅ E10] _split_records()                  — StratifiedShuffleSplit seed=42
#  [✅ E11] _split_records_heterogeneous()    — rng seed=42 par source
#  [✅ E12] _build_pairs_homogeneous()        — pos+neg+semi_hard+dedup
#  [✅ E13] _build_pairs_heterogeneous()      — mapping+cartésien+dedup+cache_idx
#  [✅ E14] _sample_negatives()              — ratio × pos, cluster_a≠cluster_b
#  [✅ E15] _sample_negatives_heterogeneous()— cross-source hors mapping
#  [✅ E16] _add_semi_hard()                 — augmentation NON-MATCH même field
#  [✅ E17] _jaccard_sim()                   — MIT L1 |A∩B|/|A∪B|
#  [✅ E18] _dedup_pairs()                   — Jaccard ≥ 0.95 supprimé
#  [✅ E19] _remove_symmetric_duplicates()   — canonique min/max id
#  [✅ E20] _concat_record_text()            — texte brut pour tfidf.py
#  [✅ E21] _add_cache_indices()             — idx_char/ngram_a/b dans pairs_df
#  [✅ E22] _validate_pairs()               — guards NaN/self-pair/label
#  [✅ E23] _pairs_hash()                   — MD5 config → invalidation cache
#  [✅ E24] _save_pairs_cache()             — pairs_*.csv + pairs_hash.json
#  [✅ E25] _load_pairs_cache()             — hash check avant chargement
#  [✅ E26] _clear_pairs_cache()            — clear_on_start nettoyage complet
#  [✅ E27] _make_loader()                  — generator+worker+drop_last+pin
#  [✅ E28] get_train/val/test_loader()     — None si holdout (train/val)
#  [✅ E29] get_stats()                     — 14 clés pour MLflow tracker
#  [✅ E30] __repr__()                      — debug cohérent projet
#  [✅ E31] 13 tests __main__ T1→T13        — MIT L1+L2 couverts
#
# ------------------------------------------------------------------------------
#  STATUT    : ✅ COMPLET — v1.2
#  Version   : 1.2
#  Créé le   : 06 Mai 2026
#  CORRECTIONS:
#    C7      — UserWarning si preprocessor.text_columns absent du YAML
#    FIX-B1  — Cluster-level split (stratify_by_cluster=True → restaurants)
#    FIX-B2  — _record_id préfixés "a_"/"g_" dans amazon_google (no collision)
#    FIX-B3  — text_columns lu depuis dataset.columns.text (pas preprocessor)
#    FIX-B4  — _dedup_pairs() sur négatifs UNIQUEMENT (positifs jamais dédupliqués)
#    FIX-B5  — _add_cache_indices() positional via enumerate() (pas iterrows() index)
# ==============================================================================

import os
import sys
import json
import hashlib
import random
import logging

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

from pathlib import Path
from typing import Optional, Tuple, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, default_collate
from sklearn.model_selection import StratifiedShuffleSplit

from core.config import Config
from core.preprocessor import Preprocessor

logger = logging.getLogger(__name__)

device = torch.device("cpu")  # MIT L1 — CPU explicite

# ==============================================================================
#  EXCEPTION
# ==============================================================================

class DatasetError(Exception):
    """Erreur dataset — même format que ConfigError / PreprocessorError."""
    def __init__(self, message: str, hint: str = ""):
        sep = "═" * 60
        super().__init__(f"\n{sep}\n❌ DatasetError: {message}\n💡 Conseil: {hint}\n{sep}")


# ==============================================================================
#  WORKER INIT — MIT L1 Reproductibilité
# ==============================================================================

def worker_init_fn(worker_id: int) -> None:
    # MIT L1 — Reproductibilité : seed fixe par worker → résultats identiques
    np.random.seed(42 + worker_id)
    random.seed(42 + worker_id)


# ==============================================================================
#  PAIRDATASET
# ==============================================================================

class PairDataset(Dataset):
    """
    Dataset PyTorch — retourne dict 11 clés par paire.
    Utilise le cache .pt (ids + masks pré-encodés) si disponible,
    sinon encode à la volée via preprocessor.encode().

    MIT L2 — PAD mask : char_mask_a/b + ngram_mask_a/b exposés
    MIT L1 — Mini-batch SGD : compatible DataLoader batch
    """

    def __init__(
        self,
        pairs_df: pd.DataFrame,
        prep_char: Preprocessor,
        prep_ngram: Preprocessor,
        cache_char: Optional[Dict]  = None,
        cache_ngram: Optional[Dict] = None,
    ):
        self._pairs    = pairs_df.reset_index(drop=True)
        self._prep_char  = prep_char
        self._prep_ngram = prep_ngram
        self._cache_char  = cache_char   # {"ids": Tensor(N,128), "masks": Tensor(N,128)}
        self._cache_ngram = cache_ngram  # {"ids": Tensor(N,64),  "masks": Tensor(N,64)}

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, idx: int) -> Dict:
        row = self._pairs.iloc[idx]

        # MIT L2 — PAD mask : lookup cache .pt ou encode à la volée
        char_ids_a, char_mask_a   = self._get_encoding(row, "a", "char")
        char_ids_b, char_mask_b   = self._get_encoding(row, "b", "char")
        ngram_ids_a, ngram_mask_a = self._get_encoding(row, "a", "ngram")
        ngram_ids_b, ngram_mask_b = self._get_encoding(row, "b", "ngram")

        # MIT L1 — Label binaire {0,1}
        label = torch.tensor([float(row["label"])], dtype=torch.float32)

        return {
            "char_ids_a":   char_ids_a,
            "char_mask_a":  char_mask_a,
            "ngram_ids_a":  ngram_ids_a,
            "ngram_mask_a": ngram_mask_a,
            "text_a":       str(row["text_a"]),
            "char_ids_b":   char_ids_b,
            "char_mask_b":  char_mask_b,
            "ngram_ids_b":  ngram_ids_b,
            "ngram_mask_b": ngram_mask_b,
            "text_b":       str(row["text_b"]),
            "label":        label,
        }

    def _get_encoding(
        self, row, side: str, vocab_type: str
    ) -> Tuple[torch.LongTensor, torch.LongTensor]:
        """Lookup cache .pt si dispo, sinon encode à la volée."""
        cache = self._cache_char if vocab_type == "char" else self._cache_ngram
        idx_col = f"idx_{vocab_type}_{side}"

        if cache is not None and idx_col in row.index and not pd.isna(row[idx_col]):
            i = int(row[idx_col])
            return cache["ids"][i], cache["masks"][i]

        # Fallback — encode à la volée
        prep = self._prep_char if vocab_type == "char" else self._prep_ngram
        text = str(row[f"text_{side}"])
        ids, mask = prep.encode(text)
        return ids, mask

    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict:
        """
        collate_fn personnalisé — gère text_a/text_b (strings)
        séparément des tenseurs PyTorch.
        MIT L1 — Mini-batch SGD : batch uniforme pour trainer.py
        """
        texts_a = [item.pop("text_a") for item in batch]
        texts_b = [item.pop("text_b") for item in batch]
        tensors = default_collate(batch)
        tensors["text_a"] = texts_a
        tensors["text_b"] = texts_b
        return tensors


# ==============================================================================
#  DATASETLOADER
# ==============================================================================

class DatasetLoader:
    """
    Chef d'orchestre du pipeline data.

    Étapes internes (dans __init__) :
      1. Charge CSV selon dataset_name
      2. Split records (StratifiedShuffleSplit, seed=42)
      3. Fit vocab preprocessors sur df_train UNIQUEMENT
      4. Encode + sauvegarde cache .pt
      5. Build paires (homogène ou hétérogène)
      6. Valide paires
      7. Construit PairDatasets

    MIT L2 — Zéro leakage : split RECORDS avant build_pairs()
    MIT L2 — Généralisation : dblp_acm 100% holdout
    MIT L1 — Reproductibilité : seed=42 partout
    """

    def __init__(self, cfg: Config, prep_char: Preprocessor, prep_ngram: Preprocessor):
        self._cfg        = cfg
        self._prep_char  = prep_char
        self._prep_ngram = prep_ngram

        # MIT L1 — Reproductibilité seed=42
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        self._cache_enabled     = cfg.get("preprocessor", "cache.enabled", True)
        self._clear_on_start    = cfg.get("preprocessor", "cache.clear_on_start", False)
        # [C-fix B6] clé YAML correcte : "dedup.jaccard_threshold" (pas "dedup.threshold")
        self._dedup_threshold   = cfg.get("dataset", "dedup.jaccard_threshold", 0.95)
        # [C-fix I11] clé "dedup.method" absente du YAML → défaut "jaccard" stable
        self._dedup_method      = cfg.get("dataset", "dedup.method", "jaccard")  # [C1]
        self._pos_neg_ratio     = cfg.get("dataset", "pos_neg_ratio")
        self._semi_hard_cfg     = cfg.get("dataset", "semi_hard_sampling", {})
        # [C-fix B7] num_workers dans section "global" (pas "training_defaults")
        self._num_workers       = cfg.get("global", "num_workers", 4)
        # [FIX-B3] clé YAML correcte : dataset.columns.text (pas preprocessor.text_columns)
        self._text_columns      = cfg.get("dataset", "columns.text", [])
        if not self._text_columns:
            import warnings
            warnings.warn(
                f"[DatasetLoader] 'dataset.columns.text' absent du YAML "
                f"→ fallback sur toutes les colonnes non-internes. "
                f"Vérifier {cfg.dataset_name}.yaml",
                UserWarning,
                stacklevel=2,
            )

        # Compteurs pour get_stats()
        self._n_train_pairs  = 0
        self._n_val_pairs    = 0
        self._n_test_pairs   = 0
        self._n_semi_hard    = 0
        self._n_dedup_removed = 0
        self._n_train_records = 0
        self._n_val_records   = 0
        self._n_test_records  = 0

        # [C4] clear_on_start → vide pairs_*.csv aussi
        if self._clear_on_start:
            self._clear_pairs_cache()

        # Étape 1 — Chargement
        dataset_name = cfg.dataset_name
        if dataset_name == "restaurants":
            self._df              = self._load_restaurants()
            self._heterogeneous   = False
        elif dataset_name == "amazon_google":
            self._df_amazon, self._df_google, self._df_mapping = self._load_amazon_google()
            self._heterogeneous   = True
        elif dataset_name == "dblp_acm":
            self._df              = self._load_dblp_acm()
            self._heterogeneous   = False
        else:
            raise DatasetError(
                f"Dataset inconnu : {dataset_name}",
                hint="Valeurs valides : restaurants | amazon_google | dblp_acm"
            )

        # Étape 2 — Split records
        if self._heterogeneous:
            splits = self._split_records_heterogeneous(self._df_amazon, self._df_google)
            (self._df_amazon_train, self._df_amazon_val, self._df_amazon_test,
             self._df_google_train, self._df_google_val, self._df_google_test) = splits
            df_train_for_vocab = pd.concat([self._df_amazon_train, self._df_google_train])
        else:
            self._df_train, self._df_val, self._df_test = self._split_records(self._df)
            df_train_for_vocab = self._df_train

        self._n_train_records = len(df_train_for_vocab)
        if not cfg.is_holdout():
            self._n_val_records  = len(self._df_val) if not self._heterogeneous else len(self._df_amazon_val) + len(self._df_google_val)
        self._n_test_records = len(self._df_test) if not self._heterogeneous else len(self._df_amazon_test) + len(self._df_google_test)

        # Étape 3 — Fit vocab (MIT L2 — Zéro leakage : df_train UNIQUEMENT)
        if cfg.is_cross_dataset():
            # dblp_acm : vocab depuis amazon_google
            # from_cross_dataset() déjà appelé à l'extérieur par le caller
            pass
        else:
            if not cfg.is_holdout():
                self._prep_char.build_vocab(df_train_for_vocab)
                self._prep_ngram.build_vocab(df_train_for_vocab)
                self._prep_char.save_vocab()
                self._prep_ngram.save_vocab()

        # Étape 4 — Encode + cache .pt
        self._cache_char_train  = None
        self._cache_char_val    = None
        self._cache_char_test   = None
        self._cache_ngram_train = None
        self._cache_ngram_val   = None
        self._cache_ngram_test  = None

        if self._cache_enabled:
            df_for_cache = {
                "train": df_train_for_vocab if not cfg.is_holdout() else None,
                "val":   (self._df_val if not self._heterogeneous else pd.concat([self._df_amazon_val, self._df_google_val])) if not cfg.is_holdout() else None,
                "test":  self._df_test if not self._heterogeneous else pd.concat([self._df_amazon_test, self._df_google_test]),
            }
            for split, df_split in df_for_cache.items():
                if df_split is None:
                    continue
                for prep, key in [(self._prep_char, f"cache_char_{split}"),
                                   (self._prep_ngram, f"cache_ngram_{split}")]:
                    cached = prep.load_cache(split)
                    if cached is None:
                        prep.save_cache(df_split, split)
                        cached = prep.load_cache(split)
                    setattr(self, f"_{key}", cached)

        # Étape 5 — Build paires
        self._pairs_train = None
        self._pairs_val   = None
        self._pairs_test  = None

        if not cfg.is_holdout():
            self._pairs_train = self._get_or_build_pairs("train")
            self._pairs_val   = self._get_or_build_pairs("val")
        self._pairs_test  = self._get_or_build_pairs("test")

        # Étape 6 — Validate
        if self._pairs_train is not None:
            self._validate_pairs(self._pairs_train, "train")
            self._validate_pairs(self._pairs_val,   "val")
        self._validate_pairs(self._pairs_test, "test")

        # Étape 7 — PairDatasets
        self._dataset_train = None
        self._dataset_val   = None

        if self._pairs_train is not None:
            self._dataset_train = PairDataset(
                self._pairs_train, prep_char, prep_ngram,
                self._cache_char_train, self._cache_ngram_train
            )
            self._dataset_val = PairDataset(
                self._pairs_val, prep_char, prep_ngram,
                self._cache_char_val, self._cache_ngram_val
            )
        self._dataset_test = PairDataset(
            self._pairs_test, prep_char, prep_ngram,
            self._cache_char_test, self._cache_ngram_test
        )

        self._n_train_pairs = len(self._pairs_train) if self._pairs_train is not None else 0
        self._n_val_pairs   = len(self._pairs_val)   if self._pairs_val   is not None else 0
        self._n_test_pairs  = len(self._pairs_test)

    # ==========================================================================
    #  CHARGEMENT CSV
    # ==========================================================================

    def _load_restaurants(self) -> pd.DataFrame:
        """1 CSV — colonnes [name, address, city, phone, category] + cluster."""
        path = Path("data") / "restaurants" / "restaurants.csv"
        if not path.exists():
            raise DatasetError(
                f"Fichier introuvable : {path}",
                hint="Vérifier data/restaurants/restaurants.csv"
            )
        df = pd.read_csv(path, dtype=str).fillna("")
        required = ["cluster"]
        for col in required:
            if col not in df.columns:
                raise DatasetError(
                    f"Colonne manquante : {col}",
                    hint=f"Colonnes disponibles : {list(df.columns)}"
                )
        df["_record_id"] = df.index.astype(str)
        logger.info(f"[restaurants] {len(df)} records chargés")
        return df

    def _load_amazon_google(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """3 CSV — Amazon + Google + mapping. Inner join pour éviter NaN. [C6]"""
        base = Path("data") / "amazon_google"
        paths = {
            "amazon":  base / "Amazon.csv",
            "google":  base / "GoogleProducts.csv",
            "mapping": base / "Amzon_GoogleProducts_perfectMapping.csv",
        }
        for name, p in paths.items():
            if not p.exists():
                raise DatasetError(
                    f"Fichier introuvable : {p}",
                    hint=f"Vérifier data/amazon_google/{p.name}"
                )

        df_amazon  = pd.read_csv(paths["amazon"],  dtype=str).fillna("")
        df_google  = pd.read_csv(paths["google"],  dtype=str).fillna("")
        df_mapping = pd.read_csv(paths["mapping"], dtype=str).fillna("")

        # [FIX-B2] _record_id UNIQUE par source → évite collision "0","1"...
        # amazon: "a_<id>", google: "g_<id>" — jamais de chevauchement
        id_col_a = "id" if "id" in df_amazon.columns else df_amazon.columns[0]
        id_col_g = "id" if "id" in df_google.columns else df_google.columns[0]
        df_amazon["_record_id"] = "a_" + df_amazon[id_col_a].astype(str)
        df_google["_record_id"] = "g_" + df_google[id_col_g].astype(str)
        df_amazon["_source"]    = "amazon"
        df_google["_source"]    = "google"

        logger.info(f"[amazon_google] amazon={len(df_amazon)} google={len(df_google)} mapping={len(df_mapping)}")
        return df_amazon, df_google, df_mapping

    def _load_dblp_acm(self) -> pd.DataFrame:
        """1 CSV — colonnes [title, authors, venue, year] + cluster."""
        path = Path("data") / "dblp_acm" / "dataset.csv"
        if not path.exists():
            raise DatasetError(
                f"Fichier introuvable : {path}",
                hint="Vérifier data/dblp_acm/dataset.csv"
            )
        df = pd.read_csv(path, dtype=str).fillna("")
        df["_record_id"] = df.index.astype(str)
        logger.info(f"[dblp_acm] {len(df)} records chargés")
        return df

    # ==========================================================================
    #  SPLIT RECORDS — MIT L2 Zéro leakage
    # ==========================================================================

    def _split_records(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split sur les records (ou clusters si stratify_by_cluster=True).
        MIT L2 — Zéro data leakage : split AVANT build_pairs()
        MIT L1 — Reproductibilité : seed=42

        [FIX-B1] stratify_by_cluster=True (restaurants) → split au niveau CLUSTER
        → toutes les paires d'un cluster restent dans le même split
        → élimine la perte de ~51% des paires due au split record-level
        """
        train_ratio = self._cfg.get("dataset", "split.train", 0.70)
        val_ratio   = self._cfg.get("dataset", "split.val",   0.15)

        # dblp_acm holdout → 100% test
        if self._cfg.is_holdout():
            return pd.DataFrame(), pd.DataFrame(), df.copy()

        cluster_col          = "cluster" if "cluster" in df.columns else df.columns[-1]
        stratify_by_cluster  = self._cfg.get("dataset", "stratify_by_cluster", False)

        if stratify_by_cluster and cluster_col in df.columns:
            # [FIX-B1] Split au niveau CLUSTER → zéro paire perdue entre splits
            unique_clusters = df[cluster_col].unique()
            rng = np.random.default_rng(self._cfg.seed)
            perm = rng.permutation(len(unique_clusters))

            # [ROBUST-B] k-fold cluster-level : rotation des clusters par fold.
            # Justification : restaurants n'a que 112 paires positives au total
            # (clusters de taille 2) → 16 positifs en test sur un split unique.
            # K-fold réutilise les 112 paires comme test exactement 1 fois chacune
            # → estimation composite stable (moyenne±écart-type sur K folds).
            # fold k : test = bloc k | val = bloc (k+1)%K | train = le reste.
            cv_fold = getattr(self._cfg, "cv_fold_idx", None)
            cv_K    = getattr(self._cfg, "cv_n_folds", None)
            if cv_fold is not None and cv_K and cv_K >= 2:
                folds = np.array_split(perm, cv_K)
                test_block = folds[cv_fold % cv_K]
                val_block  = folds[(cv_fold + 1) % cv_K]
                used = set(test_block.tolist()) | set(val_block.tolist())
                train_block = np.array([p for p in perm if p not in used], dtype=int)
                test_clusters  = set(unique_clusters[test_block])
                val_clusters   = set(unique_clusters[val_block])
                train_clusters = set(unique_clusters[train_block])
            else:
                n_train = int(len(unique_clusters) * train_ratio)
                n_val   = int(len(unique_clusters) * val_ratio)
                train_clusters = set(unique_clusters[perm[:n_train]])
                val_clusters   = set(unique_clusters[perm[n_train:n_train + n_val]])
                test_clusters  = set(unique_clusters[perm[n_train + n_val:]])

            df_train = df[df[cluster_col].isin(train_clusters)].reset_index(drop=True)
            df_val   = df[df[cluster_col].isin(val_clusters)].reset_index(drop=True)
            df_test  = df[df[cluster_col].isin(test_clusters)].reset_index(drop=True)

            tag = f"cv fold {cv_fold}/{cv_K}" if cv_fold is not None and cv_K else "FIX-B1"
            logger.info(
                f"[{tag}] Cluster-level split : "
                f"train={len(df_train)} ({len(train_clusters)} clusters) | "
                f"val={len(df_val)} ({len(val_clusters)} clusters) | "
                f"test={len(df_test)} ({len(test_clusters)} clusters)"
            )
            return df_train, df_val, df_test

        # Sinon : record-level split (hétérogène / dblp_acm)
        clusters    = df[cluster_col].values

        # StratifiedShuffleSplit train vs rest
        # Fallback simple shuffle si clusters singletons
        try:
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(1 - train_ratio), random_state=self._cfg.seed)
            train_idx, rest_idx = next(sss1.split(df, clusters))
        except ValueError:
            # Trop de classes singletons → split simple avec seed
            rng = np.random.default_rng(self._cfg.seed)
            idx = rng.permutation(len(df)).tolist()
            n_train = int(len(df) * train_ratio)
            train_idx = idx[:n_train]
            rest_idx  = idx[n_train:]
            logger.warning(
                f"[{self._cfg.dataset_name}] StratifiedShuffleSplit impossible "
                f"(clusters singletons) → shuffle simple seed={self._cfg.seed}"
            )

        df_train = df.iloc[train_idx].reset_index(drop=True)
        df_rest  = df.iloc[rest_idx].reset_index(drop=True)

        # Split rest → val / test
        val_size_from_rest = val_ratio / (1 - train_ratio)
        clusters_rest = df_rest[cluster_col].values

        try:
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=(1 - val_size_from_rest), random_state=self._cfg.seed)
            val_idx, test_idx = next(sss2.split(df_rest, clusters_rest))
        except ValueError:
            # Trop peu de classes pour stratifier → split simple
            n_val = int(len(df_rest) * val_size_from_rest)
            val_idx  = list(range(n_val))
            test_idx = list(range(n_val, len(df_rest)))

        df_val  = df_rest.iloc[val_idx].reset_index(drop=True)
        df_test = df_rest.iloc[test_idx].reset_index(drop=True)

        logger.info(f"Split records : train={len(df_train)} val={len(df_val)} test={len(df_test)}")
        return df_train, df_val, df_test

    def _split_records_heterogeneous(
        self, df_amazon: pd.DataFrame, df_google: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split records amazon_google. Deux stratégies (dataset.split.heterogeneous_strategy) :

          "mapping_level" (défaut) [ROBUST-C] :
              Split sur les PAIRES APPARIÉES (mapping), pas sur chaque source.
              Problème de l'ancien split : une paire appariée ne survit en test que
              si SES DEUX records tombent dans la tranche 15% → 0.15×0.15 ≈ 2.25%
              → ~29 positifs test sur 1300 mappings. Test famélique.
              Solution : on regroupe les records appariés en COMPOSANTES CONNEXES
              (graphe biparti amazon↔google), on affecte chaque composante entière
              à un split (70/15/15 sur le nombre d'arêtes=positifs). Un record
              apparié ne peut donc jamais chevaucher deux splits → zéro leakage,
              et le test récupère ~195 positifs (×7).
              Les records NON appariés (négatifs uniquement) sont répartis 70/15/15.

          "per_source" (legacy) :
              Split indépendant 70/15/15 par source. [C5]

        MIT L2 — Zéro leakage : aucun record apparié partagé entre splits.
        """
        train_r = self._cfg.get("dataset", "split.train", 0.70)
        val_r   = self._cfg.get("dataset", "split.val",   0.15)
        strategy = self._cfg.get("dataset", "split.heterogeneous_strategy", "mapping_level")
        rng = np.random.default_rng(self._cfg.seed)

        # ── Legacy : split indépendant par source ──
        if strategy == "per_source":
            def _simple_split(df):
                n   = len(df)
                idx = rng.permutation(n).tolist()
                n_train = int(n * train_r)
                n_val   = int(n * val_r)
                return (df.iloc[idx[:n_train]].reset_index(drop=True),
                        df.iloc[idx[n_train:n_train+n_val]].reset_index(drop=True),
                        df.iloc[idx[n_train+n_val:]].reset_index(drop=True))
            a_tr, a_val, a_te = _simple_split(df_amazon)
            g_tr, g_val, g_te = _simple_split(df_google)
            logger.info(f"[het-split:per_source] amazon={len(df_amazon)} google={len(df_google)}")
            return a_tr, a_val, a_te, g_tr, g_val, g_te

        # ── [ROBUST-C] mapping_level : composantes connexes ──
        map_df   = self._df_mapping
        id_col_a = "idAmazon"     if "idAmazon"     in map_df.columns else map_df.columns[0]
        id_col_g = "idGoogle"     if "idGoogle"     in map_df.columns else map_df.columns[1]
        a_idcol  = "id" if "id" in df_amazon.columns else df_amazon.columns[0]
        g_idcol  = "id" if "id" in df_google.columns else df_google.columns[0]

        # Union-Find sur les nœuds "a:<id>" / "g:<id>"
        parent: Dict[str, str] = {}
        def _find(x: str) -> str:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def _union(x: str, y: str) -> None:
            rx, ry = _find(x), _find(y)
            if rx != ry:
                parent[rx] = ry

        edges: List[Tuple[str, str]] = []
        for _, r in map_df.iterrows():
            na, ng = "a:" + str(r[id_col_a]), "g:" + str(r[id_col_g])
            _union(na, ng)
            edges.append((na, ng))

        from collections import defaultdict
        comp_edges: Dict[str, list] = defaultdict(list)
        for e in edges:
            comp_edges[_find(e[0])].append(e)

        comps = list(comp_edges.keys())
        perm  = rng.permutation(len(comps))
        total = len(edges)
        n_tr, n_va = int(total * train_r), int(total * val_r)

        node_split: Dict[str, str] = {}
        acc = 0
        for ci in perm:
            c = comps[ci]
            s = "train" if acc < n_tr else ("val" if acc < n_tr + n_va else "test")
            for (na, ng) in comp_edges[c]:
                node_split[na] = s
                node_split[ng] = s
            acc += len(comp_edges[c])

        def _split_df(df: pd.DataFrame, idcol: str, prefix: str):
            buckets = {"train": [], "val": [], "test": []}
            unmatched = []
            for i, idval in enumerate(df[idcol].astype(str).values):
                s = node_split.get(f"{prefix}:{idval}")
                (buckets[s] if s is not None else unmatched).append(i)
            # Records non appariés (négatifs only) → répartis 70/15/15
            up = rng.permutation(unmatched)
            nu, nt, nv = len(up), int(len(up) * train_r), int(len(up) * val_r)
            buckets["train"] += list(up[:nt])
            buckets["val"]   += list(up[nt:nt + nv])
            buckets["test"]  += list(up[nt + nv:])
            return (df.iloc[buckets["train"]].reset_index(drop=True),
                    df.iloc[buckets["val"]].reset_index(drop=True),
                    df.iloc[buckets["test"]].reset_index(drop=True))

        a_tr, a_val, a_te = _split_df(df_amazon, a_idcol, "a")
        g_tr, g_val, g_te = _split_df(df_google, g_idcol, "g")
        logger.info(
            f"[het-split:mapping_level] {len(comps)} composantes, {total} mappings → "
            f"edges train/val/test ≈ {n_tr}/{n_va}/{total - n_tr - n_va} | "
            f"amazon {len(a_tr)}/{len(a_val)}/{len(a_te)} google {len(g_tr)}/{len(g_val)}/{len(g_te)}"
        )
        return a_tr, a_val, a_te, g_tr, g_val, g_te

    # ==========================================================================
    #  BUILD PAIRES
    # ==========================================================================

    def _get_or_build_pairs(self, split: str) -> pd.DataFrame:
        """Charge depuis cache ou reconstruit les paires."""
        cached = self._load_pairs_cache(split)
        if cached is not None:
            return cached

        if self._heterogeneous:
            pairs = self._build_pairs_heterogeneous(split)
        else:
            df_split = {"train": self._df_train, "val": self._df_val, "test": self._df_test}.get(split)
            if df_split is None or len(df_split) == 0:
                return pd.DataFrame(columns=["id_a","id_b","label","text_a","text_b"])
            pairs = self._build_pairs_homogeneous(df_split, split)

        self._save_pairs_cache(pairs, split)
        return pairs

    def _build_pairs_homogeneous(self, df: pd.DataFrame, split: str) -> pd.DataFrame:
        """
        Paires depuis un seul CSV avec colonne cluster.
        MATCH  = même cluster
        NON-MATCH = clusters différents, samplés selon pos_neg_ratio
        MIT L2 — Zéro leakage : df déjà splitté avant appel
        """
        cluster_col = "cluster" if "cluster" in df.columns else df.columns[-1]
        groups      = df.groupby(cluster_col)

        pos_rows = []
        for cluster_id, group in groups:
            recs = group.reset_index(drop=True)
            if len(recs) < 2:
                # MIT L1 — cluster singleton → skip silencieux
                logger.debug(f"Cluster {cluster_id} singleton → ignoré")
                continue
            for i in range(len(recs)):
                for j in range(i + 1, len(recs)):
                    ra, rb = recs.iloc[i], recs.iloc[j]
                    pos_rows.append({
                        "id_a":   str(ra["_record_id"]),
                        "id_b":   str(rb["_record_id"]),
                        "label":  1,
                        "text_a": self._concat_record_text(ra),
                        "text_b": self._concat_record_text(rb),
                    })

        if not pos_rows:
            raise DatasetError(
                f"Aucune paire positive générée pour split={split}",
                hint="Vérifier colonne cluster et que len(split) > 1"
            )

        df_pos = pd.DataFrame(pos_rows)

        # Semi-hard sampling (augmentation)
        if self._semi_hard_cfg.get("enabled", False):
            df_semi, n_semi = self._add_semi_hard(df, df_pos)
            df_pos = pd.concat([df_pos, df_semi], ignore_index=True)
            self._n_semi_hard += n_semi

        # Négatifs
        df_neg = self._sample_negatives(df_pos, df, cluster_col)

        # Concat + dedup symétrie
        pairs = pd.concat([df_pos, df_neg], ignore_index=True)
        pairs = self._remove_symmetric_duplicates(pairs)

        # Dedup Jaccard [C1]
        n_before = len(pairs)
        pairs    = self._dedup_pairs(pairs)
        self._n_dedup_removed += n_before - len(pairs)

        # Index cache .pt [C7]
        pairs = self._add_cache_indices(df, pairs)

        return pairs.reset_index(drop=True)

    def _build_pairs_heterogeneous(self, split: str) -> pd.DataFrame:
        """
        Paires depuis Amazon + Google + mapping.
        MATCH  = directement depuis mapping
        NON-MATCH = produit cartésien hors mapping
        [C6] Filtre mapping par split → zéro leakage paires
        MIT L2 — Zéro leakage : filtre strict par IDs du split
        """
        split_map = {
            "train": (self._df_amazon_train, self._df_google_train),
            "val":   (self._df_amazon_val,   self._df_google_val),
            "test":  (self._df_amazon_test,  self._df_google_test),
        }
        df_a, df_g = split_map[split]

        id_col_a = "idAmazon" if "idAmazon" in self._df_mapping.columns else self._df_mapping.columns[0]
        id_col_g = "idGoogle" if "idGoogle" in self._df_mapping.columns else self._df_mapping.columns[1]

        amazon_ids = set(df_a[id_col_a]) if id_col_a in df_a.columns else set(df_a.iloc[:,0])
        google_ids = set(df_g[id_col_g]) if id_col_g in df_g.columns else set(df_g.iloc[:,0])

        # [C6] CRITIQUE — filtre mapping par IDs du split uniquement
        mapping_split = self._df_mapping[
            self._df_mapping[id_col_a].isin(amazon_ids) &
            self._df_mapping[id_col_g].isin(google_ids)
        ]

        # Merge pour obtenir texte des records
        df_a_indexed = df_a.set_index(id_col_a) if id_col_a in df_a.columns else df_a.set_index(df_a.columns[0])
        df_g_indexed = df_g.set_index(id_col_g) if id_col_g in df_g.columns else df_g.set_index(df_g.columns[0])

        pos_rows = []
        for _, map_row in mapping_split.iterrows():
            ia, ig = map_row[id_col_a], map_row[id_col_g]
            if ia not in df_a_indexed.index or ig not in df_g_indexed.index:
                continue
            ra = df_a_indexed.loc[ia]
            rg = df_g_indexed.loc[ig]
            pos_rows.append({
                # [FIX-B2] id_a/id_b utilisent le préfixe → correspond à _record_id
                "id_a":   "a_" + str(ia),
                "id_b":   "g_" + str(ig),
                "label":  1,
                "text_a": self._concat_record_text(ra),
                "text_b": self._concat_record_text(rg),
            })

        df_pos = pd.DataFrame(pos_rows) if pos_rows else pd.DataFrame(
            columns=["id_a","id_b","label","text_a","text_b"]
        )

        # Négatifs — produit cartésien échantillonné
        df_neg = self._sample_negatives_heterogeneous(df_pos, df_a, df_g, mapping_split, id_col_a, id_col_g)

        pairs = pd.concat([df_pos, df_neg], ignore_index=True)
        pairs = self._remove_symmetric_duplicates(pairs)

        n_before = len(pairs)
        pairs    = self._dedup_pairs(pairs)
        self._n_dedup_removed += n_before - len(pairs)

        # [O2] Index cache .pt — requis pour lookup O(1) dans PairDataset.__getitem__
        df_combined = pd.concat([df_a.reset_index(drop=True), df_g.reset_index(drop=True)])
        pairs = self._add_cache_indices(df_combined, pairs)

        return pairs.reset_index(drop=True)

    def _sample_negatives(
        self, pos_pairs: pd.DataFrame, df: pd.DataFrame, cluster_col: str
    ) -> pd.DataFrame:
        """
        Génère pos_neg_ratio × len(pos_pairs) non-matches.
        Garantit cluster_a ≠ cluster_b.
        MIT L1 — Reproductibilité : seed=42
        """
        if self._pos_neg_ratio is None:
            return pd.DataFrame(columns=["id_a","id_b","label","text_a","text_b"])

        n_neg    = int(len(pos_pairs) * self._pos_neg_ratio)
        records  = df.reset_index(drop=True)
        neg_rows = []
        attempts = 0
        max_attempts = n_neg * 10

        while len(neg_rows) < n_neg and attempts < max_attempts:
            i = random.randint(0, len(records) - 1)
            j = random.randint(0, len(records) - 1)
            ra, rb = records.iloc[i], records.iloc[j]
            if str(ra["_record_id"]) == str(rb["_record_id"]):
                attempts += 1
                continue
            if ra[cluster_col] == rb[cluster_col]:
                attempts += 1
                continue
            neg_rows.append({
                "id_a":   str(ra["_record_id"]),
                "id_b":   str(rb["_record_id"]),
                "label":  0,
                "text_a": self._concat_record_text(ra),
                "text_b": self._concat_record_text(rb),
            })
            attempts += 1

        return pd.DataFrame(neg_rows)

    def _sample_negatives_heterogeneous(
        self, pos_pairs, df_a, df_g, mapping, id_col_a, id_col_g
    ) -> pd.DataFrame:
        """Négatifs pour amazon_google — cross-source hors mapping."""
        if self._pos_neg_ratio is None:
            return pd.DataFrame(columns=["id_a","id_b","label","text_a","text_b"])

        n_neg = int(len(pos_pairs) * self._pos_neg_ratio)
        matched_a = set(mapping[id_col_a])
        matched_g = set(mapping[id_col_g])

        recs_a = df_a.reset_index(drop=True)
        recs_g = df_g.reset_index(drop=True)

        neg_rows = []
        attempts = 0
        max_attempts = n_neg * 10

        id_a_col = id_col_a if id_col_a in recs_a.columns else recs_a.columns[0]
        id_g_col = id_col_g if id_col_g in recs_g.columns else recs_g.columns[0]

        while len(neg_rows) < n_neg and attempts < max_attempts:
            ra = recs_a.iloc[random.randint(0, len(recs_a)-1)]
            rg = recs_g.iloc[random.randint(0, len(recs_g)-1)]
            ia = str(ra[id_a_col])
            ig = str(rg[id_g_col])
            # Vérifier que cette paire n'est pas dans le mapping
            is_match = len(mapping[(mapping[id_col_a]==ia) & (mapping[id_col_g]==ig)]) > 0
            if is_match:
                attempts += 1
                continue
            neg_rows.append({
                # [FIX-B2] id_a/id_b avec préfixe → correspond à _record_id
                "id_a":   "a_" + ia,
                "id_b":   "g_" + ig,
                "label":  0,
                "text_a": self._concat_record_text(ra),
                "text_b": self._concat_record_text(rg),
            })
            attempts += 1

        return pd.DataFrame(neg_rows)

    def _add_semi_hard(
        self, df: pd.DataFrame, pos_pairs: pd.DataFrame
    ) -> Tuple[pd.DataFrame, int]:
        """
        Semi-hard sampling — paires difficiles par field commun.
        Augmentation en PLUS des paires normales (Q8 décision validée).
        MIT L2 — Semi-hard : paires ambiguës → meilleur apprentissage frontières
        """
        field  = self._semi_hard_cfg.get("field", None)
        ratio  = self._semi_hard_cfg.get("ratio", 0.2)  # [C2]

        if not field or field not in df.columns:
            logger.warning(f"Semi-hard field '{field}' absent → skip")
            return pd.DataFrame(columns=pos_pairs.columns), 0

        n_semi    = int(len(pos_pairs) * ratio)
        cluster_col = "cluster" if "cluster" in df.columns else df.columns[-1]
        semi_rows = []

        field_groups = df.groupby(field)
        for field_val, group in field_groups:
            if len(group) < 2:
                continue
            recs = group.reset_index(drop=True)
            for i in range(min(len(recs), 10)):
                for j in range(i+1, min(len(recs), 10)):
                    ra, rb = recs.iloc[i], recs.iloc[j]
                    if ra[cluster_col] == rb[cluster_col]:
                        continue  # skip matches vrais
                    semi_rows.append({
                        "id_a":   str(ra["_record_id"]),
                        "id_b":   str(rb["_record_id"]),
                        "label":  0,
                        "text_a": self._concat_record_text(ra),
                        "text_b": self._concat_record_text(rb),
                    })
                    if len(semi_rows) >= n_semi:
                        break
                if len(semi_rows) >= n_semi:
                    break

        df_semi = pd.DataFrame(semi_rows[:n_semi])
        return df_semi, len(df_semi)

    # ==========================================================================
    #  DEDUP + SIMILARITÉ
    # ==========================================================================

    def _jaccard_sim(self, text_a: str, text_b: str) -> float:
        """
        MIT L1 — Jaccard similarity : |A∩B| / |A∪B|
        Utilisé pour dédupliquer les paires quasi-identiques.
        """
        a = set(str(text_a).lower().split())
        b = set(str(text_b).lower().split())
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def _dedup_pairs(self, pairs: pd.DataFrame) -> pd.DataFrame:
        """
        Supprime paires NÉGATIVES où jaccard(text_a, text_b) ≥ threshold.
        [C1]    method lu depuis YAML (jaccard uniquement pour l'instant).
        [FIX-B4] Les paires POSITIVES ne sont JAMAIS dédupliquées :
                 Pour restaurants, les matches vrais ont du texte très similaire
                 (Jaccard ≥ 0.95) → dedup sur toutes les paires supprimerait les positifs.
        MIT L1 — Empirical similarity : seuil 0.95 sur négatifs uniquement
        """
        if self._dedup_method != "jaccard" or len(pairs) == 0:
            return pairs

        threshold = self._dedup_threshold

        # [FIX-B4] Séparer positifs et négatifs — déduplication sur négatifs UNIQUEMENT
        pos_mask = pairs["label"] == 1
        df_pos   = pairs[pos_mask]
        df_neg   = pairs[~pos_mask]

        if len(df_neg) == 0:
            return pairs

        neg_mask = df_neg.apply(
            lambda r: self._jaccard_sim(str(r["text_a"]), str(r["text_b"])) < threshold,
            axis=1
        )
        df_neg_deduped = df_neg[neg_mask]

        return pd.concat([df_pos, df_neg_deduped], ignore_index=True)

    def _remove_symmetric_duplicates(self, pairs: pd.DataFrame) -> pd.DataFrame:
        """
        Élimine (a,b) et (b,a) doublons — garde une seule direction.
        MIT L1 — Reproductibilité : ordre canonique min/max id
        """
        if len(pairs) == 0:
            return pairs
        pairs = pairs.copy()
        pairs["_key"] = pairs.apply(
            lambda r: (min(str(r["id_a"]), str(r["id_b"])),
                       max(str(r["id_a"]), str(r["id_b"]))),
            axis=1
        )
        pairs = pairs.drop_duplicates("_key").drop(columns=["_key"])
        return pairs.reset_index(drop=True)

    # ==========================================================================
    #  TEXTE BRUT — pour tfidf.py
    # ==========================================================================

    def _concat_record_text(self, row) -> str:
        """
        Concatène les colonnes texte d'un record en string brut.
        Utilisé par tfidf.py (pas de tokenisation neural).
        str(cell) obligatoire → évite crash sur NaN/int/float.
        """
        cols = self._text_columns
        if not cols:
            # Fallback : toutes les colonnes sauf internes
            cols = [c for c in row.index if not c.startswith("_") and c not in ("cluster","label")]
        parts = [str(row[c]) for c in cols if c in row.index and str(row[c]) not in ("", "nan")]
        return " ".join(parts)

    # ==========================================================================
    #  INDEX CACHE .pt — [C7]
    # ==========================================================================

    def _add_cache_indices(self, df: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
        """
        Ajoute idx_char_a/b + idx_ngram_a/b dans pairs_df.
        Permet lookup O(1) dans tenseur cache .pt dans PairDataset.__getitem__.
        [C7]     MIT L2 — PAD mask : index direct dans tenseur pré-encodé
        [FIX-B5] Utilise enumerate() pour index POSITIONNEL (pas l'index DataFrame).
                 Après pd.concat([df_a.reset_index(drop=True), df_g.reset_index(drop=True)]),
                 df.iterrows() renvoie i=0..N_a-1 puis i=0..N_g-1 (doublons).
                 enumerate() donne 0..N_a+N_g-1 (unique).
        """
        # [FIX-B5] enumerate → index positionnel garanti unique
        record_to_idx = {
            str(row["_record_id"]): pos
            for pos, (_, row) in enumerate(df.iterrows())
        }
        pairs = pairs.copy()
        pairs["idx_char_a"]  = pairs["id_a"].map(record_to_idx)
        pairs["idx_char_b"]  = pairs["id_b"].map(record_to_idx)
        pairs["idx_ngram_a"] = pairs["id_a"].map(record_to_idx)
        pairs["idx_ngram_b"] = pairs["id_b"].map(record_to_idx)
        return pairs

    # ==========================================================================
    #  VALIDATION — guards anti-crash
    # ==========================================================================

    def _validate_pairs(self, pairs: pd.DataFrame, split: str) -> None:
        """
        Guards anti-crash avant de construire PairDataset.
        MIT L1 — Stabilité : zéro NaN, label ∈ {0,1}, id_a ≠ id_b
        """
        if pairs is None or len(pairs) == 0:
            raise DatasetError(
                f"Aucune paire générée pour split='{split}'",
                hint="Vérifier pos_neg_ratio, taille du split et colonne cluster"
            )

        required_cols = ["id_a", "id_b", "label", "text_a", "text_b"]
        for col in required_cols:
            if col not in pairs.columns:
                raise DatasetError(
                    f"Colonne manquante dans pairs : {col}",
                    hint=f"Colonnes présentes : {list(pairs.columns)}"
                )

        # MIT L1 — Label binaire {0,1}
        labels_unique = set(pairs["label"].unique())
        if not labels_unique.issubset({0, 1}):
            raise DatasetError(
                f"Labels invalides : {labels_unique}",
                hint="Labels doivent être 0 ou 1 uniquement"
            )

        # Zéro self-pair
        self_pairs = (pairs["id_a"] == pairs["id_b"]).sum()
        if self_pairs > 0:
            raise DatasetError(
                f"{self_pairs} self-pairs détectées (id_a == id_b)",
                hint="Vérifier _sample_negatives() et _build_pairs_*()"
            )

        # Zéro NaN sur colonnes critiques
        for col in ["id_a", "id_b", "label"]:
            n_nan = pairs[col].isnull().sum()
            if n_nan > 0:
                raise DatasetError(
                    f"{n_nan} NaN dans colonne '{col}' (split={split})",
                    hint="Vérifier CSV source et merge mapping"
                )

        logger.info(f"[validate_pairs] split={split} — {len(pairs)} paires OK "
                    f"(pos={pairs['label'].sum()} neg={(pairs['label']==0).sum()})")

    # ==========================================================================
    #  CACHE PAIRES CSV
    # ==========================================================================

    def _pairs_hash(self) -> str:
        """Hash de la config paires → détecte changement → invalide cache."""
        key = json.dumps({
            "pos_neg_ratio":    self._pos_neg_ratio,
            "seed":             self._cfg.seed,
            "dedup_threshold":  self._dedup_threshold,
            "dedup_method":     self._dedup_method,
            "semi_hard":        self._semi_hard_cfg,
            "dataset":          self._cfg.dataset_name,
            # [ROBUST-C] inclut la stratégie de split hétérogène → invalide le cache
            "het_split":        self._cfg.get("dataset", "split.heterogeneous_strategy", "mapping_level"),
            # [ROBUST-B] fold CV → cache de paires isolé par fold
            "cv_fold":          getattr(self._cfg, "cv_fold_idx", None),
            "cv_n_folds":       getattr(self._cfg, "cv_n_folds", None),
        }, sort_keys=True)
        return hashlib.md5(key.encode()).hexdigest()

    def _cache_pairs_path(self, split: str) -> Path:
        return Path(self._cfg.get_cache_dir()) / f"{split}_pairs.csv"

    def _hash_path(self) -> Path:
        return Path(self._cfg.get_cache_dir()) / "pairs_hash.json"

    def _save_pairs_cache(self, pairs: pd.DataFrame, split: str) -> None:
        """Sauvegarde pairs_*.csv + pairs_hash.json. [C8] text_a/text_b inclus."""
        if not self._cache_enabled:
            return
        cache_dir = Path(self._cfg.get_cache_dir())
        cache_dir.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(self._cache_pairs_path(split), index=False)
        with open(self._hash_path(), "w") as f:
            json.dump({"hash": self._pairs_hash()}, f)
        logger.info(f"[cache] {split}_pairs.csv sauvegardé ({len(pairs)} paires)")

    def _load_pairs_cache(self, split: str) -> Optional[pd.DataFrame]:
        """Charge pairs_*.csv si hash valide. None si cache désactivé ou invalide."""
        if not self._cache_enabled:
            return None
        path = self._cache_pairs_path(split)
        hash_path = self._hash_path()
        if not path.exists() or not hash_path.exists():
            return None
        with open(hash_path) as f:
            saved_hash = json.load(f).get("hash", "")
        if saved_hash != self._pairs_hash():
            logger.info(f"[cache] hash invalide → recalcul paires ({split})")
            return None
        df = pd.read_csv(path, dtype=str)
        df["label"] = df["label"].astype(int)
        logger.info(f"[cache] {split}_pairs.csv chargé ({len(df)} paires)")
        return df

    def _clear_pairs_cache(self) -> None:
        """[C4] Vide pairs_*.csv si clear_on_start=True."""
        cache_dir = Path(self._cfg.get_cache_dir())
        if not cache_dir.exists():
            return
        for f in cache_dir.glob("*_pairs.csv"):
            f.unlink()
            logger.info(f"[cache] supprimé : {f.name}")
        hash_path = self._hash_path()
        if hash_path.exists():
            hash_path.unlink()

    # ==========================================================================
    #  DATALOADERS
    # ==========================================================================

    def _make_loader(self, dataset: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
        """
        Factory DataLoader avec toutes les options de reproductibilité.
        [C9]  generator seed=42 → shuffle reproductible
        [C10] worker_init_fn → seed par worker
        [C11] drop_last : True train / False val+test
        [C12] persistent_workers=False (CPU)
        MIT L1 — Mini-batch SGD : DataLoader prêt pour trainer.py
        """
        g = torch.Generator()
        g.manual_seed(self._cfg.seed)  # [C9]

        return DataLoader(
            dataset,
            batch_size        = batch_size,
            shuffle           = shuffle,
            num_workers       = self._num_workers,
            worker_init_fn    = worker_init_fn,   # [C10]
            generator         = g,                # [C9]
            drop_last         = shuffle,          # [C11] True train, False val/test
            pin_memory        = False,            # CPU uniquement
            persistent_workers= False,            # [C12]
            collate_fn        = PairDataset.collate_fn,
        )

    def get_train_loader(self, batch_size: int) -> Optional[DataLoader]:
        """
        DataLoader train. None si holdout (dblp_acm).
        MIT L2 — Généralisation : holdout → pas d'entraînement
        """
        if self._dataset_train is None or self._cfg.is_holdout():
            return None
        return self._make_loader(self._dataset_train, batch_size, shuffle=True)

    def get_val_loader(self, batch_size: int) -> Optional[DataLoader]:
        """DataLoader val. None si holdout."""
        if self._dataset_val is None or self._cfg.is_holdout():
            return None
        return self._make_loader(self._dataset_val, batch_size, shuffle=False)

    def get_test_loader(self, batch_size: int) -> DataLoader:
        """DataLoader test. Toujours présent (holdout ou non)."""
        return self._make_loader(self._dataset_test, batch_size, shuffle=False)

    # ==========================================================================
    #  STATS — pour MLflow tracker.py
    # ==========================================================================

    def get_stats(self) -> Dict:
        """
        Retourne métriques dataset pour MLflow.
        14 clés — complet pour tracker.py.
        """
        def _pos_ratio(pairs):
            if pairs is None or len(pairs) == 0:
                return 0.0
            return float(pairs["label"].sum()) / len(pairs)

        return {
            "n_train_pairs":    self._n_train_pairs,
            "n_val_pairs":      self._n_val_pairs,
            "n_test_pairs":     self._n_test_pairs,
            "pos_ratio_train":  _pos_ratio(self._pairs_train),
            "pos_ratio_val":    _pos_ratio(self._pairs_val),
            "pos_ratio_test":   _pos_ratio(self._pairs_test),
            "n_semi_hard":      self._n_semi_hard,
            "n_dedup_removed":  self._n_dedup_removed,
            "dataset_type":     "heterogeneous" if self._heterogeneous else "homogeneous",
            "n_train_records":  self._n_train_records,
            "n_val_records":    self._n_val_records,
            "n_test_records":   self._n_test_records,
            "vocab_size_char":  self._prep_char.vocab_size,
            "vocab_size_ngram": self._prep_ngram.vocab_size,
        }

    # ==========================================================================
    #  REPR
    # ==========================================================================

    def __repr__(self) -> str:
        dtype = "heterogeneous" if self._heterogeneous else "homogeneous"
        return (
            f"DatasetLoader("
            f"dataset='{self._cfg.dataset_name}', "
            f"type='{dtype}', "
            f"holdout={self._cfg.is_holdout()}, "
            f"train_pairs={self._n_train_pairs}, "
            f"val_pairs={self._n_val_pairs}, "
            f"test_pairs={self._n_test_pairs})"
        )


# ==============================================================================
#  TESTS — __main__ — 12 tests MIT prioritaires
# ==============================================================================

if __name__ == "__main__":
    import traceback
    print("=" * 60)
    print("TESTS core/dataset.py — MIT L1+L2")
    print("=" * 60)

    _all_ok = True

    def _fail(msg):
        global _all_ok
        _all_ok = False
        print(f"[!!] ÉCHEC : {msg}")
        traceback.print_exc()

    # Setup minimal config mock pour tests
    class _MockConfig:
        dataset_name = "restaurants"
        seed         = 42
        def get(self, section, key=None, default=None):
            defaults = {
                ("preprocessor","cache.enabled"):       True,
                ("preprocessor","cache.clear_on_start"):False,
                ("preprocessor","text_columns"):        ["name","address","city","phone","category"],
                ("dataset","dedup.threshold"):           0.95,
                ("dataset","dedup.method"):              "jaccard",
                ("dataset","pos_neg_ratio"):             1.0,
                ("dataset","semi_hard_sampling"):        {"enabled":False},
                ("dataset","split.train"):               0.70,
                ("dataset","split.val"):                 0.15,
                ("training_defaults","num_workers"):     0,  # 0 pour tests
            }
            return defaults.get((section, key), default)
        def is_holdout(self):       return False
        def is_cross_dataset(self): return False
        def get_cache_dir(self):    return "results/restaurants/cache"
        def get_cross_dataset_info(self): return {}

    # [T1] — Jaccard similarity
    try:
        cfg = _MockConfig()
        dl  = object.__new__(DatasetLoader)
        dl._dedup_threshold  = 0.95
        dl._dedup_method     = "jaccard"
        dl._text_columns     = []
        sim1 = dl._jaccard_sim("le moulin rouge paris", "le moulin rouge paris")
        sim2 = dl._jaccard_sim("pizza uno rome",        "burger king london")
        assert sim1 == 1.0,    f"sim identique attendu 1.0, got {sim1}"
        assert sim2 < 0.3,     f"sim différente attendu <0.3, got {sim2}"
        print("[T1][OK] _jaccard_sim() — MIT L1 similarity")
    except Exception:
        _fail("[T1] _jaccard_sim()")

    # [T2] — DatasetError format cohérent
    try:
        try:
            raise DatasetError("test message", "test hint")
        except DatasetError as e:
            msg = str(e)
            assert "DatasetError" in msg
            assert "Conseil"      in msg
            assert "═"            in msg
        print("[T2][OK] DatasetError format ═══ — cohérent Config/Preprocessor")
    except Exception:
        _fail("[T2] DatasetError format")

    # [T3] — worker_init_fn reproductibilité
    try:
        worker_init_fn(0)
        worker_init_fn(3)
        print("[T3][OK] worker_init_fn(worker_id) — MIT L1 reproductibilité")
    except Exception:
        _fail("[T3] worker_init_fn")

    # [T4] — PairDataset __len__ et structure
    try:
        pairs_df = pd.DataFrame({
            "id_a":   ["1","2"],
            "id_b":   ["3","4"],
            "label":  [1, 0],
            "text_a": ["pizza roma","burger paris"],
            "text_b": ["pizza napoli","sushi tokyo"],
        })

        class _MockPrep:
            vocab_size = 100
            def encode(self, text):
                ids  = torch.zeros(128, dtype=torch.long)
                mask = torch.ones(128,  dtype=torch.long)
                return ids, mask

        pds = PairDataset(pairs_df, _MockPrep(), _MockPrep())
        assert len(pds) == 2
        print("[T4][OK] PairDataset __len__ == 2")
    except Exception:
        _fail("[T4] PairDataset __len__")

    # [T5] — PairDataset __getitem__ 11 clés
    try:
        item = pds[0]
        expected_keys = [
            "char_ids_a","char_mask_a","ngram_ids_a","ngram_mask_a","text_a",
            "char_ids_b","char_mask_b","ngram_ids_b","ngram_mask_b","text_b","label"
        ]
        for k in expected_keys:
            assert k in item, f"Clé manquante : {k}"
        print("[T5][OK] PairDataset __getitem__ — 11 clés présentes")
    except Exception:
        _fail("[T5] PairDataset __getitem__")

    # [T6] — Shapes tenseurs
    try:
        assert item["char_ids_a"].shape  == (128,), f"shape char_ids_a : {item['char_ids_a'].shape}"
        assert item["char_mask_a"].shape == (128,)
        assert item["ngram_ids_a"].shape == (128,)  # MockPrep retourne 128
        assert item["label"].shape       == (1,),   f"shape label : {item['label'].shape}"
        print("[T6][OK] Shapes tenseurs — char(128,) label(1,) — MIT L2 PAD mask")
    except Exception:
        _fail("[T6] shapes tenseurs")

    # [T7] — NaN/Inf absent dans tenseurs
    try:
        for k in ["char_ids_a","char_mask_a","char_ids_b","char_mask_b","label"]:
            assert not torch.isnan(item[k].float()).any(), f"NaN dans {k}"
            assert not torch.isinf(item[k].float()).any(), f"Inf dans {k}"
        print("[T7][OK] Zéro NaN/Inf — MIT L1 stabilité numérique")
    except Exception:
        _fail("[T7] NaN/Inf check")

    # [T8] — Label ∈ {0,1}
    try:
        for i in range(len(pds)):
            lbl = pds[i]["label"].item()
            assert lbl in (0.0, 1.0), f"Label invalide : {lbl}"
        print("[T8][OK] label ∈ {0,1} — MIT L1 label binaire")
    except Exception:
        _fail("[T8] label binaire")

    # [T9] — text_a/text_b sont des strings
    try:
        assert isinstance(item["text_a"], str), f"text_a type : {type(item['text_a'])}"
        assert isinstance(item["text_b"], str), f"text_b type : {type(item['text_b'])}"
        print("[T9][OK] text_a/text_b strings — pour tfidf.py")
    except Exception:
        _fail("[T9] text strings")

    # [T10] — collate_fn batch
    try:
        batch = [pds[0], pds[1]]
        collated = PairDataset.collate_fn(batch)
        assert "text_a" in collated
        assert isinstance(collated["text_a"], list)
        assert collated["char_ids_a"].shape == (2, 128), f"batch shape : {collated['char_ids_a'].shape}"
        print("[T10][OK] collate_fn — text strings + tenseurs batchés")
    except Exception:
        _fail("[T10] collate_fn")

    # [T11] — _validate_pairs() détecte self-pair
    try:
        bad_pairs = pd.DataFrame({
            "id_a":["1"],"id_b":["1"],"label":[1],
            "text_a":["x"],"text_b":["x"]
        })
        dl2 = object.__new__(DatasetLoader)
        try:
            dl2._validate_pairs(bad_pairs, "test")
            assert False, "Devait lever DatasetError"
        except DatasetError:
            pass
        print("[T11][OK] _validate_pairs() détecte self-pair — MIT L1 guard")
    except Exception:
        _fail("[T11] _validate_pairs self-pair")

    # [T12] — _remove_symmetric_duplicates
    try:
        dup_pairs = pd.DataFrame({
            "id_a":  ["1","2","1"],
            "id_b":  ["2","1","3"],
            "label": [1,  1,  0],
            "text_a":["a","b","c"],
            "text_b":["b","a","d"],
        })
        dl3 = object.__new__(DatasetLoader)
        result = dl3._remove_symmetric_duplicates(dup_pairs)
        assert len(result) == 2, f"Attendu 2 après dedup symétrique, got {len(result)}"
        print("[T12][OK] _remove_symmetric_duplicates() — doublons (a,b)/(b,a) éliminés")
    except Exception:
        _fail("[T12] _remove_symmetric_duplicates")

    # [T13] — get_stats() retourne 14 clés pour MLflow
    try:
        dl_stats = object.__new__(DatasetLoader)
        dl_stats._n_train_pairs   = 10
        dl_stats._n_val_pairs     = 4
        dl_stats._n_test_pairs    = 4
        dl_stats._n_semi_hard     = 2
        dl_stats._n_dedup_removed = 1
        dl_stats._n_train_records = 70
        dl_stats._n_val_records   = 15
        dl_stats._n_test_records  = 15
        dl_stats._heterogeneous   = False
        dl_stats._pairs_train     = pd.DataFrame({"label": [1,1,0,0,1,0,1,0,1,0]})
        dl_stats._pairs_val       = pd.DataFrame({"label": [1,0,1,0]})
        dl_stats._pairs_test      = pd.DataFrame({"label": [1,0,0,1]})
        dl_stats._prep_char       = _MockPrep()
        dl_stats._prep_ngram      = _MockPrep()

        stats = dl_stats.get_stats()
        assert len(stats) == 14,               f"Attendu 14 clés, got {len(stats)}"
        assert "n_train_pairs"   in stats,     "n_train_pairs manquant"
        assert "vocab_size_char" in stats,     "vocab_size_char manquant"
        assert stats["n_train_pairs"] == 10,   f"n_train_pairs : {stats['n_train_pairs']}"
        assert stats["dataset_type"]  == "homogeneous"
        print("[T13][OK] get_stats() — 14 clés MLflow — cohérent losses.get_params()")
    except Exception:
        _fail("[T13] get_stats()")

    print("=" * 60)
    if _all_ok:
        print("✅ TOUS LES TESTS PASSENT — core/dataset.py VALIDÉ")
    else:
        print("❌ CERTAINS TESTS ONT ÉCHOUÉ — corriger avant Phase E")
    print("=" * 60)
