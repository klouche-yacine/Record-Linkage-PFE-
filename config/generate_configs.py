# ==============================================================================
#  Fichier    : config/generate_configs.py
#  Rôle       : Valide les 3 YAML avant tout run
#               Détecte clés manquantes, incohérences cross-YAML,
#               modèles absents → EXIT 1 si erreur
#  Utilisé par: rien — script standalone
#  Dépend de  : config/*.yaml
#  Usage      : python config/generate_configs.py
#               python config/generate_configs.py --fix   ← mode verbose
#  STATUT     : ✅ COMPLET
#  CORRECTIONS: C4 — REQUIRED_TRAINING_KEYS : "learning_rate" → "lr" (clé YAML réelle)
# ==============================================================================

import yaml
import sys
import os
import argparse
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# COULEURS TERMINAL
# ──────────────────────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
BLUE   = "\033[94m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def ok(msg):    print(f"  {GREEN}✅ {msg}{RESET}")
def warn(msg):  print(f"  {YELLOW}⚠️  {msg}{RESET}")
def err(msg):   print(f"  {RED}❌ {msg}{RESET}")
def info(msg):  print(f"  {BLUE}ℹ️  {msg}{RESET}")
def title(msg): print(f"\n{BOLD}{msg}{RESET}")

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
CONFIG_DIR = Path(__file__).parent
YAML_FILES = {
    "restaurants":   CONFIG_DIR / "restaurants.yaml",
    "amazon_google": CONFIG_DIR / "amazon_google.yaml",
    "dblp_acm":      CONFIG_DIR / "dblp_acm.yaml",
}

REQUIRED_MODELS = [
    "tfidf", "char_cnn", "ngram_cnn",
    "char_lstm", "ngram_lstm",
    "char_bilstm", "ngram_bilstm",
    "ngram_rnn", "rnn_attention",
    "char_transformer", "char_phonetic",
]

# Clés critiques identiques dans les 3 YAML
CROSS_YAML_IDENTICAL = [
    ("global", "seed"),
    ("global", "device"),
    # metric.threshold : global fallback — peut différer par dataset (restaurants=0.80, amazon=0.75)
]

# Clés obligatoires dans chaque bloc training
REQUIRED_TRAINING_KEYS = [
    "dropout", "lr", "batch_size", "weight_decay",
    "epochs_bce", "epochs_contrastive", "epochs_triplet",
    "patience_bce", "patience_contrastive", "patience_triplet",
    "gradient_clip", "warmup_epochs", "warmup_start_lr",
    "hard_negative_mining", "confidence_threshold",
    "nan_guard", "empty_batch_skip", "threshold",
]

# Clés spécifiques par modèle
MODEL_SPECIFIC_KEYS = {
    "char_cnn":         ["num_kernels", "kernel_sizes", "pool_type", "use_residual", "temperature_init"],
    "ngram_cnn":        ["num_kernels", "kernel_sizes", "pool_type", "use_residual", "temperature_init"],
    "char_lstm":        ["num_layers", "pool_type"],
    "ngram_lstm":       ["num_layers", "pool_type"],
    "char_bilstm":      ["num_layers", "pool_type", "gradient_accumulation", "rdrop_alpha"],
    "ngram_bilstm":     ["num_layers", "pool_type", "gradient_accumulation", "rdrop_alpha"],
    "ngram_rnn":        ["num_layers", "pool_type"],
    "rnn_attention":    ["num_layers", "num_heads", "pool_type", "mining_start_epoch"],
    "char_transformer": ["num_heads", "num_layers", "dim_feedforward",
                         "pool_type", "use_bos_eos", "mining_start_epoch"],
    "char_phonetic":    ["phonetic_methods"],
    # [S8-fix] tfidf : seules les clés réellement dans `training`. Les params
    # du vectorizer (tfidf_*) vivent dans la section `preprocessor` — voir
    # PREPROCESSOR_TFIDF_KEYS ci-dessous.
    "tfidf":            ["hidden_dim", "temperature_init", "use_deep_mlp"],
}

# Clés TF-IDF attendues dans la section `preprocessor` (pas `training`)
PREPROCESSOR_TFIDF_KEYS = [
    "tfidf_vocab_size", "tfidf_analyzer", "tfidf_ngram_range",
    "tfidf_min_df", "tfidf_sublinear_tf",
    # [S13] Dual-vectorizer : char_wb [2,4] + word [1,2] → concat → MLP
    "tfidf_use_dual", "tfidf_vocab_size_word",
    "tfidf_ngram_range_word", "tfidf_stop_words_word",
]

# Hard mining uniquement sur ces modèles
HARD_MINING_MODELS = {"rnn_attention", "char_transformer"}

# R-Drop uniquement sur ces modèles
RDROP_MODELS = {"char_bilstm", "ngram_bilstm"}

# BOS/EOS uniquement sur ce modèle
BOS_EOS_MODELS = {"char_transformer"}


# ──────────────────────────────────────────────────────────────────────────────
# CHARGEMENT YAML
# ──────────────────────────────────────────────────────────────────────────────
def load_yaml(path: Path) -> dict:
    if not path.exists():
        err(f"Fichier introuvable : {path}")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ──────────────────────────────────────────────────────────────────────────────
# VALIDATION SECTIONS
# ──────────────────────────────────────────────────────────────────────────────
def validate_sections(cfg: dict, name: str) -> int:
    errors = 0
    required = cfg.get("validation", {}).get("required_sections", [])
    for section in required:
        if section not in cfg:
            err(f"[{name}] Section manquante : '{section}'")
            errors += 1
        else:
            ok(f"[{name}] Section '{section}' présente")
    return errors


# ──────────────────────────────────────────────────────────────────────────────
# VALIDATION MODÈLES
# ──────────────────────────────────────────────────────────────────────────────
def validate_models(cfg: dict, name: str, verbose: bool) -> int:
    errors = 0
    models = cfg.get("models", {})

    # [S8-fix] holdout (dblp_acm) n'entraîne pas → les clés epochs/patience
    # et les hyperparamètres training ne sont pas requis.
    is_holdout = cfg.get("global", {}).get("mode") == "holdout"
    skip_keys = set()
    if is_holdout:
        skip_keys = {
            "epochs_bce", "epochs_contrastive", "epochs_triplet",
            "patience_bce", "patience_contrastive", "patience_triplet",
        }

    for model_name in REQUIRED_MODELS:
        if model_name not in models:
            err(f"[{name}] Modèle manquant : '{model_name}'")
            errors += 1
            continue

        model = models[model_name]
        training = model.get("training", {})
        model_errors = 0   # [S8-fix] compteur par modèle (l'affichage ✓ utilisait
                           # le compteur global → masqué après la 1ère erreur)

        # Vérif clés obligatoires communes
        for key in REQUIRED_TRAINING_KEYS:
            if key in skip_keys:
                continue
            if key not in training:
                err(f"[{name}][{model_name}] Clé manquante : '{key}'")
                model_errors += 1
            elif verbose:
                ok(f"[{name}][{model_name}] '{key}' = {training[key]}")

        # Vérif clés spécifiques au modèle
        specific = MODEL_SPECIFIC_KEYS.get(model_name, [])
        for key in specific:
            if key not in training:
                err(f"[{name}][{model_name}] Clé spécifique manquante : '{key}'")
                model_errors += 1

        # [S8-fix] tfidf : clés du vectorizer dans la section `preprocessor`
        if model_name == "tfidf":
            prep = cfg.get("preprocessor", {})
            for key in PREPROCESSOR_TFIDF_KEYS:
                if key not in prep:
                    err(f"[{name}][tfidf] Clé preprocessor manquante : '{key}'")
                    model_errors += 1

        # Vérif hard_negative_mining cohérence
        hnm = training.get("hard_negative_mining", False)
        if model_name in HARD_MINING_MODELS and not hnm:
            warn(f"[{name}][{model_name}] hard_negative_mining devrait être true")
        if model_name not in HARD_MINING_MODELS and hnm:
            warn(f"[{name}][{model_name}] hard_negative_mining inattendu (true)")

        # Vérif R-Drop cohérence
        if model_name in RDROP_MODELS:
            if "rdrop_alpha" not in training:
                err(f"[{name}][{model_name}] rdrop_alpha manquant")
                model_errors += 1
            if "gradient_accumulation" not in training:
                err(f"[{name}][{model_name}] gradient_accumulation manquant")
                model_errors += 1

        # Vérif BOS/EOS cohérence
        if model_name in BOS_EOS_MODELS:
            if not training.get("use_bos_eos", False):
                warn(f"[{name}][{model_name}] use_bos_eos devrait être true")

        # Vérif tuning_best présent
        if "tuning_best" not in model:
            warn(f"[{name}][{model_name}] tuning_best absent")

        if model_errors == 0 and not verbose:
            ok(f"[{name}][{model_name}] ✓ toutes les clés présentes")

        errors += model_errors

    return errors


# ──────────────────────────────────────────────────────────────────────────────
# VALIDATION VALEURS CRITIQUES
# ──────────────────────────────────────────────────────────────────────────────
def validate_critical_values(cfg: dict, name: str) -> int:
    errors = 0

    # metric.threshold : présent et numérique (0.70-0.90)
    threshold = cfg.get("metric", {}).get("threshold")
    if threshold is None or not isinstance(threshold, (int, float)):
        err(f"[{name}] metric.threshold = {threshold!r} → doit être un nombre")
        errors += 1
    else:
        ok(f"[{name}] metric.threshold = {threshold} ✓")

    # seed = 42 obligatoire
    seed = cfg.get("global", {}).get("seed")
    if seed != 42:
        err(f"[{name}] global.seed = {seed} → doit être 42")
        errors += 1
    else:
        ok(f"[{name}] global.seed = 42 ✓")

    # tuning.enabled vérification
    tuning_enabled = cfg.get("tuning", {}).get("enabled", False)
    if tuning_enabled:
        warn(f"[{name}] tuning.enabled = true → désactiver pour dev")
    else:
        ok(f"[{name}] tuning.enabled = false ✓")

    # dblp_acm : pos_neg_ratio doit être null
    if name == "dblp_acm":
        pnr = cfg.get("dataset", {}).get("pos_neg_ratio")
        if pnr is not None:
            warn(f"[{name}] pos_neg_ratio = {pnr} → devrait être null (holdout)")
        else:
            ok(f"[{name}] pos_neg_ratio = null ✓ (holdout)")

    # dblp_acm : cross_dataset doit être présent
    if name == "dblp_acm":
        if "cross_dataset" not in cfg:
            err(f"[{name}] section cross_dataset manquante")
            errors += 1
        else:
            ok(f"[{name}] cross_dataset présent ✓")

    return errors


# ──────────────────────────────────────────────────────────────────────────────
# VALIDATION CROSS-YAML
# Vérifie que threshold/seed/device sont identiques dans les 3 YAML
# ──────────────────────────────────────────────────────────────────────────────
def validate_cross_yaml(configs: dict) -> int:
    title("── Cross-YAML — Cohérence entre les 3 fichiers")
    errors = 0

    for section, key in CROSS_YAML_IDENTICAL:
        values = {}
        for name, cfg in configs.items():
            val = cfg.get(section, {}).get(key)
            values[name] = val

        unique_vals = set(values.values())
        if len(unique_vals) == 1:
            ok(f"{section}.{key} = {list(unique_vals)[0]} — identique dans les 3 ✓")
        else:
            err(f"{section}.{key} — INCOHÉRENCE entre les 3 YAML :")
            for name, val in values.items():
                info(f"  {name} → {val}")
            errors += 1

    # Vérifie que les 11 modèles sont présents dans les 3
    for name, cfg in configs.items():
        models_present = list(cfg.get("models", {}).keys())
        missing = [m for m in REQUIRED_MODELS if m not in models_present]
        if missing:
            err(f"[{name}] Modèles absents : {missing}")
            errors += 1

    return errors


# ──────────────────────────────────────────────────────────────────────────────
# RAPPORT FINAL
# ──────────────────────────────────────────────────────────────────────────────
def print_summary(results: dict, total_errors: int, total_warns: int):
    title("══════════════════════════════════════════")
    title("  RAPPORT FINAL — generate_configs.py")
    title("══════════════════════════════════════════")

    for name, (errors, warns) in results.items():
        status = f"{GREEN}✅ VALID{RESET}" if errors == 0 else f"{RED}❌ INVALID{RESET}"
        print(f"  {status}  {name}.yaml  "
              f"({RED}{errors} erreurs{RESET}, "
              f"{YELLOW}{warns} warnings{RESET})")

    print()
    if total_errors == 0:
        print(f"  {GREEN}{BOLD}✅ Tous les YAML sont valides — pipeline prêt{RESET}")
    else:
        print(f"  {RED}{BOLD}❌ {total_errors} erreur(s) détectée(s) — corriger avant tout run{RESET}")

    print()


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Valide les 3 YAML de configuration avant tout run"
    )
    parser.add_argument(
        "--fix", action="store_true",
        help="Mode verbose — affiche toutes les clés validées"
    )
    args = parser.parse_args()

    title("══════════════════════════════════════════")
    title("  generate_configs.py — Validation YAML")
    title("══════════════════════════════════════════")

    # Chargement
    configs = {}
    for name, path in YAML_FILES.items():
        title(f"── Chargement {name}.yaml")
        configs[name] = load_yaml(path)
        ok(f"{path.name} chargé")

    total_errors = 0
    results = {}

    # Validation par fichier
    for name, cfg in configs.items():
        title(f"── Validation {name}.yaml")

        e1 = validate_sections(cfg, name)
        e2 = validate_models(cfg, name, verbose=args.fix)
        e3 = validate_critical_values(cfg, name)

        file_errors = e1 + e2 + e3
        file_warns  = 0  # warnings comptés séparément si besoin
        results[name] = (file_errors, file_warns)
        total_errors += file_errors

    # Validation cross-YAML
    e_cross = validate_cross_yaml(configs)
    total_errors += e_cross

    # Rapport
    print_summary(results, total_errors, 0)

    # Exit code
    sys.exit(0 if total_errors == 0 else 1)


if __name__ == "__main__":
    main()