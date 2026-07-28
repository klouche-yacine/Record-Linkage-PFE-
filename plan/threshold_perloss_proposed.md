# THRESHOLDS PER-LOSS PROPOSÉS (data-driven depuis best_threshold_info)

> Généré 2026-06-04 depuis `results/cpu/{ds}/{model}/normal/run_report.json`.
> ⚠ Ces BTI viennent des runs **PRÉ-FIX** (spécification projet §8). **RECALIBRER après les reruns lr** (étape 4)
> via `audit-normal-threshold` (drift C8 auto). Plage [0.70, 0.95] (P6). Valeurs clampées.
> Le code `config.get_threshold()` lit déjà `threshold_{loss}` — tant qu'absent : fallback per-modèle.

## restaurants.yaml — sous `models.{model}.training:`
```yaml
  tfidf:            { threshold_bce: 0.75, threshold_focal: 0.80, threshold_contrastive: 0.70, threshold_triplet: 0.80 }
  char_cnn:         { threshold_bce: 0.75, threshold_focal: 0.70, threshold_contrastive: 0.70, threshold_triplet: 0.75 }
  ngram_cnn:        { threshold_bce: 0.75, threshold_focal: 0.70, threshold_contrastive: 0.75, threshold_triplet: 0.75 }
  char_lstm:        { threshold_bce: 0.85, threshold_focal: 0.80, threshold_contrastive: 0.90, threshold_triplet: 0.90 }
  ngram_lstm:       { threshold_bce: 0.75, threshold_focal: 0.80, threshold_contrastive: 0.70, threshold_triplet: 0.80 }
  char_bilstm:      { threshold_bce: 0.75, threshold_focal: 0.90, threshold_contrastive: 0.80, threshold_triplet: 0.90 }
  ngram_bilstm:     { threshold_bce: 0.75, threshold_focal: 0.75, threshold_contrastive: 0.70, threshold_triplet: 0.70 }
  ngram_rnn:        { threshold_bce: 0.80, threshold_focal: 0.80, threshold_contrastive: 0.90, threshold_triplet: 0.80 }
  rnn_attention:    { threshold_bce: 0.70, threshold_focal: 0.85, threshold_contrastive: 0.80, threshold_triplet: 0.85 }
  char_transformer: { threshold_bce: 0.90, threshold_focal: 0.90, threshold_contrastive: 0.85, threshold_triplet: 0.90 }
  char_phonetic:    { threshold_bce: 0.70, threshold_focal: 0.70, threshold_contrastive: 0.90, threshold_triplet: 0.75 }
```

## amazon_google.yaml — sous `models.{model}.training:`
```yaml
  tfidf:            { threshold_bce: 0.80, threshold_focal: 0.75, threshold_contrastive: 0.70, threshold_triplet: 0.80 }
  char_cnn:         { threshold_bce: 0.70, threshold_focal: 0.70, threshold_contrastive: 0.70, threshold_triplet: 0.70 }
  ngram_cnn:        { threshold_bce: 0.70, threshold_focal: 0.70, threshold_contrastive: 0.70, threshold_triplet: 0.70 }
  char_lstm:        { threshold_bce: 0.85, threshold_focal: 0.70, threshold_contrastive: 0.90, threshold_triplet: 0.85 }
  ngram_lstm:       { threshold_bce: 0.80, threshold_focal: 0.75, threshold_contrastive: 0.70, threshold_triplet: 0.85 }
  char_bilstm:      { threshold_bce: 0.85, threshold_focal: 0.70, threshold_contrastive: 0.90, threshold_triplet: 0.85 }
  ngram_bilstm:     { threshold_bce: 0.75, threshold_focal: 0.70, threshold_contrastive: 0.85, threshold_triplet: 0.80 }
  ngram_rnn:        { threshold_bce: 0.80, threshold_focal: 0.75, threshold_contrastive: 0.75, threshold_triplet: 0.80 }
  rnn_attention:    { threshold_bce: 0.75, threshold_focal: 0.70, threshold_contrastive: 0.90, threshold_triplet: 0.85 }
  char_transformer: { threshold_bce: 0.75, threshold_focal: 0.70, threshold_contrastive: 0.85, threshold_triplet: 0.80 }
  char_phonetic:    { threshold_bce: 0.80, threshold_focal: 0.75, threshold_contrastive: 0.75, threshold_triplet: 0.80 }
```

## Application (démarche C8 correcte)
1. Après les reruns lr (étape 4), relancer l'extraction (BTI à jour, non pré-fix).
2. Pour chaque modèle où `audit-normal-threshold` signale `c8_needed=true`, ajouter les `threshold_{loss}` ci-dessus au YAML.
3. `generate_configs.py` valide automatiquement la plage [0.70, 0.95].
