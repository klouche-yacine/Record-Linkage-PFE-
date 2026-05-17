# Fiche Technique — base.py

> Chemin : `models/base.py` · Rôle : classe abstraite `SiameseBase` — fondation commune des 11 encodeurs · Statut : ✅ FINAL (18/18 tests)

## 1. Rôle

`base.py` définit `SiameseBase`, classe abstraite (`nn.Module` + `ABC`) dont héritent les 11 encodeurs du projet. Elle centralise toute la logique commune du réseau siamois : `forward()` unique, contrat `encode()` abstrait, `fit()` no-op, `reset_parameters()` reproductible et les helpers de pooling/masquage. Objectif : zéro duplication — chaque modèle fils ne code que son `encode()`. Fournit aussi l'exception unifiée `ModelError` et la fonction `verify_interface()`.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `core/config.py` (`Config` — lecture YAML des hyperparamètres), `torch`, `torch.nn`, `abc`.
- **Utilisé par :** les 11 encodeurs `models/*.py` qui héritent de `SiameseBase` ; `core/trainer.py` qui appelle `forward()`, `encode()`, `fit()`, `reset_parameters()`.

## 3. Déroulé — ce qui se passe

1. **`__init__(config, model_name)`** — lit `hidden_dim` (128), `emb_dim` (64), `dropout` (0.3), `vocab_type` ("char") depuis `config.get_training()` ; crée `nn.Dropout` partagé ; pose les flags `_is_fitted=False` et `needs_fit=False`.
2. **`forward(ids_a, mask_a, ids_b, mask_b)`** — NON overridable dans les fils :
   - Guard : si `needs_fit` et non `_is_fitted` → `ModelError`.
   - `emb_a = encode(ids_a, mask_a)` → `[batch, hidden_dim]` L2-normalisé.
   - `emb_b = encode(ids_b, mask_b)` → `[batch, hidden_dim]` L2-normalisé.
   - `cosine = F.cosine_similarity(emb_a, emb_b, dim=1)` → `[batch]` ∈ [-1,1].
   - `score = (cosine + 1.0) / 2.0` → `[batch]` ∈ [0,1] (Option C, gradient constant 0.5).
3. **`encode(ids, mask)`** — `@abstractmethod`, implémenté par chaque fils ; DOIT retourner `F.normalize(emb, p=2, dim=1)`.
4. **`fit(texts)`** — no-op : pose `_is_fitted=True` (overridé seulement par `tfidf`).
5. **`reset_parameters(seed=42)`** — `torch.manual_seed(seed)`, itère sur `self.modules()` et appelle `reset_parameters()` de chaque sous-module, repose `_is_fitted=False`.

## 4. Éléments clés

| Élément | Description |
|---------|-------------|
| `ModelError(message, hint)` | Exception unifiée — format encadré `'='*60` cohérent projet |
| `SiameseBase(nn.Module, ABC)` | Classe abstraite — 11 encodeurs en héritent |
| `forward()` | Score `(cosine+1)/2` ∈ [0,1] — JAMAIS overridé (sauf tfidf, char_cnn) |
| `encode()` | `@abstractmethod` — contrat L2-norme obligatoire |
| `reset_parameters(42)` | Reproductibilité — appelé par trainer avant chaque loss |
| `get_model_info()` | dict 8 clés pour le tracker MLflow |
| `_apply_mask(x, mask)` | Met PAD à zéro — guard `mask=None` |
| `_mean_pool(x, mask)` | Moyenne non-PAD — guard div0 `clamp(min=1e-9)`, guard `mask=None` |
| `_max_pool(x)` | `x.max(dim=1).values` — pooling sur seq_len |
| `get_vocab_size / get_max_len / get_pad_idx` | Lus selon `vocab_type` ; `+2` si `use_bos_eos` ; PAD=0 toujours |
| `verify_interface(model)` | Vérifie présence des méthodes obligatoires + clés `get_model_info()` |

## 5. Points d'attention / pièges

- **Contrat `encode()` [R01]** : tout fils DOIT terminer par `F.normalize(emb, p=2, dim=1)` — sinon la cosine est mal définie.
- **[R02]** : `forward()` ne doit PAS être overridé (exceptions documentées : `tfidf` et `char_cnn` qui utilisent le temperature scaling).
- **[R03]** : `reset_parameters()` repose `_is_fitted=False` — obligatoire pour que `tfidf` se re-fitte entre losses.
- **[R04]** : `padding_idx=0` dans `nn.Embedding` — PAD=0 immuable.
- **[R06]** : `_mean_pool()` garde contre la division par zéro (`clamp(min=1e-9)`) si une séquence est entièrement PAD, et contre `mask=None`.
- `_max_pool` / `_mean_pool` poolent sur `dim=1` (format `[batch, seq_len, hidden]` LSTM) — INCOMPATIBLES avec la sortie Conv1d `[batch, channels, conv_len]`.
- `seed=42` injecté via `torch.manual_seed` à chaque reset → déterminisme total.

## 6. MIT mapping

- **MIT L1** : réseau de neurones (`nn.Module`), Dropout partagé, initialisation reproductible (`seed=42`), classification binaire (`score ∈ [0,1]`), `fit()` sur train uniquement (zéro leakage).
- **MIT L2** : Siamese Network (poids partagés `encode(A)=encode(B)`), Metric Learning (L2-norm hypersphère unité, `(cosine+1)/2`), PAD mask (`_apply_mask` + `_mean_pool`), Embedding `padding_idx=0`.

## 7. Tests

18 tests (T1→T18) dans le bloc `if __name__ == "__main__"`. Couverture : format `ModelError` (T1), classe abstraite (T2), `forward()` score ∈ [0,1] (T3), score identiques→1.0 / opposés→0.0 (T4-T5), `reset_parameters` reproductible et `_is_fitted=False` (T6-T7), `_mean_pool` mask=None / ignore PAD / guard div0 (T8-T10), `_apply_mask` mask=None (T11), `_max_pool` shape (T12), `count_parameters` (T13), getters vocab/pad/max_len (T14), guard `needs_fit` → `ModelError` (T15), L2-norme (T16), `fit()` no-op (T17), clés `get_model_info()` (T18).
