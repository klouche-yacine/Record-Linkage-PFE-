# Fiche Technique — tfidf.py

> Chemin : `models/tfidf.py` · Rôle : encodeur baseline non-neuronal TF-IDF + MLP résiduel · Statut : ✅ FINAL (15/15 tests)

## 1. Rôle

`tfidf.py` définit `TFIDFEncoder`, l'unique encodeur non-neuronal du projet et la baseline de référence [16/27] : tout autre modèle doit la battre. Il combine un `TfidfVectorizer` sklearn (`char_wb`, n-grammes [2,4]) avec un MLP résiduel profond `_ResidualMLP`. C'est le seul modèle avec `needs_fit=True` : le vocabulaire TF-IDF est construit par `fit()` sur les textes d'entraînement uniquement. Le score est calibré par temperature scaling : `sigmoid(temperature × cosine)`.

## 2. Place dans le pipeline

- **Dépend de / appelle :** `models/base.py` (`SiameseBase`, `ModelError`), `core/config.py` (`Config`), `sklearn.feature_extraction.text.TfidfVectorizer`, `torch`, `numpy`, `pickle`.
- **Utilisé par :** `core/trainer.py` (qui détecte `needs_fit` et appelle `fit()` avant la boucle epoch, puis `save_fitted_state()`), `models/__init__.py`, `main.py` via `build_model()` / `run_tfidf()`.

## 3. Déroulé — ce qui se passe

**`fit(texts)`** (appelé par le trainer avant la boucle, sur le train uniquement) :
1. Guard liste vide → `ModelError`.
2. `_vectorizer.fit(texts)` — construit le vocabulaire TF-IDF.
3. `_build_mlp(real_vocab_size)` avec `real_vocab_size = len(vocabulary_)` (peut être < `max_features` si corpus petit — correction C1).
4. `_is_fitted = True`.

**`encode(text)`** — pipeline texte → embedding L2-normalisé :
1. Guard `_is_fitted` → `ModelError` si appelé avant `fit()`.
2. `text` str → `[text]` (normalisation entrée).
3. `_vectorizer.transform(text)` → matrice sparse `[batch, real_vocab]`.
4. `np.asarray(.todense(), float32)` → dense ; guard NaN/Inf → `ModelError`.
5. `torch.FloatTensor` → `[batch, real_vocab]`.
6. `self.mlp(x)` → `[batch, hidden_dim]` (`_ResidualMLP` : `main(x)+skip(x)`).
7. `F.normalize(x, p=2, dim=1)` → `[batch, hidden_dim]` sur sphère unité.

**`forward(text_a, text_b)`** — overridé (texte brut, pas d'ids) :
1. `emb_a = encode(text_a)`, `emb_b = encode(text_b)` — poids partagés.
2. `cosine = F.cosine_similarity(emb_a, emb_b, dim=1)` ∈ [-1,1].
3. `t = temperature.clamp(min=0.1, max=5.0)`.
4. `score = sigmoid(t × cosine)` ∈ (0,1).

## 4. Éléments clés

| Élément | Description |
|---------|-------------|
| `_ResidualMLP(in_dim, hidden, dropout)` | MLP 3 couches : `main` (`vocab→2h→h→h`, Linear+LayerNorm+ReLU+Dropout) + `skip` (`vocab→h`, bias=False) → `out = main(x)+skip(x)` |
| `TFIDFEncoder(SiameseBase)` | `nn.Module.__init__` direct (compat dict brut) ; `needs_fit=True` |
| `TfidfVectorizer` | `max_features`, `analyzer=char_wb`, `ngram_range=[2,4]`, `min_df=2`, `sublinear_tf=True` |
| `_build_mlp(real_vocab)` | `use_deep_mlp=True` → `_ResidualMLP` ; `False` → `Sequential` 2 couches (ablation) |
| `temperature` | `nn.Parameter`, init depuis YAML (`temperature_init`), appris par backprop |
| `save/load_fitted_state(path)` | pickle `{vectorizer, real_vocab, hidden_dim}` — sklearn non sérialisable par `torch.save` |
| `reset_parameters(42)` | reset MLP (`_ResidualMLP` ou `Sequential`), temperature → `_temperature_init`, vectorizer recréé vierge, `_is_fitted=False` |
| `get_model_info()` | 16 clés dont `use_deep_mlp`, `mlp_architecture`, `tfidf_vocab_reel`, `temperature` |
| `build_model` / `run_tfidf` | factory + lancement via `Trainer` |

## 5. Points d'attention / pièges

- **`needs_fit=True`** — unique dans le projet : `forward()`/`encode()` lèvent `ModelError` si `fit()` n'a pas été appelé. Le trainer s'en charge automatiquement.
- **MLP lazy (C1)** : `mlp=None` à l'init car `real_vocab_size` est inconnu avant `fit()` — le premier `Linear` doit utiliser la taille réelle, pas `max_features`.
- **Temperature scaling (C3/C4)** : sans temperature, `sigmoid(cosine)` plafonne à `sigmoid(1)=0.731 < threshold=0.8` → F1 structurellement 0. Le clamp `[0.1, 5.0]` (C4/C12 : max abaissé de 10→5) empêche la saturation du gradient et réduit les FP cross-domain (`t=2.0` → frontière `cosine≥0.693`).
- **Zéro leakage [R02]** : `fit()` appelé exclusivement sur les textes train — jamais val/test/holdout.
- **`F.normalize` obligatoire [R01]** : `encode()` termine par la L2-norme.
- **`LayerNorm`** (et non BatchNorm) dans le MLP : fonctionne avec `batch_size=1` → pas de crash sur la loss triplet.
- **`reset_parameters`** reconstruit le MLP si `_real_vocab` connu (reproductibilité Optuna deepcopy), sinon `mlp=None`.

## 6. MIT mapping

- **MIT L1** : Feature Engineering TF-IDF `char_wb` n-grammes [2,4], MLP forward (Linear→LayerNorm→ReLU→Dropout→Linear), backpropagation, Dropout, Skip connection (ResNet), Deep MLP 3 couches, Temperature Scaling (calibration apprise), Early Stopping, baseline de référence, zéro leakage, reproductibilité `seed=42`, guard NaN/Inf.
- **MIT L2** : `F.normalize(p=2)` metric learning sphère unité, Siamese poids partagés, généralisation via `min_df=2` (ignore termes rares), cross-domain holdout dblp_acm + delta.

## 7. Tests

15 tests (T01→T15) — couverture : `ModelError` (T01), `needs_fit=True` + `_is_fitted=False` + `mlp=None` (T02), `encode()` sans `fit()` → `ModelError` (T03), `fit()` → `_is_fitted=True` (T04), `encode()` → Tensor `[batch, hidden]` (T05), L2-norme ≈ 1.0 (T06), `forward()` score ∈ [0,1] (T07), cosine identique (T08), pouvoir discriminant same > diff (T09), `reset_parameters` → `_is_fitted=False` (T10), reproductibilité `seed=42` sur `_ResidualMLP.main[0]` et `Sequential[0]` (T11), `save/load_fitted_state` (T12), strings vides zéro NaN (T13), `get_model_info()` 16 clés (T14), `fit(train)`/`encode(val)` zéro leakage (T15).
