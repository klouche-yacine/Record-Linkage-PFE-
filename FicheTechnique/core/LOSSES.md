# Fiche Technique — losses.py

> Chemin : `core/losses.py` · Rôle : 4 fonctions de perte pour le Siamese Network (BCE, Focal, Contrastive, Triplet) · Statut : ✅ FINAL (v1.0)

## 1. Rôle
`losses.py` fournit les **4 fonctions de perte** comparées expérimentalement dans le projet. BCE et Focal opèrent sur des scores (sigmoid déjà appliqué) ; Contrastive et Triplet opèrent directement sur les embeddings (metric learning). Une factory `build_loss()` instancie la bonne loss depuis son nom et ses paramètres YAML. Chaque loss expose `get_params()` pour le logging MLflow.

## 2. Place dans le pipeline
- **Dépend de / appelle :** `core/config.py` (`VALID_LOSSES`), `torch`, `torch.nn`, `torch.nn.functional`.
- **Utilisé par :** `core/trainer.py` — appelle `cfg.get_loss_params(name)` puis `build_loss(name, params)`, et passe les embeddings/scores à `criterion()`.

## 3. Déroulé — les 4 formules
1. **`BCELoss`** — Binary Cross-Entropy.
   `L = -[ y·log(ŷ) + (1-y)·log(1-ŷ) ]`. Avec label smoothing ε : `y_smooth = y·(1-ε) + ε/2`. `pos_weight` optionnel pondère la classe positive.
2. **`FocalLoss`** — focalise sur les exemples difficiles.
   `p_t = ŷ si y=1, sinon 1-ŷ` ; `L = -α · (1-p_t)^γ · log(p_t)`. `γ=0` ⇒ identique à BCE ; `γ>0` ⇒ down-weight les exemples faciles.
3. **`ContrastiveLoss`** — metric learning, distance cosine.
   `d = 1 - cosine(emb_a, emb_b)` ; `L = y·d² + (1-y)·max(0, margin-d)²`. Match ⇒ rapproche, non-match ⇒ éloigne jusqu'à `margin`.
4. **`TripletLoss`** — metric learning sur triplets.
   `d(a,b) = 1 - cosine(a,b)` ; `L = max(0, d(anchor,positive) - d(anchor,negative) + margin)`. Le hard negative mining est fait en amont par `trainer.py`.

`build_loss(name, params)` retourne l'instance `nn.Module` correspondante ; `get_params()` produit le dict envoyé à MLflow.

## 4. Éléments clés

| Élément | Paramètres | Notes |
|---|---|---|
| `LossError` | message, hint | Exception formatée (`═══`) |
| `BCELoss` | `label_smoothing`, `pos_weight`, `reduction` | clamp `[1e-7, 1-1e-7]` |
| `FocalLoss` | `alpha`, `gamma`, `label_smoothing`, `reduction` | `gamma ≥ 0` ; γ=0 ⇒ BCE |
| `ContrastiveLoss` | `margin` (>0), `reduction` | normalise L2 `emb_a`/`emb_b`, `eps=1e-8` |
| `TripletLoss` | `margin` (>0), `reduction` | normalise L2 a/p/n ; guard shapes identiques |
| `build_loss(name, params)` | — | Factory stateless ; `LossError` si nom inconnu |

`reduction ∈ {mean, sum, none}`. Paramètres Focal par dataset : restaurants `α=0.75 γ=1.0`, amazon_google `α=0.85 γ=2.0`, dblp_acm `α=0.80 γ=1.5`.

## 5. Points d'attention / pièges
- **Stabilité numérique :** BCE et Focal clampent les scores à `[1e-7, 1-1e-7]` avant `log()` — évite `log(0) = -inf → NaN`.
- **Normalisation L2 garde-fou :** Contrastive et Triplet renormalisent les embeddings (`eps=1e-8`) même si le modèle l'a déjà fait — la loss reste stable et la division par zéro sur vecteur nul est évitée.
- **Validation des paramètres au constructeur :** `label_smoothing ∈ [0, 0.5)`, `gamma ≥ 0`, `margin > 0`, `reduction` valide — sinon `LossError`.
- **Conventions d'appel différentes :** BCE/Focal reçoivent `(scores, labels)` ; Contrastive reçoit `(labels, emb_a, emb_b)` ; Triplet reçoit `(emb_a, emb_p, emb_n)`. `trainer.py` doit respecter cet ordre.
- `TripletLoss` lève `LossError` si les 3 tenseurs n'ont pas le même shape.
- Distance **cosine** choisie (pas euclidienne) : cohérente avec `sigmoid(cosine)` du Siamese, invariante à la norme, espace structuré par angle.

## 6. MIT mapping
- **MIT L1 :** BCE, Focal Loss, Label Smoothing, Empirical Loss (`reduction=mean`), stabilité numérique (clamp), backpropagation.
- **MIT L2 :** Contrastive Loss, Triplet Loss, metric learning, distance cosine, normalisation L2 des embeddings.

## 7. Tests
Bloc `__main__` avec **10 tests** (T1→T10) : valeur numérique BCE = `-log(0.9)` (T1), effet du label smoothing (T2), présence du gradient BCE (T3), `Focal(γ=0) ≡ BCE` (T4), `Focal(γ=2)` down-weight les exemples faciles (T5), Contrastive match embeddings identiques ⇒ loss ≈ 0 (T6), Contrastive non-match embeddings opposés ⇒ loss ≈ 0 (T7), Triplet anchor=pos / anchor≠neg ⇒ loss ≈ 0 (T8), gradient Triplet présent et non-NaN (T9), `build_loss` pour les 4 losses + `LossError` + `get_params()` (T10).
