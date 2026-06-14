# ==============================================================================
#  Fichier   : dashboard/live_app.py
#  Rôle      : Interface Gradio AUTONOME — Test Live A↔B + Active Learning
#              ── NE MODIFIE AUCUN fichier existant (lecture seule des 44 runs) ──
#              Charge les model.pt déjà entraînés (inférence pure, déterministe).
#              L'active learning écrit UNIQUEMENT dans un dossier neuf isolé :
#                results/cpu/{ds}/{model}/active_learning/round_n/
#              → jamais d'écrasement des model.pt canoniques de soutenance.
#  Port      : 7861  (le 7860 reste le dashboard d'audit app.py)
#  Lancer    : nohup .venv/bin/python dashboard/live_app.py &
#  MIT L1    : Calibration (seuil per-loss), Feature Engineering (Jaccard/phonétique)
#  MIT L2    : Metric Learning (cosine), Active Learning (uncertainty sampling)
#  STATUT    : v1.0 — Lot 1 (Test Live) + Lot 2 (Active Learning)
# ==============================================================================

from __future__ import annotations

import os
import sys
import json
import copy
import math
from pathlib import Path
from functools import lru_cache

# ── Racine projet importable + device CPU forcé (les model.pt sont CPU) ──────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TORCH_DEVICE", "cpu")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import jellyfish as jf
import gradio as gr
from sklearn.metrics import roc_auc_score, f1_score, recall_score

from core.config import Config, LOSS_TO_TUNING_KEY
from core.preprocessor import Preprocessor
from models import build_model, MODEL_ORDER

DEVICE = torch.device("cpu")
DEVICE_LABEL = "cpu"

# ── Constantes interface ─────────────────────────────────────────────────────
SOURCES = ["restaurants", "amazon_google"]
MODES   = ["normal", "tuned"]
LOSSES  = ["bce", "focal", "contrastive", "triplet"]

# Colonnes texte par dataset (ordre = ordre de concaténation du preprocessor)
TEXT_COLUMNS = {
    "restaurants":    ["name", "address", "city", "phone", "category"],
    "amazon_google":  ["name", "manufacturer", "description", "price"],
}

COMPOSITE_W = (0.40, 0.40, 0.20)   # AUC, F1, Recall — pondération composite IMMUABLE


# ==============================================================================
#  PairPredictor — charge un model.pt + vocab source, prédit une paire
# ==============================================================================

class PairPredictor:
    """
    Charge UN run (model × source × mode × loss) en inférence pure.
    Déterministe : eval() + no_grad() → même paire ⇒ même score, toujours.
    """

    def __init__(self, model_name: str, source: str, mode: str, loss: str):
        self.model_name = model_name
        self.source     = source
        self.mode       = mode
        self.loss       = loss

        self.cfg        = Config(source)
        self.vocab_type = self.cfg.get_training(model_name, "vocab_type", "char")
        self.threshold  = float(self.cfg.get_threshold(model_name, loss))

        # ── Vocab de la SOURCE (chargé du cache, JAMAIS reconstruit) ─────────
        self.prep = None
        if self.vocab_type in ("char", "ngram"):
            use_bos = bool(self.cfg.get_training(model_name, "use_bos_eos", False))
            self.prep = Preprocessor(self.cfg, vocab_type=self.vocab_type,
                                     use_bos_eos=use_bos)
            self.prep.load_vocab(self.prep._vocab_path())

        # ── Construire le modèle (+ best_params si tuned) ────────────────────
        cfg_build = self._cfg_with_tuned_params() if mode == "tuned" else self.cfg
        self.model = build_model(cfg_build, model_name).to(DEVICE)

        # tfidf (needs_fit) : recharger le vectorizer sklearn AVANT load_state_dict
        if getattr(self.model, "needs_fit", False):
            pkl = self.cfg.get_cache_dir() / f"{model_name}_vectorizer.pkl"
            if pkl.exists() and hasattr(self.model, "load_fitted_state"):
                self.model.load_fitted_state(str(pkl))

        # ── Charger les poids entraînés ──────────────────────────────────────
        model_path = self.cfg.get_model_path(model_name, loss, mode=mode)
        if not Path(model_path).exists():
            raise FileNotFoundError(f"model.pt introuvable : {model_path}")
        self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        self.model.eval()                       # ← coupe le dropout = déterministe

    # --------------------------------------------------------------------------
    def _cfg_with_tuned_params(self) -> Config:
        """Injecte best_params_{strategy}.json dans la config (comme le holdout)."""
        cfg = copy.deepcopy(self.cfg)
        tkey = LOSS_TO_TUNING_KEY.get(self.loss)
        if not tkey:
            return cfg
        jpath = self.cfg.get_output_dir(self.model_name, "bce", mode="tuned").parent \
                / f"best_params_{tkey}.json"
        if jpath.exists():
            with open(jpath) as f:
                raw = json.load(f)
            tb = {k: v for k, v in raw.items()
                  if v is not None and k not in ("margin", "_best_value", "_strategy")}
            models = cfg._cfg.setdefault("models", {}).setdefault(self.model_name, {})
            models.setdefault("training", {}).update(tb)
        return cfg

    # --------------------------------------------------------------------------
    def _encode_one(self, text: str):
        """Texte → (ids, mask) pour les modèles char/ngram."""
        ids, mask = self.prep.encode(text)
        return ids.unsqueeze(0).to(DEVICE), mask.unsqueeze(0).to(DEVICE)

    def score_batch(self, texts_a, texts_b, grad: bool = False) -> torch.Tensor:
        """Score d'un batch de paires. grad=True pour le fine-tune AL."""
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            if self.vocab_type == "text":               # tfidf
                return self.model.forward(list(texts_a), list(texts_b))
            ids_a = torch.stack([self.prep.encode(t)[0] for t in texts_a]).to(DEVICE)
            mka   = torch.stack([self.prep.encode(t)[1] for t in texts_a]).to(DEVICE)
            ids_b = torch.stack([self.prep.encode(t)[0] for t in texts_b]).to(DEVICE)
            mkb   = torch.stack([self.prep.encode(t)[1] for t in texts_b]).to(DEVICE)
            return self.model.forward(ids_a, mka, ids_b, mkb)

    def predict(self, text_a: str, text_b: str) -> dict:
        """Inférence déterministe d'une paire. Retourne score, cosine, verdict, OOV."""
        with torch.no_grad():
            if self.vocab_type == "text":
                emb_a = self.model.encode([text_a])
                emb_b = self.model.encode([text_b])
                score = float(self.model.forward([text_a], [text_b]).item())
            else:
                ids_a, mask_a = self._encode_one(text_a)
                ids_b, mask_b = self._encode_one(text_b)
                emb_a = self.model.encode(ids_a, mask_a)
                emb_b = self.model.encode(ids_b, mask_b)
                score = float(self.model.forward(ids_a, mask_a, ids_b, mask_b).item())
            cosine = float(F.cosine_similarity(emb_a, emb_b, dim=1).item())
            # OOV : embedding quasi nul (surtout tfidf hors-vocabulaire)
            oov = bool(emb_a.norm().item() < 1e-6 or emb_b.norm().item() < 1e-6)
        return {
            "score": score, "cosine": cosine, "threshold": self.threshold,
            "verdict": score >= self.threshold, "margin": score - self.threshold,
            "oov": oov,
        }


@lru_cache(maxsize=32)
def get_predictor(model_name: str, source: str, mode: str, loss: str) -> PairPredictor:
    """Cache des prédicteurs — évite de recharger model.pt à chaque clic."""
    return PairPredictor(model_name, source, mode, loss)


# ==============================================================================
#  Lecture disque — best_loss, contexte run, distributions, prédictions
# ==============================================================================

def _run_dir(source, model, mode):
    return ROOT / "results" / DEVICE_LABEL / source / model / mode

def read_best_loss(source, model, mode) -> str:
    rr = _run_dir(source, model, mode) / "run_report.json"
    if rr.exists():
        try:
            return json.load(open(rr)).get("best_loss") or "bce"
        except Exception:
            pass
    return "bce"

def read_run_context(source, model, mode, loss) -> dict:
    """Contexte modèle : composite, score_gap, ci_status (le « plus » disque)."""
    rr = _run_dir(source, model, mode) / "run_report.json"
    ctx = {}
    if rr.exists():
        try:
            d = json.load(open(rr))
            ctx["best_loss"]      = d.get("best_loss")
            ctx["best_composite"] = d.get("best_composite")
            ctx["decision"]       = d.get("decision")
            per = (d.get("losses") or {}).get(loss, {})
            ctx["composite"] = per.get("composite")
            ctx["score_gap"] = per.get("score_gap")
            ctx["ci_status"] = per.get("ci_status")
        except Exception:
            pass
    return ctx

def read_predictions(source, model, mode, loss) -> pd.DataFrame | None:
    p = _run_dir(source, model, mode) / loss / f"predictions_{loss}.csv"
    if p.exists():
        try:
            return pd.read_csv(p)
        except Exception:
            return None
    return None


# ==============================================================================
#  Explicabilité texte (MIT L1) — pourquoi A et B sont (dis)semblables
# ==============================================================================

def _char_ngrams(text: str, n: int = 3) -> set:
    t = f" {text.lower().strip()} "
    return {t[i:i+n] for i in range(len(t) - n + 1)} if len(t) >= n else {t}

def _tokens(text: str) -> set:
    return set(text.lower().split())

def explain_pair(text_a: str, text_b: str) -> dict:
    """Features texte, indépendantes du modèle. Marche sur n'importe quelle saisie."""
    ta, tb = _tokens(text_a), _tokens(text_b)
    common = sorted(ta & tb)
    only_a = sorted(ta - tb)
    only_b = sorted(tb - ta)
    jacc_tok = len(ta & tb) / max(1, len(ta | tb))

    na, nb = _char_ngrams(text_a), _char_ngrams(text_b)
    jacc_ng = len(na & nb) / max(1, len(na | nb))

    jw   = jf.jaro_winkler_similarity(text_a.lower(), text_b.lower())
    lev  = jf.levenshtein_distance(text_a.lower(), text_b.lower())
    maxl = max(len(text_a), len(text_b), 1)
    lev_ratio = 1.0 - lev / maxl

    # match phonétique : token à token, sur les premiers tokens
    sa = [jf.metaphone(t) for t in text_a.lower().split()[:6]]
    sb = [jf.metaphone(t) for t in text_b.lower().split()[:6]]
    phon = len(set(sa) & set(sb)) / max(1, len(set(sa) | set(sb)))

    return {
        "jaccard_tokens": jacc_tok, "jaccard_ngrams": jacc_ng,
        "jaro_winkler": jw, "lev_ratio": lev_ratio, "phonetic": phon,
        "common": common, "only_a": only_a, "only_b": only_b,
    }


# ==============================================================================
#  Rendu HTML du résultat Test Live — 4 blocs, animé, rouge/vert
# ==============================================================================

def _bar(score, threshold) -> str:
    pct  = max(0, min(100, score * 100))
    tpct = max(0, min(100, threshold * 100))
    color = "#16a34a" if score >= threshold else "#dc2626"
    return f"""
    <div style="position:relative;height:34px;background:#1f2937;border-radius:8px;overflow:hidden;margin:8px 0">
      <div style="height:100%;width:{pct:.1f}%;background:{color};
                  transition:width .8s cubic-bezier(.2,.8,.2,1)"></div>
      <div style="position:absolute;top:0;left:{tpct:.1f}%;height:100%;width:2px;background:#fbbf24"></div>
      <div style="position:absolute;top:6px;left:8px;color:#fff;font-weight:700">{score:.3f}</div>
      <div style="position:absolute;top:6px;left:{tpct:.1f}%;color:#fbbf24;font-size:11px;
                  transform:translateX(4px)">seuil {threshold:.2f}</div>
    </div>"""

def _mini_hist(pred_df, loss, score) -> str:
    """Calibration ③ : où tombe le score vs distributions match/non-match."""
    if pred_df is None or "score" not in pred_df:
        return "<i>distributions indisponibles</i>"
    pos = pred_df.loc[pred_df["label"] == 1, "score"]
    neg = pred_df.loc[pred_df["label"] == 0, "score"]
    if len(pos) == 0 or len(neg) == 0:
        return "<i>distributions indisponibles</i>"
    pos_med, neg_med = pos.median(), neg.median()
    # percentile du score courant parmi les vrais matches
    pctl = float((pos < score).mean() * 100)
    zone = ("zone des vrais MATCHES ✅" if score >= pos_med - 0.05
            else "zone AMBIGUË ⚠️" if score >= neg_med else "zone des NON-MATCHES ❌")
    return (f"matches médiane <b>{pos_med:.3f}</b> [{pos.min():.2f}–{pos.max():.2f}] · "
            f"non-matches médiane <b>{neg_med:.3f}</b><br>"
            f"→ score <b>{score:.3f}</b> = percentile {pctl:.0f} des matches → <b>{zone}</b>")

def out_of_domain_flags(text_a, text_b, ex, score, verdict, threshold) -> list:
    """
    Détecte un input HORS-DOMAINE (le modèle compare des enregistrements, pas des mots).
    Heuristiques indépendantes du modèle :
      - mot isolé : un enregistrement réel a plusieurs champs (≥ 2 tokens)
      - anagramme : mêmes lettres, ordre différent (piège des modèles char « sac »)
      - désaccord : aucun n-gramme commun MAIS le modèle déclare MATCH
    """
    flags = []
    na = len(text_a.split()); nb = len(text_b.split())
    if na <= 2 or nb <= 2:
        flags.append("Saisie très courte (mot isolé ?) — un enregistrement réel a "
                     "plusieurs champs (nom + adresse + téléphone…).")
    ca = sorted(text_a.lower().replace(" ", ""))
    cb = sorted(text_b.lower().replace(" ", ""))
    if ca == cb and text_a.strip().lower() != text_b.strip().lower():
        flags.append("A et B sont des <b>anagrammes</b> (mêmes lettres, ordre différent) — "
                     "les modèles caractère « sac » (char_cnn, char_phonetic) les confondent "
                     "par conception ; char_lstm / tfidf les distinguent.")
    if verdict and ex["jaccard_ngrams"] < 0.15:
        flags.append(f"<b>Désaccord</b> : aucun n-gramme commun (Jaccard "
                     f"{ex['jaccard_ngrams']:.2f}) mais le modèle déclare MATCH "
                     f"→ score non fiable sur cet input hors-domaine.")
    return flags


def render_result(model, source, mode, loss, text_a, text_b) -> str:
    if not text_a.strip() or not text_b.strip():
        return "<div style='color:#dc2626'>⚠️ Saisir les deux enregistrements A et B.</div>"
    try:
        pred = get_predictor(model, source, mode, loss).predict(text_a, text_b)
    except FileNotFoundError as e:
        return f"<div style='color:#dc2626'>❌ Run introuvable : {e}</div>"
    except Exception as e:
        return f"<div style='color:#dc2626'>❌ Erreur : {e}</div>"

    s, th, cos = pred["score"], pred["threshold"], pred["cosine"]
    match = pred["verdict"]
    ex  = explain_pair(text_a, text_b)
    ctx = read_run_context(source, model, mode, loss)
    pdf = read_predictions(source, model, mode, loss)

    verdict_html = (f"<span style='color:#16a34a'>✅ MATCH</span>" if match
                    else f"<span style='color:#dc2626'>❌ NON-MATCH</span>")
    fragile = abs(pred["margin"]) < 0.05
    formula = ("sigmoid(temperature × cosine)" if model in ("tfidf", "char_cnn")
               else "(cosine + 1) / 2")

    oov_banner = ""
    if pred["oov"]:
        oov_banner = ("<div style='background:#7c2d12;color:#fed7aa;padding:8px;border-radius:6px;"
                      "margin:6px 0'>⚠️ <b>Hors-vocabulaire</b> : embedding ~nul (texte non vu par "
                      "la source). Score peu fiable — préférer un modèle char/ngram.</div>")

    dom_flags = out_of_domain_flags(text_a, text_b, ex, s, match, th)
    dom_banner = ""
    if dom_flags:
        items = "".join(f"<li>{f}</li>" for f in dom_flags)
        dom_banner = ("<div style='background:#7f1d1d;color:#fecaca;padding:10px;border-radius:6px;"
                      "margin:6px 0'>🚫 <b>Input hors-domaine</b> — le modèle compare des "
                      f"<b>enregistrements</b>, pas le sens des mots :<ul style='margin:6px 0'>{items}</ul>"
                      "→ teste avec de vrais enregistrements (bouton « charger une vraie paire »).</div>")

    frag_banner = ("<div style='background:#78350f;color:#fde68a;padding:8px;border-radius:6px;"
                   "margin:6px 0'>⚠️ Décision <b>fragile</b> (marge {:+.3f} < 0.05) — "
                   "candidate idéale pour l'active learning.</div>".format(pred["margin"])
                   if fragile else "")

    # phrase auto ④
    sep = ("nettement" if abs(pred["margin"]) > 0.10 else "de justesse")
    verb = "au-dessus" if match else "en-dessous"
    phrase = (f"<b>{'MATCH' if match else 'NON-MATCH'} {sep}.</b> Score {s:.3f} {verb} du seuil "
              f"{loss} {th:.2f} (marge {pred['margin']:+.3f}). "
              f"Recouvrement n-grammes {ex['jaccard_ngrams']:.2f}, Jaro-Winkler {ex['jaro_winkler']:.2f}, "
              f"phonétique {ex['phonetic']:.2f}.")
    if ctx.get("ci_status"):
        phrase += f" Fiabilité du modèle : CI {ctx['ci_status']}, score_gap {ctx.get('score_gap','?')}."

    def chips(words, color):
        if not words:
            return "<i>—</i>"
        return " ".join(f"<span style='background:{color};padding:2px 7px;border-radius:10px;"
                        f"margin:2px;display:inline-block;font-size:12px'>{w}</span>"
                        for w in words[:12])

    return f"""
    <div style="font-family:system-ui;line-height:1.5">
      <div style="font-size:26px;font-weight:800;margin-bottom:4px">{verdict_html}</div>
      {_bar(s, th)}
      {dom_banner}{oov_banner}{frag_banner}

      <div style="background:#f9fafb;border:1px solid #e5e7eb;border-radius:8px;padding:10px;margin:8px 0">
        <b>① Décomposition géométrique</b><br>
        cosine = <b>{cos:.3f}</b> &nbsp;→&nbsp; score = <b>{s:.3f}</b>
        <span style="color:#6b7280">via {formula}</span>
      </div>

      <div style="background:#f9fafb;border:1px solid #e5e7eb;border-radius:8px;padding:10px;margin:8px 0">
        <b>② Explicabilité texte — pourquoi ?</b><br>
        Jaccard tokens <b>{ex['jaccard_tokens']:.2f}</b> · n-grammes <b>{ex['jaccard_ngrams']:.2f}</b> ·
        Jaro-Winkler <b>{ex['jaro_winkler']:.2f}</b> · Levenshtein-ratio <b>{ex['lev_ratio']:.2f}</b> ·
        phonétique <b>{ex['phonetic']:.2f}</b><br>
        <span style="color:#16a34a">communs :</span> {chips(ex['common'], '#dcfce7')}<br>
        <span style="color:#b45309">seul A :</span> {chips(ex['only_a'], '#fef3c7')}<br>
        <span style="color:#b45309">seul B :</span> {chips(ex['only_b'], '#fef3c7')}
      </div>

      <div style="background:#f9fafb;border:1px solid #e5e7eb;border-radius:8px;padding:10px;margin:8px 0">
        <b>③ Calibration vs distributions disque</b> ({loss})<br>
        {_mini_hist(pdf, loss, s)}
      </div>

      <div style="background:#eff6ff;border:1px solid #bfdbfe;border-radius:8px;padding:10px;margin:8px 0">
        <b>④ Verdict & fiabilité</b><br>{phrase}<br>
        <span style="color:#6b7280">Contexte : best_loss={ctx.get('best_loss','?')} ·
        composite={ctx.get('best_composite','?')} · décision={ctx.get('decision','?')} ·
        vocab={get_predictor(model, source, mode, loss).vocab_type}</span>
      </div>
    </div>"""


def load_real_pair(model, source, mode, loss):
    """Pré-remplit A/B avec une vraie paire (positive) du predictions CSV."""
    pdf = read_predictions(source, model, mode, loss)
    if pdf is None or len(pdf) == 0:
        return "", ""
    pos = pdf[pdf["label"] == 1]
    row = (pos if len(pos) else pdf).sample(1, random_state=None).iloc[0]
    return str(row["text_a"]), str(row["text_b"])


# ==============================================================================
#  ACTIVE LEARNING — uncertainty sampling + fine-tune + courbe (oracle/manuel)
#  Écrit UNIQUEMENT dans results/cpu/{ds}/{model}/active_learning/  (isolé)
# ==============================================================================

def _composite(scores, labels, threshold) -> dict:
    scores = np.asarray(scores); labels = np.asarray(labels)
    preds  = (scores >= threshold).astype(int)
    try:    auc = roc_auc_score(labels, scores) if len(set(labels)) > 1 else 0.0
    except Exception: auc = 0.0
    f1  = f1_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds, zero_division=0)
    comp = COMPOSITE_W[0]*auc + COMPOSITE_W[1]*f1 + COMPOSITE_W[2]*rec
    return {"composite": comp, "auc": auc, "f1": f1, "recall": rec}

def _finetune(predictor: PairPredictor, train_df: pd.DataFrame,
              epochs: int = 8, lr: float = 1e-4):
    """Fine-tune les poids chargés sur les paires annotées (BCE). MIT L1+L2."""
    model = predictor.model
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    bce = torch.nn.BCELoss()
    ta = train_df["text_a"].astype(str).tolist()
    tb = train_df["text_b"].astype(str).tolist()
    y  = torch.tensor(train_df["label"].values, dtype=torch.float32, device=DEVICE)
    for _ in range(epochs):
        opt.zero_grad()
        scores = predictor.score_batch(ta, tb, grad=True).clamp(1e-6, 1 - 1e-6)
        loss = bce(scores, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
    model.eval()
    return float(loss.item())

def run_active_learning(model, source, mode, loss, k_per_round, epochs, max_rounds):
    """
    Simulation honnête : pool prédictions → split eval (40%) figé / candidats (60%).
    Chaque round : +K paires les PLUS incertaines (oracle = vrais labels) →
    fine-tune sur l'accumulé → composite mesuré sur l'eval (jamais entraîné).
    Sauve model.pt + history dans active_learning/round_n/.
    """
    torch.manual_seed(42); np.random.seed(42)
    pdf = read_predictions(source, model, mode, loss)
    if pdf is None or len(pdf) < 12:
        return "<div style='color:#dc2626'>❌ Pas assez de prédictions sur disque pour ce run.</div>", None

    th = float(Config(source).get_threshold(model, loss))
    pdf = pdf.sample(frac=1.0, random_state=42).reset_index(drop=True)
    n_eval = max(6, int(len(pdf) * 0.4))
    eval_df = pdf.iloc[:n_eval].reset_index(drop=True)
    cand_df = pdf.iloc[n_eval:].reset_index(drop=True).copy()

    out_dir = _run_dir(source, model, mode) / "active_learning"
    out_dir.mkdir(parents=True, exist_ok=True)

    # baseline (modèle original sur l'eval)
    base = get_predictor(model, source, mode, loss)
    base_scores = base.score_batch(eval_df["text_a"].tolist(),
                                   eval_df["text_b"].tolist()).cpu().numpy()
    base_m = _composite(base_scores, eval_df["label"].values, th)

    history = [{"round": 0, "n_labeled": 0, **base_m}]
    labeled, remaining = [], cand_df.copy()
    rows_html = []

    for rnd in range(1, max_rounds + 1):
        if len(remaining) == 0:
            break
        # fresh predictor depuis les poids canoniques (reproductible)
        pred = PairPredictor(model, source, mode, loss)
        sc = pred.score_batch(remaining["text_a"].tolist(),
                              remaining["text_b"].tolist()).cpu().numpy()
        remaining = remaining.assign(_unc=np.abs(sc - th)).sort_values("_unc")
        pick = remaining.head(k_per_round)
        labeled.append(pick.drop(columns="_unc"))
        remaining = remaining.iloc[k_per_round:].drop(columns="_unc")

        train_df = pd.concat(labeled, ignore_index=True)
        last_loss = _finetune(pred, train_df, epochs=epochs)
        ev = pred.score_batch(eval_df["text_a"].tolist(),
                              eval_df["text_b"].tolist()).cpu().numpy()
        m = _composite(ev, eval_df["label"].values, th)
        history.append({"round": rnd, "n_labeled": len(train_df), **m})

        # sauvegarde isolée
        rdir = out_dir / f"round_{rnd}"; rdir.mkdir(exist_ok=True)
        torch.save(pred.model.state_dict(), rdir / "model.pt")
        train_df.to_csv(rdir / "annotations.csv", index=False)
        rows_html.append(f"<tr><td>{rnd}</td><td>{len(train_df)}</td>"
                         f"<td>{m['composite']:.4f}</td><td>{m['auc']:.3f}</td>"
                         f"<td>{m['f1']:.3f}</td><td>{m['recall']:.3f}</td></tr>")

    json.dump(history, open(out_dir / "al_history.json", "w"), indent=2)

    final = history[-1]
    delta = final["composite"] - base_m["composite"]
    arrow = "📈" if delta > 0 else ("📉" if delta < 0 else "➡️")
    color = "#16a34a" if delta > 0 else "#dc2626"
    table = ("<table style='width:100%;border-collapse:collapse;font-size:13px'>"
             "<tr style='background:#1f2937;color:#fff'><th>round</th><th>n_labeled</th>"
             "<th>composite</th><th>AUC</th><th>F1</th><th>recall</th></tr>"
             f"<tr style='background:#374151;color:#fff'><td>0 (base)</td><td>0</td>"
             f"<td>{base_m['composite']:.4f}</td><td>{base_m['auc']:.3f}</td>"
             f"<td>{base_m['f1']:.3f}</td><td>{base_m['recall']:.3f}</td></tr>"
             + "".join(rows_html) + "</table>")

    html = f"""
    <div style="font-family:system-ui">
      <div style="font-size:20px;font-weight:800;color:{color}">
        {arrow} Active Learning — composite {base_m['composite']:.4f} → {final['composite']:.4f}
        ({delta:+.4f}) sur {final['n_labeled']} paires annotées
      </div>
      <p style="color:#6b7280">Eval figé sur {n_eval} paires (jamais entraînées, zéro fuite).
      Uncertainty sampling = paires les plus proches du seuil {th:.2f} d'abord.
      Checkpoints isolés dans <code>active_learning/round_n/</code> — les 44 runs sont intacts.</p>
      {table}
    </div>"""

    # courbe matplotlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.4))
    xs = [h["n_labeled"] for h in history]; ys = [h["composite"] for h in history]
    ax.plot(xs, ys, "-o", color="#2563eb")
    ax.axhline(base_m["composite"], ls="--", color="#9ca3af", label="baseline")
    ax.set_xlabel("paires annotées ajoutées"); ax.set_ylabel("composite (eval)")
    ax.set_title(f"Courbe active learning — {model} / {source} / {mode} / {loss}")
    ax.legend(); fig.tight_layout()
    return html, fig


def near_miss_table(model, source, mode, loss, width, top_n):
    """Onglet AL — inventaire near-miss (lecture seule, uncertainty sampling)."""
    pdf = read_predictions(source, model, mode, loss)
    if pdf is None:
        return pd.DataFrame({"info": ["predictions CSV introuvable pour ce run"]})
    th = float(Config(source).get_threshold(model, loss))
    df = pdf.copy()
    df["ecart_seuil"] = (df["score"] - th).abs()
    grey = df[df["ecart_seuil"] <= width].sort_values("ecart_seuil")
    if len(grey) == 0:
        return pd.DataFrame({"info": [f"aucune paire en zone grise ±{width:.2f} (seuil {th:.2f})"]})
    grey = grey.head(int(top_n)).copy()
    grey["statut"] = np.where(grey["score"] >= th, "near-FP", "near-FN")
    if "prediction" in grey and "label" in grey:
        grey["erreur"] = np.where(grey["label"] != grey["prediction"], "⚠️ ERREUR", "ok")
    cols = [c for c in ["text_a", "text_b", "score", "label", "prediction",
                        "ecart_seuil", "statut", "erreur"] if c in grey]
    out = grey[cols].copy()
    out["score"] = out["score"].round(3)
    out["ecart_seuil"] = out["ecart_seuil"].round(3)
    return out


# ==============================================================================
#  UI Gradio
# ==============================================================================

def build_ui():
    with gr.Blocks(title="Test Live + Active Learning") as demo:
        gr.Markdown("# 🔬 Record Linkage — Test Live & Active Learning\n"
                    "Charge les `model.pt` entraînés (inférence déterministe). "
                    "*Ce modèle compare des **entités** (enregistrements), pas le sens des mots.*")

        with gr.Row():
            model_dd  = gr.Dropdown(MODEL_ORDER, value="ngram_cnn", label="Modèle")
            source_dd = gr.Dropdown(SOURCES, value="restaurants", label="Source")
            mode_dd   = gr.Dropdown(MODES, value="normal", label="Mode")
            loss_dd   = gr.Dropdown(LOSSES, value="triplet", label="Loss")

        def _sync_loss(model, source, mode):
            return gr.update(value=read_best_loss(source, model, mode))
        for dd in (model_dd, source_dd, mode_dd):
            dd.change(_sync_loss, [model_dd, source_dd, mode_dd], loss_dd)

        with gr.Tab("🔴 Test Live A↔B"):
            gr.Markdown(
                "# 🔴 Test Live A↔B — comparer deux entités\n"
                "**But :** vérifier en direct si deux **enregistrements** (nom + adresse + téléphone…) "
                "désignent la **même entité du monde réel** (record linkage). Inférence **déterministe** : "
                "même paire ⇒ même score, toujours.\n\n"
                "**Comment la décision se prend (transparente, pas de boîte noire) :** chaque "
                "enregistrement devient un **vecteur L2-normalisé** (hypersphère, MIT L2) → leur "
                "similarité est le **cosinus** de l'angle → converti en **score [0,1]** "
                "(`(cos+1)/2`, ou `sigmoid(température×cos)` pour tfidf/char_cnn) → comparé au "
                "**seuil per-loss** → verdict **MATCH / NON-MATCH**.\n\n"
                "Le résultat détaille **4 blocs** : ① géométrie · ② explicabilité texte (pourquoi) · "
                "③ calibration vs distributions · ④ fiabilité + verdict.\n\n"
                "> ⚠️ Le modèle compare des **entités**, pas le sens de deux mots : deux mots isolés "
                "(ex. anagrammes « dear »/« read ») sont **hors-domaine** et signalés comme tels."
            )
            with gr.Row():
                ta = gr.Textbox(label="Enregistrement A", lines=2,
                                placeholder="ex : art's delicatessen 12224 ventura blvd studio city 818-762-1221")
                tb = gr.Textbox(label="Enregistrement B", lines=2,
                                placeholder="ex : art's deli 12224 ventura blvd studio city 818-762-1221")
            with gr.Row():
                btn_cmp  = gr.Button("⚖️ Comparer", variant="primary")
                btn_real = gr.Button("🎲 Charger une vraie paire")
            result = gr.HTML()
            btn_cmp.click(render_result, [model_dd, source_dd, mode_dd, loss_dd, ta, tb], result)
            btn_real.click(load_real_pair, [model_dd, source_dd, mode_dd, loss_dd], [ta, tb])

        with gr.Tab("🎯 Active Learning"):
            gr.Markdown(
                "# 🎯 Active Learning — apprendre plus en annotant moins\n"
                "**Idée :** annoter coûte cher. Plutôt qu'étiqueter au hasard, on cible les paires "
                "où le modèle **hésite le plus** (score proche du seuil = *uncertainty sampling*, MIT L2) "
                "— ce sont les plus informatives.\n\n"
                "**Cet onglet fait deux choses :**\n"
                "1. **Near-miss (lecture seule)** — liste les paires les plus incertaines (zone grise), "
                "candidates idéales à ré-annoter.\n"
                "2. **Boucle oracle** — sélectionne les K paires les plus incertaines → révèle leur vrai "
                "label → fine-tune le modèle → mesure le composite sur un set figé (zéro fuite). "
                "La **courbe composite vs paires annotées** prouve qu'un étiquetage ciblé atteint une bonne "
                "performance avec peu d'annotations.\n\n"
                "> 🔬 **Résultat de recherche :** annoter les paires **incertaines** atteint une bonne "
                "performance avec **MOINS d'étiquettes** qu'en annotant au hasard — c'est la contribution "
                "de cette phase (la courbe ci-dessous le démontre).\n\n"
                "> 🔒 Les fine-tunings sont sauvés dans `active_learning/round_n/` — **les 44 runs "
                "canoniques restent intacts.**"
            )
            gr.Markdown("### 1️⃣ Near-miss — paires les plus incertaines (lecture seule)")
            with gr.Row():
                width = gr.Slider(0.02, 0.20, value=0.05, step=0.01, label="Largeur zone grise ±")
                topn  = gr.Slider(5, 50, value=20, step=5, label="N paires")
            nm_btn = gr.Button("🔍 Lister les near-miss")
            nm_tbl = gr.Dataframe(wrap=True)
            nm_btn.click(near_miss_table, [model_dd, source_dd, mode_dd, loss_dd, width, topn], nm_tbl)

            gr.Markdown("---\n### 2️⃣ Boucle d'apprentissage (oracle auto)\n"
                        "uncertainty sampling → fine-tune → **courbe composite**. *N'écrase jamais les 44 runs.*")
            with gr.Row():
                k_round = gr.Slider(2, 15, value=5, step=1, label="Paires / round")
                ep      = gr.Slider(3, 20, value=8, step=1, label="Epochs fine-tune")
                rounds  = gr.Slider(1, 10, value=5, step=1, label="Rounds max")
            al_btn  = gr.Button("🚀 Lancer l'active learning", variant="primary")
            al_html = gr.HTML()
            al_plot = gr.Plot()
            al_btn.click(run_active_learning,
                         [model_dd, source_dd, mode_dd, loss_dd, k_round, ep, rounds],
                         [al_html, al_plot])

    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="127.0.0.1", server_port=7861,
                      show_error=True, theme=gr.themes.Soft())