"""Core logic for the Streamlit app (no Streamlit imports, so it is unit-testable).

CAPTCHA side : harmonise images -> preprocess -> segment -> features -> three saved
               solvers -> measured strength score; rule-based advice.
Bot side     : validate session columns -> same preprocessor as training -> saved model.
Dashboard    : combined risk = bot probability x (1 - strength / 100).
Nothing is retrained at run time: all models are loaded with joblib.
"""
import json
import re
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from . import config as C
from .bot_data import add_derived, apply_preprocessor
from .features import char_features, image_features
from .preprocess import preprocess
from .segment import segment

REPORTS = C.ROOT / "reports"
SOLVER_FILES = {"SVM": "solver_svm.joblib", "k-NN": "solver_knn.joblib",
                "Random Forest": "solver_random_forest.joblib"}
# SVM is excluded from the app's bot detector: it was trained without probability outputs
BOT_FILES = {"Random Forest": "bot_random_forest.joblib", "k-NN": "bot_knn.joblib",
             "Logistic Regression": "bot_logistic_regression.joblib"}
DERIVED = {"requests_per_minute", "mean_response_bytes"}
FACTOR_TEXT = {
    "overlap": ("Character overlap", "Overlap is {v:.2f}; raise it toward {r:.2f}."),
    "lines": ("Line noise", "{v:g} noise line(s); raise toward {r:g} strike-through lines."),
    "warp": ("Distortion", "Wave distortion is {v:g}; raise toward {r:g}."),
    "dots": ("Dot noise", "{v:g} noise dots; raise toward {r:g} for background clutter."),
    "rotation": ("Rotation", "Characters rotate by at most {v:g} degrees; raise toward {r:g}."),
    "length": ("Length", "{v:g} characters; use {r:g} to widen the search space."),
}
RISK_BANDS = [(0.10, "Low"), (0.30, "Medium"), (float("inf"), "High")]   # heuristic cut-offs


# ------------------------------------------------------------------ CAPTCHA side
@lru_cache(maxsize=1)
def load_solvers():
    missing = [f for f in SOLVER_FILES.values() if not (C.MODEL_DIR / f).exists()]
    if missing:
        raise FileNotFoundError("Missing solver files in models/: " + ", ".join(missing)
                                + ". Run `python -m src.train_solvers` first.")
    return {n: joblib.load(C.MODEL_DIR / f) for n, f in SOLVER_FILES.items()}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def to_gray(img: Image.Image):
    """Same harmonisation as training: grayscale, 200x70, dark text on light background."""
    a = np.asarray(img.convert("L").resize((C.IMG_W, C.IMG_H), Image.LANCZOS))
    inverted = bool(np.median(a) < 128)
    return (255 - a if inverted else a), inverted


def parse_label(filename: str):
    """'7GCPH.png', '12_7gcph.jpeg' -> '7GCPH'. Returns '' if nothing usable."""
    stem = re.sub(r"\.[A-Za-z0-9]+$", "", filename.rsplit("/", 1)[-1])
    m = re.match(r"^\d+_(.+)$", stem)
    return re.sub(r"[^A-Za-z0-9]", "", (m.group(1) if m else stem)).upper()


def audit_images(grays, lengths, texts=None):
    """Run the whole attack pipeline on harmonised grayscale images.

    lengths: expected number of characters per image (attacker knows the length).
    texts:   ground-truth strings (optional). Without them nothing can be scored.
    """
    solvers = load_solvers()
    X, owner, descs = [], [], []
    for i, (g, n) in enumerate(zip(grays, lengths)):
        bw, clean = preprocess(g)
        masks, natural = segment(clean, n)
        X.extend(char_features(m) for m in masks)
        owner.extend([i] * len(masks))
        descs.append(image_features(g, bw, clean, masks, natural))
    X, owner = np.stack(X), np.array(owner)
    preds = {name: m.predict(X) for name, m in solvers.items()}
    strings = {name: ["".join(p[owner == i]) for i in range(len(grays))] for name, p in preds.items()}
    out = dict(descriptors=pd.DataFrame(descs), predictions=strings)
    if texts is not None:
        rows = []
        for name, p in preds.items():
            ok_img = [strings[name][i] == texts[i] for i in range(len(grays))]
            ok_chr = [a == b for i in range(len(grays)) for a, b in zip(strings[name][i], texts[i])]
            k, n = int(sum(ok_img)), len(ok_img)
            rows.append(dict(solver=name, string_acc=k / n, char_acc=float(np.mean(ok_chr)) if ok_chr else 0.0,
                             n_correct=k, n_images=n))
        res = pd.DataFrame(rows)
        best = res.loc[res.string_acc.idxmax()]
        lo, hi = wilson(int(best.n_correct), int(best.n_images))
        out.update(table=res, best_solver=best.solver, string_acc=float(best.string_acc),
                   char_acc=float(best.char_acc), strength=100 * (1 - float(best.string_acc)),
                   ci_low=100 * (1 - hi), ci_high=100 * (1 - lo))
    return out


def benchmark():
    """Strength per difficulty level measured in the project (reports/strength_scores.csv)."""
    p = REPORTS / "strength_scores.csv"
    return pd.read_csv(p) if p.exists() else None


# ------------------------------------------------------------------ recommendations
def recommend(strength, factors=None, descriptors=None, bot_prob=None):
    """Rule-based advice mapped to weak design factors.

    factors     : generator parameters (length, rotation, overlap, dots, lines, warp, blur) when known
    descriptors : measured image descriptors (natural_segmentation, overlap_ratio, noise_pixel_ratio)
    HEURISTIC: thresholds come from our five-level ladder, where several factors rise together,
    so the individual effect of each factor has not been isolated yet.
    """
    recs = []
    ref = C.DIFFICULTY[4]        # Level 4 was the first level that resisted all three solvers
    if strength >= 85:
        recs.append(("info", "Design",
                     "Strong against our classical attack. Do not add difficulty for its own sake: "
                     "human solve rate was not measured in this project, and designs like our Level 5 "
                     "are hard for people to read. Test usability with real users."))
    else:
        prio = "high" if strength < 50 else "medium"
        if factors:
            f = factors
            gaps = sorted(((1 - f.get(k, 0) / ref[k], k) for k in FACTOR_TEXT
                           if ref[k] > 0 and f.get(k, 0) < ref[k]), reverse=True)
            bench = benchmark()
            if gaps and bench is not None and (bench.level == 4).any():
                recs.append(("info", "Target", f"Our Level 4 settings scored {bench.loc[bench.level == 4, 'strength'].iloc[0]:.0f} "
                             "against these solvers. Factors are listed from furthest below Level 4 to nearest; "
                             "human solve rate was not measured."))
            for gap, k in gaps:
                title, text = FACTOR_TEXT[k]
                recs.append(("high" if strength < 50 and gap >= 0.5 else "medium", title,
                             text.format(v=f[k], r=ref[k])))
        elif descriptors is not None and len(descriptors):
            d = descriptors
            if d.natural_segmentation.mean() > 0.5:
                recs.append((prio, "Character spacing", "Characters separate cleanly "
                             f"({d.natural_segmentation.mean():.0%} of images). Reduce spacing so characters "
                             "touch or overlap."))
            if d.overlap_ratio.mean() < 0.05:
                recs.append((prio, "Character overlap", f"Measured overlap is {d.overlap_ratio.mean():.2f}. "
                             "Increase it."))
            if d.noise_pixel_ratio.mean() < 0.05:
                recs.append((prio, "Noise", f"Little removable noise ({d.noise_pixel_ratio.mean():.3f}). "
                             "Add line and dot clutter."))
        if not recs:
            recs.append((prio, "Design", "Strength is below 85 but no single weak factor was identified; "
                         "compare your design against the Level 4 settings in the Auditor."))
    if bot_prob is not None and bot_prob >= 0.30 and strength < 50:
        recs.insert(0, ("high", "Priority",
                        "High bot exposure combined with a weak CAPTCHA: harden the CAPTCHA first and "
                        "add behavioural checks (e.g. rate limits on single-request sessions)."))
    return recs


# ------------------------------------------------------------------ bot detector
@lru_cache(maxsize=1)
def load_bot_assets():
    need = [C.MODEL_DIR / "bot_preprocessor.joblib", REPORTS / "bot_best_params.json"]
    missing = [p.name for p in need if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing: " + ", ".join(missing) + ". Run bot_data and train_bot_models first.")
    pre = joblib.load(C.MODEL_DIR / "bot_preprocessor.joblib")
    feats = json.load(open(REPORTS / "bot_best_params.json"))["features"]
    return pre, feats


@lru_cache(maxsize=4)
def load_bot_model(name):
    p = C.MODEL_DIR / BOT_FILES[name]
    if not p.exists():
        raise FileNotFoundError(f"Missing models/{p.name}. Run `python -m src.train_bot_models` first.")
    return joblib.load(p)


def required_columns():
    _, feats = load_bot_assets()
    req = {f[:-8] if f.endswith("_missing") else f for f in feats} - DERIVED
    if any(f in DERIVED for f in feats):
        req |= {"NUMBER_OF_REQUESTS", "TOTAL_DURATION", "DATA"}
    return sorted(req)


def predict_sessions(df: pd.DataFrame, model_name: str):
    """Return bot probability per session (same cleaning as training)."""
    pre, feats = load_bot_assets()
    missing = [c for c in required_columns() if c not in df.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))
    work = df.copy()
    for c in pre["cols"]:                       # columns the selected model does not use
        if c not in work.columns:
            work[c] = pre["median"][c]
    for c in set(pre["cols"]) | set(required_columns()):
        if c not in DERIVED:
            work[c] = pd.to_numeric(work[c], errors="coerce")
    work = add_derived(work)
    X = apply_preprocessor(work, pre)[feats]
    return load_bot_model(model_name).predict_proba(X.values)[:, 1]


def demo_sessions(n=500, seed=C.SEED):
    """Random sample of Zenodo sessions for the demo. Only sessions from the held-out TEST split
    are used (when the split file exists), so accuracy shown in the app is not inflated by
    sessions the models were trained on."""
    p = C.DATA_DIR / "raw" / "simple_features.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    split_file = C.DATA_DIR / "processed" / "bot_sessions_clean.csv"
    if split_file.exists():
        s = pd.read_csv(split_file, usecols=["ID", "split"])
        d = d[d.ID.isin(s.loc[s.split == "test", "ID"])]
    return d.sample(min(n, len(d)), random_state=seed).reset_index(drop=True)


# ------------------------------------------------------------------ dashboard
def combined_risk(bot_prob: float, strength: float):
    """Risk = bot probability x (1 - strength / 100), as specified in the project report."""
    r = float(bot_prob) * (1 - float(strength) / 100)
    band = next(name for cut, name in RISK_BANDS if r < cut)
    return r, band