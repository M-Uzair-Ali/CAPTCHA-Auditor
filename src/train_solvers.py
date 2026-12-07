"""Step 3: train SVM / k-NN / Random Forest character solvers and turn their
success rates into a CAPTCHA strength score per difficulty level.

    python -m src.train_solvers

Protocol
  * Train split (default --train-on all): every character the segmenter outputs,
    labelled by position. This models an attacker who trains on their own
    segmentation errors and gives the STRONGER attack, so strength scores are
    conservative. --train-on natural keeps only images whose connected
    components matched the length (cleaner labels, weaker attack): an ablation.
  * Hyper-parameters: grid search, 3-fold CV, on a stratified subsample of the
    TRAIN split only. Val/test are never used for tuning.
  * Evaluation: every val/test image, every level, forced segmentation included
    (a segmentation failure counts as a solver failure).
  * Best solver per level is chosen on the VALIDATION split; the strength score
    is computed from that solver's TEST full-string accuracy:
        strength = 100 * (1 - best_solver_full_string_accuracy)
"""
import argparse
import json
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config as C

FEAT = C.DATA_DIR / "features"
REPORTS = C.ROOT / "reports"


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def candidates():
    return {
        "SVM": (make_pipeline(StandardScaler(), SVC(kernel="rbf", cache_size=1000,
                                                    random_state=C.SEED)),
                {"svc__C": [1, 10], "svc__gamma": ["scale", 0.001]}),
        "k-NN": (make_pipeline(StandardScaler(), KNeighborsClassifier(weights="distance")),
                 {"kneighborsclassifier__n_neighbors": [3, 5, 9]}),
        "Random Forest": (RandomForestClassifier(n_jobs=-1, random_state=C.SEED),
                {"n_estimators": [100], "max_depth": [20],
                    "min_samples_leaf": [5]}),
    }


def per_image(pred, y, img_id, level):
    df = pd.DataFrame({"img": img_id, "ok": pred == y, "level": level})
    string = df.groupby("img").agg(ok=("ok", "all"), level=("level", "first"))
    s = string.groupby("level").ok.agg(["sum", "count"])
    c = df.groupby("level").ok.mean()
    return s, c


def main(train_on="all", tune_n=6000):
    d = np.load(FEAT / "char_features.npz")
    imgs = pd.read_csv(FEAT / "image_features.csv")
    X, y, img_id, level, natural = d["X"], d["y"], d["img_id"], d["level"], d["natural"]
    split = imgs.split.values[img_id]

    tr = (split == "train") & (natural if train_on == "natural" else True)
    Xtr, ytr = X[tr], y[tr]
    print(f"training characters ({train_on}): {len(ytr)} of {(split == 'train').sum()}")

    # stratified subsample for the (expensive) grid search
    if len(ytr) > tune_n:
        Xt, _, yt, _ = train_test_split(Xtr, ytr, train_size=tune_n,
                                        stratify=ytr, random_state=C.SEED)
    else:
        Xt, yt = Xtr, ytr

    rows, timing, fitted = [], [], {}
    for name, (est, grid) in candidates().items():
        gs = GridSearchCV(est, grid, cv=3, scoring="accuracy", n_jobs=-1).fit(Xt, yt)
        model = gs.best_estimator_
        t0 = time.time(); model.fit(Xtr, ytr); train_t = time.time() - t0
        fitted[name] = model
        print(f"{name:14s} best params {gs.best_params_}  cv acc {gs.best_score_:.3f}  "
              f"train {train_t:.1f}s")
        joblib.dump(model, C.MODEL_DIR / f"solver_{name.lower().replace(' ', '_').replace('-', '')}.joblib",compress=3)
        for sp in ("val", "test"):
            m = split == sp
            t0 = time.time(); pred = model.predict(X[m]); inf_t = time.time() - t0
            s, c = per_image(pred, y[m], img_id[m], level[m])
            for lv in s.index:
                rows.append(dict(model=name, split=sp, level=int(lv),
                                 string_acc=s.at[lv, "sum"] / s.at[lv, "count"],
                                 n_images=int(s.at[lv, "count"]),
                                 n_correct=int(s.at[lv, "sum"]), char_acc=c.at[lv]))
            if sp == "test":
                timing.append(dict(model=name, train_time_s=train_t,
                                   inference_ms_per_char=1000 * inf_t / m.sum(),
                                   cv_acc=gs.best_score_,
                                   params=json.dumps(gs.best_params_, default=str)))

    res = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    res.to_csv(REPORTS / "captcha_solver_results.csv", index=False)
    pd.DataFrame(timing).to_csv(REPORTS / "solver_timing.csv", index=False)

    # strength score: pick best solver per level on VAL, score it on TEST
    strength = []
    for lv in sorted(res.level.unique()):
        v = res[(res.split == "val") & (res.level == lv)].set_index("model")
        best = v.string_acc.idxmax()
        t = res[(res.split == "test") & (res.level == lv) & (res.model == best)].iloc[0]
        lo, hi = wilson(t.n_correct, t.n_images)
        strength.append(dict(level=int(lv), best_solver=best, test_string_acc=t.string_acc,
                             strength=100 * (1 - t.string_acc),
                             strength_ci_low=100 * (1 - hi), strength_ci_high=100 * (1 - lo),
                             **{k: v for k, v in C.DIFFICULTY[lv].items()}))
    st = pd.DataFrame(strength)
    st.to_csv(REPORTS / "strength_scores.csv", index=False)
    json.dump(st[["level", "best_solver", "strength"]].to_dict("records"),
              open(REPORTS / "strength_scores.json", "w"), indent=2)

    show = res[res.split == "test"].pivot(index="level", columns="model", values="string_acc")
    print("\nTEST full-string accuracy:\n", show.round(3))
    show = res[res.split == "test"].pivot(index="level", columns="model", values="char_acc")
    print("\nTEST character accuracy:\n", show.round(3))
    print("\nSTRENGTH SCORE (100 x (1 - best-solver string accuracy)):")
    print(st[["level", "best_solver", "test_string_acc", "strength",
              "strength_ci_low", "strength_ci_high"]].round(3).to_string(index=False))
    print("\nTiming:\n", pd.DataFrame(timing)[["model", "train_time_s", "inference_ms_per_char"]].round(3))
    plot(res, st)


def plot(res, st):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t = res[res.split == "test"]
    for name, g in t.groupby("model"):
        ax[0].plot(g.level, 100 * g.string_acc, marker="o", label=name)
    ax[0].set(xlabel="Difficulty level", ylabel="Full-string accuracy (%)",
              title="Solver success vs difficulty (test set)", xticks=sorted(t.level.unique()))
    ax[0].legend(); ax[0].grid(alpha=.3)
    err = [np.clip(st.strength - st.strength_ci_low, 0, None),
           np.clip(st.strength_ci_high - st.strength, 0, None)]
    ax[1].bar(st.level, st.strength, yerr=err, capsize=4, color="#4c78a8")
    ax[1].set(xlabel="Difficulty level", ylabel="Strength score (0-100)",
              title="CAPTCHA strength score (95% CI)", ylim=(0, 105),
              xticks=sorted(st.level))
    ax[1].grid(alpha=.3, axis="y")
    fig.tight_layout()
    out = C.FIG_DIR / "09_solver_accuracy_vs_level.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-on", choices=["natural", "all"], default="all")
    ap.add_argument("--plot-only", action="store_true",
                    help="redraw the figure from saved CSVs without retraining")
    a = ap.parse_args()
    if a.plot_only:
        plot(pd.read_csv(REPORTS / "captcha_solver_results.csv"),
             pd.read_csv(REPORTS / "strength_scores.csv"))
    else:
        main(a.train_on)