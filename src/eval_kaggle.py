"""Evaluate the solvers on the Kaggle dataset.

    python -m src.eval_kaggle

(a) ZERO-SHOT: solvers trained ONLY on our generated CAPTCHAs are applied to
    the Kaggle test images (cross-style transfer, report Section 6.1 bias).
(b) RETRAINED: the same models (same tuned hyper-parameters) are re-fitted on
    the Kaggle train split and scored on its val and test splits.
Strength score for the Kaggle set = 100 x (1 - best-solver full-string accuracy),
best solver chosen on VAL, scored on TEST, exactly as for the generated levels.
"""
import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone

from . import config as C
from .train_solvers import wilson

FEAT = C.DATA_DIR / "features"
REPORTS = C.ROOT / "reports"
MODELS = {"SVM": "solver_svm.joblib", "k-NN": "solver_knn.joblib",
          "Random Forest": "solver_random_forest.joblib"}


def accuracies(pred, y, img_id):
    ok = pred == y
    s = pd.Series(ok).groupby(img_id).all()
    return float(s.mean()), int(s.sum()), int(len(s)), float(ok.mean())


def main():
    d = np.load(FEAT / "kaggle_char_features.npz")
    imgs = pd.read_csv(FEAT / "kaggle_image_features.csv")
    X, y, img_id = d["X"], d["y"], d["img_id"]
    split = imgs.split.values[img_id]
    tr, va, te = split == "train", split == "val", split == "test"
    print(f"characters  train {tr.sum()}  val {va.sum()}  test {te.sum()}")

    rows = []
    for name, fname in MODELS.items():
        path = C.MODEL_DIR / fname
        if not path.exists():
            print(f"[skip zero-shot] {path.name} not found - run src.train_solvers first")
            continue
        gen = joblib.load(path)
        known = np.isin(y[te], gen.classes_).mean()
        s, k, n, c = accuracies(gen.predict(X[te]), y[te], img_id[te])
        rows.append(dict(model=name, mode="zero-shot (generated-trained)", split="test",
                         string_acc=s, n_correct=k, n_images=n, char_acc=c, known_char_share=known))
        base = clone(gen)
        base.fit(X[tr], y[tr])
        for sp, m in (("val", va), ("test", te)):
            s, k, n, c = accuracies(base.predict(X[m]), y[m], img_id[m])
            rows.append(dict(model=name, mode="retrained on Kaggle", split=sp,
                             string_acc=s, n_correct=k, n_images=n, char_acc=c, known_char_share=1.0))
        print(f"{name:14s} done")

    res = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    res.to_csv(REPORTS / "kaggle_results.csv", index=False)

    ret = res[res["mode"] == "retrained on Kaggle"]
    best = ret[ret.split == "val"].set_index("model").string_acc.idxmax()
    t = ret[(ret.split == "test") & (ret.model == best)].iloc[0]
    lo, hi = wilson(t.n_correct, t.n_images)
    strength = dict(best_solver=best, test_string_acc=t.string_acc,
                    strength=100 * (1 - t.string_acc),
                    ci_low=100 * (1 - hi), ci_high=100 * (1 - lo))
    json.dump(strength, open(REPORTS / "kaggle_strength.json", "w"), indent=2)

    show = res[res.split == "test"].pivot(index="model", columns="mode",
                                          values=["string_acc", "char_acc"]).round(3)
    print("\nTEST accuracy on Kaggle images:\n", show.to_string())
    print(f"\nKaggle STRENGTH SCORE = {strength['strength']:.1f} "
          f"(95% CI {strength['ci_low']:.1f}-{strength['ci_high']:.1f}), best solver {best}")

    gen_path = FEAT / "image_features.csv"
    if gen_path.exists():
        g = pd.read_csv(gen_path)
        cmp = g.groupby("level")[["natural_segmentation", "overlap_ratio",
                                  "noise_pixel_ratio"]].mean()
        cmp.loc["Kaggle"] = imgs[["natural_segmentation", "overlap_ratio",
                                  "noise_pixel_ratio"]].mean()
        print("\nWHERE DOES THE KAGGLE SET SIT ON OUR DIFFICULTY SCALE?\n", cmp.round(3).to_string())

    # figure 10: transfer vs retrained
    t = res[res.split == "test"]
    modes = ["zero-shot (generated-trained)", "retrained on Kaggle"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, col, title in ((ax[0], "string_acc", "Full-string accuracy"),
                          (ax[1], "char_acc", "Character accuracy")):
        w = 0.38
        for i, mode in enumerate(modes):
            v = [t[(t.model == m) & (t["mode"] == mode)][col].mean() * 100 for m in MODELS]
            a.bar(np.arange(len(MODELS)) + (i - 0.5) * w, v, w, label=mode)
        a.set_xticks(range(len(MODELS)), list(MODELS))
        a.set(ylabel="%", title=title + " on Kaggle test set", ylim=(0, 105))
        a.grid(alpha=.3, axis="y")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    out = C.FIG_DIR / "10_kaggle_transfer.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()