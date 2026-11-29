"""Step 6a: statistical significance of model differences (report Section 11.3).

    python -m src.significance

BOT DETECTOR - uses the 10 CV fold scores saved by train_bot_models (same folds
for every model, so scores are paired):
  * Friedman test across all four models (+ mean ranks)
  * pairwise paired t-test, Nadeau-Bengio corrected t-test (CV folds share
    training data, so the plain t-test is over-confident), Wilcoxon signed-rank
  * Holm correction over the 6 pairwise comparisons (post-hoc, Demsar 2006)
CAPTCHA SOLVERS - exact McNemar test on per-image full-string correctness of the
three solvers on the same test images, per difficulty level, Holm-corrected.
Outputs: reports/bot_significance.csv, bot_friedman.csv, captcha_mcnemar.csv,
         figure 14_cv_f1_by_model.png
"""
import itertools
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C

REPORTS = C.ROOT / "reports"
FEAT = C.DATA_DIR / "features"
K = 10
NB_FACTOR = 1 / K + 1 / (K - 1)          # Nadeau-Bengio: 1/k + n_test/n_train
SOLVERS = {"SVM": "solver_svm.joblib", "k-NN": "solver_knn.joblib",
           "Random Forest": "solver_random_forest.joblib"}


def par_predict(model, X):
    """SVC predicts on one core; split the work across all cores."""
    steps = getattr(model, "steps", None)
    if not steps or steps[-1][0] != "svc" or len(X) < 2000:
        return model.predict(X)
    chunks = [c for c in np.array_split(X, 2 * (os.cpu_count() or 2)) if len(c)]
    return np.concatenate(Parallel(n_jobs=-1)(delayed(model.predict)(c) for c in chunks))


def holm(p):
    p = np.asarray(p, float)
    order, m = np.argsort(p), len(p)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def bot_tests():
    folds = pd.read_csv(REPORTS / "bot_cv_folds.csv")
    pairs_all, fried = [], []
    for metric in ("f1", "pr_auc"):
        wide = folds.pivot(index="fold", columns="model", values=metric)
        models = list(wide.columns)
        chi, p = stats.friedmanchisquare(*[wide[m] for m in models])
        ranks = wide.rank(axis=1, ascending=False).mean()
        fried.append(dict(metric=metric, chi2=chi, p_value=p,
                          **{f"mean_rank_{m}": ranks[m] for m in models}))
        rows = []
        for a, b in itertools.combinations(models, 2):
            d = wide[a] - wide[b]
            _, p_t = stats.ttest_rel(wide[a], wide[b])
            var = d.var(ddof=1)
            p_c = 2 * stats.t.sf(abs(d.mean()) / np.sqrt(NB_FACTOR * var), K - 1) if var > 0 else 0.0
            try:
                p_w = stats.wilcoxon(wide[a], wide[b]).pvalue
            except ValueError:
                p_w = 1.0
            rows.append(dict(metric=metric, model_a=a, model_b=b, mean_diff=d.mean(),
                             p_ttest=p_t, p_ttest_corrected=p_c, p_wilcoxon=p_w))
        df = pd.DataFrame(rows)
        df["p_wilcoxon_holm"] = holm(df.p_wilcoxon)
        df["p_corrected_holm"] = holm(df.p_ttest_corrected)
        pairs_all.append(df)
    pairs, fried = pd.concat(pairs_all), pd.DataFrame(fried)
    pairs.to_csv(REPORTS / "bot_significance.csv", index=False)
    fried.to_csv(REPORTS / "bot_friedman.csv", index=False)

    print("BOT DETECTOR - Friedman test across the 4 models")
    print(fried.round(4).to_string(index=False))
    for metric in ("f1", "pr_auc"):
        print(f"\nPairwise comparisons on {metric.upper()} (a - b; Holm over 6 pairs):")
        print(pairs[pairs.metric == metric].drop(columns="metric").round(4).to_string(index=False))

    f1 = folds.pivot(index="fold", columns="model", values="f1")
    order = f1.mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.boxplot([f1[m] for m in order], tick_labels=list(order))
    for i, m in enumerate(order, 1):
        ax.scatter(np.full(len(f1), i), f1[m], s=12, alpha=.5, color="k", zorder=3)
    ax.set(ylabel="F1 per CV fold", title="10-fold cross-validation F1 by model")
    ax.tick_params(axis="x", labelsize=8); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "14_cv_f1_by_model.png", dpi=150)
    plt.close(fig)


def captcha_tests():
    d = np.load(FEAT / "char_features.npz")
    imgs = pd.read_csv(FEAT / "image_features.csv")
    X, y, img_id = d["X"], d["y"], d["img_id"]
    te = imgs.split.values[img_id] == "test"
    ok = {}
    for name, f in SOLVERS.items():
        pred = par_predict(joblib.load(C.MODEL_DIR / f), X[te])
        ok[name] = pd.Series(pred == y[te]).groupby(img_id[te]).all()
    df = pd.DataFrame(ok)
    df["level"] = imgs.level.values[df.index.values]
    rows = []
    for lv in sorted(df.level.unique()):
        sub = df[df.level == lv]
        for a, b in itertools.combinations(SOLVERS, 2):
            only_a, only_b = int((sub[a] & ~sub[b]).sum()), int((~sub[a] & sub[b]).sum())
            n = only_a + only_b
            p = 1.0 if n == 0 else stats.binomtest(min(only_a, only_b), n, 0.5).pvalue
            rows.append(dict(level=int(lv), solver_a=a, solver_b=b, acc_a=sub[a].mean(),
                             acc_b=sub[b].mean(), only_a_right=only_a, only_b_right=only_b,
                             p_mcnemar=p))
    out = pd.DataFrame(rows)
    out["p_holm_all"] = holm(out.p_mcnemar)
    out.to_csv(REPORTS / "captcha_mcnemar.csv", index=False)
    print("\nCAPTCHA SOLVERS - exact McNemar test per level (Holm over all comparisons):")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    bot_tests()
    if (FEAT / "char_features.npz").exists() and all((C.MODEL_DIR / f).exists() for f in SOLVERS.values()):
        captcha_tests()
    else:
        print("\n[skip CAPTCHA tests] run build_features and train_solvers first")