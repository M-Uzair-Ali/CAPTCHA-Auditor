"""Step 5b: train and compare the bot detectors (report Sections 7.4, 7.5, 11).

    python -m src.train_bot_models              # ~10-20 min on a laptop
    python -m src.train_bot_models --svm-max 0  # SVM final fit on ALL training rows (slow)

Protocol (every choice uses TRAIN data only; test is touched once, at the end)
  1. Imbalance study: for each model try none / class_weight / SMOTE / random
     undersampling on a 10k training subsample A, score on VAL; keep the strategy
     with the best validation F1 per model.
  2. Hyper-parameters: 3-fold grid search on subsample A.
  3. 10-fold stratified CV on a disjoint 20k training subsample B; per-fold
     scores are saved for the significance tests of Step 6 (same folds for all
     models, so they can be compared pairwise).
  4. Final fit on the full train split (SVM capped at --svm-max rows, default
     30,000, because SVM training cost grows ~quadratically), evaluated on TEST.
  5. Isolation Forest: unsupervised anomaly detection on the same features
     (labels unseen in training), scored against the true labels on TEST.
"""
import argparse
import json
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from joblib import Parallel, delayed

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config as C
from .bot_data import LABEL, PROC

REPORTS = C.ROOT / "reports"
MODELS = ["Logistic Regression", "SVM", "k-NN", "Random Forest"]
STRATEGIES = ["none", "class_weight", "smote", "undersample"]
SCALED = {"Logistic Regression", "SVM", "k-NN"}
GRIDS = {
    "Logistic Regression": {"clf__C": [0.1, 1, 10]},
    "SVM": {"clf__C": [1, 10], "clf__gamma": ["scale", 0.01]},
    "k-NN": {"clf__n_neighbors": [3, 7, 15, 31]},
    "Random Forest": {"clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 3]},
}
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}


def log(msg):
    print(msg, flush=True)


def slug(name):
    return name.lower().replace(" ", "_").replace("-", "")


def build(name, strategy, n_jobs=1, params=None):
    cw = "balanced" if strategy == "class_weight" else None
    if name == "Logistic Regression":
        clf = LogisticRegression(max_iter=3000, class_weight=cw, random_state=C.SEED)
    elif name == "SVM":
        clf = SVC(kernel="rbf", class_weight=cw, cache_size=1000, random_state=C.SEED)
    elif name == "k-NN":
        clf = KNeighborsClassifier(weights="distance", n_jobs=n_jobs)
    else:
        clf = RandomForestClassifier(n_estimators=300, class_weight=cw,
                                     n_jobs=n_jobs, random_state=C.SEED)
    steps = []
    if name in SCALED:
        steps.append(("scale", StandardScaler()))
    if strategy == "smote":
        steps.append(("resample", SMOTE(random_state=C.SEED)))
    if strategy == "undersample":
        steps.append(("resample", RandomUnderSampler(random_state=C.SEED)))
    steps.append(("clf", clf))
    pipe = Pipeline(steps)
    if params:
        pipe.set_params(**params)
    return pipe


def scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def metrics(y, score, pred):
    return dict(accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0),
                roc_auc=roc_auc_score(y, score),
                pr_auc=average_precision_score(y, score))


def study_one(name, strategy, Xa, ya, Xv, yv):
    est = build(name, strategy)
    t0 = time.time()
    est.fit(Xa, ya)
    fit_s = time.time() - t0
    return dict(model=name, strategy=strategy, fit_s=fit_s,
                **metrics(yv, scores(est, Xv), est.predict(Xv)))


def main(svm_max=30000, cv_n=20000):
    df = pd.read_csv(PROC / "bot_sessions_clean.csv")
    try:
        sel = json.load(open(PROC / "selected_features.json"))
    except FileNotFoundError:
        raise SystemExit("Run `python -m src.bot_features` first.")
    feats = sel["final_features"]
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    Xtr, ytr = tr[feats].values, tr[LABEL].values
    Xva, yva = va[feats].values, va[LABEL].values
    Xte, yte = te[feats].values, te[LABEL].values
    log(f"{len(feats)} features | train {len(ytr)}  val {len(yva)}  test {len(yte)} "
        f"| bot share {ytr.mean():.1%}")

    # disjoint stratified subsamples of the TRAIN split
    n = len(ytr)
    na = min(10000, n // 4)
    rest, a_idx = train_test_split(np.arange(n), test_size=na, stratify=ytr,
                                   random_state=C.SEED)
    nb = min(cv_n, len(rest))
    b_idx = rest if nb == len(rest) else train_test_split(
        rest, train_size=nb, stratify=ytr[rest], random_state=C.SEED)[0]
    Xa, ya, Xb, yb = Xtr[a_idx], ytr[a_idx], Xtr[b_idx], ytr[b_idx]

    # ---- 1. imbalance study ----
    combos = [(m, s) for m in MODELS for s in STRATEGIES
              if not (m == "k-NN" and s == "class_weight")]
    log(f"\n[1/5] imbalance study: {len(combos)} fits on {len(ya)} rows, scored on val ...")
    study = pd.DataFrame(Parallel(n_jobs=-1)(
        delayed(study_one)(m, s, Xa, ya, Xva, yva) for m, s in combos))
    study.to_csv(REPORTS / "bot_imbalance_study.csv", index=False)
    best_strat = study.loc[study.groupby("model").f1.idxmax()].set_index("model").strategy.to_dict()
    log(study.pivot(index="model", columns="strategy", values="f1").round(3).to_string())
    log("chosen strategy per model (best val F1): " + str(best_strat))

    # ---- 2. tuning ----
    best_params = {}
    for name in MODELS:
        t0 = time.time()
        log(f"\n[2/5] tuning {name} ({best_strat[name]}) ...")
        gs = GridSearchCV(build(name, best_strat[name]), GRIDS[name],
                          cv=StratifiedKFold(3, shuffle=True, random_state=C.SEED),
                          scoring="f1", n_jobs=-1, refit=False).fit(Xa, ya)
        best_params[name] = gs.best_params_
        log(f"      best {gs.best_params_}  cv F1 {gs.best_score_:.3f}  ({time.time() - t0:.0f}s)")

    # ---- 3. 10-fold CV ----
    skf = StratifiedKFold(10, shuffle=True, random_state=C.SEED)
    folds = []
    for name in MODELS:
        t0 = time.time()
        log(f"\n[3/5] 10-fold CV {name} on {len(yb)} rows ...")
        cv = cross_validate(build(name, best_strat[name], params=best_params[name]),
                            Xb, yb, cv=skf, scoring=SCORING, n_jobs=-1)
        for k in range(10):
            folds.append(dict(model=name, fold=k, **{m: cv[f"test_{m}"][k] for m in SCORING}))
        log(f"      F1 {np.mean(cv['test_f1']):.3f} +/- {np.std(cv['test_f1']):.3f}  "
            f"({time.time() - t0:.0f}s)")
    pd.DataFrame(folds).to_csv(REPORTS / "bot_cv_folds.csv", index=False)

    # ---- 4. final fit + TEST ----
    rows, preds, curves, cms = [], pd.DataFrame({"ID": te.ID.values, "y_true": yte}), {}, {}
    C.MODEL_DIR.mkdir(exist_ok=True)
    for name in MODELS:
        Xf, yf = Xtr, ytr
        if name == "SVM" and svm_max and len(ytr) > svm_max:
            Xf, _, yf, _ = train_test_split(Xtr, ytr, train_size=svm_max, stratify=ytr,
                                            random_state=C.SEED)
        log(f"\n[4/5] final fit {name} on {len(yf)} rows ...")
        est = build(name, best_strat[name], n_jobs=-1, params=best_params[name])
        t0 = time.time(); est.fit(Xf, yf); train_s = time.time() - t0
        t0 = time.time(); pred = est.predict(Xte); inf_s = time.time() - t0
        s = scores(est, Xte)
        m = metrics(yte, s, pred)
        rows.append(dict(model=name, task="Bot", **m, train_s=train_s,
                         inference_ms=1000 * inf_s / len(yte), strategy=best_strat[name],
                         params=json.dumps(best_params[name], default=str), train_rows=len(yf)))
        preds[f"{name}_score"], preds[f"{name}_pred"] = s, pred
        curves[name], cms[name] = (s, pred), confusion_matrix(yte, pred)
        joblib.dump(est, C.MODEL_DIR / f"bot_{slug(name)}.joblib")
        log(f"      test F1 {m['f1']:.3f}  recall {m['recall']:.3f}  train {train_s:.1f}s")

    # ---- 5. Isolation Forest (unsupervised) ----
    log("\n[5/5] Isolation Forest (labels unseen in training) ...")
    iso = IsolationForest(n_estimators=300, contamination=float(ytr.mean()),
                          random_state=C.SEED, n_jobs=-1)
    t0 = time.time(); iso.fit(Xtr); train_s = time.time() - t0
    t0 = time.time(); raw = iso.predict(Xte); inf_s = time.time() - t0
    s, pred = -iso.score_samples(Xte), (raw == -1).astype(int)
    rows.append(dict(model="Isolation Forest (unsupervised)", task="Bot",
                     **metrics(yte, s, pred), train_s=train_s,
                     inference_ms=1000 * inf_s / len(yte), strategy="unsupervised",
                     params=json.dumps({"contamination": float(ytr.mean())}),
                     train_rows=len(ytr)))
    preds["Isolation Forest (unsupervised)_score"] = s
    preds["Isolation Forest (unsupervised)_pred"] = pred
    curves["Isolation Forest (unsupervised)"], cms["Isolation Forest (unsupervised)"] = (s, pred), confusion_matrix(yte, pred)
    joblib.dump(iso, C.MODEL_DIR / "bot_isolation_forest.joblib")

    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "bot_model_comparison.csv", index=False)
    preds.to_csv(REPORTS / "bot_test_predictions.csv", index=False)
    json.dump(dict(features=feats, strategy=best_strat, params=best_params),
              open(REPORTS / "bot_best_params.json", "w"), indent=2, default=str)

    cv_df = pd.DataFrame(folds).groupby("model")[list(SCORING)].agg(["mean", "std"]).round(3)
    log("\n10-FOLD CV (mean, std):\n" + cv_df.to_string())
    show = res[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
                "train_s", "inference_ms", "train_rows"]].round(3)
    log("\nTEST SET RESULTS (Table 5, bot rows):\n" + show.to_string(index=False))
    plots(study, curves, cms, yte, res)


def plots(study, curves, cms, y, res):
    names = list(curves)
    fig, ax = plt.subplots(1, len(names), figsize=(3.1 * len(names), 3.3))
    for a, nme in zip(ax, names):
        cm = cms[nme]
        a.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
        a.set_xticks([0, 1], ["Human", "Bot"]); a.set_yticks([0, 1], ["Human", "Bot"])
        a.set(xlabel="Predicted", title=nme.replace(" (unsupervised)", "\n(unsupervised)"))
        a.title.set_fontsize(9)
    ax[0].set_ylabel("Actual")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "10_confusion_matrices_bot.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    for nme, (s, _) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        ax[0].plot(fpr, tpr, label=f"{nme} (AUC {roc_auc_score(y, s):.3f})")
        ax[1].plot(r, p, label=f"{nme} (AP {average_precision_score(y, s):.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=1)
    ax[1].axhline(y.mean(), color="k", ls=":", lw=1)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test)")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test)")
    for a in ax:
        a.legend(fontsize=7); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "11_roc_pr_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    lab = [m.replace(" (unsupervised)", "") for m in res.model]
    ax[0].bar(lab, res.train_s, color="#4c78a8"); ax[0].set(ylabel="seconds (log)", title="Training time")
    ax[1].bar(lab, res.inference_ms, color="#e45756")
    ax[1].set(ylabel="ms per session (log)", title="Inference time")
    for a in ax:
        a.set_yscale("log"); a.tick_params(axis="x", rotation=25, labelsize=8); a.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "12_time_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, col in zip(ax, ("f1", "recall")):
        pv = study.pivot(index="model", columns="strategy", values=col).reindex(MODELS)
        w = 0.2
        for i, s in enumerate(STRATEGIES):
            a.bar(np.arange(len(pv)) + (i - 1.5) * w, pv[s].fillna(0), w, label=s)
        a.set_xticks(range(len(pv)), pv.index, rotation=15, fontsize=8)
        a.set(ylabel=col.upper(), title=f"Validation {col.upper()} by imbalance strategy", ylim=(0, 1.05))
        a.grid(alpha=.3, axis="y")
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "13_imbalance_strategies.png", dpi=150)
    plt.close(fig)
    log("\nsaved plots 10, 11, 12, 13 to " + str(C.FIG_DIR))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--svm-max", type=int, default=30000)
    ap.add_argument("--cv-n", type=int, default=20000)
    a = ap.parse_args()
    main(a.svm_max, a.cv_n)