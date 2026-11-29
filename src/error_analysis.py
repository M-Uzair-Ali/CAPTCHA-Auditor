"""Step 6b: error analysis and ablations (report Sections 7.5 / 11).

    python -m src.error_analysis

BOT DETECTOR
  * performance on single-request vs multi-request test sessions (most bots are
    single-request sessions, which is an easy shortcut)
  * what false negatives / false positives look like (median feature values)
  * ablations with the Random Forest: without UNASSIGNED; multi-request only
CAPTCHA SOLVERS
  * most confused characters and accuracy by character position and level
  * character frequency of generated vs Kaggle labels (label bias, plot #2)
Outputs: reports/bot_subgroup_metrics.csv, bot_ablation.csv, bot_error_profile.csv,
         figures 15_bot_error_analysis.png, 16_captcha_error_analysis.png,
         17_character_frequency.png
"""
import json
from collections import Counter

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from . import config as C
from .bot_data import LABEL, PROC

REPORTS = C.ROOT / "reports"
FEAT = C.DATA_DIR / "features"
SUPERVISED = ["Logistic Regression", "SVM", "k-NN", "Random Forest"]


def grp_metrics(y, pred, score=None):
    out = dict(n=len(y), bots=int(y.sum()), bot_share=float(y.mean()) if len(y) else np.nan,
               precision=precision_score(y, pred, zero_division=0),
               recall=recall_score(y, pred, zero_division=0),
               f1=f1_score(y, pred, zero_division=0))
    if score is not None and 0 < y.sum() < len(y):
        out["pr_auc"] = average_precision_score(y, score)
    return out


def fit_rf(cols, train, test, params):
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=C.SEED,
                                max_depth=params.get("clf__max_depth"),
                                min_samples_leaf=params.get("clf__min_samples_leaf", 1))
    rf.fit(train[cols].values, train[LABEL].values)
    s = rf.predict_proba(test[cols].values)[:, 1]
    return grp_metrics(test[LABEL].values, (s > 0.5).astype(int), s)


def bot_analysis():
    pred = pd.read_csv(REPORTS / "bot_test_predictions.csv")
    df = pd.read_csv(PROC / "bot_sessions_clean.csv")
    meta = json.load(open(REPORTS / "bot_best_params.json"))
    feats = meta["features"]
    train, test = df[df.split == "train"], df[df.split == "test"]
    m = pred.merge(test, on="ID")
    m["single"] = m.NUMBER_OF_REQUESTS <= 1

    # ---- subgroup performance ----
    rows = []
    for name in SUPERVISED:
        for label, mask in (("single-request", m.single), ("multi-request", ~m.single),
                            ("all", m.single | ~m.single)):
            s = m[mask]
            rows.append(dict(model=name, group=label,
                             **grp_metrics(s.y_true.values, s[f"{name}_pred"].values,
                                           s[f"{name}_score"].values)))
    sub = pd.DataFrame(rows)
    sub.to_csv(REPORTS / "bot_subgroup_metrics.csv", index=False)
    print("BOT DETECTOR - performance by session type (test):")
    print(sub.round(3).to_string(index=False))

    # ---- error profile (Random Forest) ----
    rf = "Random Forest"
    cat = np.where((m.y_true == 1) & (m[f"{rf}_pred"] == 1), "TP",
          np.where((m.y_true == 1) & (m[f"{rf}_pred"] == 0), "FN",
          np.where((m.y_true == 0) & (m[f"{rf}_pred"] == 1), "FP", "TN")))
    prof = m.assign(outcome=cat).groupby("outcome")[feats].median().T
    prof.insert(0, "n_sessions", np.nan)
    counts = pd.Series(cat).value_counts()
    prof.loc["COUNT"] = [np.nan] + [counts.get(c, 0) for c in prof.columns[1:]]
    prof.to_csv(REPORTS / "bot_error_profile.csv")
    fn_single = float(m[(cat == "FN")].single.mean()) if (cat == "FN").any() else np.nan
    print("\nRandom Forest error counts:", counts.to_dict(),
          f"| share of missed bots that are single-request: {fn_single:.1%}")
    print("Median feature values by outcome:\n", prof.drop(index="COUNT").drop(columns="n_sessions").round(3).to_string())

    # ---- ablations ----
    params = meta["params"][rf]
    multi_tr, multi_te = train[train.NUMBER_OF_REQUESTS > 1], test[test.NUMBER_OF_REQUESTS > 1]
    no_ua = [f for f in feats if f != "UNASSIGNED"]
    abl = [
        dict(experiment="baseline (11 features, all sessions)", **fit_rf(feats, train, test, params)),
        dict(experiment="without UNASSIGNED", **fit_rf(no_ua, train, test, params)),
        dict(experiment="multi-request sessions only", **fit_rf(feats, multi_tr, multi_te, params)),
        dict(experiment="multi-request only, without UNASSIGNED", **fit_rf(no_ua, multi_tr, multi_te, params)),
    ]
    abl = pd.DataFrame(abl)
    abl.to_csv(REPORTS / "bot_ablation.csv", index=False)
    print("\nABLATIONS (Random Forest, test set):")
    print(abl.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    piv = sub[sub.group != "all"].pivot(index="model", columns="group", values="recall").reindex(SUPERVISED)
    w = 0.38
    for i, g in enumerate(piv.columns):
        ax[0].bar(np.arange(len(piv)) + (i - .5) * w, piv[g], w, label=g)
    ax[0].set_xticks(range(len(piv)), piv.index, rotation=15, fontsize=8)
    ax[0].set(ylabel="Bot recall", ylim=(0, 1.2), title="Bot recall: single- vs multi-request sessions")
    ax[0].legend(fontsize=8, ncol=2, loc="upper center"); ax[0].grid(alpha=.3, axis="y")
    ax[1].barh(abl.experiment[::-1], abl.f1[::-1], color="#4c78a8")
    for i, v in enumerate(abl.f1[::-1]):
        ax[1].text(v + .005, i, f"{v:.3f}", va="center", fontsize=8)
    ax[1].set(xlabel="F1 (test)", xlim=(0, 1.08), title="Random Forest ablations")
    ax[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "15_bot_error_analysis.png", dpi=150)
    plt.close(fig)


def captcha_analysis():
    d = np.load(FEAT / "char_features.npz")
    imgs = pd.read_csv(FEAT / "image_features.csv")
    X, y, img_id, pos = d["X"], d["y"], d["img_id"], d["pos"]
    level = imgs.level.values[img_id]
    te = imgs.split.values[img_id] == "test"
    pred = joblib.load(C.MODEL_DIR / "solver_random_forest.joblib").predict(X[te])
    yt, lv, ps = y[te], level[te], pos[te]
    wrong = pred != yt

    conf = Counter(zip(yt[wrong & (lv >= 2)], pred[wrong & (lv >= 2)]))
    top = conf.most_common(12)
    print("\nCAPTCHA SOLVERS (Random Forest) - most confused characters, levels 2-5 (true -> predicted):")
    print(", ".join(f"{a}->{b}: {n}" for (a, b), n in top))
    acc_pos = pd.DataFrame(dict(level=lv, pos=ps + 1, ok=~wrong)).groupby(["level", "pos"]).ok.mean().unstack()
    print("\nCharacter accuracy by position (rows = level):\n", acc_pos.round(3).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    labels = [f"{a} -> {b}" for (a, b), _ in top][::-1]
    ax[0].barh(labels, [n for _, n in top][::-1], color="#e45756")
    ax[0].set(xlabel="Errors (test, levels 2-5)", title="Most confused characters")
    for lvl, row in acc_pos.iterrows():
        ax[1].plot(row.index, 100 * row.values, marker="o", label=f"Level {lvl}")
    ax[1].set(xlabel="Character position", ylabel="Accuracy (%)",
              title="Character accuracy by position", xticks=sorted(acc_pos.columns))
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "16_captcha_error_analysis.png", dpi=150)
    plt.close(fig)

    # ---- plot #2: label character frequency ----
    gen = Counter("".join(pd.read_csv(C.GEN_DIR / "labels.csv").text)) if (C.GEN_DIR / "labels.csv").exists() \
        else Counter("".join(imgs.text))
    sources = {"Generated labels": gen}
    kpath = FEAT / "kaggle_image_features.csv"
    if kpath.exists():
        sources["Kaggle labels"] = Counter("".join(pd.read_csv(kpath).text))
    fig, ax = plt.subplots(1, len(sources), figsize=(6 * len(sources), 3.6), squeeze=False)
    for a, (name, cnt) in zip(ax[0], sources.items()):
        chars = sorted(cnt)
        v = np.array([cnt[c] for c in chars], float)
        a.bar(chars, 100 * v / v.sum(), color="#4c78a8")
        a.axhline(100 / len(chars), color="k", ls=":", lw=1)
        chi = stats.chisquare(v)
        a.set(ylabel="Share of characters (%)",
              title=f"{name} ({len(chars)} symbols; uniformity p={chi.pvalue:.3g})")
        print(f"\n{name}: {len(chars)} distinct symbols, chi-square uniformity p = {chi.pvalue:.3g}; "
              f"most/least frequent: {max(cnt, key=cnt.get)} ({max(cnt.values())}) / {min(cnt, key=cnt.get)} ({min(cnt.values())})")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "17_character_frequency.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    bot_analysis()
    if (FEAT / "char_features.npz").exists() and (C.MODEL_DIR / "solver_random_forest.joblib").exists():
        captcha_analysis()
    else:
        print("\n[skip CAPTCHA analysis] run build_features and train_solvers first")