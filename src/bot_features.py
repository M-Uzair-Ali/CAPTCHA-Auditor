"""Step 5a: feature selection for the bot detector (report Section 7.3).

    python -m src.bot_features

Everything is computed on the TRAIN split (the validation split is used only to
justify the final choice; test is never touched).

Method 1 - filter:  Spearman |rho| with the label and mutual information (MI).
           Redundant features (|rho| > 0.9 with a better-MI feature) are pruned.
Method 2 - model:   Random Forest impurity importance on the non-redundant set,
           cross-checked with recursive feature elimination (RFE).
Final set: features in the top-K of BOTH methods ("retained by both"), topped
up by best mean rank to at least MIN_FEATURES. A validation study then checks
the selected set against all behavioural features and against behavioural +
semantic features (semantic = page-content features; ablation only, because a
deployed site owner would not have them).
Outputs: data/processed/selected_features.json, reports/feature_selection.csv,
         figures 07_rf_feature_importance.png, 08_mutual_information.png
"""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .bot_data import LABEL, PROC

K_TOP, MIN_FEATURES, REDUNDANCY, TOLERANCE = 15, 10, 0.9, 0.01
REPORTS = C.ROOT / "reports"


def fit_eval(cols, kind, tr, va):
    if kind == "Random Forest":
        m = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                   min_samples_leaf=2, n_jobs=-1, random_state=C.SEED)
    else:
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, class_weight="balanced"))
    m.fit(tr[cols].values, tr[LABEL].values)
    p = m.predict_proba(va[cols].values)[:, 1]
    return f1_score(va[LABEL], p > 0.5), average_precision_score(va[LABEL], p)


def main():
    df = pd.read_csv(PROC / "bot_sessions_clean.csv")
    groups = json.load(open(PROC / "feature_groups.json"))
    tr, va = df[df.split == "train"], df[df.split == "val"]
    pool = [c for c in groups["behavioural"] if tr[c].nunique() > 1]
    semantic = [c for c in groups["semantic"] if tr[c].nunique() > 1]
    sub = tr if len(tr) <= 20000 else tr.sample(20000, random_state=C.SEED)

    # ---- Method 1: filter ----
    rho = tr[pool].corrwith(tr[LABEL], method="spearman").abs().fillna(0)
    mi = pd.Series(mutual_info_classif(sub[pool].values, sub[LABEL].values,
                                       random_state=C.SEED), index=pool)
    corr = sub[pool].corr(method="spearman").abs()
    kept, dropped = [], {}
    for f in mi.sort_values(ascending=False).index:
        partner = next((k for k in kept if corr.at[f, k] > REDUNDANCY), None)
        if partner:
            dropped[f] = partner
        else:
            kept.append(f)

    # ---- Method 2: model-based ----
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                min_samples_leaf=2, n_jobs=-1, random_state=C.SEED)
    rf.fit(tr[kept].values, tr[LABEL].values)
    imp = pd.Series(rf.feature_importances_, index=kept)

    k = min(K_TOP, len(kept))
    rank_mi, rank_rf = mi[kept].rank(ascending=False), imp.rank(ascending=False)
    mean_rank = (rank_mi + rank_rf) / 2
    both = set(rank_mi.nsmallest(k).index) & set(rank_rf.nsmallest(k).index)
    final = sorted(both, key=lambda f: mean_rank[f])
    for f in mean_rank.sort_values().index:
        if len(final) >= MIN_FEATURES:
            break
        if f not in final:
            final.append(f)

    rfe = RFE(RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced",
                                     n_jobs=-1, random_state=C.SEED),
              n_features_to_select=k, step=2).fit(sub[kept].values, sub[LABEL].values)
    rfe_sel = {f for f, s in zip(kept, rfe.support_) if s}
    overlap = len(rfe_sel & set(final)) / len(final)

    # ---- validation study of feature sets ----
    sets = {"all behavioural": pool, "selected": final,
            "behavioural + semantic": pool + semantic}
    study = []
    for name, cols in sets.items():
        for kind in ("Random Forest", "Logistic Regression"):
            f1, pr = fit_eval(cols, kind, tr, va)
            study.append(dict(feature_set=name, n_features=len(cols), model=kind,
                              val_f1=f1, val_pr_auc=pr))
    study = pd.DataFrame(study)
    rf_f1 = study[study.model == "Random Forest"].set_index("feature_set").val_f1
    if rf_f1["selected"] >= rf_f1["all behavioural"] - TOLERANCE:
        final_features = final
        decision = (f"selected set ({len(final)} features) kept: validation F1 within "
                    f"{TOLERANCE:.0%} of all behavioural features")
    else:
        final_features = pool
        decision = "selected set lost more than 1 pp F1; all behavioural features used"

    # ---- save ----
    table = pd.DataFrame({"spearman_abs": rho, "mutual_info": mi})
    table["redundant_dropped"] = table.index.isin(dropped)
    table["rf_importance"] = imp
    table["rank_mi"], table["rank_rf"] = rank_mi, rank_rf
    table["retained_by_both"] = table.index.isin(both)
    table["final"] = table.index.isin(final_features)
    REPORTS.mkdir(exist_ok=True)
    table.sort_values("mutual_info", ascending=False).to_csv(REPORTS / "feature_selection.csv")
    json.dump(dict(final_features=final_features, selected=final,
                   retained_by_both=sorted(both), nonredundant=kept, dropped_redundant=dropped,
                   rfe_overlap=overlap, decision=decision,
                   study=study.round(4).to_dict("records")),
              open(PROC / "selected_features.json", "w"), indent=2)

    # ---- plots 7 and 8 ----
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    s = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(s) + 1.5))
    ax.barh(s.index, s.values, color=["#e45756" if f in final else "#9ecae9" for f in s.index])
    ax.set(xlabel="Random Forest importance (impurity)",
           title="Random Forest feature importance (train)")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "07_rf_feature_importance.png", dpi=150)
    plt.close(fig)

    s = mi.sort_values()
    colors = ["#e45756" if f in final else "#d3d3d3" if f in dropped else "#9ecae9"
              for f in s.index]
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(s) + 1.5))
    ax.barh(s.index, s.values, color=colors)
    ax.set(xlabel="Mutual information with ROBOT", title="Mutual-information scores (train)")
    ax.tick_params(axis="y", labelsize=8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#e45756", label="selected"),
                       Patch(color="#9ecae9", label="kept, not selected"),
                       Patch(color="#d3d3d3", label="pruned as redundant")], loc="lower right")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "08_mutual_information.png", dpi=150)
    plt.close(fig)

    # ---- print ----
    print(f"pool {len(pool)} behavioural features -> {len(kept)} after redundancy pruning "
          f"(|rho|>{REDUNDANCY}); dropped:")
    for f, p in dropped.items():
        print(f"   {f:24s} (redundant with {p})")
    print("\nTop 10 by mutual information:\n", mi.sort_values(ascending=False).head(10).round(4).to_string())
    print("\nTop 10 by Random Forest importance:\n", imp.sort_values(ascending=False).head(10).round(4).to_string())
    print(f"\nretained by BOTH methods (top {k} of each): {len(both)} -> {sorted(both)}")
    print(f"FINAL FEATURES ({len(final_features)}): {final_features}")
    print(f"RFE cross-check: {overlap:.0%} of the selected set is also chosen by RFE")
    print("\nVALIDATION STUDY (train on train split, score on val):")
    print(study.round(4).to_string(index=False))
    print("\nDECISION:", decision)
    print("saved plots 07, 08 and data/processed/selected_features.json")


if __name__ == "__main__":
    main()