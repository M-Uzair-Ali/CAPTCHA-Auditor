"""Step 4 (Pipeline B): load, join, clean and split the web-robot sessions.

    python -m src.bot_data

Inputs  (data/raw/):  simple_features.csv, semantic_features.csv   (Zenodo 3477932)
Outputs:
  data/processed/bot_sessions_clean.csv   cleaned + split table (one row per session)
  data/processed/feature_groups.json      column groups for step 5
  models/bot_preprocessor.joblib          fitted medians / caps (reused by the app)

Leakage control: the split is made FIRST; medians, winsorising caps and
missing-flag choices are fitted on the TRAIN split only and then applied
unchanged to validation and test.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

RAW = C.DATA_DIR / "raw"
PROC = C.DATA_DIR / "processed"
LABEL = "ROBOT"
SEMANTIC_COLS = ["TOTAL_TOPICS", "UNIQUE_TOPICS", "PAGE_SIMILARITY",
                 "PAGE_VARIANCE", "BOOLEAN_PAGE_VARIANCE"]
DERIVED = ["requests_per_minute", "mean_response_bytes"]

# Report feature name -> column in this dataset (robots.txt flag is not available)
CORE = {
    "requests_per_session": "NUMBER_OF_REQUESTS",
    "session_duration": "TOTAL_DURATION",
    "requests_per_minute": "requests_per_minute",
    "mean_inter_request_time": "AVERAGE_TIME",
    "std_inter_request_time": "STANDARD_DEVIATION",
    "pct_image_requests": "IMAGES",
    "pct_html_requests": "TOTAL_HTML",
    "error_rate_4xx": "HTTP_RESPONSE_4XX",
    "pct_head_requests": "HEAD_METHOD",
    "repeated_requests": "REPEATED_REQUESTS",
    "mean_response_bytes": "mean_response_bytes",
}


def load():
    s = pd.read_csv(RAW / "simple_features.csv")
    m = pd.read_csv(RAW / "semantic_features.csv")
    info = dict(simple_rows=len(s), semantic_rows=len(m),
                dup_ids_simple=int(s.ID.duplicated().sum()),
                dup_ids_semantic=int(m.ID.duplicated().sum()))
    s, m = s.drop_duplicates("ID"), m.drop_duplicates("ID")
    lab_sem = m.set_index("ID")[LABEL]
    df = s.merge(m.drop(columns=[LABEL]), on="ID", how="left", validate="one_to_one")
    other = lab_sem.reindex(df.ID).values
    info["no_semantic_match"] = int(df.TOTAL_TOPICS.isna().sum())
    info["label_mismatch"] = int(((df[LABEL].values != other) & ~np.isnan(other)).sum())
    df = df[df[LABEL].isin([0, 1])].reset_index(drop=True)
    df[LABEL] = df[LABEL].astype(int)
    return df, info


def add_derived(df):
    df = df.copy()
    dur = df["TOTAL_DURATION"].clip(lower=1)                 # seconds, floored at 1 s
    df["requests_per_minute"] = df["NUMBER_OF_REQUESTS"] / (dur / 60.0)
    df["mean_response_bytes"] = df["DATA"] / df["NUMBER_OF_REQUESTS"].clip(lower=1)
    return df.replace([np.inf, -np.inf], np.nan)


def fit_preprocessor(train, cols, q=0.005, flag_rate=0.01):
    """Medians, winsorising caps and missing-flag columns, fitted on TRAIN only.

    Proportion features bounded in [0, 1] cannot have outliers and are never
    capped. Rare-event columns whose 99.5th percentile collapses onto their
    minimum (e.g. server-error share) are also left uncapped, otherwise the
    cap would flatten them to a constant and destroy their signal."""
    lo, hi = train[cols].quantile(q), train[cols].quantile(1 - q)
    uncapped = []
    for c in cols:
        bounded = train[c].min() >= 0.0 and train[c].max() <= 1.0
        if bounded or hi[c] <= train[c].min():
            lo[c], hi[c] = -np.inf, np.inf
            uncapped.append(c)
    return dict(cols=cols, median=train[cols].median().to_dict(),
                lo=lo.to_dict(), hi=hi.to_dict(), uncapped=uncapped,
                flag_cols=[c for c in cols if train[c].isna().mean() >= flag_rate])


def apply_preprocessor(df, pre):
    cols = pre["cols"]
    X = df[cols].replace([np.inf, -np.inf], np.nan)
    flags = pd.DataFrame({f"{c}_missing": X[c].isna().astype(int) for c in pre["flag_cols"]},
                         index=X.index)
    X = X.fillna(pd.Series(pre["median"]))
    X = X.clip(lower=pd.Series(pre["lo"]), upper=pd.Series(pre["hi"]), axis=1)
    return pd.concat([X, flags], axis=1)


def main():
    df, info = load()
    df = add_derived(df)
    base = [c for c in df.columns if c not in ("ID", LABEL) + tuple(SEMANTIC_COLS)
            and c not in DERIVED]
    cols = base + DERIVED + SEMANTIC_COLS

    idx = df.index.values
    tr, rest = train_test_split(idx, test_size=0.30, stratify=df[LABEL], random_state=C.SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=df.loc[rest, LABEL],
                              random_state=C.SEED)
    df["split"] = "train"
    df.loc[va, "split"] = "val"
    df.loc[te, "split"] = "test"

    pre = fit_preprocessor(df[df.split == "train"], cols)
    X = apply_preprocessor(df, pre)
    out = pd.concat([df[["ID", LABEL, "split"]], X], axis=1)

    PROC.mkdir(parents=True, exist_ok=True)
    C.MODEL_DIR.mkdir(exist_ok=True)
    out.to_csv(PROC / "bot_sessions_clean.csv", index=False)
    joblib.dump(pre, C.MODEL_DIR / "bot_preprocessor.joblib")

    flags = [f"{c}_missing" for c in pre["flag_cols"]]
    groups = dict(
        behavioural=base + DERIVED + [f for f in flags if f[:-8] in base + DERIVED],
        semantic=SEMANTIC_COLS + [f for f in flags if f[:-8] in SEMANTIC_COLS],
        core_report_features=CORE,
    )
    json.dump(groups, open(PROC / "feature_groups.json", "w"), indent=2)

    # ---- summary for the report (Sections 6 and 7.1) ----
    print("JOIN / CLEANING")
    for k, v in info.items():
        print(f"  {k:20s} {v}")
    print(f"  sessions kept        {len(df)}")
    vc = df[LABEL].value_counts()
    print(f"\nCLASS BALANCE  human={vc.get(0, 0)}  bot={vc.get(1, 0)}  "
          f"bot share={vc.get(1, 0) / len(df):.1%}")
    miss = df[cols].replace([np.inf, -np.inf], np.nan).isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    print(f"\nMISSING VALUES (train-median imputed; flag added if >=1% missing): "
          f"{int(miss.sum())} cells")
    print(miss.to_string() if len(miss) else "  none")
    print("\nSPLITS")
    print(df.groupby("split")[LABEL].agg(sessions="size", bot_share="mean").round(3))
    raw_hi = df[df.split == "train"][cols].max()
    capped = [(c, raw_hi[c], pre["hi"][c]) for c in cols
              if np.isfinite(pre["hi"][c]) and pre["hi"][c] > 0 and raw_hi[c] > pre["hi"][c] * 10]
    capped = sorted(capped, key=lambda t: -t[1] / t[2])[:5]
    print("\nLARGEST OUTLIERS (raw max vs 99.5th-percentile cap, train):")
    for c, r, h in capped:
        print(f"  {c:22s} max={r:,.1f}   cap={h:,.1f}")
    print(f"\nLeft uncapped (bounded proportions / rare-event columns): {len(pre['uncapped'])} of {len(cols)}")
    print("\nfeature counts: behavioural", len(groups["behavioural"]),
          "| semantic", len(groups["semantic"]))
    print("saved", PROC / "bot_sessions_clean.csv")


if __name__ == "__main__":
    main()