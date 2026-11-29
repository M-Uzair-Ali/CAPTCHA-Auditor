"""Report plots 1, 4, 5, 6 (bot detector EDA), drawn from the TRAIN split.

    python -m src.plot_bot_eda
"""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .bot_data import LABEL, PROC

NAMES = {0: "Human", 1: "Bot"}
COLORS = {0: "#4c78a8", 1: "#e45756"}


def main():
    df = pd.read_csv(PROC / "bot_sessions_clean.csv")
    groups = json.load(open(PROC / "feature_groups.json"))
    tr = df[df.split == "train"]
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. class distribution
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    vc = df[LABEL].value_counts().sort_index()
    bars = ax.bar([NAMES[i] for i in vc.index], vc.values,
                  color=[COLORS[i] for i in vc.index])
    for b, v in zip(bars, vc.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / vc.sum():.1%})",
                ha="center", va="bottom", fontsize=9)
    ax.set(ylabel="Sessions", title="Class distribution", ylim=(0, vc.max() * 1.18))
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "01_class_distribution.png", dpi=150)
    plt.close(fig)

    # 4. requests per minute by class (log10 axis)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    v = np.log10(tr["requests_per_minute"].clip(lower=1e-3))
    bins = np.linspace(v.min(), v.max(), 50)
    for k in (0, 1):
        ax.hist(v[tr[LABEL] == k], bins=bins, alpha=.6, density=True,
                label=NAMES[k], color=COLORS[k])
    ax.set(xlabel="log10(requests per minute)", ylabel="Density",
           title="Request rate by class (train)")
    ax.legend(); fig.tight_layout()
    fig.savefig(C.FIG_DIR / "04_requests_per_minute_by_class.png", dpi=150); plt.close(fig)

    # 5. inter-request time by class
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    data = [np.log1p(tr.loc[tr[LABEL] == k, "AVERAGE_TIME"]) for k in (0, 1)]
    bp = ax.boxplot(data, tick_labels=[NAMES[0], NAMES[1]], patch_artist=True)
    for patch, k in zip(bp["boxes"], (0, 1)):
        patch.set_facecolor(COLORS[k]); patch.set_alpha(.6)
    ax.set(ylabel="log(1 + mean inter-request time, s)",
           title="Inter-request time by class (train)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "05_inter_request_time_by_class.png", dpi=150); plt.close(fig)

    # 6. correlation heatmap of behavioural features
    cols = [c for c in groups["behavioural"] if not c.endswith("_missing")
            and tr[c].nunique() > 1]
    corr = tr[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cols)), cols, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=.046, label="Spearman correlation")
    ax.set_title("Correlation of behavioural features (train)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "06_correlation_heatmap.png", dpi=150); plt.close(fig)

    # quick numbers for the written interpretation
    allc = [c for c in cols]
    rho = tr[allc].corrwith(tr[LABEL], method="spearman").sort_values(key=abs, ascending=False)
    print("Top 10 features by |Spearman correlation with ROBOT|:")
    print(rho.head(10).round(3).to_string())
    pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
    hi = pairs[pairs.abs() > 0.9].sort_values(key=abs, ascending=False).head(8)
    print("\nHighly correlated pairs (|rho| > 0.9), candidates for redundancy:")
    print(hi.round(3).to_string() if len(hi) else "  none")
    print("\nsaved plots 01, 04, 05, 06 to", C.FIG_DIR)


if __name__ == "__main__":
    main()