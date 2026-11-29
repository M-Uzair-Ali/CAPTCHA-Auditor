"""Report plot #3: sample CAPTCHAs per difficulty level."""
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .generator import make_captcha


def main(per_level: int = 3, out=C.FIG_DIR / "03_samples_per_level.png"):
    rng = random.Random(C.SEED)
    levels = sorted(C.DIFFICULTY)
    fig, axes = plt.subplots(len(levels), per_level, figsize=(3.2 * per_level, 1.3 * len(levels)))
    for r, lv in enumerate(levels):
        for c in range(per_level):
            text, img = make_captcha(lv, rng=rng)
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"Level {lv}", rotation=0, labelpad=32, va="center")
    fig.suptitle("Self-generated CAPTCHAs by difficulty level")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
