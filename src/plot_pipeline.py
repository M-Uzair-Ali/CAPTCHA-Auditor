"""Figure: preprocessing + segmentation stages for three difficulty levels."""
import random
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .generator import make_captcha
from .preprocess import preprocess
from .segment import segment, _bbox


def main(levels=(1, 3, 5), out=C.FIG_DIR / "02_preprocessing_pipeline.png"):
    rng = random.Random(7)
    titles = ["Original", "Binarised (Otsu)", "Noise removed", "Segmented"]
    fig, axes = plt.subplots(len(levels), 4, figsize=(13, 1.5 * len(levels) + 0.6))
    for r, lv in enumerate(levels):
        text, img = make_captcha(lv, rng=rng)
        gray = np.asarray(img)
        bw, clean = preprocess(gray)
        masks, natural = segment(clean, len(text))
        overlay = cv2.cvtColor(clean, cv2.COLOR_GRAY2RGB)
        colors = plt.cm.tab10(np.linspace(0, 1, 10))[:, :3] * 255
        for k, m in enumerate(masks):
            overlay[m] = colors[k % 10]
        for c, im in enumerate([gray, bw, clean, overlay]):
            ax = axes[r, c]
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=10)
        axes[r, 0].set_ylabel(f"Level {lv}\n'{text}'", rotation=0, labelpad=38, va="center")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
