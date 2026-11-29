"""Character segmentation (Pipeline A, step 2).

Threat-model assumption: the attacker knows the CAPTCHA length (n_chars).
This is deliberately conservative for the defender, so the resulting strength
score is a lower bound on real-world strength against this attack family.

Each segment is a boolean mask (H x W) so overlapping bounding boxes of
neighbouring characters never leak pixels into each other's crop.
"""
import cv2
import numpy as np


def _bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0, 0, 0, 0
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1   # x0, y0, x1, y1


def _components(clean, min_area=30):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    masks = [lab == i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return sorted(masks, key=lambda m: _bbox(m)[0])


def _merge_smallest(masks):
    """Merge the smallest segment into its nearest horizontal neighbour."""
    areas = [m.sum() for m in masks]
    i = int(np.argmin(areas))
    if i == 0:
        j = 1
    elif i == len(masks) - 1:
        j = i - 1
    else:
        gap_l = _bbox(masks[i])[0] - _bbox(masks[i - 1])[2]
        gap_r = _bbox(masks[i + 1])[0] - _bbox(masks[i])[2]
        j = i - 1 if gap_l <= gap_r else i + 1
    merged = masks[i] | masks[j]
    rest = [m for k, m in enumerate(masks) if k not in (i, j)]
    return sorted(rest + [merged], key=lambda m: _bbox(m)[0])


def _split_widest(masks):
    """Cut the widest segment at the valley of its vertical projection."""
    widths = [(_bbox(m)[2] - _bbox(m)[0]) for m in masks]
    i = int(np.argmax(widths))
    m = masks[i]
    x0, _, x1, _ = _bbox(m)
    w = x1 - x0
    proj = m.sum(axis=0)
    lo, hi = x0 + int(0.3 * w), x0 + max(int(0.7 * w), int(0.3 * w) + 1)
    cut = lo + int(np.argmin(proj[lo:hi])) if hi > lo else x0 + w // 2
    left, right = m.copy(), m.copy()
    left[:, cut:] = False
    right[:, :cut] = False
    parts = [p for p in (left, right) if p.any()]
    rest = [mm for k, mm in enumerate(masks) if k != i]
    return sorted(rest + parts, key=lambda mm: _bbox(mm)[0]), len(parts) == 2


def segment(clean: np.ndarray, n_chars: int):
    """Return (masks, natural). `natural` is True when connected components
    already matched n_chars with no merging or splitting."""
    masks = _components(clean)
    natural = len(masks) == n_chars
    if not masks:                                   # nothing survived cleaning
        h, w = clean.shape
        step = w // n_chars
        out = []
        for k in range(n_chars):
            m = np.zeros((h, w), dtype=bool)
            m[:, k * step:(k + 1) * step] = True
            out.append(m)
        return out, False
    guard = 0
    while len(masks) > n_chars and guard < 50:
        masks = _merge_smallest(masks); guard += 1
    while len(masks) < n_chars and guard < 100:
        masks, ok = _split_widest(masks); guard += 1
        if not ok:
            break
    return masks, natural
