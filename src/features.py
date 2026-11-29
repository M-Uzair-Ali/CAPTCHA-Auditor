"""Feature extraction (Pipeline A, step 2).

Per-character vector (344 values): HOG (324) + pixel density, edge density,
aspect ratio, connected components (4) + horizontal / vertical projection
profiles (8 + 8). Per-image descriptors feed plots and the recommendation rules.
"""
import cv2
import numpy as np
from skimage.feature import hog

from .segment import _bbox

CHAR_SIZE = 32


def _square_crop(mask: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = _bbox(mask)
    crop = (mask[y0:y1, x0:x1] * 255).astype(np.uint8)
    if crop.size == 0:
        return np.zeros((CHAR_SIZE, CHAR_SIZE), np.uint8)
    h, w = crop.shape
    s = max(h, w)
    sq = np.zeros((s, s), np.uint8)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
    return cv2.resize(sq, (CHAR_SIZE, CHAR_SIZE), interpolation=cv2.INTER_AREA)


def char_features(mask: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = _bbox(mask)
    w, h = max(x1 - x0, 1), max(y1 - y0, 1)
    img = _square_crop(mask)
    h_hog = hog(img, orientations=9, pixels_per_cell=(8, 8),
                cells_per_block=(2, 2), feature_vector=True)
    density = img.mean() / 255.0
    edge = cv2.Canny(img, 50, 150).mean() / 255.0
    n_cc = cv2.connectedComponents((img > 127).astype(np.uint8), connectivity=8)[0] - 1
    hp = cv2.resize(img.mean(axis=1, keepdims=True).astype(np.float32), (1, 8),
                    interpolation=cv2.INTER_AREA).ravel() / 255.0
    vp = cv2.resize(img.mean(axis=0, keepdims=True).astype(np.float32), (8, 1),
                    interpolation=cv2.INTER_AREA).ravel() / 255.0
    return np.concatenate([h_hog, [density, edge, w / h, n_cc], hp, vp]).astype(np.float32)


def image_features(gray, bw, clean, masks, natural) -> dict:
    """Image-level descriptors used for analysis and recommendations."""
    boxes = [_bbox(m) for m in masks]
    widths = np.array([b[2] - b[0] for b in boxes], dtype=float)
    overlaps = []
    for a, b in zip(boxes[:-1], boxes[1:]):
        ov = max(0, a[2] - b[0])
        overlaps.append(ov / max(min(a[2] - a[0], b[2] - b[0]), 1))
    raw_px, clean_px = int((bw > 0).sum()), int((clean > 0).sum())
    return dict(
        pixel_density=float((clean > 0).mean()),
        edge_density=float(cv2.Canny(gray, 50, 150).mean() / 255.0),
        noise_pixel_ratio=float((raw_px - clean_px) / max(raw_px, 1)),
        n_components=int(cv2.connectedComponents(clean, connectivity=8)[0] - 1),
        mean_char_width=float(widths.mean()),
        char_width_var=float(widths.var()),
        overlap_ratio=float(np.mean(overlaps)) if overlaps else 0.0,
        aspect_ratio=float(gray.shape[1] / gray.shape[0]),
        natural_segmentation=bool(natural),
    )
