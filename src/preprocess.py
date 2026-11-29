"""Image preprocessing (Pipeline A, step 2): grayscale -> binary -> denoised."""
import cv2
import numpy as np


def to_binary(gray: np.ndarray) -> np.ndarray:
    """Median filter + Otsu threshold. Returns text=255 on black background."""
    blur = cv2.medianBlur(gray, 3)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw


def remove_noise(bw: np.ndarray, min_area: int = 30) -> np.ndarray:
    """Morphological opening removes thin lines and dots (narrower than the
    character strokes); tiny leftover fragments are then dropped by area."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[lab], 255, 0).astype(np.uint8)


def preprocess(gray: np.ndarray):
    """Return (binary, cleaned)."""
    bw = to_binary(gray)
    return bw, remove_noise(bw)
