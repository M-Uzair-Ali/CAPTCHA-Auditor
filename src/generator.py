"""Controlled-difficulty CAPTCHA generator (Pipeline A, step 1).

Unlike the stock `captcha` library, every difficulty factor is an explicit
parameter, so experiments can attribute solver success to a specific factor.
Only self-generated CAPTCHAs are ever attacked (defensive scope).
"""
import csv
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import config as C


def _find_font() -> str:
    """Use the font bundled with the `captcha` package; fall back to DejaVu."""
    try:
        import captcha
        bundled = Path(captcha.__file__).parent / "data"
        fonts = sorted(bundled.glob("*.ttf"))
        if fonts:
            return str(fonts[0])
    except ImportError:
        pass
    return "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


FONT_PATH = _find_font()


def _render_char(ch: str, size: int, rotation: float, rng: random.Random) -> Image.Image:
    font = ImageFont.truetype(FONT_PATH, size)
    tile = Image.new("L", (size * 2, size * 2), 0)
    ImageDraw.Draw(tile).text((size // 2, size // 4), ch, fill=255, font=font)
    if rotation:
        tile = tile.rotate(rng.uniform(-rotation, rotation), resample=Image.BICUBIC)
    bbox = tile.getbbox()
    return tile.crop(bbox) if bbox else tile


def _wave(img: Image.Image, strength: float, rng: random.Random) -> Image.Image:
    """Sinusoidal column displacement (distortion)."""
    if strength <= 0:
        return img
    a = np.asarray(img)
    h, w = a.shape[:2]
    phase, freq = rng.uniform(0, 2 * math.pi), rng.uniform(0.04, 0.09)
    out = np.empty_like(a)
    for x in range(w):
        shift = int(round(strength * math.sin(freq * x * 2 * math.pi + phase)))
        out[:, x] = np.roll(a[:, x], shift, axis=0)
    return Image.fromarray(out)


def make_captcha(level: int, text: str | None = None, rng: random.Random | None = None):
    """Return (text, PIL grayscale image) for a difficulty level 1-5."""
    rng = rng or random.Random()
    p = C.DIFFICULTY[level]
    text = text or "".join(rng.choices(C.ALPHABET, k=p["length"]))

    size = int(C.IMG_H * 0.62)
    glyphs = [_render_char(ch, size, p["rotation"], rng) for ch in text]

    # Lay characters out left to right, shrinking the gap by the overlap fraction.
    total_w = sum(g.width for g in glyphs)
    gap = (C.IMG_W - 20 - total_w) / max(len(glyphs) - 1, 1)
    overlap_px = p["overlap"] * (total_w / len(glyphs))
    step = max(gap - overlap_px, -overlap_px)
    canvas_w = int(total_w + step * (len(glyphs) - 1))
    x = max((C.IMG_W - canvas_w) // 2, 2)

    canvas = Image.new("L", (C.IMG_W, C.IMG_H), 255)
    for g in glyphs:
        y = rng.randint(2, max(C.IMG_H - g.height - 2, 3))
        canvas.paste(0, (int(x), y), g)          # black text via glyph mask
        x += g.width + step

    canvas = _wave(canvas, p["warp"], rng)
    draw = ImageDraw.Draw(canvas)
    for _ in range(p["lines"]):                   # line noise
        pts = [(rng.randint(0, C.IMG_W), rng.randint(0, C.IMG_H)) for _ in range(3)]
        draw.line(pts, fill=rng.randint(0, 120), width=rng.choice([1, 2]))
    for _ in range(p["dots"]):                    # dot noise
        draw.point((rng.randint(0, C.IMG_W - 1), rng.randint(0, C.IMG_H - 1)),
                   fill=rng.randint(0, 150))
    if p["blur"]:
        canvas = canvas.filter(ImageFilter.GaussianBlur(p["blur"]))
    return text, canvas


def build_dataset(n_per_level: int = 2000, levels=(1, 2, 3, 4, 5),
                  out_dir: Path = C.GEN_DIR, seed: int = C.SEED) -> Path:
    """Write images + labels.csv (filename, text, level, length)."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = out_dir / "labels.csv"
    with open(labels, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "text", "level", "length"])
        for lv in levels:
            lvl_dir = out_dir / f"level_{lv}"
            lvl_dir.mkdir(exist_ok=True)
            for i in range(n_per_level):
                text, img = make_captcha(lv, rng=rng)
                name = f"level_{lv}/{lv}_{i:05d}.png"
                img.save(out_dir / name)
                w.writerow([name, text, lv, len(text)])
    return labels
