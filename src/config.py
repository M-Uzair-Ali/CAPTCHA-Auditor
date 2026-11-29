"""Central configuration so every experiment is reproducible."""
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
GEN_DIR = DATA_DIR / "generated"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"

IMG_W, IMG_H = 200, 70
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # ambiguous chars (I, O, 0, 1) removed

# Difficulty ladder. Each level changes the factors named in the report:
# distortion, noise, character overlap and length.
#   rotation  : max rotation per character (degrees)
#   overlap   : fraction of character width that neighbours overlap
#   dots      : number of random noise dots
#   lines     : number of random noise lines/curves
#   warp      : strength of wave distortion (0 = none)
#   blur      : Gaussian blur radius
DIFFICULTY = {
    1: dict(length=4, rotation=0,  overlap=0.00, dots=0,   lines=0, warp=0.0, blur=0.0),
    2: dict(length=5, rotation=10, overlap=0.05, dots=40,  lines=1, warp=0.0, blur=0.0),
    3: dict(length=5, rotation=20, overlap=0.15, dots=120, lines=3, warp=1.5, blur=0.3),
    4: dict(length=6, rotation=30, overlap=0.30, dots=250, lines=5, warp=2.5, blur=0.5),
    5: dict(length=6, rotation=40, overlap=0.45, dots=450, lines=8, warp=3.5, blur=0.8),
}
