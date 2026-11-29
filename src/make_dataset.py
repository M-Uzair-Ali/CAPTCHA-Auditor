"""CLI: python -m src.make_dataset --n 2000"""
import argparse
from .generator import build_dataset

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000, help="images per difficulty level")
    args = ap.parse_args()
    print("labels written to", build_dataset(args.n))
