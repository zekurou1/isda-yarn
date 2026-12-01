"""Leak experiment: Kaggle's ORIGINAL train/val/test folders, limited to our kept classes.

Same 20 classes as the leak-free split, but the author's split with its cross-split
duplicates left in. Training and scoring MobileNetV2 here shows how much the leak
inflates accuracy. Hard links, data/raw untouched.

Usage: python scripts/build_original_subset.py [--root data/raw] [--out data/original20]
"""
import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from common import find_splits, list_images


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--config", default="config/classes.json")
    ap.add_argument("--out", default="data/original20")
    args = ap.parse_args()
    keep = set(json.loads(Path(args.config).read_text(encoding="utf-8"))["keep"])
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; delete it first to rebuild")
    counts = Counter()
    for split, cls, f in list_images(find_splits(args.root)):
        if cls not in keep:
            continue
        dest = out / split / cls / f.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(f, dest)
        except OSError:
            shutil.copy2(f, dest)
        counts[split] += 1
    print(f"classes: {len(keep)}; " + ", ".join(f"{s} {n}" for s, n in counts.items()))


if __name__ == "__main__":
    main()
