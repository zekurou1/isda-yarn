"""D2: per-class, per-split image counts, unreadable files and image sizes.

Usage: python scripts/dataset_stats.py [--root data/raw] [--out reports/stats.csv]
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image

from common import SPLIT_ORDER, find_splits, list_images


def collect(root):
    """Return (rows, unreadable paths). rows: class, split, images, unreadable, mean_w, mean_h."""
    agg = defaultdict(lambda: {"n": 0, "bad": 0, "w": 0, "h": 0})
    bad_files = []
    for split, cls, f in list_images(find_splits(root)):
        a = agg[(cls, split)]
        try:
            with Image.open(f) as im:
                im.verify()
            with Image.open(f) as im:
                w, h = im.size
            a["n"] += 1
            a["w"] += w
            a["h"] += h
        except Exception:
            a["bad"] += 1
            bad_files.append(str(f))
    rows = []
    for (cls, split), a in sorted(agg.items(), key=lambda kv: (kv[0][0], SPLIT_ORDER.index(kv[0][1]))):
        n = a["n"]
        rows.append({"class": cls, "split": split, "images": n, "unreadable": a["bad"],
                     "mean_w": round(a["w"] / n) if n else 0, "mean_h": round(a["h"] / n) if n else 0})
    return rows, bad_files


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--out", default="reports/stats.csv")
    args = ap.parse_args()
    rows, bad = collect(args.root)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out.parent / "unreadable.txt").write_text("\n".join(bad), encoding="utf-8")
    totals = defaultdict(int)
    for r in rows:
        totals[r["split"]] += r["images"]
    classes = sorted({r["class"] for r in rows})
    print(f"classes: {len(classes)}")
    print("images per split: " + ", ".join(f"{s} {totals[s]}" for s in SPLIT_ORDER if s in totals))
    print(f"total readable: {sum(totals.values())}; unreadable: {len(bad)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
