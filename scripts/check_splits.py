"""D3: find near-duplicate images across train/val/test with perceptual hashing.

For each cross-split pair within --max-distance bits, the copy in the later split
(train < val < test) goes on the removal list, so train keeps its image and the
evaluation splits stay clean. Pairs whose two copies sit in different classes are
also listed as label conflicts.

Usage:
  python scripts/check_splits.py [--root data/raw] [--out-dir reports]   # find and write removed.txt
  python scripts/check_splits.py --exclude reports/removed.txt            # recheck: expect 0
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image

from common import SPLIT_ORDER, find_splits, list_images, read_list

BANDS = 8  # a 64-bit hash in 8 bands of 8 bits: any pair within 7 bits shares at least one band


def hash_images(root, exclude):
    items = []
    for split, cls, f in list_images(find_splits(root)):
        if str(f) in exclude:
            continue
        try:
            with Image.open(f) as im:
                h = imagehash.phash(im.convert("RGB"))
        except Exception:
            continue  # unreadable files are reported by dataset_stats.py
        items.append((split, cls, str(f), h))
    return items


def near_pairs(items, max_distance, cross_split_only=True):
    """Pairs within max_distance bits, found via band buckets (no all-pairs scan)."""
    if max_distance >= BANDS:
        raise SystemExit(f"--max-distance must be below {BANDS}")
    buckets = defaultdict(list)
    for i, (_, _, _, h) in enumerate(items):
        bits = int(str(h), 16)
        for b in range(BANDS):
            buckets[(b, (bits >> (8 * b)) & 0xFF)].append(i)
    seen, pairs = set(), []
    for idx in buckets.values():
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                i, j = idx[x], idx[y]
                if (i, j) in seen or (cross_split_only and items[i][0] == items[j][0]):
                    continue
                seen.add((i, j))
                d = items[i][3] - items[j][3]
                if d <= max_distance:
                    pairs.append((i, j, d))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--max-distance", type=int, default=4)
    ap.add_argument("--exclude", help="file of paths to skip (a previous removed.txt)")
    args = ap.parse_args()

    items = hash_images(args.root, read_list(args.exclude))
    pairs = near_pairs(items, args.max_distance)
    print(f"images hashed: {len(items)}")
    print(f"cross-split duplicates: {len(pairs)}")
    if args.exclude:
        return  # recheck mode writes nothing

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    removed, conflicts = set(), 0
    with (out / "duplicates.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split_a", "class_a", "file_a", "split_b", "class_b", "file_b", "distance", "removed"])
        for i, j, d in pairs:
            a, b = items[i], items[j]
            later = a if SPLIT_ORDER.index(a[0]) > SPLIT_ORDER.index(b[0]) else b
            removed.add(later[2])
            conflicts += a[1] != b[1]
            w.writerow([a[0], a[1], a[2], b[0], b[1], b[2], d, later[2]])
    (out / "removed.txt").write_text("\n".join(sorted(removed)), encoding="utf-8")
    print(f"files to remove from val/test: {len(removed)}; label conflicts (different classes): {conflicts}")
    print(f"wrote {out / 'duplicates.csv'} and {out / 'removed.txt'}")


if __name__ == "__main__":
    main()
