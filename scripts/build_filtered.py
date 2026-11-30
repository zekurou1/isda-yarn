"""D3+D4: build a leak-free split of the kept classes.

The provided train/val/test folders share most images, so this pools all three,
groups near-duplicate images (perceptual hash within --max-distance bits), keeps
one image per group, drops groups whose copies carry different class labels, and
splits each class's groups 70/15/15 with a fixed seed. No copy can cross splits.

config/classes.json: {"keep": [...folder names...], "merge": {"A": "B"}}
Files are hard-linked when possible, else copied. data/raw is never changed.
Writes data/filtered/<split>/<class>/ and data/filtered/split.csv.

Usage: python scripts/build_filtered.py [--root data/raw] [--config config/classes.json]
                                        [--out data/filtered] [--seed 42]
Check: python scripts/check_splits.py --root data/filtered --out-dir reports/filtered-check
       (expect cross-split duplicates: 0)
"""
import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from check_splits import hash_images, near_pairs

SPLITS = (("train", 0.70), ("val", 0.15), ("test", 0.15))


def groups_of(items, max_distance):
    """Union-find over near-duplicate pairs (any split); returns lists of item indexes."""
    parent = list(range(len(items)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in near_pairs(items, max_distance, cross_split_only=False):
        parent[find(i)] = find(j)
    out = defaultdict(list)
    for i in range(len(items)):
        out[find(i)].append(i)
    return list(out.values())


def build(root, config, out, seed=42, max_distance=4):
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    keep, merge = set(cfg["keep"]), cfg.get("merge", {})
    items = hash_images(root, set())  # (orig split, class, path, hash), stable order
    present = {cls for _, cls, _, _ in items}
    unknown = (keep | set(merge) | set(merge.values())) - present
    if unknown:
        raise SystemExit(f"Class names not in the dataset (check spelling): {sorted(unknown)}")
    if not set(merge) <= keep or not set(merge.values()) <= keep:
        raise SystemExit("Every class in 'merge' must also be in 'keep'")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; delete it first to rebuild")

    by_class, stats = defaultdict(list), Counter()
    for g in groups_of(items, max_distance):
        labels = {merge.get(items[i][1], items[i][1]) for i in g}
        if len(labels) > 1:
            stats["conflict_groups"] += 1
            continue
        label = labels.pop()
        if items[g[0]][1] not in keep:
            continue
        stats["copies_dropped"] += len(g) - 1
        by_class[label].append(items[min(g)])  # representative: earliest split, then path

    rng = random.Random(seed)
    rows, counts = [], Counter()
    for label in sorted(by_class):
        reps = sorted(by_class[label], key=lambda it: it[2])
        rng.shuffle(reps)
        n = len(reps)
        n_val, n_test = round(n * SPLITS[1][1]), round(n * SPLITS[2][1])
        parts = {"test": reps[:n_test], "val": reps[n_test:n_test + n_val], "train": reps[n_test + n_val:]}
        for split, part in parts.items():
            for orig_split, cls, path, _ in part:
                src = Path(path)
                dest = out / split / label / f"{orig_split}__{src.name}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(src, dest)
                except OSError:
                    shutil.copy2(src, dest)
                rows.append({"split": split, "class": label, "file": str(dest), "source": path})
                counts[(split, label)] += 1
    with (out / "split.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "class", "file", "source"])
        w.writeheader()
        w.writerows(rows)
    return counts, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--config", default="config/classes.json")
    ap.add_argument("--out", default="data/filtered")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-distance", type=int, default=4)
    args = ap.parse_args()
    counts, stats = build(args.root, args.config, args.out, args.seed, args.max_distance)
    labels = sorted({label for _, label in counts})
    print(f"classes: {len(labels)}; near-duplicate copies dropped: {stats['copies_dropped']}; "
          f"conflicting groups dropped: {stats['conflict_groups']}")
    for split, _ in SPLITS:
        print(f"{split}: {sum(v for (s, _), v in counts.items() if s == split)} images")
    print(f"wrote {args.out} and {Path(args.out) / 'split.csv'}")


if __name__ == "__main__":
    main()
