"""Is one model really better than another on the same images? Exact McNemar test + bootstrap.

For each pair (reference model vs another), counts the images only one of the two got right:
  b = reference right, other wrong;  c = reference wrong, other right.
Exact McNemar: two-sided binomial test of b vs c with p = 0.5 (images both got right or
both got wrong say nothing about which model is better). Also reports the accuracy
difference with a 95% bootstrap interval over images (seeded).

Reads <reports>/preds-<split>.json from evaluate.py. Writes significance-<split>.json and .md.
Usage: python scripts/significance.py --split test --ref mobilenet_v2-lastblock
"""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def bootstrap_diff(ref_ok, other_ok, reps=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(ref_ok)
    idx = rng.integers(0, n, size=(reps, n))
    diffs = ref_ok[idx].mean(1) - other_ok[idx].mean(1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def compare(y, preds, ref):
    y = np.asarray(y)
    ref_ok = np.asarray(preds[ref]) == y
    rows = {}
    for name, p in preds.items():
        if name in (ref, "y", "files"):
            continue
        other_ok = np.asarray(p) == y
        b = int(np.sum(ref_ok & ~other_ok))
        c = int(np.sum(~ref_ok & other_ok))
        lo, hi = bootstrap_diff(ref_ok, other_ok)
        rows[name] = {"ref_only_right": b, "other_only_right": c, "p_value": mcnemar_exact(b, c),
                      "acc_diff": float(ref_ok.mean() - other_ok.mean()), "acc_diff_95ci": [lo, hi]}
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--ref", default="mobilenet_v2-lastblock")
    ap.add_argument("--reports", default="reports")
    args = ap.parse_args()
    rep = Path(args.reports)
    preds = json.loads((rep / f"preds-{args.split}.json").read_text(encoding="utf-8"))
    if args.ref not in preds:
        raise SystemExit(f"{args.ref} not in preds-{args.split}.json")
    rows = compare(preds["y"], preds, args.ref)
    (rep / f"significance-{args.split}.json").write_text(json.dumps({"ref": args.ref, "pairs": rows}, indent=1),
                                                         encoding="utf-8")
    lines = [f"Reference: {args.ref} ({args.split}, {len(preds['y'])} images)", "",
             "| Compared with | Ref only right | Other only right | Accuracy diff (95% CI) | McNemar p |",
             "|---|---|---|---|---|"]
    for name, r in rows.items():
        lo, hi = r["acc_diff_95ci"]
        lines.append(f"| {name} | {r['ref_only_right']} | {r['other_only_right']} | "
                     f"{r['acc_diff']:+.3f} ({lo:+.3f} to {hi:+.3f}) | {r['p_value']:.3f} |")
    (rep / f"significance-{args.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
