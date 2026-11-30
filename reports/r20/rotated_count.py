"""Count images with black corners in all four corners (rotated copies) per class, 20-class leak-free data."""
import collections, sys
from pathlib import Path
from PIL import Image
import numpy as np
thr = int(sys.argv[1]) if len(sys.argv) > 1 else 20
tot, hit = collections.Counter(), collections.Counter()
for p in Path("data/filtered").glob("*/*/*"):
    c = p.parent.name
    try:
        a = np.asarray(Image.open(p).convert("L"))
    except Exception:
        continue
    h, w = a.shape; k = max(3, min(h, w) // 40)
    corners = [a[:k, :k], a[:k, -k:], a[-k:, :k], a[-k:, -k:]]
    tot[c] += 1
    if all(x.mean() < thr for x in corners):
        hit[c] += 1
n = sum(hit.values()); N = sum(tot.values())
print(f"thr {thr}: {n} of {N} ({100*n/N:.1f}%)")
for c, v in hit.most_common(6):
    print(f"  {c}: {v}/{tot[c]} ({100*v/tot[c]:.0f}%)")
