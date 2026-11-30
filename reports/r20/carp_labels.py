"""Source labels hidden in file names of the 'Grass Carp' class, and their effect on test errors; plus 6-bit pair effect."""
import csv, json, os, collections
import numpy as np
def key(p): return os.path.basename(p).lower()
P = json.load(open("reports/r20/test/preds-test.json")); y = np.array(P["y"]); files = [key(f) for f in P["files"]]
classes = sorted(os.listdir("data/filtered/test")); G, I = classes.index("Grass Carp"), classes.index("Indian Carp")
def src(n):
    b = n.split("__", 1)[-1]
    return b.split("_")[0] if "_jpg.rf" in b else "other"
tot = collections.Counter(src(n) for s in ("train", "val", "test") for n in os.listdir(f"data/filtered/{s}/Grass Carp"))
print("Grass Carp, all splits:", dict(tot), "sum", sum(tot.values()))
p = np.array(P["efficientnet_b0-full-strong"])
g = [i for i in range(len(y)) if y[i] == G]
by = collections.defaultdict(lambda: [0, 0, 0])
for i in g:
    s = src(files[i]); by[s][0] += 1; by[s][1] += p[i] == y[i]; by[s][2] += p[i] == I
print("Grass Carp test, app model [n, right, called Indian Carp]:", {k: v for k, v in by.items()})
rows = list(csv.DictReader(open("reports/r20/dedup6/duplicates.csv")))
tf = {key(r[k]) for r in rows for k in ("file_a", "file_b") if r["split_" + k[-1]] == "test"}
keep = np.array([f not in tf for f in files]); print("test images in 6-bit pairs:", int((~keep).sum()))
for k in ["efficientnet_b0-full-strong", "resnet50-full-strong", "baseline-logreg"]:
    q = np.array(P[k]); print(f"  {k}: all {(q == y).mean():.4f}  without them {(q[keep] == y[keep]).mean():.4f}")
