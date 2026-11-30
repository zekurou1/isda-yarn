"""Red-team numbers for paper v3: Holm over all reported McNemar tests, bootstrap CIs, threshold on test, carp swaps."""
import json, os, sys
import numpy as np
sys.path.insert(0, "scripts")
from significance import mcnemar_exact
from sklearn.metrics import f1_score
P = json.load(open("reports/r20/test/preds-test.json")); y = np.array(P["y"])
pr = {k: np.array(v) for k, v in P.items() if k not in ("y", "files")}
classes = sorted(os.listdir("data/filtered/test"))
out = {}
# 1. Holm across every McNemar test reported in the paper
pairs = [("efficientnet_b0-full-strong", o) for o in ["baseline-logreg", "mobilenet_v2-lastblock", "mobilenet_v2-full-strong", "resnet50-full-strong"]] + \
        [("baseline-logreg", o) for o in ["resnet50-lastblock", "efficientnet_b0-lastblock", "mobilenet_v2-full-strong", "resnet50-full-strong"]]
rows = []
for a, b in pairs:
    ra, rb = pr[a] == y, pr[b] == y
    n1, n2 = int((ra & ~rb).sum()), int((~ra & rb).sum())
    rows.append([a, b, n1, n2, mcnemar_exact(n1, n2)])
order = sorted(range(len(rows)), key=lambda i: rows[i][4]); m = len(rows); run = 0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (m - rank) * rows[i][4])); rows[i].append(run)
print("== Holm over", m, "tests")
for r in rows: print(f"  {r[0]:28s} vs {r[1]:28s} {r[2]:3d}/{r[3]:3d} p={r[4]:.4g} holm={r[5]:.4g}")
out["holm"] = rows
# 2. bootstrap 95% CIs (accuracy, macro-F1), 2000 reps, seed 42
rng = np.random.default_rng(42); idx = rng.integers(0, len(y), (2000, len(y)))
print("== bootstrap 95% CI")
out["ci"] = {}
for k, p in pr.items():
    acc = [(p[i] == y[i]).mean() for i in idx]; f1 = [f1_score(y[i], p[i], average="macro") for i in idx]
    ci = [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5)), float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))]
    out["ci"][k] = ci; print(f"  {k:28s} acc {ci[0]:.3f}-{ci[1]:.3f}  mF1 {ci[2]:.3f}-{ci[3]:.3f}")
# 3. per-class test counts for perfect classes
n = {c: int((y == i).sum()) for i, c in enumerate(classes)}; out["n_test"] = n
print("== test n:", {c: n[c] for c in ["Gold Fish", "Jaguar Gapote", "Silver Carp", "Mudfish", "Climbing Perch"]}, "min", min(n.values()), "max", max(n.values()))
json.dump(out, open("reports/r20/redteam-stats.json", "w"), indent=1)
