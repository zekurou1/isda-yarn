import csv, json, os, collections
import numpy as np
rows = list(csv.DictReader(open("reports/r20/dedup6/duplicates.csv")))
tf = {os.path.normcase(os.path.abspath(r[k])) for r in rows for k in ("file_a", "file_b") if "\test\\" in r[k]}
P = json.load(open("reports/r20/test/preds-test.json")); y = np.array(P["y"])
f = [os.path.normcase(os.path.abspath(os.path.join("scripts", x))) for x in P["files"]]
keep = np.array([x not in tf for x in f])
print("test images in 6-bit pairs:", (~keep).sum())
for k in ["efficientnet_b0-full-strong", "resnet50-full-strong", "baseline-logreg"]:
    p = np.array(P[k]); print(k, "all %.4f  without %.4f" % ((p == y).mean(), (p[keep] == y[keep]).mean()))
# filename prefixes inside carp folders (source labels from the original Roboflow export)
for c in ["Grass Carp", "Indian Carp"]:
    cnt = collections.Counter()
    for s in ["train", "val", "test"]:
        for n in os.listdir(f"data/filtered/{s}/{c}"):
            b = n.split("__", 1)[-1]; cnt[b.split("_")[0] if "_jpg.rf" in b else "other"] += 1
    print(c, cnt.most_common(6))
