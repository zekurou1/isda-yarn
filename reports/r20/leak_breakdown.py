"""Leaky MobileNetV2 accuracy on original-test images with and without a near-copy in train/val."""
import json, os
from pathlib import Path
rm = {os.path.normcase(os.path.abspath(l.strip())) for l in open("reports/r20/original20-check/removed.txt", encoding="utf-8") if l.strip()}
P = json.load(open("reports/r20/leaky/preds-test.json"))
y, p = P["y"], P["leaky-mobilenet_v2"]
files = [os.path.normcase(os.path.abspath(os.path.join("scripts", f))) for f in P["files"]]
w = [i for i, f in enumerate(files) if f in rm]; wo = [i for i in range(len(y)) if files[i] not in rm]
acc = lambda ix: sum(y[i] == p[i] for i in ix) / len(ix)
out = {"test_images": len(y), "with_copy_in_train_or_val": len(w), "without_copy": len(wo),
       "acc_all": acc(range(len(y))), "acc_with_copy": acc(w), "acc_without_copy": acc(wo)}
print(json.dumps(out, indent=1)); Path("reports/r20/leaky/leak-breakdown.json").write_text(json.dumps(out, indent=1))
