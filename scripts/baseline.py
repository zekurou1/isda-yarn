"""M5: logistic-regression baseline on frozen MobileNetV2 features.

Extracts 1,280-dimensional pooled features once per split (no augmentation), then fits
scikit-learn logistic regression with balanced class weights. C is chosen on the
validation split. The test split is only featurized here; scoring it is evaluate.py's job.

Writes runs/baseline-logreg/: features.npz, model.joblib, classes.json, metrics.json
Usage: python scripts/baseline.py
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from models import EVAL_TF, feature_extractor, loaders, pick_device, scores, seed_everything


@torch.no_grad()
def featurize(net, dl, device):
    xs, ys = [], []
    for x, y in dl:
        xs.append(net(x.to(device)).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(xs), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/filtered")
    ap.add_argument("--out", default="runs/baseline-logreg")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "igpu"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="for tests only")
    args = ap.parse_args()

    seed_everything(args.seed)
    dl, classes = loaders(args.data, 64, train_tf=EVAL_TF)
    device = pick_device("mobilenet_v2", args.device)
    net = feature_extractor("mobilenet_v2", pretrained=not args.no_pretrained).to(device)
    feats = {s: featurize(net, dl[s], device) for s in ("train", "val", "test")}

    best = None
    for c in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
        clf.fit(*feats["train"])
        s = scores(feats["val"][1], clf.predict(feats["val"][0]))
        print(f"C={c:<5}  val acc {s['accuracy']:.3f}  val macro-F1 {s['macro_f1']:.3f}", flush=True)
        if best is None or s["macro_f1"] > best[1]["macro_f1"]:
            best = (c, s, clf)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "features.npz", **{f"{s}_{k}": v for s in feats for k, v in zip("xy", feats[s])})
    joblib.dump(best[2], out / "model.joblib")
    (out / "classes.json").write_text(json.dumps(classes, indent=1), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"C": best[0], "val": best[1], "pretrained": not args.no_pretrained}, indent=1), encoding="utf-8")
    print(f"best C={best[0]}: val acc {best[1]['accuracy']:.3f}, val macro-F1 {best[1]['macro_f1']:.3f}; wrote {out}")


if __name__ == "__main__":
    main()
