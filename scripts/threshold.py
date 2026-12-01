"""A3: choose the app's "not sure" threshold from the model's top softmax probability [Hendrycks & Gimpel].

Rule: the threshold keeps --keep (default 95%) of the validation photos the model gets right.
Photos below it are answered "not sure / not in our list". When an out-of-list tuning folder
is given (images of fish or things outside the 20 species), it also reports how many of those
the threshold rejects. Never uses the test split or the out-of-list test half.

Writes config/app.json for the app.
Usage: python scripts/threshold.py [--run runs/efficientnet_b0-full-strong] [--keep 0.95]
                                   [--ood-tune data/out_of_list/tune]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

from models import EVAL_TF, build


@torch.no_grad()
def max_probs(model, ds):
    dl = torch.utils.data.DataLoader(ds, batch_size=64)
    probs = torch.cat([torch.softmax(model(x), 1) for x, _ in dl])
    return probs.max(1).values.numpy(), probs.argmax(1).numpy()


def pick_threshold(conf_correct, keep):
    """Largest threshold that still keeps `keep` of the correct predictions."""
    return float(np.quantile(conf_correct, 1 - keep))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/efficientnet_b0-full-strong")
    ap.add_argument("--data", default="data/filtered")
    ap.add_argument("--keep", type=float, default=0.95)
    ap.add_argument("--ood-tune", default=None, help="folder of out-of-list images (any subfolders)")
    ap.add_argument("--out", default="config/app.json")
    args = ap.parse_args()

    run = Path(args.run)
    classes = json.loads((run / "classes.json").read_text(encoding="utf-8"))
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    model, _, _ = build(cfg["model"], len(classes), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.eval()

    val = datasets.ImageFolder(f"{args.data}/val", EVAL_TF)
    y = np.array([t for _, t in val.samples])
    conf, pred = max_probs(model, val)
    ok = pred == y
    t = pick_threshold(conf[ok], args.keep)
    acc = conf >= t
    report = {"threshold": round(t, 4), "keep_correct": args.keep,
              "val_answered": float(acc.mean()), "val_accuracy_when_answered": float(ok[acc].mean()),
              "val_wrong_rejected": float((~acc[~ok]).mean()) if (~ok).any() else None}
    if args.ood_tune:
        ood = datasets.ImageFolder(args.ood_tune, EVAL_TF)
        oconf, _ = max_probs(model, ood)
        report["out_of_list_tune_rejected"] = float((oconf < t).mean())
        report["out_of_list_tune_images"] = len(ood)
    print(json.dumps(report, indent=1))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run": str(run).replace("\\", "/"), "threshold": report["threshold"],
                               "tuned_on": "validation" + (" + out-of-list tuning half" if args.ood_tune else
                                                           " only (provisional until the out-of-list photos exist)"),
                               "report": report}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
