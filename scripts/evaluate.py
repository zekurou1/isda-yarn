"""M4: score every trained model and the baseline on one split, on the CPU.

Runs on the CPU so iGPU transfer problems cannot touch the numbers. For each run it reports
accuracy, macro-F1, per-class F1, a confusion matrix figure, model size and prediction
time per photo. Use --split val while choosing models; run --split test once, at the end.

Reads runs/<name>/ (best.pt + config.json from train.py, or model.joblib from baseline.py).
Writes <out>/results-<split>.json, results-<split>.md and confusion-<split>-<run>.png.

Usage: python scripts/evaluate.py --split val
       python scripts/evaluate.py --split test --runs runs/mobilenet_v2-lastblock runs/baseline-logreg
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402
from torchvision import datasets  # noqa: E402

from models import EVAL_TF, build, feature_extractor, scores  # noqa: E402


@torch.no_grad()
def ms_per_photo(fn, ds, n=30):
    """Mean milliseconds for one photo at batch size 1 (after one warm-up call)."""
    xs = [ds[i][0].unsqueeze(0) for i in range(min(n, len(ds)))]
    fn(xs[0])
    t0 = time.perf_counter()
    for x in xs:
        fn(x)
    return 1000 * (time.perf_counter() - t0) / len(xs)


def load_run(run):
    """Return (name, classes, predict_fn on a batch tensor -> class ids, size in MB, parameter count)."""
    classes = json.loads((run / "classes.json").read_text(encoding="utf-8"))
    if (run / "model.joblib").exists():  # logistic-regression baseline
        cfg = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        net = feature_extractor("mobilenet_v2", pretrained=cfg.get("pretrained", True))
        clf = joblib.load(run / "model.joblib")
        size = (run / "model.joblib").stat().st_size / 1e6 + 14.0  # + MobileNetV2 weights (about 14 MB)
        params = sum(p.numel() for p in net.parameters()) + clf.coef_.size + clf.intercept_.size
        return classes, lambda x: clf.predict(net(x).numpy()), size, params
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    model, _, _ = build(cfg["model"], len(classes), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    return classes, lambda x: model(x).argmax(1).numpy(), (run / "best.pt").stat().st_size / 1e6, params


def confusion_png(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(9, 8))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set_xlabel("Predicted species")
    ax.set_ylabel("True species")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--data", default="data/filtered")
    ap.add_argument("--runs", nargs="*", help="run folders (default: runs/*-lastblock and runs/baseline-logreg)")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    runs = [Path(r) for r in args.runs] if args.runs else sorted(Path("runs").glob("*-lastblock")) + [Path("runs/baseline-logreg")]
    runs = [r for r in runs if r.exists()]
    if not runs:
        raise SystemExit("No run folders found")
    ds = datasets.ImageFolder(f"{args.data}/{args.split}", EVAL_TF)
    y = np.array([t for _, t in ds.samples])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results, preds = {}, {"y": y.tolist(), "files": [f for f, _ in ds.samples]}
    for run in runs:
        classes, fn, size, params = load_run(run)
        if classes != ds.classes:
            raise SystemExit(f"{run}: class list differs from {args.split} folders")
        dl = torch.utils.data.DataLoader(ds, batch_size=64)
        with torch.no_grad():
            pred = np.concatenate([fn(x) for x, _ in dl])
        per_class = f1_score(y, pred, average=None, labels=range(len(classes)), zero_division=0)
        cm = confusion_matrix(y, pred, labels=range(len(classes)))
        with torch.no_grad():
            ms = ms_per_photo(fn, ds)
        preds[run.name] = pred.tolist()
        results[run.name] = {**scores(y, pred), "per_class_f1": dict(zip(classes, map(float, per_class))),
                             "size_mb": round(size, 1), "parameters": int(params), "ms_per_photo_cpu": round(ms, 1),
                             "images": int(len(y))}
        confusion_png(cm, classes, f"{run.name} ({args.split}, row-normalised)", out / f"confusion-{args.split}-{run.name}.png")
        r = results[run.name]
        print(f"{run.name:40s} acc {r['accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}  "
              f"{r['size_mb']:6.1f} MB  {r['ms_per_photo_cpu']:6.1f} ms/photo", flush=True)

    (out / f"results-{args.split}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (out / f"preds-{args.split}.json").write_text(json.dumps(preds), encoding="utf-8")  # for significance.py
    rows = ["| Model | Accuracy | Macro-F1 | Size (MB) | CPU ms/photo |", "|---|---|---|---|---|"]
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["macro_f1"]):
        rows.append(f"| {name} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {r['size_mb']} | {r['ms_per_photo_cpu']} |")
    (out / f"results-{args.split}.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {out / f'results-{args.split}.json'} and results-{args.split}.md")


if __name__ == "__main__":
    main()
