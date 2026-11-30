"""M2: transfer-learning training for MobileNetV2, EfficientNetB0 and ResNet50.

Modes:
  frozen     train only the new classifier; pretrained layers stay fixed
  lastblock  also train the last block (lower learning rate), as in the plan's optional unfreeze
  full       train every layer (pretrained layers at lr/10); meant for a GPU such as Kaggle's

Same split, seed, augmentation and class weights for every model. Keeps the epoch with the
best validation macro-F1. The test split is not touched here (see evaluate.py).

Writes runs/<model>-<mode>/: best.pt, classes.json, config.json, metrics.jsonl
Usage: python scripts/train.py --model efficientnet_b0 --mode frozen --epochs 10
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from models import STRONG_TF, TRAIN_TF, build, class_weights, loaders, pick_device, scores, seed_everything


def make_optimizer(model, head, last, mode, lr):
    """Freeze everything, then unfreeze the classifier (and the last block in lastblock mode).

    Call after model.to(device) so the optimizer holds the parameters the model actually uses.
    """
    for p in model.parameters():
        p.requires_grad = False
    groups = [{"params": list(head.parameters()), "lr": lr}]
    if mode == "lastblock":
        groups.append({"params": list(last.parameters()), "lr": lr / 10})
    elif mode == "full":
        head_ids = {id(p) for p in head.parameters()}
        groups.append({"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": lr / 10})
    for g in groups:
        for p in g["params"]:
            p.requires_grad = True
    return torch.optim.SGD(groups, momentum=0.9, weight_decay=1e-4)


def to_device_checked(y, device):
    """Move labels to the device and confirm they arrived intact.

    A ResNet50 run on DirectML (2026-11-06) silently received all-zero labels and learned to
    predict one class. Check every batch; resend once, then stop rather than train on garbage.
    """
    if device.type == "cpu":
        return y
    for _ in range(2):
        yd = y.to(device)
        if torch.equal(yd.cpu(), y):
            return yd
    raise RuntimeError("Labels changed on the way to the device; stopping instead of training on bad labels.")


def run_epoch(model, dl, device, loss_fn, opt=None):
    train = opt is not None
    model.train(train)
    ys, ps, total = [], [], 0.0
    with torch.set_grad_enabled(train):
        for x, y in dl:
            y_cpu = y.clone()  # true labels stay on the CPU for scoring
            x, y = x.to(device), to_device_checked(y, device)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += float(loss.detach().cpu()) * len(y)
            ys += y_cpu.tolist()
            ps += out.detach().cpu().argmax(1).tolist()
    return {"loss": total / len(ys), **scores(ys, ps)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["mobilenet_v2", "efficientnet_b0", "resnet50"])
    ap.add_argument("--mode", default="frozen", choices=["frozen", "lastblock", "full"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-2, help="classifier learning rate; last block uses lr/10")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "igpu", "cuda"])
    ap.add_argument("--aug", default="basic", choices=["basic", "strong"], help="strong: big crops, any rotation, colour shifts")
    ap.add_argument("--data", default="data/filtered")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true", help="for tests only")
    args = ap.parse_args()

    seed_everything(args.seed)
    dl, classes = loaders(args.data, args.batch, args.workers, STRONG_TF if args.aug == "strong" else TRAIN_TF)
    model, head, last = build(args.model, len(classes), pretrained=not args.no_pretrained)
    device = pick_device(args.model, args.device)
    model.to(device)  # before collecting parameters: DirectML replaces them on .to()
    opt = make_optimizer(model, head, last, args.mode, args.lr)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(dl["train"].dataset, len(classes)).to(device))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    out = Path(args.out or f"runs/{args.model}-{args.mode}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "classes.json").write_text(json.dumps(classes, indent=1), encoding="utf-8")
    (out / "config.json").write_text(json.dumps({**vars(args), "device_used": str(device)}, indent=1), encoding="utf-8")
    log = (out / "metrics.jsonl").open("w", encoding="utf-8")

    best = -1.0
    print(f"{args.model} {args.mode} on {device}: {len(classes)} classes, "
          f"{len(dl['train'].dataset)} train / {len(dl['val'].dataset)} val images")
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr = run_epoch(model, dl["train"], device, loss_fn, opt)
        va = run_epoch(model, dl["val"], device, loss_fn)
        sched.step()
        row = {"epoch": epoch, "train": tr, "val": va, "seconds": round(time.perf_counter() - t0, 1)}
        log.write(json.dumps(row) + "\n")
        log.flush()
        mark = ""
        if va["macro_f1"] > best:
            best = va["macro_f1"]
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "best.pt")
            mark = " *"
        print(f"epoch {epoch:2d}  train acc {tr['accuracy']:.3f}  val acc {va['accuracy']:.3f}  "
              f"val macro-F1 {va['macro_f1']:.3f}  {row['seconds']:.0f}s{mark}", flush=True)
    log.close()
    print(f"best val macro-F1 {best:.3f}; saved {out / 'best.pt'}")


if __name__ == "__main__":
    main()
