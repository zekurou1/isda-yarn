"""M1: time each model on this PC's iGPU (DirectML) and CPU.

Measures images per second at 224x224 for
  - "frozen": forward pass only (feature extraction with frozen pretrained layers)
  - "train":  forward + backward + step on the whole network (fine-tuning)
and prints the estimated time for one pass over the training split.

Usage: python scripts/benchmark.py [--train-images 4244] [--batch 32] [--steps 5]
"""
import argparse
import time

import torch
import torchvision.models as tvm

MODELS = {
    "mobilenet_v2": lambda: tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V1),
    "efficientnet_b0": lambda: tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "resnet50": lambda: tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2),
}


def devices():
    out = [("cpu", torch.device("cpu"))]
    try:
        import torch_directml
        out.insert(0, ("igpu", torch_directml.device()))
    except Exception as e:  # DirectML missing or broken: CPU only
        print(f"DirectML unavailable: {e}")
    return out


def rate(model, dev, batch, steps, train):
    model = model.to(dev).train(train)
    x = torch.randn(batch, 3, 224, 224, device=dev)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3) if train else None

    def step():
        if train:
            opt.zero_grad()
            model(x).sum().backward()
            opt.step()
        else:
            with torch.no_grad():
                model(x)
        # .cpu() forces the device to finish its queued work before the clock stops
        next(model.parameters()).detach()[:1].cpu()

    step()  # warm-up (kernel compilation, allocation)
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    return batch * steps / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-images", type=int, default=4244)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()
    torch.manual_seed(0)
    print(f"{'model':16s} {'device':6s} {'mode':6s} {'img/s':>8s} {'min/epoch':>10s}")
    for name, make in MODELS.items():
        for dev_name, dev in devices():
            for train in (False, True):
                try:
                    r = rate(make(), dev, args.batch, args.steps, train)
                    print(f"{name:16s} {dev_name:6s} {'train' if train else 'frozen':6s} {r:8.1f} "
                          f"{args.train_images / r / 60:10.1f}", flush=True)
                except Exception as e:
                    print(f"{name:16s} {dev_name:6s} {'train' if train else 'frozen':6s}   FAILED: {type(e).__name__}: {e}",
                          flush=True)


if __name__ == "__main__":
    main()
