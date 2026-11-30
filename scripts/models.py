"""Shared model, data and metric helpers for training, the baseline and evaluation."""
import random

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
from sklearn.metrics import accuracy_score, f1_score
from torchvision import datasets, transforms

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# Benchmark (evidence/benchmark-2026-11-05.txt): MobileNetV2 runs faster on the CPU, the others on the iGPU.
PREFERRED_DEVICE = {"mobilenet_v2": "cpu", "efficientnet_b0": "igpu", "resnet50": "igpu"}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(model_name, choice="auto"):
    if choice in ("auto", "cuda") and torch.cuda.is_available():  # e.g. a Kaggle Notebooks GPU
        return torch.device("cuda")
    want = PREFERRED_DEVICE.get(model_name, "cpu") if choice in ("auto", "cuda") else choice
    if want == "igpu":
        try:
            import torch_directml
            return torch_directml.device()
        except Exception as e:
            print(f"DirectML unavailable ({e}); using CPU")
    return torch.device("cpu")


def build(name, num_classes, pretrained=True):
    """Return (model, head module, last-block module) with a fresh classifier for num_classes.

    Modules, not parameter lists: moving a model to DirectML replaces its Parameter objects,
    so callers must collect parameters only after model.to(device).
    """
    if name == "mobilenet_v2":
        m = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        head, last = m.classifier, m.features[-3:]
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        head, last = m.classifier, m.features[-2:]
    elif name == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        head, last = m.fc, m.layer4
    else:
        raise SystemExit(f"Unknown model {name}")
    return m, head, last


def feature_extractor(name, pretrained=True):
    """The pretrained network with its classifier removed (outputs pooled features)."""
    m, _, _ = build(name, 1, pretrained)
    if name == "resnet50":
        m.fc = nn.Identity()
    else:
        m.classifier = nn.Identity()
    return m.eval()


# Stronger augmentation for classes shot in one setting (same tray, same angle): bigger crops,
# any rotation, colour shifts and some greyscale, so the model leans less on background and lighting.
STRONG_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(180),
    transforms.ColorJitter(0.4, 0.4, 0.4, 0.05),
    transforms.RandomGrayscale(0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def loaders(data_dir, batch, workers=0, train_tf=TRAIN_TF):
    """ImageFolder loaders for train/val/test; class order is the sorted folder names (same in every split)."""
    sets = {s: datasets.ImageFolder(f"{data_dir}/{s}", train_tf if s == "train" else EVAL_TF)
            for s in ("train", "val", "test")}
    classes = sets["train"].classes
    for s in ("val", "test"):
        if sets[s].classes != classes:
            raise SystemExit(f"{s} classes differ from train classes")
    dl = {s: torch.utils.data.DataLoader(d, batch_size=batch, shuffle=(s == "train"), num_workers=workers)
          for s, d in sets.items()}
    return dl, classes


def class_weights(dataset, num_classes):
    """Inverse-frequency weights (scikit-learn's "balanced"): averaged over training images, the weight is 1."""
    counts = np.bincount([y for _, y in dataset.samples], minlength=num_classes).astype(float)
    w = counts.sum() / (num_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


def scores(y_true, y_pred):
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}
