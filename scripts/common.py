"""Shared helpers: find the dataset's split folders and list its images."""
from pathlib import Path

SPLIT_NAMES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}
SPLIT_ORDER = ["train", "val", "test"]  # duplicate removal keeps the earliest split's copy
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_splits(root):
    """Return {canonical split: folder} for the first folder under root (depth <= 3) that holds train and test."""
    root = Path(root)
    for d in [root, *sorted(p for p in root.rglob("*") if p.is_dir() and len(p.relative_to(root).parts) <= 3)]:
        found = {SPLIT_NAMES[c.name.lower()]: c for c in d.iterdir() if c.is_dir() and c.name.lower() in SPLIT_NAMES}
        if "train" in found and "test" in found:
            return found
    raise SystemExit(f"No folder with train/ and test/ found under {root}")


def list_images(splits):
    """Yield (split, class name, path) for every image file, in a stable order."""
    for split in SPLIT_ORDER:
        if split not in splits:
            continue
        for cls in sorted(p for p in splits[split].iterdir() if p.is_dir()):
            for f in sorted(cls.iterdir()):
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                    yield split, cls.name, f


def read_list(path):
    """Read a file of paths (one per line) into a set; missing file means empty."""
    p = Path(path) if path else None
    if not p or not p.exists():
        return set()
    return {line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()}
