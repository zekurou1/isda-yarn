import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_filtered  # noqa: E402
import check_splits  # noqa: E402
import dataset_stats  # noqa: E402


def img(path, seed, size=(64, 48)):
    """A distinct picture per seed: stripes plus a box, so perceptual hashes differ."""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, (seed * 37 % 255, 80, 160))
    d = ImageDraw.Draw(im)
    for k in range(0, size[0], 4 + seed % 5):
        d.line([(k, 0), (k + seed % 7 * 5, size[1])], fill=(255, 255, 255), width=1 + seed % 3)
    d.rectangle([seed % 20, seed % 15, seed % 20 + 18, seed % 15 + 14], fill=(0, 0, 0))
    im.save(path)


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "raw" / "FishImgDataset"
    img(root / "train" / "Tilapia" / "t1.jpg", 1)
    img(root / "train" / "Tilapia" / "t2.jpg", 2)
    img(root / "train" / "Bangus" / "b1.jpg", 3)
    img(root / "val" / "Tilapia" / "t3.jpg", 4)
    img(root / "test" / "Tilapia" / "t1copy.jpg", 1)  # same picture as train/Tilapia/t1.jpg
    img(root / "test" / "Bangus" / "b2.jpg", 9)
    (root / "test" / "Bangus" / "broken.jpg").write_bytes(b"not an image")
    return tmp_path / "raw", root


def test_stats_counts_and_unreadable(dataset):
    raw, _ = dataset
    rows, bad = dataset_stats.collect(raw)
    got = {(r["class"], r["split"]): (r["images"], r["unreadable"]) for r in rows}
    assert got[("Tilapia", "train")] == (2, 0)
    assert got[("Bangus", "test")] == (1, 1)
    assert len(bad) == 1 and bad[0].endswith("broken.jpg")


def test_cross_split_duplicate_found_and_test_copy_removed(dataset):
    raw, root = dataset
    items = check_splits.hash_images(raw, set())
    pairs = check_splits.near_pairs(items, 4)
    assert len(pairs) == 1
    i, j, _ = pairs[0]
    names = {items[i][2], items[j][2]}
    assert str(root / "test" / "Tilapia" / "t1copy.jpg") in names
    # recheck after excluding the later-split copy finds nothing
    items2 = check_splits.hash_images(raw, {str(root / "test" / "Tilapia" / "t1copy.jpg")})
    assert check_splits.near_pairs(items2, 4) == []


def test_grouped_split_drops_copies_and_other_classes(dataset, tmp_path):
    raw, root = dataset
    cfg = tmp_path / "classes.json"
    cfg.write_text(json.dumps({"keep": ["Tilapia"], "merge": {}}), encoding="utf-8")
    counts, stats = build_filtered.build(raw, cfg, tmp_path / "filtered")
    assert sum(counts.values()) == 3  # t1, t2, t3; t1copy collapsed into t1
    assert stats["copies_dropped"] == 1
    assert not (tmp_path / "filtered" / "train" / "Bangus").exists()
    assert (root / "test" / "Tilapia" / "t1copy.jpg").exists()  # raw untouched


def test_grouped_split_is_leak_free_and_70_15_15(tmp_path):
    root = tmp_path / "raw" / "D"
    for k in range(40):
        img(root / "train" / "Tilapia" / f"u{k}.jpg", 100 + k, size=(96, 64))
    for k in range(10):  # copies of train images placed in test
        img(root / "test" / "Tilapia" / f"c{k}.jpg", 100 + k, size=(96, 64))
    cfg = tmp_path / "classes.json"
    cfg.write_text(json.dumps({"keep": ["Tilapia"], "merge": {}}), encoding="utf-8")
    out = tmp_path / "filtered"
    counts, stats = build_filtered.build(tmp_path / "raw", cfg, out)
    n = sum(counts.values())
    assert counts[("val", "Tilapia")] == round(n * 0.15) and counts[("test", "Tilapia")] == round(n * 0.15)
    items = check_splits.hash_images(out, set())
    assert check_splits.near_pairs(items, 4) == []
    again, _ = build_filtered.build(tmp_path / "raw", cfg, tmp_path / "filtered2")
    assert again == counts  # same seed, same split


def test_build_filtered_rejects_misspelled_class(dataset, tmp_path):
    raw, _ = dataset
    cfg = tmp_path / "classes.json"
    cfg.write_text(json.dumps({"keep": ["Tilapa"], "merge": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="Tilapa"):
        build_filtered.build(raw, cfg, tmp_path / "filtered")


def test_merge_relabels_into_target_class(dataset, tmp_path):
    raw, _ = dataset
    cfg = tmp_path / "classes.json"
    cfg.write_text(json.dumps({"keep": ["Tilapia", "Bangus"], "merge": {"Bangus": "Tilapia"}}), encoding="utf-8")
    counts, _ = build_filtered.build(raw, cfg, tmp_path / "filtered")
    assert sum(v for (s, c), v in counts.items() if c == "Tilapia") == 5 and not any(c == "Bangus" for _, c in counts)
