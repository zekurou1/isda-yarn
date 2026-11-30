import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from models import class_weights, scores  # noqa: E402


@pytest.fixture
def tiny(tmp_path):
    for split, n in (("train", 6), ("val", 3), ("test", 3)):
        for cls, colour in (("Tilapia", "red"), ("Catfish", "blue")):
            d = tmp_path / "data" / split / cls
            d.mkdir(parents=True)
            for k in range(n):
                Image.new("RGB", (64, 48), colour).save(d / f"{k}.jpg")
    return tmp_path


def run(args, cwd):
    r = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


@pytest.mark.parametrize("mode", ["frozen", "lastblock", "full"])
def test_train_writes_run_files(tiny, mode):
    out = tiny / "run"
    stdout = run([str(ROOT / "scripts" / "train.py"), "--model", "mobilenet_v2", "--mode", mode, "--epochs", "1",
                  "--batch", "4", "--device", "cpu", "--data", str(tiny / "data"), "--out", str(out),
                  "--no-pretrained"], ROOT)
    assert "best val macro-F1" in stdout
    assert (out / "best.pt").exists()
    assert json.loads((out / "classes.json").read_text()) == ["Catfish", "Tilapia"]
    assert len((out / "metrics.jsonl").read_text().splitlines()) == 1


def test_baseline_writes_model(tiny):
    out = tiny / "base"
    run([str(ROOT / "scripts" / "baseline.py"), "--device", "cpu", "--data", str(tiny / "data"), "--out", str(out),
         "--no-pretrained"], ROOT)
    assert (out / "model.joblib").exists() and (out / "features.npz").exists()
    assert "macro_f1" in json.loads((out / "metrics.json").read_text())["val"]


def test_class_weights_average_one():
    class DS:
        samples = [(None, 0)] * 30 + [(None, 1)] * 10
    w = class_weights(DS, 2)
    per_image_mean = (30 * float(w[0]) + 10 * float(w[1])) / 40
    assert abs(per_image_mean - 1.0) < 1e-6 and w[1] > w[0]


def test_scores_macro_f1_counts_small_classes():
    s = scores([0, 0, 0, 1], [0, 0, 0, 0])
    assert s["accuracy"] == 0.75 and s["macro_f1"] < 0.5


def test_optimizer_updates_model_params_on_igpu():
    """Regression: .to(DirectML) replaces Parameter objects; the optimizer must hold the new ones."""
    torch_directml = pytest.importorskip("torch_directml")
    import torch

    import train
    from models import build

    model, head, last = build("mobilenet_v2", 3, pretrained=False)
    model.to(torch_directml.device())
    opt = train.make_optimizer(model, head, last, "lastblock", 0.01)
    model_ids = {id(p) for p in model.parameters()}
    opt_params = [p for g in opt.param_groups for p in g["params"]]
    assert opt_params and all(id(p) in model_ids for p in opt_params)
    before = model.classifier[1].weight.detach().cpu().clone()
    x = torch.randn(4, 3, 64, 64).to(torch_directml.device())
    y = torch.tensor([0, 1, 2, 0]).to(torch_directml.device())
    torch.nn.functional.cross_entropy(model.train()(x), y).backward()
    opt.step()
    assert not torch.equal(before, model.classifier[1].weight.detach().cpu())


def test_label_check_raises_when_labels_change():
    import torch

    import train

    class BadDevice:
        type = "fake"

    class Mangled(torch.Tensor):
        pass

    y = torch.tensor([3, 1, 2])
    orig_to = torch.Tensor.to
    try:
        torch.Tensor.to = lambda self, *a, **k: torch.zeros_like(self) if a and isinstance(a[0], BadDevice) else orig_to(self, *a, **k)
        with pytest.raises(RuntimeError, match="Labels changed"):
            train.to_device_checked(y, BadDevice())
    finally:
        torch.Tensor.to = orig_to


def test_evaluate_scores_cnn_and_baseline(tiny):
    run([str(ROOT / "scripts" / "train.py"), "--model", "mobilenet_v2", "--epochs", "1", "--batch", "4",
         "--device", "cpu", "--data", str(tiny / "data"), "--out", str(tiny / "runs" / "m-lastblock"),
         "--no-pretrained"], ROOT)
    run([str(ROOT / "scripts" / "baseline.py"), "--device", "cpu", "--data", str(tiny / "data"),
         "--out", str(tiny / "runs" / "baseline-logreg"), "--no-pretrained"], ROOT)
    out = tiny / "reports"
    run([str(ROOT / "scripts" / "evaluate.py"), "--split", "test", "--data", str(tiny / "data"), "--out", str(out),
         "--runs", str(tiny / "runs" / "m-lastblock"), str(tiny / "runs" / "baseline-logreg")], ROOT)
    res = json.loads((out / "results-test.json").read_text())
    assert set(res) == {"m-lastblock", "baseline-logreg"}
    for r in res.values():
        assert 0 <= r["macro_f1"] <= 1 and r["images"] == 6 and set(r["per_class_f1"]) == {"Catfish", "Tilapia"}
    assert (out / "confusion-test-m-lastblock.png").exists() and (out / "results-test.md").exists()


def test_full_mode_trains_backbone_and_strong_aug_runs(tiny):
    import torch

    import train
    from models import build

    model, head, last = build("mobilenet_v2", 2, pretrained=False)
    opt = train.make_optimizer(model, head, last, "full", 0.01)
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n_opt == sum(p.numel() for p in model.parameters())
    assert opt.param_groups[1]["lr"] == pytest.approx(0.001)
    out = tiny / "strong"
    run([str(ROOT / "scripts" / "train.py"), "--model", "mobilenet_v2", "--mode", "full", "--aug", "strong",
         "--epochs", "1", "--batch", "4", "--device", "cpu", "--data", str(tiny / "data"), "--out", str(out),
         "--no-pretrained"], ROOT)
    assert json.loads((out / "config.json").read_text())["aug"] == "strong"
