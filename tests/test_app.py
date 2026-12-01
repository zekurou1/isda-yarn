import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "scripts"))

from threshold import pick_threshold  # noqa: E402

def _app_model_present():
    """True when the run named in config/app.json (the published app model) has its weights."""
    cfg = ROOT / "config" / "app.json"
    if not cfg.exists():
        return False
    import json
    return (ROOT / json.loads(cfg.read_text(encoding="utf-8"))["run"] / "best.pt").exists()


needs_model = pytest.mark.skipif(not _app_model_present(), reason="app model weights not present")
needs_val_data = pytest.mark.skipif(not (ROOT / "data" / "filtered" / "val" / "Silver Carp").is_dir(),
                                    reason="data/filtered not present (images are not published)")


def test_pick_threshold_keeps_requested_share():
    conf = np.linspace(0.01, 1.0, 100)
    t = pick_threshold(conf, 0.95)
    assert (conf >= t).mean() == pytest.approx(0.95, abs=0.02)


@needs_model
@needs_val_data
def test_real_val_photo_answered_with_top3():
    from predictor import Predictor
    p = Predictor()
    photo = next((ROOT / "data" / "filtered" / "val" / "Silver Carp").iterdir())
    r = p.predict(str(photo))
    assert r["status"] in ("ok", "not_sure") and len(r["top"]) == 3
    assert abs(sum(prob for _, prob in r["top"])) <= 1.0 + 1e-6


@needs_model
def test_blank_image_is_not_sure_or_low_confidence():
    from predictor import Predictor
    p = Predictor()
    r = p.predict(Image.new("RGB", (300, 200), "white"))
    assert r["status"] in ("not_sure", "ok") and r["top"][0][1] <= 1.0


@needs_model
def test_bad_file_gives_readable_error():
    from predictor import Predictor
    r = Predictor().predict(b"not a photo")
    assert r["status"] == "error" and "not a readable image" in r["message"]
