"""A2: load the chosen model once and turn a photo into an answer for the app."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "app"))

from models import EVAL_TF, build  # noqa: E402
from preprocess import PhotoError, load_photo  # noqa: E402


class Predictor:
    def __init__(self, config=ROOT / "config" / "app.json"):
        cfg = json.loads(Path(config).read_text(encoding="utf-8"))
        run = ROOT / cfg["run"]
        self.threshold = float(cfg["threshold"])
        self.classes = json.loads((run / "classes.json").read_text(encoding="utf-8"))
        model_name = json.loads((run / "config.json").read_text(encoding="utf-8"))["model"]
        self.model, _, _ = build(model_name, len(self.classes), pretrained=False)
        self.model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
        self.model.eval()

    @torch.no_grad()
    def probabilities(self, image):
        x = EVAL_TF(image).unsqueeze(0)
        return torch.softmax(self.model(x), 1)[0]

    def predict(self, source, k=3):
        """Return {"status": "ok" | "not_sure" | "error", "top": [(species, prob), ...], "message": str}."""
        try:
            image = load_photo(source)
        except PhotoError as e:
            return {"status": "error", "top": [], "message": str(e)}
        probs = self.probabilities(image)
        values, idx = probs.topk(k)
        top = [(self.classes[i], float(v)) for v, i in zip(values, idx)]
        if top[0][1] < self.threshold:
            return {"status": "not_sure", "top": top,
                    "message": "Not sure: this may not be one of the 20 freshwater species we know, "
                               "or the photo is unclear. Try a clear side view of one fish."}
        return {"status": "ok", "top": top, "message": f"Most likely: {top[0][0]} ({top[0][1]:.0%})"}
