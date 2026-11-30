"""Save the app model's softmax outputs on val and test (for the coverage-accuracy figure)."""
import json, sys
import numpy as np, torch
sys.path.insert(0, "scripts")
from torchvision import datasets
from models import EVAL_TF, build
run = "runs/efficientnet_b0-full-strong"; classes = json.load(open(f"{run}/classes.json"))
m, _, _ = build("efficientnet_b0", len(classes), pretrained=False)
m.load_state_dict(torch.load(f"{run}/best.pt", map_location="cpu", weights_only=True)); m.eval()
out = {"classes": np.array(classes)}
for s in ("val", "test"):
    ds = datasets.ImageFolder(f"data/filtered/{s}", EVAL_TF)
    with torch.no_grad():
        out[f"{s}_probs"] = torch.cat([m(x).softmax(1) for x, _ in torch.utils.data.DataLoader(ds, batch_size=64)]).numpy()
    out[f"{s}_y"] = np.array([t for _, t in ds.samples])
np.savez("reports/r20/app-probs.npz", **out); print({k: v.shape for k, v in out.items()})
