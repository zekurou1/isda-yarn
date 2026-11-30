"""Apply the val-chosen threshold to the test set (app model) and check which carp swaps it catches."""
import json, sys
import numpy as np, torch
sys.path.insert(0, "scripts")
from torchvision import datasets
from models import EVAL_TF, build
cfg = json.load(open("config/app.json")); thr = cfg["threshold"]
run = cfg["run"]; classes = json.load(open(f"{run}/classes.json"))
m, _, _ = build(json.load(open(f"{run}/config.json"))["model"], len(classes), pretrained=False)
m.load_state_dict(torch.load(f"{run}/best.pt", map_location="cpu", weights_only=True)); m.eval()
ds = datasets.ImageFolder("data/filtered/test", EVAL_TF); y = np.array([t for _, t in ds.samples])
with torch.no_grad():
    pb = torch.cat([m(x).softmax(1) for x, _ in torch.utils.data.DataLoader(ds, batch_size=64)]).numpy()
conf, pred = pb.max(1), pb.argmax(1); ok = pred == y; ans = conf >= thr
top3 = (np.argsort(-pb, 1)[:, :3] == y[:, None]).any(1)
r = {"threshold": thr, "answered": float(ans.mean()), "acc_when_answered": float(ok[ans].mean()),
     "wrong_rejected": float((~ans & ~ok).sum() / (~ok).sum()), "correct_rejected": float((~ans & ok).sum() / ok.sum()),
     "top1": float(ok.mean()), "top3": float(top3.mean()), "wrong": int((~ok).sum())}
G, I = classes.index("Grass Carp"), classes.index("Indian Carp")
sw = [(int(y[i]), int(pred[i]), round(float(conf[i]), 3)) for i in range(len(y)) if {y[i], pred[i]} == {G, I}]
r["grass_indian_swaps"] = sw; r["swaps_caught"] = sum(c < thr for _, _, c in sw)
print(json.dumps(r, indent=1)); json.dump(r, open("reports/r20/test/threshold-test.json", "w"), indent=1)
