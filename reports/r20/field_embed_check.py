"""Second leak check: cosine similarity of the app model's image features (EfficientNetB0 penultimate
layer) between each field photo and every Kaggle image we have. Catches crops and resizes a hash misses.
Writes field-embed.json and a sheet of the 12 most similar pairs."""
import json, os, sys
import numpy as np, torch
from PIL import Image, ImageOps, ImageDraw
sys.path.insert(0, "scripts")
from models import EVAL_TF, build
try:
    import pillow_heif; pillow_heif.register_heif_opener()
except ImportError: pass
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
def files(root):
    return sorted(os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if os.path.splitext(f)[1].lower() in EXTS)
run = "runs/efficientnet_b0-full-strong"; classes = json.load(open(f"{run}/classes.json"))
m, _, _ = build("efficientnet_b0", len(classes), pretrained=False)
m.load_state_dict(torch.load(f"{run}/best.pt", map_location="cpu", weights_only=True)); m.eval()
m.classifier = torch.nn.Identity()
torch.set_num_threads(os.cpu_count())
def feats(paths):
    out = []
    for i in range(0, len(paths), 64):
        xs = []
        for p in paths[i:i + 64]:
            try: xs.append(EVAL_TF(ImageOps.exif_transpose(Image.open(p)).convert("RGB")))
            except Exception: xs.append(torch.zeros(3, 224, 224))
        with torch.no_grad(): f = m(torch.stack(xs))
        out.append(torch.nn.functional.normalize(f, dim=1).numpy())
    return np.concatenate(out)
ref = sorted(set(files("data/original20")) | set(files("data/filtered")))
field = files("field-photos")
F, R = feats(field), feats(ref)
S = F @ R.T; j = S.argmax(1)
rows = [{"file": field[i].replace("\\", "/"), "cos": round(float(S[i, j[i]]), 4), "nearest": ref[j[i]].replace("\\", "/")} for i in range(len(field))]
json.dump({"reference_images": len(ref), "rows": rows}, open("reports/r20/field/field-embed.json", "w"), indent=1)
# Same-dataset baseline: how similar are known copies? Use val images vs train.
cos = np.array([r["cos"] for r in rows]); print("field photos", len(rows), "refs", len(ref), "cos max", cos.max(), "p99", np.percentile(cos, 99), ">=0.95:", int((cos >= 0.95).sum()), ">=0.90:", int((cos >= 0.90).sum()))
top = sorted(rows, key=lambda r: -r["cos"])[:12]
W = Image.new("RGB", (440, 170 * len(top)), "white"); dr = ImageDraw.Draw(W)
for k, r in enumerate(top):
    for c, p in enumerate((r["file"], r["nearest"])):
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB"); im.thumbnail((210, 150)); W.paste(im, (5 + 220 * c, 170 * k + 5))
    dr.text((5, 170 * k + 155), f"{k+1}: cos {r['cos']}  {os.path.basename(r['file'])}", fill="red")
W.save("reports/r20/field/field-embed-sheet.jpg", quality=90)
