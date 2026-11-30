"""Check field photos against every Kaggle image we have (data/original20 + data/filtered).
Same perceptual hash as scripts/check_splits.py (imagehash.phash, 64 bits). Each field photo is hashed
as stored and after EXIF rotation; the smaller distance counts. Writes field-leak.json and a
side-by-side sheet for every pair within 12 bits."""
import json, os
import numpy as np, imagehash
from PIL import Image, ImageOps, ImageDraw
try:
    import pillow_heif; pillow_heif.register_heif_opener()
except ImportError:
    pass
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
def files(root):
    for d, _, fs in os.walk(root):
        for f in fs:
            if os.path.splitext(f)[1].lower() in EXTS:
                yield os.path.join(d, f)
def bits(h): return np.array(h.hash, dtype=bool).ravel()
ref, refh = [], []
for root in ("data/original20", "data/filtered"):
    for f in files(root):
        try:
            with Image.open(f) as im: refh.append(bits(imagehash.phash(im.convert("RGB")))); ref.append(f)
        except Exception: pass
R = np.array(refh)
out = []
for f in sorted(files("field-photos")):
    with Image.open(f) as im:
        hs = [bits(imagehash.phash(im.convert("RGB"))), bits(imagehash.phash(ImageOps.exif_transpose(im).convert("RGB")))]
    d = np.minimum((R != hs[0]).sum(1), (R != hs[1]).sum(1)); i = int(d.argmin())
    out.append({"file": f.replace("\\", "/"), "min_bits": int(d[i]), "nearest": ref[i].replace("\\", "/")})
json.dump({"reference_images": len(ref), "field_photos": len(out), "rows": out}, open("reports/r20/field/field-leak.json", "w"), indent=1)
close = sorted([r for r in out if r["min_bits"] <= 12], key=lambda r: r["min_bits"])
print("ref", len(ref), "field", len(out), "<=4:", sum(r["min_bits"] <= 4 for r in out), "<=8:", sum(r["min_bits"] <= 8 for r in out), "<=12:", len(close))
hist = {}
for r in out: hist[r["min_bits"]] = hist.get(r["min_bits"], 0) + 1
print("min-distance histogram", dict(sorted(hist.items())))
if close:
    W = Image.new("RGB", (440, 170 * len(close)), "white"); dr = ImageDraw.Draw(W)
    for k, r in enumerate(close):
        for j, p in enumerate((r["file"], r["nearest"])):
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB"); im.thumbnail((210, 150)); W.paste(im, (5 + 220 * j, 170 * k + 5))
        dr.text((5, 170 * k + 155), f"{k+1}: {r['min_bits']} bits  {os.path.basename(r['file'])}", fill="red")
    W.save("reports/r20/field/field-leak-sheet.jpg", quality=90)
