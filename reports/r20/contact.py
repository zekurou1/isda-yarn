import sys, os, random
from PIL import Image
c, pref, out = sys.argv[1], sys.argv[2], sys.argv[3]
fs = [os.path.join(r, n) for r, _, ns in os.walk("data/filtered") for n in ns if os.path.basename(r) == c and (n.split("__",1)[-1].startswith(pref) if pref != "other" else "_jpg.rf" not in n)]
random.seed(1); fs = random.sample(fs, min(12, len(fs)))
W = Image.new("RGB", (4*200, 3*150), "white")
for i, f in enumerate(fs):
    im = Image.open(f).convert("RGB"); im.thumbnail((196, 146)); W.paste(im, ((i%4)*200+2, (i//4)*150+2))
W.save(out); print(out)
