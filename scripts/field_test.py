"""Score real-world photos (wet market, pet shop) with the app's model, split by buyer group.

Folder layout: the group is WHERE the photo was taken; the species folder is the TRUE species
(names exactly as in config/classes.json). Any species may appear under both groups
(for example knifefish is sold as food and as an aquarium fish).
    field-photos/
        Market Fish/    Tilapia/ img001.jpg ...   Knifefish/ ...   (photos taken at a wet market)
        Aquarium Fish/  Gold Fish/ ...            Knifefish/ ...   (photos taken at a pet/aquarium shop)
        _other/         fish or objects outside the 20 species (should get "not sure")

Writes reports/field/results.md, results.json and per-photo.csv.
Usage: python scripts/field_test.py --photos field-photos
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from predictor import Predictor  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp"}
OTHER = "_other"


def score(rows):
    n = len(rows)
    if not n:
        return {"photos": 0}
    top1 = sum(r["top1"] == r["true"] for r in rows)
    top3 = sum(r["true"] in r["top3"] for r in rows)
    unsure = sum(r["status"] == "not_sure" for r in rows)
    answered = [r for r in rows if r["status"] == "ok"]
    right_answered = sum(r["top1"] == r["true"] for r in answered)
    wrong_confident = len(answered) - right_answered
    return {"photos": n, "species": len({r["true"] for r in rows}),
            "top1": top1 / n, "top3": top3 / n, "not_sure": unsure / n,
            "acc_when_answered": right_answered / len(answered) if answered else None,
            "confident_wrong": wrong_confident}


def pct(x):
    return "-" if x is None else f"{x:.1%}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", default="field-photos")
    ap.add_argument("--out", default="reports/field")
    ap.add_argument("--exclude", help="text file of photo paths (relative to --photos) to skip, e.g. copies of dataset images")
    args = ap.parse_args()

    p = Predictor()
    photos = Path(args.photos)
    if not photos.is_dir():
        raise SystemExit(f"Photo folder not found: {photos.resolve()}\n"
                         "Make it, with one subfolder per species (names as in config/classes.json) plus _other.")
    GROUP_DIRS = {"Market Fish": "market", "Aquarium Fish": "aquarium"}
    dirs = []  # (species folder, group)
    for d in photos.iterdir():
        if not d.is_dir():
            continue
        if d.name in GROUP_DIRS:
            dirs += [(x, GROUP_DIRS[d.name]) for x in d.iterdir() if x.is_dir()]
        elif d.name == OTHER:
            dirs.append((d, "other"))
        else:
            raise SystemExit(f"Put species folders inside 'Market Fish' or 'Aquarium Fish', not at the top: {d.name}")
    bad = [d.name for d, _ in dirs if d.name != OTHER and d.name not in p.classes]
    if bad:
        raise SystemExit(f"Folder names not in the 20 classes: {bad}")

    skip = set()
    if args.exclude:
        skip = {ln.strip().replace("\\", "/") for ln in Path(args.exclude).read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("#")}
    rows, errors, skipped = [], [], []
    for d, grp in sorted(dirs, key=lambda x: (x[1], x[0].name)):
        for f in sorted(x for x in d.iterdir() if x.suffix.lower() in EXTS):
            rel = f.relative_to(photos).as_posix()
            if rel in skip:
                skipped.append(rel)
                continue
            r = p.predict(str(f), k=3)
            if r["status"] == "error":
                errors.append((str(f), r["message"]))
                continue
            rows.append({"file": str(f.relative_to(photos)), "true": d.name,
                         "group": "other" if d.name == OTHER else grp,
                         "status": r["status"], "top1": r["top"][0][0], "conf": round(r["top"][0][1], 4),
                         "top3": [c for c, _ in r["top"]]})

    if not rows:
        raise SystemExit(f"No photos found in {photos.resolve()}. Put .jpg/.png/.heic files inside the species folders.")
    in_list = [r for r in rows if r["group"] != "other"]
    other = [r for r in rows if r["group"] == "other"]
    res = {g: score([r for r in in_list if r["group"] == g]) for g in ("market", "aquarium")}
    res["all 20 species"] = score(in_list)
    rejected = sum(r["status"] == "not_sure" for r in other)
    res["out of list"] = {"photos": len(other), "rejected": rejected / len(other) if other else None}
    mixups = Counter((r["true"], r["top1"]) for r in in_list if r["top1"] != r["true"])

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"results": res, "mixups": [[a, b, n] for (a, b), n in mixups.most_common()],
                                                  "errors": errors, "excluded": skipped, "threshold": p.threshold}, indent=1), encoding="utf-8")
    with (out / "per-photo.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "true", "where", "status", "top1", "conf", "top3"])
        for r in rows:
            w.writerow([r["file"], r["true"], r["group"], r["status"], r["top1"], r["conf"], " | ".join(r["top3"])])

    lines = [f"Field test, threshold {p.threshold:.2f}", "",
             "| Group | Photos | Species | Top-1 | Top-3 | \"Not sure\" | Acc. when answered | Confident wrong |",
             "|---|---|---|---|---|---|---|---|"]
    for g in ("market", "aquarium", "all 20 species"):
        s = res[g]
        if s["photos"]:
            lines.append(f"| {g} | {s['photos']} | {s['species']} | {pct(s['top1'])} | {pct(s['top3'])} | "
                         f"{pct(s['not_sure'])} | {pct(s['acc_when_answered'])} | {s['confident_wrong']} |")
        else:
            lines.append(f"| {g} | 0 | - | - | - | - | - | - |")
    o = res["out of list"]
    lines += ["", f"Out-of-list photos: {o['photos']}, rejected as \"not sure\": {pct(o['rejected'])}"]
    if mixups:
        lines += ["", "Mix-ups (true -> predicted, count):"] + [f"- {a} -> {b}: {n}" for (a, b), n in mixups.most_common(10)]
    if errors:
        lines += ["", f"Unreadable photos skipped: {len(errors)}"]
    if skipped:
        lines += ["", f"Excluded (listed in {args.exclude}): {len(skipped)}"] + [f"- {s}" for s in skipped]
    missing = sorted(set(p.classes) - {r["true"] for r in in_list})
    if missing:
        lines += ["", "Species with no field photos: " + ", ".join(missing)]
    per = defaultdict(list)
    for r in in_list:
        per[(r["true"], r["group"])].append(r["top1"] == r["true"])
    lines += ["", "| Species | Where | Photos | Top-1 |", "|---|---|---|---|"]
    lines += [f"| {k} | {g} | {len(v)} | {sum(v)}/{len(v)} |" for (k, g), v in sorted(per.items())]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
