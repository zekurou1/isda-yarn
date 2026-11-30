"""Extra field-test numbers for the paper: bootstrap CIs, wrong answers turned into "not sure",
the Mudfish/Snakehead merge (post hoc), and how often each class is predicted."""
import csv, json, random
from collections import Counter
rows = list(csv.DictReader(open("reports/r20/field/per-photo.csv", encoding="utf-8")))
rows = [r for r in rows if r["where"] != "other"]
def ci(flags, n=2000, seed=0):
    rnd = random.Random(seed); k = len(flags)
    s = sorted(sum(rnd.choice(flags) for _ in range(k)) / k for _ in range(n)); return round(s[int(.025 * n)], 3), round(s[int(.975 * n)], 3)
out = {}
for g in ("market", "aquarium", "all"):
    R = rows if g == "all" else [r for r in rows if r["where"] == g]
    top1 = [r["top1"] == r["true"] for r in R]
    wrong = [r for r in R if r["top1"] != r["true"]]; right = [r for r in R if r["top1"] == r["true"]]
    same = lambda a, b: a == b or {a, b} == {"Mudfish", "Snakehead"}
    out[g] = {"n": len(R), "top1": round(sum(top1) / len(R), 3), "top1_ci95": ci(top1),
              "top3": round(sum(r["true"] in r["top3"].split(" | ") for r in R) / len(R), 3),
              "wrong_rejected": round(sum(r["status"] == "not_sure" for r in wrong) / len(wrong), 3) if wrong else None,
              "right_rejected": round(sum(r["status"] == "not_sure" for r in right) / len(right), 3) if right else None,
              "top1_mud_snake_merged": round(sum(same(r["top1"], r["true"]) for r in R) / len(R), 3)}
out["predicted_counts"] = Counter(r["top1"] for r in rows).most_common(6)
out["mudfish_predicted_but_not_mudfish"] = sum(r["top1"] == "Mudfish" and r["true"] != "Mudfish" for r in rows)
json.dump(out, open("reports/r20/field/field-stats.json", "w"), indent=1); print(json.dumps(out, indent=1))
