import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from significance import compare, mcnemar_exact  # noqa: E402


@pytest.mark.parametrize("b,c,p", [(0, 0, 1.0), (10, 0, 2 / 1024), (2, 8, 2 * 56 / 1024), (5, 5, 1.0)])
def test_mcnemar_exact_known_values(b, c, p):
    assert mcnemar_exact(b, c) == pytest.approx(p)


def test_compare_counts_disagreements_only():
    y = [0, 1, 2, 0, 1]
    preds = {"y": y, "files": [], "ref": [0, 1, 2, 1, 1], "other": [0, 0, 2, 1, 0]}
    r = compare(y, preds, "ref")["other"]
    assert (r["ref_only_right"], r["other_only_right"]) == (2, 0)
    assert r["acc_diff"] == pytest.approx(0.4)
    lo, hi = r["acc_diff_95ci"]
    assert lo <= 0.4 <= hi
