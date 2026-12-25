"""Reproduce the exploratory paper and reject misaligned or altered checkpoints."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import observed_results as report


def load_arm(arm):
    return json.loads((report.MANIFEST_DIR / f"b1_qwen15b_{arm}_s43.json").read_bytes())


def test_empirical_paper_matches_archive():
    paper = report.PAPER.read_text(encoding="utf-8")
    assert "<!-- observed:start -->\n" + report.render() + "\n<!-- observed:end -->" in paper
    assert "[PENDING" not in paper
    for arm, expected in (("forward_only", (367, 18, 34)), ("popperian_dual", (300, 17, 14))):
        points = load_arm(arm)["metrics"]["trajectory"]
        early = points["50"]["z3_ood_syn"]["counts_correct"]
        late = points["75"]["z3_ood_syn"]["counts_correct"]
        assert (sum(early), sum(x > 0 for x in early), sum(x > 0 for x in late)) == expected
    forward, dual = [
        load_arm(arm)["metrics"]["trajectory"]["50"]["z3_ood_syn"]["counts_correct"]
        for arm in ("forward_only", "popperian_dual")
    ]
    pairs = [(a > 0, b > 0) for a, b in zip(forward, dual)]
    assert (pairs.count((True, True)), pairs.count((True, False)), pairs.count((False, True))) == (16, 2, 1)
    assert "solved 16 of the same problems" in paper
    assert "300 correct OOD samples out of 1,920, compared with 367" in paper
    assert "forward-only solved 34 problems and dual solved 14" in paper


@pytest.mark.parametrize("fault", ["order", "negative", "boolean", "denominator", "pass_rate"])
def test_reject_invalid_pairs(fault):
    run = load_arm("forward_only")
    row = run["metrics"]["trajectory"]["50"]
    cell = row["z3_ood_syn"]
    if fault == "order":
        row["mid60_indices"].reverse()
    elif fault == "negative":
        cell["counts_correct"][0] = -1
    elif fault == "boolean":
        cell["counts_correct"][0] = True
    elif fault == "denominator":
        cell["n_samples"] = 16
    else:
        cell["pass_at_k"]["32"] = 0.999
    with pytest.raises(ValueError):
        report.checkpoint(run, 50)
