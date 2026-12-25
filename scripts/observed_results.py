"""Recompute descriptive contrasts for the one common five-arm checkpoint."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter

from verify_campaign import MANIFEST_DIR, REPO_ROOT, compute_canonical_sha256, verify_campaign
from popper.eval.stats import paired_bootstrap_diff

ARMS = ("forward_only", "falsify_only", "popperian_dual", "nopo", "syn_exec")
MEASURES = (("z3_id_syn", 32, 1), ("z3_ood_syn", 32, 1),
            ("z3_ood_syn", 32, 32), ("z3_id_ref_narrow", 8, 1))
PAPER = REPO_ROOT / "paper/popper.md"
DATA = REPO_ROOT / "src/popper/data/z3spec_1000.json"


def checkpoint(run, step):
    """Verify ordering, count ranges and metric consistency before pairing."""
    metrics = run["metrics"]
    row = metrics["trajectory"][str(step)]
    indices = list(range(0, 120, 2))
    if (type(row["step"]) is not int or row["step"] != step or row["mid60_indices"] != indices
            or metrics["eval_id_indices"] != indices or metrics["eval_ood_indices"] != indices
            or row["z3_id_ref_narrow"]["eval_indices"] != indices):
        raise ValueError("Unmatched item order")
    scores = []
    for name, n, k in MEASURES:
        cell = row[name]
        counts = cell["counts_correct"]
        if cell["n_samples"] != n or len(counts) != 60 or any(
            type(c) is not int or not 0 <= c <= n for c in counts
        ):
            raise ValueError("Invalid per-item sample counts")
        values = [c/n if k == 1 else float(c > 0) for c in counts]
        if not math.isclose(sum(values)/60, cell["pass_at_k"][str(k)], abs_tol=1e-12, rel_tol=0):
            raise ValueError("Archived pass rate differs from per-item counts")
        scores.append(values)
    return scores


def render():
    audit = verify_campaign()
    if audit["corrupt_run_ids"] or audit["unexpected_files"]:
        raise ValueError("Inspect campaign integrity before reporting")
    raw = DATA.read_bytes()
    if hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != "d978a9adc54e186b92fda86728330f13750bd792":
        raise ValueError("Specification bank differs from archived runs")
    splits = json.loads(raw)["splits"]
    strata = {}
    for split in ("id_test", "ood_test"):
        strata[split] = [x["family"] for x in splits[split][:120:2]]
        if sorted(Counter(strata[split]).values()) != [12]*5:
            raise ValueError("Unbalanced specification families")
    runs = {}
    for arm in ARMS:
        rid = f"b1_qwen15b_{arm}_s43"
        if rid not in audit["complete_run_ids"]:
            raise ValueError(f"Unverified checkpoint source: {rid}")
        run = json.loads((MANIFEST_DIR / f"{rid}.json").read_bytes())
        if (compute_canonical_sha256(run) != run["content_sha256"] or run["arm"] != arm
                or run["seed"] != 43 or run["run_id"] != rid or run["completed_steps"] < 50
                or run["config"]["batch_prompts"] != 16 or run["config"]["group_size"] != 8):
            raise ValueError(f"Incompatible run: {rid}")
        runs[arm] = run
    common = set.intersection(*(set(r["metrics"]["trajectory"]) for r in runs.values()))
    if common != {"50"}:
        raise ValueError("Reassess the common checkpoint set")
    scores = {arm: checkpoint(run, 50) for arm, run in runs.items()}
    counts = audit["counts"]
    lines = [
        f"Of {audit['catalog_total']} planned records, {counts['complete']} meet the minimum "
        f"completion rule, {counts['incomplete']} are incomplete and {counts['missing']} are missing. "
        f"The verifier flags protocol deviations in {len(audit['runs_with_protocol_drift'])} records. "
        "These categories overlap.",
        "",
        "| Training arm | ID synthesis @1 | OOD synthesis @1 | OOD synthesis @32 | ID refutation @1 | Last step | Source |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for arm, run in runs.items():
        cells = " | ".join(f"{100*sum(v)/len(v):.2f}%" for v in scores[arm])
        lines.append(f"| [`{arm}`](../results/manifests/{run['run_id']}.json) | {cells} | "
                     f"{run['completed_steps']} | `{run['git_sha']}` |")
    lines.extend(["", "| Dual minus forward | OOD synthesis @1 | OOD synthesis @32 | ID refutation @1 |",
                  "|---|---:|---:|---:|"])
    for dual, forward in [(20, 20), (40, 40), (50, 50), (75, 75), (100, 50)]:
        a = checkpoint(runs["popperian_dual"], dual)
        b = checkpoint(runs["forward_only"], forward)
        cells = []
        for i in (1, 2, 3):
            family = strata["id_test" if i == 3 else "ood_test"]
            est = paired_bootstrap_diff(a[i], b[i], strata=family)
            cells.append(f"{100*est.diff:+.2f} [{100*est.ci_low:+.2f}, {100*est.ci_high:+.2f}]")
        lines.append(f"| Steps {dual} vs {forward} | " + " | ".join(cells) + " |")
    lines.extend(["", "| OOD family | Forward 50 | Dual 50 | Forward 75 | Dual 75 |",
                  "|---|---:|---:|---:|---:|"])
    for family in sorted(set(strata["ood_test"])):
        cells = []
        for step in (50, 75):
            for arm in ("forward_only", "popperian_dual"):
                hits = checkpoint(runs[arm], step)[2]
                solved = sum(h for h, f in zip(hits, strata["ood_test"]) if f == family)
                cells.append(f"{int(solved)}/12")
        lines.append(f"| `{family}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    block = render()
    if args.check:
        text = PAPER.read_text(encoding="utf-8")
        expected = "<!-- observed:start -->\n" + block + "\n<!-- observed:end -->"
        if text.count(expected) != 1:
            raise SystemExit("Observed results differ from verified checkpoints")
        print("Matched-checkpoint tables verified. Campaign completion is checked separately.")
    else:
        print(block)
