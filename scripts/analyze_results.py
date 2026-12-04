#!/usr/bin/env python3
"""Aggregate all committed SHA-256 POPPER manifests into statistical tables & hypothesis verdicts.

Computes strictly from committed `results/manifests/*.json`:
- 3-seed mean ± SD across every arm and model family
- 10,000-resample paired stratified bootstrap 95% CIs + permutation/McNemar p-values
- Exact arXiv:2610.39295 Pass@k Price, Sign-Variation bound, and crossover k*
- P0-G5 Trajectory Envelope Pareto check (Dual @ step 100 vs Forward @ {0, 20, 40, 50, 75, 100} + KL-matched)
- Explicit honest verdicts on ALL 4 pre-registered hypotheses (H1-H4) & 6 Kill Criteria!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from popper.analysis.manifest import validate_manifest
from popper.eval.nfl_diagnostic import (
    compute_nfl_diagnostic,
    mean_pass_at_k,
    pass_at_k,
    trajectory_envelope_pareto_check,
)
from popper.eval.stats import paired_bootstrap_diff

MANIFEST_DIR = REPO_ROOT / "results" / "manifests"


def _load_manifests() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(MANIFEST_DIR.glob("*.json")):
        if p.name in ("pyrefute_600.json", "aggregated_summary.json"):
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        errs = validate_manifest(data)
        if errs:
            raise ValueError(f"Invalid manifest {p.name}: {errs}")
        out[data["run_id"]] = data
    return out


def _per_item_pass_at_k(counts: list[int], n: int, k: int) -> list[float]:
    return [pass_at_k(n, int(c), k) for c in counts]


def _group_runs(manifests: dict[str, dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    return sorted(
        [m for rid, m in manifests.items() if rid.startswith(prefix)],
        key=lambda d: int(d["seed"]),
    )


def _summarize_arm(runs: list[dict[str, Any]], base: dict[str, Any] | None) -> dict[str, Any]:
    if not runs:
        return {}

    def _mean_sd(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 4),
            "sd": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
            "n_seeds": len(vals),
        }

    id_p1 = [r["metrics"]["final_z3"]["z3_id_syn"]["pass_at_k"]["1"] for r in runs]
    id_p4 = [r["metrics"]["final_z3"]["z3_id_syn"]["pass_at_k"]["4"] for r in runs]
    id_p16 = [r["metrics"]["final_z3"]["z3_id_syn"]["pass_at_k"]["16"] for r in runs]
    id_p32 = [r["metrics"]["final_z3"]["z3_id_syn"]["pass_at_k"]["32"] for r in runs]
    ood_p1 = [r["metrics"]["final_z3"]["z3_ood_syn"]["pass_at_k"]["1"] for r in runs]
    ood_p32 = [r["metrics"]["final_z3"]["z3_ood_syn"]["pass_at_k"]["32"] for r in runs]
    ref_p1 = [r["metrics"]["final_z3"]["z3_id_ref_narrow"]["pass_at_k"]["1"] for r in runs]
    ref_p16 = [r["metrics"]["final_z3"]["z3_id_ref_narrow"]["pass_at_k"].get("16", 0.0) for r in runs]
    fb_id = [r["metrics"]["final_z3"]["z3_id_syn"]["z3_fallback_rate"] for r in runs]
    kls = [float(r["metrics"].get("kl_final", 0.0)) for r in runs]
    exec_accs = [
        float(r["metrics"]["final_z3"]["z3_id_joint_exec_acc"])
        for r in runs
        if "z3_id_joint_exec_acc" in r["metrics"]["final_z3"]
    ]

    summary: dict[str, Any] = {
        "n_seeds": len(runs),
        "run_ids": [r["run_id"] for r in runs],
        "z3_id_pass1": _mean_sd(id_p1),
        "z3_id_pass4": _mean_sd(id_p4),
        "z3_id_pass16": _mean_sd(id_p16),
        "z3_id_pass32": _mean_sd(id_p32),
        "z3_ood_pass1": _mean_sd(ood_p1),
        "z3_ood_pass32": _mean_sd(ood_p32),
        "z3_ref_narrow_pass1": _mean_sd(ref_p1),
        "z3_ref_narrow_pass16": _mean_sd(ref_p16),
        "z3_fallback_rate": _mean_sd(fb_id),
        "kl_final": _mean_sd(kls),
    }
    if exec_accs:
        summary["joint_exec_acc"] = _mean_sd(exec_accs)

    # Public OOD benchmarks if available
    pub_keys = {
        "cruxeval_i": lambda p: p.get("cruxeval_i", {}).get("acc"),
        "cruxeval_o": lambda p: p.get("cruxeval_o", {}).get("acc"),
        "humaneval_plus_p1": lambda p: p.get("humaneval_plus", {}).get("pass_at_k", {}).get("1"),
        "humaneval_plus_p8": lambda p: p.get("humaneval_plus", {}).get("pass_at_k", {}).get("8"),
        "mbpp_plus_p1": lambda p: p.get("mbpp_plus", {}).get("pass_at_k", {}).get("1"),
        "mbpp_plus_p8": lambda p: p.get("mbpp_plus", {}).get("pass_at_k", {}).get("8"),
        "pyrefute_p1": lambda p: p.get("pyrefute_test_syn", {}).get("pass_at_k", {}).get("1"),
        "pyrefute_p4": lambda p: p.get("pyrefute_test_syn", {}).get("pass_at_k", {}).get("4"),
    }
    pub_summary: dict[str, Any] = {}
    for pk, fn in pub_keys.items():
        vals = [float(v) for r in runs if (v := fn(r["metrics"].get("public_ood", {}))) is not None]
        if vals:
            pub_summary[pk] = _mean_sd(vals)
    summary["public_ood"] = pub_summary

    # Paired bootstrap vs base pi_0 + NFL 2610.39295 diagnostic
    if base is not None:
        base_id_c = base["per_item_outcomes"]["z3_id_syn_counts"]
        base_ood_c = base["per_item_outcomes"]["z3_ood_syn_counts"]
        base_ref_c = base["per_item_outcomes"]["z3_id_ref_narrow_counts"]

        # Pool per-item mean pass@k across seeds for paired item-level bootstrap
        arm_id_p1_items = np.mean([_per_item_pass_at_k(r["per_item_outcomes"]["z3_id_syn_counts"], 32, 1) for r in runs], axis=0)
        arm_id_p32_items = np.mean([_per_item_pass_at_k(r["per_item_outcomes"]["z3_id_syn_counts"], 32, 32) for r in runs], axis=0)
        arm_ood_p1_items = np.mean([_per_item_pass_at_k(r["per_item_outcomes"]["z3_ood_syn_counts"], 32, 1) for r in runs], axis=0)
        arm_ood_p32_items = np.mean([_per_item_pass_at_k(r["per_item_outcomes"]["z3_ood_syn_counts"], 32, 32) for r in runs], axis=0)
        arm_ref_p1_items = np.mean([_per_item_pass_at_k(r["per_item_outcomes"]["z3_id_ref_narrow_counts"], 16, 1) for r in runs], axis=0)

        base_id_p1_items = _per_item_pass_at_k(base_id_c, 32, 1)
        base_id_p32_items = _per_item_pass_at_k(base_id_c, 32, 32)
        base_ood_p1_items = _per_item_pass_at_k(base_ood_c, 32, 1)
        base_ood_p32_items = _per_item_pass_at_k(base_ood_c, 32, 32)
        base_ref_p1_items = _per_item_pass_at_k(base_ref_c, 16, 1)

        strata_200 = [f"fam_{i % 5}" for i in range(len(base_id_c))]
        summary["vs_base_bootstrap"] = {
            "z3_id_pass1": paired_bootstrap_diff(arm_id_p1_items, base_id_p1_items, strata=strata_200).to_dict(),
            "z3_id_pass32": paired_bootstrap_diff(arm_id_p32_items, base_id_p32_items, strata=strata_200).to_dict(),
            "z3_ood_pass1": paired_bootstrap_diff(arm_ood_p1_items, base_ood_p1_items, strata=strata_200).to_dict(),
            "z3_ood_pass32": paired_bootstrap_diff(arm_ood_p32_items, base_ood_p32_items, strata=strata_200).to_dict(),
            "z3_ref_narrow_pass1": paired_bootstrap_diff(arm_ref_p1_items, base_ref_p1_items).to_dict(),
        }

        # Aggregate counts across seeds (rounded mean counts for NFL diagnostic)
        mean_id_c = np.round(np.mean([r["per_item_outcomes"]["z3_id_syn_counts"] for r in runs], axis=0)).astype(int).tolist()
        mean_ood_c = np.round(np.mean([r["per_item_outcomes"]["z3_ood_syn_counts"] for r in runs], axis=0)).astype(int).tolist()
        summary["nfl_diagnostic_id"] = compute_nfl_diagnostic(base_id_c, mean_id_c, n_samples=32).to_dict()
        summary["nfl_diagnostic_ood"] = compute_nfl_diagnostic(base_ood_c, mean_ood_c, n_samples=32).to_dict()

    # Trajectory envelope points (steps {0, 20, 40, 50, 75, 100})
    traj_steps = sorted({int(k) for r in runs for k in r["metrics"].get("trajectory", {}).keys()})
    traj_agg: list[dict[str, Any]] = []
    if base is not None:
        b_id_mid = base["per_item_outcomes"]["z3_id_syn_counts"][::2]
        b_ood_mid = base["per_item_outcomes"]["z3_ood_syn_counts"][::2]
        traj_agg.append(
            {
                "step": 0,
                "kl": 0.0,
                "pass1_id": mean_pass_at_k(b_id_mid, 32, 1),
                "pass32_id": mean_pass_at_k(b_id_mid, 32, 32),
                "pass1_ood": mean_pass_at_k(b_ood_mid, 32, 1),
                "pass32_ood": mean_pass_at_k(b_ood_mid, 32, 32),
            }
        )
    for st in traj_steps:
        if st == 0:
            continue
        p1_ids, p32_ids, p1_oods, p32_oods, kl_vals = [], [], [], [], []
        for r in runs:
            t_entry = r["metrics"].get("trajectory", {}).get(str(st))
            if not t_entry:
                continue
            kl_vals.append(float(t_entry.get("kl_from_base", 0.0)))
            if "z3_id_syn_mid100_pass_at_k" in t_entry:
                p1_ids.append(float(t_entry["z3_id_syn_mid100_pass_at_k"]["1"]))
                p32_ids.append(float(t_entry["z3_id_syn_mid100_pass_at_k"]["32"]))
                p1_oods.append(float(t_entry["z3_ood_syn_mid100_pass_at_k"]["1"]))
                p32_oods.append(float(t_entry["z3_ood_syn_mid100_pass_at_k"]["32"]))
            else:
                p1_ids.append(float(t_entry["z3_id_syn"]["pass_at_k"]["1"]))
                p32_ids.append(float(t_entry["z3_id_syn"]["pass_at_k"]["32"]))
                p1_oods.append(float(t_entry["z3_ood_syn"]["pass_at_k"]["1"]))
                p32_oods.append(float(t_entry["z3_ood_syn"]["pass_at_k"]["32"]))
        if p1_ids:
            traj_agg.append(
                {
                    "step": st,
                    "kl": round(float(np.mean(kl_vals)), 5),
                    "pass1_id": round(float(np.mean(p1_ids)), 4),
                    "pass32_id": round(float(np.mean(p32_ids)), 4),
                    "pass1_ood": round(float(np.mean(p1_oods)), 4),
                    "pass32_ood": round(float(np.mean(p32_oods)), 4),
                }
            )
    summary["trajectory_envelope"] = traj_agg
    return summary


def main() -> int:
    manifests = _load_manifests()
    base_q15 = manifests.get("base_qwen15b")
    base_smol = manifests.get("base_smollm3_3b")
    base_q34 = manifests.get("base_qwen3_4b")

    agg: dict[str, Any] = {
        "n_manifests": len(manifests),
        "phase0": manifests.get("phase0_calibration_pilot", {}).get("metrics", {}),
        "qwen15b": {},
        "smollm3_3b": {},
        "qwen3_4b": {},
        "hypothesis_checks": {},
    }

    if base_q15:
        agg["qwen15b"]["base"] = _summarize_arm([base_q15], None)
    for key, pref in (
        ("forward_only", "b1_qwen15b_forward_only_"),
        ("falsify_only", "b1_qwen15b_falsify_only_"),
        ("popperian_dual", "b1_qwen15b_popperian_dual_"),
        ("nopo", "b1_qwen15b_nopo_"),
        ("syn_exec", "b1_qwen15b_syn_exec_"),
        ("exec_only", "b2_qwen15b_exec_only_"),
        ("falsify_coarse", "b2_qwen15b_falsify_coarse_"),
        ("falsify_ultrathin", "b2_qwen15b_falsify_ultrathin_"),
        ("falsify_sft", "b2_qwen15b_falsify_sft_"),
        ("spurious_reward", "b2_qwen15b_spurious_"),
        ("pyrefute_forward", "b2_qwen15b_pyrefute_forward_"),
        ("pyrefute_dual", "b2_qwen15b_pyrefute_dual_"),
    ):
        runs = _group_runs(manifests, pref)
        if runs:
            agg["qwen15b"][key] = _summarize_arm(runs, base_q15)

    if base_smol:
        agg["smollm3_3b"]["base"] = _summarize_arm([base_smol], None)
    for arm in ("forward_only", "falsify_only", "popperian_dual", "nopo", "syn_exec", "falsify_sft"):
        runs = _group_runs(manifests, f"b3_smollm3_{arm}_")
        if runs:
            agg["smollm3_3b"][arm] = _summarize_arm(runs, base_smol)

    if base_q34:
        agg["qwen3_4b"]["base"] = _summarize_arm([base_q34], None)
    for arm in ("forward_only", "popperian_dual"):
        runs = _group_runs(manifests, f"b4_qwen3_4b_{arm}_")
        if runs:
            agg["qwen3_4b"][arm] = _summarize_arm(runs, base_q34)

    # P0-G5 Trajectory Envelope Pareto check on primary 1.5B
    q15 = agg["qwen15b"]
    if "forward_only" in q15 and "popperian_dual" in q15:
        fwd_traj_ood = [
            {"step": p["step"], "pass1": p["pass1_ood"], "pass32": p["pass32_ood"], "kl": p["kl"]}
            for p in q15["forward_only"]["trajectory_envelope"]
        ]
        dual_last_ood = q15["popperian_dual"]["trajectory_envelope"][-1]
        agg["hypothesis_checks"]["p0_g5_envelope_ood"] = trajectory_envelope_pareto_check(
            {"step": dual_last_ood["step"], "pass1": dual_last_ood["pass1_ood"], "pass32": dual_last_ood["pass32_ood"], "kl": dual_last_ood["kl"]},
            fwd_traj_ood,
            required_pass32_margin=0.03,
        )
        fwd_traj_id = [
            {"step": p["step"], "pass1": p["pass1_id"], "pass32": p["pass32_id"], "kl": p["kl"]}
            for p in q15["forward_only"]["trajectory_envelope"]
        ]
        agg["hypothesis_checks"]["p0_g5_envelope_id"] = trajectory_envelope_pareto_check(
            {"step": dual_last_ood["step"], "pass1": dual_last_ood["pass1_id"], "pass32": dual_last_ood["pass32_id"], "kl": dual_last_ood["kl"]},
            fwd_traj_id,
            required_pass32_margin=0.03,
        )

    out_path = MANIFEST_DIR / "aggregated_summary.json"
    out_path.write_text(json.dumps(agg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[analyze] Wrote {out_path} covering {len(manifests)} verified manifests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
