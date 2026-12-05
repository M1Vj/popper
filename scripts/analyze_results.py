#!/usr/bin/env python3
"""Aggregate all committed SHA-256 POPPER manifests into statistical tables & hypothesis verdicts.

Computes strictly from committed `results/manifests/*.json`:
- 3-seed mean ± SD across every arm and model family
- 10,000-resample paired stratified bootstrap 95% CIs + permutation p-values
- Exact arXiv:2610.39295 Pass@k Price, Sign-Variation bound, and crossover k*
- P0-G5 Trajectory Envelope Pareto check of `popperian_dual` against ALL THREE required baselines
  (`forward_only`, `nopo`, and `syn_exec`) on BOTH ID and OOD synthesis
- Automated, honest verdicts on ALL 4 pre-registered hypotheses (H1-H4) & 6 Kill Criteria (KC1-KC6)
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


def _load_manifests(manifest_dir: Path = MANIFEST_DIR) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not manifest_dir.is_dir():
        return out
    for p in sorted(manifest_dir.glob("*.json")):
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


def _align_counts_to_indices(
    run: dict[str, Any],
    outcome_key: str,
    target_indices: list[int],
) -> tuple[list[int], int] | None:
    """Extract per-item counts aligned to `target_indices` across full200/strat100/mid60 manifests."""
    counts = run.get("per_item_outcomes", {}).get(outcome_key)
    if not counts:
        return None
    final_z3 = run.get("metrics", {}).get("final_z3", {})
    if outcome_key == "z3_id_syn_counts":
        n_samp = int(final_z3.get("z3_id_syn", {}).get("n_samples", 32))
        run_idx = run.get("metrics", {}).get("eval_id_indices")
    elif outcome_key == "z3_ood_syn_counts":
        n_samp = int(final_z3.get("z3_ood_syn", {}).get("n_samples", 32))
        run_idx = run.get("metrics", {}).get("eval_ood_indices")
    else:
        n_samp = int(final_z3.get("z3_id_ref_narrow", {}).get("n_samples", 16))
        run_idx = run.get("metrics", {}).get("eval_id_indices")

    if run_idx is None:
        if len(counts) == len(target_indices) and target_indices == list(range(len(counts))):
            return list(counts), n_samp
        if max(target_indices, default=-1) < len(counts):
            return [counts[i] for i in target_indices], n_samp
        return None

    idx_to_val = {int(orig_i): int(val) for orig_i, val in zip(run_idx, counts)}
    if all(i in idx_to_val for i in target_indices):
        return [idx_to_val[i] for i in target_indices], n_samp
    return None


def _common_eval_indices(runs: list[dict[str, Any]], outcome_key: str) -> list[int]:
    """Find the largest common evaluation index list shared by all runs."""
    idx_key = "eval_ood_indices" if outcome_key == "z3_ood_syn_counts" else "eval_id_indices"
    common: set[int] | None = None
    for r in runs:
        counts = r.get("per_item_outcomes", {}).get(outcome_key)
        if not counts:
            return []
        r_idx = r.get("metrics", {}).get(idx_key)
        cur = set(int(i) for i in r_idx) if r_idx is not None else set(range(len(counts)))
        common = cur if common is None else (common & cur)
    return sorted(common) if common else []


def _paired_arm_contrast(
    runs_a: list[dict[str, Any]],
    runs_b: list[dict[str, Any]],
    outcome_key: str,
    n_samples: int,
    k: int,
    *,
    stratified_5: bool = True,
) -> dict[str, Any] | None:
    """Compute paired stratified bootstrap CI for mean(runs_a) - mean(runs_b) on per-item pass@k."""
    if not runs_a or not runs_b:
        return None
    common_idx = _common_eval_indices(runs_a + runs_b, outcome_key)
    if not common_idx:
        return None

    rows_a, rows_b = [], []
    for r in runs_a:
        al = _align_counts_to_indices(r, outcome_key, common_idx)
        if al is None or al[1] < k:
            return None
        rows_a.append(_per_item_pass_at_k(al[0], al[1], k))
    for r in runs_b:
        al = _align_counts_to_indices(r, outcome_key, common_idx)
        if al is None or al[1] < k:
            return None
        rows_b.append(_per_item_pass_at_k(al[0], al[1], k))

    items_a = np.mean(rows_a, axis=0)
    items_b = np.mean(rows_b, axis=0)
    if items_a.shape != items_b.shape or items_a.size == 0:
        return None
    strata = [f"fam_{orig_i % 5}" for orig_i in common_idx] if stratified_5 else None
    return paired_bootstrap_diff(items_a, items_b, strata=strata).to_dict()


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

    id_p1 = [float(r["metrics"]["final_z3"]["z3_id_syn"]["pass_at_k"]["1"]) for r in runs]
    id_p4 = [float(r["metrics"]["final_z3"]["z3_id_syn"]["pass_at_k"].get("4", 0.0)) for r in runs]
    id_p16 = [float(r["metrics"]["final_z3"]["z3_id_syn"]["pass_at_k"].get("16", 0.0)) for r in runs]
    id_p32 = [
        float(r["metrics"]["final_z3"]["z3_id_syn"]["pass_at_k"].get("32", r["metrics"]["final_z3"]["z3_id_syn"]["pass_at_k"].get("16", 0.0)))
        for r in runs
    ]
    ood_p1 = [float(r["metrics"]["final_z3"]["z3_ood_syn"]["pass_at_k"]["1"]) for r in runs]
    ood_p32 = [
        float(r["metrics"]["final_z3"]["z3_ood_syn"]["pass_at_k"].get("32", r["metrics"]["final_z3"]["z3_ood_syn"]["pass_at_k"].get("16", 0.0)))
        for r in runs
    ]
    ref_p1 = [float(r["metrics"]["final_z3"]["z3_id_ref_narrow"]["pass_at_k"]["1"]) for r in runs]
    ref_p16 = [
        float(r["metrics"]["final_z3"]["z3_id_ref_narrow"]["pass_at_k"].get("16", r["metrics"]["final_z3"]["z3_id_ref_narrow"]["pass_at_k"].get("8", 0.0)))
        for r in runs
    ]
    fb_id = [float(r["metrics"]["final_z3"]["z3_id_syn"]["z3_fallback_rate"]) for r in runs]
    kls = [float(r["metrics"].get("kl_final", 0.0)) for r in runs]
    any_shrunk = any(bool(r["metrics"].get("final_eval_shrunk", False)) for r in runs)
    exec_accs = [
        float(r["metrics"]["final_z3"]["z3_id_joint_exec_acc"])
        for r in runs
        if "z3_id_joint_exec_acc" in r["metrics"]["final_z3"]
    ]

    summary: dict[str, Any] = {
        "n_seeds": len(runs),
        "run_ids": [r["run_id"] for r in runs],
        "any_final_eval_shrunk": any_shrunk,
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

    # Paired bootstrap vs base pi_0 + NFL 2610.39295 diagnostic (aligned across full200/strat100/mid60!)
    if base is not None:
        id_common = _common_eval_indices([base, *runs], "z3_id_syn_counts")
        ood_common = _common_eval_indices([base, *runs], "z3_ood_syn_counts")
        ref_common = _common_eval_indices([base, *runs], "z3_id_ref_narrow_counts")

        vs_base_bs: dict[str, Any] = {}
        for label, key, k_req, use_strat in (
            ("z3_id_pass1", "z3_id_syn_counts", 1, True),
            ("z3_id_pass32", "z3_id_syn_counts", 32, True),
            ("z3_ood_pass1", "z3_ood_syn_counts", 1, True),
            ("z3_ood_pass32", "z3_ood_syn_counts", 32, True),
            ("z3_ref_narrow_pass1", "z3_id_ref_narrow_counts", 1, False),
        ):
            res_bs = _paired_arm_contrast(runs, [base], key, 32 if "syn" in key else 16, k_req, stratified_5=use_strat)
            if res_bs is not None:
                vs_base_bs[label] = res_bs
        if vs_base_bs:
            summary["vs_base_bootstrap"] = vs_base_bs

        if id_common:
            b_al = _align_counts_to_indices(base, "z3_id_syn_counts", id_common)
            r_als = [_align_counts_to_indices(r, "z3_id_syn_counts", id_common) for r in runs]
            if b_al is not None and all(x is not None and x[1] == b_al[1] for x in r_als):
                mean_id_c = np.round(np.mean([x[0] for x in r_als if x is not None], axis=0)).astype(int).tolist()
                summary["nfl_diagnostic_id"] = compute_nfl_diagnostic(b_al[0], mean_id_c, n_samples=b_al[1]).to_dict()
        if ood_common:
            b_al = _align_counts_to_indices(base, "z3_ood_syn_counts", ood_common)
            r_als = [_align_counts_to_indices(r, "z3_ood_syn_counts", ood_common) for r in runs]
            if b_al is not None and all(x is not None and x[1] == b_al[1] for x in r_als):
                mean_ood_c = np.round(np.mean([x[0] for x in r_als if x is not None], axis=0)).astype(int).tolist()
                summary["nfl_diagnostic_ood"] = compute_nfl_diagnostic(b_al[0], mean_ood_c, n_samples=b_al[1]).to_dict()

    # Trajectory envelope points (steps {0, 20, 40, 50, 75, 100})
    traj_steps = sorted({int(k) for r in runs for k in r["metrics"].get("trajectory", {}).keys()})
    traj_agg: list[dict[str, Any]] = []
    # Detect whether runs used stratified mid60 indices (default) or mid100
    mid_indices: list[int] | None = None
    for r in runs:
        for t_entry in r["metrics"].get("trajectory", {}).values():
            if isinstance(t_entry, dict) and "mid60_indices" in t_entry:
                mid_indices = [int(i) for i in t_entry["mid60_indices"]]
                break
        if mid_indices is not None:
            break
    if base is not None:
        b_id_all = base["per_item_outcomes"]["z3_id_syn_counts"]
        b_ood_all = base["per_item_outcomes"]["z3_ood_syn_counts"]
        if mid_indices is not None:
            b_id_mid = [b_id_all[i] for i in mid_indices if i < len(b_id_all)]
            b_ood_mid = [b_ood_all[i] for i in mid_indices if i < len(b_ood_all)]
        else:
            b_id_mid = b_id_all[::2]
            b_ood_mid = b_ood_all[::2]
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
            if "z3_id_syn_mid60_pass_at_k" in t_entry:
                p1_ids.append(float(t_entry["z3_id_syn_mid60_pass_at_k"]["1"]))
                p32_ids.append(float(t_entry["z3_id_syn_mid60_pass_at_k"]["32"]))
                p1_oods.append(float(t_entry["z3_ood_syn_mid60_pass_at_k"]["1"]))
                p32_oods.append(float(t_entry["z3_ood_syn_mid60_pass_at_k"]["32"]))
            elif "z3_id_syn_mid100_pass_at_k" in t_entry:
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


def _compute_p0_g5_envelopes(
    family_summary: dict[str, Any],
    baselines: tuple[str, ...] = ("forward_only", "nopo", "syn_exec"),
    *,
    pass1_match_tol: float = 0.02,
    required_pass32_margin: float = 0.03,
) -> dict[str, Any]:
    """Check P0-G5 trajectory envelope dominance of `popperian_dual` against all required baselines."""
    envelopes: dict[str, dict[str, Any]] = {}
    if "popperian_dual" not in family_summary:
        return envelopes
    dual_traj = family_summary["popperian_dual"].get("trajectory_envelope") or []
    if not dual_traj:
        return envelopes
    dual_last = dual_traj[-1]

    for baseline in baselines:
        if baseline not in family_summary:
            continue
        base_traj = family_summary[baseline].get("trajectory_envelope") or []
        if not base_traj:
            continue

        base_traj_ood = [
            {"step": p["step"], "pass1": p["pass1_ood"], "pass32": p["pass32_ood"], "kl": p["kl"]}
            for p in base_traj
        ]
        base_traj_id = [
            {"step": p["step"], "pass1": p["pass1_id"], "pass32": p["pass32_id"], "kl": p["kl"]}
            for p in base_traj
        ]
        cand_ood = {
            "step": dual_last["step"],
            "pass1": dual_last["pass1_ood"],
            "pass32": dual_last["pass32_ood"],
            "kl": dual_last["kl"],
        }
        cand_id = {
            "step": dual_last["step"],
            "pass1": dual_last["pass1_id"],
            "pass32": dual_last["pass32_id"],
            "kl": dual_last["kl"],
        }

        chk_ood = trajectory_envelope_pareto_check(
            cand_ood,
            base_traj_ood,
            pass1_match_tol=pass1_match_tol,
            required_pass32_margin=required_pass32_margin,
        )
        chk_id = trajectory_envelope_pareto_check(
            cand_id,
            base_traj_id,
            pass1_match_tol=pass1_match_tol,
            required_pass32_margin=required_pass32_margin,
        )

        # Also record strict Pareto dominance vs the entire baseline envelope (positive pass@32 margin
        # at matched/higher pass@1, without losing > pass1_match_tol vs baseline peak pass@1).
        max_base_p1_ood = max(float(p["pass1_ood"]) for p in base_traj)
        max_base_p1_id = max(float(p["pass1_id"]) for p in base_traj)
        chk_ood["strict_envelope_pareto_dominates"] = bool(
            chk_ood["margin_over_envelope_pass32"] > 0.0
            and float(dual_last["pass1_ood"]) >= max_base_p1_ood - pass1_match_tol
        )
        chk_id["strict_envelope_pareto_dominates"] = bool(
            chk_id["margin_over_envelope_pass32"] > 0.0
            and float(dual_last["pass1_id"]) >= max_base_p1_id - pass1_match_tol
        )
        envelopes[baseline] = {"ood": chk_ood, "id": chk_id}

    return envelopes


def _pending_verdict(vid: str, missing: list[str], criteria: str) -> dict[str, Any]:
    return {
        "id": vid,
        "status": "PENDING_MANIFEST",
        "missing": missing,
        "criteria": criteria,
        "checks": {},
        "observed": {},
        "summary": f"{vid} pending verified manifests: {', '.join(missing)}",
    }


def _compute_preregistered_verdicts(
    agg: dict[str, Any],
    q15_runs: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Compute automated, honest verdicts for pre-registered H1-H4 and KC1-KC6 from verified manifests."""
    verdicts: dict[str, dict[str, Any]] = {}
    q15 = agg.get("qwen15b", {})
    smol = agg.get("smollm3_3b", {})
    phase0 = agg.get("phase0", {})
    envelopes_q15 = agg.get("hypothesis_checks", {}).get("p0_g5_envelopes", {})

    # ------------------------------------------------------------------
    # KC4: Blind-Spec Mutant Leakage Gate (< 15.0% in Phase-0)
    # ------------------------------------------------------------------
    if "blind_spec_leakage_rate" not in phase0:
        verdicts["KC4"] = _pending_verdict(
            "KC4", ["phase0_calibration_pilot"], "Base pi_0 blind-spec narrow falsification < 15.0%"
        )
    else:
        leak = float(phase0["blind_spec_leakage_rate"])
        triggered = leak >= 0.15
        verdicts["KC4"] = {
            "id": "KC4",
            "status": "TRIGGERED" if triggered else "SURVIVED",
            "missing": [],
            "criteria": "blind_spec_leakage_rate < 0.15 (Phase-0 pre-training gate)",
            "checks": {"blind_spec_below_15pct": not triggered},
            "observed": {"blind_spec_leakage_rate": round(leak, 4)},
            "summary": (
                f"KC4 {'TRIGGERED (leakage >= 15%)' if triggered else 'SURVIVED'}: "
                f"blind_spec_leakage_rate={leak * 100:.2f}%"
            ),
        }

    # ------------------------------------------------------------------
    # KC5: Spurious-Reward / Memorization Invalidation Gate (<= +2.5 pp)
    # ------------------------------------------------------------------
    missing_kc5 = [k for k in ("base", "spurious_reward") if k not in q15]
    if missing_kc5:
        verdicts["KC5"] = _pending_verdict(
            "KC5", [f"qwen15b.{k}" for k in missing_kc5], "Spurious-Reward gain <= +2.5 pp on held-out pass@1"
        )
    else:
        d_id = float(q15["spurious_reward"]["z3_id_pass1"]["mean"]) - float(q15["base"]["z3_id_pass1"]["mean"])
        d_ood = float(q15["spurious_reward"]["z3_ood_pass1"]["mean"]) - float(q15["base"]["z3_ood_pass1"]["mean"])
        obs_kc5: dict[str, Any] = {
            "spurious_delta_z3_id_pass1_pp": round(d_id * 100.0, 2),
            "spurious_delta_z3_ood_pass1_pp": round(d_ood * 100.0, 2),
        }
        deltas = [d_id, d_ood]
        if "pyrefute_p1" in q15["spurious_reward"].get("public_ood", {}) and "pyrefute_p1" in q15["base"].get("public_ood", {}):
            d_pr = float(q15["spurious_reward"]["public_ood"]["pyrefute_p1"]["mean"]) - float(
                q15["base"]["public_ood"]["pyrefute_p1"]["mean"]
            )
            obs_kc5["spurious_delta_pyrefute_p1_pp"] = round(d_pr * 100.0, 2)
            deltas.append(d_pr)
        max_d = max(deltas)
        triggered = max_d > 0.025
        obs_kc5["max_spurious_gain_pp"] = round(max_d * 100.0, 2)
        verdicts["KC5"] = {
            "id": "KC5",
            "status": "TRIGGERED" if triggered else "SURVIVED",
            "missing": [],
            "criteria": "Spurious-Reward Dr.GRPO held-out pass@1 gain <= +2.5 pp (arXiv:2506.10947)",
            "checks": {"max_spurious_gain_le_2_5pp": not triggered},
            "observed": obs_kc5,
            "summary": (
                f"KC5 {'TRIGGERED (contamination flag)' if triggered else 'SURVIVED'}: "
                f"max spurious gain={max_d * 100:+.2f} pp"
            ),
        }

    # ------------------------------------------------------------------
    # KC1 & H1: Asymmetric Competence Inversion & Popperian Zero-Shot Transfer
    # ------------------------------------------------------------------
    missing_kc1 = [k for k in ("base", "falsify_only", "exec_only") if k not in q15]
    if missing_kc1:
        verdicts["KC1"] = _pending_verdict(
            "KC1",
            [f"qwen15b.{k}" for k in missing_kc1],
            "Falsify-Only beats base by >= +2.0 pp (95% CI > 0) AND beats Exec-Only by >= +1.5 pp",
        )
    else:
        fals_boot = q15["falsify_only"].get("vs_base_bootstrap", {})
        syn_metrics = ("z3_id_pass1", "z3_id_pass32", "z3_ood_pass1", "z3_ood_pass32")
        z3_vs_base_deltas = {m: float(fals_boot[m]["diff"]) for m in syn_metrics if m in fals_boot}
        z3_vs_base_ci_lo = {m: float(fals_boot[m]["ci_low"]) for m in syn_metrics if m in fals_boot}
        z3_beats_base_2pp = any(
            z3_vs_base_deltas[m] >= 0.02 and z3_vs_base_ci_lo[m] > 0.0 for m in z3_vs_base_deltas
        )

        # Public OOD check (CRUXEval-I / HumanEval+ p@1) if present
        pub_f = q15["falsify_only"].get("public_ood", {})
        pub_b = q15["base"].get("public_ood", {})
        pub_deltas: dict[str, float] = {}
        for pk in ("cruxeval_i", "humaneval_plus_p1"):
            if pk in pub_f and pk in pub_b:
                pub_deltas[pk] = float(pub_f[pk]["mean"]) - float(pub_b[pk]["mean"])
        pub_beats_base_2pp: bool | None = (
            any(v >= 0.02 for v in pub_deltas.values()) if pub_deltas else None
        )

        # Falsify-Only vs Exec-Only contrast on Z3Spec synthesis
        f_vs_e_deltas = {
            m: float(q15["falsify_only"][m]["mean"]) - float(q15["exec_only"][m]["mean"])
            for m in syn_metrics
        }
        best_f_vs_e = max(f_vs_e_deltas.values())
        beats_exec_1_5pp = best_f_vs_e >= 0.015

        # KC1 triggers if Falsify-Only fails >= +2pp (CI > 0) on BOTH Z3Spec AND public OOD, OR fails vs Exec-Only by >= +1.5pp
        base_transfer_failed = (not z3_beats_base_2pp) and (not bool(pub_beats_base_2pp))
        kc1_triggered = base_transfer_failed or (not beats_exec_1_5pp)

        verdicts["KC1"] = {
            "id": "KC1",
            "status": "TRIGGERED" if kc1_triggered else "SURVIVED",
            "missing": [],
            "criteria": (
                "Falsify-Only >= +2.0 pp vs base (95% CI > 0) on Z3Spec synthesis or CRUXEval/HumanEval+, "
                "AND >= +1.5 pp vs Exec-Only"
            ),
            "checks": {
                "z3_syn_beats_base_2pp_ci_pos": z3_beats_base_2pp,
                "public_ood_beats_base_2pp": pub_beats_base_2pp,
                "beats_exec_only_1_5pp": beats_exec_1_5pp,
            },
            "observed": {
                "z3_vs_base_deltas_pp": {k: round(v * 100.0, 2) for k, v in z3_vs_base_deltas.items()},
                "z3_vs_base_ci_low_pp": {k: round(v * 100.0, 2) for k, v in z3_vs_base_ci_lo.items()},
                "public_ood_vs_base_deltas_pp": {k: round(v * 100.0, 2) for k, v in pub_deltas.items()},
                "falsify_minus_exec_pp": {k: round(v * 100.0, 2) for k, v in f_vs_e_deltas.items()},
            },
            "summary": (
                f"KC1 {'TRIGGERED (kills H1)' if kc1_triggered else 'SURVIVED'}: "
                f"max Z3 Δ={max(z3_vs_base_deltas.values(), default=0.0) * 100:+.2f} pp, "
                f"max Falsify-Exec={best_f_vs_e * 100:+.2f} pp"
            ),
        }

    missing_h1 = [k for k in ("base", "forward_only", "falsify_only", "exec_only") if k not in q15]
    if missing_h1:
        verdicts["H1"] = _pending_verdict(
            "H1",
            [f"qwen15b.{k}" for k in missing_h1],
            "Builder's Blindness (Delta_syn->ref <= 0) + Popperian Transfer (>= +4pp vs base, >= +2.5pp vs Exec-Only)",
        )
    else:
        fwd_d_id_p1 = float(q15["forward_only"]["z3_id_pass1"]["mean"]) - float(q15["base"]["z3_id_pass1"]["mean"])
        fwd_d_ref = float(q15["forward_only"]["z3_ref_narrow_pass1"]["mean"]) - float(
            q15["base"]["z3_ref_narrow_pass1"]["mean"]
        )
        builders_blindness = (fwd_d_id_p1 > 0.0) and (fwd_d_ref <= 0.0)

        fals_boot = q15["falsify_only"].get("vs_base_bootstrap", {})
        syn_metrics = ("z3_id_pass1", "z3_id_pass32", "z3_ood_pass1", "z3_ood_pass32")
        best_ref_to_syn = max(float(fals_boot[m]["diff"]) for m in syn_metrics if m in fals_boot)
        popperian_4pp = any(
            float(fals_boot[m]["diff"]) >= 0.04 and float(fals_boot[m]["ci_low"]) > 0.0
            for m in syn_metrics
            if m in fals_boot
        )
        best_f_vs_e = max(
            float(q15["falsify_only"][m]["mean"]) - float(q15["exec_only"][m]["mean"]) for m in syn_metrics
        )
        beats_exec_2_5pp = best_f_vs_e >= 0.025
        asymmetric = best_ref_to_syn > fwd_d_ref

        if verdicts["KC1"]["status"] == "TRIGGERED":
            h1_status = "REFUTED"
        elif builders_blindness and popperian_4pp and beats_exec_2_5pp and asymmetric:
            h1_status = "SUPPORTED"
        else:
            h1_status = "PARTIAL"

        verdicts["H1"] = {
            "id": "H1",
            "status": h1_status,
            "missing": [],
            "criteria": (
                "Forward lifts ID pass@1 with Delta_syn->ref <= 0; Falsify-Only >= +4.0 pp vs base (CI > 0) "
                "and >= +2.5 pp vs Exec-Only"
            ),
            "checks": {
                "kc1_survived": verdicts["KC1"]["status"] == "SURVIVED",
                "builders_blindness": builders_blindness,
                "popperian_transfer_4pp_ci_pos": popperian_4pp,
                "beats_exec_only_2_5pp": beats_exec_2_5pp,
                "transfer_asymmetric": asymmetric,
            },
            "observed": {
                "forward_delta_id_pass1_pp": round(fwd_d_id_p1 * 100.0, 2),
                "forward_delta_narrow_ref_pp": round(fwd_d_ref * 100.0, 2),
                "best_falsify_to_syn_delta_pp": round(best_ref_to_syn * 100.0, 2),
                "best_falsify_minus_exec_pp": round(best_f_vs_e * 100.0, 2),
            },
            "summary": (
                f"H1 {h1_status}: Delta_syn->ref={fwd_d_ref * 100:+.2f} pp, "
                f"best Delta_ref->syn={best_ref_to_syn * 100:+.2f} pp, "
                f"Falsify-Exec={best_f_vs_e * 100:+.2f} pp"
            ),
        }

    # ------------------------------------------------------------------
    # KC2 & H2: P0-G5 Pass@k NFL Trajectory Envelope Escape (vs Forward, NOPO, Syn+Exec)
    # ------------------------------------------------------------------
    req_h2 = ("base", "forward_only", "popperian_dual", "nopo", "syn_exec")
    missing_h2 = [k for k in req_h2 if k not in q15]
    missing_env = [b for b in ("forward_only", "nopo", "syn_exec") if b not in envelopes_q15]
    if missing_h2 or missing_env:
        miss_list = sorted(set([f"qwen15b.{k}" for k in missing_h2] + [f"envelope.{b}" for b in missing_env]))
        verdicts["KC2"] = _pending_verdict(
            "KC2",
            miss_list,
            "Dual beats Forward envelope (incl. step 50 & KL-matched) by >= +3.0 pp pass@32 AND dominates NOPO & Syn+Exec",
        )
        verdicts["H2"] = _pending_verdict(
            "H2",
            miss_list,
            "Dual retains >= 98% Forward pass@1, lifts pass@32 > base & >= +4.0 pp over Forward envelope, dominates NOPO & Syn+Exec",
        )
    else:
        env_fwd_ood = envelopes_q15["forward_only"]["ood"]
        env_nopo_ood = envelopes_q15["nopo"]["ood"]
        env_synexec_ood = envelopes_q15["syn_exec"]["ood"]
        env_fwd_id = envelopes_q15["forward_only"]["id"]
        env_nopo_id = envelopes_q15["nopo"]["id"]
        env_synexec_id = envelopes_q15["syn_exec"]["id"]

        fwd_step50_ok = env_fwd_ood["step50_margin_pass32"] is None or env_fwd_ood["step50_margin_pass32"] >= 0.03
        fwd_kl_ok = env_fwd_ood["kl_matched_margin_pass32"] is None or env_fwd_ood["kl_matched_margin_pass32"] >= 0.03
        beats_fwd_env_3pp_ood = bool(env_fwd_ood["passes_h2_envelope_gate"] and fwd_step50_ok and fwd_kl_ok)
        dominates_nopo_ood = bool(
            env_nopo_ood["passes_h2_envelope_gate"] or env_nopo_ood["strict_envelope_pareto_dominates"]
        )
        dominates_synexec_ood = bool(
            env_synexec_ood["passes_h2_envelope_gate"] or env_synexec_ood["strict_envelope_pareto_dominates"]
        )
        kc2_triggered = not (beats_fwd_env_3pp_ood and dominates_nopo_ood and dominates_synexec_ood)

        verdicts["KC2"] = {
            "id": "KC2",
            "status": "TRIGGERED" if kc2_triggered else "SURVIVED",
            "missing": [],
            "criteria": (
                "Popperian-Dual beats Forward-Only full trajectory envelope (+step 50 +KL-matched) by >= +3.0 pp OOD pass@32 "
                "AND Pareto-dominates both NOPO and Syn+Exec envelopes"
            ),
            "checks": {
                "beats_forward_envelope_3pp_ood": beats_fwd_env_3pp_ood,
                "beats_forward_step50_3pp_ood": fwd_step50_ok,
                "beats_forward_kl_matched_3pp_ood": fwd_kl_ok,
                "pareto_dominates_nopo_ood": dominates_nopo_ood,
                "pareto_dominates_syn_exec_ood": dominates_synexec_ood,
                "beats_forward_envelope_3pp_id": bool(env_fwd_id["passes_h2_envelope_gate"]),
                "pareto_dominates_nopo_id": bool(
                    env_nopo_id["passes_h2_envelope_gate"] or env_nopo_id["strict_envelope_pareto_dominates"]
                ),
                "pareto_dominates_syn_exec_id": bool(
                    env_synexec_id["passes_h2_envelope_gate"] or env_synexec_id["strict_envelope_pareto_dominates"]
                ),
            },
            "observed": {
                "margin_vs_forward_env_ood_pp": round(env_fwd_ood["margin_over_envelope_pass32"] * 100.0, 2),
                "margin_vs_forward_step50_ood_pp": (
                    round(env_fwd_ood["step50_margin_pass32"] * 100.0, 2)
                    if env_fwd_ood["step50_margin_pass32"] is not None
                    else None
                ),
                "margin_vs_forward_kl_ood_pp": (
                    round(env_fwd_ood["kl_matched_margin_pass32"] * 100.0, 2)
                    if env_fwd_ood["kl_matched_margin_pass32"] is not None
                    else None
                ),
                "margin_vs_nopo_env_ood_pp": round(env_nopo_ood["margin_over_envelope_pass32"] * 100.0, 2),
                "margin_vs_syn_exec_env_ood_pp": round(env_synexec_ood["margin_over_envelope_pass32"] * 100.0, 2),
                "margin_vs_forward_env_id_pp": round(env_fwd_id["margin_over_envelope_pass32"] * 100.0, 2),
                "margin_vs_nopo_env_id_pp": round(env_nopo_id["margin_over_envelope_pass32"] * 100.0, 2),
                "margin_vs_syn_exec_env_id_pp": round(env_synexec_id["margin_over_envelope_pass32"] * 100.0, 2),
            },
            "summary": (
                f"KC2 {'TRIGGERED (kills H2)' if kc2_triggered else 'SURVIVED'}: "
                f"OOD envelope margins vs Fwd={env_fwd_ood['margin_over_envelope_pass32'] * 100:+.2f} pp, "
                f"NOPO={env_nopo_ood['margin_over_envelope_pass32'] * 100:+.2f} pp, "
                f"Syn+Exec={env_synexec_ood['margin_over_envelope_pass32'] * 100:+.2f} pp"
            ),
        }

        fwd_nfl = q15["forward_only"].get("nfl_diagnostic_ood", {})
        fwd_d32_dict = fwd_nfl.get("delta_pass_at_k", {})
        fwd_d32 = fwd_d32_dict.get(32, fwd_d32_dict.get("32", 0.0))
        fwd_crossover = bool(float(fwd_d32) < 0.0 or fwd_nfl.get("first_crossover_k") is not None)

        dual_ood_p1 = float(q15["popperian_dual"]["z3_ood_pass1"]["mean"])
        fwd_ood_p1 = float(q15["forward_only"]["z3_ood_pass1"]["mean"])
        dual_id_p1 = float(q15["popperian_dual"]["z3_id_pass1"]["mean"])
        fwd_id_p1 = float(q15["forward_only"]["z3_id_pass1"]["mean"])
        p1_ret_ood = dual_ood_p1 / max(fwd_ood_p1, 1e-9)
        p1_ret_id = dual_id_p1 / max(fwd_id_p1, 1e-9)
        retains_98 = p1_ret_ood >= 0.98

        dual_ood_p32 = float(q15["popperian_dual"]["z3_ood_pass32"]["mean"])
        base_ood_p32 = float(q15["base"]["z3_ood_pass32"]["mean"])
        lifts_p32_above_base = dual_ood_p32 > base_ood_p32
        beats_fwd_env_4pp = env_fwd_ood["margin_over_envelope_pass32"] >= 0.04

        if kc2_triggered:
            h2_status = "REFUTED"
        elif retains_98 and lifts_p32_above_base and beats_fwd_env_4pp:
            h2_status = "SUPPORTED"
        else:
            h2_status = "PARTIAL"

        verdicts["H2"] = {
            "id": "H2",
            "status": h2_status,
            "missing": [],
            "criteria": (
                "KC2 survived; retains >= 98% Forward pass@1; OOD pass@32 > base and >= +4.0 pp over Forward envelope"
            ),
            "checks": {
                "kc2_survived": not kc2_triggered,
                "forward_exhibits_nfl_crossover": fwd_crossover,
                "retains_98pct_forward_pass1_ood": retains_98,
                "retains_98pct_forward_pass1_id": p1_ret_id >= 0.98,
                "lifts_ood_pass32_above_base": lifts_p32_above_base,
                "beats_forward_envelope_4pp_ood": beats_fwd_env_4pp,
            },
            "observed": {
                "pass1_retention_ood_pct": round(p1_ret_ood * 100.0, 2),
                "pass1_retention_id_pct": round(p1_ret_id * 100.0, 2),
                "dual_minus_base_ood_pass32_pp": round((dual_ood_p32 - base_ood_p32) * 100.0, 2),
                "margin_vs_forward_env_ood_pp": round(env_fwd_ood["margin_over_envelope_pass32"] * 100.0, 2),
            },
            "summary": (
                f"H2 {h2_status}: OOD p@1 retention={p1_ret_ood * 100:.1f}%, "
                f"OOD p@32 vs base={(dual_ood_p32 - base_ood_p32) * 100:+.2f} pp, "
                f"vs Fwd env={env_fwd_ood['margin_over_envelope_pass32'] * 100:+.2f} pp"
            ),
        }

    # ------------------------------------------------------------------
    # KC3 & H3: Non-Monotonic Failure-Measure epsilon Phase Transition
    # ------------------------------------------------------------------
    missing_kc3 = [k for k in ("base", "falsify_only", "falsify_coarse") if k not in q15]
    if missing_kc3:
        verdicts["KC3"] = _pending_verdict(
            "KC3", [f"qwen15b.{k}" for k in missing_kc3], "Narrow epsilon beats Coarse epsilon on synthesis transfer by >= +2.0 pp"
        )
    else:
        n_vs_c_id = float(q15["falsify_only"]["z3_id_pass1"]["mean"]) - float(q15["falsify_coarse"]["z3_id_pass1"]["mean"])
        n_vs_c_ood = float(q15["falsify_only"]["z3_ood_pass32"]["mean"]) - float(
            q15["falsify_coarse"]["z3_ood_pass32"]["mean"]
        )
        best_n_vs_c = max(n_vs_c_id, n_vs_c_ood)
        kc3_triggered = best_n_vs_c < 0.02
        verdicts["KC3"] = {
            "id": "KC3",
            "status": "TRIGGERED" if kc3_triggered else "SURVIVED",
            "missing": [],
            "criteria": "Narrow epsilon [0.005, 0.02] beats Coarse [0.15, 0.40] by >= +2.0 pp on Delta_ref->syn",
            "checks": {"narrow_beats_coarse_2pp": not kc3_triggered},
            "observed": {
                "narrow_minus_coarse_id_pass1_pp": round(n_vs_c_id * 100.0, 2),
                "narrow_minus_coarse_ood_pass32_pp": round(n_vs_c_ood * 100.0, 2),
            },
            "summary": (
                f"KC3 {'TRIGGERED (kills H3)' if kc3_triggered else 'SURVIVED'}: "
                f"narrow-coarse ID p@1={n_vs_c_id * 100:+.2f} pp, OOD p@32={n_vs_c_ood * 100:+.2f} pp"
            ),
        }

    missing_h3 = [k for k in ("base", "falsify_only", "falsify_coarse", "falsify_ultrathin") if k not in q15]
    if missing_h3:
        verdicts["H3"] = _pending_verdict(
            "H3",
            [f"qwen15b.{k}" for k in missing_h3],
            "Narrow beats Coarse by >= +3.0 pp AND Ultra-Thin collapses back below Narrow",
        )
    else:
        n_vs_c_id = float(q15["falsify_only"]["z3_id_pass1"]["mean"]) - float(q15["falsify_coarse"]["z3_id_pass1"]["mean"])
        n_vs_c_ood = float(q15["falsify_only"]["z3_ood_pass32"]["mean"]) - float(
            q15["falsify_coarse"]["z3_ood_pass32"]["mean"]
        )
        n_vs_u_id = float(q15["falsify_only"]["z3_id_pass1"]["mean"]) - float(
            q15["falsify_ultrathin"]["z3_id_pass1"]["mean"]
        )
        n_vs_u_ood = float(q15["falsify_only"]["z3_ood_pass32"]["mean"]) - float(
            q15["falsify_ultrathin"]["z3_ood_pass32"]["mean"]
        )
        narrow_beats_coarse_3pp = max(n_vs_c_id, n_vs_c_ood) >= 0.03
        ultrathin_below_narrow = (n_vs_u_id > 0.0) or (n_vs_u_ood > 0.0)
        if verdicts["KC3"]["status"] == "TRIGGERED":
            h3_status = "REFUTED"
        elif narrow_beats_coarse_3pp and ultrathin_below_narrow:
            h3_status = "SUPPORTED"
        else:
            h3_status = "PARTIAL"
        verdicts["H3"] = {
            "id": "H3",
            "status": h3_status,
            "missing": [],
            "criteria": "Narrow beats Coarse by >= +3.0 pp AND beats Ultra-Thin (non-monotonic phase transition)",
            "checks": {
                "kc3_survived": verdicts["KC3"]["status"] == "SURVIVED",
                "narrow_beats_coarse_3pp": narrow_beats_coarse_3pp,
                "ultrathin_collapses_below_narrow": ultrathin_below_narrow,
            },
            "observed": {
                "narrow_minus_coarse_id_pass1_pp": round(n_vs_c_id * 100.0, 2),
                "narrow_minus_coarse_ood_pass32_pp": round(n_vs_c_ood * 100.0, 2),
                "narrow_minus_ultrathin_id_pass1_pp": round(n_vs_u_id * 100.0, 2),
                "narrow_minus_ultrathin_ood_pass32_pp": round(n_vs_u_ood * 100.0, 2),
            },
            "summary": (
                f"H3 {h3_status}: narrow-coarse={max(n_vs_c_id, n_vs_c_ood) * 100:+.2f} pp, "
                f"narrow-ultrathin={max(n_vs_u_id, n_vs_u_ood) * 100:+.2f} pp"
            ),
        }

    # ------------------------------------------------------------------
    # H4: Code Falsification Imitation Trap (SFT <= -10 pp) & Real-Python OOD Transfer
    # ------------------------------------------------------------------
    missing_h4 = [k for k in ("base", "falsify_sft", "falsify_only") if k not in q15]
    if missing_h4:
        verdicts["H4"] = _pending_verdict(
            "H4",
            [f"qwen15b.{k}" for k in missing_h4],
            "Falsify-SFT synthesis drops <= -10 pp vs base while RLVR preserves support; real-Python OOD transfer",
        )
    else:
        sft_d_id_p1 = float(q15["falsify_sft"]["z3_id_pass1"]["mean"]) - float(q15["base"]["z3_id_pass1"]["mean"])
        sft_d_id_p32 = float(q15["falsify_sft"]["z3_id_pass32"]["mean"]) - float(q15["base"]["z3_id_pass32"]["mean"])
        sft_d_ood_p1 = float(q15["falsify_sft"]["z3_ood_pass1"]["mean"]) - float(q15["base"]["z3_ood_pass1"]["mean"])
        sft_d_ood_p32 = float(q15["falsify_sft"]["z3_ood_pass32"]["mean"]) - float(q15["base"]["z3_ood_pass32"]["mean"])
        worst_sft_drop = min(sft_d_id_p1, sft_d_id_p32, sft_d_ood_p1, sft_d_ood_p32)

        rl_d_id_p1 = float(q15["falsify_only"]["z3_id_pass1"]["mean"]) - float(q15["base"]["z3_id_pass1"]["mean"])
        rl_d_ood_p32 = float(q15["falsify_only"]["z3_ood_pass32"]["mean"]) - float(q15["base"]["z3_ood_pass32"]["mean"])
        sft_trap_confirmed = (worst_sft_drop <= -0.10) and (max(rl_d_id_p1, rl_d_ood_p32) >= 0.0)

        pyrefute_ok: bool | None = None
        pyrefute_delta_pp: float | None = None
        if "pyrefute_dual" in q15 and "pyrefute_forward" in q15:
            pr_d = q15["pyrefute_dual"].get("public_ood", {})
            pr_f = q15["pyrefute_forward"].get("public_ood", {})
            if "pyrefute_p1" in pr_d and "pyrefute_p1" in pr_f:
                diff = float(pr_d["pyrefute_p1"]["mean"]) - float(pr_f["pyrefute_p1"]["mean"])
                pyrefute_delta_pp = round(diff * 100.0, 2)
                pyrefute_ok = diff > 0.0

        pub_ood_ok: bool | None = None
        pub_ood_deltas_pp: dict[str, float] = {}
        if "popperian_dual" in q15:
            pd_pub = q15["popperian_dual"].get("public_ood", {})
            b_pub = q15["base"].get("public_ood", {})
            for pk in ("humaneval_plus_p1", "mbpp_plus_p1", "cruxeval_i", "cruxeval_o"):
                if pk in pd_pub and pk in b_pub:
                    pub_ood_deltas_pp[pk] = round((float(pd_pub[pk]["mean"]) - float(b_pub[pk]["mean"])) * 100.0, 2)
            if pub_ood_deltas_pp:
                pub_ood_ok = float(np.mean(list(pub_ood_deltas_pp.values()))) > 0.0

        real_python_checks = [c for c in (pyrefute_ok, pub_ood_ok) if c is not None]
        if sft_trap_confirmed and real_python_checks and all(real_python_checks):
            h4_status = "SUPPORTED"
        elif (not sft_trap_confirmed) and (not real_python_checks or not any(real_python_checks)):
            h4_status = "REFUTED"
        else:
            h4_status = "PARTIAL"

        verdicts["H4"] = {
            "id": "H4",
            "status": h4_status,
            "missing": [],
            "criteria": (
                "Falsify-SFT synthesis drops <= -10.0 pp vs base while Falsify-Only RLVR >= 0; "
                "PyRefute-600 + Public OOD (HE+/MBPP+/CRUXEval) positive transfer"
            ),
            "checks": {
                "sft_imitation_trap_confirmed": sft_trap_confirmed,
                "pyrefute_dual_beats_forward": pyrefute_ok,
                "public_ood_mean_positive": pub_ood_ok,
            },
            "observed": {
                "sft_delta_id_pass1_pp": round(sft_d_id_p1 * 100.0, 2),
                "sft_delta_id_pass32_pp": round(sft_d_id_p32 * 100.0, 2),
                "sft_delta_ood_pass1_pp": round(sft_d_ood_p1 * 100.0, 2),
                "sft_delta_ood_pass32_pp": round(sft_d_ood_p32 * 100.0, 2),
                "worst_sft_drop_pp": round(worst_sft_drop * 100.0, 2),
                "pyrefute_dual_minus_fwd_p1_pp": pyrefute_delta_pp,
                "public_ood_dual_minus_base_pp": pub_ood_deltas_pp,
            },
            "summary": (
                f"H4 {h4_status}: worst Falsify-SFT drop={worst_sft_drop * 100:+.2f} pp, "
                f"PyRefute Δ={pyrefute_delta_pp}, Public OOD={pub_ood_deltas_pp}"
            ),
        }

    # ------------------------------------------------------------------
    # KC6: Cross-Family Generality Gate (SmolLM3-3B directional replication)
    # ------------------------------------------------------------------
    missing_kc6 = [k for k in ("base", "forward_only", "falsify_only", "popperian_dual") if k not in smol]
    if missing_kc6:
        verdicts["KC6"] = _pending_verdict(
            "KC6",
            [f"smollm3_3b.{k}" for k in missing_kc6],
            "H1/H2 replicate directionally on HuggingFaceTB/SmolLM3-3B (/no_think)",
        )
    else:
        smol_ref_to_syn = max(
            float(smol["falsify_only"]["z3_id_pass1"]["mean"]) - float(smol["base"]["z3_id_pass1"]["mean"]),
            float(smol["falsify_only"]["z3_ood_pass32"]["mean"]) - float(smol["base"]["z3_ood_pass32"]["mean"]),
        )
        smol_syn_to_ref = float(smol["forward_only"]["z3_ref_narrow_pass1"]["mean"]) - float(
            smol["base"]["z3_ref_narrow_pass1"]["mean"]
        )
        smol_h1_dir = (smol_ref_to_syn > 0.0) and (smol_ref_to_syn > smol_syn_to_ref)

        smol_dual_ood_p32 = float(smol["popperian_dual"]["z3_ood_pass32"]["mean"])
        smol_fwd_ood_p32 = float(smol["forward_only"]["z3_ood_pass32"]["mean"])
        smol_base_ood_p32 = float(smol["base"]["z3_ood_pass32"]["mean"])
        smol_h2_dir = (smol_dual_ood_p32 > smol_fwd_ood_p32) and (smol_dual_ood_p32 > smol_base_ood_p32)

        q15_h1_held = verdicts["H1"]["status"] in ("SUPPORTED", "PARTIAL")
        q15_h2_held = verdicts["H2"]["status"] in ("SUPPORTED", "PARTIAL")
        kc6_triggered = (q15_h1_held and not smol_h1_dir) or (q15_h2_held and not smol_h2_dir)

        verdicts["KC6"] = {
            "id": "KC6",
            "status": "TRIGGERED" if kc6_triggered else "SURVIVED",
            "missing": [],
            "criteria": "Directional H1/H2 replication on SmolLM3-3B (/no_think); else narrow claims to Qwen family",
            "checks": {
                "smollm3_h1_directional": smol_h1_dir,
                "smollm3_h2_directional": smol_h2_dir,
            },
            "observed": {
                "smollm3_ref_to_syn_pp": round(smol_ref_to_syn * 100.0, 2),
                "smollm3_syn_to_ref_pp": round(smol_syn_to_ref * 100.0, 2),
                "smollm3_dual_minus_fwd_ood_pass32_pp": round((smol_dual_ood_p32 - smol_fwd_ood_p32) * 100.0, 2),
                "smollm3_dual_minus_base_ood_pass32_pp": round((smol_dual_ood_p32 - smol_base_ood_p32) * 100.0, 2),
            },
            "summary": (
                f"KC6 {'TRIGGERED (narrow to Qwen family)' if kc6_triggered else 'SURVIVED'}: "
                f"SmolLM3 H1_dir={smol_h1_dir}, H2_dir={smol_h2_dir}"
            ),
        }

    return verdicts


def analyze_manifests(manifests: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate verified manifests into summary statistics, P0-G5 envelopes, and H1-H4/KC1-KC6 verdicts."""
    base_q15 = manifests.get("base_qwen15b")
    base_smol = manifests.get("base_smollm3_3b")
    base_q34 = manifests.get("base_qwen3_4b")

    agg: dict[str, Any] = {
        "n_manifests": len(manifests),
        "phase0": manifests.get("phase0_calibration_pilot", {}).get("metrics", {}),
        "qwen15b": {},
        "smollm3_3b": {},
        "qwen3_4b": {},
        "arm_contrasts_qwen15b": {},
        "hypothesis_checks": {},
        "verdicts": {},
    }

    q15_runs: dict[str, list[dict[str, Any]]] = {}
    if base_q15:
        agg["qwen15b"]["base"] = _summarize_arm([base_q15], None)
        q15_runs["base"] = [base_q15]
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
            q15_runs[key] = runs
            agg["qwen15b"][key] = _summarize_arm(runs, base_q15)

    # Paired arm-vs-arm stratified bootstrap contrasts on Qwen2.5-Coder-1.5B
    contrast_pairs = (
        ("falsify_vs_exec", "falsify_only", "exec_only"),
        ("falsify_narrow_vs_coarse", "falsify_only", "falsify_coarse"),
        ("falsify_narrow_vs_ultrathin", "falsify_only", "falsify_ultrathin"),
        ("dual_vs_forward", "popperian_dual", "forward_only"),
        ("dual_vs_nopo", "popperian_dual", "nopo"),
        ("dual_vs_syn_exec", "popperian_dual", "syn_exec"),
    )
    for cname, arm_a, arm_b in contrast_pairs:
        if arm_a in q15_runs and arm_b in q15_runs:
            c_block: dict[str, Any] = {}
            for mname, okey, k_val in (
                ("z3_id_pass1", "z3_id_syn_counts", 1),
                ("z3_id_pass32", "z3_id_syn_counts", 32),
                ("z3_ood_pass1", "z3_ood_syn_counts", 1),
                ("z3_ood_pass32", "z3_ood_syn_counts", 32),
            ):
                res = _paired_arm_contrast(q15_runs[arm_a], q15_runs[arm_b], okey, 32, k_val)
                if res is not None:
                    c_block[mname] = res
            if c_block:
                agg["arm_contrasts_qwen15b"][cname] = c_block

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

    # P0-G5 Trajectory Envelope Pareto checks on primary 1.5B against ALL THREE baselines:
    # forward_only, nopo, AND syn_exec for BOTH ID and OOD!
    required_baselines = ("forward_only", "nopo", "syn_exec")
    envelopes_q15 = _compute_p0_g5_envelopes(agg["qwen15b"], required_baselines)
    agg["hypothesis_checks"]["p0_g5_envelopes"] = envelopes_q15

    # Explicit flat keys for each baseline + backward-compatible forward_only aliases
    for baseline in required_baselines:
        if baseline in envelopes_q15:
            agg["hypothesis_checks"][f"p0_g5_envelope_vs_{baseline}_ood"] = envelopes_q15[baseline]["ood"]
            agg["hypothesis_checks"][f"p0_g5_envelope_vs_{baseline}_id"] = envelopes_q15[baseline]["id"]
    if "forward_only" in envelopes_q15:
        agg["hypothesis_checks"]["p0_g5_envelope_ood"] = envelopes_q15["forward_only"]["ood"]
        agg["hypothesis_checks"]["p0_g5_envelope_id"] = envelopes_q15["forward_only"]["id"]

    all_three_present = all(b in envelopes_q15 for b in required_baselines)
    agg["hypothesis_checks"]["p0_g5_all_three_baselines_present"] = all_three_present
    agg["hypothesis_checks"]["p0_g5_all_three_baselines_passed_ood"] = bool(
        all_three_present and all(envelopes_q15[b]["ood"]["passes_h2_envelope_gate"] for b in required_baselines)
    )
    agg["hypothesis_checks"]["p0_g5_all_three_baselines_passed_id"] = bool(
        all_three_present and all(envelopes_q15[b]["id"]["passes_h2_envelope_gate"] for b in required_baselines)
    )

    # Cross-family / scale trajectory envelopes when available
    envelopes_smol = _compute_p0_g5_envelopes(agg["smollm3_3b"], required_baselines)
    if envelopes_smol:
        agg["hypothesis_checks"]["p0_g5_envelopes_smollm3_3b"] = envelopes_smol
    envelopes_q34 = _compute_p0_g5_envelopes(agg["qwen3_4b"], ("forward_only",))
    if envelopes_q34:
        agg["hypothesis_checks"]["p0_g5_envelopes_qwen3_4b"] = envelopes_q34

    # Automated pre-registered hypothesis & kill-criterion verdicts (H1-H4, KC1-KC6)
    verdicts = _compute_preregistered_verdicts(agg, q15_runs)
    agg["verdicts"] = verdicts
    agg["hypothesis_checks"]["verdicts"] = verdicts
    return agg


def main() -> int:
    manifests = _load_manifests()
    agg = analyze_manifests(manifests)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MANIFEST_DIR / "aggregated_summary.json"
    out_path.write_text(json.dumps(agg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[analyze] Wrote {out_path} covering {len(manifests)} verified manifests.")
    for vid in ("H1", "H2", "H3", "H4", "KC1", "KC2", "KC3", "KC4", "KC5", "KC6"):
        v = agg["verdicts"].get(vid, {})
        print(f"  {vid}: {v.get('status', 'UNKNOWN')} — {v.get('summary', '')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
