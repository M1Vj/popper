#!/usr/bin/env python3
"""Aggregate verified SHA-256 POPPER manifests into statistical tables & hypothesis verdicts.

Computes strictly from committed `results/manifests/*.json`:
- SHA-256 content digest verification of every manifest on disk (`verified_manifests_count`, `sha256_failures`)
- Multi-seed mean ± SD across every arm and model family (ID/OOD pass@{1,4,16,32}, narrow/coarse/ultra-thin
  falsification pass@{1,8,16}, Joint T_exec acc, KL_final, z3_fallback_rate, public OOD benchmarks)
- 10,000-resample paired stratified bootstrap 95% CIs + exact one-sided and two-sided permutation p-values
  across aligned per-item outcomes (`full200`/`strat100`/`mid60`)
- Exact arXiv:2610.39295 NFL frontier diagnostics (`Delta_p1`, `Delta_p32`, `NGR`, `R_NFL`, `rho_0`,
  sign-variation bound, and crossover k*)
- P0-G5 3-baseline KL-vs-pass@k trajectory envelope Pareto checks (`forward_only`, `nopo`, `syn_exec`
  vs `popperian_dual` and `falsify_only`) on BOTH ID and OOD synthesis
- Strict, zero-post-hoc-shifting verdicts for pre-registered H1-H4 and KC1-KC6
- Clean, strictly GFM-valid Markdown summary tables (`--out-tables`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from popper.analysis.manifest import validate_manifest
from popper.eval.nfl_diagnostic import (
    compute_nfl_diagnostic,
    mean_pass_at_k,
    pass_at_k,
    trajectory_envelope_pareto_check,
)
from popper.eval.stats import mcnemar_exact_test, paired_bootstrap_diff

MANIFEST_DIR = REPO_ROOT / "results" / "manifests"
DEFAULT_OUT_JSON = MANIFEST_DIR / "aggregated_summary.json"
DEFAULT_OUT_TABLES = MANIFEST_DIR / "summary_tables.md"

EXPECTED_FULL_CAMPAIGN_RUNS = 41
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261204


def verify_manifest_sha256(payload: dict[str, Any]) -> tuple[bool, str | None, str]:
    """Verify embedded `content_sha256` against canonical JSON serialization."""
    copy_payload = dict(payload)
    claimed = copy_payload.pop("content_sha256", None)
    canonical = json.dumps(copy_payload, indent=2, sort_keys=True) + "\n"
    computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if not isinstance(claimed, str) or not claimed:
        return False, None, computed
    return (claimed == computed), claimed, computed


def _load_manifests_with_audit(
    manifest_dir: Path = MANIFEST_DIR,
    *,
    skip_filenames: set[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], int, list[dict[str, Any]]]:
    """Load and SHA-256-verify manifests from disk without crashing on partial/corrupt files."""
    out: dict[str, dict[str, Any]] = {}
    verified_count = 0
    failures: list[dict[str, Any]] = []
    if not manifest_dir.is_dir():
        return out, verified_count, failures

    skip = {"pyrefute_600.json", "aggregated_summary.json"}
    if skip_filenames:
        skip |= skip_filenames

    for p in sorted(manifest_dir.glob("*.json")):
        if p.name in skip:
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            failures.append(
                {
                    "file": p.name,
                    "run_id": None,
                    "reason": "invalid_json",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        if not isinstance(data, dict):
            failures.append(
                {
                    "file": p.name,
                    "run_id": None,
                    "reason": "non_object_json",
                    "detail": f"Expected JSON object, got {type(data).__name__}",
                }
            )
            continue

        errs = validate_manifest(data)
        if errs:
            failures.append(
                {
                    "file": p.name,
                    "run_id": data.get("run_id"),
                    "reason": "manifest_validation_failed",
                    "errors": errs,
                }
            )
            continue

        sha_ok, claimed, computed = verify_manifest_sha256(data)
        if not sha_ok:
            failures.append(
                {
                    "file": p.name,
                    "run_id": data.get("run_id"),
                    "reason": "missing_content_sha256" if claimed is None else "sha256_mismatch",
                    "expected": claimed,
                    "computed": computed,
                }
            )
            continue

        verified_count += 1
        out[str(data["run_id"])] = data

    return out, verified_count, failures


def _load_manifests(manifest_dir: Path = MANIFEST_DIR) -> dict[str, dict[str, Any]]:
    """Backward-compatible manifest loader returning verified manifests keyed by run_id."""
    manifests, _, _ = _load_manifests_with_audit(manifest_dir)
    return manifests


def _per_item_pass_at_k(counts: Sequence[int], n: int, k: int) -> list[float]:
    return [pass_at_k(n, int(c), k) for c in counts]


def _group_runs(manifests: dict[str, dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    return sorted(
        [m for rid, m in manifests.items() if rid.startswith(prefix)],
        key=lambda d: int(d.get("seed", 0)),
    )


def _finite_float(val: Any) -> float | None:
    """Convert `val` to a finite float, returning `None` for None/NaN/Inf/invalid."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _extract_outcome_counts_and_n(
    run: dict[str, Any],
    outcome_key: str,
) -> tuple[list[int] | None, int, list[int] | None]:
    """Extract `(counts, n_samples, orig_indices)` for Z3Spec or public OOD outcome keys."""
    metrics = run.get("metrics", {}) or {}
    final_z3 = metrics.get("final_z3", {}) or {}
    per_item = run.get("per_item_outcomes", {}) or {}
    pub = metrics.get("public_ood", {})
    if not isinstance(pub, dict):
        pub = {}

    if outcome_key == "z3_id_syn_counts":
        sec = final_z3.get("z3_id_syn", {})
        if not isinstance(sec, dict):
            sec = {}
        counts = per_item.get("z3_id_syn_counts") or sec.get("counts_correct")
        n_samp = int(sec.get("n_samples", 32))
        run_idx = sec.get("eval_indices") if isinstance(sec.get("eval_indices"), list) else metrics.get("eval_id_indices")
        valid_idx = (
            [int(i) for i in run_idx]
            if (isinstance(run_idx, list) and counts is not None and len(run_idx) == len(counts))
            else None
        )
        return ([int(c) for c in counts] if counts else None), n_samp, valid_idx

    if outcome_key == "z3_ood_syn_counts":
        sec = final_z3.get("z3_ood_syn", {})
        if not isinstance(sec, dict):
            sec = {}
        counts = per_item.get("z3_ood_syn_counts") or sec.get("counts_correct")
        n_samp = int(sec.get("n_samples", 32))
        run_idx = sec.get("eval_indices") if isinstance(sec.get("eval_indices"), list) else metrics.get("eval_ood_indices")
        valid_idx = (
            [int(i) for i in run_idx]
            if (isinstance(run_idx, list) and counts is not None and len(run_idx) == len(counts))
            else None
        )
        return ([int(c) for c in counts] if counts else None), n_samp, valid_idx

    if outcome_key in ("z3_id_ref_narrow_counts", "z3_id_ref_coarse_counts", "z3_id_ref_ultra_thin_counts"):
        sec_name = outcome_key.removesuffix("_counts")
        sec = final_z3.get(sec_name, {})
        if not isinstance(sec, dict):
            sec = {}
        counts = per_item.get(outcome_key) or sec.get("counts_correct")
        default_n = 16 if sec_name == "z3_id_ref_narrow" else 8
        n_samp = int(sec.get("n_samples", default_n))
        # Prefer section-local `eval_indices` (e.g. supplemented strat100 bands on full200 base),
        # falling back to run-level `eval_id_indices` only when lengths match (ultra_thin has 191/200).
        sec_idx = sec.get("eval_indices")
        run_idx = sec_idx if isinstance(sec_idx, list) else metrics.get("eval_id_indices")
        valid_idx = (
            [int(i) for i in run_idx]
            if (isinstance(run_idx, list) and counts is not None and len(run_idx) == len(counts))
            else None
        )
        return ([int(c) for c in counts] if counts else None), n_samp, valid_idx

    if outcome_key == "z3_id_joint_exec_hits":
        hits = final_z3.get("z3_id_joint_exec_hits")
        if not isinstance(hits, list) or not hits:
            return None, 1, None
        exec_idx = final_z3.get("z3_id_joint_exec_indices")
        if isinstance(exec_idx, list) and len(exec_idx) == len(hits):
            valid_idx: list[int] | None = [int(i) for i in exec_idx]
        else:
            run_idx = metrics.get("eval_id_indices")
            if isinstance(run_idx, list) and len(run_idx) == len(hits):
                valid_idx = [int(i) for i in run_idx]
            elif metrics.get("final_eval_mode") == "full200_n32" and len(hits) == 100:
                valid_idx = list(range(100))
            else:
                valid_idx = None
        return [int(h) for h in hits], 1, valid_idx

    # Public OOD per-item arrays
    if outcome_key == "pyrefute_test_syn_counts":
        sec = pub.get("pyrefute_test_syn", {})
        if not isinstance(sec, dict):
            return None, 4, None
        counts = sec.get("counts_correct")
        n_samp = int(sec.get("n_samples", 4))
        return ([int(c) for c in counts] if counts else None), n_samp, None

    if outcome_key == "humaneval_plus_counts":
        sec = pub.get("humaneval_plus", {})
        if not isinstance(sec, dict):
            return None, 8, None
        counts = sec.get("counts_correct")
        n_samp = int(sec.get("n_samples", 8))
        return ([int(c) for c in counts] if counts else None), n_samp, None

    if outcome_key == "mbpp_plus_counts":
        sec = pub.get("mbpp_plus", {})
        if not isinstance(sec, dict):
            return None, 8, None
        counts = sec.get("counts_correct")
        n_samp = int(sec.get("n_samples", 8))
        return ([int(c) for c in counts] if counts else None), n_samp, None

    if outcome_key in ("cruxeval_i_hits", "cruxeval_o_hits"):
        sec_name = outcome_key.removesuffix("_hits")
        sec = pub.get(sec_name, {})
        if not isinstance(sec, dict):
            return None, 1, None
        hits = sec.get("hits")
        return ([int(h) for h in hits] if hits else None), 1, None

    return None, 1, None


def _align_counts_to_indices(
    run: dict[str, Any],
    outcome_key: str,
    target_indices: list[int],
) -> tuple[list[int], int] | None:
    """Extract per-item counts aligned to `target_indices` across full200/strat100/mid60 manifests."""
    counts, n_samp, run_idx = _extract_outcome_counts_and_n(run, outcome_key)
    if not counts:
        return None

    if run_idx is None:
        if len(counts) == len(target_indices) and target_indices == list(range(len(counts))):
            return list(counts), n_samp
        if target_indices and min(target_indices) >= 0 and max(target_indices) < len(counts):
            return [counts[i] for i in target_indices], n_samp
        return None

    if len(run_idx) != len(counts):
        return None
    idx_to_val = {int(orig_i): int(val) for orig_i, val in zip(run_idx, counts)}
    if all(i in idx_to_val for i in target_indices):
        return [idx_to_val[i] for i in target_indices], n_samp
    return None


def _common_eval_indices(runs: list[dict[str, Any]], outcome_key: str) -> list[int]:
    """Find the largest common evaluation index list shared by all runs."""
    common: set[int] | None = None
    for r in runs:
        counts, _, r_idx = _extract_outcome_counts_and_n(r, outcome_key)
        if not counts:
            return []
        if r_idx is not None and len(r_idx) == len(counts):
            cur = set(int(i) for i in r_idx)
        else:
            cur = set(range(len(counts)))
        common = cur if common is None else (common & cur)
    return sorted(common) if common else []


def _exact_and_mc_paired_pvalues(
    items_a: np.ndarray,
    items_b: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED + 1,
) -> dict[str, Any]:
    """Compute exact (n <= 12) or 10,000-resample Monte Carlo one-sided & two-sided paired permutation p-values."""
    diffs = np.asarray(items_a, dtype=np.float64) - np.asarray(items_b, dtype=np.float64)
    n = int(diffs.size)
    obs = float(np.mean(diffs))
    abs_obs = abs(obs)
    if n == 0:
        return {
            "p_value_two_sided": 1.0,
            "p_value_one_sided_gt": 1.0,
            "p_value_one_sided_lt": 1.0,
            "p_value_method": "empty",
        }
    if abs_obs <= 1e-15:
        return {
            "p_value_two_sided": 1.0,
            "p_value_one_sided_gt": 0.5,
            "p_value_one_sided_lt": 0.5,
            "p_value_method": "exact_zero_diff",
        }

    if n <= 12:
        # Exact enumeration over all 2^n sign-flips (<= 4096)
        grid = ((np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(
            np.float64
        )
        signs = 2.0 * grid - 1.0
        perm_means = (signs * diffs[None, :]).mean(axis=1)
        total = float(perm_means.size)
        p_two = float(np.sum(np.abs(perm_means) >= abs_obs - 1e-15) / total)
        p_gt = float(np.sum(perm_means >= obs - 1e-15) / total)
        p_lt = float(np.sum(perm_means <= obs + 1e-15) / total)
        return {
            "p_value_two_sided": p_two,
            "p_value_one_sided_gt": p_gt,
            "p_value_one_sided_lt": p_lt,
            "p_value_method": f"exact_sign_flip_2^{n}",
        }

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, n))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    denom = float(n_resamples + 1)
    p_two = float((int(np.sum(np.abs(perm_means) >= abs_obs - 1e-15)) + 1) / denom)
    p_gt = float((int(np.sum(perm_means >= obs - 1e-15)) + 1) / denom)
    p_lt = float((int(np.sum(perm_means <= obs + 1e-15)) + 1) / denom)
    return {
        "p_value_two_sided": p_two,
        "p_value_one_sided_gt": p_gt,
        "p_value_one_sided_lt": p_lt,
        "p_value_method": f"monte_carlo_sign_flip_{n_resamples}",
    }


def _paired_arm_contrast(
    runs_a: list[dict[str, Any]],
    runs_b: list[dict[str, Any]],
    outcome_key: str,
    n_samples: int,
    k: int,
    *,
    stratified_5: bool = True,
) -> dict[str, Any] | None:
    """Compute 10,000-resample paired stratified bootstrap CI + one/two-sided p-values for mean(A) - mean(B)."""
    if not runs_a or not runs_b:
        return None
    common_idx = _common_eval_indices(runs_a + runs_b, outcome_key)
    if not common_idx:
        return None

    rows_a: list[list[float]] = []
    rows_b: list[list[float]] = []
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
    res = paired_bootstrap_diff(
        items_a,
        items_b,
        strata=strata,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    ).to_dict()
    pvals = _exact_and_mc_paired_pvalues(
        items_a,
        items_b,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED + 1,
    )
    res.update(pvals)
    # Keep p_value_perm aligned with exact/MC two-sided p-value
    res["p_value_perm"] = pvals["p_value_two_sided"]

    # Attach exact McNemar test when items are strictly binary {0, 1}
    is_bin_a = bool(np.all((items_a == 0.0) | (items_a == 1.0)))
    is_bin_b = bool(np.all((items_b == 0.0) | (items_b == 1.0)))
    if is_bin_a and is_bin_b:
        res["mcnemar_exact"] = mcnemar_exact_test(items_a.astype(int), items_b.astype(int))
    return res


def _compute_multi_seed_nfl(
    base_counts: list[int],
    run_count_lists: list[list[int]],
    n_samples: int,
) -> dict[str, Any]:
    """Compute unbiased multi-seed arXiv:2610.39295 NFL diagnostic with Delta_p1, Delta_p32, NGR, R_NFL, rho_0."""
    reports = [
        compute_nfl_diagnostic(base_counts, rc, n_samples=n_samples)
        for rc in run_count_lists
    ]
    b_arr = np.asarray(base_counts, dtype=np.int64)
    ks = reports[0].ks
    k_max = max(ks)

    # Exact per-seed NGR = (unlocked - collapsed) / max(unlocked + collapsed, 1)
    unlocked_vals: list[int] = []
    collapsed_vals: list[int] = []
    ngr_vals: list[float] = []
    for rc in run_count_lists:
        p_arr = np.asarray(rc, dtype=np.int64)
        unlocked = int(np.sum((b_arr == 0) & (p_arr >= 1)))
        collapsed = int(np.sum((b_arr >= 1) & (p_arr == 0)))
        unlocked_vals.append(unlocked)
        collapsed_vals.append(collapsed)
        denom = unlocked + collapsed
        ngr_vals.append(float((unlocked - collapsed) / denom) if denom > 0 else 0.0)

    if len(reports) == 1:
        out = reports[0].to_dict()
        d1 = float(out["delta_pass_at_k"][1])
        dk = float(out["delta_pass_at_k"][k_max])
        out["Delta_p1"] = round(d1, 6)
        out["Delta_p32"] = round(dk, 6)
        out["NGR"] = round(ngr_vals[0], 6)
        out["unlocked_count_mean"] = float(unlocked_vals[0])
        out["collapsed_count_mean"] = float(collapsed_vals[0])
        out["R_NFL"] = round(float(out["pass32_price_per_pass1"]), 6) if out["pass32_price_per_pass1"] is not None else None
        out["rho_0"] = round(float(out["order_preserving_spearman_r"]), 6)
        return out

    # Multi-seed unbiased aggregation: average per-seed pass@k curves & difficulty diagnostics,
    # and compute pooled sign-variation/crossings from exact mean per-item pass@k shifts
    base_pk = dict(reports[0].base_pass_at_k)
    pol_pk = {k: float(np.mean([r.policy_pass_at_k[k] for r in reports])) for k in ks}
    delta_pk = {k: float(pol_pk[k] - base_pk[k]) for k in ks}

    # Dense crossings over mean pass@k(k=1..n_samples)
    dense_deltas = [
        float(np.mean([mean_pass_at_k(rc, n_samples, k) for rc in run_count_lists]))
        - mean_pass_at_k(base_counts, n_samples, k)
        for k in range(1, n_samples + 1)
    ]
    first_cross: int | None = None
    if dense_deltas[0] > 0:
        for k_idx, dval in enumerate(dense_deltas, start=1):
            if dval < 0:
                first_cross = k_idx
                break

    # Use rounded mean counts for discrete sign-variation bound; exact means for continuous metrics
    mean_counts = np.round(np.mean(run_count_lists, axis=0)).astype(int).tolist()
    pooled_rep = compute_nfl_diagnostic(base_counts, mean_counts, n_samples=n_samples)

    d1 = delta_pk[1]
    dk = delta_pk[k_max]
    r_nfl = float(-dk / d1) if d1 > 1e-6 else None
    rho_0 = float(np.mean([r.order_preserving_spearman_r for r in reports]))
    ngr = float(np.mean(ngr_vals))

    return {
        "ks": ks,
        "base_pass_at_k": base_pk,
        "policy_pass_at_k": pol_pk,
        "delta_pass_at_k": delta_pk,
        "Delta_p1": round(d1, 6),
        "Delta_p32": round(dk, 6),
        "NGR": round(ngr, 6),
        "unlocked_count_mean": round(float(np.mean(unlocked_vals)), 3),
        "collapsed_count_mean": round(float(np.mean(collapsed_vals)), 3),
        "R_NFL": round(r_nfl, 6) if r_nfl is not None else None,
        "rho_0": round(rho_0, 6),
        "sign_variation_bound": int(pooled_rep.sign_variation_bound),
        "empirical_crossings": int(pooled_rep.empirical_crossings),
        "first_crossover_k": first_cross,
        "order_preserving_spearman_r": rho_0,
        "order_preserving_p_value": float(np.median([r.order_preserving_p_value for r in reports])),
        "pass32_price_per_pass1": r_nfl,
        "easy_half_delta_pass1": float(np.mean([r.easy_half_delta_pass1 for r in reports])),
        "hard_half_delta_pass1": float(np.mean([r.hard_half_delta_pass1 for r in reports])),
        "hard_half_delta_pass32": float(np.mean([r.hard_half_delta_pass32 for r in reports])),
        "breaks_nfl_frontier": bool(d1 > 0.0 and dk > 0.0),
    }


def _extract_section_pass_at_k(run: dict[str, Any], section: str, k: int) -> float | None:
    """Compute exact pass@k from per-item counts when available, else read precomputed pass_at_k."""
    outcome_map = {
        "z3_id_syn": "z3_id_syn_counts",
        "z3_ood_syn": "z3_ood_syn_counts",
        "z3_id_ref_narrow": "z3_id_ref_narrow_counts",
        "z3_id_ref_coarse": "z3_id_ref_coarse_counts",
        "z3_id_ref_ultra_thin": "z3_id_ref_ultra_thin_counts",
    }
    if section in outcome_map:
        counts, n_samp, _ = _extract_outcome_counts_and_n(run, outcome_map[section])
        if counts and n_samp >= k:
            return mean_pass_at_k(counts, n_samp, k)

    sec = (run.get("metrics", {}) or {}).get("final_z3", {}).get(section, {}) or {}
    pak = sec.get("pass_at_k", {}) or {}
    val = pak.get(str(k))
    if val is not None:
        return float(val)
    return None


def _mean_sd(vals: Sequence[float]) -> dict[str, float | int]:
    clean = [float(v) for v in vals if _finite_float(v) is not None]
    if not clean:
        return {"mean": 0.0, "sd": 0.0, "n_seeds": 0}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "sd": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        "n_seeds": int(len(arr)),
    }


def _summarize_arm(runs: list[dict[str, Any]], base: dict[str, Any] | None) -> dict[str, Any]:
    if not runs:
        return {}

    def _collect_sec(sec: str, k: int, fallback_k: int | None = None) -> list[float]:
        out_v: list[float] = []
        for r in runs:
            v = _extract_section_pass_at_k(r, sec, k)
            if v is None and fallback_k is not None:
                v = _extract_section_pass_at_k(r, sec, fallback_k)
            if v is not None:
                out_v.append(float(v))
        return out_v

    id_p1 = _collect_sec("z3_id_syn", 1)
    id_p4 = _collect_sec("z3_id_syn", 4)
    id_p16 = _collect_sec("z3_id_syn", 16)
    id_p32 = _collect_sec("z3_id_syn", 32, fallback_k=16)

    ood_p1 = _collect_sec("z3_ood_syn", 1)
    ood_p4 = _collect_sec("z3_ood_syn", 4)
    ood_p16 = _collect_sec("z3_ood_syn", 16)
    ood_p32 = _collect_sec("z3_ood_syn", 32, fallback_k=16)

    ref_narrow_p1 = _collect_sec("z3_id_ref_narrow", 1)
    ref_narrow_p8 = _collect_sec("z3_id_ref_narrow", 8)
    ref_narrow_p16 = _collect_sec("z3_id_ref_narrow", 16, fallback_k=8)

    ref_coarse_p1 = _collect_sec("z3_id_ref_coarse", 1)
    ref_coarse_p8 = _collect_sec("z3_id_ref_coarse", 8)
    ref_ultra_p1 = _collect_sec("z3_id_ref_ultra_thin", 1)
    ref_ultra_p8 = _collect_sec("z3_id_ref_ultra_thin", 8)

    fb_id = [
        f
        for r in runs
        if (f := _finite_float(((r.get("metrics", {}) or {}).get("final_z3", {}) or {}).get("z3_id_syn", {}).get("z3_fallback_rate"))) is not None
    ]
    fb_ood = [
        f
        for r in runs
        if (f := _finite_float(((r.get("metrics", {}) or {}).get("final_z3", {}) or {}).get("z3_ood_syn", {}).get("z3_fallback_rate"))) is not None
    ]
    kls: list[float] = []
    for r in runs:
        raw_kl = (r.get("metrics", {}) or {}).get("kl_final")
        if raw_kl is None:
            kls.append(0.0)
        elif (kf := _finite_float(raw_kl)) is not None:
            kls.append(kf)
    any_shrunk = any(bool((r.get("metrics", {}) or {}).get("final_eval_shrunk", False)) for r in runs)
    eval_modes = sorted({str((r.get("metrics", {}) or {}).get("final_eval_mode", "full200_n32")) for r in runs})
    exec_accs = [
        ef
        for r in runs
        if (ef := _finite_float(((r.get("metrics", {}) or {}).get("final_z3", {}) or {}).get("z3_id_joint_exec_acc"))) is not None
    ]

    # Optional training telemetry: mean zero-variance group fraction from step_logs
    zv_vals: list[float] = []
    for r in runs:
        slogs = (r.get("metrics", {}) or {}).get("step_logs")
        if isinstance(slogs, list) and slogs:
            z_step = []
            for s in slogs:
                if not isinstance(s, dict):
                    continue
                raw_z = s.get("zero_var_group_frac", s.get("zero_var_frac"))
                zf = _finite_float(raw_z)
                if zf is not None:
                    z_step.append(zf)
            if z_step:
                zv_vals.append(float(np.mean(z_step)))

    summary: dict[str, Any] = {
        "n_seeds": len(runs),
        "run_ids": [r["run_id"] for r in runs],
        "cu_spent_total": round(float(sum(float(r.get("cu_spent", 0.0)) for r in runs)), 4),
        "any_final_eval_shrunk": any_shrunk,
        "final_eval_modes": eval_modes,
    }
    for key_name, vals in (
        ("z3_id_pass1", id_p1),
        ("z3_id_pass4", id_p4),
        ("z3_id_pass16", id_p16),
        ("z3_id_pass32", id_p32),
        ("z3_ood_pass1", ood_p1),
        ("z3_ood_pass4", ood_p4),
        ("z3_ood_pass16", ood_p16),
        ("z3_ood_pass32", ood_p32),
        ("z3_ref_narrow_pass1", ref_narrow_p1),
        ("z3_ref_narrow_pass8", ref_narrow_p8),
        ("z3_ref_narrow_pass16", ref_narrow_p16),
        ("z3_ref_coarse_pass1", ref_coarse_p1),
        ("z3_ref_coarse_pass8", ref_coarse_p8),
        ("z3_ref_ultrathin_pass1", ref_ultra_p1),
        ("z3_ref_ultrathin_pass8", ref_ultra_p8),
        ("z3_fallback_rate", fb_id),
        ("z3_ood_fallback_rate", fb_ood),
        ("kl_final", kls),
        ("joint_exec_acc", exec_accs),
        ("zero_var_frac", zv_vals),
    ):
        if vals:
            summary[key_name] = _mean_sd(vals)

    # Public OOD benchmarks if available
    def _pub_pak(p: dict[str, Any], sec_key: str, k_str: str) -> Any:
        sec = p.get(sec_key)
        if not isinstance(sec, dict):
            return None
        pak = sec.get("pass_at_k")
        return pak.get(k_str) if isinstance(pak, dict) else None

    pub_keys = {
        "cruxeval_i": lambda p: p.get("cruxeval_i", {}).get("acc") if isinstance(p.get("cruxeval_i"), dict) else None,
        "cruxeval_o": lambda p: p.get("cruxeval_o", {}).get("acc") if isinstance(p.get("cruxeval_o"), dict) else None,
        "humaneval_plus_p1": lambda p: _pub_pak(p, "humaneval_plus", "1"),
        "humaneval_plus_p4": lambda p: _pub_pak(p, "humaneval_plus", "4"),
        "humaneval_plus_p8": lambda p: _pub_pak(p, "humaneval_plus", "8"),
        "mbpp_plus_p1": lambda p: _pub_pak(p, "mbpp_plus", "1"),
        "mbpp_plus_p4": lambda p: _pub_pak(p, "mbpp_plus", "4"),
        "mbpp_plus_p8": lambda p: _pub_pak(p, "mbpp_plus", "8"),
        "pyrefute_p1": lambda p: _pub_pak(p, "pyrefute_test_syn", "1"),
        "pyrefute_p4": lambda p: _pub_pak(p, "pyrefute_test_syn", "4"),
    }
    pub_summary: dict[str, Any] = {}
    for pk, fn in pub_keys.items():
        vals = []
        for r in runs:
            po = (r.get("metrics", {}) or {}).get("public_ood", {})
            if isinstance(po, dict):
                v = _finite_float(fn(po))
                if v is not None:
                    vals.append(v)
        if vals:
            pub_summary[pk] = _mean_sd(vals)
    summary["public_ood"] = pub_summary

    # Paired bootstrap vs base pi_0 + NFL 2610.39295 diagnostic (aligned across full200/strat100/mid60!)
    if base is not None:
        id_common = _common_eval_indices([base, *runs], "z3_id_syn_counts")
        ood_common = _common_eval_indices([base, *runs], "z3_ood_syn_counts")

        vs_base_bs: dict[str, Any] = {}
        for label, key, k_req, use_strat in (
            ("z3_id_pass1", "z3_id_syn_counts", 1, True),
            ("z3_id_pass4", "z3_id_syn_counts", 4, True),
            ("z3_id_pass16", "z3_id_syn_counts", 16, True),
            ("z3_id_pass32", "z3_id_syn_counts", 32, True),
            ("z3_ood_pass1", "z3_ood_syn_counts", 1, True),
            ("z3_ood_pass4", "z3_ood_syn_counts", 4, True),
            ("z3_ood_pass16", "z3_ood_syn_counts", 16, True),
            ("z3_ood_pass32", "z3_ood_syn_counts", 32, True),
            ("z3_ref_narrow_pass1", "z3_id_ref_narrow_counts", 1, False),
            ("z3_ref_narrow_pass8", "z3_id_ref_narrow_counts", 8, False),
            ("z3_ref_coarse_pass1", "z3_id_ref_coarse_counts", 1, False),
            ("z3_ref_ultrathin_pass1", "z3_id_ref_ultra_thin_counts", 1, False),
            ("joint_exec_acc", "z3_id_joint_exec_hits", 1, False),
            ("humaneval_plus_p1", "humaneval_plus_counts", 1, False),
            ("mbpp_plus_p1", "mbpp_plus_counts", 1, False),
            ("cruxeval_i", "cruxeval_i_hits", 1, False),
            ("cruxeval_o", "cruxeval_o_hits", 1, False),
            ("pyrefute_p1", "pyrefute_test_syn_counts", 1, False),
        ):
            res_bs = _paired_arm_contrast(
                runs, [base], key, 32 if "syn" in key else 16, k_req, stratified_5=use_strat
            )
            if res_bs is not None:
                vs_base_bs[label] = res_bs
        if vs_base_bs:
            summary["vs_base_bootstrap"] = vs_base_bs

        if id_common:
            b_al = _align_counts_to_indices(base, "z3_id_syn_counts", id_common)
            r_als = [_align_counts_to_indices(r, "z3_id_syn_counts", id_common) for r in runs]
            if b_al is not None and all(x is not None and x[1] == b_al[1] for x in r_als):
                summary["nfl_diagnostic_id"] = _compute_multi_seed_nfl(
                    b_al[0], [x[0] for x in r_als if x is not None], n_samples=b_al[1]
                )
        if ood_common:
            b_al = _align_counts_to_indices(base, "z3_ood_syn_counts", ood_common)
            r_als = [_align_counts_to_indices(r, "z3_ood_syn_counts", ood_common) for r in runs]
            if b_al is not None and all(x is not None and x[1] == b_al[1] for x in r_als):
                summary["nfl_diagnostic_ood"] = _compute_multi_seed_nfl(
                    b_al[0], [x[0] for x in r_als if x is not None], n_samples=b_al[1]
                )

    # Trajectory envelope points (steps {0, 20, 40, 50, 75, 100}, with mean + SD across seeds)
    traj_steps = sorted(
        {
            int(k)
            for r in runs
            for k in ((r.get("metrics", {}) or {}).get("trajectory", {}) or {}).keys()
            if str(k).isdigit()
        }
    )
    traj_agg: list[dict[str, Any]] = []

    mid_indices: list[int] | None = None
    for r in runs:
        for t_entry in ((r.get("metrics", {}) or {}).get("trajectory", {}) or {}).values():
            if isinstance(t_entry, dict) and "mid60_indices" in t_entry:
                mid_indices = [int(i) for i in t_entry["mid60_indices"]]
                break
        if mid_indices is not None:
            break

    if base is not None:
        b_id_counts, b_id_n, b_id_idx = _extract_outcome_counts_and_n(base, "z3_id_syn_counts")
        b_ood_counts, b_ood_n, b_ood_idx = _extract_outcome_counts_and_n(base, "z3_ood_syn_counts")
        b_id_mid: list[int] | None = None
        b_ood_mid: list[int] | None = None
        if mid_indices is not None:
            al_id = _align_counts_to_indices(base, "z3_id_syn_counts", mid_indices)
            al_ood = _align_counts_to_indices(base, "z3_ood_syn_counts", mid_indices)
            if al_id is not None:
                b_id_mid, b_id_n = al_id
            if al_ood is not None:
                b_ood_mid, b_ood_n = al_ood
        if b_id_mid is None and b_id_counts:
            b_id_mid = b_id_counts[::2] if (len(b_id_counts) >= 40 and b_id_idx is None) else b_id_counts
        if b_ood_mid is None and b_ood_counts:
            b_ood_mid = b_ood_counts[::2] if (len(b_ood_counts) >= 40 and b_ood_idx is None) else b_ood_counts

        if b_id_mid and b_ood_mid:
            k_hi_id = min(32, b_id_n)
            k_hi_ood = min(32, b_ood_n)
            traj_agg.append(
                {
                    "step": 0,
                    "kl": 0.0,
                    "kl_sd": 0.0,
                    "pass1_id": round(mean_pass_at_k(b_id_mid, b_id_n, 1), 4),
                    "pass1_id_sd": 0.0,
                    "pass32_id": round(mean_pass_at_k(b_id_mid, b_id_n, k_hi_id), 4),
                    "pass32_id_sd": 0.0,
                    "pass1_ood": round(mean_pass_at_k(b_ood_mid, b_ood_n, 1), 4),
                    "pass1_ood_sd": 0.0,
                    "pass32_ood": round(mean_pass_at_k(b_ood_mid, b_ood_n, k_hi_ood), 4),
                    "pass32_ood_sd": 0.0,
                    "n_seeds": 1,
                }
            )

    for st in traj_steps:
        if st == 0:
            continue
        p1_ids, p32_ids, p1_oods, p32_oods, kl_vals = [], [], [], [], []
        for r in runs:
            t_entry = ((r.get("metrics", {}) or {}).get("trajectory", {}) or {}).get(str(st))
            if not isinstance(t_entry, dict):
                continue
            kl_vals.append(float(t_entry.get("kl_from_base", 0.0)))
            if "z3_id_syn_mid60_pass_at_k" in t_entry and "z3_ood_syn_mid60_pass_at_k" in t_entry:
                p1_ids.append(float(t_entry["z3_id_syn_mid60_pass_at_k"]["1"]))
                p32_ids.append(float(t_entry["z3_id_syn_mid60_pass_at_k"].get("32", t_entry["z3_id_syn_mid60_pass_at_k"].get("16", 0.0))))
                p1_oods.append(float(t_entry["z3_ood_syn_mid60_pass_at_k"]["1"]))
                p32_oods.append(float(t_entry["z3_ood_syn_mid60_pass_at_k"].get("32", t_entry["z3_ood_syn_mid60_pass_at_k"].get("16", 0.0))))
            elif "z3_id_syn_mid100_pass_at_k" in t_entry and "z3_ood_syn_mid100_pass_at_k" in t_entry:
                p1_ids.append(float(t_entry["z3_id_syn_mid100_pass_at_k"]["1"]))
                p32_ids.append(float(t_entry["z3_id_syn_mid100_pass_at_k"].get("32", t_entry["z3_id_syn_mid100_pass_at_k"].get("16", 0.0))))
                p1_oods.append(float(t_entry["z3_ood_syn_mid100_pass_at_k"]["1"]))
                p32_oods.append(float(t_entry["z3_ood_syn_mid100_pass_at_k"].get("32", t_entry["z3_ood_syn_mid100_pass_at_k"].get("16", 0.0))))
            elif "z3_id_syn" in t_entry and "z3_ood_syn" in t_entry:
                id_pak = t_entry["z3_id_syn"].get("pass_at_k", {})
                ood_pak = t_entry["z3_ood_syn"].get("pass_at_k", {})
                if "1" in id_pak and "1" in ood_pak:
                    p1_ids.append(float(id_pak["1"]))
                    p32_ids.append(float(id_pak.get("32", id_pak.get("16", 0.0))))
                    p1_oods.append(float(ood_pak["1"]))
                    p32_oods.append(float(ood_pak.get("32", ood_pak.get("16", 0.0))))
        if p1_ids:
            def _sd(vs: list[float]) -> float:
                return float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0

            traj_agg.append(
                {
                    "step": st,
                    "kl": round(float(np.mean(kl_vals)), 5),
                    "kl_sd": round(_sd(kl_vals), 5),
                    "pass1_id": round(float(np.mean(p1_ids)), 4),
                    "pass1_id_sd": round(_sd(p1_ids), 4),
                    "pass32_id": round(float(np.mean(p32_ids)), 4),
                    "pass32_id_sd": round(_sd(p32_ids), 4),
                    "pass1_ood": round(float(np.mean(p1_oods)), 4),
                    "pass1_ood_sd": round(_sd(p1_oods), 4),
                    "pass32_ood": round(float(np.mean(p32_oods)), 4),
                    "pass32_ood_sd": round(_sd(p32_oods), 4),
                    "n_seeds": len(p1_ids),
                }
            )
    summary["trajectory_envelope"] = traj_agg
    return summary


def _compute_p0_g5_envelopes(
    family_summary: dict[str, Any],
    baselines: tuple[str, ...] = ("forward_only", "nopo", "syn_exec"),
    *,
    candidate_arm: str = "popperian_dual",
    pass1_match_tol: float = 0.02,
    required_pass32_margin: float = 0.03,
) -> dict[str, Any]:
    """Check P0-G5 trajectory envelope dominance of `candidate_arm` against all required baselines."""
    envelopes: dict[str, dict[str, Any]] = {}
    if candidate_arm not in family_summary:
        return envelopes
    cand_traj = family_summary[candidate_arm].get("trajectory_envelope") or []
    if not cand_traj:
        return envelopes
    # Require at least one post-step-0 point so a base-only stub isn't mistaken for a trained trajectory
    if len(cand_traj) == 1 and int(cand_traj[0].get("step", 0)) == 0:
        return envelopes
    cand_last = cand_traj[-1]

    for baseline in baselines:
        if baseline not in family_summary:
            continue
        base_traj = family_summary[baseline].get("trajectory_envelope") or []
        if not base_traj or (len(base_traj) == 1 and int(base_traj[0].get("step", 0)) == 0):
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
            "step": cand_last["step"],
            "pass1": cand_last["pass1_ood"],
            "pass32": cand_last["pass32_ood"],
            "kl": cand_last["kl"],
        }
        cand_id = {
            "step": cand_last["step"],
            "pass1": cand_last["pass1_id"],
            "pass32": cand_last["pass32_id"],
            "kl": cand_last["kl"],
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

        max_base_p1_ood = max(float(p["pass1_ood"]) for p in base_traj)
        max_base_p1_id = max(float(p["pass1_id"]) for p in base_traj)
        retains_p1_ood = float(cand_last["pass1_ood"]) >= max_base_p1_ood - pass1_match_tol
        retains_p1_id = float(cand_last["pass1_id"]) >= max_base_p1_id - pass1_match_tol
        chk_ood["max_baseline_pass1"] = max_base_p1_ood
        chk_ood["retains_pass1_within_tol"] = retains_p1_ood
        chk_id["max_baseline_pass1"] = max_base_p1_id
        chk_id["retains_pass1_within_tol"] = retains_p1_id
        chk_ood["strict_envelope_pareto_dominates"] = bool(
            chk_ood["margin_over_envelope_pass32"] > 0.0 and retains_p1_ood
        )
        chk_id["strict_envelope_pareto_dominates"] = bool(
            chk_id["margin_over_envelope_pass32"] > 0.0 and retains_p1_id
        )
        envelopes[baseline] = {"ood": chk_ood, "id": chk_id}

    return envelopes


def _pending_verdict(vid: str, missing: list[str], criteria: str) -> dict[str, Any]:
    return {
        "id": vid,
        "status": "PENDING_MANIFEST",
        "pending": True,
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
    """Compute strict, zero-post-hoc-shifting verdicts for pre-registered H1-H4 and KC1-KC6."""
    verdicts: dict[str, dict[str, Any]] = {}
    q15 = agg.get("qwen15b", {})
    smol = agg.get("smollm3_3b", {})
    phase0 = agg.get("phase0", {})
    envelopes_q15 = agg.get("hypothesis_checks", {}).get("p0_g5_envelopes", {})
    contrasts_q15 = agg.get("arm_contrasts_qwen15b", {})
    contrasts_smol = agg.get("arm_contrasts_smollm3_3b", {})

    def _has_metrics(arm_dict: dict[str, Any] | None, *keys: str) -> bool:
        return isinstance(arm_dict, dict) and all(
            isinstance(arm_dict.get(k), dict) and _finite_float(arm_dict[k].get("mean")) is not None
            for k in keys
        )

    def _aligned_vs_base(arm_dict: dict[str, Any], base_dict: dict[str, Any], mkey: str) -> float:
        bs = (arm_dict.get("vs_base_bootstrap") or {}).get(mkey)
        if isinstance(bs, dict) and _finite_float(bs.get("diff")) is not None:
            return float(bs["diff"])
        return float(arm_dict[mkey]["mean"]) - float(base_dict[mkey]["mean"])

    def _aligned_contrast(
        arm_a_dict: dict[str, Any],
        arm_b_dict: dict[str, Any],
        mkey: str,
        contrast_block: dict[str, Any] | None = None,
    ) -> float:
        if isinstance(contrast_block, dict):
            entry = contrast_block.get(mkey)
            if isinstance(entry, dict) and _finite_float(entry.get("diff")) is not None:
                return float(entry["diff"])
        return float(arm_a_dict[mkey]["mean"]) - float(arm_b_dict[mkey]["mean"])

    # ------------------------------------------------------------------
    # KC4: Blind-Spec Mutant Leakage Gate (< 15.0% in Phase-0)
    # ------------------------------------------------------------------
    if _finite_float(phase0.get("blind_spec_leakage_rate")) is None:
        verdicts["KC4"] = _pending_verdict(
            "KC4", ["phase0_calibration_pilot"], "Base pi_0 blind-spec narrow falsification < 15.0%"
        )
    else:
        leak = float(phase0["blind_spec_leakage_rate"])
        triggered = leak >= 0.15
        verdicts["KC4"] = {
            "id": "KC4",
            "status": "TRIGGERED" if triggered else "SURVIVED",
            "pending": False,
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
    missing_kc5 = [
        k for k in ("base", "spurious_reward")
        if k not in q15 or not _has_metrics(q15.get(k), "z3_id_pass1", "z3_ood_pass1")
    ]
    if missing_kc5:
        verdicts["KC5"] = _pending_verdict(
            "KC5", [f"qwen15b.{k}" for k in missing_kc5], "Spurious-Reward gain <= +2.5 pp on held-out pass@1"
        )
    else:
        d_id = _aligned_vs_base(q15["spurious_reward"], q15["base"], "z3_id_pass1")
        d_ood = _aligned_vs_base(q15["spurious_reward"], q15["base"], "z3_ood_pass1")
        obs_kc5: dict[str, Any] = {
            "spurious_delta_z3_id_pass1_pp": round(d_id * 100.0, 2),
            "spurious_delta_z3_ood_pass1_pp": round(d_ood * 100.0, 2),
        }
        deltas = [d_id, d_ood]
        if (
            "pyrefute_p1" in q15["spurious_reward"].get("public_ood", {})
            and "pyrefute_p1" in q15["base"].get("public_ood", {})
        ):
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
            "pending": False,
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
    missing_kc1 = [
        k for k in ("base", "falsify_only", "exec_only")
        if k not in q15 or not _has_metrics(q15.get(k), "z3_id_pass1", "z3_ood_pass1", "z3_id_pass32", "z3_ood_pass32")
    ]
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

        pub_f = q15["falsify_only"].get("public_ood", {})
        pub_b = q15["base"].get("public_ood", {})
        pub_deltas: dict[str, float] = {}
        for pk in ("cruxeval_i", "humaneval_plus_p1"):
            if pk in pub_f and pk in pub_b:
                pub_deltas[pk] = float(pub_f[pk]["mean"]) - float(pub_b[pk]["mean"])
        pub_beats_base_2pp: bool | None = (
            any(
                v >= 0.02 and (pk not in fals_boot or float(fals_boot[pk]["ci_low"]) > 0.0)
                for pk, v in pub_deltas.items()
            )
            if pub_deltas
            else None
        )

        c_f_vs_e = contrasts_q15.get("falsify_vs_exec")
        f_vs_e_deltas = {
            m: _aligned_contrast(q15["falsify_only"], q15["exec_only"], m, c_f_vs_e)
            for m in syn_metrics
            if m in q15["falsify_only"] and m in q15["exec_only"]
        }
        best_f_vs_e = max(f_vs_e_deltas.values(), default=0.0)
        beats_exec_1_5pp = best_f_vs_e >= 0.015

        base_transfer_failed = (not z3_beats_base_2pp) and (not bool(pub_beats_base_2pp))
        kc1_triggered = base_transfer_failed or (not beats_exec_1_5pp)

        verdicts["KC1"] = {
            "id": "KC1",
            "status": "TRIGGERED" if kc1_triggered else "SURVIVED",
            "pending": False,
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

    missing_h1 = [
        k for k in ("base", "forward_only", "falsify_only", "exec_only")
        if k not in q15
        or not _has_metrics(q15.get(k), "z3_id_pass1", "z3_ood_pass1", "z3_id_pass32", "z3_ood_pass32")
        or (k in ("base", "forward_only") and not _has_metrics(q15.get(k), "z3_ref_narrow_pass1"))
    ]
    if missing_h1 or verdicts["KC1"]["status"] == "PENDING_MANIFEST":
        verdicts["H1"] = _pending_verdict(
            "H1",
            [f"qwen15b.{k}" for k in missing_h1] if missing_h1 else verdicts["KC1"]["missing"],
            "Builder's Blindness (Delta_syn->ref <= 0) + Popperian Transfer (>= +4pp vs base, >= +2.5pp vs Exec-Only)",
        )
    else:
        fwd_d_id_p1 = _aligned_vs_base(q15["forward_only"], q15["base"], "z3_id_pass1")
        fwd_d_ref = _aligned_vs_base(q15["forward_only"], q15["base"], "z3_ref_narrow_pass1")
        builders_blindness = (fwd_d_id_p1 > 0.0) and (fwd_d_ref <= 0.0)

        fals_boot = q15["falsify_only"].get("vs_base_bootstrap", {})
        syn_metrics = ("z3_id_pass1", "z3_id_pass32", "z3_ood_pass1", "z3_ood_pass32")
        best_ref_to_syn = max((float(fals_boot[m]["diff"]) for m in syn_metrics if m in fals_boot), default=0.0)
        popperian_4pp = any(
            float(fals_boot[m]["diff"]) >= 0.04 and float(fals_boot[m]["ci_low"]) > 0.0
            for m in syn_metrics
            if m in fals_boot
        )
        c_f_vs_e = contrasts_q15.get("falsify_vs_exec")
        best_f_vs_e = max(
            (
                _aligned_contrast(q15["falsify_only"], q15["exec_only"], m, c_f_vs_e)
                for m in syn_metrics
                if m in q15["falsify_only"] and m in q15["exec_only"]
            ),
            default=0.0,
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
            "pending": False,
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
    missing_h2 = [
        k for k in req_h2
        if k not in q15 or not _has_metrics(q15.get(k), "z3_id_pass1", "z3_ood_pass1", "z3_ood_pass32")
    ]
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

        fwd_retains_p1_ood = bool(env_fwd_ood.get("retains_pass1_within_tol", True))
        nopo_retains_p1_ood = bool(env_nopo_ood.get("retains_pass1_within_tol", True))
        synexec_retains_p1_ood = bool(env_synexec_ood.get("retains_pass1_within_tol", True))
        fwd_retains_p1_id = bool(env_fwd_id.get("retains_pass1_within_tol", True))
        nopo_retains_p1_id = bool(env_nopo_id.get("retains_pass1_within_tol", True))
        synexec_retains_p1_id = bool(env_synexec_id.get("retains_pass1_within_tol", True))

        fwd_step50_ok = env_fwd_ood["step50_margin_pass32"] is None or env_fwd_ood["step50_margin_pass32"] >= 0.03
        fwd_kl_ok = env_fwd_ood["kl_matched_margin_pass32"] is None or env_fwd_ood["kl_matched_margin_pass32"] >= 0.03
        beats_fwd_env_3pp_ood = bool(
            env_fwd_ood["passes_h2_envelope_gate"] and fwd_retains_p1_ood and fwd_step50_ok and fwd_kl_ok
        )
        dominates_nopo_ood = bool(
            (env_nopo_ood["passes_h2_envelope_gate"] and nopo_retains_p1_ood)
            or env_nopo_ood["strict_envelope_pareto_dominates"]
        )
        dominates_synexec_ood = bool(
            (env_synexec_ood["passes_h2_envelope_gate"] and synexec_retains_p1_ood)
            or env_synexec_ood["strict_envelope_pareto_dominates"]
        )
        kc2_triggered = not (beats_fwd_env_3pp_ood and dominates_nopo_ood and dominates_synexec_ood)

        verdicts["KC2"] = {
            "id": "KC2",
            "status": "TRIGGERED" if kc2_triggered else "SURVIVED",
            "pending": False,
            "missing": [],
            "criteria": (
                "Popperian-Dual beats Forward-Only full trajectory envelope (+step 50 +KL-matched) by >= +3.0 pp OOD pass@32 "
                "at matched pass@1 (>= max_base_p1 - 0.02) AND Pareto-dominates both NOPO and Syn+Exec envelopes"
            ),
            "checks": {
                "beats_forward_envelope_3pp_ood": beats_fwd_env_3pp_ood,
                "retains_forward_pass1_within_2pp_ood": fwd_retains_p1_ood,
                "beats_forward_step50_3pp_ood": fwd_step50_ok,
                "beats_forward_kl_matched_3pp_ood": fwd_kl_ok,
                "pareto_dominates_nopo_ood": dominates_nopo_ood,
                "pareto_dominates_syn_exec_ood": dominates_synexec_ood,
                "beats_forward_envelope_3pp_id": bool(env_fwd_id["passes_h2_envelope_gate"] and fwd_retains_p1_id),
                "pareto_dominates_nopo_id": bool(
                    (env_nopo_id["passes_h2_envelope_gate"] and nopo_retains_p1_id)
                    or env_nopo_id["strict_envelope_pareto_dominates"]
                ),
                "pareto_dominates_syn_exec_id": bool(
                    (env_synexec_id["passes_h2_envelope_gate"] and synexec_retains_p1_id)
                    or env_synexec_id["strict_envelope_pareto_dominates"]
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

        c_d_vs_f = contrasts_q15.get("dual_vs_forward", {})
        if isinstance(c_d_vs_f.get("z3_ood_pass1"), dict):
            dual_ood_p1 = float(c_d_vs_f["z3_ood_pass1"]["mean_a"])
            fwd_ood_p1 = float(c_d_vs_f["z3_ood_pass1"]["mean_b"])
        else:
            dual_ood_p1 = float(q15["popperian_dual"]["z3_ood_pass1"]["mean"])
            fwd_ood_p1 = float(q15["forward_only"]["z3_ood_pass1"]["mean"])
        if isinstance(c_d_vs_f.get("z3_id_pass1"), dict):
            dual_id_p1 = float(c_d_vs_f["z3_id_pass1"]["mean_a"])
            fwd_id_p1 = float(c_d_vs_f["z3_id_pass1"]["mean_b"])
        else:
            dual_id_p1 = float(q15["popperian_dual"]["z3_id_pass1"]["mean"])
            fwd_id_p1 = float(q15["forward_only"]["z3_id_pass1"]["mean"])
        p1_ret_ood = dual_ood_p1 / max(fwd_ood_p1, 1e-9)
        p1_ret_id = dual_id_p1 / max(fwd_id_p1, 1e-9)
        retains_98 = p1_ret_ood >= 0.98

        dual_minus_base_ood_p32 = _aligned_vs_base(q15["popperian_dual"], q15["base"], "z3_ood_pass32")
        lifts_p32_above_base = dual_minus_base_ood_p32 > 0.0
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
            "pending": False,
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
                "dual_minus_base_ood_pass32_pp": round(dual_minus_base_ood_p32 * 100.0, 2),
                "margin_vs_forward_env_ood_pp": round(env_fwd_ood["margin_over_envelope_pass32"] * 100.0, 2),
            },
            "summary": (
                f"H2 {h2_status}: OOD p@1 retention={p1_ret_ood * 100:.1f}%, "
                f"OOD p@32 vs base={dual_minus_base_ood_p32 * 100:+.2f} pp, "
                f"vs Fwd env={env_fwd_ood['margin_over_envelope_pass32'] * 100:+.2f} pp"
            ),
        }

    # ------------------------------------------------------------------
    # KC3 & H3: Non-Monotonic Failure-Measure epsilon Phase Transition
    # ------------------------------------------------------------------
    missing_kc3 = [
        k for k in ("base", "falsify_only", "falsify_coarse")
        if k not in q15 or not _has_metrics(q15.get(k), "z3_id_pass1", "z3_ood_pass32")
    ]
    if missing_kc3:
        verdicts["KC3"] = _pending_verdict(
            "KC3",
            [f"qwen15b.{k}" for k in missing_kc3],
            "Narrow epsilon beats Coarse epsilon on synthesis transfer by >= +2.0 pp",
        )
    else:
        c_n_vs_c = contrasts_q15.get("falsify_narrow_vs_coarse")
        n_vs_c_id = _aligned_contrast(q15["falsify_only"], q15["falsify_coarse"], "z3_id_pass1", c_n_vs_c)
        n_vs_c_ood = _aligned_contrast(q15["falsify_only"], q15["falsify_coarse"], "z3_ood_pass32", c_n_vs_c)
        best_n_vs_c = max(n_vs_c_id, n_vs_c_ood)
        kc3_triggered = best_n_vs_c < 0.02
        verdicts["KC3"] = {
            "id": "KC3",
            "status": "TRIGGERED" if kc3_triggered else "SURVIVED",
            "pending": False,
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

    missing_h3 = [
        k for k in ("base", "falsify_only", "falsify_coarse", "falsify_ultrathin")
        if k not in q15 or not _has_metrics(q15.get(k), "z3_id_pass1", "z3_ood_pass32")
    ]
    if missing_h3 or verdicts["KC3"]["status"] == "PENDING_MANIFEST":
        verdicts["H3"] = _pending_verdict(
            "H3",
            [f"qwen15b.{k}" for k in missing_h3] if missing_h3 else verdicts["KC3"]["missing"],
            "Narrow beats Coarse by >= +3.0 pp AND Ultra-Thin collapses back below Narrow",
        )
    else:
        c_n_vs_c = contrasts_q15.get("falsify_narrow_vs_coarse")
        c_n_vs_u = contrasts_q15.get("falsify_narrow_vs_ultrathin")
        n_vs_c_id = _aligned_contrast(q15["falsify_only"], q15["falsify_coarse"], "z3_id_pass1", c_n_vs_c)
        n_vs_c_ood = _aligned_contrast(q15["falsify_only"], q15["falsify_coarse"], "z3_ood_pass32", c_n_vs_c)
        n_vs_u_id = _aligned_contrast(q15["falsify_only"], q15["falsify_ultrathin"], "z3_id_pass1", c_n_vs_u)
        n_vs_u_ood = _aligned_contrast(q15["falsify_only"], q15["falsify_ultrathin"], "z3_ood_pass32", c_n_vs_u)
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
            "pending": False,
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
    missing_h4 = [
        k for k in ("base", "falsify_sft", "falsify_only")
        if k not in q15 or not _has_metrics(q15.get(k), "z3_id_pass1", "z3_id_pass32", "z3_ood_pass1", "z3_ood_pass32")
    ]
    if missing_h4:
        verdicts["H4"] = _pending_verdict(
            "H4",
            [f"qwen15b.{k}" for k in missing_h4],
            "Falsify-SFT synthesis drops <= -10 pp vs base while RLVR preserves support; real-Python OOD transfer",
        )
    else:
        sft_d_id_p1 = _aligned_vs_base(q15["falsify_sft"], q15["base"], "z3_id_pass1")
        sft_d_id_p32 = _aligned_vs_base(q15["falsify_sft"], q15["base"], "z3_id_pass32")
        sft_d_ood_p1 = _aligned_vs_base(q15["falsify_sft"], q15["base"], "z3_ood_pass1")
        sft_d_ood_p32 = _aligned_vs_base(q15["falsify_sft"], q15["base"], "z3_ood_pass32")
        worst_sft_drop = min(sft_d_id_p1, sft_d_id_p32, sft_d_ood_p1, sft_d_ood_p32)

        rl_d_id_p1 = _aligned_vs_base(q15["falsify_only"], q15["base"], "z3_id_pass1")
        rl_d_ood_p32 = _aligned_vs_base(q15["falsify_only"], q15["base"], "z3_ood_pass32")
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
        b_pub = q15["base"].get("public_ood", {})
        if "popperian_dual" in q15:
            pd_pub = q15["popperian_dual"].get("public_ood", {})
            for pk in ("humaneval_plus_p1", "mbpp_plus_p1", "cruxeval_i", "cruxeval_o"):
                if pk in pd_pub and pk in b_pub:
                    pub_ood_deltas_pp[pk] = round((float(pd_pub[pk]["mean"]) - float(b_pub[pk]["mean"])) * 100.0, 2)
            if pub_ood_deltas_pp:
                pub_ood_ok = float(np.mean(list(pub_ood_deltas_pp.values()))) > 0.0

        pending_sub: list[str] = []
        if pyrefute_ok is None:
            pending_sub.append("qwen15b.pyrefute_dual_vs_forward")
        if pub_ood_ok is None:
            if not b_pub:
                pending_sub.append("qwen15b.base.public_ood")
            else:
                pending_sub.append("qwen15b.popperian_dual.public_ood")

        real_python_checks = [c for c in (pyrefute_ok, pub_ood_ok) if c is not None]
        if sft_trap_confirmed and real_python_checks and all(real_python_checks):
            h4_status = "SUPPORTED"
        elif (not sft_trap_confirmed) and (not real_python_checks or not any(real_python_checks)):
            h4_status = "REFUTED"
        else:
            h4_status = "PARTIAL"

        pr_txt = f"{pyrefute_delta_pp:+.2f} pp" if pyrefute_delta_pp is not None else "pending"
        pub_labels = {
            "humaneval_plus_p1": "HE+",
            "mbpp_plus_p1": "MBPP+",
            "cruxeval_i": "CRUX-I",
            "cruxeval_o": "CRUX-O",
        }
        pub_txt = (
            ", ".join(f"{pub_labels.get(k, k)} {v:+.1f}pp" for k, v in pub_ood_deltas_pp.items())
            if pub_ood_deltas_pp
            else "pending"
        )
        verdicts["H4"] = {
            "id": "H4",
            "status": h4_status,
            "pending": False,
            "missing": pending_sub,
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
                f"PyRefute Δ={pr_txt}, Public OOD: {pub_txt}"
            ),
        }

    # ------------------------------------------------------------------
    # KC6: Cross-Family Generality Gate (SmolLM3-3B directional replication)
    # ------------------------------------------------------------------
    missing_kc6 = [
        f"smollm3_3b.{k}"
        for k in ("base", "forward_only", "falsify_only", "popperian_dual")
        if k not in smol
        or not _has_metrics(smol.get(k), "z3_id_pass1", "z3_ood_pass32")
        or (k in ("base", "forward_only") and not _has_metrics(smol.get(k), "z3_ref_narrow_pass1"))
    ]
    if verdicts["H1"]["status"] == "PENDING_MANIFEST" and verdicts["H2"]["status"] == "PENDING_MANIFEST":
        missing_kc6.append("qwen15b.H1_or_H2")

    if missing_kc6:
        verdicts["KC6"] = _pending_verdict(
            "KC6",
            missing_kc6,
            "H1/H2 replicate directionally on HuggingFaceTB/SmolLM3-3B (/no_think)",
        )
    else:
        smol_ref_to_syn = max(
            _aligned_vs_base(smol["falsify_only"], smol["base"], "z3_id_pass1"),
            _aligned_vs_base(smol["falsify_only"], smol["base"], "z3_ood_pass32"),
        )
        smol_syn_to_ref = _aligned_vs_base(smol["forward_only"], smol["base"], "z3_ref_narrow_pass1")
        smol_h1_dir = (smol_ref_to_syn > 0.0) and (smol_ref_to_syn > smol_syn_to_ref)

        smol_dual_minus_fwd = _aligned_contrast(
            smol["popperian_dual"], smol["forward_only"], "z3_ood_pass32", contrasts_smol.get("dual_vs_forward")
        )
        smol_dual_minus_base = _aligned_vs_base(smol["popperian_dual"], smol["base"], "z3_ood_pass32")
        smol_h2_dir = (smol_dual_minus_fwd > 0.0) and (smol_dual_minus_base > 0.0)

        q15_h1_held = verdicts["H1"]["status"] in ("SUPPORTED", "PARTIAL")
        q15_h2_held = verdicts["H2"]["status"] in ("SUPPORTED", "PARTIAL")
        kc6_triggered = (q15_h1_held and not smol_h1_dir) or (q15_h2_held and not smol_h2_dir)

        verdicts["KC6"] = {
            "id": "KC6",
            "status": "TRIGGERED" if kc6_triggered else "SURVIVED",
            "pending": False,
            "missing": [],
            "criteria": "Directional H1/H2 replication on SmolLM3-3B (/no_think); else narrow claims to Qwen family",
            "checks": {
                "smollm3_h1_directional": smol_h1_dir,
                "smollm3_h2_directional": smol_h2_dir,
            },
            "observed": {
                "smollm3_ref_to_syn_pp": round(smol_ref_to_syn * 100.0, 2),
                "smollm3_syn_to_ref_pp": round(smol_syn_to_ref * 100.0, 2),
                "smollm3_dual_minus_fwd_ood_pass32_pp": round(smol_dual_minus_fwd * 100.0, 2),
                "smollm3_dual_minus_base_ood_pass32_pp": round(smol_dual_minus_base * 100.0, 2),
            },
            "summary": (
                f"KC6 {'TRIGGERED (narrow to Qwen family)' if kc6_triggered else 'SURVIVED'}: "
                f"SmolLM3 H1_dir={smol_h1_dir}, H2_dir={smol_h2_dir}"
            ),
        }

    return verdicts


def analyze_manifests(
    manifests: dict[str, dict[str, Any]],
    *,
    verified_manifests_count: int | None = None,
    sha256_failures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate verified manifests into summary statistics, P0-G5 envelopes, and H1-H4/KC1-KC6 verdicts."""
    audit_failures: list[dict[str, Any]] = list(sha256_failures or [])
    if verified_manifests_count is None:
        v_count = 0
        for rid, m in manifests.items():
            sha_ok, claimed, computed = verify_manifest_sha256(m)
            if sha_ok:
                v_count += 1
            elif claimed is not None:
                audit_failures.append(
                    {
                        "file": f"{rid}.json",
                        "run_id": rid,
                        "reason": "sha256_mismatch",
                        "expected": claimed,
                        "computed": computed,
                    }
                )
        verified_manifests_count = v_count

    base_q15 = manifests.get("base_qwen15b")
    base_smol = manifests.get("base_smollm3_3b")
    base_q34 = manifests.get("base_qwen3_4b")
    phase0_manifest = manifests.get("phase0_calibration_pilot") or manifests.get("phase0_calibration") or {}

    total_cu = round(float(sum(float(m.get("cu_spent", 0.0)) for m in manifests.values())), 4)

    agg: dict[str, Any] = {
        "n_manifests": len(manifests),
        "verified_manifests_count": int(verified_manifests_count),
        "sha256_failures": audit_failures,
        "campaign_progress": {
            "loaded_runs": len(manifests),
            "expected_full_runs": EXPECTED_FULL_CAMPAIGN_RUNS,
            "is_full_campaign": len(manifests) >= EXPECTED_FULL_CAMPAIGN_RUNS and len(audit_failures) == 0,
            "total_cu_spent": total_cu,
        },
        "phase0": phase0_manifest.get("metrics", {}) if isinstance(phase0_manifest, dict) else {},
        "qwen15b": {},
        "smollm3_3b": {},
        "qwen3_4b": {},
        "arm_contrasts_qwen15b": {},
        "arm_contrasts_smollm3_3b": {},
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

    # All 9 key paired arm-vs-arm stratified bootstrap contrasts on Qwen2.5-Coder-1.5B
    contrast_pairs = (
        ("dual_vs_forward", "popperian_dual", "forward_only"),
        ("dual_vs_nopo", "popperian_dual", "nopo"),
        ("dual_vs_syn_exec", "popperian_dual", "syn_exec"),
        ("falsify_vs_forward", "falsify_only", "forward_only"),
        ("falsify_vs_exec", "falsify_only", "exec_only"),
        ("falsify_vs_sft", "falsify_only", "falsify_sft"),
        ("falsify_narrow_vs_coarse", "falsify_only", "falsify_coarse"),
        ("falsify_narrow_vs_ultrathin", "falsify_only", "falsify_ultrathin"),
        ("pyrefute_dual_vs_forward", "pyrefute_dual", "pyrefute_forward"),
    )
    for cname, arm_a, arm_b in contrast_pairs:
        if arm_a in q15_runs and arm_b in q15_runs:
            c_block: dict[str, Any] = {}
            metric_specs = [
                ("z3_id_pass1", "z3_id_syn_counts", 32, 1, True),
                ("z3_id_pass4", "z3_id_syn_counts", 32, 4, True),
                ("z3_id_pass16", "z3_id_syn_counts", 32, 16, True),
                ("z3_id_pass32", "z3_id_syn_counts", 32, 32, True),
                ("z3_ood_pass1", "z3_ood_syn_counts", 32, 1, True),
                ("z3_ood_pass4", "z3_ood_syn_counts", 32, 4, True),
                ("z3_ood_pass16", "z3_ood_syn_counts", 32, 16, True),
                ("z3_ood_pass32", "z3_ood_syn_counts", 32, 32, True),
                ("z3_ref_narrow_pass1", "z3_id_ref_narrow_counts", 16, 1, False),
                ("z3_ref_narrow_pass8", "z3_id_ref_narrow_counts", 16, 8, False),
                ("pyrefute_p1", "pyrefute_test_syn_counts", 4, 1, False),
                ("pyrefute_p4", "pyrefute_test_syn_counts", 4, 4, False),
                ("humaneval_plus_p1", "humaneval_plus_counts", 8, 1, False),
                ("mbpp_plus_p1", "mbpp_plus_counts", 8, 1, False),
                ("cruxeval_i", "cruxeval_i_hits", 1, 1, False),
                ("cruxeval_o", "cruxeval_o_hits", 1, 1, False),
            ]
            for mname, okey, n_def, k_val, use_strat in metric_specs:
                res = _paired_arm_contrast(
                    q15_runs[arm_a], q15_runs[arm_b], okey, n_def, k_val, stratified_5=use_strat
                )
                if res is not None:
                    c_block[mname] = res
            if c_block:
                agg["arm_contrasts_qwen15b"][cname] = c_block

    smol_runs: dict[str, list[dict[str, Any]]] = {}
    if base_smol:
        agg["smollm3_3b"]["base"] = _summarize_arm([base_smol], None)
        smol_runs["base"] = [base_smol]
    for arm in ("forward_only", "falsify_only", "popperian_dual", "nopo", "syn_exec", "falsify_sft"):
        runs = _group_runs(manifests, f"b3_smollm3_{arm}_")
        if runs:
            smol_runs[arm] = runs
            agg["smollm3_3b"][arm] = _summarize_arm(runs, base_smol)

    for cname, arm_a, arm_b in (
        ("dual_vs_forward", "popperian_dual", "forward_only"),
        ("dual_vs_nopo", "popperian_dual", "nopo"),
        ("dual_vs_syn_exec", "popperian_dual", "syn_exec"),
        ("falsify_vs_forward", "falsify_only", "forward_only"),
        ("falsify_vs_sft", "falsify_only", "falsify_sft"),
    ):
        if arm_a in smol_runs and arm_b in smol_runs:
            c_block = {}
            for mname, okey, k_val in (
                ("z3_id_pass1", "z3_id_syn_counts", 1),
                ("z3_id_pass32", "z3_id_syn_counts", 32),
                ("z3_ood_pass1", "z3_ood_syn_counts", 1),
                ("z3_ood_pass32", "z3_ood_syn_counts", 32),
            ):
                res = _paired_arm_contrast(smol_runs[arm_a], smol_runs[arm_b], okey, 32, k_val)
                if res is not None:
                    c_block[mname] = res
            if c_block:
                agg["arm_contrasts_smollm3_3b"][cname] = c_block

    if base_q34:
        agg["qwen3_4b"]["base"] = _summarize_arm([base_q34], None)
    for arm in ("forward_only", "popperian_dual"):
        runs = _group_runs(manifests, f"b4_qwen3_4b_{arm}_")
        if runs:
            agg["qwen3_4b"][arm] = _summarize_arm(runs, base_q34)

    # P0-G5 Trajectory Envelope Pareto checks on primary 1.5B against ALL THREE baselines:
    # forward_only, nopo, AND syn_exec for BOTH popperian_dual AND falsify_only (ID + OOD)!
    required_baselines = ("forward_only", "nopo", "syn_exec")
    envelopes_q15 = _compute_p0_g5_envelopes(
        agg["qwen15b"], required_baselines, candidate_arm="popperian_dual"
    )
    agg["hypothesis_checks"]["p0_g5_envelopes"] = envelopes_q15

    envelopes_q15_fals = _compute_p0_g5_envelopes(
        agg["qwen15b"], required_baselines, candidate_arm="falsify_only"
    )
    if envelopes_q15_fals:
        agg["hypothesis_checks"]["p0_g5_envelopes_falsify_only"] = envelopes_q15_fals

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

    verdicts = _compute_preregistered_verdicts(agg, q15_runs)
    agg["verdicts"] = verdicts
    agg["hypothesis_checks"]["verdicts"] = verdicts
    return agg


# ---------------------------------------------------------------------------
# Strictly GFM-Valid Markdown Summary Table Rendering
# ---------------------------------------------------------------------------


def _md_cell(val: Any) -> str:
    """Escape pipes and strip newlines so every Markdown table cell is strictly GFM-valid."""
    s = str(val).replace("\r\n", " ").replace("\n", " ").replace("|", r"\|").strip()
    return s if s else "—"


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], alignments: Sequence[str] | None = None) -> str:
    """Build a strictly valid GFM Markdown table with matching column counts."""
    n_cols = len(headers)
    if alignments is None:
        alignments = ["left"] * n_cols
    sep_map = {"left": "---", "right": "---:", "center": ":---:"}
    lines = [
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "| " + " | ".join(sep_map.get(a, "---") for a in alignments) + " |",
    ]
    for row in rows:
        padded = list(row[:n_cols]) + ["—"] * max(0, n_cols - len(row))
        lines.append("| " + " | ".join(_md_cell(c) for c in padded) + " |")
    return "\n".join(lines)


def _fmt_pct_msd(entry: dict[str, Any] | None, *, missing: str = "PENDING") -> str:
    if not entry or "mean" not in entry:
        return missing
    mean_v = _finite_float(entry.get("mean"))
    if mean_v is None:
        return "—"
    sd_v = _finite_float(entry.get("sd")) or 0.0
    mean_p = mean_v * 100.0
    sd_p = sd_v * 100.0
    if int(entry.get("n_seeds", 1)) > 1:
        return f"{mean_p:.1f} ± {sd_p:.1f}"
    return f"{mean_p:.1f}"


def _fmt_num_msd(entry: dict[str, Any] | None, decimals: int = 4, *, missing: str = "PENDING") -> str:
    if not entry or "mean" not in entry:
        return missing
    m = _finite_float(entry.get("mean"))
    if m is None:
        return "—"
    sd = _finite_float(entry.get("sd")) or 0.0
    if int(entry.get("n_seeds", 1)) > 1:
        return f"{m:.{decimals}f} ± {sd:.{decimals}f}"
    return f"{m:.{decimals}f}"


def _fmt_pval(p: float | None) -> str:
    pv = _finite_float(p)
    if pv is None:
        return "—"
    if pv < 1e-4:
        return "<0.0001"
    return f"{pv:.4f}"


def _fmt_pp(val: float | None) -> str:
    fv = _finite_float(val)
    if fv is None:
        return "—"
    return f"{fv * 100.0:+.2f}"


def render_summary_tables_md(agg: dict[str, Any]) -> str:
    """Render clean, strictly GFM-valid Markdown summary tables for all POPPER metrics & verdicts."""
    sections: list[str] = []
    prog = agg.get("campaign_progress", {})
    sha_fails = agg.get("sha256_failures", [])
    sections.append("# POPPER Aggregated Experimental Summary Tables\n")
    sections.append(
        f"- **Verified Manifests:** `{agg.get('verified_manifests_count', 0)}` / `{prog.get('expected_full_runs', 41)}` "
        f"(loaded: `{agg.get('n_manifests', 0)}`, SHA-256 failures: `{len(sha_fails)}`, "
        f"total CU spent: `{prog.get('total_cu_spent', 0.0):.2f}`)\n"
    )
    if sha_fails:
        fail_rows = [
            [f.get("file", "—"), f.get("run_id", "—"), f.get("reason", "—")]
            for f in sha_fails
        ]
        sections.append("## Manifest Integrity Warnings (SHA-256 / Schema Failures)\n")
        sections.append(_md_table(["File", "Run ID", "Failure Reason"], fail_rows) + "\n")

    # Table 1: Phase-0 Calibration Gates
    p0 = agg.get("phase0", {})
    p0_rows = [
        [
            "Blind-Spec Leakage (KC4)",
            "< 15.0%",
            f"{float(p0['blind_spec_leakage_rate']) * 100:.2f}%" if "blind_spec_leakage_rate" in p0 else "PENDING",
            "PASS" if p0.get("blind_spec_gate_passed") else ("FAIL" if "blind_spec_leakage_rate" in p0 else "PENDING"),
        ],
        [
            "Z3 Fallback Rate (P0-G6)",
            "< 2.0%",
            f"{float(p0['z3_fallback_rate']) * 100:.2f}%" if "z3_fallback_rate" in p0 else "PENDING",
            "PASS" if p0.get("z3_fallback_gate_passed") else ("FAIL" if "z3_fallback_rate" in p0 else "PENDING"),
        ],
        [
            "Completion Truncation @512",
            "< 5.0%",
            f"{float(p0['truncation_rate_512']) * 100:.2f}%" if "truncation_rate_512" in p0 else "PENDING",
            "PASS" if p0.get("truncation_gate_passed") else ("FAIL" if "truncation_rate_512" in p0 else "PENDING"),
        ],
        [
            "SmolLM3-3B /no_think Lock (P1-G6)",
            "Static date + /no_think",
            str(p0.get("smollm3_no_think_zero_drift_ok", "PENDING")),
            "PASS" if p0.get("smollm3_no_think_zero_drift_ok") else ("FAIL" if "smollm3_no_think_zero_drift_ok" in p0 else "PENDING"),
        ],
    ]
    sections.append("## Table 1: Phase-0 Pre-Training Verification Gates\n")
    sections.append(_md_table(["Gate", "Requirement", "Observed", "Status"], p0_rows, ["left", "left", "right", "center"]) + "\n")

    # Table 2: Primary Qwen2.5-Coder-1.5B-Instruct Full-FT Matrix
    q15 = agg.get("qwen15b", {})
    arm_order = [
        ("base", "Base pi_0"),
        ("forward_only", "Forward-Only (Dr.GRPO)"),
        ("falsify_only", "Falsify-Only (Narrow)"),
        ("popperian_dual", "Popperian-Dual (Syn+Ref)"),
        ("nopo", "NOPO (2611.17287)"),
        ("syn_exec", "Syn+Exec (Joint Control)"),
        ("exec_only", "Exec-Only (Joint S+P)"),
        ("falsify_coarse", "Falsify-Coarse [0.15,0.40]"),
        ("falsify_ultrathin", "Falsify-UltraThin (<0.002)"),
        ("falsify_sft", "Falsify-SFT (Imitation)"),
        ("spurious_reward", "Spurious-Reward (2506.10947)"),
        ("pyrefute_forward", "PyRefute Forward-Only"),
        ("pyrefute_dual", "PyRefute Popperian-Dual"),
    ]
    t2_rows = []
    for akey, albl in arm_order:
        a = q15.get(akey)
        if not a:
            t2_rows.append([albl, "0", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING"])
            continue
        ref_n = f"{_fmt_pct_msd(a.get('z3_ref_narrow_pass1'), missing='—')} / {_fmt_pct_msd(a.get('z3_ref_narrow_pass8'), missing='—')}"
        ref_c = (
            f"{_fmt_pct_msd(a.get('z3_ref_coarse_pass1'), missing='—')} / {_fmt_pct_msd(a.get('z3_ref_coarse_pass8'), missing='—')}"
            if "z3_ref_coarse_pass1" in a
            else "—"
        )
        ref_u = (
            f"{_fmt_pct_msd(a.get('z3_ref_ultrathin_pass1'), missing='—')} / {_fmt_pct_msd(a.get('z3_ref_ultrathin_pass8'), missing='—')}"
            if "z3_ref_ultrathin_pass1" in a
            else "—"
        )
        fb_str = f"{_fmt_pct_msd(a.get('z3_fallback_rate'))}%" if "z3_fallback_rate" in a else "—"
        kl_str = _fmt_num_msd(a.get("kl_final"), 4, missing="—")
        t2_rows.append(
            [
                albl,
                str(a.get("n_seeds", 0)),
                _fmt_pct_msd(a.get("z3_id_pass1")),
                _fmt_pct_msd(a.get("z3_id_pass4")),
                _fmt_pct_msd(a.get("z3_id_pass16")),
                _fmt_pct_msd(a.get("z3_id_pass32")),
                _fmt_pct_msd(a.get("z3_ood_pass1")),
                _fmt_pct_msd(a.get("z3_ood_pass4")),
                _fmt_pct_msd(a.get("z3_ood_pass16")),
                _fmt_pct_msd(a.get("z3_ood_pass32")),
                ref_n,
                f"{ref_c}; {ref_u}" if (ref_c != "—" or ref_u != "—") else "—",
                _fmt_pct_msd(a.get("joint_exec_acc"), missing="—") if "joint_exec_acc" in a else "—",
                f"{kl_str} / {fb_str}",
            ]
        )
    sections.append("## Table 2: Primary Qwen2.5-Coder-1.5B-Instruct Full-FT Matrix (Z3Spec-1000, Mean ± SD %)\n")
    sections.append(
        _md_table(
            [
                "Arm",
                "Seeds",
                "ID p@1",
                "ID p@4",
                "ID p@16",
                "ID p@32",
                "OOD p@1",
                "OOD p@4",
                "OOD p@16",
                "OOD p@32",
                "Ref Narrow p@1/p@8",
                "Ref Coarse; Ultra p@1/p@8",
                "Joint T_exec",
                "KL_final / Z3 FB",
            ],
            t2_rows,
            ["left", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right"],
        )
        + "\n"
    )

    # Table 3: Paired Stratified Bootstrap Contrasts (10,000 Resamples)
    contrasts = agg.get("arm_contrasts_qwen15b", {})
    contrast_spec = [
        ("dual_vs_forward", "Popperian-Dual vs Forward-Only", ("z3_id_pass1", "z3_ood_pass1", "z3_ood_pass32")),
        ("dual_vs_nopo", "Popperian-Dual vs NOPO", ("z3_id_pass1", "z3_ood_pass1", "z3_ood_pass32")),
        ("dual_vs_syn_exec", "Popperian-Dual vs Syn+Exec", ("z3_id_pass1", "z3_ood_pass1", "z3_ood_pass32")),
        ("falsify_vs_forward", "Falsify-Only vs Forward-Only", ("z3_id_pass1", "z3_ood_pass32", "z3_ref_narrow_pass1")),
        ("falsify_vs_exec", "Falsify-Only vs Exec-Only", ("z3_id_pass1", "z3_ood_pass1", "z3_ood_pass32")),
        ("falsify_vs_sft", "Falsify-Only vs Falsify-SFT", ("z3_id_pass1", "z3_id_pass32", "z3_ood_pass32")),
        ("falsify_narrow_vs_coarse", "Falsify-Narrow vs Coarse", ("z3_id_pass1", "z3_ood_pass32")),
        ("falsify_narrow_vs_ultrathin", "Falsify-Narrow vs Ultra-Thin", ("z3_id_pass1", "z3_ood_pass32")),
        ("pyrefute_dual_vs_forward", "PyRefute Dual vs Forward", ("pyrefute_p1", "pyrefute_p4", "z3_ood_pass32")),
    ]
    t3_rows = []
    for ckey, clbl, metrics_list in contrast_spec:
        cdict = contrasts.get(ckey)
        if not cdict:
            t3_rows.append([clbl, "—", "PENDING", "PENDING", "PENDING", "PENDING", "0"])
            continue
        added = False
        for mname in metrics_list:
            entry = cdict.get(mname)
            if not entry:
                continue
            added = True
            ci_str = f"[{entry['ci_low'] * 100:+.2f}, {entry['ci_high'] * 100:+.2f}]"
            t3_rows.append(
                [
                    clbl,
                    mname,
                    f"{entry['diff'] * 100:+.2f}",
                    ci_str,
                    _fmt_pval(entry.get("p_value_one_sided_gt")),
                    _fmt_pval(entry.get("p_value_two_sided", entry.get("p_value_perm"))),
                    str(entry.get("n_items", 0)),
                ]
            )
        if not added:
            t3_rows.append([clbl, "—", "PENDING", "PENDING", "PENDING", "PENDING", "0"])
    sections.append("## Table 3: Paired Stratified Bootstrap Arm Contrasts (10,000 Resamples, Qwen2.5-Coder-1.5B)\n")
    sections.append(
        _md_table(
            ["Contrast (A - B)", "Metric", "Delta (pp)", "95% CI (pp)", "p (1-sided A>B)", "p (2-sided)", "N items"],
            t3_rows,
            ["left", "left", "right", "right", "right", "right", "right"],
        )
        + "\n"
    )

    # Table 4: arXiv:2610.39295 NFL Frontier Diagnostics
    t4_rows = []
    for split_lbl, diag_key in (("OOD", "nfl_diagnostic_ood"), ("ID", "nfl_diagnostic_id")):
        for akey, albl in (
            ("forward_only", "Forward-Only"),
            ("falsify_only", "Falsify-Only"),
            ("popperian_dual", "Popperian-Dual"),
            ("nopo", "NOPO"),
            ("syn_exec", "Syn+Exec"),
            ("exec_only", "Exec-Only"),
            ("falsify_sft", "Falsify-SFT"),
        ):
            diag = (q15.get(akey) or {}).get(diag_key)
            if not diag:
                continue
            r_nfl = diag.get("R_NFL", diag.get("pass32_price_per_pass1"))
            t4_rows.append(
                [
                    split_lbl,
                    albl,
                    _fmt_pp(diag.get("Delta_p1")),
                    _fmt_pp(diag.get("Delta_p32")),
                    f"{float(diag.get('NGR', 0.0)):+.3f}",
                    f"{float(r_nfl):+.3f}" if r_nfl is not None else "—",
                    f"{float(diag.get('rho_0', diag.get('order_preserving_spearman_r', 0.0))):+.3f}",
                    str(diag.get("sign_variation_bound", "—")),
                    str(diag.get("first_crossover_k")) if diag.get("first_crossover_k") is not None else "None",
                    "YES" if diag.get("breaks_nfl_frontier") else "NO",
                ]
            )
    if not t4_rows:
        t4_rows.append(["OOD", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "—", "—", "PENDING"])
    sections.append("## Table 4: arXiv:2610.39295 NFL Frontier Diagnostics (Qwen2.5-Coder-1.5B)\n")
    sections.append(
        _md_table(
            ["Split", "Arm", "Delta_p1 (pp)", "Delta_p32 (pp)", "NGR", "R_NFL", "rho_0", "V(Delta p)", "k*", "Breaks NFL"],
            t4_rows,
            ["center", "left", "right", "right", "right", "right", "right", "right", "right", "center"],
        )
        + "\n"
    )

    # Table 5: P0-G5 3-Baseline Trajectory Envelope Pareto Checks
    hc = agg.get("hypothesis_checks", {})
    t5_rows = []
    for cand_lbl, env_key in (
        ("Popperian-Dual", "p0_g5_envelopes"),
        ("Falsify-Only", "p0_g5_envelopes_falsify_only"),
    ):
        env_map = hc.get(env_key, {})
        for bkey in ("forward_only", "nopo", "syn_exec"):
            if bkey not in env_map:
                if cand_lbl == "Popperian-Dual":
                    t5_rows.append([cand_lbl, bkey, "OOD", "PENDING", "PENDING", "PENDING", "PENDING"])
                continue
            for spl_lbl, spl_k in (("OOD", "ood"), ("ID", "id")):
                e = env_map[bkey][spl_k]
                t5_rows.append(
                    [
                        cand_lbl,
                        bkey,
                        spl_lbl,
                        _fmt_pp(e.get("margin_over_envelope_pass32")),
                        _fmt_pp(e.get("step50_margin_pass32")),
                        _fmt_pp(e.get("kl_matched_margin_pass32")),
                        "PASS" if e.get("passes_h2_envelope_gate") else ("PARETO" if e.get("strict_envelope_pareto_dominates") else "FAIL"),
                    ]
                )
    sections.append("## Table 5: P0-G5 3-Baseline KL-vs-pass@k Trajectory Envelope Checks\n")
    sections.append(
        _md_table(
            ["Candidate", "Baseline", "Split", "Env Margin p@32 (pp)", "Step-50 Margin (pp)", "KL-Matched Margin (pp)", "Gate"],
            t5_rows,
            ["left", "left", "center", "right", "right", "right", "center"],
        )
        + "\n"
    )

    # Table 6: Cross-Family & Public OOD Transfer
    t6_rows = []
    for fam_key, fam_lbl, fam_arms in (
        ("qwen15b", "Qwen2.5-Coder-1.5B", ("base", "forward_only", "falsify_only", "popperian_dual", "syn_exec", "pyrefute_forward", "pyrefute_dual")),
        ("smollm3_3b", "SmolLM3-3B (/no_think)", ("base", "forward_only", "falsify_only", "popperian_dual", "nopo", "syn_exec", "falsify_sft")),
        ("qwen3_4b", "Qwen3-4B (/no_think)", ("base", "forward_only", "popperian_dual")),
    ):
        fdict = agg.get(fam_key, {})
        for akey in fam_arms:
            a = fdict.get(akey)
            if not a:
                continue
            po = a.get("public_ood", {})
            he_str = (
                f"{_fmt_pct_msd(po.get('humaneval_plus_p1'), missing='—')} / {_fmt_pct_msd(po.get('humaneval_plus_p8'), missing='—')}"
                if "humaneval_plus_p1" in po
                else "—"
            )
            mb_str = (
                f"{_fmt_pct_msd(po.get('mbpp_plus_p1'), missing='—')} / {_fmt_pct_msd(po.get('mbpp_plus_p8'), missing='—')}"
                if "mbpp_plus_p1" in po
                else "—"
            )
            pr_str = _fmt_pct_msd(po.get("pyrefute_p1")) if "pyrefute_p1" in po else "—"
            ci_str = _fmt_pct_msd(po.get("cruxeval_i")) if "cruxeval_i" in po else "—"
            co_str = _fmt_pct_msd(po.get("cruxeval_o")) if "cruxeval_o" in po else "—"
            t6_rows.append(
                [
                    fam_lbl,
                    akey,
                    _fmt_pct_msd(a.get("z3_id_pass1")),
                    _fmt_pct_msd(a.get("z3_ood_pass32")),
                    pr_str,
                    he_str,
                    mb_str,
                    ci_str,
                    co_str,
                ]
            )
    if not t6_rows:
        t6_rows.append(["PENDING", "—", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING"])
    sections.append("## Table 6: Cross-Family Replication & Real-Python Public OOD Transfer (%)\n")
    sections.append(
        _md_table(
            ["Model Family", "Arm", "Z3 ID p@1", "Z3 OOD p@32", "PyRefute p@1", "HE+ p@1/p@8", "MBPP+ p@1/p@8", "CRUX-I", "CRUX-O"],
            t6_rows,
            ["left", "left", "right", "right", "right", "right", "right", "right", "right"],
        )
        + "\n"
    )

    # Table 7: Pre-Registered Verdict Ledger (H1-H4, KC1-KC6)
    verdicts = agg.get("verdicts", {})
    t7_rows = []
    for vid in ("H1", "H2", "H3", "H4", "KC1", "KC2", "KC3", "KC4", "KC5", "KC6"):
        v = verdicts.get(vid, {})
        t7_rows.append(
            [
                vid,
                v.get("status", "PENDING_MANIFEST"),
                v.get("criteria", "—"),
                v.get("summary", "—"),
            ]
        )
    sections.append("## Table 7: Pre-Registered Hypothesis (H1–H4) & Kill-Criterion (KC1–KC6) Verdict Ledger\n")
    sections.append(
        _md_table(["ID", "Verdict", "Pre-Registered Criterion", "Observed Evidence"], t7_rows, ["center", "center", "left", "left"])
        + "\n"
    )

    return "\n".join(sections)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate SHA-256 verified POPPER manifests into JSON statistics and GFM Markdown tables."
    )
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=MANIFEST_DIR,
        help=f"Directory containing committed *.json run manifests (default: {MANIFEST_DIR})",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help=f"Output path for aggregated JSON summary (default: {DEFAULT_OUT_JSON})",
    )
    parser.add_argument(
        "--out-tables",
        type=Path,
        default=DEFAULT_OUT_TABLES,
        help=f"Output path for GFM-valid Markdown summary tables (default: {DEFAULT_OUT_TABLES})",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    manifests_dir = args.manifests_dir.resolve()
    out_json = args.out_json.resolve()
    out_tables = args.out_tables.resolve()

    skip_names = {out_json.name} if out_json.parent == manifests_dir else set()
    manifests, verified_count, sha_failures = _load_manifests_with_audit(
        manifests_dir, skip_filenames=skip_names
    )
    agg = analyze_manifests(
        manifests,
        verified_manifests_count=verified_count,
        sha256_failures=sha_failures,
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(agg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    md_text = render_summary_tables_md(agg)
    out_tables.parent.mkdir(parents=True, exist_ok=True)
    out_tables.write_text(md_text, encoding="utf-8")

    print(
        f"[analyze] Wrote {out_json} and {out_tables} "
        f"(verified={verified_count}, sha256_failures={len(sha_failures)})."
    )
    for vid in ("H1", "H2", "H3", "H4", "KC1", "KC2", "KC3", "KC4", "KC5", "KC6"):
        v = agg["verdicts"].get(vid, {})
        print(f"  {vid}: {v.get('status', 'UNKNOWN')} — {v.get('summary', '')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
