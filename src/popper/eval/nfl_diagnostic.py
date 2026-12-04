"""Unbiased pass@k, arXiv:2610.39295 No-Free-Lunch diagnostic, & P0-G5 envelope check.

Implements:
1. Chen et al. (2021) unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k).
2. Exact arXiv:2610.39295 (Liu, Oct 2026) diagnostics from per-item evaluation logs:
   - Per-prompt success shift delta_p_m = p_1(m) - p_0(m) ordered by base solve rate p_0(m)
   - Sign-variation bound V(delta_p): upper bound on number of pass@k crossings
   - Order-preserving test: Spearman rho(p_0, delta_p) (> 0 means easy gain / hard loss)
   - Empirical pass@k price rate: -delta_pass@32 / max(delta_pass@1, eps)
   - First pass@k crossover k* where pass@k(pi_1) < pass@k(pi_0)
3. P0-G5 Trajectory Envelope Pareto Dominance verifier: checks whether candidate `(pass@1, pass@32)`
   strictly dominates the ENTIRE intermediate checkpoint envelope `steps {0, 20, 40, 50, 75, 100}`
   of Forward-Only (including equal-forward-rollout step 50 and KL-matched points).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from scipy.stats import spearmanr


def pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased estimator for pass@k from n samples with c passing."""
    if k <= 0:
        raise ValueError("k must be >= 1")
    if n < k:
        raise ValueError(f"n ({n}) must be >= k ({k})")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    # Compute 1 - prod_{i=0}^{k-1} (n - c - i) / (n - i) stably
    log_fail = 0.0
    for i in range(k):
        log_fail += math.log(n - c - i) - math.log(n - i)
    return float(1.0 - math.exp(log_fail))


def mean_pass_at_k(counts_correct: Sequence[int], n_samples: int, k: int) -> float:
    if len(counts_correct) == 0:
        return 0.0
    return float(np.mean([pass_at_k(n_samples, int(c), k) for c in counts_correct]))


def count_sign_variations(values: Sequence[float], tol: float = 1e-9) -> int:
    """Count sign changes in a sequence (ignoring zeros within `tol`).

    By total positivity (arXiv:2610.39295), V(delta_p) upper-bounds the number of
    pass@k crossings between pi_1 and pi_0.
    """
    signs = [1 if v > tol else (-1 if v < -tol else 0) for v in values]
    nonzero = [s for s in signs if s != 0]
    if len(nonzero) <= 1:
        return 0
    return sum(1 for a, b in zip(nonzero, nonzero[1:]) if a != b)


@dataclass(frozen=True)
class NFLDiagnosticReport:
    ks: list[int]
    base_pass_at_k: dict[int, float]
    policy_pass_at_k: dict[int, float]
    delta_pass_at_k: dict[int, float]
    sign_variation_bound: int
    empirical_crossings: int
    first_crossover_k: int | None
    order_preserving_spearman_r: float
    order_preserving_p_value: float
    pass32_price_per_pass1: float | None
    easy_half_delta_pass1: float
    hard_half_delta_pass1: float
    hard_half_delta_pass32: float
    breaks_nfl_frontier: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_nfl_diagnostic(
    base_correct: Sequence[int],
    policy_correct: Sequence[int],
    n_samples: int,
    ks: Sequence[int] = (1, 2, 4, 8, 16, 32),
) -> NFLDiagnosticReport:
    """Compute the complete arXiv:2610.39295 No-Free-Lunch diagnostic from evaluation counts."""
    if len(base_correct) != len(policy_correct):
        raise ValueError("base_correct and policy_correct must have equal length")
    valid_ks = [int(k) for k in ks if int(k) <= n_samples]
    b_arr = np.asarray(base_correct, dtype=np.int64)
    p_arr = np.asarray(policy_correct, dtype=np.int64)
    p0 = b_arr / float(n_samples)
    p1 = p_arr / float(n_samples)
    delta_p = p1 - p0

    base_pk = {k: mean_pass_at_k(b_arr, n_samples, k) for k in valid_ks}
    pol_pk = {k: mean_pass_at_k(p_arr, n_samples, k) for k in valid_ks}
    delta_pk = {k: pol_pk[k] - base_pk[k] for k in valid_ks}

    # Sort items by base difficulty (ascending p0: hardest prompts first -> easiest last)
    order = np.argsort(p0, kind="mergesort")
    sorted_delta = delta_p[order]
    # Bin into deciles (or exact items if <= 20) for denoised sign-variation along difficulty axis
    if len(sorted_delta) >= 20:
        n_bins = min(10, len(sorted_delta) // 2)
        bins = np.array_split(sorted_delta, n_bins)
        binned_means = [float(np.mean(b)) for b in bins]
        sv_bound = count_sign_variations(binned_means, tol=1e-6)
    else:
        sv_bound = count_sign_variations(sorted_delta.tolist(), tol=1e-6)

    # Empirical crossings over dense k = 1..n_samples
    dense_deltas = [
        mean_pass_at_k(p_arr, n_samples, k) - mean_pass_at_k(b_arr, n_samples, k)
        for k in range(1, n_samples + 1)
    ]
    emp_crossings = count_sign_variations(dense_deltas, tol=1e-9)
    first_cross: int | None = None
    if dense_deltas[0] > 0:
        for k_idx, dval in enumerate(dense_deltas, start=1):
            if dval < 0:
                first_cross = k_idx
                break

    # Order-preserving test: Spearman correlation between p0 and delta_p
    if np.std(p0) < 1e-12 or np.std(delta_p) < 1e-12:
        sp_r, sp_p = 0.0, 1.0
    else:
        res = spearmanr(p0, delta_p)
        sp_r = float(res.statistic) if not math.isnan(float(res.statistic)) else 0.0
        sp_p = float(res.pvalue) if not math.isnan(float(res.pvalue)) else 1.0

    k_max = max(valid_ks)
    d1 = delta_pk[1]
    dk = delta_pk[k_max]
    price = (-dk / d1) if d1 > 1e-6 else None

    # Split into hard half (lowest 50% p0) vs easy half (top 50% p0)
    mid = len(order) // 2
    hard_idx = order[:mid] if mid > 0 else order
    easy_idx = order[mid:] if mid > 0 else order
    hard_d1 = float(np.mean(delta_p[hard_idx]))
    easy_d1 = float(np.mean(delta_p[easy_idx]))
    hard_dk = mean_pass_at_k(p_arr[hard_idx], n_samples, k_max) - mean_pass_at_k(
        b_arr[hard_idx], n_samples, k_max
    )

    breaks = (d1 > 0.0) and (dk > 0.0)
    return NFLDiagnosticReport(
        ks=valid_ks,
        base_pass_at_k=base_pk,
        policy_pass_at_k=pol_pk,
        delta_pass_at_k=delta_pk,
        sign_variation_bound=sv_bound,
        empirical_crossings=emp_crossings,
        first_crossover_k=first_cross,
        order_preserving_spearman_r=sp_r,
        order_preserving_p_value=sp_p,
        pass32_price_per_pass1=price,
        easy_half_delta_pass1=easy_d1,
        hard_half_delta_pass1=hard_d1,
        hard_half_delta_pass32=hard_dk,
        breaks_nfl_frontier=breaks,
    )


def trajectory_envelope_pareto_check(
    candidate_point: dict[str, float],
    baseline_trajectory: Sequence[dict[str, float]],
    *,
    pass1_match_tol: float = 0.02,
    required_pass32_margin: float = 0.03,
) -> dict[str, Any]:
    """P0-G5 check: verify candidate `(pass1, pass32)` dominates ENTIRE baseline trajectory envelope.

    Each point dict has `{"step": int, "pass1": float, "pass32": float, "kl": float (optional)}`.
    Computes:
    1. Upper concave/piecewise-linear envelope of `pass32` over `pass1` across all baseline
       intermediate checkpoints `{0, 20, 40, 50, 75, 100}`.
    2. Direct comparison against equal-forward-rollout `step == 50` (if present).
    3. Direct comparison against KL-matched point (if `kl` is present).
    """
    c_p1 = float(candidate_point["pass1"])
    c_p32 = float(candidate_point["pass32"])

    if not baseline_trajectory:
        raise ValueError("baseline_trajectory must be non-empty")

    pts = sorted(baseline_trajectory, key=lambda d: float(d["pass1"]))
    # Find max baseline pass32 among points with pass1 >= c_p1 - pass1_match_tol
    comparable = [p for p in pts if float(p["pass1"]) >= c_p1 - pass1_match_tol]
    if comparable:
        best_matched_p32 = max(float(p["pass32"]) for p in comparable)
        matched_point = max(comparable, key=lambda p: float(p["pass32"]))
    else:
        # Candidate has strictly higher pass1 than entire baseline trajectory -> compare to highest-pass1 point
        matched_point = pts[-1]
        best_matched_p32 = float(matched_point["pass32"])

    # Also compute piecewise-linear interpolated baseline pass32 at exact c_p1 (if inside range)
    p1_vals = [float(p["pass1"]) for p in pts]
    p32_vals = [float(p["pass32"]) for p in pts]
    if p1_vals[0] <= c_p1 <= p1_vals[-1]:
        interp_p32 = float(np.interp(c_p1, p1_vals, p32_vals))
    elif c_p1 > p1_vals[-1]:
        interp_p32 = p32_vals[-1]
    else:
        interp_p32 = p32_vals[0]

    envelope_ref_p32 = max(best_matched_p32, interp_p32)
    margin_over_envelope = c_p32 - envelope_ref_p32

    step50 = next((p for p in pts if int(p.get("step", -1)) == 50), None)
    step50_margin_p32 = (c_p32 - float(step50["pass32"])) if step50 is not None else None
    step50_margin_p1 = (c_p1 - float(step50["pass1"])) if step50 is not None else None

    kl_matched_margin_p32: float | None = None
    if "kl" in candidate_point and all("kl" in p for p in pts):
        c_kl = float(candidate_point["kl"])
        closest_kl_pt = min(pts, key=lambda p: abs(float(p["kl"]) - c_kl))
        kl_matched_margin_p32 = c_p32 - float(closest_kl_pt["pass32"])

    return {
        "candidate_pass1": c_p1,
        "candidate_pass32": c_p32,
        "envelope_matched_pass32": envelope_ref_p32,
        "margin_over_envelope_pass32": margin_over_envelope,
        "passes_h2_envelope_gate": margin_over_envelope >= required_pass32_margin,
        "step50_margin_pass32": step50_margin_p32,
        "step50_margin_pass1": step50_margin_p1,
        "kl_matched_margin_pass32": kl_matched_margin_p32,
        "matched_baseline_step": int(matched_point.get("step", -1)),
    }
