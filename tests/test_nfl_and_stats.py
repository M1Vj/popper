"""Suite 5: Unbiased pass@k, arXiv:2610.39295 NFL diagnostic, P0-G5 envelope check, bootstrap & manifest."""

from __future__ import annotations

import numpy as np
import pytest

from popper.analysis.manifest import check_manifest_privacy, validate_manifest
from popper.eval.nfl_diagnostic import (
    compute_nfl_diagnostic,
    pass_at_k,
    trajectory_envelope_pareto_check,
)
from popper.eval.stats import mcnemar_exact_test, paired_bootstrap_diff


def test_unbiased_pass_at_k_exact_identities() -> None:
    assert pass_at_k(32, 0, 1) == 0.0
    assert pass_at_k(32, 32, 1) == 1.0
    assert pass_at_k(32, 1, 32) == 1.0
    assert pass_at_k(32, 16, 1) == pytest.approx(0.5)
    assert pass_at_k(4, 1, 2) == pytest.approx(0.5)


def test_nfl_2610_39295_crossover_vs_escape_diagnostic() -> None:
    """Verify NFL diagnostic detects single-crossover price on forward tilt AND detects escape."""
    # 20 prompts: 6 unsolved hard (c=0), 6 boundary hard (c=2/32), 8 easy (c=16/32)
    base_c = [0] * 6 + [2] * 6 + [16] * 8
    # Forward-tilt RLVR: boosts easy to 30/32 (+pass@1), crushes boundary hard to 0/32 (-pass@32!)
    fwd_c = [0] * 6 + [0] * 6 + [30] * 8
    rep_fwd = compute_nfl_diagnostic(base_c, fwd_c, n_samples=32)
    assert rep_fwd.delta_pass_at_k[1] > 0.10
    assert rep_fwd.delta_pass_at_k[32] < -0.20
    assert rep_fwd.first_crossover_k is not None
    assert rep_fwd.sign_variation_bound >= 1
    assert rep_fwd.order_preserving_spearman_r > 0.5
    assert rep_fwd.pass32_price_per_pass1 is not None and rep_fwd.pass32_price_per_pass1 > 0
    assert not rep_fwd.breaks_nfl_frontier

    # Popperian Dual-Orientation escape: lifts easy (28/32), boundary hard (5/32), AND unlocks 4/6 unsolved hard!
    dual_c = [0, 0, 3, 3, 4, 4] + [5] * 6 + [28] * 8
    rep_dual = compute_nfl_diagnostic(base_c, dual_c, n_samples=32)
    assert rep_dual.delta_pass_at_k[1] > 0.15
    assert rep_dual.delta_pass_at_k[32] > 0.10
    assert rep_dual.first_crossover_k is None
    assert rep_dual.breaks_nfl_frontier


def test_p0_g5_trajectory_envelope_catches_early_stopping_confound() -> None:
    """P0-G5: Early-stopped Forward @ step 50 must NOT be falsely credited as beating NFL envelope."""
    fwd_traj = [
        {"step": 0, "pass1": 0.40, "pass32": 0.80, "kl": 0.00},
        {"step": 20, "pass1": 0.46, "pass32": 0.79, "kl": 0.04},
        {"step": 50, "pass1": 0.52, "pass32": 0.77, "kl": 0.10},
        {"step": 100, "pass1": 0.58, "pass32": 0.71, "kl": 0.25},
    ]
    # A fake "Dual" that simply stops at step-50 trade-off fails the envelope check!
    early_stop_fake = {"step": 100, "pass1": 0.52, "pass32": 0.775, "kl": 0.10}
    res_fake = trajectory_envelope_pareto_check(early_stop_fake, fwd_traj, required_pass32_margin=0.03)
    assert not res_fake["passes_h2_envelope_gate"]

    # A genuine Pareto-escaping Dual (+6pp over matched step-50 AND high pass@1) passes!
    genuine_dual = {"step": 100, "pass1": 0.57, "pass32": 0.84, "kl": 0.12}
    res_real = trajectory_envelope_pareto_check(genuine_dual, fwd_traj, required_pass32_margin=0.03)
    assert res_real["passes_h2_envelope_gate"]
    assert res_real["step50_margin_pass32"] == pytest.approx(0.07)


def test_paired_bootstrap_mcnemar_and_manifest_privacy() -> None:
    rng = np.random.default_rng(123)
    b = rng.binomial(1, 0.4, size=200).astype(float)
    a = np.clip(b + rng.binomial(1, 0.25, size=200), 0, 1)
    strata = [f"fam_{i % 5}" for i in range(200)]
    ci = paired_bootstrap_diff(a, b, strata=strata, n_resamples=2000, seed=42)
    assert ci.diff > 0.08
    assert ci.ci_low > 0.0
    assert ci.p_value_perm < 0.01

    mc = mcnemar_exact_test(a.astype(int), b.astype(int))
    assert mc["net_gain_a_minus_b"] > 0 and mc["p_value"] < 0.01

    # Manifest schema + privacy gate
    bad_manifest = {
        "run_id": "r1",
        "git_sha": "abc123",
        "model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "arm": "popperian_dual",
        "seed": 42,
        "gpu_type": "A100",
        "cu_spent": 4.2,
        "metrics": {"note": "leak someone@gmail.com"},
        "per_item_outcomes": {},
    }
    errs = validate_manifest(bad_manifest)
    assert any("Privacy" in e for e in errs)
    assert check_manifest_privacy("clean manifest text") == []
