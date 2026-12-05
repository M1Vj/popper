"""Suite 5: Unbiased pass@k, arXiv:2610.39295 NFL diagnostic, P0-G5 envelope check, bootstrap & manifest."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from popper.analysis.manifest import check_manifest_privacy, validate_manifest
from popper.eval.nfl_diagnostic import (
    compute_nfl_diagnostic,
    pass_at_k,
    trajectory_envelope_pareto_check,
)
from popper.eval.runner import (
    build_mbpp_plus_prompt,
    grade_cruxeval_i,
    grade_cruxeval_o,
    grade_humaneval_plus,
    grade_mbpp_plus,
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
        "metrics": {"note": "leak someone" + "@" + "gmail.com"},
        "per_item_outcomes": {},
    }
    errs = validate_manifest(bad_manifest)
    assert any("Privacy" in e for e in errs)
    assert check_manifest_privacy("clean manifest text") == []


def test_grade_cruxeval_i_edge_cases() -> None:
    """Verify 0-arg, multi-arg parenthesized, nested tuple, int dict key, bytes, and strict type checks."""
    # 0-arg function
    code_zero = "def f():\n    return ['Russia', 'Kazakhstan']\n"
    assert grade_cruxeval_i(code_zero, "['Russia', 'Kazakhstan']", "<answer></answer>")
    assert grade_cruxeval_i(code_zero, "['Russia', 'Kazakhstan']", "<answer>()</answer>")
    assert not grade_cruxeval_i(code_zero, "['Russia', 'Kazakhstan']", "<answer>1</answer>")

    # Multi-arg: both parenthesized ('a', 'b') and bare 'a', 'b' must pass
    code_multi = "def f(a, b):\n    return a + '-' + b\n"
    assert grade_cruxeval_i(code_multi, "'foo-bar'", "<answer>('foo', 'bar')</answer>")
    assert grade_cruxeval_i(code_multi, "'foo-bar'", "<answer>'foo', 'bar'</answer>")
    assert not grade_cruxeval_i(code_multi, "'foo-bar'", "<answer>('bar', 'foo')</answer>")

    # Nested tuple return value (must preserve tuple vs list inside sandbox, no JSON degradation)
    code_tuple = "def f(x):\n    return ((x, x + 1), (x + 2,))\n"
    assert grade_cruxeval_i(code_tuple, "((3, 4), (5,))", "<answer>3</answer>")
    assert not grade_cruxeval_i(code_tuple, "[[3, 4], [5]]", "<answer>3</answer>")

    # Integer dict key return value (JSON would coerce int keys to str; in-sandbox check preserves int)
    code_int_dict = "def f(k):\n    return {k: 'a', k + 1: 'b'}\n"
    assert grade_cruxeval_i(code_int_dict, "{10: 'a', 11: 'b'}", "<answer>10</answer>")
    assert not grade_cruxeval_i(code_int_dict, "{'10': 'a', '11': 'b'}", "<answer>10</answer>")

    # Bytes return value (not JSON-serializable, must pass inside sandbox)
    code_bytes = "def f(s):\n    return s.encode('utf-8')\n"
    assert grade_cruxeval_i(code_bytes, "b'popper'", "<answer>'popper'</answer>")
    assert not grade_cruxeval_i(code_bytes, "'popper'", "<answer>'popper'</answer>")

    # Strict bool vs int check inside sandbox
    code_id = "def f(x):\n    return x\n"
    assert grade_cruxeval_i(code_id, "True", "<answer>True</answer>")
    assert not grade_cruxeval_i(code_id, "True", "<answer>1</answer>")
    assert not grade_cruxeval_i(code_id, "0", "<answer>False</answer>")

    # Safe expression input (CRUXEval row 152 pattern) & malicious injection rejection
    code_upper = "def f(text):\n    return sum(1 for c in text if c.isupper())\n"
    assert grade_cruxeval_i(code_upper, "20", "<answer>''.join(['A'] * 20)</answer>")
    assert not grade_cruxeval_i(code_upper, "20", "<answer>__import__('os').system('echo x')</answer>")


def test_grade_cruxeval_o_strict_types() -> None:
    """Verify CRUXEval-O rejects bool/int confusion and tuple/list confusion."""
    assert grade_cruxeval_o("True", "<answer>True</answer>")
    assert grade_cruxeval_o("False", "<answer>False</answer>")
    assert grade_cruxeval_o("1", "<answer>1</answer>")
    assert grade_cruxeval_o("0", "<answer>0</answer>")
    assert not grade_cruxeval_o("True", "<answer>1</answer>")
    assert not grade_cruxeval_o("1", "<answer>True</answer>")
    assert not grade_cruxeval_o("False", "<answer>0</answer>")
    assert not grade_cruxeval_o("0", "<answer>False</answer>")
    assert not grade_cruxeval_o("[True, 0]", "<answer>[1, False]</answer>")
    assert not grade_cruxeval_o("(1, 2)", "<answer>[1, 2]</answer>")
    assert grade_cruxeval_o("b'xyz'", "<answer>b'xyz'</answer>")
    assert grade_cruxeval_o("{1: ('a', 2)}", "<answer>{1: ('a', 2)}</answer>")


def test_evalplus_humaneval_and_mbpp_graders() -> None:
    """Verify HumanEval+ & MBPP+ trusted harness grading, import injection, prompt leakage guard, and AST audit."""
    he_row = {
        "entry_point": "add_one_all",
        "prompt": (
            "from typing import List\n\n\n"
            "def add_one_all(xs: List[int]) -> List[int]:\n"
            '    """Return each item incremented.\n'
            "    from two integers, add one.\n"
            '    """\n'
        ),
        "test": (
            "import numpy as np\n\n"
            "def check(candidate):\n"
            "    assert np.array_equal(candidate([1, 2]), [2, 3])\n"
            "    assert candidate([]) == []\n"
        ),
    }
    # Missing `from typing import List` in completion -> auto-injected without picking up docstring prose
    comp_no_imp = "```python\ndef add_one_all(xs: List[int]) -> List[int]:\n    return [x + 1 for x in xs]\n```"
    assert grade_humaneval_plus(he_row, comp_no_imp)
    # Body-only completion -> assembled with prompt header cleanly
    assert grade_humaneval_plus(he_row, "```python\n    return [x + 1 for x in xs]\n```")
    # Wrong candidate fails
    assert not grade_humaneval_plus(he_row, "```python\ndef add_one_all(xs):\n    return xs\n```")
    # Malicious candidate fails AST audit even though trusted_test_harness=True
    assert not grade_humaneval_plus(
        he_row,
        "```python\nimport os\ndef add_one_all(xs):\n    return [x + 1 for x in xs]\n```",
    )

    mbpp_row = {
        "prompt": "Write a function to compute the square root rounded to 2 decimals.",
        "test_imports": ["import math"],
        "test_list": [
            "assert my_sqrt(4) == 2.0",
            "assert my_sqrt(9) == 3.0",
            "assert my_sqrt(16) == 4.0",
        ],
        "test": (
            "import numpy as np\n\n"
            "for x, exp in [(4, 2.0), (9, 3.0), (16, 4.0), (2, 1.41)]:\n"
            "    assert np.isclose(my_sqrt(x), exp)\n"
        ),
    }
    mbpp_prompt = build_mbpp_plus_prompt(mbpp_row)
    assert "assert my_sqrt(4) == 2.0" in mbpp_prompt
    assert "assert my_sqrt(9) == 3.0" not in mbpp_prompt
    assert "assert my_sqrt(16) == 4.0" not in mbpp_prompt

    # Uses `math.sqrt` provided via `test_imports` and graded against full `row["test"]`
    assert grade_mbpp_plus(mbpp_row, "```python\ndef my_sqrt(x):\n    return round(math.sqrt(x), 2)\n```")
    # Passes first test only, fails hidden `row["test"]`
    assert not grade_mbpp_plus(mbpp_row, "```python\ndef my_sqrt(x):\n    return 2.0\n```")
    # Malicious candidate rejected by AST audit
    assert not grade_mbpp_plus(
        mbpp_row,
        "```python\nimport os\ndef my_sqrt(x):\n    return round(math.sqrt(x), 2)\n```",
    )


def _load_analyze_module() -> Any:
    mod_path = Path(__file__).resolve().parent.parent / "scripts" / "analyze_results.py"
    spec = importlib.util.spec_from_file_location("analyze_results_mod", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_manifest(
    run_id: str,
    arm: str,
    seed: int,
    *,
    id_counts: list[int],
    ood_counts: list[int],
    ref_counts: list[int],
    traj_points: dict[str, tuple[float, float, float, float, float]] | None = None,
    public_ood: dict[str, Any] | None = None,
    kl_final: float = 0.08,
) -> dict[str, Any]:
    id_p1 = float(np.mean([pass_at_k(32, c, 1) for c in id_counts]))
    id_p4 = float(np.mean([pass_at_k(32, c, 4) for c in id_counts]))
    id_p16 = float(np.mean([pass_at_k(32, c, 16) for c in id_counts]))
    id_p32 = float(np.mean([pass_at_k(32, c, 32) for c in id_counts]))
    ood_p1 = float(np.mean([pass_at_k(32, c, 1) for c in ood_counts]))
    ood_p32 = float(np.mean([pass_at_k(32, c, 32) for c in ood_counts]))
    ref_p1 = float(np.mean([pass_at_k(16, c, 1) for c in ref_counts]))
    ref_p16 = float(np.mean([pass_at_k(16, c, 16) for c in ref_counts]))

    trajectory: dict[str, Any] = {}
    if traj_points:
        for st, (p1_id, p32_id, p1_ood, p32_ood, kl) in traj_points.items():
            trajectory[st] = {
                "step": int(st),
                "kl_from_base": kl,
                "z3_id_syn_mid100_pass_at_k": {"1": p1_id, "32": p32_id},
                "z3_ood_syn_mid100_pass_at_k": {"1": p1_ood, "32": p32_ood},
            }

    return {
        "run_id": run_id,
        "git_sha": "deadbeef",
        "model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "arm": arm,
        "seed": seed,
        "gpu_type": "A100",
        "cu_spent": 1.0,
        "metrics": {
            "kl_final": kl_final,
            "trajectory": trajectory,
            "final_z3": {
                "z3_id_syn": {
                    "pass_at_k": {"1": id_p1, "4": id_p4, "16": id_p16, "32": id_p32},
                    "z3_fallback_rate": 0.005,
                },
                "z3_ood_syn": {
                    "pass_at_k": {"1": ood_p1, "32": ood_p32},
                    "z3_fallback_rate": 0.005,
                },
                "z3_id_ref_narrow": {
                    "pass_at_k": {"1": ref_p1, "16": ref_p16},
                },
            },
            "public_ood": public_ood or {},
        },
        "per_item_outcomes": {
            "z3_id_syn_counts": id_counts,
            "z3_ood_syn_counts": ood_counts,
            "z3_id_ref_narrow_counts": ref_counts,
        },
    }


def test_analyze_results_p0_g5_all_three_baselines_and_verdicts() -> None:
    """Verify P0-G5 checks against forward_only, nopo, syn_exec (ID+OOD) and honest H1-H4/KC1-KC6 verdicts."""
    mod = _load_analyze_module()

    # Empty manifests -> every verdict must stay strictly PENDING_MANIFEST
    empty_agg = mod.analyze_manifests({})
    for vid in ("H1", "H2", "H3", "H4", "KC1", "KC2", "KC3", "KC4", "KC5", "KC6"):
        assert empty_agg["verdicts"][vid]["status"] == "PENDING_MANIFEST"

    n_items = 20
    # Base: 8 unsolved (0), 4 boundary (2), 8 easy (16) -> p@1 ~ 0.2125, p@32 = 0.60
    base_c = [0] * 8 + [2] * 4 + [16] * 8
    base_ref = [4] * n_items
    # Forward: boosts easy (28), crushes boundary (0) -> higher p@1, lower p@32 (0.40) & degrades ref (2)
    fwd_c = [0] * 8 + [0] * 4 + [28] * 8
    fwd_ref = [2] * n_items
    # Falsify-Only (narrow): lifts synthesis significantly vs base & exec_only
    fals_c = [0] * 4 + [6] * 8 + [20] * 8
    exec_c = [0] * 8 + [2] * 4 + [17] * 8
    coarse_c = [0] * 8 + [2] * 4 + [16] * 8
    ultra_c = [0] * 8 + [2] * 4 + [16] * 8
    sft_c = [0] * 14 + [1] * 2 + [8] * 4
    dual_c = [0] * 2 + [8] * 10 + [28] * 8

    manifests: dict[str, dict[str, Any]] = {
        "phase0_calibration_pilot": {
            "run_id": "phase0_calibration_pilot",
            "git_sha": "deadbeef",
            "model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "arm": "phase0_calibration",
            "seed": 42,
            "gpu_type": "A100",
            "cu_spent": 1.0,
            "metrics": {"blind_spec_leakage_rate": 0.08},
            "per_item_outcomes": {},
        },
        "base_qwen15b": _make_fake_manifest(
            "base_qwen15b",
            "base_eval",
            42,
            id_counts=base_c,
            ood_counts=base_c,
            ref_counts=base_ref,
            public_ood={"cruxeval_i": {"acc": 0.40}, "humaneval_plus": {"pass_at_k": {"1": 0.50}}, "pyrefute_test_syn": {"pass_at_k": {"1": 0.45}}},
        ),
        "b1_qwen15b_forward_only_s42": _make_fake_manifest(
            "b1_qwen15b_forward_only_s42",
            "forward_only",
            42,
            id_counts=fwd_c,
            ood_counts=fwd_c,
            ref_counts=fwd_ref,
            traj_points={"50": (0.30, 0.58, 0.30, 0.58, 0.06), "100": (0.35, 0.40, 0.35, 0.40, 0.14)},
        ),
        "b1_qwen15b_nopo_s42": _make_fake_manifest(
            "b1_qwen15b_nopo_s42",
            "nopo",
            42,
            id_counts=base_c,
            ood_counts=base_c,
            ref_counts=base_ref,
            traj_points={"50": (0.28, 0.62, 0.28, 0.62, 0.05), "100": (0.32, 0.64, 0.32, 0.64, 0.09)},
        ),
        "b1_qwen15b_syn_exec_s42": _make_fake_manifest(
            "b1_qwen15b_syn_exec_s42",
            "syn_exec",
            42,
            id_counts=base_c,
            ood_counts=base_c,
            ref_counts=base_ref,
            traj_points={"50": (0.29, 0.61, 0.29, 0.61, 0.05), "100": (0.33, 0.63, 0.33, 0.63, 0.10)},
        ),
        "b1_qwen15b_popperian_dual_s42": _make_fake_manifest(
            "b1_qwen15b_popperian_dual_s42",
            "popperian_dual",
            42,
            id_counts=dual_c,
            ood_counts=dual_c,
            ref_counts=[10] * n_items,
            traj_points={"50": (0.34, 0.78, 0.34, 0.78, 0.06), "100": (0.48, 0.90, 0.48, 0.90, 0.10)},
            public_ood={"cruxeval_i": {"acc": 0.46}, "humaneval_plus": {"pass_at_k": {"1": 0.55}}},
        ),
        "b1_qwen15b_falsify_only_s42": _make_fake_manifest(
            "b1_qwen15b_falsify_only_s42",
            "falsify_only",
            42,
            id_counts=fals_c,
            ood_counts=fals_c,
            ref_counts=[12] * n_items,
            public_ood={"cruxeval_i": {"acc": 0.45}, "humaneval_plus": {"pass_at_k": {"1": 0.53}}},
        ),
        "b2_qwen15b_exec_only_s42": _make_fake_manifest(
            "b2_qwen15b_exec_only_s42", "exec_only", 42, id_counts=exec_c, ood_counts=exec_c, ref_counts=base_ref
        ),
        "b2_qwen15b_falsify_coarse_s42": _make_fake_manifest(
            "b2_qwen15b_falsify_coarse_s42", "falsify_only", 42, id_counts=coarse_c, ood_counts=coarse_c, ref_counts=base_ref
        ),
        "b2_qwen15b_falsify_ultrathin_s42": _make_fake_manifest(
            "b2_qwen15b_falsify_ultrathin_s42", "falsify_only", 42, id_counts=ultra_c, ood_counts=ultra_c, ref_counts=base_ref
        ),
        "b2_qwen15b_falsify_sft_s42": _make_fake_manifest(
            "b2_qwen15b_falsify_sft_s42", "falsify_sft", 42, id_counts=sft_c, ood_counts=sft_c, ref_counts=[10] * n_items
        ),
        "b2_qwen15b_spurious_s42": _make_fake_manifest(
            "b2_qwen15b_spurious_s42", "spurious_reward", 42, id_counts=base_c, ood_counts=base_c, ref_counts=base_ref
        ),
        "b2_qwen15b_pyrefute_forward_s42": _make_fake_manifest(
            "b2_qwen15b_pyrefute_forward_s42",
            "forward_only",
            42,
            id_counts=fwd_c,
            ood_counts=fwd_c,
            ref_counts=fwd_ref,
            public_ood={"pyrefute_test_syn": {"pass_at_k": {"1": 0.48}}},
        ),
        "b2_qwen15b_pyrefute_dual_s42": _make_fake_manifest(
            "b2_qwen15b_pyrefute_dual_s42",
            "popperian_dual",
            42,
            id_counts=dual_c,
            ood_counts=dual_c,
            ref_counts=[10] * n_items,
            public_ood={"pyrefute_test_syn": {"pass_at_k": {"1": 0.56}}},
        ),
        "base_smollm3_3b": _make_fake_manifest(
            "base_smollm3_3b", "base_eval", 42, id_counts=base_c, ood_counts=base_c, ref_counts=base_ref
        ),
        "b3_smollm3_forward_only_s42": _make_fake_manifest(
            "b3_smollm3_forward_only_s42", "forward_only", 42, id_counts=fwd_c, ood_counts=fwd_c, ref_counts=fwd_ref
        ),
        "b3_smollm3_falsify_only_s42": _make_fake_manifest(
            "b3_smollm3_falsify_only_s42", "falsify_only", 42, id_counts=fals_c, ood_counts=fals_c, ref_counts=[12] * n_items
        ),
        "b3_smollm3_popperian_dual_s42": _make_fake_manifest(
            "b3_smollm3_popperian_dual_s42", "popperian_dual", 42, id_counts=dual_c, ood_counts=dual_c, ref_counts=[10] * n_items
        ),
    }

    agg = mod.analyze_manifests(manifests)
    hc = agg["hypothesis_checks"]
    assert set(hc["p0_g5_envelopes"].keys()) == {"forward_only", "nopo", "syn_exec"}
    assert hc["p0_g5_all_three_baselines_present"] is True
    assert hc["p0_g5_all_three_baselines_passed_ood"] is True
    assert hc["p0_g5_all_three_baselines_passed_id"] is True
    for b in ("forward_only", "nopo", "syn_exec"):
        assert hc[f"p0_g5_envelope_vs_{b}_ood"]["passes_h2_envelope_gate"] is True
        assert hc[f"p0_g5_envelope_vs_{b}_id"]["passes_h2_envelope_gate"] is True

    for hid in ("H1", "H2", "H3", "H4"):
        assert agg["verdicts"][hid]["status"] == "SUPPORTED"
    for kcid in ("KC1", "KC2", "KC3", "KC4", "KC5", "KC6"):
        assert agg["verdicts"][kcid]["status"] == "SURVIVED"

    # Negative kill-criterion check: if NOPO beats Dual OR leakage >= 15% OR spurious > +2.5pp -> TRIGGERED!
    manifests["phase0_calibration_pilot"]["metrics"]["blind_spec_leakage_rate"] = 0.22
    manifests["b2_qwen15b_spurious_s42"] = _make_fake_manifest(
        "b2_qwen15b_spurious_s42", "spurious_reward", 42, id_counts=dual_c, ood_counts=base_c, ref_counts=base_ref
    )
    manifests["b1_qwen15b_nopo_s42"] = _make_fake_manifest(
        "b1_qwen15b_nopo_s42",
        "nopo",
        42,
        id_counts=dual_c,
        ood_counts=dual_c,
        ref_counts=base_ref,
        traj_points={"50": (0.50, 0.95, 0.50, 0.95, 0.05), "100": (0.52, 0.96, 0.52, 0.96, 0.09)},
    )
    agg_killed = mod.analyze_manifests(manifests)
    assert agg_killed["verdicts"]["KC4"]["status"] == "TRIGGERED"
    assert agg_killed["verdicts"]["KC5"]["status"] == "TRIGGERED"
    assert agg_killed["verdicts"]["KC2"]["status"] == "TRIGGERED"
    assert agg_killed["verdicts"]["H2"]["status"] == "REFUTED"
