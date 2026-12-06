"""Comprehensive offline CPU-only parametrized test suite for POPPER.

Verifies mathematical, algorithmic, symbolic-verification, security, statistical,
prompt-formatting, checkpointing, manifest, and precomputed-bundle invariants across
every public module in `src/popper/` without any ML model weights or network access.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import time
import warnings
from pathlib import Path
from typing import Any

import jinja2
import numpy as np
import pytest
from scipy.stats import binomtest

from popper.analysis.manifest import (
    REQUIRED_MANIFEST_KEYS,
    check_manifest_privacy,
    validate_manifest,
    write_verified_manifest,
)
from popper.envs.mutants import (
    EPSILON_BANDS,
    MutantItem,
    certify_failure_rate,
    clopper_pearson_ci,
)
from popper.envs.pyrefute import (
    PyRefuteTask,
    filter_disjoint_mbpp,
    is_primitive_leetcode_task,
    load_pyrefute_dataset,
    normalized_ast_hash,
    unwrap_solution_method,
    verify_zero_overlap_against_evalplus,
)
from popper.envs.sandbox import (
    ALLOWED_IMPORTS,
    ASTSafetyError,
    check_ast_safety,
    run_in_sandbox,
)
from popper.envs.z3spec import (
    DomainBox,
    SpecItem,
    ast_eval_function,
    extract_python_code,
    extract_witness_tuple,
    verify_synthesis,
    verify_witness,
)
from popper.eval.nfl_diagnostic import (
    compute_nfl_diagnostic,
    count_sign_variations,
    mean_pass_at_k,
    pass_at_k,
    trajectory_envelope_pareto_check,
)
from popper.eval.runner import (
    _extract_prompt_imports_and_helpers,
    _strict_literal_eq,
    build_humaneval_plus_prompt,
    build_mbpp_plus_prompt,
    evaluate_z3spec_falsification_completions,
    evaluate_z3spec_synthesis_completions,
    grade_cruxeval_i,
    grade_cruxeval_o,
    grade_humaneval_plus,
    grade_mbpp_plus,
)
from popper.eval.stats import (
    mcnemar_exact_test,
    paired_bootstrap_diff,
    paired_permutation_test,
)
from popper.rl.checkpoints import (
    WallClockGuard,
    atomic_write_json,
    capture_rng_state,
    restore_rng_state,
    sha256_file,
)
from popper.rl.colab_runner import (
    _closing_fence_eos_ids,
    _compute_mid60_slice_metrics,
    _parse_pyrefute_witness,
    _select_stratified_indices,
    _select_stratified_mid60_indices,
    _trim_ids_to_code_fence,
    _trim_ids_to_tag,
)
from popper.rl.dr_grpo import (
    compute_dr_grpo_advantages,
    compute_group_p_pos,
    compute_nopo_loss_and_weights,
    verify_joint_exec,
)
from popper.rl.prompts import (
    SMOLLM3_STATIC_SYSTEM_OVERRIDE,
    SYSTEM_PROMPT_DEFAULT,
    build_exec_prompt,
    build_falsify_prompt,
    build_synthesis_prompt,
    format_chat_prompt,
    format_syn_prompt,
    is_qwen3_model,
    is_smollm3_model,
    parse_joint_exec_answer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "src" / "popper" / "data"
LIVE_MANIFEST_PATH = REPO_ROOT / "results" / "manifests" / "base_qwen15b.json"

DOM_LIA_2 = DomainBox(("a", "b"), (-16, -16), (15, 15), logic="QF_LIA")
DOM_LIA_3 = DomainBox(("a", "b", "c"), (-8, -8, -8), (7, 7, 7), logic="QF_LIA")
DOM_BV_2 = DomainBox(("a", "b"), (0, 0), (255, 255), logic="QF_BV", bv_width=8)


def _make_spec(
    ref_code: str,
    domain: DomainBox = DOM_LIA_2,
    spec_id: str = "unit_spec",
    entry_point: str = "solve",
) -> SpecItem:
    return SpecItem(
        spec_id=spec_id,
        split="test",
        family="unit",
        entry_point=entry_point,
        domain=domain,
        description="Unit test specification.",
        reference_code=ref_code,
        depth=1,
    )


# ===========================================================================
# 1. Z3Spec AST-to-Z3 & `ast_eval_function` Parity (QF_LIA, QF_BV, 36816c6)
# ===========================================================================


@pytest.mark.parametrize("divisor", [1, -1, 2, -2, 3, -3, 5, -5, 7, -7])
def test_z3_floordiv_mod_euclidean_identity_all_signed_divisors(divisor: int) -> None:
    """For every signed nonzero divisor c, `(a // c) * c + (a % c) == a` proves z3_unsat & matches Python."""
    ref = "def solve(a, b):\n    return a + b\n"
    cand = (
        "def solve(a, b):\n"
        f"    qa, ra = divmod(a, {divisor})\n"
        f"    qb = b // {divisor}\n"
        f"    rb = b % {divisor}\n"
        f"    return (qa * {divisor} + ra) + (qb * {divisor} + rb)\n"
    )
    spec = _make_spec(ref, DOM_LIA_2, spec_id=f"fdiv_id_{divisor}")
    vr = verify_synthesis(spec, cand)
    assert vr.passed and vr.verifier == "z3_unsat" and not vr.used_fallback, vr
    for a_v in (-16, -7, -1, 0, 1, 7, 15):
        assert ast_eval_function(cand, (a_v, -a_v)) == 0


@pytest.mark.parametrize("divisor", [-3, -5, -7])
def test_z3_catches_truncation_bug_for_negative_divisors(divisor: int) -> None:
    """Truncation-toward-zero instead of Python floor-div on negative divisors must refute via z3_sat."""
    ref = f"def solve(a, b):\n    return (a // {divisor}) + b\n"
    cand_bug = f"def solve(a, b):\n    return int(a / {divisor}) + b\n"
    spec = _make_spec(ref, DOM_LIA_2, spec_id=f"neg_trunc_{divisor}")
    vr = verify_synthesis(spec, cand_bug)
    assert not vr.passed and vr.verifier == "z3_sat" and not vr.used_fallback, vr
    assert vr.counterexample is not None
    assert ast_eval_function(ref, vr.counterexample) != ast_eval_function(cand_bug, vr.counterexample)


@pytest.mark.parametrize(
    "case_id,ref_code,cand_code",
    [
        (
            "bv8_rol3",
            "def solve(a, b):\n    return (((a << 3) | (a >> 5)) & 255) ^ b\n",
            "def solve(a, b):\n    hi = (a << 3) & 0xFF\n    lo = a >> 5\n    return (hi | lo) ^ b\n",
        ),
        (
            "bv8_nibble_swap",
            "def solve(a, b):\n    return (((a & 15) << 4) | (a >> 4)) & 255\n",
            "def solve(a, b):\n    return (((a % 16) * 16) + (a // 16)) & 255\n",
        ),
        (
            "bv8_complement",
            "def solve(a, b):\n    return (255 - a) ^ (255 - b)\n",
            "def solve(a, b):\n    return ((~a) & 255) ^ ((~b) & 255)\n",
        ),
        (
            "bv8_saturating_add",
            "def solve(a, b):\n    return min(255, a + b)\n",
            "def solve(a, b):\n    return 255 if a + b > 255 else a + b\n",
        ),
        (
            "bv8_divmod",
            "def solve(a, b):\n    return (a // 7) + (a % 7) + (b // 5)\n",
            "def solve(a, b):\n    q, r = divmod(a, 7)\n    return q + r + (b // 5)\n",
        ),
        (
            "bv8_sorted_minmax",
            "def solve(a, b):\n    return max(a, b) - min(a, b)\n",
            "def solve(a, b):\n    s = sorted([a, b])\n    return s[1] - s[0]\n",
        ),
        (
            "bv8_ceil_div",
            "def solve(a, b):\n    return (a + b + 3) // 4\n",
            "import math\ndef solve(a, b):\n    return math.ceil((a + b) / 4)\n",
        ),
    ],
)
def test_qfbv_8bit_idiomatic_equivalences(case_id: str, ref_code: str, cand_code: str) -> None:
    """Unsigned 8-bit QF_BV idiomatic rewrites prove z3_unsat with zero fallback."""
    spec = _make_spec(ref_code, DOM_BV_2, spec_id=case_id)
    vr = verify_synthesis(spec, cand_code)
    assert vr.passed and vr.verifier == "z3_unsat" and not vr.used_fallback, vr
    for pt in ((0, 0), (1, 255), (128, 128), (255, 255), (37, 194)):
        assert ast_eval_function(ref_code, pt) == ast_eval_function(cand_code, pt)


@pytest.mark.parametrize("offset", [0, 2, 6, 15, 100])
def test_qfbv_16bit_intermediate_widening_catches_premature_mask(offset: int) -> None:
    """16-bit internal BitVec widening prevents false UNSAT when candidate prematurely masks `& 255`."""
    ref = f"def solve(a, b):\n    return ((a + b + {offset}) >> 1) & 255\n"
    cand_bug = f"def solve(a, b):\n    return (((a + b + {offset}) & 255) >> 1) & 255\n"
    spec = _make_spec(ref, DOM_BV_2, spec_id=f"bv16_widen_{offset}")
    vr = verify_synthesis(spec, cand_bug)
    assert not vr.passed and vr.verifier == "z3_sat" and not vr.used_fallback, vr
    assert vr.counterexample is not None
    assert ast_eval_function(ref, vr.counterexample) != ast_eval_function(cand_bug, vr.counterexample)


@pytest.mark.parametrize("denom", [2, 4, 6, -2, -4])
def test_z3_bankers_rounding_matches_python_round(denom: int) -> None:
    """Z3 lowering of `round(a / d)` matches Python half-to-even rounding across signed inputs & divisors."""
    ad = abs(denom)
    sign_expr = "a" if denom > 0 else "-a"
    ref = (
        "def solve(a, b):\n"
        f"    num = {sign_expr}\n"
        f"    q = num // {ad}\n"
        f"    r = num % {ad}\n"
        f"    if 2 * r > {ad}:\n"
        "        return q + 1 + b\n"
        f"    if 2 * r == {ad} and q % 2 != 0:\n"
        "        return q + 1 + b\n"
        "    return q + b\n"
    )
    cand = f"def solve(a, b):\n    return round(a / {denom}) + b\n"
    spec = _make_spec(ref, DOM_LIA_2, spec_id=f"bankers_{denom}")
    vr = verify_synthesis(spec, cand)
    assert vr.passed and vr.verifier == "z3_unsat" and not vr.used_fallback, vr
    for a_v in range(-16, 16):
        assert ast_eval_function(cand, (a_v, 3)) == round(a_v / denom) + 3


@pytest.mark.parametrize(
    "fn_name,py_fn,denom",
    [
        ("math.ceil", math.ceil, 3),
        ("math.ceil", math.ceil, -3),
        ("math.floor", math.floor, 4),
        ("math.floor", math.floor, -4),
        ("math.trunc", math.trunc, 5),
        ("math.trunc", math.trunc, -5),
        ("int", int, 3),
        ("int", int, -3),
    ],
)
def test_z3_rational_div_rounding_parity(fn_name: str, py_fn: Any, denom: int) -> None:
    """`math.ceil`/`floor`/`trunc`/`int(a / d)` match Python semantics and self-verify via Z3 UNSAT."""
    cand = f"import math\ndef solve(a, b):\n    return {fn_name}(a / {denom}) + b\n"
    for a_v in (-16, -9, -4, -1, 0, 1, 4, 9, 15):
        assert ast_eval_function(cand, (a_v, 2)) == py_fn(a_v / denom) + 2
    spec = _make_spec(cand, DOM_LIA_2, spec_id=f"rdiv_{fn_name}_{denom}")
    vr = verify_synthesis(spec, cand)
    assert vr.passed and vr.verifier == "z3_unsat" and not vr.used_fallback, vr


@pytest.mark.parametrize(
    "case_id,dom,ref_code,cand_code",
    [
        (
            "min_max_list_and_abs",
            DOM_LIA_3,
            "def solve(a, b, c):\n    return min(a, b, c) + max(a, b, c) + abs(a - c)\n",
            "import math\ndef solve(a, b, c):\n    vals = [a, b, c]\n    return min(vals) + max(vals) + math.fabs(c - a)\n",
        ),
        (
            "sorted_3_asc_desc",
            DOM_LIA_3,
            "def solve(a, b, c):\n    return min(a, b, c) + max(a, b, c)\n",
            "def solve(a, b, c):\n    asc = sorted([a, b, c])\n    desc = sorted((a, b, c), reverse=True)\n    return asc[0] + desc[-3]\n",
        ),
        (
            "listcomp_filtered_sum_and_len",
            DOM_LIA_3,
            "def solve(a, b, c):\n    s = (a if a > 0 else 0) + (b if b > 0 else 0) + (c if c > 0 else 0)\n    n = (1 if a > 0 else 0) + (1 if b > 0 else 0) + (1 if c > 0 else 0)\n    return s + n\n",
            "def solve(a, b, c):\n    return sum([x for x in [a, b, c] if x > 0]) + len([x for x in [a, b, c] if x > 0])\n",
        ),
        (
            "genexp_any_all_multifilter",
            DOM_LIA_3,
            "def solve(a, b, c):\n    has_pos_even = (a > 0 and a % 2 == 0) or (b > 0 and b % 2 == 0) or (c > 0 and c % 2 == 0)\n    all_ge = (a >= -8) and (b >= -8) and (c >= -8)\n    return (10 if has_pos_even else 0) + (1 if all_ge else 0)\n",
            "def solve(a, b, c):\n    p1 = any(x % 2 == 0 for x in (a, b, c) if x > 0)\n    p2 = all(x >= -8 for x in [a, b, c])\n    return (10 if p1 else 0) + int(p2)\n",
        ),
        (
            "range_step_and_negative_step",
            DOM_LIA_2,
            "def solve(a, b):\n    return a + b + 12 + 15\n",
            "def solve(a, b):\n    s1 = sum(list(range(0, 8, 2)))\n    s2 = sum(range(5, 0, -1))\n    return a + b + s1 + s2\n",
        ),
        (
            "for_over_tuple_with_early_return",
            DOM_LIA_3,
            "def solve(a, b, c):\n    if a > 3:\n        return a\n    if b > 3:\n        return b\n    if c > 3:\n        return c\n    return -1\n",
            "def solve(a, b, c):\n    for v in (a, b, c):\n        if v > 3:\n            return v\n    return -1\n",
        ),
        (
            "qfnia_difference_of_squares",
            DOM_LIA_2,
            "def solve(a, b):\n    return (a + b) * (a - b)\n",
            "def solve(a, b):\n    return (a ** 2) - (b ** 2)\n",
        ),
        (
            "qfnia_cube_identity",
            DOM_LIA_2,
            "def solve(a, b):\n    return (a + 1) * (a + 1) * (a + 1) + b\n",
            "def solve(a, b):\n    return (a ** 3) + 3 * (a ** 2) + 3 * a + 1 + b\n",
        ),
        (
            "dead_raise_and_tautology_assert",
            DOM_LIA_2,
            "def solve(a, b):\n    return a + b\n",
            "def solve(a, b):\n    assert -16 <= a <= 15 and -16 <= b <= 15\n    if a > 100:\n        raise ValueError('unreachable')\n    return a + b\n",
        ),
        (
            "single_branch_def_when_other_branch_returns",
            DOM_LIA_2,
            "def solve(a, b):\n    return a * 2 if a >= 0 else b * 3\n",
            "def solve(a, b):\n    if a >= 0:\n        return a * 2\n    else:\n        y = b * 3\n    return y\n",
        ),
        (
            "single_branch_def_when_if_returns_no_else",
            DOM_LIA_2,
            "def solve(a, b):\n    return a + 1 if a > b else b + 2\n",
            "def solve(a, b):\n    if a > b:\n        return a + 1\n    y = b + 2\n    return y\n",
        ),
        (
            "nested_helpers_default_args_and_tuple_unpack",
            DOM_LIA_2,
            "def solve(a, b):\n    lo = min(a, b)\n    hi = max(a, b)\n    return (hi - lo) * 2 + 5\n",
            "def scale(x, k=2, bias=5):\n    return x * k + bias\ndef solve(a, b):\n    lo, hi = (a, b) if a <= b else (b, a)\n    def span(p, q):\n        return q - p\n    return scale(span(lo, hi))\n",
        ),
        (
            "bit_shift_and_mask_in_qflia",
            DOM_LIA_2,
            "def solve(a, b):\n    return (a * 4) + (b // 2) + (a % 8)\n",
            "def solve(a, b):\n    return (a << 2) + (b >> 1) + (a & 7)\n",
        ),
        (
            "chained_comparison_and_augassign",
            DOM_LIA_2,
            "def solve(a, b):\n    return (a + b) if (-5 <= a <= 5) else (a - b)\n",
            "def solve(a, b):\n    res: int = a\n    if -5 <= a <= 5:\n        res += b\n    else:\n        res -= b\n    return res\n",
        ),
        (
            "raise_after_return_is_unreachable",
            DOM_LIA_2,
            "def solve(a, b):\n    return a + 1 if a >= 0 else b - 1\n",
            "def solve(a, b):\n    if a >= 0:\n        return a + 1\n        raise RuntimeError('dead')\n    return b - 1\n",
        ),
    ],
)
def test_z3_36816c6_upgrades_exact_unsat_and_ast_eval_parity(
    case_id: str, dom: DomainBox, ref_code: str, cand_code: str
) -> None:
    """Every recent Z3 lowering upgrade proves exact z3_unsat with zero fallback and ast_eval parity."""
    spec = _make_spec(ref_code, dom, spec_id=case_id)
    vr = verify_synthesis(spec, cand_code)
    assert vr.passed and vr.verifier == "z3_unsat" and not vr.used_fallback, vr
    for pt in dom.sample_stratified_vectors(n=8, seed=17):
        assert ast_eval_function(ref_code, pt, entry_point=spec.entry_point) == ast_eval_function(
            cand_code, pt, entry_point=spec.entry_point
        )


@pytest.mark.parametrize(
    "case_id,cand_code",
    [
        ("reachable_raise", "def solve(a, b):\n    if a == 0 and b == 0:\n        raise ValueError('zero')\n    return a + b\n"),
        ("reachable_assert", "def solve(a, b):\n    assert a != b\n    return a + b\n"),
        ("single_branch_raise_other_def", "def solve(a, b):\n    if a > 10:\n        raise ValueError('hi')\n    else:\n        y = a + b\n    return y\n"),
        ("qfnia_mismatch", "def solve(a, b):\n    return a * b + a + b\n"),
        ("filtered_comp_off_by_one", "def solve(a, b):\n    return sum(x for x in [a, b] if x >= 0) + 1\n"),
    ],
)
def test_z3_36816c6_refutations_exact_sat_without_fallback(case_id: str, cand_code: str) -> None:
    """Reachable Raise/Assert, QF_NIA mismatch, and buggy comprehensions refute via z3_sat without fallback."""
    ref = "def solve(a, b):\n    return a + b\n"
    spec = _make_spec(ref, DOM_LIA_2, spec_id=case_id)
    vr = verify_synthesis(spec, cand_code)
    assert not vr.passed and vr.verifier == "z3_sat" and not vr.used_fallback, vr
    assert vr.counterexample is not None
    assert DOM_LIA_2.contains(vr.counterexample)


def test_z3_single_branch_conditional_def_soundness_rejects_unbound() -> None:
    """Single-branch assignment where opposite branch does NOT exit must fail as runtime_error, never z3_unsat."""
    ref = "def solve(a, b):\n    return a + b\n"
    cand = (
        "def solve(a, b):\n"
        "    if a >= 0:\n"
        "        out = a + b\n"
        "    return out\n"
    )
    spec = _make_spec(ref, DOM_LIA_2, spec_id="single_branch_unbound")
    vr = verify_synthesis(spec, cand)
    assert not vr.passed
    assert vr.verifier == "runtime_error"
    assert not vr.used_fallback
    assert vr.error is not None and "UnboundLocalError" in vr.error


def test_ast_eval_comprehension_restores_shadowed_variable() -> None:
    """Comprehension loop variable must not leak or clobber outer variable of the same name."""
    code = (
        "def solve(a, b):\n"
        "    x = a + 10\n"
        "    s = sum(x * 2 for x in range(1, 4))\n"
        "    return x + s + b\n"
    )
    assert ast_eval_function(code, (5, 3)) == (5 + 10) + (2 + 4 + 6) + 3


def test_domain_box_invariants_and_roundtrip() -> None:
    """DomainBox checks cardinality, rejects bools/out-of-bounds, enumerates exact grids, and round-trips."""
    box = DomainBox(("x", "y"), (-2, 0), (2, 3), logic="QF_LIA")
    assert box.dim == 2
    assert box.cardinality == 5 * 4
    assert box.contains((0, 0))
    assert box.contains((-2, 3))
    assert not box.contains((True, 0))
    assert not box.contains((0, False))
    assert not box.contains((3, 0))
    assert not box.contains((0,))

    grid = box.enumerate_grid()
    assert grid.shape == (20, 2)
    assert DomainBox.from_dict(box.to_dict()) == box

    vecs_a = box.sample_stratified_vectors(n=12, seed=99)
    vecs_b = box.sample_stratified_vectors(n=12, seed=99)
    assert vecs_a == vecs_b and len(vecs_a) == 12
    assert all(box.contains(v) for v in vecs_a)

    huge = DomainBox(("x", "y"), (0, 0), (500, 500), logic="QF_LIA")
    with pytest.raises(ValueError, match="exceeds exact limit"):
        huge.enumerate_grid()


# ===========================================================================
# 2. Extraction Helpers & `colab_runner.py` Trimming / Stopping / Indexing
# ===========================================================================


@pytest.mark.parametrize(
    "raw_text,expected",
    [
        ("```python\ndef solve(a):\n    return a + 1\n```", "def solve(a):\n    return a + 1"),
        ("```py\ndef solve(a):\n    return a * 2\n```", "def solve(a):\n    return a * 2"),
        ("```PYTHON\ndef solve(a):\n    return a - 1\n```", "def solve(a):\n    return a - 1"),
        ("```\ndef solve(a):\n    return a\n```", "def solve(a):\n    return a"),
        (
            "Draft:\n```python\ndef solve(a):\n    return 0\n```\nFinal:\n```python\ndef solve(a):\n    return a + 5\n```",
            "def solve(a):\n    return a + 5",
        ),
        (
            "```python\ndef solve(a):\n    return a + 7\n```\nUsage:\n```python\nprint(solve(1))\n```",
            "def solve(a):\n    return a + 7",
        ),
        ("def solve(a):\n    return a\n```\nTrailing explanation.", "def solve(a):\n    return a"),
        ("```python\ndef solve(a):\n    return a + 9", "def solve(a):\n    return a + 9"),
        ("Here is the code:\ndef solve(a):\n    return a * 3\n", "def solve(a):\n    return a * 3"),
        ("   \n  ", ""),
        ("No code at all, just prose.", "No code at all, just prose."),
    ],
)
def test_extract_python_code_edge_cases(raw_text: str, expected: str) -> None:
    assert extract_python_code(raw_text) == expected


@pytest.mark.parametrize(
    "text,params,expected",
    [
        ('<answer>{"a": -5, "b": 12}</answer>', ("a", "b"), (-5, 12)),
        ('<answer>{"b": 9, "a": -4}</answer>', ("a", "b"), (-4, 9)),
        ("<answer>{'a': 0, 'b': -1}</answer>", ("a", "b"), (0, -1)),
        ("<answer>a = -3, b = 7</answer>", ("a", "b"), (-3, 7)),
        ("<answer>Try a=1, b=2; better: a=-11, b=14</answer>", ("a", "b"), (-11, 14)),
        ("<answer>(-10, 15)</answer>", ("a", "b"), (-10, 15)),
        ("<answer>[0, 255]</answer>", ("a", "b"), (0, 255)),
        ("<ANSWER>(-7)</ANSWER>", ("x",), (-7,)),
        ("<answer>(1, -2, 3)</answer>", ("a", "b", "c"), (1, -2, 3)),
        ("<answer>choose -8 then 6</answer>", ("a", "b"), (-8, 6)),
        ("Counterexample is a=-2, b=5", ("a", "b"), (-2, 5)),
        ("<answer>no integers here</answer>", ("a", "b"), None),
        ("Only one number 42", ("a", "b"), None),
    ],
)
def test_extract_witness_tuple_edge_cases(
    text: str, params: tuple[str, ...], expected: tuple[int, ...] | None
) -> None:
    assert extract_witness_tuple(text, params) == expected


@pytest.mark.parametrize(
    "domain,witness,expected_ok",
    [
        (DOM_LIA_2, "<answer>{\"a\": 5, \"b\": 5}</answer>", True),
        (DOM_LIA_2, "<answer>{\"a\": 5, \"b\": 4}</answer>", False),
        (DOM_LIA_2, "<answer>{\"a\": 99, \"b\": 99}</answer>", False),  # out of domain!
        (DOM_BV_2, "<answer>{\"a\": -1, \"b\": -1}</answer>", False),  # negative out of QF_BV domain!
        (DOM_BV_2, "<answer>{\"a\": 10, \"b\": 10}</answer>", True),
        (DOM_LIA_2, "<answer>garbage</answer>", False),
    ],
)
def test_verify_witness_domain_bounds_and_disagreement(
    domain: DomainBox, witness: str, expected_ok: bool
) -> None:
    ref = "def solve(a, b):\n    return 1 if a >= b else 0\n"
    mut = "def solve(a, b):\n    return 1 if a > b else 0\n"
    spec = _make_spec(ref, domain, spec_id="wit_dom")
    ok, _ = verify_witness(spec, mut, witness)
    assert ok is expected_ok


def test_colab_runner_closing_fence_eos_ids_and_cache() -> None:
    class _Tok:
        def __init__(self) -> None:
            self.calls = 0
            self.vocab = {
                "```": 1,
                "\n```": 2,
                "```\n": 3,
                " ``` ": 4,
                "```python": 5,
                "```py": 6,
                "``": 7,
                "`": 8,
                "def": 9,
            }

        def get_vocab(self) -> dict[str, int]:
            self.calls += 1
            return self.vocab

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            inv = {v: k for k, v in self.vocab.items()}
            return "".join(inv[i] for i in ids)

    tok = _Tok()
    ids1 = _closing_fence_eos_ids(tok)
    ids2 = _closing_fence_eos_ids(tok)
    assert ids1 == [1, 2, 3, 4]
    assert ids2 == ids1
    assert tok.calls == 1  # cached per tokenizer identity


@pytest.mark.parametrize(
    "pieces,expected_len",
    [
        (["```python\n", "def solve(a):\n", "    return a\n", "```", "\nExtra", " prose"], 4),
        (["```python\n", "def solve(a):\n", "    return a\n"], 3),  # unclosed fence -> unchanged
        (["```python\n", "x = 1\n", "```", " trailing"], 4),  # no `def ` -> unchanged
        ([], 0),
    ],
)
def test_colab_runner_trim_ids_to_code_fence(pieces: list[str], expected_len: int) -> None:
    class _Tok:
        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(pieces[i] for i in ids)

    trimmed, _ = _trim_ids_to_code_fence(_Tok(), list(range(len(pieces))))
    assert len(trimmed) == expected_len


@pytest.mark.parametrize(
    "pieces,tag,expected_len",
    [
        (["thought ", "<answer>", "42", "</", "ans", "wer", ">", " extra"], "</answer>", 7),
        (["<ANSWER>", "1", "</ANSWER>", " tail"], "</answer>", 3),
        (["no closing tag here"], "</answer>", 1),
        ([], "</answer>", 0),
    ],
)
def test_colab_runner_trim_ids_to_tag(pieces: list[str], tag: str, expected_len: int) -> None:
    class _Tok:
        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(pieces[i] for i in ids)

    trimmed, _ = _trim_ids_to_tag(_Tok(), list(range(len(pieces))), tag)
    assert len(trimmed) == expected_len


def test_colab_runner_stratified_indices_non_interleaved_and_mid60_slice() -> None:
    """Stratified selector handles grouped (non-interleaved) specs and `_compute_mid60_slice_metrics` matches."""
    fams = ("piecewise_lia", "modular_arith", "bitvector_8", "interval_clamp", "bounded_loop")
    # Grouped layout (all 40 of family 0, then 40 of family 1, ...) -> exercises fallback path
    grouped_specs = [
        SpecItem(f"g_{fi}_{j}", "id_test", fam, "solve", DOM_LIA_2, "d", "def solve(a, b):\n    return a\n", 1)
        for fi, fam in enumerate(fams)
        for j in range(40)
    ]
    idx = _select_stratified_mid60_indices(grouped_specs, per_family=12)
    assert len(idx) == 60
    fam_counts = {f: 0 for f in fams}
    for i in idx:
        fam_counts[grouped_specs[i].family] += 1
    assert all(c == 12 for c in fam_counts.values())

    # Exact slice metric verification
    id_counts = [i % 5 for i in range(200)]
    ood_counts = [(i + 1) % 5 for i in range(200)]
    ref_counts = [i % 4 for i in range(200)]
    muts = [
        MutantItem(
            mutant_id=f"m_{i}",
            spec_id=grouped_specs[i].spec_id,
            band="narrow",
            mutant_code="def solve(a, b):\n    return b\n",
            mutation_kind="cmp_flip",
            epsilon=0.01,
            ci_low=0.01,
            ci_high=0.01,
            n_fail=1,
            n_total=100,
            cert_method="exact_enum",
            sample_fail_witness=(0, 1),
            sample_pass_input=(0, 0),
        )
        for i in range(200)
    ]
    z3_full = {
        "z3_id_syn": {"counts_correct": id_counts, "n_samples": 32},
        "z3_ood_syn": {"counts_correct": ood_counts, "n_samples": 32},
        "z3_id_ref_narrow": {"counts_correct": ref_counts, "n_samples": 16},
    }
    sl = _compute_mid60_slice_metrics(z3_full, idx, idx, grouped_specs, muts)
    assert sl["mid60_indices"] == idx
    assert sl["z3_id_syn_mid60_pass_at_k"]["1"] == pytest.approx(
        mean_pass_at_k([id_counts[i] for i in idx], 32, 1)
    )
    assert sl["z3_id_ref_narrow_mid60_pass_at_k"]["16"] == pytest.approx(
        mean_pass_at_k([ref_counts[i] for i in idx], 16, 16)
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        ("<answer>[1, 2, 3]</answer>", [1, 2, 3]),
        ("<answer>([1, 2], 5)</answer>", [[1, 2], 5]),
        ("<answer>42</answer>", [42]),
        ("<answer>`['a', 'b']`</answer>", ["a", "b"]),
        ("<answer>not valid python (</answer>", None),
    ],
)
def test_colab_runner_parse_pyrefute_witness(text: str, expected: list[Any] | None) -> None:
    assert _parse_pyrefute_witness(text) == expected


# ===========================================================================
# 3. `dr_grpo.py`: Unbiased Dr.GRPO, Faithful NOPO (2611.17287) & Joint T_exec
# ===========================================================================


@pytest.mark.parametrize(
    "rewards",
    [
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 1, 0, 1, 0],
        [1] + [0] * 15,
        [1] * 15 + [0],
    ],
)
def test_dr_grpo_advantages_zero_mean_bounded_and_scale_invariant(rewards: list[int]) -> None:
    """Dr.GRPO advantages sum to 0, stay in [-1, 1], avoid 1/std blowup, and are shift/duplication invariant."""
    adv = compute_dr_grpo_advantages(rewards)
    assert adv.shape == (len(rewards),)
    assert np.isclose(adv.sum(), 0.0, atol=1e-12)
    assert np.all(adv >= -1.0 - 1e-12) and np.all(adv <= 1.0 + 1e-12)

    # Shift invariance: adding constant c leaves advantages unchanged
    adv_shifted = compute_dr_grpo_advantages([r + 7.5 for r in rewards])
    assert np.allclose(adv, adv_shifted, atol=1e-12)

    # Duplicating the group preserves exact per-sample advantages (no group-size std distortion)
    adv_dup = compute_dr_grpo_advantages(rewards + rewards)
    assert np.allclose(adv_dup[: len(rewards)], adv, atol=1e-12)

    # Zero-variance groups yield exact 0.0
    if len(set(rewards)) == 1:
        assert np.allclose(adv, 0.0)


def test_dr_grpo_advantages_empty_input() -> None:
    assert compute_dr_grpo_advantages([]).size == 0


@pytest.mark.parametrize("p_pos_num,g_size", [(1, 8), (2, 8), (4, 8), (7, 8), (1, 4), (3, 4)])
@pytest.mark.parametrize("beta", [0.25, 1.0, 2.5])
def test_nopo_exact_scale_matching_to_drgrpo_at_ref_policy(
    p_pos_num: int, g_size: int, beta: float
) -> None:
    """At pi_theta == pi_0, NOPO gives 0 to positives and exact `-p_pos` to negatives for ALL beta > 0."""
    rewards = [1.0] * p_pos_num + [0.0] * (g_size - p_pos_num)
    lp = [-8.5] * g_size
    lr = [-8.5] * g_size
    out = compute_nopo_loss_and_weights(rewards, lp, lr, beta=beta)
    expected_p_pos = p_pos_num / g_size
    assert out["p_pos"] == pytest.approx(expected_p_pos)
    assert np.allclose(out["effective_advantages"][:p_pos_num], 0.0)
    assert np.allclose(out["effective_advantages"][p_pos_num:], -expected_p_pos)


@pytest.mark.parametrize("delta", [-500.0, -20.0, -2.0, 0.0, 2.0, 20.0, 500.0])
def test_nopo_numerical_stability_and_finite_diff_gradient(delta: float) -> None:
    """NOPO loss stays finite at extreme log-ratios and its gradient matches `-effective_advantages`."""
    rewards = [1.0, 0.0]
    lp = [-5.0, -5.0 + delta]
    lr = [-5.0, -5.0]
    out = compute_nopo_loss_and_weights(rewards, lp, lr, beta=1.0)
    assert math.isfinite(out["loss"])
    assert np.all(np.isfinite(out["effective_advantages"]))
    assert out["effective_advantages"][0] == 0.0
    assert -1.0 <= out["effective_advantages"][1] <= 0.0

    if abs(delta) <= 10.0:
        eps = 1e-6
        l_plus = compute_nopo_loss_and_weights(rewards, [lp[0], lp[1] + eps], lr, beta=1.0)["loss"]
        l_minus = compute_nopo_loss_and_weights(rewards, [lp[0], lp[1] - eps], lr, beta=1.0)["loss"]
        # `loss` is mean over G=2 samples, so d(G * loss)/d(lp[1]) == -effective_advantages[1]
        num_grad = len(rewards) * (l_plus - l_minus) / (2.0 * eps)
        assert num_grad == pytest.approx(-out["effective_advantages"][1], abs=1e-5)


def test_nopo_monotone_suppression_damping_and_edge_groups() -> None:
    """Suppression magnitude decreases strictly as negative policy logp drops below ref; all-0/all-1 -> 0."""
    deltas = [4.0, 1.0, 0.0, -1.0, -4.0, -12.0]
    mags = [
        abs(compute_nopo_loss_and_weights([1, 0], [0.0, d], [0.0, 0.0], beta=1.0)["effective_advantages"][1])
        for d in deltas
    ]
    assert all(mags[i] > mags[i + 1] for i in range(len(mags) - 1))

    assert compute_nopo_loss_and_weights([], [], [])["loss"] == 0.0
    assert compute_nopo_loss_and_weights([1, 1, 1, 1], [-1.0] * 4, [-1.0] * 4)["loss"] == 0.0
    assert compute_nopo_loss_and_weights([0, 0, 0, 0], [-1.0] * 4, [-1.0] * 4)["loss"] == 0.0


def test_compute_group_p_pos_validation_and_microbatch_preservation() -> None:
    assert compute_group_p_pos([], group_size=8).size == 0
    with pytest.raises(ValueError):
        compute_group_p_pos([1, 0, 1], group_size=2)
    with pytest.raises(ValueError):
        compute_group_p_pos([1, 0], group_size=0)
    p = compute_group_p_pos([1, 0, 0, 0, 1, 1, 1, 0], group_size=4)
    assert np.allclose(p, [0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75])


@pytest.mark.parametrize(
    "completion,expected_ok,expected_parsed",
    [
        ('<answer>{"spec": 10, "code": 0}</answer>', True, (10, 0)),
        ("<answer>spec: 10, code: 0</answer>", True, (10, 0)),
        ("<answer>S(x0) = 10, P(x0) = 0</answer>", True, (10, 0)),
        ("<answer>(10, 0)</answer>", True, (10, 0)),
        ("<answer>[10, 0]</answer>", True, (10, 0)),
        ('<answer>{"spec": 0, "code": 10}</answer>', False, (0, 10)),
        ('<answer>{"spec": 10, "code": 10}</answer>', False, (10, 10)),
        ('<answer>{"spec": 0, "code": 0}</answer>', False, (0, 0)),
        ("<answer>invalid</answer>", False, None),
    ],
)
def test_verify_joint_exec_parsing_and_exact_conjunction(
    completion: str, expected_ok: bool, expected_parsed: tuple[int, int] | None
) -> None:
    """P1-G5 Joint T_exec parses all supported formats and requires BOTH S(x0) and P(x0) to match."""
    ref = "def solve(a, b):\n    return a + b if a >= b else a - b\n"
    mut = "def solve(a, b):\n    return a + b if a > b else a - b\n"
    spec = _make_spec(ref, DOM_LIA_2, spec_id="jexec_unit")
    ok, parsed, exp = verify_joint_exec(spec, mut, (5, 5), completion)
    assert ok is expected_ok
    assert parsed == expected_parsed
    assert exp == (10, 0)


def test_parse_joint_exec_answer_negative_values() -> None:
    assert parse_joint_exec_answer('<answer>{"spec": -17, "code": -3}</answer>') == (-17, -3)
    assert parse_joint_exec_answer("S(x0)=-4 and P(x0)=-9") == (-4, -9)
    assert parse_joint_exec_answer("<answer>[-12, -8]</answer>") == (-12, -8)


# ===========================================================================
# 4. `eval/nfl_diagnostic.py` & `eval/stats.py` Mathematical Invariants
# ===========================================================================


@pytest.mark.parametrize(
    "n,c,k",
    [
        (32, 0, 1),
        (32, 0, 32),
        (32, 1, 1),
        (32, 1, 16),
        (32, 1, 32),
        (32, 5, 4),
        (32, 16, 8),
        (32, 31, 2),
        (32, 32, 1),
        (32, 32, 32),
        (128, 3, 16),
        (128, 64, 32),
    ],
)
def test_pass_at_k_exact_hypergeometric_formula(n: int, c: int, k: int) -> None:
    """`pass_at_k(n, c, k)` matches exact `1 - comb(n - c, k) / comb(n, k)` across all regimes."""
    expected = 1.0 - (math.comb(n - c, k) / math.comb(n, k))
    assert pass_at_k(n, c, k) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("c", [0, 1, 2, 5, 16, 31, 32])
def test_pass_at_k_monotone_nondecreasing_in_k(c: int) -> None:
    """For fixed (n, c), pass@k is monotonically non-decreasing in k and bounded in [0, 1]."""
    vals = [pass_at_k(32, c, k) for k in range(1, 33)]
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1))


def test_pass_at_k_monotone_in_c_and_input_validation() -> None:
    for k in (1, 4, 16, 32):
        vals = [pass_at_k(32, c, k) for c in range(0, 33)]
        assert all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1))
    assert mean_pass_at_k([], 32, 1) == 0.0
    with pytest.raises(ValueError, match="k must be >= 1"):
        pass_at_k(32, 1, 0)
    with pytest.raises(ValueError, match="must be >="):
        pass_at_k(8, 1, 16)


@pytest.mark.parametrize(
    "seq,expected",
    [
        ([], 0),
        ([0.0, 0.0, 0.0], 0),
        ([1e-12, -1e-12, 1e-12], 0),
        ([0.1, 0.2, 0.3], 0),
        ([-0.5, 0.0, 0.5], 1),
        ([0.2, -0.1, 0.3, -0.4], 3),
    ],
)
def test_count_sign_variations_exact(seq: list[float], expected: int) -> None:
    assert count_sign_variations(seq) == expected


def test_nfl_diagnostic_identity_crossover_and_escape_regimes() -> None:
    """Verify exact NFL diagnostic behavior on identity, forward-tilt crossover, escape, and validation."""
    base = [0] * 5 + [2] * 5 + [16] * 10
    # 1. Identity policy -> zero delta, zero crossings, rho_0 = 0, no break
    rep_id = compute_nfl_diagnostic(base, base, n_samples=32, ks=(1, 4, 16, 32, 64))
    assert rep_id.ks == [1, 4, 16, 32]
    assert all(v == pytest.approx(0.0) for v in rep_id.delta_pass_at_k.values())
    assert rep_id.empirical_crossings == 0
    assert rep_id.first_crossover_k is None
    assert rep_id.pass32_price_per_pass1 is None
    assert rep_id.order_preserving_spearman_r == 0.0
    assert rep_id.order_preserving_p_value == 1.0
    assert not rep_id.breaks_nfl_frontier
    assert isinstance(rep_id.to_dict(), dict)

    # 2. Pure win-win escape -> negative price per pass@1, breaks_nfl_frontier=True
    win = [3] * 5 + [8] * 5 + [26] * 10
    rep_win = compute_nfl_diagnostic(base, win, n_samples=32)
    assert rep_win.breaks_nfl_frontier
    assert rep_win.pass32_price_per_pass1 is not None and rep_win.pass32_price_per_pass1 < 0
    assert rep_win.hard_half_delta_pass32 > 0
    assert rep_win.first_crossover_k is None

    # 3. Length mismatch -> ValueError
    with pytest.raises(ValueError, match="equal length"):
        compute_nfl_diagnostic([0, 1], [0], n_samples=8)


@pytest.mark.parametrize(
    "cand,expected_pass,expected_has_kl",
    [
        ({"pass1": 0.65, "pass32": 0.85, "kl": 0.12}, True, True),  # strictly above max baseline pass1
        ({"pass1": 0.50, "pass32": 0.83, "kl": 0.08}, True, True),  # beats interpolated & matched envelope by >=0.03
        ({"pass1": 0.50, "pass32": 0.78, "kl": 0.08}, False, True),  # fails margin
        ({"pass1": 0.30, "pass32": 0.85}, True, False),  # below min pass1, no kl field
    ],
)
def test_trajectory_envelope_pareto_check_branches(
    cand: dict[str, float], expected_pass: bool, expected_has_kl: bool
) -> None:
    traj = [
        {"step": 0, "pass1": 0.40, "pass32": 0.80, "kl": 0.00},
        {"step": 50, "pass1": 0.50, "pass32": 0.78, "kl": 0.10},
        {"step": 100, "pass1": 0.60, "pass32": 0.70, "kl": 0.25},
    ]
    res = trajectory_envelope_pareto_check(cand, traj, required_pass32_margin=0.03)
    assert res["passes_h2_envelope_gate"] is expected_pass
    assert (res["kl_matched_margin_pass32"] is not None) is expected_has_kl
    assert res["step50_margin_pass32"] == pytest.approx(cand["pass32"] - 0.78)

    with pytest.raises(ValueError, match="non-empty"):
        trajectory_envelope_pareto_check(cand, [])


def test_stats_bootstrap_permutation_and_mcnemar_invariants() -> None:
    """Verify exact statistical identities, determinism, symmetry, and validation errors."""
    x = [0.2, 0.4, 0.6, 0.8, 1.0, 0.0, 0.3, 0.7]
    # Identical arrays -> 0 diff, 0 width CI, p=1.0
    ci_zero = paired_bootstrap_diff(x, x, n_resamples=500, seed=7)
    assert ci_zero.diff == 0.0 and ci_zero.ci_low == 0.0 and ci_zero.ci_high == 0.0
    assert ci_zero.p_value_perm == 1.0
    assert paired_permutation_test(x, x, n_resamples=500, seed=7) == 1.0

    # Constant shift -> degenerate exact CI at shift
    y = [v + 0.25 for v in x]
    ci_shift = paired_bootstrap_diff(y, x, n_resamples=500, seed=7)
    assert ci_shift.diff == pytest.approx(0.25)
    assert ci_shift.ci_low == pytest.approx(0.25)
    assert ci_shift.ci_high == pytest.approx(0.25)

    # Symmetry & determinism
    ci1 = paired_bootstrap_diff(y, x, strata=["a", "a", "b", "b", "a", "a", "b", "b"], n_resamples=500, seed=11)
    ci2 = paired_bootstrap_diff(y, x, strata=["a", "a", "b", "b", "a", "a", "b", "b"], n_resamples=500, seed=11)
    assert ci1 == ci2
    assert isinstance(ci1.to_dict(), dict)

    with pytest.raises(ValueError):
        paired_bootstrap_diff([], [])
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1.0, 2.0], [1.0, 2.0], strata=["a"])

    # McNemar exact test
    mc_eq = mcnemar_exact_test([1, 0, 1, 0], [1, 0, 1, 0])
    assert mc_eq["discordant"] == 0 and mc_eq["p_value"] == 1.0
    a_bin = [1] * 12 + [0] * 2 + [1] * 5
    b_bin = [0] * 12 + [1] * 2 + [1] * 5
    mc = mcnemar_exact_test(a_bin, b_bin)
    assert mc["n_a_only"] == 12 and mc["n_b_only"] == 2 and mc["net_gain_a_minus_b"] == 10
    assert mc["p_value"] == pytest.approx(float(binomtest(2, 14, p=0.5, alternative="two-sided").pvalue))
    mc_swap = mcnemar_exact_test(b_bin, a_bin)
    assert mc_swap["p_value"] == pytest.approx(mc["p_value"])
    assert mc_swap["net_gain_a_minus_b"] == -10
    with pytest.raises(ValueError):
        mcnemar_exact_test([1, 0], [1])


# ===========================================================================
# 5. `eval/runner.py`: HumanEval+, MBPP+, CRUXEval-I/O & Z3Spec Evaluators
# ===========================================================================


def test_extract_prompt_imports_and_helpers_ignores_docstring_traps() -> None:
    """Docstring prose starting with `from ...` or `import ...` must never be mistaken for code imports."""
    prompt = (
        "from typing import List, Tuple\n"
        "import math\n\n"
        "def helper_sq(x: int) -> int:\n"
        "    return x * x\n\n"
        "def solve_task(xs: List[int]) -> int:\n"
        '    """Compute sum of squares.\n'
        "    from any list of ints, return the total.\n"
        "    import os is mentioned only as prose.\n"
        '    """\n'
    )
    imports, helpers = _extract_prompt_imports_and_helpers(prompt, "solve_task")
    assert imports == ["from typing import List, Tuple", "import math"]
    assert [name for name, _ in helpers] == ["helper_sq"]


@pytest.mark.parametrize(
    "completion,expected",
    [
        # Full def omitting prompt helper & typing import -> auto-injected
        ("```python\ndef solve_task(xs: List[int]) -> int:\n    return sum(helper_sq(x) for x in xs)\n```", True),
        # Body-only indented completion -> assembled with prompt header
        ("```python\n    total = 0\n    for x in xs:\n        total += helper_sq(x)\n    return total\n```", True),
        # Body-only unindented multi-line completion -> auto-indented cleanly
        ("```python\ntotal = 0\nfor x in xs:\n    total += helper_sq(x)\nreturn total\n```", True),
        # Wrong implementation
        ("```python\ndef solve_task(xs):\n    return 0\n```", False),
        # Empty completion
        ("   ", False),
        # Malicious import rejected despite trusted_test_harness=True
        ("```python\nimport os\ndef solve_task(xs):\n    return sum(helper_sq(x) for x in xs)\n```", False),
    ],
)
def test_grade_humaneval_plus_assembly_helpers_and_security(completion: str, expected: bool) -> None:
    row = {
        "entry_point": "solve_task",
        "prompt": (
            "from typing import List\n\n"
            "def helper_sq(x: int) -> int:\n"
            "    return x * x\n\n"
            "def solve_task(xs: List[int]) -> int:\n"
            '    """Sum squares.\n'
            "    from empty list return 0.\n"
            '    """\n'
        ),
        "test": (
            "def check(candidate):\n"
            "    assert candidate([1, 2, 3]) == 14\n"
            "    assert candidate([]) == 0\n"
        ),
    }
    assert "solve_task" in build_humaneval_plus_prompt(row)
    assert grade_humaneval_plus(row, completion, timeout_sec=2.0) is expected


@pytest.mark.parametrize(
    "completion,expected",
    [
        ("```python\ndef hyp(a, b):\n    return round(math.hypot(a, b), 2)\n```", True),
        ("```python\ndef hyp(a, b):\n    return 5.0\n```", False),
        ("", False),
        ("```python\nimport subprocess\ndef hyp(a, b):\n    return 5.0\n```", False),
    ],
)
def test_grade_mbpp_plus_and_prompt_leakage_guard(completion: str, expected: bool) -> None:
    row = {
        "prompt": "Compute hypotenuse rounded to 2 decimals.",
        "test_imports": ["import math"],
        "test_list": ["assert hyp(3, 4) == 5.0", "assert hyp(5, 12) == 13.0"],
        "test": "assert hyp(3, 4) == 5.0\nassert hyp(5, 12) == 13.0\n",
    }
    p = build_mbpp_plus_prompt(row)
    assert "assert hyp(3, 4) == 5.0" in p
    assert "assert hyp(5, 12) == 13.0" not in p
    assert "Example test:" not in build_mbpp_plus_prompt({"prompt": "No tests", "test_list": []})
    assert grade_mbpp_plus(row, completion, timeout_sec=2.0) is expected


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (True, True, True),
        (True, 1, False),
        (False, 0, False),
        ((1, 2), (1, 2), True),
        ((1, 2), [1, 2], False),
        ({1: "a"}, {1: "a"}, True),
        ({1: "a"}, {"1": "a"}, False),
        ({1: True}, {1: 1}, False),
        ({1, 2}, {2, 1}, True),
        ({True}, {1}, False),
        (b"abc", b"abc", True),
        (b"abc", "abc", False),
        (None, None, True),
    ],
)
def test_strict_literal_eq_matrix(a: Any, b: Any, expected: bool) -> None:
    assert _strict_literal_eq(a, b) is expected


@pytest.mark.parametrize(
    "exp_repr,completion,expected",
    [
        ("42", "<answer>42</answer>", True),
        ("42", "<answer>```python\n42\n```</answer>", True),
        ("42", "<answer>`42`</answer>", True),
        ("(1, 'a')", "<answer>(1, 'a')</answer>", True),
        ("(1, 'a')", "<answer>[1, 'a']</answer>", False),
        ("True", "<answer>1</answer>", False),
        ("None", "<answer>None</answer>", True),
        ("raw_unparseable", "<answer>raw_unparseable</answer>", True),
    ],
)
def test_grade_cruxeval_o_matrix(exp_repr: str, completion: str, expected: bool) -> None:
    assert grade_cruxeval_o(exp_repr, completion) is expected


@pytest.mark.parametrize(
    "code,exp_repr,completion,expected",
    [
        ("def f(x, y):\n    return x * 10 + y\n", "34", "<answer>f(3, 4)</answer>", True),
        ("def f(x, y):\n    return x * 10 + y\n", "34", "<answer>[3, 4]</answer>", True),
        ("def f():\n    return 7\n", "7", "<answer>[]</answer>", True),
        ("not_a_func = 1\n", "7", "<answer>1</answer>", False),
        ("def f(x):\n    return x\n", "invalid_repr(", "<answer>1</answer>", False),
        ("def f(x):\n    return x\n", "1", "<answer></answer>", False),
    ],
)
def test_grade_cruxeval_i_edge_cases_matrix(
    code: str, exp_repr: str, completion: str, expected: bool
) -> None:
    assert grade_cruxeval_i(code, exp_repr, completion, timeout_sec=1.5) is expected


def test_evaluate_z3spec_synthesis_and_falsification_batch_graders() -> None:
    """Batch evaluators cache duplicate completions, compute pass@k accurately, and flag length mismatches."""
    ref = "def solve(a, b):\n    return a + b if a >= b else a - b\n"
    mut = "def solve(a, b):\n    return a + b if a > b else a - b\n"
    spec = _make_spec(ref, DOM_LIA_2, spec_id="batch_s0")

    good = f"```python\n{ref}```"
    bad = "```python\ndef solve(a, b):\n    return 0\n```"
    syn_res = evaluate_z3spec_synthesis_completions([spec], [[good, good, bad, bad]], ks=(1, 2, 4, 8))
    assert syn_res["counts_correct"] == [2]
    assert syn_res["n_samples"] == 4
    assert syn_res["z3_fallback_rate"] == 0.0
    assert syn_res["pass_at_k"]["1"] == pytest.approx(0.5)
    assert syn_res["pass_at_k"]["4"] == pytest.approx(1.0)
    assert "8" not in syn_res["pass_at_k"]

    with pytest.raises(ValueError, match="length mismatch"):
        evaluate_z3spec_synthesis_completions([spec], [])

    m_item = MutantItem(
        mutant_id="batch_s0__narrow",
        spec_id="batch_s0",
        band="narrow",
        mutant_code=mut,
        mutation_kind="cmp_flip",
        epsilon=0.03,
        ci_low=0.03,
        ci_high=0.03,
        n_fail=32,
        n_total=1024,
        cert_method="exact_enum",
        sample_fail_witness=(5, 5),
        sample_pass_input=(5, 2),
    )
    ref_res = evaluate_z3spec_falsification_completions(
        [spec],
        [m_item],
        [['<answer>{"a": 5, "b": 5}</answer>', '<answer>{"a": 5, "b": 2}</answer>']],
        ks=(1, 2),
    )
    assert ref_res["counts_correct"] == [1]
    assert ref_res["pass_at_k"]["1"] == pytest.approx(0.5)
    assert ref_res["pass_at_k"]["2"] == pytest.approx(1.0)


# ===========================================================================
# 6. `envs/sandbox.py`: Static AST Audit & Subprocess Isolation
# ===========================================================================


@pytest.mark.parametrize(
    "blocked_code",
    [
        "import sys\ndef f(x): return 1\n",
        "import socket\ndef f(x): return 1\n",
        "import pathlib\ndef f(x): return 1\n",
        "import ctypes\ndef f(x): return 1\n",
        "import pickle\ndef f(x): return 1\n",
        "import importlib\ndef f(x): return 1\n",
        "import operator\ndef f(x): return operator.attrgetter('__class__.__base__.__subclasses__')(())\n",
        "from operator import attrgetter\ndef f(x): return attrgetter('__class__')(x)\n",
        "from . import helper\ndef f(x): return 1\n",
        "import math as __m__\ndef f(x): return 1\n",
        "from math import __doc__\ndef f(x): return 1\n",
        "def __sneaky__(x): return x\n",
        "def f(__arg__): return 1\n",
        "def f(x): return compile('1', '<x>', 'eval')\n",
        "def f(x): return globals()\n",
        "def f(x): return locals()\n",
        "def f(x): return setattr(x, 'a', 1)\n",
        "def f(x): return delattr(x, 'a')\n",
        "def f(x): return vars()\n",
        "def f(x): return breakpoint()\n",
        "class Evil:\n    pass\n",
        "class Solution(object):\n    def f(self, x): return x\n",
        "def f(x):\n    return 1 +\n",  # SyntaxError -> ASTSafetyError
    ],
)
def test_sandbox_ast_rejects_all_forbidden_constructs(blocked_code: str) -> None:
    with pytest.raises(ASTSafetyError):
        check_ast_safety(blocked_code, allow_class_solution=True)


def test_sandbox_ast_allows_all_whitelisted_imports_and_respects_solution_flag() -> None:
    for mod in sorted(ALLOWED_IMPORTS):
        src = f"import {mod}\ndef f(x):\n    return x\n"
        assert isinstance(check_ast_safety(src, allow_class_solution=False), ast.Module)

    sol_src = "class Solution:\n    def f(self, x):\n        return x + 1\n"
    assert isinstance(check_ast_safety(sol_src, allow_class_solution=True), ast.Module)
    with pytest.raises(ASTSafetyError, match="Disallowed class"):
        check_ast_safety(sol_src, allow_class_solution=False)


def test_sandbox_runtime_dispatch_errors_and_fast_timeout() -> None:
    """Verify scalar/dict inputs, runtime error classification, entry-point lookup, and timeout isolation."""
    # Scalar & kwargs input dispatch + whitelisted collections/itertools/math
    code = (
        "import collections, math\n"
        "def compute(a, b=2):\n"
        "    c = collections.Counter([a, b, a])\n"
        "    return c[a] + math.gcd(a, b)\n"
    )
    r_kw = run_in_sandbox(code, "compute", [{"a": 6, "b": 4}, {"a": 4}], timeout_sec=1.5)
    assert r_kw.ok and r_kw.results == [4, 4]

    r_scalar = run_in_sandbox("def inc(x):\n    return (x, x + 1)\n", "inc", [5], timeout_sec=1.5)
    assert r_scalar.ok and r_scalar.results == [[5, 6]]  # tuples serialize cleanly to lists

    # Runtime ZeroDivisionError -> ok=False, not ast_rejected, not timed_out
    r_zdiv = run_in_sandbox("def f(x):\n    return 1 // x\n", "f", [[0]], timeout_sec=1.5)
    assert not r_zdiv.ok and not r_zdiv.ast_rejected and not r_zdiv.timed_out
    assert r_zdiv.error and r_zdiv.error.startswith("RuntimeError: ZeroDivisionError")

    # Multiple unrelated functions -> EntryPointNotFound
    r_missing = run_in_sandbox("def a(x): return x\ndef b(x): return x\n", "missing_fn", [[1]], timeout_sec=1.5)
    assert not r_missing.ok and r_missing.error == "EntryPointNotFound: missing_fn"

    # Fast timeout isolation
    r_to = run_in_sandbox("def f(x):\n    while True:\n        x += 1\n", "f", [[0]], timeout_sec=0.15)
    assert not r_to.ok and (r_to.timed_out or r_to.error is not None)


# ===========================================================================
# 7. `rl/prompts.py`: SmolLM3 / Qwen3 / Qwen2.5 & Blind-Spec Isolation
# ===========================================================================


@pytest.mark.parametrize(
    "model_id,exp_smol,exp_q3",
    [
        ("HuggingFaceTB/SmolLM3-3B", True, False),
        ("local/smollm3-instruct", True, False),
        ("Qwen/Qwen3-4B", False, True),
        ("qwen/qwen3-1.7b", False, True),
        ("Qwen/Qwen2.5-Coder-1.5B-Instruct", False, False),
    ],
)
def test_model_family_detectors(model_id: str, exp_smol: bool, exp_q3: bool) -> None:
    assert is_smollm3_model(model_id) is exp_smol
    assert is_qwen3_model(model_id) is exp_q3


@pytest.mark.parametrize("fake_date", ["01 January 2026", "15 July 2026", "31 December 2026", "06 December 2026"])
def test_smollm3_zero_date_drift_and_custom_system_override(fake_date: str) -> None:
    """SmolLM3 prompts stay bit-identical across calendar dates and enforce /system_override + /no_think."""
    tmpl = jinja2.Template(
        "{%- set sys = messages[0]['content'] -%}"
        "{%- if '/system_override' in sys -%}"
        "SYS:{{ sys.replace('/system_override', '').replace('/no_think', '').strip() }}|"
        "{%- else -%}"
        "DATE:{{ strftime_now('%d %B %Y') }}|SYS:{{ sys }}|"
        "{%- endif -%}"
        "THINK:{{ enable_thinking }}|USR:{{ messages[1]['content'] }}"
    )

    class _MockTok:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = True,
        ) -> str:
            return tmpl.render(messages=messages, enable_thinking=enable_thinking, strftime_now=lambda _: fake_date)

    rendered = format_chat_prompt(_MockTok(), "Find x*", "HuggingFaceTB/SmolLM3-3B")
    assert "Today Date: 01 January 2026" in rendered
    assert "Reasoning Mode: /no_think" in rendered
    assert "THINK:False" in rendered
    assert "__POPPER_SMOLLM3_NO_THINK__" not in rendered
    if fake_date != "01 January 2026":
        assert fake_date not in rendered

    # Custom system_prompt lacking `/system_override` must automatically prepend static override!
    custom = format_chat_prompt(_MockTok(), "Hi", "HuggingFaceTB/SmolLM3-3B", system_prompt="Extra rule.")
    assert "Today Date: 01 January 2026" in custom and "Extra rule." in custom


def test_qwen3_no_think_and_typeerror_fallback_and_qwen25() -> None:
    """Qwen3 sets `enable_thinking=False` (with TypeError fallback); Qwen2.5 omits `enable_thinking`."""
    calls: list[dict[str, Any]] = []

    class _RecordTok:
        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
            calls.append({"messages": messages, "kwargs": dict(kwargs)})
            return f"RENDERED:{messages[0]['content']}|{messages[1]['content']}"

    class _NoThinkArgTok:
        def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            return f"FALLBACK:{messages[1]['content']}"

    format_chat_prompt(_RecordTok(), "U1", "Qwen/Qwen3-4B")
    assert calls[-1]["kwargs"].get("enable_thinking") is False
    assert calls[-1]["messages"][0]["content"] == SYSTEM_PROMPT_DEFAULT

    format_chat_prompt(_RecordTok(), "U2", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
    assert "enable_thinking" not in calls[-1]["kwargs"]

    assert format_chat_prompt(_NoThinkArgTok(), "U3", "Qwen/Qwen3-4B") == "FALLBACK:U3"
    assert format_chat_prompt(_NoThinkArgTok(), "U4", "HuggingFaceTB/SmolLM3-3B") == "FALLBACK:U4"


def test_prompts_blind_spec_hides_spec_completely() -> None:
    """`blind_spec=True` must omit every word of `spec.description` while retaining domain and mutant."""
    secret_phrase = "UNIQUE_SPEC_CONTRACT_SENTINEL_7429"
    spec = SpecItem(
        spec_id="blind_unit",
        split="test",
        family="piecewise_lia",
        entry_point="solve",
        domain=DOM_LIA_2,
        description=f"Compute {secret_phrase} for inputs.",
        reference_code="def solve(a, b):\n    return a + b\n",
        depth=1,
    )
    mut = "def solve(a, b):\n    return a - b\n"

    p_open = build_falsify_prompt(spec, mut, blind_spec=False)
    p_blind = build_falsify_prompt(spec, mut, blind_spec=True)
    assert secret_phrase in p_open
    assert secret_phrase not in p_blind
    assert spec.domain.describe() in p_blind
    assert "return a - b" in p_blind
    assert '"a": <int>, "b": <int>' in p_blind

    p_syn = build_synthesis_prompt(spec)
    assert secret_phrase in p_syn and "def solve(a, b):" in p_syn
    p_exec = build_exec_prompt(spec, mut, (3, -4))
    assert secret_phrase in p_exec and "(a=3, b=-4)" in p_exec

    class _SimpleTok:
        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
            return messages[-1]["content"]

    assert format_syn_prompt(_SimpleTok(), spec, "Qwen/Qwen2.5-Coder-1.5B-Instruct") == p_syn


# ===========================================================================
# 8. `checkpoints.py`, `manifest.py`, Live Manifest & Precomputed Bundles
# ===========================================================================


def test_wall_clock_guard_atomic_json_and_rng_restore(tmp_path: Path) -> None:
    """Verify WallClockGuard thresholds, atomic JSON SHA-256 parity, and exact RNG state restoration."""
    now = time.monotonic()
    g_fresh = WallClockGuard(limit_sec=2400.0, started_monotonic=now - 100.0)
    assert 99.0 <= g_fresh.elapsed_sec <= 105.0
    assert 2295.0 <= g_fresh.remaining_sec <= 2301.0
    assert not g_fresh.should_stop(reserve_sec=180.0)

    g_near = WallClockGuard(limit_sec=2400.0, started_monotonic=now - 2250.0)
    assert g_near.should_stop(reserve_sec=180.0)

    g_over = WallClockGuard(limit_sec=100.0, started_monotonic=now - 500.0)
    assert g_over.remaining_sec == 0.0
    assert g_over.should_stop(reserve_sec=0.0)

    # Atomic JSON write + sha256_file parity + zero leftover tmp files
    target = tmp_path / "nested" / "state.json"
    d1 = atomic_write_json(target, {"b": 2, "a": 1})
    assert d1 == sha256_file(target)
    d2 = atomic_write_json(target, {"a": 1, "b": 3})
    assert d2 != d1 and d2 == sha256_file(target)
    assert [p.name for p in target.parent.iterdir()] == ["state.json"]

    # RNG state capture & exact restore
    random.seed(1234)
    np.random.seed(1234)
    st = capture_rng_state()
    py_seq1 = [random.random() for _ in range(5)]
    np_seq1 = np.random.random(5).tolist()
    restore_rng_state(st)
    py_seq2 = [random.random() for _ in range(5)]
    np_seq2 = np.random.random(5).tolist()
    assert py_seq1 == py_seq2
    assert np_seq1 == np_seq2


@pytest.mark.parametrize("missing_key", list(REQUIRED_MANIFEST_KEYS))
def test_manifest_validate_rejects_every_missing_required_key(missing_key: str) -> None:
    payload: dict[str, Any] = {
        "run_id": "r1",
        "git_sha": "abc1234",
        "model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "arm": "forward_only",
        "seed": 42,
        "gpu_type": "A100",
        "cu_spent": 1.0,
        "metrics": {},
        "per_item_outcomes": {},
    }
    del payload[missing_key]
    errs = validate_manifest(payload)
    assert any(missing_key in e for e in errs)


@pytest.mark.parametrize(
    "field,bad_val,expected_substr",
    [
        ("seed", "42", "seed must be an int"),
        ("cu_spent", "1.5", "cu_spent must be numeric"),
        ("metrics", [], "metrics must be a dict"),
        ("per_item_outcomes", [], "per_item_outcomes must be a dict"),
    ],
)
def test_manifest_validate_rejects_wrong_field_types(
    field: str, bad_val: Any, expected_substr: str
) -> None:
    payload: dict[str, Any] = {
        "run_id": "r1",
        "git_sha": "abc1234",
        "model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "arm": "forward_only",
        "seed": 42,
        "gpu_type": "A100",
        "cu_spent": 1.0,
        "metrics": {},
        "per_item_outcomes": {},
    }
    payload[field] = bad_val
    errs = validate_manifest(payload)
    assert any(expected_substr in e for e in errs)


@pytest.mark.parametrize(
    "synthetic_secret",
    [
        "contact " + "tester" + "@" + "gmail.com",
        "key=" + "AIza" + ("A" * 35),
        "tok=" + "ghp_" + ("x" * 24),
        "api=" + "sk-" + ("y" * 24),
        "slack=" + "xoxb-" + "123456-abcdef",
        "-----" + "BEGIN " + "RSA PRIVATE KEY" + "-----",
    ],
)
def test_manifest_privacy_gate_catches_all_secret_classes(synthetic_secret: str, tmp_path: Path) -> None:
    """All 6 privacy/secret classes are caught by `check_manifest_privacy` and blocked before write."""
    assert len(check_manifest_privacy(synthetic_secret)) >= 1
    payload = {
        "run_id": "r_priv",
        "git_sha": "abc",
        "model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "arm": "forward_only",
        "seed": 42,
        "gpu_type": "A100",
        "cu_spent": 1.0,
        "metrics": {"leak": synthetic_secret},
        "per_item_outcomes": {},
    }
    with pytest.raises(ValueError, match="Privacy"):
        write_verified_manifest(tmp_path / "blocked.json", payload)


def test_live_base_qwen15b_manifest_schema_sha256_and_passk_consistency() -> None:
    """Verify the live `results/manifests/base_qwen15b.json` passes schema, privacy, SHA-256 & pass@k math."""
    if not LIVE_MANIFEST_PATH.is_file():
        pytest.skip("Live manifest base_qwen15b.json not present in checkout")

    raw_text = LIVE_MANIFEST_PATH.read_text(encoding="utf-8")
    assert check_manifest_privacy(raw_text) == []
    data = json.loads(raw_text)
    assert validate_manifest(data) == []

    recorded = data["content_sha256"]
    assert isinstance(recorded, str) and len(recorded) == 64
    payload = dict(data)
    payload.pop("content_sha256", None)
    canonical = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert computed == recorded

    # Verify reported pass@k numbers match exact unbiased estimator over counts_correct!
    final_z3 = data["metrics"]["final_z3"]
    eval_mode = data["metrics"].get("final_eval_mode", "full200_n32")
    expected_n_items = 200 if eval_mode == "full200_n32" else (100 if eval_mode == "strat100_n32" else 60)
    for split_key in ("z3_id_syn", "z3_ood_syn", "z3_id_ref_narrow"):
        section = final_z3[split_key]
        counts = section["counts_correct"]
        n_samp = int(section["n_samples"])
        assert len(counts) == expected_n_items
        for k_str, reported_val in section["pass_at_k"].items():
            assert reported_val == pytest.approx(mean_pass_at_k(counts, n_samp, int(k_str)), abs=1e-9)


@pytest.fixture(scope="module")
def z3spec_bundle() -> dict[str, Any]:
    path = DATA_DIR / "z3spec_1000.json"
    if not path.is_file():
        pytest.skip("Precomputed z3spec_1000.json not present")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pyrefute_tasks() -> list[PyRefuteTask]:
    path = DATA_DIR / "pyrefute_600.json"
    if not path.is_file():
        pytest.skip("Precomputed pyrefute_600.json not present")
    return load_pyrefute_dataset(path)


def test_z3spec_bundle_disjointness_family_balance_and_mutant_soundness(
    z3spec_bundle: dict[str, Any],
) -> None:
    """Verify Z3Spec-1000 precomputed bundle split disjointness, family balance, and certified mutant witnesses."""
    splits = z3spec_bundle["splits"]
    assert len(splits["train_syn"]) == 400
    assert len(splits["train_ref"]) == 400
    assert len(splits["train_all"]) == 800
    assert len(splits["id_test"]) == 200
    assert len(splits["ood_test"]) == 200
    assert [s["spec_id"] for s in splits["train_all"]] == (
        [s["spec_id"] for s in splits["train_syn"]] + [s["spec_id"] for s in splits["train_ref"]]
    )

    # Zero spec_id or reference_code overlap across disjoint splits
    disjoint_keys = ("train_syn", "train_ref", "id_test", "ood_test")
    all_ids = [s["spec_id"] for k in disjoint_keys for s in splits[k]]
    all_codes = [s["reference_code"] for k in disjoint_keys for s in splits[k]]
    assert len(set(all_ids)) == len(all_ids) == 1200
    assert len(set(all_codes)) == len(all_codes) == 1200

    # Exact 5-family balance in every split
    expected_fams = {"piecewise_lia", "modular_arith", "bitvector_8", "interval_clamp", "bounded_loop"}
    for k, exp_per_fam in (("train_syn", 80), ("train_ref", 80), ("id_test", 40), ("ood_test", 40)):
        counts: dict[str, int] = {}
        for s in splits[k]:
            counts[s["family"]] = counts.get(s["family"], 0) + 1
        assert set(counts.keys()) == expected_fams
        assert all(v == exp_per_fam for v in counts.values()), (k, counts)

    # All mutants satisfy band CI invariants and valid foreign keys; spot-check witness soundness
    spec_map = {s["spec_id"]: SpecItem.from_dict(s) for k in ("train_all", "id_test") for s in splits[k]}
    for mut_group in ("mutants_train_all", "mutants_id_test"):
        for band, (lo, hi) in EPSILON_BANDS.items():
            mut_list = z3spec_bundle[mut_group][band]
            assert len(mut_list) >= 150
            for idx, m_raw in enumerate(mut_list):
                m = MutantItem.from_dict(m_raw)
                assert m.spec_id in spec_map
                assert lo <= m.ci_low <= m.epsilon <= m.ci_high <= hi
                assert 0 < m.n_fail < m.n_total
                # Spot-check every 25th mutant's sample fail & pass witnesses under ast_eval_function
                if idx % 25 == 0:
                    sp = spec_map[m.spec_id]
                    ok_f, _ = verify_witness(sp, m.mutant_code, m.sample_fail_witness)
                    ok_p, _ = verify_witness(sp, m.mutant_code, m.sample_pass_input)
                    assert ok_f and not ok_p, m.mutant_id


def test_pyrefute_bundle_disjointness_safety_and_schema(pyrefute_tasks: list[PyRefuteTask]) -> None:
    """Verify PyRefute-600 bundle unique IDs, zero train/test AST & prompt overlap, AST safety, and vector schema."""
    import re

    assert len(pyrefute_tasks) == 483
    assert sum(1 for t in pyrefute_tasks if t.split == "train") == 340
    assert sum(1 for t in pyrefute_tasks if t.split == "test") == 143
    assert sum(1 for t in pyrefute_tasks if t.source == "mbpp_disjoint") == 222
    assert sum(1 for t in pyrefute_tasks if t.source == "leetcode") == 261
    assert sum(1 for t in pyrefute_tasks if t.mutant_code is not None) == 318
    ids = [t.task_id for t in pyrefute_tasks]
    assert len(set(ids)) == len(ids) == 483

    train_ids = {t.task_id for t in pyrefute_tasks if t.split == "train"}
    test_ids = {t.task_id for t in pyrefute_tasks if t.split == "test"}
    assert train_ids and test_ids and train_ids.isdisjoint(test_ids)

    lc_train_hashes = {t.ast_hash for t in pyrefute_tasks if t.source == "leetcode" and t.split == "train"}
    lc_test_hashes = {t.ast_hash for t in pyrefute_tasks if t.source == "leetcode" and t.split == "test"}
    mbpp_hashes = {t.ast_hash for t in pyrefute_tasks if t.source == "mbpp_disjoint"}
    assert lc_train_hashes and lc_test_hashes and mbpp_hashes
    assert lc_train_hashes.isdisjoint(lc_test_hashes), "LeetCode train/test AST hash leakage!"
    assert (lc_train_hashes | lc_test_hashes).isdisjoint(mbpp_hashes), "Cross-source AST hash leakage!"

    # Strict P1-4 invariant: EXACTLY 0 train<->test and 0 intra-split AST-hash or normalized-prompt duplicates.
    train_hashes = {t.ast_hash for t in pyrefute_tasks if t.split == "train"}
    test_hashes = {t.ast_hash for t in pyrefute_tasks if t.split == "test"}
    assert train_hashes.isdisjoint(test_hashes), "Train/test AST hash leakage!"
    assert len({t.ast_hash for t in pyrefute_tasks}) == len(pyrefute_tasks), "Intra-split AST hash duplicate!"

    def _norm_prompt(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower())

    train_prompts = {_norm_prompt(t.prompt) for t in pyrefute_tasks if t.split == "train"}
    test_prompts = {_norm_prompt(t.prompt) for t in pyrefute_tasks if t.split == "test"}
    assert train_prompts.isdisjoint(test_prompts), "Train/test normalized prompt overlap!"
    assert len({_norm_prompt(t.prompt) for t in pyrefute_tasks}) == len(pyrefute_tasks), "Duplicate normalized prompt!"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for t in pyrefute_tasks:
            assert t.source in ("leetcode", "mbpp_disjoint")
            assert t.split in ("train", "test")
            assert len(t.frozen_inputs) > 0 and len(t.frozen_inputs) == len(t.frozen_outputs)
            assert isinstance(check_ast_safety(t.reference_code, allow_class_solution=True), ast.Module)
            if t.mutant_code is not None:
                assert t.mutant_fail_input is not None
    # Round-trip check on first task
    assert PyRefuteTask.from_dict(pyrefute_tasks[0].to_dict()) == pyrefute_tasks[0]


# ===========================================================================
# 9. `envs/mutants.py` & `envs/pyrefute.py` Statistical & Structural Helpers
# ===========================================================================


@pytest.mark.parametrize(
    "k,n,alpha",
    [
        (0, 100, 0.01),
        (100, 100, 0.01),
        (10, 1000, 0.01),
        (50, 100, 0.05),
        (0, 0, 0.01),
    ],
)
def test_clopper_pearson_ci_bounds_and_width(k: int, n: int, alpha: float) -> None:
    lo, hi = clopper_pearson_ci(k, n, alpha=alpha)
    assert 0.0 <= lo <= hi <= 1.0
    if n == 0:
        assert (lo, hi) == (0.0, 1.0)
    else:
        p_hat = k / n
        assert lo <= p_hat <= hi
        if k == 0:
            assert lo == 0.0
        if k == n:
            assert hi == 1.0
    # Larger sample size narrows CI around same proportion
    lo_s, hi_s = clopper_pearson_ci(10, 100, alpha=0.01)
    lo_l, hi_l = clopper_pearson_ci(100, 1000, alpha=0.01)
    assert (hi_l - lo_l) < (hi_s - lo_s)


def test_certify_failure_rate_exact_enum_vs_mc_path() -> None:
    """Small domain uses `exact_enum` (zero CI width); >65,536 domain uses `mc_100k_cp99` with CP99 CI."""
    ref = "def solve(a, b):\n    return 1 if a >= b else 0\n"
    mut = "def solve(a, b):\n    return 1 if a > b else 0\n"

    small_spec = _make_spec(ref, DomainBox(("a", "b"), (0, 0), (9, 9), logic="QF_LIA"), spec_id="cert_small")
    c_exact = certify_failure_rate(small_spec, mut, seed=1)
    assert c_exact.method == "exact_enum"
    assert c_exact.n_total == 100 and c_exact.n_fail == 10
    assert c_exact.epsilon == pytest.approx(0.10)
    assert c_exact.ci_low == c_exact.epsilon == c_exact.ci_high
    assert c_exact.sample_fail_witness is not None and c_exact.sample_fail_witness[0] == c_exact.sample_fail_witness[1]

    large_spec = _make_spec(ref, DomainBox(("a", "b"), (0, 0), (300, 300), logic="QF_LIA"), spec_id="cert_large")
    c_mc = certify_failure_rate(large_spec, mut, mc_samples=2000, seed=42)
    assert c_mc.method == "mc_100k_cp99"
    assert c_mc.n_total == 2000
    assert c_mc.ci_low <= c_mc.epsilon <= c_mc.ci_high and c_mc.ci_low < c_mc.ci_high


def test_normalized_ast_hash_invariance_and_sensitivity() -> None:
    """`normalized_ast_hash` ignores comments/docstrings/whitespace, detects semantic edits, handles syntax errors."""
    c1 = "def f(x):\n    '''doc'''\n    # comment\n    return x + 1\n"
    c2 = "def f(x):\n    return x+1\n"
    c3 = "def f(x):\n    return x + 2\n"
    assert normalized_ast_hash(c1) == normalized_ast_hash(c2)
    assert normalized_ast_hash(c1) != normalized_ast_hash(c3)
    h_bad = normalized_ast_hash("def broken(:\n")
    assert isinstance(h_bad, str) and len(h_bad) == 64


@pytest.mark.parametrize(
    "code,entry,expected",
    [
        ("class Solution:\n    def f(self, nums: list[int], k: int) -> int:\n        return sum(nums) + k\n", "f", True),
        ("class Solution:\n    def f(self, a: dict[str, int]) -> bool:\n        return bool(a)\n", "f", True),
        ("class Solution:\n    def f(self, x: Optional[int]) -> Optional[int]:\n        return x\n", "f", True),
        ("class Solution:\n    def f(self, node: ListNode) -> int:\n        return 0\n", "f", False),
        ("class Solution:\n    def f(self, root: TreeNode) -> int:\n        return 0\n", "f", False),
        ("class Solution:\n    def f(self, ni: NestedInteger) -> int:\n        return 0\n", "f", False),
        ("class Solution:\n    def f(self, a: int, b: int, c: int, d: int, e: int) -> int:\n        return a\n", "f", False),
        ("class Solution:\n    def f(self) -> int:\n        return 0\n", "f", False),
        ("class Solution:\n    def f(self, x: CustomThing) -> int:\n        return 0\n", "f", False),
        ("import os\nclass Solution:\n    def f(self, x: int) -> int:\n        return x\n", "f", False),
    ],
)
def test_is_primitive_leetcode_task_filter_matrix(code: str, entry: str, expected: bool) -> None:
    assert is_primitive_leetcode_task(code, entry_point=entry) is expected


def test_unwrap_solution_method_and_zero_overlap_detector() -> None:
    """`unwrap_solution_method` preserves top-level defs and wraps `class Solution` cleanly; overlap detector flags hits."""
    top = "def add(a, b):\n    return a + b\n"
    assert unwrap_solution_method(top, "add") == top

    cls_code = (
        "class Solution:\n"
        "    def _helper(self, x):\n"
        "        return x * 2\n"
        "    def solve(self, a, b):\n"
        "        return self._helper(a) + b\n"
    )
    unwrapped = unwrap_solution_method(cls_code, "solve")
    assert "def solve(a, b):\n    return Solution().solve(a, b)\n" in unwrapped
    sb = run_in_sandbox(unwrapped, "solve", [[3, 4]], timeout_sec=1.5, unwrap_solution=True)
    assert sb.ok and sb.results == [10]

    # Overlap detector catches BOTH task_id and ast_hash collisions
    overlap_task = PyRefuteTask(
        task_id="mbpp_11",
        source="mbpp_disjoint",
        split="train",
        entry_point="add",
        prompt="add",
        reference_code=top,
        ast_hash=normalized_ast_hash(top),
        frozen_inputs=[[1, 2]],
        frozen_outputs=[3],
    )
    rep = verify_zero_overlap_against_evalplus(
        [overlap_task],
        [{"task_id": "Mbpp/11", "code": top}],
        [],
    )
    assert not rep["zero_leakage_ok"]
    assert rep["id_overlaps"] == ["mbpp_11"]
    assert rep["hash_overlaps"] == ["mbpp_11"]
    assert filter_disjoint_mbpp([{"task_id": 11, "code": top}], [{"task_id": "Mbpp/11", "code": top}]) == []
