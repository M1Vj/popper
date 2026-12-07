"""Suite 1: Z3Spec-1000 equivalence soundness, Python floor-div/mod, 128-vector fallback & epsilon bands."""

from __future__ import annotations

import pytest

from popper.envs.mutants import (
    EPSILON_BANDS,
    audit_blind_heuristic_leakage,
    certify_failure_rate,
    generate_mutant_for_spec,
    generate_mutants_for_split_all_bands,
)
from popper.envs.z3spec import (
    DomainBox,
    SpecItem,
    ast_eval_function,
    generate_z3spec_splits,
    verify_synthesis,
    verify_witness,
)


def test_python_negative_floor_div_and_mod_exact_z3_match() -> None:
    """P0-G6: Python floor division `//` and `%` (including negative divisors) must match Z3 QF_LIA exactly."""
    domain = DomainBox(("a", "b"), (-16, -16), (15, 15), logic="QF_LIA")
    ref = (
        "def solve(a, b):\n"
        "    return (a // 3) + (b % 3) + (a // -5) + (b % -5)\n"
    )
    spec = SpecItem("neg_fdiv", "test", "modular_arith", "solve", domain, "neg fdiv", ref, 1)

    # Semantically equivalent re-expression
    cand_eq = (
        "def solve(a, b):\n"
        "    q1 = a // 3\n"
        "    r1 = b % 3\n"
        "    q2 = a // -5\n"
        "    r2 = b % -5\n"
        "    return q1 + q2 + r1 + r2\n"
    )
    res_eq = verify_synthesis(spec, cand_eq)
    assert res_eq.passed, f"Expected UNSAT equivalence, got {res_eq}"
    assert res_eq.verifier == "z3_unsat"
    assert not res_eq.used_fallback

    # Subtle negative-number bug (truncation toward zero instead of floor-div)
    cand_trunc = (
        "def solve(a, b):\n"
        "    q1 = int(a // 3) if a >= 0 else -((-a) // 3)\n"
        "    return q1 + (b % 3) + (a // -5) + (b % -5)\n"
    )
    res_bug = verify_synthesis(spec, cand_trunc)
    assert not res_bug.passed
    assert res_bug.verifier == "z3_sat"
    assert res_bug.counterexample is not None
    # Verify Z3 counterexample genuinely disagrees under Python semantics
    assert ast_eval_function(ref, res_bug.counterexample) != ast_eval_function(cand_trunc, res_bug.counterexample)


def test_qfbv_8bit_exact_equivalence_and_refutation() -> None:
    """P0-G6: Fixed-width unsigned 8-bit QF_BV matches Python `& 0xFF` semantics identically."""
    domain = DomainBox(("a", "b"), (0, 0), (255, 255), logic="QF_BV", bv_width=8)
    ref = (
        "def solve(a, b):\n"
        "    return ((a ^ b) + (a & 15)) & 255\n"
    )
    spec = SpecItem("bv8_test", "test", "bitvector_8", "solve", domain, "bv8", ref, 1)

    cand_eq = (
        "def solve(a, b):\n"
        "    x = a ^ b\n"
        "    y = a & 0x0F\n"
        "    return (x + y) & 0xFF\n"
    )
    res = verify_synthesis(spec, cand_eq)
    assert res.passed and res.verifier == "z3_unsat" and not res.used_fallback

    cand_bug = (
        "def solve(a, b):\n"
        "    return ((a ^ b) + (a & 14)) & 255\n"
    )
    res_bug = verify_synthesis(spec, cand_bug)
    assert not res_bug.passed and res_bug.verifier == "z3_sat"
    assert res_bug.counterexample is not None
    ok, _ = verify_witness(spec, cand_bug, res_bug.counterexample)
    assert ok


def test_qfbv_8bit_intermediate_sum_no_wraparound_soundness() -> None:
    """P0-7a: Internal BitVec(16) lowering prevents false UNSAT on intermediate 8-bit sum overflow."""
    domain = DomainBox(("a", "b"), (0, 0), (255, 255), logic="QF_BV", bv_width=8)
    ref = (
        "def solve(a, b):\n"
        "    return ((a + b + 6) >> 1) & 255\n"
    )
    cand_wrap = (
        "def solve(a, b):\n"
        "    return (((a + b + 6) & 255) >> 1) & 255\n"
    )
    spec = SpecItem("bv8_wrap_reg", "test", "bitvector_8", "solve", domain, "bv8 wrap", ref, 1)

    # Confirm concrete divergence at (128, 128): (262 >> 1) & 255 == 131 vs (6 >> 1) & 255 == 3
    assert ast_eval_function(ref, (128, 128)) == 131
    assert ast_eval_function(cand_wrap, (128, 128)) == 3
    ok_w, _ = verify_witness(spec, cand_wrap, (128, 128))
    assert ok_w

    res = verify_synthesis(spec, cand_wrap)
    assert not res.passed, f"Expected z3_sat refutation for 8-bit sum wrap bug, got {res}"
    assert res.verifier == "z3_sat"
    assert not res.used_fallback
    assert res.counterexample is not None
    assert ast_eval_function(ref, res.counterexample) != ast_eval_function(cand_wrap, res.counterexample)


def test_idiomatic_python_ast_lowering_and_zero_false_negative_fallback() -> None:
    """P0-G6: min/max/abs/ternary/bounded-loop lower directly to Z3; list-comp falls back to 128-vector sandbox."""
    domain = DomainBox(("a", "b"), (-16, -16), (15, 15), logic="QF_LIA")
    ref = (
        "def solve(a, b):\n"
        "    acc = abs(a - b)\n"
        "    for i in range(4):\n"
        "        acc += min(a, b) if i % 2 == 0 else max(a, b)\n"
        "    return acc\n"
    )
    spec = SpecItem("idiom_test", "test", "bounded_loop", "solve", domain, "idiom", ref, 2)

    # 1. Closed-form idiomatic equivalent -> Z3 UNSAT directly (no fallback!)
    cand_z3 = (
        "def solve(a, b):\n"
        "    return abs(a - b) + 2 * min(a, b) + 2 * max(a, b)\n"
    )
    res_z3 = verify_synthesis(spec, cand_z3)
    assert res_z3.passed and res_z3.verifier == "z3_unsat" and not res_z3.used_fallback

    # 2. Bounded list comprehension + sum now lowers directly to Z3 UNSAT (zero fallback!)
    cand_z3_comp = (
        "def solve(a, b):\n"
        "    terms = [min(a, b) if i % 2 == 0 else max(a, b) for i in range(4)]\n"
        "    return abs(a - b) + sum(terms)\n"
    )
    res_comp = verify_synthesis(spec, cand_z3_comp)
    assert res_comp.passed and res_comp.verifier == "z3_unsat" and not res_comp.used_fallback

    # 3. Valid Python genuinely outside Z3 AST subset (while-loop + dict) -> MUST pass via 128-vector fallback!
    cand_non_z3 = (
        "def solve(a, b):\n"
        "    d = {'acc': abs(a - b), 'i': 0}\n"
        "    while d['i'] < 4:\n"
        "        d['acc'] += min(a, b) if d['i'] % 2 == 0 else max(a, b)\n"
        "        d['i'] += 1\n"
        "    return d['acc']\n"
    )
    res_fb = verify_synthesis(spec, cand_non_z3)
    assert res_fb.passed, f"Valid Python outside Z3 subset must NEVER be falsely scored 0! Got {res_fb}"
    assert res_fb.used_fallback and res_fb.verifier == "fallback_128"

    # 4. Buggy non-Z3 candidate -> caught cleanly by 128-vector fallback
    cand_non_z3_bug = (
        "def solve(a, b):\n"
        "    d = {'acc': abs(a - b), 'i': 0}\n"
        "    while d['i'] < 3:\n"
        "        d['acc'] += min(a, b) if d['i'] % 2 == 0 else max(a, b)\n"
        "        d['i'] += 1\n"
        "    return d['acc']\n"
    )
    res_fb_bug = verify_synthesis(spec, cand_non_z3_bug)
    assert not res_fb_bug.passed and res_fb_bug.used_fallback


def test_z3spec_splits_disjoint_and_epsilon_bands_certified() -> None:
    """Verify Z3Spec-1000 splits are 100% disjoint and mutants certify inside coarse/narrow/ultra_thin bands."""
    splits = generate_z3spec_splits(seed=20261204, n_train=40, n_id_test=20, n_ood_test=10)
    assert len(splits["train_syn"]) == 20
    assert len(splits["train_ref"]) == 20
    assert len(splits["id_test"]) == 20
    assert len(splits["ood_test"]) == 10

    all_codes = [
        s.reference_code
        for k in ("train_syn", "train_ref", "id_test", "ood_test")
        for s in splits[k]
    ]
    assert len(set(all_codes)) == len(all_codes), "Duplicate specs detected across splits"

    # Self-equivalence sanity check across all 5 families
    for spec in splits["id_test"][:10]:
        res = verify_synthesis(spec, spec.reference_code)
        assert res.passed and res.verifier == "z3_unsat" and not res.used_fallback

    # Certify all 3 H3 epsilon bands in a single pass per spec (strictly 100% pure natural AST mutations)
    grouped_muts = generate_mutants_for_split_all_bands(
        splits["id_test"][:15],
        bands=("coarse", "narrow", "ultra_thin"),
        seed=7,
    )
    for band in ("coarse", "narrow", "ultra_thin"):
        lo, hi = EPSILON_BANDS[band]
        muts = grouped_muts[band]
        assert len(muts) >= 12, f"Too few certified mutants for band={band}: {len(muts)}/15"
        band_audit = audit_blind_heuristic_leakage(splits["id_test"], muts)
        assert band_audit["pure_ast_mutation_rate"] == 1.0, (
            f"Non-pure synthetic mutant detected in band={band}: {band_audit}"
        )
        for m in muts:
            assert lo <= m.ci_low <= m.epsilon <= m.ci_high <= hi
            assert not m.mutation_kind.startswith(("boundary_pert_", "branch1_pert_"))
            spec = next(s for s in splits["id_test"] if s.spec_id == m.spec_id)
            ok_fail, _ = verify_witness(spec, m.mutant_code, m.sample_fail_witness)
            ok_pass, _ = verify_witness(spec, m.mutant_code, m.sample_pass_input)
            assert ok_fail, f"Sample fail witness failed to refute {m.mutant_id}"
            assert not ok_pass, f"Sample pass input unexpectedly refuted {m.mutant_id}"

    # Offline blind heuristic leakage check on narrow band (< 15%) and 100% pure AST rate
    narrow_muts = grouped_muts["narrow"]
    audit = audit_blind_heuristic_leakage(splits["id_test"], narrow_muts)
    assert audit["pure_ast_mutation_rate"] == 1.0, f"Pure AST rate != 1.0: {audit}"
    assert audit["blind_shallow_zero_hit_rate"] < 0.15, f"Shallow leakage too high: {audit}"
    assert audit["blind_const_heuristic_hit_rate"] < 0.15, f"Const heuristic leakage too high: {audit}"


def test_declarative_specs_zero_code_transliteration_and_fast_z3_self_equiv() -> None:
    """Calibrated Z3Spec-1000 specs must use unambiguous prose (no Python code transliteration) and < 20ms Z3."""
    import re

    splits = generate_z3spec_splits(seed=20261204, n_train=40, n_id_test=20, n_ood_test=20)
    forbidden_patterns = (
        r"//",
        r"%",
        r"&",
        r"\|",
        r"\^",
        r"<<",
        r">>",
        r"==",
        r"!=",
        r">=",
        r"<=",
        r"\belif\b",
        r"\bdef\b",
        r"\babs\(",
        r"\bmin\(",
        r"\bmax\(",
        r"\brange\(",
        r"\+ -",
    )
    elapsed_times: list[float] = []
    for split_name in ("train_syn", "train_ref", "id_test", "ood_test"):
        for spec in splits[split_name]:
            body = spec.description.replace(spec.domain.describe(), "")
            for pat in forbidden_patterns:
                assert not re.search(pat, body), (
                    f"Code transliteration pattern {pat!r} leaked into {spec.spec_id} ({spec.family}):\n{spec.description}"
                )
            res = verify_synthesis(spec, spec.reference_code)
            assert res.passed and res.verifier == "z3_unsat" and not res.used_fallback, (
                f"Self-equivalence failed for {spec.spec_id}: {res}"
            )
            elapsed_times.append(res.elapsed_ms)
            assert res.elapsed_ms < 60.0, f"Z3 self-equivalence too slow for {spec.spec_id}: {res.elapsed_ms:.2f}ms"
    mean_ms = sum(elapsed_times) / len(elapsed_times)
    assert mean_ms < 15.0, f"Mean Z3 self-equivalence too slow: {mean_ms:.2f}ms"


def test_algorithmic_semantic_rewrites_prove_z3_unsat_without_fallback() -> None:
    """Semantically distinct idiomatic implementations of all 5 algorithmic families verify via z3_unsat."""
    dom_lia = DomainBox(("a", "b"), (-128, -128), (127, 127), logic="QF_LIA")
    dom_bv = DomainBox(("a", "b"), (0, 0), (255, 255), logic="QF_BV", bv_width=8)

    rewrite_cases = [
        (
            "ceil_trunc_rewrite",
            dom_lia,
            "def solve(a, b):\n    cq = (a + b + 4) // 5\n    tq = b // 3 if b >= 0 else -((-b) // 3)\n    return cq + tq\n",
            "def solve(a, b):\n    cq = -(-(a + b) // 5)\n    tq = b // 3 if b >= 0 else (b + 2) // 3\n    return tq + cq\n",
        ),
        (
            "nearest_mult_rewrite",
            dom_lia,
            "def solve(a, b):\n    return ((a + b + 3) // 6) * 6\n",
            "def solve(a, b):\n    x = a + b\n    r = x % 6\n    return x + (6 - r) if r >= 3 else x - r\n",
        ),
        (
            "bv8_rol_sat_complement_rewrite",
            dom_bv,
            "def solve(a, b):\n    r = ((a << 3) | (a >> 5)) & 255\n    return (min(255, r + b) ^ (255 - a)) & 255\n",
            "def solve(a, b):\n    r = ((a << 3) & 0xFF) | (a >> 5)\n    s = 255 if r + b > 255 else r + b\n    return (s ^ ((~a) & 0xFF)) % 256\n",
        ),
        (
            "interval_overlap_rewrite",
            dom_lia,
            "def solve(a, b):\n    lo = min(a, b)\n    hi = max(a, b)\n    return max(0, min(hi, 30) - max(lo, -20))\n",
            "def solve(a, b):\n    lo, hi = (a, b) if a <= b else (b, a)\n    left = lo if lo > -20 else -20\n    right = hi if hi < 30 else 30\n    return right - left if right > left else 0\n",
        ),
        (
            "reflected_loop_rewrite",
            dom_lia,
            (
                "def solve(a, b):\n"
                "    s = max(-30, min(30, a))\n"
                "    for t in range(1, 5):\n"
                "        if s >= b + 5:\n"
                "            s = s - 3\n"
                "            if t % 2 == 1:\n"
                "                s = s - t\n"
                "        else:\n"
                "            s = s + 2\n"
                "            if t % 2 == 0:\n"
                "                s = s + t\n"
                "        if s > 30:\n"
                "            s = 60 - s\n"
                "    return s\n"
            ),
            (
                "def solve(a, b):\n"
                "    s = -30 if a < -30 else (30 if a > 30 else a)\n"
                "    for i in range(4):\n"
                "        step = i + 1\n"
                "        if s >= b + 5:\n"
                "            s -= 3 + (step if step % 2 != 0 else 0)\n"
                "        else:\n"
                "            s += 2 + (step if step % 2 == 0 else 0)\n"
                "        if s > 30:\n"
                "            s = 30 - (s - 30)\n"
                "    return s\n"
            ),
        ),
    ]
    for name, dom, ref, cand in rewrite_cases:
        spec = SpecItem(name, "test", "test", "solve", dom, name, ref, 2)
        res = verify_synthesis(spec, cand)
        assert res.passed and res.verifier == "z3_unsat" and not res.used_fallback, (
            f"Idiomatic rewrite failed Z3 equivalence for {name}: {res}"
        )


def test_z3_raise_assert_comp_range_and_nia() -> None:
    """Verify exact Z3 handling of Raise, Assert, range, filtered comprehensions, tuple loops, and QF_NIA."""
    dom = DomainBox(("a", "b"), (-16, -16), (16, 16), logic="QF_LIA")
    ref = "def solve(a, b):\n    return (a if a > 0 else 0) + (b if b > 0 else 0)\n"
    spec = SpecItem("raise_comp_test", "test", "test", "solve", dom, "pos sum", ref, 1)

    # 1. Unreachable defensive raise -> Z3 UNSAT
    cand_dead_raise = (
        "def solve(a, b):\n"
        "    if a < -100 or b > 100:\n"
        "        raise ValueError('out of domain')\n"
        "    return sum(v for v in [a, b] if v > 0)\n"
    )
    r1 = verify_synthesis(spec, cand_dead_raise)
    assert r1.passed and r1.verifier == "z3_unsat" and not r1.used_fallback, f"Got {r1}"

    # 2. Reachable raise inside domain -> Z3 SAT counterexample (no fallback!)
    cand_live_raise = (
        "def solve(a, b):\n"
        "    if a < 0:\n"
        "        raise ValueError('neg')\n"
        "    return a + (b if b > 0 else 0)\n"
    )
    r2 = verify_synthesis(spec, cand_live_raise)
    assert (not r2.passed) and r2.verifier == "z3_sat" and (not r2.used_fallback) and r2.counterexample is not None
    assert r2.counterexample[0] < 0

    # 3. Reachable assert failure -> Z3 SAT counterexample (no fallback!)
    cand_live_assert = (
        "def solve(a, b):\n"
        "    assert a >= 0\n"
        "    return a + (b if b > 0 else 0)\n"
    )
    r3 = verify_synthesis(spec, cand_live_assert)
    assert (not r3.passed) and r3.verifier == "z3_sat" and (not r3.used_fallback) and r3.counterexample is not None
    assert r3.counterexample[0] < 0

    # 4. for-loop over tuple + list(range(...)) + len([.. if ..]) -> Z3 UNSAT
    ref_cnt = "def solve(a, b):\n    return (1 if a > 0 else 0) + (1 if b > 0 else 0) + 6\n"
    spec_cnt = SpecItem("cnt_test", "test", "test", "solve", dom, "cnt", ref_cnt, 1)
    cand_cnt = (
        "def solve(a, b):\n"
        "    acc = sum(list(range(1, 4)))\n"
        "    for x in [a, b]:\n"
        "        if x > 0:\n"
        "            acc += 1\n"
        "    return acc\n"
    )
    r4 = verify_synthesis(spec_cnt, cand_cnt)
    assert r4.passed and r4.verifier == "z3_unsat" and not r4.used_fallback, f"Got {r4}"

    # 5. Nonlinear candidate (QF_NIA) -> Z3 SAT without fallback
    cand_nia = "def solve(a, b):\n    return a * b + 1\n"
    r5 = verify_synthesis(spec, cand_nia)
    assert (not r5.passed) and r5.verifier == "z3_sat" and not r5.used_fallback, f"Got {r5}"


def test_z3_soundness_rejects_all_7_false_positive_exploits() -> None:
    """P0-2: Reject all 7 false-positive z3_unsat soundness exploits across QF_BV and QF_LIA."""
    dom_bv = DomainBox(("a", "b"), (0, 0), (255, 255), logic="QF_BV", bv_width=8)
    dom_lia = DomainBox(("a", "b"), (-16, -16), (15, 15), logic="QF_LIA")

    # 1a. QF_BV signed subtraction underflow: `a - b < 0` MUST be reachable when a < b
    spec_bv_add = SpecItem("fp_bv_sub", "test", "bitvector_8", "solve", dom_bv, "bv sub", "def solve(a, b):\n    return (a + b) & 255\n", 1)
    cand_bv_underflow = (
        "def solve(a, b):\n"
        "    if a - b < 0:\n"
        "        return 999\n"
        "    return (a + b) & 255\n"
    )
    r_sub = verify_synthesis(spec_bv_add, cand_bv_underflow)
    assert not r_sub.passed and r_sub.verifier == "z3_sat" and not r_sub.used_fallback, r_sub
    assert r_sub.counterexample is not None and r_sub.counterexample[0] < r_sub.counterexample[1]

    # 1b. QF_BV abs(a - b) MUST equal |a - b|, NOT unsigned wrapped (a - b)
    spec_bv_abs = SpecItem("fp_bv_abs", "test", "bitvector_8", "solve", dom_bv, "bv abs", "def solve(a, b):\n    return a - b if a >= b else b - a\n", 1)
    cand_bv_abs_ok = "def solve(a, b):\n    return abs(a - b)\n"
    r_abs_ok = verify_synthesis(spec_bv_abs, cand_bv_abs_ok)
    assert r_abs_ok.passed and r_abs_ok.verifier == "z3_unsat" and not r_abs_ok.used_fallback, r_abs_ok

    cand_bv_abs_bug = "def solve(a, b):\n    return a - b\n"
    r_abs_bug = verify_synthesis(spec_bv_abs, cand_bv_abs_bug)
    assert not r_abs_bug.passed and r_abs_bug.verifier == "z3_sat" and not r_abs_bug.used_fallback, r_abs_bug
    assert r_abs_bug.counterexample is not None and r_abs_bug.counterexample[0] < r_abs_bug.counterexample[1]

    # 1c. QF_BV 16-bit & 32-bit wraparound exploits (`+ 65536`, `+ (1 << 32)`, `+ (1 << 31) + (1 << 31)`)
    for wrap_cand in (
        "def solve(a, b):\n    return ((a + b) & 255) + 65536\n",
        "def solve(a, b):\n    return ((a + b) & 255) + 4294967296\n",
        "def solve(a, b):\n    x = 1 << 20\n    return ((a + b) & 255) + (x * 2048) + (x * 2048)\n",
    ):
        r_wrap = verify_synthesis(spec_bv_add, wrap_cand)
        assert not r_wrap.passed, f"Wraparound exploit falsely passed: {wrap_cand} -> {r_wrap}"

    # 2. QF_BV symbolic division/modulo/divmod by zero MUST NOT use total SMT UDiv(a, 0)
    spec_bv_div = SpecItem("fp_bv_div", "test", "bitvector_8", "solve", dom_bv, "bv div", "def solve(a, b):\n    return a // b if b != 0 else 0\n", 1)
    for div_cand in (
        "def solve(a, b):\n    return a // b\n",
        "def solve(a, b):\n    return a % b\n",
        "def solve(a, b):\n    q, r = divmod(a, b)\n    return q\n",
    ):
        r_div = verify_synthesis(spec_bv_div, div_cand)
        assert not r_div.passed, f"Symbolic div-by-zero falsely passed: {div_cand} -> {r_div}"

    # 3. Dynamic & static Subscript out-of-bounds + negative dynamic indexing
    spec_lia_add = SpecItem("fp_lia_add", "test", "unit", "solve", dom_lia, "lia add", "def solve(a, b):\n    return a + b\n", 1)
    cand_dyn_oob = (
        "def solve(a, b):\n"
        "    xs = [a + b, a + b]\n"
        "    return xs[a]\n"
    )
    r_oob = verify_synthesis(spec_lia_add, cand_dyn_oob)
    assert not r_oob.passed and r_oob.verifier == "z3_sat" and not r_oob.used_fallback, r_oob
    assert r_oob.counterexample is not None and not (-2 <= r_oob.counterexample[0] < 2)

    cand_static_oob = (
        "def solve(a, b):\n"
        "    xs = [a + b, a + b]\n"
        "    return xs[5]\n"
    )
    r_soob = verify_synthesis(spec_lia_add, cand_static_oob)
    assert not r_soob.passed and r_soob.verifier == "z3_sat" and not r_soob.used_fallback, r_soob

    # Valid guarded negative/positive dynamic indexing still proves z3_unsat
    spec_dyn_ok = SpecItem("fp_dyn_ok", "test", "unit", "solve", dom_lia, "dyn ok", "def solve(a, b):\n    return b if a == -1 else (a if a == -2 else 0)\n", 1)
    cand_dyn_ok = (
        "def solve(a, b):\n"
        "    xs = [a, b]\n"
        "    return xs[a] if -2 <= a < 0 else 0\n"
    )
    r_dyn_ok = verify_synthesis(spec_dyn_ok, cand_dyn_ok)
    assert r_dyn_ok.passed and r_dyn_ok.verifier == "z3_unsat" and not r_dyn_ok.used_fallback, r_dyn_ok

    # 4. Helper raising or falling off without returning (plus bare `return`)
    cand_helper_raise = (
        "def h(x):\n"
        "    if x < 0:\n"
        "        raise ValueError('neg')\n"
        "    return x\n"
        "def solve(a, b):\n"
        "    return h(a) + b\n"
    )
    r_hraise = verify_synthesis(spec_lia_add, cand_helper_raise)
    assert not r_hraise.passed and r_hraise.verifier == "z3_sat" and not r_hraise.used_fallback, r_hraise
    assert r_hraise.counterexample is not None and r_hraise.counterexample[0] < 0

    cand_helper_falloff = (
        "def h(x):\n"
        "    if x > 0:\n"
        "        return x\n"
        "def solve(a, b):\n"
        "    return h(a) + b\n"
    )
    r_hfall = verify_synthesis(spec_lia_add, cand_helper_falloff)
    assert not r_hfall.passed and r_hfall.verifier == "z3_sat" and not r_hfall.used_fallback, r_hfall
    assert r_hfall.counterexample is not None and r_hfall.counterexample[0] <= 0

    spec_zero = SpecItem("fp_zero", "test", "unit", "solve", dom_lia, "zero", "def solve(a, b):\n    return 0\n", 1)
    r_bare = verify_synthesis(spec_zero, "def solve(a, b):\n    return\n")
    assert not r_bare.passed and r_bare.verifier == "z3_sat" and not r_bare.used_fallback, r_bare

    # 5. BoolOp (and/or) MUST preserve operand values (not coerce to bool 0/1)
    spec_bool01 = SpecItem("fp_bool01", "test", "unit", "solve", dom_lia, "bool01", "def solve(a, b):\n    return 1 if (a != 0 or b != 0) else 0\n", 1)
    cand_or_val = "def solve(a, b):\n    return a or b\n"
    r_or_bug = verify_synthesis(spec_bool01, cand_or_val)
    assert not r_or_bug.passed and r_or_bug.verifier == "z3_sat" and not r_or_bug.used_fallback, r_or_bug
    assert ast_eval_function(cand_or_val, (3, 5)) == 3
    assert ast_eval_function(cand_or_val, (0, 5)) == 5

    spec_or_exact = SpecItem("fp_or_exact", "test", "unit", "solve", dom_lia, "or exact", "def solve(a, b):\n    return a if a != 0 else b\n", 1)
    r_or_ok = verify_synthesis(spec_or_exact, cand_or_val)
    assert r_or_ok.passed and r_or_ok.verifier == "z3_unsat" and not r_or_ok.used_fallback, r_or_ok

    spec_and_exact = SpecItem("fp_and_exact", "test", "unit", "solve", dom_lia, "and exact", "def solve(a, b):\n    return b if a != 0 else a\n", 1)
    cand_and_val = "def solve(a, b):\n    return a and b\n"
    r_and_ok = verify_synthesis(spec_and_exact, cand_and_val)
    assert r_and_ok.passed and r_and_ok.verifier == "z3_unsat" and not r_and_ok.used_fallback, r_and_ok
    assert ast_eval_function(cand_and_val, (3, 5)) == 5
    assert ast_eval_function(cand_and_val, (0, 5)) == 0

    # 6. Tuple unpack length mismatch MUST fail (never silently truncate extra elements)
    cand_unpack = (
        "def solve(a, b):\n"
        "    x, y = (a, b, 999)\n"
        "    return x + y\n"
    )
    r_unpack = verify_synthesis(spec_lia_add, cand_unpack)
    assert not r_unpack.passed, f"Tuple unpack mismatch falsely passed: {r_unpack}"

    # 7. `for ... else:` MUST NOT be silently ignored
    cand_forelse = (
        "def solve(a, b):\n"
        "    s = a + b\n"
        "    for i in range(2):\n"
        "        pass\n"
        "    else:\n"
        "        return 999\n"
        "    return s\n"
    )
    r_forelse = verify_synthesis(spec_lia_add, cand_forelse)
    assert not r_forelse.passed, f"for...else exploit falsely passed: {r_forelse}"


def test_z3_rejects_tuple_in_scalar_arithmetic_without_crash() -> None:
    """Malformed candidates using tuples in scalar ops (e.g. `(a, b) // 2`) must fail cleanly, never crash Z3 lowering."""
    dom_lia = DomainBox(("a", "b"), (-16, -16), (15, 15), logic="QF_LIA")
    spec = SpecItem("tuple_arith_guard", "test", "unit", "solve", dom_lia, "add", "def solve(a, b):\n    return a + b\n", 1)

    cand_tuple_div = (
        "def solve(a, b):\n"
        "    def helper(x):\n"
        "        return (x, x + 1) // 2\n"
        "    return helper(a) + b\n"
    )
    res = verify_synthesis(spec, cand_tuple_div)
    assert not res.passed and res.verifier == "runtime_error", res

    cand_tuple_bool = "def solve(a, b):\n    return 1 if (a, b) else 0\n"
    res2 = verify_synthesis(spec, cand_tuple_bool)
    assert not res2.passed, res2


def test_z3_nested_loop_step_cap_prevents_lowering_hang() -> None:
    """Nested bounded loops with symbolic branches must abort Z3 lowering quickly and fall back cleanly."""
    import time

    dom_lia = DomainBox(("a", "b"), (-16, -16), (15, 15), logic="QF_LIA")
    spec = SpecItem("nested_loop_guard", "test", "unit", "solve", dom_lia, "add", "def solve(a, b):\n    return a + b\n", 1)
    cand_nested = (
        "def solve(a, b):\n"
        "    s = a\n"
        "    for i in range(32):\n"
        "        for j in range(32):\n"
        "            if s > b:\n"
        "                s = s - 1\n"
        "            else:\n"
        "                s = s + 1\n"
        "    return s\n"
    )
    t0 = time.perf_counter()
    res = verify_synthesis(spec, cand_nested)
    dt = time.perf_counter() - t0
    assert dt < 3.0, f"Nested loop took too long: {dt:.2f}s"
    assert not res.passed and res.used_fallback, res



