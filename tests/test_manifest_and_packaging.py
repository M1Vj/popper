"""Suite 6: Manifest SHA-256 tamper detection, Z3Spec idiomatic lowering, and packaging/CI sanity."""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

import popper
from popper.analysis.manifest import (
    check_manifest_privacy,
    validate_manifest,
    write_verified_manifest,
)
from popper.envs.z3spec import DomainBox, SpecItem, verify_synthesis

REPO_ROOT = Path(__file__).resolve().parent.parent


def _verify_manifest_file_sha256(path: Path) -> bool:
    """Recompute canonical SHA-256 of a written manifest and compare to `content_sha256`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    recorded = data.get("content_sha256")
    if not isinstance(recorded, str) or len(recorded) != 64:
        return False
    payload = dict(data)
    payload.pop("content_sha256", None)
    canonical = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return computed == recorded


def _sample_manifest_payload() -> dict[str, Any]:
    return {
        "run_id": "unit_qwen15b_popperian_dual_s42",
        "git_sha": "1d34251",
        "model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "arm": "popperian_dual",
        "seed": 42,
        "gpu_type": "NVIDIA A100-SXM4-40GB",
        "cu_spent": 3.75,
        "metrics": {
            "kl_final": 0.082,
            "final_z3": {
                "z3_id_syn": {"pass_at_k": {"1": 0.54, "32": 0.89}},
                "z3_ood_syn": {"pass_at_k": {"1": 0.41, "32": 0.78}},
            },
        },
        "per_item_outcomes": {
            "z3_id_syn_counts": [16, 32, 0, 8],
            "z3_ood_syn_counts": [12, 28, 0, 4],
        },
    }


# ---------------------------------------------------------------------------
# 1. Manifest SHA-256 Determinism, Validation & Tamper Detection
# ---------------------------------------------------------------------------


def test_manifest_write_sha256_determinism_and_verification(tmp_path: Path) -> None:
    """`write_verified_manifest` is deterministic across key orderings and passes verification."""
    payload_a = _sample_manifest_payload()
    # Reverse top-level key insertion order to verify sort_keys canonicalization
    payload_b = dict(reversed(list(payload_a.items())))

    path_a = tmp_path / "manifest_a.json"
    path_b = tmp_path / "manifest_b.json"

    digest_a = write_verified_manifest(path_a, payload_a)
    digest_b = write_verified_manifest(path_b, payload_b)

    assert len(digest_a) == 64
    assert digest_a == digest_b
    assert path_a.read_bytes() == path_b.read_bytes()

    loaded = json.loads(path_a.read_text(encoding="utf-8"))
    assert validate_manifest(loaded) == []
    assert loaded["content_sha256"] == digest_a
    assert _verify_manifest_file_sha256(path_a) is True


def test_manifest_tamper_detection_on_altered_metric(tmp_path: Path) -> None:
    """Altering any nested metric field in a written manifest must break SHA-256 verification."""
    path = tmp_path / "tampered.json"
    write_verified_manifest(path, _sample_manifest_payload())
    assert _verify_manifest_file_sha256(path) is True

    # Tamper with a nested metric field without recomputing content_sha256
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["metrics"]["final_z3"]["z3_ood_syn"]["pass_at_k"]["32"] = 0.99
    path.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    assert _verify_manifest_file_sha256(path) is False

    # Missing or invalid schema must be rejected before write
    bad = _sample_manifest_payload()
    del bad["arm"]
    with pytest.raises(ValueError, match="Missing required key"):
        write_verified_manifest(tmp_path / "invalid.json", bad)


# ---------------------------------------------------------------------------
# 2. Z3Spec Exact Z3 Lowering on Tricky Python Idioms & Error Classification
# ---------------------------------------------------------------------------


def test_z3spec_nested_and_top_level_helpers_and_sorted_subscript() -> None:
    """Nested/top-level helpers, `sorted([a, b])[0]`, and negative/dynamic Subscript lower to Z3."""
    dom2 = DomainBox(("a", "b"), (-16, -16), (15, 15), logic="QF_LIA")

    # Nested helper + top-level helper (with default arg) + sorted([a, b])[0] + negative Subscript
    ref_sorted = (
        "def solve(a, b):\n"
        "    lo = min(a, b)\n"
        "    hi = max(a, b)\n"
        "    return 2 * lo + hi + 3\n"
    )
    cand_sorted = (
        "def add_bias(x, bias=3):\n"
        "    return x + bias\n"
        "\n"
        "def solve(a, b):\n"
        "    def combine(p, q):\n"
        "        return 2 * p + q\n"
        "    ordered = sorted([a, b])\n"
        "    return add_bias(combine(ordered[0], ordered[-1]))\n"
    )
    spec_sorted = SpecItem("id_helpers_sorted", "test", "interval_clamp", "solve", dom2, "d", ref_sorted, 1)
    vr_sorted = verify_synthesis(spec_sorted, cand_sorted)
    assert vr_sorted.passed and vr_sorted.verifier == "z3_unsat" and not vr_sorted.used_fallback, vr_sorted

    # sorted(..., reverse=True) + negative index -2
    ref_rev = "def solve(a, b):\n    return max(a, b) - min(a, b)\n"
    cand_rev = (
        "def solve(a, b):\n"
        "    desc = sorted([a, b], reverse=True)\n"
        "    return desc[-2] - desc[-1]\n"
    )
    spec_rev = SpecItem("id_sorted_rev", "test", "interval_clamp", "solve", dom2, "d", ref_rev, 1)
    vr_rev = verify_synthesis(spec_rev, cand_rev)
    assert vr_rev.passed and vr_rev.verifier == "z3_unsat" and not vr_rev.used_fallback, vr_rev

    # Dynamic symbolic Subscript indexing into a tuple/list
    ref_dyn = (
        "def solve(a, b):\n"
        "    r = a % 3\n"
        "    if r == 0:\n"
        "        return 10 + b\n"
        "    elif r == 1:\n"
        "        return 20 + b\n"
        "    return 30 + b\n"
    )
    cand_dyn = (
        "def solve(a, b):\n"
        "    table = [10, 20, 30]\n"
        "    return table[a % 3] + b\n"
    )
    spec_dyn = SpecItem("id_dyn_sub", "test", "modular_arith", "solve", dom2, "d", ref_dyn, 1)
    vr_dyn = verify_synthesis(spec_dyn, cand_dyn)
    assert vr_dyn.passed and vr_dyn.verifier == "z3_unsat" and not vr_dyn.used_fallback, vr_dyn


def test_z3spec_round_bankers_divmod_math_and_nonlinear() -> None:
    """`round(a / 2)` banker's rounding, `divmod`, `math.ceil`/`floor`/`int(a/c)`, and `a*b`/`a**2` lower to Z3."""
    dom = DomainBox(("a", "b"), (-16, -16), (15, 15), logic="QF_LIA")

    # 1. Banker's rounding (round half to even): round(a / 2)
    ref_bankers = (
        "def solve(a, b):\n"
        "    q = a // 2\n"
        "    r = a % 2\n"
        "    rb = q + 1 if (r == 1 and q % 2 != 0) else q\n"
        "    return rb + b\n"
    )
    cand_bankers = "def solve(a, b):\n    return round(a / 2) + b\n"
    spec_bankers = SpecItem("id_bankers", "test", "modular_arith", "solve", dom, "d", ref_bankers, 1)
    vr_bankers = verify_synthesis(spec_bankers, cand_bankers)
    assert vr_bankers.passed and vr_bankers.verifier == "z3_unsat" and not vr_bankers.used_fallback, vr_bankers

    # Naive half-up `(a + 1) // 2` differs from banker's rounding (e.g. a=1 -> 1 vs 0) and is refuted by Z3!
    cand_half_up = "def solve(a, b):\n    return ((a + 1) // 2) + b\n"
    vr_wrong = verify_synthesis(spec_bankers, cand_half_up)
    assert not vr_wrong.passed and vr_wrong.verifier == "z3_sat" and not vr_wrong.used_fallback, vr_wrong

    # 2. divmod (positive & negative divisor)
    ref_divmod = (
        "def solve(a, b):\n"
        "    return (a // 5) + (a % 5) + (b // -3) + (b % -3)\n"
    )
    cand_divmod = (
        "def solve(a, b):\n"
        "    q1, r1 = divmod(a, 5)\n"
        "    q2, r2 = divmod(b, -3)\n"
        "    return q1 + r1 + q2 + r2\n"
    )
    spec_divmod = SpecItem("id_divmod", "test", "modular_arith", "solve", dom, "d", ref_divmod, 1)
    vr_divmod = verify_synthesis(spec_divmod, cand_divmod)
    assert vr_divmod.passed and vr_divmod.verifier == "z3_unsat" and not vr_divmod.used_fallback, vr_divmod

    # 3. math.ceil / math.floor / int(a / c) (including negative values)
    ref_math = (
        "def solve(a, b):\n"
        "    c_q = (a + 3) // 4\n"
        "    f_q = b // 5\n"
        "    t_q = a // 3 if a >= 0 else -((-a) // 3)\n"
        "    return c_q + f_q + t_q\n"
    )
    cand_math = (
        "import math\n"
        "def solve(a, b):\n"
        "    return math.ceil(a / 4) + math.floor(b / 5) + int(a / 3)\n"
    )
    spec_math = SpecItem("id_math_div", "test", "modular_arith", "solve", dom, "d", ref_math, 1)
    vr_math = verify_synthesis(spec_math, cand_math)
    assert vr_math.passed and vr_math.verifier == "z3_unsat" and not vr_math.used_fallback, vr_math

    # 4. Nonlinear multiplication `a * b` and square `a ** 2`
    ref_nl = "def solve(a, b):\n    return (a + b) * (a + b)\n"
    cand_nl = "def solve(a, b):\n    return (a ** 2) + 2 * a * b + (b ** 2)\n"
    spec_nl = SpecItem("id_nonlinear", "test", "piecewise_lia", "solve", dom, "d", ref_nl, 1)
    vr_nl = verify_synthesis(spec_nl, cand_nl)
    assert vr_nl.passed and vr_nl.verifier == "z3_unsat" and not vr_nl.used_fallback, vr_nl

    # 5. Buggy candidates using nested/top-level helper FunctionDef, sorted, Subscript, and round
    # MUST be refuted via exact `z3_sat` with `used_fallback=False` (ast_eval_function parity!)
    buggy_helper_cand = (
        "def clamp(x, lo, hi):\n"
        "    return max(lo, min(hi, x))\n"
        "def solve(a, b):\n"
        "    def diff(x, y):\n"
        "        return y - x + 1\n"
        "    pair = sorted([a, b])\n"
        "    return clamp(diff(pair[0], pair[1]) + round(a / 2), -10, 10)\n"
    )
    vr_bug = verify_synthesis(spec_nl, buggy_helper_cand)
    assert (not vr_bug.passed) and vr_bug.verifier == "z3_sat" and (not vr_bug.used_fallback), vr_bug


def test_z3spec_error_classification_runtime_and_ast_errors() -> None:
    """NameError/UnboundLocalError -> runtime_error (no fallback); wrong name/arity -> ast_error."""
    dom = DomainBox(("a", "b"), (-16, -16), (15, 15), logic="QF_LIA")
    ref = "def solve(a, b):\n    return a + b\n"
    spec = SpecItem("id_err_cls", "test", "piecewise_lia", "solve", dom, "d", ref, 1)

    # NameError
    vr_name = verify_synthesis(spec, "def solve(a, b):\n    return missing_symbol + a\n")
    assert not vr_name.passed
    assert vr_name.verifier == "runtime_error"
    assert not vr_name.used_fallback
    assert vr_name.error and "NameError" in vr_name.error

    # UnboundLocalError (local variable read before assignment & single-branch conditional def)
    vr_unbound = verify_synthesis(
        spec,
        "def solve(a, b):\n    y = res + a\n    res = b\n    return y\n",
    )
    assert not vr_unbound.passed
    assert vr_unbound.verifier == "runtime_error"
    assert not vr_unbound.used_fallback
    assert vr_unbound.error and "UnboundLocalError" in vr_unbound.error

    vr_cond_unbound = verify_synthesis(
        spec,
        "def solve(a, b):\n    if a > 0:\n        res = a + b\n    return res\n",
    )
    assert not vr_cond_unbound.passed
    assert vr_cond_unbound.verifier == "runtime_error"
    assert not vr_cond_unbound.used_fallback
    assert vr_cond_unbound.error and "UnboundLocalError" in vr_cond_unbound.error

    # Wrong function name -> ast_error, used_fallback=False
    vr_wrong_name = verify_synthesis(spec, "def wrong_entry(a, b):\n    return a + b\n")
    assert not vr_wrong_name.passed
    assert vr_wrong_name.verifier == "ast_error"
    assert not vr_wrong_name.used_fallback

    # Arity mismatch -> ast_error, used_fallback=False
    vr_arity = verify_synthesis(spec, "def solve(a):\n    return a\n")
    assert not vr_arity.passed
    assert vr_arity.verifier == "ast_error"
    assert not vr_arity.used_fallback

    # Syntax error -> syntax_error, used_fallback=False
    vr_syn = verify_synthesis(spec, "def solve(a, b)\n    return a + b\n")
    assert not vr_syn.passed
    assert vr_syn.verifier == "syntax_error"
    assert not vr_syn.used_fallback


# ---------------------------------------------------------------------------
# 3. Packaging, Citation, License, CI Workflow & Zero-PII Metadata Sanity
# ---------------------------------------------------------------------------


def test_packaging_citation_license_and_ci_yaml_sanity() -> None:
    """Validate pyproject.toml, CITATION.cff, LICENSE, and .github/workflows/ci.yml structure."""
    # pyproject.toml
    pyproject_path = REPO_ROOT / "pyproject.toml"
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    proj = pyproject["project"]
    assert proj["name"] == "popper-rlvr"
    assert proj["version"] == popper.__version__
    assert proj["license"] == {"text": "MIT"}
    dev_extras = proj["optional-dependencies"]["dev"]
    dev_names = {re.split(r"[<>=!~;\[]", dep, maxsplit=1)[0].strip().lower() for dep in dev_extras}
    for req in ("pytest", "jinja2", "matplotlib", "scipy", "pyyaml", "z3-solver", "hypothesis"):
        assert req in dev_names, f"Missing '{req}' in [project.optional-dependencies].dev"
    for heavy in ("torch", "transformers", "datasets", "vllm"):
        assert heavy not in dev_names, f"Heavy GPU/HF dependency '{heavy}' must not be in CPU-only [dev]"

    # CITATION.cff
    citation_path = REPO_ROOT / "CITATION.cff"
    cff = yaml.safe_load(citation_path.read_text(encoding="utf-8"))
    assert isinstance(cff, dict)
    assert cff["cff-version"] == "1.2.0"
    assert cff["title"] == "POPPER: Does Learning to Refute Programs Improve Code Synthesis?"
    for path in ("paper/popper.md", "README.md"):
        assert (REPO_ROOT / path).read_text(encoding="utf-8").splitlines()[0] == "# " + cff["title"]
    assert cff["repository-code"] == "https://github.com/M1Vj/popper"
    assert cff["license"] == "MIT"
    assert cff["version"] == popper.__version__
    assert isinstance(cff["authors"], list) and len(cff["authors"]) >= 1
    assert all("family-names" in a and "given-names" in a for a in cff["authors"])
    assert all("email" not in a for a in cff["authors"])

    # LICENSE
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8").strip()
    assert len(license_text) > 200
    assert "MIT License" in license_text
    assert "Permission is hereby granted, free of charge" in license_text

    # .github/workflows/ci.yml
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    ci_text = ci_path.read_text(encoding="utf-8")
    ci = yaml.safe_load(ci_text)
    assert isinstance(ci, dict)
    assert "jobs" in ci and len(ci["jobs"]) >= 1
    job = next(iter(ci["jobs"].values()))
    py_versions = job["strategy"]["matrix"]["python-version"]
    assert "3.11" in py_versions and "3.12" in py_versions
    assert ci["env"]["HF_HUB_OFFLINE"] == "1"
    assert "py_compile" in ci_text
    assert "pytest -v" in ci_text
    assert "content_sha256" in ci_text


def test_zero_pii_and_zero_secrets_in_packaging_and_ci_files() -> None:
    """Confirm zero personal emails, API keys, or secrets exist in packaging, citation, license, and CI files."""
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    extra_secret_re = (
        re.compile(r"AKIA[0-9A-Z]{16}"),
        re.compile(r"hf_[A-Za-z0-9]{20,}"),
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    )
    files = (
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "CITATION.cff",
        REPO_ROOT / "LICENSE",
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
    )
    local_prefix = "/" + "Users" + "/"
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert check_manifest_privacy(text) == [], f"Privacy gate hit in {path.name}"
        assert not email_re.search(text), f"Email address found in {path.name}"
        assert local_prefix not in text, f"Hardcoded local user path found in {path.name}"
        for pat in extra_secret_re:
            assert not pat.search(text), f"Secret pattern {pat.pattern} found in {path.name}"


def test_zero_pii_zero_secrets_and_zero_hardcoded_user_paths_in_tests() -> None:
    """Confirm all test modules remain free of PII, secrets, and hardcoded local home paths."""
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    extra_secret_re = (
        re.compile(r"AKIA[0-9A-Z]{16}"),
        re.compile(r"hf_[A-Za-z0-9]{20,}"),
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    )
    local_prefix = "/" + "Users" + "/"
    for path in sorted((REPO_ROOT / "tests").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert check_manifest_privacy(text) == [], f"Privacy gate hit in {path.name}"
        assert not email_re.search(text), f"Email address found in {path.name}"
        assert local_prefix not in text, f"Hardcoded local user path found in {path.name}"
        for pat in extra_secret_re:
            assert not pat.search(text), f"Secret pattern {pat.pattern} found in {path.name}"
