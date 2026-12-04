"""Offline batched evaluation harness (Z3Spec ID/OOD, PyRefute, HumanEval+, MBPP+, CRUXEval-I/O)."""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Sequence

from popper.envs.mutants import MutantItem
from popper.envs.pyrefute import PyRefuteTask, verify_pyrefute_synthesis, verify_pyrefute_witness
from popper.envs.sandbox import run_in_sandbox
from popper.envs.z3spec import SpecItem, extract_python_code, verify_synthesis, verify_witness
from popper.eval.nfl_diagnostic import mean_pass_at_k
from popper.rl.prompts import (
    build_exec_prompt,
    build_falsify_prompt,
    build_synthesis_prompt,
    format_chat_prompt,
)
from popper.rl.dr_grpo import verify_joint_exec


def evaluate_z3spec_synthesis_completions(
    specs: Sequence[SpecItem],
    completions_per_spec: Sequence[Sequence[str]],
    *,
    ks: Sequence[int] = (1, 4, 16, 32),
) -> dict[str, Any]:
    """Grade N-sample synthesis completions on Z3Spec with full fallback telemetry."""
    if len(specs) != len(completions_per_spec):
        raise ValueError("specs and completions_per_spec length mismatch")
    n_samples = len(completions_per_spec[0]) if completions_per_spec else 0
    counts_correct: list[int] = []
    per_item: dict[str, Any] = {}
    total_evals = 0
    total_fallbacks = 0

    for spec, comps in zip(specs, completions_per_spec):
        verdicts: list[int] = []
        fb_count = 0
        for comp in comps:
            res = verify_synthesis(spec, comp)
            total_evals += 1
            if res.used_fallback:
                total_fallbacks += 1
                fb_count += 1
            verdicts.append(1 if res.passed else 0)
        c = sum(verdicts)
        counts_correct.append(c)
        per_item[spec.spec_id] = {
            "family": spec.family,
            "n_correct": c,
            "n_samples": len(verdicts),
            "verdicts": verdicts,
            "n_fallback": fb_count,
        }

    valid_ks = [k for k in ks if k <= n_samples]
    return {
        "pass_at_k": {str(k): mean_pass_at_k(counts_correct, n_samples, k) for k in valid_ks},
        "counts_correct": counts_correct,
        "n_samples": n_samples,
        "z3_fallback_rate": total_fallbacks / max(total_evals, 1),
        "per_item": per_item,
    }


def evaluate_z3spec_falsification_completions(
    specs: Sequence[SpecItem],
    mutants: Sequence[MutantItem],
    completions_per_item: Sequence[Sequence[str]],
    *,
    ks: Sequence[int] = (1, 4, 16, 32),
) -> dict[str, Any]:
    """Grade N-sample falsification witnesses on Z3Spec mutants."""
    spec_map = {s.spec_id: s for s in specs}
    n_samples = len(completions_per_item[0]) if completions_per_item else 0
    counts_correct: list[int] = []
    per_item: dict[str, Any] = {}

    for mut, comps in zip(mutants, completions_per_item):
        spec = spec_map[mut.spec_id]
        verdicts: list[int] = []
        for comp in comps:
            ok, _ = verify_witness(spec, mut.mutant_code, comp)
            verdicts.append(1 if ok else 0)
        c = sum(verdicts)
        counts_correct.append(c)
        per_item[mut.mutant_id] = {
            "spec_id": mut.spec_id,
            "band": mut.band,
            "epsilon": mut.epsilon,
            "n_correct": c,
            "n_samples": len(verdicts),
            "verdicts": verdicts,
        }

    valid_ks = [k for k in ks if k <= n_samples]
    return {
        "pass_at_k": {str(k): mean_pass_at_k(counts_correct, n_samples, k) for k in valid_ks},
        "counts_correct": counts_correct,
        "n_samples": n_samples,
        "per_item": per_item,
    }


def build_cruxeval_input_prompt(code: str, output_repr: str) -> str:
    return (
        "Task: Inverse Program Input Prediction (CRUXEval-I).\n"
        f"Given the Python function:\n```python\n{code.strip()}\n```\n"
        f"Find an input argument list `args` (as a Python literal, e.g. `f(x, y)` -> `(x, y)` or single value) "
        f"such that calling `f(...)` returns `{output_repr}`.\n"
        "Output ONLY the Python expression for the call arguments inside <answer>...</answer>."
    )


def build_cruxeval_output_prompt(code: str, input_repr: str) -> str:
    return (
        "Task: Forward Program Output Prediction (CRUXEval-O).\n"
        f"Given the Python function:\n```python\n{code.strip()}\n```\n"
        f"What exact Python value does `f({input_repr})` return?\n"
        "Output ONLY the Python literal return value inside <answer>...</answer>."
    )


def grade_cruxeval_i(code: str, expected_output_repr: str, completion: str) -> bool:
    """Grade CRUXEval-I completion by executing f(pred_args) == expected_output in sandbox."""
    m = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL | re.IGNORECASE)
    raw = (m.group(1) if m else completion).strip()
    raw = re.sub(r"^f\((.*)\)$", r"\1", raw, flags=re.DOTALL).strip()
    try:
        expected_val = ast.literal_eval(expected_output_repr)
    except Exception:
        return False
    # Parse predicted argument(s)
    try:
        parsed_tuple = ast.literal_eval(f"({raw},)")
        args = list(parsed_tuple)
    except Exception:
        return False
    # Convert tuple/list args cleanly for sandbox
    sb = run_in_sandbox(code, "f", [args], timeout_sec=1.0, unwrap_solution=False)
    if not sb.ok or len(sb.results) != 1:
        return False
    got = sb.results[0]
    if isinstance(expected_val, tuple):
        expected_val = list(expected_val)
    return got == expected_val


def grade_cruxeval_o(expected_output_repr: str, completion: str) -> bool:
    """Grade CRUXEval-O completion by exact literal equality."""
    m = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL | re.IGNORECASE)
    raw = (m.group(1) if m else completion).strip().strip("`")
    try:
        exp = ast.literal_eval(expected_output_repr)
        got = ast.literal_eval(raw)
        return got == exp
    except Exception:
        return raw == expected_output_repr.strip()
