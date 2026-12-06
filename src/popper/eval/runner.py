"""Offline batched evaluation harness (Z3Spec ID/OOD, PyRefute, HumanEval+, MBPP+, CRUXEval-I/O)."""

from __future__ import annotations

import ast
import concurrent.futures
import json
import multiprocessing
import os
import re
import textwrap
from typing import Any, Sequence

from popper.envs.mutants import MutantItem
from popper.envs.pyrefute import PyRefuteTask, verify_pyrefute_synthesis, verify_pyrefute_witness
from popper.envs.sandbox import ASTSafetyError, check_ast_safety, run_in_sandbox
from popper.envs.z3spec import SpecItem, extract_python_code, verify_synthesis, verify_witness
from popper.eval.nfl_diagnostic import mean_pass_at_k
from popper.rl.prompts import (
    build_exec_prompt,
    build_falsify_prompt,
    build_synthesis_prompt,
    format_chat_prompt,
)
from popper.rl.dr_grpo import verify_joint_exec


def _verify_z3_synthesis_task(task: tuple[SpecItem, str]) -> tuple[bool, bool]:
    """Top-level picklable worker for CUDA-safe spawn ProcessPoolExecutor Z3 grading."""
    spec, comp = task
    res = verify_synthesis(spec, comp)
    return bool(res.passed), bool(res.used_fallback)


def evaluate_z3spec_synthesis_completions(
    specs: Sequence[SpecItem],
    completions_per_spec: Sequence[Sequence[str]],
    *,
    ks: Sequence[int] = (1, 4, 16, 32),
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Grade N-sample synthesis completions on Z3Spec with full fallback telemetry."""
    if len(specs) != len(completions_per_spec):
        raise ValueError("specs and completions_per_spec length mismatch")
    n_samples = len(completions_per_spec[0]) if completions_per_spec else 0
    counts_correct: list[int] = []
    per_item: dict[str, Any] = {}
    total_evals = 0
    total_fallbacks = 0

    # Deduplicate (spec_idx, extracted_code) pairs across all specs before Z3 verification
    unique_keys: list[tuple[int, str]] = []
    unique_tasks: list[tuple[SpecItem, str]] = []
    seen_task_idx: dict[tuple[int, str], int] = {}
    comp_key_lists: list[list[tuple[int, str]]] = []
    for s_idx, (spec, comps) in enumerate(zip(specs, completions_per_spec)):
        row_keys: list[tuple[int, str]] = []
        for comp in comps:
            key = (s_idx, extract_python_code(comp).strip())
            row_keys.append(key)
            if key not in seen_task_idx:
                seen_task_idx[key] = len(unique_tasks)
                unique_keys.append(key)
                unique_tasks.append((spec, comp))
        comp_key_lists.append(row_keys)

    n_workers = (
        int(max_workers)
        if max_workers is not None
        else min(8, max(1, (os.cpu_count() or 1)))
    )
    results_map: dict[tuple[int, str], tuple[bool, bool]] = {}
    if n_workers >= 2 and len(unique_tasks) >= 32:
        try:
            mp_ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=n_workers, mp_context=mp_ctx
            ) as ex:
                chunksize = max(1, len(unique_tasks) // (n_workers * 4))
                for key, outcome in zip(
                    unique_keys,
                    ex.map(_verify_z3_synthesis_task, unique_tasks, chunksize=chunksize),
                ):
                    results_map[key] = outcome
        except Exception:
            results_map.clear()

    if len(results_map) != len(unique_tasks):
        for key, task in zip(unique_keys, unique_tasks):
            if key not in results_map:
                results_map[key] = _verify_z3_synthesis_task(task)

    for spec, row_keys in zip(specs, comp_key_lists):
        verdicts: list[int] = []
        fb_count = 0
        for key in row_keys:
            passed, used_fallback = results_map[key]
            total_evals += 1
            if used_fallback:
                total_fallbacks += 1
                fb_count += 1
            verdicts.append(1 if passed else 0)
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
        wit_cache: dict[str, bool] = {}
        for comp in comps:
            key = comp.strip()
            ok = wit_cache.get(key)
            if ok is None:
                ok, _ = verify_witness(spec, mut.mutant_code, comp)
                wit_cache[key] = bool(ok)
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


def _strip_answer_payload(completion: str) -> str:
    """Extract `<answer>...</answer>` payload and strip optional markdown code fences."""
    m = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL | re.IGNORECASE)
    raw = (m.group(1) if m else completion).strip()
    fence = re.match(r"^```(?:python)?\s*\n?(.*?)\n?```$", raw, re.DOTALL | re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    elif raw.startswith("`") and raw.endswith("`") and len(raw) >= 2:
        raw = raw[1:-1].strip()
    return raw


def _strict_literal_eq(a: Any, b: Any) -> bool:
    """Strict structural and type equality (`1` != `True`, `0` != `False`, `(1,)` != `[1]`)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_strict_literal_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        for k, v in a.items():
            if not any(type(k) is type(kb) and k == kb and _strict_literal_eq(v, vb) for kb, vb in b.items()):
                return False
        return True
    if isinstance(a, (set, frozenset)):
        if len(a) != len(b):
            return False
        return all(any(type(x) is type(y) and x == y for y in b) for x in a)
    return bool(a == b)


_STRICT_EQ_HELPER_SRC = """\
def _popper_strict_eq(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_popper_strict_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        for k, v in a.items():
            matched = False
            for kb, vb in b.items():
                if type(k) is type(kb) and k == kb and _popper_strict_eq(v, vb):
                    matched = True
                    break
            if not matched:
                return False
        return True
    if isinstance(a, (set, frozenset)):
        if len(a) != len(b):
            return False
        for x in a:
            matched = False
            for y in b:
                if type(x) is type(y) and x == y:
                    matched = True
                    break
            if not matched:
                return False
        return True
    return bool(a == b)
"""


def _extract_prompt_imports_and_helpers(prompt: str, entry_point: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Safely extract top-level import statements and helper functions from a HumanEval+ prompt via AST."""
    tree: ast.Module | None = None
    for candidate_src in (prompt, prompt.rstrip() + "\n    pass\n"):
        try:
            tree = ast.parse(candidate_src)
            break
        except SyntaxError:
            continue

    imports: list[str] = []
    helpers: list[tuple[str, str]] = []
    if tree is None:
        for line in prompt.splitlines():
            if re.match(r"^(?:import\s+[A-Za-z_]|from\s+[A-Za-z_][A-Za-z0-9_.]*\s+import\s+)", line):
                imports.append(line.strip())
        return imports, helpers

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            seg = ast.get_source_segment(prompt, node)
            imports.append((seg or ast.unparse(node)).strip())
        elif isinstance(node, ast.FunctionDef) and node.name != entry_point:
            seg = ast.get_source_segment(prompt, node)
            helpers.append((node.name, (seg or ast.unparse(node)).strip()))
    return imports, helpers


def build_humaneval_plus_prompt(row: dict[str, Any]) -> str:
    """Build zero-shot HumanEval+ synthesis prompt."""
    return (
        "Complete the following Python function accurately for all edge cases.\n"
        f"```python\n{row['prompt']}\n```\n"
        "Return the complete function implementation inside a single ```python ... ``` block."
    )


def grade_humaneval_plus(row: dict[str, Any], completion: str, *, timeout_sec: float = 2.0) -> bool:
    """Grade a completion against the official EvalPlus HumanEval+ hidden test harness."""
    cand = extract_python_code(completion)
    if not cand.strip():
        return False

    prompt = str(row["prompt"])
    entry = str(row["entry_point"])
    test_code = str(row["test"])

    has_entry_def = bool(re.search(rf"(?m)^\s*def\s+{re.escape(entry)}\s*\(", cand))
    if not has_entry_def:
        # Handle bodies whose first line or full block had leading spaces stripped by `extract_python_code`.
        # Use `compile(...)` + AST body-length check so `return` isn't left at module top level.
        assembled = prompt + "\n" + cand
        candidates = (
            (prompt + "\n" + cand, prompt + "\n    " + cand, prompt + "\n" + textwrap.indent(cand, "    "))
            if cand[:1] in (" ", "\t")
            else (prompt + "\n    " + cand, prompt + "\n" + textwrap.indent(cand, "    "), prompt + "\n" + cand)
        )
        for candidate_try in candidates:
            try:
                tree = ast.parse(candidate_try)
                compile(tree, "<candidate>", "exec")
                fn = next(
                    (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry),
                    None,
                )
                if fn is not None and len(fn.body) > 1:
                    assembled = candidate_try
                    break
            except SyntaxError:
                continue
        cand = assembled
    else:
        prompt_imports, prompt_helpers = _extract_prompt_imports_and_helpers(prompt, entry)
        cand_lines = {ln.strip() for ln in cand.splitlines()}
        prefix_parts: list[str] = [imp for imp in prompt_imports if imp not in cand_lines]
        for helper_name, helper_src in prompt_helpers:
            if not re.search(rf"(?m)^\s*def\s+{re.escape(helper_name)}\s*\(", cand):
                prefix_parts.append(helper_src)
        if prefix_parts:
            cand = "\n\n".join(prefix_parts) + "\n\n" + cand

    check_prog = (
        f"{cand}\n\n{test_code}\n\n"
        "def popper_eval_runner():\n"
        f"    check({entry})\n"
        "    return 1\n"
    )
    sb = run_in_sandbox(
        check_prog,
        "popper_eval_runner",
        [[]],
        timeout_sec=timeout_sec,
        unwrap_solution=False,
        trusted_test_harness=True,
        candidate_code_to_audit=cand,
    )
    return bool(sb.ok and sb.results == [1])


def build_mbpp_plus_prompt(row: dict[str, Any]) -> str:
    """Build MBPP+ prompt with ONLY the task description and at most 1 example assert (no test-suite leakage)."""
    examples = [str(t).strip() for t in (row.get("test_list") or []) if str(t).strip()][:1]
    example_block = f"\nExample test:\n```python\n{examples[0]}\n```\n" if examples else "\n"
    return (
        f"Write a Python function to solve the following task:\n{row['prompt']}\n"
        f"{example_block}\n"
        "Return the complete Python function inside a single ```python ... ``` block."
    )


def grade_mbpp_plus(row: dict[str, Any], completion: str, *, timeout_sec: float = 2.0) -> bool:
    """Grade a completion against the full 80x EvalPlus MBPP+ hidden test suite (`row['test']`)."""
    cand = extract_python_code(completion)
    if not cand.strip():
        return False

    test_imports = [str(imp).strip() for imp in (row.get("test_imports") or []) if str(imp).strip()]
    cand_lines = {ln.strip() for ln in cand.splitlines()}
    missing_imports = [imp for imp in test_imports if imp not in cand_lines]
    if missing_imports:
        cand = "\n".join(missing_imports) + "\n" + cand

    test_code = str(row["test"])
    # EvalPlus MBPP+ `row["test"]` executes all assertion(...) checks at top level when exec'd.
    check_prog = f"{cand}\n\n{test_code}\n\ndef popper_eval_runner():\n    return 1\n"
    sb = run_in_sandbox(
        check_prog,
        "popper_eval_runner",
        [[]],
        timeout_sec=timeout_sec,
        unwrap_solution=False,
        trusted_test_harness=True,
        candidate_code_to_audit=cand,
    )
    return bool(sb.ok and sb.results == [1])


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


def grade_cruxeval_i(
    code: str,
    expected_output_repr: str,
    completion: str,
    *,
    timeout_sec: float = 1.5,
) -> bool:
    """Grade CRUXEval-I completion by executing f(*args) and checking exact typed equality INSIDE the sandbox."""
    raw = _strip_answer_payload(completion)
    raw = re.sub(r"^f\((.*)\)$", r"\1", raw, flags=re.DOTALL).strip()

    try:
        mod_ast = ast.parse(code)
    except SyntaxError:
        return False
    fn_node = next(
        (n for n in mod_ast.body if isinstance(n, ast.FunctionDef) and n.name == "f"),
        None,
    )
    if fn_node is None:
        fn_node = next((n for n in mod_ast.body if isinstance(n, ast.FunctionDef)), None)
    if fn_node is None:
        return False
    fn_name = fn_node.name
    n_args = len(fn_node.args.args)

    try:
        expected_val = ast.literal_eval(expected_output_repr)
    except Exception:
        return False

    if n_args == 0:
        if raw in ("", "()", "[]"):
            args_expr = "()"
        else:
            try:
                parsed_empty = ast.literal_eval(raw)
                if parsed_empty in ((), []):
                    args_expr = "()"
                else:
                    return False
            except Exception:
                return False
    else:
        try:
            parsed_tuple = ast.literal_eval(f"({raw},)")
            args = list(parsed_tuple)
            if (
                n_args > 1
                and len(args) == 1
                and isinstance(args[0], (tuple, list))
                and len(args[0]) == n_args
            ):
                args = list(args[0])
            args_expr = repr(tuple(args))
        except Exception:
            if not raw:
                return False
            candidate_expr = f"({raw},)"
            try:
                ast.parse(candidate_expr, mode="eval")
                check_ast_safety(f"_args = {candidate_expr}", allow_class_solution=False)
            except (SyntaxError, ASTSafetyError):
                return False
            args_expr = candidate_expr

    check_prog = (
        f"{code}\n\n"
        f"{_STRICT_EQ_HELPER_SRC}\n"
        "def popper_eval_runner():\n"
        f"    _args = {args_expr}\n"
        f"    if {n_args} > 1 and len(_args) == 1 and isinstance(_args[0], (tuple, list)) and len(_args[0]) == {n_args}:\n"
        "        _args = tuple(_args[0])\n"
        f"    _got = {fn_name}(*_args)\n"
        f"    _exp = {repr(expected_val)}\n"
        "    return int(_popper_strict_eq(_got, _exp))\n"
    )
    sb = run_in_sandbox(check_prog, "popper_eval_runner", [[]], timeout_sec=timeout_sec, unwrap_solution=False)
    return bool(sb.ok and sb.results == [1])


def grade_cruxeval_o(expected_output_repr: str, completion: str) -> bool:
    """Grade CRUXEval-O completion by strict literal and type equality (`1` != `True`, `0` != `False`)."""
    raw = _strip_answer_payload(completion)
    try:
        exp = ast.literal_eval(expected_output_repr)
        got = ast.literal_eval(raw)
        return _strict_literal_eq(got, exp)
    except Exception:
        return raw == expected_output_repr.strip()
