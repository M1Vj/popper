#!/usr/bin/env python3
"""Pre-compute Z3Spec-1000 certified mutant bundle and live zero-overlap PyRefute-600 locally (0 CU)."""

from __future__ import annotations

import ast
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from popper.envs.mutants import audit_blind_heuristic_leakage, generate_mutants_for_split
from popper.envs.pyrefute import (
    PyRefuteTask,
    filter_disjoint_mbpp,
    generate_frozen_vectors_hypothesis,
    is_primitive_leetcode_task,
    normalized_ast_hash,
    save_pyrefute_dataset,
    unwrap_solution_method,
    verify_zero_overlap_against_evalplus,
)
from popper.envs.sandbox import run_in_sandbox
from popper.envs.z3spec import generate_z3spec_splits


def build_z3spec_bundle(out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    splits = generate_z3spec_splits(seed=20261204, n_train=800, n_id_test=200, n_ood_test=200)
    mut_train_all = {
        band: [m.to_dict() for m in generate_mutants_for_split(splits["train_all"], band=band, seed=505)]  # type: ignore[arg-type]
        for band in ("narrow", "coarse", "ultra_thin")
    }
    mut_id_test = {
        band: [m.to_dict() for m in generate_mutants_for_split(splits["id_test"], band=band, seed=101)]  # type: ignore[arg-type]
        for band in ("narrow", "coarse", "ultra_thin")
    }
    payload = {
        "seed": 20261204,
        "splits": {k: [s.to_dict() for s in v] for k, v in splits.items()},
        "mutants_train_all": mut_train_all,
        "mutants_id_test": mut_id_test,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    summary = {
        "path": str(out_path),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "train_all_mutants": {b: len(v) for b, v in mut_train_all.items()},
        "id_test_mutants": {b: len(v) for b, v in mut_id_test.items()},
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"[build] Z3Spec-1000 bundle ready: {summary}", flush=True)
    return summary


def build_pyrefute_600(out_path: Path) -> dict[str, Any]:
    from datasets import load_dataset

    t0 = time.perf_counter()
    mbpp_train = list(load_dataset("google-research-datasets/mbpp", split="train"))
    mbpp_val = list(load_dataset("google-research-datasets/mbpp", split="validation"))
    mbpp_test = list(load_dataset("google-research-datasets/mbpp", split="test"))
    mbppplus = list(load_dataset("evalplus/mbppplus", split="test"))
    heplus = list(load_dataset("evalplus/humanevalplus", split="test"))

    mbpp_disjoint = filter_disjoint_mbpp(mbpp_train + mbpp_val + mbpp_test, mbppplus, heplus)
    tasks: list[PyRefuteTask] = []

    def _mutate_python(
        code: str, entry_point: str, inputs: list[list[Any]], ref_outs: list[Any]
    ) -> tuple[str | None, list[Any] | None, list[Any] | None]:
        tree = ast.parse(code)
        nodes = list(ast.walk(tree))
        flips = {
            ast.GtE: ast.Gt,
            ast.Gt: ast.GtE,
            ast.LtE: ast.Lt,
            ast.Lt: ast.LtE,
            ast.Add: ast.Sub,
            ast.Sub: ast.Add,
        }
        for idx, n in enumerate(nodes):
            if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in flips:
                t2 = copy.deepcopy(tree)
                tgt = list(ast.walk(t2))[idx]
                tgt.ops[0] = flips[type(n.ops[0])]()  # type: ignore[attr-defined]
                mcode = ast.unparse(t2) + "\n"
                sb = run_in_sandbox(mcode, entry_point, inputs, timeout_sec=1.0, unwrap_solution=True)
                if sb.ok and len(sb.results) == len(ref_outs):
                    fails = [i for i, (g, e) in enumerate(zip(sb.results, ref_outs)) if g != e]
                    passes = [i for i, (g, e) in enumerate(zip(sb.results, ref_outs)) if g == e]
                    if 1 <= len(fails) <= max(1, len(ref_outs) // 3) and passes:
                        return mcode, inputs[fails[0]], inputs[passes[0]]
        return None, None, None

    # 1. mbpp-disjoint
    for idx, row in enumerate(mbpp_disjoint):
        if len(tasks) >= 320:
            break
        code = row["code"]
        try:
            tree = ast.parse(code)
            fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            if not fns:
                continue
            fn = fns[-1]
            entry = fn.name
            n_args = len(fn.args.args)
            if n_args < 1 or n_args > 3:
                continue
            test_list = row.get("test_list") or []
            param_types = ["int"] * n_args
            if test_list:
                t_ex = test_list[0]
                if "[" in t_ex and "]" in t_ex:
                    param_types[0] = "list[int]"
                elif "'" in t_ex or '"' in t_ex:
                    param_types[0] = "str"
            vecs = generate_frozen_vectors_hypothesis(param_types, n_vectors=64, seed=2026 + idx)
            sb = run_in_sandbox(code, entry, vecs, timeout_sec=1.0, unwrap_solution=False)
            if not sb.ok or len(sb.results) != len(vecs):
                continue
            if len({json.dumps(x, sort_keys=True) for x in sb.results}) < 2:
                continue
            mcode, fail_in, pass_in = _mutate_python(code, entry, vecs, sb.results)
            split_lbl = "train" if len(tasks) < 220 else "test"
            tasks.append(
                PyRefuteTask(
                    task_id=f"mbpp_{row['task_id']}",
                    source="mbpp_disjoint",
                    split=split_lbl,
                    entry_point=entry,
                    prompt=row["text"],
                    reference_code=code,
                    ast_hash=normalized_ast_hash(code),
                    frozen_inputs=vecs,
                    frozen_outputs=sb.results,
                    mutant_code=mcode,
                    mutant_fail_input=fail_in,
                    mutant_pass_input=pass_in,
                )
            )
        except Exception:
            continue

    # 2. newfacade/LeetCodeDataset (primitive-typed pure methods, Solution().<entry_point> unwrapped)
    lc_kept = 0
    lc_train = list(load_dataset("newfacade/LeetCodeDataset", split="train"))
    for idx, row in enumerate(lc_train):
        if lc_kept >= 280:
            break
        code = row.get("completion") or row.get("code") or ""
        prompt = row.get("problem_description") or row.get("prompt") or ""
        entry = row.get("entry_point") or ""
        if not code or not entry:
            continue
        if "." in entry:
            entry = entry.split(".")[-1].strip()
        if not is_primitive_leetcode_task(code, prompt=prompt, entry_point=entry):
            continue
        unwrapped = unwrap_solution_method(code, entry)
        try:
            tree = ast.parse(code)
            target_fn = None
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == "Solution":
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and item.name == entry:
                            target_fn = item
                            break
            if target_fn is None:
                continue
            args = [a for a in target_fn.args.args if a.arg != "self"]
            param_types = [ast.unparse(a.annotation) if a.annotation else "int" for a in args]
            vecs = generate_frozen_vectors_hypothesis(param_types, n_vectors=64, seed=9000 + idx)
            sb = run_in_sandbox(unwrapped, entry, vecs, timeout_sec=1.0, unwrap_solution=True)
            if not sb.ok or len(sb.results) != len(vecs):
                continue
            if len({json.dumps(x, sort_keys=True) for x in sb.results}) < 2:
                continue
            mcode, fail_in, pass_in = _mutate_python(unwrapped, entry, vecs, sb.results)
            split_lbl = "train" if lc_kept < 180 else "test"
            tasks.append(
                PyRefuteTask(
                    task_id=f"lc_{row.get('task_id', idx)}",
                    source="leetcode",
                    split=split_lbl,
                    entry_point=entry,
                    prompt=prompt[:1200],
                    reference_code=unwrapped,
                    ast_hash=normalized_ast_hash(unwrapped),
                    frozen_inputs=vecs,
                    frozen_outputs=sb.results,
                    mutant_code=mcode,
                    mutant_fail_input=fail_in,
                    mutant_pass_input=pass_in,
                )
            )
            lc_kept += 1
        except Exception:
            continue

    overlap_report = verify_zero_overlap_against_evalplus(tasks, mbppplus, heplus)
    assert overlap_report["zero_leakage_ok"], f"Overlap detected: {overlap_report}"
    save_pyrefute_dataset(tasks, out_path)
    summary = {
        "n_total": len(tasks),
        "n_train": sum(1 for t in tasks if t.split == "train"),
        "n_test": sum(1 for t in tasks if t.split == "test"),
        "n_mbpp_disjoint": sum(1 for t in tasks if t.source == "mbpp_disjoint"),
        "n_leetcode_primitive": sum(1 for t in tasks if t.source == "leetcode"),
        "n_with_mutants": sum(1 for t in tasks if t.mutant_code is not None),
        "overlap_audit": overlap_report,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"[build] PyRefute-600 ready: {summary}", flush=True)
    return summary


def main() -> int:
    z3_path = REPO_ROOT / "src" / "popper" / "data" / "z3spec_1000.json"
    pr_path = REPO_ROOT / "src" / "popper" / "data" / "pyrefute_600.json"
    build_z3spec_bundle(z3_path)
    build_pyrefute_600(pr_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
