#!/usr/bin/env python3
"""Pre-compute Z3Spec-1000 certified mutant bundle and live zero-overlap PyRefute-600 locally (0 CU)."""

from __future__ import annotations

import ast
import copy
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from popper.envs.mutants import (
    audit_blind_heuristic_leakage,
    generate_mutants_for_split_all_bands,
)
from popper.envs.pyrefute import (
    PyRefuteTask,
    _strict_eq,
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
    train_mut_objs = generate_mutants_for_split_all_bands(
        splits["train_all"], bands=("narrow", "coarse", "ultra_thin"), seed=505
    )
    id_mut_objs = generate_mutants_for_split_all_bands(
        splits["id_test"], bands=("narrow", "coarse", "ultra_thin"), seed=101
    )
    mut_train_all = {
        band: [m.to_dict() for m in train_mut_objs[band]]  # type: ignore[index]
        for band in ("narrow", "coarse", "ultra_thin")
    }
    mut_id_test = {
        band: [m.to_dict() for m in id_mut_objs[band]]  # type: ignore[index]
        for band in ("narrow", "coarse", "ultra_thin")
    }
    audits_train = {
        band: audit_blind_heuristic_leakage(splits["train_all"], train_mut_objs[band])  # type: ignore[index]
        for band in ("narrow", "coarse", "ultra_thin")
    }
    audits_id = {
        band: audit_blind_heuristic_leakage(splits["id_test"], id_mut_objs[band])  # type: ignore[index]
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
        "audits_train": audits_train,
        "audits_id": audits_id,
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
        cmp_flips = {
            ast.GtE: ast.Gt,
            ast.Gt: ast.GtE,
            ast.LtE: ast.Lt,
            ast.Lt: ast.LtE,
            ast.Eq: ast.NotEq,
            ast.NotEq: ast.Eq,
        }
        bin_flips = {
            ast.Add: ast.Sub,
            ast.Sub: ast.Add,
        }
        cand_codes: list[str] = []
        seen_cands: set[str] = {code.strip()}

        def _add_cand(t2: ast.AST) -> None:
            ast.fix_missing_locations(t2)
            mc = ast.unparse(t2) + "\n"
            if mc.strip() not in seen_cands:
                seen_cands.add(mc.strip())
                cand_codes.append(mc)

        # 1. Comparison flips (<, <=, >, >=, ==, !=)
        for idx, n in enumerate(nodes):
            if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in cmp_flips:
                t2 = copy.deepcopy(tree)
                tgt = list(ast.walk(t2))[idx]
                tgt.ops[0] = cmp_flips[type(n.ops[0])]()  # type: ignore[attr-defined]
                _add_cand(t2)

        # 2. Boolean operator swaps (and <-> or)
        for idx, n in enumerate(nodes):
            if isinstance(n, ast.BoolOp) and isinstance(n.op, (ast.And, ast.Or)):
                t2 = copy.deepcopy(tree)
                tgt = list(ast.walk(t2))[idx]
                tgt.op = ast.Or() if isinstance(n.op, ast.And) else ast.And()  # type: ignore[attr-defined]
                _add_cand(t2)

        # 3. min <-> max swaps
        for idx, n in enumerate(nodes):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("min", "max"):
                t2 = copy.deepcopy(tree)
                tgt = list(ast.walk(t2))[idx]
                assert isinstance(tgt, ast.Call) and isinstance(tgt.func, ast.Name)
                tgt.func.id = "max" if n.func.id == "min" else "min"
                _add_cand(t2)

        # 4. range(...) off-by-one
        for idx, n in enumerate(nodes):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "range":
                if len(n.args) == 1:
                    t2 = copy.deepcopy(tree)
                    tgt = list(ast.walk(t2))[idx]
                    assert isinstance(tgt, ast.Call)
                    tgt.args[0] = ast.BinOp(left=tgt.args[0], op=ast.Sub(), right=ast.Constant(value=1))
                    _add_cand(t2)

                    t3 = copy.deepcopy(tree)
                    tgt3 = list(ast.walk(t3))[idx]
                    assert isinstance(tgt3, ast.Call)
                    tgt3.args = [ast.Constant(value=1), tgt3.args[0]]
                    _add_cand(t3)
                elif len(n.args) >= 2:
                    t2 = copy.deepcopy(tree)
                    tgt = list(ast.walk(t2))[idx]
                    assert isinstance(tgt, ast.Call)
                    tgt.args[1] = ast.BinOp(left=tgt.args[1], op=ast.Sub(), right=ast.Constant(value=1))
                    _add_cand(t2)

                    t3 = copy.deepcopy(tree)
                    tgt3 = list(ast.walk(t3))[idx]
                    assert isinstance(tgt3, ast.Call)
                    tgt3.args[0] = ast.BinOp(left=tgt3.args[0], op=ast.Add(), right=ast.Constant(value=1))
                    _add_cand(t3)

        # 5. List/string slice off-by-one
        for idx, n in enumerate(nodes):
            if isinstance(n, ast.Slice):
                if n.upper is not None:
                    t2 = copy.deepcopy(tree)
                    tgt = list(ast.walk(t2))[idx]
                    assert isinstance(tgt, ast.Slice) and tgt.upper is not None
                    tgt.upper = ast.BinOp(left=tgt.upper, op=ast.Sub(), right=ast.Constant(value=1))
                    _add_cand(t2)
                if n.lower is not None:
                    t3 = copy.deepcopy(tree)
                    tgt3 = list(ast.walk(t3))[idx]
                    assert isinstance(tgt3, ast.Slice) and tgt3.lower is not None
                    tgt3.lower = ast.BinOp(left=tgt3.lower, op=ast.Add(), right=ast.Constant(value=1))
                    _add_cand(t3)
                elif n.step is None:
                    t3 = copy.deepcopy(tree)
                    tgt3 = list(ast.walk(t3))[idx]
                    assert isinstance(tgt3, ast.Slice)
                    tgt3.lower = ast.Constant(value=1)
                    _add_cand(t3)

        # 6. Integer constant ±1 shifts
        for idx, n in enumerate(nodes):
            if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
                orig = int(n.value)
                for delta in (1, -1):
                    nv = orig + delta
                    if nv == 0 and orig != 0:
                        continue
                    t2 = copy.deepcopy(tree)
                    tgt = list(ast.walk(t2))[idx]
                    assert isinstance(tgt, ast.Constant)
                    tgt.value = nv
                    _add_cand(t2)

        # 7. Arithmetic + <-> - swaps
        for idx, n in enumerate(nodes):
            if isinstance(n, ast.BinOp) and type(n.op) in bin_flips:
                t2 = copy.deepcopy(tree)
                tgt = list(ast.walk(t2))[idx]
                tgt.op = bin_flips[type(n.op)]()  # type: ignore[attr-defined]
                _add_cand(t2)

        best_narrow: tuple[int, str, list[Any], list[Any]] | None = None
        best_wider: tuple[int, str, list[Any], list[Any]] | None = None
        for mcode in cand_codes[:20]:
            sb = run_in_sandbox(mcode, entry_point, inputs, timeout_sec=0.8, unwrap_solution=True)
            if sb.timed_out or sb.rss_exceeded or sb.ast_rejected:
                continue
            if sb.ok and len(sb.results) == len(ref_outs):
                fails = [i for i, (g, e) in enumerate(zip(sb.results, ref_outs)) if not _strict_eq(g, e)]
                passes = [i for i, (g, e) in enumerate(zip(sb.results, ref_outs)) if _strict_eq(g, e)]
                if not fails or not passes:
                    continue
                n_fail = len(fails)
                if 1 <= n_fail <= max(1, len(ref_outs) // 3):
                    if best_narrow is None or n_fail < best_narrow[0]:
                        best_narrow = (n_fail, mcode, inputs[fails[0]], inputs[passes[0]])
                    if n_fail <= 4:
                        break
                elif n_fail <= max(2, len(ref_outs) // 2):
                    if best_wider is None or n_fail < best_wider[0]:
                        best_wider = (n_fail, mcode, inputs[fails[0]], inputs[passes[0]])

        chosen = best_narrow or best_wider
        if chosen is not None:
            return chosen[1], chosen[2], chosen[3]
        return None, None, None

    def _normalize_prompt(text: str) -> str:
        return re.sub(r"\s+", " ", text.strip().lower())

    seen_ast_hashes: set[str] = set()
    seen_norm_prompts: set[str] = set()

    mbpp_tasks: list[PyRefuteTask] = []
    # 1. mbpp-disjoint
    for idx, row in enumerate(mbpp_disjoint):
        if len(mbpp_tasks) >= 320:
            break
        code = row["code"]
        code_hash = normalized_ast_hash(code)
        norm_prompt = _normalize_prompt(row.get("text", ""))
        if code_hash in seen_ast_hashes or (norm_prompt and norm_prompt in seen_norm_prompts):
            continue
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
            seen_ast_hashes.add(code_hash)
            if norm_prompt:
                seen_norm_prompts.add(norm_prompt)
            mbpp_tasks.append(
                PyRefuteTask(
                    task_id=f"mbpp_{row['task_id']}",
                    source="mbpp_disjoint",
                    split="train",
                    entry_point=entry,
                    prompt=row["text"],
                    reference_code=code,
                    ast_hash=code_hash,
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
    lc_tasks: list[PyRefuteTask] = []
    lc_train = list(load_dataset("newfacade/LeetCodeDataset", split="train"))
    for idx, row in enumerate(lc_train):
        if len(lc_tasks) >= 320:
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
        unwrapped_hash = normalized_ast_hash(unwrapped)
        norm_prompt = _normalize_prompt(prompt[:1200])
        if unwrapped_hash in seen_ast_hashes or (norm_prompt and norm_prompt in seen_norm_prompts):
            continue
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
            seen_ast_hashes.add(unwrapped_hash)
            if norm_prompt:
                seen_norm_prompts.add(norm_prompt)
            lc_tasks.append(
                PyRefuteTask(
                    task_id=f"lc_{row.get('task_id', idx)}",
                    source="leetcode",
                    split="train",
                    entry_point=entry,
                    prompt=prompt[:1200],
                    reference_code=unwrapped,
                    ast_hash=unwrapped_hash,
                    frozen_inputs=vecs,
                    frozen_outputs=sb.results,
                    mutant_code=mcode,
                    mutant_fail_input=fail_in,
                    mutant_pass_input=pass_in,
                )
            )
        except Exception:
            continue

    # Stratified deterministic 70/30 train/test split per source (ensuring >= 120 test tasks)
    def _assign_splits(source_tasks: list[PyRefuteTask], test_frac: float = 0.30) -> list[PyRefuteTask]:
        with_mut = [t for t in source_tasks if t.mutant_code is not None]
        no_mut = [t for t in source_tasks if t.mutant_code is None]
        out: list[PyRefuteTask] = []
        for group in (with_mut, no_mut):
            n_test = int(round(len(group) * test_frac))
            n_train = len(group) - n_test
            for i, t in enumerate(group):
                split_lbl = "train" if i < n_train else "test"
                out.append(
                    PyRefuteTask(
                        task_id=t.task_id,
                        source=t.source,
                        split=split_lbl,
                        entry_point=t.entry_point,
                        prompt=t.prompt,
                        reference_code=t.reference_code,
                        ast_hash=t.ast_hash,
                        frozen_inputs=t.frozen_inputs,
                        frozen_outputs=t.frozen_outputs,
                        mutant_code=t.mutant_code,
                        mutant_fail_input=t.mutant_fail_input,
                        mutant_pass_input=t.mutant_pass_input,
                    )
                )
        return out

    tasks = _assign_splits(mbpp_tasks, test_frac=0.30) + _assign_splits(lc_tasks, test_frac=0.30)

    # Enforce strict zero intra-dataset and cross-split AST-hash and normalized-prompt uniqueness.
    assert len({t.ast_hash for t in tasks}) == len(tasks), "Duplicate ast_hash detected in PyRefute tasks"
    norm_prompts = [_normalize_prompt(t.prompt) for t in tasks if t.prompt.strip()]
    assert len(set(norm_prompts)) == len(norm_prompts), "Duplicate normalized prompt detected in PyRefute tasks"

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
