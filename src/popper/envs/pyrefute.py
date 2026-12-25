"""PyRefute-600: Real-Python verifiable environment with strict zero-leakage & frozen oracles.

Implements P0-G4, P0-G2, and P1-G6:
- Loads ungated `newfacade/LeetCodeDataset` filtered STRICTLY to primitive-typed pure methods
  (excluding ListNode, TreeNode, Node, Graph, NestedInteger, MountainArray, etc.) with
  canonical `Solution().<entry_point>` unwrapping.
- Loads `google-research-datasets/mbpp` STRICTLY minus ALL 378 `evalplus/mbppplus` task_ids
  (closing the live-verified 108-task overlap) AND minus any normalized AST-hash collision
  with `evalplus/mbppplus` or `evalplus/humanevalplus`.
- Pre-freezes deterministic 64-vector Hypothesis + edge-case input/output suites offline so
  RL training executes zero live Hypothesis calls (< 2 ms/check in root-safe sandbox).
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from popper.envs.sandbox import check_ast_safety, run_in_sandbox

DISALLOWED_LEETCODE_TOKENS = (
    "ListNode",
    "TreeNode",
    "Node",
    "NestedInteger",
    "MountainArray",
    "CustomFunction",
    "Master",
    "GridMaster",
    "Sea",
    "HtmlParser",
    "GuessGame",
    "VersionControl",
    "Employee",
    "QuadTree",
)

PRIMITIVE_TYPE_RE = re.compile(
    r"^(?:int|float|bool|str|None|List|list|Dict|dict|Tuple|tuple|Set|set|Optional|Union|Sequence|\[|\]|,|\s|\|)+$"
)


@dataclass(frozen=True)
class PyRefuteTask:
    task_id: str
    source: str  # "leetcode" | "mbpp_disjoint"
    split: str  # "train" | "test"
    entry_point: str
    prompt: str
    reference_code: str
    ast_hash: str
    frozen_inputs: list[list[Any]]
    frozen_outputs: list[Any]
    mutant_code: str | None = None
    mutant_fail_input: list[Any] | None = None
    mutant_pass_input: list[Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "source": self.source,
            "split": self.split,
            "entry_point": self.entry_point,
            "prompt": self.prompt,
            "reference_code": self.reference_code,
            "ast_hash": self.ast_hash,
            "frozen_inputs": self.frozen_inputs,
            "frozen_outputs": self.frozen_outputs,
            "mutant_code": self.mutant_code,
            "mutant_fail_input": self.mutant_fail_input,
            "mutant_pass_input": self.mutant_pass_input,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PyRefuteTask":
        return cls(
            task_id=data["task_id"],
            source=data["source"],
            split=data["split"],
            entry_point=data["entry_point"],
            prompt=data["prompt"],
            reference_code=data["reference_code"],
            ast_hash=data["ast_hash"],
            frozen_inputs=list(data["frozen_inputs"]),
            frozen_outputs=list(data["frozen_outputs"]),
            mutant_code=data.get("mutant_code"),
            mutant_fail_input=data.get("mutant_fail_input"),
            mutant_pass_input=data.get("mutant_pass_input"),
        )


def normalized_ast_hash(code: str) -> str:
    """Compute a structural AST hash (invariant to comments, whitespace, docstrings)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()

    # Strip docstrings
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
    dumped = ast.dump(tree, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def is_primitive_leetcode_task(code: str, prompt: str = "", entry_point: str = "") -> bool:
    """Return True iff a LeetCode task is a pure primitive-typed Solution method."""
    combined = f"{prompt}\n{code}"
    for tok in DISALLOWED_LEETCODE_TOKENS:
        if re.search(rf"\b{re.escape(tok)}\b", combined):
            return False
    try:
        tree = check_ast_safety(code, allow_class_solution=True)
    except Exception:
        return False

    # Locate target function (either top-level or method on class Solution)
    target_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Solution":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and (not entry_point or item.name == entry_point):
                    target_fn = item
                    break
        elif isinstance(node, ast.FunctionDef) and (not entry_point or node.name == entry_point):
            target_fn = node

    if target_fn is None:
        return False

    # Require non-empty primitive-compatible annotations if annotated
    args = [a for a in target_fn.args.args if a.arg != "self"]
    if not args or len(args) > 4:
        return False
    for a in args:
        if a.annotation is not None:
            ann_str = ast.unparse(a.annotation)
            if not PRIMITIVE_TYPE_RE.match(ann_str):
                return False
    if target_fn.returns is not None:
        ret_str = ast.unparse(target_fn.returns)
        if not PRIMITIVE_TYPE_RE.match(ret_str):
            return False
    return True


def unwrap_solution_method(code: str, entry_point: str) -> str:
    """Canonicalize `class Solution: def <entry_point>(self, ...)` to pure top-level code if needed.

    Preserves helper methods via Solution().<entry_point> wrapper while exposing a clean
    top-level callable `def <entry_point>(*args): return Solution().<entry_point>(*args)`.
    """
    tree = ast.parse(code)
    has_top_level = any(isinstance(n, ast.FunctionDef) and n.name == entry_point for n in tree.body)
    if has_top_level:
        return code.strip() + "\n"
    has_solution = any(isinstance(n, ast.ClassDef) and n.name == "Solution" for n in tree.body)
    if has_solution:
        # Find argument list of Solution.<entry_point>
        params: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "Solution":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == entry_point:
                        params = [a.arg for a in item.args.args if a.arg != "self"]
                        break
        arg_sig = ", ".join(params)
        return f"{code.strip()}\n\ndef {entry_point}({arg_sig}):\n    return Solution().{entry_point}({arg_sig})\n"
    return code.strip() + "\n"


def _extract_mbppplus_ids(mbppplus_rows: Sequence[dict[str, Any]]) -> set[int]:
    ids: set[int] = set()
    for row in mbppplus_rows:
        raw_id = str(row.get("task_id", ""))
        m = re.search(r"(\d+)$", raw_id)
        if m:
            ids.add(int(m.group(1)))
    return ids


def filter_disjoint_mbpp(
    mbpp_rows: Sequence[dict[str, Any]],
    mbppplus_rows: Sequence[dict[str, Any]],
    humanevalplus_rows: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Filter MBPP rows strictly excluding ALL MBPP+ task_ids and AST-hash overlaps."""
    excluded_ids = _extract_mbppplus_ids(mbppplus_rows)
    excluded_hashes: set[str] = set()
    for row in mbppplus_rows:
        code = row.get("code") or row.get("canonical_solution") or ""
        if code:
            excluded_hashes.add(normalized_ast_hash(code))
    for row in humanevalplus_rows:
        code = (row.get("prompt", "") + "\n" + row.get("canonical_solution", "")).strip()
        if code:
            excluded_hashes.add(normalized_ast_hash(code))

    kept: list[dict[str, Any]] = []
    for row in mbpp_rows:
        tid = int(row["task_id"])
        if tid in excluded_ids:
            continue
        code = row.get("code", "")
        if not code:
            continue
        h = normalized_ast_hash(code)
        if h in excluded_hashes:
            continue
        try:
            check_ast_safety(code, allow_class_solution=False)
        except Exception:
            continue
        kept.append(row)
    return kept


def generate_frozen_vectors_hypothesis(
    param_types: Sequence[str],
    n_vectors: int = 64,
    seed: int = 20261204,
) -> list[list[Any]]:
    """Generate deterministic 64-vector Hypothesis + edge-case input suite offline."""
    from hypothesis import strategies as st

    import random

    rng = random.Random(seed)
    edge_pool: dict[str, list[Any]] = {
        "int": [0, 1, -1, 2, -2, 5, -5, 10, -10, 100, -100],
        "bool": [False, True],
        "float": [0.0, 1.0, -1.0, 0.5, -2.5],
        "str": ["", "a", "ab", "aba", "abc", "aaa", "hello", "0", "a b"],
        "list_int": [[], [0], [1], [-1], [1, 2], [2, 1], [1, 1, 1], [-3, 0, 3], [5, 2, 8, 1]],
        "list_str": [[], ["a"], ["a", "b"], ["aa", "aa"]],
    }

    def _strat_for(t: str) -> Any:
        tl = t.lower().replace(" ", "")
        if "list[int]" in tl or "sequence[int]" in tl:
            return st.lists(st.integers(-20, 20), min_size=0, max_size=8)
        if "list[str]" in tl:
            return st.lists(st.text("abcdef", min_size=0, max_size=5), min_size=0, max_size=6)
        if "bool" in tl:
            return st.booleans()
        if "float" in tl:
            return st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)
        if "str" in tl:
            return st.text("abcdef0123 ", min_size=0, max_size=10)
        return st.integers(-30, 30)

    def _edge_key(t: str) -> str:
        tl = t.lower().replace(" ", "")
        if "list[int]" in tl or "sequence[int]" in tl:
            return "list_int"
        if "list[str]" in tl:
            return "list_str"
        if "bool" in tl:
            return "bool"
        if "float" in tl:
            return "float"
        if "str" in tl:
            return "str"
        return "int"

    vectors: list[list[Any]] = []
    seen: set[str] = set()

    # 1. Deterministic edge-case grid first (first ~24 vectors)
    keys = [_edge_key(t) for t in param_types]
    for idx in range(24):
        vec = [edge_pool[k][(idx + p) % len(edge_pool[k])] for p, k in enumerate(keys)]
        sig = json.dumps(vec, sort_keys=True)
        if sig not in seen:
            seen.add(sig)
            vectors.append(vec)

    # 2. Deterministic Hypothesis draws using seeded random state
    strats = [_strat_for(t) for t in param_types]
    from hypothesis.internal.conjecture.data import ConjectureData

    attempts = 0
    while len(vectors) < n_vectors and attempts < n_vectors * 15:
        attempts += 1
        vec = []
        for s in strats:
            try:
                cd = ConjectureData.for_buffer(bytes(rng.getrandbits(8) for _ in range(128)))
                vec.append(cd.draw(s))
            except Exception:
                k = _edge_key(param_types[len(vec)])
                vec.append(rng.choice(edge_pool[k]))
        sig = json.dumps(vec, sort_keys=True)
        if sig not in seen:
            seen.add(sig)
            vectors.append(vec)
    return vectors[:n_vectors]


def _strict_eq(a: Any, b: Any) -> bool:
    """Equality check that distinguishes `bool` from `int`/`float` recursively (`True != 1`, `False != 0`)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_strict_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_strict_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) != len(b):
            return False
        for k, va in a.items():
            if not any(type(kb) is type(k) and kb == k and _strict_eq(va, vb) for kb, vb in b.items()):
                return False
        return True
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a == b
        return False
    return a == b


def verify_pyrefute_synthesis(task: PyRefuteTask, candidate_code: str) -> tuple[bool, str | None]:
    """Grade candidate Python implementation against frozen 64-vector oracle in root-safe sandbox."""
    sb = run_in_sandbox(
        candidate_code,
        task.entry_point,
        task.frozen_inputs,
        timeout_sec=1.5,
        unwrap_solution=True,
    )
    if not sb.ok:
        return False, sb.error
    if len(sb.results) != len(task.frozen_outputs):
        return False, "OutputLengthMismatch"
    for got, exp in zip(sb.results, task.frozen_outputs):
        if not _strict_eq(got, exp):
            return False, "WrongAnswer"
    return True, None


def verify_pyrefute_witness(
    task: PyRefuteTask,
    mutant_code: str,
    candidate_args: list[Any],
) -> bool:
    """Verify whether `candidate_args` falsifies `mutant_code` vs `task.reference_code`."""
    sb_ref = run_in_sandbox(
        task.reference_code,
        task.entry_point,
        [candidate_args],
        timeout_sec=1.0,
        unwrap_solution=True,
    )
    if not sb_ref.ok or len(sb_ref.results) != 1:
        return False
    sb_mut = run_in_sandbox(
        mutant_code,
        task.entry_point,
        [candidate_args],
        timeout_sec=1.0,
        unwrap_solution=True,
    )
    if sb_mut.timed_out or sb_mut.rss_exceeded or sb_mut.ast_rejected:
        # P1-5 anti-hack: timeout, RSS exhaustion, or AST rejection NEVER count as a valid witness.
        return False
    if not sb_mut.ok or len(sb_mut.results) != 1:
        # Only a genuine runtime exception raised by the mutant on a valid input counts.
        return bool(sb_mut.error and sb_mut.error.startswith("RuntimeError:"))
    return not _strict_eq(sb_mut.results[0], sb_ref.results[0])


def verify_zero_overlap_against_evalplus(
    pyrefute_tasks: Sequence[PyRefuteTask],
    mbppplus_rows: Sequence[dict[str, Any]],
    humanevalplus_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Assert 0% task_id and 0% AST-hash overlap with MBPP+ and HumanEval+."""
    mbppplus_ids = _extract_mbppplus_ids(mbppplus_rows)
    eval_hashes: set[str] = set()
    for row in mbppplus_rows:
        code = row.get("code") or row.get("canonical_solution") or ""
        if code:
            eval_hashes.add(normalized_ast_hash(code))
    for row in humanevalplus_rows:
        code = (row.get("prompt", "") + "\n" + row.get("canonical_solution", "")).strip()
        if code:
            eval_hashes.add(normalized_ast_hash(code))

    id_overlaps: list[str] = []
    hash_overlaps: list[str] = []
    for task in pyrefute_tasks:
        if task.source == "mbpp_disjoint":
            m = re.search(r"(\d+)$", task.task_id)
            if m and int(m.group(1)) in mbppplus_ids:
                id_overlaps.append(task.task_id)
        if task.ast_hash in eval_hashes:
            hash_overlaps.append(task.task_id)

    return {
        "n_tasks": len(pyrefute_tasks),
        "id_overlaps": id_overlaps,
        "hash_overlaps": hash_overlaps,
        "zero_leakage_ok": (len(id_overlaps) == 0 and len(hash_overlaps) == 0),
    }


def save_pyrefute_dataset(tasks: Sequence[PyRefuteTask], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([t.to_dict() for t in tasks], indent=2) + "\n", encoding="utf-8")


def load_pyrefute_dataset(path: str | Path) -> list[PyRefuteTask]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [PyRefuteTask.from_dict(r) for r in raw]
