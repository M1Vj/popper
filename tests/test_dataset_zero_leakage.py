"""Suite 3: Dataset zero-leakage (PyRefute-600 vs MBPP+/HumanEval+) & LeetCode primitive filtering."""

from __future__ import annotations

from popper.envs.pyrefute import (
    PyRefuteTask,
    filter_disjoint_mbpp,
    generate_frozen_vectors_hypothesis,
    is_primitive_leetcode_task,
    normalized_ast_hash,
    unwrap_solution_method,
    verify_pyrefute_synthesis,
    verify_pyrefute_witness,
    verify_zero_overlap_against_evalplus,
)


def test_leetcode_primitive_filter_rejects_listnode_treenode_and_unwraps_solution() -> None:
    """P1-G6: Reject ListNode/TreeNode LeetCode rows; accept & unwrap primitive Solution methods."""
    listnode_code = (
        "class Solution:\n"
        "    def addTwoNumbers(self, l1: Optional[ListNode], l2: Optional[ListNode]) -> Optional[ListNode]:\n"
        "        return l1\n"
    )
    treenode_code = (
        "class Solution:\n"
        "    def maxDepth(self, root: Optional[TreeNode]) -> int:\n"
        "        return 0\n"
    )
    primitive_code = (
        "class Solution:\n"
        "    def twoSumDiff(self, nums: list[int], target: int) -> int:\n"
        "        return sum(nums) - target\n"
    )
    assert not is_primitive_leetcode_task(listnode_code, entry_point="addTwoNumbers")
    assert not is_primitive_leetcode_task(treenode_code, entry_point="maxDepth")
    assert is_primitive_leetcode_task(primitive_code, entry_point="twoSumDiff")

    unwrapped = unwrap_solution_method(primitive_code, "twoSumDiff")
    assert "def twoSumDiff(nums, target):" in unwrapped
    assert "Solution().twoSumDiff(nums, target)" in unwrapped


def test_mbpp_disjoint_filter_achieves_zero_task_id_and_ast_hash_overlap() -> None:
    """P0-G4: Filtering MBPP against MBPP+ and HumanEval+ achieves strict 0% overlap."""
    mbpp_rows = [
        {"task_id": 11, "code": "def f(x):\n    return x + 1\n"},
        {"task_id": 12, "code": "def g(x):\n    '''doc'''\n    return x * 2\n"},
        {"task_id": 9991, "code": "def unique_fn(a, b):\n    return a * a - b\n"},
    ]
    mbppplus_rows = [
        {"task_id": "Mbpp/11", "code": "def f(x):\n    return x + 1\n"},
        {"task_id": "Mbpp/500", "code": "def g(x):\n    return x * 2\n"},  # same AST hash as task 12!
    ]
    he_rows = [
        {"task_id": "HumanEval/0", "prompt": "def h(z):", "canonical_solution": "    return z - 3"},
    ]

    kept = filter_disjoint_mbpp(mbpp_rows, mbppplus_rows, he_rows)
    assert len(kept) == 1
    assert kept[0]["task_id"] == 9991

    tasks = [
        PyRefuteTask(
            task_id=f"mbpp_{kept[0]['task_id']}",
            source="mbpp_disjoint",
            split="train",
            entry_point="unique_fn",
            prompt="Compute a*a - b",
            reference_code=kept[0]["code"],
            ast_hash=normalized_ast_hash(kept[0]["code"]),
            frozen_inputs=[[2, 1], [3, 4]],
            frozen_outputs=[3, 5],
        )
    ]
    report = verify_zero_overlap_against_evalplus(tasks, mbppplus_rows, he_rows)
    assert report["zero_leakage_ok"]
    assert report["id_overlaps"] == []
    assert report["hash_overlaps"] == []


def test_frozen_hypothesis_64_vectors_and_pyrefute_grading() -> None:
    """P0-G2: Deterministic offline 64-vector Hypothesis suite grades synthesis & witness reliably."""
    v1 = generate_frozen_vectors_hypothesis(["int", "int"], n_vectors=64, seed=42)
    v2 = generate_frozen_vectors_hypothesis(["int", "int"], n_vectors=64, seed=42)
    assert len(v1) == 64
    assert v1 == v2  # 100% deterministic

    ref_code = "def calc(a, b):\n    return a * 2 - b if a >= b else b - a\n"
    mut_code = "def calc(a, b):\n    return a * 2 - b if a > b else b - a\n"
    outputs = [a * 2 - b if a >= b else b - a for a, b in v1]
    task = PyRefuteTask(
        task_id="pyrefute_unit_0",
        source="mbpp_disjoint",
        split="test",
        entry_point="calc",
        prompt="calc",
        reference_code=ref_code,
        ast_hash=normalized_ast_hash(ref_code),
        frozen_inputs=v1,
        frozen_outputs=outputs,
        mutant_code=mut_code,
    )
    ok_ref, err = verify_pyrefute_synthesis(task, ref_code)
    assert ok_ref and err is None
    ok_mut, _ = verify_pyrefute_synthesis(task, mut_code)
    assert not ok_mut
    assert verify_pyrefute_witness(task, mut_code, [5, 5])  # 5*2-5=5 vs 5-5=0
    assert not verify_pyrefute_witness(task, mut_code, [5, 2])

    # P1-5 anti-timeout-hack: timed-out or AST-rejected mutant MUST NOT count as a valid witness
    hang_mutant = "def calc(a, b):\n    while True:\n        a += 1\n    return a\n"
    assert not verify_pyrefute_witness(task, hang_mutant, [5, 5])

    evil_mutant = "import os\ndef calc(a, b):\n    return 0\n"
    assert not verify_pyrefute_witness(task, evil_mutant, [5, 5])

    # Genuine runtime exception on valid input where reference succeeds still counts
    crash_mutant = "def calc(a, b):\n    return a // (a - b)\n"
    assert verify_pyrefute_witness(task, crash_mutant, [5, 5])


def test_pyrefute_strict_bool_vs_int_equality() -> None:
    """P2-6: PyRefute synthesis & witness graders MUST distinguish True/False from 1/0."""
    ref_code = "def is_pos(x):\n    return x > 0\n"
    int_bug_code = "def is_pos(x):\n    return 1 if x > 0 else 0\n"
    inputs = [[-2], [-1], [0], [1], [2]]
    outputs = [False, False, False, True, True]
    task = PyRefuteTask(
        task_id="pyrefute_bool_strict_0",
        source="mbpp_disjoint",
        split="test",
        entry_point="is_pos",
        prompt="Return True if x > 0 else False",
        reference_code=ref_code,
        ast_hash=normalized_ast_hash(ref_code),
        frozen_inputs=inputs,
        frozen_outputs=outputs,
        mutant_code=int_bug_code,
    )
    ok_ref, err_ref = verify_pyrefute_synthesis(task, ref_code)
    assert ok_ref and err_ref is None
    ok_int, err_int = verify_pyrefute_synthesis(task, int_bug_code)
    assert not ok_int and err_int == "WrongAnswer"
    # Witness must detect bool-vs-int mismatch (True != 1 and False != 0)
    assert verify_pyrefute_witness(task, int_bug_code, [1])
    assert verify_pyrefute_witness(task, int_bug_code, [0])

    # Nested list containing bool vs int must also be distinguished
    ref_list = "def flags(x):\n    return [x > 0, x == 0]\n"
    int_list = "def flags(x):\n    return [1 if x > 0 else 0, 1 if x == 0 else 0]\n"
    task_list = PyRefuteTask(
        task_id="pyrefute_bool_strict_1",
        source="mbpp_disjoint",
        split="test",
        entry_point="flags",
        prompt="Return [x > 0, x == 0]",
        reference_code=ref_list,
        ast_hash=normalized_ast_hash(ref_list),
        frozen_inputs=[[0], [1]],
        frozen_outputs=[[False, True], [True, False]],
        mutant_code=int_list,
    )
    ok_l, err_l = verify_pyrefute_synthesis(task_list, int_list)
    assert not ok_l and err_l == "WrongAnswer"
    assert verify_pyrefute_witness(task_list, int_list, [1])


def test_precomputed_bundles_integrity() -> None:
    """Verify precomputed Z3Spec-1000 and PyRefute-600 bundles are complete and leak-free."""
    import json
    from pathlib import Path
    from popper.analysis.manifest import check_manifest_privacy
    from popper.envs.mutants import MutantItem, audit_blind_heuristic_leakage
    from popper.envs.pyrefute import load_pyrefute_dataset
    from popper.envs.z3spec import SpecItem

    data_dir = Path(__file__).resolve().parent.parent / "src" / "popper" / "data"
    z3_file = data_dir / "z3spec_1000.json"
    pr_file = data_dir / "pyrefute_600.json"
    if z3_file.is_file():
        z3_txt = z3_file.read_text(encoding="utf-8")
        assert check_manifest_privacy(z3_txt) == []
        bundle = json.loads(z3_txt)
        assert len(bundle["splits"]["train_syn"]) == 400
        assert len(bundle["splits"]["train_ref"]) == 400
        assert len(bundle["splits"]["id_test"]) == 200
        assert len(bundle["splits"]["ood_test"]) == 200
        assert len(bundle["mutants_train_all"]["narrow"]) >= 750
        assert len(bundle["mutants_id_test"]["narrow"]) >= 190
        assert len(bundle["mutants_train_all"]["coarse"]) >= 600
        assert len(bundle["mutants_id_test"]["coarse"]) >= 150
        assert len(bundle["mutants_train_all"]["ultra_thin"]) >= 600
        assert len(bundle["mutants_id_test"]["ultra_thin"]) >= 150
        for split_k, mut_k in (("train_all", "mutants_train_all"), ("id_test", "mutants_id_test")):
            specs = [SpecItem.from_dict(s) for s in bundle["splits"][split_k]]
            for band in ("narrow", "coarse", "ultra_thin"):
                muts = [MutantItem.from_dict(m) for m in bundle[mut_k][band]]
                audit = audit_blind_heuristic_leakage(specs, muts)
                assert audit["pure_ast_mutation_rate"] == 1.0, f"{mut_k}/{band}: {audit}"
                if band in ("narrow", "ultra_thin"):
                    assert audit["blind_shallow_zero_hit_rate"] < 0.05, f"{mut_k}/{band}: {audit}"
                    assert audit["blind_const_heuristic_hit_rate"] < 0.05, f"{mut_k}/{band}: {audit}"
    if pr_file.is_file():
        import re

        pr_txt = pr_file.read_text(encoding="utf-8")
        assert check_manifest_privacy(pr_txt) == []
        pr_tasks = load_pyrefute_dataset(pr_file)
        assert len(pr_tasks) == 483
        assert sum(1 for t in pr_tasks if t.split == "train") == 340
        assert sum(1 for t in pr_tasks if t.split == "test") == 143
        assert sum(1 for t in pr_tasks if t.source == "mbpp_disjoint") == 222
        assert sum(1 for t in pr_tasks if t.source == "leetcode") == 261
        assert sum(1 for t in pr_tasks if t.mutant_code is not None) == 318
        # Strict 0 train<->test and 0 intra-split AST-hash and normalized-prompt duplicates
        assert len({t.ast_hash for t in pr_tasks}) == len(pr_tasks)
        train_h = {t.ast_hash for t in pr_tasks if t.split == "train"}
        test_h = {t.ast_hash for t in pr_tasks if t.split == "test"}
        assert train_h.isdisjoint(test_h)
        norm_prompts = [re.sub(r"\s+", " ", t.prompt.strip().lower()) for t in pr_tasks]
        assert len(set(norm_prompts)) == len(pr_tasks)
        train_p = {re.sub(r"\s+", " ", t.prompt.strip().lower()) for t in pr_tasks if t.split == "train"}
        test_p = {re.sub(r"\s+", " ", t.prompt.strip().lower()) for t in pr_tasks if t.split == "test"}
        assert train_p.isdisjoint(test_p)

