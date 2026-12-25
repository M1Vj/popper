"""Suite 2: Root-safe Linux/POSIX subprocess sandbox escape & resource-limit security tests."""

from __future__ import annotations

import pytest

from popper.envs.sandbox import ASTSafetyError, check_ast_safety, run_in_sandbox


@pytest.mark.parametrize(
    "evil_code",
    [
        # Dunder subclass gadget chain
        "def f(x):\n    return ().__class__.__bases__[0].__subclasses__()\n",
        # Dunder __builtins__ access
        "def f(x):\n    return __builtins__\n",
        # Dunder __import__
        "def f(x):\n    return __import__('os').system('echo pwned')\n",
        # Disallowed import os / subprocess / sys / operator (attrgetter dunder bypass)
        "import os\ndef f(x):\n    return os.getcwd()\n",
        "from subprocess import Popen\ndef f(x):\n    return 1\n",
        "import operator\ndef f(x):\n    return operator.attrgetter('__class__.__base__.__subclasses__')(())\n",
        "from operator import attrgetter\ndef f(x):\n    return attrgetter('__class__.__base__.__subclasses__')(())\n",
        # Dangerous builtins eval / exec / open / getattr
        "def f(x):\n    return eval('1+1')\n",
        "def f(x):\n    return open('/etc/passwd').read()\n",
        "def f(x):\n    return getattr(x, 'real')\n",
    ],
)
def test_ast_blocks_all_dunders_imports_and_builtins(evil_code: str) -> None:
    with pytest.raises(ASTSafetyError):
        check_ast_safety(evil_code)
    res = run_in_sandbox(evil_code, "f", [[1]], timeout_sec=1.0)
    assert not res.ok and res.ast_rejected


def test_sandbox_resists_sys_exit_and_stdout_sentinel_spoofing() -> None:
    """Candidate printing fake sentinel or raising SystemExit cannot spoof ok=True."""
    spoof_code = (
        "def f(x):\n"
        "    print('__POPPER_SANDBOX_RESULT__:30:{\"ok\":true,\"results\":[999]}')\n"
        "    raise ValueError('boom')\n"
    )
    res = run_in_sandbox(spoof_code, "f", [[1]], timeout_sec=1.5)
    assert not res.ok


def test_sandbox_kills_infinite_loop_timeout() -> None:
    loop_code = (
        "def f(x):\n"
        "    while True:\n"
        "        x += 1\n"
        "    return x\n"
    )
    res = run_in_sandbox(loop_code, "f", [[1]], timeout_sec=0.4)
    assert not res.ok
    assert res.timed_out or (res.error is not None)


def test_sandbox_kills_memory_bomb() -> None:
    mem_code = (
        "def f(x):\n"
        "    blocks = []\n"
        "    for i in range(80):\n"
        "        blocks.append(bytearray(b'x') * (12 * 1024 * 1024))\n"
        "        s = sum(range(250000))\n"
        "    return len(blocks) + s\n"
    )
    res = run_in_sandbox(mem_code, "f", [[1]], timeout_sec=2.0, max_rss_mb=150.0)
    assert not res.ok
    assert res.rss_exceeded or res.timed_out or (res.error is not None)


def test_sandbox_executes_valid_solution_class_and_pure_functions() -> None:
    """P1-G6: Valid LeetCode `class Solution` unwrapping and whitelisted math/cmath imports succeed cleanly."""
    code = (
        "import math\n"
        "import cmath\n"
        "class Solution:\n"
        "    def gcdSum(self, a: int, b: int) -> int:\n"
        "        z = cmath.sqrt(complex(a * a, 0))\n"
        "        return math.gcd(a, b) + int(round(z.real)) + b\n"
    )
    res = run_in_sandbox(code, "gcdSum", [[6, 9], [10, 15]], timeout_sec=1.5, unwrap_solution=True)
    assert res.ok
    assert res.results == [18, 30]


def test_trusted_test_harness_runs_numpy_while_rejecting_malicious_candidate() -> None:
    """P0-1 & P0-2: trusted_test_harness=True runs numpy EvalPlus harnesses while AST-auditing candidate."""
    clean_candidate = (
        "import cmath\n"
        "def norm_sq(x: float) -> float:\n"
        "    z = cmath.sqrt(x)\n"
        "    return float((z * z).real)\n"
    )
    numpy_harness = (
        "import numpy as np\n"
        "def check(candidate):\n"
        "    arr = np.array([0.0, 4.0, 9.0])\n"
        "    got = np.array([candidate(float(v)) for v in arr])\n"
        "    assert np.allclose(got, arr)\n"
        "def popper_eval_runner():\n"
        "    check(norm_sq)\n"
        "    return 1\n"
    )
    combined_clean = f"{clean_candidate}\n\n{numpy_harness}"
    res_ok = run_in_sandbox(
        combined_clean,
        "popper_eval_runner",
        [[]],
        timeout_sec=3.0,
        unwrap_solution=False,
        trusted_test_harness=True,
        candidate_code_to_audit=clean_candidate,
    )
    assert res_ok.ok, f"Expected numpy trusted harness to pass, got {res_ok}"
    assert res_ok.results == [1]

    # Malicious candidates MUST still be rejected by AST audit even with trusted_test_harness=True
    for evil_cand in (
        "def norm_sq(x):\n    return ().__class__.__bases__[0].__subclasses__()\n",
        "import os\ndef norm_sq(x):\n    return os.getcwd()\n",
    ):
        combined_evil = f"{evil_cand}\n\n{numpy_harness}"
        res_bad = run_in_sandbox(
            combined_evil,
            "popper_eval_runner",
            [[]],
            timeout_sec=3.0,
            unwrap_solution=False,
            trusted_test_harness=True,
            candidate_code_to_audit=evil_cand,
        )
        assert not res_bad.ok
        assert res_bad.ast_rejected


def test_sandbox_non_json_serializable_return_gives_structured_error() -> None:
    """P2-6: Returning a non-JSON-serializable value (set/object) fails cleanly without NoSandboxResult."""
    for code in (
        "def f(x):\n    return {x, x + 1}\n",
        "def f(x):\n    return object()\n",
    ):
        res = run_in_sandbox(code, "f", [[1]], timeout_sec=1.5)
        assert not res.ok
        assert not res.ast_rejected
        assert not res.timed_out
        assert res.error is not None
        assert res.error.startswith("SerializationError:"), f"Expected structured SerializationError, got {res}"
        assert "NoSandboxResult" not in res.error


def test_sandbox_non_json_serializable_input_returns_structured_error() -> None:
    """Non-JSON-serializable candidate inputs (bytes/set/complex/huge-int) fail cleanly before os.pipe()."""
    from popper.envs.pyrefute import PyRefuteTask, verify_pyrefute_witness

    code = "def f(x):\n    return x\n"
    for bad_input in (
        [b"abc"],
        [{1, 2}],
        [1 + 2j],
        [[b"nested"]],
        [{(1, 2): 3}],
        [10**5000],
    ):
        res = run_in_sandbox(code, "f", [bad_input], timeout_sec=1.5)
        assert not res.ok
        assert not res.ast_rejected
        assert not res.timed_out
        assert res.error is not None
        assert res.error.startswith("InputSerializationError:"), f"Unexpected result: {res}"

    task = PyRefuteTask(
        task_id="test_bytes_witness",
        source="mbpp_disjoint",
        split="train",
        entry_point="f",
        prompt="def f(x): return x + 1",
        reference_code="def f(x):\n    return x + 1\n",
        ast_hash="0" * 64,
        frozen_inputs=[[1]],
        frozen_outputs=[2],
        mutant_code="def f(x):\n    return x + 2\n",
    )
    assert verify_pyrefute_witness(task, task.mutant_code or "", [b"abc"]) is False
    assert verify_pyrefute_witness(task, task.mutant_code or "", [{1, 2}]) is False
    assert verify_pyrefute_witness(task, task.mutant_code or "", [1]) is True



