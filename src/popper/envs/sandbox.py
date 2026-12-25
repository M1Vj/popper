"""Root-safe Linux/POSIX subprocess sandbox for Python candidate evaluation.

Design requirements (P0-G2):
- NEVER sets RLIMIT_NPROC (Colab containers run as UID 0 / root, where RLIMIT_NPROC=1
  starves sibling processes and threads).
- Sets RLIMIT_AS = 4 GiB on Linux (avoids OpenMP/glibc virtual-address OOM at 512 MB)
  and RLIMIT_CPU = 1s.
- Parent monitors child group physical RSS via ps/procfs and hard-kills the entire
  process group via os.killpg(pgid, signal.SIGKILL) if RSS > 512 MiB or wall time exceeds
  timeout_sec.
- AST pre-check rejects ALL dunder identifiers/attributes (__*__), non-whitelisted
  imports, and dangerous builtins before spawning any subprocess.
- Communicates verdict over a dedicated file descriptor / length-prefixed JSON sentinel
  so user stdout prints or sys.exit(0) cannot spoof success.
"""

from __future__ import annotations

import ast
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Sequence

ALLOWED_IMPORTS = frozenset(
    {
        "bisect",
        "cmath",
        "collections",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "math",
        "re",
        "string",
        "typing",
    }
)

FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "help",
        "input",
        "locals",
        "memoryview",
        "open",
        "setattr",
        "vars",
    }
)

SENTINEL_PREFIX = "__POPPER_SANDBOX_RESULT__:"


@dataclass(frozen=True)
class SandboxResult:
    ok: bool
    results: list[Any]
    error: str | None = None
    timed_out: bool = False
    rss_exceeded: bool = False
    ast_rejected: bool = False


class ASTSafetyError(ValueError):
    """Raised when candidate Python code violates static sandbox safety rules."""


def check_ast_safety(code: str, allow_class_solution: bool = True) -> ast.Module:
    """Parse and statically audit Python code before sandbox execution.

    Blocks:
    - All dunder names or attributes (anything starting with '__' or ending with '__',
      except benign `__init__` inside `class Solution`? No — block ALL `__*__` dunders
      strictly per P0-G2 so `__subclasses__`, `__builtins__`, `__class__`, `__globals__`,
      `__mro__`, `__import__`, etc. are categorically unreachable).
    - Non-whitelisted imports (and relative imports).
    - Dangerous builtins (`eval`, `exec`, `compile`, `open`, `getattr`, `setattr`, ...).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ASTSafetyError(f"SyntaxError: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    raise ASTSafetyError(f"Disallowed import: {alias.name}")
                if alias.asname and (alias.asname.startswith("__") or alias.asname.endswith("__")):
                    raise ASTSafetyError(f"Disallowed dunder alias: {alias.asname}")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise ASTSafetyError("Relative imports are disallowed")
            root_mod = node.module.split(".")[0]
            if root_mod not in ALLOWED_IMPORTS:
                raise ASTSafetyError(f"Disallowed import-from: {node.module}")
            for alias in node.names:
                if alias.name.startswith("__") or alias.name.endswith("__"):
                    raise ASTSafetyError(f"Disallowed dunder import symbol: {alias.name}")
                if alias.asname and (alias.asname.startswith("__") or alias.asname.endswith("__")):
                    raise ASTSafetyError(f"Disallowed dunder alias: {alias.asname}")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id.endswith("__"):
                raise ASTSafetyError(f"Disallowed dunder identifier: {node.id}")
            if node.id in FORBIDDEN_NAMES:
                raise ASTSafetyError(f"Disallowed builtin/name: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.endswith("__"):
                raise ASTSafetyError(f"Disallowed dunder attribute: .{node.attr}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("__") or node.name.endswith("__"):
                raise ASTSafetyError(f"Disallowed dunder function name: {node.name}")
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
                + ([node.args.vararg] if node.args.vararg else [])
                + ([node.args.kwarg] if node.args.kwarg else [])
            ):
                if arg.arg.startswith("__") or arg.arg.endswith("__"):
                    raise ASTSafetyError(f"Disallowed dunder argument: {arg.arg}")
        elif isinstance(node, ast.ClassDef):
            if not allow_class_solution or node.name != "Solution":
                raise ASTSafetyError(f"Disallowed class definition: {node.name}")
            if node.bases or node.keywords:
                raise ASTSafetyError("Class inheritance/metaclasses are disallowed")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Prevent sneaky string-built dunder access via format/eval patterns isn't needed
            # because getattr/eval/exec are already blocked, so regular strings are fine.
            pass

    return tree


def _get_pgid_rss_mb(pgid: int) -> float:
    """Best-effort total physical RSS (MiB) of all processes in process group `pgid`."""
    try:
        if sys.platform.startswith("linux"):
            total_kb = 0
            for entry in os.scandir("/proc"):
                if not entry.name.isdigit():
                    continue
                try:
                    with open(f"/proc/{entry.name}/stat", "r", encoding="utf-8") as fh:
                        stat = fh.read()
                    rparen = stat.rfind(")")
                    if rparen == -1:
                        continue
                    fields = stat[rparen + 2 :].split()
                    proc_pgid = int(fields[2])
                    if proc_pgid != pgid:
                        continue
                    with open(f"/proc/{entry.name}/status", "r", encoding="utf-8") as sfh:
                        for line in sfh:
                            if line.startswith("VmRSS:"):
                                total_kb += int(line.split()[1])
                                break
                except (OSError, ValueError, IndexError):
                    continue
            return total_kb / 1024.0
        # macOS / BSD fallback via `ps`
        out = subprocess.check_output(
            ["ps", "-eo", "pgid=,rss="],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=0.3,
        )
        total_kb = 0
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pgid:
                total_kb += int(parts[1])
        return total_kb / 1024.0
    except Exception:
        return 0.0


_RUNNER_SCRIPT = r"""
import builtins
import json
import os
import resource
import sys

ALLOWED_IMPORTS = set(json.loads(sys.argv[1]))
SENTINEL_PREFIX = sys.argv[2]
RESULT_FD = int(sys.argv[3])
IS_LINUX = sys.platform.startswith("linux")

# Root-safe resource limits (NO RLIMIT_NPROC!)
try:
    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
except Exception:
    pass
if IS_LINUX:
    try:
        FOUR_GB = 4 * 1024 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (FOUR_GB, FOUR_GB))
    except Exception:
        pass
try:
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
except Exception:
    pass

_real_import = builtins.__import__


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are disallowed")
    root = name.split(".")[0]
    if root not in ALLOWED_IMPORTS:
        raise ImportError(f"Import disallowed: {name}")
    return _real_import(name, globals, locals, fromlist, level)


SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bin": bin,
    "bool": bool,
    "bytearray": bytearray,
    "bytes": bytes,
    "chr": chr,
    "complex": complex,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "hash": hash,
    "hex": hex,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "oct": oct,
    "ord": ord,
    "pow": pow,
    "print": lambda *a, **kw: None,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "zip": zip,
    "Exception": Exception,
    "AssertionError": AssertionError,
    "AttributeError": AttributeError,
    "ArithmeticError": ArithmeticError,
    "OverflowError": OverflowError,
    "RecursionError": RecursionError,
    "NotImplementedError": NotImplementedError,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "ZeroDivisionError": ZeroDivisionError,
    "StopIteration": StopIteration,
    "RuntimeError": RuntimeError,
    "callable": callable,
    "format": format,
    "object": object,
    "__import__": _safe_import,
    "__build_class__": builtins.__build_class__,
    "__name__": "__sandbox__",
}


def _emit(payload):
    try:
        raw = json.dumps(payload, separators=(",", ":"))
    except Exception as exc:
        raw = json.dumps(
            {
                "ok": False,
                "results": [],
                "error": f"SerializationError: {type(exc).__name__}: {str(exc)[:200]}",
            },
            separators=(",", ":"),
        )
    frame = f"{SENTINEL_PREFIX}{len(raw)}:{raw}\n".encode("utf-8")
    os.write(RESULT_FD, frame)
    os.close(RESULT_FD)


def main():
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    entry_point = payload["entry_point"]
    inputs = payload["inputs"]
    unwrap_solution = payload.get("unwrap_solution", True)

    env = {"__builtins__": SAFE_BUILTINS, "__name__": "__sandbox__"}
    try:
        exec(compile(code, "<candidate>", "exec"), env, env)
    except BaseException as exc:
        _emit({"ok": False, "results": [], "error": f"CompileExecError: {type(exc).__name__}: {exc}"})
        return

    fn = env.get(entry_point)
    if fn is None and unwrap_solution and "Solution" in env:
        sol_cls = env["Solution"]
        try:
            sol_inst = sol_cls()
            fn = getattr(sol_inst, entry_point, None)
        except BaseException as exc:
            _emit({"ok": False, "results": [], "error": f"SolutionInitError: {type(exc).__name__}: {exc}"})
            return

    if fn is None:
        # Fallback: single user-defined function in module namespace
        funcs = [v for k, v in env.items() if callable(v) and not k.startswith("__") and k != "Solution"]
        if len(funcs) == 1:
            fn = funcs[0]

    if fn is None or not callable(fn):
        _emit({"ok": False, "results": [], "error": f"EntryPointNotFound: {entry_point}"})
        return

    out = []
    for item in inputs:
        try:
            if isinstance(item, dict):
                val = fn(**item)
            elif isinstance(item, list):
                val = fn(*item)
            else:
                val = fn(item)
            # Ensure JSON-serializable primitive output
            if isinstance(val, tuple):
                val = list(val)
        except BaseException as exc:
            _emit({"ok": False, "results": [], "error": f"RuntimeError: {type(exc).__name__}: {exc}"})
            return
        try:
            json.dumps(val, separators=(",", ":"))
        except Exception as exc:
            _emit({"ok": False, "results": [], "error": f"SerializationError: {type(exc).__name__}: {exc}"})
            return
        out.append(val)

    _emit({"ok": True, "results": out, "error": None})


if __name__ == "__main__":
    main()
"""


def run_in_sandbox(
    code: str,
    entry_point: str,
    inputs: Sequence[Any],
    *,
    timeout_sec: float = 1.5,
    max_rss_mb: float = 512.0,
    unwrap_solution: bool = True,
    trusted_test_harness: bool = False,
    candidate_code_to_audit: str | None = None,
) -> SandboxResult:
    """Execute candidate Python function over `inputs` inside the root-safe sandbox.

    When `candidate_code_to_audit` is provided, static AST safety checks run strictly on
    `candidate_code_to_audit` (allowing trusted EvalPlus `row["test"]` harnesses to be
    appended to `code` without false AST rejections).

    When `trusted_test_harness=True`, `-S` is omitted from the isolated `-I` subprocess
    invocation and `numpy` + `cmath` are enabled in the child import allowlist so official
    `HumanEval+` and `MBPP+` test harnesses execute cleanly while preserving `-I`,
    `RLIMIT_CPU=1s`, Linux `RLIMIT_AS=4GiB`, `RLIMIT_FSIZE=0`, RSS watchdog,
    `start_new_session=True`, `os.killpg(..., SIGKILL)`, and the dedicated FD sentinel.
    """
    audit_code = candidate_code_to_audit if candidate_code_to_audit is not None else code
    try:
        check_ast_safety(audit_code, allow_class_solution=unwrap_solution)
    except ASTSafetyError as exc:
        return SandboxResult(ok=False, results=[], error=str(exc), ast_rejected=True)

    try:
        payload = json.dumps(
            {
                "code": code,
                "entry_point": entry_point,
                "inputs": [list(x) if isinstance(x, tuple) else x for x in inputs],
                "unwrap_solution": unwrap_solution,
            }
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        return SandboxResult(ok=False, results=[], error=f"InputSerializationError: {exc}")

    r_fd, w_fd = os.pipe()

    child_allowed_imports = (
        sorted(ALLOWED_IMPORTS | {"numpy", "cmath"})
        if trusted_test_harness
        else sorted(ALLOWED_IMPORTS)
    )
    python_flags = ["-I"] if trusted_test_harness else ["-I", "-S"]
    child_env: dict[str, str] | None = None
    if trusted_test_harness:
        child_env = os.environ.copy()
        child_env.setdefault("OPENBLAS_NUM_THREADS", "1")
        child_env.setdefault("OMP_NUM_THREADS", "1")
        child_env.setdefault("MKL_NUM_THREADS", "1")

    proc: subprocess.Popen[bytes] | None = None
    timed_out = False
    rss_exceeded = False
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(_RUNNER_SCRIPT)
            runner_path = tf.name

        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    *python_flags,
                    runner_path,
                    json.dumps(child_allowed_imports),
                    SENTINEL_PREFIX,
                    str(w_fd),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=child_env,
                pass_fds=(w_fd,),
                start_new_session=True,
                close_fds=True,
            )
            os.close(w_fd)
            w_fd = -1

            assert proc.stdin is not None
            try:
                proc.stdin.write(payload)
                proc.stdin.close()
            except BrokenPipeError:
                pass

            deadline = time.monotonic() + timeout_sec
            while True:
                rss_mb = _get_pgid_rss_mb(proc.pid)
                if rss_mb > max_rss_mb:
                    rss_exceeded = True
                    break
                rc = proc.poll()
                if rc is not None:
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
                time.sleep(0.01)

            if timed_out or rss_exceeded:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        proc.kill()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
                reason = "RSSLimitExceeded" if rss_exceeded else "TimeoutError"
                return SandboxResult(
                    ok=False,
                    results=[],
                    error=reason,
                    timed_out=timed_out,
                    rss_exceeded=rss_exceeded,
                )

            # Read structured output strictly from dedicated pipe fd
            chunks: list[bytes] = []
            while True:
                data = os.read(r_fd, 65536)
                if not data:
                    break
                chunks.append(data)
            raw_out = b"".join(chunks).decode("utf-8", errors="replace").strip()

            if not raw_out.startswith(SENTINEL_PREFIX):
                err_txt = ""
                if proc.stderr is not None:
                    err_txt = proc.stderr.read().decode("utf-8", errors="replace").strip()
                sigxcpu = getattr(signal, "SIGXCPU", None)
                cpu_timed_out = sigxcpu is not None and proc.returncode == -sigxcpu
                return SandboxResult(
                    ok=False,
                    results=[],
                    error=f"NoSandboxResult(rc={proc.returncode}): {err_txt[:200]}",
                    timed_out=cpu_timed_out,
                )

            rest = raw_out[len(SENTINEL_PREFIX) :]
            colon_idx = rest.find(":")
            if colon_idx == -1:
                return SandboxResult(ok=False, results=[], error="MalformedSandboxHeader")
            expected_len = int(rest[:colon_idx])
            body = rest[colon_idx + 1 : colon_idx + 1 + expected_len]
            if len(body) != expected_len:
                return SandboxResult(ok=False, results=[], error="TruncatedSandboxPayload")
            parsed = json.loads(body)
            return SandboxResult(
                ok=bool(parsed.get("ok")),
                results=list(parsed.get("results", [])),
                error=parsed.get("error"),
            )
        finally:
            try:
                os.unlink(runner_path)
            except OSError:
                pass
    finally:
        if w_fd != -1:
            try:
                os.close(w_fd)
            except OSError:
                pass
        try:
            os.close(r_fd)
        except OSError:
            pass
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except OSError:
                    pass
