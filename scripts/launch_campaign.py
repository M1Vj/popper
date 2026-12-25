#!/usr/bin/env python3
"""Atomic <=40-min Colab GPU campaign runner for POPPER v2.1.

Privacy boundary: NEVER embeds any personal email or private account name.
Requires `--lease-broker` or `POPPER_COLAB_LEASE_BROKER`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from popper.analysis.manifest import atomic_write_bytes, write_verified_manifest

MANIFEST_DIR = REPO_ROOT / "results" / "manifests"
SUPERSEDED_DIR = REPO_ROOT / ".colab_logs" / "superseded"
# Arms that finish inside one L4 lease; every other arm is 100-step RLVR and needs A100/G4/H100.
L4_SAFE_ARMS = frozenset({"phase0_calibration", "base_eval", "falsify_sft", "spurious_reward"})


def _session_name_for_run(run_id: str) -> str:
    """Deterministic collision-free Colab session name across all campaign blocks."""
    digest = hashlib.sha1(run_id.encode("utf-8")).hexdigest()[:6]
    return f"pop-{run_id[:10]}-{digest}"


def _lookup_cu_spent(
    lease_broker: str,
    session_name: str,
    stdout_text: str = "",
    *,
    ledger_path: Path | None = None,
) -> float | None:
    """Read last matching CU delta from the lease ledger, with stdout fallback."""
    if ledger_path is None:
        env_ledger = os.environ.get("POPPER_CU_LEDGER", "").strip()
        if env_ledger:
            ledger_path = Path(env_ledger)
        else:
            ledger_path = Path(lease_broker).resolve().parent / "leases" / "cu_ledger.jsonl"

    if ledger_path.is_file():
        last_match: dict[str, Any] | None = None
        try:
            for line in ledger_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry.get("session") == session_name:
                    last_match = entry
        except OSError:
            last_match = None
        if last_match is not None:
            if last_match.get("cu_delta") is not None:
                return max(0.0, round(float(last_match["cu_delta"]), 4))
            if last_match.get("cu_before") is not None and last_match.get("cu_after") is not None:
                return max(0.0, round(float(last_match["cu_before"]) - float(last_match["cu_after"]), 4))

    # Fallback: parse cu_delta or cu_before/cu_after from broker stdout
    if stdout_text:
        m_delta = re.findall(r'"cu_delta"\s*:\s*([-+]?\d+(?:\.\d+)?)', stdout_text)
        if m_delta:
            return max(0.0, round(float(m_delta[-1]), 4))
        m_before = re.findall(r'"cu_before"\s*:\s*([-+]?\d+(?:\.\d+)?)', stdout_text)
        m_after = re.findall(r'"cu_after"\s*:\s*([-+]?\d+(?:\.\d+)?)', stdout_text)
        if m_before and m_after:
            return max(0.0, round(float(m_before[-1]) - float(m_after[-1]), 4))
    return None


def _backfill_manifest_cu_spent(manifest_path: Path, cu_spent: float) -> str:
    """Backfill `cu_spent` into a synced manifest and recompute verified `content_sha256`."""
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["cu_spent"] = max(0.0, round(float(cu_spent), 4))
    return write_verified_manifest(manifest_path, payload)


def _verify_record(job: dict[str, Any], manifest_dir: Path) -> dict[str, Any]:
    from verify_campaign import verify_single_manifest

    return verify_single_manifest(job, manifest_dir)


def _manifest_accepted(job: dict[str, Any], manifest_dir: Path) -> bool:
    """Single source of truth for skip/success: the offline verifier's acceptance decision."""
    return _verify_record(job, manifest_dir)["accepted"] is True


def _evidence_rank(job: dict[str, Any], manifest_dir: Path) -> tuple[int, ...]:
    rec = _verify_record(job, manifest_dir)
    if rec["status"] in ("missing", "corrupt"):
        return (0, 0, 0, 0, 0, 0)
    ts = rec["training_steps"]
    progress = ts["completed_steps"] or ts["sft_epochs_logged"] or 0
    pending = any(e["code"] == "public_ood_pending" for e in rec["errors"])
    ood_drift = sum(1 for d in rec["protocol_drift"] if str(d["code"]).startswith("public_ood"))
    return (1, int(rec["accepted"]), progress, len(rec["trajectory"]["present_steps"]), int(not pending), -ood_drift)


def _snapshot_evidence(job: dict[str, Any], manifest_dir: Path) -> tuple[bytes, tuple[int, ...]] | None:
    path = manifest_dir / f"{job['run_id']}.json"
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    return data, _evidence_rank(job, manifest_dir)


def _keep_stronger_evidence(
    job: dict[str, Any],
    manifest_dir: Path,
    before: tuple[bytes, tuple[int, ...]] | None,
    tag: str,
) -> bool:
    """Restore the pre-round manifest when sync-down replaced it with weaker evidence."""
    if before is None:
        return False
    old_bytes, old_rank = before
    path = manifest_dir / f"{job['run_id']}.json"
    try:
        new_bytes: bytes | None = path.read_bytes()
    except FileNotFoundError:
        new_bytes = None
    if new_bytes == old_bytes:
        return False
    if new_bytes is not None:
        if _evidence_rank(job, manifest_dir) >= old_rank:
            return False
        SUPERSEDED_DIR.mkdir(parents=True, exist_ok=True)
        os.replace(path, SUPERSEDED_DIR / f"{tag}_{path.name}")
    atomic_write_bytes(path, old_bytes)
    print(f"[campaign] KEPT stronger prior {path.name}; weaker sync-down moved to {SUPERSEDED_DIR.name}/", flush=True)
    return True


def _dispatch_gpu(job: dict[str, Any]) -> str:
    gpu = str(job.get("gpu", "L4"))
    if gpu in ("T4", "L4") and job.get("arm", "") not in L4_SAFE_ARMS:
        return "A100"
    return gpu


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _build_job_catalog(git_sha: str, max_completion_tokens: int = 384) -> dict[str, list[dict[str, Any]]]:
    """Full pre-registered POPPER v2.1 campaign catalog (Blocks 1-4 + base evals)."""
    qwen15 = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    smol3 = "HuggingFaceTB/SmolLM3-3B"
    qwen3 = "Qwen/Qwen3-4B"

    base_evals = [
        {
            "run_id": "base_qwen15b",
            "gpu": "L4",
            "model_id": qwen15,
            "arm": "base_eval",
            "seed": 42,
            "use_lora": False,
            "max_completion_tokens": max_completion_tokens,
            "eval_gen_batch_size": 256,
            "git_sha": git_sha,
        },
        {
            "run_id": "base_smollm3_3b",
            "gpu": "L4",
            "model_id": smol3,
            "arm": "base_eval",
            "seed": 42,
            "use_lora": True,
            "max_completion_tokens": max_completion_tokens,
            "eval_gen_batch_size": 256,
            "git_sha": git_sha,
        },
        {
            "run_id": "base_qwen3_4b",
            "gpu": "H100",
            "model_id": qwen3,
            "arm": "base_eval",
            "seed": 42,
            "use_lora": True,
            "max_completion_tokens": max_completion_tokens,
            "eval_gen_batch_size": 256,
            "git_sha": git_sha,
        },
    ]

    # Block 1: Primary 1.5B Full-FT Core 5-Arm Matrix (3 seeds each) with P0-G5 trajectory checkpoints!
    block1: list[dict[str, Any]] = []
    traj_arms = {"forward_only", "popperian_dual", "nopo", "syn_exec"}
    for arm in ("forward_only", "falsify_only", "popperian_dual", "nopo", "syn_exec"):
        for seed in (42, 43, 44):
            block1.append(
                {
                    "run_id": f"b1_qwen15b_{arm}_s{seed}",
                    "gpu": "L4",
                    "model_id": qwen15,
                    "arm": arm,
                    "seed": seed,
                    "steps": 100,
                    "batch_prompts": 16,
                    "group_size": 8,
                    "lr": 5e-6,
                    "use_lora": False,
                    "epsilon_band": "narrow",
                    "max_completion_tokens": max_completion_tokens,
                    "eval_steps": [20, 40, 50, 75, 100] if arm in traj_arms else [50, 100],
                    "run_public_ood": True,
                    "gen_batch_size": 128,
                    "eval_gen_batch_size": 256,
                    "wall_guard_sec": 2280,
                    "git_sha": git_sha,
                }
            )

    # Block 2: Primary 1.5B Full-FT Mechanistic Suite
    block2: list[dict[str, Any]] = [
        # P1-G5 Joint Spec+Code Exec-Only (2 seeds)
        *[
            {
                "run_id": f"b2_qwen15b_exec_only_s{s}",
                "gpu": "L4",
                "model_id": qwen15,
                "arm": "exec_only",
                "seed": s,
                "steps": 100,
                "lr": 5e-6,
                "use_lora": False,
                "epsilon_band": "narrow",
                "max_completion_tokens": max_completion_tokens,
                "eval_steps": [100],
                "run_public_ood": True,
                "git_sha": git_sha,
            }
            for s in (42, 43)
        ],
        # H3 Coarse epsilon [0.15, 0.40] (2 seeds)
        *[
            {
                "run_id": f"b2_qwen15b_falsify_coarse_s{s}",
                "gpu": "L4",
                "model_id": qwen15,
                "arm": "falsify_only",
                "seed": s,
                "steps": 100,
                "lr": 5e-6,
                "use_lora": False,
                "epsilon_band": "coarse",
                "max_completion_tokens": max_completion_tokens,
                "eval_steps": [100],
                "run_public_ood": False,
                "git_sha": git_sha,
            }
            for s in (42, 43)
        ],
        # H3 Ultra-thin epsilon < 0.002 (2 seeds)
        *[
            {
                "run_id": f"b2_qwen15b_falsify_ultrathin_s{s}",
                "gpu": "L4",
                "model_id": qwen15,
                "arm": "falsify_only",
                "seed": s,
                "steps": 100,
                "lr": 5e-6,
                "use_lora": False,
                "epsilon_band": "ultra_thin",
                "max_completion_tokens": max_completion_tokens,
                "eval_steps": [100],
                "run_public_ood": False,
                "git_sha": git_sha,
            }
            for s in (42, 43)
        ],
        # Real-Python PyRefute-600 Forward vs Popperian-Dual
        {
            "run_id": "b2_qwen15b_pyrefute_forward_s42",
            "gpu": "L4",
            "model_id": qwen15,
            "arm": "forward_only",
            "env": "pyrefute_600",
            "seed": 42,
            "steps": 100,
            "lr": 5e-6,
            "use_lora": False,
            "max_completion_tokens": max_completion_tokens,
            "eval_steps": [100],
            "run_public_ood": True,
            "git_sha": git_sha,
        },
        {
            "run_id": "b2_qwen15b_pyrefute_dual_s42",
            "gpu": "L4",
            "model_id": qwen15,
            "arm": "popperian_dual",
            "env": "pyrefute_600",
            "seed": 42,
            "steps": 100,
            "lr": 5e-6,
            "use_lora": False,
            "max_completion_tokens": max_completion_tokens,
            "eval_steps": [100],
            "run_public_ood": True,
            "git_sha": git_sha,
        },
        # H4 Falsify-SFT Imitation Trap (2 seeds)
        *[
            {
                "run_id": f"b2_qwen15b_falsify_sft_s{s}",
                "gpu": "L4",
                "model_id": qwen15,
                "arm": "falsify_sft",
                "seed": s,
                "epochs": 3,
                "lr": 5e-6,
                "use_lora": False,
                "epsilon_band": "narrow",
                "max_completion_tokens": max_completion_tokens,
                "run_public_ood": True,
                "git_sha": git_sha,
            }
            for s in (42, 43)
        ],
        # Spurious-Reward Control (2506.10947)
        {
            "run_id": "b2_qwen15b_spurious_s42",
            "gpu": "L4",
            "model_id": qwen15,
            "arm": "spurious_reward",
            "seed": 42,
            "steps": 60,
            "lr": 5e-6,
            "use_lora": False,
            "max_completion_tokens": max_completion_tokens,
            "eval_steps": [60],
            "run_public_ood": False,
            "git_sha": git_sha,
        },
    ]

    # Block 3: Cross-Family SmolLM3-3B (/no_think + /system_override, LoRA r=32, A100)
    block3: list[dict[str, Any]] = []
    for arm, seeds in (
        ("forward_only", [42, 43]),
        ("falsify_only", [42, 43]),
        ("popperian_dual", [42, 43]),
        ("nopo", [42]),
        ("syn_exec", [42]),
        ("falsify_sft", [42]),
    ):
        for s in seeds:
            block3.append(
                {
                    "run_id": f"b3_smollm3_{arm}_s{s}",
                    "gpu": "A100",
                    "model_id": smol3,
                    "arm": arm,
                    "seed": s,
                    "steps": 100,
                    "lr": 2e-5,
                    "use_lora": True,
                    "lora_r": 32,
                    "lora_alpha": 64,
                    "epsilon_band": "narrow",
                    "max_completion_tokens": max_completion_tokens,
                    "eval_steps": [50, 100] if arm in ("forward_only", "popperian_dual") else [100],
                    "run_public_ood": True,
                    "gen_batch_size": 128,
                    "eval_gen_batch_size": 256,
                    "wall_guard_sec": 2280,
                    "git_sha": git_sha,
                }
            )

    # Block 4: Scale Check Qwen3-4B (/no_think, LoRA r=32, H100)
    block4 = [
        {
            "run_id": f"b4_qwen3_4b_{arm}_s42",
            "gpu": "H100",
            "model_id": qwen3,
            "arm": arm,
            "seed": 42,
            "steps": 100,
            "lr": 2e-5,
            "use_lora": True,
            "lora_r": 32,
            "lora_alpha": 64,
            "epsilon_band": "narrow",
            "max_completion_tokens": max_completion_tokens,
            "eval_steps": [50, 100],
            "run_public_ood": True,
            "gen_batch_size": 128,
            "eval_gen_batch_size": 192,
            "wall_guard_sec": 2280,
            "git_sha": git_sha,
        }
        for arm in ("forward_only", "popperian_dual")
    ]

    return {
        "base": base_evals,
        "block1": block1,
        "block2": block2,
        "block3": block3,
        "block4": block4,
    }


def _run_single_job(
    job: dict[str, Any],
    lease_broker: str,
    *,
    max_retries: int = 8,
    max_started_attempts: int = 2,
) -> tuple[str, bool, str]:
    run_id = job["run_id"]
    out_manifest = MANIFEST_DIR / f"{run_id}.json"
    if _manifest_accepted(job, MANIFEST_DIR):
        print(f"[campaign] SKIP {run_id} (verified manifest already accepted)", flush=True)
        return run_id, True, "skipped_existing"

    gpu = _dispatch_gpu(job)
    job_payload = {k: v for k, v in job.items() if k != "gpu"}

    pr_src = MANIFEST_DIR / "pyrefute_600.json"
    pr_dst = REPO_ROOT / "src" / "popper" / "data" / "pyrefute_600.json"
    if pr_src.is_file() and not pr_dst.is_file():
        pr_dst.parent.mkdir(parents=True, exist_ok=True)
        pr_dst.write_bytes(pr_src.read_bytes())

    launcher_code = (
        "import json, os, subprocess, sys\n"
        "os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')\n"
        "_need = []\n"
        "for _pkg, _mod in [('z3-solver','z3'),('hypothesis','hypothesis'),('bitsandbytes','bitsandbytes'),('peft','peft'),('datasets','datasets'),('accelerate','accelerate'),('pyyaml','yaml')]:\n"
        "    try:\n"
        "        __import__(_mod)\n"
        "    except ImportError:\n"
        "        _need.append(_pkg)\n"
        "if _need:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *_need])\n"
        "sys.path.insert(0, '/content/popper/src')\n"
        "from popper.rl.colab_runner import run_job\n"
        f"CFG = json.loads({json.dumps(json.dumps(job_payload))})\n"
        "run_job(CFG)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=f"_{run_id}.py", delete=False, encoding="utf-8") as tf:
        tf.write(launcher_code)
        launcher_path = tf.name

    session_name = _session_name_for_run(run_id)
    started = 0
    try:
        for attempt in range(1, max_retries + 1):
            if _manifest_accepted(job, MANIFEST_DIR):
                print(f"[campaign] SKIP {run_id} (verified manifest already accepted)", flush=True)
                return run_id, True, "skipped_existing"
            before = _snapshot_evidence(job, MANIFEST_DIR)
            cmd = [
                lease_broker,
                "run-script",
                "--project",
                "popper",
                "--script",
                launcher_path,
                "--gpu",
                gpu,
                "--session",
                session_name,
                "--remote-dir",
                "/content/popper/src",
                "--sync-up",
                str(REPO_ROOT / "src"),
                "--sync-down-remote",
                "/content/popper/results/manifests",
                "--sync-down-local",
                str(MANIFEST_DIR),
                "--timeout",
                "2700",
            ]
            print(
                f"[campaign] LAUNCH {run_id} on {gpu} (session={session_name}, attempt={attempt}/{max_retries})",
                flush=True,
            )
            proc = subprocess.run(cmd, capture_output=True, text=True)
            restored = _keep_stronger_evidence(job, MANIFEST_DIR, before, f"{session_name}_a{attempt}")
            produced = (
                not restored
                and out_manifest.is_file()
                and (before is None or out_manifest.read_bytes() != before[0])
            )
            if produced or f"[popper] Starting run_id={run_id}" in proc.stdout:
                started += 1
            if produced:
                cu_spent = _lookup_cu_spent(lease_broker, session_name, proc.stdout)
                if cu_spent is not None:
                    digest = _backfill_manifest_cu_spent(out_manifest, cu_spent)
                    print(
                        f"[campaign] Backfilled cu_spent={cu_spent:.4f} into {out_manifest.name} "
                        f"(sha256={digest[:16]})",
                        flush=True,
                    )
            if proc.returncode == 0 and _manifest_accepted(job, MANIFEST_DIR):
                print(f"[campaign] OK {run_id}", flush=True)
                return run_id, True, "ok"
            if started >= max_started_attempts:
                print(
                    f"[campaign] STOP {run_id}: {started} from-zero attempt(s) without an accepted manifest",
                    flush=True,
                )
                return run_id, False, "from_zero_attempts_exhausted"
            combined = (proc.stdout[-1000:] + "\n" + proc.stderr[-1000:]).strip()
            transient = any(
                tok in combined
                for tok in (
                    "TimeoutError",
                    "HTTP 503",
                    "HTTP 412",
                    "ColabAllocationError",
                    "Connection reset",
                    "Connection was lost",
                    "Read timed out",
                    "ConnectTimeoutError",
                )
            )
            print(
                f"[campaign] FAIL {run_id} attempt={attempt}/{max_retries} rc={proc.returncode} transient={transient}:\n{combined[-600:]}",
                flush=True,
            )
            retryable = transient or (proc.returncode == 0 and started > 0)
            if not retryable or attempt >= max_retries:
                return run_id, False, f"rc={proc.returncode}"
            time.sleep(5.0)
        return run_id, False, "exhausted_retries"
    finally:
        try:
            os.unlink(launcher_path)
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Run POPPER v2.1 Colab GPU blocks.")
    parser.add_argument("--blocks", nargs="+", default=["base"], choices=["base", "block1", "block2", "block3", "block4"])
    parser.add_argument("--only", nargs="*", default=None, help="Optional run_id filter substrings.")
    parser.add_argument("--max-workers", type=int, default=2, help="Parallel Colab leases (<=3).")
    parser.add_argument("--max-completion-tokens", type=int, default=512)
    parser.add_argument(
        "--lease-broker",
        default=os.environ.get("POPPER_COLAB_LEASE_BROKER", ""),
    )
    args = parser.parse_args()

    if not args.lease_broker or not Path(args.lease_broker).is_file():
        sys.stderr.write("Error: provide --lease-broker or set POPPER_COLAB_LEASE_BROKER.\n")
        return 2

    catalog = _build_job_catalog(_git_sha(), max_completion_tokens=args.max_completion_tokens)
    jobs: list[dict[str, Any]] = []
    for blk in args.blocks:
        jobs.extend(catalog[blk])
    if args.only:
        jobs = [j for j in jobs if any(sub in j["run_id"] for sub in args.only)]

    print(f"[campaign] Scheduled {len(jobs)} jobs with max_workers={args.max_workers}")
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    failures: list[tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.max_workers, 3)) as ex:
        futs = [ex.submit(_run_single_job, job, args.lease_broker) for job in jobs]
        for fut in concurrent.futures.as_completed(futs):
            rid, ok, msg = fut.result()
            if not ok:
                failures.append((rid, msg))

    print(f"[campaign] Finished {len(jobs)} jobs: {len(jobs) - len(failures)} ok, {len(failures)} failed")
    if failures:
        print("[campaign] Failures:", failures)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
