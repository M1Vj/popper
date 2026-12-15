#!/usr/bin/env python3
"""GPU-Aware Atomic Mega-Burst Campaign Runner for POPPER v2.1.

Maximizes experimental throughput per leased Colab GPU slot (strictly <= 38-min atomic bursts
inside --timeout 2700 via colab_lease.py):
- Installs runtime deps ONCE per VM and keeps HF model cache warm across jobs in the burst.
- Dynamically detects live allocated GPU (H100/G4/A100 vs L4 vs T4) and skips GPU-incompatible
  jobs (e.g., Full-FT on non-bf16 T4) rather than crashing or wasting the lease.
- Packs multiple complete jobs into a single <= 38-min burst when time remains (e.g., 2-3 Block-1
  arms on a single A100/H100/G4 lease, or Phase-0 + base_qwen15b + base_smollm3_3b on one lease!).
- Backfills exact proportional `cu_spent` from `cu_ledger.jsonl` into every newly created manifest
  and recomputes verified `content_sha256` (zero PII / zero account strings in repo files).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from launch_campaign import (
    MANIFEST_DIR,
    _backfill_manifest_cu_spent,
    _build_job_catalog,
    _git_sha,
    _lookup_cu_spent,
)


def _manifest_filename_for_job(job: dict[str, Any]) -> str:
    if job["run_id"] == "phase0_calibration":
        return "phase0_calibration.json"
    return f"{job['run_id']}.json"


def _build_full_job_map(git_sha: str, max_completion_tokens: int = 512) -> dict[str, dict[str, Any]]:
    catalog = _build_job_catalog(git_sha, max_completion_tokens=max_completion_tokens)
    by_id: dict[str, dict[str, Any]] = {
        "phase0_calibration": {
            "run_id": "phase0_calibration",
            "gpu": "T4",
            "arm": "phase0_calibration",
            "model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "use_lora": True,  # Compatible with both T4 and bf16 GPUs!
            "git_sha": git_sha,
        }
    }
    for blk_jobs in catalog.values():
        for j in blk_jobs:
            by_id[j["run_id"]] = j
    return by_id


def _make_remote_burst_script(pending_jobs: list[dict[str, Any]], burst_limit_sec: int = 2280) -> str:
    # Strip host-only 'gpu' hint from job payloads
    clean_jobs = [{k: v for k, v in j.items() if k != "gpu"} for j in pending_jobs]
    phase0_src = (REPO_ROOT / "scripts" / "colab_phase0_pilot.py").read_text(encoding="utf-8")
    return f"""import gc, json, os, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
_t0 = time.monotonic()
_BURST_LIMIT = {int(burst_limit_sec)}

_need = []
for _pkg, _mod in [
    ("z3-solver", "z3"),
    ("hypothesis", "hypothesis"),
    ("bitsandbytes", "bitsandbytes"),
    ("peft", "peft"),
    ("datasets", "datasets"),
    ("accelerate", "accelerate"),
    ("pyyaml", "yaml"),
]:
    try:
        __import__(_mod)
    except ImportError:
        _need.append(_pkg)
if _need:
    print(f"[mega-burst] Installing deps once: {{_need}}", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_need])

import torch
sys.path.insert(0, "/content/popper/src")

_gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
_vram_gb = (
    round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    if torch.cuda.is_available()
    else 0.0
)
_use_bf16 = torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8)
_is_fast_gpu = _vram_gb >= 36.0  # A100 / H100 / G4 (high bandwidth!)
_is_l4_or_better = _vram_gb >= 22.0 and _use_bf16
# Allow up to 54 min (3240s, safely inside 3450s timeout & 60m Colab token expiry) on fast GPUs
# (A100/G4/H100) so 100-step 1.5B Full-FT + all 4 P0-G5 mid-ckpts + OOD finish cleanly in 1 lease;
# keep 51 min (3060s) on L4 for extra eval safety margin!
_BURST_LIMIT = max(_BURST_LIMIT, 3240 if _is_fast_gpu else 3060)
print(
    f"[mega-burst] Live GPU={{_gpu_name}} VRAM={{_vram_gb}}GB bf16={{_use_bf16}} "
    f"fast={{_is_fast_gpu}} l4+={{_is_l4_or_better}} limit={{_BURST_LIMIT}}s setup_sec={{time.monotonic()-_t0:.1f}}",
    flush=True,
)

# Materialize phase0 pilot script on VM if needed
_p0_path = Path("/content/popper/scripts/colab_phase0_pilot.py")
_p0_path.parent.mkdir(parents=True, exist_ok=True)
_p0_path.write_text({json.dumps(phase0_src)}, encoding="utf-8")

from popper.rl.colab_runner import run_job

JOBS = json.loads({json.dumps(json.dumps(clean_jobs))})
MANIFEST_DIR = Path("/content/popper/results/manifests")
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


def _est_min_remaining_sec(job: dict) -> float:
    arm = job.get("arm", "")
    model_id = job.get("model_id", "")
    is_small = ("1.5B" in model_id) or ("1.5b" in model_id)
    if arm == "phase0_calibration":
        return 360.0 if _is_fast_gpu else 540.0
    if arm == "base_eval":
        return 1500.0
    if arm == "falsify_sft":
        return 600.0 if _is_fast_gpu else 1000.0
    if arm == "spurious_reward":
        return 700.0 if _is_fast_gpu else 1100.0
    # 100-step RLVR jobs
    if _is_fast_gpu:
        return 1400.0 if is_small else 1600.0
    if _is_l4_or_better:
        return 1800.0
    # T4: only start a 2nd LoRA RL job if plenty of room (normally 1 per burst max)
    return 1800.0


def _is_compatible(job: dict) -> bool:
    arm = job.get("arm", "")
    model_id = job.get("model_id", "")
    if arm == "phase0_calibration":
        return True
    if arm == "base_eval":
        # All base_eval runs need full200 N=32 + extra bands + public_ood (requires L4/A100/G4/H100; T4 takes ~55m!)
        return _is_l4_or_better
    use_lora = bool(job.get("use_lora", False))
    if (not use_lora) and (not _use_bf16):
        # Never crash Full-FT on non-bf16 T4
        return False
    if "Qwen3-4B" in model_id and _vram_gb < 22.0:
        return False
    # Reserve ALL 100-step RLVR jobs (1.5B Full-FT & 3B/4B LoRA) for fast high-bandwidth GPUs
    # (A100/G4/H100, >=36 GB): on L4 (300 GB/s), 100-step RLVR hits wall-guard around step 59!
    # L4 cleanly runs phase0, base_eval, falsify_sft (1.5B & 3B), and 60-step spurious_reward in 1 lease.
    if not _is_fast_gpu:
        if arm in ("base_eval", "falsify_sft", "spurious_reward"):
            return _is_l4_or_better
        return False
    return True


_ran_count = 0
_ran_ids = []
_phase0_gate_failed = False

for job in JOBS:
    rid = job["run_id"]
    m_name = "phase0_calibration.json" if rid == "phase0_calibration" else f"{{rid}}.json"
    if (MANIFEST_DIR / m_name).is_file():
        print(f"[mega-burst] SKIP {{rid}} (already on VM)", flush=True)
        continue
    if not _is_compatible(job):
        print(f"[mega-burst] SKIP {{rid}} (incompatible with {{_gpu_name}} bf16={{_use_bf16}} vram={{_vram_gb}}GB)", flush=True)
        continue

    rem = _BURST_LIMIT - (time.monotonic() - _t0)
    min_need = _est_min_remaining_sec(job)
    if _ran_count > 0 and rem < min_need:
        print(
            f"[mega-burst] STOP before {{rid}}: remaining={{rem:.0f}}s < est_needed={{min_need:.0f}}s "
            f"(completed {{_ran_count}} jobs: {{_ran_ids}})",
            flush=True,
        )
        break

    print(
        f"[mega-burst] START #{{_ran_count+1}} {{rid}} (arm={{job.get('arm')}}, rem={{rem:.0f}}s)",
        flush=True,
    )
    if rid == "phase0_calibration":
        _p0_env = dict(os.environ)
        if job.get("git_sha"):
            _p0_env["POPPER_GIT_SHA"] = str(job["git_sha"])
        rc = subprocess.call([sys.executable, str(_p0_path)], env=_p0_env)
        if rc != 0:
            print(f"[mega-burst] ERROR phase0_calibration rc={{rc}}", flush=True)
            if _ran_count == 0:
                sys.exit(rc)
            break
        p0_file = MANIFEST_DIR / "phase0_calibration.json"
        if p0_file.is_file():
            _ran_count += 1
            _ran_ids.append(rid)
            p0_data = json.loads(p0_file.read_text(encoding="utf-8"))
            m = p0_data.get("metrics", {{}})
            ok_gates = (
                bool(m.get("blind_spec_gate_passed"))
                and bool(m.get("z3_fallback_gate_passed"))
                and bool(m.get("truncation_gate_passed", float(m.get("truncation_rate_512", 1.0)) < 0.05))
                and bool(m.get("smollm3_no_think_zero_drift_ok"))
            )
            print(
                f"[mega-burst] Phase-0 gates ok={{ok_gates}} "
                f"blind={{m.get('blind_spec_leakage_rate')}} "
                f"z3_fb={{m.get('z3_fallback_rate')}} "
                f"syn_p1={{m.get('base_synthesis_pass1')}} "
                f"ood_p1={{m.get('base_ood_synthesis_pass1')}} "
                f"trunc={{m.get('truncation_rate_512')}}",
                flush=True,
            )
            if not ok_gates:
                print("[mega-burst] HALTING burst because a Phase-0 gate failed!", flush=True)
                _phase0_gate_failed = True
                break
    else:
        job_cfg = dict(job)
        job_cfg["wall_guard_sec"] = max(300.0, min(float(_BURST_LIMIT), rem))
        try:
            run_job(job_cfg)
            if (MANIFEST_DIR / m_name).is_file():
                _ran_count += 1
                _ran_ids.append(rid)
        except Exception as exc:
            print(f"[mega-burst] ERROR in {{rid}}: {{type(exc).__name__}}: {{exc}}", flush=True)
            if _ran_count == 0:
                raise
            break

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print(
    f"[mega-burst] FINISHED burst: ran={{_ran_count}} jobs={{_ran_ids}} "
    f"wall={{time.monotonic()-_t0:.1f}}s gpu={{_gpu_name}}",
    flush=True,
)
if _ran_count == 0 and not _phase0_gate_failed:
    print("[mega-burst] WARNING: 0 compatible jobs ran on this GPU!", flush=True)
    sys.exit(3)
"""


def _attribute_cu_to_new_manifests(
    new_manifests: list[Path],
    lease_broker: str,
    session_name: str,
    stdout_text: str,
) -> None:
    if not new_manifests:
        return
    cu_total = _lookup_cu_spent(lease_broker, session_name, stdout_text)
    if cu_total is None:
        return
    walls: list[tuple[Path, float]] = []
    for mp in new_manifests:
        try:
            payload = json.loads(mp.read_text(encoding="utf-8"))
            w = max(1.0, float(payload.get("wall_seconds") or 1.0))
        except Exception:
            w = 1.0
        walls.append((mp, w))
    sum_w = sum(w for _, w in walls) or 1.0
    for mp, w in walls:
        share = round(cu_total * (w / sum_w), 4)
        digest = _backfill_manifest_cu_spent(mp, share)
        print(
            f"[mega-burst] Backfilled cu_spent={share:.4f} (of {cu_total:.4f} total) "
            f"into {mp.name} (sha256={digest[:16]})",
            flush=True,
        )


def _is_t4_compatible_host(job: dict[str, Any]) -> bool:
    # Reserve T4 strictly for Phase-0 calibration (~7 min on T4); all training & full base_eval need L4+!
    return job.get("arm", "") == "phase0_calibration"


def _is_l4_compatible_host(job: dict[str, Any]) -> bool:
    # L4 (22 GB, 300 GB/s) cleanly finishes phase0, base_eval, falsify_sft, and 60-step spurious_reward
    # in one lease; 100-step RLVR requires A100/G4/H100 (>=36 GB) to complete >=80-100 steps cleanly.
    return job.get("arm", "") in ("phase0_calibration", "base_eval", "falsify_sft", "spurious_reward")


def _is_manifest_complete(job: dict[str, Any]) -> bool:
    """Check progress for scheduling. Scientific acceptance requires a separate audit."""
    mp = MANIFEST_DIR / _manifest_filename_for_job(job)
    if not mp.is_file():
        return False
    arm = job.get("arm", "")
    if arm == "phase0_calibration":
        return True
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
        metrics = data.get("metrics", {}) or {}
        if arm == "base_eval":
            return "final_z3" in metrics
        if arm == "falsify_sft":
            return len(metrics.get("step_logs", [])) >= 1
        target_steps = int(job.get("steps", 100))
        done = data.get("completed_steps")
        if type(done) is not int or not 0 < done <= target_steps or not metrics.get("final_z3"):
            return False
        if arm == "spurious_reward":
            return done >= min(30, target_steps)
        model_id = str(job.get("model_id", ""))
        is_large_lora = bool(job.get("use_lora", False)) and ("1.5B" not in model_id and "1.5b" not in model_id)
        if is_large_lora:
            # Only arms scheduled for a mid-run evaluation can supply a step-50
            # checkpoint. Final-only arms must finish the full training budget.
            traj = metrics.get("trajectory", {}) or {}
            if 50 not in job.get("eval_steps", [100]):
                return done == target_steps and str(target_steps) in traj
            return done >= int(0.65 * target_steps) and "50" in traj
        return done >= int(0.8 * target_steps)
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="POPPER v2.1 GPU-Aware Atomic Mega-Burst Runner")
    parser.add_argument("--worker-name", required=True, help="Short worker identifier (e.g. wA-b1s42).")
    parser.add_argument("--gpu", default="L4", choices=["H100", "G4", "A100", "L4", "T4"])
    parser.add_argument(
        "--gpu-pool",
        default="G4,A100,L4",
        help="Comma-separated GPU pool passed to colab_lease.py (default 'G4,A100,L4'; '' disables override).",
    )
    parser.add_argument("--wait-timeout-sec", type=int, default=7200)
    parser.add_argument("--queue", nargs="+", required=True, help="Ordered disjoint list of run_ids.")
    parser.add_argument("--max-completion-tokens", type=int, default=512)
    parser.add_argument("--max-rounds", type=int, default=40)
    parser.add_argument("--burst-limit-sec", type=int, default=2340)
    parser.add_argument(
        "--lease-broker",
        default=os.environ.get("POPPER_COLAB_LEASE_BROKER", ""),
    )
    args = parser.parse_args()

    if not args.lease_broker or not Path(args.lease_broker).is_file():
        sys.stderr.write("Error: provide --lease-broker or set POPPER_COLAB_LEASE_BROKER.\n")
        return 2

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    # Pin TMPDIR to a durable gitignored repo-local directory so detached workers and
    # colab_api.sync_dir survive parent harness restarts that wipe ephemeral session TMPDIRs.
    durable_tmp = REPO_ROOT / ".colab_logs" / "_tmp"
    durable_tmp.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(durable_tmp)
    os.environ["TEMP"] = str(durable_tmp)
    os.environ["TMP"] = str(durable_tmp)
    tempfile.tempdir = str(durable_tmp)
    child_env = os.environ.copy()

    job_map = _build_full_job_map(_git_sha(), max_completion_tokens=args.max_completion_tokens)

    for rid in args.queue:
        if rid not in job_map:
            sys.stderr.write(f"Error: unknown run_id in --queue: {rid}\n")
            return 2

    active_child: list[subprocess.Popen[str] | None] = [None]

    def _handle_stop(signum: int, _frame: Any) -> None:
        child = active_child[0]
        if child is not None and child.poll() is None:
            try:
                child.terminate()
            except Exception:
                pass
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    round_num = 0
    while round_num < args.max_rounds:
        durable_tmp.mkdir(parents=True, exist_ok=True)
        job_map = _build_full_job_map(_git_sha(), max_completion_tokens=args.max_completion_tokens)
        pending = [
            job_map[rid]
            for rid in args.queue
            if not _is_manifest_complete(job_map[rid])
        ]
        if not pending:
            print(f"[{args.worker_name}] ALL {len(args.queue)} jobs completed! Exiting cleanly.", flush=True)
            return 0

        # Auto-upgrade requested GPU floor BEFORE acquiring a slot if no lower-tier-compatible jobs remain
        req_gpu = args.gpu
        if req_gpu == "T4" and not any(_is_t4_compatible_host(j) for j in pending):
            req_gpu = "L4"
            args.gpu = "L4"
            print(f"[{args.worker_name}] All T4-compatible jobs done; upgrading GPU floor to L4.", flush=True)

        req_pool = args.gpu_pool
        if req_gpu != "T4" and not any(_is_l4_compatible_host(j) for j in pending):
            if req_gpu == "L4":
                req_gpu = "A100"
                args.gpu = "A100"
                print(
                    f"[{args.worker_name}] All L4-compatible jobs done; upgrading GPU floor to A100.",
                    flush=True,
                )
            if req_pool:
                fast_tiers = [t.strip() for t in req_pool.split(",") if t.strip().upper() in ("A100", "G4", "H100")]
                new_pool = ",".join(fast_tiers) if fast_tiers else "A100"
                if new_pool != req_pool:
                    print(
                        f"[{args.worker_name}] Narrowing --gpu-pool {req_pool} -> {new_pool} (fast-GPU RLVR only).",
                        flush=True,
                    )
                    req_pool = new_pool
                    args.gpu_pool = new_pool

        round_num += 1
        round_t0 = time.time()
        owned_names = {_manifest_filename_for_job(j) for j in pending}
        existing_before = {p.name for p in MANIFEST_DIR.glob("*.json")}
        digest = hashlib.sha1(f"{args.worker_name}-{round_num}-{pending[0]['run_id']}".encode("utf-8")).hexdigest()[:6]
        session_name = f"pop-{args.worker_name[:8]}-{digest}"

        script_src = _make_remote_burst_script(pending, burst_limit_sec=args.burst_limit_sec)
        with tempfile.NamedTemporaryFile(
            "w",
            dir=str(durable_tmp),
            suffix=f"_{args.worker_name}_r{round_num}.py",
            delete=False,
            encoding="utf-8",
        ) as tf:
            tf.write(script_src)
            script_path = tf.name

        try:
            cmd = [
                args.lease_broker,
                "run-script",
                "--project",
                "popper",
                "--script",
                script_path,
                "--gpu",
                req_gpu,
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
                "3450",
                "--wait-timeout-sec",
                str(args.wait_timeout_sec),
            ]
            if req_pool and req_gpu != "T4":
                cmd.extend(["--gpu-pool", req_pool])
            print(
                f"[{args.worker_name}] ROUND {round_num}/{args.max_rounds} on {req_gpu} "
                f"(session={session_name}, pending={len(pending)}: {[j['run_id'] for j in pending[:4]]})",
                flush=True,
            )
            log_dir = REPO_ROOT / ".colab_logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            sess_log_path = log_dir / f"{session_name}.log"
            captured_lines: list[str] = []
            with open(sess_log_path, "w", encoding="utf-8") as lf:
                p = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=child_env,
                )
                active_child[0] = p
                assert p.stdout is not None
                for line in p.stdout:
                    lf.write(line)
                    lf.flush()
                    captured_lines.append(line)
                    if any(
                        tok in line
                        for tok in (
                            "[mega-burst]",
                            "[popper]",
                            "[phase0]",
                            "[colab_lease]",
                            "Error",
                            "Exception",
                            "Traceback",
                        )
                    ):
                        print(f"[{args.worker_name}] {line.rstrip()}", flush=True)
                rc = p.wait()
                active_child[0] = None
            stdout_full = "".join(captured_lines)
            new_files = sorted(
                [
                    p
                    for p in MANIFEST_DIR.glob("*.json")
                    if p.name in owned_names and (p.name not in existing_before or p.stat().st_mtime > round_t0)
                ],
                key=lambda p: p.name,
            )
            if new_files:
                _attribute_cu_to_new_manifests(new_files, args.lease_broker, session_name, stdout_full)
                print(
                    f"[{args.worker_name}] SYNCED {len(new_files)} new manifest(s): {[p.name for p in new_files]}",
                    flush=True,
                )
            if rc == 0:
                time.sleep(2.0)
                continue

            print(
                f"[{args.worker_name}] ROUND {round_num} rc={rc} new={len(new_files)} (full log: {sess_log_path.name}):\n"
                f"{stdout_full[-800:]}",
                flush=True,
            )
            if rc == 3 and args.gpu == "T4":
                print(f"[{args.worker_name}] Upgrading GPU request from T4 -> L4 for remaining bf16/3B jobs.", flush=True)
                args.gpu = "L4"
            elif rc == 3 and args.gpu == "L4":
                print(f"[{args.worker_name}] Upgrading GPU request from L4 -> G4,A100 for remaining 100-step RLVR jobs.", flush=True)
                args.gpu = "A100"
                args.gpu_pool = "G4,A100"
            time.sleep(5.0)
        finally:
            try:
                os.unlink(script_path)
            except OSError:
                pass

    still_pending = [
        rid for rid in args.queue if not _is_manifest_complete(job_map[rid])
    ]
    print(f"[{args.worker_name}] Reached max_rounds={args.max_rounds}; remaining={still_pending}", flush=True)
    return 1 if still_pending else 0


if __name__ == "__main__":
    raise SystemExit(main())
