#!/usr/bin/env python3
"""Wrapper around the external Colab GPU lease broker for atomic <=40-min bursts.

Privacy boundary: NEVER hardcodes any personal email, account name, or local user path.
Pass the lease broker path via `--lease-broker` or `POPPER_COLAB_LEASE_BROKER`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an atomic <=40-min POPPER job on Colab GPU.")
    parser.add_argument("--script", required=True, help="Local Python script to execute on Colab.")
    parser.add_argument("--gpu", default="A100", choices=["L4", "A100", "H100", "T4", "G4"])
    parser.add_argument("--high-mem", action="store_true")
    parser.add_argument("--session", default=None)
    parser.add_argument("--sync-up", default=None, help="Local directory to sync up (default: repo root).")
    parser.add_argument("--sync-down-remote", default="/content/popper/results/manifests")
    parser.add_argument("--sync-down-local", default=None)
    parser.add_argument("--timeout", type=float, default=2700.0, help="Hard lease timeout (<= 2700s / 45m).")
    parser.add_argument(
        "--lease-broker",
        default=os.environ.get("POPPER_COLAB_LEASE_BROKER", ""),
        help="Path to external colab_lease.py broker.",
    )
    args = parser.parse_args()

    if not args.lease_broker or not Path(args.lease_broker).is_file():
        sys.stderr.write(
            "Error: set --lease-broker or POPPER_COLAB_LEASE_BROKER to your colab_lease.py path.\n"
        )
        return 2

    if args.timeout > 3000:
        sys.stderr.write("Error: atomic lease timeout must be <= 3000s (40-min burst policy).\n")
        return 2

    repo_root = Path(__file__).resolve().parent.parent
    sync_up = args.sync_up or str(repo_root / "src")
    sync_down_local = args.sync_down_local or str(repo_root / "results" / "manifests")

    cmd = [
        args.lease_broker,
        "run-script",
        "--project",
        "popper",
        "--script",
        str(Path(args.script).resolve()),
        "--gpu",
        args.gpu,
        "--remote-dir",
        "/content/popper/src",
        "--sync-up",
        sync_up,
        "--sync-down-remote",
        args.sync_down_remote,
        "--sync-down-local",
        sync_down_local,
        "--timeout",
        str(int(args.timeout)),
    ]
    if args.high_mem:
        cmd.append("--high-mem")
    if args.session:
        cmd.extend(["--session", args.session])

    proc = subprocess.run(cmd)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
