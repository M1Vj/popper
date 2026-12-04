"""Atomic <=40-min lease wall-clock guard, resumable checkpointing & SHA-256 manifests."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class WallClockGuard:
    """Hard wall-clock guard (default 2400s = 40 min) for atomic Colab leases."""

    limit_sec: float = 2400.0
    started_monotonic: float = 0.0

    def __post_init__(self) -> None:
        if self.started_monotonic <= 0.0:
            self.started_monotonic = time.monotonic()

    @property
    def elapsed_sec(self) -> float:
        return time.monotonic() - self.started_monotonic

    @property
    def remaining_sec(self) -> float:
        return max(0.0, self.limit_sec - self.elapsed_sec)

    def should_stop(self, reserve_sec: float = 180.0) -> bool:
        """Return True when remaining time falls below `reserve_sec` for safe atomic sync."""
        return self.remaining_sec <= reserve_sec


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> str:
    """Atomically write JSON with embedded content SHA-256 and return hex digest."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return digest


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and (if available) PyTorch RNG states for exact resume."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    try:
        import torch

        state["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
    except Exception:
        pass
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    try:
        import torch

        if "torch_cpu" in state:
            torch.set_rng_state(state["torch_cpu"])
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])
    except Exception:
        pass
