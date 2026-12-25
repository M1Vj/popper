"""Strict SHA-256 JSON manifest validator & zero-PII privacy gate for POPPER."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

REQUIRED_MANIFEST_KEYS = (
    "run_id",
    "git_sha",
    "model_id",
    "arm",
    "seed",
    "gpu_type",
    "cu_spent",
    "metrics",
    "per_item_outcomes",
)

# Patterns that must NEVER appear inside any committed manifest or repo file
_PRIVACY_PATTERNS = (
    re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com", re.IGNORECASE),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]+"),
    re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY"),
)


def check_manifest_privacy(text: str) -> list[str]:
    """Return list of privacy/secret pattern violations found in `text`."""
    hits: list[str] = []
    for pat in _PRIVACY_PATTERNS:
        if pat.search(text):
            hits.append(pat.pattern)
    return hits


def validate_manifest(payload: dict[str, Any]) -> list[str]:
    """Validate required schema fields, types, and zero-PII compliance."""
    errors: list[str] = []
    for key in REQUIRED_MANIFEST_KEYS:
        if key not in payload:
            errors.append(f"Missing required key: {key}")
    if "seed" in payload and not isinstance(payload["seed"], int):
        errors.append("seed must be an int")
    if "cu_spent" in payload and not isinstance(payload["cu_spent"], (int, float)):
        errors.append("cu_spent must be numeric")
    if "metrics" in payload and not isinstance(payload["metrics"], dict):
        errors.append("metrics must be a dict")
    if "per_item_outcomes" in payload and not isinstance(payload["per_item_outcomes"], dict):
        errors.append("per_item_outcomes must be a dict")
    serialized = json.dumps(payload, sort_keys=True)
    priv_hits = check_manifest_privacy(serialized)
    if priv_hits:
        errors.append(f"Privacy/secret pattern violation: {priv_hits}")
    return errors


def public_ood_pending(metrics: Any) -> bool:
    """True when `metrics.public_ood` is the pre-OOD checkpoint placeholder (evaluation not finished)."""
    pub = metrics.get("public_ood") if isinstance(metrics, dict) else None
    return isinstance(pub, dict) and pub.get("status") == "pending"


def phase0_gate_failures(metrics: Any) -> list[str]:
    """Return the Phase-0 gates that are failed or missing; each gate must be literally `True`."""
    if not isinstance(metrics, dict):
        return ["metrics"]
    trunc = metrics.get("truncation_rate_512")
    trunc_fallback = (
        isinstance(trunc, (int, float)) and not isinstance(trunc, bool) and math.isfinite(trunc) and trunc < 0.05
    )
    checks = {
        "blind_spec_gate_passed": metrics.get("blind_spec_gate_passed") is True,
        "z3_fallback_gate_passed": metrics.get("z3_fallback_gate_passed") is True,
        "truncation_gate_passed": metrics.get("truncation_gate_passed", trunc_fallback) is True,
        "smollm3_no_think_zero_drift_ok": metrics.get("smollm3_no_think_zero_drift_ok") is True,
    }
    if "all_phase0_gates_passed" in metrics:
        checks["all_phase0_gates_passed"] = metrics.get("all_phase0_gates_passed") is True
    return [name for name, ok in checks.items() if not ok]


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Write `data` via a same-directory temp file and `os.replace` so readers never see a partial file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_verified_manifest(path: str | Path, payload: dict[str, Any]) -> str:
    """Validate schema + privacy, attach content SHA-256, and write deterministically."""
    errors = validate_manifest(payload)
    if errors:
        raise ValueError(f"Manifest validation failed: {errors}")
    copy_payload = dict(payload)
    copy_payload.pop("content_sha256", None)
    canonical = json.dumps(copy_payload, indent=2, sort_keys=True) + "\n"
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    copy_payload["content_sha256"] = digest
    atomic_write_bytes(path, (json.dumps(copy_payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return digest
