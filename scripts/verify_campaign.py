#!/usr/bin/env python3
"""Standalone offline campaign manifest verification CLI for POPPER v2.1.

Strictly read-only and CPU-only (zero ML imports, zero network, zero writes).
Reuses the `mega_burst` / `launch_campaign` catalog and existing canonical
SHA-256, schema, privacy, and step-completion policies while enforcing
fail-closed validation on missing `completed_steps` and altered SHA-256 digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = str(REPO_ROOT / "src")
_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from launch_campaign import MANIFEST_DIR, _build_job_catalog  # noqa: E402
from mega_burst import _build_full_job_map, _manifest_filename_for_job  # noqa: E402
from popper.analysis.manifest import check_manifest_privacy, validate_manifest  # noqa: E402

PHASE0_CATALOG_RUN_ID = "phase0_calibration"
PHASE0_VALID_RUN_IDS = frozenset({"phase0_calibration", "phase0_calibration_pilot"})
AUXILIARY_MANIFEST_FILES = frozenset({"pyrefute_600.json", "aggregated_summary.json"})
BLOCK_ORDER = ("phase0", "base", "block1", "block2", "block3", "block4")

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_EXTRA_PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email_address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("pem_private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)
_PROTOCOL_CONFIG_KEYS = (
    "steps",
    "epochs",
    "lr",
    "use_lora",
    "lora_r",
    "lora_alpha",
    "batch_prompts",
    "group_size",
    "max_completion_tokens",
    "eval_steps",
    "run_public_ood",
    "epsilon_band",
    "env",
)


def compute_canonical_sha256(payload: dict[str, Any]) -> str:
    """Compute canonical content SHA-256 identically to `popper.analysis.manifest`."""
    copy_payload = dict(payload)
    copy_payload.pop("content_sha256", None)
    canonical = json.dumps(copy_payload, indent=2, sort_keys=True) + "\n"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def check_text_privacy(text: str) -> list[str]:
    """Run existing manifest privacy gate plus CI secret/email checks."""
    hits = list(check_manifest_privacy(text))
    for name, pat in _EXTRA_PRIVACY_PATTERNS:
        if pat.search(text):
            hits.append(name)
    return hits


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _is_large_lora_job(job: dict[str, Any]) -> bool:
    model_id = str(job.get("model_id", ""))
    return bool(job.get("use_lora", False)) and ("1.5B" not in model_id and "1.5b" not in model_id)


def _config_values_equal(key: str, expected: Any, actual: Any) -> bool:
    if key == "lr":
        if _is_finite_number(expected) and _is_finite_number(actual):
            return math.isclose(float(expected), float(actual), rel_tol=1e-9, abs_tol=1e-12)
        return False
    if key == "eval_steps":
        if isinstance(expected, list) and isinstance(actual, list):
            try:
                return [int(x) for x in expected] == [int(x) for x in actual]
            except (TypeError, ValueError):
                return False
        return False
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(expected, bool) and isinstance(actual, bool) and expected is actual
    return expected == actual


def build_campaign_catalog(
    git_sha: str = "offline",
    *,
    max_completion_tokens: int = 512,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Build the full 41-run campaign catalog reusing `mega_burst` and `launch_campaign`."""
    job_map = _build_full_job_map(git_sha, max_completion_tokens=max_completion_tokens)
    blocks_catalog = _build_job_catalog(git_sha, max_completion_tokens=max_completion_tokens)
    run_id_to_block: dict[str, str] = {PHASE0_CATALOG_RUN_ID: "phase0"}
    for blk_name, jobs in blocks_catalog.items():
        for job in jobs:
            run_id_to_block[str(job["run_id"])] = blk_name
    for rid in job_map:
        run_id_to_block.setdefault(rid, "unknown")
    return job_map, run_id_to_block


def _sort_traj_keys(keys: Sequence[str]) -> list[str]:
    def _key(k: str) -> tuple[int, int, str]:
        if k.isdigit():
            return (0, int(k), k)
        return (1, 0, k)

    return sorted([str(k) for k in keys], key=_key)


def _empty_training_steps(job: dict[str, Any]) -> dict[str, Any]:
    arm = str(job.get("arm", ""))
    target_steps: int | None = None
    min_required: int | None = None
    sft_expected: int | None = None
    if arm == "falsify_sft":
        if "epochs" in job and _is_strict_int(job["epochs"]):
            sft_expected = int(job["epochs"])
    elif arm not in ("phase0_calibration", "base_eval"):
        target_steps = int(job.get("steps", 100))
        if arm == "spurious_reward":
            min_required = min(30, target_steps)
        elif _is_large_lora_job(job):
            min_required = int(0.65 * target_steps) if 50 in job.get("eval_steps", []) else target_steps
        else:
            min_required = int(0.8 * target_steps)
    return {
        "target_steps": target_steps,
        "min_required_steps": min_required,
        "completed_steps": None,
        "missing_steps": target_steps,
        "is_short_of_target": target_steps is not None,
        "sft_epochs_logged": None,
        "sft_epochs_expected": sft_expected,
    }


def _empty_trajectory(job: dict[str, Any]) -> dict[str, Any]:
    arm = str(job.get("arm", ""))
    if "eval_steps" in job and isinstance(job["eval_steps"], list):
        expected = [int(s) for s in job["eval_steps"]]
    elif arm == "base_eval":
        expected = [0]
    else:
        expected = []
    return {
        "expected_eval_steps": expected,
        "present_steps": [],
        "missing_eval_steps": list(expected),
        "extra_steps": [],
    }


def verify_single_manifest(
    job: dict[str, Any],
    manifest_dir: Path,
    *,
    block: str = "unknown",
    expected_git_sha: str | None = None,
) -> dict[str, Any]:
    """Verify one catalog job's manifest read-only and classify its exact state."""
    catalog_run_id = str(job["run_id"])
    filename = _manifest_filename_for_job(job)
    path = Path(manifest_dir) / filename
    arm = str(job.get("arm", ""))
    expected_model_id = str(job.get("model_id", ""))
    expected_seed = job.get("seed")

    record: dict[str, Any] = {
        "catalog_run_id": catalog_run_id,
        "manifest_run_id": None,
        "run_id_alias_used": False,
        "block": block,
        "filename": filename,
        "path": str(path),
        "status": "missing",
        "accepted": False,
        "arm": arm,
        "model_id": expected_model_id,
        "seed": expected_seed if _is_strict_int(expected_seed) else None,
        "git_sha": None,
        "cu_spent": None,
        "sha256_valid": None,
        "schema_valid": None,
        "privacy_valid": None,
        "identity_valid": None,
        "step_policy_valid": None,
        "errors": [],
        "training_steps": _empty_training_steps(job),
        "trajectory": _empty_trajectory(job),
        "protocol_drift": [],
    }

    if not path.is_file():
        return record

    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return record
    except (OSError, UnicodeDecodeError) as exc:
        record["status"] = "corrupt"
        record["errors"].append({"code": "read_error", "detail": f"{type(exc).__name__}: {exc}"})
        return record

    # 1. Privacy check on raw file text first
    raw_privacy_hits = check_text_privacy(raw_text)
    record["privacy_valid"] = len(raw_privacy_hits) == 0
    if raw_privacy_hits:
        record["status"] = "corrupt"
        record["errors"].append({"code": "privacy_violation", "detail": "Sensitive data detected"})
        return record

    # 2. JSON parse & top-level object check
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        record["status"] = "corrupt"
        record["errors"].append({"code": "invalid_json", "detail": f"JSONDecodeError: {exc}"})
        return record

    if not isinstance(data, dict):
        record["status"] = "corrupt"
        record["errors"].append(
            {"code": "non_object_json", "detail": f"Expected JSON object, got {type(data).__name__}"}
        )
        return record

    manifest_run_id = data.get("run_id")
    record["manifest_run_id"] = str(manifest_run_id) if manifest_run_id is not None else None
    record["git_sha"] = str(data["git_sha"]) if isinstance(data.get("git_sha"), str) else None
    if _is_finite_number(data.get("cu_spent")):
        record["cu_spent"] = float(data["cu_spent"])

    # 3. Existing schema validation + strict bool/NaN guards
    schema_errs = list(validate_manifest(data))
    if "seed" in data and not _is_strict_int(data["seed"]):
        msg = "seed must be an int (not bool)"
        if msg not in schema_errs:
            schema_errs.append(msg)
    if "cu_spent" in data and not _is_finite_number(data["cu_spent"]):
        msg = "cu_spent must be a finite numeric value (not bool/NaN/Inf)"
        if msg not in schema_errs:
            schema_errs.append(msg)
    if "git_sha" in data and (not isinstance(data["git_sha"], str) or not data["git_sha"].strip()):
        schema_errs.append("git_sha must be a non-empty string")
    if "run_id" in data and (not isinstance(data["run_id"], str) or not data["run_id"].strip()):
        schema_errs.append("run_id must be a non-empty string")
    if "model_id" in data and (not isinstance(data["model_id"], str) or not data["model_id"].strip()):
        schema_errs.append("model_id must be a non-empty string")
    if "arm" in data and (not isinstance(data["arm"], str) or not data["arm"].strip()):
        schema_errs.append("arm must be a non-empty string")

    record["schema_valid"] = len(schema_errs) == 0
    if schema_errs:
        # Separate privacy hits already reported vs schema errors
        non_priv_errs = [e for e in schema_errs if not e.startswith("Privacy/secret pattern violation")]
        if non_priv_errs:
            record["errors"].append({"code": "schema_validation_failed", "detail": "; ".join(non_priv_errs)})
        if len(non_priv_errs) < len(schema_errs):
            record["privacy_valid"] = False
            if not raw_privacy_hits:
                record["errors"].append(
                    {"code": "privacy_violation", "detail": "validate_manifest reported privacy violation"}
                )

    # 4. Canonical SHA-256 tamper verification (fail-closed)
    recorded_sha = data.get("content_sha256")
    computed_sha = compute_canonical_sha256(data)
    if not isinstance(recorded_sha, str) or not recorded_sha:
        record["sha256_valid"] = False
        record["errors"].append(
            {"code": "missing_content_sha256", "detail": f"Missing or non-string content_sha256 (computed={computed_sha})"}
        )
    elif not _SHA256_HEX_RE.fullmatch(recorded_sha):
        record["sha256_valid"] = False
        record["errors"].append(
            {"code": "malformed_content_sha256", "detail": f"Malformed content_sha256={recorded_sha!r}"}
        )
    elif recorded_sha != computed_sha:
        record["sha256_valid"] = False
        record["errors"].append(
            {
                "code": "sha256_mismatch",
                "detail": f"Recorded content_sha256={recorded_sha} != computed {computed_sha}",
            }
        )
    else:
        record["sha256_valid"] = True

    # 5. Identity verification (including valid phase0_calibration_pilot alias)
    identity_errs: list[dict[str, str]] = []
    if catalog_run_id == PHASE0_CATALOG_RUN_ID:
        if isinstance(manifest_run_id, str) and manifest_run_id in PHASE0_VALID_RUN_IDS:
            record["run_id_alias_used"] = manifest_run_id == "phase0_calibration_pilot"
        else:
            identity_errs.append(
                {
                    "code": "identity_mismatch",
                    "detail": (
                        f"run_id={manifest_run_id!r} not in allowed Phase-0 IDs "
                        f"{sorted(PHASE0_VALID_RUN_IDS)}"
                    ),
                }
            )
    else:
        if manifest_run_id != catalog_run_id:
            identity_errs.append(
                {
                    "code": "identity_mismatch",
                    "detail": f"run_id={manifest_run_id!r} != catalog run_id={catalog_run_id!r}",
                }
            )

    if data.get("arm") != arm:
        identity_errs.append(
            {"code": "identity_mismatch", "detail": f"arm={data.get('arm')!r} != expected {arm!r}"}
        )
    if data.get("model_id") != expected_model_id:
        identity_errs.append(
            {
                "code": "identity_mismatch",
                "detail": f"model_id={data.get('model_id')!r} != expected {expected_model_id!r}",
            }
        )
    if "seed" in job:
        m_seed = data.get("seed")
        if not _is_strict_int(m_seed) or m_seed != int(job["seed"]):
            identity_errs.append(
                {"code": "identity_mismatch", "detail": f"seed={m_seed!r} != expected {job['seed']!r}"}
            )

    cfg = data.get("config")
    cfg_dict = cfg if isinstance(cfg, dict) else {}
    if cfg is not None and not isinstance(cfg, dict):
        record["errors"].append(
            {"code": "invalid_config_type", "detail": f"config must be dict, got {type(cfg).__name__}"}
        )

    if "env" in job:
        expected_env = str(job["env"])
        top_env = data.get("env")
        cfg_env = cfg_dict.get("env")
        if top_env is not None and top_env != expected_env:
            identity_errs.append(
                {"code": "identity_mismatch", "detail": f"env={top_env!r} != expected {expected_env!r}"}
            )
        elif top_env is None and cfg_env is not None and cfg_env != expected_env:
            identity_errs.append(
                {"code": "identity_mismatch", "detail": f"config.env={cfg_env!r} != expected {expected_env!r}"}
            )
        elif top_env is None and cfg_env is None:
            identity_errs.append(
                {"code": "identity_mismatch", "detail": f"missing env (expected {expected_env!r})"}
            )
    elif "env" in data and data["env"] != "z3spec":
        identity_errs.append(
            {"code": "identity_mismatch", "detail": f"env={data['env']!r} != default 'z3spec'"}
        )

    if "epsilon_band" in job:
        expected_eps = str(job["epsilon_band"])
        if "epsilon_band" in data and data["epsilon_band"] is not None and data["epsilon_band"] != expected_eps:
            identity_errs.append(
                {
                    "code": "identity_mismatch",
                    "detail": f"epsilon_band={data['epsilon_band']!r} != expected {expected_eps!r}",
                }
            )
        if "epsilon_band" in cfg_dict and cfg_dict["epsilon_band"] != expected_eps:
            identity_errs.append(
                {
                    "code": "identity_mismatch",
                    "detail": f"config.epsilon_band={cfg_dict['epsilon_band']!r} != expected {expected_eps!r}",
                }
            )

    record["identity_valid"] = len(identity_errs) == 0
    record["errors"].extend(identity_errs)

    # Structural type checks on metrics subfields
    metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
    raw_traj = metrics.get("trajectory")
    if raw_traj is not None and not isinstance(raw_traj, dict):
        record["errors"].append(
            {"code": "invalid_trajectory_type", "detail": f"metrics.trajectory must be dict, got {type(raw_traj).__name__}"}
        )
        traj: dict[str, Any] = {}
    else:
        traj = raw_traj if isinstance(raw_traj, dict) else {}

    raw_step_logs = metrics.get("step_logs")
    if raw_step_logs is not None and not isinstance(raw_step_logs, list):
        record["errors"].append(
            {"code": "invalid_step_logs_type", "detail": f"metrics.step_logs must be list, got {type(raw_step_logs).__name__}"}
        )
        step_logs: list[Any] = []
    else:
        step_logs = raw_step_logs if isinstance(raw_step_logs, list) else []

    raw_final_z3 = metrics.get("final_z3")
    if raw_final_z3 is not None and not isinstance(raw_final_z3, dict):
        record["errors"].append(
            {"code": "invalid_final_z3_type", "detail": f"metrics.final_z3 must be dict, got {type(raw_final_z3).__name__}"}
        )

    # Populate trajectory diagnostics
    expected_eval_steps = record["trajectory"]["expected_eval_steps"]
    present_steps = _sort_traj_keys(list(traj.keys()))
    expected_str_set = {str(s) for s in expected_eval_steps}
    missing_eval_steps = [s for s in expected_eval_steps if str(s) not in traj]
    extra_steps = [k for k in present_steps if k not in expected_str_set]
    record["trajectory"] = {
        "expected_eval_steps": expected_eval_steps,
        "present_steps": present_steps,
        "missing_eval_steps": missing_eval_steps,
        "extra_steps": extra_steps,
    }

    # Check malformed completed_steps on RL arms (corrupt vs incomplete)
    is_rl_arm = arm not in ("phase0_calibration", "base_eval", "falsify_sft")
    completed_steps: int | None = None
    if is_rl_arm and "completed_steps" in data and data["completed_steps"] is not None:
        raw_cs = data["completed_steps"]
        if not _is_strict_int(raw_cs) or raw_cs < 0:
            record["errors"].append(
                {
                    "code": "invalid_completed_steps",
                    "detail": f"completed_steps must be a non-negative int, got {raw_cs!r}",
                }
            )
        else:
            completed_steps = int(raw_cs)
            target = record["training_steps"]["target_steps"]
            assert target is not None
            record["training_steps"]["completed_steps"] = completed_steps
            record["training_steps"]["missing_steps"] = max(0, target - completed_steps)
            record["training_steps"]["is_short_of_target"] = completed_steps < target
    elif arm == "falsify_sft":
        record["training_steps"]["sft_epochs_logged"] = len(step_logs)

    # If any integrity/schema/privacy/identity/type error occurred -> CORRUPT
    if record["errors"]:
        record["status"] = "corrupt"
        record["step_policy_valid"] = False
        return record

    # 6. Step / completion acceptance policy (exact mega_burst policy, fail-closed!)
    incomplete_reasons: list[dict[str, str]] = []
    final_z3 = metrics.get("final_z3")
    has_final_z3 = isinstance(final_z3, dict) and len(final_z3) > 0

    if arm == "phase0_calibration":
        trunc_rate = metrics.get("truncation_rate_512")
        trunc_fallback = _is_finite_number(trunc_rate) and float(trunc_rate) < 0.05
        trunc_ok = metrics.get("truncation_gate_passed", trunc_fallback) is True
        gate_checks = {
            "blind_spec_gate_passed": metrics.get("blind_spec_gate_passed") is True,
            "z3_fallback_gate_passed": metrics.get("z3_fallback_gate_passed") is True,
            "truncation_gate_passed": trunc_ok,
            "smollm3_no_think_zero_drift_ok": metrics.get("smollm3_no_think_zero_drift_ok") is True,
        }
        if "all_phase0_gates_passed" in metrics:
            gate_checks["all_phase0_gates_passed"] = metrics.get("all_phase0_gates_passed") is True
        failed_gates = [k for k, ok in gate_checks.items() if not ok]
        if failed_gates:
            incomplete_reasons.append(
                {"code": "phase0_gates_failed", "detail": f"Failed or missing Phase-0 gates: {failed_gates}"}
            )
    elif arm == "base_eval":
        if not has_final_z3:
            incomplete_reasons.append(
                {"code": "missing_final_z3", "detail": "base_eval manifest missing non-empty metrics.final_z3"}
            )
    elif arm == "falsify_sft":
        if len(step_logs) < 1:
            incomplete_reasons.append(
                {"code": "missing_sft_step_logs", "detail": "falsify_sft requires >= 1 epoch in metrics.step_logs"}
            )
        if not has_final_z3:
            incomplete_reasons.append(
                {"code": "missing_final_z3", "detail": "falsify_sft manifest missing non-empty metrics.final_z3"}
            )
    else:
        # RL training arms: STRICT fail-closed on missing completed_steps!
        target_steps = int(job.get("steps", 100))
        min_required = int(record["training_steps"]["min_required_steps"])
        if completed_steps is None:
            incomplete_reasons.append(
                {
                    "code": "missing_completed_steps",
                    "detail": (
                        f"Fail-closed: RL manifest missing required 'completed_steps' "
                        f"(min_required={min_required}, target={target_steps})"
                    ),
                }
            )
        else:
            if completed_steps > target_steps:
                incomplete_reasons.append({"code": "excess_training_steps", "detail": "Above scheduled budget"})
            if completed_steps < min_required:
                incomplete_reasons.append(
                    {
                        "code": "insufficient_completed_steps",
                        "detail": (
                            f"completed_steps={completed_steps} < min_required={min_required} "
                            f"(target={target_steps})"
                        ),
                    }
                )
        if not has_final_z3:
            incomplete_reasons.append(
                {"code": "missing_final_z3", "detail": "RL manifest missing non-empty metrics.final_z3"}
            )
        if arm != "spurious_reward" and _is_large_lora_job(job):
            checkpoint = 50 if 50 in expected_eval_steps else target_steps
            if str(checkpoint) not in traj:
                incomplete_reasons.append({
                    "code": f"missing_required_trajectory_step_{checkpoint}",
                    "detail": f"Expected checkpoint {checkpoint}, found {present_steps}",
                })

    # 7. Protocol drift & step/trajectory diagnostics (reported WITHOUT relaxing acceptance!)
    drift: list[dict[str, Any]] = []

    if is_rl_arm:
        target_steps = int(job.get("steps", 100))
        if completed_steps is not None and completed_steps < target_steps:
            drift.append(
                {
                    "code": "short_training_steps",
                    "field": "completed_steps",
                    "expected": target_steps,
                    "actual": completed_steps,
                    "detail": f"Trained {completed_steps}/{target_steps} steps (missing {target_steps - completed_steps})",
                }
            )
        elif completed_steps is not None and completed_steps > target_steps:
            drift.append(
                {
                    "code": "excess_training_steps",
                    "field": "completed_steps",
                    "expected": target_steps,
                    "actual": completed_steps,
                    "detail": f"Trained {completed_steps}/{target_steps} steps (exceeded target by {completed_steps - target_steps})",
                }
            )
    elif arm == "falsify_sft":
        sft_expected = record["training_steps"]["sft_epochs_expected"]
        if sft_expected is not None and len(step_logs) < sft_expected:
            drift.append(
                {
                    "code": "short_sft_epochs",
                    "field": "metrics.step_logs",
                    "expected": sft_expected,
                    "actual": len(step_logs),
                    "detail": f"Logged {len(step_logs)}/{sft_expected} SFT epochs",
                }
            )

    if missing_eval_steps:
        drift.append(
            {
                "code": "missing_trajectory_steps",
                "field": "metrics.trajectory",
                "expected": expected_eval_steps,
                "actual": present_steps,
                "detail": f"Missing catalog trajectory checkpoint(s): {missing_eval_steps}",
            }
        )

    for cfg_key in _PROTOCOL_CONFIG_KEYS:
        if cfg_key in job and cfg_key in cfg_dict:
            if not _config_values_equal(cfg_key, job[cfg_key], cfg_dict[cfg_key]):
                drift.append(
                    {
                        "code": "config_drift",
                        "field": f"config.{cfg_key}",
                        "expected": job[cfg_key],
                        "actual": cfg_dict[cfg_key],
                        "detail": f"config.{cfg_key}={cfg_dict[cfg_key]!r} != catalog {job[cfg_key]!r}",
                    }
                )

    if arm != "phase0_calibration":
        eval_mode = metrics.get("final_eval_mode")
        eval_shrunk = metrics.get("final_eval_shrunk")
        if eval_shrunk is True or (isinstance(eval_mode, str) and eval_mode != "full200_n32"):
            drift.append(
                {
                    "code": "eval_mode_shrunk",
                    "field": "metrics.final_eval_mode",
                    "expected": "full200_n32",
                    "actual": eval_mode,
                    "detail": f"Final eval shrunk (final_eval_mode={eval_mode!r}, final_eval_shrunk={eval_shrunk!r})",
                }
            )

        expect_public_ood = bool(job.get("run_public_ood", arm == "base_eval"))
        pub_ood = metrics.get("public_ood")
        if expect_public_ood:
            if not isinstance(pub_ood, dict) or not pub_ood:
                drift.append(
                    {
                        "code": "public_ood_missing",
                        "field": "metrics.public_ood",
                        "expected": "non-empty public_ood metrics",
                        "actual": pub_ood,
                        "detail": "Expected public_ood evaluation is missing or empty",
                    }
                )
            elif pub_ood.get("skipped_by_wall_guard") is True:
                drift.append(
                    {
                        "code": "public_ood_skipped",
                        "field": "metrics.public_ood",
                        "expected": "completed public_ood",
                        "actual": "skipped_by_wall_guard",
                        "detail": f"public_ood skipped by wall guard (remaining_sec={pub_ood.get('remaining_sec')})",
                    }
                )
            elif pub_ood.get("truncated_by_wall_guard") is True:
                drift.append(
                    {
                        "code": "public_ood_truncated",
                        "field": "metrics.public_ood",
                        "expected": "full public_ood suite",
                        "actual": "truncated_by_wall_guard",
                        "detail": "public_ood suite truncated by wall guard",
                    }
                )

    if record["cu_spent"] is not None and record["cu_spent"] <= 0.0:
        drift.append(
            {
                "code": "unbackfilled_cu_spent",
                "field": "cu_spent",
                "expected": "> 0.0",
                "actual": record["cu_spent"],
                "detail": "cu_spent is 0.0 (not backfilled from lease ledger)",
            }
        )

    if expected_git_sha and record["git_sha"] != expected_git_sha:
        drift.append(
            {
                "code": "git_sha_drift",
                "field": "git_sha",
                "expected": expected_git_sha,
                "actual": record["git_sha"],
                "detail": f"Manifest git_sha={record['git_sha']!r} != expected {expected_git_sha!r}",
            }
        )

    record["protocol_drift"] = drift

    if incomplete_reasons:
        record["status"] = "incomplete"
        record["accepted"] = False
        record["step_policy_valid"] = False
        record["errors"].extend(incomplete_reasons)
    else:
        record["status"] = "complete"
        record["accepted"] = True
        record["step_policy_valid"] = True

    return record


def _audit_unexpected_file(path: Path) -> dict[str, Any]:
    """Read-only integrity/privacy audit for unexpected JSON files in manifest_dir."""
    info: dict[str, Any] = {
        "filename": path.name,
        "path": str(path),
        "run_id": None,
        "privacy_valid": None,
        "sha256_valid": None,
        "errors": [],
    }
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        info["errors"].append(f"read_error: {exc}")
        return info
    priv_hits = check_text_privacy(raw)
    info["privacy_valid"] = len(priv_hits) == 0
    if priv_hits:
        info["errors"].append("privacy_violation")
        return info
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        info["errors"].append(f"invalid_json: {exc}")
        return info
    if isinstance(data, dict):
        info["run_id"] = data.get("run_id")
        rec = data.get("content_sha256")
        calc = compute_canonical_sha256(data)
        info["sha256_valid"] = isinstance(rec, str) and bool(_SHA256_HEX_RE.fullmatch(rec)) and rec == calc
    else:
        info["errors"].append(f"non_object_json: {type(data).__name__}")
    return info


def verify_campaign(
    manifest_dir: Path = MANIFEST_DIR,
    *,
    blocks: Sequence[str] | None = None,
    run_ids: Sequence[str] | None = None,
    max_completion_tokens: int = 512,
    expected_git_sha: str | None = None,
) -> dict[str, Any]:
    """Verify all selected POPPER campaign manifests offline and read-only."""
    mdir = Path(manifest_dir)
    job_map, run_id_to_block = build_campaign_catalog(
        git_sha=expected_git_sha or "offline",
        max_completion_tokens=max_completion_tokens,
    )

    if blocks is not None:
        unknown_blocks = [b for b in blocks if b not in BLOCK_ORDER]
        if unknown_blocks:
            raise ValueError(f"Unknown block(s): {unknown_blocks} (valid: {list(BLOCK_ORDER)})")
    if run_ids is not None:
        unknown_rids = [r for r in run_ids if r not in job_map]
        if unknown_rids:
            raise ValueError(f"Unknown run_id(s): {unknown_rids}")

    selected_rids = list(job_map.keys())
    if blocks is not None:
        blk_set = set(blocks)
        selected_rids = [rid for rid in selected_rids if run_id_to_block.get(rid) in blk_set]
    if run_ids is not None:
        rid_set = set(run_ids)
        selected_rids = [rid for rid in selected_rids if rid in rid_set]

    if not selected_rids:
        raise ValueError("No jobs match the selected blocks and run IDs")
    runs: list[dict[str, Any]] = []
    for rid in selected_rids:
        runs.append(
            verify_single_manifest(
                job_map[rid],
                mdir,
                block=run_id_to_block.get(rid, "unknown"),
                expected_git_sha=expected_git_sha,
            )
        )

    counts = {"complete": 0, "missing": 0, "corrupt": 0, "incomplete": 0}
    by_block: dict[str, dict[str, int]] = {}
    for blk in BLOCK_ORDER:
        blk_runs = [r for r in runs if r["block"] == blk]
        if blk_runs:
            by_block[blk] = {
                "total": len(blk_runs),
                "complete": sum(1 for r in blk_runs if r["status"] == "complete"),
                "missing": sum(1 for r in blk_runs if r["status"] == "missing"),
                "corrupt": sum(1 for r in blk_runs if r["status"] == "corrupt"),
                "incomplete": sum(1 for r in blk_runs if r["status"] == "incomplete"),
            }

    for r in runs:
        counts[r["status"]] += 1

    all_catalog_filenames = {_manifest_filename_for_job(j) for j in job_map.values()}
    unexpected_files: list[dict[str, Any]] = []
    if mdir.is_dir():
        for p in sorted(mdir.glob("*.json")):
            if p.name in all_catalog_filenames or p.name in AUXILIARY_MANIFEST_FILES:
                continue
            unexpected_files.append(_audit_unexpected_file(p))

    present_non_corrupt = [r for r in runs if r["status"] in ("complete", "incomplete")]
    runs_with_missing_steps = [
        r["catalog_run_id"]
        for r in present_non_corrupt
        if (
            r["training_steps"]["is_short_of_target"]
            or (
                r["training_steps"]["sft_epochs_expected"] is not None
                and (r["training_steps"]["sft_epochs_logged"] or 0) < r["training_steps"]["sft_epochs_expected"]
            )
        )
    ]
    runs_with_missing_trajectory = [
        r["catalog_run_id"] for r in present_non_corrupt if r["trajectory"]["missing_eval_steps"]
    ]
    runs_with_protocol_drift = [
        r["catalog_run_id"] for r in present_non_corrupt if r["protocol_drift"]
    ]

    distinct_git_shas = sorted({r["git_sha"] for r in present_non_corrupt if r["git_sha"]})
    drift_counter: Counter[str] = Counter()
    for r in present_non_corrupt:
        for d in r["protocol_drift"]:
            drift_counter[str(d["code"])] += 1

    passed = (counts["missing"] == 0) and (counts["corrupt"] == 0) and (counts["incomplete"] == 0)
    strict_protocol_passed = (
        passed
        and not runs_with_missing_steps
        and not runs_with_missing_trajectory
        and not runs_with_protocol_drift
        and len(distinct_git_shas) <= 1
        and not unexpected_files
    )

    return {
        "manifest_dir": str(mdir),
        "selected_total": len(runs),
        "catalog_total": len(job_map),
        "counts": counts,
        "by_block": by_block,
        "runs": runs,
        "complete_run_ids": [r["catalog_run_id"] for r in runs if r["status"] == "complete"],
        "missing_run_ids": [r["catalog_run_id"] for r in runs if r["status"] == "missing"],
        "corrupt_run_ids": [r["catalog_run_id"] for r in runs if r["status"] == "corrupt"],
        "incomplete_run_ids": [r["catalog_run_id"] for r in runs if r["status"] == "incomplete"],
        "runs_with_missing_steps": runs_with_missing_steps,
        "runs_with_missing_trajectory": runs_with_missing_trajectory,
        "runs_with_protocol_drift": runs_with_protocol_drift,
        "protocol_drift_summary": {
            "distinct_git_shas": distinct_git_shas,
            "git_sha_heterogeneity": len(distinct_git_shas) > 1,
            "drift_code_counts": dict(sorted(drift_counter.items())),
        },
        "unexpected_files": unexpected_files,
        "passed": passed,
        "strict_protocol_passed": strict_protocol_passed,
    }


def format_report_text(report: dict[str, Any]) -> str:
    """Render a concise human-readable verification report."""
    c = report["counts"]
    lines: list[str] = [
        f"POPPER Offline Campaign Verification ({report['manifest_dir']})",
        (
            f"Summary: complete={c['complete']} incomplete={c['incomplete']} "
            f"corrupt={c['corrupt']} missing={c['missing']} / selected={report['selected_total']} "
            f"(catalog={report['catalog_total']})"
        ),
        "",
        "By Block:",
    ]
    for blk, bc in report["by_block"].items():
        lines.append(
            f"  {blk:8s} total={bc['total']:2d} complete={bc['complete']:2d} "
            f"incomplete={bc['incomplete']:2d} corrupt={bc['corrupt']:2d} missing={bc['missing']:2d}"
        )

    if report["corrupt_run_ids"]:
        lines.append("")
        lines.append(f"Corrupt / Identity Mismatch ({len(report['corrupt_run_ids'])}):")
        for r in report["runs"]:
            if r["status"] == "corrupt":
                reasons = "; ".join(f"{e['code']}: {e['detail']}" for e in r["errors"])
                lines.append(f"  - {r['catalog_run_id']} ({r['filename']}): {reasons}")

    if report["incomplete_run_ids"]:
        lines.append("")
        lines.append(f"Incomplete ({len(report['incomplete_run_ids'])}):")
        for r in report["runs"]:
            if r["status"] == "incomplete":
                reasons = "; ".join(f"{e['code']}: {e['detail']}" for e in r["errors"])
                lines.append(f"  - {r['catalog_run_id']} ({r['filename']}): {reasons}")

    if report["missing_run_ids"]:
        lines.append("")
        lines.append(f"Missing ({len(report['missing_run_ids'])}):")
        for rid in report["missing_run_ids"]:
            lines.append(f"  - {rid}")

    short_or_traj = [
        r
        for r in report["runs"]
        if r["status"] in ("complete", "incomplete")
        and (r["training_steps"]["is_short_of_target"] or r["trajectory"]["missing_eval_steps"])
    ]
    if short_or_traj:
        lines.append("")
        lines.append(f"Missing Training Steps / Trajectory ({len(short_or_traj)}):")
        for r in short_or_traj:
            ts = r["training_steps"]
            tr = r["trajectory"]
            lines.append(
                f"  - {r['catalog_run_id']} [{r['status']}]: "
                f"steps={ts['completed_steps']}/{ts['target_steps']} "
                f"traj_present={tr['present_steps']} traj_missing={tr['missing_eval_steps']}"
            )

    pds = report["protocol_drift_summary"]
    lines.append("")
    lines.append(
        f"Protocol Drift: runs={len(report['runs_with_protocol_drift'])}, "
        f"distinct_git_shas={len(pds['distinct_git_shas'])} ({pds['distinct_git_shas']})"
    )
    if pds["drift_code_counts"]:
        for code, count in pds["drift_code_counts"].items():
            lines.append(f"  - {code}: {count}")

    if report["unexpected_files"]:
        lines.append("")
        lines.append(f"Unexpected JSON Files ({len(report['unexpected_files'])}):")
        for uf in report["unexpected_files"]:
            lines.append(
                f"  - {uf['filename']} (run_id={uf['run_id']}, sha256_valid={uf['sha256_valid']}, "
                f"privacy_valid={uf['privacy_valid']})"
            )

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline read-only POPPER v2.1 campaign manifest verifier."
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=MANIFEST_DIR,
        help="Directory containing manifest JSON files (default: results/manifests).",
    )
    parser.add_argument(
        "--blocks",
        nargs="+",
        choices=list(BLOCK_ORDER),
        default=None,
        help="Optional subset of campaign blocks to verify.",
    )
    parser.add_argument(
        "--run-ids",
        nargs="+",
        default=None,
        help="Optional subset of catalog run_ids to verify.",
    )
    parser.add_argument(
        "--max-completion-tokens",
        type=int,
        default=512,
        help="Catalog max_completion_tokens expectation (default: 512).",
    )
    parser.add_argument(
        "--expected-git-sha",
        default=None,
        help="Optional expected git_sha to flag per-run git_sha_drift.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit structured JSON report to stdout.",
    )
    parser.add_argument(
        "--strict-protocol",
        action="store_true",
        help="Exit non-zero if any run has missing steps, missing trajectory, or protocol drift.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        report = verify_campaign(
            manifest_dir=args.manifest_dir,
            blocks=args.blocks,
            run_ids=args.run_ids,
            max_completion_tokens=args.max_completion_tokens,
            expected_git_sha=args.expected_git_sha,
        )
    except ValueError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2

    if args.emit_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_report_text(report))

    ok = report["strict_protocol_passed"] if args.strict_protocol else report["passed"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
