"""Targeted positive, negative, CLI, and read-only on-disk tests for `scripts/verify_campaign.py`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import mega_burst  # noqa: E402
import verify_campaign  # noqa: E402
from popper.analysis.manifest import write_verified_manifest  # noqa: E402

LIVE_MANIFEST_DIR = REPO_ROOT / "results" / "manifests"


def _minimal_final_z3() -> dict[str, Any]:
    return {
        "z3_id_syn": {"n_samples": 32, "pass_at_k": {"1": 0.25, "32": 0.6}},
        "z3_ood_syn": {"n_samples": 32, "pass_at_k": {"1": 0.2, "32": 0.5}},
    }


def _minimal_public_ood() -> dict[str, Any]:
    return {
        "cruxeval_i": {"pass1": 0.4},
        "cruxeval_o": {"pass1": 0.4},
        "humaneval_plus": {"pass1": 0.5},
        "mbpp_plus": {"pass1": 0.5},
    }


def _build_valid_payload(
    job: dict[str, Any],
    *,
    run_id_override: str | None = None,
    git_sha: str = "a9ded24",
    cu_spent: float = 2.5,
    completed_steps: int | None = None,
    traj_steps: list[int] | None = None,
    eval_mode: str = "full200_n32",
    eval_shrunk: bool = False,
    public_ood: dict[str, Any] | None = None,
    sft_epochs: int = 3,
    extra_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    arm = str(job["arm"])
    rid = run_id_override if run_id_override is not None else str(job["run_id"])
    seed = int(job.get("seed", 20261204))

    if arm == "phase0_calibration":
        return {
            "run_id": rid,
            "git_sha": git_sha,
            "model_id": job["model_id"],
            "arm": arm,
            "seed": seed,
            "gpu_type": "Tesla T4",
            "cu_spent": cu_spent,
            "metrics": {
                "blind_spec_gate_passed": True,
                "z3_fallback_gate_passed": True,
                "truncation_rate_512": 0.01,
                "truncation_gate_passed": True,
                "smollm3_no_think_zero_drift_ok": True,
                "all_phase0_gates_passed": True,
            },
            "per_item_outcomes": {"blind_spec_hits": {"m0": 0}},
        }

    cfg = {k: v for k, v in job.items() if k != "gpu"}
    if extra_config:
        cfg.update(extra_config)

    if arm == "base_eval":
        steps_list = [0] if traj_steps is None else traj_steps
        return {
            "run_id": rid,
            "git_sha": git_sha,
            "model_id": job["model_id"],
            "arm": arm,
            "seed": seed,
            "gpu_type": "NVIDIA L4",
            "cu_spent": cu_spent,
            "config": cfg,
            "metrics": {
                "final_eval_mode": eval_mode,
                "final_eval_shrunk": eval_shrunk,
                "final_z3": _minimal_final_z3(),
                "public_ood": _minimal_public_ood() if public_ood is None else public_ood,
                "trajectory": {str(s): {"step": s} for s in steps_list},
            },
            "per_item_outcomes": {"z3_id_syn_counts": [1, 0]},
        }

    if arm == "falsify_sft":
        steps_list = [int(s) for s in job.get("eval_steps", [100])] if traj_steps is None else traj_steps
        return {
            "run_id": rid,
            "git_sha": git_sha,
            "model_id": job["model_id"],
            "arm": arm,
            "seed": seed,
            "gpu_type": "NVIDIA L4",
            "cu_spent": cu_spent,
            "config": cfg,
            "metrics": {
                "final_eval_mode": eval_mode,
                "final_eval_shrunk": eval_shrunk,
                "final_z3": _minimal_final_z3(),
                "public_ood": _minimal_public_ood() if public_ood is None else public_ood,
                "step_logs": [{"epoch": i + 1, "loss": 0.5} for i in range(sft_epochs)],
                "trajectory": {str(s): {"step": s} for s in steps_list},
            },
            "per_item_outcomes": {"z3_id_syn_counts": [1, 0]},
        }

    target_steps = int(job.get("steps", 100))
    done = target_steps if completed_steps is None else completed_steps
    steps_list = [int(s) for s in job.get("eval_steps", [target_steps])] if traj_steps is None else traj_steps
    pub = (_minimal_public_ood() if job.get("run_public_ood", False) else {}) if public_ood is None else public_ood
    payload: dict[str, Any] = {
        "run_id": rid,
        "git_sha": git_sha,
        "model_id": job["model_id"],
        "arm": arm,
        "env": str(job.get("env", "z3spec")),
        "epsilon_band": str(job.get("epsilon_band", "narrow")),
        "seed": seed,
        "completed_steps": done,
        "gpu_type": "NVIDIA A100-SXM4-40GB",
        "cu_spent": cu_spent,
        "config": cfg,
        "metrics": {
            "final_eval_mode": eval_mode,
            "final_eval_shrunk": eval_shrunk,
            "final_z3": _minimal_final_z3(),
            "public_ood": pub,
            "step_logs": [{"step": 10}, {"step": done}],
            "trajectory": {str(s): {"step": s} for s in steps_list},
        },
        "per_item_outcomes": {"z3_id_syn_counts": [1, 0]},
    }
    return payload


def _write_raw_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_with_sha(path: Path, payload: dict[str, Any]) -> str:
    """Write arbitrary dict with freshly computed canonical SHA-256 (bypasses validate_manifest for negative tests)."""
    copy_payload = dict(payload)
    copy_payload.pop("content_sha256", None)
    digest = verify_campaign.compute_canonical_sha256(copy_payload)
    copy_payload["content_sha256"] = digest
    _write_raw_json(path, copy_payload)
    return digest


# ---------------------------------------------------------------------------
# 1. Standalone / Offline Hygiene & Catalog Reuse
# ---------------------------------------------------------------------------


def test_zero_ml_imports_and_catalog_parity_with_mega_burst() -> None:
    """`verify_campaign` loads zero ML packages and reuses exact `mega_burst` 41-run catalog."""
    forbidden = ("torch", "transformers", "datasets", "peft", "accelerate", "bitsandbytes", "vllm")
    # The full test suite may already have imported ML modules during collection.
    subprocess.run(
        [sys.executable, "-B", "-c",
         f"import sys, verify_campaign; assert not set({forbidden!r}).intersection(sys.modules)"],
        cwd=_SCRIPTS_DIR, check=True,
    )

    job_map, rid_to_block = verify_campaign.build_campaign_catalog(max_completion_tokens=512)
    mb_map = mega_burst._build_full_job_map("offline", max_completion_tokens=512)
    assert len(job_map) == 41
    assert list(job_map.keys()) == list(mb_map.keys())
    assert set(rid_to_block.values()) == set(verify_campaign.BLOCK_ORDER)


# ---------------------------------------------------------------------------
# 2. Positive Tests (Synthetic Tiny Fixtures)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alias_id,expect_alias", [("phase0_calibration_pilot", True), ("phase0_calibration", False)])
def test_phase0_calibration_valid_alias_and_canonical_id(
    tmp_path: Path, alias_id: str, expect_alias: bool
) -> None:
    """Both `phase0_calibration_pilot` (valid alias) and `phase0_calibration` verify as complete."""
    job_map, _ = verify_campaign.build_campaign_catalog()
    job = job_map["phase0_calibration"]
    payload = _build_valid_payload(job, run_id_override=alias_id)
    write_verified_manifest(tmp_path / "phase0_calibration.json", payload)

    rec = verify_campaign.verify_single_manifest(job, tmp_path, block="phase0")
    assert rec["status"] == "complete"
    assert rec["accepted"] is True
    assert rec["run_id_alias_used"] is expect_alias
    assert rec["manifest_run_id"] == alias_id
    assert rec["sha256_valid"] is True
    assert rec["schema_valid"] is True
    assert rec["privacy_valid"] is True
    assert rec["identity_valid"] is True
    assert rec["step_policy_valid"] is True
    assert rec["errors"] == []


def test_positive_complete_across_arm_types_and_drift_without_relaxation(tmp_path: Path) -> None:
    """Base eval, SFT, spurious, 1.5B Full-FT (>=80), and 3B LoRA (>=65 + ckpt@50) verify cleanly."""
    job_map, _ = verify_campaign.build_campaign_catalog()
    selected = [
        "phase0_calibration",
        "base_qwen15b",
        "b2_qwen15b_falsify_sft_s42",
        "b2_qwen15b_spurious_s42",
        "b1_qwen15b_forward_only_s42",
        "b1_qwen15b_nopo_s42",
        "b3_smollm3_popperian_dual_s42",
    ]
    write_verified_manifest(
        tmp_path / "phase0_calibration.json",
        _build_valid_payload(job_map["phase0_calibration"], run_id_override="phase0_calibration_pilot"),
    )
    write_verified_manifest(tmp_path / "base_qwen15b.json", _build_valid_payload(job_map["base_qwen15b"]))
    write_verified_manifest(
        tmp_path / "b2_qwen15b_falsify_sft_s42.json",
        _build_valid_payload(job_map["b2_qwen15b_falsify_sft_s42"]),
    )
    write_verified_manifest(
        tmp_path / "b2_qwen15b_spurious_s42.json",
        _build_valid_payload(job_map["b2_qwen15b_spurious_s42"], completed_steps=60),
    )
    # Full 100-step clean run
    write_verified_manifest(
        tmp_path / "b1_qwen15b_forward_only_s42.json",
        _build_valid_payload(job_map["b1_qwen15b_forward_only_s42"], completed_steps=100),
    )
    # Accepted 80-step run (passes >=80 policy, but MUST report missing steps & trajectory)
    write_verified_manifest(
        tmp_path / "b1_qwen15b_nopo_s42.json",
        _build_valid_payload(
            job_map["b1_qwen15b_nopo_s42"],
            completed_steps=80,
            traj_steps=[20, 40, 50, 75, 80],
        ),
    )
    # Accepted 65-step 3B LoRA run with ckpt@50 (passes >=65 + traj@50, MUST report shortfall)
    write_verified_manifest(
        tmp_path / "b3_smollm3_popperian_dual_s42.json",
        _build_valid_payload(
            job_map["b3_smollm3_popperian_dual_s42"],
            completed_steps=65,
            traj_steps=[50, 65],
        ),
    )

    report = verify_campaign.verify_campaign(tmp_path, run_ids=selected)
    assert report["passed"] is True
    assert report["strict_protocol_passed"] is False
    assert report["counts"] == {"complete": 7, "missing": 0, "corrupt": 0, "incomplete": 0}
    assert set(report["runs_with_missing_steps"]) == {"b1_qwen15b_nopo_s42", "b3_smollm3_popperian_dual_s42"}
    assert set(report["runs_with_missing_trajectory"]) == {"b1_qwen15b_nopo_s42", "b3_smollm3_popperian_dual_s42"}

    by_id = {r["catalog_run_id"]: r for r in report["runs"]}
    assert by_id["b1_qwen15b_nopo_s42"]["training_steps"]["missing_steps"] == 20
    assert by_id["b1_qwen15b_nopo_s42"]["trajectory"]["missing_eval_steps"] == [100]
    assert by_id["b3_smollm3_popperian_dual_s42"]["training_steps"]["missing_steps"] == 35
    assert by_id["b3_smollm3_popperian_dual_s42"]["trajectory"]["missing_eval_steps"] == [100]


# ---------------------------------------------------------------------------
# 3. Negative Tests: Missing, Corrupt/Tampered SHA, Privacy, Identity Mismatch
# ---------------------------------------------------------------------------


def test_missing_file_classified_as_missing(tmp_path: Path) -> None:
    """Absent manifest file is cleanly classified as `missing` (not corrupt/incomplete)."""
    job_map, _ = verify_campaign.build_campaign_catalog()
    rec = verify_campaign.verify_single_manifest(job_map["base_qwen15b"], tmp_path, block="base")
    assert rec["status"] == "missing"
    assert rec["accepted"] is False
    assert rec["sha256_valid"] is None
    assert rec["errors"] == []


def test_altered_sha_and_missing_sha_fail_closed_as_corrupt(tmp_path: Path) -> None:
    """Altered payload, altered SHA, missing SHA, and malformed SHA all fail closed as `corrupt`."""
    job_map, _ = verify_campaign.build_campaign_catalog()
    job = job_map["b1_qwen15b_forward_only_s42"]
    path = tmp_path / "b1_qwen15b_forward_only_s42.json"

    # 1. Tamper nested metric after valid write
    write_verified_manifest(path, _build_valid_payload(job))
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["metrics"]["final_z3"]["z3_ood_syn"]["pass_at_k"]["32"] = 0.99
    _write_raw_json(path, tampered)
    rec_tampered = verify_campaign.verify_single_manifest(job, tmp_path, block="block1")
    assert rec_tampered["status"] == "corrupt"
    assert rec_tampered["sha256_valid"] is False
    assert any(e["code"] == "sha256_mismatch" for e in rec_tampered["errors"])

    # 2. Alter content_sha256 hex digest directly
    write_verified_manifest(path, _build_valid_payload(job))
    altered_sha = json.loads(path.read_text(encoding="utf-8"))
    altered_sha["content_sha256"] = ("0" if altered_sha["content_sha256"][0] != "0" else "1") + altered_sha["content_sha256"][1:]
    _write_raw_json(path, altered_sha)
    rec_alt = verify_campaign.verify_single_manifest(job, tmp_path, block="block1")
    assert rec_alt["status"] == "corrupt"
    assert rec_alt["sha256_valid"] is False
    assert any(e["code"] == "sha256_mismatch" for e in rec_alt["errors"])

    # 3. Missing content_sha256
    no_sha = _build_valid_payload(job)
    _write_raw_json(path, no_sha)
    rec_no_sha = verify_campaign.verify_single_manifest(job, tmp_path, block="block1")
    assert rec_no_sha["status"] == "corrupt"
    assert rec_no_sha["sha256_valid"] is False
    assert any(e["code"] == "missing_content_sha256" for e in rec_no_sha["errors"])

    # 4. Malformed content_sha256
    bad_sha = _build_valid_payload(job)
    bad_sha["content_sha256"] = "not_a_valid_sha256"
    _write_raw_json(path, bad_sha)
    rec_bad = verify_campaign.verify_single_manifest(job, tmp_path, block="block1")
    assert rec_bad["status"] == "corrupt"
    assert rec_bad["sha256_valid"] is False
    assert any(e["code"] == "malformed_content_sha256" for e in rec_bad["errors"])


def test_corrupt_json_schema_types_and_privacy_violations(tmp_path: Path) -> None:
    """Invalid JSON, non-object JSON, missing required key, bool seed, and privacy leaks -> `corrupt`."""
    job_map, _ = verify_campaign.build_campaign_catalog()
    job = job_map["base_qwen15b"]
    path = tmp_path / "base_qwen15b.json"

    # Invalid JSON
    path.write_text("{broken json", encoding="utf-8")
    rec = verify_campaign.verify_single_manifest(job, tmp_path, block="base")
    assert rec["status"] == "corrupt"
    assert any(e["code"] == "invalid_json" for e in rec["errors"])

    # Non-object JSON
    path.write_text("[]\n", encoding="utf-8")
    rec_arr = verify_campaign.verify_single_manifest(job, tmp_path, block="base")
    assert rec_arr["status"] == "corrupt"
    assert any(e["code"] == "non_object_json" for e in rec_arr["errors"])

    # Missing required key
    missing_key = _build_valid_payload(job)
    del missing_key["gpu_type"]
    _write_with_sha(path, missing_key)
    rec_schema = verify_campaign.verify_single_manifest(job, tmp_path, block="base")
    assert rec_schema["status"] == "corrupt"
    assert rec_schema["schema_valid"] is False
    assert any(e["code"] == "schema_validation_failed" for e in rec_schema["errors"])

    # Boolean pretending to be int seed
    bool_seed = _build_valid_payload(job)
    bool_seed["seed"] = True
    _write_with_sha(path, bool_seed)
    rec_bool = verify_campaign.verify_single_manifest(job, tmp_path, block="base")
    assert rec_bool["status"] == "corrupt"
    assert rec_bool["schema_valid"] is False

    # Synthetic privacy violation (dynamically constructed so test source stays PII-free)
    leak_payload = _build_valid_payload(job)
    leak_payload["metrics"]["note"] = "contact " + "owner" + "@" + "gmail.com"
    _write_with_sha(path, leak_payload)
    rec_priv = verify_campaign.verify_single_manifest(job, tmp_path, block="base")
    assert rec_priv["status"] == "corrupt"
    assert rec_priv["privacy_valid"] is False
    assert any(e["code"] == "privacy_violation" for e in rec_priv["errors"])


def test_identity_mismatches_including_invalid_phase0_alias_usage(tmp_path: Path) -> None:
    """Wrong run_id, arm, model_id, seed, env, epsilon_band, or misused phase0 alias -> `corrupt`."""
    job_map, _ = verify_campaign.build_campaign_catalog()

    # 1. Invalid run_id inside phase0_calibration.json
    p0_job = job_map["phase0_calibration"]
    p0_path = tmp_path / "phase0_calibration.json"
    write_verified_manifest(p0_path, _build_valid_payload(p0_job, run_id_override="phase0_wrong"))
    rec_p0 = verify_campaign.verify_single_manifest(p0_job, tmp_path, block="phase0")
    assert rec_p0["status"] == "corrupt"
    assert rec_p0["identity_valid"] is False
    assert any(e["code"] == "identity_mismatch" for e in rec_p0["errors"])

    # 2. Valid phase0 alias illegally placed in a non-phase0 manifest
    base_job = job_map["base_qwen15b"]
    base_path = tmp_path / "base_qwen15b.json"
    write_verified_manifest(base_path, _build_valid_payload(base_job, run_id_override="phase0_calibration_pilot"))
    rec_alias_abuse = verify_campaign.verify_single_manifest(base_job, tmp_path, block="base")
    assert rec_alias_abuse["status"] == "corrupt"
    assert rec_alias_abuse["identity_valid"] is False

    # 3. Wrong seed / arm / model_id on RL job
    rl_job = job_map["b1_qwen15b_forward_only_s42"]
    rl_path = tmp_path / "b1_qwen15b_forward_only_s42.json"
    bad_seed = _build_valid_payload(rl_job)
    bad_seed["seed"] = 43
    write_verified_manifest(rl_path, bad_seed)
    rec_seed = verify_campaign.verify_single_manifest(rl_job, tmp_path, block="block1")
    assert rec_seed["status"] == "corrupt"
    assert rec_seed["identity_valid"] is False

    # 4. Wrong env on PyRefute job
    pr_job = job_map["b2_qwen15b_pyrefute_dual_s42"]
    pr_path = tmp_path / "b2_qwen15b_pyrefute_dual_s42.json"
    bad_env = _build_valid_payload(pr_job)
    bad_env["env"] = "z3spec"
    write_verified_manifest(pr_path, bad_env)
    rec_env = verify_campaign.verify_single_manifest(pr_job, tmp_path, block="block2")
    assert rec_env["status"] == "corrupt"
    assert rec_env["identity_valid"] is False

    # 5. Wrong epsilon_band on coarse falsify job
    eps_job = job_map["b2_qwen15b_falsify_coarse_s42"]
    eps_path = tmp_path / "b2_qwen15b_falsify_coarse_s42.json"
    bad_eps = _build_valid_payload(eps_job)
    bad_eps["epsilon_band"] = "narrow"
    write_verified_manifest(eps_path, bad_eps)
    rec_eps = verify_campaign.verify_single_manifest(eps_job, tmp_path, block="block2")
    assert rec_eps["status"] == "corrupt"
    assert rec_eps["identity_valid"] is False


# ---------------------------------------------------------------------------
# 4. Fail-Closed `completed_steps` & Step/Trajectory/Gate Policy Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "run_id",
    [
        "b1_qwen15b_forward_only_s42",
        "b2_qwen15b_spurious_s42",
        "b3_smollm3_popperian_dual_s42",
    ],
)
def test_missing_completed_steps_fails_closed_on_all_rl_arms(tmp_path: Path, run_id: str) -> None:
    """Missing `completed_steps` MUST fail closed (`incomplete`), never default to target steps."""
    job_map, rid_to_block = verify_campaign.build_campaign_catalog()
    job = job_map[run_id]
    path = tmp_path / f"{run_id}.json"

    # Case A: key omitted entirely (even with full trajectory & final_z3 & valid SHA)
    payload = _build_valid_payload(job)
    del payload["completed_steps"]
    write_verified_manifest(path, payload)
    rec = verify_campaign.verify_single_manifest(job, tmp_path, block=rid_to_block[run_id])
    assert rec["status"] == "incomplete"
    assert rec["accepted"] is False
    assert rec["step_policy_valid"] is False
    assert rec["training_steps"]["completed_steps"] is None
    assert rec["training_steps"]["is_short_of_target"] is True
    assert any(e["code"] == "missing_completed_steps" for e in rec["errors"])

    # Case B: completed_steps is None
    payload_none = _build_valid_payload(job)
    payload_none["completed_steps"] = None
    write_verified_manifest(path, payload_none)
    rec_none = verify_campaign.verify_single_manifest(job, tmp_path, block=rid_to_block[run_id])
    assert rec_none["status"] == "incomplete"
    assert rec_none["accepted"] is False
    assert any(e["code"] == "missing_completed_steps" for e in rec_none["errors"])

    # Case C: completed_steps is bool / negative / string -> corrupt
    for bad_val in (True, -5, "100"):
        payload_bad = _build_valid_payload(job)
        payload_bad["completed_steps"] = bad_val
        write_verified_manifest(path, payload_bad)
        rec_bad = verify_campaign.verify_single_manifest(job, tmp_path, block=rid_to_block[run_id])
        assert rec_bad["status"] == "corrupt"
        assert any(e["code"] == "invalid_completed_steps" for e in rec_bad["errors"])


def test_incomplete_step_trajectory_and_gate_policies_not_relaxed(tmp_path: Path) -> None:
    """Step thresholds, large-LoRA ckpt@50 rule, Phase-0 gates, and SFT logs are enforced strictly."""
    job_map, _ = verify_campaign.build_campaign_catalog()

    # 1. 1.5B Full-FT with 79/100 steps (< 80) -> incomplete
    j_b1 = job_map["b1_qwen15b_popperian_dual_s42"]
    write_verified_manifest(
        tmp_path / "b1_qwen15b_popperian_dual_s42.json",
        _build_valid_payload(j_b1, completed_steps=79, traj_steps=[20, 40, 50, 75]),
    )
    r_b1 = verify_campaign.verify_single_manifest(j_b1, tmp_path, block="block1")
    assert r_b1["status"] == "incomplete"
    assert any(e["code"] == "insufficient_completed_steps" for e in r_b1["errors"])

    # 2. Final-only LoRA arms require all steps and the scheduled endpoint.
    j_b3 = job_map["b3_smollm3_falsify_only_s42"]
    write_verified_manifest(
        tmp_path / "b3_smollm3_falsify_only_s42.json",
        _build_valid_payload(j_b3, completed_steps=72, traj_steps=[72]),
    )
    r_b3 = verify_campaign.verify_single_manifest(j_b3, tmp_path, block="block3")
    assert r_b3["status"] == "incomplete"
    assert r_b3["accepted"] is False
    assert any(e["code"] == "missing_required_trajectory_step_100" for e in r_b3["errors"])
    drift_codes = {d["code"] for d in r_b3["protocol_drift"]}
    write_verified_manifest(tmp_path / "b3_smollm3_falsify_only_s42.json", _build_valid_payload(j_b3))
    assert verify_campaign.verify_single_manifest(j_b3, tmp_path)["accepted"]
    assert "short_training_steps" in drift_codes
    assert "missing_trajectory_steps" in drift_codes

    # 3. Spurious reward with 29/60 (< 30) -> incomplete
    j_sp = job_map["b2_qwen15b_spurious_s42"]
    write_verified_manifest(
        tmp_path / "b2_qwen15b_spurious_s42.json",
        _build_valid_payload(j_sp, completed_steps=29, traj_steps=[29]),
    )
    r_sp = verify_campaign.verify_single_manifest(j_sp, tmp_path, block="block2")
    assert r_sp["status"] == "incomplete"
    assert any(e["code"] == "insufficient_completed_steps" for e in r_sp["errors"])

    # 4. Phase-0 failing blind-spec gate -> incomplete
    j_p0 = job_map["phase0_calibration"]
    p0_bad = _build_valid_payload(j_p0, run_id_override="phase0_calibration_pilot")
    p0_bad["metrics"]["blind_spec_gate_passed"] = False
    p0_bad["metrics"]["all_phase0_gates_passed"] = False
    write_verified_manifest(tmp_path / "phase0_calibration.json", p0_bad)
    r_p0 = verify_campaign.verify_single_manifest(j_p0, tmp_path, block="phase0")
    assert r_p0["status"] == "incomplete"
    assert any(e["code"] == "phase0_gates_failed" for e in r_p0["errors"])

    # 5. SFT with 0 step_logs -> incomplete
    j_sft = job_map["b2_qwen15b_falsify_sft_s42"]
    write_verified_manifest(
        tmp_path / "b2_qwen15b_falsify_sft_s42.json",
        _build_valid_payload(j_sft, sft_epochs=0),
    )
    r_sft = verify_campaign.verify_single_manifest(j_sft, tmp_path, block="block2")
    assert r_sft["status"] == "incomplete"
    assert any(e["code"] == "missing_sft_step_logs" for e in r_sft["errors"])


# ---------------------------------------------------------------------------
# 5. Protocol Drift, Unexpected Files & CLI Entrypoint Tests
# ---------------------------------------------------------------------------


def test_protocol_drift_detection_and_auxiliary_vs_unexpected_files(tmp_path: Path) -> None:
    """Config drift, shrunk eval, public_ood wall-guard, git_sha drift, zero CU, and unexpected files."""
    job_map, _ = verify_campaign.build_campaign_catalog()
    job = job_map["b1_qwen15b_forward_only_s42"]
    payload = _build_valid_payload(
        job,
        git_sha="old1234",
        cu_spent=0.0,
        completed_steps=85,
        traj_steps=[20, 40, 50, 85],
        eval_mode="mid60_n32",
        eval_shrunk=True,
        public_ood={"skipped_by_wall_guard": True, "remaining_sec": 45.0},
        extra_config={"lr": 1e-5, "max_completion_tokens": 384},
    )
    write_verified_manifest(tmp_path / "b1_qwen15b_forward_only_s42.json", payload)

    # Auxiliary files should be ignored; unknown files should be audited under unexpected_files
    _write_raw_json(tmp_path / "aggregated_summary.json", {"meta": True})
    _write_raw_json(tmp_path / "pyrefute_600.json", {"tasks": []})
    _write_raw_json(tmp_path / "rogue_extra.json", {"run_id": "rogue"})

    report = verify_campaign.verify_campaign(
        tmp_path,
        run_ids=["b1_qwen15b_forward_only_s42"],
        expected_git_sha="a9ded24",
    )
    assert report["passed"] is True
    assert report["strict_protocol_passed"] is False
    run_rec = report["runs"][0]
    drift_codes = {d["code"] for d in run_rec["protocol_drift"]}
    assert {
        "short_training_steps",
        "missing_trajectory_steps",
        "config_drift",
        "eval_mode_shrunk",
        "public_ood_skipped",
        "unbackfilled_cu_spent",
        "git_sha_drift",
    }.issubset(drift_codes)
    assert [u["filename"] for u in report["unexpected_files"]] == ["rogue_extra.json"]


def test_cli_json_text_strict_protocol_and_bad_args(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI returns 0 on complete clean subset, 1 on drift under --strict-protocol or failures, 2 on bad args."""
    job_map, _ = verify_campaign.build_campaign_catalog()
    job = job_map["b1_qwen15b_forward_only_s42"]
    write_verified_manifest(tmp_path / "b1_qwen15b_forward_only_s42.json", _build_valid_payload(job))

    # Clean complete run -> exit 0 in both normal and strict mode
    rc_ok = verify_campaign.main(
        ["--manifest-dir", str(tmp_path), "--run-ids", "b1_qwen15b_forward_only_s42", "--json", "--strict-protocol"]
    )
    assert rc_ok == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["passed"] is True
    assert parsed["strict_protocol_passed"] is True

    # Introduce shrunk eval drift -> exit 0 normally, exit 1 under --strict-protocol
    write_verified_manifest(
        tmp_path / "b1_qwen15b_forward_only_s42.json",
        _build_valid_payload(job, eval_mode="mid60_n32", eval_shrunk=True),
    )
    rc_norm = verify_campaign.main(
        ["--manifest-dir", str(tmp_path), "--run-ids", "b1_qwen15b_forward_only_s42"]
    )
    assert rc_norm == 0
    text_out = capsys.readouterr().out
    assert "POPPER Offline Campaign Verification" in text_out
    assert "eval_mode_shrunk: 1" in text_out

    rc_strict = verify_campaign.main(
        ["--manifest-dir", str(tmp_path), "--run-ids", "b1_qwen15b_forward_only_s42", "--strict-protocol"]
    )
    assert rc_strict == 1
    capsys.readouterr()

    # Unknown run_id -> exit 2
    rc_bad = verify_campaign.main(["--manifest-dir", str(tmp_path), "--run-ids", "does_not_exist"])
    assert rc_bad == 2
    assert "Unknown run_id" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 6. Read-Only Validation of Current On-Disk Campaign Data
# ---------------------------------------------------------------------------


def test_live_on_disk_manifests_read_only_validation() -> None:
    """Validate current `results/manifests` read-only without mutating any file or relaxing acceptance."""
    if not LIVE_MANIFEST_DIR.is_dir():
        pytest.skip("results/manifests directory not present in checkout")

    before_snapshot = {
        p.name: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(LIVE_MANIFEST_DIR.glob("*.json"))
    }
    report = verify_campaign.verify_campaign(LIVE_MANIFEST_DIR)

    assert report["catalog_total"] == 41
    assert report["selected_total"] == 41
    assert sum(report["counts"].values()) == 41
    assert report["counts"]["corrupt"] == 0, f"Corrupt manifests found: {report['corrupt_run_ids']}"

    by_id = {r["catalog_run_id"]: r for r in report["runs"]}

    # Verify phase0 alias handling on real on-disk manifest if present
    if "phase0_calibration.json" in before_snapshot:
        p0 = by_id["phase0_calibration"]
        assert p0["status"] == "complete"
        assert p0["manifest_run_id"] == "phase0_calibration_pilot"
        assert p0["run_id_alias_used"] is True
        assert p0["sha256_valid"] is True

    # Every run marked complete MUST pass all integrity, schema, privacy, identity, and step gates
    for r in report["runs"]:
        if r["status"] == "complete":
            assert r["accepted"] is True
            assert r["sha256_valid"] is True
            assert r["schema_valid"] is True
            assert r["privacy_valid"] is True
            assert r["identity_valid"] is True
            assert r["step_policy_valid"] is True

    # Verify read-only behavior: no pre-existing file was modified by verify_campaign
    for name, (size_before, mtime_before) in before_snapshot.items():
        p = LIVE_MANIFEST_DIR / name
        assert (p.stat().st_size, p.stat().st_mtime_ns) == (size_before, mtime_before)
