"""Regression checks for the GPU scheduler's skip decision."""

import importlib
from pathlib import Path

import pytest

from popper.analysis.manifest import write_verified_manifest


@pytest.mark.parametrize(
    "run_id,done,checkpoints,expected",
    [
        ("b3_smollm3_nopo_s42", 100, [100], True),
        ("b3_smollm3_falsify_only_s42", 72, [72], False),
        ("b3_smollm3_syn_exec_s42", 100, [], False),
        ("b3_smollm3_forward_only_s43", 100, [100], False),
        ("b3_smollm3_forward_only_s43", 95, [50, 95], True),
        ("b1_qwen15b_forward_only_s42", None, [], False),
        ("b1_qwen15b_forward_only_s42", 75, [20, 40, 50, 75], False),
        ("b1_qwen15b_forward_only_s42", 100, [20, 40, 50, 75, 100], True),
    ],
)
def test_scheduler_requires_recorded_progress(
    monkeypatch, tmp_path, run_id, done, checkpoints, expected
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    burst = importlib.import_module("mega_burst")
    monkeypatch.setattr(burst, "MANIFEST_DIR", tmp_path)
    job = burst._build_full_job_map("fixture")[run_id]
    payload = {
        "run_id": run_id,
        "git_sha": "fixture",
        "model_id": job["model_id"],
        "arm": job["arm"],
        "seed": job["seed"],
        "gpu_type": "fixture",
        "cu_spent": 1.0,
        "env": job.get("env", "z3spec"),
        "epsilon_band": job.get("epsilon_band", "narrow"),
        "metrics": {
            "final_z3": {"evaluated": True},
            "public_ood": {"cruxeval_i": {"pass1": 0.1}},
            "trajectory": {str(step): {"step": step} for step in checkpoints},
        },
        "per_item_outcomes": {},
    }
    if done is not None:
        payload["completed_steps"] = done
    write_verified_manifest(tmp_path / f"{run_id}.json", payload)
    assert burst._is_manifest_complete(job) is expected
