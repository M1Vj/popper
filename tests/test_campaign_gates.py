"""Cross-file campaign gates: pending OOD, Phase-0, GPU floor, atomic writes, retries, evidence protection."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import launch_campaign  # noqa: E402
import mega_burst  # noqa: E402
import verify_campaign  # noqa: E402
from popper.analysis import manifest as manifest_mod  # noqa: E402
from popper.analysis.manifest import write_verified_manifest  # noqa: E402
from test_verify_campaign import _build_valid_payload  # noqa: E402

JOB_MAP, _ = verify_campaign.build_campaign_catalog()
PENDING_OOD_RUNS = ["base_qwen15b", "b2_qwen15b_falsify_sft_s42", "b1_qwen15b_forward_only_s42"]
REMAINING_RL_RUNS = [
    "b1_qwen15b_forward_only_s42",
    "b1_qwen15b_popperian_dual_s42",
    "b1_qwen15b_syn_exec_s44",
    "b3_smollm3_falsify_only_s42",
    "b3_smollm3_nopo_s42",
    "b4_qwen3_4b_popperian_dual_s42",
]


def _write(tmp: Path, rid: str, **kw: Any) -> Path:
    path = tmp / mega_burst._manifest_filename_for_job(JOB_MAP[rid])
    write_verified_manifest(path, _build_valid_payload(JOB_MAP[rid], **kw))
    return path


@pytest.mark.parametrize("rid", PENDING_OOD_RUNS)
def test_pending_public_ood_rejected_by_verifier_and_scheduler(monkeypatch, tmp_path, rid):
    _write(tmp_path, rid, public_ood={"status": "pending"})
    rec = verify_campaign.verify_single_manifest(JOB_MAP[rid], tmp_path)
    assert rec["sha256_valid"] is True
    assert rec["status"] == "incomplete"
    assert any(e["code"] == "public_ood_pending" for e in rec["errors"])
    monkeypatch.setattr(mega_burst, "MANIFEST_DIR", tmp_path)
    assert mega_burst._is_manifest_complete(JOB_MAP[rid]) is False


@pytest.mark.parametrize("rid", PENDING_OOD_RUNS)
def test_finished_public_ood_still_accepted(monkeypatch, tmp_path, rid):
    _write(tmp_path, rid)
    monkeypatch.setattr(mega_burst, "MANIFEST_DIR", tmp_path)
    assert mega_burst._is_manifest_complete(JOB_MAP[rid]) is True


@pytest.mark.parametrize(
    "run_id,metric_patch,expected",
    [
        ("phase0_calibration_pilot", {}, True),
        ("phase0_calibration", {}, True),
        ("phase0_calibration_pilot", {"all_phase0_gates_passed": False}, False),
        ("phase0_calibration_pilot", {"blind_spec_gate_passed": "yes"}, False),
        ("phase0_calibration_pilot", {"truncation_gate_passed": None}, False),
        ("phase0_wrong", {}, False),
    ],
)
def test_scheduler_phase0_matches_verifier_gates_and_alias(monkeypatch, tmp_path, run_id, metric_patch, expected):
    job = JOB_MAP["phase0_calibration"]
    payload = _build_valid_payload(job, run_id_override=run_id)
    payload["metrics"].update(metric_patch)
    write_verified_manifest(tmp_path / "phase0_calibration.json", payload)
    monkeypatch.setattr(mega_burst, "MANIFEST_DIR", tmp_path)
    assert mega_burst._is_manifest_complete(job) is expected
    assert verify_campaign.verify_single_manifest(job, tmp_path)["accepted"] is expected


@pytest.mark.parametrize("rid", ["base_qwen15b", "b2_qwen15b_falsify_sft_s42"])
def test_scheduler_requires_non_empty_final_z3(monkeypatch, tmp_path, rid):
    payload = _build_valid_payload(JOB_MAP[rid])
    payload["metrics"]["final_z3"] = {}
    write_verified_manifest(tmp_path / f"{rid}.json", payload)
    monkeypatch.setattr(mega_burst, "MANIFEST_DIR", tmp_path)
    assert mega_burst._is_manifest_complete(JOB_MAP[rid]) is False


@pytest.mark.parametrize("gpu", ["T4", "L4", "A100"])
@pytest.mark.parametrize("pool", ["G4,A100,L4", "L4,A100", ""])
def test_remaining_100_step_rl_never_requests_l4(gpu, pool):
    pending = [JOB_MAP[r] for r in REMAINING_RL_RUNS]
    req_gpu, req_pool, _ = mega_burst._select_gpu_request(pending, gpu, pool)
    assert req_gpu not in ("T4", "L4")
    assert "L4" not in req_pool.upper().split(",")
    assert "T4" not in req_pool.upper().split(",")


def test_launch_campaign_dispatch_floor_for_100_step_rl():
    for job in JOB_MAP.values():
        if job["arm"] in launch_campaign.L4_SAFE_ARMS:
            continue
        assert int(job.get("steps", 100)) == 100
        assert launch_campaign._dispatch_gpu(job) not in ("T4", "L4"), job["run_id"]
    assert launch_campaign._dispatch_gpu(JOB_MAP["b2_qwen15b_spurious_s42"]) == "L4"


def test_verified_write_is_atomic_on_failure(monkeypatch, tmp_path):
    path = tmp_path / "base_qwen15b.json"
    payload = _build_valid_payload(JOB_MAP["base_qwen15b"])
    write_verified_manifest(path, payload)
    original = path.read_bytes()

    def _boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(manifest_mod.os, "replace", _boom)
    payload["cu_spent"] = 9.0
    with pytest.raises(OSError):
        write_verified_manifest(path, payload)
    assert path.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["base_qwen15b.json"]


def _fake_run_factory(tmp: Path, rid: str, writes: list[dict[str, Any] | None], calls: list[list[str]]):
    def _fake_run(cmd, **_kw):
        calls.append(list(cmd))
        spec = writes[min(len(calls), len(writes)) - 1]
        if spec is not None:
            _write(tmp, rid, **spec)
        return subprocess.CompletedProcess(cmd, 0, stdout=f"[popper] Starting run_id={rid}\n", stderr="")

    return _fake_run


def _patch_launcher(monkeypatch, tmp_path: Path) -> Path:
    mdir = tmp_path / "manifests"
    mdir.mkdir()
    monkeypatch.setattr(launch_campaign, "MANIFEST_DIR", mdir)
    monkeypatch.setattr(launch_campaign, "SUPERSEDED_DIR", tmp_path / "superseded")
    monkeypatch.setattr(launch_campaign, "_lookup_cu_spent", lambda *a, **k: None)
    monkeypatch.setattr(launch_campaign.time, "sleep", lambda *_: None)
    return mdir


def test_launcher_reruns_pending_manifest_and_reports_ok_only_when_accepted(monkeypatch, tmp_path):
    rid = "base_qwen15b"
    mdir = _patch_launcher(monkeypatch, tmp_path)
    _write(mdir, rid, public_ood={"status": "pending"})
    calls: list[list[str]] = []
    monkeypatch.setattr(launch_campaign.subprocess, "run", _fake_run_factory(mdir, rid, [{}], calls))
    assert launch_campaign._run_single_job(JOB_MAP[rid], "broker") == (rid, True, "ok")
    assert len(calls) == 1


def test_launcher_bounds_from_zero_retries_and_keeps_stronger_prior(monkeypatch, tmp_path):
    rid = "b1_qwen15b_popperian_dual_s42"
    mdir = _patch_launcher(monkeypatch, tmp_path)
    prior = _write(mdir, rid, completed_steps=75, traj_steps=[20, 40, 50, 75])
    prior_bytes = prior.read_bytes()
    weaker = {"completed_steps": 60, "traj_steps": [20, 40, 50, 60]}
    calls: list[list[str]] = []
    monkeypatch.setattr(launch_campaign.subprocess, "run", _fake_run_factory(mdir, rid, [weaker], calls))
    result = launch_campaign._run_single_job(JOB_MAP[rid], "broker", max_started_attempts=2)
    assert result == (rid, False, "from_zero_attempts_exhausted")
    assert len(calls) == 2
    assert prior.read_bytes() == prior_bytes
    assert len(list((tmp_path / "superseded").glob(f"*_{rid}.json"))) == 2
    assert all(c[c.index("--gpu") + 1] == "A100" for c in calls)


def test_launcher_keeps_stronger_new_evidence(monkeypatch, tmp_path):
    rid = "b1_qwen15b_popperian_dual_s42"
    mdir = _patch_launcher(monkeypatch, tmp_path)
    _write(mdir, rid, completed_steps=75, traj_steps=[20, 40, 50, 75])
    calls: list[list[str]] = []
    monkeypatch.setattr(launch_campaign.subprocess, "run", _fake_run_factory(mdir, rid, [{}], calls))
    assert launch_campaign._run_single_job(JOB_MAP[rid], "broker") == (rid, True, "ok")
    assert json.loads((mdir / f"{rid}.json").read_text())["completed_steps"] == 100
    assert not (tmp_path / "superseded").exists()


def _run_mega_burst(monkeypatch, tmp_path: Path, queue: list[str], broker_body: str) -> tuple[int, list[list[str]]]:
    mdir = tmp_path / "manifests"
    mdir.mkdir(exist_ok=True)
    log = tmp_path / "broker_calls.jsonl"
    broker = tmp_path / "fake_broker"
    broker.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        f"open({str(log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n{broker_body}\n",
        encoding="utf-8",
    )
    broker.chmod(0o755)
    monkeypatch.setattr(mega_burst, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(mega_burst, "MANIFEST_DIR", mdir)
    monkeypatch.setattr(launch_campaign, "SUPERSEDED_DIR", tmp_path / "superseded")
    monkeypatch.setattr(mega_burst, "_make_remote_burst_script", lambda *a, **k: "")
    monkeypatch.setattr(mega_burst, "_lookup_cu_spent", lambda *a, **k: None)
    monkeypatch.setattr(mega_burst.time, "sleep", lambda *_: None)
    monkeypatch.setattr(signal, "signal", lambda *a, **k: None)
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    for var in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(var, os.environ.get(var, str(tmp_path)))
    monkeypatch.setattr(
        sys,
        "argv",
        ["mega_burst", "--worker-name", "wT", "--lease-broker", str(broker), "--queue", *queue, "--max-rounds", "6"],
    )
    rc = mega_burst.main()
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return rc, calls


def test_mega_burst_bounds_from_zero_starts_and_never_leases_l4(monkeypatch, tmp_path):
    rid = "b1_qwen15b_forward_only_s42"
    rc, calls = _run_mega_burst(monkeypatch, tmp_path, [rid], f"print('[mega-burst] START #1 {rid} (arm=x)')")
    assert rc == 1
    assert len(calls) == 2
    for c in calls:
        assert c[c.index("--gpu") + 1] == "A100"
        assert "L4" not in c[c.index("--gpu-pool") + 1].split(",")


def test_mega_burst_halts_on_failed_phase0_gates(monkeypatch, tmp_path):
    mdir = tmp_path / "manifests"
    mdir.mkdir()
    payload = _build_valid_payload(JOB_MAP["phase0_calibration"], run_id_override="phase0_calibration_pilot")
    payload["metrics"]["all_phase0_gates_passed"] = False
    write_verified_manifest(mdir / "phase0_calibration.json", payload)
    rc, calls = _run_mega_burst(monkeypatch, tmp_path, ["phase0_calibration", "base_qwen15b"], "")
    assert rc == 4
    assert calls == []


def test_remote_burst_script_compiles_and_uses_shared_phase0_gate():
    src = mega_burst._make_remote_burst_script([JOB_MAP["phase0_calibration"], JOB_MAP["base_qwen15b"]])
    compile(src, "<burst>", "exec")
    assert "phase0_gate_failures(m)" in src
