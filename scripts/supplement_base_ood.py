#!/usr/bin/env python3
"""Colab-only non-destructive supplement script for base_eval manifests (e.g. base_qwen15b).

Intended to be executed remotely on a Colab GPU via `colab_lease.py` (NEVER run ML inference locally!).

What it does:
1. Loads an existing verified base manifest (default: `results/manifests/base_qwen15b.json`).
2. Detects ONLY missing or wall-guard-skipped fields:
   - `metrics.final_z3.z3_id_ref_coarse`
   - `metrics.final_z3.z3_id_ref_ultra_thin`
   - `metrics.final_z3.z3_id_joint_exec_acc` / `z3_id_joint_exec_hits`
   - `metrics.public_ood` (`cruxeval_i`, `cruxeval_o`, `humaneval_plus`, `mbpp_plus`, `pyrefute_test_syn`)
3. Evaluates ONLY the missing fields on the manifest's `model_id` (e.g. `Qwen/Qwen2.5-Coder-1.5B-Instruct`),
   auto-selecting `full200` vs `strat100` for Z3 extra bands / joint exec based on GPU VRAM & wall guard.
4. Merges the new fields non-destructively into the existing manifest while asserting VERBATIM
   preservation of existing `z3_id_syn`, `z3_ood_syn`, and `z3_id_ref_narrow` results, and writes
   back atomically with a fresh canonical `content_sha256` via `write_verified_manifest`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence


def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve().parent.parent
    if (here / "src" / "popper").is_dir():
        return here
    colab_root = Path("/content/popper")
    if (colab_root / "src" / "popper").is_dir():
        return colab_root
    return here


REPO_ROOT = _resolve_repo_root()
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from popper.analysis.manifest import validate_manifest, write_verified_manifest  # noqa: E402

MANIFEST_DIR = REPO_ROOT / "results" / "manifests"
REQUIRED_PUBLIC_OOD_KEYS = (
    "cruxeval_i",
    "cruxeval_o",
    "humaneval_plus",
    "mbpp_plus",
    "pyrefute_test_syn",
)


def _verify_sha256(payload: dict[str, Any]) -> tuple[bool, str | None, str]:
    copy_payload = dict(payload)
    claimed = copy_payload.pop("content_sha256", None)
    canonical = json.dumps(copy_payload, indent=2, sort_keys=True) + "\n"
    computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return (isinstance(claimed, str) and claimed == computed), claimed, computed


def _detect_missing_fields(manifest: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """Identify which supplement fields are missing or wall-guard-skipped in `manifest`."""
    metrics = manifest.get("metrics", {}) or {}
    final_z3 = metrics.get("final_z3", {}) or {}
    pub_ood = metrics.get("public_ood", {})
    if not isinstance(pub_ood, dict):
        pub_ood = {}

    need_coarse = force or not (
        isinstance(final_z3.get("z3_id_ref_coarse"), dict)
        and bool(final_z3["z3_id_ref_coarse"].get("counts_correct"))
    )
    need_ultra = force or not (
        isinstance(final_z3.get("z3_id_ref_ultra_thin"), dict)
        and bool(final_z3["z3_id_ref_ultra_thin"].get("counts_correct"))
    )
    need_joint_exec = force or not (
        final_z3.get("z3_id_joint_exec_acc") is not None
        and isinstance(final_z3.get("z3_id_joint_exec_hits"), list)
        and len(final_z3["z3_id_joint_exec_hits"]) > 0
    )

    missing_pub: list[str] = []
    for k in REQUIRED_PUBLIC_OOD_KEYS:
        sec = pub_ood.get(k)
        if force or not isinstance(sec, dict):
            missing_pub.append(k)
            continue
        if k in ("cruxeval_i", "cruxeval_o"):
            if "acc" not in sec or not isinstance(sec.get("hits"), list) or not sec["hits"]:
                missing_pub.append(k)
        else:
            if not isinstance(sec.get("pass_at_k"), dict) or not sec.get("counts_correct"):
                missing_pub.append(k)

    return {
        "z3_id_ref_coarse": need_coarse,
        "z3_id_ref_ultra_thin": need_ultra,
        "z3_joint_exec": need_joint_exec,
        "public_ood_missing_keys": missing_pub,
        "needs_any": bool(need_coarse or need_ultra or need_joint_exec or missing_pub),
    }


def _assert_verbatim_core_preserved(before: dict[str, Any], after: dict[str, Any]) -> None:
    """Guarantee existing core Z3Spec full200_n32 synthesis & narrow refutation fields are untouched."""
    b_fz3 = (before.get("metrics") or {}).get("final_z3") or {}
    a_fz3 = (after.get("metrics") or {}).get("final_z3") or {}
    for sec in ("z3_id_syn", "z3_ood_syn", "z3_id_ref_narrow"):
        if sec in b_fz3 and a_fz3.get(sec) != b_fz3[sec]:
            raise RuntimeError(f"Non-destructive invariant violated: metrics.final_z3.{sec} was modified!")

    b_pio = before.get("per_item_outcomes") or {}
    a_pio = after.get("per_item_outcomes") or {}
    for k in ("z3_id_syn_counts", "z3_ood_syn_counts", "z3_id_ref_narrow_counts"):
        if k in b_pio and a_pio.get(k) != b_pio[k]:
            raise RuntimeError(f"Non-destructive invariant violated: per_item_outcomes.{k} was modified!")

    for top_k in ("run_id", "model_id", "arm", "seed"):
        if before.get(top_k) != after.get(top_k):
            raise RuntimeError(f"Non-destructive invariant violated: top-level key '{top_k}' was modified!")


def _ensure_colab_deps() -> None:
    need = []
    for pkg, mod in (
        ("z3-solver", "z3"),
        ("hypothesis", "hypothesis"),
        ("datasets", "datasets"),
        ("accelerate", "accelerate"),
        ("pyyaml", "yaml"),
    ):
        try:
            __import__(mod)
        except ImportError:
            need.append(pkg)
    if need:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])


def _load_z3spec_id_and_mutants() -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    """Load precomputed Z3Spec-1000 `id_test` specs and narrow/coarse/ultra_thin mutants (<0.1s)."""
    from popper.envs.mutants import MutantItem, generate_mutants_for_split
    from popper.envs.z3spec import SpecItem, generate_z3spec_splits

    z3_bundle_path = REPO_ROOT / "src" / "popper" / "data" / "z3spec_1000.json"
    if z3_bundle_path.is_file():
        bundle = json.loads(z3_bundle_path.read_text(encoding="utf-8"))
        id_specs = [SpecItem.from_dict(x) for x in bundle["splits"]["id_test"]]
        mut_narrow = [MutantItem.from_dict(x) for x in bundle["mutants_id_test"]["narrow"]]
        mut_coarse = [MutantItem.from_dict(x) for x in bundle["mutants_id_test"]["coarse"]]
        mut_ultra = [MutantItem.from_dict(x) for x in bundle["mutants_id_test"]["ultra_thin"]]
        return id_specs, mut_narrow, mut_coarse, mut_ultra

    splits = generate_z3spec_splits(seed=20261204, n_train=800, n_id_test=200, n_ood_test=200)
    id_specs = splits["id_test"]
    mut_narrow = generate_mutants_for_split(id_specs, band="narrow", seed=101)
    mut_coarse = generate_mutants_for_split(id_specs, band="coarse", seed=202)
    mut_ultra = generate_mutants_for_split(id_specs, band="ultra_thin", seed=303)
    return id_specs, mut_narrow, mut_coarse, mut_ultra


def _sync_trajectory_step0(manifest: dict[str, Any], final_z3: dict[str, Any]) -> None:
    """Mirror supplemented Z3 fields into `metrics.trajectory['0']` if step-0 entry exists."""
    traj = (manifest.get("metrics") or {}).get("trajectory")
    if not isinstance(traj, dict) or "0" not in traj or not isinstance(traj["0"], dict):
        return
    t0 = traj["0"]
    for key in (
        "z3_id_ref_coarse",
        "z3_id_ref_ultra_thin",
        "z3_id_joint_exec_acc",
        "z3_id_joint_exec_hits",
        "z3_id_joint_exec_indices",
    ):
        if key in final_z3:
            t0[key] = final_z3[key]
    if "z3_id_ref_coarse" in final_z3:
        t0.pop("z3_id_ref_coarse_skipped_wall_guard", None)
    if "z3_id_ref_ultra_thin" in final_z3:
        t0.pop("z3_id_ref_ultra_thin_skipped_wall_guard", None)


def _merge_public_ood(existing: dict[str, Any], fresh: dict[str, Any]) -> dict[str, Any]:
    """Non-destructively merge freshly evaluated public OOD benchmarks into `existing`."""
    merged = {
        k: v
        for k, v in existing.items()
        if k not in ("skipped_by_wall_guard", "remaining_sec", "status", "truncated_by_wall_guard")
    }
    for k, v in fresh.items():
        if k in REQUIRED_PUBLIC_OOD_KEYS and isinstance(v, dict):
            merged[k] = v
        elif k not in merged or k in ("ood_eval_seconds", "truncated_by_wall_guard"):
            merged[k] = v
    return merged


def run_supplement(
    manifest_path: Path,
    *,
    z3_tier: str = "auto",
    n_ref_samples: int = 8,
    n_code_samples: int = 8,
    n_crux_items: int = 200,
    max_completion_tokens: int = 512,
    wall_guard_sec: float = 2280.0,
    eval_gen_batch_size: int = 128,
    force: bool = False,
    strict_input_sha256: bool = False,
    dry_run: bool = False,
    allow_cpu: bool = False,
) -> int:
    if not manifest_path.is_file():
        sys.stderr.write(f"[supplement] Error: manifest not found: {manifest_path}\n")
        return 2

    original = json.loads(manifest_path.read_text(encoding="utf-8"))
    val_errs = validate_manifest(original)
    if val_errs:
        sys.stderr.write(f"[supplement] Error: invalid input manifest schema: {val_errs}\n")
        return 2

    sha_ok, claimed, computed = _verify_sha256(original)
    if not sha_ok:
        msg = f"[supplement] Input SHA-256 mismatch (claimed={claimed}, computed={computed})"
        if strict_input_sha256:
            sys.stderr.write(msg + "\n")
            return 2
        print("WARNING: " + msg, flush=True)

    missing = _detect_missing_fields(original, force=force)
    print(
        f"[supplement] Target={manifest_path.name} run_id={original['run_id']} model={original['model_id']} "
        f"missing={json.dumps(missing, sort_keys=True)}",
        flush=True,
    )
    if not missing["needs_any"]:
        print("[supplement] Nothing missing — manifest is already complete. No write performed.", flush=True)
        return 0
    if dry_run:
        print("[supplement] --dry-run requested; exiting without loading models or modifying manifest.", flush=True)
        return 0

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _ensure_colab_deps()

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() and not allow_cpu:
        sys.stderr.write(
            "[supplement] Refusing to run GPU model inference without CUDA (Colab-only script). "
            "Run on a Colab GPU via colab_lease.py or pass --allow-cpu explicitly.\n"
        )
        return 3

    from popper.eval.runner import evaluate_z3spec_falsification_completions
    from popper.rl.checkpoints import WallClockGuard
    from popper.rl.colab_runner import (
        _batch_generate,
        _eval_public_ood_benchmarks,
        _seed_everything,
        _select_stratified_indices,
    )
    from popper.rl.dr_grpo import verify_joint_exec
    from popper.rl.prompts import build_exec_prompt, build_falsify_prompt, format_chat_prompt

    _seed_everything(int(original.get("seed", 42)))
    t0 = time.monotonic()
    guard = WallClockGuard(limit_sec=float(wall_guard_sec))

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    use_bf16 = torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8)
    if use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    model_id = str(original["model_id"])
    is_small = ("1.5B" in model_id) or ("1.5b" in model_id)
    if vram_gb < 22.0:
        ref_bs = min(eval_gen_batch_size, 64 if is_small else 32)
        ood_bs = min(eval_gen_batch_size, 64 if is_small else 32)
    elif vram_gb < 36.0:
        ref_bs = min(eval_gen_batch_size, 64)
        ood_bs = min(eval_gen_batch_size, 64)
    else:
        ref_bs = min(eval_gen_batch_size, 128)
        ood_bs = min(eval_gen_batch_size, 128)

    # Auto-select Z3 tier for missing extra bands / joint exec based on GPU speed:
    # A100/H100 (vram >= 36 GB) runs full200 comfortably alongside public_ood; L4/T4 uses strat100.
    resolved_tier = ("full200" if vram_gb >= 36.0 else "strat100") if z3_tier == "auto" else z3_tier
    print(
        f"[supplement] GPU={gpu_name} vram={vram_gb:.1f}GB bf16={use_bf16} tier={resolved_tier} "
        f"ref_bs={ref_bs} ood_bs={ood_bs}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=model_dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        attn_implementation="sdpa" if torch.cuda.is_available() else "eager",
    )
    model.eval()

    updated = copy.deepcopy(original)
    final_z3 = updated.setdefault("metrics", {}).setdefault("final_z3", {})
    per_item = updated.setdefault("per_item_outcomes", {})
    added_fields: list[str] = []

    ref_max_new = min(int(max_completion_tokens), 384)

    # 1. Supplement missing Z3Spec extra falsification bands & Joint T_exec
    if missing["z3_id_ref_coarse"] or missing["z3_id_ref_ultra_thin"] or missing["z3_joint_exec"]:
        id_specs, mut_narrow, mut_coarse, mut_ultra = _load_z3spec_id_and_mutants()
        spec_idx_by_id = {s.spec_id: idx for idx, s in enumerate(id_specs)}
        smap = {s.spec_id: s for s in id_specs}

        if resolved_tier == "strat100":
            sel_indices = _select_stratified_indices(id_specs, per_family=20)
            sel_spec_ids = {id_specs[i].spec_id for i in sel_indices}
            sel_specs = [id_specs[i] for i in sel_indices]
            coarse_muts = [m for m in mut_coarse if m.spec_id in sel_spec_ids]
            ultra_muts = [m for m in mut_ultra if m.spec_id in sel_spec_ids]
            exec_muts = [m for m in mut_narrow if m.spec_id in sel_spec_ids][:100]
        else:
            sel_specs = id_specs
            coarse_muts = mut_coarse
            ultra_muts = mut_ultra
            exec_muts = mut_narrow[:100]

        def _eval_ref_band(band_muts: Sequence[Any]) -> dict[str, Any]:
            prompts: list[str] = []
            for m in band_muts:
                p = format_chat_prompt(tokenizer, build_falsify_prompt(smap[m.spec_id], m.mutant_code), model_id)
                prompts.extend([p] * n_ref_samples)
            outs, _, _, _ = _batch_generate(
                model,
                tokenizer,
                prompts,
                max_new_tokens=ref_max_new,
                temperature=0.7,
                top_p=0.95,
                batch_size=ref_bs,
                stop_strings=["</answer>"],
            )
            grouped = [outs[i * n_ref_samples : (i + 1) * n_ref_samples] for i in range(len(band_muts))]
            res = evaluate_z3spec_falsification_completions(sel_specs, band_muts, grouped, ks=(1, 4, 8, 16))
            return {
                "pass_at_k": res["pass_at_k"],
                "counts_correct": res["counts_correct"],
                "n_samples": res["n_samples"],
                "eval_tier": resolved_tier,
                "eval_indices": [spec_idx_by_id[m.spec_id] for m in band_muts],
            }

        if missing["z3_id_ref_coarse"] and guard.remaining_sec >= 180.0:
            t_b = time.perf_counter()
            res_coarse = _eval_ref_band(coarse_muts)
            final_z3["z3_id_ref_coarse"] = res_coarse
            final_z3.pop("z3_id_ref_coarse_skipped_wall_guard", None)
            per_item["z3_id_ref_coarse_counts"] = res_coarse["counts_correct"]
            added_fields.append("z3_id_ref_coarse")
            print(
                f"[supplement] z3_id_ref_coarse ({resolved_tier}, n={len(coarse_muts)}) done in "
                f"{time.perf_counter() - t_b:.1f}s: p@1={res_coarse['pass_at_k'].get('1', 0):.3f}",
                flush=True,
            )

        if missing["z3_id_ref_ultra_thin"] and guard.remaining_sec >= 180.0:
            t_b = time.perf_counter()
            res_ultra = _eval_ref_band(ultra_muts)
            final_z3["z3_id_ref_ultra_thin"] = res_ultra
            final_z3.pop("z3_id_ref_ultra_thin_skipped_wall_guard", None)
            per_item["z3_id_ref_ultra_thin_counts"] = res_ultra["counts_correct"]
            added_fields.append("z3_id_ref_ultra_thin")
            print(
                f"[supplement] z3_id_ref_ultra_thin ({resolved_tier}, n={len(ultra_muts)}) done in "
                f"{time.perf_counter() - t_b:.1f}s: p@1={res_ultra['pass_at_k'].get('1', 0):.3f}",
                flush=True,
            )

        if missing["z3_joint_exec"] and guard.remaining_sec >= 120.0:
            t_b = time.perf_counter()
            exec_prompts: list[str] = []
            exec_x0s: list[Any] = []
            for idx, m in enumerate(exec_muts):
                x0 = m.sample_fail_witness if (idx % 2 == 0) else m.sample_pass_input
                exec_x0s.append(x0)
                exec_prompts.append(
                    format_chat_prompt(tokenizer, build_exec_prompt(smap[m.spec_id], m.mutant_code, x0), model_id)
                )
            exec_outs, _, _, _ = _batch_generate(
                model,
                tokenizer,
                exec_prompts,
                max_new_tokens=ref_max_new,
                temperature=0.0,
                batch_size=ref_bs,
                stop_strings=["</answer>"],
            )
            hits = [
                1 if verify_joint_exec(smap[m.spec_id], m.mutant_code, x0, comp)[0] else 0
                for m, x0, comp in zip(exec_muts, exec_x0s, exec_outs)
            ]
            final_z3["z3_id_joint_exec_acc"] = float(np.mean(hits))
            final_z3["z3_id_joint_exec_hits"] = hits
            final_z3["z3_id_joint_exec_indices"] = [spec_idx_by_id[m.spec_id] for m in exec_muts]
            added_fields.append("z3_joint_exec")
            print(
                f"[supplement] z3_joint_exec ({resolved_tier}, n={len(hits)}) done in "
                f"{time.perf_counter() - t_b:.1f}s: acc={final_z3['z3_id_joint_exec_acc']:.3f}",
                flush=True,
            )

        _sync_trajectory_step0(updated, final_z3)
        if added_fields:
            _assert_verbatim_core_preserved(original, updated)
            ckpt_digest = write_verified_manifest(manifest_path, updated)
            print(
                f"[supplement] Saved verified Z3 checkpoint -> {manifest_path.name} "
                f"(added={added_fields}, sha256={ckpt_digest[:16]})",
                flush=True,
            )

    # 2. Supplement missing Public OOD benchmarks (CRUXEval-I/O, HumanEval+, MBPP+, PyRefute-600)
    if missing["public_ood_missing_keys"] and guard.remaining_sec >= 180.0:
        pyrefute_path = REPO_ROOT / "src" / "popper" / "data" / "pyrefute_600.json"
        if not pyrefute_path.is_file():
            alt = MANIFEST_DIR / "pyrefute_600.json"
            if alt.is_file():
                pyrefute_path = alt

        fresh_pub = _eval_public_ood_benchmarks(
            model,
            tokenizer,
            model_id,
            gen_batch_size=ood_bs,
            n_code_samples=n_code_samples,
            n_crux_items=n_crux_items,
            pyrefute_path=pyrefute_path if pyrefute_path.is_file() else None,
            guard=guard,
            only_keys=missing["public_ood_missing_keys"],
        )
        existing_pub = updated["metrics"].get("public_ood")
        if not isinstance(existing_pub, dict):
            existing_pub = {}
        updated["metrics"]["public_ood"] = _merge_public_ood(existing_pub, fresh_pub)
        for k in REQUIRED_PUBLIC_OOD_KEYS:
            if k in fresh_pub:
                added_fields.append(f"public_ood.{k}")
        print(
            f"[supplement] public_ood done: keys={sorted(k for k in REQUIRED_PUBLIC_OOD_KEYS if k in updated['metrics']['public_ood'])}",
            flush=True,
        )

    # 3. Record supplement provenance & write final canonical SHA-256 manifest
    hist = updated["metrics"].setdefault("supplement_history", [])
    if isinstance(hist, list):
        hist.append(
            {
                "gpu_type": gpu_name,
                "z3_tier": resolved_tier,
                "wall_seconds": round(time.monotonic() - t0, 2),
                "added_fields": added_fields,
            }
        )

    _assert_verbatim_core_preserved(original, updated)
    final_digest = write_verified_manifest(manifest_path, updated)
    print(
        f"[supplement] COMPLETE {manifest_path.name}: added={added_fields}, "
        f"wall={time.monotonic() - t0:.1f}s, sha256={final_digest[:16]}",
        flush=True,
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Colab-only non-destructive supplement for missing base_eval Z3 bands, Joint T_exec, and Public OOD."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Explicit path to base manifest JSON (overrides --run-id).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default="base_qwen15b",
        help="Manifest run_id under results/manifests/ (default: base_qwen15b).",
    )
    parser.add_argument(
        "--z3-tier",
        choices=("auto", "full200", "strat100"),
        default="auto",
        help="Z3 extra-band / joint_exec evaluation tier (auto: full200 on >=36GB VRAM, strat100 otherwise).",
    )
    parser.add_argument("--n-ref-samples", type=int, default=8, help="Samples per mutant for coarse/ultra_thin (default: 8).")
    parser.add_argument("--n-code-samples", type=int, default=8, help="Samples per task for HumanEval+/MBPP+ (default: 8).")
    parser.add_argument("--n-crux-items", type=int, default=200, help="Number of CRUXEval-I/O items (default: 200).")
    parser.add_argument("--max-completion-tokens", type=int, default=512, help="Completion token ceiling (default: 512).")
    parser.add_argument("--wall-guard-sec", type=float, default=2280.0, help="Colab lease wall-clock guard seconds (default: 2280).")
    parser.add_argument("--eval-gen-batch-size", type=int, default=128, help="Max generation batch size (default: 128).")
    parser.add_argument("--force", action="store_true", help="Re-evaluate supplement fields even if already present.")
    parser.add_argument("--strict-input-sha256", action="store_true", help="Fail if input manifest content_sha256 mismatches.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect missing fields without loading models or writing.")
    parser.add_argument("--allow-cpu", action="store_true", help="Explicitly allow non-CUDA execution (not recommended).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest_path = (args.manifest if args.manifest is not None else (MANIFEST_DIR / f"{args.run_id}.json")).resolve()
    return run_supplement(
        manifest_path,
        z3_tier=args.z3_tier,
        n_ref_samples=args.n_ref_samples,
        n_code_samples=args.n_code_samples,
        n_crux_items=args.n_crux_items,
        max_completion_tokens=args.max_completion_tokens,
        wall_guard_sec=args.wall_guard_sec,
        eval_gen_batch_size=args.eval_gen_batch_size,
        force=args.force,
        strict_input_sha256=args.strict_input_sha256,
        dry_run=args.dry_run,
        allow_cpu=args.allow_cpu,
    )


if __name__ == "__main__":
    raise SystemExit(main())
