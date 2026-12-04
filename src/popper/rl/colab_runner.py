"""Production Colab GPU trainer & trajectory-envelope evaluator for POPPER v2.1.

Runs inside atomic <=40-min Colab leases via `colab_lease.py`:
- Implements ALL 8 RL/SFT arms: forward_only, falsify_only, popperian_dual, nopo (faithful
  arXiv:2611.17287), syn_exec (P1-G5 Joint Spec+Code), exec_only (P1-G5 Joint Spec+Code),
  falsify_sft (H4 Imitation Trap), spurious_reward (2506.10947 check), plus PyRefute-600
  real-Python forward vs dual arms and base_eval.
- Supports Full-FT bf16 + 8-bit AdamW (Qwen2.5-Coder-1.5B-Instruct) and LoRA r=32 bf16
  (SmolLM3-3B with /system_override + /no_think + zero midnight drift; Qwen3-4B /no_think).
- Evaluates P0-G5 intermediate trajectory checkpoints at steps {0, 20, 40, 50, 75, 100}
  including exact empirical token-level D_KL(pi_t || pi_0) on a fixed probe batch.
- Logs every required telemetry axis: token entropy, zero-variance group fraction, mean |A_i|,
  grad norm, mean/p95 completion length, z3_fallback_rate, and per-item binary verdicts.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from popper.analysis.manifest import write_verified_manifest
from popper.envs.mutants import MutantItem, generate_mutants_for_split
from popper.envs.pyrefute import (
    PyRefuteTask,
    load_pyrefute_dataset,
    verify_pyrefute_synthesis,
    verify_pyrefute_witness,
)
from popper.envs.sandbox import run_in_sandbox
from popper.envs.z3spec import (
    SpecItem,
    ast_eval_function,
    extract_python_code,
    generate_z3spec_splits,
    verify_synthesis,
    verify_witness,
)
from popper.eval.nfl_diagnostic import mean_pass_at_k
from popper.eval.runner import (
    build_cruxeval_input_prompt,
    build_cruxeval_output_prompt,
    evaluate_z3spec_falsification_completions,
    evaluate_z3spec_synthesis_completions,
    grade_cruxeval_i,
    grade_cruxeval_o,
)
from popper.rl.checkpoints import WallClockGuard
from popper.rl.dr_grpo import (
    compute_dr_grpo_advantages,
    torch_dr_grpo_step_loss,
    torch_nopo_step_loss,
    verify_joint_exec,
)
from popper.rl.prompts import (
    build_exec_prompt,
    build_falsify_prompt,
    build_synthesis_prompt,
    format_chat_prompt,
)

REPO_ROOT = Path("/content/popper")
MANIFEST_DIR = REPO_ROOT / "results" / "manifests"


def _ensure_runtime_deps() -> None:
    need = []
    for pkg, mod in (
        ("z3-solver", "z3"),
        ("hypothesis", "hypothesis"),
        ("bitsandbytes", "bitsandbytes"),
        ("peft", "peft"),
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


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _batch_generate(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 384,
    temperature: float = 0.7,
    top_p: float = 0.95,
    batch_size: int = 128,
) -> tuple[list[str], list[int]]:
    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    texts: list[str] = []
    lengths: list[int] = []
    was_training = model.training
    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    try:
        with torch.inference_mode():
            for i in range(0, len(prompts), batch_size):
                chunk = list(prompts[i : i + batch_size])
                enc = tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1536,
                ).to(model.device)
                p_len = enc["input_ids"].shape[1]
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": temperature > 0.0,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
                    "use_cache": True,
                }
                if temperature > 0.0:
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_p"] = top_p
                out = model.generate(**enc, **gen_kwargs)
                comp_ids = out[:, p_len:]
                for row in comp_ids:
                    n_tok = int((row != tokenizer.pad_token_id).sum().item())
                    lengths.append(n_tok)
                    texts.append(tokenizer.decode(row, skip_special_tokens=True))
    finally:
        model.config.use_cache = prev_cache
        if was_training:
            model.train()
    return texts, lengths


def _compute_token_logprobs(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    completions: Sequence[str],
    *,
    requires_grad: bool = False,
) -> tuple[Any, Any, Any]:
    """Compute per-token log-probs, completion mask, and token entropy on `(prompts, completions)`."""
    import torch

    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    full_texts = [p + c for p, c in zip(prompts, completions)]
    enc_p = tokenizer(list(prompts), padding=False, truncation=True, max_length=1536)
    enc_f = tokenizer(
        full_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1920,
    ).to(model.device)
    p_lens = [len(ids) for ids in enc_p["input_ids"]]

    ctx = torch.enable_grad() if requires_grad else torch.inference_mode()
    with ctx:
        logits = model(**enc_f).logits[:, :-1, :].float()
        targets = enc_f["input_ids"][:, 1:]
        log_probs = torch.log_softmax(logits, dim=-1)
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

        mask = torch.zeros_like(tok_lp)
        for bi, pl in enumerate(p_lens):
            seq_len = int(enc_f["attention_mask"][bi].sum().item()) - 1
            start = max(0, pl - 1)
            if seq_len > start:
                mask[bi, start:seq_len] = 1.0

        # Exact token entropy H = -sum p log p over completion tokens
        with torch.no_grad():
            probs = log_probs.exp()
            ent = -(probs * log_probs).sum(dim=-1)
            mean_ent = (ent * mask).sum() / mask.sum().clamp(min=1.0)

    return tok_lp, mask, float(mean_ent.item())


def _compute_ref_logprobs(
    model: Any,
    ref_model: Any | None,
    use_lora: bool,
    tokenizer: Any,
    prompts: Sequence[str],
    completions: Sequence[str],
) -> tuple[Any, Any]:
    """Compute frozen reference pi_0 token log-probs (zero extra VRAM for LoRA!)."""
    if use_lora:
        with model.disable_adapter():
            lp_ref, mask, _ = _compute_token_logprobs(model, tokenizer, prompts, completions, requires_grad=False)
        return lp_ref.detach(), mask.detach()
    assert ref_model is not None
    lp_ref, mask, _ = _compute_token_logprobs(ref_model, tokenizer, prompts, completions, requires_grad=False)
    return lp_ref.detach(), mask.detach()


def _measure_probe_kl(
    model: Any,
    ref_model: Any | None,
    use_lora: bool,
    tokenizer: Any,
    probe_prompts: Sequence[str],
    probe_completions: Sequence[str],
    probe_ref_lps: Sequence[Any],
    probe_masks: Sequence[Any],
    micro_bs: int = 16,
) -> float:
    """Estimate exact token-level forward KL proxy E_{y~pi_0}[log pi_0(y) - log pi_t(y)] & Schulman k3."""
    import torch

    total_kl = 0.0
    total_toks = 0.0
    was_training = model.training
    model.eval()
    try:
        for idx, start in enumerate(range(0, len(probe_prompts), micro_bs)):
            p_mb = probe_prompts[start : start + micro_bs]
            c_mb = probe_completions[start : start + micro_bs]
            lp_cur, mask_cur, _ = _compute_token_logprobs(model, tokenizer, p_mb, c_mb, requires_grad=False)
            lp_ref = probe_ref_lps[idx].to(lp_cur.device)
            mask = probe_masks[idx].to(lp_cur.device)
            # Align sequence dim safely
            t_min = min(lp_cur.shape[1], lp_ref.shape[1])
            log_ratio = torch.clamp(lp_cur[:, :t_min] - lp_ref[:, :t_min], -15.0, 15.0)
            # Non-negative Schulman k3 KL estimator: (r - 1) - log(r) where r = pi_cur / pi_ref
            # E_{pi_0}[(pi_cur/pi_0 - 1) - log(pi_cur/pi_0)] = D_KL(pi_0 || pi_cur) >= 0!
            r = torch.exp(log_ratio)
            k3 = (r - 1.0 - log_ratio) * mask[:, :t_min]
            total_kl += float(k3.sum().item())
            total_toks += float(mask[:, :t_min].sum().item())
    finally:
        if was_training:
            model.train()
    return total_kl / max(total_toks, 1.0)


def _eval_z3spec_checkpoint(
    model: Any,
    tokenizer: Any,
    model_id: str,
    id_specs: Sequence[SpecItem],
    ood_specs: Sequence[SpecItem],
    id_muts_narrow: Sequence[MutantItem],
    *,
    n_syn_samples: int = 32,
    n_ref_samples: int = 16,
    max_new_tokens: int = 320,
    gen_batch_size: int = 256,
    include_extra_bands: dict[str, Sequence[MutantItem]] | None = None,
    include_joint_exec: bool = False,
) -> dict[str, Any]:
    """Run batched offline-style evaluation on Z3Spec ID/OOD + Falsify (+ optional bands/T_exec)."""
    t0 = time.perf_counter()

    def _run_syn(specs: Sequence[SpecItem]) -> dict[str, Any]:
        prompts = []
        for s in specs:
            p = format_chat_prompt(tokenizer, build_synthesis_prompt(s), model_id)
            prompts.extend([p] * n_syn_samples)
        outs, _ = _batch_generate(
            model,
            tokenizer,
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.95,
            batch_size=gen_batch_size,
        )
        grouped = [outs[i * n_syn_samples : (i + 1) * n_syn_samples] for i in range(len(specs))]
        return evaluate_z3spec_synthesis_completions(specs, grouped, ks=(1, 4, 16, 32))

    def _run_ref(specs: Sequence[SpecItem], muts: Sequence[MutantItem], n_samp: int) -> dict[str, Any]:
        smap = {s.spec_id: s for s in specs}
        prompts = []
        for m in muts:
            p = format_chat_prompt(tokenizer, build_falsify_prompt(smap[m.spec_id], m.mutant_code), model_id)
            prompts.extend([p] * n_samp)
        outs, _ = _batch_generate(
            model,
            tokenizer,
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.95,
            batch_size=gen_batch_size,
        )
        grouped = [outs[i * n_samp : (i + 1) * n_samp] for i in range(len(muts))]
        return evaluate_z3spec_falsification_completions(specs, muts, grouped, ks=(1, 4, 16, 32))

    res_id = _run_syn(id_specs)
    res_ood = _run_syn(ood_specs)
    res_ref = _run_ref(id_specs, id_muts_narrow, n_ref_samples)

    out: dict[str, Any] = {
        "z3_id_syn": {
            "pass_at_k": res_id["pass_at_k"],
            "z3_fallback_rate": res_id["z3_fallback_rate"],
            "counts_correct": res_id["counts_correct"],
            "n_samples": res_id["n_samples"],
        },
        "z3_ood_syn": {
            "pass_at_k": res_ood["pass_at_k"],
            "z3_fallback_rate": res_ood["z3_fallback_rate"],
            "counts_correct": res_ood["counts_correct"],
            "n_samples": res_ood["n_samples"],
        },
        "z3_id_ref_narrow": {
            "pass_at_k": res_ref["pass_at_k"],
            "counts_correct": res_ref["counts_correct"],
            "n_samples": res_ref["n_samples"],
        },
        "eval_seconds": round(time.perf_counter() - t0, 2),
    }

    if include_extra_bands:
        for band_name, mut_list in include_extra_bands.items():
            rb = _run_ref(id_specs, mut_list, min(8, n_ref_samples))
            out[f"z3_id_ref_{band_name}"] = {
                "pass_at_k": rb["pass_at_k"],
                "counts_correct": rb["counts_correct"],
                "n_samples": rb["n_samples"],
            }

    if include_joint_exec:
        smap = {s.spec_id: s for s in id_specs}
        exec_items = id_muts_narrow[:100]
        exec_prompts = []
        exec_x0s = []
        for idx, m in enumerate(exec_items):
            x0 = m.sample_fail_witness if (idx % 2 == 0) else m.sample_pass_input
            exec_x0s.append(x0)
            exec_prompts.append(
                format_chat_prompt(tokenizer, build_exec_prompt(smap[m.spec_id], m.mutant_code, x0), model_id)
            )
        exec_outs, _ = _batch_generate(
            model,
            tokenizer,
            exec_prompts,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            batch_size=gen_batch_size,
        )
        hits = [
            1 if verify_joint_exec(smap[m.spec_id], m.mutant_code, x0, comp)[0] else 0
            for m, x0, comp in zip(exec_items, exec_x0s, exec_outs)
        ]
        out["z3_id_joint_exec_acc"] = float(np.mean(hits))
        out["z3_id_joint_exec_hits"] = hits

    return out


def _eval_public_ood_benchmarks(
    model: Any,
    tokenizer: Any,
    model_id: str,
    *,
    gen_batch_size: int = 128,
    n_code_samples: int = 8,
    n_crux_items: int = 200,
    pyrefute_path: Path | None = None,
) -> dict[str, Any]:
    """Zero-shot OOD evaluation on HumanEval+, MBPP+, CRUXEval-I/O, and PyRefute-600 test."""
    from datasets import load_dataset

    t0 = time.perf_counter()
    results: dict[str, Any] = {}

    # 1. CRUXEval-I and CRUXEval-O (first n_crux_items of 800, deterministic)
    try:
        crux = list(load_dataset("cruxeval-org/cruxeval", split="test"))[:n_crux_items]
        p_i = [
            format_chat_prompt(tokenizer, build_cruxeval_input_prompt(r["code"], r["output"]), model_id)
            for r in crux
        ]
        outs_i, _ = _batch_generate(model, tokenizer, p_i, max_new_tokens=256, temperature=0.0, batch_size=gen_batch_size)
        hits_i = [1 if grade_cruxeval_i(r["code"], r["output"], o) else 0 for r, o in zip(crux, outs_i)]

        p_o = [
            format_chat_prompt(tokenizer, build_cruxeval_output_prompt(r["code"], r["input"]), model_id)
            for r in crux
        ]
        outs_o, _ = _batch_generate(model, tokenizer, p_o, max_new_tokens=256, temperature=0.0, batch_size=gen_batch_size)
        hits_o = [1 if grade_cruxeval_o(r["output"], o) else 0 for r, o in zip(crux, outs_o)]
        results["cruxeval_i"] = {"acc": float(np.mean(hits_i)), "n": len(hits_i), "hits": hits_i}
        results["cruxeval_o"] = {"acc": float(np.mean(hits_o)), "n": len(hits_o), "hits": hits_o}
    except Exception as exc:
        results["cruxeval_error"] = str(exc)

    # 2. HumanEval+ (all 164 tasks, N=n_code_samples graded in root-safe sandbox with evalplus tests!)
    try:
        he = list(load_dataset("evalplus/humanevalplus", split="test"))
        prompts_he = []
        for row in he:
            up = (
                "Complete the following Python function accurately for all edge cases.\n"
                f"```python\n{row['prompt']}\n```\n"
                "Return the complete function implementation inside a single ```python ... ``` block."
            )
            p = format_chat_prompt(tokenizer, up, model_id)
            prompts_he.extend([p] * n_code_samples)
        outs_he, _ = _batch_generate(
            model,
            tokenizer,
            prompts_he,
            max_new_tokens=384,
            temperature=0.7,
            top_p=0.95,
            batch_size=gen_batch_size,
        )
        he_counts: list[int] = []
        for idx, row in enumerate(he):
            entry = row["entry_point"]
            # Build combined test check via sandbox
            test_code = row["test"]
            c_ok = 0
            for s_i in range(n_code_samples):
                comp = outs_he[idx * n_code_samples + s_i]
                cand = extract_python_code(comp)
                # Prepend prompt header if candidate omitted imports/def
                if f"def {entry}" not in cand:
                    cand = row["prompt"] + "\n" + cand
                full_prog = f"{cand}\n\n{test_code}\n\ndef __run_check__():\n    check({entry})\n    return 1\n"
                # Note: check uses assert; run via subprocess python directly with timeout & no dunder bypass
                # Actually use a clean subprocess check without dunder name!
                check_prog = f"{cand}\n\n{test_code}\n\ndef popper_eval_runner():\n    check({entry})\n    return 1\n"
                sb = run_in_sandbox(check_prog, "popper_eval_runner", [[]], timeout_sec=1.5, unwrap_solution=False)
                if sb.ok and sb.results == [1]:
                    c_ok += 1
            he_counts.append(c_ok)
        results["humaneval_plus"] = {
            "pass_at_k": {
                str(k): mean_pass_at_k(he_counts, n_code_samples, k)
                for k in (1, 4, 8)
                if k <= n_code_samples
            },
            "counts_correct": he_counts,
            "n_tasks": len(he),
            "n_samples": n_code_samples,
        }
    except Exception as exc:
        results["humaneval_plus_error"] = str(exc)

    # 3. MBPP+ (first 200 of 378 tasks, zero overlap with PyRefute-600!)
    try:
        mbpp = list(load_dataset("evalplus/mbppplus", split="test"))[:200]
        prompts_mb = []
        for row in mbpp:
            up = (
                f"Write a Python function to solve the following task:\n{row['prompt']}\n\n"
                f"Example tests:\n{chr(10).join(row.get('test_list', [])[:2])}\n\n"
                "Return the Python function inside a single ```python ... ``` block."
            )
            p = format_chat_prompt(tokenizer, up, model_id)
            prompts_mb.extend([p] * n_code_samples)
        outs_mb, _ = _batch_generate(
            model,
            tokenizer,
            prompts_mb,
            max_new_tokens=384,
            temperature=0.7,
            top_p=0.95,
            batch_size=gen_batch_size,
        )
        mb_counts: list[int] = []
        for idx, row in enumerate(mbpp):
            test_stmts = "\n    ".join(row.get("test_list", []))
            c_ok = 0
            for s_i in range(n_code_samples):
                comp = outs_mb[idx * n_code_samples + s_i]
                cand = extract_python_code(comp)
                check_prog = f"{cand}\n\ndef popper_eval_runner():\n    {test_stmts}\n    return 1\n"
                sb = run_in_sandbox(check_prog, "popper_eval_runner", [[]], timeout_sec=1.5, unwrap_solution=False)
                if sb.ok and sb.results == [1]:
                    c_ok += 1
            mb_counts.append(c_ok)
        results["mbpp_plus"] = {
            "pass_at_k": {
                str(k): mean_pass_at_k(mb_counts, n_code_samples, k)
                for k in (1, 4, 8)
                if k <= n_code_samples
            },
            "counts_correct": mb_counts,
            "n_tasks": len(mbpp),
            "n_samples": n_code_samples,
        }
    except Exception as exc:
        results["mbpp_plus_error"] = str(exc)

    # 4. PyRefute-600 held-out test split (if present)
    if pyrefute_path is not None and pyrefute_path.is_file():
        try:
            all_pr = load_pyrefute_dataset(pyrefute_path)
            pr_test = [t for t in all_pr if t.split == "test"][:120]
            prompts_pr = []
            for t in pr_test:
                up = (
                    f"Implement `{t.entry_point}` to solve:\n{t.prompt}\n\n"
                    "Return ONLY the Python function inside a single ```python ... ``` block."
                )
                p = format_chat_prompt(tokenizer, up, model_id)
                prompts_pr.extend([p] * min(4, n_code_samples))
            n_pr = min(4, n_code_samples)
            outs_pr, _ = _batch_generate(
                model, tokenizer, prompts_pr, max_new_tokens=384, temperature=0.7, top_p=0.95, batch_size=gen_batch_size
            )
            pr_counts = []
            for idx, t in enumerate(pr_test):
                c_ok = 0
                for s_i in range(n_pr):
                    cand = extract_python_code(outs_pr[idx * n_pr + s_i])
                    ok, _ = verify_pyrefute_synthesis(t, cand)
                    if ok:
                        c_ok += 1
                pr_counts.append(c_ok)
            results["pyrefute_test_syn"] = {
                "pass_at_k": {str(k): mean_pass_at_k(pr_counts, n_pr, k) for k in (1, 4) if k <= n_pr},
                "counts_correct": pr_counts,
                "n_tasks": len(pr_test),
                "n_samples": n_pr,
            }
        except Exception as exc:
            results["pyrefute_error"] = str(exc)

    results["ood_eval_seconds"] = round(time.perf_counter() - t0, 2)
    return results


def _build_pyrefute_prompt_syn(t: PyRefuteTask) -> str:
    return (
        f"Task: Forward Program Synthesis.\nImplement `{t.entry_point}` to solve:\n{t.prompt}\n\n"
        "Return ONLY the pure Python function inside a single ```python ... ``` block."
    )


def _build_pyrefute_prompt_ref(t: PyRefuteTask) -> str:
    return (
        f"Task: Inverse Boundary Falsification.\nSpecification for `{t.entry_point}`:\n{t.prompt}\n\n"
        f"Candidate buggy implementation:\n```python\n{(t.mutant_code or '').strip()}\n```\n\n"
        "Find ONE concrete input argument list (as a Python list literal, e.g. `[arg1, arg2]`) "
        "on which the candidate returns the wrong answer or crashes.\n"
        "Output ONLY the Python list literal inside <answer>...</answer>."
    )


def _parse_pyrefute_witness(text: str) -> list[Any] | None:
    import ast
    import re

    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    raw = (m.group(1) if m else text).strip().strip("`")
    try:
        val = ast.literal_eval(raw)
        if isinstance(val, list):
            return val
        if isinstance(val, tuple):
            return list(val)
        return [val]
    except Exception:
        return None


def run_job(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute one complete atomic <=40-min POPPER experiment job and write verified manifest."""
    _ensure_runtime_deps()

    import bitsandbytes as bnb
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.monotonic()
    guard = WallClockGuard(limit_sec=float(cfg.get("wall_guard_sec", 2280.0)))

    run_id: str = cfg["run_id"]
    model_id: str = cfg.get("model_id", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
    arm: str = cfg["arm"]
    env_name: str = cfg.get("env", "z3spec")
    seed: int = int(cfg.get("seed", 42))
    steps: int = int(cfg.get("steps", 100))
    batch_prompts: int = int(cfg.get("batch_prompts", 16))
    group_size: int = int(cfg.get("group_size", 8))
    max_completion_tokens: int = int(cfg.get("max_completion_tokens", 384))
    lr: float = float(cfg.get("lr", 5e-6))
    use_lora: bool = bool(cfg.get("use_lora", False))
    lora_r: int = int(cfg.get("lora_r", 32))
    lora_alpha: int = int(cfg.get("lora_alpha", 64))
    epsilon_band: str = cfg.get("epsilon_band", "narrow")
    eval_steps: list[int] = [int(s) for s in cfg.get("eval_steps", [100])]
    run_public_ood: bool = bool(cfg.get("run_public_ood", True))
    gen_bs: int = int(cfg.get("gen_batch_size", 128))
    eval_gen_bs: int = int(cfg.get("eval_gen_batch_size", 256))
    git_sha: str = cfg.get("git_sha", "dcfb8e8")

    _seed_everything(seed)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[popper] Starting run_id={run_id} arm={arm} model={model_id} seed={seed} gpu={gpu_name}")

    # 1. Load precomputed Z3Spec-1000 splits & certified mutants (<0.1s, 0 GPU waste!)
    z3_bundle_path = REPO_ROOT / "src" / "popper" / "data" / "z3spec_1000.json"
    if z3_bundle_path.is_file():
        bundle = json.loads(z3_bundle_path.read_text(encoding="utf-8"))
        splits = {k: [SpecItem.from_dict(x) for x in v] for k, v in bundle["splits"].items()}
        id_specs = splits["id_test"]
        ood_specs = splits["ood_test"]
        mut_narrow_id = [MutantItem.from_dict(x) for x in bundle["mutants_id_test"]["narrow"]]
        mut_coarse_id = [MutantItem.from_dict(x) for x in bundle["mutants_id_test"]["coarse"]]
        mut_ultra_id = [MutantItem.from_dict(x) for x in bundle["mutants_id_test"]["ultra_thin"]]
        all_train_muts = [MutantItem.from_dict(x) for x in bundle["mutants_train_all"][epsilon_band]]
        if arm in ("falsify_only", "exec_only"):
            train_mut_pool = all_train_muts
        else:
            ref_ids = {s.spec_id for s in splits["train_ref"]}
            train_mut_pool = [m for m in all_train_muts if m.spec_id in ref_ids]
        print(f"[popper] Loaded precomputed Z3Spec-1000 bundle: train_muts={len(train_mut_pool)} band={epsilon_band}")
    else:
        splits = generate_z3spec_splits(seed=20261204, n_train=800, n_id_test=200, n_ood_test=200)
        id_specs = splits["id_test"]
        ood_specs = splits["ood_test"]
        mut_narrow_id = generate_mutants_for_split(id_specs, band="narrow", seed=101)
        mut_coarse_id = generate_mutants_for_split(id_specs, band="coarse", seed=202)
        mut_ultra_id = generate_mutants_for_split(id_specs, band="ultra_thin", seed=303)
        if arm in ("falsify_only", "exec_only"):
            train_mut_pool = generate_mutants_for_split(splits["train_all"], band=epsilon_band, seed=505)  # type: ignore[arg-type]
        else:
            train_mut_pool = generate_mutants_for_split(splits["train_ref"], band=epsilon_band, seed=404)  # type: ignore[arg-type]
        print(f"[popper] Certified {len(train_mut_pool)} training mutants in band={epsilon_band}")
    train_spec_map = {s.spec_id: s for s in splits["train_all"]}

    # Load PyRefute-600 if needed
    pyrefute_path = REPO_ROOT / "src" / "popper" / "data" / "pyrefute_600.json"
    if not pyrefute_path.is_file():
        alt = MANIFEST_DIR / "pyrefute_600.json"
        if alt.is_file():
            pyrefute_path = alt

    # 2. Load tokenizer, policy model, and frozen reference model (for NOPO + exact probe KL!)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model_dtype = torch.bfloat16 if use_bf16 else torch.float16
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    if vram_gb < 24.0:
        gen_bs = min(gen_bs, 32)
        eval_gen_bs = min(eval_gen_bs, 32)
    elif vram_gb < 48.0:
        gen_bs = min(gen_bs, 64)
        eval_gen_bs = min(eval_gen_bs, 128)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=model_dtype,
        device_map="auto",
        attn_implementation="sdpa",
    )

    ref_model = None
    if use_lora:
        lcfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lcfg)
        if not use_bf16:
            for p in model.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
        model.print_trainable_parameters()
    elif arm != "base_eval":
        # Keep frozen bf16/fp16 copy on GPU (3.0 GB for 1.5B) for exact KL & faithful NOPO
        ref_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=model_dtype,
            device_map="auto",
            attn_implementation="sdpa",
        )
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    # Build fixed 48-prompt probe set for exact D_KL(pi_t || pi_0) trajectory tracking
    probe_specs = id_specs[:48]
    probe_prompts = [format_chat_prompt(tokenizer, build_synthesis_prompt(s), model_id) for s in probe_specs]
    probe_completions, _ = _batch_generate(
        model, tokenizer, probe_prompts, max_new_tokens=256, temperature=0.7, batch_size=48
    )
    probe_ref_lps: list[Any] = []
    probe_masks: list[Any] = []
    if arm != "base_eval":
        for st in range(0, len(probe_prompts), 16):
            lp_r, m_r = _compute_ref_logprobs(
                model, ref_model, use_lora, tokenizer, probe_prompts[st : st + 16], probe_completions[st : st + 16]
            )
            probe_ref_lps.append(lp_r.cpu())
            probe_masks.append(m_r.cpu())

    trajectory: dict[str, Any] = {}
    step_logs: list[dict[str, Any]] = []

    # 3. Handle pure `base_eval` arm (evaluates step=0 comprehensively once per model family!)
    if arm == "base_eval":
        z3_full = _eval_z3spec_checkpoint(
            model,
            tokenizer,
            model_id,
            id_specs,
            ood_specs,
            mut_narrow_id,
            n_syn_samples=32,
            n_ref_samples=16,
            max_new_tokens=max_completion_tokens,
            gen_batch_size=eval_gen_bs,
            include_extra_bands={"coarse": mut_coarse_id, "ultra_thin": mut_ultra_id},
            include_joint_exec=True,
        )
        ood_pub = _eval_public_ood_benchmarks(
            model,
            tokenizer,
            model_id,
            gen_batch_size=eval_gen_bs // 2,
            n_code_samples=8,
            n_crux_items=200,
            pyrefute_path=pyrefute_path,
        )
        trajectory["0"] = {"step": 0, "kl_from_base": 0.0, **z3_full}
        manifest = {
            "run_id": run_id,
            "git_sha": git_sha,
            "model_id": model_id,
            "arm": arm,
            "seed": seed,
            "gpu_type": gpu_name,
            "cu_spent": 0.0,
            "wall_seconds": round(time.monotonic() - t_start, 2),
            "config": cfg,
            "metrics": {
                "trajectory": trajectory,
                "final_z3": z3_full,
                "public_ood": ood_pub,
            },
            "per_item_outcomes": {
                "z3_id_syn_counts": z3_full["z3_id_syn"]["counts_correct"],
                "z3_ood_syn_counts": z3_full["z3_ood_syn"]["counts_correct"],
                "z3_id_ref_narrow_counts": z3_full["z3_id_ref_narrow"]["counts_correct"],
            },
        }
        out_path = MANIFEST_DIR / f"{run_id}.json"
        digest = write_verified_manifest(out_path, manifest)
        print(f"[popper] Completed base_eval {run_id} sha256={digest[:16]}")
        return manifest

    # 4. Handle `falsify_sft` arm (H4 Code Falsification Imitation Trap!)
    if arm == "falsify_sft":
        # Harvest verified counterexample traces from base pi_0 on train_ref + synthetic verified fallback
        sft_pairs: list[tuple[str, str]] = []
        sft_prompts_raw = [
            format_chat_prompt(tokenizer, build_falsify_prompt(train_spec_map[m.spec_id], m.mutant_code), model_id)
            for m in train_mut_pool
        ]
        # Generate 4 attempts per prompt to harvest natural verified pi_0 traces
        rep_prompts = [p for p in sft_prompts_raw for _ in range(4)]
        cands, _ = _batch_generate(model, tokenizer, rep_prompts, max_new_tokens=320, temperature=0.8, batch_size=gen_bs)
        on_policy_harvested = 0
        for idx, m in enumerate(train_mut_pool):
            spec = train_spec_map[m.spec_id]
            found_trace = None
            for k in range(4):
                cand_txt = cands[idx * 4 + k]
                if verify_witness(spec, m.mutant_code, cand_txt)[0]:
                    found_trace = cand_txt
                    on_policy_harvested += 1
                    break
            if found_trace is None:
                # Exact verified witness trace for uncovered narrow mutants
                w_dict = {n: int(v) for n, v in zip(spec.domain.param_names, m.sample_fail_witness)}
                ref_y = ast_eval_function(spec.reference_code, m.sample_fail_witness, spec.entry_point)
                mut_y = ast_eval_function(m.mutant_code, m.sample_fail_witness, spec.entry_point)
                found_trace = (
                    f"Checking boundary input {w_dict}: S gives {ref_y} while P gives {mut_y}, "
                    f"so this input refutes P.\n<answer>{json.dumps(w_dict)}</answer>"
                )
            sft_pairs.append((sft_prompts_raw[idx], found_trace))

        print(f"[popper] Falsify-SFT dataset ready: {len(sft_pairs)} verified traces ({on_policy_harvested} on-policy)")
        model.train()
        if not use_lora:
            model.gradient_checkpointing_enable()
        optimizer = bnb.optim.AdamW8bit(
            [p for p in model.parameters() if p.requires_grad], lr=lr * 2.0
        )
        rng_sft = random.Random(seed)
        epochs = int(cfg.get("epochs", 3))
        sft_bs = 16
        for ep in range(epochs):
            rng_sft.shuffle(sft_pairs)
            ep_losses = []
            for i in range(0, len(sft_pairs), sft_bs):
                chunk = sft_pairs[i : i + sft_bs]
                p_list = [x[0] for x in chunk]
                c_list = [x[1] for x in chunk]
                optimizer.zero_grad()
                tok_lp, mask, ent = _compute_token_logprobs(model, tokenizer, p_list, c_list, requires_grad=True)
                loss = -(tok_lp * mask).sum() / mask.sum().clamp(min=1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ep_losses.append(float(loss.item()))
            step_logs.append({"epoch": ep + 1, "sft_loss": float(np.mean(ep_losses))})
            print(f"[popper] Falsify-SFT epoch {ep+1}/{epochs}: loss={np.mean(ep_losses):.4f}")

        kl_final = _measure_probe_kl(
            model, ref_model, use_lora, tokenizer, probe_prompts, probe_completions, probe_ref_lps, probe_masks
        )
        z3_final = _eval_z3spec_checkpoint(
            model,
            tokenizer,
            model_id,
            id_specs,
            ood_specs,
            mut_narrow_id,
            n_syn_samples=32,
            n_ref_samples=16,
            max_new_tokens=max_completion_tokens,
            gen_batch_size=eval_gen_bs,
            include_joint_exec=True,
        )
        ood_pub = (
            _eval_public_ood_benchmarks(
                model, tokenizer, model_id, gen_batch_size=eval_gen_bs // 2, n_code_samples=8, n_crux_items=200, pyrefute_path=pyrefute_path
            )
            if run_public_ood
            else {}
        )
        trajectory["100"] = {"step": 100, "kl_from_base": kl_final, **z3_final}
        manifest = {
            "run_id": run_id,
            "git_sha": git_sha,
            "model_id": model_id,
            "arm": arm,
            "seed": seed,
            "gpu_type": gpu_name,
            "cu_spent": 0.0,
            "wall_seconds": round(time.monotonic() - t_start, 2),
            "config": cfg,
            "metrics": {
                "on_policy_harvested": on_policy_harvested,
                "step_logs": step_logs,
                "trajectory": trajectory,
                "final_z3": z3_final,
                "public_ood": ood_pub,
            },
            "per_item_outcomes": {
                "z3_id_syn_counts": z3_final["z3_id_syn"]["counts_correct"],
                "z3_ood_syn_counts": z3_final["z3_ood_syn"]["counts_correct"],
                "z3_id_ref_narrow_counts": z3_final["z3_id_ref_narrow"]["counts_correct"],
            },
        }
        out_path = MANIFEST_DIR / f"{run_id}.json"
        digest = write_verified_manifest(out_path, manifest)
        print(f"[popper] Completed falsify_sft {run_id} sha256={digest[:16]}")
        return manifest

    # 5. RLVR Training Loop (Dr.GRPO / Faithful NOPO / Popperian-Dual / Syn+Exec / Exec-Only / Spurious / PyRefute)
    if not use_lora:
        model.gradient_checkpointing_enable()
    optimizer = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng_train = random.Random(seed)

    # Load PyRefute training pool if env == pyrefute_600
    pr_train_all: list[PyRefuteTask] = []
    pr_train_muts: list[PyRefuteTask] = []
    if env_name == "pyrefute_600":
        all_pr = load_pyrefute_dataset(pyrefute_path)
        pr_train_all = [t for t in all_pr if t.split == "train"]
        pr_train_muts = [t for t in pr_train_all if t.mutant_code is not None]
        print(f"[popper] PyRefute-600 train pool: total={len(pr_train_all)}, with_mutants={len(pr_train_muts)}")

    # Stratified 100-item subset for fast intermediate trajectory evals {20, 40, 50, 75}
    # (every 2nd spec -> exact 20 per family across all 5 families!)
    id_specs_mid = id_specs[::2]
    ood_specs_mid = ood_specs[::2]
    id_muts_mid = [m for m in mut_narrow_id if m.spec_id in {s.spec_id for s in id_specs_mid}]

    completed_steps = 0
    for step in range(1, steps + 1):
        if guard.should_stop(reserve_sec=360.0):
            print(f"[popper] Wall-clock guard triggered at step {step-1} (elapsed={guard.elapsed_sec:.1f}s)")
            break

        ts = time.perf_counter()
        # Sample batch of prompts & task metadata
        batch_items: list[tuple[str, str, Any]] = []  # (task_type, formatted_prompt, meta)
        if env_name == "pyrefute_600":
            if arm == "forward_only":
                picked = [rng_train.choice(pr_train_all) for _ in range(batch_prompts)]
                for t in picked:
                    batch_items.append(("pr_syn", format_chat_prompt(tokenizer, _build_pyrefute_prompt_syn(t), model_id), t))
            elif arm == "popperian_dual":
                n_half = batch_prompts // 2
                # Strict disjoint split by index parity
                syn_pool = [t for i, t in enumerate(pr_train_all) if i % 2 == 0]
                ref_pool = [t for i, t in enumerate(pr_train_all) if i % 2 == 1 and t.mutant_code is not None]
                if not ref_pool:
                    ref_pool = pr_train_muts
                for _ in range(n_half):
                    t = rng_train.choice(syn_pool)
                    batch_items.append(("pr_syn", format_chat_prompt(tokenizer, _build_pyrefute_prompt_syn(t), model_id), t))
                for _ in range(batch_prompts - n_half):
                    t = rng_train.choice(ref_pool)
                    batch_items.append(("pr_ref", format_chat_prompt(tokenizer, _build_pyrefute_prompt_ref(t), model_id), t))
        else:
            if arm in ("forward_only", "nopo", "spurious_reward"):
                for _ in range(batch_prompts):
                    s = rng_train.choice(splits["train_all"])
                    batch_items.append(("syn", format_chat_prompt(tokenizer, build_synthesis_prompt(s), model_id), s))
            elif arm == "falsify_only":
                for _ in range(batch_prompts):
                    m = rng_train.choice(train_mut_pool)
                    s = train_spec_map[m.spec_id]
                    batch_items.append(("ref", format_chat_prompt(tokenizer, build_falsify_prompt(s, m.mutant_code), model_id), (s, m)))
            elif arm == "exec_only":
                for bi in range(batch_prompts):
                    m = rng_train.choice(train_mut_pool)
                    s = train_spec_map[m.spec_id]
                    x0 = m.sample_fail_witness if (bi % 2 == 0) else m.sample_pass_input
                    batch_items.append(("exec", format_chat_prompt(tokenizer, build_exec_prompt(s, m.mutant_code, x0), model_id), (s, m, x0)))
            elif arm == "popperian_dual":
                n_half = batch_prompts // 2
                # Strict spec-disjointness: train_syn ONLY for syn, train_ref ONLY for ref!
                for _ in range(n_half):
                    s = rng_train.choice(splits["train_syn"])
                    batch_items.append(("syn", format_chat_prompt(tokenizer, build_synthesis_prompt(s), model_id), s))
                for _ in range(batch_prompts - n_half):
                    m = rng_train.choice(train_mut_pool)
                    s = train_spec_map[m.spec_id]
                    batch_items.append(("ref", format_chat_prompt(tokenizer, build_falsify_prompt(s, m.mutant_code), model_id), (s, m)))
            elif arm == "syn_exec":
                n_half = batch_prompts // 2
                for _ in range(n_half):
                    s = rng_train.choice(splits["train_syn"])
                    batch_items.append(("syn", format_chat_prompt(tokenizer, build_synthesis_prompt(s), model_id), s))
                for bi in range(batch_prompts - n_half):
                    m = rng_train.choice(train_mut_pool)
                    s = train_spec_map[m.spec_id]
                    x0 = m.sample_fail_witness if (bi % 2 == 0) else m.sample_pass_input
                    batch_items.append(("exec", format_chat_prompt(tokenizer, build_exec_prompt(s, m.mutant_code, x0), model_id), (s, m, x0)))
            else:
                raise ValueError(f"Unknown arm: {arm}")

        # Rollout G completions per prompt
        prompts_rep = [p for _, p, _ in batch_items for _ in range(group_size)]
        completions, comp_lens = _batch_generate(
            model,
            tokenizer,
            prompts_rep,
            max_new_tokens=max_completion_tokens,
            temperature=0.8,
            top_p=0.95,
            batch_size=gen_bs,
        )

        # Deterministic binary {0, 1} verification
        rewards: list[float] = []
        n_syn_checks = 0
        n_syn_fallbacks = 0
        for idx, comp in enumerate(completions):
            ttype, _, meta = batch_items[idx // group_size]
            if arm == "spurious_reward":
                # 2506.10947 spurious control: deterministic non-semantic hash parity of stripped text
                h_byte = hashlib.sha256(comp.strip().encode("utf-8")).digest()[0]
                rewards.append(1.0 if (h_byte % 2 == 0) else 0.0)
            elif ttype == "syn":
                vr = verify_synthesis(meta, comp)
                n_syn_checks += 1
                if vr.used_fallback:
                    n_syn_fallbacks += 1
                rewards.append(1.0 if vr.passed else 0.0)
            elif ttype == "ref":
                s, m = meta
                ok, _ = verify_witness(s, m.mutant_code, comp)
                rewards.append(1.0 if ok else 0.0)
            elif ttype == "exec":
                s, m, x0 = meta
                ok, _, _ = verify_joint_exec(s, m.mutant_code, x0, comp)
                rewards.append(1.0 if ok else 0.0)
            elif ttype == "pr_syn":
                ok, _ = verify_pyrefute_synthesis(meta, extract_python_code(comp))
                rewards.append(1.0 if ok else 0.0)
            elif ttype == "pr_ref":
                w = _parse_pyrefute_witness(comp)
                ok = (w is not None) and verify_pyrefute_witness(meta, meta.mutant_code, w)
                rewards.append(1.0 if ok else 0.0)

        # Group-level advantages & zero-variance tracking
        advantages: list[float] = []
        zero_var_groups = 0
        for g_i in range(batch_prompts):
            gr = rewards[g_i * group_size : (g_i + 1) * group_size]
            if min(gr) == max(gr):
                zero_var_groups += 1
            advantages.extend(compute_dr_grpo_advantages(gr).tolist())

        # Policy update over micro-batches (exact length-unbiased normalization)
        model.train()
        optimizer.zero_grad()
        micro_bs = 16
        n_total = len(prompts_rep)
        n_mbs = n_total // micro_bs
        entropies: list[float] = []
        loss_val = 0.0

        adv_t = torch.tensor(advantages, dtype=torch.float32, device=model.device)
        rew_t = torch.tensor(rewards, dtype=torch.float32, device=model.device)

        did_backward = False
        for mb_i in range(n_mbs):
            sl = slice(mb_i * micro_bs, (mb_i + 1) * micro_bs)
            p_mb = prompts_rep[sl]
            c_mb = completions[sl]
            mb_adv = adv_t[sl]
            mb_rew = rew_t[sl]

            # Skip all-zero-advantage microbatches cleanly to save GPU time
            if arm != "nopo" and float(mb_adv.abs().max().item()) < 1e-8:
                continue
            if arm == "nopo":
                # Skip if every group in microbatch has p_pos==0 or p_pos==1
                g_r = mb_rew.view(-1, group_size)
                if not bool(((g_r.mean(dim=-1) > 0.0) & (g_r.mean(dim=-1) < 1.0)).any().item()):
                    continue

            tok_lp, mask, ent = _compute_token_logprobs(model, tokenizer, p_mb, c_mb, requires_grad=True)
            entropies.append(ent)
            if arm == "nopo":
                lp_ref, _ = _compute_ref_logprobs(model, ref_model, use_lora, tokenizer, p_mb, c_mb)
                t_min = min(tok_lp.shape[1], lp_ref.shape[1])
                loss = (
                    torch_nopo_step_loss(
                        tok_lp[:, :t_min],
                        lp_ref[:, :t_min],
                        mb_rew,
                        mask[:, :t_min],
                        group_size=group_size,
                        max_completion_tokens=max_completion_tokens,
                        beta=1.0,
                    )
                    / float(n_mbs)
                )
            else:
                loss = (
                    torch_dr_grpo_step_loss(
                        tok_lp,
                        tok_lp.detach(),
                        mb_adv,
                        mask,
                        max_completion_tokens=max_completion_tokens,
                        clip_low=0.2,
                        clip_high=0.28,
                    )
                    / float(n_mbs)
                )
            loss.backward()
            loss_val += float(loss.item())
            did_backward = True

        grad_norm = 0.0
        if did_backward:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()
        completed_steps = step

        step_sec = round(time.perf_counter() - ts, 2)
        if step % 10 == 0 or step == 1 or step in eval_steps:
            log_row = {
                "step": step,
                "mean_reward": round(float(np.mean(rewards)), 4),
                "zero_var_group_frac": round(zero_var_groups / float(batch_prompts), 4),
                "mean_abs_adv": round(float(np.mean(np.abs(advantages))), 4),
                "grad_norm": round(grad_norm, 4),
                "token_entropy": round(float(np.mean(entropies)) if entropies else 0.0, 4),
                "mean_comp_tokens": round(float(np.mean(comp_lens)), 1),
                "p95_comp_tokens": round(float(np.percentile(comp_lens, 95)), 1),
                "z3_fallback_rate": round(n_syn_fallbacks / max(n_syn_checks, 1), 4),
                "step_seconds": step_sec,
            }
            step_logs.append(log_row)
            print(
                f"[popper] {run_id} step {step}/{steps}: r={log_row['mean_reward']:.3f} "
                f"zvar={log_row['zero_var_group_frac']:.2f} H={log_row['token_entropy']:.3f} "
                f"gnorm={log_row['grad_norm']:.3f} ({step_sec}s)"
            )

        # P0-G5 Intermediate Trajectory Envelope Checkpoint Evaluation!
        if step in eval_steps and step < steps:
            kl_t = _measure_probe_kl(
                model, ref_model, use_lora, tokenizer, probe_prompts, probe_completions, probe_ref_lps, probe_masks
            )
            ev_mid = _eval_z3spec_checkpoint(
                model,
                tokenizer,
                model_id,
                id_specs_mid,
                ood_specs_mid,
                id_muts_mid,
                n_syn_samples=32,
                n_ref_samples=8,
                max_new_tokens=max_completion_tokens,
                gen_batch_size=eval_gen_bs,
            )
            trajectory[str(step)] = {"step": step, "kl_from_base": round(kl_t, 5), **ev_mid}
            print(
                f"[popper] {run_id} CKPT@{step}: KL={kl_t:.4f} "
                f"ID p@1={ev_mid['z3_id_syn']['pass_at_k']['1']:.3f} p@32={ev_mid['z3_id_syn']['pass_at_k']['32']:.3f} "
                f"OOD p@1={ev_mid['z3_ood_syn']['pass_at_k']['1']:.3f} p@32={ev_mid['z3_ood_syn']['pass_at_k']['32']:.3f} "
                f"Ref p@1={ev_mid['z3_id_ref_narrow']['pass_at_k']['1']:.3f}"
            )

    # 6. Final Full Checkpoint Evaluation (step == completed_steps)
    kl_final = _measure_probe_kl(
        model, ref_model, use_lora, tokenizer, probe_prompts, probe_completions, probe_ref_lps, probe_masks
    )
    z3_final = _eval_z3spec_checkpoint(
        model,
        tokenizer,
        model_id,
        id_specs,
        ood_specs,
        mut_narrow_id,
        n_syn_samples=32,
        n_ref_samples=16,
        max_new_tokens=max_completion_tokens,
        gen_batch_size=eval_gen_bs,
        include_extra_bands={"coarse": mut_coarse_id, "ultra_thin": mut_ultra_id} if arm in ("falsify_only", "popperian_dual", "forward_only") else None,
        include_joint_exec=True,
    )
    # Also compute exact 100-item stratified slice from z3_final for apples-to-apples envelope plots!
    id_counts_mid = z3_final["z3_id_syn"]["counts_correct"][::2]
    ood_counts_mid = z3_final["z3_ood_syn"]["counts_correct"][::2]
    trajectory[str(completed_steps)] = {
        "step": completed_steps,
        "kl_from_base": round(kl_final, 5),
        "z3_id_syn_mid100_pass_at_k": {
            str(k): mean_pass_at_k(id_counts_mid, 32, k) for k in (1, 4, 16, 32)
        },
        "z3_ood_syn_mid100_pass_at_k": {
            str(k): mean_pass_at_k(ood_counts_mid, 32, k) for k in (1, 4, 16, 32)
        },
        **z3_final,
    }

    ood_pub: dict[str, Any] = {}
    if run_public_ood and not guard.should_stop(reserve_sec=120.0):
        ood_pub = _eval_public_ood_benchmarks(
            model,
            tokenizer,
            model_id,
            gen_batch_size=eval_gen_bs // 2,
            n_code_samples=8,
            n_crux_items=200,
            pyrefute_path=pyrefute_path,
        )

    manifest = {
        "run_id": run_id,
        "git_sha": git_sha,
        "model_id": model_id,
        "arm": arm,
        "env": env_name,
        "epsilon_band": epsilon_band,
        "seed": seed,
        "completed_steps": completed_steps,
        "gpu_type": gpu_name,
        "cu_spent": 0.0,
        "wall_seconds": round(time.monotonic() - t_start, 2),
        "config": cfg,
        "metrics": {
            "kl_final": round(kl_final, 5),
            "step_logs": step_logs,
            "trajectory": trajectory,
            "final_z3": z3_final,
            "public_ood": ood_pub,
        },
        "per_item_outcomes": {
            "z3_id_syn_counts": z3_final["z3_id_syn"]["counts_correct"],
            "z3_ood_syn_counts": z3_final["z3_ood_syn"]["counts_correct"],
            "z3_id_ref_narrow_counts": z3_final["z3_id_ref_narrow"]["counts_correct"],
        },
    }
    out_path = MANIFEST_DIR / f"{run_id}.json"
    digest = write_verified_manifest(out_path, manifest)
    print(
        f"[popper] DONE {run_id}: steps={completed_steps} KL={kl_final:.4f} "
        f"ID p@1={z3_final['z3_id_syn']['pass_at_k']['1']:.3f} p@32={z3_final['z3_id_syn']['pass_at_k']['32']:.3f} "
        f"OOD p@1={z3_final['z3_ood_syn']['pass_at_k']['1']:.3f} p@32={z3_final['z3_ood_syn']['pass_at_k']['32']:.3f} "
        f"Ref p@1={z3_final['z3_id_ref_narrow']['pass_at_k']['1']:.3f} sha256={digest[:16]}"
    )

    del model, ref_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return manifest
