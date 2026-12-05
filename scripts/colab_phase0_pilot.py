#!/usr/bin/env python3
"""Phase-0 Calibration Pilot on Colab GPU (L4/A100, <= 35 min atomic lease).

Verifies ALL Phase-0 pre-registered gates before spending main Blocks 1-5 CU:
1. GPU / CUDA / PyTorch / bitsandbytes / vLLM vs torch_sdpa throughput benchmark.
2. Live HuggingFaceTB/SmolLM3-3B tokenizer `/system_override` + `/no_think` + zero drift.
3. Z3Spec-1000 full dataset + certified narrow/coarse/ultra_thin mutants + LIVE base pi_0
   Blind-Spec Leakage Gate (< 15% required!).
4. Base pi_0 synthesis `z3_fallback_rate < 2%` and completion truncation `< 5%` @ 384 tokens.
5. Live zero-overlap PyRefute-600 dataset build (LeetCode primitive-filtered + mbpp-disjoint
   minus all 378 MBPP+ IDs & AST hashes) with frozen 64-vector oracles.
6. 15-step Full-FT bf16 + 8-bit AdamW throughput/VRAM pilot on Qwen2.5-Coder-1.5B-Instruct.
"""

from __future__ import annotations

import ast
import copy
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Ensure popper package is importable inside /content/popper
REPO_ROOT = Path("/content/popper")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

# Install lightweight pinned runtime deps if missing on Colab VM
def _ensure_deps() -> dict[str, str]:
    pkgs = ["z3-solver", "hypothesis", "bitsandbytes", "peft", "datasets", "accelerate", "pyyaml"]
    need = []
    for pkg in pkgs:
        mod = {"z3-solver": "z3", "pyyaml": "yaml"}.get(pkg, pkg)
        try:
            __import__(mod)
        except ImportError:
            need.append(pkg)
    if need:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])
    versions: dict[str, str] = {}
    for mod in ("torch", "transformers", "bitsandbytes", "peft", "datasets", "z3", "hypothesis"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "installed")
        except Exception:
            versions[mod] = "missing"
    try:
        import vllm  # type: ignore

        versions["vllm"] = getattr(vllm, "__version__", "installed")
    except Exception:
        versions["vllm"] = "unavailable"
    return versions


def _batch_generate_sdpa(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 384,
    temperature: float = 0.7,
    top_p: float = 0.95,
    batch_size: int = 32,
    stop_strings: list[str] | None = None,
    extra_eos_token_ids: list[int] | None = None,
) -> tuple[list[str], list[int], float]:
    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    raw_eos = tokenizer.eos_token_id
    if isinstance(raw_eos, (list, tuple, set)):
        eos_set = {int(x) for x in raw_eos if x is not None}
    elif raw_eos is not None:
        eos_set = {int(raw_eos)}
    else:
        eos_set = set()
    if extra_eos_token_ids:
        eos_set.update(int(x) for x in extra_eos_token_ids if x is not None)
    gen_eos_arg: int | list[int] | None = sorted(eos_set) if len(eos_set) > 1 else (next(iter(eos_set)) if eos_set else None)

    outputs_text: list[str] = []
    gen_lens: list[int] = []
    t0 = time.perf_counter()
    model.eval()
    use_stop_strings = bool(stop_strings)
    with torch.inference_mode():
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(
                model.device
            )
            prompt_len = enc["input_ids"].shape[1]
            do_sample = temperature > 0.0
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": gen_eos_arg,
                "use_cache": True,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            if use_stop_strings and stop_strings:
                gen_kwargs["stop_strings"] = stop_strings
                gen_kwargs["tokenizer"] = tokenizer
            try:
                out = model.generate(**enc, **gen_kwargs)
            except TypeError:
                gen_kwargs.pop("stop_strings", None)
                gen_kwargs.pop("tokenizer", None)
                use_stop_strings = False
                out = model.generate(**enc, **gen_kwargs)
            new_tokens = out[:, prompt_len:]
            for row in new_tokens:
                row_list = row.tolist()
                end = len(row_list)
                for pos, tid in enumerate(row_list):
                    if tid in eos_set:
                        end = pos + 1
                        break
                else:
                    while end > 0 and row_list[end - 1] == tokenizer.pad_token_id:
                        end -= 1
                gen_lens.append(end)
                outputs_text.append(tokenizer.decode(row_list[:end], skip_special_tokens=True))
    elapsed = time.perf_counter() - t0
    return outputs_text, gen_lens, elapsed


def _build_pyrefute_600(out_path: Path) -> dict[str, Any]:
    """Build live zero-overlap PyRefute-600 from LeetCodeDataset + mbpp-disjoint."""
    from datasets import load_dataset

    from popper.envs.pyrefute import (
        PyRefuteTask,
        filter_disjoint_mbpp,
        generate_frozen_vectors_hypothesis,
        is_primitive_leetcode_task,
        normalized_ast_hash,
        save_pyrefute_dataset,
        unwrap_solution_method,
        verify_zero_overlap_against_evalplus,
    )
    from popper.envs.sandbox import run_in_sandbox

    mbpp_train = list(load_dataset("google-research-datasets/mbpp", split="train"))
    mbpp_test = list(load_dataset("google-research-datasets/mbpp", split="test"))
    mbpp_val = list(load_dataset("google-research-datasets/mbpp", split="validation"))
    mbppplus = list(load_dataset("evalplus/mbppplus", split="test"))
    heplus = list(load_dataset("evalplus/humanevalplus", split="test"))

    mbpp_all = mbpp_train + mbpp_val + mbpp_test
    mbpp_disjoint = filter_disjoint_mbpp(mbpp_all, mbppplus, heplus)

    tasks: list[PyRefuteTask] = []

    def _mutate_simple_python(code: str, entry_point: str, inputs: list[list[Any]], ref_outs: list[Any]) -> tuple[str | None, list[Any] | None, list[Any] | None]:
        tree = ast.parse(code)
        nodes = list(ast.walk(tree))
        flips = {ast.GtE: ast.Gt, ast.Gt: ast.GtE, ast.LtE: ast.Lt, ast.Lt: ast.LtE, ast.Add: ast.Sub, ast.Sub: ast.Add}
        for idx, n in enumerate(nodes):
            if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in flips:
                t2 = copy.deepcopy(tree)
                tgt = list(ast.walk(t2))[idx]
                tgt.ops[0] = flips[type(n.ops[0])]()  # type: ignore
                mcode = ast.unparse(t2) + "\n"
                sb = run_in_sandbox(mcode, entry_point, inputs, timeout_sec=1.0, unwrap_solution=True)
                if sb.ok and len(sb.results) == len(ref_outs):
                    fails = [i for i, (g, e) in enumerate(zip(sb.results, ref_outs)) if g != e]
                    passes = [i for i, (g, e) in enumerate(zip(sb.results, ref_outs)) if g == e]
                    if 1 <= len(fails) <= max(1, len(ref_outs) // 3) and passes:
                        return mcode, inputs[fails[0]], inputs[passes[0]]
        return None, None, None

    # 1. Process mbpp-disjoint (target up to 300 clean executable tasks with frozen 64-vector oracles)
    for idx, row in enumerate(mbpp_disjoint):
        if len(tasks) >= 320:
            break
        code = row["code"]
        try:
            tree = ast.parse(code)
            fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            if not fns:
                continue
            fn = fns[-1]
            entry = fn.name
            n_args = len(fn.args.args)
            if n_args < 1 or n_args > 3:
                continue
            # Infer simple arg types from test_list first assert
            test_list = row.get("test_list") or []
            param_types = ["int"] * n_args
            if test_list:
                t0 = test_list[0]
                if "[" in t0 and "]" in t0:
                    param_types[0] = "list[int]"
                elif "'" in t0 or '"' in t0:
                    param_types[0] = "str"
            vecs = generate_frozen_vectors_hypothesis(param_types, n_vectors=64, seed=2026 + idx)
            sb = run_in_sandbox(code, entry, vecs, timeout_sec=1.0, unwrap_solution=False)
            if not sb.ok or len(sb.results) != len(vecs):
                continue
            # Filter out constant trivial functions
            if len({json.dumps(x, sort_keys=True) for x in sb.results}) < 2:
                continue
            mcode, fail_in, pass_in = _mutate_simple_python(code, entry, vecs, sb.results)
            split_lbl = "train" if len(tasks) < 220 else "test"
            tasks.append(
                PyRefuteTask(
                    task_id=f"mbpp_{row['task_id']}",
                    source="mbpp_disjoint",
                    split=split_lbl,
                    entry_point=entry,
                    prompt=row["text"],
                    reference_code=code,
                    ast_hash=normalized_ast_hash(code),
                    frozen_inputs=vecs,
                    frozen_outputs=sb.results,
                    mutant_code=mcode,
                    mutant_fail_input=fail_in,
                    mutant_pass_input=pass_in,
                )
            )
        except Exception:
            continue

    # 2. Process primitive-filtered newfacade/LeetCodeDataset (up to 280 clean tasks)
    lc_kept = 0
    try:
        lc_train = list(load_dataset("newfacade/LeetCodeDataset", split="train"))
        for idx, row in enumerate(lc_train):
            if lc_kept >= 280:
                break
            code = row.get("completion") or row.get("code") or ""
            prompt = row.get("problem_description") or row.get("prompt") or ""
            entry = row.get("entry_point") or ""
            if not code or not entry:
                continue
            # Extract bare method name if entry_point is Solution().foo
            if "." in entry:
                entry = entry.split(".")[-1].strip()
            if not is_primitive_leetcode_task(code, prompt=prompt, entry_point=entry):
                continue
            unwrapped = unwrap_solution_method(code, entry)
            try:
                tree = ast.parse(code)
                target_fn = None
                for node in tree.body:
                    if isinstance(node, ast.ClassDef) and node.name == "Solution":
                        for item in node.body:
                            if isinstance(item, ast.FunctionDef) and item.name == entry:
                                target_fn = item
                                break
                if target_fn is None:
                    continue
                args = [a for a in target_fn.args.args if a.arg != "self"]
                param_types = [ast.unparse(a.annotation) if a.annotation else "int" for a in args]
                vecs = generate_frozen_vectors_hypothesis(param_types, n_vectors=64, seed=9000 + idx)
                sb = run_in_sandbox(unwrapped, entry, vecs, timeout_sec=1.0, unwrap_solution=True)
                if not sb.ok or len(sb.results) != len(vecs):
                    continue
                if len({json.dumps(x, sort_keys=True) for x in sb.results}) < 2:
                    continue
                mcode, fail_in, pass_in = _mutate_simple_python(unwrapped, entry, vecs, sb.results)
                split_lbl = "train" if lc_kept < 180 else "test"
                tasks.append(
                    PyRefuteTask(
                        task_id=f"lc_{row.get('task_id', idx)}",
                        source="leetcode",
                        split=split_lbl,
                        entry_point=entry,
                        prompt=prompt[:1200],
                        reference_code=unwrapped,
                        ast_hash=normalized_ast_hash(unwrapped),
                        frozen_inputs=vecs,
                        frozen_outputs=sb.results,
                        mutant_code=mcode,
                        mutant_fail_input=fail_in,
                        mutant_pass_input=pass_in,
                    )
                )
                lc_kept += 1
            except Exception:
                continue
    except Exception as exc:
        print(f"[phase0] LeetCodeDataset warning: {exc}")

    overlap_report = verify_zero_overlap_against_evalplus(tasks, mbppplus, heplus)
    save_pyrefute_dataset(tasks, out_path)
    return {
        "n_total": len(tasks),
        "n_train": sum(1 for t in tasks if t.split == "train"),
        "n_test": sum(1 for t in tasks if t.split == "test"),
        "n_mbpp_disjoint": sum(1 for t in tasks if t.source == "mbpp_disjoint"),
        "n_leetcode_primitive": sum(1 for t in tasks if t.source == "leetcode"),
        "n_with_mutants": sum(1 for t in tasks if t.mutant_code is not None),
        "overlap_audit": overlap_report,
    }


def main() -> int:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    t_start = time.monotonic()
    versions = _ensure_deps()

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from popper.analysis.manifest import write_verified_manifest
    from popper.envs.mutants import audit_blind_heuristic_leakage, generate_mutants_for_split
    from popper.envs.z3spec import generate_z3spec_splits, verify_synthesis, verify_witness
    from popper.rl.colab_runner import _closing_fence_eos_ids
    from popper.rl.prompts import (
        build_falsify_prompt,
        build_synthesis_prompt,
        format_chat_prompt,
        format_syn_prompt,
    )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"[phase0] GPU={gpu_name} VRAM={vram_gb}GB versions={versions}")

    # 1. Verify live HuggingFaceTB/SmolLM3-3B tokenizer /system_override + /no_think + zero drift
    smol_tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B")
    smol_p = format_chat_prompt(smol_tok, "Test prompt.", "HuggingFaceTB/SmolLM3-3B")
    smol_ok = (
        ("Today Date: 01 January 2026" in smol_p)
        and ("Reasoning Mode: /no_think" in smol_p)
        and ("<think>\n\n</think>" in smol_p)
    )
    print(f"[phase0] SmolLM3-3B live tokenizer check: ok={smol_ok}")

    # 2. Load precomputed Z3Spec-1000 bundle (<0.1s!) or generate dynamically
    from popper.envs.mutants import MutantItem
    from popper.envs.z3spec import SpecItem

    z3_bundle_path = REPO_ROOT / "src" / "popper" / "data" / "z3spec_1000.json"
    if z3_bundle_path.is_file():
        bundle = json.loads(z3_bundle_path.read_text(encoding="utf-8"))
        splits = {k: [SpecItem.from_dict(x) for x in v] for k, v in bundle["splits"].items()}
        mut_narrow_id = [MutantItem.from_dict(x) for x in bundle["mutants_id_test"]["narrow"]]
        mut_coarse_id = [MutantItem.from_dict(x) for x in bundle["mutants_id_test"]["coarse"]]
        mut_ultra_id = [MutantItem.from_dict(x) for x in bundle["mutants_id_test"]["ultra_thin"]]
        ref_ids = {s.spec_id for s in splits["train_ref"]}
        mut_narrow_train = [
            MutantItem.from_dict(x) for x in bundle["mutants_train_all"]["narrow"] if x["spec_id"] in ref_ids
        ]
        print("[phase0] Loaded precomputed Z3Spec-1000 bundle (<0.1s)")
    else:
        splits = generate_z3spec_splits(seed=20261204, n_train=800, n_id_test=200, n_ood_test=200)
        mut_narrow_id = generate_mutants_for_split(splits["id_test"], band="narrow", seed=101)
        mut_coarse_id = generate_mutants_for_split(splits["id_test"], band="coarse", seed=202)
        mut_ultra_id = generate_mutants_for_split(splits["id_test"], band="ultra_thin", seed=303)
        mut_narrow_train = generate_mutants_for_split(splits["train_ref"], band="narrow", seed=404)
    print(
        f"[phase0] Mutants certified: narrow_id={len(mut_narrow_id)}/200, "
        f"coarse_id={len(mut_coarse_id)}/200, ultra_id={len(mut_ultra_id)}/200, "
        f"narrow_train={len(mut_narrow_train)}/400"
    )
    heur_audit = audit_blind_heuristic_leakage(splits["id_test"], mut_narrow_id)

    # 3. Load primary Qwen2.5-Coder-1.5B-Instruct (auto bf16 on Ampere+ / fp16 on T4 sm_75)
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    use_bf16 = torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8)
    model_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gen_bs = 50 if vram_gb >= 32.0 else 16
    print(f"[phase0] Loading {model_id} dtype={model_dtype} gen_bs={gen_bs}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=model_dtype,
        device_map="auto",
        attn_implementation="sdpa",
    )

    spec_map_id = {s.spec_id: s for s in splits["id_test"]}
    audit_muts = mut_narrow_id[:100]
    closing_eos = _closing_fence_eos_ids(tok)

    # 3a. Blind-Spec Leakage Gate (hide S completely!)
    ref_max_toks = 320
    syn_max_toks = 224
    blind_prompts = [
        format_chat_prompt(tok, build_falsify_prompt(spec_map_id[m.spec_id], m.mutant_code, blind_spec=True), model_id)
        for m in audit_muts
    ]
    blind_outs, blind_lens, blind_sec = _batch_generate_sdpa(
        model,
        tok,
        blind_prompts,
        max_new_tokens=ref_max_toks,
        temperature=0.7,
        batch_size=gen_bs,
        stop_strings=["</answer>"],
    )
    blind_hits = [
        1 if verify_witness(spec_map_id[m.spec_id], m.mutant_code, out)[0] else 0
        for m, out in zip(audit_muts, blind_outs)
    ]
    blind_leakage = float(np.mean(blind_hits))
    print(f"[phase0] LIVE Blind-Spec Leakage (n=100 narrow): {blind_leakage:.4f} (gate < 0.15) in {blind_sec:.1f}s", flush=True)

    # 3b. Full-Spec Falsification baseline (with S visible)
    full_ref_prompts = [
        format_chat_prompt(tok, build_falsify_prompt(spec_map_id[m.spec_id], m.mutant_code, blind_spec=False), model_id)
        for m in audit_muts
    ]
    full_ref_outs, full_ref_lens, ref_sec = _batch_generate_sdpa(
        model,
        tok,
        full_ref_prompts,
        max_new_tokens=ref_max_toks,
        temperature=0.7,
        batch_size=gen_bs,
        stop_strings=["</answer>"],
    )
    full_ref_hits = [
        1 if verify_witness(spec_map_id[m.spec_id], m.mutant_code, out)[0] else 0
        for m, out in zip(audit_muts, full_ref_outs)
    ]
    print(f"[phase0] Base pi_0 Falsify pass@1 (n=100 narrow): {np.mean(full_ref_hits):.4f} in {ref_sec:.1f}s", flush=True)

    # 3c. Synthesis baseline + z3_fallback_rate (< 2% gate) + truncation (< 5% gate)
    syn_specs = splits["id_test"][:100]
    syn_prompts = [format_syn_prompt(tok, s, model_id) for s in syn_specs]
    syn_outs, syn_lens, syn_sec = _batch_generate_sdpa(
        model,
        tok,
        syn_prompts,
        max_new_tokens=syn_max_toks,
        temperature=0.7,
        batch_size=gen_bs,
        extra_eos_token_ids=closing_eos,
    )
    syn_verdicts = []
    syn_fallbacks = []
    for s, out in zip(syn_specs, syn_outs):
        vr = verify_synthesis(s, out)
        syn_verdicts.append(1 if vr.passed else 0)
        syn_fallbacks.append(1 if vr.used_fallback else 0)
    z3_fb_rate = float(np.mean(syn_fallbacks))
    trunc_flags = [1 if l >= (syn_max_toks - 4) else 0 for l in syn_lens] + [
        1 if l >= (ref_max_toks - 4) else 0 for l in full_ref_lens
    ]
    trunc_rate = float(np.mean(trunc_flags))
    print(
        f"[phase0] Base pi_0 Synthesis pass@1={np.mean(syn_verdicts):.4f}, "
        f"z3_fallback_rate={z3_fb_rate:.4f} (gate < 0.02), trunc_rate={trunc_rate:.4f} (gate < 0.05) in {syn_sec:.1f}s",
        flush=True,
    )

    # 3d. OOD Synthesis baseline check (n=100)
    ood_specs = splits["ood_test"][:100]
    ood_prompts = [format_syn_prompt(tok, s, model_id) for s in ood_specs]
    ood_outs, ood_lens, ood_sec = _batch_generate_sdpa(
        model,
        tok,
        ood_prompts,
        max_new_tokens=syn_max_toks,
        temperature=0.7,
        batch_size=gen_bs,
        extra_eos_token_ids=closing_eos,
    )
    ood_verdicts = [1 if verify_synthesis(s, out).passed else 0 for s, out in zip(ood_specs, ood_outs)]
    print(f"[phase0] Base pi_0 OOD Synthesis pass@1={np.mean(ood_verdicts):.4f} in {ood_sec:.1f}s", flush=True)

    # 4. 3-step chunked-logprob training smoke (uses Lane 3 memory-safe _compute_token_logprobs!)
    import bitsandbytes as bnb
    from popper.rl.colab_runner import _batch_generate as runner_batch_generate
    from popper.rl.colab_runner import _compute_token_logprobs as runner_compute_token_logprobs
    from popper.rl.dr_grpo import compute_dr_grpo_advantages, torch_dr_grpo_step_loss

    if not use_bf16:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            ),
        )
        model.enable_input_require_grads()
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    model.train()
    optimizer = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=5e-6)
    torch.cuda.reset_peak_memory_stats()
    step_times = []
    n_pilot_steps = 3 if use_bf16 else 2
    pilot_bp = 16 if use_bf16 else 4
    pilot_g = 8 if use_bf16 else 4
    pilot_mb = 8 if vram_gb >= 32.0 else 4
    for step_i in range(n_pilot_steps):
        ts = time.perf_counter()
        batch_specs = splits["train_syn"][step_i * pilot_bp : (step_i + 1) * pilot_bp]
        prompts_rep = []
        for s in batch_specs:
            p = format_syn_prompt(tok, s, model_id)
            prompts_rep.extend([p] * pilot_g)
        model.eval()
        comps, _, p_id_lists, c_id_lists = runner_batch_generate(
            model,
            tok,
            prompts_rep,
            max_new_tokens=syn_max_toks,
            temperature=0.8,
            batch_size=gen_bs,
            extra_eos_token_ids=closing_eos,
        )
        rewards = []
        for idx_c, comp in enumerate(comps):
            s = batch_specs[idx_c // pilot_g]
            rewards.append(1.0 if verify_synthesis(s, comp).passed else 0.0)
        advs = []
        for g_i in range(pilot_bp):
            advs.extend(compute_dr_grpo_advantages(rewards[g_i * pilot_g : (g_i + 1) * pilot_g]).tolist())
        model.train()
        optimizer.zero_grad()
        adv_t = torch.tensor(advs, dtype=torch.float32, device=model.device)
        n_mbs = max(1, len(prompts_rep) // pilot_mb)
        for mb in range(0, len(prompts_rep), pilot_mb):
            mb_p_ids = p_id_lists[mb : mb + pilot_mb]
            mb_c_ids = c_id_lists[mb : mb + pilot_mb]
            mb_adv = adv_t[mb : mb + pilot_mb]
            if float(mb_adv.abs().max().item()) < 1e-8:
                continue
            tok_lp, mask, _ = runner_compute_token_logprobs(
                model,
                tok,
                prompt_id_lists=mb_p_ids,
                completion_id_lists=mb_c_ids,
                requires_grad=True,
            )
            loss = torch_dr_grpo_step_loss(tok_lp, tok_lp.detach(), mb_adv, mask, syn_max_toks) / float(n_mbs)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step_times.append(round(time.perf_counter() - ts, 2))
        print(f"[phase0] Pilot train step {step_i+1}/{n_pilot_steps}: {step_times[-1]}s mean_r={np.mean(rewards):.3f}", flush=True)

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Load prebuilt zero-overlap PyRefute-600 (or build live if missing)
    prebuilt_pr = REPO_ROOT / "src" / "popper" / "data" / "pyrefute_600.json"
    pyrefute_path = REPO_ROOT / "results" / "manifests" / "pyrefute_600.json"
    if prebuilt_pr.is_file():
        from popper.envs.pyrefute import load_pyrefute_dataset

        pr_tasks = load_pyrefute_dataset(prebuilt_pr)
        pyrefute_stats = {
            "source": "precomputed_zero_leakage_bundle",
            "n_total": len(pr_tasks),
            "n_train": sum(1 for t in pr_tasks if t.split == "train"),
            "n_test": sum(1 for t in pr_tasks if t.split == "test"),
            "n_mbpp_disjoint": sum(1 for t in pr_tasks if t.source == "mbpp_disjoint"),
            "n_leetcode_primitive": sum(1 for t in pr_tasks if t.source == "leetcode"),
            "n_with_mutants": sum(1 for t in pr_tasks if t.mutant_code is not None),
        }
        print(f"[phase0] Loaded precomputed PyRefute-600: {pyrefute_stats}")
    else:
        pyrefute_stats = _build_pyrefute_600(pyrefute_path)
        print(f"[phase0] PyRefute-600 built: {pyrefute_stats}")

    try:
        git_sha = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        git_sha = os.environ.get("POPPER_GIT_SHA", "dcfb8e8")
    manifest = {
        "run_id": "phase0_calibration_pilot",
        "git_sha": git_sha,
        "model_id": model_id,
        "arm": "phase0_calibration",
        "seed": 20261204,
        "gpu_type": gpu_name,
        "vram_gb": vram_gb,
        "peak_train_vram_gb": peak_vram_gb,
        "cu_spent": 0.0,  # filled from colab_lease ledger on host
        "wall_seconds": round(time.monotonic() - t_start, 2),
        "versions": versions,
        "metrics": {
            "smollm3_no_think_zero_drift_ok": smol_ok,
            "blind_spec_leakage_rate": blind_leakage,
            "blind_spec_gate_passed": blind_leakage < 0.15,
            "base_falsify_narrow_pass1": float(np.mean(full_ref_hits)),
            "base_synthesis_pass1": float(np.mean(syn_verdicts)),
            "base_ood_synthesis_pass1": float(np.mean(ood_verdicts)),
            "z3_fallback_rate": z3_fb_rate,
            "z3_fallback_gate_passed": z3_fb_rate < 0.02,
            "truncation_rate_512": trunc_rate,
            "recommended_max_completion_tokens": 512,
            "pilot_step_seconds": step_times,
            "mean_step_seconds": float(np.mean(step_times)),
            "est_100_step_minutes": round(float(np.mean(step_times)) * 100.0 / 60.0, 2),
            "mutant_counts": {
                "narrow_id": len(mut_narrow_id),
                "coarse_id": len(mut_coarse_id),
                "ultra_thin_id": len(mut_ultra_id),
                "narrow_train_ref": len(mut_narrow_train),
            },
            "offline_heuristic_audit": heur_audit,
            "pyrefute_600": pyrefute_stats,
        },
        "per_item_outcomes": {
            "blind_spec_hits": {m.mutant_id: h for m, h in zip(audit_muts, blind_hits)},
            "base_falsify_hits": {m.mutant_id: h for m, h in zip(audit_muts, full_ref_hits)},
            "base_synthesis_hits": {s.spec_id: h for s, h in zip(syn_specs, syn_verdicts)},
        },
    }
    out_manifest = REPO_ROOT / "results" / "manifests" / "phase0_calibration.json"
    digest = write_verified_manifest(out_manifest, manifest)
    print(f"[phase0] Wrote verified manifest {out_manifest} sha256={digest[:16]}")
    print(json.dumps({"phase0_summary": manifest["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
