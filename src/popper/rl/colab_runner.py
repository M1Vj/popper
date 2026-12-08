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

import concurrent.futures
import contextlib
import gc
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterator, Sequence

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
try:
    from popper.eval.runner import (
        build_humaneval_plus_prompt,
        build_mbpp_plus_prompt,
        grade_humaneval_plus,
        grade_mbpp_plus,
    )
except ImportError:
    build_humaneval_plus_prompt = None  # type: ignore[assignment]
    build_mbpp_plus_prompt = None  # type: ignore[assignment]
    grade_humaneval_plus = None  # type: ignore[assignment]
    grade_mbpp_plus = None  # type: ignore[assignment]
from popper.rl.checkpoints import (
    WallClockGuard,
    atomic_write_json,
    capture_rng_state,
    restore_rng_state,
)
from popper.rl.dr_grpo import (
    compute_dr_grpo_advantages,
    compute_group_p_pos,
    torch_dr_grpo_step_loss,
    torch_nopo_step_loss,
    verify_joint_exec,
)
from popper.rl.prompts import (
    build_exec_prompt,
    build_falsify_prompt,
    build_synthesis_prompt,
    format_chat_prompt,
    format_syn_prompt,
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


_CLOSING_FENCE_EOS_CACHE: dict[int, list[int]] = {}


def _closing_fence_eos_ids(tokenizer: Any) -> list[int]:
    """Return token IDs representing a pure closing markdown code fence (```), cached per tokenizer."""
    key = id(tokenizer)
    cached = _CLOSING_FENCE_EOS_CACHE.get(key)
    if cached is not None:
        return cached
    ids: list[int] = []
    try:
        vocab = tokenizer.get_vocab()
        for tok_str, tid in vocab.items():
            if "`" not in tok_str:
                continue
            dec = tokenizer.decode([int(tid)], skip_special_tokens=True)
            if dec.strip() == "```":
                ids.append(int(tid))
    except Exception:
        pass
    ids = sorted(set(ids))
    _CLOSING_FENCE_EOS_CACHE[key] = ids
    return ids


_CODE_FENCE_DEF_RE = re.compile(r"```(?:python|py)?\s*\n.*?\bdef\s+.*?```", re.DOTALL)


def _trim_ids_to_code_fence(tokenizer: Any, c_ids: list[int]) -> tuple[list[int], str]:
    """Trim exact generated token IDs to the shortest prefix closing a ```...def...``` block."""
    txt = tokenizer.decode(c_ids, skip_special_tokens=True)
    if not c_ids or "def " not in txt or txt.count("```") < 2 or not _CODE_FENCE_DEF_RE.search(txt):
        return c_ids, txt
    lo, hi = 1, len(c_ids)
    while lo < hi:
        mid = (lo + hi) // 2
        pre = tokenizer.decode(c_ids[:mid], skip_special_tokens=True)
        if "def " in pre and pre.count("```") >= 2 and _CODE_FENCE_DEF_RE.search(pre):
            hi = mid
        else:
            lo = mid + 1
    trimmed = c_ids[:lo]
    return trimmed, tokenizer.decode(trimmed, skip_special_tokens=True)


def _trim_ids_to_tag(tokenizer: Any, c_ids: list[int], tag: str) -> tuple[list[int], str]:
    """Trim exact generated token IDs to the shortest prefix whose decoded text contains `tag`."""
    txt = tokenizer.decode(c_ids, skip_special_tokens=True)
    tag_l = tag.lower()
    if tag_l not in txt.lower() or not c_ids:
        return c_ids, txt
    lo, hi = 1, len(c_ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if tag_l in tokenizer.decode(c_ids[:mid], skip_special_tokens=True).lower():
            hi = mid
        else:
            lo = mid + 1
    trimmed = c_ids[:lo]
    return trimmed, tokenizer.decode(trimmed, skip_special_tokens=True)


def _batch_generate(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 384,
    temperature: float = 0.7,
    top_p: float = 0.95,
    batch_size: int = 128,
    stop_strings: list[str] | None = None,
    stop_on_code_fence: bool = False,
    row_stop_modes: Sequence[str] | None = None,
    extra_eos_token_ids: Sequence[int] | None = None,
) -> tuple[list[str], list[int], list[list[int]], list[list[int]]]:
    """Batched generation returning `(texts, lengths, prompt_id_lists, completion_id_lists)`.

    Preserves exact on-policy token IDs in `completion_id_lists` (zero re-tokenization / zero BPE drift).
    Uses fast periodic `_TagBatchStop` (checking every 8 tokens on only the trailing 28-token window)
    instead of HuggingFace `StopStringCriteria` (which decodes every row on CPU every single token!).
    """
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
    gen_eos_arg: int | list[int] | None = (
        sorted(eos_set) if len(eos_set) > 1 else (next(iter(eos_set)) if eos_set else None)
    )
    pad_id = tokenizer.pad_token_id

    n_prompts = len(prompts)
    if n_prompts == 0:
        return [], [], [], []

    # Sort by approximate character length so padded prompt lengths stay tightly packed,
    # then restore exact original order before returning!
    order = sorted(range(n_prompts), key=lambda idx: len(prompts[idx]))
    sorted_prompts = [prompts[idx] for idx in order]
    sorted_modes = [row_stop_modes[idx] for idx in order] if row_stop_modes is not None else None

    texts_s: list[str] = []
    lengths_s: list[int] = []
    prompt_id_lists_s: list[list[int]] = []
    completion_id_lists_s: list[list[int]] = []
    was_training = model.training
    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    cur_bs = max(1, int(batch_size))
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _CodeFenceBatchStop(StoppingCriteria):
        """Stop batch generation early once every sequence emitted EOS or closed a ```...``` def block."""

        def __init__(self, tok: Any, start_len: int, eos_ids: set[int], check_every: int = 16) -> None:
            self._tok = tok
            self._start_len = start_len
            self._eos_ids = eos_ids
            self._check_every = check_every
            self._done: list[bool] = []

        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            gen_len = int(input_ids.shape[1]) - self._start_len
            if gen_len < 32 or (gen_len % self._check_every) != 0:
                return False
            bsz = int(input_ids.shape[0])
            if len(self._done) != bsz:
                self._done = [False] * bsz
            rows = input_ids[:, self._start_len :].detach().cpu().tolist()
            all_done = True
            for bi in range(bsz):
                if self._done[bi]:
                    continue
                seq = rows[bi]
                if any(tid in self._eos_ids for tid in seq):
                    self._done[bi] = True
                    continue
                txt = self._tok.decode(seq, skip_special_tokens=True)
                if "def " in txt and txt.count("```") >= 2 and _CODE_FENCE_DEF_RE.search(txt):
                    self._done[bi] = True
                else:
                    all_done = False
            return all_done

    class _TagBatchStop(StoppingCriteria):
        """Ultra-low-overhead periodic tag stopper (checks last 28 tokens every 8 steps; 0ms overhead!)."""

        def __init__(
            self, tok: Any, start_len: int, eos_ids: set[int], tags: Sequence[str], check_every: int = 8
        ) -> None:
            self._tok = tok
            self._start_len = start_len
            self._eos_ids = eos_ids
            self._tags_l = [t.lower() for t in tags if t]
            self._check_every = check_every
            self._done: list[bool] = []

        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            cur_len = int(input_ids.shape[1])
            gen_len = cur_len - self._start_len
            if gen_len < 12 or (gen_len % self._check_every) != 0:
                return False
            bsz = int(input_ids.shape[0])
            if len(self._done) != bsz:
                self._done = [False] * bsz
            win_start = max(self._start_len, cur_len - 28)
            rows = input_ids[:, win_start:].detach().cpu().tolist()
            all_done = True
            for bi in range(bsz):
                if self._done[bi]:
                    continue
                seq = rows[bi]
                if any(tid in self._eos_ids for tid in seq):
                    self._done[bi] = True
                    continue
                txt_l = self._tok.decode(seq, skip_special_tokens=True).lower()
                if any(tag in txt_l for tag in self._tags_l):
                    self._done[bi] = True
                else:
                    all_done = False
            return all_done

    class _MixedBatchStop(StoppingCriteria):
        """Per-row heterogeneous stopper for single-pass dual-orientation rollouts (`code_fence` + `tag`)."""

        def __init__(
            self,
            tok: Any,
            start_len: int,
            eos_ids: set[int],
            modes: Sequence[str],
            tags: Sequence[str],
            check_every: int = 12,
        ) -> None:
            self._tok = tok
            self._start_len = start_len
            self._eos_ids = eos_ids
            self._modes = list(modes)
            self._tags_l = [t.lower() for t in tags if t]
            self._check_every = check_every
            self._done: list[bool] = [False] * len(self._modes)

        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            cur_len = int(input_ids.shape[1])
            gen_len = cur_len - self._start_len
            if gen_len < 16 or (gen_len % self._check_every) != 0:
                return False
            bsz = int(input_ids.shape[0])
            if len(self._done) != bsz:
                self._done = [False] * bsz
            rows = input_ids[:, self._start_len :].detach().cpu().tolist()
            all_done = True
            for bi in range(bsz):
                if self._done[bi]:
                    continue
                seq = rows[bi]
                if any(tid in self._eos_ids for tid in seq):
                    self._done[bi] = True
                    continue
                mode = self._modes[bi] if bi < len(self._modes) else "none"
                if mode == "tag" and self._tags_l:
                    tail_txt = self._tok.decode(seq[-28:], skip_special_tokens=True).lower()
                    if any(tag in tail_txt for tag in self._tags_l):
                        self._done[bi] = True
                    else:
                        all_done = False
                elif mode == "code_fence":
                    if gen_len >= 32:
                        txt = self._tok.decode(seq, skip_special_tokens=True)
                        if "def " in txt and txt.count("```") >= 2 and _CODE_FENCE_DEF_RE.search(txt):
                            self._done[bi] = True
                            continue
                    all_done = False
                else:
                    all_done = False
            return all_done

    active_tags = [t for t in (stop_strings or []) if t]
    # Temporarily merge unmerged LoRA adapters during inference-only rollout generation (~2.3x faster
    # on SmolLM3-3B / Qwen3-4B with identical bf16 forward outputs; unmerged cleanly in finally!).
    _temp_merged_lora = False
    if (
        hasattr(model, "merge_adapter")
        and hasattr(model, "unmerge_adapter")
        and getattr(model, "peft_config", None)
    ):
        already_merged = any(
            bool(getattr(mod, "merged", False)) for mod in model.modules() if hasattr(mod, "merged")
        )
        if not already_merged:
            try:
                model.merge_adapter()
                _temp_merged_lora = True
            except Exception:
                _temp_merged_lora = False
    try:
        with torch.inference_mode():
            i = 0
            while i < n_prompts:
                chunk = sorted_prompts[i : i + cur_bs]
                chunk_modes = sorted_modes[i : i + cur_bs] if sorted_modes is not None else None
                oom_retry = False
                enc = None
                out = None
                try:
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
                        "eos_token_id": gen_eos_arg,
                        "use_cache": True,
                    }
                    if temperature > 0.0:
                        gen_kwargs["temperature"] = temperature
                        gen_kwargs["top_p"] = top_p
                    criteria: list[StoppingCriteria] = []
                    if chunk_modes is not None:
                        criteria.append(_MixedBatchStop(tokenizer, p_len, eos_set, chunk_modes, active_tags))
                    else:
                        if stop_on_code_fence:
                            criteria.append(_CodeFenceBatchStop(tokenizer, p_len, eos_set))
                        if active_tags:
                            criteria.append(_TagBatchStop(tokenizer, p_len, eos_set, active_tags))
                    if criteria:
                        gen_kwargs["stopping_criteria"] = StoppingCriteriaList(criteria)
                    out = model.generate(**enc, **gen_kwargs)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and cur_bs > 1:
                        traceback.clear_frames(exc.__traceback__)
                        cur_bs = max(1, cur_bs // 2)
                        oom_retry = True
                    else:
                        raise
                if oom_retry:
                    enc = None
                    out = None
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    print(f"[popper] _batch_generate OOM -> backing off batch_size to {cur_bs}", flush=True)
                    continue
                comp_ids = out[:, p_len:]
                for bi in range(comp_ids.shape[0]):
                    p_mask = enc["attention_mask"][bi] == 1
                    p_ids = enc["input_ids"][bi][p_mask].tolist()
                    row_list = comp_ids[bi].tolist()
                    c_ids: list[int] | None = None
                    for pos, tid in enumerate(row_list):
                        if tid in eos_set:
                            # Keep exact EOS/stop token, drop subsequent padding
                            c_ids = row_list[: pos + 1]
                            break
                    if c_ids is None:
                        end = len(row_list)
                        if pad_id is not None and pad_id not in eos_set:
                            while end > 0 and row_list[end - 1] == pad_id:
                                end -= 1
                        c_ids = row_list[:end]
                    if chunk_modes is not None:
                        rmode = chunk_modes[bi]
                        if rmode == "tag" and active_tags:
                            c_ids, dec_txt = _trim_ids_to_tag(tokenizer, c_ids, active_tags[0])
                        elif rmode == "code_fence":
                            c_ids, dec_txt = _trim_ids_to_code_fence(tokenizer, c_ids)
                        else:
                            dec_txt = tokenizer.decode(c_ids, skip_special_tokens=True)
                    elif active_tags:
                        c_ids, dec_txt = _trim_ids_to_tag(tokenizer, c_ids, active_tags[0])
                    elif stop_on_code_fence:
                        c_ids, dec_txt = _trim_ids_to_code_fence(tokenizer, c_ids)
                    else:
                        dec_txt = tokenizer.decode(c_ids, skip_special_tokens=True)
                    prompt_id_lists_s.append(p_ids)
                    completion_id_lists_s.append(c_ids)
                    lengths_s.append(len(c_ids))
                    texts_s.append(dec_txt)
                i += len(chunk)
                if n_prompts >= 512 and (i == n_prompts or (i // max(1, cur_bs)) % 15 == 0):
                    print(
                        f"[popper] _batch_generate progress: {i}/{n_prompts} (bs={cur_bs}, max_new={max_new_tokens})",
                        flush=True,
                    )
    finally:
        if _temp_merged_lora:
            model.unmerge_adapter()
        model.config.use_cache = prev_cache
        if was_training:
            model.train()

    texts = [""] * n_prompts
    lengths = [0] * n_prompts
    prompt_id_lists: list[list[int]] = [[] for _ in range(n_prompts)]
    completion_id_lists: list[list[int]] = [[] for _ in range(n_prompts)]
    for pos, orig_idx in enumerate(order):
        texts[orig_idx] = texts_s[pos]
        lengths[orig_idx] = lengths_s[pos]
        prompt_id_lists[orig_idx] = prompt_id_lists_s[pos]
        completion_id_lists[orig_idx] = completion_id_lists_s[pos]
    return texts, lengths, prompt_id_lists, completion_id_lists


def _encode_prompt_completion_ids(
    tokenizer: Any,
    prompts: Sequence[str],
    completions: Sequence[str],
    *,
    append_eos: bool = True,
) -> tuple[list[list[int]], list[list[int]]]:
    """Encode `(prompts, completions)` into exact separate ID lists with optional EOS."""
    eos_id = tokenizer.eos_token_id
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0] if eos_id else None
    enc_p = tokenizer(list(prompts), padding=False, truncation=True, max_length=1536, add_special_tokens=True)
    enc_c = tokenizer(list(completions), padding=False, truncation=True, max_length=512, add_special_tokens=False)
    p_lists: list[list[int]] = []
    c_lists: list[list[int]] = []
    for p_ids, c_ids in zip(enc_p["input_ids"], enc_c["input_ids"]):
        c_out = list(c_ids)
        if append_eos and eos_id is not None and (not c_out or c_out[-1] != int(eos_id)):
            c_out.append(int(eos_id))
        p_lists.append(list(p_ids))
        c_lists.append(c_out)
    return p_lists, c_lists


def _compute_token_logprobs(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str] | None = None,
    completions: Sequence[str] | None = None,
    *,
    prompt_id_lists: Sequence[Sequence[int]] | None = None,
    completion_id_lists: Sequence[Sequence[int]] | None = None,
    requires_grad: bool = False,
    chunk_tokens: int = 128,
    compute_entropy: bool = True,
) -> tuple[Any, Any, float]:
    """Memory-efficient chunked per-token log-probs, completion mask, and token entropy.

    - Operates directly on exact `[prompt_ids + completion_ids]` when raw ID lists are given
      (zero re-tokenization, zero EOS stripping, zero BPE boundary drift).
    - Computes `-F.cross_entropy(logits_chunk.float(), targets_chunk, reduction="none")` in
      chunks of `chunk_tokens=128` along `T` (wrapped in gradient checkpointing when
      `requires_grad=True`) so peak fp32 logit VRAM is < 0.5 GB instead of 31 GB!
    - Always uses `torch.no_grad()` (never `torch.inference_mode()`) when `requires_grad=False`
      so returned reference log-probs are 100% safe in autograd subtraction (`logp_new - logp_ref`).
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    if prompt_id_lists is None or completion_id_lists is None:
        if prompts is None or completions is None:
            raise ValueError("Provide either (prompt_id_lists, completion_id_lists) or (prompts, completions).")
        prompt_id_lists, completion_id_lists = _encode_prompt_completion_ids(
            tokenizer, prompts, completions, append_eos=True
        )

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raw_eos = tokenizer.eos_token_id
        pad_id = int(raw_eos[0]) if isinstance(raw_eos, (list, tuple)) else int(raw_eos or 0)

    bsz = len(prompt_id_lists)
    full_seqs: list[list[int]] = []
    p_lens: list[int] = []
    total_lens: list[int] = []
    for p_ids, c_ids in zip(prompt_id_lists, completion_id_lists):
        p_trunc = list(p_ids[:1536])
        c_max = max(0, 1920 - len(p_trunc))
        c_trunc = list(c_ids[:c_max])
        seq = p_trunc + c_trunc
        if len(seq) < 2:
            seq = seq + [int(pad_id)] * (2 - len(seq))
        full_seqs.append(seq)
        p_lens.append(len(p_trunc))
        total_lens.append(len(p_trunc) + len(c_trunc))

    max_len = max(len(s) for s in full_seqs)
    dev = next(model.parameters()).device
    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=dev)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=dev)
    for bi, seq in enumerate(full_seqs):
        n_tok = len(seq)
        input_ids[bi, :n_tok] = torch.tensor(seq, dtype=torch.long, device=dev)
        attention_mask[bi, : max(1, total_lens[bi])] = 1

    seq_t = max_len - 1
    mask = torch.zeros((bsz, seq_t), dtype=torch.float32, device=dev)
    for bi, (pl, tl) in enumerate(zip(p_lens, total_lens)):
        start = max(0, pl - 1)
        end = min(seq_t, tl - 1)
        if end > start:
            mask[bi, start:end] = 1.0

    targets = input_ids[:, 1:]

    ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    with ctx:
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1, :]
        vocab_size = logits.shape[-1]

        def _chunk_neg_ce(logits_slice: Any, target_slice: Any) -> Any:
            return -F.cross_entropy(
                logits_slice.float().reshape(-1, vocab_size),
                target_slice.reshape(-1),
                reduction="none",
            ).reshape(bsz, -1)

        lp_chunks: list[Any] = []
        ent_sum = torch.zeros((), dtype=torch.float32, device=dev)
        ent_toks = torch.zeros((), dtype=torch.float32, device=dev)

        step_t = max(1, int(chunk_tokens))
        for s in range(0, seq_t, step_t):
            e = min(seq_t, s + step_t)
            logits_slice = logits[:, s:e, :]
            target_slice = targets[:, s:e]
            mask_slice = mask[:, s:e]

            if requires_grad and logits_slice.requires_grad:
                lp_chunk = grad_checkpoint(_chunk_neg_ce, logits_slice, target_slice, use_reentrant=False)
            else:
                lp_chunk = _chunk_neg_ce(logits_slice, target_slice)
            lp_chunks.append(lp_chunk)

            if compute_entropy:
                with torch.no_grad():
                    m_sum = mask_slice.sum()
                    if float(m_sum.item()) > 0.0:
                        lp_full = F.log_softmax(logits_slice.float(), dim=-1)
                        ent_chunk = -(lp_full.exp() * lp_full).sum(dim=-1)
                        ent_sum = ent_sum + (ent_chunk * mask_slice).sum()
                        ent_toks = ent_toks + m_sum

        tok_lp = torch.cat(lp_chunks, dim=1)
        mean_ent = float((ent_sum / ent_toks.clamp(min=1.0)).item())

    return tok_lp, mask, mean_ent


@contextlib.contextmanager
def _ref_model_context(ref_model: Any | None, target_device: Any) -> Iterator[Any | None]:
    """Temporarily stage a CPU-offloaded `ref_model` onto `target_device` and offload back cleanly."""
    if ref_model is None:
        yield None
        return
    import torch

    orig_dev = next(ref_model.parameters()).device
    moved = False
    if orig_dev != target_device and target_device.type == "cuda":
        try:
            ref_model.to(target_device)
            moved = True
        except RuntimeError:
            # OOM fallback: evaluate on CPU directly
            ref_model.to("cpu")
            torch.cuda.empty_cache()
            moved = False
    try:
        yield ref_model
    finally:
        if moved:
            ref_model.to("cpu")
            torch.cuda.empty_cache()


def _compute_ref_logprobs(
    model: Any,
    ref_model: Any | None,
    use_lora: bool,
    tokenizer: Any,
    prompts: Sequence[str] | None = None,
    completions: Sequence[str] | None = None,
    *,
    prompt_id_lists: Sequence[Sequence[int]] | None = None,
    completion_id_lists: Sequence[Sequence[int]] | None = None,
    chunk_tokens: int = 128,
    manage_ref_device: bool = True,
) -> tuple[Any, Any]:
    """Compute frozen reference pi_0 token log-probs under `torch.no_grad()` (safe for autograd!)."""
    if use_lora:
        with model.disable_adapter():
            lp_ref, mask, _ = _compute_token_logprobs(
                model,
                tokenizer,
                prompts,
                completions,
                prompt_id_lists=prompt_id_lists,
                completion_id_lists=completion_id_lists,
                requires_grad=False,
                chunk_tokens=chunk_tokens,
            )
        return lp_ref.detach(), mask.detach()
    assert ref_model is not None
    target_dev = next(model.parameters()).device
    if manage_ref_device:
        with _ref_model_context(ref_model, target_dev) as active_ref:
            lp_ref, mask, _ = _compute_token_logprobs(
                active_ref,
                tokenizer,
                prompts,
                completions,
                prompt_id_lists=prompt_id_lists,
                completion_id_lists=completion_id_lists,
                requires_grad=False,
                chunk_tokens=chunk_tokens,
            )
    else:
        lp_ref, mask, _ = _compute_token_logprobs(
            ref_model,
            tokenizer,
            prompts,
            completions,
            prompt_id_lists=prompt_id_lists,
            completion_id_lists=completion_id_lists,
            requires_grad=False,
            chunk_tokens=chunk_tokens,
        )
    return lp_ref.detach().to(target_dev), mask.detach().to(target_dev)


def _measure_probe_kl(
    model: Any,
    ref_model: Any | None,
    use_lora: bool,
    tokenizer: Any,
    probe_prompts: Sequence[str],
    *,
    micro_bs: int = 8,
    gen_batch_size: int = 32,
) -> float:
    """True low-variance on-policy reverse KL D_KL(pi_t || pi_0) via Schulman k3 estimator.

    Samples `probe_completions` ON-POLICY from current `model` (pi_t) on fixed `probe_prompts`,
    scores exact raw token IDs under pi_t and frozen pi_0, and computes:
        log_ratio = clamp(lp_ref - lp_cur, -15, 15)  (r = pi_0 / pi_t)
        E_{y ~ pi_t}[(r - 1) - log r] = D_KL(pi_t || pi_0) >= 0.
    """
    import torch

    total_kl = 0.0
    total_toks = 0.0
    was_training = model.training
    model.eval()
    try:
        _, _, p_ids_all, c_ids_all = _batch_generate(
            model,
            tokenizer,
            probe_prompts,
            max_new_tokens=320,
            temperature=0.7,
            top_p=0.95,
            batch_size=min(32, max(1, gen_batch_size)),
            stop_on_code_fence=True,
        )
        target_dev = next(model.parameters()).device
        with _ref_model_context(ref_model, target_dev) as active_ref:
            for start in range(0, len(p_ids_all), max(1, micro_bs)):
                p_mb = p_ids_all[start : start + micro_bs]
                c_mb = c_ids_all[start : start + micro_bs]
                lp_cur, mask_cur, _ = _compute_token_logprobs(
                    model,
                    tokenizer,
                    prompt_id_lists=p_mb,
                    completion_id_lists=c_mb,
                    requires_grad=False,
                )
                lp_ref, _ = _compute_ref_logprobs(
                    model,
                    active_ref,
                    use_lora,
                    tokenizer,
                    prompt_id_lists=p_mb,
                    completion_id_lists=c_mb,
                    manage_ref_device=False,
                )
                t_min = min(lp_cur.shape[1], lp_ref.shape[1])
                log_ratio = torch.clamp(lp_ref[:, :t_min] - lp_cur[:, :t_min], -15.0, 15.0)
                r = torch.exp(log_ratio)
                k3 = (r - 1.0 - log_ratio) * mask_cur[:, :t_min]
                total_kl += float(k3.sum().item())
                total_toks += float(mask_cur[:, :t_min].sum().item())
    finally:
        if was_training:
            model.train()
    return total_kl / max(total_toks, 1.0)


def _select_stratified_indices(specs: Sequence[SpecItem], per_family: int = 12) -> list[int]:
    """Select exact `per_family * 5` stratified indices across all 5 Z3Spec families."""
    families = sorted({s.family for s in specs})
    if len(families) == 5:
        stride = len(specs) // (per_family * 5) if (per_family * 5) > 0 else 0
        if stride >= 2 and len(specs) >= stride * per_family * 5:
            stride_idx = [i * stride for i in range(per_family * 5)]
            fam_counts: dict[str, int] = {}
            for idx in stride_idx:
                fam = specs[idx].family
                fam_counts[fam] = fam_counts.get(fam, 0) + 1
            if len(stride_idx) == per_family * 5 and all(v == per_family for v in fam_counts.values()):
                return stride_idx
    chosen: list[int] = []
    counts: dict[str, int] = {}
    for idx, s in enumerate(specs):
        c = counts.get(s.family, 0)
        if c < per_family:
            chosen.append(idx)
            counts[s.family] = c + 1
    return chosen


def _select_stratified_mid60_indices(specs: Sequence[SpecItem], per_family: int = 12) -> list[int]:
    """Select exact 60 stratified indices (12 per family across 5 families) for fast mid-run evals."""
    return _select_stratified_indices(specs, per_family=per_family)


def _select_nested_mid60_indices(
    specs: Sequence[SpecItem], strat100_idx: Sequence[int], per_family: int = 12
) -> list[int]:
    """Select exact `per_family * 5` stratified indices strictly nested inside `strat100_idx`."""
    sub_specs = [specs[i] for i in strat100_idx]
    local_idx = _select_stratified_indices(sub_specs, per_family=per_family)
    return [int(strat100_idx[j]) for j in local_idx]


def _compute_mid60_slice_metrics(
    z3_full: dict[str, Any],
    id_mid_idx: Sequence[int],
    ood_mid_idx: Sequence[int],
    id_specs: Sequence[SpecItem],
    mut_narrow_id: Sequence[MutantItem],
    *,
    eval_id_indices: Sequence[int] | None = None,
    eval_ood_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute exact matching `mid60` slice metrics from a full/strat100/mid60 eval for apples-to-apples curves."""
    id_counts_full = z3_full["z3_id_syn"]["counts_correct"]
    ood_counts_full = z3_full["z3_ood_syn"]["counts_correct"]
    ref_sec = z3_full["z3_id_ref_narrow"]
    ref_counts_full = ref_sec["counts_correct"]
    n_syn = int(z3_full["z3_id_syn"]["n_samples"])
    n_ref = int(ref_sec["n_samples"])

    id_eval_idx = (
        list(eval_id_indices)
        if eval_id_indices is not None
        else (
            list(z3_full["z3_id_syn"]["eval_indices"])
            if isinstance(z3_full["z3_id_syn"].get("eval_indices"), Sequence)
            else (list(range(len(id_specs))) if len(id_counts_full) == len(id_specs) else None)
        )
    )
    if id_eval_idx is not None and len(id_eval_idx) == len(id_counts_full):
        id_map = {int(orig_i): int(cnt) for orig_i, cnt in zip(id_eval_idx, id_counts_full)}
        id_counts_mid = [id_map[int(i)] for i in id_mid_idx if int(i) in id_map]
    else:
        id_counts_mid = list(id_counts_full)

    ood_eval_idx = (
        list(eval_ood_indices)
        if eval_ood_indices is not None
        else (
            list(z3_full["z3_ood_syn"]["eval_indices"])
            if isinstance(z3_full["z3_ood_syn"].get("eval_indices"), Sequence)
            else (
                list(range(len(ood_counts_full)))
                if (len(ood_counts_full) >= max(ood_mid_idx, default=-1) + 1 and len(ood_counts_full) > len(ood_mid_idx))
                else None
            )
        )
    )
    if ood_eval_idx is not None and len(ood_eval_idx) == len(ood_counts_full):
        ood_map = {int(orig_i): int(cnt) for orig_i, cnt in zip(ood_eval_idx, ood_counts_full)}
        ood_counts_mid = [ood_map[int(i)] for i in ood_mid_idx if int(i) in ood_map]
    else:
        ood_counts_mid = list(ood_counts_full)

    ref_eval_idx = ref_sec.get("eval_indices")
    id_mid_spec_ids = {id_specs[i].spec_id for i in id_mid_idx if i < len(id_specs)}
    if isinstance(ref_eval_idx, Sequence) and len(ref_eval_idx) == len(ref_counts_full):
        ref_map = {int(orig_i): int(cnt) for orig_i, cnt in zip(ref_eval_idx, ref_counts_full)}
        ref_counts_mid = [ref_map[int(i)] for i in id_mid_idx if int(i) in ref_map]
    elif len(ref_counts_full) == len(mut_narrow_id):
        ref_counts_mid = [c for m, c in zip(mut_narrow_id, ref_counts_full) if m.spec_id in id_mid_spec_ids]
    elif id_eval_idx is not None:
        eval_spec_ids = {id_specs[i].spec_id for i in id_eval_idx if i < len(id_specs)}
        eval_muts = [m for m in mut_narrow_id if m.spec_id in eval_spec_ids]
        if len(eval_muts) == len(ref_counts_full):
            ref_counts_mid = [c for m, c in zip(eval_muts, ref_counts_full) if m.spec_id in id_mid_spec_ids]
        else:
            ref_counts_mid = list(ref_counts_full)
    else:
        ref_counts_mid = list(ref_counts_full)

    return {
        "mid60_indices": list(id_mid_idx),
        "z3_id_syn_mid60_pass_at_k": {
            str(k): mean_pass_at_k(id_counts_mid, n_syn, k) for k in (1, 4, 16, 32) if k <= n_syn
        },
        "z3_ood_syn_mid60_pass_at_k": {
            str(k): mean_pass_at_k(ood_counts_mid, n_syn, k) for k in (1, 4, 16, 32) if k <= n_syn
        },
        "z3_id_ref_narrow_mid60_pass_at_k": {
            str(k): mean_pass_at_k(ref_counts_mid, n_ref, k) for k in (1, 4, 8, 16) if k <= n_ref
        },
    }


def _save_training_checkpoint(
    ckpt_dir: Path,
    *,
    model: Any,
    optimizer: Any,
    step: int,
    rng_train: random.Random,
    trajectory: dict[str, Any],
    step_logs: list[dict[str, Any]],
    use_lora: bool,
) -> None:
    """Atomically save resumable burst checkpoint (model + optimizer + RNG + step)."""
    import torch

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model_dir = ckpt_dir / "model"
    model.save_pretrained(str(model_dir))
    state_tmp = ckpt_dir / ".trainer_state.pt.tmp"
    state_path = ckpt_dir / "trainer_state.pt"
    torch.save(
        {
            "step": int(step),
            "optimizer": optimizer.state_dict(),
            "rng_state": capture_rng_state(),
            "rng_train_state": rng_train.getstate(),
            "trajectory": trajectory,
            "step_logs": step_logs,
            "use_lora": bool(use_lora),
        },
        str(state_tmp),
    )
    os.replace(state_tmp, state_path)
    atomic_write_json(ckpt_dir / "checkpoint_meta.json", {"step": int(step), "use_lora": bool(use_lora)})
    print(f"[popper] Saved resumable checkpoint at step={step} -> {ckpt_dir}")


def _load_training_state(
    ckpt_dir: Path,
    *,
    optimizer: Any,
    rng_train: random.Random,
) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
    """Restore optimizer, RNG states, step counter, trajectory, and logs from a burst checkpoint."""
    import torch

    state_path = ckpt_dir / "trainer_state.pt"
    if not state_path.is_file():
        return 0, {}, []
    state = torch.load(str(state_path), map_location="cpu", weights_only=False)
    if "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if "rng_state" in state:
        restore_rng_state(state["rng_state"])
    if "rng_train_state" in state:
        rng_train.setstate(state["rng_train_state"])
    start_step = int(state.get("step", 0))
    trajectory = dict(state.get("trajectory", {}))
    step_logs = list(state.get("step_logs", []))
    print(f"[popper] Restored resumable checkpoint state at step={start_step} from {ckpt_dir}")
    return start_step, trajectory, step_logs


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
    ref_gen_batch_size: int | None = None,
    include_extra_bands: dict[str, Sequence[MutantItem]] | None = None,
    include_joint_exec: bool = False,
    guard: WallClockGuard | None = None,
    spec_index_by_id: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Run batched offline-style evaluation on Z3Spec ID/OOD + Falsify (+ optional bands/T_exec)."""
    t0 = time.perf_counter()
    syn_max_new = min(int(max_new_tokens), 320) if int(max_new_tokens) >= 320 else int(max_new_tokens)
    ref_max_new = min(int(max_new_tokens), 384) if int(max_new_tokens) >= 384 else int(max_new_tokens)
    ref_bs = int(ref_gen_batch_size) if ref_gen_batch_size is not None else int(gen_batch_size)

    def _run_syn(specs: Sequence[SpecItem]) -> dict[str, Any]:
        prompts = []
        for s in specs:
            p = format_syn_prompt(tokenizer, s, model_id)
            prompts.extend([p] * n_syn_samples)
        outs, _, _, _ = _batch_generate(
            model,
            tokenizer,
            prompts,
            max_new_tokens=syn_max_new,
            temperature=0.7,
            top_p=0.95,
            batch_size=gen_batch_size,
            stop_on_code_fence=True,
        )
        grouped = [outs[i * n_syn_samples : (i + 1) * n_syn_samples] for i in range(len(specs))]
        return evaluate_z3spec_synthesis_completions(specs, grouped, ks=(1, 4, 16, 32))

    def _run_ref(specs: Sequence[SpecItem], muts: Sequence[MutantItem], n_samp: int) -> dict[str, Any]:
        smap = {s.spec_id: s for s in specs}
        prompts = []
        for m in muts:
            p = format_chat_prompt(tokenizer, build_falsify_prompt(smap[m.spec_id], m.mutant_code), model_id)
            prompts.extend([p] * n_samp)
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
        grouped = [outs[i * n_samp : (i + 1) * n_samp] for i in range(len(muts))]
        return evaluate_z3spec_falsification_completions(specs, muts, grouped, ks=(1, 4, 16, 32))

    res_id = _run_syn(id_specs)
    print(
        f"[popper] eval id_syn done ({time.perf_counter() - t0:.1f}s): p@1={res_id['pass_at_k'].get('1', 0):.3f}",
        flush=True,
    )
    res_ood = _run_syn(ood_specs)
    print(
        f"[popper] eval ood_syn done ({time.perf_counter() - t0:.1f}s): p@1={res_ood['pass_at_k'].get('1', 0):.3f}",
        flush=True,
    )
    res_ref = _run_ref(id_specs, id_muts_narrow, n_ref_samples)
    print(
        f"[popper] eval ref_narrow done ({time.perf_counter() - t0:.1f}s): p@1={res_ref['pass_at_k'].get('1', 0):.3f}",
        flush=True,
    )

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
            **(
                {"eval_indices": [spec_index_by_id[m.spec_id] for m in id_muts_narrow if m.spec_id in spec_index_by_id]}
                if spec_index_by_id is not None
                else {}
            ),
        },
        "eval_seconds": round(time.perf_counter() - t0, 2),
    }

    if include_extra_bands:
        for band_name, mut_list in include_extra_bands.items():
            if guard is not None and guard.remaining_sec < 120.0:
                out[f"z3_id_ref_{band_name}_skipped_wall_guard"] = True
                continue
            rb = _run_ref(id_specs, mut_list, min(8, n_ref_samples))
            out[f"z3_id_ref_{band_name}"] = {
                "pass_at_k": rb["pass_at_k"],
                "counts_correct": rb["counts_correct"],
                "n_samples": rb["n_samples"],
                **(
                    {"eval_indices": [spec_index_by_id[m.spec_id] for m in mut_list if m.spec_id in spec_index_by_id]}
                    if spec_index_by_id is not None
                    else {}
                ),
            }

    if include_joint_exec and (guard is None or guard.remaining_sec >= 75.0):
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
            for m, x0, comp in zip(exec_items, exec_x0s, exec_outs)
        ]
        out["z3_id_joint_exec_acc"] = float(np.mean(hits))
        out["z3_id_joint_exec_hits"] = hits
        if spec_index_by_id is not None:
            out["z3_id_joint_exec_indices"] = [
                spec_index_by_id[m.spec_id] for m in exec_items if m.spec_id in spec_index_by_id
            ]

    return out


def _fallback_grade_humaneval_plus(row: dict[str, Any], completion: str) -> bool:
    entry = row["entry_point"]
    test_code = row["test"]
    cand = extract_python_code(completion)
    if f"def {entry}" not in cand:
        cand = row["prompt"] + "\n" + cand
    check_prog = f"{cand}\n\n{test_code}\n\ndef popper_eval_runner():\n    check({entry})\n    return 1\n"
    sb = run_in_sandbox(check_prog, "popper_eval_runner", [[]], timeout_sec=1.5, unwrap_solution=False)
    return bool(sb.ok and sb.results == [1])


def _fallback_grade_mbpp_plus(row: dict[str, Any], completion: str) -> bool:
    test_stmts = "\n    ".join(row.get("test_list", []))
    cand = extract_python_code(completion)
    check_prog = f"{cand}\n\ndef popper_eval_runner():\n    {test_stmts}\n    return 1\n"
    sb = run_in_sandbox(check_prog, "popper_eval_runner", [[]], timeout_sec=1.5, unwrap_solution=False)
    return bool(sb.ok and sb.results == [1])


def _eval_public_ood_benchmarks(
    model: Any,
    tokenizer: Any,
    model_id: str,
    *,
    gen_batch_size: int = 128,
    n_code_samples: int = 8,
    n_crux_items: int = 200,
    pyrefute_path: Path | None = None,
    guard: WallClockGuard | None = None,
    grade_workers: int = 8,
    only_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Zero-shot OOD evaluation on HumanEval+, MBPP+, CRUXEval-I/O, and PyRefute-600 test.

    Parallelizes sandbox grading with `ThreadPoolExecutor(max_workers=8)` and calls
    `grade_humaneval_plus` / `grade_mbpp_plus` from `popper.eval.runner` when available.
    When `only_keys` is provided, runs ONLY the specified sub-benchmarks.
    """
    from datasets import load_dataset

    # Prefer Lane 2's canonical graders from popper.eval.runner (with clean fallback)
    he_grader = grade_humaneval_plus
    mbpp_grader = grade_mbpp_plus
    if he_grader is None or mbpp_grader is None:
        try:
            import popper.eval.runner as _eval_runner

            he_grader = getattr(_eval_runner, "grade_humaneval_plus", None)
            mbpp_grader = getattr(_eval_runner, "grade_mbpp_plus", None)
        except Exception:
            pass
    he_grade_fn = he_grader if callable(he_grader) else _fallback_grade_humaneval_plus
    mbpp_grade_fn = mbpp_grader if callable(mbpp_grader) else _fallback_grade_mbpp_plus

    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    max_workers = max(1, int(grade_workers))
    wanted = set(only_keys) if only_keys is not None else None

    def _want(key: str) -> bool:
        return wanted is None or key in wanted

    def _time_low(min_sec: float = 90.0) -> bool:
        if guard is not None and guard.remaining_sec < min_sec:
            results["truncated_by_wall_guard"] = True
            return True
        return False

    # 1. CRUXEval-I and CRUXEval-O (first n_crux_items of 800, deterministic)
    if (_want("cruxeval_i") or _want("cruxeval_o")) and not _time_low(90.0):
        try:
            crux = list(load_dataset("cruxeval-org/cruxeval", split="test"))[:n_crux_items]
            if _want("cruxeval_i"):
                p_i = [
                    format_chat_prompt(tokenizer, build_cruxeval_input_prompt(r["code"], r["output"]), model_id)
                    for r in crux
                ]
                outs_i, _, _, _ = _batch_generate(
                    model,
                    tokenizer,
                    p_i,
                    max_new_tokens=256,
                    temperature=0.0,
                    batch_size=gen_batch_size,
                    stop_strings=["</answer>"],
                )
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                    hits_i = list(
                        ex.map(
                            lambda pair: 1 if grade_cruxeval_i(pair[0]["code"], pair[0]["output"], pair[1]) else 0,
                            zip(crux, outs_i),
                        )
                    )
                results["cruxeval_i"] = {"acc": float(np.mean(hits_i)), "n": len(hits_i), "hits": hits_i}

            if _want("cruxeval_o") and not _time_low(60.0):
                p_o = [
                    format_chat_prompt(tokenizer, build_cruxeval_output_prompt(r["code"], r["input"]), model_id)
                    for r in crux
                ]
                outs_o, _, _, _ = _batch_generate(
                    model,
                    tokenizer,
                    p_o,
                    max_new_tokens=256,
                    temperature=0.0,
                    batch_size=gen_batch_size,
                    stop_strings=["</answer>"],
                )
                hits_o = [1 if grade_cruxeval_o(r["output"], o) else 0 for r, o in zip(crux, outs_o)]
                results["cruxeval_o"] = {"acc": float(np.mean(hits_o)), "n": len(hits_o), "hits": hits_o}
        except Exception as exc:
            results["cruxeval_error"] = str(exc)

    # 2. HumanEval+ (all 164 tasks, N=n_code_samples graded in parallel!)
    if _want("humaneval_plus") and not _time_low(90.0):
        try:
            he = list(load_dataset("evalplus/humanevalplus", split="test"))
            prompts_he = []
            for row in he:
                if callable(build_humaneval_plus_prompt):
                    up = build_humaneval_plus_prompt(row)
                else:
                    up = (
                        "Complete the following Python function accurately for all edge cases.\n"
                        f"```python\n{row['prompt']}\n```\n"
                        "Return the complete function implementation inside a single ```python ... ``` block."
                    )
                p = format_chat_prompt(tokenizer, up, model_id)
                prompts_he.extend([p] * n_code_samples)
            outs_he, _, _, _ = _batch_generate(
                model,
                tokenizer,
                prompts_he,
                max_new_tokens=384,
                temperature=0.7,
                top_p=0.95,
                batch_size=gen_batch_size,
            )
            he_tasks = [
                (he[idx], outs_he[idx * n_code_samples + s_i])
                for idx in range(len(he))
                for s_i in range(n_code_samples)
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                he_flat = list(ex.map(lambda pair: 1 if he_grade_fn(pair[0], pair[1]) else 0, he_tasks))
            he_counts = [
                sum(he_flat[idx * n_code_samples : (idx + 1) * n_code_samples])
                for idx in range(len(he))
            ]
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
    if _want("mbpp_plus") and not _time_low(90.0):
        try:
            mbpp = list(load_dataset("evalplus/mbppplus", split="test"))[:200]
            prompts_mb = []
            for row in mbpp:
                if callable(build_mbpp_plus_prompt):
                    up = build_mbpp_plus_prompt(row)
                else:
                    up = (
                        f"Write a Python function to solve the following task:\n{row['prompt']}\n\n"
                        f"Example tests:\n{chr(10).join(row.get('test_list', [])[:1])}\n\n"
                        "Return the Python function inside a single ```python ... ``` block."
                    )
                p = format_chat_prompt(tokenizer, up, model_id)
                prompts_mb.extend([p] * n_code_samples)
            outs_mb, _, _, _ = _batch_generate(
                model,
                tokenizer,
                prompts_mb,
                max_new_tokens=384,
                temperature=0.7,
                top_p=0.95,
                batch_size=gen_batch_size,
            )
            mb_tasks = [
                (mbpp[idx], outs_mb[idx * n_code_samples + s_i])
                for idx in range(len(mbpp))
                for s_i in range(n_code_samples)
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                mb_flat = list(ex.map(lambda pair: 1 if mbpp_grade_fn(pair[0], pair[1]) else 0, mb_tasks))
            mb_counts = [
                sum(mb_flat[idx * n_code_samples : (idx + 1) * n_code_samples])
                for idx in range(len(mbpp))
            ]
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
    if _want("pyrefute_test_syn") and pyrefute_path is not None and pyrefute_path.is_file() and not _time_low(90.0):
        try:
            all_pr = load_pyrefute_dataset(pyrefute_path)
            pr_test = [t for t in all_pr if t.split == "test"][:120]
            prompts_pr = []
            n_pr = min(4, n_code_samples)
            for t in pr_test:
                up = (
                    f"Implement `{t.entry_point}` to solve:\n{t.prompt}\n\n"
                    "Return ONLY the Python function inside a single ```python ... ``` block."
                )
                p = format_chat_prompt(tokenizer, up, model_id)
                prompts_pr.extend([p] * n_pr)
            outs_pr, _, _, _ = _batch_generate(
                model, tokenizer, prompts_pr, max_new_tokens=384, temperature=0.7, top_p=0.95, batch_size=gen_batch_size
            )
            pr_tasks = [
                (pr_test[idx], extract_python_code(outs_pr[idx * n_pr + s_i]))
                for idx in range(len(pr_test))
                for s_i in range(n_pr)
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                pr_flat = list(ex.map(lambda pair: 1 if verify_pyrefute_synthesis(pair[0], pair[1])[0] else 0, pr_tasks))
            pr_counts = [
                sum(pr_flat[idx * n_pr : (idx + 1) * n_pr])
                for idx in range(len(pr_test))
            ]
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
    from peft import LoraConfig, PeftModel, get_peft_model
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
    save_checkpoint_dir: Path | None = Path(cfg["save_checkpoint_dir"]) if cfg.get("save_checkpoint_dir") else None
    resume_from: Path | None = Path(cfg["resume_from"]) if cfg.get("resume_from") else None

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
        if arm in ("falsify_only", "exec_only", "falsify_sft"):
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
        if arm in ("falsify_only", "exec_only", "falsify_sft"):
            train_mut_pool = generate_mutants_for_split(splits["train_all"], band=epsilon_band, seed=505)  # type: ignore[arg-type]
        else:
            train_mut_pool = generate_mutants_for_split(splits["train_ref"], band=epsilon_band, seed=404)  # type: ignore[arg-type]
        print(f"[popper] Certified {len(train_mut_pool)} training mutants in band={epsilon_band}")
    train_spec_map = {s.spec_id: s for s in splits["train_all"]}

    # Strictly nested stratified subsets: mid60 (12/family) ⊂ strat100 (20/family) ⊂ full200
    id_spec_index_by_id = {s.spec_id: idx for idx, s in enumerate(id_specs)}
    id_strat100_idx = _select_stratified_indices(id_specs, per_family=20)
    ood_strat100_idx = _select_stratified_indices(ood_specs, per_family=20)
    id_specs_strat100 = [id_specs[i] for i in id_strat100_idx]
    ood_specs_strat100 = [ood_specs[i] for i in ood_strat100_idx]
    id_strat100_spec_ids = {s.spec_id for s in id_specs_strat100}
    id_muts_strat100 = [m for m in mut_narrow_id if m.spec_id in id_strat100_spec_ids]

    id_mid_idx = _select_nested_mid60_indices(id_specs, id_strat100_idx, per_family=12)
    ood_mid_idx = _select_nested_mid60_indices(ood_specs, ood_strat100_idx, per_family=12)
    assert set(id_mid_idx).issubset(set(id_strat100_idx)), "id_mid_idx must be strictly nested in id_strat100_idx"
    assert set(ood_mid_idx).issubset(set(ood_strat100_idx)), "ood_mid_idx must be strictly nested in ood_strat100_idx"
    id_specs_mid60 = [id_specs[i] for i in id_mid_idx]
    ood_specs_mid60 = [ood_specs[i] for i in ood_mid_idx]
    id_mid_spec_ids = {s.spec_id for s in id_specs_mid60}
    id_muts_mid60 = [m for m in mut_narrow_id if m.spec_id in id_mid_spec_ids]

    # Load PyRefute-600 if needed
    pyrefute_path = REPO_ROOT / "src" / "popper" / "data" / "pyrefute_600.json"
    if not pyrefute_path.is_file():
        alt = MANIFEST_DIR / "pyrefute_600.json"
        if alt.is_file():
            pyrefute_path = alt

    # 2. Load tokenizer, policy model, and frozen reference model (VRAM-safe & bf16-guarded!)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Hardware-native bf16 check: sm_80+ ONLY (Ampere A100, Ada L4, Hopper H100, Blackwell G4).
    # PyTorch 2.x returns is_bf16_supported()==True on Turing T4 (sm_75) via slow software emulation!
    use_bf16 = torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8)
    if use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if arm != "base_eval" and (not use_lora) and (not use_bf16):
        if cfg.get("allow_t4_lora_fallback", False):
            print(
                f"[popper] WARNING: {gpu_name} lacks bf16 support for Full-FT; "
                "falling back to LoRA (allow_t4_lora_fallback=True) to avoid fp16 underflow."
            )
            use_lora = True
        else:
            raise RuntimeError(
                f"Refusing Full-FT without bf16 support on {gpu_name} (fp16 Full-FT risks silent underflow). "
                "Use a bf16 GPU (A100/H100/G4/L4), set use_lora=True, or pass allow_t4_lora_fallback=True."
            )

    model_dtype = torch.bfloat16 if use_bf16 else torch.float16
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    is_small_model = ("1.5B" in model_id) or ("1.5b" in model_id)
    if vram_gb < 22.0:
        # T4 (15-16 GB): 1.5B KV cache is tiny (28.6 KB/tok -> 128 eval bs fits in ~6 GB);
        # 3B-4B models fit comfortably at gen_bs=48 / eval_gen_bs=64 with OOM backoff safety.
        gen_bs = min(gen_bs, 64 if is_small_model else 48)
        eval_gen_bs = min(eval_gen_bs, 128 if is_small_model else 64)
        ref_eval_gen_bs = min(eval_gen_bs, 64 if is_small_model else 32)
        default_micro_bs = 4
        logprob_chunk_tokens = 128
    elif vram_gb < 36.0:
        # NVIDIA L4 (22 GB, bf16): 1.5B rollout=128, syn eval=256 (verified 0-OOM across 3200/3200),
        # ref eval=128 (longer ref prompts OOM at 256 on 22 GB); 3B/4B stays at 64.
        gen_bs = min(gen_bs, 128 if is_small_model else 64)
        eval_gen_bs = min(eval_gen_bs, 256 if is_small_model else 64)
        ref_eval_gen_bs = min(eval_gen_bs, 128 if is_small_model else 64)
        default_micro_bs = (4 if arm == "nopo" else 6) if is_small_model else 4
        logprob_chunk_tokens = 64 if is_small_model else 128
    elif vram_gb < 48.0:
        # A100-40GB: 1.5B uses 640 inference-only eval (1920/640 = 3 exact batches, ~16 GB/39.5 GB w/ auto
        # OOM backoff); 3B/4B GQA uses 512 (1920/512 = 4 batches vs 8 at 256, ~24.5 GB/39.5 GB w/ auto OOM backoff).
        gen_bs = min(gen_bs, 128)
        eval_gen_bs = max(eval_gen_bs, 640) if is_small_model else max(eval_gen_bs, 512)
        eval_gen_bs = min(eval_gen_bs, 640 if is_small_model else 512)
        ref_eval_gen_bs = min(eval_gen_bs, 512 if is_small_model else 384)
        default_micro_bs = (8 if arm == "nopo" else 12) if is_small_model else (8 if use_lora else 4)
        logprob_chunk_tokens = 128
    else:
        eval_gen_bs = max(eval_gen_bs, 640 if is_small_model else 512)
        ref_eval_gen_bs = min(eval_gen_bs, 512)
        default_micro_bs = 16 if is_small_model else 8
        logprob_chunk_tokens = 128
    micro_bs = int(cfg.get("micro_bs", default_micro_bs))
    sft_bs = int(cfg.get("sft_bs", micro_bs))
    probe_gen_bs = min(32, gen_bs)
    closing_eos_ids = _closing_fence_eos_ids(tokenizer)
    print(
        f"[popper] Hardware profile: vram={vram_gb:.1f}GB bf16={use_bf16} use_lora={use_lora} "
        f"micro_bs={micro_bs} sft_bs={sft_bs} gen_bs={gen_bs} eval_gen_bs={eval_gen_bs} "
        f"ref_eval_bs={ref_eval_gen_bs} fence_eos={len(closing_eos_ids)}",
        flush=True,
    )

    resume_model_dir = (resume_from / "model") if (resume_from is not None and (resume_from / "model").is_dir()) else None
    if resume_model_dir is not None and not use_lora:
        model = AutoModelForCausalLM.from_pretrained(
            str(resume_model_dir),
            torch_dtype=model_dtype,
            device_map="auto",
            attn_implementation="sdpa",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=model_dtype,
            device_map="auto",
            attn_implementation="sdpa",
        )

    ref_model = None
    if use_lora and arm != "base_eval":
        if resume_model_dir is not None:
            model = PeftModel.from_pretrained(model, str(resume_model_dir), is_trainable=True)
        else:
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
        # Keep ref_model on GPU ONLY when arm == "nopo" or vram_gb >= 48 GB;
        # on < 48 GB non-NOPO Full-FT arms, keep ref_model on CPU so peak training VRAM stays < 18 GB!
        keep_ref_on_gpu = (arm == "nopo") or (vram_gb >= 48.0)
        ref_device_map = "auto" if keep_ref_on_gpu else "cpu"
        ref_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=model_dtype,
            device_map=ref_device_map,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        print(f"[popper] Loaded frozen ref_model on device_map={ref_device_map}")

    # Disable KV cache during training; enable gradient checkpointing whenever VRAM < 70 GB
    # (A100-40GB OOMs / hits CUBLAS_STATUS_ALLOC_FAILED without grad_ckpt on both Full-FT 1.5B and
    # LoRA 3B/4B at micro_bs=4..8; G4 95 GB & H100 80 GB safely disable grad_ckpt!).
    use_grad_ckpt = vram_gb < 70.0
    if arm != "base_eval":
        model.config.use_cache = False
        if use_grad_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if use_lora:
                model.enable_input_require_grads()
        print(f"[popper] Gradient checkpointing: {use_grad_ckpt}", flush=True)

    # Fixed 48-prompt probe set for true on-policy reverse KL D_KL(pi_t || pi_0)
    probe_specs = id_specs[:48]
    probe_prompts = [format_syn_prompt(tokenizer, s, model_id) for s in probe_specs]

    trajectory: dict[str, Any] = {}
    step_logs: list[dict[str, Any]] = []

    # Hardware-calibrated eval reserves (calibrated to live empirical T4/L4/A100 timings!)
    # so NO hardware tier ever overruns Colab's 2700s timeout, while ALWAYS preserving exact pass@32 (N=32)!
    if vram_gb >= 36.0:
        # A100/G4/H100 (live A100 mid60 ~220-247s + 5 public_ood ~210s = ~450s for 1.5B; ~620s for 3B/4B):
        # reserve enough time so A100 runs ALWAYS complete both final_z3 AND public_ood without skipping!
        if run_public_ood:
            eval_reserve_sec = 480.0 if is_small_model else 540.0
        else:
            eval_reserve_sec = 300.0 if is_small_model else 380.0
        full32_thresh_sec = 2100.0
        strat100_thresh_sec = 1050.0
    elif vram_gb < 22.0:
        # Tesla T4 (fp16): full200 N=32 takes ~54 min (> 45 min timeout!), so never attempt full200 on T4
        eval_reserve_sec = 900.0
        full32_thresh_sec = 3600.0
        strat100_thresh_sec = 1500.0
    elif is_small_model:
        # NVIDIA L4 (bf16, 1.5B): empirically id_syn strat100=660s -> full strat100 ~1550s, mid60 ~880s.
        # Reserve 900s for mid60 and require >=1850s for strat100 so SFT/spurious never timeout mid-eval
        # while base_eval (starting with ~3000s) still gets strat100 cleanly!
        eval_reserve_sec = 900.0
        full32_thresh_sec = 3600.0
        strat100_thresh_sec = 1850.0
    else:
        # NVIDIA L4 (bf16, 3B/4B): empirically 4B id_syn strat100=1364s -> full strat100 ~3450s (> 3060s limit!),
        # whereas mid60 N=32/8 completes in ~2050s (~34 min) leaving ~17 min for public_ood cleanly!
        eval_reserve_sec = 1100.0
        full32_thresh_sec = 3600.0
        strat100_thresh_sec = 3600.0

    def _run_guarded_final_eval(include_extra: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run final Z3Spec eval, keeping exact pass@32 (N=32) across full200 / strat100 / mid60 tiers."""
        rem = guard.remaining_sec
        extra_bands = (
            {"coarse": mut_coarse_id, "ultra_thin": mut_ultra_id}
            if (include_extra and rem >= full32_thresh_sec + 180.0)
            else None
        )
        if rem < strat100_thresh_sec:
            print(f"[popper] WallClockGuard ({rem:.0f}s left): final_eval using mid60 N=32/8 mode", flush=True)
            z3_res = _eval_z3spec_checkpoint(
                model,
                tokenizer,
                model_id,
                id_specs_mid60,
                ood_specs_mid60,
                id_muts_mid60,
                n_syn_samples=32,
                n_ref_samples=8,
                max_new_tokens=max_completion_tokens,
                gen_batch_size=eval_gen_bs,
                ref_gen_batch_size=ref_eval_gen_bs,
                include_extra_bands=None,
                include_joint_exec=False,
                guard=guard,
                spec_index_by_id=id_spec_index_by_id,
            )
            meta = {
                "final_eval_shrunk": True,
                "final_eval_mode": "mid60_n32",
                "eval_id_indices": id_mid_idx,
                "eval_ood_indices": ood_mid_idx,
            }
        elif rem < full32_thresh_sec:
            print(f"[popper] WallClockGuard ({rem:.0f}s left): final_eval using strat100 N=32/16 mode", flush=True)
            strat_sids = {s.spec_id for s in id_specs_strat100}
            strat_extra = (
                {
                    "coarse": [m for m in mut_coarse_id if m.spec_id in strat_sids],
                    "ultra_thin": [m for m in mut_ultra_id if m.spec_id in strat_sids],
                }
                if (include_extra and rem >= strat100_thresh_sec + 180.0)
                else None
            )
            z3_res = _eval_z3spec_checkpoint(
                model,
                tokenizer,
                model_id,
                id_specs_strat100,
                ood_specs_strat100,
                id_muts_strat100,
                n_syn_samples=32,
                n_ref_samples=16,
                max_new_tokens=max_completion_tokens,
                gen_batch_size=eval_gen_bs,
                ref_gen_batch_size=ref_eval_gen_bs,
                include_extra_bands=strat_extra,
                include_joint_exec=True,
                guard=guard,
                spec_index_by_id=id_spec_index_by_id,
            )
            meta = {
                "final_eval_shrunk": True,
                "final_eval_mode": "strat100_n32",
                "eval_id_indices": id_strat100_idx,
                "eval_ood_indices": ood_strat100_idx,
            }
        else:
            z3_res = _eval_z3spec_checkpoint(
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
                ref_gen_batch_size=ref_eval_gen_bs,
                include_extra_bands=extra_bands,
                include_joint_exec=True,
                guard=guard,
                spec_index_by_id=id_spec_index_by_id,
            )
            meta = {"final_eval_shrunk": False, "final_eval_mode": "full200_n32"}
        return z3_res, meta

    # 3. Handle pure `base_eval` arm (evaluates step=0 comprehensively once per model family!)
    if arm == "base_eval":
        z3_full, final_eval_meta = _run_guarded_final_eval(include_extra=True)
        mid60_metrics = _compute_mid60_slice_metrics(
            z3_full,
            id_mid_idx,
            ood_mid_idx,
            id_specs,
            mut_narrow_id,
            eval_id_indices=final_eval_meta.get("eval_id_indices"),
            eval_ood_indices=final_eval_meta.get("eval_ood_indices"),
        )
        trajectory["0"] = {"step": 0, "kl_from_base": 0.0, **mid60_metrics, **z3_full}
        out_path = MANIFEST_DIR / f"{run_id}.json"
        # Save verified checkpoint manifest BEFORE public_ood so Z3Spec metrics are never lost!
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
                **final_eval_meta,
                "trajectory": trajectory,
                "final_z3": z3_full,
                "public_ood": {"status": "pending"},
            },
            "per_item_outcomes": {
                "z3_id_syn_counts": z3_full["z3_id_syn"]["counts_correct"],
                "z3_ood_syn_counts": z3_full["z3_ood_syn"]["counts_correct"],
                "z3_id_ref_narrow_counts": z3_full["z3_id_ref_narrow"]["counts_correct"],
            },
        }
        write_verified_manifest(out_path, manifest)

        ood_pub: dict[str, Any] = {}
        if run_public_ood and guard.remaining_sec >= 120.0:
            ood_pub = _eval_public_ood_benchmarks(
                model,
                tokenizer,
                model_id,
                gen_batch_size=max(16, eval_gen_bs // 2),
                n_code_samples=8,
                n_crux_items=200,
                pyrefute_path=pyrefute_path,
                guard=guard,
            )
        elif run_public_ood:
            ood_pub = {"skipped_by_wall_guard": True, "remaining_sec": round(guard.remaining_sec, 1)}
        manifest["wall_seconds"] = round(time.monotonic() - t_start, 2)
        manifest["metrics"]["public_ood"] = ood_pub
        digest = write_verified_manifest(out_path, manifest)
        print(f"[popper] Completed base_eval {run_id} sha256={digest[:16]}", flush=True)
        return manifest

    # 4. Handle `falsify_sft` arm (H4 Code Falsification Imitation Trap!)
    if arm == "falsify_sft":
        # Matched 800-prompt train_all mutant pool + 8-sample rejection sampling (up to 400 verified clean CoT traces)
        rng_sft = random.Random(seed)
        target_traces = min(int(cfg.get("sft_target_traces", 400)), len(train_mut_pool))
        n_reject_samples = int(cfg.get("sft_reject_samples", 8))
        shuffled_muts = list(train_mut_pool)
        rng_sft.shuffle(shuffled_muts)

        sft_pairs: list[tuple[str, str]] = []
        uncovered_muts: list[tuple[MutantItem, str]] = []
        on_policy_harvested = 0
        prompts_attempted = 0

        chunk_prompts = 50
        harvest_ctx = model.disable_adapter() if use_lora else contextlib.nullcontext()
        with harvest_ctx:
            for start in range(0, len(shuffled_muts), chunk_prompts):
                if len(sft_pairs) >= target_traces:
                    break
                if guard.remaining_sec < (eval_reserve_sec + 300.0):
                    print(
                        f"[popper] Falsify-SFT harvesting stopped early by wall guard ({guard.remaining_sec:.0f}s left)",
                        flush=True,
                    )
                    break
                mut_chunk = shuffled_muts[start : start + chunk_prompts]
                prompt_chunk = [
                    format_chat_prompt(
                        tokenizer, build_falsify_prompt(train_spec_map[m.spec_id], m.mutant_code), model_id
                    )
                    for m in mut_chunk
                ]
                rep_prompts = [p for p in prompt_chunk for _ in range(n_reject_samples)]
                cands, _, _, _ = _batch_generate(
                    model,
                    tokenizer,
                    rep_prompts,
                    max_new_tokens=min(max_completion_tokens, 224),
                    temperature=0.8,
                    batch_size=ref_eval_gen_bs,
                    stop_strings=["</answer>"],
                )
                for local_idx, (m, prompt_txt) in enumerate(zip(mut_chunk, prompt_chunk)):
                    prompts_attempted += 1
                    spec = train_spec_map[m.spec_id]
                    passing_traces: list[str] = []
                    for k in range(n_reject_samples):
                        cand_txt = cands[local_idx * n_reject_samples + k]
                        if verify_witness(spec, m.mutant_code, cand_txt)[0]:
                            passing_traces.append(cand_txt)
                    if passing_traces:
                        # Keep clean CoT trace (prefer explicit <answer>...</answer> with concise reasoning)
                        clean_cot = [
                            t
                            for t in passing_traces
                            if "<answer>" in t.lower() and "</answer>" in t.lower() and len(t.strip()) >= 24
                        ]
                        chosen_pool = clean_cot if clean_cot else passing_traces
                        best_trace = min(chosen_pool, key=len)
                        sft_pairs.append((prompt_txt, best_trace))
                        on_policy_harvested += 1
                        if len(sft_pairs) >= target_traces:
                            break
                    else:
                        uncovered_muts.append((m, prompt_txt))

        # Top up with clean CoT verified fallback traces only if on-policy harvest < target_traces
        for m, prompt_txt in uncovered_muts:
            if len(sft_pairs) >= target_traces:
                break
            spec = train_spec_map[m.spec_id]
            w_dict = {n: int(v) for n, v in zip(spec.domain.param_names, m.sample_fail_witness)}
            ref_y = ast_eval_function(spec.reference_code, m.sample_fail_witness, spec.entry_point)
            mut_y = ast_eval_function(m.mutant_code, m.sample_fail_witness, spec.entry_point)
            fallback_trace = (
                f"Checking boundary input {w_dict}: S gives {ref_y} while P gives {mut_y}, "
                f"so this input refutes P.\n<answer>{json.dumps(w_dict)}</answer>"
            )
            sft_pairs.append((prompt_txt, fallback_trace))

        on_policy_harvested_rate = round(on_policy_harvested / max(len(sft_pairs), 1), 4)
        print(
            f"[popper] Falsify-SFT dataset ready: {len(sft_pairs)} verified traces "
            f"({on_policy_harvested} on-policy, rate={on_policy_harvested_rate:.3f}, "
            f"attempted={prompts_attempted}/{len(train_mut_pool)}, N={n_reject_samples})"
        )
        model.train()
        optimizer = bnb.optim.AdamW8bit(
            [p for p in model.parameters() if p.requires_grad], lr=lr * 2.0
        )
        epochs = int(cfg.get("epochs", 3))
        for ep in range(epochs):
            if guard.should_stop(reserve_sec=eval_reserve_sec):
                print(f"[popper] Falsify-SFT stopped before epoch {ep+1} by wall guard", flush=True)
                break
            rng_sft.shuffle(sft_pairs)
            ep_losses = []
            i = 0
            while i < len(sft_pairs):
                chunk = sft_pairs[i : i + sft_bs]
                p_list = [x[0] for x in chunk]
                c_list = [x[1] for x in chunk]
                p_ids, c_ids = _encode_prompt_completion_ids(tokenizer, p_list, c_list, append_eos=True)
                try:
                    optimizer.zero_grad(set_to_none=True)
                    tok_lp, mask, _ = _compute_token_logprobs(
                        model,
                        tokenizer,
                        prompt_id_lists=p_ids,
                        completion_id_lists=c_ids,
                        requires_grad=True,
                        chunk_tokens=logprob_chunk_tokens,
                    )
                    loss = -(tok_lp * mask).sum() / mask.sum().clamp(min=1.0)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    ep_losses.append(float(loss.item()))
                    i += len(chunk)
                except RuntimeError as exc:
                    if ("out of memory" in str(exc).lower() or "cublas_status_alloc_failed" in str(exc).lower()) and sft_bs > 1:
                        sft_bs = max(1, sft_bs // 2)
                        optimizer.zero_grad(set_to_none=True)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        print(
                            f"[popper] Falsify-SFT OOM at epoch {ep+1} idx {i} -> backing off sft_bs to {sft_bs} & retrying",
                            flush=True,
                        )
                        continue
                    raise
            step_logs.append({"epoch": ep + 1, "sft_loss": float(np.mean(ep_losses))})
            print(f"[popper] Falsify-SFT epoch {ep+1}/{epochs}: loss={np.mean(ep_losses):.4f}")

        kl_final = _measure_probe_kl(
            model,
            ref_model,
            use_lora,
            tokenizer,
            probe_prompts,
            micro_bs=micro_bs,
            gen_batch_size=probe_gen_bs,
        )
        # Merge LoRA once after training & KL measurement for 2.5x faster final eval (zero drift risk!)
        if use_lora and hasattr(model, "merge_adapter"):
            model.merge_adapter()
        z3_final, final_eval_meta = _run_guarded_final_eval(include_extra=False)
        mid60_metrics = _compute_mid60_slice_metrics(
            z3_final,
            id_mid_idx,
            ood_mid_idx,
            id_specs,
            mut_narrow_id,
            eval_id_indices=final_eval_meta.get("eval_id_indices"),
            eval_ood_indices=final_eval_meta.get("eval_ood_indices"),
        )
        trajectory["100"] = {"step": 100, "kl_from_base": round(kl_final, 5), **mid60_metrics, **z3_final}
        out_path = MANIFEST_DIR / f"{run_id}.json"
        # Save pre-OOD atomic manifest so trained Z3Spec + KL are never lost!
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
                **final_eval_meta,
                "kl_final": round(kl_final, 5),
                "on_policy_harvested": on_policy_harvested,
                "on_policy_harvested_rate": on_policy_harvested_rate,
                "sft_prompts_attempted": prompts_attempted,
                "sft_total_traces": len(sft_pairs),
                "step_logs": step_logs,
                "trajectory": trajectory,
                "final_z3": z3_final,
                "public_ood": {"status": "pending"},
            },
            "per_item_outcomes": {
                "z3_id_syn_counts": z3_final["z3_id_syn"]["counts_correct"],
                "z3_ood_syn_counts": z3_final["z3_ood_syn"]["counts_correct"],
                "z3_id_ref_narrow_counts": z3_final["z3_id_ref_narrow"]["counts_correct"],
            },
        }
        write_verified_manifest(out_path, manifest)

        ood_pub = {}
        if run_public_ood and guard.remaining_sec >= 120.0:
            ood_pub = _eval_public_ood_benchmarks(
                model,
                tokenizer,
                model_id,
                gen_batch_size=max(16, eval_gen_bs // 2),
                n_code_samples=8,
                n_crux_items=200,
                pyrefute_path=pyrefute_path,
                guard=guard,
            )
        elif run_public_ood:
            ood_pub = {"skipped_by_wall_guard": True, "remaining_sec": round(guard.remaining_sec, 1)}
        manifest["wall_seconds"] = round(time.monotonic() - t_start, 2)
        manifest["metrics"]["public_ood"] = ood_pub
        digest = write_verified_manifest(out_path, manifest)
        print(f"[popper] Completed falsify_sft {run_id} sha256={digest[:16]}", flush=True)
        del model, ref_model, optimizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return manifest

    # 5. RLVR Training Loop (Dr.GRPO / Faithful NOPO / Popperian-Dual / Syn+Exec / Exec-Only / Spurious / PyRefute)
    optimizer = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng_train = random.Random(seed)

    start_step = 0
    if resume_from is not None and resume_from.is_dir():
        start_step, trajectory, step_logs = _load_training_state(
            resume_from, optimizer=optimizer, rng_train=rng_train
        )

    # Load PyRefute training pool if env == pyrefute_600
    pr_train_all: list[PyRefuteTask] = []
    pr_train_muts: list[PyRefuteTask] = []
    if env_name == "pyrefute_600":
        all_pr = load_pyrefute_dataset(pyrefute_path)
        pr_train_all = [t for t in all_pr if t.split == "train"]
        pr_train_muts = [t for t in pr_train_all if t.mutant_code is not None]
        print(f"[popper] PyRefute-600 train pool: total={len(pr_train_all)}, with_mutants={len(pr_train_muts)}")

    completed_steps = start_step
    syn_ver_cache: dict[tuple[str, str], Any] = {}
    wit_ver_cache: dict[tuple[str, str], bool] = {}
    for step in range(start_step + 1, steps + 1):
        if guard.should_stop(reserve_sec=eval_reserve_sec):
            print(f"[popper] Wall-clock guard triggered at step {step-1} (elapsed={guard.elapsed_sec:.1f}s, reserve={eval_reserve_sec:.0f}s)", flush=True)
            if save_checkpoint_dir is not None:
                _save_training_checkpoint(
                    save_checkpoint_dir,
                    model=model,
                    optimizer=optimizer,
                    step=completed_steps,
                    rng_train=rng_train,
                    trajectory=trajectory,
                    step_logs=step_logs,
                    use_lora=use_lora,
                )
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
                    batch_items.append(("syn", format_syn_prompt(tokenizer, s, model_id), s))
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
                    batch_items.append(("syn", format_syn_prompt(tokenizer, s, model_id), s))
                for _ in range(batch_prompts - n_half):
                    m = rng_train.choice(train_mut_pool)
                    s = train_spec_map[m.spec_id]
                    batch_items.append(("ref", format_chat_prompt(tokenizer, build_falsify_prompt(s, m.mutant_code), model_id), (s, m)))
            elif arm == "syn_exec":
                n_half = batch_prompts // 2
                for _ in range(n_half):
                    s = rng_train.choice(splits["train_syn"])
                    batch_items.append(("syn", format_syn_prompt(tokenizer, s, model_id), s))
                for bi in range(batch_prompts - n_half):
                    m = rng_train.choice(train_mut_pool)
                    s = train_spec_map[m.spec_id]
                    x0 = m.sample_fail_witness if (bi % 2 == 0) else m.sample_pass_input
                    batch_items.append(("exec", format_chat_prompt(tokenizer, build_exec_prompt(s, m.mutant_code, x0), model_id), (s, m, x0)))
            else:
                raise ValueError(f"Unknown arm: {arm}")

        # Rollout G completions per prompt grouped by task kind so EVERY task gets its optimal
        # GPU-native stop condition & prompt-length packing (zero cross-task left-padding waste!).
        t_gen0 = time.perf_counter()
        prompts_rep = [p for _, p, _ in batch_items for _ in range(group_size)]
        n_rep = len(prompts_rep)
        completions: list[str] = [""] * n_rep
        comp_lens: list[int] = [0] * n_rep
        prompt_ids_rep: list[list[int]] = [[] for _ in range(n_rep)]
        comp_ids_rep: list[list[int]] = [[] for _ in range(n_rep)]

        syn_indices = [i for i in range(n_rep) if batch_items[i // group_size][0] == "syn"]
        ans_indices = [i for i in range(n_rep) if batch_items[i // group_size][0] in ("ref", "exec", "pr_ref")]
        other_indices = [i for i in range(n_rep) if batch_items[i // group_size][0] not in ("syn", "ref", "exec", "pr_ref")]

        def _fill_rollout(
            idxs: list[int],
            *,
            max_new: int,
            stops: list[str] | None = None,
            fence_stop: bool = False,
            extra_eos: Sequence[int] | None = None,
        ) -> None:
            if not idxs:
                return
            sub_p = [prompts_rep[k] for k in idxs]
            sub_c, sub_l, sub_pi, sub_ci = _batch_generate(
                model,
                tokenizer,
                sub_p,
                max_new_tokens=max_new,
                temperature=0.8,
                top_p=0.95,
                batch_size=gen_bs,
                stop_strings=stops,
                stop_on_code_fence=fence_stop,
                extra_eos_token_ids=extra_eos,
            )
            for pos, orig_i in enumerate(idxs):
                completions[orig_i] = sub_c[pos]
                comp_lens[orig_i] = sub_l[pos]
                prompt_ids_rep[orig_i] = sub_pi[pos]
                comp_ids_rep[orig_i] = sub_ci[pos]

        if syn_indices and ans_indices and (len(syn_indices) + len(ans_indices)) <= gen_bs:
            # Single-pass combined decode for dual-orientation arms (`popperian_dual`, `syn_exec`):
            # halves weight-bandwidth reads (~1.8x faster) while preserving exact per-row stopping & trimming!
            comb_idxs = syn_indices + ans_indices
            comb_modes = (["code_fence"] * len(syn_indices)) + (["tag"] * len(ans_indices))
            sub_p = [prompts_rep[k] for k in comb_idxs]
            sub_c, sub_l, sub_pi, sub_ci = _batch_generate(
                model,
                tokenizer,
                sub_p,
                max_new_tokens=min(max_completion_tokens, 384),
                temperature=0.8,
                top_p=0.95,
                batch_size=gen_bs,
                stop_strings=["</answer>"],
                row_stop_modes=comb_modes,
            )
            for pos, orig_i in enumerate(comb_idxs):
                completions[orig_i] = sub_c[pos]
                comp_lens[orig_i] = sub_l[pos]
                prompt_ids_rep[orig_i] = sub_pi[pos]
                comp_ids_rep[orig_i] = sub_ci[pos]
        else:
            _fill_rollout(
                syn_indices,
                max_new=min(max_completion_tokens, 320),
                fence_stop=True,
            )
            _fill_rollout(
                ans_indices,
                max_new=min(max_completion_tokens, 384),
                stops=["</answer>"],
            )
        _fill_rollout(
            other_indices,
            max_new=max_completion_tokens,
            fence_stop=True,
        )
        gen_sec = round(time.perf_counter() - t_gen0, 2)
        t_ver0 = time.perf_counter()

        # Deterministic binary {0, 1} verification (parallelized with 8 workers for PyRefute-600 sandbox!)
        rewards: list[float] = []
        n_syn_checks = 0
        n_syn_fallbacks = 0
        if env_name == "pyrefute_600" and arm != "spurious_reward":
            def _verify_pyrefute_one(idx: int) -> float:
                comp = completions[idx]
                ttype, _, meta = batch_items[idx // group_size]
                if ttype == "pr_syn":
                    ok, _ = verify_pyrefute_synthesis(meta, extract_python_code(comp))
                    return 1.0 if ok else 0.0
                if ttype == "pr_ref":
                    w = _parse_pyrefute_witness(comp)
                    ok = (w is not None) and verify_pyrefute_witness(meta, meta.mutant_code, w)
                    return 1.0 if ok else 0.0
                return 0.0

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                rewards = list(ex.map(_verify_pyrefute_one, range(len(completions))))
        else:
            for idx, comp in enumerate(completions):
                ttype, _, meta = batch_items[idx // group_size]
                if arm == "spurious_reward":
                    # 2506.10947 spurious control: deterministic non-semantic hash parity of stripped text
                    h_byte = hashlib.sha256(comp.strip().encode("utf-8")).digest()[0]
                    rewards.append(1.0 if (h_byte % 2 == 0) else 0.0)
                elif ttype == "syn":
                    code_key = (meta.spec_id, extract_python_code(comp).strip())
                    vr = syn_ver_cache.get(code_key)
                    if vr is None:
                        vr = verify_synthesis(meta, comp)
                        if len(syn_ver_cache) < 10000:
                            syn_ver_cache[code_key] = vr
                    n_syn_checks += 1
                    if vr.used_fallback:
                        n_syn_fallbacks += 1
                    rewards.append(1.0 if vr.passed else 0.0)
                elif ttype == "ref":
                    s, m = meta
                    w_key = (m.mutant_id, comp.strip())
                    ok = wit_ver_cache.get(w_key)
                    if ok is None:
                        ok, _ = verify_witness(s, m.mutant_code, comp)
                        if len(wit_ver_cache) < 10000:
                            wit_ver_cache[w_key] = bool(ok)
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

        # Full-batch group-level advantages, p_pos (precomputed BEFORE microbatching!), & zero-variance tracking
        advantages: list[float] = []
        zero_var_groups = 0
        for g_i in range(batch_prompts):
            gr = rewards[g_i * group_size : (g_i + 1) * group_size]
            if min(gr) == max(gr):
                zero_var_groups += 1
            advantages.extend(compute_dr_grpo_advantages(gr).tolist())
        p_pos_list = compute_group_p_pos(rewards, group_size).tolist()

        ver_sec = round(time.perf_counter() - t_ver0, 2)
        t_trn0 = time.perf_counter()
        log_this_step = (step in (1, 2, 5)) or (step % 10 == 0) or (step in eval_steps)

        # Policy update over VRAM-scaled micro-batches (exact length-unbiased normalization + OOM auto-backoff!)
        model.train()
        n_total = len(prompts_rep)
        dev = next(model.parameters()).device
        adv_t = torch.tensor(advantages, dtype=torch.float32, device=dev)
        rew_t = torch.tensor(rewards, dtype=torch.float32, device=dev)
        p_pos_t = torch.tensor(p_pos_list, dtype=torch.float32, device=dev)

        while True:
            optimizer.zero_grad(set_to_none=True)
            entropies: list[float] = []
            loss_val = 0.0
            did_backward = False
            oom_retry = False
            tok_lp = None
            mask = None
            loss = None
            try:
                for start_mb in range(0, n_total, micro_bs):
                    end_mb = min(n_total, start_mb + micro_bs)
                    sl = slice(start_mb, end_mb)
                    p_ids_mb = prompt_ids_rep[sl]
                    c_ids_mb = comp_ids_rep[sl]
                    mb_adv = adv_t[sl]
                    mb_rew = rew_t[sl]
                    mb_p_pos = p_pos_t[sl]
                    mb_scale = float(end_mb - start_mb) / float(max(1, n_total))

                    # Skip inactive microbatches cleanly to save GPU time (safe even when micro_bs < group_size!)
                    if arm != "nopo" and float(mb_adv.abs().max().item()) < 1e-8:
                        continue
                    if arm == "nopo":
                        has_active_neg = bool(((mb_rew < 0.5) & (mb_p_pos > 0.0)).any().item())
                        if not has_active_neg:
                            continue

                    tok_lp, mask, ent = _compute_token_logprobs(
                        model,
                        tokenizer,
                        prompt_id_lists=p_ids_mb,
                        completion_id_lists=c_ids_mb,
                        requires_grad=True,
                        chunk_tokens=logprob_chunk_tokens,
                        compute_entropy=log_this_step,
                    )
                    if log_this_step:
                        entropies.append(ent)
                    if arm == "nopo":
                        lp_ref, _ = _compute_ref_logprobs(
                            model,
                            ref_model,
                            use_lora,
                            tokenizer,
                            prompt_id_lists=p_ids_mb,
                            completion_id_lists=c_ids_mb,
                        )
                        t_min = min(tok_lp.shape[1], lp_ref.shape[1])
                        loss = (
                            torch_nopo_step_loss(
                                tok_lp[:, :t_min],
                                lp_ref[:, :t_min],
                                mb_rew,
                                mask[:, :t_min],
                                p_pos=mb_p_pos,
                                max_completion_tokens=max_completion_tokens,
                                beta=float(cfg.get("nopo_beta", 1.0)),
                            )
                            * mb_scale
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
                            * mb_scale
                        )
                    loss.backward()
                    loss_val += float(loss.item())
                    did_backward = True
                    tok_lp = None
                    mask = None
                    loss = None
                break
            except RuntimeError as exc:
                is_oom = "out of memory" in str(exc).lower() or "cublas_status_alloc_failed" in str(exc).lower()
                if is_oom and (micro_bs > 1 or not use_grad_ckpt):
                    # Clear traceback frames BEFORE exiting except so failed forward-pass activations are freed!
                    traceback.clear_frames(exc.__traceback__)
                    micro_bs = max(1, micro_bs // 2)
                    oom_retry = True
                else:
                    raise
            if oom_retry:
                tok_lp = None
                mask = None
                loss = None
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if not use_grad_ckpt and micro_bs <= 4:
                    use_grad_ckpt = True
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                    if use_lora:
                        model.enable_input_require_grads()
                    print(
                        f"[popper] Training OOM at step {step} -> enabled grad_ckpt, micro_bs={micro_bs} & retrying",
                        flush=True,
                    )
                else:
                    print(
                        f"[popper] Training OOM at step {step} -> backing off micro_bs to {micro_bs} & retrying",
                        flush=True,
                    )
                continue

        grad_norm = 0.0
        if did_backward:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()
        completed_steps = step

        trn_sec = round(time.perf_counter() - t_trn0, 2)
        step_sec = round(time.perf_counter() - ts, 2)
        if log_this_step:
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
                "gen_seconds": gen_sec,
                "verify_seconds": ver_sec,
                "train_seconds": trn_sec,
            }
            step_logs.append(log_row)
            print(
                f"[popper] {run_id} step {step}/{steps}: r={log_row['mean_reward']:.3f} "
                f"zvar={log_row['zero_var_group_frac']:.2f} H={log_row['token_entropy']:.3f} "
                f"tok={log_row['mean_comp_tokens']:.0f}/{log_row['p95_comp_tokens']:.0f} "
                f"gnorm={log_row['grad_norm']:.3f} ({step_sec}s: gen={gen_sec}s ver={ver_sec}s trn={trn_sec}s)",
                flush=True,
            )

        # P0-G5 Fast Mid-60 Intermediate Trajectory Envelope Checkpoint Evaluation
        # On A100/G4/H100 (vram >= 36GB): run ALL eval_steps {20, 40, 50, 75}.
        # On L4 (vram < 36GB): run step==50 (or extra steps) only when >= 1650s remain so
        # 1.5B Full-FT RLVR reliably reaches >= 85-100 steps inside a single L4 burst!
        should_run_mid_ckpt = (
            step in eval_steps
            and step < steps
            and guard.remaining_sec >= (eval_reserve_sec + 220.0)
            and (vram_gb >= 36.0 or guard.remaining_sec >= 1650.0)
        )
        if should_run_mid_ckpt:
            kl_t = _measure_probe_kl(
                model,
                ref_model,
                use_lora,
                tokenizer,
                probe_prompts,
                micro_bs=micro_bs,
                gen_batch_size=probe_gen_bs,
            )
            ev_mid = _eval_z3spec_checkpoint(
                model,
                tokenizer,
                model_id,
                id_specs_mid60,
                ood_specs_mid60,
                id_muts_mid60,
                n_syn_samples=32,
                n_ref_samples=8,
                max_new_tokens=max_completion_tokens,
                gen_batch_size=eval_gen_bs,
                ref_gen_batch_size=ref_eval_gen_bs,
                spec_index_by_id=id_spec_index_by_id,
            )
            trajectory[str(step)] = {
                "step": step,
                "kl_from_base": round(kl_t, 5),
                "mid60_indices": id_mid_idx,
                **ev_mid,
            }
            print(
                f"[popper] {run_id} CKPT@{step} (mid60): KL={kl_t:.4f} "
                f"ID p@1={ev_mid['z3_id_syn']['pass_at_k']['1']:.3f} p@32={ev_mid['z3_id_syn']['pass_at_k']['32']:.3f} "
                f"OOD p@1={ev_mid['z3_ood_syn']['pass_at_k']['1']:.3f} p@32={ev_mid['z3_ood_syn']['pass_at_k']['32']:.3f} "
                f"Ref p@1={ev_mid['z3_id_ref_narrow']['pass_at_k']['1']:.3f} ({ev_mid['eval_seconds']}s)"
            )
            if save_checkpoint_dir is not None:
                _save_training_checkpoint(
                    save_checkpoint_dir,
                    model=model,
                    optimizer=optimizer,
                    step=completed_steps,
                    rng_train=rng_train,
                    trajectory=trajectory,
                    step_logs=step_logs,
                    use_lora=use_lora,
                )

    if save_checkpoint_dir is not None and completed_steps >= steps:
        _save_training_checkpoint(
            save_checkpoint_dir,
            model=model,
            optimizer=optimizer,
            step=completed_steps,
            rng_train=rng_train,
            trajectory=trajectory,
            step_logs=step_logs,
            use_lora=use_lora,
        )

    # 6. Final Full Checkpoint Evaluation (step == completed_steps), guarded by WallClockGuard
    pyrefute_pre_ood: dict[str, Any] = {}
    existing_traj = trajectory.get(str(completed_steps))
    if (
        isinstance(existing_traj, dict)
        and "z3_id_syn" in existing_traj
        and guard.remaining_sec < strat100_thresh_sec
    ):
        print(
            f"[popper] WallClockGuard ({guard.remaining_sec:.0f}s left): reusing CKPT@{completed_steps} mid60 N=32 eval",
            flush=True,
        )
        kl_final = float(existing_traj.get("kl_from_base", 0.0))
        if env_name == "pyrefute_600" and pyrefute_path.is_file():
            if use_lora and hasattr(model, "merge_adapter"):
                model.merge_adapter()
            pyrefute_pre_ood = _eval_public_ood_benchmarks(
                model,
                tokenizer,
                model_id,
                gen_batch_size=max(16, eval_gen_bs // 2),
                n_code_samples=8,
                n_crux_items=200,
                pyrefute_path=pyrefute_path,
                guard=None,
                only_keys=("pyrefute_test_syn",),
            )
        z3_final = {
            "z3_id_syn": existing_traj["z3_id_syn"],
            "z3_ood_syn": existing_traj["z3_ood_syn"],
            "z3_id_ref_narrow": existing_traj["z3_id_ref_narrow"],
            "eval_seconds": existing_traj.get("eval_seconds", 0.0),
        }
        final_eval_meta = {
            "final_eval_shrunk": True,
            "final_eval_mode": "mid60_n32_reused",
            "eval_id_indices": id_mid_idx,
            "eval_ood_indices": ood_mid_idx,
        }
    else:
        kl_final = _measure_probe_kl(
            model,
            ref_model,
            use_lora,
            tokenizer,
            probe_prompts,
            micro_bs=micro_bs,
            gen_batch_size=probe_gen_bs,
        )
        # Merge LoRA once after training + checkpoint + KL measurement for 2.5x faster final eval!
        if use_lora and hasattr(model, "merge_adapter"):
            model.merge_adapter()
        # P1-3: Prioritize PyRefute-600 held-out test eval FIRST when env_name == "pyrefute_600"
        # so pyrefute_dual_beats_forward is NEVER starved by WallClockGuard!
        if env_name == "pyrefute_600" and pyrefute_path.is_file():
            print("[popper] Prioritizing PyRefute-600 test eval before Z3Spec/public OOD", flush=True)
            pyrefute_pre_ood = _eval_public_ood_benchmarks(
                model,
                tokenizer,
                model_id,
                gen_batch_size=max(16, eval_gen_bs // 2),
                n_code_samples=8,
                n_crux_items=200,
                pyrefute_path=pyrefute_path,
                guard=None,
                only_keys=("pyrefute_test_syn",),
            )
        z3_final, final_eval_meta = _run_guarded_final_eval(
            include_extra=(env_name != "pyrefute_600") and arm in ("falsify_only", "popperian_dual", "forward_only")
        )
        mid60_metrics = _compute_mid60_slice_metrics(
            z3_final,
            id_mid_idx,
            ood_mid_idx,
            id_specs,
            mut_narrow_id,
            eval_id_indices=final_eval_meta.get("eval_id_indices"),
            eval_ood_indices=final_eval_meta.get("eval_ood_indices"),
        )
        trajectory[str(completed_steps)] = {
            "step": completed_steps,
            "kl_from_base": round(kl_final, 5),
            **mid60_metrics,
            **z3_final,
        }

    out_path = MANIFEST_DIR / f"{run_id}.json"
    # Pre-OOD atomic checkpoint manifest so trained Z3Spec + trajectory + KL (+ PyRefute if prioritized) are never lost!
    initial_pub_ood: dict[str, Any] = {**pyrefute_pre_ood, "status": "pending"} if run_public_ood else dict(pyrefute_pre_ood)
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
            **final_eval_meta,
            "kl_final": round(kl_final, 5),
            "step_logs": step_logs,
            "trajectory": trajectory,
            "final_z3": z3_final,
            "public_ood": initial_pub_ood,
        },
        "per_item_outcomes": {
            "z3_id_syn_counts": z3_final["z3_id_syn"]["counts_correct"],
            "z3_ood_syn_counts": z3_final["z3_ood_syn"]["counts_correct"],
            "z3_id_ref_narrow_counts": z3_final["z3_id_ref_narrow"]["counts_correct"],
        },
    }
    write_verified_manifest(out_path, manifest)

    ood_pub: dict[str, Any] = dict(pyrefute_pre_ood)
    if run_public_ood and guard.remaining_sec >= 120.0:
        rem_ood_keys = (
            ("cruxeval_i", "cruxeval_o", "humaneval_plus", "mbpp_plus")
            if "pyrefute_test_syn" in pyrefute_pre_ood
            else None
        )
        rest_pub = _eval_public_ood_benchmarks(
            model,
            tokenizer,
            model_id,
            gen_batch_size=max(16, eval_gen_bs // 2),
            n_code_samples=8,
            n_crux_items=200,
            pyrefute_path=pyrefute_path,
            guard=guard,
            only_keys=rem_ood_keys,
        )
        ood_pub.update(rest_pub)
        if "pyrefute_test_syn" in pyrefute_pre_ood:
            ood_pub["pyrefute_test_syn"] = pyrefute_pre_ood["pyrefute_test_syn"]
            ood_pub["ood_eval_seconds"] = round(
                float(pyrefute_pre_ood.get("ood_eval_seconds", 0.0)) + float(rest_pub.get("ood_eval_seconds", 0.0)),
                2,
            )
    elif run_public_ood:
        ood_pub.update({"skipped_by_wall_guard": True, "remaining_sec": round(guard.remaining_sec, 1)})

    manifest["wall_seconds"] = round(time.monotonic() - t_start, 2)
    manifest["metrics"]["public_ood"] = ood_pub
    digest = write_verified_manifest(out_path, manifest)
    id_pmax = z3_final["z3_id_syn"]["pass_at_k"].get("32", z3_final["z3_id_syn"]["pass_at_k"].get("16", 0.0))
    ood_pmax = z3_final["z3_ood_syn"]["pass_at_k"].get("32", z3_final["z3_ood_syn"]["pass_at_k"].get("16", 0.0))
    print(
        f"[popper] DONE {run_id}: steps={completed_steps} KL={kl_final:.4f} "
        f"ID p@1={z3_final['z3_id_syn']['pass_at_k']['1']:.3f} p@max={id_pmax:.3f} "
        f"OOD p@1={z3_final['z3_ood_syn']['pass_at_k']['1']:.3f} p@max={ood_pmax:.3f} "
        f"Ref p@1={z3_final['z3_id_ref_narrow']['pass_at_k']['1']:.3f} sha256={digest[:16]}"
    )

    del model, ref_model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return manifest
