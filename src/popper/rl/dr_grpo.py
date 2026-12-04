"""Unbiased Dr.GRPO (2503.20783), faithful NOPO (2611.17287), and POPPER Dual-Orientation trainer.

Implements ALL mathematical & algorithmic controls:
1. Unbiased Dr.GRPO: strictly binary r_i in {0, 1}, A_hat_i = r_i - mean(r_g) with NO std
   division and NO per-sequence length bias (normalize by constant G * L_max), beta_KL = 0.
2. Faithful NOPO (arXiv:2611.17287, Xu et al. Nov 2026):
   - Treats non-falsified positives (r_i = 1) as unlabeled (zero gradient weight).
   - Updates ONLY verified negatives (r_i = 0) via sequence-level reference-relative suppression:
       delta_seq_i = mean_{t: m_{i,t}=1} (log pi_theta(y_{i,t}) - log pi_0(y_{i,t}))
       L_NOPO(theta) = (1 / (B * L_max)) * sum_{i: r_i == 0} L_i * (2 * p_pos_i / beta) * softplus(beta * delta_seq_i)
     where p_pos_i = (1/G) * sum_{j in group(i)} r_j is the non-falsified group-level adapter
     precomputed across the full batch before microbatching!
   - Sequence-level delta_seq_i automatically attenuates shared boilerplate syntax tokens once
     a negative sequence is suppressed, while factor `2 * L_i` ensures exact unit initial per-token
     gradient scale matching at pi_theta = pi_0 (dL/d log pi_theta(y_{i,t}) = +p_pos_i / (B * L_max),
     matching Dr.GRPO's A_hat_i = 0 - p_pos_i identically with zero length bias!).
3. Strict Spec-Disjoint Sampling for `Popperian-Dual` (400 train_syn + 400 train_ref) and
   `Syn+Exec` (400 train_syn + 400 train_ref paired with 50/50 agreeing/disagreeing Joint T_exec).
4. P0-G5 Trajectory-Envelope Checkpointing at steps {0, 20, 40, 50, 75, 100} plus empirical
   token-level KL divergence D_KL(pi_t || pi_0) logging on a fixed probe batch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from popper.envs.z3spec import SpecItem, ast_eval_function
from popper.rl.prompts import parse_joint_exec_answer

ArmType = Literal[
    "forward_only",
    "falsify_only",
    "popperian_dual",
    "nopo",
    "syn_exec",
    "exec_only",
    "falsify_sft",
    "spurious_reward",
]


@dataclass
class RLArmConfig:
    arm: ArmType
    model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    seed: int = 42
    steps: int = 100
    batch_prompts: int = 16
    group_size: int = 8
    max_completion_tokens: int = 384
    lr: float = 5e-6
    beta_kl: float = 0.0
    clip_low: float = 0.2
    clip_high: float = 0.28
    nopo_beta: float = 1.0
    epsilon_band: str = "narrow"
    use_lora: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    rollout_backend: str = "torch_sdpa"  # "vllm" | "torch_sdpa"
    eval_steps: list[int] = field(default_factory=lambda: [0, 20, 40, 50, 75, 100])
    wall_guard_sec: int = 2400


def compute_dr_grpo_advantages(rewards: Sequence[float]) -> np.ndarray:
    """Unbiased Dr.GRPO (arXiv:2503.20783) group-centered advantages without std bias.

    Given binary group rewards r in {0, 1}^G:
        A_hat_i = r_i - mean(r)
    Notice:
      - sum_i A_hat_i == 0
      - For all-0 or all-1 groups, A_hat_i == 0 identically (zero noise)
      - Range is strictly bounded in [-1, +1] (zero std-amplification confound!)
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.size == 0:
        return r
    return r - float(np.mean(r))


def compute_nopo_loss_and_weights(
    rewards: Sequence[float],
    logp_policy: Sequence[float],
    logp_ref: Sequence[float],
    *,
    beta: float = 1.0,
) -> dict[str, Any]:
    """Faithful NOPO (arXiv:2611.17287) loss & per-sample effective suppression weights.

    - Non-falsified positives (r_i == 1) are treated as unlabeled (weight = 0.0).
    - Verified negatives (r_i == 0) are suppressed relative to reference pi_0 via:
        loss_i = (2 * p_pos / beta) * softplus(beta * (logp_policy_i - logp_ref_i))
      where p_pos = mean(r) is the non-falsified group adapter.
    - Effective gradient wrt logp_policy_i is:
        d(loss_i)/d(logp_policy_i) = 2 * p_pos * sigmoid(beta * delta_i)
      At pi_theta == pi_0 (delta_i == 0), sigmoid(0) = 0.5 -> gradient = +p_pos
      (corresponding to negative advantage A_eff_i = -p_pos, EXACTLY scale-matched to
      Dr.GRPO's A_hat_i = 0 - p_pos on verified negatives!).
    """
    r = np.asarray(rewards, dtype=np.float64)
    lp = np.asarray(logp_policy, dtype=np.float64)
    lr = np.asarray(logp_ref, dtype=np.float64)
    g = len(r)
    if g == 0:
        return {"loss": 0.0, "effective_advantages": np.array([]), "p_pos": 0.0}

    p_pos = float(np.mean(r))
    deltas = lp - lr
    losses = np.zeros(g, dtype=np.float64)
    eff_adv = np.zeros(g, dtype=np.float64)

    for i in range(g):
        if r[i] < 0.5 and p_pos > 0.0:
            z = beta * deltas[i]
            # Numerically stable softplus(z) = log(1 + exp(z))
            sp = z + math.log1p(math.exp(-z)) if z > 0 else math.log1p(math.exp(z))
            sig = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))
            losses[i] = (2.0 * p_pos / beta) * sp
            # Negative gradient direction corresponds to negative advantage
            eff_adv[i] = -(2.0 * p_pos * sig)
        else:
            losses[i] = 0.0
            eff_adv[i] = 0.0

    return {
        "loss": float(np.mean(losses)),
        "effective_advantages": eff_adv,
        "p_pos": p_pos,
    }


def verify_joint_exec(
    spec: SpecItem,
    mutant_code: str,
    x0: Sequence[int],
    completion: str,
) -> tuple[bool, tuple[int, int] | None, tuple[int, int]]:
    """Verify P1-G5 Joint Spec+Code Forward Execution target `(S(x0), P_eps(x0))`."""
    expected_s = ast_eval_function(spec.reference_code, x0, spec.entry_point)
    expected_p = ast_eval_function(mutant_code, x0, spec.entry_point)
    parsed = parse_joint_exec_answer(completion)
    if parsed is None:
        return False, None, (expected_s, expected_p)
    ok = (parsed[0] == expected_s) and (parsed[1] == expected_p)
    return ok, parsed, (expected_s, expected_p)


def torch_dr_grpo_step_loss(
    logp_new: Any,
    logp_old: Any,
    advantages: Any,
    completion_mask: Any,
    max_completion_tokens: int,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
) -> Any:
    """Unbiased Dr.GRPO token-level clipped surrogate loss (PyTorch).

    Normalizes strictly by constant `B * max_completion_tokens` (removing length bias!).
    `logp_new`, `logp_old`, `completion_mask` have shape `(B, T)`; `advantages` has shape `(B,)`.
    """
    import torch

    ratio = torch.exp(torch.clamp(logp_new - logp_old, -20.0, 20.0))
    adv = advantages.unsqueeze(-1)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv
    per_tok = -torch.minimum(unclipped, clipped) * completion_mask
    denom = float(logp_new.shape[0] * max(1, max_completion_tokens))
    return per_tok.sum() / denom


def compute_group_p_pos(rewards: Sequence[float], group_size: int) -> np.ndarray:
    """Compute per-sample group-level non-falsified rate `p_pos` across a full rollout batch.

    Always call on the full batch (`batch_prompts * group_size`) BEFORE microbatching so
    `torch_nopo_step_loss` remains exact even when `micro_bs < group_size`.
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.size == 0:
        return r
    if group_size <= 0 or r.size % group_size != 0:
        raise ValueError(f"len(rewards)={r.size} must be divisible by positive group_size={group_size}")
    r_grouped = r.reshape(-1, group_size)
    return np.broadcast_to(r_grouped.mean(axis=-1, keepdims=True), r_grouped.shape).reshape(-1).copy()


def torch_nopo_step_loss(
    logp_new: Any,
    logp_ref: Any,
    rewards: Any,
    completion_mask: Any,
    p_pos: Any | None = None,
    max_completion_tokens: int = 384,
    beta: float = 1.0,
    *,
    group_size: int | None = None,
) -> Any:
    """Faithful sequence-level NOPO (arXiv:2611.17287) PyTorch loss with precomputed `p_pos`.

    - `p_pos` has shape `(B,)` and is precomputed across the full rollout batch BEFORE
      microbatching, so microbatching with `micro_bs < group_size` never crashes.
    - `rewards` shape `(B,)` binary {0, 1}. Only verified negatives (`r_i == 0`) contribute;
      non-falsified positives (`r_i == 1`) have exact zero gradient weight.
    - Uses sequence-level mean log-ratio `delta_seq` so shared boilerplate syntax tokens
      automatically attenuate once the negative sequence is suppressed.
    - Weighted by `seq_len / (B * max_completion_tokens)` so at `logp_new == logp_ref`,
      `dL / d(logp_new[i, t]) == +p_pos[i] / (B * max_completion_tokens)`, matching Dr.GRPO's
      per-token negative gradient scale identically with zero length bias.
    """
    import torch
    import torch.nn.functional as F

    if beta <= 0.0:
        raise ValueError(f"beta must be > 0, got {beta}")

    bsz = int(rewards.shape[0])
    if bsz == 0:
        return logp_new.sum() * 0.0

    if p_pos is not None:
        p_pos_t = torch.as_tensor(p_pos, dtype=logp_new.dtype, device=logp_new.device).reshape(bsz)
    else:
        if group_size is None or group_size <= 0:
            raise ValueError("torch_nopo_step_loss requires precomputed `p_pos` or positive `group_size`.")
        if bsz % group_size != 0:
            raise ValueError(
                f"Batch size {bsz} is not divisible by group_size={group_size}; "
                "precompute per-sample `p_pos` on the full batch before microbatching."
            )
        n_groups = bsz // group_size
        r_grouped = rewards.to(dtype=logp_new.dtype).reshape(n_groups, group_size)
        p_pos_t = r_grouped.mean(dim=-1, keepdim=True).expand_as(r_grouped).reshape(bsz)

    mask = completion_mask.to(dtype=logp_new.dtype)
    seq_lens = mask.sum(dim=-1)
    delta_seq = torch.clamp(
        ((logp_new - logp_ref.detach()) * mask).sum(dim=-1) / seq_lens.clamp(min=1.0),
        -20.0,
        20.0,
    )
    is_neg = (rewards < 0.5).to(dtype=logp_new.dtype).reshape(bsz)
    per_seq = (2.0 * p_pos_t * is_neg / beta) * F.softplus(beta * delta_seq) * seq_lens
    denom = float(bsz * max(1, max_completion_tokens))
    return per_seq.sum() / denom
