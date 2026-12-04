"""RLVR training, prompts, Dr.GRPO, faithful NOPO, and atomic checkpointing."""

from popper.rl.prompts import (
    SMOLLM3_STATIC_SYSTEM_OVERRIDE,
    build_exec_prompt,
    build_falsify_prompt,
    build_synthesis_prompt,
    format_chat_prompt,
    parse_joint_exec_answer,
)
from popper.rl.dr_grpo import (
    RLArmConfig,
    compute_dr_grpo_advantages,
    compute_nopo_loss_and_weights,
    verify_joint_exec,
)

__all__ = [
    "RLArmConfig",
    "SMOLLM3_STATIC_SYSTEM_OVERRIDE",
    "build_exec_prompt",
    "build_falsify_prompt",
    "build_synthesis_prompt",
    "compute_dr_grpo_advantages",
    "compute_nopo_loss_and_weights",
    "format_chat_prompt",
    "parse_joint_exec_answer",
    "verify_joint_exec",
]
