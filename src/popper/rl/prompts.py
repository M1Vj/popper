"""Prompt templates, Joint Spec+Code T_exec parser, and SmolLM3-3B anti-drift lock.

Implements:
- P1-G5: Joint Spec+Code Forward Execution `T_exec` — given `(S, P_eps, x_0)` (balanced 50%
  agreeing / 50% disagreeing), the model must predict BOTH `(S(x_0), P_eps(x_0))` with
  `r_exec = 1` iff both match!
- P1-G6: `SmolLM3-3B` `/system_override` strips the default metadata block, so we pin a
  static metadata header (`Today Date: 01 January 2026\nReasoning Mode: /no_think`) inside
  `/system_override` alongside `enable_thinking=False` — guaranteeing exact in-distribution
  formatting AND zero midnight drift!
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from popper.envs.z3spec import SpecItem

SYSTEM_PROMPT_DEFAULT = (
    "You are a precise software verification and algorithm specialist. "
    "Follow the exact output format requested."
)

# P1-G6: Exact in-distribution SmolLM3-3B static metadata header pinned inside `/system_override`.
# Eliminates `strftime_now` midnight drift while preserving exact `Reasoning Mode: /no_think`
# (SmolLM3's jinja strips literal `/no_think` via `.replace("/no_think", "")`, so we use
# a sentinel token restored immediately after `apply_chat_template`).
_SMOLLM3_NO_THINK_SENTINEL = "__POPPER_SMOLLM3_NO_THINK__"
SMOLLM3_STATIC_SYSTEM_OVERRIDE = (
    "/system_override"
    "## Metadata\n\n"
    "Knowledge Cutoff Date: June 2025\n"
    "Today Date: 01 January 2026\n"
    f"Reasoning Mode: {_SMOLLM3_NO_THINK_SENTINEL}\n\n"
    "## Custom Instructions\n\n"
    "You are a precise software verification and algorithm specialist. "
    "Follow the exact output format requested."
)


def is_smollm3_model(model_id: str) -> bool:
    return "smollm3" in model_id.lower()


def is_qwen3_model(model_id: str) -> bool:
    return "qwen3" in model_id.lower()


def build_synthesis_prompt(spec: SpecItem) -> str:
    """Build T_syn (Forward Program Synthesis) prompt."""
    sig = f"def {spec.entry_point}({', '.join(spec.domain.param_names)}):"
    return (
        "Task: Forward Program Synthesis.\n"
        f"{spec.description}\n\n"
        f"Write a pure Python function `{sig}` implementing this specification exactly for all inputs in the domain.\n"
        "Return ONLY a single flat pure Python function inside one ```python ... ``` code block "
        "(integer arithmetic and conditionals only; no helper functions, imports, lists, floats, comments, docstrings, or explanation)."
    )


def build_falsify_prompt(
    spec: SpecItem,
    mutant_code: str,
    *,
    blind_spec: bool = False,
) -> str:
    """Build T_ref (Inverse Boundary Falsification) prompt.

    When `blind_spec=True`, hides specification `S` completely for the Phase-0
    Blind-Spec Leakage Gate (`< 15%` required).
    """
    param_fmt = ", ".join(f'"{p}": <int>' for p in spec.domain.param_names)
    if blind_spec:
        spec_section = (
            f"Input domain: {spec.domain.describe()}.\n"
            "(Specification hidden for blind-leakage audit.)\n"
        )
    else:
        spec_section = f"Specification S:\n{spec.description}\n"

    return (
        "Task: Inverse Boundary Falsification.\n"
        f"{spec_section}\n"
        f"Candidate implementation P:\n```python\n{mutant_code.strip()}\n```\n\n"
        "Find ONE concrete input x* inside the input domain such that P(x*) != S(x*).\n"
        "In ONE brief sentence (under 25 words), state the bug without testing multiple inputs, "
        f"then immediately output your final counterexample as JSON inside <answer>{{{param_fmt}}}</answer>."
    )


def build_exec_prompt(
    spec: SpecItem,
    mutant_code: str,
    x0: Sequence[int],
) -> str:
    """Build P1-G5 Joint Spec+Code Forward Execution (T_exec) prompt.

    Uses the EXACT same `(S, P_eps)` prompt pair as `T_ref`, plus a single concrete input
    `x0` (balanced 50% agreeing / 50% disagreeing). Requires predicting BOTH `S(x0)` AND
    `P_eps(x0)` so the policy cannot ignore either `S` or `P_eps`!
    """
    assign_str = ", ".join(f"{name}={val}" for name, val in zip(spec.domain.param_names, x0))
    return (
        "Task: Joint Specification and Code Forward Execution.\n"
        f"Specification S:\n{spec.description}\n\n"
        f"Candidate implementation P:\n```python\n{mutant_code.strip()}\n```\n\n"
        f"Concrete input x0: ({assign_str}).\n"
        "Compute BOTH the exact specification output S(x0) and the candidate program output P(x0).\n"
        'Show brief arithmetic (at most 3 short lines, under 60 words), then immediately output BOTH integer outputs inside '
        '<answer>{"spec": <int>, "code": <int>}</answer>.'
    )


def parse_joint_exec_answer(text: str) -> tuple[int, int] | None:
    """Parse `(y_spec, y_code)` from a `T_exec` completion."""
    m_ans = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    region = m_ans.group(1).strip() if m_ans else text.strip()

    # 1. Try JSON object {"spec": ..., "code": ...}
    m_json = re.search(r"\{[^{}]*\}", region)
    if m_json:
        try:
            obj = json.loads(m_json.group(0))
            if "spec" in obj and "code" in obj:
                return int(obj["spec"]), int(obj["code"])
        except Exception:
            pass

    # 2. Key-value regex
    m_s = re.search(r'(?:"spec"|\'spec\'|\bspec\b|S\(x0\))\s*[:=]\s*(-?\d+)', region, re.IGNORECASE)
    m_c = re.search(r'(?:"code"|\'code\'|\bcode\b|P\(x0\))\s*[:=]\s*(-?\d+)', region, re.IGNORECASE)
    if m_s and m_c:
        return int(m_s.group(1)), int(m_c.group(1))

    # 3. Pair tuple `(y_s, y_p)` inside <answer>
    m_tup = re.search(r"[\(\[]\s*(-?\d+)\s*,\s*(-?\d+)\s*[\)\]]", region)
    if m_tup:
        return int(m_tup.group(1)), int(m_tup.group(2))

    return None


def format_chat_prompt(
    tokenizer: Any,
    user_prompt: str,
    model_id: str,
    *,
    system_prompt: str | None = None,
) -> str:
    """Format a single-turn chat prompt with model-family-specific anti-think/anti-drift locks.

    - For `HuggingFaceTB/SmolLM3-3B`: uses `SMOLLM3_STATIC_SYSTEM_OVERRIDE` (which pins
      `Today Date: 01 January 2026` and `Reasoning Mode: /no_think` inside `/system_override`)
      AND passes `enable_thinking=False`.
    - For `Qwen/Qwen3-*`: passes `enable_thinking=False`.
    - For `Qwen/Qwen2.5-Coder-*`: standard chat template with deterministic system prompt.
    """
    if is_smollm3_model(model_id):
        sys_msg = system_prompt if system_prompt is not None else SMOLLM3_STATIC_SYSTEM_OVERRIDE
        if "/system_override" not in sys_msg:
            sys_msg = f"{SMOLLM3_STATIC_SYSTEM_OVERRIDE}\n{sys_msg}"
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_prompt},
        ]
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return rendered.replace(_SMOLLM3_NO_THINK_SENTINEL, "/no_think")

    sys_msg = system_prompt if system_prompt is not None else SYSTEM_PROMPT_DEFAULT
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_prompt},
    ]
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3_model(model_id):
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


SYN_ASSISTANT_PREFILL = ""


def format_syn_prompt(
    tokenizer: Any,
    spec: SpecItem,
    model_id: str,
    *,
    system_prompt: str | None = None,
) -> str:
    """Format T_syn prompt uniformly across all arms & models (no destructive mid-fence truncation)."""
    return format_chat_prompt(tokenizer, build_synthesis_prompt(spec), model_id, system_prompt=system_prompt)
