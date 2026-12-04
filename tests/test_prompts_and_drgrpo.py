"""Suite 4: SmolLM3-3B /no_think + zero midnight drift, Joint T_exec (P1-G5), Dr.GRPO & faithful NOPO."""

from __future__ import annotations

from datetime import datetime
import jinja2
import numpy as np
import pytest

from popper.envs.z3spec import DomainBox, SpecItem
from popper.rl.dr_grpo import (
    compute_dr_grpo_advantages,
    compute_nopo_loss_and_weights,
    verify_joint_exec,
)
from popper.rl.prompts import (
    SMOLLM3_STATIC_SYSTEM_OVERRIDE,
    build_exec_prompt,
    format_chat_prompt,
    parse_joint_exec_answer,
)


class _MockSmolLM3Tokenizer:
    """Faithful replica of HuggingFaceTB/SmolLM3-3B chat_template.jinja override & strftime behavior."""

    TEMPLATE = (
        "{%- set sys = messages[0]['content'] if messages and messages[0]['role'] == 'system' else '' -%}"
        "{%- if '/system_override' in sys -%}"
        "<|im_start|>system\n{{ sys.replace('/system_override', '').strip() }}<|im_end|>\n"
        "{%- else -%}"
        "<|im_start|>system\n## Metadata\nToday Date: {{ strftime_now('%d %B %Y') }}\n"
        "Reasoning Mode: {{ '/think' if enable_thinking else '/no_think' }}\n\n{{ sys }}<|im_end|>\n"
        "{%- endif -%}"
        "{%- for m in messages if m['role'] != 'system' -%}"
        "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{%- endfor -%}"
        "<|im_start|>assistant\n{% if not enable_thinking %}<think>\n\n</think>\n{% endif %}"
    )

    def __init__(self, fake_date: str) -> None:
        self.fake_date = fake_date
        self.tmpl = jinja2.Template(self.TEMPLATE)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        return self.tmpl.render(
            messages=messages,
            enable_thinking=enable_thinking,
            strftime_now=lambda fmt: self.fake_date,
        )


def test_smollm3_static_system_override_no_think_and_zero_midnight_drift() -> None:
    """P1-G6: SmolLM3-3B prompt pins static date + /no_think inside /system_override with zero midnight drift."""
    tok_day1 = _MockSmolLM3Tokenizer("04 December 2026")
    tok_day2 = _MockSmolLM3Tokenizer("05 December 2026")

    p1 = format_chat_prompt(tok_day1, "Solve this.", "HuggingFaceTB/SmolLM3-3B")
    p2 = format_chat_prompt(tok_day2, "Solve this.", "HuggingFaceTB/SmolLM3-3B")

    assert p1 == p2, "Midnight date drift detected in SmolLM3-3B prompt!"
    assert "Today Date: 01 January 2026" in p1
    assert "Reasoning Mode: /no_think" in p1
    assert "<think>\n\n</think>\n" in p1
    assert "04 December 2026" not in p1
    assert "05 December 2026" not in p2


def test_joint_spec_code_t_exec_requires_both_outputs() -> None:
    """P1-G5: Joint T_exec requires BOTH S(x0) and P_eps(x0) to match (cannot ignore S)."""
    domain = DomainBox(("a", "b"), (-16, -16), (15, 15), logic="QF_LIA")
    ref = "def solve(a, b):\n    return a + b if a >= b else a - b\n"
    mut = "def solve(a, b):\n    return a + b if a > b else a - b\n"
    spec = SpecItem("exec_unit", "test", "piecewise_lia", "solve", domain, "desc", ref, 1)

    # Disagreeing point (a=5, b=5): S(5,5)=10, P(5,5)=0
    prompt = build_exec_prompt(spec, mut, (5, 5))
    assert "Specification S:" in prompt and "Candidate implementation P:" in prompt

    ok_both, parsed, exp = verify_joint_exec(spec, mut, (5, 5), '<answer>{"spec": 10, "code": 0}</answer>')
    assert ok_both and parsed == (10, 0) and exp == (10, 0)

    # Getting P(x0) right while ignoring S(x0) MUST FAIL!
    ok_code_only, _, _ = verify_joint_exec(spec, mut, (5, 5), '<answer>{"spec": 0, "code": 0}</answer>')
    assert not ok_code_only

    # Getting S(x0) right while ignoring P(x0) MUST FAIL!
    ok_spec_only, _, _ = verify_joint_exec(spec, mut, (5, 5), '<answer>{"spec": 10, "code": 10}</answer>')
    assert not ok_spec_only


def test_dr_grpo_unbiased_and_faithful_nopo_scale_matching() -> None:
    """P0-G1 & P1-G6: Dr.GRPO unbiased advantages + faithful NOPO reference-relative negative suppression."""
    # 1. Dr.GRPO: binary rewards -> zero-mean, bounded [-1, +1], zero variance -> all 0
    adv = compute_dr_grpo_advantages([1, 1, 0, 0, 0, 0, 0, 0])
    assert np.isclose(adv.sum(), 0.0)
    assert np.allclose(adv[:2], 0.75)
    assert np.allclose(adv[2:], -0.25)
    assert np.allclose(compute_dr_grpo_advantages([0, 0, 0, 0]), 0.0)
    assert np.allclose(compute_dr_grpo_advantages([1, 1, 1, 1]), 0.0)

    # 2. Faithful NOPO at pi_theta == pi_0:
    #    - Positives receive ZERO weight
    #    - Negatives receive exact scale-matched effective advantage = -p_pos (same as Dr.GRPO!)
    rewards = [1, 1, 0, 0, 0, 0, 0, 0]
    lp = [-10.0] * 8
    lr = [-10.0] * 8
    nopo = compute_nopo_loss_and_weights(rewards, lp, lr, beta=1.0)
    assert nopo["p_pos"] == pytest.approx(0.25)
    assert np.allclose(nopo["effective_advantages"][:2], 0.0)  # unlabeled positives
    assert np.allclose(nopo["effective_advantages"][2:], -0.25)  # exact match to Dr.GRPO -p_pos!

    # 3. All-zero group -> p_pos = 0 -> NOPO adapter cleanly zeroes loss (prevents unguided collapse!)
    nopo_zero = compute_nopo_loss_and_weights([0, 0, 0, 0], [-5.0] * 4, [-5.0] * 4)
    assert nopo_zero["loss"] == 0.0
    assert np.allclose(nopo_zero["effective_advantages"], 0.0)

    # 4. Reference-relative damping: as policy probability drops far below ref, suppression attenuates
    nopo_suppressed = compute_nopo_loss_and_weights([1, 0], [-10.0, -20.0], [-10.0, -10.0], beta=1.0)
    assert abs(nopo_suppressed["effective_advantages"][1]) < 1e-3
