"""Suite 4: SmolLM3-3B /no_think + zero midnight drift, Joint T_exec (P1-G5), Dr.GRPO & faithful NOPO."""

from __future__ import annotations

from datetime import datetime
import importlib.util
import json
from pathlib import Path
import jinja2
import numpy as np
import pytest

from popper.analysis.manifest import validate_manifest, write_verified_manifest
from popper.envs.z3spec import DomainBox, SpecItem, extract_python_code
from popper.rl.colab_runner import (
    _closing_fence_eos_ids,
    _compute_token_logprobs,
    _select_stratified_indices,
    _select_stratified_mid60_indices,
    _trim_ids_to_tag,
)
from popper.rl.dr_grpo import (
    compute_dr_grpo_advantages,
    compute_group_p_pos,
    compute_nopo_loss_and_weights,
    torch_dr_grpo_step_loss,
    torch_nopo_step_loss,
    verify_joint_exec,
)
from popper.rl.prompts import (
    SMOLLM3_STATIC_SYSTEM_OVERRIDE,
    SYN_ASSISTANT_PREFILL,
    build_exec_prompt,
    format_chat_prompt,
    format_syn_prompt,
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


def test_compute_group_p_pos_full_batch_before_microbatching() -> None:
    """P1-1: Full-batch p_pos precomputation stays exact when sliced to micro_bs=4 < group_size=8."""
    rewards = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    p_pos = compute_group_p_pos(rewards, group_size=8)
    assert p_pos.shape == (16,)
    assert np.allclose(p_pos[:8], 0.25)
    assert np.allclose(p_pos[8:], 0.50)
    # Second microbatch of size 4 (indices 4..7) contains ONLY negatives, yet retains group p_pos=0.25!
    assert np.allclose(p_pos[4:8], 0.25)


def test_torch_nopo_step_loss_microbatch_and_gradient_scale() -> None:
    """P1-1 PyTorch test: sequence-level NOPO works at micro_bs=4 < group_size=8 & matches Dr.GRPO grad scale."""
    torch = pytest.importorskip("torch")

    # Full group of G=8: 2 positives, 6 negatives -> p_pos = 0.25 for every sample in the group
    full_rewards = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    full_p_pos = compute_group_p_pos(full_rewards, group_size=8)
    full_adv = compute_dr_grpo_advantages(full_rewards)
    max_len = 64

    # Test BOTH microbatches of size micro_bs=4 (< group_size=8!)
    for mb_idx, sl in enumerate((slice(0, 4), slice(4, 8))):
        mb_rew = torch.tensor(full_rewards[sl], dtype=torch.float32)
        mb_p_pos = torch.tensor(full_p_pos[sl], dtype=torch.float32)
        mb_adv = torch.tensor(full_adv[sl], dtype=torch.float32)

        # Varying completion lengths (3, 5, 8, 2) to verify zero sequence-length bias!
        mask = torch.zeros((4, 10), dtype=torch.float32)
        for i, L in enumerate((3, 5, 8, 2)):
            mask[i, :L] = 1.0

        with torch.no_grad():
            base_lp = torch.linspace(-2.5, -0.5, steps=40, dtype=torch.float32).reshape(4, 10)

        # 1. At logp_new == logp_ref (delta_seq == 0): exact gradient match to Dr.GRPO on negatives, 0 on positives!
        lp_nopo = base_lp.clone().requires_grad_(True)
        loss_nopo = torch_nopo_step_loss(
            lp_nopo,
            base_lp,
            mb_rew,
            mask,
            p_pos=mb_p_pos,
            max_completion_tokens=max_len,
            beta=1.0,
        )
        loss_nopo.backward()

        lp_dr = base_lp.clone().requires_grad_(True)
        loss_dr = torch_dr_grpo_step_loss(
            lp_dr,
            base_lp,
            mb_adv,
            mask,
            max_completion_tokens=max_len,
        )
        loss_dr.backward()

        expected_neg_grad = 0.25 / float(4 * max_len)
        for i in range(4):
            valid = mask[i] > 0.5
            pad = ~valid
            assert torch.allclose(lp_nopo.grad[i, pad], torch.zeros_like(lp_nopo.grad[i, pad]))
            if mb_rew[i].item() > 0.5:
                # Unlabeled positives must receive exact zero gradient
                assert torch.allclose(lp_nopo.grad[i, valid], torch.zeros_like(lp_nopo.grad[i, valid]))
            else:
                # Verified negatives match Dr.GRPO per-token gradient to machine precision regardless of length!
                assert torch.allclose(
                    lp_nopo.grad[i, valid],
                    torch.full_like(lp_nopo.grad[i, valid], expected_neg_grad),
                    atol=1e-7,
                )
                assert torch.allclose(lp_nopo.grad[i, valid], lp_dr.grad[i, valid], atol=1e-7)

    # 2. Sequence-level boilerplate attenuation: suppressing wrong tokens dampens untouched shared syntax tokens!
    mb_rew = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    mb_p_pos = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float32)
    mask = torch.ones((4, 8), dtype=torch.float32)
    with torch.no_grad():
        lp_ref = torch.full((4, 8), -1.0, dtype=torch.float32)
    # Sample 0: tokens 0..5 are untouched boilerplate (delta=0), tokens 6..7 dropped sharply (delta=-24) -> delta_seq=-6
    lp_cur = lp_ref.clone()
    lp_cur[0, 6:] = -25.0
    lp_cur.requires_grad_(True)
    loss_sup = torch_nopo_step_loss(
        lp_cur,
        lp_ref,
        mb_rew,
        mask,
        p_pos=mb_p_pos,
        max_completion_tokens=max_len,
        beta=1.0,
    )
    loss_sup.backward()
    base_grad = 0.25 / float(4 * max_len)
    # Boilerplate tokens [0..5] in suppressed negative sequence 0 attenuate by > 100x automatically!
    assert float(lp_cur.grad[0, 0].item()) < base_grad * 0.01
    # Unsuppressed negative sequence 1 keeps full gradient
    assert np.isclose(float(lp_cur.grad[1, 0].item()), base_grad, atol=1e-7)


def test_stratified_mid60_indices_exact_12_per_family() -> None:
    """P0-4: Intermediate checkpoint slice selects exact 60 items (12 per family across 5 families)."""
    families = ("piecewise_lia", "modular_arith", "bitvector_8", "interval_clamp", "bounded_loop")
    domain = DomainBox(("x",), (-8,), (7,), logic="QF_LIA")
    specs = [
        SpecItem(f"s_{i}", "id_test", families[i % 5], "solve", domain, "d", "def solve(x):\n    return x\n", 1)
        for i in range(200)
    ]
    idx = _select_stratified_mid60_indices(specs, per_family=12)
    assert len(idx) == 60
    assert idx == list(range(0, 180, 3))
    counts = {f: 0 for f in families}
    for i in idx:
        counts[specs[i].family] += 1
    assert all(v == 12 for v in counts.values())


def test_launch_campaign_zero_session_collisions_and_cu_backfill(tmp_path: Path) -> None:
    """P0-6 & P1-6: 0 session-name collisions across all blocks & cu_spent manifest backfill."""
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "launch_campaign.py"
    spec = importlib.util.spec_from_file_location("launch_campaign", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    catalog = mod._build_job_catalog("testsha")
    all_jobs = [j for jobs in catalog.values() for j in jobs]
    sessions = [mod._session_name_for_run(j["run_id"]) for j in all_jobs]
    assert len(sessions) == len(set(sessions)), "Session name collision detected!"
    assert all(len(s) <= 21 and s.startswith("pop-") for s in sessions)

    # Test cu_spent lookup from lease ledger + verified SHA-256 backfill
    fake_broker = tmp_path / "colab_lease.py"
    fake_broker.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    ledger = tmp_path / "leases" / "cu_ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    sess = mod._session_name_for_run("b1_qwen15b_popperian_dual_s42")
    ledger.write_text(
        json.dumps({"session": sess, "cu_before": 100.0, "cu_after": 98.5, "cu_delta": 1.5}) + "\n"
        + json.dumps({"session": sess, "cu_before": 98.5, "cu_after": 94.25, "cu_delta": 4.25}) + "\n",
        encoding="utf-8",
    )
    cu = mod._lookup_cu_spent(str(fake_broker), sess)
    assert cu == pytest.approx(4.25)

    manifest_path = tmp_path / "b1_qwen15b_popperian_dual_s42.json"
    initial = {
        "run_id": "b1_qwen15b_popperian_dual_s42",
        "git_sha": "testsha",
        "model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "arm": "popperian_dual",
        "seed": 42,
        "gpu_type": "NVIDIA A100-SXM4-40GB",
        "cu_spent": 0.0,
        "metrics": {},
        "per_item_outcomes": {},
    }
    sha_before = write_verified_manifest(manifest_path, initial)
    sha_after = mod._backfill_manifest_cu_spent(manifest_path, cu)
    assert sha_after != sha_before
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["cu_spent"] == pytest.approx(4.25)
    assert loaded["content_sha256"] == sha_after
    assert validate_manifest(loaded) == []


def test_chunked_token_logprobs_exact_raw_ids_and_gradients() -> None:
    """P0-5 & P1-2 PyTorch test: chunked cross-entropy logprobs/entropy/grads match full log_softmax on raw IDs."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    torch.manual_seed(0)
    vocab = 32
    emb = 16

    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, emb)
            self.head = nn.Linear(emb, vocab)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            logits = self.head(self.embed(input_ids))
            return type("Out", (), {"logits": logits})()

    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 2

    model = _TinyLM()
    tok = _DummyTok()
    # Two examples with exact raw prompt + completion IDs (including EOS=2 at the end!)
    p_ids = [[1, 4, 5, 6], [1, 7, 8]]
    c_ids = [[9, 10, 11, 12, 13, 2], [14, 15, 2]]

    tok_lp, mask, mean_ent = _compute_token_logprobs(
        model,
        tok,
        prompt_id_lists=p_ids,
        completion_id_lists=c_ids,
        requires_grad=True,
        chunk_tokens=3,
    )
    assert mask.shape == (2, 9)
    # Example 0: p_len=4, c_len=6 -> mask positions [3..9) (6 tokens including EOS=2)
    assert int(mask[0].sum().item()) == 6
    assert torch.all(mask[0, :3] == 0.0) and torch.all(mask[0, 3:9] == 1.0)
    # Example 1: p_len=3, c_len=3 -> mask positions [2..5) (3 tokens including EOS=2)
    assert int(mask[1].sum().item()) == 3
    assert torch.all(mask[1, :2] == 0.0) and torch.all(mask[1, 2:5] == 1.0) and torch.all(mask[1, 5:] == 0.0)

    # Compare against exact naive full log_softmax + gather + entropy + gradients
    loss_chunked = -(tok_lp * mask).sum() / mask.sum()
    loss_chunked.backward()
    grads_chunked = [p.grad.detach().clone() for p in model.parameters()]

    model.zero_grad()
    inp = torch.tensor([[1, 4, 5, 6, 9, 10, 11, 12, 13, 2], [1, 7, 8, 14, 15, 2, 0, 0, 0, 0]], dtype=torch.long)
    logits = model(inp).logits[:, :-1, :].float()
    log_p = torch.log_softmax(logits, dim=-1)
    ref_lp = log_p.gather(-1, inp[:, 1:].unsqueeze(-1)).squeeze(-1)
    ref_ent = float(((-(log_p.exp() * log_p).sum(dim=-1) * mask).sum() / mask.sum()).item())
    loss_ref = -(ref_lp * mask).sum() / mask.sum()
    loss_ref.backward()
    grads_ref = [p.grad.detach().clone() for p in model.parameters()]

    assert torch.allclose(tok_lp.detach(), ref_lp.detach(), atol=1e-6)
    assert mean_ent == pytest.approx(ref_ent, abs=1e-5)
    for g1, g2 in zip(grads_chunked, grads_ref):
        assert torch.allclose(g1, g2, atol=1e-6)


def test_prefill_code_extraction_closing_fence_and_strat100() -> None:
    """Verify T_syn assistant prefill extraction, pure closing-fence EOS filtering, and strat100 indices."""
    # 1. Prefilled completion with trailing ``` and epilogue text
    prefilled = "def solve(a, b):\n    return a + b\n```\nExtra trailing prose."
    assert extract_python_code(prefilled) == "def solve(a, b):\n    return a + b"

    # 2. Unclosed leading fence
    unclosed = "```python\ndef solve(a, b):\n    return a - b"
    assert extract_python_code(unclosed) == "def solve(a, b):\n    return a - b"

    # 3. Full fenced block with preamble & epilogue
    fenced = "Sure!\n```python\ndef solve(a, b):\n    return a * b\n```\nHope this helps."
    assert extract_python_code(fenced) == "def solve(a, b):\n    return a * b"

    # 4. format_syn_prompt matches SmolLM3 /no_think template cleanly without destructive prefill
    domain = DomainBox(("a", "b"), (-16, -16), (15, 15), logic="QF_LIA")
    spec = SpecItem("s0", "test", "piecewise_lia", "solve", domain, "desc", "def solve(a, b):\n    return a\n", 1)
    tok_smol = _MockSmolLM3Tokenizer("05 December 2026")
    syn_p = format_syn_prompt(tok_smol, spec, "HuggingFaceTB/SmolLM3-3B")
    assert syn_p.endswith("<think>\n\n</think>\n" + SYN_ASSISTANT_PREFILL)

    # 4b. Verify idiomatic math.ceil / int(a/c) / AnnAssign / divmod / bit-mask lower to Z3 with 0 fallback!
    from popper.envs.z3spec import verify_synthesis

    mod_ref = (
        "def solve(a, b):\n"
        "    s = a + b\n"
        "    tq = s // 7 if s >= 0 else -((-s) // 7)\n"
        "    cq = (b + 4) // 5\n"
        "    return tq + cq + (a % 2)\n"
    )
    mod_spec = SpecItem("mod_unit", "test", "modular_arith", "solve", domain, "desc", mod_ref, 1)
    idiomatic_cand = (
        "import math\n"
        "def solve(a: int, b: int) -> int:\n"
        "    import math\n"
        "    s: int = a + b\n"
        "    tq: int = int(s / 7)\n"
        "    cq: int = math.ceil(b / 5)\n"
        "    return tq + cq + (a & 1)\n"
    )
    vr = verify_synthesis(mod_spec, idiomatic_cand)
    assert vr.passed and vr.verifier == "z3_unsat" and not vr.used_fallback

    # Malformed/wrong-name code must score ast_error (used_fallback=False, not inflating z3_fallback_rate!)
    vr_bad = verify_synthesis(mod_spec, "def wrong_name(a, b):\n    return 0\n")
    assert (not vr_bad.passed) and vr_bad.verifier == "ast_error" and (not vr_bad.used_fallback)

    # 4b2. Nested helper FunctionDef, top-level helper, list/Subscript, sorted, round, nonlinear mult & NameError!
    helper_ref = "def solve(a, b):\n    lo = min(a, b)\n    hi = max(a, b)\n    return max(-10, min(10, hi - lo))\n"
    helper_spec = SpecItem("helper_unit", "test", "interval_clamp", "solve", domain, "desc", helper_ref, 1)
    nested_and_sorted_cand = (
        "def clamp(x, lo, hi):\n"
        "    return max(lo, min(hi, x))\n"
        "def solve(a, b):\n"
        "    def diff(x, y):\n"
        "        return y - x\n"
        "    pair = sorted([a, b])\n"
        "    return clamp(diff(pair[0], pair[1]), -10, 10)\n"
    )
    vr_h = verify_synthesis(helper_spec, nested_and_sorted_cand)
    assert vr_h.passed and vr_h.verifier == "z3_unsat" and (not vr_h.used_fallback), f"Expected z3_unsat, got {vr_h}"

    # Runtime NameError crashes must classify as runtime_error (used_fallback=False, never fallback_128!)
    vr_ne = verify_synthesis(helper_spec, "def solve(a, b):\n    return total + a\n")
    assert (not vr_ne.passed) and vr_ne.verifier == "runtime_error" and (not vr_ne.used_fallback), f"Got {vr_ne}"

    # Nonlinear multiplication & round(a / 2) lower cleanly to Z3 (used_fallback=False)
    nl_ref = "def solve(a, b):\n    return a * b + (a ** 2)\n"
    nl_spec = SpecItem("nl_unit", "test", "piecewise_lia", "solve", domain, "desc", nl_ref, 1)
    vr_nl = verify_synthesis(nl_spec, "def solve(a, b):\n    return a * (b + a)\n")
    assert vr_nl.passed and vr_nl.verifier == "z3_unsat" and (not vr_nl.used_fallback), f"Got {vr_nl}"

    # 4c. _trim_ids_to_code_fence trims post-fence prose cleanly without re-tokenization
    from popper.rl.colab_runner import _trim_ids_to_code_fence

    class _PieceTok:
        def __init__(self, pieces: list[str]) -> None:
            self._pieces = pieces

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(self._pieces[i] for i in ids)

    pieces = ["```python\n", "def solve(a, b):\n", "    return a + b\n", "```", "\n\nHere ", "is ", "extra prose."]
    trimmed_ids, trimmed_txt = _trim_ids_to_code_fence(_PieceTok(pieces), list(range(len(pieces))))
    assert trimmed_ids == [0, 1, 2, 3]
    assert trimmed_txt.endswith("```") and "extra prose" not in trimmed_txt

    # 5. _closing_fence_eos_ids selects pure ``` tokens ONLY (never ```python!)
    class _FenceTok:
        def get_vocab(self) -> dict[str, int]:
            return {"```": 10, "\n```": 11, "```\n": 12, "```python": 13, "def": 14, "`": 15}

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            inv = {10: "```", 11: "\n```", 12: "```\n", 13: "```python", 14: "def", 15: "`"}
            return "".join(inv[i] for i in ids)

    assert _closing_fence_eos_ids(_FenceTok()) == [10, 11, 12]

    # 6. _select_stratified_indices(..., per_family=20) returns exact 100 items (20 per family across 5 families)
    fams = ["piecewise_lia", "modulo_div", "bitvec_xor", "loop_accum", "branch_state"]
    specs = [
        SpecItem(f"id_{i}", "test", fams[i % 5], "solve", domain, "d", "def solve(a, b):\n    return a\n", 1)
        for i in range(200)
    ]
    idx100 = _select_stratified_indices(specs, per_family=20)
    assert len(idx100) == 100
    assert len(set(idx100)) == 100
    counts = {}
    for i in idx100:
        counts[specs[i].family] = counts.get(specs[i].family, 0) + 1
    assert all(v == 20 for v in counts.values()) and len(counts) == 5

    # 7. _trim_ids_to_tag trims exact on-policy token prefix cleanly right after </answer>
    class _SeqTok:
        vocab = ["Reasoning ", "step.", "\n", "<answer>", '{"a": 1}', "</answer>", " extra", " chatter"]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(self.vocab[i] for i in ids)

    trimmed_ids, trimmed_txt = _trim_ids_to_tag(_SeqTok(), [0, 1, 2, 3, 4, 5, 6, 7], "</answer>")
    assert trimmed_ids == [0, 1, 2, 3, 4, 5]
    assert trimmed_txt.endswith("</answer>")
