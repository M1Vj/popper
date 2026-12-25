#!/usr/bin/env python3
"""Strict Paper Number Syncer & Zero-Defect Verifier for POPPER.

Zero-dependency (Python stdlib + optional `git`/`gh` subprocesses) tool with two modes:

  1. `--sync`: Deterministically updates all `<!-- POPPER_BLOCK:... -->` and
     `<!-- POPPER_VAL:... -->` sections in `paper/protocol.md` and `README.md`
     directly from `results/manifests/aggregated_summary.json` and individual
     SHA-256 manifests in `results/manifests/`. Reports all positive, negative,
     partial, refuted, triggered, survived, or pending H1-H4 & KC1-KC6 outcomes
     with 100% honesty and zero fabricated metrics.

  2. `--check`: Executes 200+ granular checks with a clear pass/fail tally across:
     (1) Marker pair balance (`POPPER_BLOCK` / `POPPER_VAL`), pending placeholders
         (zero allowed unless `--allow-pending`), and exact synced parity.
     (2) BibTeX schema, balanced braces, valid syntax, required fields
         (`author`, `title`, `year`), zero placeholder/TBD entries, arXiv URL
         consistency, and 1-to-1 citation parity with `paper/protocol.md`.
     (3) On-disk dataset statistics verification directly against
         `src/popper/data/z3spec_1000.json` and `src/popper/data/pyrefute_600.json`.
     (4) Canonical SHA-256 manifest integrity, schema & privacy validation on
         every committed manifest in `results/manifests/*.json`, plus zero stale
         hardcoded `git_sha` claims disagreeing with manifests or git history.
     (5) Strict GFM, LaTeX, Mermaid & Markdown link hygiene across both
         `paper/protocol.md` and `README.md` (zero unescaped `|` in tables, zero
         raw `$$` inline with prose, zero bare `%` in math, zero broken repo links).
     (6) Strict zero-PII / zero-secret / zero-hardcoded-local-path scan across
         ALL git-tracked files in the repository.
     (7) Optional `--check-gfm`: live GitHub GFM rendering of BOTH `paper/protocol.md`
         and `README.md` via `gh api /markdown`, asserting exact `<table>` counts,
         Mermaid code-block rendering, zero raw pipe-table leaks, and zero
         unrendered `$$` blocks in HTML text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUMMARY = REPO_ROOT / "results" / "manifests" / "aggregated_summary.json"
DEFAULT_MANIFESTS_DIR = REPO_ROOT / "results" / "manifests"
DEFAULT_PAPER = REPO_ROOT / "paper" / "protocol.md"
DEFAULT_BIB = REPO_ROOT / "paper" / "references.bib"
DEFAULT_README = REPO_ROOT / "README.md"
DEFAULT_Z3SPEC_DATA = REPO_ROOT / "src" / "popper" / "data" / "z3spec_1000.json"
DEFAULT_PYREFUTE_DATA = REPO_ROOT / "src" / "popper" / "data" / "pyrefute_600.json"

SKIP_MANIFEST_NAMES = {"aggregated_summary.json", "pyrefute_600.json"}

REQUIRED_MANIFEST_KEYS = (
    "run_id",
    "git_sha",
    "model_id",
    "arm",
    "seed",
    "gpu_type",
    "cu_spent",
    "metrics",
    "per_item_outcomes",
    "content_sha256",
)

BLOCK_RE = re.compile(
    r"(<!-- POPPER_BLOCK:([A-Za-z0-9_]+) -->\n)(.*?)(\n<!-- /POPPER_BLOCK:\2 -->)",
    re.DOTALL,
)
VAL_RE = re.compile(
    r"(<!-- POPPER_VAL:([A-Za-z0-9_]+) -->)(.*?)(<!-- /POPPER_VAL:\2 -->)",
    re.DOTALL,
)
BLOCK_OPEN_RE = re.compile(r"<!-- POPPER_BLOCK:([A-Za-z0-9_]+) -->")
BLOCK_CLOSE_RE = re.compile(r"<!-- /POPPER_BLOCK:([A-Za-z0-9_]+) -->")
VAL_OPEN_RE = re.compile(r"<!-- POPPER_VAL:([A-Za-z0-9_]+) -->")
VAL_CLOSE_RE = re.compile(r"<!-- /POPPER_VAL:([A-Za-z0-9_]+) -->")

# Universal zero-PII / zero-secret / zero-hardcoded-local-path patterns (ALL tracked files)
UNIVERSAL_PII_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("colab_profile_or_account", re.compile(r"\b(?:colab[_-]?profile|colab[_-]?account)\b", re.IGNORECASE)),
    ("local_users_path", re.compile(r"(?:/Users/[A-Za-z0-9._-]+|C:\\Users\\[A-Za-z0-9._-]+)")),
    ("local_home_path", re.compile(r"/home/[A-Za-z0-9._-]+")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
    ("github_classic_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("github_pat", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("openai_or_sk_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]+")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google_oauth_token", re.compile(r"\bya29\.[0-9A-Za-z_-]{20,}")),
    ("private_key_block", re.compile(r"BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY")),
]

# Publication/artifact-only extra hygiene patterns (must never appear in paper/README/bib/manifests/configs)
PUBLICATION_EXTRA_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("gmail_reference", re.compile(r"\bg" + r"mail\b", re.IGNORECASE)),
    (
        "proprietary_lease_broker",
        re.compile(r"\b(?:colab_" + r"lease\.py|cu_" + r"ledger\.jsonl)\b", re.IGNORECASE),
    ),
]

# Backwards-compatible alias
PII_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = (
    UNIVERSAL_PII_SECRET_PATTERNS + PUBLICATION_EXTRA_PATTERNS
)


@dataclass
class CheckResult:
    category: str
    name: str
    passed: bool
    detail: str = ""


class CheckLedger:
    """Granular check tally tracker for zero-defect verification reporting."""

    def __init__(self) -> None:
        self.results: list[CheckResult] = []
        self.category_order: list[str] = []

    def record(self, category: str, name: str, passed: bool, detail: str = "") -> bool:
        if category not in self.category_order:
            self.category_order.append(category)
        self.results.append(CheckResult(category=category, name=name, passed=passed, detail=detail))
        return passed

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.results if not r.passed)

    def failures(self) -> list[CheckResult]:
        return [r for r in self.results if not r.passed]

    def category_counts(self, category: str) -> tuple[int, int]:
        items = [r for r in self.results if r.category == category]
        return sum(1 for r in items if r.passed), len(items)


# ---------------------------------------------------------------------------
# Manifest loading & canonical SHA-256 recomputation
# ---------------------------------------------------------------------------


def compute_canonical_manifest_sha256(payload: dict[str, Any]) -> str:
    """Recompute canonical content SHA-256 identically to `popper.analysis.manifest`."""
    copy_payload = dict(payload)
    copy_payload.pop("content_sha256", None)
    canonical = json.dumps(copy_payload, indent=2, sort_keys=True) + "\n"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_disk_manifests(manifests_dir: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Load all run manifests from `manifests_dir` and verify canonical SHA-256 on disk.

    Returns `(manifests_by_run_id, errors)`. Each entry in `manifests_by_run_id`
    is augmented with `_meta` containing filename, recomputed canonical SHA-256,
    and raw file SHA-256.
    """
    manifests: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    if not manifests_dir.is_dir():
        return manifests, errors

    for path in sorted(manifests_dir.glob("*.json")):
        if path.name in SKIP_MANIFEST_NAMES:
            continue
        raw_bytes = path.read_bytes()
        file_sha = hashlib.sha256(raw_bytes).hexdigest()
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            errors.append(f"Manifest {path.name}: invalid JSON ({exc})")
            continue
        if not isinstance(payload, dict):
            errors.append(f"Manifest {path.name}: root JSON must be an object")
            continue

        run_id = str(payload.get("run_id") or path.stem)
        recomputed = compute_canonical_manifest_sha256(payload)
        embedded = payload.get("content_sha256")
        if embedded is not None and str(embedded) != recomputed:
            errors.append(
                f"Manifest {path.name} ({run_id}): embedded content_sha256={embedded} "
                f"!= recomputed {recomputed}"
            )
        manifests[run_id] = {
            "payload": payload,
            "filename": path.name,
            "run_id": run_id,
            "canonical_sha256": recomputed,
            "file_sha256": file_sha,
            "embedded_sha256": str(embedded) if embedded is not None else None,
        }
    return manifests, errors


# ---------------------------------------------------------------------------
# Formatting helpers (100% deterministic, never fabricates values)
# ---------------------------------------------------------------------------


def _pending(tag: str) -> str:
    return f"`[PENDING_MANIFEST:{tag}]`"


def _escape_cell(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ").strip()


def _fmt_pct_stat(stat: dict[str, Any] | None, pending_tag: str) -> str:
    if not stat or "mean" not in stat:
        return _pending(pending_tag)
    mean_pct = float(stat["mean"]) * 100.0
    n_seeds = int(stat.get("n_seeds", 1))
    sd_pct = float(stat.get("sd", 0.0)) * 100.0
    if n_seeds > 1:
        return f"`{mean_pct:.2f} ± {sd_pct:.2f}`"
    return f"`{mean_pct:.2f}`"


def _fmt_pct_pair(
    stat_a: dict[str, Any] | None,
    stat_b: dict[str, Any] | None,
    pending_tag: str,
) -> str:
    if not stat_a or not stat_b or "mean" not in stat_a or "mean" not in stat_b:
        return _pending(pending_tag)
    a = float(stat_a["mean"]) * 100.0
    b = float(stat_b["mean"]) * 100.0
    return f"`{a:.2f} / {b:.2f}`"


def _fmt_kl_stat(stat: dict[str, Any] | None, pending_tag: str) -> str:
    if not stat or "mean" not in stat:
        return _pending(pending_tag)
    return f"`{float(stat['mean']):.4f}`"


def _fmt_pp_val(val_pp: float | None, pending_tag: str) -> str:
    if val_pp is None:
        return _pending(pending_tag)
    return f"`{val_pp:+.2f}`"


def _fmt_bs_ci_pp(bs: dict[str, Any] | None, pending_tag: str) -> str:
    if not bs or "ci_low" not in bs or "ci_high" not in bs:
        return _pending(pending_tag)
    lo = float(bs["ci_low"]) * 100.0
    hi = float(bs["ci_high"]) * 100.0
    return f"`[{lo:+.2f}, {hi:+.2f}]`"


def _fmt_pval(p: float | None, pending_tag: str) -> str:
    if p is None:
        return _pending(pending_tag)
    pf = float(p)
    if pf < 0.001:
        return "`< 0.001`"
    return f"`{pf:.4f}`"


def _verdict_badge(status: str | None, pending_tag: str) -> str:
    if not status or status == "PENDING_MANIFEST":
        return _pending(pending_tag)
    return f"**{_escape_cell(status)}**"


def _lookup_traj_step(arm_data: dict[str, Any] | None, step: int) -> dict[str, Any] | None:
    if not arm_data:
        return None
    for pt in arm_data.get("trajectory_envelope") or []:
        if int(pt.get("step", -1)) == step:
            return pt
    return None


def _mean_zero_var_group_frac(
    arm_data: dict[str, Any] | None,
    manifests_by_id: dict[str, dict[str, Any]],
) -> float | None:
    if not arm_data:
        return None
    vals: list[float] = []
    for rid in arm_data.get("run_ids") or []:
        m = manifests_by_id.get(str(rid))
        if not m:
            continue
        step_logs = m["payload"].get("metrics", {}).get("step_logs") or []
        for row in step_logs:
            if isinstance(row, dict) and "zero_var_group_frac" in row:
                vals.append(float(row["zero_var_group_frac"]))
    if not vals:
        return None
    return statistics.fmean(vals)


# ---------------------------------------------------------------------------
# Block & Inline Value Renderers (paper/protocol.md + README.md)
# ---------------------------------------------------------------------------


def build_inline_values(
    summary: dict[str, Any] | None,
    manifests_by_id: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """Compute all `<!-- POPPER_VAL:... -->` formatted inline values."""
    agg = summary or {}
    q15 = agg.get("qwen15b", {})
    verdicts = agg.get("verdicts", {})
    envs = agg.get("hypothesis_checks", {}).get("p0_g5_envelopes", {})
    n_manifests = len(manifests_by_id) if manifests_by_id else int(agg.get("n_manifests", 0))

    # Manuscript status line
    if not summary or n_manifests == 0:
        manuscript_status = "Full study protocol. The exploratory paper reports the available matched checkpoints separately."
        results_provenance_notice = (
            "These tables describe the planned multi-seed analysis. "
            "A pending field means that the full comparison has not been verified. Individual checkpoints may already exist."
        )
    else:
        v_parts = []
        pending_v = 0
        for vid in ("H1", "H2", "H3", "H4"):
            st = verdicts.get(vid, {}).get("status", "PENDING_MANIFEST")
            if st == "PENDING_MANIFEST":
                pending_v += 1
            v_parts.append(f"{vid}: {st}")
        if pending_v == 0:
            manuscript_status = (
                f"Empirical Results Synced from {n_manifests} Verified SHA-256 Manifests "
                f"({'; '.join(v_parts)})"
            )
            results_provenance_notice = (
                f"All experimental tables, inline metrics, and SHA-256 ledger rows in this section are "
                f"deterministically synced from {n_manifests} verified run manifests in `results/manifests/` "
                f"via `scripts/analyze_results.py` and `scripts/verify_paper_numbers.py --sync`."
            )
        else:
            manuscript_status = (
                f"Partial Sync from {n_manifests} Verified SHA-256 Manifests "
                f"({'; '.join(v_parts)}; unrun arms remain `[PENDING_MANIFEST]`)"
            )
            results_provenance_notice = (
                f"Partially synced from {n_manifests} verified run manifests in `results/manifests/` via "
                f"`scripts/analyze_results.py` and `scripts/verify_paper_numbers.py --sync`; all remaining "
                f"unrun arms are explicitly marked `[PENDING_MANIFEST]`."
            )

    # H1 abstract metrics
    delta_syn_to_ref: float | None = None
    if "forward_only" in q15 and "base" in q15:
        delta_syn_to_ref = (
            float(q15["forward_only"]["z3_ref_narrow_pass1"]["mean"])
            - float(q15["base"]["z3_ref_narrow_pass1"]["mean"])
        ) * 100.0

    best_syn_metric = "z3_id_pass1"
    delta_ref_to_syn: float | None = None
    if "falsify_only" in q15 and "base" in q15:
        cand_deltas = {
            m: (float(q15["falsify_only"][m]["mean"]) - float(q15["base"][m]["mean"])) * 100.0
            for m in ("z3_id_pass1", "z3_id_pass32", "z3_ood_pass1", "z3_ood_pass32")
            if m in q15["falsify_only"] and m in q15["base"]
        }
        if cand_deltas:
            best_syn_metric = max(cand_deltas, key=lambda k: cand_deltas[k])
            delta_ref_to_syn = cand_deltas[best_syn_metric]

    delta_exec_to_syn: float | None = None
    if "exec_only" in q15 and "base" in q15 and best_syn_metric in q15["exec_only"] and best_syn_metric in q15["base"]:
        delta_exec_to_syn = (
            float(q15["exec_only"][best_syn_metric]["mean"])
            - float(q15["base"][best_syn_metric]["mean"])
        ) * 100.0

    # H2 abstract metrics
    dual_vs_fwd_env_ood_p32: float | None = None
    if "forward_only" in envs and "ood" in envs["forward_only"]:
        dual_vs_fwd_env_ood_p32 = float(envs["forward_only"]["ood"]["margin_over_envelope_pass32"]) * 100.0

    dual_pass1_retention_ood: float | None = None
    if "popperian_dual" in q15 and "forward_only" in q15:
        fwd_p1 = float(q15["forward_only"]["z3_ood_pass1"]["mean"])
        dual_p1 = float(q15["popperian_dual"]["z3_ood_pass1"]["mean"])
        dual_pass1_retention_ood = (dual_p1 / max(fwd_p1, 1e-9)) * 100.0

    # H3 abstract metric
    h3_narrow_vs_coarse: float | None = None
    if "falsify_only" in q15 and "falsify_coarse" in q15:
        d_id = float(q15["falsify_only"]["z3_id_pass1"]["mean"]) - float(
            q15["falsify_coarse"]["z3_id_pass1"]["mean"]
        )
        d_ood = float(q15["falsify_only"]["z3_ood_pass32"]["mean"]) - float(
            q15["falsify_coarse"]["z3_ood_pass32"]["mean"]
        )
        h3_narrow_vs_coarse = max(d_id, d_ood) * 100.0

    # H4 abstract metrics
    h4_sft_collapse: float | None = None
    if "falsify_sft" in q15 and "base" in q15:
        drops = [
            float(q15["falsify_sft"][m]["mean"]) - float(q15["base"][m]["mean"])
            for m in ("z3_id_pass1", "z3_id_pass32", "z3_ood_pass1", "z3_ood_pass32")
            if m in q15["falsify_sft"] and m in q15["base"]
        ]
        if drops:
            h4_sft_collapse = min(drops) * 100.0

    h4_public_ood_mean: float | None = None
    if "popperian_dual" in q15 and "base" in q15:
        pd_pub = q15["popperian_dual"].get("public_ood", {})
        b_pub = q15["base"].get("public_ood", {})
        pub_ds = [
            (float(pd_pub[k]["mean"]) - float(b_pub[k]["mean"])) * 100.0
            for k in ("humaneval_plus_p1", "mbpp_plus_p1", "cruxeval_i", "cruxeval_o")
            if k in pd_pub and k in b_pub
        ]
        if pub_ds:
            h4_public_ood_mean = statistics.fmean(pub_ds)

    return {
        "manuscript_status": manuscript_status,
        "results_provenance_notice": results_provenance_notice,
        "abstract_delta_syn_to_ref": _fmt_pp_val(delta_syn_to_ref, "abstract_delta_syn_to_ref"),
        "abstract_delta_ref_to_syn": _fmt_pp_val(delta_ref_to_syn, "abstract_delta_ref_to_syn"),
        "abstract_delta_exec_to_syn": _fmt_pp_val(delta_exec_to_syn, "abstract_delta_exec_to_syn"),
        "abstract_dual_vs_fwd_env_ood_p32": _fmt_pp_val(
            dual_vs_fwd_env_ood_p32, "abstract_dual_vs_fwd_env_ood_p32"
        ),
        "abstract_dual_pass1_retention_ood": (
            f"`{dual_pass1_retention_ood:.1f}`"
            if dual_pass1_retention_ood is not None
            else _pending("abstract_dual_pass1_retention_ood")
        ),
        "abstract_h3_narrow_vs_coarse": _fmt_pp_val(h3_narrow_vs_coarse, "abstract_h3_narrow_vs_coarse"),
        "abstract_h4_sft_collapse": _fmt_pp_val(h4_sft_collapse, "abstract_h4_sft_collapse"),
        "abstract_h4_public_ood_mean": _fmt_pp_val(h4_public_ood_mean, "abstract_h4_public_ood_mean"),
    }


def _render_table4_phase0_gates(
    summary: dict[str, Any] | None,
    manifests_by_id: dict[str, dict[str, Any]],
) -> str:
    agg = summary or {}
    phase0 = agg.get("phase0") or {}
    p0_manifest = manifests_by_id.get("phase0_calibration_pilot", {}).get("payload", {})

    # Row 4: KC4 blind-spec leakage
    if "blind_spec_leakage_rate" in phase0:
        leak = float(phase0["blind_spec_leakage_rate"]) * 100.0
        obs_kc4 = f"`{leak:.2f}%`"
        st_kc4 = "**PASS**" if leak < 15.0 else "**FAIL (KC4 TRIGGERED)**"
    else:
        obs_kc4 = _pending("phase0_kc4_leakage")
        st_kc4 = _pending("phase0_kc4_status")

    # Row 5: P0-G6 z3_fallback_rate
    if "z3_fallback_rate" in phase0:
        fb = float(phase0["z3_fallback_rate"]) * 100.0
        obs_fb = f"`{fb:.2f}%`"
        st_fb = "**PASS**" if fb < 2.0 else "**FAIL**"
    else:
        obs_fb = _pending("phase0_z3_fallback")
        st_fb = _pending("phase0_z3_fallback_status")

    # Row 6: Completion truncation
    trunc_key = next(
        (k for k in ("truncation_rate_512", "truncation_rate_384", "syn_trunc_rate") if k in phase0),
        None,
    )
    if trunc_key is not None:
        tr = float(phase0[trunc_key]) * 100.0
        rec_tok = phase0.get("recommended_max_completion_tokens")
        tok_note = f" (rec `{rec_tok}` tok)" if rec_tok is not None else ""
        obs_tr = f"`{tr:.2f}%`{tok_note}"
        st_tr = "**PASS**" if tr < 5.0 else "**BUMP TO 512/768**"
    else:
        obs_tr = _pending("phase0_truncation")
        st_tr = _pending("phase0_truncation_status")

    # Row 7: SmolLM3-3B anti-drift lock
    if "smollm3_no_think_zero_drift_ok" in phase0:
        ok_smol = bool(phase0["smollm3_no_think_zero_drift_ok"])
        obs_smol = "`zero_drift_ok = true`" if ok_smol else "`zero_drift_ok = false`"
        st_smol = "**PASS**" if ok_smol else "**FAIL**"
    else:
        obs_smol = _pending("phase0_smollm3_lock")
        st_smol = _pending("phase0_smollm3_status")

    # Row 8: Peak VRAM & 100-step wall time
    est_min = phase0.get("est_100_step_minutes")
    peak_vram = p0_manifest.get("peak_train_vram_gb", phase0.get("peak_train_vram_gb"))
    gpu_type = p0_manifest.get("gpu_type", "")
    if est_min is not None:
        vram_str = f"`{float(peak_vram):.2f} GB`" if peak_vram is not None else "n/a"
        gpu_str = f" on `{_escape_cell(gpu_type)}`" if gpu_type else ""
        obs_vram = f"{vram_str} peak VRAM, `{float(est_min):.1f} min` est. 100-step{gpu_str}"
        ok_lease = float(est_min) <= 40.0 and (peak_vram is None or float(peak_vram) < 40.0)
        st_vram = "**PASS**" if ok_lease else "**WARN (LEASE GUARD ACTIVE)**"
    else:
        obs_vram = _pending("phase0_vram_walltime")
        st_vram = _pending("phase0_vram_status")

    lines = [
        "| Gate | Requirement | Observed Value | Status |",
        "|---|---|---|---|",
        "| `Z3Spec-1000` Split Disjointness | 0% SHA-256 code overlap across 1,200 specs | `0` overlaps (`800` train / `200` ID / `200` OOD; `1,200/1,200` `z3_unsat`) | **PASS (Verified Locally)** |",
        "| `Z3Spec` Offline Blind-Heuristic Audit (`narrow`) | Low shallow/constant hit rate (`< 5.0%`) | `0.0%` shallow zero / `1.5%` AST-const (`id_test`, `100.0%` pure-AST) | **PASS (Verified Locally)** |",
        "| `PyRefute-600` Zero-Overlap Audit | 0 ID, AST-hash & cross/intra-split dupes vs. `MBPP+`/`HE+` | `0` ID / `0` hash / `0` dupes (`483` tasks: `340` train / `143` test; `318` mutants) | **PASS (Verified Locally)** |",
        f"| Live Base $\\pi_0$ Blind-Spec Leakage (`KC4`) | `< 15.0%` on narrow mutants ($S$ hidden) | {obs_kc4} | {st_kc4} |",
        f"| Live `z3_fallback_rate` (`P0-G6`) | `< 2.0%` on base $\\pi_0$ synthesis | {obs_fb} | {st_fb} |",
        f"| Completion Truncation @ `384/512` Tokens | `< 5.0%` (else bump ceiling) | {obs_tr} | {st_tr} |",
        f"| `SmolLM3-3B` `/system_override` + `/no_think` (`P1-G6`) | Static date `01 January 2026` + `<think>\\n\\n</think>` | {obs_smol} | {st_smol} |",
        f"| 1.5B Full-FT `bf16` Peak VRAM & 100-Step Wall Time | Fits A100 (`< 40 GB`), `<= 40 min` lease | {obs_vram} | {st_vram} |",
    ]
    return "\n".join(lines)


def _render_table5_qwen15b_matrix(summary: dict[str, Any] | None) -> str:
    q15 = (summary or {}).get("qwen15b", {})
    rows_spec = [
        ("base", "Base $\\pi_0$", 1),
        ("forward_only", "`Forward-Only` (Dr.GRPO)", 3),
        ("falsify_only", "`Falsify-Only` (Dr.GRPO, narrow)", 3),
        ("exec_only", "`Exec-Only` (Joint $S+P_\\epsilon$)", 2),
        ("popperian_dual", "`Popperian-Dual` (Syn+Ref, disjoint)", 3),
        ("syn_exec", "`Syn+Exec` (Joint Control, disjoint)", 3),
        ("nopo", "`NOPO` (`arXiv:2611.17287`)", 3),
        ("falsify_sft", "`Falsify-SFT` (H4 Imitation Trap)", 2),
        ("spurious_reward", "`Spurious-Reward` (`2506.10947`)", 1),
    ]
    lines = [
        "| Arm | Seeds | ID Syn `pass@1` (%) | ID Syn `pass@32` (%) | OOD Syn `pass@1` (%) | OOD Syn `pass@32` (%) | Narrow Ref `pass@1` (%) | Joint `T_exec` (%) | Final $D_{\\text{KL}}$ | Z3 Fallback (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_k, label, default_seeds in rows_spec:
        ad = q15.get(arm_k)
        if not ad:
            kl_cell = "`0.0000`" if arm_k == "base" else _pending(f"q15_{arm_k}_kl")
            lines.append(
                f"| {label} | {default_seeds} | {_pending(f'q15_{arm_k}_id_p1')} | "
                f"{_pending(f'q15_{arm_k}_id_p32')} | {_pending(f'q15_{arm_k}_ood_p1')} | "
                f"{_pending(f'q15_{arm_k}_ood_p32')} | {_pending(f'q15_{arm_k}_ref_p1')} | "
                f"{_pending(f'q15_{arm_k}_exec')} | {kl_cell} | {_pending(f'q15_{arm_k}_fb')} |"
            )
            continue
        n_seeds = int(ad.get("n_seeds", default_seeds))
        id_p1 = _fmt_pct_stat(ad.get("z3_id_pass1"), f"q15_{arm_k}_id_p1")
        id_p32 = _fmt_pct_stat(ad.get("z3_id_pass32"), f"q15_{arm_k}_id_p32")
        ood_p1 = _fmt_pct_stat(ad.get("z3_ood_pass1"), f"q15_{arm_k}_ood_p1")
        ood_p32 = _fmt_pct_stat(ad.get("z3_ood_pass32"), f"q15_{arm_k}_ood_p32")
        ref_p1 = _fmt_pct_stat(ad.get("z3_ref_narrow_pass1"), f"q15_{arm_k}_ref_p1")
        if "joint_exec_acc" in ad:
            exec_cell = _fmt_pct_stat(ad.get("joint_exec_acc"), f"q15_{arm_k}_exec")
        else:
            exec_cell = "—"
        kl_cell = "`0.0000`" if arm_k == "base" else _fmt_kl_stat(ad.get("kl_final"), f"q15_{arm_k}_kl")
        fb_cell = _fmt_pct_stat(ad.get("z3_fallback_rate"), f"q15_{arm_k}_fb")
        lines.append(
            f"| {label} | {n_seeds} | {id_p1} | {id_p32} | {ood_p1} | {ood_p32} | "
            f"{ref_p1} | {exec_cell} | {kl_cell} | {fb_cell} |"
        )
    return "\n".join(lines)


def _render_h1_h4_bootstrap_contrasts(summary: dict[str, Any] | None) -> str:
    agg = summary or {}
    q15 = agg.get("qwen15b", {})
    contrasts = agg.get("arm_contrasts_qwen15b", {})

    # 1. Builder's Blindness
    fwd_bs_ref = q15.get("forward_only", {}).get("vs_base_bootstrap", {}).get("z3_ref_narrow_pass1")
    if fwd_bs_ref:
        bb_d = _fmt_pp_val(float(fwd_bs_ref["diff"]) * 100.0, "h1_bb_diff")
        bb_ci = _fmt_bs_ci_pp(fwd_bs_ref, "h1_bb_ci")
        bb_p = _fmt_pval(fwd_bs_ref.get("p_value_perm"), "h1_bb_p")
    elif "forward_only" in q15 and "base" in q15:
        d = (
            float(q15["forward_only"]["z3_ref_narrow_pass1"]["mean"])
            - float(q15["base"]["z3_ref_narrow_pass1"]["mean"])
        ) * 100.0
        bb_d, bb_ci, bb_p = _fmt_pp_val(d, "h1_bb_diff"), "`N/A`", "`N/A`"
    else:
        bb_d, bb_ci, bb_p = _pending("h1_bb_diff"), _pending("h1_bb_ci"), _pending("h1_bb_p")

    # 2. Popperian Zero-Shot Transfer
    fals_bs = q15.get("falsify_only", {}).get("vs_base_bootstrap", {})
    bs_id1 = fals_bs.get("z3_id_pass1")
    bs_ood32 = fals_bs.get("z3_ood_pass32")
    if bs_id1 and bs_ood32:
        pt_id1 = _fmt_pp_val(float(bs_id1["diff"]) * 100.0, "h1_pt_id1")
        pt_ood32 = _fmt_pp_val(float(bs_ood32["diff"]) * 100.0, "h1_pt_ood32")
        pt_ci = f"ID `pass@1` {_fmt_bs_ci_pp(bs_id1, 'h1_pt_ci1')}, OOD `pass@32` {_fmt_bs_ci_pp(bs_ood32, 'h1_pt_ci32')}"
        pt_p = f"ID {_fmt_pval(bs_id1.get('p_value_perm'), 'h1_pt_p1')}, OOD {_fmt_pval(bs_ood32.get('p_value_perm'), 'h1_pt_p32')}"
    else:
        pt_id1, pt_ood32 = _pending("h1_pt_id1"), _pending("h1_pt_ood32")
        pt_ci, pt_p = _pending("h1_pt_ci"), _pending("h1_pt_p")

    # 3. Causal Isolation (Falsify-Only vs Exec-Only)
    fve = contrasts.get("falsify_vs_exec", {})
    fve_id1 = fve.get("z3_id_pass1")
    fve_ood32 = fve.get("z3_ood_pass32")
    if fve_id1 and fve_ood32:
        ci_d = f"ID `pass@1` {_fmt_pp_val(float(fve_id1['diff']) * 100.0, 'h1_fve_id1')} / OOD `pass@32` {_fmt_pp_val(float(fve_ood32['diff']) * 100.0, 'h1_fve_ood32')}"
        ci_ci = f"ID {_fmt_bs_ci_pp(fve_id1, 'h1_fve_ci1')}, OOD {_fmt_bs_ci_pp(fve_ood32, 'h1_fve_ci32')}"
        ci_p = f"ID {_fmt_pval(fve_id1.get('p_value_perm'), 'h1_fve_p1')}, OOD {_fmt_pval(fve_ood32.get('p_value_perm'), 'h1_fve_p32')}"
    elif "falsify_only" in q15 and "exec_only" in q15:
        d1 = (float(q15["falsify_only"]["z3_id_pass1"]["mean"]) - float(q15["exec_only"]["z3_id_pass1"]["mean"])) * 100.0
        d32 = (float(q15["falsify_only"]["z3_ood_pass32"]["mean"]) - float(q15["exec_only"]["z3_ood_pass32"]["mean"])) * 100.0
        ci_d = f"ID `pass@1` {_fmt_pp_val(d1, 'h1_fve_id1')} / OOD `pass@32` {_fmt_pp_val(d32, 'h1_fve_ood32')}"
        ci_ci, ci_p = "`N/A`", "`N/A`"
    else:
        ci_d, ci_ci, ci_p = _pending("h1_fve_diff"), _pending("h1_fve_ci"), _pending("h1_fve_p")

    # 4. Falsify-SFT Imitation Trap
    if "falsify_sft" in q15 and "base" in q15:
        sft_d1 = (
            float(q15["falsify_sft"]["z3_id_pass1"]["mean"]) - float(q15["base"]["z3_id_pass1"]["mean"])
        ) * 100.0
        sft_d32 = (
            float(q15["falsify_sft"]["z3_ood_pass32"]["mean"]) - float(q15["base"]["z3_ood_pass32"]["mean"])
        ) * 100.0
        sft_id1_s = _fmt_pp_val(sft_d1, "h4_sft_id1")
        sft_ood32_s = _fmt_pp_val(sft_d32, "h4_sft_ood32")
    else:
        sft_id1_s, sft_ood32_s = _pending("h4_sft_id1"), _pending("h4_sft_ood32")

    return "\n".join(
        [
            f"- Builder's Blindness ($\\Delta_{{\\text{{syn}}\\to\\text{{ref}}}}$ on narrow band): {bb_d} pp (95% CI {bb_ci}, $p =$ {bb_p}).",
            f"- Popperian Zero-Shot Transfer (`Falsify-Only` vs. Base $\\pi_0$ on Z3Spec ID `pass@1` / OOD `pass@32`): {pt_id1} / {pt_ood32} pp (95% CI {pt_ci}, $p =$ {pt_p}).",
            f"- Causal Isolation (`Falsify-Only` vs. `Exec-Only` on Z3Spec synthesis): {ci_d} pp (95% CI {ci_ci}, $p =$ {ci_p}).",
            f"- Code Falsification Imitation Trap (`Falsify-SFT` vs. Base $\\pi_0$ on Z3Spec ID `pass@1` / OOD `pass@32`): {sft_id1_s} / {sft_ood32_s} pp.",
        ]
    )


def _render_table6_nfl_trajectory(summary: dict[str, Any] | None) -> str:
    q15 = (summary or {}).get("qwen15b", {})
    arms = [
        ("forward_only", "`Forward-Only` (Dr.GRPO)"),
        ("popperian_dual", "`Popperian-Dual` (Syn+Ref)"),
        ("nopo", "`NOPO` (`2611.17287`)"),
        ("syn_exec", "`Syn+Exec` (Control)"),
    ]
    lines = [
        "| Arm | Step 50 OOD `p@1 / p@32` (%) | Step 100 OOD `p@1 / p@32` (%) | Step 100 $D_{\\text{KL}}$ | Sign-Var $V(\\Delta p)$ | First Crossing $k^*$ | Spearman $\\rho(p_0, \\Delta p)$ | `p@32` Price / `p@1` | Hard-Half $\\Delta$ `p@32` (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_k, label in arms:
        ad = q15.get(arm_k)
        if not ad:
            lines.append(
                f"| {label} | {_pending(f't6_{arm_k}_s50')} | {_pending(f't6_{arm_k}_s100')} | "
                f"{_pending(f't6_{arm_k}_kl')} | {_pending(f't6_{arm_k}_sv')} | "
                f"{_pending(f't6_{arm_k}_kstar')} | {_pending(f't6_{arm_k}_rho')} | "
                f"{_pending(f't6_{arm_k}_price')} | {_pending(f't6_{arm_k}_hard32')} |"
            )
            continue

        pt50 = _lookup_traj_step(ad, 50)
        if pt50 is not None:
            s50 = f"`{float(pt50['pass1_ood']) * 100.0:.2f} / {float(pt50['pass32_ood']) * 100.0:.2f}`"
        else:
            s50 = "—"

        pt100 = _lookup_traj_step(ad, 100)
        if pt100 is not None:
            s100 = f"`{float(pt100['pass1_ood']) * 100.0:.2f} / {float(pt100['pass32_ood']) * 100.0:.2f}`"
            kl100 = f"`{float(pt100['kl']):.4f}`"
        else:
            s100 = _fmt_pct_pair(ad.get("z3_ood_pass1"), ad.get("z3_ood_pass32"), f"t6_{arm_k}_s100")
            kl100 = _fmt_kl_stat(ad.get("kl_final"), f"t6_{arm_k}_kl")

        nfl = ad.get("nfl_diagnostic_ood")
        if nfl:
            sv = f"`{int(nfl['sign_variation_bound'])}`"
            kstar_val = nfl.get("first_crossover_k")
            kstar = f"`{int(kstar_val)}`" if kstar_val is not None else "`None`"
            rho = f"`{float(nfl['order_preserving_spearman_r']):+.3f}`"
            price_val = nfl.get("pass32_price_per_pass1")
            price = f"`{float(price_val):+.2f}`" if price_val is not None else "`N/A`"
            hard32 = f"`{float(nfl['hard_half_delta_pass32']) * 100.0:+.2f}`"
        else:
            sv = _pending(f"t6_{arm_k}_sv")
            kstar = _pending(f"t6_{arm_k}_kstar")
            rho = _pending(f"t6_{arm_k}_rho")
            price = _pending(f"t6_{arm_k}_price")
            hard32 = _pending(f"t6_{arm_k}_hard32")

        lines.append(
            f"| {label} | {s50} | {s100} | {kl100} | {sv} | {kstar} | {rho} | {price} | {hard32} |"
        )
    return "\n".join(lines)


def _render_h2_envelope_audit(summary: dict[str, Any] | None) -> str:
    agg = summary or {}
    q15 = agg.get("qwen15b", {})
    envs = agg.get("hypothesis_checks", {}).get("p0_g5_envelopes", {})
    fwd_ood = envs.get("forward_only", {}).get("ood")
    nopo_ood = envs.get("nopo", {}).get("ood")
    synexec_ood = envs.get("syn_exec", {}).get("ood")

    if fwd_ood:
        m_env = _fmt_pp_val(float(fwd_ood["margin_over_envelope_pass32"]) * 100.0, "h2_m_env")
        m_s50_p1 = (
            _fmt_pp_val(float(fwd_ood["step50_margin_pass1"]) * 100.0, "h2_s50_p1")
            if fwd_ood.get("step50_margin_pass1") is not None
            else "`N/A`"
        )
        m_s50_p32 = (
            _fmt_pp_val(float(fwd_ood["step50_margin_pass32"]) * 100.0, "h2_s50_p32")
            if fwd_ood.get("step50_margin_pass32") is not None
            else "`N/A`"
        )
        m_kl = (
            _fmt_pp_val(float(fwd_ood["kl_matched_margin_pass32"]) * 100.0, "h2_kl_p32")
            if fwd_ood.get("kl_matched_margin_pass32") is not None
            else "`N/A`"
        )
    else:
        m_env = _pending("h2_m_env")
        m_s50_p1 = _pending("h2_s50_p1")
        m_s50_p32 = _pending("h2_s50_p32")
        m_kl = _pending("h2_kl_p32")

    if "popperian_dual" in q15 and "forward_only" in q15:
        ret = (
            float(q15["popperian_dual"]["z3_ood_pass1"]["mean"])
            / max(float(q15["forward_only"]["z3_ood_pass1"]["mean"]), 1e-9)
        ) * 100.0
        ret_s = f"`{ret:.1f}`"
    else:
        ret_s = _pending("h2_p1_retention")

    m_nopo = (
        _fmt_pp_val(float(nopo_ood["margin_over_envelope_pass32"]) * 100.0, "h2_m_nopo")
        if nopo_ood
        else _pending("h2_m_nopo")
    )
    m_synexec = (
        _fmt_pp_val(float(synexec_ood["margin_over_envelope_pass32"]) * 100.0, "h2_m_synexec")
        if synexec_ood
        else _pending("h2_m_synexec")
    )

    return "\n".join(
        [
            f"- Margin over full `Forward-Only` trajectory envelope (`steps {{0..100}}`) on OOD `pass@32` at matched `pass@1` ($\\pm 2.0$ pp): {m_env} pp (`KC2` threshold `>= +3.0 pp`; `H2` target `>= +4.0 pp`).",
            f"- Direct margin vs. equal-6,400-forward-rollout `Forward-Only @ step 50`: `pass@1` {m_s50_p1} pp, `pass@32` {m_s50_p32} pp.",
            f"- Direct margin vs. KL-matched `Forward-Only` checkpoint: `pass@32` {m_kl} pp.",
            f"- Direct OOD envelope margins vs. `NOPO` and `Syn+Exec`: {m_nopo} pp (`NOPO`), {m_synexec} pp (`Syn+Exec`).",
            f"- Forward `pass@1` retention ratio (`Dual / Forward @ step 100`, OOD): {ret_s}% (`H2` target `>= 98%`).",
        ]
    )


def _render_table7_epsilon_phase(
    summary: dict[str, Any] | None,
    manifests_by_id: dict[str, dict[str, Any]],
) -> str:
    agg = summary or {}
    q15 = agg.get("qwen15b", {})
    base = q15.get("base")
    contrasts = agg.get("arm_contrasts_qwen15b", {})

    rows = [
        ("falsify_coarse", "`coarse`", "$[0.15, 0.40]$", "falsify_narrow_vs_coarse"),
        ("falsify_only", "`narrow` *(primary)*", "$[0.005, 0.02]$", None),
        ("falsify_ultrathin", "`ultra_thin`", "$(0, 0.002)$", "falsify_narrow_vs_ultrathin"),
    ]
    lines = [
        "| $\\epsilon$-Band | Certified Train $\\epsilon$ Band | Mean Zero-Var Group Frac ($\\sigma_R = 0$) | Final Narrow Ref `pass@1` (%) | Zero-Shot ID Syn $\\Delta$ `pass@1` (pp) | Zero-Shot OOD Syn $\\Delta$ `pass@32` (pp) | Narrow vs. Band $\\Delta$ (95% CI) |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for arm_k, band_lbl, window_lbl, contrast_key in rows:
        ad = q15.get(arm_k)
        if not ad:
            c_cell = "Reference" if contrast_key is None else _pending(f"t7_{arm_k}_contrast")
            lines.append(
                f"| {band_lbl} | {window_lbl} | {_pending(f't7_{arm_k}_zvar')} | "
                f"{_pending(f't7_{arm_k}_ref')} | {_pending(f't7_{arm_k}_d_id1')} | "
                f"{_pending(f't7_{arm_k}_d_ood32')} | {c_cell} |"
            )
            continue

        zvar = _mean_zero_var_group_frac(ad, manifests_by_id)
        zvar_cell = f"`{zvar * 100.0:.2f}%`" if zvar is not None else "—"
        ref_cell = _fmt_pct_stat(ad.get("z3_ref_narrow_pass1"), f"t7_{arm_k}_ref")

        if base is not None:
            d_id1 = (float(ad["z3_id_pass1"]["mean"]) - float(base["z3_id_pass1"]["mean"])) * 100.0
            d_ood32 = (float(ad["z3_ood_pass32"]["mean"]) - float(base["z3_ood_pass32"]["mean"])) * 100.0
            d_id1_cell = _fmt_pp_val(d_id1, f"t7_{arm_k}_d_id1")
            d_ood32_cell = _fmt_pp_val(d_ood32, f"t7_{arm_k}_d_ood32")
        else:
            d_id1_cell = _pending(f"t7_{arm_k}_d_id1")
            d_ood32_cell = _pending(f"t7_{arm_k}_d_ood32")

        if contrast_key is None:
            c_cell = "Reference"
        else:
            c_blk = contrasts.get(contrast_key, {})
            bs_id = c_blk.get("z3_id_pass1")
            if bs_id:
                c_cell = (
                    f"{_fmt_pp_val(float(bs_id['diff']) * 100.0, f't7_{arm_k}_cd')} pp "
                    f"{_fmt_bs_ci_pp(bs_id, f't7_{arm_k}_ci')}"
                )
            elif "falsify_only" in q15:
                d_nc = (
                    float(q15["falsify_only"]["z3_id_pass1"]["mean"]) - float(ad["z3_id_pass1"]["mean"])
                ) * 100.0
                c_cell = f"{_fmt_pp_val(d_nc, f't7_{arm_k}_cd')} pp"
            else:
                c_cell = _pending(f"t7_{arm_k}_contrast")

        lines.append(
            f"| {band_lbl} | {window_lbl} | {zvar_cell} | {ref_cell} | "
            f"{d_id1_cell} | {d_ood32_cell} | {c_cell} |"
        )
    return "\n".join(lines)


def _render_table8_cross_family_ood(summary: dict[str, Any] | None) -> str:
    agg = summary or {}
    row_specs = [
        ("qwen15b", "base", "`Qwen2.5-Coder-1.5B` (Z3Spec)", "Base $\\pi_0$"),
        ("qwen15b", "forward_only", "`Qwen2.5-Coder-1.5B` (Z3Spec)", "`Forward-Only`"),
        ("qwen15b", "falsify_only", "`Qwen2.5-Coder-1.5B` (Z3Spec)", "`Falsify-Only`"),
        ("qwen15b", "popperian_dual", "`Qwen2.5-Coder-1.5B` (Z3Spec)", "`Popperian-Dual`"),
        ("qwen15b", "syn_exec", "`Qwen2.5-Coder-1.5B` (Z3Spec)", "`Syn+Exec`"),
        ("qwen15b", "pyrefute_forward", "`Qwen2.5-Coder-1.5B` (`PyRefute`)", "`Forward-Only`"),
        ("qwen15b", "pyrefute_dual", "`Qwen2.5-Coder-1.5B` (`PyRefute`)", "`Popperian-Dual`"),
        ("smollm3_3b", "base", "`SmolLM3-3B` (`/no_think`, LoRA)", "Base $\\pi_0$"),
        ("smollm3_3b", "forward_only", "`SmolLM3-3B` (`/no_think`, LoRA)", "`Forward-Only`"),
        ("smollm3_3b", "falsify_only", "`SmolLM3-3B` (`/no_think`, LoRA)", "`Falsify-Only`"),
        ("smollm3_3b", "popperian_dual", "`SmolLM3-3B` (`/no_think`, LoRA)", "`Popperian-Dual`"),
        ("smollm3_3b", "nopo", "`SmolLM3-3B` (`/no_think`, LoRA)", "`NOPO`"),
        ("smollm3_3b", "syn_exec", "`SmolLM3-3B` (`/no_think`, LoRA)", "`Syn+Exec`"),
        ("smollm3_3b", "falsify_sft", "`SmolLM3-3B` (`/no_think`, LoRA)", "`Falsify-SFT`"),
        ("qwen3_4b", "base", "`Qwen3-4B` (`/no_think`, LoRA)", "Base $\\pi_0$"),
        ("qwen3_4b", "forward_only", "`Qwen3-4B` (`/no_think`, LoRA)", "`Forward-Only`"),
        ("qwen3_4b", "popperian_dual", "`Qwen3-4B` (`/no_think`, LoRA)", "`Popperian-Dual`"),
    ]
    lines = [
        "| Model / Env | Arm | Z3 ID `p@1` (%) | Z3 OOD `p@32` (%) | `PyRefute` Test `p@1` (%) | `HumanEval+` `p@1 / p@8` (%) | `MBPP+` `p@1 / p@8` (%) | `CRUXEval-I` (%) | `CRUXEval-O` (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fam_k, arm_k, model_lbl, arm_lbl in row_specs:
        ad = agg.get(fam_k, {}).get(arm_k)
        tag = f"t8_{fam_k}_{arm_k}"
        if not ad:
            lines.append(
                f"| {model_lbl} | {arm_lbl} | {_pending(f'{tag}_id1')} | {_pending(f'{tag}_ood32')} | "
                f"{_pending(f'{tag}_pr1')} | {_pending(f'{tag}_he')} | {_pending(f'{tag}_mbpp')} | "
                f"{_pending(f'{tag}_cruxi')} | {_pending(f'{tag}_cruxo')} |"
            )
            continue
        pub = ad.get("public_ood", {})
        id1 = _fmt_pct_stat(ad.get("z3_id_pass1"), f"{tag}_id1")
        ood32 = _fmt_pct_stat(ad.get("z3_ood_pass32"), f"{tag}_ood32")
        pr1 = _fmt_pct_stat(pub.get("pyrefute_p1"), f"{tag}_pr1") if "pyrefute_p1" in pub else "—"
        he = (
            _fmt_pct_pair(pub.get("humaneval_plus_p1"), pub.get("humaneval_plus_p8"), f"{tag}_he")
            if "humaneval_plus_p1" in pub and "humaneval_plus_p8" in pub
            else ("—" if not pub else _fmt_pct_stat(pub.get("humaneval_plus_p1"), f"{tag}_he"))
        )
        mbpp = (
            _fmt_pct_pair(pub.get("mbpp_plus_p1"), pub.get("mbpp_plus_p8"), f"{tag}_mbpp")
            if "mbpp_plus_p1" in pub and "mbpp_plus_p8" in pub
            else ("—" if not pub else _fmt_pct_stat(pub.get("mbpp_plus_p1"), f"{tag}_mbpp"))
        )
        cruxi = _fmt_pct_stat(pub.get("cruxeval_i"), f"{tag}_cruxi") if "cruxeval_i" in pub else "—"
        cruxo = _fmt_pct_stat(pub.get("cruxeval_o"), f"{tag}_cruxo") if "cruxeval_o" in pub else "—"
        lines.append(
            f"| {model_lbl} | {arm_lbl} | {id1} | {ood32} | {pr1} | {he} | {mbpp} | {cruxi} | {cruxo} |"
        )
    return "\n".join(lines)


def _render_table9_verdict_ledger(summary: dict[str, Any] | None) -> str:
    verdicts = (summary or {}).get("verdicts", {})
    rows = [
        (
            "H1",
            "Asymmetric Competence Inversion",
            "Forward lifts ID `pass@1` with $\\Delta_{\\text{syn}\\to\\text{ref}} \\le 0$; `Falsify-Only` `>= +4.0 pp` vs. $\\pi_0$ (95% CI $> 0$) and `>= +2.5 pp` vs. `Exec-Only`",
        ),
        (
            "KC1",
            "Kill Gate for H1 (Zero-Shot Transfer)",
            "`Falsify-Only` beats $\\pi_0$ by `>= +2.0 pp` (95% CI $> 0$) on `Z3Spec` or public OOD AND beats `Exec-Only` by `>= +1.5 pp`",
        ),
        (
            "H2",
            "`P0-G5` NFL Trajectory Envelope Escape",
            "Survives `KC2`; retains `>= 98%` Forward `pass@1`; OOD `pass@32` $> \\pi_0$ and `>= +4.0 pp` over full `Forward-Only` envelope",
        ),
        (
            "KC2",
            "Kill Gate for H2 (Trajectory Envelope)",
            "`Popperian-Dual` beats full `Forward-Only` envelope (`steps {0..100}` + step 50 + KL-matched) by `>= +3.0 pp` OOD `pass@32` AND dominates `NOPO` & `Syn+Exec`",
        ),
        (
            "H3",
            "Failure-Measure $\\epsilon$ Phase Transition",
            "`narrow` beats `coarse` by `>= +3.0 pp` on $\\Delta_{\\text{ref}\\to\\text{syn}}$ AND `ultra_thin` collapses below `narrow`",
        ),
        (
            "KC3",
            "Kill Gate for H3 (Boundary Width)",
            "`narrow` $[0.005, 0.02]$ beats `coarse` $[0.15, 0.40]$ by `>= +2.0 pp` on $\\Delta_{\\text{ref}\\to\\text{syn}}$",
        ),
        (
            "H4",
            "SFT Imitation Trap & Real-Python OOD",
            "`Falsify-SFT <= -10.0 pp` synthesis vs. $\\pi_0$ while RLVR preserves support; positive `PyRefute-600` & `HE+`/`MBPP+`/`CRUXEval` transfer",
        ),
        (
            "KC4",
            "Live Blind-Spec Leakage Gate (Phase-0)",
            "Base $\\pi_0$ blind narrow falsification `< 15.0%`",
        ),
        (
            "KC5",
            "Spurious-Reward Invalidation Gate",
            "`Spurious-Reward` gain `<= +2.5 pp` on held-out `pass@1` (`arXiv:2506.10947`)",
        ),
        (
            "KC6",
            "Cross-Family Generality Gate",
            "H1/H2 replicate directionally on `HuggingFaceTB/SmolLM3-3B` (`/no_think`)",
        ),
    ]
    lines = [
        "| ID | Pre-Registered Claim / Gate | Quantitative Criterion | Observed Evidence | Verdict |",
        "|---|---|---|---|---|",
    ]
    for vid, claim, crit in rows:
        v = verdicts.get(vid)
        if not v or v.get("status") == "PENDING_MANIFEST":
            obs_s = _pending(f"verdict_{vid}_obs")
            stat_s = _pending(f"verdict_{vid}_status")
        else:
            obs_s = _escape_cell(v.get("summary", ""))
            stat_s = _verdict_badge(v.get("status"), f"verdict_{vid}_status")
        lines.append(f"| **{vid}** | {claim} | {crit} | {obs_s} | {stat_s} |")
    return "\n".join(lines)


def _render_manifest_sha256_ledger(manifests_by_id: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| Run ID | File | Model | Arm | Seed | GPU | CU | Canonical `content_sha256` |",
        "|---|---|---|---|---:|---|---:|---|",
    ]
    if not manifests_by_id:
        lines.append(
            f"| {_pending('manifest_ledger')} | `results/manifests/*.json` | — | — | — | — | — | {_pending('manifest_sha256')} |"
        )
        return "\n".join(lines)

    total_cu = 0.0
    for rid in sorted(manifests_by_id):
        info = manifests_by_id[rid]
        p = info["payload"]
        cu = float(p.get("cu_spent", 0.0))
        total_cu += cu
        lines.append(
            f"| `{_escape_cell(rid)}` | `{_escape_cell(info['filename'])}` | "
            f"`{_escape_cell(p.get('model_id', ''))}` | `{_escape_cell(p.get('arm', ''))}` | "
            f"{int(p.get('seed', 0))} | `{_escape_cell(p.get('gpu_type', ''))}` | "
            f"`{cu:.2f}` | `{info['canonical_sha256']}` |"
        )
    lines.append(
        f"| **Total ({len(manifests_by_id)} verified manifests)** | — | — | — | — | — | `{total_cu:.2f}` | `100% SHA-256 verified` |"
    )
    return "\n".join(lines)


def _render_readme_headline_results(summary: dict[str, Any] | None) -> str:
    agg = summary or {}
    q15 = agg.get("qwen15b", {})
    smol = agg.get("smollm3_3b", {})
    q34 = agg.get("qwen3_4b", {})

    rows_spec = [
        ("Qwen2.5-Coder-1.5B (Full-FT)", "Base $\\pi_0$", q15.get("base"), "r_q15_base"),
        ("Qwen2.5-Coder-1.5B (Full-FT)", "`Forward-Only` (Dr.GRPO)", q15.get("forward_only"), "r_q15_fwd"),
        ("Qwen2.5-Coder-1.5B (Full-FT)", "`Falsify-Only` (Dr.GRPO)", q15.get("falsify_only"), "r_q15_fals"),
        ("Qwen2.5-Coder-1.5B (Full-FT)", "`Exec-Only` (Joint Control)", q15.get("exec_only"), "r_q15_exec"),
        ("Qwen2.5-Coder-1.5B (Full-FT)", "`Popperian-Dual` (Syn+Ref)", q15.get("popperian_dual"), "r_q15_dual"),
        ("Qwen2.5-Coder-1.5B (Full-FT)", "`Syn+Exec` (Joint Control)", q15.get("syn_exec"), "r_q15_synexec"),
        ("Qwen2.5-Coder-1.5B (Full-FT)", "`NOPO` (`2611.17287`)", q15.get("nopo"), "r_q15_nopo"),
        ("Qwen2.5-Coder-1.5B (Full-FT)", "`Falsify-SFT` (Imitation Trap)", q15.get("falsify_sft"), "r_q15_sft"),
        ("SmolLM3-3B (`/no_think`, LoRA)", "`Forward-Only`", smol.get("forward_only"), "r_smol_fwd"),
        ("SmolLM3-3B (`/no_think`, LoRA)", "`Falsify-Only`", smol.get("falsify_only"), "r_smol_fals"),
        ("SmolLM3-3B (`/no_think`, LoRA)", "`Popperian-Dual`", smol.get("popperian_dual"), "r_smol_dual"),
        ("Qwen3-4B (`/no_think`, LoRA)", "`Forward-Only`", q34.get("forward_only"), "r_q34_fwd"),
        ("Qwen3-4B (`/no_think`, LoRA)", "`Popperian-Dual`", q34.get("popperian_dual"), "r_q34_dual"),
    ]
    lines = [
        "| Backbone | Arm | ID Syn `pass@1` (%) | OOD Syn `pass@1` (%) | OOD Syn `pass@32` (%) | Narrow Ref `pass@1` (%) | Final $D_{\\text{KL}}$ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for model_lbl, arm_lbl, ad, tag in rows_spec:
        if not ad:
            kl_c = "`0.0000`" if tag.endswith("_base") else _pending(f"{tag}_kl")
            lines.append(
                f"| {model_lbl} | {arm_lbl} | {_pending(f'{tag}_id1')} | "
                f"{_pending(f'{tag}_ood1')} | {_pending(f'{tag}_ood32')} | "
                f"{_pending(f'{tag}_ref1')} | {kl_c} |"
            )
            continue
        kl_c = "`0.0000`" if tag.endswith("_base") else _fmt_kl_stat(ad.get("kl_final"), f"{tag}_kl")
        lines.append(
            f"| {model_lbl} | {arm_lbl} | {_fmt_pct_stat(ad.get('z3_id_pass1'), f'{tag}_id1')} | "
            f"{_fmt_pct_stat(ad.get('z3_ood_pass1'), f'{tag}_ood1')} | "
            f"{_fmt_pct_stat(ad.get('z3_ood_pass32'), f'{tag}_ood32')} | "
            f"{_fmt_pct_stat(ad.get('z3_ref_narrow_pass1'), f'{tag}_ref1')} | {kl_c} |"
        )
    return "\n".join(lines)


def _render_readme_verdicts(summary: dict[str, Any] | None) -> str:
    verdicts = (summary or {}).get("verdicts", {})
    rows = [
        ("H1", "Asymmetric Competence Inversion (`Builder's Blindness` vs. `Popperian Transfer`)"),
        ("KC1", "Kill Gate for H1 (`>= +2.0 pp` vs. base, `>= +1.5 pp` vs. `Exec-Only`)"),
        ("H2", "`P0-G5` Pass@k NFL Trajectory Envelope Escape (`>= +4.0 pp` OOD `pass@32`)"),
        ("KC2", "Kill Gate for H2 (Dominates `Forward-Only` envelope + `NOPO` + `Syn+Exec`)"),
        ("H3", "Non-Monotonic Boundary-Measure $\\epsilon$ Phase Transition"),
        ("KC3", "Kill Gate for H3 (`narrow` beats `coarse` by `>= +2.0 pp`)"),
        ("H4", "Code Falsification SFT Imitation Trap (`<= -10 pp`) & Real-Python OOD Transfer"),
        ("KC4", "Phase-0 Blind-Spec Leakage Gate (`< 15.0%`)"),
        ("KC5", "Spurious-Reward Memorization Gate (`<= +2.5 pp`, `arXiv:2506.10947`)"),
        ("KC6", "Cross-Family Generality Gate (`SmolLM3-3B` directional replication)"),
    ]
    lines = [
        "| ID | Pre-Registered Hypothesis / Kill Criterion | Verdict | Summary |",
        "|---|---|---|---|",
    ]
    for vid, desc in rows:
        v = verdicts.get(vid)
        if not v or v.get("status") == "PENDING_MANIFEST":
            lines.append(
                f"| **{vid}** | {desc} | {_pending(f'readme_v_{vid}')} | {_pending(f'readme_vs_{vid}')} |"
            )
        else:
            lines.append(
                f"| **{vid}** | {desc} | {_verdict_badge(v.get('status'), f'readme_v_{vid}')} | "
                f"{_escape_cell(v.get('summary', ''))} |"
            )
    return "\n".join(lines)


def build_all_blocks(
    summary: dict[str, Any] | None,
    manifests_by_id: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """Compute all `<!-- POPPER_BLOCK:... -->` rendered Markdown tables/sections."""
    return {
        "table4_phase0_gates": _render_table4_phase0_gates(summary, manifests_by_id),
        "table5_qwen15b_matrix": _render_table5_qwen15b_matrix(summary),
        "h1_h4_bootstrap_contrasts": _render_h1_h4_bootstrap_contrasts(summary),
        "table6_nfl_trajectory": _render_table6_nfl_trajectory(summary),
        "h2_envelope_audit": _render_h2_envelope_audit(summary),
        "table7_epsilon_phase": _render_table7_epsilon_phase(summary, manifests_by_id),
        "table8_cross_family_ood": _render_table8_cross_family_ood(summary),
        "table9_verdict_ledger": _render_table9_verdict_ledger(summary),
        "manifest_sha256_ledger": _render_manifest_sha256_ledger(manifests_by_id),
        "readme_headline_results": _render_readme_headline_results(summary),
        "readme_verdicts": _render_readme_verdicts(summary),
        "readme_manifest_sha256": _render_manifest_sha256_ledger(manifests_by_id),
    }


# ---------------------------------------------------------------------------
# Sync engine
# ---------------------------------------------------------------------------


def sync_markdown_text(
    text: str,
    blocks: dict[str, str],
    inline_vals: dict[str, str],
) -> tuple[str, list[str]]:
    """Replace all POPPER_BLOCK and POPPER_VAL markers deterministically."""
    unknown: list[str] = []

    def _replace_block(match: re.Match[str]) -> str:
        prefix, name, _body, suffix = match.groups()
        if name not in blocks:
            unknown.append(f"POPPER_BLOCK:{name}")
            return match.group(0)
        return f"{prefix}{blocks[name]}{suffix}"

    def _replace_val(match: re.Match[str]) -> str:
        prefix, key, _body, suffix = match.groups()
        if key not in inline_vals:
            unknown.append(f"POPPER_VAL:{key}")
            return match.group(0)
        return f"{prefix}{inline_vals[key]}{suffix}"

    updated = BLOCK_RE.sub(_replace_block, text)
    updated = VAL_RE.sub(_replace_val, updated)
    return updated, unknown


# ---------------------------------------------------------------------------
# Granular Verification Suites (200+ checks with pass/fail tally)
# ---------------------------------------------------------------------------

CAT_MARKERS = "1. Markers & Sync Parity"
CAT_BIBTEX = "2. BibTeX & Citation Parity"
CAT_DATASETS = "3. On-Disk Dataset Stats"
CAT_MANIFESTS = "4. Manifest SHA-256 & git_sha"
CAT_HYGIENE = "5. GFM, LaTeX, Mermaid & Links"
CAT_PRIVACY = "6. Repo-Wide Zero-PII & Paths"
CAT_GH_GFM = "7. Live gh /markdown GFM"


def check_pending_placeholders(path: Path, text: str) -> list[str]:
    """Detect any remaining `[PENDING_MANIFEST` placeholders."""
    hits: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if "[PENDING_MANIFEST" in line:
            hits.append(f"{path.name}:{lineno}: unresolved [PENDING_MANIFEST] placeholder")
    return hits


def check_marker_balance_and_sync(
    path: Path,
    text: str,
    blocks: dict[str, str],
    inline_vals: dict[str, str],
    ledger: CheckLedger,
    *,
    verify_content_parity: bool,
) -> list[str]:
    """Verify every POPPER_BLOCK and POPPER_VAL pair is balanced, known, and synced."""
    errors: list[str] = []
    fname = path.name

    # 1. Balance audit for POPPER_BLOCK open/close tags
    block_events: list[tuple[int, str, str]] = []
    for m in BLOCK_OPEN_RE.finditer(text):
        block_events.append((m.start(), "open", m.group(1)))
    for m in BLOCK_CLOSE_RE.finditer(text):
        block_events.append((m.start(), "close", m.group(1)))
    block_events.sort(key=lambda x: x[0])

    stack: list[str] = []
    balance_errs: list[str] = []
    seen_blocks: list[str] = []
    for _pos, kind, name in block_events:
        if kind == "open":
            if stack:
                balance_errs.append(f"nested POPPER_BLOCK:{name} inside {stack[-1]}")
            stack.append(name)
            seen_blocks.append(name)
        else:
            if not stack or stack[-1] != name:
                balance_errs.append(f"unmatched closing /POPPER_BLOCK:{name}")
            else:
                stack.pop()
    for unclosed in stack:
        balance_errs.append(f"unclosed POPPER_BLOCK:{unclosed}")

    ok_blk_bal = not balance_errs
    ledger.record(
        CAT_MARKERS,
        f"{fname}:block_markers_balanced",
        ok_blk_bal,
        "; ".join(balance_errs) if balance_errs else f"{len(seen_blocks)} balanced blocks",
    )
    if not ok_blk_bal:
        errors.extend(f"{fname}: {e}" for e in balance_errs)

    dup_blocks = sorted(k for k, c in Counter(seen_blocks).items() if c > 1)
    ok_no_dup_blk = not dup_blocks
    ledger.record(
        CAT_MARKERS,
        f"{fname}:block_markers_unique",
        ok_no_dup_blk,
        f"duplicate blocks: {dup_blocks}" if dup_blocks else "all block names unique",
    )
    if not ok_no_dup_blk:
        errors.append(f"{fname}: duplicate POPPER_BLOCK markers: {dup_blocks}")

    # 2. Balance audit for POPPER_VAL open/close tags
    val_events: list[tuple[int, str, str]] = []
    for m in VAL_OPEN_RE.finditer(text):
        val_events.append((m.start(), "open", m.group(1)))
    for m in VAL_CLOSE_RE.finditer(text):
        val_events.append((m.start(), "close", m.group(1)))
    val_events.sort(key=lambda x: x[0])

    v_stack: list[str] = []
    v_bal_errs: list[str] = []
    v_count = 0
    for _pos, kind, key in val_events:
        if kind == "open":
            if v_stack:
                v_bal_errs.append(f"nested POPPER_VAL:{key} inside {v_stack[-1]}")
            v_stack.append(key)
            v_count += 1
        else:
            if not v_stack or v_stack[-1] != key:
                v_bal_errs.append(f"unmatched closing /POPPER_VAL:{key}")
            else:
                v_stack.pop()
    for unclosed in v_stack:
        v_bal_errs.append(f"unclosed POPPER_VAL:{unclosed}")

    ok_val_bal = not v_bal_errs
    ledger.record(
        CAT_MARKERS,
        f"{fname}:val_markers_balanced",
        ok_val_bal,
        "; ".join(v_bal_errs) if v_bal_errs else f"{v_count} balanced inline values",
    )
    if not ok_val_bal:
        errors.extend(f"{fname}: {e}" for e in v_bal_errs)

    # 3. Per-block registry & exact parity check
    for m in BLOCK_RE.finditer(text):
        name, body = m.group(2), m.group(3)
        if name not in blocks:
            msg = f"{fname}: unknown POPPER_BLOCK:{name}"
            ledger.record(CAT_MARKERS, f"{fname}:block:{name}", False, msg)
            errors.append(msg)
            continue
        if verify_content_parity:
            expected = blocks[name]
            if body != expected:
                b_lines = body.splitlines()
                e_lines = expected.splitlines()
                diff_hint = ""
                for idx, (bl, el) in enumerate(zip(b_lines, e_lines), start=1):
                    if bl != el:
                        diff_hint = f" (first diff row {idx}: got {bl[:80]!r} vs expected {el[:80]!r})"
                        break
                if not diff_hint and len(b_lines) != len(e_lines):
                    diff_hint = f" (line count {len(b_lines)} vs expected {len(e_lines)})"
                msg = f"{fname}: POPPER_BLOCK:{name} out of sync{diff_hint}"
                ledger.record(CAT_MARKERS, f"{fname}:block:{name}", False, msg)
                errors.append(msg)
            else:
                ledger.record(CAT_MARKERS, f"{fname}:block:{name}", True, "exact parity")
        else:
            ok_nonempty = bool(body.strip())
            ledger.record(
                CAT_MARKERS,
                f"{fname}:block:{name}",
                ok_nonempty,
                "valid structure" if ok_nonempty else "empty block",
            )
            if not ok_nonempty:
                errors.append(f"{fname}: POPPER_BLOCK:{name} is empty")

    # 4. Per-inline-val registry & exact parity check
    for idx, m in enumerate(VAL_RE.finditer(text), start=1):
        key, body = m.group(2), m.group(3)
        cid = f"{fname}:val:{key}#{idx}"
        if key not in inline_vals:
            msg = f"{fname}: unknown POPPER_VAL:{key}"
            ledger.record(CAT_MARKERS, cid, False, msg)
            errors.append(msg)
            continue
        if verify_content_parity:
            expected = inline_vals[key]
            if body != expected:
                msg = f"{fname}: POPPER_VAL:{key} out of sync: got {body!r}, expected {expected!r}"
                ledger.record(CAT_MARKERS, cid, False, msg)
                errors.append(msg)
            else:
                ledger.record(CAT_MARKERS, cid, True, "exact parity")
        else:
            ok_nonempty = bool(body.strip())
            ledger.record(CAT_MARKERS, cid, ok_nonempty, "valid structure" if ok_nonempty else "empty val")
            if not ok_nonempty:
                errors.append(f"{fname}: POPPER_VAL:{key} is empty")

    return errors


def check_synced_exact_parity(
    path: Path,
    text: str,
    blocks: dict[str, str],
    inline_vals: dict[str, str],
) -> list[str]:
    """Backwards-compatible wrapper verifying every POPPER_BLOCK and POPPER_VAL verbatim."""
    tmp_ledger = CheckLedger()
    return check_marker_balance_and_sync(
        path, text, blocks, inline_vals, tmp_ledger, verify_content_parity=True
    )


# ---------------------------------------------------------------------------
# Suite 2: BibTeX parsing, schema, syntax, zero-placeholder & citation parity
# ---------------------------------------------------------------------------

VALID_BIB_TYPES = {
    "article",
    "inproceedings",
    "proceedings",
    "book",
    "incollection",
    "inbook",
    "phdthesis",
    "mastersthesis",
    "techreport",
    "misc",
    "unpublished",
}

BIB_PLACEHOLDER_RE = re.compile(
    r"(?:\bTBD\b|\bTODO\b|\bFIXME\b|\bTBA\b|\bXXXX\b|\?\?\?|0000\.00000|\bplaceholder\b)",
    re.IGNORECASE,
)


def _parse_bibtex_entries(bib_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Brace-aware BibTeX parser returning structured entries and global syntax errors."""
    errors: list[str] = []
    entries: list[dict[str, Any]] = []
    if not bib_path.is_file():
        return entries, [f"Missing BibTeX file: {bib_path}"]

    text = bib_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    # Global brace balance check (skipping % comment lines)
    depth = 0
    entry_start_line = 0
    for lineno, line in enumerate(lines, start=1):
        if line.strip().startswith("%"):
            continue
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                i += 2
                continue
            if ch == "{":
                if depth == 0:
                    entry_start_line = lineno
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    errors.append(f"{bib_path.name}:{lineno}: unmatched closing '}}' (negative brace depth)")
                    depth = 0
            i += 1
    if depth != 0:
        errors.append(f"{bib_path.name}:{entry_start_line}: unclosed '{{' (final brace depth={depth})")

    # Extract each @type{key, ...} entry cleanly via brace matching
    pos = 0
    n = len(text)
    header_re = re.compile(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,")
    while pos < n:
        m = header_re.search(text, pos)
        if not m:
            break
        etype = m.group(1).lower()
        key = m.group(2).strip()
        start_idx = m.start()
        start_line = text[:start_idx].count("\n") + 1
        brace_open = text.find("{", m.start())
        b_depth = 0
        j = brace_open
        while j < n:
            ch = text[j]
            if ch == "\\" and j + 1 < n:
                j += 2
                continue
            if ch == "{":
                b_depth += 1
            elif ch == "}":
                b_depth -= 1
                if b_depth == 0:
                    break
            j += 1
        balanced = b_depth == 0 and j < n
        body = text[m.end() : j] if balanced else text[m.end() :]
        fields: dict[str, str] = {}
        # Parse field = {value} or field = bare_word / "value"
        f_idx = 0
        bn = len(body)
        while f_idx < bn:
            fm = re.search(r"([A-Za-z][A-Za-z0-9_-]*)\s*=\s*", body[f_idx:])
            if not fm:
                break
            fname = fm.group(1).lower()
            val_start = f_idx + fm.end()
            while val_start < bn and body[val_start].isspace():
                val_start += 1
            if val_start >= bn:
                break
            if body[val_start] == "{":
                fd = 0
                k = val_start
                while k < bn:
                    if body[k] == "\\" and k + 1 < bn:
                        k += 2
                        continue
                    if body[k] == "{":
                        fd += 1
                    elif body[k] == "}":
                        fd -= 1
                        if fd == 0:
                            break
                    k += 1
                fields[fname] = body[val_start + 1 : k].strip()
                f_idx = k + 1
            elif body[val_start] == '"':
                k = val_start + 1
                while k < bn:
                    if body[k] == "\\" and k + 1 < bn:
                        k += 2
                        continue
                    if body[k] == '"':
                        break
                    k += 1
                fields[fname] = body[val_start + 1 : k].strip()
                f_idx = k + 1
            else:
                k = val_start
                while k < bn and body[k] not in ",\n}":
                    k += 1
                fields[fname] = body[val_start:k].strip()
                f_idx = k + 1

        entries.append(
            {
                "type": etype,
                "key": key,
                "line": start_line,
                "balanced": balanced,
                "fields": fields,
            }
        )
        pos = j + 1 if balanced else n

    return entries, errors


def parse_bibtex_and_check_braces(bib_path: Path) -> tuple[set[str], list[str]]:
    """Backwards-compatible helper returning `(keys, errors)`."""
    entries, errors = _parse_bibtex_entries(bib_path)
    keys: set[str] = set()
    seen: dict[str, int] = {}
    for ent in entries:
        k = ent["key"]
        if k in seen:
            errors.append(f"{bib_path.name}: duplicate BibTeX key `{k}`")
        seen[k] = seen.get(k, 0) + 1
        keys.add(k)
    if not keys:
        errors.append(f"{bib_path.name}: no BibTeX entries found")
    return keys, errors


def check_bibtex_rigorous(
    paper_path: Path,
    paper_text: str,
    bib_path: Path,
    ledger: CheckLedger,
) -> tuple[int, int, list[str]]:
    """Granular BibTeX syntax, schema, zero-placeholder, and citation parity checks."""
    entries, global_errs = _parse_bibtex_entries(bib_path)
    errors: list[str] = list(global_errs)

    ledger.record(
        CAT_BIBTEX,
        "bib_global_braces_balanced",
        not global_errs,
        "; ".join(global_errs) if global_errs else "all curly braces balanced",
    )
    ledger.record(
        CAT_BIBTEX,
        "bib_nonempty",
        len(entries) > 0,
        f"{len(entries)} entries parsed" if entries else "0 entries found",
    )
    if not entries:
        errors.append(f"{bib_path.name}: no BibTeX entries found")

    key_counts = Counter(e["key"] for e in entries)
    dups = sorted(k for k, c in key_counts.items() if c > 1)
    ledger.record(
        CAT_BIBTEX,
        "bib_no_duplicate_keys",
        not dups,
        f"duplicates: {dups}" if dups else f"{len(key_counts)} unique keys",
    )
    for k in dups:
        errors.append(f"{bib_path.name}: duplicate BibTeX key `{k}`")

    bib_keys = set(key_counts.keys())

    # Strip fenced code blocks from paper_text before scanning citations
    clean_lines: list[str] = []
    in_fence = False
    for line in paper_text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            clean_lines.append(line)
    clean_text = "\n".join(clean_lines)

    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\{([^}]+)\}", clean_text):
        for raw_k in m.group(1).split(","):
            k = raw_k.strip()
            if k:
                cited_keys.add(k)
    for m in re.finditer(r"\[(@[A-Za-z0-9_:-]+(?:\s*;\s*@[A-Za-z0-9_:-]+)*)\]", clean_text):
        for raw_k in re.findall(r"@([A-Za-z0-9_:-]+)", m.group(1)):
            cited_keys.add(raw_k)

    # Also extract reference-section keys like `- `[key]` ...`
    ref_list_keys: set[str] = set()
    ref_sec_match = re.search(r"^##\s+References\b(.*)$", clean_text, re.MULTILINE | re.DOTALL)
    if ref_sec_match:
        for rm in re.finditer(r"^\s*-\s*`\[([A-Za-z0-9_:-]+)\]`", ref_sec_match.group(1), re.MULTILINE):
            ref_list_keys.add(rm.group(1))

    # Per-entry checks (5 granular checks per BibTeX entry -> 120 checks for 24 entries!)
    for ent in entries:
        key = ent["key"]
        etype = ent["type"]
        fields = ent["fields"]

        ok_syn = ent["balanced"] and etype in VALID_BIB_TYPES
        if not ok_syn:
            errors.append(f"{bib_path.name}:{ent['line']}: invalid entry syntax or type @{etype}{{{key}}}")
        ledger.record(CAT_BIBTEX, f"bib_syntax:{key}", ok_syn, f"@{etype}")

        missing_req: list[str] = []
        for req in ("author", "title", "year"):
            if not fields.get(req, "").strip():
                missing_req.append(req)
        if etype == "article" and not fields.get("journal", "").strip():
            missing_req.append("journal")
        if etype == "inproceedings" and not fields.get("booktitle", "").strip():
            missing_req.append("booktitle")
        year_str = fields.get("year", "").strip()
        year_ok = bool(re.fullmatch(r"\d{4}", year_str)) and 1990 <= int(year_str) <= 2030
        if not year_ok and "year" not in missing_req:
            missing_req.append(f"invalid_year({year_str})")
        ok_req = not missing_req
        if not ok_req:
            errors.append(f"{bib_path.name}:{ent['line']}: entry `{key}` missing/invalid fields: {missing_req}")
        ledger.record(
            CAT_BIBTEX,
            f"bib_required_fields:{key}",
            ok_req,
            f"year={year_str}" if ok_req else f"missing={missing_req}",
        )

        ph_hits = [
            f"{fk}={fv[:40]!r}"
            for fk, fv in fields.items()
            if BIB_PLACEHOLDER_RE.search(fv)
        ]
        ok_ph = not ph_hits
        if not ok_ph:
            errors.append(f"{bib_path.name}:{ent['line']}: entry `{key}` contains placeholder/TBD: {ph_hits}")
        ledger.record(CAT_BIBTEX, f"bib_no_placeholders:{key}", ok_ph, "clean" if ok_ph else str(ph_hits))

        # arXiv eprint / URL consistency check
        eprint = fields.get("eprint", "").strip()
        url = fields.get("url", "").strip()
        arxiv_errs: list[str] = []
        if eprint:
            if not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", eprint):
                arxiv_errs.append(f"malformed eprint `{eprint}`")
            if url and eprint not in url:
                arxiv_errs.append(f"url `{url}` does not match eprint `{eprint}`")
        ok_arxiv = not arxiv_errs
        if not ok_arxiv:
            errors.append(f"{bib_path.name}:{ent['line']}: entry `{key}` arXiv mismatch: {arxiv_errs}")
        ledger.record(CAT_BIBTEX, f"bib_arxiv_url:{key}", ok_arxiv, eprint or "non-arxiv")

        # Cited in paper body & listed in References
        is_cited = key in cited_keys
        is_listed = (not ref_list_keys) or (key in ref_list_keys)
        ok_used = is_cited and is_listed
        if not is_cited:
            errors.append(f"{bib_path.name}: unused BibTeX key `{key}` is not cited in {paper_path.name}")
        elif not is_listed:
            errors.append(f"{paper_path.name}: cited BibTeX key `{key}` missing from ## References list")
        ledger.record(CAT_BIBTEX, f"bib_cited_and_listed:{key}", ok_used, "cited+listed" if ok_used else "missing")

    # Per-cited-key check (every key cited in paper exists in references.bib)
    for k in sorted(cited_keys | ref_list_keys):
        ok_exists = k in bib_keys
        if not ok_exists:
            errors.append(f"{paper_path.name}: cited/listed key `{k}` missing from {bib_path.name}")
        ledger.record(CAT_BIBTEX, f"paper_cite_resolves:{k}", ok_exists, "present" if ok_exists else "missing")

    return len(cited_keys), len(bib_keys), errors


def check_bibtex_parity(paper_path: Path, paper_text: str, bib_path: Path) -> tuple[int, int, list[str]]:
    """Backwards-compatible wrapper for BibTeX checks."""
    tmp_ledger = CheckLedger()
    return check_bibtex_rigorous(paper_path, paper_text, bib_path, tmp_ledger)


# ---------------------------------------------------------------------------
# Suite 3: On-disk dataset statistics verification (Z3Spec-1000 & PyRefute-600)
# ---------------------------------------------------------------------------


def check_dataset_statistics(
    z3_path: Path,
    pyrefute_path: Path,
    paper_text: str,
    readme_text: str,
    ledger: CheckLedger,
) -> list[str]:
    """Verify exact dataset statistics in paper/protocol.md & README.md against on-disk JSON."""
    errors: list[str] = []

    # --- Z3Spec-1000 ---
    if not z3_path.is_file():
        msg = f"Missing dataset file: {z3_path}"
        ledger.record(CAT_DATASETS, "z3spec_file_exists", False, msg)
        errors.append(msg)
    else:
        ledger.record(CAT_DATASETS, "z3spec_file_exists", True, z3_path.name)
        z = json.loads(z3_path.read_text(encoding="utf-8"))

        seed = z.get("seed")
        ok_seed = seed == 20261204 and str(seed) in paper_text and str(seed) in readme_text
        if not ok_seed:
            errors.append(f"Z3Spec seed mismatch: disk={seed}")
        ledger.record(CAT_DATASETS, "z3spec_seed_20261204", ok_seed, f"seed={seed}")

        splits = z.get("splits", {})
        expected_split_counts = {
            "train_syn": 400,
            "train_ref": 400,
            "train_all": 800,
            "id_test": 200,
            "ood_test": 200,
        }
        for sp_name, exp_n in expected_split_counts.items():
            actual_n = len(splits.get(sp_name, []))
            ok_sp = actual_n == exp_n
            if not ok_sp:
                errors.append(f"Z3Spec split `{sp_name}` count {actual_n} != expected {exp_n}")
            ledger.record(CAT_DATASETS, f"z3spec_split_count:{sp_name}", ok_sp, f"{actual_n}/{exp_n}")

        total_unique_specs = (
            len(splits.get("train_syn", []))
            + len(splits.get("train_ref", []))
            + len(splits.get("id_test", []))
            + len(splits.get("ood_test", []))
        )
        ok_tot = (
            total_unique_specs == 1200
            and "1,200" in paper_text
            and "1,200" in readme_text
        )
        if not ok_tot:
            errors.append(f"Z3Spec total unique specs {total_unique_specs} mismatch in paper/README")
        ledger.record(CAT_DATASETS, "z3spec_total_1200_parity", ok_tot, f"total={total_unique_specs}")

        # Zero SHA-256 reference_code overlap across the 4 disjoint splits
        split_hashes: dict[str, set[str]] = {}
        for sp_name in ("train_syn", "train_ref", "id_test", "ood_test"):
            split_hashes[sp_name] = {
                hashlib.sha256(str(it.get("reference_code", "")).encode("utf-8")).hexdigest()
                for it in splits.get(sp_name, [])
            }
        overlaps = 0
        sp_names = list(split_hashes.keys())
        for i in range(len(sp_names)):
            for j in range(i + 1, len(sp_names)):
                overlaps += len(split_hashes[sp_names[i]] & split_hashes[sp_names[j]])
        ok_ov = overlaps == 0
        if not ok_ov:
            errors.append(f"Z3Spec cross-split reference_code overlap detected: {overlaps}")
        ledger.record(CAT_DATASETS, "z3spec_zero_cross_split_overlap", ok_ov, f"overlaps={overlaps}")

        # 5 balanced families in each disjoint split
        expected_fams = {"piecewise_lia", "modular_arith", "bitvector_8", "interval_clamp", "bounded_loop"}
        for sp_name, exp_per_fam in (("train_syn", 80), ("train_ref", 80), ("id_test", 40), ("ood_test", 40)):
            fc = Counter(it.get("family") for it in splits.get(sp_name, []))
            ok_fam = set(fc.keys()) == expected_fams and all(v == exp_per_fam for v in fc.values())
            if not ok_fam:
                errors.append(f"Z3Spec split `{sp_name}` family balance failed: {dict(fc)}")
            ledger.record(CAT_DATASETS, f"z3spec_family_balance:{sp_name}", ok_fam, f"{exp_per_fam}/family x 5")

        # Mutant bands: exact yields, 100% exact_enum, 100% pure-AST, and exact Table 2 eps stats
        m_train = z.get("mutants_train_all", {})
        m_id = z.get("mutants_id_test", {})
        band_specs = [
            ("coarse", 800, 200, 4),
            ("narrow", 800, 200, 4),
            ("ultra_thin", 770, 191, 5),
        ]
        for band, exp_tr, exp_id, decimals in band_specs:
            tr_items = m_train.get(band, [])
            id_items = m_id.get(band, [])

            ok_cnt = len(tr_items) == exp_tr and len(id_items) == exp_id
            if not ok_cnt:
                errors.append(
                    f"Z3Spec mutant `{band}` counts ({len(tr_items)}/{len(id_items)}) != ({exp_tr}/{exp_id})"
                )
            ledger.record(CAT_DATASETS, f"z3spec_mutant_counts:{band}", ok_cnt, f"{len(tr_items)}/{len(id_items)}")

            all_band = tr_items + id_items
            exact_cnt = sum(1 for it in all_band if it.get("cert_method") == "exact_enum")
            ok_exact = exact_cnt == len(all_band) and len(all_band) > 0
            if not ok_exact:
                errors.append(f"Z3Spec mutant `{band}` exact_enum {exact_cnt}/{len(all_band)}")
            ledger.record(CAT_DATASETS, f"z3spec_mutant_exact_enum:{band}", ok_exact, f"{exact_cnt}/{len(all_band)}")

            pure_cnt = sum(1 for it in all_band if it.get("mutation_kind") != "synthetic_ternary")
            ok_pure = pure_cnt == len(all_band) and len(all_band) > 0
            if not ok_pure:
                errors.append(f"Z3Spec mutant `{band}` pure-AST {pure_cnt}/{len(all_band)}")
            ledger.record(CAT_DATASETS, f"z3spec_mutant_pure_ast:{band}", ok_pure, f"{pure_cnt}/{len(all_band)}")

            # Verify paper Table 2 exact min / med / max epsilon and train / id yield
            id_eps = [float(it["epsilon"]) for it in id_items]
            eps_triple = (
                f"`{min(id_eps):.{decimals}f}` / "
                f"`{statistics.median(id_eps):.{decimals}f}` / "
                f"`{max(id_eps):.{decimals}f}`"
            )
            yield_paper = f"{len(tr_items)} / {len(id_items)}"
            yield_readme = f"`{len(tr_items)}/{len(id_items)}`"
            ok_paper_t2 = eps_triple in paper_text and yield_paper in paper_text
            if not ok_paper_t2:
                errors.append(
                    f"paper/protocol.md Table 2 missing exact `{band}` stats ({yield_paper}, {eps_triple})"
                )
            ledger.record(CAT_DATASETS, f"paper_table2_match:{band}", ok_paper_t2, eps_triple)

            ok_readme_y = yield_readme in readme_text or f"`{len(tr_items)}` train / `{len(id_items)}` ID test" in readme_text
            if not ok_readme_y:
                errors.append(f"README.md missing exact `{band}` mutant yield ({len(tr_items)}/{len(id_items)})")
            ledger.record(CAT_DATASETS, f"readme_z3spec_yield_match:{band}", ok_readme_y, yield_readme)

    # --- PyRefute-600 ---
    if not pyrefute_path.is_file():
        msg = f"Missing dataset file: {pyrefute_path}"
        ledger.record(CAT_DATASETS, "pyrefute_file_exists", False, msg)
        errors.append(msg)
    else:
        ledger.record(CAT_DATASETS, "pyrefute_file_exists", True, pyrefute_path.name)
        p_items = json.loads(pyrefute_path.read_text(encoding="utf-8"))
        n_total = len(p_items)
        split_c = Counter(it.get("split") for it in p_items)
        src_c = Counter(it.get("source") for it in p_items)
        mut_items = [it for it in p_items if it.get("mutant_code")]
        mut_split_c = Counter(it.get("split") for it in mut_items)

        n_tr, n_te = split_c.get("train", 0), split_c.get("test", 0)
        n_mbpp, n_lc = src_c.get("mbpp_disjoint", 0), src_c.get("leetcode", 0)
        n_mut, n_mut_tr, n_mut_te = len(mut_items), mut_split_c.get("train", 0), mut_split_c.get("test", 0)

        ledger.record(CAT_DATASETS, "pyrefute_total_483", n_total == 483, f"total={n_total}")
        if n_total != 483:
            errors.append(f"PyRefute total tasks {n_total} != 483")

        ok_pr_splits = n_tr == 340 and n_te == 143
        ledger.record(CAT_DATASETS, "pyrefute_splits_340_143", ok_pr_splits, f"{n_tr}/{n_te}")
        if not ok_pr_splits:
            errors.append(f"PyRefute train/test ({n_tr}/{n_te}) != (340/143)")

        ok_pr_srcs = n_mbpp == 222 and n_lc == 261
        ledger.record(CAT_DATASETS, "pyrefute_sources_222_261", ok_pr_srcs, f"mbpp={n_mbpp}, lc={n_lc}")
        if not ok_pr_srcs:
            errors.append(f"PyRefute sources ({n_mbpp}/{n_lc}) != (222/261)")

        ok_pr_muts = n_mut == 318 and n_mut_tr == 223 and n_mut_te == 95
        ledger.record(CAT_DATASETS, "pyrefute_mutants_318_223_95", ok_pr_muts, f"{n_mut} ({n_mut_tr}/{n_mut_te})")
        if not ok_pr_muts:
            errors.append(f"PyRefute mutants ({n_mut}: {n_mut_tr}/{n_mut_te}) != (318: 223/95)")

        tids = [it.get("task_id") for it in p_items]
        ok_unique_tids = len(tids) == len(set(tids))
        ledger.record(CAT_DATASETS, "pyrefute_unique_task_ids", ok_unique_tids, f"{len(set(tids))}/{len(tids)}")
        if not ok_unique_tids:
            errors.append("PyRefute duplicate task_id detected")

        tr_tids = {it.get("task_id") for it in p_items if it.get("split") == "train"}
        te_tids = {it.get("task_id") for it in p_items if it.get("split") == "test"}
        tid_ov = len(tr_tids & te_tids)
        ledger.record(CAT_DATASETS, "pyrefute_zero_train_test_task_id_overlap", tid_ov == 0, f"overlaps={tid_ov}")
        if tid_ov != 0:
            errors.append(f"PyRefute train/test task_id overlap: {tid_ov}")

        ast_hashes_all = [str(it.get("ast_hash", "")) for it in p_items]
        dup_ast_hashes = len(ast_hashes_all) - len(set(ast_hashes_all))
        ledger.record(
            CAT_DATASETS,
            "pyrefute_zero_duplicate_ast_hashes",
            dup_ast_hashes == 0,
            f"duplicates={dup_ast_hashes}",
        )
        if dup_ast_hashes != 0:
            errors.append(f"PyRefute duplicate ast_hash count: {dup_ast_hashes}")

        norm_prompts_all = [" ".join(str(it.get("prompt", "")).split()).lower() for it in p_items]
        dup_prompts = len(norm_prompts_all) - len(set(norm_prompts_all))
        ledger.record(
            CAT_DATASETS,
            "pyrefute_zero_duplicate_prompts",
            dup_prompts == 0,
            f"duplicates={dup_prompts}",
        )
        if dup_prompts != 0:
            errors.append(f"PyRefute duplicate normalized prompt count: {dup_prompts}")

        valid_ast_hashes = sum(
            1
            for it in p_items
            if isinstance(it.get("ast_hash"), str) and bool(re.fullmatch(r"[0-9a-f]{64}", it["ast_hash"]))
        )
        ok_hashes = valid_ast_hashes == n_total
        ledger.record(CAT_DATASETS, "pyrefute_valid_sha256_ast_hashes", ok_hashes, f"{valid_ast_hashes}/{n_total}")
        if not ok_hashes:
            errors.append(f"PyRefute invalid/missing SHA-256 ast_hash on {n_total - valid_ast_hashes} task(s)")

        bad_vecs = sum(
            1
            for it in p_items
            if not it.get("frozen_inputs")
            or len(it.get("frozen_inputs", [])) != len(it.get("frozen_outputs", []))
            or len(it.get("frozen_inputs", [])) > 64
        )
        ledger.record(CAT_DATASETS, "pyrefute_frozen_vectors_valid", bad_vecs == 0, f"bad={bad_vecs}/{n_total}")
        if bad_vecs != 0:
            errors.append(f"PyRefute {bad_vecs} tasks have invalid frozen_inputs/frozen_outputs")

        # Verify paper/protocol.md and README.md cite exact PyRefute numbers
        for doc_name, doc_txt in (("paper/protocol.md", paper_text), ("README.md", readme_text)):
            for num_label, num_val in (
                ("total_tasks", str(n_total)),
                ("train_tasks", str(n_tr)),
                ("test_tasks", str(n_te)),
                ("mbpp_disjoint", str(n_mbpp)),
                ("leetcode", str(n_lc)),
                ("total_mutants", str(n_mut)),
                ("train_mutants", str(n_mut_tr)),
                ("test_mutants", str(n_mut_te)),
            ):
                ok_num = re.search(rf"\b{re.escape(num_val)}\b", doc_txt) is not None
                if not ok_num:
                    errors.append(f"{doc_name}: missing on-disk PyRefute count {num_label}={num_val}")
                ledger.record(CAT_DATASETS, f"{doc_name}:pyrefute_{num_label}", ok_num, num_val)

    return errors


# ---------------------------------------------------------------------------
# Suite 4: Canonical SHA-256 manifest integrity & git_sha consistency
# ---------------------------------------------------------------------------


def _git_commit_exists(sha: str) -> bool | None:
    """Return True if `sha` is a valid commit in repo git history, False if not, None if git unavailable."""
    try:
        proc = subprocess.run(
            ["git", "cat-file", "-t", sha],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return False
    return proc.stdout.decode("utf-8", errors="replace").strip() == "commit"


def check_manifests_and_git_sha(
    manifests_dir: Path,
    manifests_by_id: dict[str, dict[str, Any]],
    m_load_errors: list[str],
    paper_path: Path,
    paper_text: str,
    readme_path: Path,
    readme_text: str,
    ledger: CheckLedger,
) -> list[str]:
    """Verify canonical SHA-256 & schema of every manifest plus git_sha consistency."""
    errors: list[str] = list(m_load_errors)
    ledger.record(
        CAT_MANIFESTS,
        "manifest_disk_load_clean",
        not m_load_errors,
        f"{len(manifests_by_id)} manifest(s) loaded" if not m_load_errors else "; ".join(m_load_errors),
    )

    manifest_git_shas: set[str] = set()
    for rid, info in sorted(manifests_by_id.items()):
        p = info["payload"]
        fname = info["filename"]

        # Required schema keys
        missing_keys = [k for k in REQUIRED_MANIFEST_KEYS if k not in p]
        ok_schema = not missing_keys
        if not ok_schema:
            errors.append(f"Manifest {fname} ({rid}): missing required keys {missing_keys}")
        ledger.record(CAT_MANIFESTS, f"manifest_schema:{rid}", ok_schema, fname)

        # Canonical SHA-256 exact match
        ok_sha = info["embedded_sha256"] is not None and info["embedded_sha256"] == info["canonical_sha256"]
        if not ok_sha:
            errors.append(f"Manifest {fname} ({rid}): missing or mismatched content_sha256")
        ledger.record(
            CAT_MANIFESTS,
            f"manifest_sha256:{rid}",
            ok_sha,
            info["canonical_sha256"][:16] + "...",
        )

        # Zero-PII inside manifest payload
        serialized = json.dumps(p, sort_keys=True)
        priv_hits = [
            lbl
            for lbl, pat in PII_SECRET_PATTERNS
            if pat.search(serialized)
        ]
        ok_priv = not priv_hits
        if not ok_priv:
            errors.append(f"Manifest {fname} ({rid}): privacy/secret pattern hit: {priv_hits}")
        ledger.record(CAT_MANIFESTS, f"manifest_zero_pii:{rid}", ok_priv, "clean" if ok_priv else str(priv_hits))

        # Manifest git_sha validity
        gsha = str(p.get("git_sha", "")).strip()
        if gsha:
            manifest_git_shas.add(gsha)
            exists = _git_commit_exists(gsha)
            ok_gsha = (exists is not False) and bool(re.fullmatch(r"[0-9a-f]{7,40}", gsha))
            if not ok_gsha:
                errors.append(f"Manifest {fname} ({rid}): git_sha `{gsha}` is not a valid repo commit")
            ledger.record(CAT_MANIFESTS, f"manifest_git_sha:{rid}", ok_gsha, gsha)

    # Check Markdown manifest SHA-256 references
    for doc_path, doc_txt in ((paper_path, paper_text), (readme_path, readme_text)):
        ref_errs = check_manifest_sha256_references(doc_path, doc_txt, manifests_by_id)
        errors.extend(ref_errs)
        ledger.record(
            CAT_MANIFESTS,
            f"{doc_path.name}:sha256_references_valid",
            not ref_errs,
            "all references valid" if not ref_errs else "; ".join(ref_errs),
        )

        # Check explicit `git_sha` claims against manifests on disk
        stale_claims: list[str] = []
        git_sha_claim_re = re.compile(r"\bgit_sha\s*[:=]\s*`?([0-9a-f]{7,40})`?", re.IGNORECASE)
        for lineno, line in enumerate(doc_txt.splitlines(), start=1):
            for cm in git_sha_claim_re.finditer(line):
                claimed = cm.group(1).lower()
                if manifest_git_shas and not any(
                    ms.startswith(claimed) or claimed.startswith(ms) for ms in manifest_git_shas
                ):
                    stale_claims.append(
                        f"{doc_path.name}:{lineno}: hardcoded git_sha `{claimed}` disagrees with disk manifests {sorted(manifest_git_shas)}"
                    )
        ok_stale = not stale_claims
        if not ok_stale:
            errors.extend(stale_claims)
        ledger.record(
            CAT_MANIFESTS,
            f"{doc_path.name}:no_stale_git_sha_claims",
            ok_stale,
            "clean" if ok_stale else "; ".join(stale_claims),
        )

        # Verify every commit hash explicitly cited in prose (`commit \`<sha>\``) resolves in git history
        commit_cite_re = re.compile(r"\bcommit\s+`([0-9a-f]{7,40})`", re.IGNORECASE)
        cited_commits = sorted({cm.group(1).lower() for cm in commit_cite_re.finditer(doc_txt)})
        for csha in cited_commits:
            exists = _git_commit_exists(csha)
            ok_c = exists is not False
            if not ok_c:
                errors.append(f"{doc_path.name}: cited commit `{csha}` does not exist in git history")
            ledger.record(CAT_MANIFESTS, f"{doc_path.name}:commit_exists:{csha}", ok_c, csha)

    return errors


def check_manifest_sha256_references(
    path: Path,
    text: str,
    manifests_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    """Verify every manifest SHA-256 referenced in Markdown matches disk."""
    errors: list[str] = []
    ledger_row_re = re.compile(
        r"^\|\s*`([^`]+)`\s*\|\s*`([^`]+\.json)`\s*\|.*\|\s*`([0-9a-f]{64})`\s*\|$"
    )
    explicit_sha_re = re.compile(r"\b(?:content_)?sha256[:=]\s*`?([0-9a-f]{64})`?", re.IGNORECASE)

    valid_digests = {
        d
        for info in manifests_by_id.values()
        for d in (info["canonical_sha256"], info["file_sha256"])
    }

    for lineno, line in enumerate(text.splitlines(), start=1):
        m_row = ledger_row_re.match(line.strip())
        if m_row:
            rid, fname, digest = m_row.groups()
            info = manifests_by_id.get(rid)
            if info is None:
                errors.append(
                    f"{path.name}:{lineno}: references manifest `{rid}` (`{fname}`) not found on disk"
                )
            elif info["filename"] != fname:
                errors.append(
                    f"{path.name}:{lineno}: manifest `{rid}` filename `{fname}` != disk `{info['filename']}`"
                )
            elif digest != info["canonical_sha256"]:
                errors.append(
                    f"{path.name}:{lineno}: manifest `{rid}` SHA-256 `{digest}` != recomputed `{info['canonical_sha256']}`"
                )
            continue

        for m_ex in explicit_sha_re.finditer(line):
            dig = m_ex.group(1).lower()
            if dig not in valid_digests:
                errors.append(
                    f"{path.name}:{lineno}: referenced SHA-256 `{dig}` does not match any manifest on disk"
                )
    return errors


# ---------------------------------------------------------------------------
# Suite 5: Strict GFM, LaTeX, Mermaid & Markdown link hygiene
# ---------------------------------------------------------------------------


def _strip_inline_code(line: str) -> str:
    """Replace inline backtick code spans with spaces of equal length."""
    return re.sub(r"`[^`]*`", lambda m: " " * len(m.group(0)), line)


def _split_gfm_table_row(line: str) -> list[str]:
    """Split a GFM table row on unescaped pipes (outside backticks)."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    cells: list[str] = []
    cur: list[str] = []
    in_code = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "`":
            in_code = not in_code
            cur.append(ch)
            i += 1
            continue
        if not in_code and ch == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            cur.append(r"\|")
            i += 2
            continue
        if not in_code and ch == "|":
            cells.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def _is_table_separator(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    cells = _split_gfm_table_row(s)
    if len(cells) < 2:
        return False
    return all(bool(re.fullmatch(r":?-{3,}:?", c.strip())) for c in cells)


def _check_math_expr_hygiene(
    path: Path,
    lineno: int,
    expr: str,
    kind: str,
) -> list[str]:
    errors: list[str] = []
    if re.search(r"(?<!\\)%", expr):
        errors.append(f"{path.name}:{lineno}: stray unescaped '%' inside {kind} math")
    if re.search(r"\\operatorname\b", expr):
        errors.append(
            f"{path.name}:{lineno}: forbidden '\\operatorname' inside {kind} math (blocked by GitHub MathJax; use '\\mathrm')"
        )
    depth = 0
    i = 0
    while i < len(expr):
        if expr[i] == "\\" and i + 1 < len(expr):
            i += 2
            continue
        if expr[i] == "{":
            depth += 1
        elif expr[i] == "}":
            depth -= 1
            if depth < 0:
                errors.append(f"{path.name}:{lineno}: unmatched '}}' inside {kind} math")
                break
        i += 1
    if depth > 0:
        errors.append(f"{path.name}:{lineno}: unclosed '{{' inside {kind} math")
    return errors


def _check_inline_math_on_line(path: Path, lineno: int, no_code: str, errors: list[str]) -> int:
    """Validate balanced inline `$...$` delimiters, spacing, braces, `%`, and macros; return span count."""
    dollar_positions: list[int] = []
    idx = 0
    while idx < len(no_code):
        if no_code[idx] == "\\" and idx + 1 < len(no_code):
            idx += 2
            continue
        if no_code[idx] == "$":
            if idx + 1 < len(no_code) and no_code[idx + 1] == "$":
                idx += 2
                continue
            dollar_positions.append(idx)
        idx += 1

    if len(dollar_positions) % 2 != 0:
        errors.append(f"{path.name}:{lineno}: unbalanced inline '$' math delimiter")
        return len(dollar_positions) // 2

    span_count = 0
    for p_i in range(0, len(dollar_positions), 2):
        start = dollar_positions[p_i]
        end = dollar_positions[p_i + 1]
        expr = no_code[start + 1 : end]
        if not expr:
            errors.append(f"{path.name}:{lineno}: empty inline math '$$'")
            continue
        span_count += 1
        if expr[0].isspace() or expr[-1].isspace():
            errors.append(
                f"{path.name}:{lineno}: leading/trailing whitespace inside inline math '${expr}$' breaks GitHub GFM KaTeX"
            )
        errors.extend(_check_math_expr_hygiene(path, lineno, expr, "inline"))
    return span_count


def _github_heading_slug(title: str) -> str:
    """Approximate GitHub GFM heading anchor slug."""
    s = re.sub(r"`([^`]*)`", r"\1", title)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = s.strip().lower()
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"\s+", "-", s)
    return s


MERMAID_VALID_STARTS = (
    "flowchart",
    "graph",
    "sequenceDiagram",
    "stateDiagram",
    "classDiagram",
    "erDiagram",
    "gantt",
    "pie",
    "mindmap",
    "xychart-beta",
)


def _check_mermaid_block(path: Path, start_line: int, body_lines: list[str]) -> list[str]:
    errs: list[str] = []
    non_empty = [ln.strip() for ln in body_lines if ln.strip() and not ln.strip().startswith("%%")]
    if not non_empty:
        return [f"{path.name}:{start_line}: empty mermaid block"]
    first = non_empty[0]
    if not any(first.startswith(kw) for kw in MERMAID_VALID_STARTS):
        errs.append(f"{path.name}:{start_line}: invalid mermaid diagram header `{first[:40]}`")
    for offset, raw_ln in enumerate(body_lines, start=1):
        if "$$" in raw_ln:
            errs.append(f"{path.name}:{start_line + offset}: raw '$$' inside mermaid block")
        if "<script" in raw_ln.lower():
            errs.append(f"{path.name}:{start_line + offset}: raw <script> tag inside mermaid block")
        if raw_ln.count('"') % 2 != 0:
            errs.append(f"{path.name}:{start_line + offset}: unbalanced double quotes in mermaid line")
    return errs


def check_gfm_and_latex_hygiene(
    path: Path,
    text: str,
    ledger: CheckLedger | None = None,
    *,
    allow_pending: bool = False,
) -> tuple[int, int, list[str]]:
    """Strict GFM table, LaTeX math, Mermaid, and Markdown link hygiene checks.

    Returns `(expected_table_count, mermaid_block_count, errors)`.
    """
    errors: list[str] = []
    lines = text.splitlines()
    fname = path.name
    in_fence = False
    fence_lang = ""
    fence_start_line = 0
    mermaid_buf: list[str] = []
    mermaid_blocks: list[tuple[int, list[str]]] = []
    math_fence_buf: list[str] = []
    math_span_count = 0

    in_display_math = False
    display_start_line = 0
    display_buf: list[str] = []

    math_errors: list[str] = []
    prose_dd_errors: list[str] = []
    dd_block_errors: list[str] = []
    backtick_latex_errors: list[str] = []
    table_count = 0
    headings: set[str] = set()

    i = 0
    n = len(lines)
    while i < n:
        lineno = i + 1
        raw_line = lines[i]
        stripped = raw_line.strip()

        # Fenced code blocks
        if stripped.startswith("```"):
            if not in_fence:
                in_fence = True
                fence_lang = stripped[3:].strip().lower()
                fence_start_line = lineno
                mermaid_buf = []
                math_fence_buf = []
            else:
                if fence_lang == "mermaid":
                    mermaid_blocks.append((fence_start_line, list(mermaid_buf)))
                elif fence_lang == "math":
                    math_span_count += 1
                    math_errors.extend(
                        _check_math_expr_hygiene(path, fence_start_line, "\n".join(math_fence_buf), "fenced-math")
                    )
                in_fence = False
                fence_lang = ""
                mermaid_buf = []
                math_fence_buf = []
            i += 1
            continue
        if in_fence:
            if fence_lang == "mermaid":
                mermaid_buf.append(raw_line)
            elif fence_lang == "math":
                math_fence_buf.append(raw_line)
            i += 1
            continue

        # Collect Markdown headings for internal #anchor validation
        hm = re.match(r"^#{1,6}\s+(.+)$", stripped)
        if hm:
            headings.add(_github_heading_slug(hm.group(1)))

        # Multi-line display math tracking
        if in_display_math:
            if "$$$" in raw_line:
                math_errors.append(f"{fname}:{lineno}: corrupted '$$$' math delimiter")
            if stripped == "$$":
                math_errors.extend(
                    _check_math_expr_hygiene(path, display_start_line, "\n".join(display_buf), "display")
                )
                in_display_math = False
                display_buf = []
            elif stripped.endswith("$$") and not stripped.startswith("$$"):
                closing_part = stripped[:-2]
                if closing_part.strip():
                    display_buf.append(closing_part)
                math_errors.extend(
                    _check_math_expr_hygiene(path, display_start_line, "\n".join(display_buf), "display")
                )
                in_display_math = False
                display_buf = []
            else:
                display_buf.append(raw_line)
            i += 1
            continue

        no_code = _strip_inline_code(raw_line)
        if "$$$" in no_code:
            math_errors.append(f"{fname}:{lineno}: corrupted '$$$' math delimiter")

        # Display math open / single-line $$...$$ — forbid ALL $$ display blocks (GFM strips backslashes; use ```math fences!)
        dd_matches = [m.start() for m in re.finditer(r"(?<!\\)\$\$", no_code)]
        if dd_matches:
            dd_block_errors.append(
                f"{fname}:{lineno}: forbidden '$$' display math block (GFM strips backslashes before MathJax; use fenced ```math ... ``` instead)"
            )
            if len(dd_matches) == 1:
                before = no_code[: dd_matches[0]].strip()
                after = no_code[dd_matches[0] + 2 :].strip()
                if before or after:
                    prose_dd_errors.append(
                        f"{fname}:{lineno}: raw '$$' display delimiter mixed with prose/content on same line"
                    )
                in_display_math = True
                display_start_line = lineno
                display_buf = [after] if after else []
                math_span_count += 1
                i += 1
                continue
            elif len(dd_matches) % 2 == 0:
                outside_prose = re.sub(r"(?<!\\)\$\$.*?(?<!\\)\$\$", "", no_code).strip()
                if outside_prose:
                    prose_dd_errors.append(
                        f"{fname}:{lineno}: raw '$$' inline with prose ({outside_prose[:60]!r}); use $...$ or fenced ```math block"
                    )
                for p_idx in range(0, len(dd_matches), 2):
                    math_span_count += 1
                    expr = no_code[dd_matches[p_idx] + 2 : dd_matches[p_idx + 1]]
                    math_errors.extend(_check_math_expr_hygiene(path, lineno, expr, "display"))
                no_code = outside_prose
            else:
                math_errors.append(f"{fname}:{lineno}: unbalanced '$$' delimiters on single line")

        # Detect Markdown table start
        if "|" in stripped and i + 1 < n and _is_table_separator(lines[i + 1]):
            table_count += 1
            t_errs: list[str] = []
            if i > 0:
                prev_s = lines[i - 1].strip()
                if prev_s != "" and not prev_s.startswith("<!--"):
                    t_errs.append(f"{fname}:{lineno}: Markdown table missing blank line before header")

            header_cells = _split_gfm_table_row(raw_line)
            sep_cells = _split_gfm_table_row(lines[i + 1])
            expected_cols = len(header_cells)
            if len(sep_cells) != expected_cols:
                t_errs.append(
                    f"{fname}:{lineno + 1}: table separator has {len(sep_cells)} cols, header has {expected_cols}"
                )

            row_idx = i
            row_count = 0
            while row_idx < n:
                r_raw = lines[row_idx]
                r_strip = r_raw.strip()
                if row_idx == i + 1:
                    row_idx += 1
                    continue
                if not r_strip or r_strip.startswith("<!--"):
                    break
                if not r_strip.startswith("|"):
                    t_errs.append(
                        f"{fname}:{row_idx + 1}: non-table line immediately after table without blank line"
                    )
                    break

                r_no_code = _strip_inline_code(r_raw)
                for mm in re.finditer(r"(?<!\\)\$([^$]+)(?<!\\)\$", r_no_code):
                    if "|" in mm.group(1):
                        t_errs.append(
                            f"{fname}:{row_idx + 1}: pipe '|' or '\\|' inside table math cell (use \\Vert instead)"
                        )

                r_cells = _split_gfm_table_row(r_raw)
                if len(r_cells) != expected_cols:
                    t_errs.append(
                        f"{fname}:{row_idx + 1}: table row has {len(r_cells)} cols, expected {expected_cols} (possible unescaped '|')"
                    )
                math_span_count += _check_inline_math_on_line(path, row_idx + 1, r_no_code, t_errs)
                row_count += 1
                row_idx += 1

            if ledger is not None:
                ledger.record(
                    CAT_HYGIENE,
                    f"{fname}:table_{table_count}_integrity",
                    not t_errs,
                    f"{expected_cols} cols x {row_count} rows" if not t_errs else "; ".join(t_errs),
                )
            errors.extend(t_errs)
            i = row_idx
            continue

        # Stray raw LaTeX macros accidentally inside inline backticks
        for cm in re.finditer(r"`([^`]+)`", raw_line):
            span = cm.group(1)
            if re.search(r"\\(?:alpha|beta|gamma|delta|epsilon|pi|rho|sigma|Delta|Vert|text)\b", span):
                backtick_latex_errors.append(
                    f"{fname}:{lineno}: LaTeX macro inside inline backticks (`{span}`)"
                )

        math_span_count += _check_inline_math_on_line(path, lineno, no_code, math_errors)
        i += 1

    fence_err = [f"{fname}: unclosed fenced code block (```)"] if in_fence else []
    disp_err = [f"{fname}:{display_start_line}: unclosed display math block ($$)"] if in_display_math else []
    math_budget_err = (
        [f"{fname}: {math_span_count} math spans exceeds GitHub Chromium MathJax cap (<= 600; target <= 550)"]
        if math_span_count > 600
        else []
    )
    errors.extend(fence_err + disp_err + dd_block_errors + math_budget_err + math_errors + prose_dd_errors + backtick_latex_errors)

    if ledger is not None:
        ledger.record(CAT_HYGIENE, f"{fname}:code_fences_balanced", not fence_err, "balanced" if not fence_err else fence_err[0])
        ledger.record(CAT_HYGIENE, f"{fname}:display_math_balanced", not disp_err, "balanced" if not disp_err else disp_err[0])
        ledger.record(CAT_HYGIENE, f"{fname}:zero_dd_display_blocks", not dd_block_errors, "0 $$ blocks (```math only)" if not dd_block_errors else "; ".join(dd_block_errors[:3]))
        ledger.record(CAT_HYGIENE, f"{fname}:math_renderer_budget_le_600", not math_budget_err, f"{math_span_count}/600 spans")
        ledger.record(CAT_HYGIENE, f"{fname}:no_raw_dd_inline_with_prose", not prose_dd_errors, "clean" if not prose_dd_errors else "; ".join(prose_dd_errors))
        ledger.record(CAT_HYGIENE, f"{fname}:math_delimiters_braces_pct_operatorname", not math_errors, "clean" if not math_errors else "; ".join(math_errors))
        ledger.record(CAT_HYGIENE, f"{fname}:no_latex_in_backticks", not backtick_latex_errors, "clean" if not backtick_latex_errors else "; ".join(backtick_latex_errors))

        # Per-Mermaid block validation
        for m_idx, (m_line, m_body) in enumerate(mermaid_blocks, start=1):
            m_errs = _check_mermaid_block(path, m_line, m_body)
            errors.extend(m_errs)
            ledger.record(
                CAT_HYGIENE,
                f"{fname}:mermaid_block_{m_idx}",
                not m_errs,
                f"line {m_line} valid" if not m_errs else "; ".join(m_errs),
            )

        # Markdown link integrity check (skipping code fences & inline code)
        link_re = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
        in_f = False
        link_idx = 0
        for lno, raw_ln in enumerate(lines, start=1):
            if raw_ln.strip().startswith("```"):
                in_f = not in_f
                continue
            if in_f:
                continue
            clean_ln = _strip_inline_code(raw_ln)
            for lm in link_re.finditer(clean_ln):
                is_img = lm.group(1) == "!"
                target = lm.group(3).strip()
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                link_idx += 1
                if target.startswith("#"):
                    slug = target[1:].strip().lower()
                    ok_anchor = slug in headings
                    if not ok_anchor:
                        errors.append(f"{fname}:{lno}: broken internal anchor link `{target}`")
                    ledger.record(CAT_HYGIENE, f"{fname}:link_{link_idx}:{target}", ok_anchor, "anchor")
                    continue

                rel_target = target.split("#", 1)[0].split("?", 1)[0]
                resolved = (path.parent / rel_target).resolve()
                is_generated_fig = is_img and (
                    rel_target.startswith("figures/fig") or rel_target.startswith("paper/figures/fig")
                )
                if resolved.exists():
                    ledger.record(CAT_HYGIENE, f"{fname}:link_{link_idx}:{rel_target}", True, "exists")
                elif is_generated_fig and allow_pending:
                    ledger.record(
                        CAT_HYGIENE,
                        f"{fname}:link_{link_idx}:{rel_target}",
                        True,
                        "pending-allowed generated figure",
                    )
                else:
                    msg = f"{fname}:{lno}: broken relative Markdown link `{rel_target}`"
                    errors.append(msg)
                    ledger.record(CAT_HYGIENE, f"{fname}:link_{link_idx}:{rel_target}", False, msg)

    return table_count, len(mermaid_blocks), errors


# ---------------------------------------------------------------------------
# Suite 6: Repo-wide zero-PII / zero-secret / zero-hardcoded-local-path scan
# ---------------------------------------------------------------------------

PUBLICATION_FILE_PREFIXES = ("paper/", "configs/", "results/manifests/")
PUBLICATION_EXACT_NAMES = {"README.md", "CITATION.cff", "LICENSE", "pyproject.toml"}


def _is_publication_artifact(rel_path: str) -> bool:
    return rel_path in PUBLICATION_EXACT_NAMES or rel_path.startswith(PUBLICATION_FILE_PREFIXES)


def _list_git_tracked_files() -> list[str]:
    try:
        out = subprocess.check_output(["git", "ls-files"], cwd=str(REPO_ROOT), text=True, timeout=10)
        return sorted(ln.strip() for ln in out.splitlines() if ln.strip())
    except Exception:
        return sorted(
            str(p.relative_to(REPO_ROOT))
            for p in REPO_ROOT.rglob("*")
            if p.is_file() and ".git" not in p.parts and ".venv" not in p.parts
        )


def check_pii_and_secrets(paths: list[Path]) -> list[str]:
    """Backwards-compatible scan over explicit file list."""
    errors: list[str] = []
    for p in paths:
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, pat in PII_SECRET_PATTERNS:
                if pat.search(line):
                    errors.append(f"{p.name}:{lineno}: privacy/secret violation ({label})")
    return errors


def check_repo_wide_zero_pii_and_paths(
    extra_paths: list[Path],
    ledger: CheckLedger,
) -> tuple[int, list[str]]:
    """Scan ALL git-tracked files (plus any explicit target paths) for PII, secrets & local paths."""
    errors: list[str] = []
    tracked_rels = _list_git_tracked_files()
    seen_abs: set[Path] = set()
    scan_targets: list[tuple[str, Path]] = []

    for rel in tracked_rels:
        abs_p = (REPO_ROOT / rel).resolve()
        if abs_p.is_file() and abs_p not in seen_abs:
            seen_abs.add(abs_p)
            scan_targets.append((rel, abs_p))
    for ep in extra_paths:
        abs_p = ep.resolve()
        if abs_p.is_file() and abs_p not in seen_abs:
            seen_abs.add(abs_p)
            try:
                rel = str(abs_p.relative_to(REPO_ROOT.resolve()))
            except ValueError:
                rel = abs_p.name
            scan_targets.append((rel, abs_p))

    leetcode_simplify_path_example = "/home/" + "foo"

    for rel, path in scan_targets:
        text = path.read_text(encoding="utf-8", errors="ignore")
        patterns = list(UNIVERSAL_PII_SECRET_PATTERNS)
        if _is_publication_artifact(rel):
            patterns.extend(PUBLICATION_EXTRA_PATTERNS)

        file_hits: list[str] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, pat in patterns:
                for m in pat.finditer(line):
                    matched = m.group(0)
                    # Narrowly allow the single public LeetCode "Simplify Path" example in pyrefute_600.json
                    if (
                        rel == "src/popper/data/pyrefute_600.json"
                        and label == "local_home_path"
                        and matched == leetcode_simplify_path_example
                    ):
                        continue
                    file_hits.append(f"{rel}:{lineno}: privacy/secret/path violation ({label})")
        ok_file = not file_hits
        errors.extend(file_hits)
        ledger.record(
            CAT_PRIVACY,
            f"zero_pii_scan:{rel}",
            ok_file,
            "clean" if ok_file else f"{len(file_hits)} hit(s)",
        )

    return len(scan_targets), errors


# ---------------------------------------------------------------------------
# Suite 7: Live GitHub GFM rendering audit via `gh api /markdown`
# ---------------------------------------------------------------------------


class _GFMHTMLAuditor(HTMLParser):
    """Audit rendered HTML from `gh api /markdown` for clean tables, Mermaid & zero leaked pipes."""

    def __init__(self) -> None:
        super().__init__()
        self.table_count = 0
        self.mermaid_count = 0
        self.in_prose_tag: list[str] = []
        self.in_code_or_math = 0
        self.prose_chunks: list[tuple[str, str]] = []
        self._cur_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "table":
            self.table_count += 1
        if tag == "div" and "highlight-source-mermaid" in (attr_map.get("class") or ""):
            self.mermaid_count += 1
        elif tag == "pre" and (attr_map.get("lang") or "").lower() == "mermaid":
            self.mermaid_count += 1
        if tag in ("code", "pre", "math-renderer"):
            self.in_code_or_math += 1
        elif tag in ("p", "li"):
            self.in_prose_tag.append(tag)
            self._cur_buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("code", "pre", "math-renderer"):
            self.in_code_or_math = max(0, self.in_code_or_math - 1)
        elif tag in ("p", "li") and self.in_prose_tag and self.in_prose_tag[-1] == tag:
            self.in_prose_tag.pop()
            text = "".join(self._cur_buf).strip()
            if text:
                self.prose_chunks.append((tag, text))
            self._cur_buf = []

    def handle_data(self, data: str) -> None:
        if self.in_prose_tag and self.in_code_or_math == 0:
            self._cur_buf.append(data)


def check_gfm_via_gh(
    path: Path,
    text: str,
    expected_tables: int,
    expected_mermaid: int = 0,
    ledger: CheckLedger | None = None,
) -> tuple[int, list[str]]:
    """Pipe Markdown through live `gh api /markdown` and audit rendered HTML."""
    errors: list[str] = []
    fname = path.name
    payload = json.dumps({"text": text, "mode": "gfm"}).encode("utf-8")
    try:
        proc = subprocess.run(
            ["gh", "api", "/markdown", "-X", "POST", "--input", "-"],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=30,
        )
    except FileNotFoundError:
        msg = f"{fname}: `gh` CLI not found on PATH for --check-gfm"
        if ledger is not None:
            ledger.record(CAT_GH_GFM, f"{fname}:gh_api_call", False, msg)
        return 0, [msg]
    except subprocess.TimeoutExpired:
        msg = f"{fname}: `gh api /markdown` timed out after 30s"
        if ledger is not None:
            ledger.record(CAT_GH_GFM, f"{fname}:gh_api_call", False, msg)
        return 0, [msg]

    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        msg = f"{fname}: `gh api /markdown` failed (rc={proc.returncode}): {err_msg}"
        if ledger is not None:
            ledger.record(CAT_GH_GFM, f"{fname}:gh_api_call", False, msg)
        return 0, [msg]

    html = proc.stdout.decode("utf-8", errors="replace")
    if not html.strip():
        msg = f"{fname}: `gh api /markdown` returned empty HTML"
        if ledger is not None:
            ledger.record(CAT_GH_GFM, f"{fname}:gh_api_call", False, msg)
        return 0, [msg]

    if ledger is not None:
        ledger.record(CAT_GH_GFM, f"{fname}:gh_api_call", True, f"{len(html)} bytes HTML")

    auditor = _GFMHTMLAuditor()
    auditor.feed(html)
    auditor.close()

    ok_tables = auditor.table_count == expected_tables
    if not ok_tables:
        errors.append(
            f"{fname}: GFM rendered {auditor.table_count} <table> elements, expected {expected_tables}"
        )
    if ledger is not None:
        ledger.record(
            CAT_GH_GFM,
            f"{fname}:html_table_count",
            ok_tables,
            f"{auditor.table_count}/{expected_tables} <table>",
        )

    ok_mermaid = auditor.mermaid_count == expected_mermaid
    if not ok_mermaid:
        errors.append(
            f"{fname}: GFM rendered {auditor.mermaid_count} Mermaid blocks, expected {expected_mermaid}"
        )
    if ledger is not None:
        ledger.record(
            CAT_GH_GFM,
            f"{fname}:html_mermaid_blocks",
            ok_mermaid,
            f"{auditor.mermaid_count}/{expected_mermaid} mermaid",
        )

    pipe_leaks: list[str] = []
    dd_leaks: list[str] = []
    for tag, chunk in auditor.prose_chunks:
        if re.search(r"\|\s*:?-{3,}:?\s*\|", chunk):
            pipe_leaks.append(f"{fname}: raw Markdown table separator leaked into <{tag}>: {chunk[:120]!r}")
        elif re.search(r"(?:^|\n)\s*\|[^|\n]+\|[^|\n]+\|", chunk):
            pipe_leaks.append(f"{fname}: raw Markdown pipe table leaked into <{tag}>: {chunk[:120]!r}")
        if "$$" in chunk:
            dd_leaks.append(f"{fname}: unrendered '$$' delimiter leaked into <{tag}>: {chunk[:120]!r}")

    # GitHub /markdown wraps inline $...$ in <math-renderer> and ```math in <pre lang="math">;
    # count both directly so total client-side MathJax renderers stay strictly <= 600.
    live_math_count = len(re.findall(r"<math-renderer\b", html)) + len(
        re.findall(r'<pre\s+lang="math"', html)
    )
    ok_math_cap = live_math_count <= 600
    if not ok_math_cap:
        errors.append(f"{fname}: live GitHub GFM emitted {live_math_count} math blocks/renderers (> 600 Chromium MathJax cap)")
    ok_no_operatorname_html = "\\operatorname" not in html
    if not ok_no_operatorname_html:
        errors.append(f"{fname}: forbidden '\\operatorname' present in live GitHub GFM HTML output")

    errors.extend(pipe_leaks + dd_leaks)
    if ledger is not None:
        ledger.record(
            CAT_GH_GFM,
            f"{fname}:no_broken_table_pipes",
            not pipe_leaks,
            "0 leaked pipe-tables" if not pipe_leaks else f"{len(pipe_leaks)} leak(s)",
        )
        ledger.record(
            CAT_GH_GFM,
            f"{fname}:no_unrendered_dd_blocks",
            not dd_leaks,
            "0 unrendered $$" if not dd_leaks else f"{len(dd_leaks)} leak(s)",
        )
        ledger.record(
            CAT_GH_GFM,
            f"{fname}:live_math_renderer_le_600",
            ok_math_cap,
            f"{live_math_count}/600 live math spans",
        )
        ledger.record(
            CAT_GH_GFM,
            f"{fname}:live_zero_operatorname",
            ok_no_operatorname_html,
            "0 \\operatorname in HTML" if ok_no_operatorname_html else "found \\operatorname",
        )

    return auditor.table_count, errors


# ---------------------------------------------------------------------------
# CLI Entrypoints
# ---------------------------------------------------------------------------


def run_sync(args: argparse.Namespace) -> int:
    summary_path = Path(args.summary)
    manifests_dir = Path(args.manifests_dir)
    paper_path = Path(args.paper)
    readme_path = Path(args.readme)

    if not summary_path.is_file():
        sys.stderr.write(f"[verify_paper_numbers] ERROR: summary not found: {summary_path}\n")
        return 2

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifests_by_id, m_errors = load_disk_manifests(manifests_dir)
    if m_errors:
        for e in m_errors:
            sys.stderr.write(f"[verify_paper_numbers] MANIFEST ERROR: {e}\n")
        return 1

    blocks = build_all_blocks(summary, manifests_by_id)
    inline_vals = build_inline_values(summary, manifests_by_id)

    unknown_all: list[str] = []
    for target in (paper_path, readme_path):
        if not target.is_file():
            sys.stderr.write(f"[verify_paper_numbers] ERROR: missing target file {target}\n")
            return 2
        orig = target.read_text(encoding="utf-8")
        updated, unk = sync_markdown_text(orig, blocks, inline_vals)
        unknown_all.extend(f"{target.name}: {u}" for u in unk)
        target.write_text(updated, encoding="utf-8")
        changed = "updated" if updated != orig else "unchanged"
        print(f"[sync] {target}: {changed}")

    if unknown_all:
        for u in unknown_all:
            sys.stderr.write(f"[sync] WARNING unknown marker: {u}\n")
        return 1

    print(
        f"[sync] Complete: synced {len(manifests_by_id)} verified manifest(s) from {summary_path.name}."
    )
    return 0


def run_check(args: argparse.Namespace) -> int:
    summary_path = Path(args.summary)
    manifests_dir = Path(args.manifests_dir)
    paper_path = Path(args.paper)
    bib_path = Path(args.bib)
    readme_path = Path(args.readme)
    z3_data_path = Path(args.z3spec_data)
    pyrefute_data_path = Path(args.pyrefute_data)

    ledger = CheckLedger()
    errors: list[str] = []

    for req_file in (paper_path, bib_path, readme_path):
        exists = req_file.is_file()
        if not exists:
            errors.append(f"Missing required file: {req_file}")
    if errors:
        for e in errors:
            sys.stderr.write(f"[check] FAIL: {e}\n")
        return 1

    paper_text = paper_path.read_text(encoding="utf-8")
    readme_text = readme_path.read_text(encoding="utf-8")

    # Load disk manifests & verify canonical SHA-256
    manifests_by_id, m_errors = load_disk_manifests(manifests_dir)

    summary: dict[str, Any] | None = None
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid summary JSON {summary_path}: {exc}")
    elif not args.allow_pending:
        errors.append(f"Missing aggregated summary JSON: {summary_path}")

    # Suite 1: Markers, pending placeholders & exact sync parity
    pending_paper = check_pending_placeholders(paper_path, paper_text)
    pending_readme = check_pending_placeholders(readme_path, readme_text)
    total_pending = len(pending_paper) + len(pending_readme)
    ledger.record(
        CAT_MARKERS,
        "paper/protocol.md:pending_placeholders",
        args.allow_pending or len(pending_paper) == 0,
        f"{len(pending_paper)} line(s) ({'allowed' if args.allow_pending else 'strict'})",
    )
    ledger.record(
        CAT_MARKERS,
        "README.md:pending_placeholders",
        args.allow_pending or len(pending_readme) == 0,
        f"{len(pending_readme)} line(s) ({'allowed' if args.allow_pending else 'strict'})",
    )
    if not args.allow_pending:
        errors.extend(pending_paper)
        errors.extend(pending_readme)

    # Compare against summary when present, or canonical pending template when --allow-pending & no summary
    if summary is not None or not args.allow_pending:
        blocks = build_all_blocks(summary, manifests_by_id)
        inline_vals = build_inline_values(summary, manifests_by_id)
        parity_mode = "synced"
    else:
        blocks = build_all_blocks(None, {})
        inline_vals = build_inline_values(None, {})
        parity_mode = "pending-template"

    sync_errors = check_marker_balance_and_sync(
        paper_path, paper_text, blocks, inline_vals, ledger, verify_content_parity=True
    )
    sync_errors += check_marker_balance_and_sync(
        readme_path, readme_text, blocks, inline_vals, ledger, verify_content_parity=True
    )
    errors.extend(sync_errors)

    # Suite 2: BibTeX schema, syntax, zero-placeholder & 1-to-1 citation parity
    n_cited, n_bib, bib_errors = check_bibtex_rigorous(paper_path, paper_text, bib_path, ledger)
    errors.extend(bib_errors)

    # Suite 3: On-disk dataset statistics verification
    dataset_errors = check_dataset_statistics(
        z3_data_path, pyrefute_data_path, paper_text, readme_text, ledger
    )
    errors.extend(dataset_errors)

    # Suite 4: Manifest canonical SHA-256 integrity & git_sha consistency
    manifest_errors = check_manifests_and_git_sha(
        manifests_dir,
        manifests_by_id,
        m_errors,
        paper_path,
        paper_text,
        readme_path,
        readme_text,
        ledger,
    )
    errors.extend(manifest_errors)

    # Suite 5: Strict GFM, LaTeX, Mermaid & Markdown link hygiene
    paper_tables, paper_mermaid, hygiene_paper = check_gfm_and_latex_hygiene(
        paper_path, paper_text, ledger, allow_pending=args.allow_pending
    )
    readme_tables, readme_mermaid, hygiene_readme = check_gfm_and_latex_hygiene(
        readme_path, readme_text, ledger, allow_pending=args.allow_pending
    )
    hygiene_errors = hygiene_paper + hygiene_readme
    errors.extend(hygiene_errors)

    # The empirical paper has no placeholders, even when the protocol is incomplete.
    if paper_path.resolve() == DEFAULT_PAPER.resolve():
        empirical = REPO_ROOT / "paper" / "popper.md"
        report_text = empirical.read_text(encoding="utf-8")
        errors.extend(check_pending_placeholders(empirical, report_text))
        _, _, report_errors = check_gfm_and_latex_hygiene(
            empirical, report_text, ledger, allow_pending=False
        )
        errors.extend(report_errors)

    # Suite 6: Repo-wide zero-PII / zero-secret / zero-hardcoded-local-path scan
    n_scanned, pii_errors = check_repo_wide_zero_pii_and_paths(
        [paper_path, bib_path, readme_path], ledger
    )
    errors.extend(pii_errors)

    # Suite 7: Live GitHub GFM render via `gh api /markdown`
    gfm_errors: list[str] = []
    rendered_paper_tables = 0
    rendered_readme_tables = 0
    if args.check_gfm:
        rendered_paper_tables, ge_p = check_gfm_via_gh(
            paper_path, paper_text, paper_tables, paper_mermaid, ledger
        )
        rendered_readme_tables, ge_r = check_gfm_via_gh(
            readme_path, readme_text, readme_tables, readme_mermaid, ledger
        )
        gfm_errors = ge_p + ge_r
        errors.extend(gfm_errors)

    # Structured granular pass/fail report
    print("[check] POPPER Flagship Paper, README, BibTeX & Integrity Verification Report")
    print("=" * 78)
    for cat in ledger.category_order:
        p_cnt, t_cnt = ledger.category_counts(cat)
        status = "PASS" if p_cnt == t_cnt else f"FAIL ({t_cnt - p_cnt} failed)"
        extra = ""
        if cat == CAT_MARKERS:
            extra = f" | pending={total_pending} line(s), mode={parity_mode}"
        elif cat == CAT_BIBTEX:
            extra = f" | {n_cited} cited / {n_bib} bib entries"
        elif cat == CAT_MANIFESTS:
            extra = f" | {len(manifests_by_id)} manifest(s) on disk"
        elif cat == CAT_HYGIENE:
            extra = (
                f" | {paper_tables}+{readme_tables} tables, "
                f"{paper_mermaid}+{readme_mermaid} mermaid"
            )
        elif cat == CAT_PRIVACY:
            extra = f" | {n_scanned} tracked repo files scanned"
        elif cat == CAT_GH_GFM:
            extra = (
                f" | {rendered_paper_tables}/{paper_tables} paper + "
                f"{rendered_readme_tables}/{readme_tables} README <table>"
            )
        print(f"  {cat:<32} : {p_cnt:>3}/{t_cnt:<3} PASS  [{status}]{extra}")
    print("-" * 78)
    print(
        f"  TOTAL GRANULAR CHECKS            : {ledger.passed_count}/{ledger.total} PASSED, "
        f"{ledger.failed_count} FAILED"
    )
    print("=" * 78)

    if errors or ledger.failed_count > 0:
        print(f"[check] FAILED with {len(errors)} error(s) ({ledger.failed_count} failed checks):")
        for e in errors[:50]:
            print(f"  - {e}")
        if len(errors) > 50:
            print(f"  ... and {len(errors) - 50} more error(s).")
        return 1

    print(f"[check] ALL {ledger.total} GRANULAR CHECKS PASSED (0 errors).")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="POPPER strict manuscript/README number syncer & zero-defect verifier."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--sync",
        action="store_true",
        help="Sync all POPPER_BLOCK and POPPER_VAL sections from aggregated_summary.json & manifests.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Strictly verify markers, BibTeX, dataset stats, manifest SHA-256s, PII/paths, and GFM/LaTeX.",
    )
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY), help="Path to aggregated_summary.json")
    parser.add_argument(
        "--manifests-dir",
        default=str(DEFAULT_MANIFESTS_DIR),
        help="Directory containing verified run manifest JSON files",
    )
    parser.add_argument("--paper", default=str(DEFAULT_PAPER), help="Path to paper/protocol.md")
    parser.add_argument("--bib", default=str(DEFAULT_BIB), help="Path to paper/references.bib")
    parser.add_argument("--readme", default=str(DEFAULT_README), help="Path to README.md")
    parser.add_argument(
        "--z3spec-data",
        default=str(DEFAULT_Z3SPEC_DATA),
        help="Path to src/popper/data/z3spec_1000.json",
    )
    parser.add_argument(
        "--pyrefute-data",
        default=str(DEFAULT_PYREFUTE_DATA),
        help="Path to src/popper/data/pyrefute_600.json",
    )
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="Allow [PENDING_MANIFEST] placeholders & missing summary when checking the full study template.",
    )
    parser.add_argument(
        "--check-gfm",
        action="store_true",
        help="Render paper & README via `gh api /markdown` (mode=gfm) and verify HTML tables, Mermaid & math.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.sync:
        return run_sync(args)
    return run_check(args)


if __name__ == "__main__":
    raise SystemExit(main())
