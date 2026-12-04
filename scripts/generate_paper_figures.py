#!/usr/bin/env python3
"""Generate publication-grade POPPER figures strictly from committed JSON manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = REPO_ROOT / "results" / "manifests"
FIG_DIR = REPO_ROOT / "paper" / "figures"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _load_summary() -> dict[str, Any]:
    path = MANIFEST_DIR / "aggregated_summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run scripts/analyze_results.py first to build {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def fig1_asymmetric_inversion(agg: dict[str, Any]) -> None:
    """Figure 1: 2x2 Asymmetric Competence Inversion & Falsify-SFT Imitation Trap (Qwen2.5-Coder-1.5B)."""
    q15 = agg.get("qwen15b", {})
    if "base" not in q15:
        return
    base = q15["base"]
    arms = [
        ("forward_only", "Forward-Only\n(Dr.GRPO)", "#4C78A8"),
        ("falsify_only", "Falsify-Only\n(Dr.GRPO)", "#E45756"),
        ("exec_only", "Exec-Only\n(Joint S+P)", "#72B7B2"),
        ("popperian_dual", "Popperian-Dual\n(Syn+Ref)", "#54A24B"),
        ("syn_exec", "Syn+Exec\n(Control)", "#F58518"),
        ("nopo", "NOPO\n(2611.17287)", "#B279A2"),
        ("falsify_sft", "Falsify-SFT\n(Imitation)", "#9D755D"),
    ]
    present = [(k, lbl, col) for k, lbl, col in arms if k in q15]
    if not present:
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    metrics = [
        ("z3_id_pass1", "Z3Spec ID Synthesis Δ pass@1 (pp)", base["z3_id_pass1"]["mean"]),
        ("z3_ood_pass32", "Z3Spec OOD Synthesis Δ pass@32 (pp)", base["z3_ood_pass32"]["mean"]),
        ("z3_ref_narrow_pass1", "Narrow Boundary Falsification Δ pass@1 (pp)", base["z3_ref_narrow_pass1"]["mean"]),
    ]

    x = np.arange(len(present))
    for ax, (mkey, title, bval) in zip(axes, metrics):
        deltas = [(q15[k][mkey]["mean"] - bval) * 100.0 for k, _, _ in present]
        sds = [q15[k][mkey]["sd"] * 100.0 for k, _, _ in present]
        colors = [c for _, _, c in present]
        bars = ax.bar(x, deltas, yerr=sds, capsize=3, color=colors, edgecolor="#222222", linewidth=0.6)
        ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in present], rotation=28, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        for bar, val in zip(bars, deltas):
            va = "bottom" if val >= 0 else "top"
            offset = 0.6 if val >= 0 else -0.6
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + offset, f"{val:+.1f}", ha="center", va=va, fontsize=7.5)

    fig.suptitle("POPPER: Asymmetric Competence Inversion & Code Falsification Imitation Trap (Qwen2.5-Coder-1.5B Full-FT)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_asymmetric_inversion.png", bbox_inches="tight")
    plt.close(fig)


def fig2_nfl_trajectory_envelope(agg: dict[str, Any]) -> None:
    """Figure 2: P0-G5 (pass@1, pass@32) Trajectory Envelope across steps {0,20,40,50,75,100} & KL."""
    q15 = agg.get("qwen15b", {})
    arms = [
        ("forward_only", "Forward-Only (Dr.GRPO)", "#4C78A8", "o"),
        ("popperian_dual", "Popperian-Dual (Syn+Ref)", "#54A24B", "s"),
        ("nopo", "NOPO (arXiv:2611.17287)", "#B279A2", "^"),
        ("syn_exec", "Syn+Exec (Joint Control)", "#F58518", "D"),
    ]
    present = [(k, lbl, col, mk) for k, lbl, col, mk in arms if k in q15 and q15[k].get("trajectory_envelope")]
    if not present:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for k, lbl, col, mk in present:
        traj = q15[k]["trajectory_envelope"]
        p1 = [p["pass1_ood"] * 100.0 for p in traj]
        p32 = [p["pass32_ood"] * 100.0 for p in traj]
        kls = [p["kl"] for p in traj]
        steps = [p["step"] for p in traj]

        axes[0].plot(p1, p32, marker=mk, color=col, linewidth=2.0, markersize=6, label=lbl)
        for st, x0, y0 in zip(steps, p1, p32):
            if st in (0, 50, 100):
                axes[0].annotate(f"t={st}", (x0, y0), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=col)

        axes[1].plot(kls, p32, marker=mk, color=col, linewidth=2.0, markersize=6, label=lbl)
        for st, x0, y0 in zip(steps, kls, p32):
            if st in (50, 100):
                axes[1].annotate(f"t={st}", (x0, y0), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=col)

    axes[0].set_xlabel("Z3Spec OOD Synthesis pass@1 (%)")
    axes[0].set_ylabel("Z3Spec OOD Synthesis pass@32 (%)")
    axes[0].set_title("(a) Full Trajectory Envelope (steps 0–100)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best")

    axes[1].set_xlabel(r"Empirical Divergence $D_{\mathrm{KL}}(\pi_t \| \pi_0)$")
    axes[1].set_ylabel("Z3Spec OOD Synthesis pass@32 (%)")
    axes[1].set_title("(b) KL-Matched Frontier Comparison")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best")

    fig.suptitle("P0-G5 Control: Escaping the arXiv:2610.39295 Pass@k No-Free-Lunch Trajectory Envelope", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_nfl_trajectory_envelope.png", bbox_inches="tight")
    plt.close(fig)


def fig3_epsilon_phase_transition(agg: dict[str, Any]) -> None:
    """Figure 3: H3 Failure-Measure epsilon Phase Transition & Pass@k Crossover Curve."""
    q15 = agg.get("qwen15b", {})
    if "base" not in q15:
        return
    base = q15["base"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: epsilon sweep
    bands = [
        ("falsify_coarse", "Coarse\n[0.15, 0.40]", "#72B7B2"),
        ("falsify_only", "Narrow\n[0.005, 0.02]", "#E45756"),
        ("falsify_ultrathin", "Ultra-Thin\n(< 0.002)", "#BAB0AC"),
    ]
    bp = [(k, lbl, c) for k, lbl, c in bands if k in q15]
    if bp:
        x = np.arange(len(bp))
        d_id = [(q15[k]["z3_id_pass1"]["mean"] - base["z3_id_pass1"]["mean"]) * 100.0 for k, _, _ in bp]
        d_ood = [(q15[k]["z3_ood_pass32"]["mean"] - base["z3_ood_pass32"]["mean"]) * 100.0 for k, _, _ in bp]
        w = 0.35
        axes[0].bar(x - w / 2, d_id, width=w, color="#4C78A8", label="Z3Spec ID Δ pass@1")
        axes[0].bar(x + w / 2, d_ood, width=w, color="#54A24B", label="Z3Spec OOD Δ pass@32")
        axes[0].axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([lbl for _, lbl, _ in bp])
        axes[0].set_ylabel("Zero-Shot Synthesis Transfer vs Base (pp)")
        axes[0].set_title("(a) H3 Failure-Measure ε Phase Transition")
        axes[0].legend()
        axes[0].grid(axis="y", alpha=0.25)

    # Right: Pass@k curves k in {1, 4, 16, 32} on Z3Spec OOD
    ks = [1, 4, 16, 32]
    for arm_k, lbl, col, ls in (
        ("base", "Base π₀", "#333333", "--"),
        ("forward_only", "Forward-Only", "#4C78A8", "-"),
        ("falsify_only", "Falsify-Only", "#E45756", "-."),
        ("popperian_dual", "Popperian-Dual", "#54A24B", "-"),
        ("nopo", "NOPO", "#B279A2", ":"),
    ):
        if arm_k not in q15:
            continue
        diag = q15[arm_k].get("nfl_diagnostic_ood")
        if arm_k == "base":
            # Pull from any available arm's nfl_diagnostic_ood base_pass_at_k
            ref_d = next(
                (q15[a].get("nfl_diagnostic_ood") for a in ("forward_only", "popperian_dual", "falsify_only", "nopo") if a in q15 and q15[a].get("nfl_diagnostic_ood")),
                None,
            )
            if ref_d:
                ys = [ref_d["base_pass_at_k"][str(k)] * 100.0 for k in ks]
            else:
                continue
        elif diag:
            ys = [diag["policy_pass_at_k"][str(k)] * 100.0 for k in ks]
        else:
            continue
        axes[1].plot(ks, ys, marker="o", color=col, linestyle=ls, linewidth=2.0, label=lbl)

    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(ks)
    axes[1].set_xticklabels([str(k) for k in ks])
    axes[1].set_xlabel("Sampling Budget k")
    axes[1].set_ylabel("Z3Spec OOD pass@k (%)")
    axes[1].set_title("(b) Pass@k Scaling & Crossover (arXiv:2610.39295)")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_epsilon_and_passk.png", bbox_inches="tight")
    plt.close(fig)


def fig4_cross_family_and_ood(agg: dict[str, Any]) -> None:
    """Figure 4: Cross-Family (SmolLM3-3B), Scale (Qwen3-4B) & Public OOD Benchmarks."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3))

    # Left: Cross-family comparison (Qwen1.5B, SmolLM3-3B, Qwen3-4B) on Z3Spec OOD pass@32 delta
    families = [
        ("qwen15b", "Qwen2.5-Coder-1.5B\n(Full-FT)"),
        ("smollm3_3b", "SmolLM3-3B\n(/no_think LoRA)"),
        ("qwen3_4b", "Qwen3-4B\n(/no_think LoRA)"),
    ]
    f_present = [(fk, flbl) for fk, flbl in families if fk in agg and "base" in agg[fk]]
    if f_present:
        x = np.arange(len(f_present))
        w = 0.25
        for idx, (arm_k, arm_lbl, col) in enumerate(
            [
                ("forward_only", "Forward-Only", "#4C78A8"),
                ("falsify_only", "Falsify-Only", "#E45756"),
                ("popperian_dual", "Popperian-Dual", "#54A24B"),
            ]
        ):
            vals = []
            for fk, _ in f_present:
                if arm_k in agg[fk]:
                    vals.append((agg[fk][arm_k]["z3_ood_pass32"]["mean"] - agg[fk]["base"]["z3_ood_pass32"]["mean"]) * 100.0)
                else:
                    vals.append(0.0)
            axes[0].bar(x + (idx - 1) * w, vals, width=w, color=col, label=arm_lbl)
        axes[0].axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([flbl for _, flbl in f_present])
        axes[0].set_ylabel("Z3Spec OOD Δ pass@32 vs Base (pp)")
        axes[0].set_title("(a) Cross-Family & Scale Replication")
        axes[0].legend()
        axes[0].grid(axis="y", alpha=0.25)

    # Right: Public Zero-Shot OOD Transfer on primary 1.5B
    q15 = agg.get("qwen15b", {})
    if "base" in q15:
        b_pub = q15["base"].get("public_ood", {})
        benches = [
            ("humaneval_plus_p1", "HE+ p@1"),
            ("mbpp_plus_p1", "MBPP+ p@1"),
            ("cruxeval_i", "CRUX-I"),
            ("cruxeval_o", "CRUX-O"),
        ]
        bp = [(bk, bl) for bk, bl in benches if bk in b_pub]
        if bp:
            x = np.arange(len(bp))
            w = 0.22
            for idx, (arm_k, arm_lbl, col) in enumerate(
                [
                    ("forward_only", "Forward-Only", "#4C78A8"),
                    ("falsify_only", "Falsify-Only", "#E45756"),
                    ("popperian_dual", "Popperian-Dual", "#54A24B"),
                    ("syn_exec", "Syn+Exec", "#F58518"),
                ]
            ):
                if arm_k not in q15:
                    continue
                ap = q15[arm_k].get("public_ood", {})
                vals = [(ap.get(bk, {"mean": b_pub[bk]["mean"]})["mean"] - b_pub[bk]["mean"]) * 100.0 for bk, _ in bp]
                axes[1].bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=arm_lbl)
            axes[1].axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
            axes[1].set_xticks(x)
            axes[1].set_xticklabels([bl for _, bl in bp])
            axes[1].set_ylabel("Zero-Shot OOD Δ vs Base (pp)")
            axes[1].set_title("(b) Real-Python Public OOD Transfer (1.5B)")
            axes[1].legend()
            axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_cross_family_and_ood.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    agg = _load_summary()
    fig1_asymmetric_inversion(agg)
    fig2_nfl_trajectory_envelope(agg)
    fig3_epsilon_phase_transition(agg)
    fig4_cross_family_and_ood(agg)
    print(f"[figures] Generated figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
