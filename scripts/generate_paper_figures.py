#!/usr/bin/env python3
"""Generate publication-grade colorblind-safe Okabe-Ito POPPER figures (300 DPI PNG + vector SVG).

Produces 4 figures strictly from verified POPPER JSON manifests / aggregated summary:
1. `fig1_nfl_frontier.{png,svg}` — pass@k (k=1,4,16,32) curves on Z3Spec ID & OOD + 2610.39295 NFL trade-off panel
2. `fig2_kl_trajectory_envelope.{png,svg}` — P0-G5 empirical D_KL(pi_t || pi_0) vs pass@32 & pass@1 trajectory envelopes
3. `fig3_mechanistic_ablations.{png,svg}` — Failure-density bands, Joint T_exec control, Imitation Trap, Spurious-Reward
4. `fig4_cross_family_and_ood_transfer.{png,svg}` — Cross-family replication (Qwen1.5B, SmolLM3-3B, Qwen3-4B) & real-Python OOD transfer
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

MANIFEST_DIR = REPO_ROOT / "results" / "manifests"
DEFAULT_SUMMARY_JSON = MANIFEST_DIR / "aggregated_summary.json"
FIG_DIR = REPO_ROOT / "paper" / "figures"

# Colorblind-safe Okabe-Ito palette (exact specified hex codes)
OKABE_ITO = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "black": "#000000",
    "gray": "#999999",
}

ARM_STYLE: dict[str, dict[str, Any]] = {
    "base": {
        "label": "Base π₀",
        "short": "Base π₀",
        "color": OKABE_ITO["black"],
        "ls": "--",
        "marker": "X",
        "hatch": "",
        "zorder": 3,
    },
    "popperian_dual": {
        "label": "Popperian-Dual (Syn+Ref)",
        "short": "Dual",
        "color": OKABE_ITO["green"],
        "ls": "-",
        "marker": "s",
        "hatch": "",
        "zorder": 6,
    },
    "forward_only": {
        "label": "Forward-Only (Dr.GRPO)",
        "short": "Forward",
        "color": OKABE_ITO["blue"],
        "ls": "-",
        "marker": "o",
        "hatch": "//",
        "zorder": 5,
    },
    "falsify_only": {
        "label": "Falsify-Only (Narrow)",
        "short": "Falsify",
        "color": OKABE_ITO["vermilion"],
        "ls": "-.",
        "marker": "^",
        "hatch": "\\\\",
        "zorder": 5,
    },
    "nopo": {
        "label": "NOPO (2611.17287)",
        "short": "NOPO",
        "color": OKABE_ITO["purple"],
        "ls": ":",
        "marker": "D",
        "hatch": "..",
        "zorder": 4,
    },
    "syn_exec": {
        "label": "Syn+Exec (Joint Control)",
        "short": "Syn+Exec",
        "color": OKABE_ITO["orange"],
        "ls": "--",
        "marker": "v",
        "hatch": "xx",
        "zorder": 4,
    },
    "exec_only": {
        "label": "Exec-Only (Joint S+P)",
        "short": "Exec-Only",
        "color": OKABE_ITO["sky"],
        "ls": "-.",
        "marker": "P",
        "hatch": "++",
        "zorder": 4,
    },
    "falsify_sft": {
        "label": "Falsify-SFT (Imitation)",
        "short": "Falsify-SFT",
        "color": OKABE_ITO["gray"],
        "ls": ":",
        "marker": "h",
        "hatch": "--",
        "zorder": 3,
    },
    "spurious_reward": {
        "label": "Spurious-Reward",
        "short": "Spurious",
        "color": OKABE_ITO["gray"],
        "ls": "--",
        "marker": "*",
        "hatch": "oo",
        "zorder": 3,
    },
    "falsify_coarse": {
        "label": "Coarse [0.15, 0.40]",
        "short": "Coarse",
        "color": OKABE_ITO["sky"],
        "ls": "--",
        "marker": "d",
        "hatch": "//",
        "zorder": 4,
    },
    "falsify_ultrathin": {
        "label": "Ultra-Thin (<0.002)",
        "short": "Ultra-Thin",
        "color": OKABE_ITO["gray"],
        "ls": ":",
        "marker": "p",
        "hatch": "..",
        "zorder": 3,
    },
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.titlesize": 12.0,
        "figure.titleweight": "bold",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#333333",
        "grid.color": "#CCCCCC",
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.45,
    }
)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)
    return png_path, svg_path


def _load_summary(summary_json: Path, manifests_dir: Path) -> dict[str, Any]:
    if summary_json.is_file():
        return json.loads(summary_json.read_text(encoding="utf-8"))
    if manifests_dir.is_dir():
        try:
            import analyze_results

            manifests, v_cnt, sha_fails = analyze_results._load_manifests_with_audit(manifests_dir)
            if manifests:
                return analyze_results.analyze_manifests(
                    manifests, verified_manifests_count=v_cnt, sha256_failures=sha_fails
                )
        except Exception:
            pass
    return {
        "n_manifests": 0,
        "verified_manifests_count": 0,
        "sha256_failures": [],
        "qwen15b": {},
        "smollm3_3b": {},
        "qwen3_4b": {},
        "hypothesis_checks": {},
        "verdicts": {},
    }


def _render_pending_panel(ax: plt.Axes, title: str, detail: str) -> None:
    ax.set_title(title, pad=8)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    box = FancyBboxPatch(
        (0.08, 0.28),
        0.84,
        0.44,
        boxstyle="round,pad=0.04,rounding_size=0.04",
        facecolor="#F7F8FA",
        edgecolor="#CBD5E1",
        linewidth=1.1,
        linestyle="--",
    )
    ax.add_patch(box)
    ax.text(
        0.50,
        0.56,
        "Pending Verified Manifests",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color="#475569",
    )
    ax.text(
        0.50,
        0.41,
        detail,
        ha="center",
        va="center",
        fontsize=8.3,
        color="#64748B",
    )


def _pad_ylim(ax: plt.Axes, lo: float, hi: float, top_frac: float = 0.20, bot_frac: float = 0.16) -> None:
    span = max(hi - lo, 6.0)
    y_lo = lo - bot_frac * span
    y_hi = hi + top_frac * span
    if lo >= 0.0 and y_lo < 0.0:
        y_lo = min(0.0, -0.04 * span)
    ax.set_ylim(y_lo, y_hi)


def _annotate_bars(
    ax: plt.Axes,
    bars: Any,
    vals: Sequence[float],
    errs: Sequence[float],
    *,
    fmt: str = "{:+.1f}",
    fontsize: float = 7.6,
    use_bbox: bool = False,
) -> tuple[float, float]:
    """Place crisp value annotations outside bar + errorbar tips and return `(min_y, max_y)`."""
    if not vals:
        return 0.0, 1.0
    hi_vals = [v + abs(e) if v >= 0 else max(0.0, v) for v, e in zip(vals, errs)]
    lo_vals = [v - abs(e) if v < 0 else min(0.0, v) for v, e in zip(vals, errs)]
    max_y = max(hi_vals, default=1.0)
    min_y = min(lo_vals, default=0.0)
    span = max(max_y - min_y, 6.0)
    pad = 0.028 * span
    bbox_kw = (
        {"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.80}
        if use_bbox
        else None
    )
    for bar, v, e in zip(bars, vals, errs):
        cx = bar.get_x() + bar.get_width() / 2.0
        if v >= 0.0:
            y_pos = v + abs(e) + pad
            va = "bottom"
        else:
            y_pos = v - abs(e) - pad
            va = "top"
        ax.text(
            cx,
            y_pos,
            fmt.format(v),
            ha="center",
            va=va,
            fontsize=fontsize,
            color="#111111",
            fontweight="normal",
            bbox=bbox_kw,
            zorder=7,
        )
    return min_y, max_y


def _annotate_grouped_bars(
    ax: plt.Axes,
    groups: Sequence[tuple[Any, Sequence[float], Sequence[float]]],
    *,
    fmt: str = "{:+.1f}",
    fontsize: float = 7.3,
    use_bbox: bool = True,
) -> tuple[float, float]:
    """Annotate grouped bars with collision-aware vertical staggering for adjacent bars."""
    all_hi: list[float] = []
    all_lo: list[float] = []
    for _, vals, errs in groups:
        for v, e in zip(vals, errs):
            all_hi.append(v + abs(e) if v >= 0 else max(0.0, v))
            all_lo.append(v - abs(e) if v < 0 else min(0.0, v))
    max_y = max(all_hi, default=1.0)
    min_y = min(all_lo, default=0.0)
    span = max(max_y - min_y, 6.0)
    pad = 0.028 * span
    stagger = 0.056 * span
    bbox_kw = (
        {"boxstyle": "round,pad=0.07", "facecolor": "white", "edgecolor": "none", "alpha": 0.80}
        if use_bbox
        else None
    )

    n_cats = len(groups[0][1]) if groups else 0
    for ci in range(n_cats):
        prev_pos_y: float | None = None
        prev_neg_y: float | None = None
        for bars, vals, errs in groups:
            bar = bars[ci]
            v = vals[ci]
            e = errs[ci]
            cx = bar.get_x() + bar.get_width() / 2.0
            if v >= 0.0:
                y_pos = v + abs(e) + pad
                if prev_pos_y is not None and abs(y_pos - prev_pos_y) < stagger:
                    y_pos = prev_pos_y + stagger
                prev_pos_y = y_pos
                max_y = max(max_y, y_pos)
                va = "bottom"
            else:
                y_pos = v - abs(e) - pad
                if prev_neg_y is not None and abs(y_pos - prev_neg_y) < stagger:
                    y_pos = prev_neg_y - stagger
                prev_neg_y = y_pos
                min_y = min(min_y, y_pos)
                va = "top"
            ax.text(
                cx,
                y_pos,
                fmt.format(v),
                ha="center",
                va=va,
                fontsize=fontsize,
                color="#111111",
                fontweight="normal",
                bbox=bbox_kw,
                zorder=7,
            )
    return min_y, max_y


def _delta_and_ci_half(arm_data: dict[str, Any], base_data: dict[str, Any], metric_key: str) -> tuple[float, float]:
    """Return `(delta_pp, err_pp)` using paired bootstrap 95% CI half-width if available, else multi-seed SD."""
    bs = (arm_data.get("vs_base_bootstrap") or {}).get(metric_key)
    if bs and "diff" in bs and "ci_low" in bs and "ci_high" in bs:
        diff_pp = float(bs["diff"]) * 100.0
        half_ci = 0.5 * (float(bs["ci_high"]) - float(bs["ci_low"])) * 100.0
        return diff_pp, max(0.0, half_ci)
    a_m = arm_data.get(metric_key)
    b_m = base_data.get(metric_key)
    if a_m and b_m:
        diff_pp = (float(a_m["mean"]) - float(b_m["mean"])) * 100.0
        sd_pp = float(a_m.get("sd", 0.0)) * 100.0
        return diff_pp, max(0.0, sd_pp)
    return 0.0, 0.0


def _spread_1d_positions(
    ys: Sequence[float],
    min_gap: float,
    lo_bound: float,
    hi_bound: float,
) -> list[float]:
    """Symmetrically spread sorted 1D label y-positions to satisfy `min_gap` inside `[lo_bound, hi_bound]`."""
    n = len(ys)
    if n == 0:
        return []
    pos = [float(y) for y in ys]
    # Enforce pairwise spacing via symmetric relaxation so labels stay near their true centroid
    for _ in range(40):
        changed = False
        for i in range(n - 1):
            gap = pos[i + 1] - pos[i]
            if gap < min_gap:
                shift = 0.5 * (min_gap - gap)
                pos[i] -= shift
                pos[i + 1] += shift
                changed = True
        # Project gently back into [lo_bound, hi_bound]
        if pos[0] < lo_bound:
            pos[0] = lo_bound
        for i in range(1, n):
            if pos[i] < pos[i - 1] + min_gap:
                pos[i] = pos[i - 1] + min_gap
        if pos[-1] > hi_bound:
            pos[-1] = hi_bound
            for i in range(n - 2, -1, -1):
                if pos[i] > pos[i + 1] - min_gap:
                    pos[i] = pos[i + 1] - min_gap
        if not changed:
            break
    return pos


def _place_staggered_scatter_labels(
    ax: plt.Axes,
    items: list[tuple[float, float, str, str]],
    *,
    x_span: float,
    y_span: float,
    fontsize: float = 7.6,
    side_mode: str = "auto",
    x_right_col: float | None = None,
    min_dy_frac: float = 0.088,
) -> None:
    """Place scatter/endpoint labels without overlapping using symmetric vertical repulsion."""
    if not items:
        return
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    x_mid = 0.5 * (x_lo + x_hi)
    min_dy = min_dy_frac * y_span
    pad_lo = y_lo + 0.055 * y_span
    pad_hi = y_hi - 0.055 * y_span

    left_grp: list[tuple[float, float, str, str]] = []
    right_grp: list[tuple[float, float, str, str]] = []
    for item in items:
        x0, y0, _, _ = item
        if side_mode == "right":
            right_grp.append(item)
        elif side_mode == "left":
            left_grp.append(item)
        else:
            # In auto mode (e.g. NFL quadrant plot), put negative-x points on the left when room exists,
            # and points far on the right on the left, keeping positive clusters cleanly on the right.
            if x0 < 0.0 and (x0 - x_lo) > 0.22 * x_span:
                left_grp.append(item)
            elif x0 > x_mid + 0.24 * x_span:
                left_grp.append(item)
            else:
                right_grp.append(item)

    for side, grp in (("left", left_grp), ("right", right_grp)):
        if not grp:
            continue
        ordered = sorted(grp, key=lambda t: (t[1], t[0]))
        spread_ys = _spread_1d_positions([t[1] for t in ordered], min_dy, pad_lo, pad_hi)
        for (x0, y0, txt, col), yt in zip(ordered, spread_ys):
            if side == "left":
                xt = x0 - 0.055 * x_span
                ha = "right"
            else:
                if x_right_col is not None:
                    xt = max(x_right_col, x0 + 0.035 * x_span)
                else:
                    xt = x0 + 0.060 * x_span
                ha = "left"
            needs_arrow = (abs(yt - y0) > 0.018 * y_span) or (abs(xt - x0) > 0.075 * x_span)
            ax.annotate(
                txt,
                xy=(x0, y0),
                xytext=(xt, yt),
                ha=ha,
                va="center",
                fontsize=fontsize,
                fontweight="bold",
                color=col,
                arrowprops={"arrowstyle": "-", "color": col, "lw": 0.8, "alpha": 0.65, "shrinkA": 2, "shrinkB": 4}
                if needs_arrow
                else None,
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
                zorder=8,
            )


# ---------------------------------------------------------------------------
# Figure 1: NFL Frontier (ID & OOD pass@k curves + 2610.39295 Trade-off Inset)
# ---------------------------------------------------------------------------


def fig1_nfl_frontier(agg: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Figure 1: Z3Spec ID & OOD pass@k (k=1,4,16,32) curves + 2610.39295 NFL trade-off panel."""
    q15 = agg.get("qwen15b", {})
    ks = [1, 4, 16, 32]
    curve_arms = ("base", "forward_only", "falsify_only", "popperian_dual", "nopo", "syn_exec")

    fig = plt.figure(figsize=(15.0, 5.0))
    gs = GridSpec(1, 3, width_ratios=[1.10, 1.10, 1.16], wspace=0.28, figure=fig)
    ax_id = fig.add_subplot(gs[0, 0])
    ax_ood = fig.add_subplot(gs[0, 1])
    ax_nfl = fig.add_subplot(gs[0, 2])

    legend_handles: dict[str, Any] = {}

    for ax, split_lbl, prefix in (
        (ax_id, "(a) Z3Spec-1000 ID Synthesis pass@k", "z3_id"),
        (ax_ood, "(b) Z3Spec-1000 OOD Synthesis pass@k", "z3_ood"),
    ):
        plotted = 0
        all_y: list[float] = []
        for arm_k in curve_arms:
            if arm_k not in q15:
                continue
            a = q15[arm_k]
            ys: list[float] = []
            sds: list[float] = []
            valid_ks: list[int] = []
            for k in ks:
                m = a.get(f"{prefix}_pass{k}")
                if m and "mean" in m:
                    valid_ks.append(k)
                    ys.append(float(m["mean"]) * 100.0)
                    sds.append(float(m.get("sd", 0.0)) * 100.0)
            if not valid_ks:
                continue
            plotted += 1
            st = ARM_STYLE[arm_k]
            y_arr = np.asarray(ys, dtype=np.float64)
            sd_arr = np.asarray(sds, dtype=np.float64)
            all_y.extend((y_arr - sd_arr).tolist() + (y_arr + sd_arr).tolist())
            line = ax.plot(
                valid_ks,
                y_arr,
                color=st["color"],
                linestyle=st["ls"],
                marker=st["marker"],
                linewidth=2.2 if arm_k in ("popperian_dual", "forward_only") else 1.8,
                markersize=6.4,
                markeredgecolor="white",
                markeredgewidth=0.6,
                label=st["label"],
                zorder=st["zorder"],
            )[0]
            if np.any(sd_arr > 0.0):
                ax.fill_between(
                    valid_ks,
                    np.clip(y_arr - sd_arr, 0.0, 100.0),
                    np.clip(y_arr + sd_arr, 0.0, 100.0),
                    color=st["color"],
                    alpha=0.13,
                    linewidth=0.0,
                    zorder=st["zorder"] - 1,
                )
            if arm_k not in legend_handles:
                legend_handles[arm_k] = line

        if plotted == 0:
            _render_pending_panel(ax, split_lbl, "Run Qwen2.5-Coder-1.5B base & Block-1 arms")
        else:
            ax.set_xscale("log", base=2)
            ax.set_xticks(ks)
            ax.set_xticklabels([str(k) for k in ks])
            ax.set_xlim(0.85, 38.0)
            lo_y = max(0.0, min(all_y) - 5.0)
            hi_y = min(100.0, max(all_y) + 6.0)
            ax.set_ylim(lo_y, hi_y)
            ax.set_xlabel("Sampling Budget k")
            ax.set_ylabel("Unbiased pass@k (%)")
            ax.set_title(split_lbl, pad=8)
            ax.grid(True, which="major")

    # Panel (c): arXiv:2610.39295 NFL Trade-Off Inset Panel (Delta_p1 vs Delta_p32, OOD)
    nfl_arms = ("forward_only", "falsify_only", "popperian_dual", "nopo", "syn_exec", "exec_only", "falsify_sft")
    nfl_points: list[tuple[str, float, float, float, float, float | None]] = []
    if "base" in q15:
        base = q15["base"]
        for arm_k in nfl_arms:
            if arm_k not in q15:
                continue
            a = q15[arm_k]
            diag = a.get("nfl_diagnostic_ood") or {}
            if "Delta_p1" in diag and "Delta_p32" in diag:
                dp1 = float(diag["Delta_p1"]) * 100.0
                dp32 = float(diag["Delta_p32"]) * 100.0
                _, ep1 = _delta_and_ci_half(a, base, "z3_ood_pass1")
                _, ep32 = _delta_and_ci_half(a, base, "z3_ood_pass32")
                r_nfl = diag.get("R_NFL")
            elif "z3_ood_pass1" in a and "z3_ood_pass32" in a:
                dp1, ep1 = _delta_and_ci_half(a, base, "z3_ood_pass1")
                dp32, ep32 = _delta_and_ci_half(a, base, "z3_ood_pass32")
                r_nfl = (-dp32 / dp1) if dp1 > 1e-4 else None
            else:
                continue
            nfl_points.append((arm_k, dp1, dp32, ep1, ep32, float(r_nfl) if r_nfl is not None else None))

    if not nfl_points:
        _render_pending_panel(ax_nfl, "(c) 2610.39295 NFL Trade-Off (OOD)", "Awaiting base + RL manifests")
    else:
        xs = [p[1] for p in nfl_points]
        ys = [p[2] for p in nfl_points]
        ex = [p[3] for p in nfl_points]
        ey = [p[4] for p in nfl_points]
        x_lo = min(min(x - e for x, e in zip(xs, ex)), -5.5) - 6.5
        x_hi = max(max(x + e for x, e in zip(xs, ex)), 8.0) + 18.5
        y_lo = min(min(y - e for y, e in zip(ys, ey)), -6.0) - 6.5
        y_hi = max(max(y + e for y, e in zip(ys, ey)), 8.0) + 7.5
        ax_nfl.set_xlim(x_lo, x_hi)
        ax_nfl.set_ylim(y_lo, y_hi)

        # Subtle quadrant shading
        ax_nfl.axvspan(0.0, x_hi, ymin=(0.0 - y_lo) / (y_hi - y_lo), ymax=1.0, color=OKABE_ITO["green"], alpha=0.06, zorder=0)
        ax_nfl.axvspan(0.0, x_hi, ymin=0.0, ymax=(0.0 - y_lo) / (y_hi - y_lo), color=OKABE_ITO["vermilion"], alpha=0.05, zorder=0)
        ax_nfl.axhline(0.0, color="#444444", linestyle="--", linewidth=0.9, zorder=1)
        ax_nfl.axvline(0.0, color="#444444", linestyle="--", linewidth=0.9, zorder=1)

        # Frame panel (c) lightly as an analytical inset box
        for sp in ("top", "right"):
            ax_nfl.spines[sp].set_visible(True)
            ax_nfl.spines[sp].set_color("#CBD5E1")
            ax_nfl.spines[sp].set_linewidth(0.9)

        label_items: list[tuple[float, float, str, str]] = []
        for arm_k, dp1, dp32, ep1, ep32, r_nfl in nfl_points:
            st = ARM_STYLE[arm_k]
            ax_nfl.errorbar(
                dp1,
                dp32,
                xerr=ep1 if ep1 > 0 else None,
                yerr=ep32 if ep32 > 0 else None,
                fmt=st["marker"],
                color=st["color"],
                markersize=7.6,
                markeredgecolor="white",
                markeredgewidth=0.7,
                elinewidth=1.1,
                capsize=2.5,
                zorder=st["zorder"],
            )
            lbl_txt = st["short"] if r_nfl is None else f"{st['short']} (R={r_nfl:+.2f})"
            label_items.append((dp1, dp32, lbl_txt, st["color"]))

        # Align positive-x scatter labels in a clean right-hand column outside the vertical errorbar cluster
        right_col_x = max(xs) + 0.14 * (x_hi - x_lo)
        _place_staggered_scatter_labels(
            ax_nfl,
            label_items,
            x_span=(x_hi - x_lo),
            y_span=(y_hi - y_lo),
            fontsize=7.3,
            side_mode="auto",
            x_right_col=right_col_x,
            min_dy_frac=0.088,
        )
        ax_nfl.text(
            x_hi - 0.03 * (x_hi - x_lo),
            y_hi - 0.04 * (y_hi - y_lo),
            "NFL Escape\n(Δp@1>0, Δp@32>0)",
            ha="right",
            va="top",
            fontsize=7.3,
            color=OKABE_ITO["green"],
            fontweight="bold",
            alpha=0.9,
        )
        ax_nfl.text(
            x_hi - 0.03 * (x_hi - x_lo),
            y_lo + 0.04 * (y_hi - y_lo),
            "NFL Price\n(Δp@1>0, Δp@32<0)",
            ha="right",
            va="bottom",
            fontsize=7.3,
            color=OKABE_ITO["vermilion"],
            fontweight="bold",
            alpha=0.9,
        )
        ax_nfl.set_xlabel("OOD Δ pass@1 vs. Base π₀ (pp)")
        ax_nfl.set_ylabel("OOD Δ pass@32 vs. Base π₀ (pp)")
        ax_nfl.set_title("(c) 2610.39295 NFL Trade-Off (OOD)", pad=8)
        ax_nfl.grid(True)

    if legend_handles:
        ordered_keys = [k for k in curve_arms if k in legend_handles]
        fig.legend(
            [legend_handles[k] for k in ordered_keys],
            [ARM_STYLE[k]["label"] for k in ordered_keys],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=min(len(ordered_keys), 6),
            frameon=False,
            columnspacing=1.2,
            handlelength=2.2,
        )

    fig.suptitle(
        "POPPER Pass@k Scaling & arXiv:2610.39295 No-Free-Lunch Frontier (Qwen2.5-Coder-1.5B Full-FT)",
        y=1.06,
    )
    fig.subplots_adjust(top=0.82)
    return _save_fig(fig, out_dir, "fig1_nfl_frontier")


# ---------------------------------------------------------------------------
# Figure 2: P0-G5 KL-vs-pass@32, KL-vs-pass@1 & (pass@1, pass@32) Envelopes
# ---------------------------------------------------------------------------


def fig2_kl_trajectory_envelope(agg: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Figure 2: P0-G5 empirical D_KL(pi_t || pi_0) vs pass@32 & pass@1 trajectory envelopes."""
    q15 = agg.get("qwen15b", {})
    arms = ("forward_only", "nopo", "syn_exec", "falsify_only", "popperian_dual")
    present = [
        arm_k
        for arm_k in arms
        if arm_k in q15 and len(q15[arm_k].get("trajectory_envelope") or []) >= 2
    ]

    fig = plt.figure(figsize=(15.4, 5.0))
    gs = GridSpec(1, 3, width_ratios=[1.08, 1.05, 1.15], wspace=0.28, figure=fig)
    ax_kl32 = fig.add_subplot(gs[0, 0])
    ax_kl1 = fig.add_subplot(gs[0, 1])
    ax_env = fig.add_subplot(gs[0, 2])

    if not present:
        _render_pending_panel(ax_kl32, "(a) KL Budget vs. OOD pass@32", "Awaiting trajectory checkpoints")
        _render_pending_panel(ax_kl1, "(b) KL Budget vs. OOD pass@1", "Awaiting trajectory checkpoints")
        _render_pending_panel(ax_env, "(c) P0-G5 (pass@1, pass@32) Envelope", "Awaiting trajectory checkpoints")
        fig.suptitle(
            "P0-G5 Control: Empirical KL Divergence vs. Pass@k Trajectory Envelopes (Qwen2.5-Coder-1.5B)",
            y=1.02,
        )
        return _save_fig(fig, out_dir, "fig2_kl_trajectory_envelope")

    handles: list[Any] = []
    labels: list[str] = []

    end_kl32: list[tuple[float, float, str, str]] = []
    end_kl1: list[tuple[float, float, str, str]] = []
    end_env: list[tuple[float, float, str, str]] = []
    all_kl: list[float] = []
    all_p1: list[float] = []
    all_p32: list[float] = []

    for arm_k in present:
        st = ARM_STYLE[arm_k]
        traj = sorted(q15[arm_k]["trajectory_envelope"], key=lambda d: int(d["step"]))
        steps = [int(p["step"]) for p in traj]
        kls = np.asarray([float(p["kl"]) for p in traj], dtype=np.float64)
        p1 = np.asarray([float(p["pass1_ood"]) * 100.0 for p in traj], dtype=np.float64)
        p32 = np.asarray([float(p["pass32_ood"]) * 100.0 for p in traj], dtype=np.float64)
        p1_sd = np.asarray([float(p.get("pass1_ood_sd", 0.0)) * 100.0 for p in traj], dtype=np.float64)
        p32_sd = np.asarray([float(p.get("pass32_ood_sd", 0.0)) * 100.0 for p in traj], dtype=np.float64)

        all_kl.extend(kls.tolist())
        all_p1.extend((p1 - p1_sd).tolist() + (p1 + p1_sd).tolist())
        all_p32.extend((p32 - p32_sd).tolist() + (p32 + p32_sd).tolist())

        lw = 2.3 if arm_k in ("popperian_dual", "forward_only") else 1.85

        # (a) KL vs pass@32
        ln = ax_kl32.plot(
            kls,
            p32,
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            linewidth=lw,
            markersize=5.8,
            markeredgecolor="white",
            markeredgewidth=0.5,
            label=st["label"],
            zorder=st["zorder"],
        )[0]
        if np.any(p32_sd > 0.0):
            ax_kl32.fill_between(
                kls,
                np.clip(p32 - p32_sd, 0.0, 100.0),
                np.clip(p32 + p32_sd, 0.0, 100.0),
                color=st["color"],
                alpha=0.13,
                linewidth=0.0,
                zorder=st["zorder"] - 1,
            )
        handles.append(ln)
        labels.append(st["label"])
        end_kl32.append((float(kls[-1]), float(p32[-1]), f"{st['short']} (t={steps[-1]})", st["color"]))

        # (b) KL vs pass@1
        ax_kl1.plot(
            kls,
            p1,
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            linewidth=lw,
            markersize=5.8,
            markeredgecolor="white",
            markeredgewidth=0.5,
            zorder=st["zorder"],
        )
        if np.any(p1_sd > 0.0):
            ax_kl1.fill_between(
                kls,
                np.clip(p1 - p1_sd, 0.0, 100.0),
                np.clip(p1 + p1_sd, 0.0, 100.0),
                color=st["color"],
                alpha=0.13,
                linewidth=0.0,
                zorder=st["zorder"] - 1,
            )
        end_kl1.append((float(kls[-1]), float(p1[-1]), f"{st['short']}", st["color"]))

        # (c) (pass@1, pass@32) Trajectory Envelope
        ax_env.plot(
            p1,
            p32,
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            linewidth=lw,
            markersize=5.8,
            markeredgecolor="white",
            markeredgewidth=0.5,
            zorder=st["zorder"],
        )
        if p1_sd[-1] > 0.0 or p32_sd[-1] > 0.0:
            ax_env.errorbar(
                p1[-1],
                p32[-1],
                xerr=p1_sd[-1] if p1_sd[-1] > 0 else None,
                yerr=p32_sd[-1] if p32_sd[-1] > 0 else None,
                fmt="none",
                ecolor=st["color"],
                elinewidth=1.1,
                capsize=2.5,
                alpha=0.8,
                zorder=st["zorder"],
            )
        # Shade dominated region under forward_only trajectory
        if arm_k == "forward_only":
            order = np.argsort(p1)
            ax_env.fill_between(
                p1[order],
                max(0.0, min(all_p32) - 8.0),
                p32[order],
                color=OKABE_ITO["blue"],
                alpha=0.07,
                linewidth=0.0,
                zorder=1,
            )
        end_env.append((float(p1[-1]), float(p32[-1]), f"{st['short']} (t={steps[-1]})", st["color"]))

    # Mark step-0 base origin cleanly in panel (c)
    t0_traj = q15[present[0]]["trajectory_envelope"][0]
    b_p1_origin: float | None = None
    b_p32_origin: float | None = None
    if int(t0_traj["step"]) == 0:
        b_p1_origin = float(t0_traj["pass1_ood"]) * 100.0
        b_p32_origin = float(t0_traj["pass32_ood"]) * 100.0
        ax_env.scatter([b_p1_origin], [b_p32_origin], marker="X", s=68, color=OKABE_ITO["black"], zorder=7)

    max_kl = max(all_kl, default=0.15)
    kl_hi = max(max_kl * 1.56, 0.10)
    kl_col = max_kl + 0.055 * kl_hi
    p32_span_raw = max(max(all_p32) - min(all_p32), 8.0)
    p32_lo = max(0.0, min(all_p32) - 0.22 * p32_span_raw)
    p32_hi = min(100.0, max(all_p32) + 0.24 * p32_span_raw)
    p1_span_raw = max(max(all_p1) - min(all_p1), 4.0)
    p1_lo = max(0.0, min(all_p1) - 0.18 * p1_span_raw)
    p1_hi = min(100.0, max(all_p1) + 0.26 * p1_span_raw)

    ax_kl32.set_xlim(-0.005, kl_hi)
    ax_kl32.set_ylim(p32_lo, p32_hi)
    _place_staggered_scatter_labels(
        ax_kl32,
        end_kl32,
        x_span=kl_hi,
        y_span=(p32_hi - p32_lo),
        fontsize=7.3,
        side_mode="right",
        x_right_col=kl_col,
        min_dy_frac=0.092,
    )
    ax_kl32.set_xlabel(r"Empirical Divergence $D_{\mathrm{KL}}(\pi_t \| \pi_0)$")
    ax_kl32.set_ylabel("Z3Spec OOD pass@32 (%)")
    ax_kl32.set_title("(a) KL Divergence vs. OOD pass@32", pad=8)
    ax_kl32.grid(True)

    kl_hi_p1 = max(max_kl * 1.44, 0.10)
    kl_col_p1 = max_kl + 0.055 * kl_hi_p1
    ax_kl1.set_xlim(-0.005, kl_hi_p1)
    ax_kl1.set_ylim(p1_lo, p1_hi)
    _place_staggered_scatter_labels(
        ax_kl1,
        end_kl1,
        x_span=kl_hi_p1,
        y_span=(p1_hi - p1_lo),
        fontsize=7.3,
        side_mode="right",
        x_right_col=kl_col_p1,
        min_dy_frac=0.090,
    )
    ax_kl1.set_xlabel(r"Empirical Divergence $D_{\mathrm{KL}}(\pi_t \| \pi_0)$")
    ax_kl1.set_ylabel("Z3Spec OOD pass@1 (%)")
    ax_kl1.set_title("(b) KL Divergence vs. OOD pass@1", pad=8)
    ax_kl1.grid(True)

    max_p1_end = max((pt[0] for pt in end_env), default=max(all_p1))
    p1_env_lo = max(0.0, min(all_p1) - 0.18 * p1_span_raw)
    p1_env_hi = min(100.0, max_p1_end + 0.72 * p1_span_raw)
    env_col_x = max_p1_end + 0.08 * (p1_env_hi - p1_env_lo)
    ax_env.set_xlim(p1_env_lo, p1_env_hi)
    ax_env.set_ylim(p32_lo, p32_hi)
    if b_p1_origin is not None and b_p32_origin is not None:
        # Place Base pi_0 label cleanly inside the plot bounds below-right of the step-0 marker
        bx_txt = b_p1_origin + 0.04 * (p1_env_hi - p1_env_lo)
        by_txt = b_p32_origin - 0.15 * (p32_hi - p32_lo)
        ax_env.annotate(
            "Base π₀ (t=0)",
            xy=(b_p1_origin, b_p32_origin),
            xytext=(bx_txt, by_txt),
            ha="left",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color=OKABE_ITO["black"],
            arrowprops={"arrowstyle": "-", "color": OKABE_ITO["black"], "lw": 0.8, "alpha": 0.75, "shrinkB": 4},
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
            zorder=8,
        )
    _place_staggered_scatter_labels(
        ax_env,
        end_env,
        x_span=(p1_env_hi - p1_env_lo),
        y_span=(p32_hi - p32_lo),
        fontsize=7.3,
        side_mode="right",
        x_right_col=env_col_x,
        min_dy_frac=0.092,
    )
    ax_env.set_xlabel("Z3Spec OOD pass@1 (%)")
    ax_env.set_ylabel("Z3Spec OOD pass@32 (%)")
    ax_env.set_title("(c) P0-G5 (pass@1, pass@32) Trajectory Envelope", pad=8)
    ax_env.grid(True)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=min(len(handles), 5),
        frameon=False,
        columnspacing=1.2,
        handlelength=2.2,
    )
    fig.suptitle(
        "P0-G5 Control: Escaping the Single-Orientation KL-vs-Pass@k Trajectory Envelope (Qwen2.5-Coder-1.5B)",
        y=1.06,
    )
    fig.subplots_adjust(top=0.82)
    return _save_fig(fig, out_dir, "fig2_kl_trajectory_envelope")


# ---------------------------------------------------------------------------
# Figure 3: Mechanistic Decomposition (2x2 Grid)
# ---------------------------------------------------------------------------


def fig3_mechanistic_ablations(agg: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Figure 3: H3 failure-density bands, Joint T_exec control, H4 Imitation Trap, KC5 Spurious control."""
    q15 = agg.get("qwen15b", {})
    base = q15.get("base")

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))
    ax_eps, ax_exec = axes[0, 0], axes[0, 1]
    ax_sft, ax_spur = axes[1, 0], axes[1, 1]

    # Colors/hatches for metrics within grouped bar panels
    m_colors = {
        "id_p1": (OKABE_ITO["blue"], "//", "Z3Spec ID Δ pass@1"),
        "ood_p32": (OKABE_ITO["green"], "", "Z3Spec OOD Δ pass@32"),
        "ood_p1": (OKABE_ITO["sky"], "\\\\", "Z3Spec OOD Δ pass@1"),
        "ref_p1": (OKABE_ITO["vermilion"], "..", "Narrow Ref Δ pass@1"),
        "exec_acc": (OKABE_ITO["orange"], "xx", r"Joint $T_{\mathrm{exec}}$ Δ acc"),
    }

    # --- (a) H3 Failure-Density Bands ---
    eps_arms = [
        ("falsify_coarse", "Coarse\n[0.15, 0.40]"),
        ("falsify_only", "Narrow\n[0.005, 0.02]"),
        ("falsify_ultrathin", "Ultra-Thin\n(< 0.002)"),
    ]
    eps_present = [(k, lbl) for k, lbl in eps_arms if k in q15]
    if base is None or not eps_present:
        _render_pending_panel(ax_eps, "(a) H3 Failure-Density ε Phase Transition", "Awaiting coarse / narrow / ultra-thin arms")
    else:
        x = np.arange(len(eps_present))
        w = 0.34
        id_d, id_e = zip(*[_delta_and_ci_half(q15[k], base, "z3_id_pass1") for k, _ in eps_present])
        ood_d, ood_e = zip(*[_delta_and_ci_half(q15[k], base, "z3_ood_pass32") for k, _ in eps_present])

        b1 = ax_eps.bar(
            x - w / 2, id_d, width=w, yerr=id_e, capsize=3,
            color=m_colors["id_p1"][0], hatch=m_colors["id_p1"][1], edgecolor="#222222", linewidth=0.7,
            label=m_colors["id_p1"][2], error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
        )
        b2 = ax_eps.bar(
            x + w / 2, ood_d, width=w, yerr=ood_e, capsize=3,
            color=m_colors["ood_p32"][0], hatch=m_colors["ood_p32"][1], edgecolor="#222222", linewidth=0.7,
            label=m_colors["ood_p32"][2], error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
        )
        lo1, hi1 = _annotate_grouped_bars(ax_eps, [(b1, id_d, id_e), (b2, ood_d, ood_e)], fontsize=7.6)
        _pad_ylim(ax_eps, min(lo1, 0.0), max(hi1, 2.0), top_frac=0.34, bot_frac=0.18)
        ax_eps.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        ax_eps.set_xticks(x)
        ax_eps.set_xticklabels([lbl for _, lbl in eps_present])
        ax_eps.set_ylabel("Zero-Shot Synthesis Transfer vs. Base π₀ (pp)")
        ax_eps.set_title("(a) H3 Failure-Density ε Phase Transition", pad=8)
        ax_eps.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0", ncol=2, fontsize=8.0)
        ax_eps.grid(axis="y")

    # --- (b) P1-G5 Causal Control: Falsification vs. Joint T_exec ---
    exec_arms = [
        ("falsify_only", "Falsify-Only\n(Inverse)"),
        ("exec_only", "Exec-Only\n(Joint S+P)"),
        ("popperian_dual", "Popperian-Dual\n(Syn+Ref)"),
        ("syn_exec", "Syn+Exec\n(Syn+Joint)"),
    ]
    ex_present = [(k, lbl) for k, lbl in exec_arms if k in q15]
    if base is None or not ex_present:
        _render_pending_panel(ax_exec, r"(b) P1-G5 Causal Control (Falsify vs. Joint $T_{\mathrm{exec}}$)", "Awaiting falsify / exec_only / dual / syn_exec")
    else:
        has_exec_delta = ("joint_exec_acc" in base) and any("joint_exec_acc" in q15[k] for k, _ in ex_present)
        metrics_b = [("z3_id_pass1", "id_p1"), ("z3_ood_pass32", "ood_p32")]
        if has_exec_delta:
            metrics_b.append(("joint_exec_acc", "exec_acc"))
        n_m = len(metrics_b)
        x = np.arange(len(ex_present))
        w = 0.72 / n_m
        groups_b = []
        for mi, (mkey, style_k) in enumerate(metrics_b):
            vals_m: list[float] = []
            errs_m: list[float] = []
            for arm_k, _ in ex_present:
                if mkey in q15[arm_k] and mkey in base:
                    dv, ev = _delta_and_ci_half(q15[arm_k], base, mkey)
                else:
                    dv, ev = 0.0, 0.0
                vals_m.append(dv)
                errs_m.append(ev)
            offset = (mi - (n_m - 1) / 2.0) * w
            col, hat, mlbl = m_colors[style_k]
            bars = ax_exec.bar(
                x + offset, vals_m, width=w, yerr=errs_m, capsize=2.8,
                color=col, hatch=hat, edgecolor="#222222", linewidth=0.7,
                label=mlbl, error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            )
            groups_b.append((bars, vals_m, errs_m))
        y_lo, y_hi = _annotate_grouped_bars(ax_exec, groups_b, fontsize=7.3)
        _pad_ylim(ax_exec, min(y_lo, 0.0), max(y_hi, 2.0), top_frac=0.35, bot_frac=0.18)
        ax_exec.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        ax_exec.set_xticks(x)
        ax_exec.set_xticklabels([lbl for _, lbl in ex_present])
        ax_exec.set_ylabel("Delta vs. Base π₀ (pp)")
        ax_exec.set_title(r"(b) P1-G5 Causal Control: Falsification vs. Joint $T_{\mathrm{exec}}$", pad=8)
        ax_exec.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0", ncol=2, fontsize=7.8)
        ax_exec.grid(axis="y")

    # --- (c) H4 Code Falsification Imitation Trap (Falsify-SFT vs. RLVR) ---
    sft_arms = [
        ("falsify_sft", "Falsify-SFT\n(Imitation)"),
        ("falsify_only", "Falsify-Only\n(Dr.GRPO)"),
        ("forward_only", "Forward-Only\n(Dr.GRPO)"),
    ]
    sft_present = [(k, lbl) for k, lbl in sft_arms if k in q15]
    if base is None or not sft_present:
        _render_pending_panel(ax_sft, "(c) H4 Code Falsification Imitation Trap", "Awaiting falsify_sft & RLVR arms")
    else:
        metrics_c = [
            ("z3_id_pass1", "id_p1"),
            ("z3_ood_pass32", "ood_p32"),
            ("z3_ref_narrow_pass1", "ref_p1"),
        ]
        x = np.arange(len(sft_present))
        w = 0.25
        groups_c = []
        for mi, (mkey, style_k) in enumerate(metrics_c):
            vals_m, errs_m = zip(*[_delta_and_ci_half(q15[k], base, mkey) for k, _ in sft_present])
            offset = (mi - 1.0) * w
            col, hat, mlbl = m_colors[style_k]
            bars = ax_sft.bar(
                x + offset, vals_m, width=w, yerr=errs_m, capsize=2.8,
                color=col, hatch=hat, edgecolor="#222222", linewidth=0.7,
                label=mlbl, error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            )
            groups_c.append((bars, vals_m, errs_m))
        y_lo, y_hi = _annotate_grouped_bars(ax_sft, groups_c, fontsize=7.3)
        ax_sft.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        ax_sft.axhline(-10.0, color=OKABE_ITO["vermilion"], linestyle=":", linewidth=1.3, label="H4 SFT Collapse (−10 pp)")
        _pad_ylim(ax_sft, min(y_lo, -12.0), max(y_hi, 4.0), top_frac=0.38, bot_frac=0.18)
        ax_sft.set_xticks(x)
        ax_sft.set_xticklabels([lbl for _, lbl in sft_present])
        ax_sft.set_ylabel("Delta vs. Base π₀ (pp)")
        ax_sft.set_title("(c) H4 Imitation Trap (Falsify-SFT vs. RLVR)", pad=8)
        ax_sft.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0", ncol=2, fontsize=7.6)
        ax_sft.grid(axis="y")

    # --- (d) KC5 Spurious-Reward Control & Builder's Blindness ---
    spur_arms = [
        ("spurious_reward", "Spurious-Reward\n(2506.10947)"),
        ("forward_only", "Forward-Only\n(Dr.GRPO)"),
        ("falsify_only", "Falsify-Only\n(Narrow)"),
        ("popperian_dual", "Popperian-Dual\n(Syn+Ref)"),
    ]
    sp_present = [(k, lbl) for k, lbl in spur_arms if k in q15]
    if base is None or not sp_present:
        _render_pending_panel(ax_spur, "(d) KC5 Spurious-Reward Control & Asymmetry", "Awaiting spurious_reward & core arms")
    else:
        metrics_d = [
            ("z3_id_pass1", "id_p1"),
            ("z3_ood_pass1", "ood_p1"),
            ("z3_ref_narrow_pass1", "ref_p1"),
        ]
        x = np.arange(len(sp_present))
        w = 0.25
        groups_d = []
        for mi, (mkey, style_k) in enumerate(metrics_d):
            vals_m, errs_m = zip(*[_delta_and_ci_half(q15[k], base, mkey) for k, _ in sp_present])
            offset = (mi - 1.0) * w
            col, hat, mlbl = m_colors[style_k]
            bars = ax_spur.bar(
                x + offset, vals_m, width=w, yerr=errs_m, capsize=2.8,
                color=col, hatch=hat, edgecolor="#222222", linewidth=0.7,
                label=mlbl, error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            )
            groups_d.append((bars, vals_m, errs_m))
        y_lo, y_hi = _annotate_grouped_bars(ax_spur, groups_d, fontsize=7.2)
        ax_spur.axhspan(-2.5, 2.5, color=OKABE_ITO["gray"], alpha=0.14, zorder=0, label="KC5 Null Band (±2.5 pp)")
        ax_spur.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        ax_spur.axhline(2.5, color="#666666", linestyle=":", linewidth=1.0)
        _pad_ylim(ax_spur, min(y_lo, -4.0), max(y_hi, 6.0), top_frac=0.35, bot_frac=0.18)
        ax_spur.set_xticks(x)
        ax_spur.set_xticklabels([lbl for _, lbl in sp_present])
        ax_spur.set_ylabel("Delta vs. Base π₀ (pp)")
        ax_spur.set_title("(d) KC5 Spurious-Reward Control & Builder's Blindness", pad=8)
        ax_spur.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0", ncol=2, fontsize=7.6)
        ax_spur.grid(axis="y")

    fig.suptitle(
        "POPPER Mechanistic Decomposition: Failure Density, Causal Controls, Imitation Trap & Spurious-Reward Gate",
        y=0.99,
    )
    fig.subplots_adjust(top=0.91, hspace=0.40, wspace=0.24)
    return _save_fig(fig, out_dir, "fig3_mechanistic_ablations")


# ---------------------------------------------------------------------------
# Figure 4: Cross-Family Replication & Real-Python OOD Transfer
# ---------------------------------------------------------------------------


def fig4_cross_family_and_ood_transfer(agg: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Figure 4: Cross-family (Qwen1.5B, SmolLM3-3B, Qwen3-4B) + Real-Python transfer (PyRefute, HE+, MBPP+, CRUX)."""
    fig = plt.figure(figsize=(16.0, 5.2))
    gs = GridSpec(1, 3, width_ratios=[1.22, 0.72, 1.56], wspace=0.28, figure=fig)
    ax_fam = fig.add_subplot(gs[0, 0])
    ax_pyr = fig.add_subplot(gs[0, 1])
    ax_pub = fig.add_subplot(gs[0, 2])

    legend_handles: dict[str, Any] = {}

    # --- (a) Cross-Family & Scale Replication (Z3Spec OOD Δ pass@32) ---
    families = [
        ("qwen15b", "Qwen2.5-Coder-1.5B\n(Full-FT)"),
        ("smollm3_3b", "SmolLM3-3B\n(/no_think LoRA)"),
        ("qwen3_4b", "Qwen3-4B\n(/no_think LoRA)"),
    ]
    f_present = [(fk, flbl) for fk, flbl in families if fk in agg and "base" in agg[fk]]
    cf_arms = ("forward_only", "falsify_only", "popperian_dual")

    if not f_present:
        _render_pending_panel(ax_fam, "(a) Cross-Family & Scale Replication", "Awaiting base & trained family manifests")
    else:
        x = np.arange(len(f_present))
        w = 0.25
        y_lo, y_hi = 0.0, 4.0
        for ai, arm_k in enumerate(cf_arms):
            st = ARM_STYLE[arm_k]
            vals: list[float] = []
            errs: list[float] = []
            present_mask: list[bool] = []
            for fk, _ in f_present:
                fdict = agg[fk]
                if arm_k in fdict and "z3_ood_pass32" in fdict[arm_k] and "z3_ood_pass32" in fdict["base"]:
                    dv, ev = _delta_and_ci_half(fdict[arm_k], fdict["base"], "z3_ood_pass32")
                    vals.append(dv)
                    errs.append(ev)
                    present_mask.append(True)
                else:
                    vals.append(0.0)
                    errs.append(0.0)
                    present_mask.append(False)
            pos = x + (ai - 1.0) * w
            bars = ax_fam.bar(
                pos,
                vals,
                width=w,
                yerr=[e if m else 0.0 for e, m in zip(errs, present_mask)],
                capsize=2.8,
                color=st["color"],
                hatch=st["hatch"],
                edgecolor="#222222",
                linewidth=0.7,
                label=st["label"],
                error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            )
            # Annotate only populated bars; mark unavailable bars with N/A cleanly
            pop_bars = [b for b, m in zip(bars, present_mask) if m]
            pop_vals = [v for v, m in zip(vals, present_mask) if m]
            pop_errs = [e for e, m in zip(errs, present_mask) if m]
            if pop_bars:
                lo_a, hi_a = _annotate_bars(ax_fam, pop_bars, pop_vals, pop_errs, fontsize=7.4)
                y_lo = min(y_lo, lo_a)
                y_hi = max(y_hi, hi_a)
            for b, m in zip(bars, present_mask):
                if not m:
                    b.set_alpha(0.18)
                    ax_fam.text(
                        b.get_x() + b.get_width() / 2.0,
                        0.4,
                        "N/A",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        color="#666666",
                    )
            if arm_k not in legend_handles:
                legend_handles[arm_k] = bars
        _pad_ylim(ax_fam, y_lo, y_hi, top_frac=0.22, bot_frac=0.18)
        ax_fam.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        ax_fam.set_xticks(x)
        ax_fam.set_xticklabels([flbl for _, flbl in f_present])
        ax_fam.set_ylabel("Z3Spec OOD Δ pass@32 vs. Base π₀ (pp)")
        ax_fam.set_title("(a) Cross-Family & Scale Replication", pad=8)
        ax_fam.grid(axis="y")

    # --- (b) Real-Python PyRefute-600 Direct RL (Forward vs Dual) ---
    q15 = agg.get("qwen15b", {})
    pyr_items: list[tuple[str, str, str, float, float]] = []
    if "base" in q15 and "pyrefute_p1" in (q15["base"].get("public_ood") or {}):
        m = q15["base"]["public_ood"]["pyrefute_p1"]
        pyr_items.append(("base", "Base\n($\\pi_0$)", "base", float(m["mean"]) * 100.0, float(m.get("sd", 0.0)) * 100.0))
    if "pyrefute_forward" in q15 and "pyrefute_p1" in (q15["pyrefute_forward"].get("public_ood") or {}):
        m = q15["pyrefute_forward"]["public_ood"]["pyrefute_p1"]
        pyr_items.append(("forward_only", "PyRefute\nForward", "forward_only", float(m["mean"]) * 100.0, float(m.get("sd", 0.0)) * 100.0))
    if "pyrefute_dual" in q15 and "pyrefute_p1" in (q15["pyrefute_dual"].get("public_ood") or {}):
        m = q15["pyrefute_dual"]["public_ood"]["pyrefute_p1"]
        pyr_items.append(("popperian_dual", "PyRefute\nDual", "popperian_dual", float(m["mean"]) * 100.0, float(m.get("sd", 0.0)) * 100.0))

    if len(pyr_items) < 2:
        _render_pending_panel(ax_pyr, "(b) PyRefute-600 Real-Python RL", "Awaiting PyRefute-600 Forward & Dual")
    else:
        x = np.arange(len(pyr_items))
        vals = [p[3] for p in pyr_items]
        errs = [p[4] for p in pyr_items]
        has_err = any(e > 0.0 for e in errs)
        colors = [ARM_STYLE[p[2]]["color"] for p in pyr_items]
        hatches = [ARM_STYLE[p[2]]["hatch"] for p in pyr_items]
        bars = ax_pyr.bar(
            x, vals, width=0.56, yerr=(errs if has_err else None), capsize=(3 if has_err else 0),
            color=colors, edgecolor="#222222", linewidth=0.7,
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
        )
        for b, h in zip(bars, hatches):
            b.set_hatch(h)
        lo_p, hi_p = _annotate_bars(ax_pyr, bars, vals, errs, fmt="{:.1f}", fontsize=8.0)
        ax_pyr.set_ylim(0.0, min(100.0, max(hi_p + 12.0, 20.0)))
        ax_pyr.set_xticks(x)
        ax_pyr.set_xticklabels([p[1] for p in pyr_items])
        ax_pyr.set_ylabel("PyRefute-600 Test pass@1 (%)")
        ax_pyr.set_title("(b) Real-Python PyRefute-600 RL", pad=8)
        ax_pyr.grid(axis="y")

    # --- (c) Zero-Shot Public OOD Transfer (1.5B) ---
    benches = [
        ("pyrefute_p1", "PyRefute\np@1"),
        ("humaneval_plus_p1", "HE+\np@1"),
        ("mbpp_plus_p1", "MBPP+\np@1"),
        ("cruxeval_i", "CRUX-I\nAcc"),
        ("cruxeval_o", "CRUX-O\nAcc"),
    ]
    pub_arms = ("forward_only", "falsify_only", "popperian_dual", "syn_exec")
    b_pub = (q15.get("base") or {}).get("public_ood") or {}
    bp = [(bk, bl) for bk, bl in benches if bk in b_pub]
    pub_arms_present = [
        ak for ak in pub_arms if ak in q15 and any(bk in (q15[ak].get("public_ood") or {}) for bk, _ in bp)
    ]

    if not bp or not pub_arms_present:
        _render_pending_panel(ax_pub, "(c) Zero-Shot Public OOD Transfer (1.5B)", "Awaiting HE+ / MBPP+ / CRUXEval-I/O")
    else:
        x = np.arange(len(bp))
        n_a = len(pub_arms_present)
        w = 0.80 / n_a
        groups_pub = []
        for ai, arm_k in enumerate(pub_arms_present):
            st = ARM_STYLE[arm_k]
            ap = q15[arm_k].get("public_ood") or {}
            bs_map = q15[arm_k].get("vs_base_bootstrap") or {}
            vals = []
            errs = []
            for bk, _ in bp:
                if bk in ap:
                    if bk in bs_map and "ci_low" in bs_map[bk] and "ci_high" in bs_map[bk]:
                        dv = float(bs_map[bk]["diff"]) * 100.0
                        ev = 0.5 * (float(bs_map[bk]["ci_high"]) - float(bs_map[bk]["ci_low"])) * 100.0
                    else:
                        dv = (float(ap[bk]["mean"]) - float(b_pub[bk]["mean"])) * 100.0
                        ev = float(ap[bk].get("sd", 0.0)) * 100.0
                else:
                    dv, ev = 0.0, 0.0
                vals.append(dv)
                errs.append(ev)
            pos = x + (ai - (n_a - 1) / 2.0) * w
            bars = ax_pub.bar(
                pos, vals, width=w, yerr=errs, capsize=2.4,
                color=st["color"], hatch=st["hatch"], edgecolor="#222222", linewidth=0.65,
                label=st["label"], error_kw={"elinewidth": 0.95, "ecolor": "#222222"},
            )
            groups_pub.append((bars, vals, errs))
            if arm_k not in legend_handles:
                legend_handles[arm_k] = bars

        y_lo, y_hi = _annotate_grouped_bars(ax_pub, groups_pub, fmt="{:+.1f}", fontsize=7.0, use_bbox=True)
        _pad_ylim(ax_pub, min(y_lo, 0.0), max(y_hi, 3.0), top_frac=0.25, bot_frac=0.18)
        ax_pub.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        ax_pub.set_xticks(x)
        ax_pub.set_xticklabels([bl for _, bl in bp])
        ax_pub.set_ylabel("Zero-Shot OOD Δ vs. Base π₀ (pp)")
        ax_pub.set_title("(c) Zero-Shot Real-Python OOD Transfer (1.5B)", pad=8)
        ax_pub.grid(axis="y")

    if legend_handles:
        ordered_keys = [k for k in ("forward_only", "falsify_only", "popperian_dual", "syn_exec") if k in legend_handles]
        fig.legend(
            [legend_handles[k] for k in ordered_keys],
            [ARM_STYLE[k]["label"] for k in ordered_keys],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=len(ordered_keys),
            frameon=False,
            columnspacing=1.3,
            handlelength=2.0,
        )

    fig.suptitle(
        "POPPER Cross-Family Generalization & Real-Python OOD Transfer",
        y=1.06,
    )
    fig.subplots_adjust(top=0.81)
    return _save_fig(fig, out_dir, "fig4_cross_family_and_ood_transfer")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 4 publication-grade colorblind-safe Okabe-Ito POPPER figures (300 DPI PNG + vector SVG)."
    )
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=MANIFEST_DIR,
        help=f"Directory containing verified run manifests (default: {MANIFEST_DIR})",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=DEFAULT_SUMMARY_JSON,
        help=f"Path to aggregated_summary.json from analyze_results.py (default: {DEFAULT_SUMMARY_JSON})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=FIG_DIR,
        help=f"Output directory for PNG + SVG figures (default: {FIG_DIR})",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = _load_summary(args.summary_json.resolve(), args.manifests_dir.resolve())

    outputs = [
        fig1_nfl_frontier(agg, out_dir),
        fig2_kl_trajectory_envelope(agg, out_dir),
        fig3_mechanistic_ablations(agg, out_dir),
        fig4_cross_family_and_ood_transfer(agg, out_dir),
    ]
    for png_p, svg_p in outputs:
        print(f"[figures] Wrote {png_p.name} ({png_p.stat().st_size} B) + {svg_p.name} ({svg_p.stat().st_size} B)")
    print(f"[figures] Completed 4 PNG + 4 SVG Okabe-Ito figures in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
