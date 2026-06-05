"""
forestplot.plotter
~~~~~~~~~~~~~~~~~~
Matplotlib-based renderer for publication-quality forest plots.

Design principles:
- Clean, minimal, journal-style (no chartjunk)
- Proper axis labelling including log-scale for OR/RR/HR
- Diamond for pooled estimate
- Weight-proportional square size for each study
- Subgroup support with horizontal rules
- Works with only matplotlib + standard library
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for CLI
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import matplotlib.ticker as ticker

from forestplot.model import Study, PooledResult, PlotConfig


# ── Colour palette ───────────────────────────────────────────────────────
_C_STUDY   = "#1a5276"    # square + line colour
_C_DIAMOND = "#c0392b"    # pooled diamond
_C_GRID    = "#dddddd"
_C_NULL    = "#888888"    # null-line
_C_TEXT    = "#1a1a1a"
_C_SUBGROUP= "#2471a3"


def _diamond(ax, x: float, y: float, half_w: float, half_h: float, color: str) -> None:
    """Draw a diamond shape centred at (x, y)."""
    verts = [(x - half_w, y), (x, y + half_h), (x + half_w, y), (x, y - half_h)]
    diamond = mpatches.Polygon(verts, closed=True, facecolor=color,
                               edgecolor="white", linewidth=0.8, zorder=4)
    ax.add_patch(diamond)


def _clamp_for_log(val: float, x_min: float, x_max: float) -> float:
    """For log-scale axes, clamp to axis limits to avoid log(0) errors."""
    return max(x_min * 1.001, min(x_max * 0.999, val))


def render(
    studies: list[Study],
    pooled: Optional[PooledResult],
    config: PlotConfig,
    output_path: Path,
) -> None:
    """
    Render the forest plot and save to output_path.
    Supports SVG, PNG, PDF (determined by output_path suffix).
    """
    n = len(studies)
    has_subgroups = any(s.subgroup for s in studies)

    # ── Figure dimensions ────────────────────────────────────────────────
    row_h    = 0.52      # height per study row (inches)
    top_pad  = 1.2
    bot_pad  = 1.6 if pooled else 0.8
    extra    = 0.5 if has_subgroups else 0.0
    fig_h    = top_pad + n * row_h + bot_pad + extra
    fig_w    = config.figsize[0]

    fig, (ax_left, ax_plot, ax_right) = plt.subplots(
        1, 3,
        figsize=(fig_w, fig_h),
        gridspec_kw={"width_ratios": [3, 4, 1.5]},
    )
    fig.patch.set_facecolor("white")

    for ax in (ax_left, ax_plot, ax_right):
        ax.set_facecolor("white")

    # ── Compute axis limits ──────────────────────────────────────────────
    all_lo = [s.ci_lower for s in studies]
    all_hi = [s.ci_upper for s in studies]
    if pooled:
        all_lo.append(pooled.ci_lower)
        all_hi.append(pooled.ci_upper)

    null = config.null_value

    if config.log_scale:
        safe_lo = [v for v in all_lo if v > 0]
        safe_hi = [v for v in all_hi if v > 0]
        x_min = min(safe_lo) * 0.5 if safe_lo else 0.1
        x_max = max(safe_hi) * 2.0 if safe_hi else 10.0
        # Ensure null line (1.0) is visible
        x_min = min(x_min, null * 0.5)
        x_max = max(x_max, null * 2.0)
    else:
        span = max(all_hi) - min(all_lo)
        pad  = span * 0.3
        x_min = min(all_lo) - pad
        x_max = max(all_hi) + pad
        x_min = min(x_min, null - abs(null) * 0.3 - 0.5)
        x_max = max(x_max, null + abs(null) * 0.3 + 0.5)

    # ── Y positions: one row per study (top-down) ────────────────────────
    y_positions = list(range(n - 1, -1, -1))   # n-1 at top, 0 at bottom
    y_pooled    = -1.5 if pooled else None

    # ── Compute weights for square sizing ────────────────────────────────
    if pooled and pooled.weights:
        pct_weights = pooled.weights
    else:
        # equal weights if no pooling
        pct_weights = [100 / n] * n

    max_sq = 0.30   # maximum square half-height (data units)
    min_sq = 0.08
    max_w  = max(pct_weights)

    def sq_size(w: float) -> float:
        return min_sq + (max_sq - min_sq) * (w / max_w)

    # ── LEFT PANEL: study labels ─────────────────────────────────────────
    ax_left.set_xlim(0, 1)
    ax_left.set_ylim(y_pooled - 1 if y_pooled else -1, n)
    ax_left.axis("off")

    # Column headers
    ax_left.text(0.02, n - 0.2, "Study", fontsize=config.font_size,
                 fontweight="bold", color=_C_TEXT, va="center")

    current_subgroup = None
    for i, (study, y) in enumerate(zip(studies, y_positions)):
        # Subgroup header row
        if has_subgroups and study.subgroup != current_subgroup:
            current_subgroup = study.subgroup
            if current_subgroup:
                ax_left.text(0.02, y + 0.55, current_subgroup,
                             fontsize=config.font_size - 0.5,
                             fontweight="bold", color=_C_SUBGROUP, va="center",
                             style="italic")

        ax_left.text(0.06, y, study.label,
                     fontsize=config.font_size - 0.5, color=_C_TEXT,
                     va="center")

    if y_pooled is not None:
        ax_left.axhline(y_pooled + 0.65, xmin=0, xmax=1,
                        color=_C_GRID, linewidth=0.8)
        ax_left.text(0.02, y_pooled, f"Pooled ({pooled.method}-effects)",
                     fontsize=config.font_size, fontweight="bold",
                     color=_C_DIAMOND, va="center")

    # ── MIDDLE PANEL: the actual forest plot ─────────────────────────────
    if config.log_scale:
        ax_plot.set_xscale("log")
    ax_plot.set_xlim(x_min, x_max)
    ax_plot.set_ylim(y_pooled - 1 if y_pooled else -1, n)
    ax_plot.set_xlabel(config.xlabel, fontsize=config.font_size,
                       color=_C_TEXT, labelpad=6)

    # Null line
    ax_plot.axvline(null, color=_C_NULL, linewidth=1.0,
                    linestyle="--", zorder=1, alpha=0.8)

    # Grid
    ax_plot.yaxis.set_visible(False)
    ax_plot.spines["left"].set_visible(False)
    ax_plot.spines["right"].set_visible(False)
    ax_plot.spines["top"].set_visible(False)
    ax_plot.spines["bottom"].set_linewidth(0.8)
    ax_plot.tick_params(axis="x", labelsize=config.font_size - 1)

    if config.log_scale:
        ax_plot.xaxis.set_major_formatter(ticker.FuncFormatter(
            lambda x, _: f"{x:g}"
        ))

    # Studies
    for study, y, w in zip(studies, y_positions, pct_weights):
        sq = sq_size(w)
        lo = study.ci_lower
        hi = study.ci_upper
        eff = study.effect

        if config.log_scale:
            lo  = _clamp_for_log(lo,  x_min, x_max)
            hi  = _clamp_for_log(hi,  x_min, x_max)
            eff = _clamp_for_log(eff, x_min, x_max)

        # CI line
        ax_plot.plot([lo, hi], [y, y], color=_C_STUDY,
                     linewidth=1.2, zorder=2)
        # Square
        sq_patch = mpatches.Rectangle(
            (eff - (x_max - x_min) * 0.01, y - sq),
            (x_max - x_min) * 0.02, sq * 2,
            facecolor=_C_STUDY, edgecolor="white", linewidth=0.5, zorder=3,
        )
        ax_plot.add_patch(sq_patch)

    # Pooled diamond
    if y_pooled is not None and pooled:
        ax_plot.axhline(y_pooled + 0.65, color=_C_GRID, linewidth=0.8)
        est = pooled.estimate
        lo  = pooled.ci_lower
        hi  = pooled.ci_upper
        if config.log_scale:
            est = _clamp_for_log(est, x_min, x_max)
            lo  = _clamp_for_log(lo,  x_min, x_max)
            hi  = _clamp_for_log(hi,  x_min, x_max)
        half_w = (hi - lo) / 2 if not config.log_scale else (hi - lo) / 2
        _diamond(ax_plot, est, y_pooled, half_w, 0.3, _C_DIAMOND)

    # Title
    ax_plot.set_title(config.title, fontsize=config.font_size + 1,
                      fontweight="bold", color=_C_TEXT, pad=10)

    # ── RIGHT PANEL: effect sizes and weights ────────────────────────────
    ax_right.set_xlim(0, 1)
    ax_right.set_ylim(y_pooled - 1 if y_pooled else -1, n)
    ax_right.axis("off")

    dp = 2  # decimal places for display
    ax_right.text(0.05, n - 0.2, f"{config.measure} (95% CI)",
                  fontsize=config.font_size, fontweight="bold",
                  color=_C_TEXT, va="center")

    for study, y, w in zip(studies, y_positions, pct_weights):
        ci_str = f"{study.effect:.{dp}f} [{study.ci_lower:.{dp}f}–{study.ci_upper:.{dp}f}]"
        wt_str = f"{w:.1f}%"
        ax_right.text(0.05, y, ci_str,
                      fontsize=config.font_size - 1.5, color=_C_TEXT,
                      va="center")

    if y_pooled is not None and pooled:
        ci_str = (f"{pooled.estimate:.{dp}f} "
                  f"[{pooled.ci_lower:.{dp}f}–{pooled.ci_upper:.{dp}f}]")
        ax_right.text(0.05, y_pooled, ci_str,
                      fontsize=config.font_size - 1, fontweight="bold",
                      color=_C_DIAMOND, va="center")

    # Heterogeneity footer
    if pooled:
        het_str = (
            f"Heterogeneity: I² = {pooled.i_squared:.1f}%, "
            f"τ² = {pooled.tau_squared:.4f}, "
            f"Q = {pooled.q_stat:.2f} (df={pooled.q_df}, "
            f"p = {pooled.q_p_value:.3f})"
        )
        fig.text(0.5, 0.01, het_str, ha="center",
                 fontsize=config.font_size - 1.5, color="#555555",
                 style="italic")

    plt.tight_layout(pad=1.0)
    fig.savefig(output_path, dpi=config.dpi, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
