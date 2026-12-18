# -*- coding: utf-8 -*-
"""
ecg.ui.interval_figure
----------------------
The interval distributions of the Morphology tab (PR, QRS, and QT / QTc
when reported): one narrow violin per interval, as a column in Prism, and
on their right the numbers of each distribution and the definitions of the
landmarks they come from (they ran under the plots, across the figure).
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ecg.core.analysis import qt_beat_variability
from ecg.ui.column_layout import (AXIS_IN, EDGE_IN, TOP_IN, Panel, column_style,
                                  left_title, place)
from ecg.ui.plots import style_axes, wrap_fig_text
from ecg.ui.theme import PLOT

log = logging.getLogger(__name__)

# One violin: the width of one Prism column with its spread.
VIOLIN_IN = 0.95
# The QTc-RR panel when QT is reported.
QTRR_IN = 2.6
# Gap between the last panel and the numbers.
INFO_GAP_IN = 0.45


def interval_stats(values: np.ndarray) -> dict:
    """n, median, IQR, mean, SD, CV and the 2-98 % range of *values*."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return {"n": len(v)}
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    p2, p98 = np.percentile(v, [2, 98])
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    return {"n": len(v), "median": float(med), "q1": float(q1), "q3": float(q3),
            "mean": mean, "sd": sd, "cv": 100.0 * sd / mean if mean else float("nan"),
            "p2": float(p2), "p98": float(p98)}


def stats_rows(col_data: "Sequence[tuple[str, np.ndarray, str]]") -> "list[tuple[str, list[str], str]]":
    """One row of numbers per interval: (name, cells, colour)."""
    rows = []
    for col, data, color in col_data:
        s = interval_stats(data)
        name = col.replace("_ms", "")
        if "median" not in s:
            rows.append((name, [f"{s['n']}", "—", "—", "—", "—", "—"], color))
            continue
        rows.append((name, [f"{s['n']}", f"{s['median']:.1f}",
                            f"{s['q1']:.1f}–{s['q3']:.1f}",
                            f"{s['mean']:.1f} ± {s['sd']:.1f}",
                            f"{s['cv']:.1f} %", f"{s['p2']:.1f}–{s['p98']:.1f}"], color))
    return rows


STATS_HEAD = ["n", "median", "IQR", "mean ± SD", "CV", "2–98 %"]


def draw_interval_violins(fig: Any, col_data: "Sequence[tuple[str, np.ndarray, str]]",
                          header: str, header_color: str, defs_text: str, defs_color: str,
                          smoothed: str = "", qtrr_fit: "Optional[dict]" = None,
                          draw_qtrr: "Optional[Callable[[Any, dict], None]]" = None) -> None:
    """The violins of *col_data* ((column, values, colour) per interval) on
    *fig*, narrow from the left; *header* (beats measured) above them; on
    their right the numbers of each interval and *defs_text*."""
    panels = [Panel(VIOLIN_IN) for _ in col_data]
    if qtrr_fit is not None and draw_qtrr is not None:
        panels.append(Panel(QTRR_IN, AXIS_IN + 0.1))
    axes, x_end = place(fig, panels)
    left_title(fig, header, header_color, fontsize=9)
    for ax, (col, data, color) in zip(axes, col_data):
        style_axes(ax)
        column_style(ax)
        finite = data[np.isfinite(data)] if len(data) >= 2 else np.array([])
        label = col.replace("_ms", "")
        if len(finite) < 2:
            ax.text(0.5, 0.5, f"{label}\nn<2", ha="center", va="center", color=PLOT["muted"],
                    transform=ax.transAxes, fontsize=9)
            ax.set_axis_off()
            continue
        try:
            vp = ax.violinplot(finite, positions=[0], widths=0.8,
                               showmedians=False, showextrema=False)
            for body in vp["bodies"]:
                body.set_facecolor(color)
                body.set_alpha(0.25)
                body.set_edgecolor(color)
                body.set_linewidth(0.8)
        except (ValueError, np.linalg.LinAlgError) as exc:
            log.warning("Violin of %s not drawn (%s): box plot only", col, exc)
        ax.boxplot(finite, positions=[0], widths=0.22, patch_artist=True,
                   boxprops=dict(facecolor=color, alpha=0.35, linewidth=0.8),
                   medianprops=dict(color="white", lw=1.2),
                   whiskerprops=dict(color=color, lw=1.0, alpha=0.7),
                   capprops=dict(color=color, lw=1.0),
                   flierprops=dict(marker=".", markerfacecolor=PLOT["muted"], markeredgecolor=PLOT["muted"],
                                   ms=2, alpha=0.4))
        ax.set_title(label, color=color, fontsize=10, pad=4)
        ax.set_xticks([])
        ax.set_xlim(-0.55, 0.55)
        ax.set_ylabel(f"{label} (ms)", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        if col == "QT_ms" and len(finite) > 3 and smoothed:
            ax.set_xlabel("spread not\nbeat-to-beat", color=PLOT["muted"], fontsize=7)
        elif col == "QT_ms" and len(finite) > 3:
            # Beat-to-beat QT variability on this single lead (the IQR first:
            # the range is dominated by delineation outliers).
            qtv = qt_beat_variability(finite)
            ax.set_xlabel(f"IQR {qtv['iqr_ms']:.1f}\nrange {qtv['range_ms']:.1f}",
                          color=PLOT["muted"], fontsize=7)
        p2, p98 = np.percentile(finite, [2, 98])
        # A margin of 1.5 ms at least: the 5 ms it used to be flattened a
        # spread of a few tenths (a rolling median) into a line.
        pad = max((p98 - p2) * 0.5, 1.5)
        ax.set_ylim(p2 - pad, p98 + pad)
    if len(axes) > len(col_data):
        draw_qtrr(axes[-1], qtrr_fit)                   # type: ignore[misc]
    _draw_numbers(fig, col_data, x_end + INFO_GAP_IN, defs_text, defs_color, smoothed)


def _draw_numbers(fig: Any, col_data: "Sequence[tuple[str, np.ndarray, str]]", x0_in: float,
                  defs_text: str, defs_color: str, smoothed: str) -> None:
    """The numbers of each interval (a small table) and the definitions,
    from *x0_in* to the right edge."""
    fw, fh = fig.get_size_inches()
    width = fw - x0_in - EDGE_IN
    if width < 1.5:
        # No room on the right (QT, QTc and the QTc-RR panel on a narrow
        # window): the note and the definitions under the plots, as before.
        lines = [b for b in (("Each value is the " + smoothed + ": spread of smoothed values, "
                              "not beat to beat") if smoothed else "", defs_text) if b]
        if lines:
            wrapped = wrap_fig_text("  ·  ".join(lines), fw - 2 * EDGE_IN, 6.5)
            fig.text(EDGE_IN / fw, 0.02 / fh, wrapped, ha="left", va="bottom", fontsize=6.5,
                     linespacing=1.1, color=defs_color)
        return
    muted, text = PLOT["muted"], PLOT["text"]
    rows = stats_rows(col_data)
    fs = 8.5
    # Column positions (inches from x0): name, then the numbers right-aligned.
    widths = [0.55, 0.6, 0.65, 0.95, 1.15, 0.65, 1.05]
    scale = min(1.0, width / sum(widths))
    xs = np.cumsum([0.0] + [w * scale for w in widths])
    y = fh - TOP_IN - 0.05
    line = fs * 1.7 / 72.0

    def put(xi: float, yi: float, s: str, color: str, ha: str = "right", bold=False) -> None:
        fig.text((x0_in + xi) / fw, yi / fh, s, ha=ha, va="top", fontsize=fs, color=color,
                 fontweight="bold" if bold else "normal")

    for j, h in enumerate(STATS_HEAD):
        put(xs[j + 2] - 0.05, y, h, muted)
    put(0.0, y, "ms", muted, ha="left")
    for name, cells, color in rows:
        y -= line
        put(0.0, y, name, color, ha="left", bold=True)
        for j, c in enumerate(cells):
            put(xs[j + 2] - 0.05, y, c, text)
    y -= line * 1.2
    note = ("Each value is the " + smoothed + ": the spread is that of smoothed values, "
            "not beat to beat.") if smoothed else ""
    for block, color in ((note, muted), (defs_text, defs_color)):
        if not block:
            continue
        wrapped = wrap_fig_text(block, min(width, 7.0), 7.5)
        fig.text(x0_in / fw, y / fh, wrapped, ha="left", va="top", fontsize=7.5,
                 linespacing=1.25, color=color)
        y -= (wrapped.count("\n") + 1) * 7.5 * 1.25 / 72.0 + 0.12
