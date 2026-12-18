# -*- coding: utf-8 -*-
"""
ecg.ui.column_layout
--------------------
Narrow, Prism-like panels for the app's column plots (a few categories on
x, a value on y: the interval violins, the Group tab's dots and
before / after lines).

matplotlib stretches a panel over the whole figure: one violin or two
columns of dots came out a hand wide, the points lost in the middle. Here a
panel gets a fixed width in inches per category, as a figure resized in
Prism, whatever the width of the window; the panels are laid out from the
left, and what is left on the right is free for more panels (the next
metrics) or for text. The vertical margins are fixed in inches as well, so
a panel keeps its shape on screen and in an export (bbox "tight" crops the
free space).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

# Width of one category (one column of dots, one violin), in inches: the
# Prism figure Tom resized has ~0.9 in for one column with its jitter, and
# ~0.45 in per column once there are several.
CATEGORY_IN = 0.45
# Room on the left of a panel for its y tick labels and its y label.
AXIS_IN = 0.75
# Room on the left of a panel that shares the y axis of the one before.
SHARED_GAP_IN = 0.18
# Fixed vertical margins (inches): the title(s) above, the x labels below.
TOP_IN = 0.62
BOTTOM_IN = 0.50
# Left and right edges of the figure.
EDGE_IN = 0.08


def panel_width(n_categories: int, extra_in: float = 0.0,
                category_in: float = CATEGORY_IN) -> float:
    """The width (inches) of the plotting area of a panel of
    *n_categories* (x from -0.4 to n - 0.6, one unit a category),
    *extra_in* for name tags on its right."""
    return category_in * (max(1, int(n_categories)) - 0.2) + extra_in


def category_width(labels: "Sequence[str]", fontsize: float = 8,
                   least: float = CATEGORY_IN) -> float:
    """The width of one category (inches): CATEGORY_IN, or more when its x
    label (its longest line) would not fit under it."""
    longest = max((len(line) for lb in labels for line in str(lb).split("\n")), default=0)
    return max(least, 0.5 * fontsize / 72.0 * longest + 0.06)


@dataclass
class Panel:
    """One panel to place: its plotting width, the room on its left (y
    ticks and label, or a small gap when it shares the y of the one before)
    and whether it starts a new block (a new metric)."""
    width_in: float
    left_in: float = AXIS_IN
    share_previous: bool = False


def fit(fig_width_in: float, blocks: "Sequence[Sequence[Panel]]") -> int:
    """How many whole *blocks* (each a few panels drawn together, such as
    the groups of one metric) fit in a figure *fig_width_in* wide; at least
    one."""
    x = EDGE_IN
    n = 0
    for block in blocks:
        w = sum(p.left_in + p.width_in for p in block)
        if n and x + w > fig_width_in - EDGE_IN:
            break
        x += w
        n += 1
    return max(1, min(n, len(blocks)))


def place(fig: Any, panels: "Sequence[Panel]", top_in: float = TOP_IN,
          bottom_in: float = BOTTOM_IN, x0_in: float = EDGE_IN) -> "tuple[list, float]":
    """Axes for *panels*, left to right from *x0_in*, at their fixed widths;
    returns the axes and the right edge (inches) of the last one. The
    figure's layout engine is switched off (it would stretch the panels
    back)."""
    try:
        fig.set_layout_engine(None)
    except Exception:
        pass
    fw, fh = fig.get_size_inches()
    h = max(0.4, fh - top_in - bottom_in)
    axes: list = []
    x = x0_in
    for p in panels:
        x += p.left_in
        kw = {}
        if p.share_previous and axes:
            kw["sharey"] = axes[-1]
        ax = fig.add_axes((x / fw, bottom_in / fh, p.width_in / fw, h / fh), **kw)
        if p.share_previous and axes:
            ax.tick_params(labelleft=False)
        axes.append(ax)
        x += p.width_in
    return axes, x


def column_style(ax: Any) -> None:
    """The look of a column plot after style_axes: no vertical grid lines
    (the categories are not a scale), x ticks without marks."""
    ax.grid(False, axis="x")
    ax.tick_params(axis="x", length=0)


def left_title(fig: Any, text: str, color: Optional[str] = None, x0_in: float = EDGE_IN,
               fontsize: float = 8) -> None:
    """A figure title on the left, above the panels (centred over a figure
    mostly empty on the right, it floated away from them)."""
    if not text:
        return
    fw, fh = fig.get_size_inches()
    fig.text(x0_in / fw, 1 - 0.06 / fh, text, ha="left", va="top", fontsize=fontsize,
             color=color)
