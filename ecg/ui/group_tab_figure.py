# -*- coding: utf-8 -*-
"""
ecg.ui.group_tab_figure
-----------------------
The figure of the Group tab, from GroupResult.figure (ecg.io.group_compare):

* time: mean ± SEM per group and bin (a band), the time 0 dashed, the test
  window shaded, optionally one thin line per animal;
* paired (Pre/Post segments, Event-locked): one panel per group, one line
  per animal from the reference to the condition, the group mean thick;
* segments (Pre/Post segments, all vs reference): one panel per group, the
  segments in order on x, a thin line per animal, the group mean ± SEM
  thick (as a Δ % of the reference, at 0, with that option);
* dots (Whole recording): one column per group, a dot per animal, the mean
  ± SEM.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from ecg.io.group_compare import pct_name
from ecg.ui.column_layout import (SHARED_GAP_IN, Panel, category_width, column_style, fit,
                                  left_title, panel_width, place)
from ecg.ui.plots import style_axes
from ecg.ui.theme import CHART, CLASSIC_GROUP_COLORS, PLOT

# The Classic palette's group colours (theme.CLASSIC_GROUP_COLORS: blue /
# orange first, told apart by lightness too, not hue alone).
GROUP_COLORS = CLASSIC_GROUP_COLORS


def group_color(i: int) -> str:
    """The colour of the *i*-th group, from the chart palette (read at call
    time: a palette change, or an export on white, applies)."""
    return CHART[f"grp{i % 6}"]


def spread_labels(values: "Sequence[float]", gap: float) -> "list[float]":
    """Heights for labels at *values* so that no two are closer than *gap*:
    labels that would overlap are pushed apart, each pushed block centred on
    the values it labels; the order is kept and labels far apart stay put."""
    v = np.asarray(values, dtype=float)
    out = v.copy()
    ok = np.isfinite(v)
    if ok.sum() < 2 or not gap > 0:
        return out.tolist()
    idx = np.flatnonzero(ok)[np.argsort(v[ok], kind="stable")]
    # Blocks of labels laid out gap apart around the mean of what they
    # label; a block that reaches into the one below merges with it.
    blocks: "list[list[float]]" = []          # [first height, sum of values, count]
    for y in v[idx]:
        blocks.append([float(y), float(y), 1])
        while len(blocks) > 1:
            lo, hi = blocks[-2], blocks[-1]
            if hi[0] >= lo[0] + gap * lo[2] - 1e-9 * gap:
                break
            n = lo[2] + hi[2]
            tot = lo[1] + hi[1]
            blocks[-2:] = [[tot / n - gap * (n - 1) / 2, tot, n]]
    k = 0
    for first, _tot, n in blocks:
        out[idx[k:k + n]] = first + gap * np.arange(n)
        k += n
    return out.tolist()


def label_line_ends(ax, items: "Sequence[tuple[str, float]]", x: float, fontsize: float = 7,
                    color: str = "", dx: float = 0.04) -> None:
    """Name tags (name, y) at the end of lines at *x*, nudged apart
    vertically where they would overlap (call after every line is drawn, so
    that the y range is final)."""
    if not items:
        return
    y0, y1 = ax.get_ylim()
    height_px = max(1.0, ax.bbox.height)
    # One line of text, in data units (the axes shrink a little once laid out).
    gap = abs(y1 - y0) * fontsize * 1.25 * ax.figure.dpi / 72.0 / height_px * 1.15
    ys = spread_labels([y for _n, y in items], gap)
    for (name, y), yt in zip(items, ys):
        ax.annotate(name, (x, y), xytext=(x + dx, yt), textcoords="data", va="center",
                    fontsize=fontsize, color=color or PLOT.get("muted", "#888"),
                    annotation_clip=False)


def _empty(fig, text: str) -> bool:
    ax = fig.add_subplot(111)
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes,
            color=PLOT.get("muted", "#888"))
    ax.set_axis_off()
    return False


def figure_data(res: Any, all_segments: bool = False) -> dict:
    """The figure of *res* to draw: with *all_segments*, its every-segment
    figure when it has one (One pair / All pairs on 3 segments or more:
    each segment's group mean ± SEM, in order), else its own."""
    data = getattr(res, "figure", None) or {}
    whole = data.get("all_segments")
    return whole if all_segments and whole else data


def draw_group_tab_figure(fig, res: Any, metric: Optional[str] = None,
                          show_animals: bool = False, title: str = "",
                          all_segments: bool = False) -> bool:
    """Draw *res* (a GroupResult) on *fig*; *metric* chooses the metric of a
    paired or dots figure (default: the first one tested); *all_segments*:
    figure_data."""
    data = figure_data(res, all_segments)
    kind = data.get("kind")
    if kind == "time":
        return _draw_time(fig, data, res.groups, show_animals, title)
    poincare = data.get("poincare") or {}
    if kind == "paired" and metric in poincare:
        from ecg.ui.group_figure import draw_group_figure
        rows, a, b, names = poincare[metric]
        return draw_group_figure(fig, rows, a, b, names, title=title)
    if kind == "segments":
        m = metric if metric in data.get("values", {}) else data.get("metric", "")
        if not m:
            return _empty(fig, "No metric to draw")
        # Its own panels when given (Whole recording by condition: one panel,
        # the conditions on x), else one per group.
        return _draw_segments(fig, data, data.get("groups") or res.groups, m, show_animals,
                              title)
    if kind in ("paired", "dots"):
        m = metric if metric in data.get("values", {}) else data.get("metric", "")
        if not m:
            return _empty(fig, "No metric to draw")
        if kind == "paired":
            return _draw_paired(fig, data, res.groups, m, title)
        return _draw_dots(fig, data, res.groups, m, title)
    return _empty(fig, "Open a group table and choose an analysis")


def _draw_time(fig, data: dict, groups: "Sequence[str]", show_animals: bool, title: str) -> bool:
    t = np.asarray(data["t_min"], dtype=float)
    muted = PLOT.get("muted", "#888")
    ax = fig.add_subplot(111)
    style_axes(ax)
    w0, w1 = data["window"]
    ax.axvspan(w0, w1, color=CHART["grp0"], alpha=0.07, lw=0, zorder=0)
    ax.axvline(0, color=PLOT.get("text", "#222"), ls="--", lw=1, zorder=1)
    ax.text(0, 1.0, f" {data.get('stim', 'stim')}", transform=ax.get_xaxis_transform(),
            va="top", ha="left", fontsize=9, color=muted)
    if str(data.get("label", "")).startswith("Δ"):
        ax.axhline(0, color=muted, lw=0.6, zorder=1)
    any_line = False
    for i, g in enumerate(groups):
        c = data["curves"].get(g)
        if not c or c["n"] == 0:
            continue
        col = group_color(i)
        if show_animals:
            for v in c["animals"].values():
                ax.plot(t, v, color=col, lw=0.7, alpha=0.35, zorder=2)
        m, s = np.asarray(c["mean"], float), np.asarray(c["sem"], float)
        ax.fill_between(t, m - s, m + s, color=col, alpha=0.18, lw=0, zorder=2)
        ls = "-" if i % 2 == 0 else (0, (6, 3))
        ax.plot(t, m, color=col, lw=2.2, ls=ls, zorder=3, label=f"{g} (n = {c['n']})")
        any_line = True
    if not any_line:
        fig.delaxes(ax)
        return _empty(fig, "No animal to draw")
    ax.set_xlabel("Time from the time 0 (min)", fontsize=9)
    ax.set_ylabel(str(data.get("label", "")), fontsize=9)
    # The theme's text colour, as the app's other legends: matplotlib's
    # default is near-black, unreadable on the dark theme.
    ax.legend(frameon=False, fontsize=9, loc="best", labelcolor=PLOT.get("text", "#222"))
    ax.set_title((title + "  ·  " if title else "")
                 + f"mean ± SEM per {data.get('bin_s', 0):g} s bin · shaded: test window "
                   f"{w0:g}–{w1:g} min", fontsize=9, color=muted)
    return True


def _by_group(data: dict, groups: "Sequence[str]", metric: str) -> "dict[str, list]":
    vals = data["values"].get(metric, {})
    gmap = data["gmap"]
    return {g: [(k[0], vals[k]) for k in gmap if gmap[k] == g and k in vals] for g in groups}


def metric_order(data: dict, metric: str) -> "list[str]":
    """The metrics of a paired / dots / segments figure, *metric* first then
    the ones after it in the list (then those before): the figure draws as
    many as fit, each in its narrow panels."""
    ms = list(data.get("values", {}))
    if metric not in ms:
        return [metric] if metric else ms
    i = ms.index(metric)
    return ms[i:] + ms[:i]


def _tag_in(names: "Sequence[str]", fontsize: float = 7) -> float:
    """Room (inches) for name tags of *names* right of a column."""
    longest = max((len(str(n)) for n in names), default=0)
    return 0.1 + 0.55 * fontsize / 72.0 * longest if longest else 0.0


def _blocks(data: dict, groups: "Sequence[str]", metrics: "Sequence[str]",
            panel_in: "Any", fig) -> "tuple[list[str], list[list]]":
    """The metrics that fit in *fig*, and their panels (one block per
    metric, one panel per group sharing the block's y axis)."""
    blocks = []
    for m in metrics:
        by = _by_group(data, groups, m)
        w = [panel_in(by[g]) for g in groups]
        blocks.append([Panel(w[0])] + [Panel(x, SHARED_GAP_IN, True) for x in w[1:]])
    n = fit(fig.get_size_inches()[0], blocks)
    return list(metrics[:n]), blocks[:n]


def _draw_paired(fig, data: dict, groups: "Sequence[str]", metric: str, title: str) -> bool:
    if not any(_by_group(data, groups, metric).values()):
        return _empty(fig, f"No animal with both values of {metric}")
    muted = PLOT.get("muted", "#888")
    text = PLOT.get("text", "#222")
    metrics = [m for m in metric_order(data, metric)
               if any(_by_group(data, groups, m).values())]

    names_by = data.get("names_by") or {}
    cat = category_width([x for m in metrics
                          for x in (names_by.get(m) or data.get("names", ("A", "B")))])

    def width(pts) -> float:
        return panel_width(2, _tag_in([n for n, _v in pts]), cat)

    shown, blocks = _blocks(data, groups, metrics, width, fig)
    axes, _x = place(fig, [p for b in blocks for p in b])
    k = 0
    for m in shown:
        by = _by_group(data, groups, m)
        na, nb = (data.get("names_by") or {}).get(m) or data.get("names", ("A", "B"))
        block = axes[k:k + len(groups)]
        k += len(groups)
        for i, (ax, g) in enumerate(zip(block, groups)):
            style_axes(ax)
            column_style(ax)
            col = group_color(i)
            pts = by[g]
            for _name, (a, b) in pts:
                ax.plot([0, 1], [a, b], "-o", color=col, ms=4, lw=1, alpha=0.45)
            if pts:
                ma = float(np.mean([p[1][0] for p in pts]))
                mb = float(np.mean([p[1][1] for p in pts]))
                ax.plot([0, 1], [ma, mb], "-", color=text, lw=3, zorder=5)
            ax.set_xticks([0, 1], [na, nb], fontsize=8)
            # The categories' share of the panel; the rest is for the tags.
            ax.set_xlim(-0.4, 1.4 + _tag_in([n for n, _v in pts]) / cat)
            ax.set_title(f"{g} (n = {len(pts)})", fontsize=9, color=col)
            if i == 0:
                ax.set_ylabel(m, fontsize=9)
        # The name tags once the shared y range is set, apart where they overlap.
        for ax, g in zip(block, groups):
            label_line_ends(ax, [(name, b) for name, (_a, b) in by[g]], 1.0, color=muted,
                            dx=0.12)
    left_title(fig, (title + "  ·  " if title else "")
               + "one line per animal · thick: group mean", muted)
    return True


def _draw_dots(fig, data: dict, groups: "Sequence[str]", metric: str, title: str) -> bool:
    if not any(_by_group(data, groups, metric).values()):
        return _empty(fig, f"No animal with {metric}")
    muted = PLOT.get("muted", "#888")
    text = PLOT.get("text", "#222")
    metrics = [m for m in metric_order(data, metric)
               if any(_by_group(data, groups, m).values())]
    # One panel per metric, the groups side by side in it (the tags of a
    # group between its column and the next).
    cat = category_width([f"{g}\n(n = 00)" for g in groups])
    blocks = []
    for m in metrics:
        by = _by_group(data, groups, m)
        tag = max((_tag_in([n for n, _v in by[g]]) for g in groups), default=0.0)
        step = 1.0 + tag / cat
        # x from -0.5 to the last column + 0.5, then its tags.
        blocks.append([Panel(cat * ((len(groups) - 1) * step + 1.0) + tag)])
    n = fit(fig.get_size_inches()[0], blocks)
    axes, _x = place(fig, [b[0] for b in blocks[:n]])
    for ax, m in zip(axes, metrics[:n]):
        style_axes(ax)
        column_style(ax)
        by = _by_group(data, groups, m)
        tag = max((_tag_in([nm for nm, _v in by[g]]) for g in groups), default=0.0)
        step = 1.0 + tag / cat          # a column and its tags
        rng = np.random.default_rng(0)
        for i, g in enumerate(groups):
            col = group_color(i)
            v = np.array([p[1] for p in by[g]], dtype=float)
            if not len(v):
                continue
            xc = i * step
            ax.plot(xc + rng.uniform(-0.14, 0.14, len(v)), v, "o", color=col, ms=5,
                    alpha=0.8, zorder=3)
            mval = float(v.mean())
            s = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
            # Prism's look: the mean a line across the dots, the SEM whiskers.
            ax.plot([xc - 0.3, xc + 0.3], [mval, mval], "-", color=text, lw=2, zorder=4)
            ax.errorbar(xc, mval, yerr=s, fmt="none", ecolor=text, capsize=4, lw=1.2,
                        zorder=4)
        for i, g in enumerate(groups):
            label_line_ends(ax, [(nm, float(vv)) for nm, vv in by[g]], i * step + 0.3,
                            fontsize=6.5, color=muted, dx=0.05)
        ax.set_xticks([i * step for i in range(len(groups))],
                      [f"{g}\n(n = {len(by[g])})" for g in groups], fontsize=8)
        ax.set_xlim(-0.5, (len(groups) - 1) * step + 0.5 + tag / cat)
        ax.set_ylabel(m, fontsize=9)
    left_title(fig, (title + "  ·  " if title else "") + "one dot per animal · line: mean ± SEM",
               muted)
    return True


def _draw_segments(fig, data: dict, groups: "Sequence[str]", metric: str,
                   show_animals: bool, title: str) -> bool:
    """Every segment of every animal: one panel per group, the segments in
    their order on x, a thin line per animal (its name at the end), the
    group mean ± SEM thick. With the Δ % option the values are the change
    from the reference (0 % there, a dashed line). The metrics after
    *metric* follow, as many as fit."""
    if not any(_by_group(data, groups, metric).values()):
        return _empty(fig, f"No animal with {metric}")
    tags = list(data.get("tags") or [])
    k = len(tags)
    x = np.arange(k, dtype=float)
    ref = str(data.get("ref", ""))
    muted = PLOT.get("muted", "#888")
    text = PLOT.get("text", "#222")
    metrics = [m for m in metric_order(data, metric)
               if any(_by_group(data, groups, m).values())]

    cat = category_width(tags)

    def width(pts) -> float:
        return panel_width(k, _tag_in([n for n, _v in pts]), cat)

    shown, blocks = _blocks(data, groups, metrics, width, fig)
    axes, _x = place(fig, [p for b in blocks for p in b])
    j0 = 0
    for m in shown:
        by = _by_group(data, groups, m)
        pct = m in (data.get("pct_metrics") or [])
        block = axes[j0:j0 + len(groups)]
        j0 += len(groups)
        for i, (ax, g) in enumerate(zip(block, groups)):
            style_axes(ax)
            column_style(ax)
            col = group_color(i)
            pts = by[g]
            if pct:
                ax.axhline(0, color=muted, lw=0.8, ls="--", zorder=1)
            for _name, v in pts:
                v = np.asarray(v, dtype=float)
                ok = np.isfinite(v)
                ax.plot(x[ok], v[ok], "-o", color=col, ms=3.5, lw=0.9,
                        alpha=0.45 if show_animals or len(pts) <= 12 else 0.25, zorder=2)
            if pts:
                y = np.array([np.asarray(v, dtype=float) for _n, v in pts]).reshape(len(pts), k)
                n = np.isfinite(y).sum(axis=0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mean = np.nanmean(np.where(np.isfinite(y), y, np.nan), axis=0) \
                        if n.any() else np.full(k, np.nan)
                    sd = np.array([np.nanstd(y[:, j], ddof=1) if n[j] > 1 else np.nan
                                   for j in range(k)])
                    sem = sd / np.sqrt(np.maximum(n, 1))
                ax.errorbar(x, mean, yerr=np.where(np.isfinite(sem), sem, 0), fmt="-s",
                            color=text, lw=2.6, ms=6, capsize=5, capthick=1.8, zorder=5)
            ax.set_xticks(x, tags, fontsize=8)
            ax.set_xlim(-0.4, k - 1 + 0.4 + _tag_in([nm for nm, _v in pts]) / cat)
            ax.set_title(f"{g} (n = {len(pts)})", fontsize=9, color=col)
            if i == 0:
                ax.set_ylabel(pct_name(m, ref) if pct else m, fontsize=9)
        # The name tags once the shared y range is set, apart where they overlap.
        for ax, g in zip(block, groups):
            ends = []
            for name, v in by[g]:
                v = np.asarray(v, dtype=float)
                if np.isfinite(v[-1]):
                    ends.append((name, float(v[-1])))
            label_line_ends(ax, ends, float(k - 1), color=muted, dx=0.12)
    left_title(fig, (title + "  ·  " if title else "")
               + "one line per animal · thick: group mean ± SEM", muted)
    return True
