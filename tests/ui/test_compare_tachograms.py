"""RR tachograms of Compare segments (draw_rr_tachograms): the segments end
to end on one plot (not superimposed), except in Pairs mode (2 vs 1, 4 vs 3, 6 vs 5), where each pair gets
its own panel -- segments of different pairs (and durations) are never
drawn together."""
from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from ecg.core.segment_plan import PAIRS, PAIRWISE, reference_comparators
from ecg.ui.compare_segments import draw_rr_tachograms, tachogram_groups

COLORS = ["C0", "C1", "C2", "C3", "C4", "C5"]


def _segs(durations):
    out = []
    for k, d in enumerate(durations):
        t = 1000.0 * k + np.arange(0.0, d, 0.12)
        out.append({"label": f"S{k + 1}", "t_rr": t, "rr_ms": 120.0 + k + 0 * t})
    return out


def _labels(ax):
    return [ln.get_label() for ln in ax.get_lines() if not ln.get_label().startswith("_")]


def test_groups():
    assert tachogram_groups(4, reference_comparators(4, PAIRS)) == [(0, 1), (2, 3)]
    assert tachogram_groups(5, reference_comparators(5, PAIRS)) == [(0, 1), (2, 3), (4,)]
    assert tachogram_groups(6, reference_comparators(6, PAIRS)) == [(0, 1), (2, 3), (4, 5)]
    for ref in (0, 2, PAIRWISE):
        assert tachogram_groups(4, reference_comparators(4, ref)) == [(0, 1, 2, 3)]
    assert tachogram_groups(3, None) == [(0, 1, 2)]
    assert tachogram_groups(0, []) == []


def test_pairs_one_panel_per_pair():
    segs = _segs([60, 60, 600, 600, 300, 300])
    names = ["Pre Stim 1min", "Post Stim 1min", "Pre Stim 10min", "Post Stim 10min",
             "Pre 5", "Post 5"]
    fig = Figure()
    axes = draw_rr_tachograms(fig, segs, COLORS, reference_comparators(6, PAIRS), names)
    assert len(axes) == len(fig.axes) == 3
    assert [a.get_title(loc="left") for a in axes] == [
        "Post Stim 1min vs Pre Stim 1min", "Post Stim 10min vs Pre Stim 10min",
        "Post 5 vs Pre 5"]
    assert [_labels(a) for a in axes] == [names[0:2], names[2:4], names[4:6]]
    # Each panel's own x range: its two segments end to end.
    assert 115 < axes[0].get_xlim()[1] < 130 and axes[1].get_xlim()[1] > 1150
    # The segments' colours, one RR scale for all.
    assert [ln.get_color() for ln in axes[1].get_lines()
            if not ln.get_label().startswith("_")] == ["C2", "C3"]
    assert axes[0].get_shared_y_axes().joined(axes[0], axes[2])


def test_pairs_odd_segment_alone():
    segs = _segs([60, 60, 120, 120, 300])
    names = ["A", "B", "C", "D", "E"]
    fig = Figure()
    axes = draw_rr_tachograms(fig, segs, COLORS, reference_comparators(5, PAIRS), names)
    assert [a.get_title(loc="left") for a in axes] == ["B vs A", "D vs C", "E"]
    assert [_labels(a) for a in axes] == [["A", "B"], ["C", "D"], ["E"]]


def test_other_modes_one_plot_segments_end_to_end():
    segs = _segs([60, 60, 600, 600])
    for comps in (None, reference_comparators(4), reference_comparators(4, 1),
                  reference_comparators(4, PAIRWISE)):
        fig = Figure()
        axes = draw_rr_tachograms(fig, segs, COLORS, comps)
        assert len(axes) == len(fig.axes) == 1
        assert _labels(axes[0]) == ["S1", "S2", "S3", "S4"]
        # One after the other, never on top of each other.
        spans = [(ln.get_xdata().min(), ln.get_xdata().max()) for ln in axes[0].get_lines()
                 if not ln.get_label().startswith("_")]
        assert all(a[1] < b[0] for a, b in zip(spans, spans[1:]))
        # Each named with its real time span.
        texts = [t.get_text() for t in axes[0].texts]
        assert any(t.startswith("S2  (1000–") for t in texts)
    # Two segments: Pairs and "against the first" are the same comparators.
    fig = Figure()
    assert len(draw_rr_tachograms(fig, _segs([60, 60]), COLORS,
                                  reference_comparators(2, PAIRS))) == 1


def test_hr_tachograms_end_to_end():
    """HR tachograms: the same layout, 60000 / RR in bpm."""
    segs = _segs([60, 60])
    fig = Figure()
    axes = draw_rr_tachograms(fig, segs, COLORS, None, ["Pre", "Post"], quantity="hr")
    assert len(axes) == 1
    ax = axes[0]
    assert ax.get_ylabel() == "HR (bpm)"
    ys = np.concatenate([ln.get_ydata() for ln in ax.get_lines() if ln.get_label() in ("Pre", "Post")])
    assert np.allclose(sorted(set(np.round(ys, 3))), [60000 / 121, 60000 / 120], atol=0.01)


def test_a_spike_does_not_squash_the_tachogram():
    """One far point (a missed beat: RR doubled) no longer sets the Y
    range: it is fitted to the bulk of the values, the point said off scale.
    A clean recording keeps matplotlib's own range."""
    rng = np.random.default_rng(0)
    segs = []
    for k in range(2):
        t = 1000.0 * k + np.arange(0.0, 120.0, 0.12)
        rr = 120.0 + 3.0 * rng.standard_normal(len(t))
        segs.append({"label": f"S{k + 1}", "t_rr": t, "rr_ms": rr})
    clean = Figure()
    ax_c = draw_rr_tachograms(clean, segs, COLORS)[0]
    lo_c, hi_c = ax_c.get_ylim()
    assert not any("off scale" in t.get_text() for t in ax_c.texts)
    segs[1]["rr_ms"] = segs[1]["rr_ms"].copy()
    segs[1]["rr_ms"][300] = 480.0                    # one missed beat, far above
    fig = Figure()
    ax = draw_rr_tachograms(fig, segs, COLORS)[0]
    lo, hi = ax.get_ylim()
    assert hi < 160.0 and lo > 90.0                   # the bulk, not 120 -> 480
    assert hi - lo < 1.5 * (hi_c - lo_c)
    assert any("1 point off scale" in t.get_text() for t in ax.texts)


def test_segments_drawn_in_their_order_not_their_start():
    """The order chosen in the tab (▲ / ▼): a later window put first is drawn first."""
    segs = _segs([60, 60, 60])[::-1]                 # S3, S2, S1
    fig = Figure()
    ax = draw_rr_tachograms(fig, segs, COLORS, None)[0]
    assert _labels(ax) == ["S3", "S2", "S1"]
    spans = [(ln.get_xdata().min(), ln.get_xdata().max()) for ln in ax.get_lines()
             if not ln.get_label().startswith("_")]
    assert all(a[1] < b[0] for a, b in zip(spans, spans[1:]))
