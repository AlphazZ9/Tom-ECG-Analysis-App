"""Compare segments: the segments put in another order (▲ / ▼) and given a
colour of their choice. The comparison shown follows without being
recomputed (table, plots, exports, reference), and the order and colours
are kept by Save Session."""
from __future__ import annotations

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.ui import compare_segments as cs
from ecg.ui.compare_segments import CompareSegmentsMixin
from ecg.ui.theme import CHART
from tests.ui.test_compare_reference import _ref_combo, _run, _table_head, _walk, tab  # noqa: F401


def test_color_slots_keep_the_old_order_and_skip_chosen_ones():
    assert cs.segment_color_slots([None, None, None]) == ["seg0", "seg1", "seg2"]
    # A chosen palette colour is not given to an automatic segment too.
    assert cs.segment_color_slots(["seg1", None, None]) == ["seg1", "seg0", "seg2"]
    assert cs.segment_color_slots(["#AbCdEf", None]) == ["#abcdef", "seg0"]
    assert cs.segment_colors([None, "seg3"]) == [CHART["seg0"], CHART["seg3"]]
    for bad in ("seg9", "red", "#12345", 3, None):
        assert cs.normalize_segment_color(bad) is None


def test_setup_colors_normalised():
    raw = {"rows": [["Pre", 0, 10], ["Post", 10, 20], ["Late", 20, 30]],
           "colors": ["seg2", "nonsense"]}
    assert cs.normalize_compare_setup(raw)["colors"] == ["seg2", None, None]
    # A session saved before the colours: every segment automatic.
    raw.pop("colors")
    assert cs.normalize_compare_setup(raw)["colors"] == [None, None, None]


def _arrows(frame, text):
    return [w for w in _walk(frame) if isinstance(w, ctk.CTkButton) and w.cget("text") == text]


def test_moving_a_segment_reorders_the_comparison_shown(tab):
    app, frame = tab
    _run(app, frame, [("S1", 0, 300), ("S2", 300, 600), ("S3", 600, 900)])
    res = app.analysis.last_comparison
    hr = {s["label"]: s["hr_mean"] for s in res.segs}
    assert res.colors == ["seg0", "seg1", "seg2"]
    assert _arrows(frame, "▲")[0].cget("state") == "disabled"
    assert _arrows(frame, "▼")[-1].cget("state") == "disabled"

    app._compare_move_row(2, -1)                     # S3 above S2
    frame.update()
    assert app.analysis.last_comparison is res
    assert [s["label"] for s in res.segs] == ["S1", "S3", "S2"]
    assert {s["label"]: s["hr_mean"] for s in res.segs} == hr   # not recomputed
    assert res.colors == ["seg0", "seg2", "seg1"]               # each keeps its colour
    assert [r[0] for r in app.analysis.last_comparison_run["rows"]] == ["S1", "S3", "S2"]
    head = _table_head(frame)
    assert head.index("S1 (ref.)") < head.index("S3") < head.index("S2")
    from ecg.io.segment_export import comparison_frame
    assert list(comparison_frame(res).columns)[-2:] == ["Δ% S1→S3", "Δ% S1→S2"]
    setup = app._compare_setup_getter()
    assert [r[0] for r in setup["rows"]] == ["S1", "S3", "S2"]
    assert setup["colors"] == ["seg0", "seg2", "seg1"]

    # The reference stays the same segment wherever it goes.
    _ref_combo(frame)._dropdown_callback("S2 (reference)")
    frame.update()
    app._compare_move_row(2, -1)
    app._compare_move_row(1, -1)                     # S2 now first
    frame.update()
    assert [s["label"] for s in res.segs] == ["S2", "S1", "S3"]
    assert res.comps == [None, 0, 0]
    assert "S2 (ref.)" in _table_head(frame)


def test_chosen_colour_follows_everywhere(tab):
    app, frame = tab
    _run(app, frame, [("Pre", 0, 300), ("Post", 300, 600)])
    res = app.analysis.last_comparison
    app._compare_set_row_color(1, "#123456")
    frame.update()
    assert res.colors == ["seg0", "#123456"]
    import tkinter as tk
    tbl = next(w for w in _walk(frame) if isinstance(w, tk.Text))
    assert tbl.tag_cget("seg1", "foreground") == "#123456"
    assert CompareSegmentsMixin._compare_group_colors(res, "Pre", "Post") == (
        CHART["seg0"], "#123456")
    # A palette colour taken by Pre: Post, automatic, moves to the next free.
    app._compare_set_row_color(1, None)
    app._compare_set_row_color(0, "seg1")
    frame.update()
    assert res.colors == ["seg1", "seg0"]
    setup = cs.normalize_compare_setup(app._compare_setup_getter())
    assert setup["colors"] == ["seg1", None]
    # A new run keeps the colours chosen.
    _run(app, frame, [("Pre", 0, 300), ("Post", 300, 600)])
    assert app.analysis.last_comparison.colors == ["seg1", "seg0"]


def test_rows_do_not_move_while_a_comparison_runs(tab, monkeypatch):
    """A run lands in the order of the rows it started from: ▲ / ▼ wait."""
    app, frame = tab
    import threading

    class _Held:                                   # the worker never starts
        def __init__(self, target=None, daemon=None, **_kw):
            pass

        def start(self):
            pass
    monkeypatch.setattr(threading, "Thread", _Held)
    run = next(w for w in _walk(frame) if isinstance(w, ctk.CTkButton)
               and "Compare" in w.cget("text"))
    run.invoke()
    frame.update()
    assert all(b.cget("state") == "disabled" for b in _arrows(frame, "▲") + _arrows(frame, "▼"))
    labels = [r[0] for r in app._compare_setup_getter()["rows"]]
    app._compare_move_row(1, -1)
    assert [r[0] for r in app._compare_setup_getter()["rows"]] == labels
