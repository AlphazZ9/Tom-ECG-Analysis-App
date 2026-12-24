"""Compare segments tab, built for real on a stand-in app: no "Windows
around an event" card (the windows are typed, the comparison runs with no
event), the "Δ % against:" selector re-points the table, the comparison
text and the kept ComparisonResult without recomputing the segment
statistics, and the RR tachograms draw one panel per pair in Pairs mode."""
from __future__ import annotations

import time
import tkinter as tk
from types import SimpleNamespace

import numpy as np
import pytest

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.ui import compare_segments as cs
from ecg.ui.compare_segments import CompareSegmentsMixin

FS = 1000.0


def _walk(w):
    yield w
    for c in w.winfo_children():
        yield from _walk(c)


def _app(nav_pos: float = 450.0) -> SimpleNamespace:
    rng = np.random.default_rng(5)
    rr = np.r_[130 + 3 * rng.standard_normal(2500), 115 + 1.5 * rng.standard_normal(2500),
               122 + 2 * rng.standard_normal(2500)]
    rp = (np.r_[0, np.cumsum(np.round(rr))] + 500).astype(int)
    app = SimpleNamespace(
        _signal_flt=np.zeros(rp[-1] + 1000), _rpeaks_ok=rp, _fs=FS,
        _get_freq_bands=lambda: ((0.0, 0.15), (0.15, 1.5), (1.5, 5.0)),
        ent_subject=None, _bind_hover_tip=lambda *a, **k: None,
        analysis=SimpleNamespace(annotations=[], arrhythmia_events=[], last_comparison=None,
                                 last_comparison_basis=None),
        ui=SimpleNamespace(nav_pos=nav_pos),
        analysis_ctrl=SimpleNamespace(hrv_rr_bounds=lambda quiet=False: (40.0, 400.0),
                                      hrv_breaks=lambda rp_=None: None),
        signal=SimpleNamespace(filepath="x.mat"),
        _set_btn_enabled=lambda *a, **k: None,
        _SEGMENT_TABLE_METRICS=CompareSegmentsMixin._SEGMENT_TABLE_METRICS,
        _compare_built_for=("sig",),
    )
    return app


@pytest.fixture
def tab(monkeypatch):
    # The worker hands its result back with win.after(), which Tk refuses
    # from another thread without a running mainloop: run it inline here.
    class _Inline:
        def __init__(self, target=None, daemon=None, **_kw):
            self._target = target

        def start(self):
            self._target()
    import threading
    monkeypatch.setattr(threading, "Thread", _Inline)
    try:
        root = ctk.CTk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    frame = ctk.CTkFrame(root)
    frame.pack(fill="both", expand=True)
    app = _app()
    CompareSegmentsMixin._build_compare_segments(app, frame)
    yield app, frame
    # CTk's pending after() callbacks would fire on a destroyed root.
    for after_id in root.tk.splitlist(root.tk.call("after", "info")):
        root.tk.call("after", "cancel", after_id)
    root.destroy()


def _entries(frame):
    return [w for w in _walk(frame) if isinstance(w, ctk.CTkEntry)]


def _set(entry, text: str) -> None:
    entry.delete(0, "end")
    entry.insert(0, text)


def _run(app, frame, windows) -> None:
    """Type *windows* (label, lo, hi) into the segment rows and Compare."""
    add = next(w for w in _walk(frame) if isinstance(w, ctk.CTkButton)
               and "Add segment" in w.cget("text"))
    while sum(1 for e in _entries(frame) if e.cget("placeholder_text") == "Label") < len(windows):
        add.invoke()
    rows = [e for e in _entries(frame) if e.cget("placeholder_text") == "Label"]
    for lbl_e, (label, lo, hi) in zip(rows, windows):
        # The row's entries follow its label entry: label, from, to.
        kids = [c for c in lbl_e.master.winfo_children() if isinstance(c, ctk.CTkEntry)]
        _set(kids[0], label); _set(kids[1], f"{lo:g}"); _set(kids[2], f"{hi:g}")
    run = next(w for w in _walk(frame) if isinstance(w, ctk.CTkButton)
               and "Compare" in w.cget("text"))
    app.analysis.last_comparison = None
    run.invoke()
    t0 = time.time()
    while app.analysis.last_comparison is None and time.time() - t0 < 60:
        frame.update()
        time.sleep(0.02)
    frame.update()
    assert app.analysis.last_comparison is not None, "the comparison never finished"


def _ref_combo(frame):
    return next(w for w in _walk(frame) if isinstance(w, ctk.CTkComboBox)
                and any("(reference)" in str(v) for v in w.cget("values")))


def _table_text(frame) -> str:
    tbl = next(w for w in _walk(frame) if isinstance(w, tk.Text))
    return tbl.get("1.0", "end")


def _table_head(frame) -> str:
    """The column header line (Δ HR lines come first, above it)."""
    return next(ln for ln in _table_text(frame).split("\n") if ln.startswith("Metric"))


def test_no_event_or_template_card(tab):
    app, frame = tab
    texts = [str(w.cget("text")) for w in _walk(frame) if isinstance(w, ctk.CTkLabel)]
    assert not any("event" in t.lower() for t in texts)
    assert not any(t.strip() in ("Template:", "Artefact margin (s):", "Window (s):")
                   for t in texts)
    buttons = [str(w.cget("text")) for w in _walk(frame) if isinstance(w, ctk.CTkButton)]
    assert "Save as template…" not in buttons
    # The segment rows' entries, the block length and the Stim at entry of
    # the configurations row (relative to the stimulus, not to an event).
    assert all(e.cget("placeholder_text") in ("Label", None, "", "e.g. 1803")
               for e in _entries(frame))
    # Typed windows over the Detection view's position: no event, no template.
    # This drives the real _run_compare / _on_done path, real quality_flags
    # included (a wrong keyword there used to break every run).
    _run(app, frame, [("S1", 300, 600), ("S2", 600, 900)])
    res = app.analysis.last_comparison
    assert len(res.flags) == 2
    assert res.event is None and res.template == "" and res.artefact_margin_s is None
    assert not any("overlaps the event" in f for fl in res.flags for f in fl)
    from ecg.io.segment_export import summary_rows
    items = [k for k, _v in summary_rows(res)]
    assert "Template" not in items and "Event (s)" not in items
    assert "Artefact margin (s)" not in items


def test_reference_selector_repoints_without_recomputing(tab):
    app, frame = tab
    _run(app, frame, [("S1", 0, 300), ("S2", 300, 600), ("S3", 600, 900)])
    res = app.analysis.last_comparison
    assert res.comps == [None, 0, 0]                 # default: against the first
    head = _table_head(frame)
    assert "S1 (ref.)" in head and head.count("Δ %") == 2
    # The main measure heads the table: Δ HR of each comparison, bpm and %.
    lines = _table_text(frame).split("\n")
    assert lines[0].startswith("Δ HR  S2 vs S1:") and "bpm  (" in lines[0]
    assert lines[1].startswith("Δ HR  S3 vs S1:")
    cb = _ref_combo(frame)
    assert list(cb.cget("values")) == ["S1 (reference)", "S2 (reference)", "S3 (reference)",
                                       "Previous segment (pairwise)"]
    segs_before = res.segs
    hr_s3 = res.segs[2]["hr_mean"]

    cb._dropdown_callback("S2 (reference)")
    frame.update()
    assert app.analysis.last_comparison is res and res.segs is segs_before
    assert res.comps == [1, None, 1] and res.segs[2]["hr_mean"] == hr_s3
    assert len(res.cmps) == 2
    assert "S2 (ref.)" in _table_head(frame)
    from ecg.io.segment_export import comparison_frame
    assert list(comparison_frame(res).columns)[-2:] == ["Δ% S2→S1", "Δ% S2→S3"]
    assert app._last_seg_a is res.segs[1] and app._last_seg_b is res.segs[0]

    cb._dropdown_callback("Previous segment (pairwise)")
    frame.update()
    assert res.comps == [None, 0, 1]
    head = _table_head(frame)
    assert "Δ % vs S1" in head and "Δ % vs S2" in head
    texts = [w.cget("text") for w in _walk(frame) if isinstance(w, ctk.CTkLabel)]
    assert any("against the previous segment" in t for t in texts)

    # The choice is kept for the next run.
    _run(app, frame, [("S1", 0, 300), ("S2", 300, 600), ("S3", 600, 900)])
    assert app.analysis.last_comparison.comps == [None, 0, 1]


def test_duplicate_labels_stay_distinct_choices(tab):
    # Two segments with the same label: the selector used to keep only one
    # choice and _on_done raised StopIteration (no table drawn at all).
    app, frame = tab
    _run(app, frame, [("A", 0, 300), ("A", 300, 600), ("B", 600, 900)])
    res = app.analysis.last_comparison
    cb = _ref_combo(frame)
    vals = list(cb.cget("values"))
    assert vals[:3] == ["A: A (reference)", "B: A (reference)", "C: B (reference)"]
    assert cb.get() == "A: A (reference)"
    assert res.comps == [None, 0, 0]
    head = _table_head(frame)
    assert "A: A (ref.)" in head and "B: A" in head      # the table was drawn
    # Screen and exports name the same segments (the export tags A, B, C).
    cb._dropdown_callback("B: A (reference)")
    frame.update()
    assert res.comps == [1, None, 1]
    texts = [w.cget("text") for w in _walk(frame) if isinstance(w, ctk.CTkLabel)]
    # The selector names the reference itself; the block statistics under
    # the results name each comparison the same way.
    assert not any("Δ % against B: A" in t for t in texts)
    assert any("A: A vs B: A p = " in t for t in texts)
    from ecg.io.segment_export import comparison_frame
    assert list(comparison_frame(res).columns)[-2:] == ["Δ% B→A", "Δ% B→C"]


def test_reference_changed_while_running_is_followed(tab):
    # The selector stays usable while the worker runs: the finished run
    # must use the reference shown, not the one read when Compare was hit.
    app, frame = tab
    wins = [("S1", 0, 300), ("S2", 300, 600), ("S3", 600, 900)]
    _run(app, frame, wins)
    cb = _ref_combo(frame)
    run = next(w for w in _walk(frame) if isinstance(w, ctk.CTkButton)
               and "Compare" in w.cget("text"))
    app.analysis.last_comparison = None
    run.invoke()            # the inline worker queues _on_done with after(0)
    cb._dropdown_callback("S3 (reference)")
    t0 = time.time()
    while app.analysis.last_comparison is None and time.time() - t0 < 60:
        frame.update()
        time.sleep(0.02)
    frame.update()
    res = app.analysis.last_comparison
    assert res.comps == [2, 2, None]
    assert cb.get() == "S3 (reference)"
    assert "S3 (ref.)" in _table_head(frame)
    assert len(res.cmps) == 2


def test_pairs_mode_draws_one_tachogram_panel_per_pair(tab, monkeypatch):
    app, frame = tab
    drawn = []
    real = cs.draw_rr_tachograms

    def _spy(fig, segs, colors, comparators=None, names=None, quantity="rr"):
        axes = real(fig, segs, colors, comparators, names, quantity)
        drawn.append(axes)
        return axes
    monkeypatch.setattr(cs, "draw_rr_tachograms", _spy)
    # Inside the ~919 s recording (7500 beats of ~122 ms).
    wins = [("Pre 1", 0, 150), ("Post 1", 150, 300), ("Pre 2", 300, 450),
            ("Post 2", 450, 600), ("Pre 3", 600, 750)]
    _run(app, frame, wins)
    assert len(drawn[-1]) == 1                      # against the first: one plot
    cb = _ref_combo(frame)
    cb._dropdown_callback("Pairs (2 vs 1, 4 vs 3, 6 vs 5)")
    frame.update()
    axes = drawn[-1]                                # the view followed the selector
    assert [a.get_title(loc="left") for a in axes] == [
        "Post 1 vs Pre 1", "Post 2 vs Pre 2", "Pre 3"]
    # The card grew to give each panel its row.
    heights = {int(w.cget("height")) for w in _walk(frame) if isinstance(w, ctk.CTkFrame)}
    assert cs._YBAR_H + 3 * cs._TACHO_ROW_H in heights
    cb._dropdown_callback("Pre 1 (reference)")
    frame.update()
    assert len(drawn[-1]) == 1



def test_breathing_rows_once_breaths_are_found(tab):
    """Breaths found on the current peaks (Breathing tab): a Breathing
    section in the table, its values per segment, and in the export."""
    from ecg.experimental.respiration import Breaths
    app, frame = tab
    _run(app, frame, [("S1", 0, 300), ("S2", 300, 600)])
    assert "BREATHING" not in _table_text(frame)
    # 2 Hz breathing during S1, 3 Hz during S2
    t = np.r_[np.arange(0.25, 300, 0.5), np.arange(300.2, 600, 1 / 3)]
    n = len(t)
    app.analysis.breathing = Breaths(
        t_peak=t, t_on=t - 0.05, t_off=t + 0.05, prominence=np.ones(n), env_t=np.array([0., 600.]),
        envelope=np.zeros(2), smooth=np.zeros(2), dominant_hz=2.0, amplitude=np.ones(n))
    app.detection = SimpleNamespace(rpeaks_ok=app._rpeaks_ok)
    from ecg.experimental.respiration import peaks_basis
    app.analysis.breathing_basis = peaks_basis(app._rpeaks_ok)
    app._refresh_compare_breathing()
    txt = _table_text(frame)
    assert "BREATHING" in txt and "Breathing rate (median)" in txt
    res = app.analysis.last_comparison
    assert res.segs[0]["br_rate"] == pytest.approx(120, abs=0.5)
    assert res.segs[1]["br_rate"] == pytest.approx(180, abs=0.5)
    assert ("br_rate", "Breathing rate (median)", "/min") in list(res.metrics)
    from ecg.io.segment_export import comparison_frame
    assert any("Breathing rate" in str(v) for v in comparison_frame(res).iloc[:, 0])
    # the Breathing view: each segment's breathing rate, end to end
    s0, s1 = res.segs
    assert np.all((s0["t_br"] >= 0) & (s0["t_br"] < 300)) and len(s1["br_trend"]) > 100
    assert np.nanmedian(s1["br_trend"]) == pytest.approx(180, abs=1)
    from matplotlib.figure import Figure
    from ecg.ui.compare_segments import draw_rr_tachograms
    fig = Figure()
    axes = draw_rr_tachograms(fig, res.segs, ["b", "r"], quantity="br")
    assert axes[0].get_ylabel() == "Breaths / min"
    assert len(axes[0].lines) >= 4                 # each breath + the trend, per segment
    # breaths found on other peaks: not used for a new run
    app.analysis.breathing_basis = (3, 0)
    _run(app, frame, [("S1", 0, 300), ("S2", 300, 600)])
    assert "br_rate" not in app.analysis.last_comparison.segs[0]
    assert "t_br" not in app.analysis.last_comparison.segs[0]
    fig = Figure()
    ax = draw_rr_tachograms(fig, app.analysis.last_comparison.segs, ["b", "r"], quantity="br")[0]
    assert "open the Breathing tab" in ax.texts[0].get_text()


def test_compare_measures_the_intervals_first_then_shows_the_amplitudes(tab, monkeypatch):
    """Intervals not yet measured: Compare runs the delineation first (once),
    then the comparison, whose table and Δ % carry PR, QRS and the median
    wave amplitudes of each segment (T hidden while QT is not reported)."""
    import pandas as pd
    from ecg.core import models
    monkeypatch.setattr(models, "QT_REPORTED", False)
    app, frame = tab
    t = np.arange(1.0, 599.0, 0.5)
    late = t >= 300
    ivl = pd.DataFrame({"R_peak_s": t, "PR_ms": np.where(late, 38.0, 35.0),
                        "QRS_ms": np.full(len(t), 14.0),
                        "P_amp": np.full(len(t), 0.1), "R_amp": np.where(late, 1.5, 1.0),
                        "S_amp": np.full(len(t), -0.3), "J_amp": np.full(len(t), 0.05),
                        "T_amp": np.full(len(t), 0.2)})
    calls = []

    def run_intervals(then=None):
        calls.append(1)
        app.analysis.results["intervals"] = ivl
        then()
        return True

    app.analysis.results = {"intervals": None}
    app.analysis_ctrl.run_intervals = run_intervals
    app._compare_signature = lambda: ("sig",)
    _run(app, frame, [("Pre", 0, 300), ("Post", 300, 600)])
    assert calls == [1]
    res = app.analysis.last_comparison
    keys = [m[0] for m in res.metrics]
    assert {"pr_median", "qrs_median", "p_amp", "r_amp", "s_amp", "j_amp"} <= set(keys)
    assert "t_amp" not in keys
    assert res.segs[0]["r_amp"] == pytest.approx(1.0)
    assert res.segs[1]["r_amp"] == pytest.approx(1.5)
    txt = _table_text(frame)
    assert "R amplitude (median)" in txt and "T amplitude" not in txt
    from ecg.io.segment_export import delta_frame
    d = delta_frame(res)
    row = d[d.iloc[:, 0].astype(str).str.startswith("R amplitude")]
    assert float(row.iloc[0, 1]) == pytest.approx(50.0)
    # measured now: a second Compare does not measure again
    _run(app, frame, [("Pre", 0, 300), ("Post", 300, 600)])
    assert calls == [1]
