"""The Breathing tab: found on opening (auto-tuned) once there are beats, its
tiles and figure, the CSV, the state on the tab bar, and the Breathing rows
it gives Compare segments (on the current peaks only)."""
from __future__ import annotations

import csv
import time
import tkinter as tk
from types import SimpleNamespace

import numpy as np
import pytest

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.ui.freshness import NOT_COMPUTED, OUT_OF_DATE, UP_TO_DATE
from tests.experimental.test_respiration import FS, _trace


class _Tabs:
    def __init__(self, page):
        self.page, self.states = page, {}

    def tab(self, _name):
        return self.page

    def get(self):
        return "Breathing"

    def set_state(self, name, state, reasons=()):
        self.states[name] = state


@pytest.fixture
def root():
    try:
        r = ctk.CTk()
    except tk.TclError:
        pytest.skip("no display")
    yield r
    for after_id in r.tk.splitlist(r.tk.call("after", "info")):
        r.tk.call("after", "cancel", after_id)
    r.destroy()


def _app(root, x, pk, t0=100.0):
    from ecg.ui.tab_breathing import BreathingTabMixin

    class App(BreathingTabMixin):
        pass
    app = App()
    page = ctk.CTkFrame(root)
    page.pack(fill="both", expand=True)
    app.tabs = _Tabs(page)
    app._slots = {}
    app.after = root.after
    app.signal = SimpleNamespace(raw=x, fs=FS, filepath="f.smr",
                                 time=None if x is None else t0 + np.arange(len(x)) / FS)
    app.detection = SimpleNamespace(rpeaks_ok=pk)
    app.analysis = SimpleNamespace(breathing=None, breathing_tuning=None, breathing_basis=None)
    app._build_tab_breathing_now()
    return app


def _wait(r, cond, sec=15.0):
    t = time.time()
    while time.time() - t < sec and not cond():
        r.update()
        time.sleep(0.02)


def test_found_on_opening_and_shown(root, tmp_path):
    x, pk, t_b = _trace(dur=40.0)
    app = _app(root, x, pk)
    assert app.tabs.states["Breathing"] == NOT_COMPUTED
    app._breathing_on_open()
    _wait(root, lambda: app.analysis.breathing is not None)
    res = app.analysis.breathing
    assert res is not None and abs(res.n - len(t_b)) <= 2
    assert app.analysis.breathing_tuning is not None
    assert float(app._br_ent["k"].get()) == app.analysis.breathing_tuning.k
    assert app.tabs.states["Breathing"] == UP_TO_DATE
    assert app._br_tiles["br_n"].value_label.cget("text") == str(res.n)
    assert "Auto-tuned" in app.lbl_br_tune.cget("text")
    # one view at a time: the trace (ECG + activity), the rate, the distributions
    assert len(app._slots["breathing"].fig.axes) == 2
    app._breathing_show("Rate over time")
    assert 1 <= len(app._slots["breathing"].fig.axes) <= 2
    app._breathing_show("Distributions")
    assert len(app._slots["breathing"].fig.axes) == 2
    app._breathing_show("Trace")
    p = tmp_path / "b.csv"
    assert app.write_breathing_csv(str(p)) == res.n
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    assert float(rows[0]["t_peak_s"]) > 100.0 and "large_burst" in rows[0]
    assert rows[0]["large_burst"] in ("", "to review", "kept", "excluded")
    assert rows[0]["breath_in_analysis"] == "yes" and rows[0]["interval_in_analysis"] == ""
    # stepping the trace view
    app._breathing_step(1.0)
    assert app._br_view == pytest.approx(10.0)
    # other peaks: out of date
    app.detection.rpeaks_ok = pk[:-3]
    app._refresh_breathing_tab()
    assert app.tabs.states["Breathing"] == OUT_OF_DATE
    assert "earlier peaks" in app.lbl_br_status.cget("text")


def test_says_what_is_missing(root):
    app = _app(root, None, None)
    app._run_breathing()
    assert "Open a recording" in app.lbl_br_status.cget("text")
    x, _pk, _ = _trace(dur=5.0)
    app.signal.raw = x
    app.detection.rpeaks_ok = np.array([], dtype=int)
    app._run_breathing()
    assert "Detect the beats" in app.lbl_br_status.cget("text")
    app.detection.rpeaks_ok = np.array([100, 500])
    app._br_ent["k"].delete(0, "end")
    app._br_ent["k"].insert(0, "x")
    app._run_breathing()
    assert "number" in app.lbl_br_status.cget("text")


def test_flagged_events_are_kept_until_excluded(root, tmp_path):
    from ecg.experimental import respiration as resp
    x, pk, _t_b = _trace(dur=40.0)
    app = _app(root, x, pk)
    app.analysis.breathing_review = []
    app._breathing_on_open()
    _wait(root, lambda: app.analysis.breathing is not None)
    res = app.analysis.breathing
    # a much bigger burst: flagged, kept in the analysis until excluded
    res.amplitude = np.asarray(res.amplitude, dtype=float).copy()
    res.amplitude[5] = 10 * float(np.median(res.amplitude))
    app._refresh_breathing_tab()
    cands = resp.candidates(res)
    n_flag = len(cands)
    assert [c["kind"] for c in cands].count("burst") >= 1
    assert "pauses" not in "".join(app._br_tiles)          # no pause / sigh tiles
    assert app._br_tiles["review"].value_label.cget("text") == str(n_flag)
    assert app._br_tiles["br_n"].value_label.cget("text") == str(res.n)
    assert app._br_check.winfo_manager()                   # the Review bar is shown
    app._breathing_goto_todo()
    c = app._breathing_cand()
    assert app._br_view == pytest.approx(max(0.0, (c["t"] + c["t_end"]) / 2 - 5.0), abs=0.01)
    burst = next(k for k in cands if k["kind"] == "burst")
    app._breathing_goto(0, cands.index(burst))
    app._breathing_decide(False)                           # excluded
    assert app._br_tiles["br_n"].value_label.cget("text") == str(res.n - 1)
    assert app._br_tiles["review"].value_label.cget("text") == str(n_flag - 1)
    assert "1 excluded" in app._br_tiles["review"].note_label.cget("text")
    app.write_breathing_csv(str(tmp_path / "b.csv"))
    rows = list(csv.DictReader(open(tmp_path / "b.csv", encoding="utf-8")))
    assert rows[burst["i"]]["large_burst"] == "excluded"
    assert rows[burst["i"]]["breath_in_analysis"] == "no"
    # Undo: to review again, back in the analysis
    app._breathing_goto(0, cands.index(burst))
    app._breathing_decide(None)
    assert resp.decision(burst, app.analysis.breathing_review) is None
    assert app._br_tiles["br_n"].value_label.cget("text") == str(res.n)


def test_only_the_annotations_are_drawn():
    # Spike2 marker channels and noisy regions crowded the breaths out:
    # Breathing draws the annotations alone.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ecg.ui.tab_breathing import _draw_events, _events

    app = SimpleNamespace(
        analysis=SimpleNamespace(
            annotations=[{"t_start": 2.0, "t_end": 4.0, "label": "CNO", "color": "#1F77B4"}],
            noise_regions=[{"t_start": 5.0, "t_end": 6.0, "note": "cable"}]),
        signal=SimpleNamespace(markers={"keyboard": [1.0, 3.0, 7.0]},
                               marker_codes={"keyboard": ["a", "b", "c"]}))
    ev = _events(app)
    assert set(ev) == {"ann"}
    fig, ax = plt.subplots()
    assert _draw_events(ax, ev, 0.0, 10.0) == 1
    assert [t.get_text().strip() for t in ax.texts] == ["CNO"]
    plt.close(fig)


def test_breaths_edited_on_the_trace(root, tmp_path):
    x, pk, t_b = _trace(dur=40.0)
    app = _app(root, x, pk)
    app._breathing_on_open()
    _wait(root, lambda: app.analysis.breathing is not None)
    n0 = app.analysis.breathing.n
    t_peak = float(app.analysis.breathing.t_peak[10])
    # Edit breaths on: a click on a breath's dot removes it
    app._toggle_breathing_edit()
    assert app._br_edit and app._br_which == "Trace"
    ev = SimpleNamespace(inaxes=object(), xdata=100.0 + t_peak, button=1)
    app._breathing_click(ev)
    assert app.analysis.breathing.n == n0 - 1
    assert app._br_tiles["br_n"].value_label.cget("text") == str(n0 - 1)
    assert "1 removed" in app.lbl_br_edits.cget("text")
    assert app.btn_br_edit_undo.winfo_manager()
    # ... a click there again adds it back (marked as added)
    app._breathing_click(ev)
    res = app.analysis.breathing
    assert res.n == n0 and res.manual.sum() == 1
    # the edits apply again after finding the breaths anew
    app._run_breathing()
    _wait(root, lambda: not app._br_busy)
    assert app.analysis.breathing.manual.sum() == 1
    app.write_breathing_csv(str(tmp_path / "b.csv"))
    with open(tmp_path / "b.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert sum(r["added_by_user"] == "yes" for r in rows) == 1
    # Undo: back to the removal alone, then to the breaths as found
    app._undo_breathing_edit()
    assert app.analysis.breathing.n == n0 - 1
    app._undo_breathing_edit()
    assert app.analysis.breathing.n == n0 and not app.btn_br_edit_undo.winfo_manager()
    # off: a click on the trace changes nothing
    app._toggle_breathing_edit()
    app._breathing_click(ev)
    assert app.analysis.breathing.n == n0


def test_rate_over_time_zooms_and_hides_the_median(root):
    x, pk, _t_b = _trace(dur=200.0)
    app = _app(root, x, pk)
    app._breathing_on_open()
    _wait(root, lambda: app.analysis.breathing is not None)
    app._breathing_show("Rate over time")
    assert app._br_rate_nav.winfo_manager()
    ax = app._slots["breathing"].fig.axes[0]
    assert ax.get_xlim() == pytest.approx((100.0, 100.0 + app.analysis.breathing.env_t[-1]),
                                          abs=0.5)
    assert any(t.get_text().strip() == "median" for t in ax.texts)
    # 2 min, around the trace last looked at (the start): 0–120 s
    app.br_rate_zoom.set("2 min")
    app._breathing_rate_zoom("2 min")
    ax = app._slots["breathing"].fig.axes[0]
    assert ax.get_xlim() == pytest.approx((100.0, 220.0), abs=0.5)
    app._breathing_rate_step(0.5)
    assert app._slots["breathing"].fig.axes[0].get_xlim() == pytest.approx((160.0, 280.0), abs=0.5)
    # the wheel: half the span, around the cursor
    app._breathing_scroll(SimpleNamespace(xdata=220.0, button="up"))
    assert app._slots["breathing"].fig.axes[0].get_xlim() == pytest.approx((190.0, 250.0), abs=0.5)
    assert app.br_rate_zoom.get() == ""
    # down to the whole recording again
    for _ in range(4):
        app._breathing_scroll(SimpleNamespace(xdata=220.0, button="down"))
    assert app._br_rate_span is None and not app._br_rate_steps[0].cget("state") == "normal"
    # the median line off
    app.chk_br_median.deselect()
    app._draw_breathing()
    ax = app._slots["breathing"].fig.axes[0]
    assert not any(t.get_text().strip() == "median" for t in ax.texts)
    # the Trace view hides the rate controls
    app._breathing_show("Trace")
    assert not app._br_rate_nav.winfo_manager()
