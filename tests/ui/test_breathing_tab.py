"""The Breathing tab: found on opening (auto-tuned) once there are beats, its
tiles and figure, the CSV, the state on the tab bar, and the Breathing rows
it gives Compare segments (on the current peaks only)."""
from __future__ import annotations

import csv
import gc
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
    # The variables and images of earlier tests' windows, freed here: freed
    # by the garbage collector in the thread that looks for the breaths, each
    # waits 1 s for a main loop that no test runs, and _wait gave up.
    gc.collect()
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
        # The shell's state label beside a compute button (ContextStripMixin).
        def _add_compute_state(self, btn, source):
            self.compute_states = getattr(self, "compute_states", []) + [(btn, source)]
    app = App()
    page = ctk.CTkFrame(root)
    page.pack(fill="both", expand=True)
    app.tabs = _Tabs(page)
    app._slots = {}
    app.after = root.after
    app.after_cancel = root.after_cancel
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


def test_the_doubts_are_shown_and_a_noise_stretch_settles_them(root, tmp_path):
    from ecg.experimental import respiration as resp
    x, pk, _t_b = _trace(dur=40.0)
    app = _app(root, x, pk)
    app._breathing_on_open()
    _wait(root, lambda: app.analysis.breathing is not None)
    res = app.analysis.breathing
    # a much bigger burst: a doubt, in the analysis all the same
    res.amplitude = np.asarray(res.amplitude, dtype=float).copy()
    res.amplitude[5] = 10 * float(np.median(res.amplitude))
    app._refresh_breathing_tab()
    cands = resp.candidates(res)
    n_flag = len(cands)
    assert [c["kind"] for c in cands].count("burst") >= 1
    assert app._br_tiles["review"].value_label.cget("text") == str(n_flag)
    assert app._br_tiles["br_n"].value_label.cget("text") == str(res.n)
    assert app._br_check.winfo_manager()                   # the Doubts bar is shown
    # no keep / exclude any more: the bar only shows where the doubts are
    assert not hasattr(app, "btn_br_yes") and not hasattr(app, "_breathing_decide")
    app._breathing_goto_todo()
    c = app._breathing_cand()
    assert app._br_view == pytest.approx(max(0.0, (c["t"] + c["t_end"]) / 2 - 5.0), abs=0.01)
    burst = next(k for k in cands if k["kind"] == "burst")
    app._breathing_goto(0, cands.index(burst))
    # Annotate Noise: a drag over the burst
    app._set_breathing_annotate("Noise")
    assert app._br_noise and not app._br_edit and app._br_which == "Trace"
    ax = app._slots["breathing"].fig.axes[0]
    press = SimpleNamespace(inaxes=ax, xdata=100.0 + burst["t"] - 0.02, button=1)
    app._breathing_click(press)
    app._breathing_hover(SimpleNamespace(inaxes=ax, xdata=100.0 + burst["t_end"] + 0.02))
    app._breathing_release(SimpleNamespace(inaxes=ax, xdata=100.0 + burst["t_end"] + 0.02))
    assert resp.noise_spans(app.analysis.breathing_edits)
    assert app._br_tiles["br_n"].value_label.cget("text") == str(res.n - 1)
    assert app._br_tiles["review"].value_label.cget("text") == str(n_flag - 1)
    assert "1 in noise" in app._br_tiles["review"].note_label.cget("text")
    assert "1 noise" in app.lbl_br_edits.cget("text")
    app.write_breathing_csv(str(tmp_path / "b.csv"))
    rows = list(csv.DictReader(open(tmp_path / "b.csv", encoding="utf-8")))
    assert rows[burst["i"]]["large_burst"] == "in noise"
    assert rows[burst["i"]]["breath_in_analysis"] == "no"
    # a click on the noise stretch removes it
    mid = 100.0 + (burst["t"] + burst["t_end"]) / 2
    app._breathing_click(SimpleNamespace(inaxes=ax, xdata=mid, button=1))
    app._breathing_release(SimpleNamespace(inaxes=ax, xdata=mid))
    assert resp.noise_spans(app.analysis.breathing_edits) == []
    assert app._br_tiles["br_n"].value_label.cget("text") == str(res.n)
    # ... and Undo brings it back
    app._breathing_click(press)
    app._breathing_release(SimpleNamespace(inaxes=ax, xdata=100.0 + burst["t_end"] + 0.02))
    app._breathing_click(SimpleNamespace(inaxes=None, xdata=None, button=1))
    app._undo_breathing_edit()
    assert resp.noise_spans(app.analysis.breathing_edits) == []
    app._set_breathing_annotate("Off")
    assert not app._br_noise


def test_an_older_session_s_decisions_become_noise(root):
    from ecg.experimental import respiration as resp
    x, pk, _t_b = _trace(dur=40.0)
    app = _app(root, x, pk)
    app._breathing_on_open()
    _wait(root, lambda: app.analysis.breathing is not None)
    res = app.analysis.breathing
    res.amplitude = np.asarray(res.amplitude, dtype=float).copy()
    res.amplitude[5] = 10 * float(np.median(res.amplitude))
    burst = next(c for c in resp.candidates(res) if c["kind"] == "burst")
    app.analysis.breathing_review = [{"kind": "burst", "t": burst["t"], "ok": False}]
    app._refresh_breathing_tab()
    assert app.analysis.breathing_review == []
    assert len(resp.noise_spans(app.analysis.breathing_edits)) == 1
    assert app._br_tiles["br_n"].value_label.cget("text") == str(res.n - 1)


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


def test_the_edit_is_previewed_under_the_mouse(root):
    from ecg.ui.hover_layer import layer_for
    x, pk, t_b = _trace(dur=40.0)
    app = _app(root, x, pk)
    app._breathing_on_open()
    _wait(root, lambda: app.analysis.breathing is not None)
    res = app.analysis.breathing
    lay = layer_for(app._slots["breathing"])
    draws = []
    app._slots["breathing"].canvas.mpl_connect("draw_event", lambda e: draws.append(1))
    ax = app._slots["breathing"].fig.axes[1]
    on_breath = SimpleNamespace(inaxes=ax, xdata=100.0 + float(res.t_peak[4]))
    app._breathing_hover(on_breath)
    assert not lay.shown                         # Edit breaths off: nothing
    app._toggle_breathing_edit()
    root.update()
    draws.clear()
    app._breathing_hover(on_breath)
    root.update()
    assert lay.shown and lay._key[0] == "remove"
    texts = [a.get_text() for a in lay._artists if hasattr(a, "get_text")]
    assert "click: remove this breath" in texts
    gap = float(res.t_peak[4] + res.t_peak[5]) / 2
    app._breathing_hover(SimpleNamespace(inaxes=ax, xdata=100.0 + gap))
    root.update()
    assert lay._key[0] in ("add", "exists") and draws == []
    # off the axes, or Edit breaths off: gone
    app._breathing_hover(SimpleNamespace(inaxes=None, xdata=None))
    assert not lay.shown
    app._breathing_hover(on_breath)
    app._toggle_breathing_edit()
    assert not lay.shown


def test_an_annotation_draws_the_figure_once(root):
    from ecg.experimental import respiration as resp
    x, pk, _t_b = _trace(dur=40.0)
    app = _app(root, x, pk)
    app._breathing_on_open()
    _wait(root, lambda: app.analysis.breathing is not None)
    res = app.analysis.breathing
    calls = []
    slot = app._slots["breathing"]
    real = slot.update
    slot.update = lambda fn: (calls.append(1), real(fn))
    assert app._breathing_noise_at(float(res.t_peak[3]) - 0.05, float(res.t_peak[3]) + 0.05)
    app._after_breathing_edit()
    assert len(calls) == 1
    assert resp.kept(app.analysis.breathing, app._breathing_review())[2] == 1
    # the heart-breathing tile follows a moment later, then is kept
    _wait(root, lambda: getattr(app, "_br_cp_after", None) is None, 5.0)
    assert app._br_tiles["rsa_bpm"].value_label.cget("text") != "—"
    assert app._br_tiles["br_hf_ms2"].value_label.cget("text") != "—"


def test_the_status_of_lf_hf_says_where_the_breathing_is():
    """43 breaths / min: in LF, said before how far HF can be measured."""
    import pandas as pd
    from ecg.ui.analysis_controller import AnalysisController
    fd = pd.DataFrame({"HRV_LFn": [0.9], "HRV_HFn": [0.1], "HRV_LFHF": [9.0]})
    fd.attrs.update(method="x", mean_hr_bpm=424.0, bands=[[0, .4], [.4, 1.5], [1.5, 5.]])
    status = AnalysisController._freq_status
    assert "Breathing at 0.72 Hz (43/min) is in the LF band" in status(fd, breaths_per_min=43.0)[0]
    assert "HF measurable up to 3.53 Hz" in status(fd, breaths_per_min=120.0)[0]
    assert "Breathing" not in status(fd)[0]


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


def test_settings_from_the_session_are_used_on_opening(root):
    x, pk, _t_b = _trace(dur=40.0)
    app = _app(root, x, pk)
    app.analysis.breathing_settings = {"band": [140.0, 880.0], "blank_ms": [16.0, 33.0],
                                       "k": 0.6, "tuned": True}
    app.analysis.breathing_edits = [{"op": "add", "t": 1.0}]
    app._breathing_on_open()
    _wait(root, lambda: app.analysis.breathing is not None)
    assert app.analysis.breathing_tuning is None              # not auto-tuned again
    assert float(app._br_ent["lo"].get()) == 140.0 and float(app._br_ent["k"].get()) == 0.6
    assert "from the saved session" in app.lbl_br_tune.cget("text")
    assert app.analysis.breathing_settings["tuned"] is True
    assert app.analysis.breathing.manual.sum() <= 1
    assert app._br_subtract.get() is False                    # found by blanking then
    assert app.analysis.breathing_settings["subtract"] is False


def test_the_possible_breath_by_keyboard(root):
    from ecg.experimental import respiration as resp
    x, pk, t_b = _trace(dur=40.0, breath_hz=1.0, seed=7)
    x0, _p, _t = _trace(dur=40.0, breath_hz=1.0, seed=7, amp=0.0)
    weak = float(t_b[20])
    a, b = int((weak - 0.06) * FS), int((weak + 0.06) * FS)
    x[a:b] = x0[a:b] + 0.12 * (x[a:b] - x0[a:b])       # one burst too weak to be found
    app = _app(root, x, pk)
    app.analysis.breathing_review = []
    app.analysis.breathing_edits = []
    app._br_subtract.set(False)       # blanked: the weak burst stays a doubt
    app._run_breathing()
    _wait(root, lambda: app.analysis.breathing is not None)
    res = app.analysis.breathing
    n0 = res.n
    cands = resp.candidates(res)
    i = next(j for j, c in enumerate(cands) if c.get("maybe") is not None)
    app._breathing_goto(0, i)
    assert app.btn_br_maybe.winfo_manager()                # offered on the bar
    app._breathing_key("a")                                 # A: add it
    assert app.analysis.breathing.n == n0 + 1
    assert app.analysis.breathing.manual.sum() == 1
    assert not any(c.get("maybe") for c in resp.candidates(app.analysis.breathing))
    # the other keys do nothing; ◀ ▶ walk the doubts
    app.analysis.breathing.amplitude = np.asarray(app.analysis.breathing.amplitude, float).copy()
    app.analysis.breathing.amplitude[5] = 10 * float(np.median(app.analysis.breathing.amplitude))
    app._refresh_breathing_tab()
    app._breathing_goto_todo()
    i0 = app._br_cand_i
    for k in "keu":
        app._breathing_key(k)
    assert app._breathing_edits() and resp.noise_spans(app._breathing_edits()) == []
    app._breathing_key("Right")
    assert app._br_cand_i == (i0 + 1) % len(resp.candidates(app.analysis.breathing))


def test_around_events_and_the_hr_swing_tile(root, tmp_path):
    # 1 Hz breathing, 2 Hz for 20 s after each of three stimulations
    off, xs, pks, onsets = 0, [], [], []
    for i, (dur, hz) in enumerate([(40, 1.0), (20, 2.0), (40, 1.0), (20, 2.0), (40, 1.0),
                                   (20, 2.0), (40, 1.0)]):
        x, pk, _t = _trace(dur=float(dur), breath_hz=hz, seed=i)
        if hz == 2.0:
            onsets.append(off / FS)
        xs.append(x)
        pks.append(pk + off)
        off += len(x)
    x, pk = np.concatenate(xs), np.concatenate(pks)
    app = _app(root, x, pk)
    app.analysis.annotations = [{"t_start": 100.0 + o, "t_end": 100.0 + o + 20.0,
                                 "label": "STIM", "color": "#D62728"} for o in onsets]
    app._breathing_on_open()
    _wait(root, lambda: app.analysis.breathing is not None, 30.0)
    # the HR swing tile is filled (the synthetic heart has no RSA: ~0)
    assert app._br_tiles["rsa_bpm"].value_label.cget("text") != "—"
    app._breathing_show("Around events")
    assert app._br_evt_nav.winfo_manager()
    assert list(app.cb_br_evt.cget("values")) == ["All", "STIM"]
    app._br_evt_ent["pre"].delete(0, "end")
    app._br_evt_ent["pre"].insert(0, "15")
    app._br_evt_ent["post"].delete(0, "end")
    app._br_evt_ent["post"].insert(0, "15")
    app._draw_breathing()
    fig = app._slots["breathing"].fig
    assert len(fig.axes) == 2
    assert "Breathing rate: 60 → 1" in fig.axes[0].get_title(loc="left")
    n = app._export_breathing_events_csv(str(tmp_path / "ev.csv"))
    assert n == 3
    rows = list(csv.DictReader(open(tmp_path / "ev.csv", encoding="utf-8")))
    assert float(rows[0]["br_change"]) > 40 and rows[0]["label"] == "STIM"
    # without annotations: says so
    app.analysis.annotations = []
    app._draw_breathing()
    assert not app._slots["breathing"].fig.axes[0].axison
    app._breathing_show("Trace")
    assert not app._br_evt_nav.winfo_manager()


def test_the_rate_median_leaves_the_excluded_intervals_out(monkeypatch):
    """The dashed median of the rate is of the rates drawn: the excluded
    intervals are in neither (here the slow first half, excluded)."""
    from matplotlib.figure import Figure
    from ecg.experimental import respiration as resp
    from ecg.ui.tab_breathing import draw_rate
    t = np.concatenate([np.arange(0.0, 81.0, 1.0), 80.0 + np.arange(0.5, 20.0, 0.5)])
    n = len(t)
    res = resp.Breaths(t_peak=t, t_on=t - 0.05, t_off=t + 0.05, prominence=np.ones(n),
                       env_t=np.arange(0, 101.0, 0.01), envelope=np.zeros(10100),
                       smooth=np.zeros(10100), dominant_hz=1.5, amplitude=np.ones(n))
    i_ok = np.ones(n - 1, bool)
    i_ok[:80] = False                                 # the 60 /min part excluded
    monkeypatch.setattr(resp, "kept", lambda r, review: (np.ones(n, bool), i_ok, 80))
    fig = Figure()
    draw_rate(fig, res, t0=0.0, review=[{"x": 1}])
    line = next(l for l in fig.axes[0].lines if l.get_linestyle() == "--")
    assert line.get_ydata()[0] == pytest.approx(120.0)
    assert res.rate_bpm == pytest.approx(60.0)        # the old line: all intervals


def test_a_toolbar_zoom_click_on_the_rate_is_not_a_selection(root):
    """With the toolbar's zoom or pan on, a click on the rate is the
    toolbar's: the view stays on the rate."""
    x, pk, _t_b = _trace(dur=200.0)
    app = _app(root, x, pk)
    app._breathing_on_open()
    _wait(root, lambda: app.analysis.breathing is not None)
    app._breathing_show("Rate over time")
    tb = app._slots["breathing"]._toolbar
    tb.zoom()                                       # zoom mode on
    try:
        app._breathing_click(SimpleNamespace(inaxes=object(), xdata=150.0, button=1))
        assert app._br_which == "Rate over time"
    finally:
        tb.zoom()                                   # off again
    app._breathing_click(SimpleNamespace(inaxes=object(), xdata=150.0, button=1))
    assert app._br_which == "Trace"


def test_the_trace_window_is_set_by_the_buttons_and_the_wheel(root):
    x, pk, _t_b = _trace(dur=200.0)
    app = _app(root, x, pk)
    app._breathing_on_open()
    _wait(root, lambda: app.analysis.breathing is not None)
    app._br_view = 50.0
    app._draw_breathing()
    assert app.br_view_zoom.get() == "10 s"
    ax = app._slots["breathing"].fig.axes[0]
    assert ax.get_xlim()[1] - ax.get_xlim()[0] == pytest.approx(10.0, abs=0.01)
    # a button: the middle of the view stays where it was
    app._breathing_view_zoom("2 s")
    assert app._br_view == pytest.approx(54.0)
    ax = app._slots["breathing"].fig.axes[0]
    assert ax.get_xlim() == pytest.approx((154.0, 156.0), abs=0.01)
    # ◀ ▶ move one window
    app._breathing_step(1.0)
    assert app._br_view == pytest.approx(56.0)
    # the wheel: zoom out around the time under the cursor, which stays put
    app._breathing_scroll(SimpleNamespace(xdata=156.5, button="down"))
    assert app._breathing_width() == pytest.approx(4.0)
    assert app._br_view == pytest.approx(55.5)     # 156.5 s stays a quarter in
    assert app.br_view_zoom.get() in (None, "")         # no button for 4 s
    for _ in range(10):
        app._breathing_scroll(SimpleNamespace(xdata=156.5, button="down"))
    assert app._breathing_width() == pytest.approx(120.0)      # at most 2 min
    for _ in range(10):
        app._breathing_scroll(SimpleNamespace(xdata=156.5, button="up"))
    assert app._breathing_width() == pytest.approx(1.0)        # at least 1 s
    assert "one window" in app.lbl_br_view.cget("text")


def test_a_wide_trace_is_drawn_from_min_and_max():
    from ecg.ui.tab_breathing import _minmax
    t = np.arange(100_000) / 1000.0
    y = np.sin(t)
    y[54_321] = 9.0                       # a spike: kept
    tt, yy = _minmax(t, y, n=2000)
    assert len(yy) <= 2000 and yy.max() == 9.0 and yy.min() == pytest.approx(y.min(), abs=1e-6)
    assert np.all(np.diff(tt) >= 0)
    assert _minmax(t[:500], y[:500], n=2000)[1] is not None


def test_a_noise_stretch_finds_the_breaths_again_without_it(root):
    x, pk, _t_b = _trace(dur=40.0)
    app = _app(root, x, pk)
    app.analysis.breathing_review = []
    app.analysis.breathing_edits = []
    app._run_breathing()
    _wait(root, lambda: app.analysis.breathing is not None)
    first = app.analysis.breathing_detected
    assert app.analysis.breathing_settings["subtract"] is True       # the default now
    assert np.any((first.t_peak > 10.0) & (first.t_peak < 14.0))
    assert app._breathing_noise_at(10.0, 14.0)
    app._after_breathing_edit()
    _wait(root, lambda: app.analysis.breathing_detected is not first)
    again = app.analysis.breathing_detected
    assert again is not first
    assert not np.any((again.t_peak >= 10.0) & (again.t_peak <= 14.0))
    assert app._br_noise_used == [(10.0, 14.0)]


def test_the_edit_bar_says_how_much_correcting_was_needed(root):
    x, pk, _t_b = _trace(dur=40.0)
    app = _app(root, x, pk)
    app.analysis.breathing_review = []
    app.analysis.breathing_edits = []
    app._run_breathing()
    _wait(root, lambda: app.analysis.breathing is not None)
    assert "detection found" not in app.lbl_br_edits.cget("text")
    t = float(app.analysis.breathing.t_peak[5])
    app._edit_breath_at(t)                                      # one removed
    text = app.lbl_br_edits.cget("text")
    assert "detection found 100 % of your breaths" in text and "% of its own kept" in text


def test_opening_the_tab_again_keeps_the_figure_drawn(root):
    """Opening the tab redrew the whole figure each time (~0.15 s); it is
    drawn again only when what it shows changed while the tab was away."""
    x, pk, _t_b = _trace(dur=40.0)
    app = _app(root, x, pk)
    app._breathing_on_open()
    _wait(root, lambda: app.analysis.breathing is not None)
    calls = []
    slot = app._slots["breathing"]
    real = slot.update
    slot.update = lambda fn: (calls.append(1), real(fn))
    app._breathing_on_open()                  # nothing changed: kept
    assert calls == []
    app._br_view = 10.0                       # the view moved meanwhile: drawn
    app._breathing_on_open()
    assert len(calls) == 1
    app._breathing_on_open()
    assert len(calls) == 1
    app.analysis.annotations = [{"t_start": 12.0, "t_end": 14.0, "label": "inj"}]
    app._breathing_on_open()                  # an annotation added: drawn
    assert len(calls) == 2
    app.analysis.annotations[0]["label"] = "stim"   # changed in place: drawn
    app._breathing_on_open()
    assert len(calls) == 3
    app._draw_breathing()                     # an explicit draw always draws
    assert len(calls) == 4


def test_swing_vs_rate_draws_the_points_and_the_line():
    """One point per breath cycle, the straight line through them, and the
    slope said in the legend: the swing follows the breathing rate on its
    own, so a conclusion drawn on the swing alone needs this graph."""
    from matplotlib.figure import Figure
    from ecg.experimental.breath_hr import Coupling
    from ecg.ui.tab_breathing import draw_swing_vs_rate

    rate = np.linspace(60.0, 180.0, 40)
    swing = 40.0 - 0.15 * rate                 # slower breathing, bigger swing
    cp = Coupling(rsa_bpm=float(np.median(swing)), rsa_pct=5.0, n_cycles=len(swing),
                  lag_s=float("nan"), lag_r=float("nan"),
                  per_cycle=swing, per_cycle_rate=rate)
    fig = Figure()
    draw_swing_vs_rate(fig, cp)
    ax = fig.axes[0]
    points = next(l for l in ax.lines if l.get_linestyle() == "None")
    assert len(points.get_xdata()) == 40
    assert "rho = -1.00" in ax.get_title(loc="left")
    # The warning rides on the x label, since |rho| >= 0.3.
    assert "same rate" in ax.get_xlabel()
    labels = [l.get_label() for l in ax.lines]
    assert any("-0.15 bpm per breath/min" in str(s) for s in labels)
    assert ax.get_xlabel().startswith("That cycle's breathing rate")


def test_swing_vs_rate_keeps_the_axis_on_the_bulk():
    """A cycle holding a missed beat swings by hundreds of bpm. It must not
    flatten the rest: the axis stays on the bulk and the title counts what
    it left outside, and the rank correlation is not decided by it."""
    from matplotlib.figure import Figure
    from ecg.experimental.breath_hr import Coupling
    from ecg.ui.tab_breathing import draw_swing_vs_rate

    rng = np.random.default_rng(0)
    rate = np.linspace(40.0, 90.0, 200)
    swing = 8.0 + rng.normal(0.0, 1.0, 200)
    swing[5], swing[150] = 450.0, 380.0        # two beats missed
    cp = Coupling(rsa_bpm=8.0, rsa_pct=5.0, n_cycles=200, lag_s=float("nan"),
                  lag_r=float("nan"), per_cycle=swing, per_cycle_rate=rate)
    fig = Figure()
    draw_swing_vs_rate(fig, cp)
    ax = fig.axes[0]
    assert ax.get_ylim()[1] < 50.0             # not 450
    assert "2 above the axis" in ax.get_title(loc="left")
    assert "little dependence" in ax.get_xlabel()
    # Every point is still drawn, the axis alone is cut.
    assert len(next(l for l in ax.lines if l.get_linestyle() == "None").get_xdata()) == 200


def test_swing_vs_rate_says_when_there_is_nothing_to_show():
    from matplotlib.figure import Figure
    from ecg.experimental.breath_hr import Coupling
    from ecg.ui.tab_breathing import SWING_MIN_CYCLES, draw_swing_vs_rate

    fig = Figure()
    draw_swing_vs_rate(fig, None, "Detect the beats first.")
    assert "Detect the beats first." in fig.axes[0].texts[0].get_text()

    few = np.arange(3, dtype=float) + 1.0
    cp = Coupling(rsa_bpm=1.0, rsa_pct=1.0, n_cycles=3, lag_s=float("nan"),
                  lag_r=float("nan"), per_cycle=few, per_cycle_rate=few * 30.0)
    fig = Figure()
    draw_swing_vs_rate(fig, cp)
    assert f"Fewer than {SWING_MIN_CYCLES}" in fig.axes[0].texts[0].get_text()
