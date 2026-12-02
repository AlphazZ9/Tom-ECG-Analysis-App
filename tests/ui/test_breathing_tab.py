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
    assert len(app._slots["breathing"].fig.axes) >= 4
    p = tmp_path / "b.csv"
    assert app.write_breathing_csv(str(p)) == res.n
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    assert float(rows[0]["t_peak_s"]) > 100.0 and "sigh" in rows[0]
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
