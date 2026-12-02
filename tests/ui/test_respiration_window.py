"""The experimental breathing window: finds the bursts of the recording open
(read only), draws them, writes them as CSV; says what is missing when no
recording or no beats."""
from __future__ import annotations

import csv
import time
import tkinter as tk
from types import SimpleNamespace

import numpy as np
import pytest

import customtkinter as ctk  # type: ignore[import-untyped]

from tests.experimental.test_respiration import FS, _trace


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


def _app(x, pk, t0=100.0):
    return SimpleNamespace(
        signal=SimpleNamespace(raw=x, fs=FS, time=None if x is None else t0 + np.arange(len(x)) / FS),
        detection=SimpleNamespace(rpeaks_ok=pk))


def _wait(r, cond, sec=10.0):
    t = time.time()
    while time.time() - t < sec and not cond():
        r.update()
        time.sleep(0.02)


def test_finds_draws_and_exports(root, tmp_path):
    from ecg.ui.experimental_respiration import RespirationWindow
    x, pk, t_b = _trace(dur=30.0)
    x0 = x.copy()
    w = RespirationWindow(root, _app(x, pk))
    _wait(root, lambda: w._res is not None)
    assert w._res is not None and abs(w._res.n - len(t_b)) <= 2
    assert "breaths" in w._lbl.cget("text") and "/min" in w._lbl.cget("text")
    # opened auto-tuned: the settings chosen are written in the entries
    assert w._tuning is not None and "Auto-tuned" in w._lbl_tune.cget("text")
    assert float(w._ent["lo"].get()) == w._tuning.band[0]
    assert float(w._ent["k"].get()) == w._tuning.k
    assert np.array_equal(x, x0)                        # the trace is not changed
    assert len(w.slot.fig.axes) == 3
    p = tmp_path / "b.csv"
    w.write_csv(str(p))
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    assert len(rows) == w._res.n
    assert float(rows[0]["t_peak_s"]) > 100.0           # recording time (crop start added)
    w.destroy()


def test_says_what_is_missing(root):
    from ecg.ui.experimental_respiration import RespirationWindow
    w = RespirationWindow(root, _app(None, None))
    _wait(root, lambda: bool(w._lbl.cget("text")), 2)
    assert "Open a recording" in w._lbl.cget("text")
    x, _pk, _ = _trace(dur=5.0)
    w._app = _app(x, np.array([], dtype=int))
    w.run()
    assert "Detect the beats" in w._lbl.cget("text")
    w.destroy()


def test_find_uses_the_settings_typed(root):
    from ecg.ui.experimental_respiration import RespirationWindow
    x, pk, _ = _trace(dur=30.0)
    w = RespirationWindow(root, _app(x, pk))
    _wait(root, lambda: w._res is not None)
    w._ent["k"].delete(0, "end")
    w._ent["k"].insert(0, "abc")
    w.run()
    assert "number" in w._lbl.cget("text")
    w._ent["k"].delete(0, "end")
    w._ent["k"].insert(0, "0.7")
    w._res = None
    w.run()
    _wait(root, lambda: w._res is not None)
    assert w._res is not None and "Settings typed" in w._lbl_tune.cget("text")
    w.destroy()
