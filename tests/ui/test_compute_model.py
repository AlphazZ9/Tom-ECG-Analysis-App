"""P2-3: one compute rule. Cheap Time course views are computed when shown
(Compute automatically, on by default); every compute button shows the
state of what it computes."""
from types import SimpleNamespace

import numpy as np
import pytest

from ecg.core.models import FilterParams
from ecg.ui.freshness import COMPUTING, NOT_COMPUTED, OUT_OF_DATE, UP_TO_DATE
from ecg.ui.tab_keys import MODE_AUTONOMIC, MODE_EPOCHS, MODE_SLIDING


@pytest.fixture
def app():
    import tkinter as tk
    try:
        from ecg.ui.app import ECGApp
        a = ECGApp()
        a.withdraw()
    except tk.TclError:
        pytest.skip("no display")
    yield a
    a.destroy()


def _ready(app, monkeypatch, states):
    """Peaks found, core computed; *states* for the other modules; compute
    calls recorded instead of run."""
    app.detection.rpeaks_ok = np.arange(100, 20000, 300)
    states = {"core": UP_TO_DATE, **states}
    monkeypatch.setattr(app.freshness, "status",
                        lambda m: SimpleNamespace(state=states.get(m, NOT_COMPUTED), reasons=()))
    ran = []
    monkeypatch.setattr(app, "_compute_epochs", lambda: ran.append("epochs"))
    monkeypatch.setattr(app, "_compute_rolling_hrv", lambda: ran.append("rolling"))
    monkeypatch.setattr(app, "_compute_autonomic", lambda: ran.append("autonomic"))
    return ran


def test_on_by_default():
    assert FilterParams().auto_epochs is True
    assert FilterParams.from_dict({}).auto_epochs is True
    # A session saved with it off keeps it off.
    assert FilterParams.from_dict({"auto_epochs": False}).auto_epochs is False


def test_shown_mode_is_computed_when_missing_or_out_of_date(app, monkeypatch):
    ran = _ready(app, monkeypatch, {"epochs": NOT_COMPUTED, "rolling": OUT_OF_DATE,
                                    "autonomic": UP_TO_DATE})
    assert app.sw_epoch.get()
    for mode in (MODE_EPOCHS, MODE_SLIDING, MODE_AUTONOMIC):
        app.ui.time_course_mode = mode
        app._auto_compute_time_mode()
    assert ran == ["epochs", "rolling"]          # autonomic already up to date


def test_nothing_runs_when_off_busy_in_analyze_all_or_before_core(app, monkeypatch):
    ran = _ready(app, monkeypatch, {})
    app.ui.time_course_mode = MODE_EPOCHS
    app.sw_epoch.deselect()
    assert app._auto_compute_time_mode() is None
    app.sw_epoch.select()
    app._analyze_all_pipeline = object()
    assert app._auto_compute_time_mode() is None
    app._analyze_all_pipeline = None
    app._async_busy = True
    assert app._auto_compute_time_mode() is None
    app._async_busy = False
    monkeypatch.setattr(app.freshness, "status",
                        lambda m: SimpleNamespace(state=NOT_COMPUTED, reasons=()))
    assert app._auto_compute_time_mode() is None     # no core analysis yet
    assert ran == []


def test_sliding_with_lf_hf_waits_for_its_button(app, monkeypatch):
    ran = _ready(app, monkeypatch, {})
    app.ui.time_course_mode = MODE_SLIDING
    app._roll_metrics["LF_HF"].select()
    assert app._auto_compute_time_mode() is None and ran == []
    app._roll_metrics["LF_HF"].deselect()
    assert app._auto_compute_time_mode() == "rolling"


def test_every_compute_button_shows_its_state(app, monkeypatch):
    # Lazily built tabs add theirs when opened.
    for name in list(getattr(app, "_lazy_tabs", {})):
        app._lazy_tabs.pop(name)()
    buttons = {lbl.master for lbl, _src in app._compute_states}
    for attr in ("btn_compute_epochs", "btn_roll_compute", "btn_auto_compute", "btn_evt_compute",
                 "btn_run_ivl", "btn_run_arrhythmia", "btn_run_freq", "btn_run_nonlin",
                 "btn_br_run"):
        assert getattr(app, attr).master in buttons, attr
    monkeypatch.setattr(app.freshness, "status",
                        lambda m: SimpleNamespace(state=OUT_OF_DATE if m == "epochs"
                                                  else UP_TO_DATE, reasons=()))
    app.ui.running_modules = {"intervals"}
    app._refresh_compute_states()
    texts = {src if callable(src) else src[0]: lbl.cget("text")
             for lbl, src in app._compute_states if not callable(src)}
    assert texts["epochs"] == "◆ out of date"
    assert texts["frequency"] == "● up to date"
    assert texts["intervals"] == f"◐ {COMPUTING}"
