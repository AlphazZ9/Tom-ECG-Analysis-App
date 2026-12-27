"""Work not saved in the session is asked about before it is lost
(ecg.ui.unsaved): opening another recording, closing the app; and Analyze
all can save the session when it ends."""
from __future__ import annotations

import os
import time
import tkinter as tk
from types import SimpleNamespace

import numpy as np
import pytest

from ecg.io import analyze_all_prefs
from ecg.ui import unsaved
from ecg.ui.state import AnalysisState, DetectionState, SignalState


class _SessionCtrl:
    def __init__(self, app):
        self.app, self.saves = app, []

    def current_filter_params_dict(self):
        return {"lp": 40.0}

    def recording_fields(self):
        return {"subject": "1146", "sex": "F"}

    def save_session(self, then=None):
        self.saves.append(then)


def _app(**an):
    app = SimpleNamespace(
        signal=SignalState(filepath="/data/1146 F.smr", filtered=np.zeros(10), fs=1000.0),
        detection=DetectionState(rpeaks_ok=np.arange(5)),
        analysis=AnalysisState(**an),
        status=[], ran=[], _async_busy=False, _generation=1,
    )
    app.session_ctrl = _SessionCtrl(app)
    app._set_status = lambda text, color=None: app.status.append(text)
    return app


@pytest.fixture
def answer(monkeypatch):
    """The answer to "Save the session?" (True / False / None) and the
    questions asked."""
    box = {"answer": True, "asked": []}

    def _ask(title, message, **kw):
        box["asked"].append((title, message))
        return box["answer"]
    monkeypatch.setattr(unsaved.messagebox, "askyesnocancel", _ask)
    return box


def test_nothing_to_lose_without_work_or_without_a_prepared_signal():
    app = _app()
    assert not unsaved.has_unsaved_work(app)       # opened and detected only
    app.signal.filtered = None
    app.analysis.annotations.append({"t_start": 1.0, "t_end": 1.0, "label": "Stim"})
    assert unsaved.work_state(app) is None and not unsaved.has_unsaved_work(app)


@pytest.mark.parametrize("change", [
    lambda a: a.analysis.annotations.append({"t_start": 1.0, "t_end": 1.0, "label": "Stim"}),
    lambda a: a.detection.manual_added.add(42),
    lambda a: a.detection.manual_excluded.add(7),
    lambda a: a.analysis.noise_regions.append({"t_start": 2.0, "t_end": 3.0, "note": ""}),
    lambda a: setattr(a.analysis, "results", {"mean_hr": 600.0}),
    lambda a: a.analysis.breathing_edits.append({"op": "add", "t": 4.0}),
])
def test_work_with_no_saved_session_is_unsaved(change):
    app = _app()
    change(app)
    assert unsaved.has_unsaved_work(app)


def test_missing_samples_regions_are_not_work():
    app = _app()
    app.analysis.noise_regions.append({"t_start": 2.0, "t_end": 3.0, "note": "Missing samples"})
    assert not unsaved.has_unsaved_work(app)


def test_saved_work_is_not_unsaved_until_it_changes():
    app = _app(results={"mean_hr": 600.0})
    unsaved.mark_saved(app)
    assert not unsaved.has_unsaved_work(app)
    app.analysis.results = {"mean_hr": 601.0}      # recomputed: not a change of work
    assert not unsaved.has_unsaved_work(app)
    app.analysis.annotations.append({"t_start": 1.0, "t_end": 1.0, "label": "Stim"})
    assert unsaved.has_unsaved_work(app)
    unsaved.forget(app)                            # another recording opened
    assert app._saved_work is None


def test_the_compare_rows_count_once_a_comparison_ran():
    app = _app()
    setup = {"rows": [["Segment A", 0.0, 33.0]], "stim": "", "ref": 0, "view": "rr",
             "jitter": True, "ran": False, "run": None, "colors": [None], "block_s": "10"}
    app._compare_setup_snapshot = lambda: dict(setup)
    assert not unsaved.has_unsaved_work(app)       # the tab only looked at
    setup["ran"] = True
    assert unsaved.has_unsaved_work(app)
    unsaved.mark_saved(app)
    setup["view"] = "poincare"                     # what is shown: not work
    assert not unsaved.has_unsaved_work(app)
    setup["rows"] = [["Pre", 0.0, 30.0]]
    assert unsaved.has_unsaved_work(app)


def test_leave_goes_on_at_once_when_nothing_is_unsaved(answer):
    app = _app()
    unsaved.leave(app, "opening x", lambda: app.ran.append("go"))
    assert app.ran == ["go"] and answer["asked"] == []


def test_leave_cancel_stays_and_dont_save_goes_on(answer):
    app = _app(results={"mean_hr": 600.0})
    answer["answer"] = None
    unsaved.leave(app, "opening x", lambda: app.ran.append("go"))
    assert app.ran == [] and app.session_ctrl.saves == []
    title, message = answer["asked"][0]
    assert title == "Unsaved changes" and "1146 F.smr" in message and "opening x" in message
    answer["answer"] = False
    unsaved.leave(app, "opening x", lambda: app.ran.append("go"))
    assert app.ran == ["go"] and app.session_ctrl.saves == []


def test_leave_save_goes_on_only_once_the_session_is_written(answer):
    app = _app(results={"mean_hr": 600.0})
    unsaved.leave(app, "closing the app", lambda: app.ran.append("go"))
    (then,) = app.session_ctrl.saves
    assert app.ran == []                           # the save runs in the background
    then()
    assert app.ran == ["go"]


def test_leave_save_while_a_job_runs_waits(answer):
    app = _app(results={"mean_hr": 600.0})
    app._async_busy = True
    unsaved.leave(app, "opening x", lambda: app.ran.append("go"))
    assert app.ran == [] and app.session_ctrl.saves == []
    assert "save the session once it ends" in app.status[-1]


def test_analyze_all_prefs_keep_the_save_switch(tmp_path):
    p = tmp_path / "aa.json"
    assert analyze_all_prefs.load(p)[analyze_all_prefs.SAVE_SESSION] is False
    assert analyze_all_prefs.save({"intervals": False, analyze_all_prefs.SAVE_SESSION: True}, p)
    prefs = analyze_all_prefs.load(p)
    assert prefs == {"intervals": False, "breathing": True, analyze_all_prefs.SAVE_SESSION: True}


# ── the app: open, Analyze all (saving), annotate, open another, come back ──

@pytest.fixture
def session_dir(tmp_path, monkeypatch):
    from ecg.io import session as session_io
    d = tmp_path / "sessions"
    monkeypatch.setattr(session_io, "SESSION_DIR", d)
    return d


def _recordings(folder) -> "list[str]":
    import scipy.io
    from tests.helpers import make_synth_ecg
    out = []
    for i in range(2):
        sig, fs, _ = make_synth_ecg(n_beats=300, fs=2000.0, rr_ms=110.0, seed=i)
        p = os.path.join(str(folder), f"rec{i} 11{i}{i} F.mat")
        scipy.io.savemat(p, {"ECG": sig, "fs": fs})
        out.append(p)
    return out


def test_the_app_asks_saves_and_restores(tmp_path, session_dir, answer, monkeypatch):
    import tkinter as tk
    from tkinter import messagebox
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: True)   # restore the session
    analyze_all_prefs.save({"intervals": False, "breathing": False,
                            analyze_all_prefs.SAVE_SESSION: True})
    paths = _recordings(tmp_path)
    try:
        from ecg.ui.app import ECGApp
        app = ECGApp()
    except tk.TclError:
        pytest.skip("no display")
    errors, log = [], []
    app.report_callback_exception = lambda e, v, tb: errors.append(v)

    def busy():
        return bool(getattr(app, "_async_busy", False) or getattr(app, "_br_busy", False)
                    or getattr(app.ui, "running_modules", None))

    def note(tag):
        log.append((tag, unsaved.has_unsaved_work(app),
                    os.path.basename(app.signal.filepath or ""), len(app.analysis.annotations)))

    def annotate():
        app.analysis.annotations.append({"t_start": 5.0, "t_end": 5.0, "label": "Stim",
                                         "color": "#d62728"})
        app.detection.checked_places = [{"t_start": 3.0, "t_end": 3.1, "kind": "artifact"}]
    ticks = []
    steps = [
        (lambda: app._load_path(paths[0]), lambda: app.signal.raw is not None),
        (app._preview, lambda: app.detection.rpeaks_ok is not None),
        (lambda: note("detected"), None),
        (app._analyze_all, lambda: getattr(app, "_analyze_all_pipeline", None) is None
         and any(session_dir.glob("rec0*.ecgsession"))),
        (lambda: note("analysed"), None),
        (lambda: (annotate(), note("annotated")), None),
        (lambda: app._load_path(paths[1]), lambda: app.signal.filepath == paths[1]
         and app.signal.raw is not None),
        (lambda: (note("other opened"), ticks.append(len(app.detection.checked_places))), None),
        (lambda: app._load_path(paths[0]), lambda: app.signal.filepath == paths[0]
         and app.analysis.results is not None),
        (lambda: (note("restored"), ticks.append(len(app.detection.checked_places))), None),
    ]

    def start(i):
        if i == len(steps):
            app.quit()
            return
        fn, done = steps[i]
        fn()
        t0 = time.time()
        app.after(300, lambda: wait(i, t0))

    def wait(i, t0):
        done = steps[i][1]
        if (busy() or (done is not None and not done())) and time.time() - t0 < 120:
            app.after(100, lambda: wait(i, t0))
            return
        app.after(300, lambda: start(i + 1))
    try:
        app.update()
        app.after(500, lambda: start(0))
        app.mainloop()
    finally:
        app.destroy()
    assert errors == []
    assert log == [("detected", False, "rec0 1100 F.mat", 0),
                   ("analysed", False, "rec0 1100 F.mat", 0),      # saved by Analyze all
                   ("annotated", True, "rec0 1100 F.mat", 1),
                   ("other opened", False, "rec1 1111 F.mat", 0),  # saved on the way
                   ("restored", False, "rec0 1100 F.mat", 1)]
    assert [t for t, _m in answer["asked"]] == ["Unsaved changes"]
    assert ticks == [0, 1]              # places checked: this recording's, kept with it


def test_another_lf_band_is_unsaved_work_only_once_a_session_is_saved():
    app = _app()
    app.analysis.freq_band_preset = "LF 0.4–1.5 Hz"
    assert not unsaved.has_unsaved_work(app)       # no session yet: nothing to lose
    unsaved.mark_saved(app)
    assert not unsaved.has_unsaved_work(app)
    app.analysis.freq_band_preset = "LF 0.15–1.5 Hz (default)"
    assert unsaved.has_unsaved_work(app)


def test_a_question_macos_closes_is_asked_again_and_never_loses_the_work(monkeypatch):
    app = _app(results={"mean_hr": 600.0})
    asked = []

    def _fails(times, then=None):
        def _ask(*_a, **kw):
            asked.append("parent" in kw)
            if len(asked) <= times:
                raise tk.TclError("")
            return then
        asked.clear()
        monkeypatch.setattr(unsaved.messagebox, "askyesnocancel", _ask)

    _fails(1, then=True)
    unsaved.leave(app, "closing the app", lambda: app.ran.append("go"))
    assert asked == [True, False] and len(app.session_ctrl.saves) == 1
    _fails(2)
    unsaved.leave(app, "closing the app", lambda: app.ran.append("go"))
    assert app.ran == [] and "Kept open" in app.status[-1]


def test_quitting_twice_asks_once_and_outside_the_quit_command(monkeypatch):
    from ecg.ui.app import ECGApp
    calls, later = [], []
    app = SimpleNamespace(destroy=lambda: None, after=lambda ms, fn: later.append(fn))
    app._on_close_request = lambda: ECGApp._on_close_request(app)

    def _leave(a, _action, _proceed):
        calls.append("asked")
        a._on_close_request()                      # ⌘Q again, question on screen
    monkeypatch.setattr(unsaved, "leave", _leave)
    ECGApp._on_mac_quit(app)
    assert calls == []
    later.pop()()
    assert calls == ["asked"]
    app._on_close_request()                        # answered Cancel: can ask again
    assert calls == ["asked", "asked"]
