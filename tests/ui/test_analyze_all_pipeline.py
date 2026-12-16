"""Analyze all runs every module one after the other (ecg.ui.pipeline, P1-6)."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from ecg.io import analyze_all_prefs
from ecg.ui.pipeline import STOP_LABEL, AnalyzeAllPipeline, Step, build_steps, left_out_labels
from ecg.ui.theme import GREEN, ORANGE


class _Button:
    def __init__(self):
        self.text, self.state = "Analyze all", "normal"

    def configure(self, text=None, state=None):
        self.text = text if text is not None else self.text
        self.state = state if state is not None else self.state

    def cget(self, key):
        return self.text


class _App:
    """The Tk loop as a queue: after() callbacks run in order by run()."""

    def __init__(self):
        self.queue, self.status, self.ran = [], [], []
        self._async_busy = False
        self._br_busy = False
        self.ui = SimpleNamespace(running_modules=set())
        self._generation = 0
        self.btn_run = _Button()
        self.finished = []

    def after(self, _ms, fn):
        self.queue.append(fn)

    def _set_status(self, text, color):
        self.status.append((text, color))

    def _on_analyze_all_finished(self, pipe):
        self.finished.append(pipe)

    def run(self, limit=10_000):
        for _ in range(limit):
            if not self.queue:
                return
            self.queue.pop(0)()
        raise AssertionError("the chain never ended")


def _step(app, key, ok=True, busy_polls=2, raises=False, before=None):
    """A step whose job runs for *busy_polls* polls, then is up to date if *ok*."""
    state = {"done": False}

    def start():
        app.ran.append(key)
        if before is not None:
            before()
        if raises:
            raise RuntimeError(f"{key} broke")
        app._async_busy = True
        left = [busy_polls]

        def tick():
            left[0] -= 1
            if left[0] <= 0:
                app._async_busy = False
                state["done"] = ok
            else:
                app.after(100, tick)
        app.after(100, tick)
    return Step(key, key.title(), start, lambda: state["done"]), state


def _chain(app, *specs, **kw):
    steps = [_step(app, *s)[0] if isinstance(s, tuple) else _step(app, s)[0] for s in specs]
    pipe = AnalyzeAllPipeline(app, steps, **kw)
    pipe.start()
    app.run()
    return pipe


def test_every_step_runs_in_order_once_the_one_before_has_ended():
    app = _App()
    pipe = _chain(app, "core", "epochs", "autonomic", "intervals", "events", "breathing")
    assert app.ran == ["core", "epochs", "autonomic", "intervals", "events", "breathing"]
    assert set(pipe.outcome.values()) == {"done"} and not pipe.running
    text, color = app.status[-1]
    assert text.startswith("Analyze all — 6/6 up to date") and color == GREEN
    assert app.finished == [pipe] and app.btn_run.text == "Analyze all"
    assert set(pipe.timings) == set(pipe.outcome)


def test_a_step_that_fails_does_not_stop_the_chain_and_is_named(caplog):
    app = _App()
    with caplog.at_level(logging.WARNING, logger="ecg"):
        pipe = _chain(app, "core", ("intervals", False), ("events", True, 1, True), "breathing")
    assert app.ran == ["core", "intervals", "events", "breathing"]
    assert pipe.outcome == {"core": "done", "intervals": "not computed",
                            "events": "not computed", "breathing": "done"}
    text, color = app.status[-1]
    assert "2/4 up to date" in text and color == ORANGE
    assert "not computed: Intervals, Events (see their tabs and the log)" in text
    assert "Intervals not computed" in caplog.text and "Events could not start" in caplog.text


def test_the_chain_stops_when_the_core_analysis_does_not_complete():
    app = _App()
    pipe = _chain(app, ("core", False), "epochs", "events")
    assert app.ran == ["core"]
    text, _ = app.status[-1]
    assert "stopped — the core analysis did not complete" in text
    assert "not run: Epochs, Events" in text and not pipe.running


def test_a_step_up_to_date_already_is_not_computed_again():
    app = _App()
    core, _ = _step(app, "core")
    epochs = Step("epochs", "Epochs", lambda: app.ran.append("epochs"), lambda: True)
    pipe = AnalyzeAllPipeline(app, [core, epochs])
    pipe.start()
    app.run()
    assert app.ran == ["core"] and pipe.outcome["epochs"] == "skipped"
    assert "2/2 up to date" in app.status[-1][0]


def test_stop_ends_the_chain_after_the_step_under_way():
    app = _App()
    holder = {}
    steps = [_step(app, "core")[0],
             _step(app, "epochs", before=lambda: holder["pipe"].cancel())[0],
             _step(app, "intervals")[0]]
    pipe = holder["pipe"] = AnalyzeAllPipeline(app, steps)
    pipe.start()
    app.run()
    assert app.ran == ["core", "epochs"] and pipe.outcome["epochs"] == "done"
    text, color = app.status[-1]
    assert text.startswith("Analyze all stopped — 2/3") and "not run: Intervals" in text
    assert color == ORANGE and app.btn_run.text == "Analyze all"


def test_the_button_reads_stop_while_the_chain_runs():
    app = _App()
    seen = []
    steps = [_step(app, "core")[0],
             _step(app, "epochs", before=lambda: seen.append(app.btn_run.text))[0]]
    AnalyzeAllPipeline(app, steps).start()
    app.run()
    assert seen == [STOP_LABEL] and app.btn_run.text == "Analyze all"


def test_another_recording_stops_the_chain_without_a_summary():
    app = _App()

    def open_other():
        app._generation += 1
    pipe = _chain(app, "core", ("epochs", True, 2, False, open_other), "events")
    assert app.ran == ["core", "epochs"] and not pipe.running
    assert not any("up to date" in t or "stopped" in t for t, _ in app.status)


def test_analyze_detecting_the_peaks_itself_does_not_stop_the_chain():
    app = _App()

    def detect():
        app._generation += 1                   # a first Analyze detects the peaks
    pipe = _chain(app, ("core", True, 2, False, detect), "epochs")
    assert app.ran == ["core", "epochs"] and pipe.outcome["epochs"] == "done"


def test_left_out_steps_are_not_built_and_are_named(tmp_path):
    analyze_all_prefs.save({"intervals": False, "breathing": True}, tmp_path / "p.json")
    prefs = analyze_all_prefs.load(tmp_path / "p.json")
    app = SimpleNamespace(**{name: (lambda: None) for name in (
        "_run_analysis", "_compute_epochs", "_compute_autonomic", "_run_intervals",
        "_run_arrhythmia_analysis")})
    keys = [s.key for s in build_steps(app, prefs)]
    assert keys == ["core", "epochs", "autonomic", "events", "breathing"]
    assert left_out_labels(prefs) == ("Intervals",)
    pipe = AnalyzeAllPipeline(_App(), [], left_out=("Intervals",))
    pipe._t0 = 0.0
    assert "left out: Intervals (Parameters)" in pipe.summary()[0]


def test_preferences_default_to_everything_and_survive_a_bad_file(tmp_path, caplog):
    assert analyze_all_prefs.DEFAULTS == {"intervals": True, "breathing": True,
                                          "save_session": False}
    assert analyze_all_prefs.load(tmp_path / "none.json") == analyze_all_prefs.DEFAULTS
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with caplog.at_level(logging.WARNING, logger="ecg"):
        assert analyze_all_prefs.load(bad) == analyze_all_prefs.DEFAULTS
    assert "Analyze all preferences not read" in caplog.text
    assert analyze_all_prefs.save({"breathing": False}, tmp_path / "missing" / "p.json") is False


@pytest.fixture
def ecg_app():
    import tkinter as tk
    try:
        from ecg.ui.app import ECGApp
        app = ECGApp()
        app.withdraw()
    except tk.TclError:
        pytest.skip("no display")
    yield app
    app.destroy()


def test_the_button_starts_the_chain_and_a_second_click_stops_it(ecg_app, monkeypatch):
    started = []
    monkeypatch.setattr(AnalyzeAllPipeline, "start", lambda self: started.append(self) or
                        setattr(self, "running", True))
    ecg_app.btn_run.invoke()
    (pipe,) = started
    assert ecg_app._analyze_all_pipeline is pipe
    assert [s.key for s in pipe.steps] == ["core", "epochs", "autonomic", "intervals",
                                           "events", "breathing"]
    ecg_app._analyze_all()
    assert pipe.cancelled and len(started) == 1
