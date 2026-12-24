"""The sampling rate of a file that does not give it is asked, never taken
from the file opened before nor from a default (reliability audit, C1)."""
from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace

import pytest
import scipy.io

from ecg.core.analysis import analysis_provenance_rows, fs_source_text
from ecg.ui import signal_controller as sc
from ecg.ui.fs_dialog import duration_text, parse_rate
from tests.reliability.signals import beat_times, ecg

needs_tk = pytest.mark.skipif(
    sys.platform.startswith("linux") and not os.environ.get("DISPLAY"),
    reason="no display (the app needs Tk)")


@pytest.mark.parametrize("text, fs", [
    ("2000", 2000), (" 2000 ", 2000), ("1029,4", 1029), ("", None), ("abc", None),
    ("0", None), ("-5", None), ("nan", None), ("inf", None)])
def test_only_a_rate_is_taken_for_one(text, fs):
    assert parse_rate(text) == fs


def test_the_window_shows_the_duration_the_rate_makes():
    assert duration_text(1_200_000, 2000).endswith("10 min 00 s")
    assert duration_text(1_200_000, 1000).endswith("20 min 00 s")


def test_a_rate_the_app_wrote_itself_is_not_an_entered_one():
    app = SimpleNamespace(ent_fs=SimpleNamespace(get=lambda: "1000"), _fs_autofill="1000")
    assert sc.SignalController(app).entered_fs() is None
    app._fs_autofill = None
    assert sc.SignalController(app).entered_fs() == 1000


def test_the_exports_state_a_rate_that_is_not_from_the_file():
    def labels(source):
        return [k for k, _ in analysis_provenance_rows({}, fs_source=source)]
    assert "Sampling rate source" in labels("entered") and "Sampling rate source" in labels("session")
    assert "Sampling rate source" not in labels("file") and fs_source_text(None) is None


@pytest.fixture
def files(tmp_path):
    """a: 1000 Hz, said in the file; b and c: 2000 Hz, not said."""
    out = {}
    for name, fs, extra in (("a", 1000.0, {"fs": 1000.0}), ("b", 2000.0, {}), ("c", 2000.0, {})):
        out[name] = str(tmp_path / f"{name}.mat")
        scipy.io.savemat(out[name], {"ECG": ecg(beat_times(10.0), fs, 10.0), **extra})
    return out


def _run(app, steps) -> None:
    """Each step in turn, once the jobs of the one before are over."""
    end = time.monotonic() + 120
    errors: "list[Exception]" = []

    def go(i):
        if time.monotonic() > end or i == len(steps):
            app.quit()
            return
        try:
            steps[i]()
        except Exception as exc:        # Tk would print it and wait for ever
            errors.append(exc)
            app.quit()
            return
        app.after(300, lambda: wait(i))

    def wait(i):
        if getattr(app, "_async_busy", False) and time.monotonic() < end:
            app.after(50, lambda: wait(i))
            return
        app.after(100, lambda: go(i + 1))
    app.update()
    app.after(100, lambda: go(0))
    app.mainloop()
    if errors:
        raise errors[0]


@needs_tk
def test_a_file_without_a_rate_asks_for_it(files, monkeypatch):
    from ecg.ui.app import ECGApp
    asked, answers, seen = [], [None, 2000, 2000], []

    def dialog(_parent, name, _channel, n, on_rate, on_cancel):
        asked.append((name, n))
        fs = answers.pop(0)
        on_cancel() if fs is None else on_rate(fs)
    monkeypatch.setattr(sc, "SamplingRateDialog", dialog)
    app = ECGApp()

    def note():
        sig = app.signal
        seen.append((None if sig.raw is None else sig.fs, sig.fs_source, app.ent_fs.get()))

    def load(name):
        return lambda: app.signal_ctrl.load_path(files[name], channel="ECG", ask_save=False)
    try:
        _run(app, [load("a"), note,
                   load("b"), note,                              # refused: nothing loaded
                   app.signal_ctrl.preview, note,                # asked again, answered
                   lambda: seen.append(len(app.detection.rpeaks_ok)),
                   app.signal_ctrl.preview, note,                # not asked twice
                   load("b"), note,                              # same file: kept
                   load("c"), note,                              # another file: asked
                   app._reset_params, note,                      # the rate is no setting
                   load("a"), note])
    finally:
        app.destroy()
    entered = (2000, "entered", "2000")
    beats = len(beat_times(10.0))
    assert abs(seen.pop(3) - beats) <= 1
    assert seen == [(1000, "file", "1000"), (None, None, ""), entered, entered, entered,
                    entered, entered, (1000, "file", "1000")]
    assert [n for n, _ in asked] == ["b.mat", "b.mat", "c.mat"] and asked[0][1] == 20_000


@needs_tk
@pytest.mark.parametrize("saved, source, asks", [("entered", "entered", 0), (None, "session", 1)])
def test_a_session_without_a_confirmed_rate_says_so(files, monkeypatch, saved, source, asks):
    from ecg.ui.app import ECGApp
    asked, got = [], {}
    monkeypatch.setattr(sc, "SamplingRateDialog",
                        lambda _p, name, *_a, on_cancel, **_k: (asked.append(name), on_cancel()))
    app = ECGApp()

    def restore():
        app.signal.filepath = files["b"]
        app.signal.fs, app.signal.fs_source = 2000, saved
        state = app.session_ctrl.collect_session_state()
        state["filter_params"]["channel"] = "ECG"
        if saved is None:
            del state["fs_source"]
        bundle = app.session_ctrl.restore_session_worker(state, files["b"])
        app.session_ctrl.on_restore_session_done(bundle, "", path=files["b"])
        got.update(source=app.signal.fs_source, fs=app.signal.fs, entry=app.ent_fs.get(),
                   status=app.lbl_fs_source.cget("text"))
    try:
        _run(app, [restore, app.signal_ctrl.preview])
    finally:
        app.destroy()
    assert (got["source"], got["fs"], got["entry"]) == (source, 2000, "2000")
    assert ("check it" in got["status"]) == bool(asks) and len(asked) == asks
