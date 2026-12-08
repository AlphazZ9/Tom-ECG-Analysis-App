"""The log file and the handlers of unexpected errors (ecg.logging_setup)."""
from __future__ import annotations

import logging
import sys
import threading
import warnings
from pathlib import Path

import pytest

from ecg import logging_setup as ls


@pytest.fixture
def logdir(tmp_path):
    ls.shutdown_for_tests()
    yield tmp_path / "logs"
    ls.shutdown_for_tests()


def _text(folder: Path) -> str:
    for h in logging.getLogger().handlers:
        h.flush()
    return (folder / ls.LOG_NAME).read_text(encoding="utf-8")


def test_the_log_starts_with_the_versions_and_keeps_the_app_messages(logdir):
    path = ls.setup_logging(logdir, console=False)
    assert path == logdir / ls.LOG_NAME and ls.log_path() == path
    assert ls.setup_logging(logdir, console=False) == path            # idempotent
    logging.getLogger("ecg").info("loaded f.mat")
    logging.getLogger("ecg.ui.x").info("child logger too")
    logging.getLogger("matplotlib").info("library chatter")       # below WARNING
    logging.getLogger("matplotlib").warning("library warning")
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("a RuntimeWarning from numpy", RuntimeWarning)
    text = _text(logdir)
    first = text.splitlines()[0]
    assert "Tom ECG Analysis" in first and "Python" in first and "neurokit2" in first
    assert "loaded f.mat" in text and "child logger too" in text
    assert "library chatter" not in text and "library warning" in text
    assert "a RuntimeWarning from numpy" in text


def test_the_file_rotates_at_one_megabyte_keeping_five(logdir):
    ls.setup_logging(logdir, console=False)
    h = ls._state["handler"]
    assert isinstance(h, logging.handlers.RotatingFileHandler)
    assert h.maxBytes == 1_000_000 and h.backupCount == 4


def test_an_unwritable_folder_does_not_stop_the_app(tmp_path, capsys):
    ls.shutdown_for_tests()
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    try:
        assert ls.setup_logging(blocker / "logs", console=False) is None
        assert ls.log_path() is None
        assert "no log file" in capsys.readouterr().err
    finally:
        ls.shutdown_for_tests()


def test_a_crash_in_a_worker_thread_is_logged(logdir):
    ls.setup_logging(logdir, console=False)

    def boom():
        raise ZeroDivisionError("in the worker")
    t = threading.Thread(target=boom, name="detect-worker")
    t.start()
    t.join()
    text = _text(logdir)
    assert "Uncaught exception in thread detect-worker" in text
    assert "ZeroDivisionError: in the worker" in text


def test_an_uncaught_exception_is_logged(logdir, capsys):
    ls.setup_logging(logdir, console=False)
    try:
        raise KeyError("main thread")
    except KeyError:
        sys.excepthook(*sys.exc_info())
    assert "Uncaught exception" in _text(logdir) and "KeyError: 'main thread'" in _text(logdir)


class _App:
    def __init__(self):
        self.dialogs, self.status = [], []

    def _show_error_dialog(self, op, exc, tb):
        self.dialogs.append((op, str(exc), tb))

    def _set_status(self, text, color):
        self.status.append(text)


def test_tk_callback_errors_are_logged_and_shown_once_a_minute(logdir):
    ls.setup_logging(logdir, console=False)
    app = _App()
    ls.install_tk_handler(app)
    for i in range(3):
        try:
            raise ValueError(f"redraw failed {i}")
        except ValueError:
            app.report_callback_exception(*sys.exc_info())
    assert len(app.dialogs) == 1
    op, msg, detail = app.dialogs[0]
    assert op == "" and msg == "redraw failed 0"
    assert f"Log file: {logdir / ls.LOG_NAME}" in detail
    assert len(app.status) == 2 and "see the log" in app.status[0]
    text = _text(logdir)
    assert all(f"redraw failed {i}" in text for i in range(3))


@pytest.mark.parametrize("platform, env, expected", [
    ("darwin", {}, "Library/Logs/TomECG"),
    ("win32", {"LOCALAPPDATA": "C:/Users/u/AppData/Local"}, "TomECG/Logs"),
    ("linux", {"XDG_STATE_HOME": "/x/state"}, "/x/state/tomecg/logs"),
])
def test_the_log_folder_follows_the_platform(monkeypatch, platform, env, expected):
    monkeypatch.setattr(sys, "platform", platform)
    for k in ("LOCALAPPDATA", "XDG_STATE_HOME"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert ls.log_dir().as_posix().endswith(expected)
