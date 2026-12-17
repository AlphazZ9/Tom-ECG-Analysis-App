"""The suite runs with QT reported (ecg.core.models.QT_REPORTED = True): the
QT / QTc code is hidden from the app for now but kept, and its tests keep it
correct for when it is shown again. Set before any other ecg module is
imported, since several read the switch at import time. That the app hides
QT by default is checked in a separate process (tests/core/test_qt_hidden.py).
"""
import sys

import ecg.core.models as _models

_models.QT_REPORTED = True

import pytest  # noqa: E402

if sys.platform == "darwin":
    # Tk aqua: with the test's root window withdrawn, update() can block in
    # Tk's C code for good (macOS CI, 10 Dec 2026: a dialog transient to the
    # hidden root, then the Compare segments frame), out of reach of any
    # timeout. The app never hides its main window; the tests' roots stay
    # shown on macOS instead.
    import tkinter as _tkinter

    _tkinter.Wm.withdraw = _tkinter.Wm.wm_withdraw = lambda self: None


@pytest.fixture(autouse=True)
def _analyze_all_prefs_in_tmp(tmp_path, monkeypatch):
    """What Analyze all includes (a preference file in the home folder):
    never read from or written to the real one by a test."""
    from ecg.io import analyze_all_prefs, channel_prefs, experiments
    monkeypatch.setattr(analyze_all_prefs, "PREFS_PATH", tmp_path / "analyze_all.json")
    monkeypatch.setattr(experiments, "REGISTRY_PATH", tmp_path / "experiments.json")
    monkeypatch.setattr(channel_prefs, "PREFS_PATH", tmp_path / "channel_choice.json")
