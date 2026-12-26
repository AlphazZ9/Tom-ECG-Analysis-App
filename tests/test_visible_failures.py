"""P1-3: what used to fail in silence now says so (a log record, a note, a
status line), and still falls back as before."""
from __future__ import annotations

import logging
import tkinter as tk
from types import SimpleNamespace

import numpy as np

from ecg.core.metric_table import build_metric_table


def test_rr_mean_row_stays_with_a_note_when_it_cannot_be_computed(caplog):
    with caplog.at_level(logging.WARNING, logger="ecg"):
        t = build_metric_table({"hr": {"mean": 500.0}})
    row = t.row("rr.mean")
    assert row is not None and np.isnan(row.value)
    assert row.note.startswith("could not be computed")
    assert "RR mean not computed" in caplog.text


def test_rr_mean_unchanged_when_it_can_be_computed():
    t = build_metric_table({"hr": {"mean": 500.0}, "rr_ms": [100.0, 110.0, 120.0]})
    assert t.value("rr.mean") == 110.0 and t.row("rr.mean").note == ""


def test_unreadable_breathing_settings_are_reported_not_dropped(caplog):
    from ecg.ui.session_controller import breathing_from_session
    with caplog.at_level(logging.WARNING, logger="ecg"):
        out = breathing_from_session({"breathing": {"settings": {"band": ["x", 2]}}})
    assert "settings" not in out and out["settings_unreadable"] is True
    assert "Breathing settings in the session not readable" in caplog.text
    good = breathing_from_session({"breathing": {"settings": {
        "band": [10, 100], "blank_ms": [3, 5], "k": 2.0}}})
    assert good["settings"]["k"] == 2.0 and "settings_unreadable" not in good


def test_unreadable_band_preset_falls_back_to_the_default_bands_and_says_so(caplog):
    from ecg.ui.analysis_controller import AnalysisController

    class Combo:
        def get(self):
            raise tk.TclError("invalid command name")
    status = []
    app = SimpleNamespace(cb_freq_band=Combo(),
                          _set_status=lambda text, color: status.append(text))
    ctrl = AnalysisController.__new__(AnalysisController)
    ctrl.app = app
    with caplog.at_level(logging.WARNING, logger="ecg"):
        bands = ctrl.get_freq_bands()
    assert bands == ((0.0, 0.15), (0.15, 1.5), (1.5, 5.0))
    assert status and "default" in status[0]
    assert "Frequency band preset not read" in caplog.text


def test_a_prism_template_not_remembered_is_logged(tmp_path, caplog):
    from ecg.io.prism_template import save_last_template
    with caplog.at_level(logging.WARNING, logger="ecg"):
        save_last_template("t.pzfx", prefs=tmp_path / "missing-dir" / "prefs.json")
    assert "Last Prism template not remembered" in caplog.text


def test_an_impossible_group_test_leaves_p_empty_and_logs_why(caplog, monkeypatch):
    from scipy import stats
    from ecg.io.group_compare import between_test

    def refuse(*_a, **_k):
        raise ValueError("All numbers are identical in kruskal")
    monkeypatch.setattr(stats, "kruskal", refuse)
    with caplog.at_level(logging.INFO, logger="ecg"):
        out = between_test([[1.0, 2.0], [1.0, 3.0], [2.0, 4.0]])
    assert out["rank test"] == "Kruskal-Wallis" and np.isnan(out["p"])
    assert "Kruskal-Wallis not computable (All numbers are identical" in caplog.text


def test_breathing_annotations_come_back_from_a_session():
    # an exact addition (Shift+click) stays exact, a noise stretch is kept
    from ecg.ui.session_controller import breathing_from_session
    out = breathing_from_session({"breathing": {"edits": [
        {"op": "add", "t": 1.5, "exact": True}, {"op": "remove", "t": 2.0},
        {"op": "noise", "t_start": 3.0, "t_end": 4.0}, {"op": "add", "t": "x"}]}})
    assert out["edits"] == [{"op": "add", "t": 1.5, "exact": True},
                            {"op": "remove", "t": 2.0},
                            {"op": "noise", "t_start": 3.0, "t_end": 4.0}]
