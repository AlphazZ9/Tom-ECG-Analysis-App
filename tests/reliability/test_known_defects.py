"""The defects of the reliability audit (2026-12-22), each as the behaviour
that is wanted. They are expected failures: strict, so a correction makes
its test pass, which fails the suite until the marker is removed with it.

The names C1…, I1… and M1… are those of the audit report. Order of the
corrections agreed on: C1, C3, C2, C4, C5, C6.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import time

import numpy as np
import pytest
import scipy.io

import ecg.ui.signal_controller as sc
from ecg.core.models import FilterParams
from tests.reliability.signals import BY_NAME, beat_times, ecg
from tools import reliability_benchmark as rb


def defect(code: str, what: str):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"{code}: {what}")


def _bundle(x: np.ndarray, fs: float = 2000.0, **params) -> dict:
    p = dict(FilterParams().to_dict(), fs=int(fs), **params)
    return sc.SignalController.compute_preview_bundle(x, int(fs), p)


def _trace(**kw) -> np.ndarray:
    return ecg(beat_times(20.0), 2000.0, 20.0, **kw)


# ── critical ─────────────────────────────────────────────────────────────

@pytest.mark.skipif(sys.platform.startswith("linux") and not os.environ.get("DISPLAY"),
                    reason="no display (the app needs Tk)")
@defect("C1", "a file without fs is read at the rate of the file opened before")
def test_c1_the_rate_of_the_previous_file_is_not_used(tmp_path):
    from ecg.ui.app import ECGApp
    paths = {}
    for name, fs, extra in (("a", 1000.0, {"fs": 1000.0}), ("b", 2000.0, {})):
        paths[name] = str(tmp_path / f"{name}.mat")
        scipy.io.savemat(paths[name], {"ECG": ecg(beat_times(10.0), fs, 10.0), **extra})
    app = ECGApp()
    try:
        used = {}

        def load(name, then):
            app.signal_ctrl.load_path(paths[name], channel="ECG")
            end = time.monotonic() + 60

            def wait():
                if (app.signal.raw is None or app._async_busy) and time.monotonic() < end:
                    app.after(50, wait)
                    return
                used[name] = app.signal.fs if app.signal.raw is not None else None
                then()
            app.after(50, wait)
        # Before the first load: on Windows, mainloop() starts by an update()
        # of its own, where a due load would start its thread too early.
        app.update()
        app.after(100, lambda: load("a", lambda: load("b", app.quit)))
        app.mainloop()
    finally:
        app.destroy()
    if used.get("a") != 1000:
        pytest.fail(f"the first file did not load: {used}")
    assert used["b"] != 1000


@defect("C2", "Filtering ON puts Auto's peaks on two waves")
def test_c2_filtering_keeps_the_peaks_on_the_r():
    s = rb.run_scenario(BY_NAME["filter_2000"], "auto", seeds=(0,))
    assert s["f1"] >= 99.0
    assert s["rmssd_ms"] == pytest.approx(s["rmssd_true_ms"], rel=0.10)


@defect("C3", "the interval of a missed beat counts in the HRV")
def test_c3_a_missed_beat_does_not_move_the_hrv():
    p = np.round(beat_times(120.0, sd_ms=3.0) * 2000.0).astype(np.int64)
    whole = rb.hrv(p, 2000.0)
    missed = rb.hrv(np.delete(p, [200, 500]), 2000.0)
    assert missed["rmssd_ms"] == pytest.approx(whole["rmssd_ms"], rel=0.05)


@pytest.mark.parametrize("scenario", ["j_10", "j_12"])
@defect("C4", "a large J wave is taken for the R")
def test_c4_a_large_j_wave_is_not_the_r(scenario):
    assert rb.run_scenario(BY_NAME[scenario], "auto", seeds=(0,))["f1"] >= 99.0


@pytest.mark.parametrize("method", ["sg_derivative", "envelope_max"])
@defect("C5", "SG and Envelope lose beats on a drifting baseline")
def test_c5_a_drifting_baseline_loses_no_beat(method):
    assert rb.run_scenario(BY_NAME["drift_10"], method, seeds=(0,))["se"] >= 99.0


@defect("C6", "above HR / 2 the modulation is folded into LF, without a word")
def test_c6_lf_hf_is_withheld_when_the_rate_cannot_carry_hf():
    p = np.round(beat_times(300.0, rr_ms=250.0, sd_ms=0.0, hf_ms=3.0) * 10_000).astype(np.int64)
    assert rb.hrv(p, 10_000.0)["lf_hf"] is None


# ── important ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("method", ["auto", "wavelet"])
@defect("I1", "Invert signal is undone by the automatic polarity")
def test_i1_invert_signal_is_obeyed(method):
    x = _trace()
    b = _bundle(x, invert_signal=True, detection_method=method)
    assert np.corrcoef(b["signal_flt"], x)[0, 1] < 0


@defect("I1", "SG never says that it inverted the trace")
def test_i1_sg_says_that_it_inverted_the_trace():
    x = _trace(inverted=True)
    b = _bundle(x, no_filter=False, detection_method="sg_derivative")
    if np.corrcoef(b["signal_flt"], x)[0, 1] >= 0:
        pytest.fail("the trace was not inverted: the test no longer tests anything")
    assert b["inverted"]


@defect("I2", "a detector that fails gives no peak and no reason")
def test_i2_a_failed_detector_is_reported(monkeypatch):
    def broken(*a, **k):
        raise ValueError("broken")
    monkeypatch.setattr(sc, "detect_peaks_envelope_max", broken)
    b = _bundle(_trace(), detection_method="envelope_max")
    assert len(b["all_cands"]) or b.get("detector_warning")


@defect("I2", "the report names a filter that was not applied")
def test_i2_a_filter_not_applied_is_not_reported(monkeypatch):
    def broken(*a, **k):
        raise ValueError("broken")
    monkeypatch.setattr(sc, "bandpass", broken)
    assert not _bundle(_trace(), no_filter=False)["filter_text"].startswith("Butterworth band-pass")


@defect("I3", "artifact correction removes real beats of a variable rhythm")
def test_i3_correction_leaves_a_clean_series_alone():
    from ecg.core.detection import correct_rr_artifacts
    p = np.round(beat_times(300.0, sd_ms=12.0, hf_ms=10.0) * 2000.0).astype(np.int64)
    assert len(correct_rr_artifacts(p, 2000.0, rr_max_ms=float("inf"))[0]) == len(p)


@defect("I5", "a locked registry loses the row without a word")
def test_i5_a_registry_write_that_fails_says_so(tmp_path, monkeypatch):
    from ecg.io import db
    monkeypatch.setattr(db, "_DB_PATH", tmp_path / "r.db")
    monkeypatch.setattr(db, "_schema_ready", False)
    monkeypatch.setattr(db, "_BUSY_TIMEOUT_S", 0.1)
    db.upsert_recording("/x/a.mat", "fp", "s")
    con = sqlite3.connect(tmp_path / "r.db")
    con.execute("BEGIN IMMEDIATE")
    try:
        assert db.upsert_recording("/x/b.mat", "fp", "s") is False
    finally:
        con.rollback()
        con.close()


# ── minor ────────────────────────────────────────────────────────────────

@defect("M1", "the rate of a .mat is rounded to an integer")
def test_m1_the_duration_of_a_mat_is_exact(tmp_path):
    from ecg.io.loaders import load_mat_signal
    dt = 0.000972
    x = ecg(beat_times(30.0), 1 / dt, 30.0)
    path = str(tmp_path / "a.mat")
    scipy.io.savemat(path, {"ECG": {"values": x, "interval": dt}})
    sig, _ch, _all, fs = load_mat_signal(path, "ECG")
    assert len(sig) / fs == pytest.approx(len(x) * dt, rel=5e-5)
