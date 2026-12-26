"""The defects of the reliability audit (2026-12-22), each as the behaviour
that is wanted. They are expected failures: strict, so a correction makes
its test pass, which fails the suite until the marker is removed with it.

The names C1…, I1… and M1… are those of the audit report. Order of the
corrections agreed on: C1, C3, C2, C4, C5, C6. Corrected: C1 (tests/ui/test_sampling_rate.py), C2, C3, C6, I1, I2, I5.
C5 stays a defect on purpose: the user chose to keep the detection of SG and Envelope (2026-12-24).
"""
from __future__ import annotations

import sqlite3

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

def test_c2_filtering_keeps_the_peaks_on_the_r():
    s = rb.run_scenario(BY_NAME["filter_2000"], "auto", seeds=(0,))
    assert s["f1"] >= 99.0
    assert s["rmssd_ms"] == pytest.approx(s["rmssd_true_ms"], rel=0.10)


def test_c3_a_missed_beat_does_not_move_the_hrv():
    beats = beat_times(120.0, sd_ms=3.0)
    p, x = np.round(beats * 2000.0).astype(np.int64), ecg(beats, 2000.0, 120.0)
    whole = rb.hrv(p, 2000.0, trace=x)
    missed = rb.hrv(np.delete(p, [200, 500]), 2000.0, trace=x)
    assert missed["rmssd_ms"] == pytest.approx(whole["rmssd_ms"], rel=0.05)


@pytest.mark.parametrize("scenario", ["j_10", "j_12"])
@defect("C4", "a large J wave is taken for the R")
def test_c4_a_large_j_wave_is_not_the_r(scenario):
    assert rb.run_scenario(BY_NAME[scenario], "auto", seeds=(0,))["f1"] >= 99.0


@pytest.mark.parametrize("method", ["sg_derivative", "envelope_max"])
@defect("C5", "SG and Envelope lose beats on a drifting baseline")
def test_c5_a_drifting_baseline_loses_no_beat(method):
    assert rb.run_scenario(BY_NAME["drift_10"], method, seeds=(0,))["se"] >= 99.0


def test_c6_hf_past_half_the_heart_rate_is_said():
    """240 bpm, breathing at 3 Hz: the beats show it at 1 Hz, in LF."""
    from ecg.core.analysis import analyse_hrv_freq, hf_limit_text
    p = np.round(beat_times(300.0, rr_ms=250.0, sd_ms=0.0, hf_ms=3.0) * 10_000).astype(np.int64)
    fd = analyse_hrv_freq(p, 10_000.0, rr_max_ms=np.inf)
    assert fd["HRV_LF"].iloc[0] > 10 * fd["HRV_HF"].iloc[0]
    assert "up to 2.00 Hz only" in hf_limit_text({"hrv_freq": fd})
    assert "not measurable" in hf_limit_text(None, (1.5, 5.0), 170.0)
    old = fd.copy()
    old.attrs = {}                                           # an older session's table
    assert hf_limit_text({"hrv_freq": old, "hr": {"mean": 240.0}}) == ""
    assert hf_limit_text(None, (1.5, 5.0), 620.0) == ""      # the whole band fits


def test_m3_lf_hf_on_a_short_window_is_said():
    from ecg.core.analysis import analyse_hrv_freq, short_window_text
    p = np.round(beat_times(300.0, rr_ms=110.0, sd_ms=1.0, hf_ms=2.0) * 10_000).astype(np.int64)

    def text(seconds, **kw):
        fd = analyse_hrv_freq(p[p < seconds * 10_000], 10_000.0, rr_max_ms=np.inf, **kw)
        assert np.isfinite(fd["HRV_LFHF"].iloc[0])           # the value is kept
        return short_window_text({"hrv_freq": fd})

    from_0_4 = dict(bands=((0.0, 0.4), (0.4, 1.5), (1.5, 5.0)))
    assert "(30 s, needs ≥ 67 s)" in text(30.0)
    assert text(80.0) == ""
    assert "needs ≥ 25 s" in text(20.0, **from_0_4)
    assert text(30.0, **from_0_4) == ""
    assert short_window_text({"hrv_freq": None}) == ""
    assert short_window_text(None, (0.15, 1.5), 60.0) and not short_window_text(None, (0.15, 1.5), 67.0)


def test_m2_an_rmssd_the_sampling_rate_limits_is_said():
    """True RMSSD 0.71 ms: the estimate matches what each rate reads."""
    from ecg.core.analysis import hrv_time_domain, rmssd_limit_text, rmssd_sampling_excess, rr_interval_series
    t = beat_times(1200.0, sd_ms=0.5)
    true = float(np.sqrt(np.mean(np.diff(t, 2) ** 2))) * 1000.0
    for fs, said in ((1000.0, True), (2000.0, True), (10_000.0, False)):
        df = hrv_time_domain(rr_interval_series(np.round(t * fs).astype(np.int64), fs, 50.0, np.inf), fs)
        read = float(df["HRV_RMSSD"].iloc[0])
        assert read / (1.0 + rmssd_sampling_excess(read, fs)) == pytest.approx(true, rel=0.03)
        assert bool(rmssd_limit_text({"hrv_time": df})) is said
    df.attrs = {}                                            # an older session's table
    assert rmssd_limit_text({"hrv_time": df}) == ""
    assert "mostly due to it" in rmssd_limit_text(None, 0.7, 1000.0)
    assert rmssd_limit_text(None, 2.4, 1000.0) == "" != rmssd_limit_text(None, 2.2, 1000.0)
    assert rmssd_limit_text(None, float("nan"), 1000.0) == ""


# ── important ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("method", ["auto", "wavelet"])
def test_i1_invert_signal_is_obeyed(method):
    x = _trace()
    b = _bundle(x, invert_signal=True, detection_method=method)
    assert np.corrcoef(b["signal_flt"], x)[0, 1] < 0


def test_i1_sg_says_that_it_inverted_the_trace():
    x = _trace(inverted=True)
    b = _bundle(x, no_filter=False, detection_method="sg_derivative")
    if np.corrcoef(b["signal_flt"], x)[0, 1] >= 0:
        pytest.fail("the trace was not inverted: the test no longer tests anything")
    assert b["inverted"]


def test_i2_a_failed_detector_is_reported(monkeypatch):
    def broken(*a, **k):
        raise ValueError("broken")
    monkeypatch.setattr(sc, "detect_peaks_envelope_max", broken)
    b = _bundle(_trace(), detection_method="envelope_max")
    assert not len(b["all_cands"])
    assert "Envelope Max detection failed" in b["detector_warning"] and b["prepare_failed"]
    ok = _bundle(_trace(), detection_method="sg_derivative")
    assert not ok["prepare_failed"] and not ok["detector_warning"]


def test_i2_a_filter_not_applied_is_not_reported(monkeypatch):
    def broken(*a, **k):
        raise ValueError("broken")
    monkeypatch.setattr(sc, "bandpass", broken)
    b = _bundle(_trace(), no_filter=False)
    assert b["filter_text"].startswith("band-pass not applied")
    assert "band-pass" in b["detector_warning"] and b["prepare_failed"]


@defect("I3", "artifact correction removes real beats of a variable rhythm")
def test_i3_correction_leaves_a_clean_series_alone():
    from ecg.core.detection import correct_rr_artifacts
    p = np.round(beat_times(300.0, sd_ms=12.0, hf_ms=10.0) * 2000.0).astype(np.int64)
    assert len(correct_rr_artifacts(p, 2000.0, rr_max_ms=float("inf"))[0]) == len(p)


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

def test_m1_the_duration_of_a_mat_is_exact(tmp_path):
    from ecg.io.loaders import load_mat_signal
    dt = 0.000972
    x = ecg(beat_times(30.0), 1 / dt, 30.0)
    path = str(tmp_path / "a.mat")
    scipy.io.savemat(path, {"ECG": {"values": x, "interval": dt}})
    sig, _ch, _all, fs = load_mat_signal(path, "ECG")
    assert len(sig) / fs == pytest.approx(len(x) * dt, rel=5e-5)
