"""The mouse Pan-Tompkins detector (ecg.core.pan_tompkins)."""
from __future__ import annotations

import numpy as np
import pytest

from ecg.core import pan_tompkins as pt
from ecg.core.models import FilterParams
from ecg.core.peak_scoring import score_peaks
from tests.reliability.signals import beat_times, ecg

FS = 2000.0
DUR_S = 40.0


def _score(x, beats, fs=FS):
    peaks, proms, _ = pt.detect_peaks_pan_tompkins(x, fs)
    assert len(proms) == len(peaks)
    s = score_peaks(np.round(beats * 1e5).astype(np.int64), np.round(peaks / fs * 1e5).astype(np.int64),
                    1e5, tol_ms=5.0, edge_s=0.0)
    return s.fn, s.fp


def test_the_users_settings():
    assert (pt.MIN_RR_MS, pt.INTEGRATION_MS, pt.T_WAVE_MS) == (50.0, 50.0, 75.0)


@pytest.mark.parametrize("fs", [500.0, 1000.0, 2000.0, 10000.0])
@pytest.mark.parametrize("rr_ms", [75.0, 120.0, 300.0, 500.0])
def test_every_beat_at_any_rate(fs: float, rr_ms: float):
    beats = beat_times(DUR_S, rr_ms=rr_ms, seed=3)
    assert _score(ecg(beats, fs, DUR_S), beats, fs) == (0, 0)


def test_one_artifact_does_not_silence_the_beats_after_it():
    # The article's thresholds alone lose every beat after this burst.
    beats = beat_times(DUR_S, seed=1)
    x = ecg(beats, FS, DUR_S)
    i = np.arange(int(10 * FS), int(10.05 * FS))
    x[i] += 20.0 * np.sin(2 * np.pi * 120 * i / FS)
    missed, extra = _score(x, beats)
    assert missed <= 2 and extra <= 2


def test_beats_that_become_small_are_followed():
    beats = beat_times(DUR_S, seed=1)
    x = ecg(beats, FS, DUR_S)
    x[int(20 * FS):] *= 0.3
    assert _score(x, beats) == (0, 0)


def test_a_pause_is_left_empty():
    beats = beat_times(DUR_S, seed=1)
    beats = beats[(beats < 15) | (beats > 20)]
    assert _score(ecg(beats, FS, DUR_S), beats) == (0, 0)


def test_t_wave_rule_applies_within_75_ms_only():
    # A slow wave after each QRS: a beat 75 ms or more later, not before.
    n = 6
    pos = np.sort(np.r_[np.arange(n) * 300, np.arange(n) * 300 + 120])     # 60 ms at 2 kHz
    big = np.where(pos % 300 == 0, 1.0, 0.6)
    slope = np.where(pos % 300 == 0, 1.0, 0.3)
    assert [int(pos[i]) for i in pt._qrs_marks(big, slope, big, pos, FS, 50.0, 75.0)] \
        == [300 * k for k in range(n)]
    assert len(pt._qrs_marks(big, slope, big, pos, FS, 50.0, 55.0)) == 2 * n


def test_empty_and_flat_signals_give_no_peak():
    for x in (np.array([]), np.zeros(20), np.zeros(10000)):
        peaks, proms, amp = pt.detect_peaks_pan_tompkins(x, FS)
        assert len(peaks) == len(proms) == 0 and amp == 0.0


def test_detect_peaks_reaches_it_and_says_when_it_fails(monkeypatch):
    import ecg.ui.signal_controller as sc
    beats = beat_times(10.0, seed=1)
    params = FilterParams(detection_method="Pan-Tompkins (mouse)").to_dict()
    assert params["detection_method"] == "pan_tompkins"
    b = sc.SignalController.compute_preview_bundle(-ecg(beats, FS, 10.0), int(FS),
                                                  dict(params, invert_signal=True))
    assert len(b["all_cands"]) == len(beats) and b["detector_warning"] is None

    def broken(*_a, **_k):
        raise ValueError("no")
    monkeypatch.setattr(sc, "detect_peaks_pan_tompkins", broken)
    b = sc.SignalController.compute_preview_bundle(ecg(beats, FS, 10.0), int(FS), params)
    assert len(b["all_cands"]) == 0 and "Pan-Tompkins detection failed" in b["detector_warning"]
