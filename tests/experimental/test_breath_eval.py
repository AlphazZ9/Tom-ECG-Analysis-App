"""Scoring the breaths found, and the detection judged on synthetic
recordings whose breaths are known: the noise stretches left out of it,
the average beat taken off."""
from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np

from ecg.experimental import respiration as resp
from ecg.experimental.breath_eval import correction_score, match, score, synthetic


def test_matching_is_one_to_one_and_nearest_first():
    d, r = match(np.array([1.0, 1.05, 3.0]), np.array([1.04, 2.0, 3.2]), tol=0.1)
    assert d.tolist() == [1] and r.tolist() == [0]          # 1.05 is the nearer of the two


def test_the_score_counts_and_leaves_the_noise_out():
    ref = np.arange(10) + 0.5
    det = np.r_[ref[:8] + 0.01, 20.0]                       # 2 missed, 1 wrong
    sc = score(det, ref)
    assert (sc["tp"], sc["fn"], sc["fp"]) == (8, 2, 1)
    assert sc["sensitivity"] == 0.8 and abs(sc["ppv"] - 8 / 9) < 1e-9
    assert abs(sc["timing_ms"] - 10.0) < 1e-6
    sc = score(det, ref, noise=[(8.0, 30.0)])               # the misses and the wrong one in noise
    assert (sc["tp"], sc["fn"], sc["fp"]) == (8, 0, 0)


def test_the_correction_score_reads_the_user_s_edits():
    det = SimpleNamespace(n=4, t_peak=np.array([1.0, 2.0, 3.0, 4.0]))
    edited = SimpleNamespace(n=4, t_peak=np.array([1.0, 2.0, 3.0, 3.5]))   # 4.0 removed, 3.5 added
    sc = correction_score(det, edited)
    assert sc["sensitivity"] == 0.75 and sc["ppv"] == 0.75
    assert correction_score(None, edited) is None


def test_a_synthetic_recording_knows_its_breaths():
    s = synthetic(dur=30.0, seed=3)
    assert 60 <= len(s.breaths) <= 80                       # 2.5 Hz with two pauses
    assert len(s.artefacts) == 2 and len(s.rpeaks) > 200
    assert s.x.shape == (int(30.0 * s.fs),)


def _f1(s, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = resp.detect_breaths(s.x, s.fs, s.rpeaks, **kw)
    return score(r.t_peak, s.breaths, s.artefacts)["f1"], r


def test_movement_marked_as_noise_no_longer_throws_the_rhythm_off():
    s = synthetic(dur=60.0, seed=0)
    f1_raw, _r = _f1(s, auto_movement=False)
    f1_noise, r = _f1(s, noise=s.artefacts, auto_movement=False)
    assert f1_raw < 0.5 < 0.85 < f1_noise
    for a, b in s.artefacts:                                # none found inside
        assert not np.any((r.t_peak >= a) & (r.t_peak <= b))


def test_movement_is_found_and_left_out_without_being_marked():
    # Unmarked movement used to set the rhythm (~0.2 Hz) and erase the
    # breaths: 41 of ~300 on the golden recording breathing_600.
    for hr, seed in ((600, 0), (600, 11), (450, 1), (700, 2), (500, 4)):
        s = synthetic(dur=60.0 if seed == 0 else 120.0, hr_bpm=hr, seed=seed)
        f1, r = _f1(s)
        assert f1 > 0.85, (hr, seed, f1)
        assert len(r.movement) == len(s.artefacts)
        for (a, b), (fa, fb) in zip(sorted(s.artefacts), r.movement):
            assert fa <= a + 0.3 and fb >= b - 0.3            # covers each one
            assert fb - fa < (b - a) + 1.0                    # and not much more
        assert any("movement" in n for n in r.notes)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tu = resp.auto_tune(s.x, s.fs, s.rpeaks)
            rt = resp.detect_breaths(s.x, s.fs, s.rpeaks, band=tu.band,
                                     blank_ms=tu.blank_ms, k_prominence=tu.k)
        assert score(rt.t_peak, s.breaths, s.artefacts)["f1"] > 0.85, (hr, seed, tu.text())


def test_no_movement_found_where_there_is_none():
    for seed in (0, 3, 5):
        s = synthetic(dur=60.0, seed=seed, artefacts=0)
        tt_x = resp.movement_spans(s.x, s.fs, s.rpeaks)
        assert tt_x == [], (seed, tt_x)
    assert resp.movement_note([]) == ""
    assert "2 stretches" in resp.movement_note([(1.0, 2.0), (5.0, 6.5)])


def test_taking_off_the_average_beat_finds_more_weak_bursts():
    # at a fast heart rate the blanking takes off half of each cycle
    s = synthetic(dur=60.0, seed=2, burst_amp=0.04, hr_bpm=700, artefacts=0)
    f1_blank, _r = _f1(s)
    f1_sub, _r = _f1(s, subtract=True)
    assert f1_sub > f1_blank + 0.05


def test_the_average_beat_comes_off_a_trace_of_beats_alone():
    s = synthetic(dur=20.0, seed=2, burst_amp=0.0, noise=0.0, artefacts=0)
    from scipy.signal import butter, sosfiltfilt
    hp = sosfiltfilt(butter(4, [150, 900], btype="band", fs=s.fs, output="sos"), s.x)
    out = resp.subtract_beats(hp, s.fs, s.rpeaks, (15.0, 35.0))
    assert np.sum(out ** 2) < 0.1 * np.sum(hp ** 2)
