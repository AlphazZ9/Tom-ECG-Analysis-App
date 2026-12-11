"""Bradycardia slower than Max RR: detected as runs of too-long intervals
(not isolated missed beats) so the app can offer a Max RR that keeps it."""
import numpy as np

from ecg.core.analysis import rr_interval_series, slow_rhythm_beyond_max_rr

FS = 1000.0


def _peaks(rr_ms):
    return np.concatenate(([0], np.cumsum(rr_ms))).astype(int)


def test_normal_rhythm_gives_none():
    assert slow_rhythm_beyond_max_rr(_peaks([120] * 200), FS, 333.3) is None


def test_isolated_missed_beats_are_not_a_slow_rhythm():
    rr = [120] * 100 + [400] + [120] * 50 + [450, 120, 500] + [120] * 50
    assert slow_rhythm_beyond_max_rr(_peaks(rr), FS, 333.3) is None


def test_bradycardia_run_is_reported_with_a_max_rr_that_keeps_it():
    brady = list(np.linspace(400, 800, 30))        # 150 -> 75 bpm
    rr = [120] * 100 + brady + [120] * 100
    peaks = _peaks(rr)
    hint = slow_rhythm_beyond_max_rr(peaks, FS, 333.3)
    assert hint is not None
    assert hint["n_runs"] == 1
    assert hint["n_intervals"] == 30
    assert abs(hint["slowest_rr_ms"] - 800) < 1.5
    new_max = hint["suggested_max_ms"]
    assert new_max >= 800 and new_max % 50 == 0
    # With the suggestion, nothing of the episode is excluded any more ...
    assert rr_interval_series(peaks, FS, 66.7, new_max)["n_too_long"] == 0
    # ... while with the default every one of its intervals was.
    assert rr_interval_series(peaks, FS, 66.7, 333.3)["n_too_long"] == 30


def test_short_run_below_min_run_is_ignored():
    rr = [120] * 50 + [500, 520] + [120] * 50
    assert slow_rhythm_beyond_max_rr(_peaks(rr), FS, 333.3) is None
    assert slow_rhythm_beyond_max_rr(_peaks(rr), FS, 333.3, min_run=2) is not None


def test_one_outlier_inside_a_run_does_not_set_the_suggestion():
    brady = [550] * 40
    brady[20] = 1100                               # a missed beat in the run
    rr = [120] * 100 + brady + [120] * 100
    hint = slow_rhythm_beyond_max_rr(_peaks(rr), FS, 333.3)
    assert hint["slowest_rr_ms"] == 1100
    assert 550 <= hint["suggested_max_ms"] < 1100


def test_no_max_rr_by_default_keeps_a_bradycardia():
    from ecg.core.analysis import rr_bounds_label, rr_bounds_text
    from ecg.core.models import FilterParams, MouseECG, max_rr_entry_text
    hi = FilterParams().max_rr_ms
    assert hi == MouseECG.HRV_RR_MAX_DEFAULT_MS == float("inf")
    rr = [120] * 100 + [600] * 30 + [120] * 100
    s = rr_interval_series(_peaks(rr), FS, 66.7, hi)
    assert s["n_excluded"] == 0 and s["n_total"] == 230
    assert slow_rhythm_beyond_max_rr(_peaks(rr), FS, hi) is None
    assert rr_bounds_text(66.7, hi) == "≥ 67 ms (no max)"
    assert rr_bounds_label({"rr_min_ms": 66.7, "rr_max_ms": None}) == "≥ 67 ms (no max)"
    # Results saved before the bound was recorded used the 333 ms ceiling.
    assert rr_bounds_label({}) == "67–333 ms"
    assert max_rr_entry_text(hi) == "" and max_rr_entry_text(500.0) == "500"
