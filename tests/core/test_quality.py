"""The signal quality score (ecg.core.quality, P1-2)."""
from __future__ import annotations

import numpy as np
import pytest

from ecg.core.metric_table import build_metric_table
from ecg.core.quality import (FAIR_FROM, GOOD_FROM, quality_word, sample_beat_corr,
                              signal_quality)
from tests.golden.recordings import _beat

FS = 2000.0
DUR = 60.0


def _ecg(hr: float, noise: float = 0.03, seed: int = 0) -> "tuple[np.ndarray, np.ndarray]":
    """A mouse ECG with sinus arrhythmia (±3 %) and its true R peaks."""
    rng = np.random.default_rng(seed)
    n = int(DUR * FS)
    shape, r0 = _beat(FS, p_amp=0.12)
    x = noise * rng.standard_normal(n)
    peaks, t = [], 0.1
    while t < DUR - 0.1:
        p = int(round(t * FS))
        x[p - r0:p - r0 + len(shape)] += 5.0 * shape
        peaks.append(p)
        t += 60.0 / hr * (1 + 0.03 * np.sin(2 * np.pi * 2.5 * t))
    return x, np.array(peaks, dtype=np.int64)


def _score(x, peaks, regions=None):
    corr = sample_beat_corr(x, peaks, FS, noise_regions=regions)
    return signal_quality(peaks, FS, len(x), corr, regions)


@pytest.mark.parametrize("hr", [300.0, 450.0, 600.0, 700.0])
def test_a_clean_recording_is_good_whatever_the_heart_rate(hr):
    x, peaks = _ecg(hr)
    q = _score(x, peaks)
    assert q is not None and q.score >= 98 and q.word == "good"
    assert q.completeness == 1.0 and q.extras == 0.0 and q.coverage == 1.0


def test_missed_beats_lower_completeness_by_the_time_missing():
    x, peaks = _ecg(600.0)
    drop = np.arange(10, len(peaks) - 10, 20)              # 5 % missed
    q = _score(x, np.delete(peaks, drop))
    assert q.completeness == pytest.approx(1 - len(drop) / len(peaks), abs=0.01)
    assert 93 <= q.score <= 96


def test_extra_peaks_count_twice_and_t_waves_taken_for_r_are_poor():
    x, peaks = _ecg(450.0)
    rr = np.diff(peaks)
    some = np.arange(5, len(peaks) - 5, 50)                # 2 % extra
    q = _score(x, np.unique(np.concatenate([peaks, peaks[some] + rr[some] // 3])))
    assert q.extras == pytest.approx(len(some) / (len(peaks) + len(some) - 1), abs=0.002)
    assert q.score <= 100 * (1 - 2 * q.extras) + 0.5
    # one spurious peak between every pair of beats: the shape gives it away
    doubled = np.unique(np.concatenate([peaks, peaks[:-1] + rr // 2]))
    assert _score(x, doubled).score < FAIR_FROM + 20


def test_noisy_regions_are_left_out_and_reported_as_coverage():
    x, peaks = _ecg(600.0, seed=3)
    rng = np.random.default_rng(1)
    a, b = int(20 * FS), int(26 * FS)
    x[a:b] += 3.0 * rng.standard_normal(b - a)             # 6 s of movement
    hidden = peaks[(peaks < a) | (peaks > b)]              # no beat found there
    region = [{"t_start": 20.0, "t_end": 26.0, "note": "noise"}]
    unmarked, marked = _score(x, hidden), _score(x, hidden, region)
    assert unmarked.completeness < 0.92 and unmarked.coverage == 1.0
    assert marked.score >= 98 and marked.coverage == pytest.approx(54 / 60)


def test_too_little_to_judge_gives_no_score():
    x, peaks = _ecg(600.0)
    assert signal_quality(peaks[:5], FS, len(x), np.ones(5)) is None
    assert signal_quality(peaks, FS, len(x), np.array([])) is None
    assert signal_quality(peaks, FS, len(x), None) is None
    every = [{"t_start": 0.0, "t_end": DUR}]
    assert signal_quality(peaks, FS, len(x), np.ones(10), every) is None


def test_the_sample_is_at_most_300_beats_and_deterministic():
    x, peaks = _ecg(700.0)
    a, b = sample_beat_corr(x, peaks, FS), sample_beat_corr(x, peaks, FS)
    assert len(a) == 300 and np.array_equal(a, b)


def test_words_follow_the_thresholds():
    assert (GOOD_FROM, FAIR_FROM) == (80, 50)
    assert [quality_word(s) for s in (None, 100, 80, 79, 50, 49, 0)] == [
        "", "good", "good", "fair", "fair", "poor", "poor"]


def test_the_metric_table_shows_the_analysable_time_beside_the_score():
    t = build_metric_table({"hr": {"mean": 600.0}, "rr_ms": [100.0, 101.0]},
                           sig_quality=95, quality_coverage=0.9)
    assert t.value("quality.score") == 95 and t.value("quality.coverage") == 90.0
    assert build_metric_table({"hr": {"mean": 600.0}}, sig_quality=95).row(
        "quality.coverage") is None
