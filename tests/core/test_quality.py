"""Signal quality (ecg.core.quality): noise, artifacts, possible missed beats."""
from __future__ import annotations

import numpy as np
import pytest

from ecg.core.metric_table import build_metric_table
from ecg.core.quality import ARTIFACT, MISSED, Place, check_mark, is_checked, quality_text, signal_quality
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


def _spike(x, t, height=4.0):
    x[int(round(t * FS)):int(round(t * FS)) + 3] += height


def _between(peaks, i):
    """Time (s) half way between beats i and i + 1."""
    return (peaks[i] + peaks[i + 1]) / 2 / FS


@pytest.mark.parametrize("hr", [300.0, 450.0, 600.0, 700.0])
def test_a_clean_recording_has_nothing_to_check_whatever_the_heart_rate(hr):
    x, peaks = _ecg(hr)
    q = signal_quality(x, peaks, FS)
    assert q.places == () and q.artifact_s == 0.0 and q.coverage == 1.0
    assert q.noise_pct < 2.0


def test_background_noise_follows_the_noise_and_not_the_gain():
    values = [signal_quality(*_ecg(450.0, noise=n), FS).noise_pct for n in (0.05, 0.1, 0.2)]
    assert values[1] == pytest.approx(2 * values[0], rel=0.15)
    assert values[2] == pytest.approx(4 * values[0], rel=0.15)
    x, peaks = _ecg(450.0, noise=0.1)
    assert signal_quality(7.0 * x, peaks, FS).noise_pct == pytest.approx(values[1])
    assert signal_quality(-x, peaks, FS).noise_pct == pytest.approx(values[1])


def test_spikes_are_counted_and_placed_and_small_ones_are_not():
    x, peaks = _ecg(450.0)
    times = [_between(peaks, i) for i in (50, 150, 300)]
    for t in times:
        _spike(x, t)
    _spike(x, _between(peaks, 200), height=1.0)          # 20 % of the R: hides nothing
    q = signal_quality(x, peaks, FS)
    assert (q.n_artifacts, q.n_missed) == (3, 0)
    assert [p.t_start for p in q.places] == pytest.approx(times, abs=0.005)
    assert all(p.kind == ARTIFACT and p.t_end - p.t_start < 0.03 for p in q.places)


def test_artifacts_less_than_a_second_apart_are_one():
    x, peaks = _ecg(600.0)
    for i in (100, 103, 106, 140):
        _spike(x, _between(peaks, i))
    q = signal_quality(x, peaks, FS)
    assert q.n_artifacts == 2
    assert q.places[0].t_end - q.places[0].t_start == pytest.approx(0.6, abs=0.05)


def test_an_artifact_lasts_until_the_trace_is_calm_again():
    """The tail of a burst, too small to be taken for an R, belongs to it;
    the same small burst on its own (a breath) is not an artifact."""
    x, peaks = _ecg(300.0)
    rng = np.random.default_rng(2)
    a = int(_between(peaks, 60) * FS)
    big, small = int(0.05 * FS), int(0.4 * FS)
    x[a:a + big] += 5.0 * rng.standard_normal(big)
    x[a + big:a + big + small] += 0.35 * rng.standard_normal(small)
    alone = int(_between(peaks, 150) * FS)
    x[alone:alone + small] += 0.35 * rng.standard_normal(small)
    q = signal_quality(x, peaks, FS)
    assert q.n_artifacts == 1
    assert q.places[0].t_start == pytest.approx(a / FS, abs=0.02)
    assert q.places[0].t_end == pytest.approx((a + big + small) / FS, abs=0.03)


def test_missed_beats_are_said_apart_from_the_signal():
    x, peaks = _ecg(600.0)
    drop = np.arange(10, len(peaks) - 10, 20)
    full, holes = signal_quality(x, peaks, FS), signal_quality(x, np.delete(peaks, drop), FS)
    assert (holes.n_missed, holes.n_artifacts) == (len(drop), 0)
    assert holes.noise_pct == pytest.approx(full.noise_pct, rel=0.1)
    assert [p.kind for p in holes.places] == [MISSED] * len(drop)


def test_a_burst_where_no_beat_was_found_is_an_artifact():
    x, peaks = _ecg(600.0, seed=3)
    a, b = int(20 * FS), int(21 * FS)
    x[a:b] += 5.0 * np.random.default_rng(1).standard_normal(b - a)
    q = signal_quality(x, peaks[(peaks < a) | (peaks > b)], FS)
    assert (q.n_artifacts, q.n_missed) == (1, 0)
    assert q.artifact_s == pytest.approx(1.1, abs=0.15)


def test_noisy_regions_are_left_out_and_reported_as_coverage():
    x, peaks = _ecg(600.0, seed=3)
    a, b = int(20 * FS), int(26 * FS)
    x[a:b] += 5.0 * np.random.default_rng(1).standard_normal(b - a)
    q = signal_quality(x, peaks, FS, [{"t_start": 20.0, "t_end": 26.0, "note": "noise"}])
    assert q.places == () and q.coverage == pytest.approx(54 / 60)


def test_too_little_to_judge_says_nothing():
    x, peaks = _ecg(600.0)
    assert signal_quality(x, peaks[:5], FS) is None
    assert signal_quality(x, None, FS) is None
    assert signal_quality(None, peaks, FS) is None
    assert signal_quality(x, peaks, FS, [{"t_start": 0.0, "t_end": DUR}]) is None
    assert quality_text(None) == "—"


def test_the_metric_table_and_the_cover_say_the_same():
    x, peaks = _ecg(450.0)
    _spike(x, _between(peaks, 50))
    q = signal_quality(x, peaks, FS)
    t = build_metric_table({"hr": {"mean": 600.0}, "rr_ms": [100.0, 101.0]}, sig_quality=q)
    assert t.value("quality.noise_pct") == q.noise_pct
    assert (t.value("quality.n_artifacts"), t.value("quality.n_missed")) == (1, 0)
    assert t.value("quality.coverage") == 100.0
    assert quality_text(q).startswith(f"background noise {q.noise_pct:.1f} % of R height · 1 artifact (")
    assert build_metric_table({"hr": {"mean": 600.0}}).row("quality.noise_pct") is None


def test_a_check_follows_its_place_but_not_a_grown_one():
    marks = [check_mark(Place(10.0, 10.2, ARTIFACT))]
    assert is_checked(Place(9.9, 10.4, ARTIFACT), marks)
    assert not is_checked(Place(10.0, 11.5, ARTIFACT), marks)     # something new in it
    assert not is_checked(Place(10.0, 10.2, MISSED), marks)
    assert not is_checked(Place(12.0, 12.1, ARTIFACT), marks)
