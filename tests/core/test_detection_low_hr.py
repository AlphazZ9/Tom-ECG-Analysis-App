"""Peak threshold reference below ~450 bpm (apply_threshold).

At 250-400 bpm the candidate search also finds a noise bump in each RR
interval; the reference prominence used to be the median of every
candidate and fell to the noise level, so those bumps passed the threshold
(1.2-2.7x too many peaks). The reference is now the median of the beats'
population (_dominant_candidates / _beat_reference).
"""
from __future__ import annotations

import numpy as np
import pytest

import ecg.core.detection as D
from ecg.core.gaps import repair_gaps
from ecg.core.models import FilterParams
from ecg.ui.signal_controller import SignalController
from tests.golden.recordings import DURATION_S, FS, _train


def _detect(x: np.ndarray, fs: float, adaptive_window_s: float = 30.0) -> np.ndarray:
    x, gaps = repair_gaps(np.asarray(x, dtype=float))
    b = SignalController.compute_preview_bundle(x, int(fs), FilterParams().to_dict(), gaps=gaps)
    D._REF_CACHE.update(cands=None)
    acc, _, _ = D.apply_threshold(b["signal_flt"], b["all_cands"], b["all_proms"],
                                  0.5, fs, adaptive_window_s=adaptive_window_s)
    return np.sort(acc)


@pytest.mark.parametrize("hr", [250, 300, 350, 400])
@pytest.mark.parametrize("noise", [0.03, 0.15])
def test_low_heart_rate_one_peak_per_beat(hr: int, noise: float) -> None:
    x = _train(float(hr), seed=7, noise=noise, wander=0.2)
    expected = int(DURATION_S * hr / 60)
    assert abs(len(_detect(x, FS)) - expected) <= 2


@pytest.mark.parametrize("hr", [450, 600, 800])
def test_fast_heart_rate_still_exact(hr: int) -> None:
    x = _train(float(hr), seed=7, noise=0.15, wander=0.2)
    expected = int(DURATION_S * hr / 60)
    assert abs(len(_detect(x, FS)) - expected) <= 2


def test_global_mode_low_heart_rate() -> None:
    # Window longer than the recording: global mode.
    x = _train(300.0, seed=7, noise=0.15, wander=0.2)
    assert abs(len(_detect(x, FS, adaptive_window_s=500.0)) - 600) <= 2


def test_dominant_candidates_sliding_max() -> None:
    fs = 1000.0
    cands = np.array([0, 100, 150, 400, 900, 1000])
    proms = np.array([5.0, 1.0, 6.0, 2.0, 3.0, 3.0])
    dom = D._dominant_candidates(cands, proms, fs, half_window_s=0.2)
    # 0 is beaten by 150 (within 200 samples); ties both count.
    assert dom.tolist() == [False, False, True, True, True, True]
    assert D._dominant_candidates(np.array([], dtype=int), np.array([]), fs).size == 0


def test_beat_reference_ignores_noise_majority() -> None:
    beats = np.full(10, 10.0)
    noise = np.full(30, 0.3)
    proms = np.concatenate([beats, noise])
    dom = np.concatenate([np.ones(10, bool), np.zeros(30, bool)])
    assert D._beat_reference(proms, dom) == pytest.approx(10.0)
    # Plain median when there are not two dominant candidates.
    assert D._beat_reference(proms, np.zeros(40, bool)) == pytest.approx(0.3)


def test_beat_reference_equals_median_when_beats_dominate() -> None:
    rng = np.random.default_rng(0)
    proms = rng.uniform(8.0, 12.0, 50)
    dom = np.ones(50, bool)
    assert D._beat_reference(proms, dom) == pytest.approx(float(np.median(proms)))
