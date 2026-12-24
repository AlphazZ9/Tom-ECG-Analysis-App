"""The RR interval of a missed beat leaves HR and HRV; a real pause stays
(reliability audit, C3)."""
from __future__ import annotations

import numpy as np
import pytest

from ecg.core.analysis import analyse_core, rr_exclusion_text
from ecg.core.detection import missed_beat_breaks
from tests.reliability.signals import beat_times, ecg

FS = 2000.0


def _case(drop=(), stop_after=None, pause_s=0.0):
    """Peaks and trace; *drop*: beats on the trace the detection missed;
    after beat *stop_after* the heart stops for *pause_s* more."""
    t = beat_times(60.0, sd_ms=3.0)
    if stop_after is not None:
        t = np.concatenate([t[:stop_after + 1], t[stop_after + 1:] + pause_s])
    x = ecg(t, FS, float(t[-1]) + 1.0)
    return np.delete(np.round(t * FS).astype(np.int64), list(drop)), x, t


def test_one_break_per_interval_even_with_two_beats_missed_in_it():
    p, x, t = _case(drop=(100, 200, 201))
    br = missed_beat_breaks(p, x, FS)
    assert len(br) == 2
    assert np.abs(br - np.round(t[[100, 200]] * FS)).max() <= 0.015 * FS


@pytest.mark.parametrize("n_beats", [1, 2, 3])
def test_a_real_pause_of_a_whole_number_of_beats_stays(n_beats):
    rr = float(np.median(np.diff(beat_times(60.0, sd_ms=3.0))))
    p, x, _ = _case(stop_after=150, pause_s=n_beats * rr)
    assert np.diff(p).max() > 1.6 * np.median(np.diff(p))
    assert len(missed_beat_breaks(p, x, FS)) == 0


def test_a_slow_heart_stays():
    t = np.concatenate([np.arange(0.2, 20, 0.12), np.arange(20.1, 40, 0.4), np.arange(40.1, 60, 0.12)])
    x = ecg(t, FS, 61.0)
    assert len(missed_beat_breaks(np.round(t * FS).astype(np.int64), x, FS)) == 0


def test_a_refused_place_is_no_break():
    p, x, _ = _case(drop=(100, 300))
    br = missed_beat_breaks(p, x, FS)
    assert len(br) == 2
    assert missed_beat_breaks(p, x, FS, kept=[int(br[0]) + 1]).tolist() == [br[1]]


def test_the_missed_ones_are_counted_apart_from_the_removed():
    p, x, t = _case(drop=(100, 300, 400))
    removed = np.array([int(round(t[400] * FS))])
    res = analyse_core(x, p, FS, breaks=removed, missed=missed_beat_breaks(p, x, FS))
    assert (res["hr"]["n_spanning_removed"], res["hr"]["n_missed_beats"]) == (3, 2)
    assert "2 across missed beats, 1 spanning removed beats" in rr_exclusion_text(res["hr"])
