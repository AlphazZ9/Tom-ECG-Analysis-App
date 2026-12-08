"""Missing samples (ecg.core.gaps): found, bridged for the filters only, no
peak taken from them, and covered by automatic noisy regions."""
from __future__ import annotations

import numpy as np
import pytest

from ecg.core.analysis import noise_breaks
from ecg.core.gaps import (
    GAP_MARGIN_S, GAP_NOTE, drop_in_gaps, find_gaps, gap_noise_regions, gaps_text,
    merge_gap_regions, missing_seconds, repair_gaps,
)

FS = 1000.0


def test_no_gap_leaves_the_trace_identical():
    x = np.random.default_rng(0).standard_normal(500)
    y, gaps = repair_gaps(x)
    assert gaps.shape == (0, 2)
    assert np.array_equal(x, y)
    assert gaps_text(gaps, FS) == "" and gap_noise_regions(gaps, FS, 500) == []


def test_runs_of_nan_and_inf_are_found_and_bridged_linearly():
    x = np.arange(20, dtype=float)
    x[3:6] = np.nan
    x[10] = np.inf
    x[19] = -np.inf
    y, gaps = repair_gaps(x)
    assert gaps.tolist() == [[3, 6], [10, 11], [19, 20]]
    assert np.isfinite(y).all()
    assert np.allclose(y[:19], np.arange(19))       # a straight line across
    assert y[19] == 18.0                             # the edge value at the end
    assert np.isnan(x[3])                            # the input is not modified


def test_a_trace_without_any_valid_sample_is_an_error():
    with pytest.raises(ValueError, match="no valid sample"):
        repair_gaps(np.full(10, np.nan))


def test_text_counts_the_gaps_and_the_missing_time():
    gaps = find_gaps(np.r_[np.zeros(10), np.full(1000, np.nan), np.zeros(5), np.full(250, np.nan)])
    assert missing_seconds(gaps, FS) == pytest.approx(1.25)
    assert gaps_text(gaps, FS) == "2 gaps of missing samples (1.25 s)"


def test_no_peak_is_kept_in_a_gap_or_next_to_it():
    gaps = np.array([[1000, 2000]])
    m = int(GAP_MARGIN_S * FS)
    peaks = np.array([500, 1000 - m - 1, 1000 - m, 1500, 1999 + m, 2000 + m, 3000])
    assert drop_in_gaps(peaks, gaps, FS).tolist() == [True, True, False, False, False, True, True]


def test_each_gap_becomes_an_automatic_noisy_region_clipped_and_merged():
    gaps = np.array([[0, 100], [5000, 6000], [6020, 6040]])
    regions = gap_noise_regions(gaps, FS, 6050)
    assert [(r["t_start"], r["t_end"]) for r in regions] == [(0.0, 0.15), (4.95, 6.05)]
    assert all(r["auto"] and r["note"] == GAP_NOTE for r in regions)


def test_the_rr_intervals_across_a_gap_are_left_out_of_hrv():
    peaks = np.arange(0, 10_000, 120)
    gaps = np.array([[4000, 5000]])
    kept = peaks[drop_in_gaps(peaks, gaps, FS)]
    breaks = noise_breaks(kept, FS, gap_noise_regions(gaps, FS, 10_000))
    lo, hi = kept[:-1], kept[1:]
    across = (hi > 4000 - 50) & (lo < 5000 + 50)
    assert len(breaks) == across.sum() >= 1
    assert all(lo[i] < b < hi[i] for i, b in zip(np.flatnonzero(across), breaks))


def test_reloading_replaces_only_the_automatic_regions():
    by_hand = {"t_start": 1.0, "t_end": 2.0, "note": "movement"}
    old_auto = {"t_start": 5.0, "t_end": 6.0, "note": GAP_NOTE, "auto": True}
    new_auto = gap_noise_regions(np.array([[300, 400]]), FS, 1000)
    merged = merge_gap_regions([old_auto, by_hand], new_auto)
    assert merged == [{"t_start": 0.25, "t_end": 0.45, "note": GAP_NOTE, "auto": True}, by_hand]


def test_detection_takes_no_candidate_from_a_gap():
    """Through the real preview bundle (the detection run at Detect Peaks and
    on session restore): the bridged stretch gives no candidate."""
    from ecg.core.models import FilterParams
    from ecg.ui.signal_controller import SignalController
    from tests.golden.recordings import recordings

    x = recordings()["ectopic_450"][: int(20 * 2000)].copy()
    x[int(8 * 2000): int(9 * 2000)] = np.nan
    y, gaps = repair_gaps(x)
    params = FilterParams().to_dict()
    params.update(fs=2000, sg_window_ms=None)
    b = SignalController.compute_preview_bundle(y, 2000, params, gaps=gaps)
    c = np.asarray(b["all_cands"])
    assert len(c) > 100
    assert not ((c >= 8 * 2000 - 100) & (c < 9 * 2000 + 100)).any()
    assert len(b["all_proms"]) == len(c)
    assert b["gaps"].tolist() == [[16000, 18000]]
