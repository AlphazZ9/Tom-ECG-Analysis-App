"""Review artifacts proposes the beats the detection missed: an RR interval
about twice its neighbours', with the R wave found inside it."""
from __future__ import annotations

import numpy as np

from ecg.core.detection import missed_beat_candidates

FS = 2000.0


def _ecg(n_beats=300, rr_s=0.12, seed=0):
    rng = np.random.default_rng(seed)
    beats = (0.2 + np.arange(n_beats) * rr_s + rng.normal(0, 0.001, n_beats))
    sig = rng.normal(0, 0.03, int((beats[-1] + 0.3) * FS))
    k = np.arange(-20, 21)
    shape = np.exp(-0.5 * (k / 4.0) ** 2) - 0.3 * np.exp(-0.5 * ((k - 14) / 5.0) ** 2)
    peaks = (beats * FS).astype(int)
    for p in peaks:
        sig[p + k] += shape * 3.0
    return sig, peaks


def test_a_missed_beat_is_proposed_where_it_is():
    sig, peaks = _ecg()
    missing = peaks[[100, 200, 201]]                  # one alone, two in a row
    detected = np.setdiff1d(peaks, missing)
    cands = missed_beat_candidates(detected, sig, FS)
    got = sorted(c["sample"] for c in cands)
    assert len(got) == 3
    assert all(abs(g - m) <= 0.003 * FS for g, m in zip(got, sorted(missing)))
    assert all(c["type"] == "missed" and c["decision"] == "add" for c in cands)
    assert all(1.6 < c["rr_long_ms"] / c["rr_ref_ms"] < 3.3 for c in cands)


def test_nothing_is_proposed_on_a_clean_detection():
    sig, peaks = _ecg(seed=1)
    assert missed_beat_candidates(peaks, sig, FS) == []


def test_a_flat_gap_is_proposed_but_left_to_skip():
    sig, peaks = _ecg(seed=2)
    p = peaks[150]
    sig[p - 30:p + 30] = 0.0                          # no R wave there (signal lost)
    cands = missed_beat_candidates(np.delete(peaks, 150), sig, FS)
    assert len(cands) == 1 and cands[0]["decision"] == "keep"
