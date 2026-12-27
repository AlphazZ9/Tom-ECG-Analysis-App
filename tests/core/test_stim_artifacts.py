"""Option "Remove stimulation artifacts": peaks on a stimulation pulse that
do not look like a beat (ecg.core.stim_artifacts)."""
from __future__ import annotations

import numpy as np
import pytest

from ecg.core.detection import apply_threshold
from ecg.core.models import FilterParams
from ecg.core.stim_artifacts import stim_artifact_mask, stim_pulses
from ecg.ui.signal_controller import SignalController
from tests.reliability.signals import beat_times, ecg

FS = 2000.0
DUR = 60.0


@pytest.fixture(scope="module")
def stimulated():
    """60 s of beats, a 1 ms spike as tall as the R every 50 ms from 30 to
    40 s: (trace, beat times, pulse times)."""
    beats = beat_times(DUR, sd_ms=3.0)
    x = ecg(beats, FS, DUR)
    pulses = 30.0 + 0.05 * np.arange(200)
    height = float(np.median(x[np.round(beats * FS).astype(int)]))
    for i in np.round(pulses * FS).astype(int):
        x[i - 1:i + 2] = height * np.array([0.6, 1.1, 0.6])
    return x, beats, pulses


def _peaks(x, markers, on=True, **params):
    # The pulses left in the trace: with subtract_stim there is little to drop.
    p = dict(FilterParams(stim_artifacts=on, subtract_stim=False, **params).to_dict(), fs=int(FS))
    b = SignalController.compute_preview_bundle(x, int(FS), p, markers=markers)
    acc, _rej, _amp = apply_threshold(b["signal_flt"], b["all_cands"], b["all_proms"], 0.5, fs=FS)
    return np.sort(acc) / FS, b


def _off(peaks, times):
    """Time from each peak to the nearest of *times* (s)."""
    return np.abs(peaks[:, None] - times).min(axis=1)


@pytest.mark.parametrize("method", ["auto", "wavelet"])
def test_the_spikes_leave_and_the_beats_stay(stimulated, method):
    x, beats, pulses = stimulated
    before, plain = _peaks(x, {"STIM SUB": pulses.tolist()}, on=False, detection_method=method)
    after, b = _peaks(x, {"STIM SUB": pulses.tolist()}, detection_method=method)
    n_before, n_after = ((_off(p, beats) > 0.005).sum() for p in (before, after))
    assert n_before > 30 and n_after <= 0.1 * n_before
    lost = np.setdiff1d(before, after)
    assert _off(lost, pulses).max() <= 0.0015
    assert _off(lost, beats).min() > 0.001                      # no R wave removed
    assert b["n_stim_artifacts"] == len(lost)
    assert "stimulation artifacts" in b["filter_text"] and str(len(lost)) in b["filter_text"]
    assert "n_stim_artifacts" not in plain and "stimulation" not in plain["filter_text"]


def test_it_is_off_by_default_and_kept_in_a_session():
    assert FilterParams().stim_artifacts is False
    assert FilterParams.from_dict({}).stim_artifacts is False       # an older session
    saved = FilterParams(stim_artifacts=True).to_dict()
    assert FilterParams.from_dict(saved).stim_artifacts is True


def test_nothing_changes_without_pulses(stimulated):
    x, _beats, pulses = stimulated
    off, _ = _peaks(x, {}, on=False)
    for markers in ({}, None, {"Keyboard": pulses.tolist()}, {"STIM SUB": []}):
        on, b = _peaks(x, markers)
        np.testing.assert_array_equal(on, off)
        assert "no stimulation pulse" in b["filter_text"]


def test_nothing_is_removed_with_filtering_on(stimulated):
    x, _beats, pulses = stimulated
    markers = {"STIM SUB": pulses.tolist()}
    off, _ = _peaks(x, markers, on=False, no_filter=False)
    on, b = _peaks(x, markers, no_filter=False)
    np.testing.assert_array_equal(on, off)
    assert "not removed (Filtering on)" in b["filter_text"]


def test_a_beat_under_a_pulse_and_a_premature_beat_away_from_it_stay(stimulated):
    x, beats, _pulses = stimulated
    p = np.round(beats * FS).astype(np.int64)
    pulses = beats[[100, 200]]                       # two pulses right on an R wave
    assert not stim_artifact_mask(p, p, x, FS, pulses).any()
    y = x.copy()
    odd = p[120] + int(0.06 * FS)                    # another shape, no pulse there
    y[odd - 1:odd + 2] = 5.0
    assert not stim_artifact_mask(np.array([odd]), p, y, FS, pulses).any()


def test_only_the_stimulation_channels_are_pulses():
    m = {"STIM SUB": [2.0, 1.0], "stim2": [3.0], "Keyboard": [9.0], "Estimate": [8.0], "STIM COL": []}
    assert stim_pulses(m).tolist() == [1.0, 2.0, 3.0]
    assert len(stim_pulses(None)) == 0
