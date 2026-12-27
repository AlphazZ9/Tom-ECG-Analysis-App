"""Subtraction of the stimulation pulses before detection
(ecg.core.stim_subtract), on by default for a new detection."""
from __future__ import annotations

import numpy as np
import pytest

from ecg.core.detection import apply_threshold
from ecg.core.models import FilterParams
from ecg.core.stim_subtract import subtract_stim_pulses
from ecg.io import detection_prefs
from ecg.ui.signal_controller import SignalController
from tests.reliability.signals import beat_times, ecg

DUR = 60.0
# As in the recordings: 500 pulses, 10 s, one every 19.998 ms, so that they
# are sampled at another point of their course each time.
PULSES = 30.0 + 0.019998 * np.arange(500)


def _spikes(n: int, fs: float, times: np.ndarray, height: float) -> np.ndarray:
    """A biphasic pulse of about 1 ms at each of *times*: at 1 kHz its height
    and its sign change from one pulse to the next, as recorded."""
    t = np.arange(n) / fs
    out = np.zeros(n)
    for t0 in times:
        i = np.arange(max(0, int((t0 - 0.004) * fs)), min(n, int((t0 + 0.006) * fs)))
        u = (t[i] - t0) * 1000.0
        out[i] += height * (np.exp(-((u - 0.2) / 0.35) ** 2) - np.exp(-((u - 1.0) / 0.35) ** 2))
    return out


def _recording(fs: float, scale: float = 4.0):
    beats = beat_times(DUR, sd_ms=3.0)
    clean = ecg(beats, fs, DUR)
    height = float(np.median(clean[np.round(beats * fs).astype(int)]))
    return beats, clean, clean + _spikes(len(clean), fs, PULSES, scale * height), height


def _detect(x, fs, markers, **params):
    p = dict(FilterParams(**params).to_dict(), fs=int(fs))
    b = SignalController.compute_preview_bundle(x, int(fs), p, markers=markers)
    acc, _rej, _amp = apply_threshold(b["signal_flt"], b["all_cands"], b["all_proms"], 0.5, fs=fs)
    return np.sort(acc) / fs, b


def _missed_and_extra(peaks, beats):
    in_stim = lambda t: t[(t > 29.9) & (t < 40.1)]            # noqa: E731
    p, b = in_stim(peaks), in_stim(beats)
    off = np.abs(p[:, None] - b)
    return int((off.min(axis=0) > 0.004).sum()), int((off.min(axis=1) > 0.004).sum())


@pytest.mark.parametrize("fs", [1000.0, 2000.0, 5000.0])
def test_the_beats_under_the_pulses_are_found(fs):
    beats, _clean, x, _h = _recording(fs)
    markers = {"STIM SUB": PULSES.tolist()}
    before, plain = _detect(x, fs, markers, subtract_stim=False)
    after, b = _detect(x, fs, markers)
    assert sum(_missed_and_extra(before, beats)) > 30
    assert sum(_missed_and_extra(after, beats)) <= 2
    out = lambda t: t[(t < 29.9) | (t > 40.1)]                # noqa: E731
    np.testing.assert_array_equal(out(before), out(after))
    assert "500 of 500 subtracted" in b["filter_text"]
    assert "pulses" not in plain["filter_text"]
    # The raw trace shown stays the recorded one.
    np.testing.assert_array_equal(b["signal_raw_norm"], plain["signal_raw_norm"])


def test_only_the_samples_of_a_pulse_change_and_the_beat_is_kept():
    fs = 1000.0
    _beats, clean, x, height = _recording(fs)
    given = x.copy()
    y = subtract_stim_pulses(x, fs, PULSES).signal
    np.testing.assert_array_equal(x, given)
    k = np.round(PULSES * fs).astype(int)
    near = np.zeros(len(x), bool)
    near[(k[:, None] + np.arange(-2, 5)).ravel()] = True
    np.testing.assert_array_equal(y[~near], x[~near])
    left, there = np.abs(y - clean)[near], np.abs(x - clean)[near]
    assert np.percentile(there, 95) > 0.8 * height and np.percentile(left, 95) < 0.25 * height


def test_the_unit_and_the_sign_of_the_trace_do_not_matter():
    _beats, _clean, x, _h = _recording(1000.0)
    y = subtract_stim_pulses(x, 1000.0, PULSES).signal
    z = subtract_stim_pulses(-0.003 * x, 1000.0, PULSES).signal
    np.testing.assert_allclose(z / -0.003, y, atol=1e-6)


@pytest.mark.parametrize("pulses, fs, why", [
    (np.zeros(0), 1000.0, "no stimulation pulse"),
    (PULSES[:5], 1000.0, "fewer than 20 pulses"),
    (30.0 + 0.007 * np.arange(1000), 1000.0, "ms apart"),
    (PULSES, 250.0, "sampling rate"),
    (0.02 * np.arange(1, 2990), 1000.0, "beats before and after"),
    (PULSES + 10.0, 1000.0, "leave no spike"),         # sent elsewhere than on the trace
])
def test_the_trace_is_left_alone_when_it_cannot_be_done(pulses, fs, why):
    _beats, _clean, x, _h = _recording(fs) if fs >= 1000 else (0, 0, np.random.default_rng(0).normal(
        size=int(DUR * fs)), 0)
    done = subtract_stim_pulses(x, fs, pulses)
    assert done.n_done == 0 and why in done.reason
    np.testing.assert_array_equal(done.signal, x)


def test_pulses_locked_to_the_beats_are_left():
    fs = 1000.0
    beats = beat_times(DUR, sd_ms=3.0)
    x = ecg(beats, fs, DUR)
    pulses = beats[(beats > 30) & (beats < 40)] + 0.004
    done = subtract_stim_pulses(x + _spikes(len(x), fs, pulses, 5.0), fs, pulses)
    assert done.n_done == 0 and "a beat falls on most pulses" in done.reason


def test_the_same_pulses_on_two_channels_count_once():
    _beats, _clean, x, _h = _recording(1000.0)
    one = subtract_stim_pulses(x, 1000.0, PULSES)
    two = subtract_stim_pulses(x, 1000.0, np.sort(np.concatenate([PULSES, PULSES + 0.0002])))
    assert two.n_pulses == one.n_pulses == 500


def test_a_file_without_pulses_gives_the_same_bundle():
    _beats, clean, _x, _h = _recording(1000.0)
    for markers in (None, {}, {"Keyboard": PULSES.tolist()}):
        on, b = _detect(clean, 1000.0, markers)
        off, plain = _detect(clean, 1000.0, markers, subtract_stim=False)
        np.testing.assert_array_equal(on, off)
        assert b["filter_text"] == plain["filter_text"] and "stim_subtraction" not in b


def test_on_for_a_new_detection_off_for_an_older_session():
    assert FilterParams().subtract_stim is True
    assert FilterParams.from_dict({"channel": "BIP"}).subtract_stim is False
    for value in (True, False):
        saved = FilterParams(subtract_stim=value).to_dict()
        assert FilterParams.from_dict(saved).subtract_stim is value
    # What a detection records is what a session is rebuilt from.
    _beats, _clean, x, _h = _recording(1000.0)
    _p, b = _detect(x, 1000.0, {"STIM SUB": PULSES.tolist()})
    assert b["prepare_params"]["subtract_stim"] is True


def test_the_preference_is_on_by_default_and_kept(tmp_path):
    p = tmp_path / "d.json"
    assert detection_prefs.load(p) == {"subtract_stim": True}
    assert detection_prefs.save({"subtract_stim": False}, p)
    assert detection_prefs.load(p) == {"subtract_stim": False}
    for bad in ("{", "[]", '{"subtract_stim": "no"}'):
        p.write_text(bad)
        assert detection_prefs.load(p) == {"subtract_stim": True}
    assert detection_prefs.save({}, tmp_path / "none" / "d.json") is False
