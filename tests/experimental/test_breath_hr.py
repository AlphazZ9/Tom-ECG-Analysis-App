"""The breathing and the heart together: both rates on one grid, their
response around events, the respiratory sinus arrhythmia and the lag."""
from __future__ import annotations

import numpy as np
import pytest

from ecg.experimental import breath_hr as bh
from ecg.experimental.respiration import detect_breaths
from tests.experimental.test_respiration import FS, _trace


def _speeding(dur_a=60.0, dur_b=20.0, dur_c=60.0):
    """Breathing at 1 Hz, then 2 Hz for *dur_b* s, then 1 Hz again."""
    parts = [_trace(dur=dur_a, breath_hz=1.0, seed=1), _trace(dur=dur_b, breath_hz=2.0, seed=2),
             _trace(dur=dur_c, breath_hz=1.0, seed=3)]
    xs, pks, off = [], [], 0
    for x, pk, _t in parts:
        xs.append(x)
        pks.append(pk + off)
        off += len(x)
    return np.concatenate(xs), np.concatenate(pks)


def test_rate_grids_follow_the_breathing():
    x, pk = _speeding()
    r = detect_breaths(x, FS, pk)
    grid, s = bh.rate_grids(r, (), pk, FS)
    assert np.diff(grid)[0] == pytest.approx(1.0 / bh.GRID_HZ)
    slow = (grid > 10) & (grid < 50)
    fast = (grid > 65) & (grid < 75)
    assert np.nanmedian(s["br"][slow]) == pytest.approx(60, rel=0.1)
    assert np.nanmedian(s["br"][fast]) == pytest.approx(120, rel=0.1)
    assert np.nanmedian(s["hr"]) == pytest.approx(60 / 0.185, rel=0.05)


def test_around_events_measures_the_change():
    x, pk = _speeding()
    r = detect_breaths(x, FS, pk)
    events = [(60.0, "STIM"), (60.5, "STIM"), (59.5, "STIM")]
    er = bh.around_events(r, events, rpeaks=pk, fs=FS, pre_s=20.0, post_s=15.0)
    assert len(er.table) == 3
    t = er.tests["br"]
    assert t["n"] == 3 and t["median_delta"] == pytest.approx(60, abs=12)
    assert "Breathing rate: 60 → 1" in er.text("br")
    med, _mad = er.summary["br"]
    assert np.nanmedian(med[er.t_rel > 3]) > np.nanmedian(med[er.t_rel < -3]) + 40
    rows = bh.event_rows(er, t0=100.0)
    assert rows[0]["onset_s"] == pytest.approx(160.0) and rows[0]["br_counts"] == "yes"
    assert "hr_change" in rows[0]
    with pytest.raises(ValueError):
        bh.around_events(r, [], rpeaks=pk, fs=FS)


def _coupled(dur=400.0, gap=None):
    """Breaths whose rate changes slowly, and a heart rate that swings with
    each breath (RSA) and follows the breathing rate by 5 s. With *gap*
    (t0, t1): no breath there, and the heart rate there follows the
    breathing rate the other way."""
    t_b = np.arange(0.5, dur, 1.0)
    from ecg.experimental.respiration import Breaths
    r = Breaths(t_peak=t_b, t_on=t_b - 0.05, t_off=t_b + 0.05, prominence=np.ones(len(t_b)),
                env_t=np.arange(0, dur, 0.01), envelope=np.zeros(int(dur * 100)),
                smooth=np.zeros(int(dur * 100)), dominant_hz=1.0,
                amplitude=np.ones(len(t_b)))
    # breathing rate slow change: modulate the breath times
    slow = 10 * np.sin(2 * np.pi * t_b / 80.0)
    iv = 60.0 / (60.0 + slow)
    r.t_peak = np.cumsum(iv)
    r.t_on, r.t_off = r.t_peak - 0.05, r.t_peak + 0.05
    t = np.arange(0.0, float(r.t_peak[-1]), 0.15)
    ph = np.interp(t, r.t_peak, np.arange(len(r.t_peak)))        # breath phase
    br_rate = np.interp(t - 5.0, r.t_peak[1:], 60.0 / np.diff(r.t_peak))
    hr = 400.0 + 3.0 * (br_rate - 60.0) + 15.0 * np.sin(2 * np.pi * ph)
    if gap is not None:
        inside = (t > gap[0]) & (t < gap[1])
        hr[inside] = 400.0 - 3.0 * (br_rate[inside] - 60.0) + 15.0 * np.sin(2 * np.pi * ph[inside])
        keep = (r.t_peak < gap[0]) | (r.t_peak > gap[1])
        r.t_peak, r.t_on, r.t_off = r.t_peak[keep], r.t_on[keep], r.t_off[keep]
        r.prominence, r.amplitude = r.prominence[keep], r.amplitude[keep]
    rr = 60.0 / hr
    beats = np.cumsum(rr)
    beats = beats[beats < r.t_peak[-1]]
    pk = np.round(beats * FS).astype(int)
    return r, pk


def test_rsa_and_lag():
    r, pk = _coupled()
    c = bh.coupling(r, pk, FS)
    assert c.n_cycles > 300
    assert c.rsa_bpm == pytest.approx(30.0, rel=0.25)
    assert c.lag_s == pytest.approx(5.0, abs=1.5) and c.lag_r > 0.8
    m = bh.coupling_metrics(c)
    assert set(m) == {k for k, _n, _u in bh.COUPLING_METRICS}


def test_the_lag_leaves_a_stretch_without_breaths_out():
    """Where no breath is counted (excluded, a pause) the breathing rate is
    missing: it is not filled in across the stretch, so the heart rate
    there (here swinging the other way) cannot set the lag."""
    r, pk = _coupled(dur=600.0, gap=(200.0, 400.0))
    c = bh.coupling(r, pk, FS)
    assert c.lag_s == pytest.approx(5.0, abs=1.5) and c.lag_r > 0.8


def test_the_median_trace_is_over_the_valid_events_only():
    """An event whose windows are not covered (here 5 s into the trace, with
    20 s asked before it) is left out of the test and, as the legend says,
    of the median trace too."""
    from ecg.core.event_locked import group_summary
    x, pk = _speeding()
    r = detect_breaths(x, FS, pk)
    events = [(60.0, "STIM"), (60.5, "STIM"), (59.5, "STIM"), (5.0, "EARLY")]
    er = bh.around_events(r, events, rpeaks=pk, fs=FS, pre_s=20.0, post_s=15.0)
    valid = er.table["br_valid"].to_numpy(bool)
    assert valid.tolist() == [True, True, True, False]
    med, _mad = er.summary["br"]
    want, _ = group_summary({"br": er.traces["br"][valid]})["br"]
    np.testing.assert_allclose(med, want, equal_nan=True)
    assert np.isfinite(er.traces["br"][3]).any()        # it had a partial trace
