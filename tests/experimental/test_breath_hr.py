"""The breathing and the heart together: both rates on one grid, their
response around events, the respiratory sinus arrhythmia and the lag."""
from __future__ import annotations

import numpy as np
import pytest

from ecg.experimental import breath_hr as bh
from ecg.experimental import respiration as resp_mod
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


# ── the RR power at the breathing rate ────────────────────────────

def _breathing_heart(f_br=0.8, amp_ms=3.0, rr_ms=150.0, dur=300.0, noise_ms=0.3, seed=0):
    """Breaths at *f_br* (Hz, or a function of the time) and RR intervals that
    swing by *amp_ms* with them (power amp² / 2)."""
    from ecg.experimental.respiration import Breaths
    rate = f_br if callable(f_br) else (lambda _t: f_br)
    rng = np.random.default_rng(seed)
    tt = np.arange(0.0, dur, 0.001)
    ph = np.cumsum(np.array([rate(x) for x in tt[::100]]).repeat(100)[:len(tt)]) * 0.001
    t_b = np.interp(np.arange(1, int(ph[-1])), ph, tt)
    beats, t = [], 0.0
    while t < dur - 1:
        beats.append(t)
        t += (rr_ms + amp_ms * np.sin(2 * np.pi * np.interp(t, tt, ph))
              + noise_ms * rng.standard_normal()) / 1000.0
    env_t = np.arange(0, dur, 0.01)
    r = Breaths(t_peak=t_b, t_on=t_b - 0.05, t_off=t_b + 0.05, prominence=np.ones(len(t_b)),
                env_t=env_t, envelope=np.zeros(len(env_t)), smooth=np.zeros(len(env_t)),
                dominant_hz=float(np.median(1 / np.diff(t_b))), amplitude=np.ones(len(t_b)))
    return r, np.round(np.array(beats) * 10_000).astype(int)


@pytest.mark.parametrize("f_br", [0.45, 0.8, 1.4, 2.0])
def test_the_power_at_the_breathing_rate_wherever_it_is(f_br):
    r, pk = _breathing_heart(f_br=f_br)
    p, ratio, n, n_alias = bh.respiratory_hf(r, pk, 10_000.0)
    assert n == 4 and n_alias == 0
    assert p == pytest.approx(4.5, rel=0.15) and ratio > 5      # 3² / 2


def test_the_band_follows_a_breathing_rate_that_drifts():
    r, pk = _breathing_heart(f_br=lambda t: 0.8 + 0.7 * t / 600.0, dur=600.0)
    p, ratio, _n, _a = bh.respiratory_hf(r, pk, 10_000.0)
    assert p == pytest.approx(4.5, rel=0.15) and ratio > 3


def test_no_peak_at_the_breathing_rate_is_a_ratio_near_one():
    r, pk = _breathing_heart(amp_ms=0.0, noise_ms=2.0)
    p, ratio, _n, _a = bh.respiratory_hf(r, pk, 10_000.0)
    assert p < 1.0 and ratio == pytest.approx(1.0, abs=0.5)


def test_the_power_is_not_given_where_it_cannot_be_measured():
    r, pk = _breathing_heart()
    nan3 = bh.respiratory_hf(r, pk, 10_000.0, t_lo=0.0, t_hi=20.0)     # too short
    assert np.isnan(nan3[0]) and nan3[2] == 0
    assert bh.respiratory_hf(r, pk, 10_000.0, t_lo=60.0, t_hi=95.0)[2] == 1
    r2, pk2 = _breathing_heart(f_br=1.9, rr_ms=250.0)                  # past half of 240 bpm
    aliased = bh.respiratory_hf(r2, pk2, 10_000.0)
    # Not measured, and now it says why: every window was past half the heart rate.
    assert aliased[2] == 0 and aliased[3] > 0
    assert np.isnan(bh.respiratory_hf(None, pk, 10_000.0)[0])


def test_a_missed_beat_does_not_add_to_the_power():
    r, pk = _breathing_heart()
    miss = pk[200:1500:100]
    kept = np.setdiff1d(pk, miss)
    bad = bh.respiratory_hf(r, kept, 10_000.0)[0]
    good = bh.respiratory_hf(r, kept, 10_000.0, breaks=miss)[0]
    assert bad > 10 and good == pytest.approx(4.5, rel=0.2)


def test_a_breathing_rate_past_half_the_heart_rate_is_called_an_alias():
    from ecg.core.analysis import breathing_alias_text

    # 210/min = 3.5 Hz against 300 bpm = 5 Hz sampled: Nyquist is 2.5 Hz.
    msg = breathing_alias_text(210.0, 300.0)
    assert "above half the mean heart rate" in msg and "3.50 Hz" in msg
    assert "folded back" in msg and "1.50 Hz" in msg          # |3.5 - 5| = 1.5
    # Inside the limit, or a rate missing: nothing is said.
    assert breathing_alias_text(120.0, 600.0) == ""           # 2 Hz under 5 Hz
    assert breathing_alias_text(210.0, None) == ""
    assert breathing_alias_text(None, 300.0) == ""
    assert breathing_alias_text(float("nan"), 300.0) == ""
    assert breathing_alias_text(210.0, float("nan")) == ""
    assert breathing_alias_text(0.0, 300.0) == ""


def test_where_the_breathing_is_said_only_out_of_hf():
    from ecg.core.analysis import breathing_band_text
    assert "in the LF band" in breathing_band_text(43.0)
    assert breathing_band_text(150.0) == "" == breathing_band_text(float("nan"))
    assert "below the LF band" in breathing_band_text(8.0)
    assert "in the LF band" in breathing_band_text(21.0)          # 0.35 Hz: LF from 0.15 Hz
    assert breathing_band_text(100.0) == ""
    assert "in the LF band" in breathing_band_text(100.0, ((0, .4), (.4, 2.), (2., 5.)))


# ── the coupling score (phase locking) ────────────────────────────

def _locked(dur=300.0, swing=30.0, hr0=420.0, coupled=True, seed=3):
    """(breaths, R peaks) of a heart whose rate swings by *swing* bpm once
    per breath (*coupled*), or at a rhythm of its own, unrelated to the
    breaths (not *coupled*). The breathing rhythm is ~1 Hz with some
    jitter; each beat is placed one interval after the last (the swing's
    phase then does not drift against the breaths, as it does when the
    beats are read off a fixed time grid)."""
    rng = np.random.default_rng(seed)
    from ecg.experimental.respiration import Breaths
    iv = 1.0 + 0.10 * rng.standard_normal(int(dur))
    t_b = 1.0 + np.cumsum(np.clip(iv, 0.5, 2.0))
    t_b = t_b[t_b < dur]
    r = Breaths(t_peak=t_b, t_on=t_b - 0.05, t_off=t_b + 0.05,
                prominence=np.ones(len(t_b)), env_t=np.arange(0, dur, 0.01),
                envelope=np.zeros(int(dur * 100)), smooth=np.zeros(int(dur * 100)),
                dominant_hz=1.0, amplitude=np.ones(len(t_b)))

    def hr_at(t):
        ph = (np.interp(t, t_b, np.arange(len(t_b)), left=0.0, right=len(t_b) - 1.0)
              if coupled else t * 0.81)
        return hr0 + 0.5 * swing * np.sin(2.0 * np.pi * ph)

    beats, t = [], float(t_b[0])
    while t < float(t_b[-1]):
        t += 60.0 / float(hr_at(t))
        beats.append(t)
    return r, np.round(np.asarray(beats) * FS).astype(int)


def test_the_coupling_score_is_one_when_every_breath_swings_alike():
    """The heart rate swings in step with every breath: the cycles agree,
    the swing is the one simulated and the heart rate peaks a quarter of
    the way into the cycle (a sine from each breath)."""
    r, pk = _locked()
    p = bh.phase_locking(r, pk, FS)
    assert p["n_cycles"] > 200
    assert p["plv"] > 0.95
    assert p["amp_bpm"] == pytest.approx(30.0, rel=0.2)
    assert p["phase_pct"] == pytest.approx(25.0, abs=8.0)
    assert len(p["bins"]) == bh.PHASE_BINS and np.isfinite(p["bins"]).all()
    assert int(np.nanargmax(p["bins"])) in (2, 3)        # the peak, in twelfths


def test_a_heart_rate_unrelated_to_the_breathing_scores_near_zero():
    """The same swing, at a rhythm of its own: the cycles fall anywhere in
    it and the score drops to about 0, which is what chance gives (the bias
    of a short recording is taken off)."""
    p = bh.phase_locking(*_locked(coupled=False), fs=FS)
    assert p["n_cycles"] > 200
    assert p["plv"] < 0.2
    # the cycles peak every which way: their mean points nowhere, so no
    # phase is given (and the score keeps PLV_DECIMALS digits, no more:
    # what is left of cancelling cycles differs from machine to machine)
    assert not np.isfinite(p["phase_pct"])
    assert p["plv"] == round(p["plv"], bh.PLV_DECIMALS)


def test_the_score_needs_enough_cycles():
    r, pk = _locked(dur=60.0)
    p = bh.phase_locking(r, pk, FS, t_lo=0.0, t_hi=5.0)
    assert p["n_cycles"] < bh.PLV_MIN_CYCLES
    assert not np.isfinite(p["plv"]) and not len(p["bins"])


def test_the_score_is_in_the_coupling_and_its_metrics():
    r, pk = _locked()
    c = bh.coupling(r, pk, FS)
    assert c.plv > 0.95 and c.plv_cycles > 200
    assert c.plv_amp_bpm == pytest.approx(30.0, rel=0.2)
    m = bh.coupling_metrics(c)
    assert m["rsa_plv"] == c.plv and m["rsa_plv_amp"] == c.plv_amp_bpm
    assert m["rsa_plv_phase"] == c.plv_phase_pct
    assert set(m) == {k for k, _n, _u in bh.COUPLING_METRICS}


def test_the_noise_stretches_are_left_out_of_the_score():
    """A stretch marked as noise leaves the score: its cycles are not
    measured."""
    r, pk = _locked()
    half = float(r.t_peak[len(r.t_peak) // 2])
    review = [{"op": resp_mod.NOISE_OP, "t_start": half, "t_end": float(r.t_peak[-1])}]
    n_all = bh.phase_locking(r, pk, FS)["n_cycles"]
    p = bh.phase_locking(r, pk, FS, review)
    assert bh.PLV_MIN_CYCLES < p["n_cycles"] < 0.6 * n_all
    assert p["plv"] > 0.95


def test_each_measured_cycle_carries_its_own_breathing_rate():
    """Coupling.per_cycle_rate goes with per_cycle, point for point: the
    swing is read against the rate it was measured at."""
    x, pk = _speeding()
    r = detect_breaths(x, FS, pk)
    cp = bh.coupling(r, pk, FS)
    assert len(cp.per_cycle_rate) == len(cp.per_cycle) == cp.n_cycles
    ok = np.isfinite(cp.per_cycle_rate)
    assert ok.all() and cp.per_cycle_rate.min() > 0
    # 1 Hz then 2 Hz then 1 Hz: both rates are among the cycles measured.
    assert np.any(np.abs(cp.per_cycle_rate - 60.0) < 6.0)
    assert np.any(np.abs(cp.per_cycle_rate - 120.0) < 12.0)
