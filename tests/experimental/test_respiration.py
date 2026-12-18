"""Breathing bursts between the beats (ecg.experimental.respiration): a
synthetic mouse trace with sharp beats every 185 ms and a 120 ms burst of
fast noise every 0.5 s (120 breaths / min) gives one breath per burst."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ecg.experimental.respiration import detect_breaths, emg_envelope

FS = 2000.0


def _trace(dur=60.0, breath_hz=2.0, rr_s=0.185, burst_s=0.12, seed=0, jitter=0.0, amp=0.25):
    rng = np.random.default_rng(seed)
    n = int(dur * FS)
    x = 0.02 * rng.standard_normal(n)
    pk = np.arange(int(0.05 * FS), n - int(0.05 * FS), int(rr_s * FS))
    k = np.arange(-6, 7)
    qrs = 5.0 * np.exp(-(k / 3.0) ** 2) - 2.0 * np.exp(-((k - 6) / 3.0) ** 2)
    for p in pk:
        x[p - 6:p + 7] += qrs
    t_b = np.arange(0.3, dur - 0.3, 1.0 / breath_hz)
    t_b = t_b + jitter * rng.standard_normal(len(t_b))
    for tb in t_b:
        a, b = int((tb - burst_s / 2) * FS), int((tb + burst_s / 2) * FS)
        x[a:b] += amp * rng.standard_normal(b - a) * np.hanning(b - a)
    return x, pk, t_b


def test_one_breath_per_burst():
    x, pk, t_b = _trace()
    r = detect_breaths(x, FS, pk)
    assert abs(r.n - len(t_b)) <= 2
    assert r.rate_bpm == pytest.approx(120, abs=4)
    assert r.dominant_hz == pytest.approx(2.0, abs=0.1)
    # each found breath is within 60 ms of a true burst centre
    d = np.min(np.abs(r.t_peak[:, None] - t_b[None, :]), axis=1)
    assert np.median(d) < 0.03 and np.all(d < 0.08)
    assert 50 < np.median(r.duration_ms) < 250
    assert np.all(r.t_on <= r.t_peak) and np.all(r.t_peak <= r.t_off)


def test_irregular_rhythm_and_other_rate():
    x, pk, t_b = _trace(breath_hz=3.0, burst_s=0.08, jitter=0.02, seed=3)
    r = detect_breaths(x, FS, pk)
    assert abs(r.n - len(t_b)) <= 0.05 * len(t_b)
    assert r.rate_bpm == pytest.approx(180, rel=0.08)


def test_beats_alone_give_a_flat_envelope():
    x, pk, _ = _trace(dur=20.0, amp=0.0)   # no burst
    _t, env = emg_envelope(x, FS, pk)
    # the QRS are blanked: no envelope peak at the heart rate
    assert np.max(env) < 3 * np.median(env)


def test_rows_and_low_rate_refused():
    x, pk, _ = _trace(dur=20.0)
    rows = detect_breaths(x, FS, pk).rows()
    assert rows[0]["interval_s"] is None and rows[1]["rate_bpm"] > 0
    assert set(rows[0]) >= {"t_on_s", "t_peak_s", "t_off_s", "duration_ms", "prominence"}
    with pytest.raises(ValueError, match="too low"):
        detect_breaths(x[::8], FS / 8, pk // 8)


def test_auto_tune_settles_on_the_burst_band():
    from ecg.experimental.respiration import BAND_LOWS, auto_tune
    x, pk, t_b = _trace(dur=90.0, seed=5)
    tu = auto_tune(x, FS, pk)
    assert tu.band[0] in BAND_LOWS and tu.band[1] <= 0.45 * FS
    assert 2.0 <= tu.blank_ms[0] <= 40.0 and 8.0 <= tu.blank_ms[1] <= 0.5 * 185
    assert tu.rhythmicity > 0.3 and tu.regularity > 0.9
    r = detect_breaths(x, FS, pk, band=tu.band, k_prominence=tu.k, blank_ms=tu.blank_ms)
    assert abs(r.n - len(t_b)) <= 2
    assert "band" in tu.text() and "k " in tu.text()


def test_blanking_window_covers_the_qrs():
    from ecg.experimental.respiration import blanking_window
    x, pk, _ = _trace(dur=30.0, amp=0.0)
    pre, post = blanking_window(x, FS, pk)
    # the synthetic QRS spans −3 to +6 ms, plus the ringing of the 50 Hz
    # high-pass around it; well short of the 35 ms default after the R
    assert 5.0 <= pre <= 30.0 and 10.0 <= post <= 30.0


def test_breath_metrics_over_windows():
    from ecg.experimental.respiration import BREATH_METRICS, breath_metrics
    x, pk, t_b = _trace(dur=60.0)
    r = detect_breaths(x, FS, pk)
    whole = breath_metrics(r)
    assert set(whole) == {k for k, _n, _u in BREATH_METRICS}
    assert whole["br_rate"] == pytest.approx(120, abs=4)
    assert whole["br_n"] == r.n and whole["br_iv_cv"] < 10
    first = breath_metrics(r, 0.0, 30.0)
    assert abs(first["br_n"] - 60) <= 2 and first["br_rate"] == pytest.approx(120, abs=4)
    empty = breath_metrics(r, 100.0, 200.0)
    assert empty["br_n"] == 0 and np.isnan(empty["br_rate"])
    assert breath_metrics(None)["br_n"] == 0


def test_a_long_interval_and_a_large_burst_are_flagged_and_excluded_on_demand():
    from ecg.experimental import respiration as resp
    x, pk, t_b = _trace(dur=40.0, seed=2)
    rng = np.random.default_rng(9)
    # a 1.5 s gap: no burst between 20 and 21.5 s (remove the bursts there)
    for tb in t_b[(t_b > 20.05) & (t_b < 21.45)]:
        a, b = int((tb - 0.07) * FS), int((tb + 0.07) * FS)
        x[a:b] = 0.02 * rng.standard_normal(b - a)
    # one burst 4× stronger
    tb = t_b[10]
    a, b = int((tb - 0.06) * FS), int((tb + 0.06) * FS)
    x[a:b] += 1.0 * rng.standard_normal(b - a) * np.hanning(b - a)
    r = detect_breaths(x, FS, pk)
    long_, large = resp.flags(r)
    assert long_.sum() == 1 and 21.4 < r.t_peak[1:][long_][0] < 22.0   # the breath ending it
    assert large.sum() >= 1 and np.min(np.abs(r.t_peak[large] - tb)) < 0.05
    # flagged: doubts only, every breath in the analysis
    m0 = resp.breath_metrics(r, review=[])
    assert m0["br_n"] == r.n and m0["br_excluded"] == 0
    assert set(m0) == {k for k, _n, _u in resp.BREATH_METRICS}
    cands = resp.candidates(r)
    burst = next(c for c in cands if c["kind"] == "burst")
    # a noise stretch over the burst: the breath out, and its two intervals
    noise = [{"op": "noise", "t_start": burst["t"], "t_end": burst["t_end"]}]
    assert resp.in_noise(burst, resp.noise_spans(noise))
    b_ok, i_ok, n_x = resp.kept(r, noise)
    assert n_x == 1 and not b_ok[burst["i"]] and b_ok.sum() == r.n - 1
    assert not i_ok[burst["i"]] and not i_ok[burst["i"] - 1]
    m1 = resp.breath_metrics(r, review=noise)
    assert m1["br_n"] == r.n - 1 and m1["br_excluded"] == 1
    t_r, rate = resp.rate_series(r, noise)
    assert len(rate) == int(i_ok.sum())
    # a stretch between two breaths: the interval out, the breaths in
    gap = next(c for c in cands if c["kind"] == "interval")
    mid = (gap["t"] + gap["t_end"]) / 2
    m2 = resp.breath_metrics(r, review=[{"op": "noise", "t_start": mid - 0.1,
                                         "t_end": mid + 0.1}])
    assert m2["br_n"] == r.n and m2["br_iv_mean"] < m0["br_iv_mean"]


def test_an_older_session_s_exclusions_still_count_as_noise():
    from ecg.experimental import respiration as resp
    x, pk, _t_b = _trace(dur=40.0, seed=2)
    r = detect_breaths(x, FS, pk)
    r.amplitude = np.asarray(r.amplitude, dtype=float).copy()
    r.amplitude[8] = 10 * float(np.median(r.amplitude))
    burst = next(c for c in resp.candidates(r) if c["kind"] == "burst")
    review: list = []
    resp.set_decision(review, burst, False)
    old = resp.kept(r, review)
    # as noise stretches: the same breaths and intervals out
    new = resp.kept(r, resp.legacy_noise(r, review))
    assert np.array_equal(old[0], new[0]) and np.array_equal(old[1], new[1])
    assert not old[0][burst["i"]]
    # a kept decision leaves nothing out
    resp.set_decision(review, burst, True)
    assert resp.legacy_noise(r, review) == [] and resp.kept(r, review)[2] == 0
    an = SimpleNamespace(breathing_review=[{"kind": "burst", "t": burst["t"], "ok": False}],
                         breathing_edits=[{"op": "add", "t": 1.0},
                                          {"op": "noise", "t_start": 3.0, "t_end": 4.0}])
    ex = resp.exclusions(an)
    assert len(ex) == 2 and resp.noise_spans(ex) == [(3.0, 4.0)]


def test_breathing_is_its_own_family():
    from ecg.core.metric_families import BREATHING, family_of
    from ecg.experimental.respiration import BREATH_METRICS
    assert {family_of(n) for _k, n, _u in BREATH_METRICS} == {BREATHING}
    assert family_of("Pause duration") != BREATHING and family_of("Mean RR") != BREATHING


def _slow_trace(dur=120.0, breath_hz=0.6, rr_s=0.15, burst_s=0.25, seed=0, resid=0.05,
                jitter=0.03):
    """Slow breathing (0.6 Hz: 36 / min) at 400 bpm, with a small residue of
    fast activity 40–65 ms after every R peak (beyond the blanking)."""
    rng = np.random.default_rng(seed)
    n = int(dur * FS)
    x = 0.02 * rng.standard_normal(n)
    pk = np.arange(int(0.05 * FS), n - int(0.1 * FS), int(rr_s * FS))
    k = np.arange(-6, 7)
    qrs = 5.0 * np.exp(-(k / 3.0) ** 2) - 2.0 * np.exp(-((k - 6) / 3.0) ** 2)
    for p in pk:
        x[p - 6:p + 7] += qrs
        a, b = p + int(0.040 * FS), p + int(0.065 * FS)
        x[a:b] += resid * rng.standard_normal(b - a)
    t_b = np.arange(0.5, dur - 0.5, 1.0 / breath_hz)
    t_b = t_b + jitter * rng.standard_normal(len(t_b))
    for tb in t_b:
        a, b = int((tb - burst_s / 2) * FS), int((tb + burst_s / 2) * FS)
        x[a:b] += 0.25 * rng.standard_normal(b - a) * np.hanning(b - a)
    return x, pk, t_b


def _tuned(x, pk):
    from ecg.experimental.respiration import auto_tune
    tu = auto_tune(x, FS, pk)
    return detect_breaths(x, FS, pk, band=tu.band, blank_ms=tu.blank_ms, k_prominence=tu.k)


def test_slow_breathing_is_not_split_by_its_harmonics():
    """36 breaths / min with the beats' residue: one breath per burst, not
    extra ones between them (the rhythm, not a harmonic, sets the spacing)."""
    x, pk, t_b = _slow_trace()
    r = _tuned(x, pk)
    assert abs(r.n - len(t_b)) <= 1
    assert r.rate_bpm == pytest.approx(36, abs=2)
    assert r.dominant_hz == pytest.approx(0.6, abs=0.05)


def test_a_rhythm_that_changes():
    x1, pk1, t1 = _slow_trace(dur=120.0, breath_hz=0.6, seed=1)
    x2, pk2, t2 = _slow_trace(dur=120.0, breath_hz=1.0, seed=2)
    r = _tuned(np.r_[x1, x2], np.r_[pk1, pk2 + len(x1)])
    assert abs(r.n - (len(t1) + len(t2))) <= 2


def test_the_beats_residue_is_taken_off():
    from ecg.experimental.respiration import emg_envelope
    x, pk, _ = _slow_trace(dur=30.0)
    xs, _pk, _ = _slow_trace(dur=30.0, resid=0.0)
    _t, env = emg_envelope(x, FS, pk)
    _t, env0 = emg_envelope(xs, FS, pk)
    # with the residue taken off, the envelope between the breaths is that
    # of the trace without residue
    assert np.median(env) == pytest.approx(np.median(env0), rel=0.25)


def test_decisions_are_kept_by_time():
    from ecg.experimental import respiration as resp
    review: list = []
    c = {"kind": "burst", "t": 12.0, "t_end": 12.1, "i": 3, "ratio": 3.0}
    assert resp.decision(c, review) is None
    resp.set_decision(review, c, True)
    # the same burst found again a little earlier (other settings): same decision
    assert resp.decision(dict(c, t=12.1), review) is True
    assert resp.decision(dict(c, kind="interval"), review) is None
    assert resp.decision(dict(c, t=13.0), review) is None
    resp.set_decision(review, dict(c, t=12.05), False)
    assert len(review) == 1 and resp.decision(c, review) is False
    resp.set_decision(review, c, None)
    assert review == []


def test_breaths_added_and_removed_by_the_user():
    from ecg.experimental.respiration import apply_edits, toggle_edit
    x, pk, t_b = _trace()
    det = detect_breaths(x, FS, pk)
    edits: list = []
    # a click on a found breath removes it
    j = det.n // 2
    t_gone = float(det.t_peak[j])
    assert toggle_edit(edits, apply_edits(det, edits), t_gone + 0.05) == "removed"
    res = apply_edits(det, edits)
    assert res.n == det.n - 1 and np.min(np.abs(res.t_peak - t_gone)) > 0.15
    # a click where it was adds it back, on the top of the burst
    true = float(t_b[np.argmin(np.abs(t_b - t_gone))])
    assert toggle_edit(edits, res, true + 0.07) == "added"
    res = apply_edits(det, edits)
    assert res.n == det.n
    k = int(np.flatnonzero(res.manual)[0])
    assert abs(res.t_peak[k] - true) < 0.06
    assert np.all(np.diff(res.t_peak) > 0)
    assert res.t_on[k] < res.t_peak[k] < res.t_off[k]
    # its amplitude is on the scale of the others: not a sigh
    assert res.amplitude[k] < 2.5 * np.median(res.amplitude)
    assert res.rows()[k]["added_by_user"] == "yes"
    # the edits hold on a new detection; a click on the added breath forgets it
    assert apply_edits(detect_breaths(x, FS, pk), edits).n == det.n
    assert toggle_edit(edits, res, float(res.t_peak[k])) == "removed"
    assert edits == [{"op": "remove", "t": round(t_gone, 4)}]
    # no edits: the breaths as found
    assert apply_edits(det, []) is det


def test_an_addition_on_a_breath_already_there_is_refused():
    from ecg.experimental.respiration import toggle_edit
    x, pk, _t_b = _trace()
    det = detect_breaths(x, FS, pk)
    edits: list = []
    # 0.2 s from a breath: the top of the activity nearby is that breath
    assert toggle_edit(edits, det, float(det.t_peak[5]) + 0.2) in ("exists", "removed")
    assert all(e["op"] != "add" for e in edits)


def test_a_breathing_that_speeds_up_keeps_one_breath_per_cycle():
    # a long slow stretch, then one 2.3× faster: the spacing allowed between
    # two breaths follows the local rhythm, not that of the whole trace
    xa, pa, ta = _trace(dur=600.0, breath_hz=0.68, seed=1)
    xb, pb, tb = _trace(dur=200.0, breath_hz=1.6, seed=2)
    x, pk = np.r_[xa, xb], np.r_[pa, pb + len(xa)]
    r = detect_breaths(x, FS, pk)
    fast = r.t_peak > 600.5
    assert int(fast.sum()) >= 0.95 * len(tb)               # was about half
    assert abs(int((~fast).sum()) - len(ta)) <= 2


def test_a_brief_speed_up_keeps_one_breath_per_cycle():
    # a stimulation: 8 s at twice the rhythm of the minute around it. The
    # spacing set by that minute dropped every other breath; those in the
    # middle of two breaths, as prominent, come back.
    xa, pa, ta = _trace(dur=60.0, breath_hz=1.1, seed=4)
    xb, pb, tb = _trace(dur=8.0, breath_hz=2.2, seed=5)
    xc, pc, tc = _trace(dur=60.0, breath_hz=1.1, seed=6)
    na, nb = len(xa), len(xb)
    x = np.r_[xa, xb, xc]
    pk = np.r_[pa, pb + na, pc + na + nb]
    r = detect_breaths(x, FS, pk)
    fast = (r.t_peak > 60.2) & (r.t_peak < 67.8)
    assert int(fast.sum()) >= len(tb) - 2                    # was about half
    assert abs(int((~fast).sum()) - len(ta) - len(tc)) <= 3  # nothing added elsewhere


def test_a_weak_breath_in_a_long_interval_is_offered():
    from ecg.experimental.respiration import candidates
    x, pk, t_b = _trace(dur=40.0, breath_hz=1.0, seed=7)
    x0, _pk, _tb = _trace(dur=40.0, breath_hz=1.0, seed=7, amp=0.0)   # same, no burst
    weak = float(t_b[20])
    a, b = int((weak - 0.06) * FS), int((weak + 0.06) * FS)
    x[a:b] = x0[a:b] + 0.12 * (x[a:b] - x0[a:b])       # that burst at 12 % of its size
    r = detect_breaths(x, FS, pk)
    assert np.min(np.abs(r.t_peak - weak)) > 0.5      # left out by the detection
    long_iv = [c for c in candidates(r) if c["kind"] == "interval"]
    assert len(long_iv) == 1 and long_iv[0]["maybe"] == pytest.approx(weak, abs=0.1)
    # none offered where the bursts are all there
    x, pk, _t = _trace(dur=40.0, breath_hz=1.0, seed=7)
    assert all(c.get("maybe") is None for c in candidates(detect_breaths(x, FS, pk)))


def test_the_local_median_is_the_windowed_median():
    from ecg.experimental.respiration import _local_median
    rng = np.random.default_rng(1)
    for n in (0, 1, 3, 8, 9, 10, 57):
        iv = rng.uniform(0.3, 1.5, n)
        want = [np.median(iv[max(0, j - 4):j + 5]) for j in range(n)]
        assert np.allclose(_local_median(iv), want)


def test_the_flagged_events_are_kept_until_the_breaths_change():
    from ecg.experimental import respiration as resp
    x, pk, _t_b = _trace(dur=40.0)
    det = detect_breaths(x, FS, pk)
    first = resp.candidates(det)
    assert resp.candidates(det) == first
    resp.candidates(det)[0:0] = [{"kind": "x"}]          # a caller's copy
    assert resp.candidates(det) == first
    # a new array (a burst grown): found again
    det.amplitude = np.asarray(det.amplitude, dtype=float).copy()
    det.amplitude[5] = 10 * float(np.median(det.amplitude))
    assert any(c["kind"] == "burst" and c["i"] == 5 for c in resp.candidates(det))


def test_the_preview_says_what_a_click_does():
    from ecg.experimental.respiration import apply_edits, edit_preview, toggle_edit
    x, pk, t_b = _trace()
    det = detect_breaths(x, FS, pk)
    j = det.n // 2
    p = float(det.t_peak[j])
    pv = edit_preview(det, p + 0.05)
    assert pv["op"] == "remove" and pv["t"] == p and pv["t_on"] < p < pv["t_off"]
    edits: list = []
    toggle_edit(edits, det, p + 0.05)
    res = apply_edits(det, edits)
    # where it was: an addition, snapped to the top of the burst, as the click does
    true = float(t_b[np.argmin(np.abs(t_b - p))])
    pv = edit_preview(res, true + 0.07)
    assert pv["op"] == "add" and abs(pv["t"] - true) < 0.06
    assert pv["t_on"] < pv["t"] < pv["t_off"]
    toggle_edit(edits, res, true + 0.07)
    added = apply_edits(det, edits)
    assert np.min(np.abs(added.t_peak - pv["t"])) < 1e-9
    # 0.2 s from a breath: the activity's top there is that breath
    assert edit_preview(det, float(det.t_peak[5]) + 0.2)["op"] in ("exists", "remove")


def _close_pair():
    """A trace with one breath missed right next to another (0.2 s apart)."""
    x, pk, t_b = _trace(seed=3)
    det = detect_breaths(x, FS, pk)
    j = det.n // 2
    p = float(det.t_peak[j])
    # a second burst 0.2 s after the breath j, as large as the others
    rng = np.random.default_rng(7)
    a, b = int((p + 0.2 - 0.06) * FS), int((p + 0.2 + 0.06) * FS)
    x = x.copy()
    x[a:b] += 0.25 * rng.standard_normal(b - a) * np.hanning(b - a)
    det = detect_breaths(x, FS, pk)
    # the detection merges them or finds both: remove the second if found
    near = np.abs(det.t_peak - (p + 0.2)) < 0.06
    if near.any():
        det = apply_edits_(det, [{"op": "remove", "t": float(det.t_peak[near][0])}])
    return det, p


def apply_edits_(res, edits):
    from ecg.experimental.respiration import apply_edits
    return apply_edits(res, edits)


def test_a_breath_can_be_added_between_two_close_ones():
    from ecg.experimental.respiration import edit_preview, toggle_edit
    det, p = _close_pair()
    # a click 0.12 s after the breath, nearer the missed one: not a removal
    # of the breath (zoomed out the pick reaches 0.15 s), an addition on the
    # missed burst's top
    pv = edit_preview(det, p + 0.12)
    assert pv["op"] == "add", pv
    assert abs(pv["t"] - (p + 0.2)) < 0.05
    edits: list = []
    assert toggle_edit(edits, det, p + 0.12) == "added"
    res = apply_edits_(det, edits)
    assert res.n == det.n + 1 and np.all(np.diff(res.t_peak) > 0)
    k = int(np.flatnonzero(res.manual)[0])
    # its burst stops halfway to the breath before it
    assert res.t_on[k] >= (p + res.t_peak[k]) / 2 - 1e-9
    # and holds on a new application
    assert apply_edits_(det, edits).n == res.n


def test_a_click_removes_only_the_breath_it_is_on():
    from ecg.experimental.respiration import edit_preview
    from ecg.experimental.respiration import Breaths  # noqa: F401
    det, p = _close_pair()
    # 0.03 s from the dot: removal; zoomed in (pick 0.02 s): an addition there
    assert edit_preview(det, p + 0.03)["op"] == "remove"
    assert edit_preview(det, p + 0.03, pick_s=0.02)["op"] != "remove"


def test_shift_click_adds_exactly_where_clicked():
    from ecg.experimental.respiration import edit_preview, toggle_edit
    x, pk, _t_b = _trace()
    det = detect_breaths(x, FS, pk)
    p = float(det.t_peak[5])
    # next to a breath: an ordinary click removes it, Shift+click adds one
    assert edit_preview(det, p + 0.05)["op"] == "remove"
    pv = edit_preview(det, p + 0.05, exact=True)
    assert pv["op"] == "add" and abs(pv["t"] - (p + 0.05)) < 0.01
    edits: list = []
    assert toggle_edit(edits, det, p + 0.05, exact=True) == "added"
    assert edits[0]["exact"] is True
    res = apply_edits_(det, edits)
    assert res.n == det.n + 1
    k = int(np.flatnonzero(res.manual)[0])
    assert abs(res.t_peak[k] - (p + 0.05)) < 0.01
    # a click on it removes it and forgets the addition
    assert toggle_edit(edits, res, float(res.t_peak[k]), pick_s=0.01) == "removed"
    assert edits == []
    # 10 ms from a breath: its burst stays on its side of the halfway point
    ed2: list = []
    assert toggle_edit(ed2, det, p + 0.01, exact=True) == "added"
    r2 = apply_edits_(det, ed2)
    k2 = int(np.flatnonzero(r2.manual)[0])
    assert r2.t_on[k2] >= (p + r2.t_peak[k2]) / 2 - 1e-9
    assert r2.t_on[k2] <= r2.t_peak[k2] <= r2.t_off[k2]
    # on the breath itself, Shift+click adds nothing
    assert toggle_edit(edits, det, p, exact=True) == "exists"
