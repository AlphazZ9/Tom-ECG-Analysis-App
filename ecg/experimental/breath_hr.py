# -*- coding: utf-8 -*-
"""
ecg.experimental.breath_hr
──────────────────────────
The breathing and the heart together, from the breaths of the Breathing tab
(ecg.experimental.respiration) and the R peaks:

* ``rate_grids``: the breathing rate and the heart rate on one even time
  grid (the excluded intervals left out, never bridged);
* ``around_events``: both rates around each event (an annotation's start:
  a stimulation, an injection), each event's mean before and after, the
  paired Wilcoxon test of the change (ecg.core.event_locked) and the median
  ± MAD trace;
* ``coupling``: the respiratory sinus arrhythmia (the heart rate's swing
  within each breath cycle) and the lag at which the heart rate follows the
  breathing rate (their cross-correlation over the slow changes);
* ``respiratory_hf``: the power of the RR intervals at the breathing rate,
  wherever that rate is (under anaesthesia it is often below the HF band).

Pure NumPy / SciPy: no UI, safe in a thread. Times are in seconds from the
start of the trace the breaths were found on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from ecg.core.analysis import band_mask, hrv_spectrum_gapped, rr_interval_series
from ecg.core.event_locked import (event_locked_traces, event_window_means, group_summary,
                                   wilcoxon_paired)
from ecg.core.models import MouseECG
from ecg.experimental import respiration as resp

GRID_HZ = 2.0           # the even grid of both rates (s⁻¹)
HR_SMOOTH_S = 2.0       # the heart rate's running median on that grid (s)

# (key, name, unit) of the rates locked to the events
EVENT_SERIES = (("br", "Breathing rate", "/min"), ("hr", "Heart rate", "bpm"))


def _hr_beats(rpeaks: "Optional[np.ndarray]", fs: float) -> "tuple[np.ndarray, np.ndarray]":
    """(time of each beat after the first, s; heart rate, bpm), the RR out
    of 25–1500 bpm left out (a missed or extra beat)."""
    if rpeaks is None or len(rpeaks) < 3:
        return np.array([]), np.array([])
    rp = np.asarray(rpeaks, dtype=float)
    hr = 60.0 * fs / np.diff(rp)
    ok = np.isfinite(hr) & (hr > 25.0) & (hr < 1500.0)
    return rp[1:][ok] / fs, hr[ok]


def _on_grid(t_pts: np.ndarray, y: np.ndarray, grid: np.ndarray, max_gap: float
             ) -> np.ndarray:
    """*y* (at *t_pts*) interpolated on *grid*; NaN farther than *max_gap*
    from a point on either side (a gap: never bridged) and outside them."""
    out = np.full(len(grid), np.nan)
    if len(t_pts) < 2:
        return out
    out = np.interp(grid, t_pts, y, left=np.nan, right=np.nan)
    j = np.clip(np.searchsorted(t_pts, grid), 1, len(t_pts) - 1)
    gap = t_pts[j] - t_pts[j - 1]
    out[gap > max_gap] = np.nan
    return out


def rate_grids(res: "resp.Breaths", review: "Sequence[dict]" = (),
               rpeaks: "Optional[np.ndarray]" = None, fs: float = 1.0,
               grid_hz: float = GRID_HZ) -> "tuple[np.ndarray, dict[str, np.ndarray]]":
    """(grid, {"br": breaths / min, "hr": bpm}) on one even grid over the
    trace. The breathing rate of each breath (60 / its interval, the
    excluded intervals left out) at the middle of its interval; a gap of
    more than 3 intervals (excluded ones, a pause) is NaN. The heart rate,
    beat to beat, with a HR_SMOOTH_S running median."""
    end = float(res.env_t[-1]) if len(res.env_t) else 0.0
    grid = np.arange(0.0, end, 1.0 / grid_hz)
    t_r, rate = resp.rate_series(res, review)
    if len(t_r) > 1:
        med_iv = float(np.median(np.diff(t_r)))
        br = _on_grid(t_r, rate, grid, max(3.0 * med_iv, 1.0))
    else:
        br = np.full(len(grid), np.nan)
    t_h, hr = _hr_beats(rpeaks, fs)
    if len(t_h) > 1:
        hr_g = _on_grid(t_h, hr, grid, 2.0)
        k = max(1, int(round(HR_SMOOTH_S * grid_hz)))
        if k > 1:
            s = pd.Series(hr_g).rolling(k, center=True, min_periods=1).median()
            hr_g = np.where(np.isfinite(hr_g), s.to_numpy(), np.nan)
    else:
        hr_g = np.full(len(grid), np.nan)
    return grid, {"br": br, "hr": hr_g}


# ── around the events ─────────────────────────────────────────────

@dataclass
class EventResponse:
    """The rates around the events (onsets in s from the trace start)."""
    onsets: np.ndarray
    labels: "list[str]"
    pre_s: float
    post_s: float
    table: pd.DataFrame                   # one row per event (event_window_means)
    t_rel: np.ndarray                     # s from the onset
    traces: "dict[str, np.ndarray]"       # key → (n_events, len(t_rel))
    summary: "dict[str, tuple[np.ndarray, np.ndarray]]"   # key → (median, MAD)
    tests: "dict[str, dict]"              # key → wilcoxon_paired + medians
    durations: np.ndarray = field(default_factory=lambda: np.array([]))

    def text(self, key: str) -> str:
        """One line: median before → after, the change and its test."""
        name, unit = next((n, u) for k, n, u in EVENT_SERIES if k == key)
        t = self.tests.get(key) or {}
        n = int(t.get("n", 0) or 0)
        if not n:
            return f"{name}: no event with both windows covered"
        p = t.get("p_value", float("nan"))
        p_txt = "p = n/a (too few events)" if not np.isfinite(p) else f"p = {p:.3g}"
        return (f"{name}: {t['median_pre']:.0f} → {t['median_post']:.0f} {unit} "
                f"(median change {t['median_delta']:+.1f}, Wilcoxon {p_txt}, n = {n})")


def around_events(res: "resp.Breaths", events: "Sequence[tuple[float, str]]",
                  review: "Sequence[dict]" = (), rpeaks: "Optional[np.ndarray]" = None,
                  fs: float = 1.0, pre_s: float = 30.0, post_s: float = 60.0,
                  other_onsets: "Sequence[float]" = (),
                  require_isolated: bool = False,
                  durations: "Optional[np.ndarray]" = None) -> EventResponse:
    """The breathing rate and the heart rate around each event's onset:
    their mean over *pre_s* before and *post_s* after (an event counts for
    a rate when 80 % of both windows have it; with *require_isolated*, only
    when no other event or annotation falls inside its windows), the paired
    two-sided Wilcoxon test of after vs before, and the traces (median ±
    MAD over the events). Raises ValueError without an event or a breath."""
    if not events:
        raise ValueError("No event to lock to.")
    if res is None or res.n < 3:
        raise ValueError("Find the breaths first.")
    grid, series = rate_grids(res, review, rpeaks, fs)
    if not np.isfinite(series["hr"]).any():
        series = {"br": series["br"]}
    onsets = np.array([float(o) for o, _l in events])
    labels = [str(lab) for _o, lab in events]
    table = event_window_means(grid, series, onsets, labels, pre_s, post_s,
                               require_isolated=require_isolated,
                               other_onsets=np.asarray(list(other_onsets), dtype=float)
                               if len(other_onsets) else None)
    t_rel, traces = event_locked_traces(grid, series, onsets, pre_s, post_s,
                                        fs_out=GRID_HZ, zscore=False)
    tests: "dict[str, dict]" = {}
    # The median trace of each rate is over the events valid for it, as its
    # test and the "median of n events" legend: a partly covered event does
    # not pull it.
    valid_traces: "dict[str, np.ndarray]" = {}
    for key in series:
        ok = table[f"{key}_valid"].to_numpy(bool) if f"{key}_valid" in table else \
            table["valid"].to_numpy(bool)
        valid_traces[key] = np.atleast_2d(traces[key])[ok]
        pre = table[f"{key}_pre"].to_numpy(float)[ok]
        post = table[f"{key}_post"].to_numpy(float)[ok]
        t = dict(wilcoxon_paired(pre, post))
        fin = np.isfinite(pre) & np.isfinite(post)
        t["median_pre"] = float(np.median(pre[fin])) if fin.any() else float("nan")
        t["median_post"] = float(np.median(post[fin])) if fin.any() else float("nan")
        t["median_delta"] = float(np.median(post[fin] - pre[fin])) if fin.any() else float("nan")
        t["n"] = int(fin.sum())
        tests[key] = t
    return EventResponse(onsets=onsets, labels=labels, pre_s=float(pre_s),
                         post_s=float(post_s), table=table, t_rel=t_rel, traces=traces,
                         summary=group_summary(valid_traces), tests=tests,
                         durations=np.asarray(durations if durations is not None else [],
                                              dtype=float))


def event_rows(er: EventResponse, t0: float = 0.0) -> "list[dict]":
    """The per-event table, for a CSV: onset (recording time), label, each
    rate before / after / change and whether it counts."""
    rows = []
    for i, r in er.table.reset_index(drop=True).iterrows():
        row = {"onset_s": round(float(er.onsets[i]) + t0, 4), "label": r["label"],
               "isolated": "yes" if bool(r.get("isolated", True)) else "no"}
        for key, _n, _u in EVENT_SERIES:
            if f"{key}_pre" not in r:
                continue
            row[f"{key}_before"] = round(float(r[f"{key}_pre"]), 3)
            row[f"{key}_after"] = round(float(r[f"{key}_post"]), 3)
            row[f"{key}_change"] = round(float(r[f"{key}_delta"]), 3)
            ok = r.get(f"{key}_valid", r.get("valid", True))
            row[f"{key}_counts"] = "yes" if bool(ok) else "no"
        rows.append(row)
    return rows


# ── cardio-respiratory coupling ───────────────────────────────────

@dataclass
class Coupling:
    """The heart rate's swing within each breath, and its lag to the breathing."""
    rsa_bpm: float            # median over the breaths of (max − min) heart rate in the cycle
    rsa_pct: float            # the same, % of the cycle's mean heart rate
    n_cycles: int             # breath cycles measured
    lag_s: float              # the heart rate follows the breathing rate by this (s; < 0: leads)
    lag_r: float              # their correlation at that lag (−1..1)
    per_cycle: np.ndarray = field(default_factory=lambda: np.array([]))  # swing, bpm
    per_cycle_rate: np.ndarray = field(default_factory=lambda: np.array([]))  # its cycle, /min
    hf_ms2: float = float("nan")      # RR power at the breathing rate (respiratory_hf)
    hf_ratio: float = float("nan")    # the same over that of the bands beside it
    hf_windows: int = 0               # the windows both are the median of
    hf_aliased: int = 0               # windows left out: breathing past half the heart rate
    plv: float = float("nan")         # the cycles' agreement on one swing (0 by chance, 1 same every cycle)
    plv_amp_bpm: float = float("nan")  # the swing that agrees, peak to trough (bpm)
    plv_phase_pct: float = float("nan")  # where in the cycle the heart rate peaks (% of it)
    plv_cycles: int = 0               # cycles the three above rest on
    phase_bins: np.ndarray = field(default_factory=lambda: np.array([]))  # mean HR − cycle mean, PHASE_BINS bins
    phase_sem: np.ndarray = field(default_factory=lambda: np.array([]))   # its standard error
    phase_n: np.ndarray = field(default_factory=lambda: np.array([]))     # beats per bin


COUPLING_METRICS: "list[tuple[str, str, str]]" = [
    # (the names say "breath": ecg.core.metric_families files them under Breathing)
    ("rsa_bpm", "HR swing per breath (RSA)", "bpm"),
    ("rsa_pct", "HR swing per breath (RSA, %)", "%"),
    ("rsa_plv", "Breath–HR coupling", ""),
    ("rsa_plv_amp", "HR swing coupled to the breath", "bpm"),
    ("rsa_plv_phase", "HR peak in the breath cycle", "%"),
    ("hr_lag_s", "HR lag to breathing rate", "s"),
    ("hr_lag_r", "HR–breathing rate correlation", ""),
    ("br_hf_ms2", "HF power at the breathing rate", "ms²"),
    ("br_hf_ratio", "Breathing peak / bands beside it (RR)", ""),
]

# respiratory_hf: the breathing rate drifts, so the band follows it window by window
HF_WIN_S = 60.0         # one spectrum and one breathing rate per window
HF_MIN_WIN_S = 30.0     # a shorter stretch (a short segment) is not measured
HF_HALF = 0.20          # the band: ± this share of the breathing rate …
HF_HALF_MIN_HZ = 0.10   # … and at least this (the spectrum's resolution)
HF_MIN_COVER = 0.80     # share of the window under kept breath intervals

MAX_LAG_S = 30.0        # the lags searched, each way
SLOW_WIN_S = 10.0       # the rates' running mean before the cross-correlation

# ── the coupling score: does the heart rate swing the same way every breath ──
PLV_MIN_BEATS = 4       # beats needed inside a cycle to measure its swing
PLV_MIN_CYCLES = 8      # cycles needed for a score
PLV_MAX_CYCLE_S = 8.0   # a longer cycle is a pause, not a breath cycle
PLV_BEAT_DEV = 0.25     # a beat whose rate is this far off the cycle's median is left out
PHASE_BINS = 12         # bins of the mean heart rate over the cycle (the figure)
PLV_DECIMALS = 3        # the score is rounded here (see phase_locking)
RAYLEIGH_MIN = 3.0      # n x R^2 above this: the cycles agree beyond chance (p ~ 0.05)


def _phase_weights(ph: np.ndarray) -> np.ndarray:
    """How much of the cycle each beat stands for (radians, summing to 2π):
    half the way to the beat before and half the way to the one after, the
    cycle closing on itself."""
    if len(ph) == 1:
        return np.array([2.0 * np.pi])
    before = np.r_[ph[-1] - 2.0 * np.pi, ph[:-1]]
    after = np.r_[ph[1:], ph[0] + 2.0 * np.pi]
    return (after - before) / 2.0


def _cycle_vectors(res: "resp.Breaths", review: "Sequence[dict]", t_h: np.ndarray,
                   hr: np.ndarray, t_lo: float, t_hi: float
                   ) -> "tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]":
    """(one complex number per breath cycle, the phases, the heart rates).

    In each cycle (one breath to the next, both kept, inside *t_lo*..*t_hi*,
    no excluded interval and no longer than PLV_MAX_CYCLE_S) a cosine of the
    cycle's own phase is fitted to the beat-to-beat heart rate: the complex
    number is that cosine's size (bpm, half the peak-to-trough swing) and the
    phase at which the rate peaks. A beat whose rate is more than
    PLV_BEAT_DEV off the cycle's median is left out (a missed or extra beat),
    and a cycle with fewer than PLV_MIN_BEATS beats left is not measured."""
    if res is None or res.n < 2 or len(t_h) < 4:
        return np.array([]), [], []
    _b_ok, i_ok, _n = resp.kept(res, review)
    tp = res.t_peak
    # Each rate is the one of the interval before its beat: it is placed at
    # that interval's middle, or the phase found would be late by half a
    # beat (a tenth of a breath cycle in a mouse).
    t_h = t_h - 30.0 / hr
    order = np.argsort(t_h, kind="stable")
    t_h, hr = t_h[order], hr[order]
    lo_i = np.searchsorted(t_h, tp[:-1], side="left")
    hi_i = np.searchsorted(t_h, tp[1:], side="left")
    vec: "list[complex]" = []
    phases: "list[np.ndarray]" = []
    rates: "list[np.ndarray]" = []
    for i in range(res.n - 1):
        a, b = float(tp[i]), float(tp[i + 1])
        if not i_ok[i] or a < t_lo or b > t_hi or b - a > PLV_MAX_CYCLE_S or b <= a:
            continue
        x, y = t_h[lo_i[i]:hi_i[i]], hr[lo_i[i]:hi_i[i]]
        if len(y) < PLV_MIN_BEATS:
            continue
        med = float(np.median(y))
        ok = np.abs(y / med - 1.0) <= PLV_BEAT_DEV if med > 0 else np.ones(len(y), bool)
        x, y = x[ok], y[ok]
        if len(y) < PLV_MIN_BEATS:
            continue
        ph = 2.0 * np.pi * (x - a) / (b - a)
        # The first Fourier coefficient of the rate over the cycle, each beat
        # weighted by the share of the cycle it stands for (the beats are not
        # evenly spread). Sums only: a least-squares fit of the same cosine
        # gives the same answer, but through a solver whose last digits
        # differ between machines, and on a cycle of four beats that showed
        # in the result.
        w = _phase_weights(ph)
        mean_y = float(np.sum(w * y) / (2.0 * np.pi))
        z = complex(np.sum(w * (y - mean_y) * np.exp(1j * ph)) / np.pi)
        if not np.isfinite(z.real) or not np.isfinite(z.imag) or z == 0:
            continue
        vec.append(z)
        phases.append(ph)
        rates.append(y - mean_y)
    return np.asarray(vec, dtype=complex), phases, rates


def phase_locking(res: "Optional[resp.Breaths]", rpeaks: "Optional[np.ndarray]", fs: float,
                  review: "Sequence[dict]" = (), t_lo: float = 0.0,
                  t_hi: float = float("inf")) -> "dict[str, Any]":
    """How alike the heart rate's swing is from one breath to the next.

    Every cycle gives the size and the phase of its swing (_cycle_vectors);
    the score is how much the phases agree, 1 when the heart rate peaks at
    the same point of every cycle and 0 on average when they are unrelated
    (the phase locking value, with its bias for few cycles taken off, so a
    short segment is not scored higher than a long one). It needs no
    shuffled control to say what chance looks like, but it says nothing
    about *why* the two agree: the breathing is read on the ECG trace, so a
    movement stirs both at once.

    Also: the swing that agrees (``amp_bpm``, peak to trough), where in the
    cycle the heart rate peaks (``phase_pct``, % of the cycle from its
    breath; nan while the cycles do not agree beyond chance, where that
    peak points nowhere), and the mean heart rate over the cycle in PHASE_BINS bins
    (``bins``, ``sem``, ``n``: the figure of the Breathing tab).
    nan / empty under PLV_MIN_CYCLES cycles."""
    out: "dict[str, Any]" = {"plv": float("nan"), "amp_bpm": float("nan"),
                             "phase_pct": float("nan"), "n_cycles": 0,
                             "bins": np.array([]), "sem": np.array([]),
                             "n": np.array([])}
    t_h, hr = _hr_beats(rpeaks, fs)
    vec, phases, rates = _cycle_vectors(res, review, t_h, hr, t_lo, t_hi)
    n = len(vec)
    out["n_cycles"] = n
    if n < PLV_MIN_CYCLES:
        return out
    unit = vec / np.abs(vec)
    mean_unit = complex(np.mean(unit))
    r2 = float(abs(mean_unit) ** 2)
    # Rounded to PLV_DECIMALS: below that the score is the leftover of
    # cycles pointing every way, whose last digits differ from machine to
    # machine, and nothing that small means anything on a 0–1 score.
    out["plv"] = round(float(np.clip((n * r2 - 1.0) / (n - 1.0), 0.0, 1.0)), PLV_DECIMALS)
    out["amp_bpm"] = 2.0 * float(np.median(np.abs(vec)))
    # Where the cycles do not agree beyond chance (Rayleigh: n R² above
    # RAYLEIGH_MIN is about p < 0.05), they peak every which way and their
    # mean points nowhere: no phase is given.
    if n * r2 > RAYLEIGH_MIN:
        out["phase_pct"] = round(float(np.degrees(np.angle(mean_unit)) % 360.0) / 3.6, 2)
    ph = np.concatenate(phases)
    y = np.concatenate(rates)
    edges = np.linspace(0.0, 2.0 * np.pi, PHASE_BINS + 1)
    idx = np.clip(np.digitize(ph, edges) - 1, 0, PHASE_BINS - 1)
    bins = np.full(PHASE_BINS, np.nan)
    sem = np.full(PHASE_BINS, np.nan)
    counts = np.zeros(PHASE_BINS, dtype=int)
    for k in range(PHASE_BINS):
        v = y[idx == k]
        counts[k] = len(v)
        if len(v):
            bins[k] = float(np.mean(v))
            sem[k] = float(np.std(v) / np.sqrt(len(v))) if len(v) > 1 else 0.0
    out["bins"], out["sem"], out["n"] = bins, sem, counts
    return out


def coupling(res: "resp.Breaths", rpeaks: "Optional[np.ndarray]", fs: float,
             review: "Sequence[dict]" = (), t_lo: float = 0.0,
             t_hi: float = float("inf"), breaks: "Optional[np.ndarray]" = None,
             rr_bounds: "Optional[tuple[float, float]]" = None) -> Coupling:
    """The respiratory sinus arrhythmia: in each breath cycle (from one
    breath to the next, both in the analysis, *t_lo*..*t_hi*) with at least
    3 beats, the heart rate's maximum minus its minimum (beat to beat),
    their median (bpm and % of the cycle's mean rate). The lag: the
    cross-correlation of the breathing rate and the heart rate, each
    averaged over SLOW_WIN_S and detrended, within ±MAX_LAG_S; positive when
    the heart rate follows. The RR power at the breathing rate:
    ``respiratory_hf``, on the RR intervals HRV keeps (*breaks*, *rr_bounds*)."""
    nan = float("nan")
    t_h, hr = _hr_beats(rpeaks, fs)
    swings, pct, rates = [], [], []
    if res is not None and res.n > 2 and len(t_h) > 3:
        b_ok, i_ok, _n = resp.kept(res, review)
        tp = res.t_peak
        lo_idx = np.searchsorted(t_h, tp[:-1], side="left")
        hi_idx = np.searchsorted(t_h, tp[1:], side="left")
        for i in range(res.n - 1):
            if not i_ok[i] or tp[i] < t_lo or tp[i + 1] > t_hi:
                continue
            seg = hr[lo_idx[i]:hi_idx[i]]
            if len(seg) >= 3:
                swings.append(float(seg.max() - seg.min()))
                pct.append(100.0 * swings[-1] / float(np.mean(seg)))
                # The cycle's own rate, to show the swing against it: the
                # swing follows the breathing rate on its own, so a swing
                # read without it can be a rate change in disguise.
                dt = float(tp[i + 1] - tp[i])
                rates.append(60.0 / dt if dt > 0 else nan)
    lag, r_best = nan, nan
    if res is not None and res.n > 10 and len(t_h) > 10:
        grid, s = rate_grids(res, review, rpeaks, fs, grid_hz=GRID_HZ)
        m = (grid >= t_lo) & (grid <= t_hi)
        br, hg = s["br"][m], s["hr"][m]
        ok = np.isfinite(br) & np.isfinite(hg)
        if ok.sum() > 4 * MAX_LAG_S * GRID_HZ:
            k = max(1, int(SLOW_WIN_S * GRID_HZ))

            def slow(y: np.ndarray) -> np.ndarray:
                # Only short holes are filled (up to the smoothing window);
                # an excluded stretch or a pause stays missing, and the slow
                # rate is not carried into it by the rolling mean either.
                y = pd.Series(y).interpolate(limit=k, limit_area="inside").to_numpy()
                gap = ~np.isfinite(y)
                y = pd.Series(y).rolling(k, center=True, min_periods=1).mean().to_numpy(copy=True)
                y[gap] = np.nan
                x = np.arange(len(y))
                fin = np.isfinite(y)
                if fin.sum() > 2:
                    y = y - np.polyval(np.polyfit(x[fin], y[fin], 1), x)
                return y

            a, b = slow(br), slow(hg)
            a = (a - np.nanmean(a)) / (np.nanstd(a) or 1.0)
            b = (b - np.nanmean(b)) / (np.nanstd(b) or 1.0)
            n = len(a)
            L = int(MAX_LAG_S * GRID_HZ)
            lags = np.arange(-L, L + 1)
            # Each lag over the samples measured on both sides only; a lag
            # with too few of them (under 2 x the lag range) is not scored.
            cc = np.full(len(lags), np.nan)
            for i_l, l in enumerate(lags):
                prod = a[max(0, -l):n - max(0, l)] * b[max(0, l):n - max(0, -l)]
                fin = np.isfinite(prod)
                if fin.sum() >= 2 * MAX_LAG_S * GRID_HZ:
                    cc[i_l] = float(prod[fin].mean())
            if np.isfinite(cc).any():
                j = int(np.nanargmax(np.abs(cc)))
                lag, r_best = float(lags[j] / GRID_HZ), float(cc[j])
    hf, ratio, n_win, n_alias = respiratory_hf(res, rpeaks, fs, review, t_lo, t_hi,
                                               breaks, rr_bounds)
    pl = phase_locking(res, rpeaks, fs, review, t_lo, t_hi)
    return Coupling(hf_ms2=hf, hf_ratio=ratio, hf_windows=n_win, hf_aliased=n_alias,
                    plv=pl["plv"], plv_amp_bpm=pl["amp_bpm"],
                    plv_phase_pct=pl["phase_pct"], plv_cycles=int(pl["n_cycles"]),
                    phase_bins=pl["bins"], phase_sem=pl["sem"], phase_n=pl["n"],
                    rsa_bpm=float(np.median(swings)) if swings else nan,
                    rsa_pct=float(np.median(pct)) if pct else nan,
                    n_cycles=len(swings), lag_s=lag, lag_r=r_best,
                    per_cycle=np.asarray(swings, dtype=float),
                    per_cycle_rate=np.asarray(rates, dtype=float))


def coupling_metrics(c: Coupling) -> "dict[str, float]":
    """COUPLING_METRICS' values of *c*."""
    return {"rsa_bpm": c.rsa_bpm, "rsa_pct": c.rsa_pct, "hr_lag_s": c.lag_s,
            "hr_lag_r": c.lag_r, "br_hf_ms2": c.hf_ms2, "br_hf_ratio": c.hf_ratio,
            "rsa_plv": c.plv, "rsa_plv_amp": c.plv_amp_bpm,
            "rsa_plv_phase": c.plv_phase_pct}


def respiratory_hf(res: "Optional[resp.Breaths]", rpeaks: "Optional[np.ndarray]", fs: float,
                   review: "Sequence[dict]" = (), t_lo: float = 0.0,
                   t_hi: float = float("inf"), breaks: "Optional[np.ndarray]" = None,
                   rr_bounds: "Optional[tuple[float, float]]" = None
                   ) -> "tuple[float, float, int, int]":
    """(power, ratio, windows, aliased): the power (ms²) of the RR intervals within
    ± HF_HALF of the breathing rate, and that power over the one of the two
    half-bands beside it (about 1: no peak at the breathing rate, the power is
    only the background's).

    *t_lo*..*t_hi* is cut in windows of HF_WIN_S; each has its own breathing
    rate (median of the intervals kept) and its own spectrum (the one of
    LF / HF, hrv_spectrum_gapped), and both results are the median over the
    windows. A window is left out when the breaths kept do not cover
    HF_MIN_COVER of it, when its spectrum is withheld, or when the band goes
    past half its heart rate -- *aliased* counts those last ones, so that the
    tab can say why a stretch has no value instead of dropping it in silence.
    (nan, nan, 0, 0) without any."""
    nan = float("nan")
    if res is None or res.n < 3 or rpeaks is None or len(rpeaks) < 4:
        return nan, nan, 0, 0
    lo, hi = rr_bounds or (MouseECG.RR_MIN_MS, MouseECG.HRV_RR_MAX_DEFAULT_MS)
    rr = rr_interval_series(rpeaks, fs, lo, hi, breaks=breaks)
    start = max(float(t_lo), 0.0)
    end = min(float(t_hi), float(rr["t_s"][-1]))
    if end - start < HF_MIN_WIN_S:
        return nan, nan, 0, 0
    n_win = max(1, int((end - start) / HF_WIN_S))
    win = min(HF_WIN_S, end - start)
    _b, i_ok, _n = resp.kept(res, review)
    iv, t0, t1 = res.intervals, res.t_peak[:-1], res.t_peak[1:]
    powers, ratios, n_alias = [], [], 0
    for k in range(n_win):
        a, b = start + k * win, start + (k + 1) * win
        q = i_ok & (t0 >= a) & (t1 <= b)
        if q.sum() < 5 or float(iv[q].sum()) < HF_MIN_COVER * win:
            continue
        m = (rr["t_s"] >= a) & (rr["t_s"] < b)
        spec, _why = hrv_spectrum_gapped(rr["rr_ms"][m], rr["valid"][m], rr["t_s"][m])
        if spec is None:
            continue
        f0 = 1.0 / float(np.median(iv[q]))
        half = max(HF_HALF * f0, HF_HALF_MIN_HZ)
        if f0 + half > 500.0 / float(np.mean(rr["rr_ms"][m & rr["valid"]])):
            n_alias += 1
            continue                                 # past half the heart rate
        f, p, df = spec["freqs"], spec["psd"], float(spec["df_hz"])
        inside = float(p[band_mask(f, (f0 - half, f0 + half))].sum() * df)
        beside = float(p[band_mask(f, (max(f0 - 1.5 * half, df), f0 - half))].sum() * df
                       + p[band_mask(f, (f0 + half, f0 + 1.5 * half))].sum() * df)
        powers.append(inside)
        n_in = int(band_mask(f, (f0 - half, f0 + half)).sum())
        n_be = int(band_mask(f, (max(f0 - 1.5 * half, df), f0 - half)).sum()
                   + band_mask(f, (f0 + half, f0 + 1.5 * half)).sum())
        if n_in and n_be and beside > 0:
            ratios.append((inside / n_in) / (beside / n_be))
    if not powers:
        return nan, nan, 0, n_alias
    return (float(np.median(powers)), float(np.median(ratios)) if ratios else nan,
            len(powers), n_alias)
