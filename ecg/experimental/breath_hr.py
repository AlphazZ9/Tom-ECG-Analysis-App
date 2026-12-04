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
  breathing rate (their cross-correlation over the slow changes).

Pure NumPy / SciPy: no UI, safe in a thread. Times are in seconds from the
start of the trace the breaths were found on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ecg.core.event_locked import (event_locked_traces, event_window_means, group_summary,
                                   wilcoxon_paired)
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


COUPLING_METRICS: "list[tuple[str, str, str]]" = [
    # (the names say "breath": ecg.core.metric_families files them under Breathing)
    ("rsa_bpm", "HR swing per breath (RSA)", "bpm"),
    ("rsa_pct", "HR swing per breath (RSA, %)", "%"),
    ("hr_lag_s", "HR lag to breathing rate", "s"),
    ("hr_lag_r", "HR–breathing rate correlation", ""),
]

MAX_LAG_S = 30.0        # the lags searched, each way
SLOW_WIN_S = 10.0       # the rates' running mean before the cross-correlation


def coupling(res: "resp.Breaths", rpeaks: "Optional[np.ndarray]", fs: float,
             review: "Sequence[dict]" = (), t_lo: float = 0.0,
             t_hi: float = float("inf")) -> Coupling:
    """The respiratory sinus arrhythmia: in each breath cycle (from one
    breath to the next, both in the analysis, *t_lo*..*t_hi*) with at least
    3 beats, the heart rate's maximum minus its minimum (beat to beat),
    their median (bpm and % of the cycle's mean rate). The lag: the
    cross-correlation of the breathing rate and the heart rate, each
    averaged over SLOW_WIN_S and detrended, within ±MAX_LAG_S; positive when
    the heart rate follows."""
    nan = float("nan")
    t_h, hr = _hr_beats(rpeaks, fs)
    swings, pct = [], []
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
    return Coupling(rsa_bpm=float(np.median(swings)) if swings else nan,
                    rsa_pct=float(np.median(pct)) if pct else nan,
                    n_cycles=len(swings), lag_s=lag, lag_r=r_best,
                    per_cycle=np.asarray(swings, dtype=float))


def coupling_metrics(c: Coupling) -> "dict[str, float]":
    """COUPLING_METRICS' values of *c*."""
    return {"rsa_bpm": c.rsa_bpm, "rsa_pct": c.rsa_pct, "hr_lag_s": c.lag_s,
            "hr_lag_r": c.lag_r}
