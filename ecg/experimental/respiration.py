"""Breaths found in the ECG trace (experimental).

On subcutaneous mouse ECG leads, each breath shows as a short burst of
fast, low-amplitude activity between the beats (the respiratory muscles'
EMG). The bursts are found from that activity only, not from the beats:

1. band-pass the trace in the EMG band (150–900 Hz by default) and blank
   the QRS / T of every accepted beat (−15 ms to +35 ms around the R peak);
2. take the RMS of what is left on 10 ms bins (an envelope at 100 Hz),
   samples beyond 6 robust SD left out so that a QRS residue does not count;
3. smooth the envelope (0.3–8 Hz), find its dominant rhythm (Welch, within
   *rate_range_hz*), and keep one envelope peak per cycle: peaks at least
   0.6 cycle apart (of the fastest local rhythm, found on 30 s windows) and
   prominent enough (k × robust SD of the envelope, and at least a quarter
   of the median prominence of the peaks); a peak closer than half the
   local median interval to its neighbour is dropped (the weaker of the two);
4. each burst runs from where the envelope rises above half its prominence
   to where it falls back below it.

Each recording gets its own settings with auto_tune: the blanking window
from the average activity around the beats, the band that gives the
clearest breathing rhythm, and the sensitivity k that gives one burst per
cycle, as regularly as possible.

Only the trace and the beats are read; nothing here changes them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy.signal import butter, find_peaks, peak_widths, sosfiltfilt, welch

ENV_FS = 100.0          # envelope sampling rate (Hz): 10 ms bins
QRS_BLANK_MS = (15.0, 35.0)
EMG_BAND_HZ = (150.0, 900.0)
RATE_RANGE_HZ = (0.5, 6.0)


@dataclass
class Breaths:
    """The bursts found. Times in seconds from the start of *signal*."""
    t_peak: np.ndarray
    t_on: np.ndarray
    t_off: np.ndarray
    prominence: np.ndarray        # envelope units (as *signal*)
    env_t: np.ndarray
    envelope: np.ndarray          # RMS on 10 ms bins
    smooth: np.ndarray            # 0.3–8 Hz band-passed envelope
    dominant_hz: float
    notes: "list[str]" = field(default_factory=list)

    @property
    def n(self) -> int:
        return int(len(self.t_peak))

    @property
    def intervals(self) -> np.ndarray:
        return np.diff(self.t_peak)

    @property
    def rate_bpm(self) -> float:
        """Median breathing rate (breaths / min); nan under 2 breaths."""
        iv = self.intervals
        return float(60.0 / np.median(iv)) if len(iv) else float("nan")

    @property
    def interval_cv(self) -> float:
        iv = self.intervals
        return float(np.std(iv) / np.mean(iv)) if len(iv) > 1 else float("nan")

    @property
    def duration_ms(self) -> np.ndarray:
        return (self.t_off - self.t_on) * 1000.0

    def rows(self) -> "list[dict]":
        """One dict per breath (for a CSV)."""
        iv = np.r_[np.nan, self.intervals]
        return [{"breath": i + 1, "t_on_s": round(float(a), 4), "t_peak_s": round(float(p), 4),
                 "t_off_s": round(float(b), 4), "duration_ms": round(float((b - a) * 1000), 1),
                 "interval_s": None if not np.isfinite(v) else round(float(v), 4),
                 "rate_bpm": None if not np.isfinite(v) else round(60.0 / float(v), 1),
                 "prominence": float(pr)}
                for i, (a, p, b, v, pr) in enumerate(zip(self.t_on, self.t_peak, self.t_off,
                                                         iv, self.prominence))]


def _robust_sd(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if not len(x):
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def emg_envelope(signal: np.ndarray, fs: float, rpeaks: "Optional[Sequence[int]]",
                 band: "tuple[float, float]" = EMG_BAND_HZ,
                 blank_ms: "tuple[float, float]" = QRS_BLANK_MS
                 ) -> "tuple[np.ndarray, np.ndarray]":
    """(times, RMS envelope at ENV_FS) of the activity between the beats."""
    x = np.asarray(signal, dtype=np.float64)
    fs = float(fs)
    hi = min(band[1], 0.45 * fs)
    if hi <= band[0] * 1.2:
        raise ValueError(f"The sampling rate ({fs:g} Hz) is too low for the "
                         f"{band[0]:g}–{band[1]:g} Hz band of the breathing bursts "
                         f"(≥ {2.7 * band[0]:g} Hz needed).")
    sos = butter(4, [band[0], hi], btype="band", fs=fs, output="sos")
    hp = sosfiltfilt(sos, x)
    keep = np.ones(len(x), dtype=bool)
    if rpeaks is not None and len(rpeaks):
        a, b = int(round(blank_ms[0] * fs / 1000)), int(round(blank_ms[1] * fs / 1000))
        pk = np.asarray(rpeaks, dtype=np.int64)
        offs = np.arange(-a, b)
        idx = (pk[:, None] + offs[None, :]).ravel()
        keep[idx[(idx >= 0) & (idx < len(x))]] = False
    sd = _robust_sd(hp[keep]) or float(np.std(hp)) or 1.0
    keep &= np.abs(hp) <= 6.0 * sd
    step = max(1, int(round(fs / ENV_FS)))
    n = len(x) // step
    if n < 4:
        raise ValueError("The trace is too short.")
    e2 = np.where(keep, hp * hp, 0.0)[:n * step].reshape(n, step)
    cnt = keep[:n * step].reshape(n, step).sum(1)
    ok = cnt >= max(1, step // 4)
    env = np.full(n, np.nan)
    env[ok] = np.sqrt(e2[ok].sum(1) / cnt[ok])
    tt = (np.arange(n) + 0.5) * step / fs
    if ok.sum() < 4:
        raise ValueError("Too little signal between the beats.")
    env = np.interp(tt, tt[ok], env[ok])
    return tt, env


def _smooth(env: np.ndarray) -> np.ndarray:
    hi = min(8.0, 0.45 * ENV_FS)
    # Padded by mirroring 3 s (even): no dip at the ends from the 0.3 Hz edge.
    pad = int(min(len(env) - 1, 3 * ENV_FS))
    return sosfiltfilt(butter(2, [0.3, hi], btype="band", fs=ENV_FS, output="sos"),
                       env - np.median(env), padtype="even", padlen=pad)


def _dominant(smooth: np.ndarray, rate_range_hz: "tuple[float, float]"
              ) -> "tuple[float, float]":
    """(dominant breathing frequency, rhythmicity): the share of the 0.3–8 Hz
    power of the envelope within ±0.25 Hz of that frequency and its first
    harmonic (1 = a pure rhythm, ~0 = no rhythm)."""
    nper = int(min(len(smooth), 2048))
    f, p = welch(smooth, fs=ENV_FS, nperseg=nper)
    m = (f >= rate_range_hz[0]) & (f <= rate_range_hz[1])
    if not m.any():
        raise ValueError("The trace is too short to find a breathing rhythm.")
    dom = float(f[m][np.argmax(p[m])])
    tot = p[(f >= 0.3) & (f <= 8.0)].sum()
    near = (np.abs(f - dom) <= 0.25) | (np.abs(f - 2 * dom) <= 0.25)
    return dom, float(p[near & (f >= 0.3)].sum() / tot) if tot > 0 else 0.0


def _local_fastest(smooth: np.ndarray, rate_range_hz: "tuple[float, float]",
                   win_s: float = 30.0) -> float:
    """The fastest of the dominant rhythms of 30 s windows (half overlapping),
    so that the peak spacing allows a rhythm that speeds up."""
    n = int(win_s * ENV_FS)
    if len(smooth) < 2 * n:
        return _dominant(smooth, rate_range_hz)[0]
    doms = [_dominant(smooth[i:i + n], rate_range_hz)
            for i in range(0, len(smooth) - n + 1, n // 2)]
    good = [d for d, r in doms if r > 0.15] or [d for d, _r in doms]
    # A window led by the harmonic (2× the rhythm) must not halve the spacing.
    glob = _dominant(smooth, rate_range_hz)[0]
    return float(min(np.max(good), 1.5 * glob))


def _find(tt: np.ndarray, smooth: np.ndarray, fastest_hz: float, k: float
          ) -> "tuple[np.ndarray, np.ndarray]":
    """Envelope peak indices and their prominences, one per cycle."""
    dist = max(1, int(0.6 * ENV_FS / fastest_hz))
    prom_min = k * (_robust_sd(smooth) or float(np.std(smooth)) or 1e-12)
    pk, props = find_peaks(smooth, distance=dist, prominence=prom_min)
    prom = props["prominences"]
    if len(pk) > 2:     # far weaker than the usual burst: a ripple, not a breath
        weak = prom < 0.25 * np.median(prom)
        pk, prom = pk[~weak], prom[~weak]
    # Drop the weaker of two peaks closer than half the local median interval.
    while len(pk) > 4:
        iv = np.diff(pk).astype(float)
        loc = np.array([np.median(iv[max(0, j - 4):j + 5]) for j in range(len(iv))])
        short = np.flatnonzero(iv < 0.5 * loc)
        if not len(short):
            break
        i = int(short[0])
        drop = i if prom[i] < prom[i + 1] else i + 1
        pk, prom = np.delete(pk, drop), np.delete(prom, drop)
    return pk, prom


def detect_breaths(signal: np.ndarray, fs: float, rpeaks: "Optional[Sequence[int]]",
                   band: "tuple[float, float]" = EMG_BAND_HZ,
                   rate_range_hz: "tuple[float, float]" = RATE_RANGE_HZ,
                   k_prominence: float = 0.5,
                   blank_ms: "tuple[float, float]" = QRS_BLANK_MS) -> Breaths:
    """The breathing bursts of *signal* (see the module docstring)."""
    tt, env = emg_envelope(signal, fs, rpeaks, band=band, blank_ms=blank_ms)
    notes: "list[str]" = []
    smooth = _smooth(env)
    dom, _r = _dominant(smooth, rate_range_hz)
    pk, prom = _find(tt, smooth, _local_fastest(smooth, rate_range_hz), k_prominence)
    if len(pk):
        _w, _h, left, right = peak_widths(smooth, pk, rel_height=0.5)
        t_on, t_off = np.interp(left, np.arange(len(tt)), tt), np.interp(right, np.arange(len(tt)), tt)
    else:
        t_on = t_off = np.array([])
        notes.append("No breathing burst found.")
    return Breaths(t_peak=tt[pk], t_on=np.asarray(t_on), t_off=np.asarray(t_off),
                   prominence=np.asarray(prom, dtype=float), env_t=tt, envelope=env,
                   smooth=smooth, dominant_hz=dom, notes=notes)


# ── per-recording settings ──────────────────────────────────────────────

BAND_LOWS = (50.0, 100.0, 150.0, 250.0)
BAND_HIGHS = (400.0, 600.0, 900.0, 1500.0)
K_GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.3)


@dataclass
class Tuning:
    """The settings auto_tune chose for one recording, and why."""
    band: "tuple[float, float]"
    blank_ms: "tuple[float, float]"
    k: float
    rhythmicity: float            # of the band chosen (0–1, higher = clearer)
    regularity: float             # 1 − (share of intervals off the rhythm), k chosen
    tried: "list[dict]" = field(default_factory=list)

    def text(self) -> str:
        return (f"band {self.band[0]:g}–{self.band[1]:g} Hz · blank −{self.blank_ms[0]:.0f} / "
                f"+{self.blank_ms[1]:.0f} ms · k {self.k:g} · rhythm clarity "
                f"{100 * self.rhythmicity:.0f} % · regularity {100 * self.regularity:.0f} %")


def blanking_window(signal: np.ndarray, fs: float, rpeaks: "Sequence[int]",
                    max_beats: int = 600) -> "tuple[float, float]":
    """(ms before, ms after the R peak) to blank: where the beat-locked mean
    power of the fast activity (> 50 Hz) stands above 3× its level between
    the beats, with 2 ms of margin; within 5–40 ms before and 10 ms – half
    the median RR after."""
    x = np.asarray(signal, dtype=np.float64)
    pk = np.asarray(rpeaks, dtype=np.int64)
    if len(pk) < 5:
        return QRS_BLANK_MS
    rr = float(np.median(np.diff(pk)))
    a, b = int(0.04 * fs), int(0.5 * rr)
    pk = pk[(pk > a) & (pk < len(x) - b)]
    if len(pk) > max_beats:
        pk = pk[np.linspace(0, len(pk) - 1, max_beats).astype(int)]
    hi = min(0.45 * fs, 2000.0)
    if hi <= 60 or not len(pk):
        return QRS_BLANK_MS
    hp = sosfiltfilt(butter(4, [50.0, hi], btype="band", fs=fs, output="sos"), x)
    seg = np.stack([hp[p - a:p + b] for p in pk]) ** 2
    prof = np.median(seg, axis=0)
    base = float(np.median(prof[a + int(0.3 * rr):a + int(0.5 * rr) - 1])) or 1e-12
    # 2 ms running max: the dips between the QRS waves do not end the run.
    from scipy.ndimage import maximum_filter1d
    above = maximum_filter1d(prof, size=max(1, int(0.002 * fs))) > 3.0 * base
    pre = 0                       # contiguous run before / after the R peak
    while pre < a and above[a - 1 - pre]:
        pre += 1
    post = 0
    while a + post < len(above) and above[a + post]:
        post += 1
    ms = 1000.0 / fs
    pre_ms = float(np.clip(pre * ms + 2.0, 5.0, 40.0))
    post_ms = float(np.clip(post * ms + 2.0, 10.0, 0.5 * rr * ms))
    return round(pre_ms, 1), round(post_ms, 1)


def _windows(n: int, fs: float, win_s: float = 60.0, count: int = 4) -> "list[tuple[int, int]]":
    w = int(win_s * fs)
    if n <= w * count:
        return [(0, n)]
    starts = np.linspace(0, n - w, count).astype(int)
    return [(int(s), int(s) + w) for s in starts]


def _regularity(pk: np.ndarray) -> float:
    """Share of intervals within 0.6–1.6× the local median interval."""
    if len(pk) < 4:
        return 0.0
    iv = np.diff(pk).astype(float)
    loc = np.array([np.median(iv[max(0, j - 4):j + 5]) for j in range(len(iv))])
    return float(np.mean((iv > 0.6 * loc) & (iv < 1.6 * loc)))


def auto_tune(signal: np.ndarray, fs: float, rpeaks: "Sequence[int]",
              rate_range_hz: "tuple[float, float]" = RATE_RANGE_HZ) -> Tuning:
    """The settings for this recording, tried on up to four 60 s windows
    spread over it:

    * blanking window: blanking_window();
    * band: of BAND_LOWS × BAND_HIGHS (high ≥ 2× low, below 0.45 fs), the
      one whose envelope has the clearest breathing rhythm (rhythmicity,
      averaged over the windows);
    * k: of K_GRID, the one whose bursts are most regular and closest to
      one per cycle of the dominant rhythm (score = regularity − |found −
      expected| / expected); on a tie, the one nearest 0.5.
    """
    x = np.asarray(signal, dtype=np.float64)
    pk_all = np.asarray(rpeaks, dtype=np.int64)
    fs = float(fs)
    blank = blanking_window(x, fs, pk_all)
    wins = _windows(len(x), fs)
    parts = []
    for s0, s1 in wins:
        rp = pk_all[(pk_all >= s0) & (pk_all < s1)] - s0
        parts.append((x[s0:s1], rp))
    tried: "list[dict]" = []
    best: "Optional[tuple]" = None
    bands = sorted({(lo, min(hi, 0.45 * fs)) for lo in BAND_LOWS for hi in BAND_HIGHS
                    if min(hi, 0.45 * fs) >= 2 * lo})
    for lo, hi_c in bands:
        try:
            envs = [_smooth(emg_envelope(seg, fs, rp, band=(lo, hi_c), blank_ms=blank)[1])
                    for seg, rp in parts]
            rh = float(np.mean([_dominant(e, rate_range_hz)[1] for e in envs]))
        except ValueError:
            continue
        tried.append({"band": (lo, hi_c), "rhythmicity": round(rh, 3)})
        if best is None or rh > best[0]:
            best = (rh, (lo, hi_c), envs)
    if best is None:
        raise ValueError(f"No band fits a sampling rate of {fs:g} Hz.")
    rh, band, envs = best
    best_k: "Optional[tuple]" = None
    for k in K_GRID:
        scores, regs = [], []
        for e in envs:
            dom, _r = _dominant(e, rate_range_hz)
            tt = np.arange(len(e)) / ENV_FS
            pk, _p = _find(tt, e, _local_fastest(e, rate_range_hz), k)
            expected = max(1.0, dom * len(e) / ENV_FS)
            reg = _regularity(pk)
            regs.append(reg)
            scores.append(reg - abs(len(pk) - expected) / expected)
        sc = float(np.mean(scores))
        tried.append({"k": k, "score": round(sc, 3)})
        key = (round(sc, 2), -abs(k - 0.5))
        if best_k is None or key > best_k[0]:
            best_k = (key, k, float(np.mean(regs)))
    assert best_k is not None
    return Tuning(band=band, blank_ms=blank, k=best_k[1], rhythmicity=rh,
                  regularity=best_k[2], tried=tried)
