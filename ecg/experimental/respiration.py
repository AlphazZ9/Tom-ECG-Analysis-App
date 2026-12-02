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
   0.6 cycle apart and prominent enough (k × robust SD of the envelope,
   and at least a quarter of the median prominence of the peaks); a peak closer than half the median interval to its neighbour is dropped
   (the less prominent of the two);
4. each burst runs from where the envelope rises above half its prominence
   to where it falls back below it.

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


def detect_breaths(signal: np.ndarray, fs: float, rpeaks: "Optional[Sequence[int]]",
                   band: "tuple[float, float]" = EMG_BAND_HZ,
                   rate_range_hz: "tuple[float, float]" = RATE_RANGE_HZ,
                   k_prominence: float = 0.5) -> Breaths:
    """The breathing bursts of *signal* (see the module docstring)."""
    tt, env = emg_envelope(signal, fs, rpeaks, band=band)
    notes: "list[str]" = []
    hi = min(8.0, 0.45 * ENV_FS)
    # Padded by mirroring 3 s (even): no dip at the ends from the 0.3 Hz edge.
    pad = int(min(len(env) - 1, 3 * ENV_FS))
    smooth = sosfiltfilt(butter(2, [0.3, hi], btype="band", fs=ENV_FS, output="sos"),
                         env - np.median(env), padtype="even", padlen=pad)
    nper = int(min(len(smooth), 2048))
    f, p = welch(smooth, fs=ENV_FS, nperseg=nper)
    band_m = (f >= rate_range_hz[0]) & (f <= rate_range_hz[1])
    if not band_m.any():
        raise ValueError("The trace is too short to find a breathing rhythm.")
    dom = float(f[band_m][np.argmax(p[band_m])])
    dist = max(1, int(0.6 * ENV_FS / dom))
    prom_min = k_prominence * (_robust_sd(smooth) or float(np.std(smooth)) or 1e-12)
    pk, props = find_peaks(smooth, distance=dist, prominence=prom_min)
    prom = props["prominences"]
    if len(pk) > 2:     # far weaker than the usual burst: a ripple, not a breath
        weak = prom < 0.25 * np.median(prom)
        pk, prom = pk[~weak], prom[~weak]
    # Drop the weaker of two peaks closer than half the median interval.
    while len(pk) > 2:
        iv = np.diff(pk)
        short = np.flatnonzero(iv < 0.5 * np.median(iv))
        if not len(short):
            break
        i = int(short[0])
        drop = i if prom[i] < prom[i + 1] else i + 1
        pk, prom = np.delete(pk, drop), np.delete(prom, drop)
    if len(pk):
        _w, _h, left, right = peak_widths(smooth, pk, rel_height=0.5)
        t_on, t_off = np.interp(left, np.arange(len(tt)), tt), np.interp(right, np.arange(len(tt)), tt)
    else:
        t_on = t_off = np.array([])
        notes.append("No breathing burst found.")
    return Breaths(t_peak=tt[pk], t_on=np.asarray(t_on), t_off=np.asarray(t_off),
                   prominence=np.asarray(prom, dtype=float), env_t=tt, envelope=env,
                   smooth=smooth, dominant_hz=dom, notes=notes)
