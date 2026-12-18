"""Breaths found in the ECG trace (experimental).

On subcutaneous mouse ECG leads, each breath shows as a short burst of
fast, low-amplitude activity between the beats (the respiratory muscles'
EMG). The bursts are found from that activity only, not from the beats:

1. band-pass the trace in the EMG band (150–900 Hz by default) and blank
   the QRS / T of every accepted beat (−15 ms to +35 ms around the R peak),
   or (*subtract*) take off the average beat (subtract_beats: the median of
   the beats around each, aligned and scaled to it) and blank only ±3–5 ms;
   the *noise* stretches the user marked are left out (the envelope bridged
   over them, no breath found there), and so are the stretches of movement
   found automatically (movement_spans: the activity far above its usual
   level for longer than a breath);
2. take off what every beat leaves in the power of that band beyond the
   blanking (its median over the beats, locked on the R peak: the breaths
   are not locked on the beats), then the RMS on 10 ms bins (an envelope at
   100 Hz), samples beyond 6 robust SD left out (QRS residues);
3. smooth the envelope (0.1–8 Hz) and find the breathing rhythm within
   *rate_range_hz* (0.2–6 Hz) by subharmonic summation (short bursts give a
   comb of harmonics, often stronger than the rhythm itself); smooth again
   with a low-pass fitted to it (4× the rhythm, below the heart rate);
4. keep one envelope peak per cycle: at least 0.6 cycle apart (of the
   fastest local rhythm of 60 s windows, at most 1.25× the overall one),
   prominent enough (k × robust SD of the envelope, and at least 0.3× the
   upper quartile of the peaks' prominences); a peak closer than half the
   local median interval to its neighbour is dropped (the weaker of the two);
5. each burst runs from where the envelope rises above half its prominence
   to where it falls back below it.

Each recording gets its own settings with auto_tune: the blanking window
from the average activity around the beats, the band that gives the
clearest breathing rhythm, and the sensitivity k that gives one burst per
cycle, as regularly as possible.

Only the trace and the beats are read; nothing here changes them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy.signal import (butter, find_peaks, peak_prominences, peak_widths,
                          sosfiltfilt, welch)

ENV_FS = 100.0          # envelope sampling rate (Hz): 10 ms bins
QRS_BLANK_MS = (15.0, 35.0)
EMG_BAND_HZ = (150.0, 900.0)
RATE_RANGE_HZ = (0.2, 6.0)     # 12–360 breaths / min


@dataclass
class Breaths:
    """The bursts found. Times in seconds from the start of *signal*."""
    t_peak: np.ndarray
    t_on: np.ndarray
    t_off: np.ndarray
    prominence: np.ndarray        # envelope units (as *signal*)
    env_t: np.ndarray
    envelope: np.ndarray          # RMS on 10 ms bins
    smooth: np.ndarray            # band-passed envelope (0.1 Hz – the low-pass fitted to the rhythm)
    dominant_hz: float
    notes: "list[str]" = field(default_factory=list)
    # each burst's RMS above the median level (large bursts keep their size here)
    amplitude: np.ndarray = field(default_factory=lambda: np.array([]))
    # True for a breath the user added (apply_edits); empty: none added
    manual: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    # Stretches of large activity found automatically (movement: movement_spans),
    # left out like the noise the user marks; s from the start
    movement: "list[tuple[float, float]]" = field(default_factory=list)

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
        man = self.manual if len(self.manual) == self.n else np.zeros(self.n, bool)
        return [{"breath": i + 1, "t_on_s": round(float(a), 4), "t_peak_s": round(float(p), 4),
                 "t_off_s": round(float(b), 4), "duration_ms": round(float((b - a) * 1000), 1),
                 "interval_s": None if not np.isfinite(v) else round(float(v), 4),
                 "rate_bpm": None if not np.isfinite(v) else round(60.0 / float(v), 1),
                 "prominence": float(pr), "added_by_user": "yes" if m else ""}
                for i, (a, p, b, v, pr, m) in enumerate(zip(self.t_on, self.t_peak, self.t_off,
                                                            iv, self.prominence, man))]


def _robust_sd(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if not len(x):
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _minus_beat_residue(power: np.ndarray, pk: "Optional[np.ndarray]",
                        max_beats: int = 2000) -> np.ndarray:
    """*power* (the squared band-passed trace) less what every beat leaves
    in it: the median over the beats of the power locked on the R peak
    (from −10 % to +60 % of the median RR), above its own median level,
    taken off around each beat (never below 0). The breaths are not locked
    on the beats, so the median keeps none of them."""
    if pk is None or len(pk) < 10:
        return power
    rr = int(np.median(np.diff(pk)))
    a, b = int(0.10 * rr), int(0.60 * rr)
    if a + b < 4:
        return power
    p_in = pk[(pk > a) & (pk < len(power) - b)]
    if not len(p_in):
        return power
    sample = p_in if len(p_in) <= max_beats else \
        p_in[np.linspace(0, len(p_in) - 1, max_beats).astype(int)]
    offs = np.arange(-a, b)
    prof = np.median(power[sample[:, None] + offs[None, :]], axis=0)
    prof = np.clip(prof - np.median(prof), 0.0, None)
    if not prof.any():
        return power
    out = power.copy()
    idx = p_in[:, None] + offs[None, :]
    np.subtract.at(out, idx.ravel(), np.broadcast_to(prof, idx.shape).ravel())
    return np.clip(out, 0.0, None)


SUBTRACT_RESIDUAL_MS = (3.0, 5.0)   # blanked once the average beat is taken off
TEMPLATE_BEATS = 31                 # the average beat: median of this many around each
ALIGN_SAMPLES = 3                   # each beat aligned on it within ± this many samples


def _span_mask(n: int, fs: float, spans: "Optional[Sequence[tuple[float, float]]]"
               ) -> np.ndarray:
    """True on the samples inside the *spans* (s from the start)."""
    m = np.zeros(n, dtype=bool)
    for a, b in spans or ():
        i, j = max(0, int(np.floor(a * fs))), min(n, int(np.ceil(b * fs)) + 1)
        if j > i:
            m[i:j] = True
    return m


def subtract_beats(hp: np.ndarray, fs: float, rpeaks: "Sequence[int]",
                   window_ms: "tuple[float, float]") -> np.ndarray:
    """*hp* (the band-passed trace) less the average beat over *window_ms*
    (before, after the R peak): for each beat, the median of the
    TEMPLATE_BEATS beats around it, the beat aligned on it within
    ±ALIGN_SAMPLES (a sample of jitter at 500 Hz is a quarter of a cycle)
    and scaled to it (least squares, 0.5–2×). The breaths are not locked on
    the beats: the median keeps none of them, and what lies between the
    QRS stays, where the blanking took it out."""
    hp = np.asarray(hp, dtype=np.float64)
    pk = np.asarray(rpeaks, dtype=np.int64)
    a = int(round(window_ms[0] * fs / 1000))
    b = int(round(window_ms[1] * fs / 1000))
    J = ALIGN_SAMPLES
    pk = pk[(pk - a - J >= 0) & (pk + b + J <= len(hp))]
    if len(pk) < 10 or a + b < 4:
        return hp
    offs = np.arange(-a, b)
    seg = hp[pk[:, None] + offs[None, :]]
    tpl0 = np.median(seg[np.linspace(0, len(pk) - 1, min(len(pk), 600)).astype(int)], axis=0)
    # the shift that best matches the overall average beat
    best = np.full(len(pk), -np.inf)
    shift = np.zeros(len(pk), dtype=np.int64)
    for d in range(-J, J + 1):
        c = hp[(pk + d)[:, None] + offs[None, :]] @ tpl0
        better = c > best
        best[better], shift[better] = c[better], d
    pk = pk + shift
    seg = hp[pk[:, None] + offs[None, :]]
    # the running median over TEMPLATE_BEATS beats (computed on blocks of a
    # quarter of that, each with its neighbours)
    h = TEMPLATE_BEATS // 2
    step = max(1, TEMPLATE_BEATS // 4)
    tpl = np.empty_like(seg)
    for i in range(0, len(pk), step):
        lo, hi = max(0, i - h), min(len(pk), i + step + h)
        tpl[i:i + step] = np.median(seg[lo:hi], axis=0)
    den = np.einsum("ij,ij->i", tpl, tpl)
    g = np.clip(np.einsum("ij,ij->i", seg, tpl) / np.where(den > 0, den, 1.0), 0.5, 2.0)
    out = hp.copy()
    np.subtract.at(out, (pk[:, None] + offs[None, :]).ravel(), (g[:, None] * tpl).ravel())
    return out


def emg_envelope(signal: np.ndarray, fs: float, rpeaks: "Optional[Sequence[int]]",
                 band: "tuple[float, float]" = EMG_BAND_HZ,
                 blank_ms: "tuple[float, float]" = QRS_BLANK_MS,
                 with_amplitude: bool = False,
                 noise: "Optional[Sequence[tuple[float, float]]]" = None,
                 subtract: bool = False) -> "tuple[np.ndarray, ...]":
    """(times, RMS envelope at ENV_FS) of the activity between the beats;
    with *with_amplitude*, also the envelope for the bursts' amplitude (the
    large samples kept, but next to the beats).

    *noise*: stretches (s from the start) left out, the envelope bridged
    over them. *subtract*: the average beat is taken off (subtract_beats,
    over the *blank_ms* window) and only SUBTRACT_RESIDUAL_MS is blanked,
    instead of the whole *blank_ms* window."""
    x = np.asarray(signal, dtype=np.float64)
    fs = float(fs)
    hi = min(band[1], 0.45 * fs)
    if hi <= band[0] * 1.2:
        raise ValueError(f"The sampling rate ({fs:g} Hz) is too low for the "
                         f"{band[0]:g}–{band[1]:g} Hz band of the breathing bursts "
                         f"(≥ {2.7 * band[0]:g} Hz needed).")
    sos = butter(4, [band[0], hi], btype="band", fs=fs, output="sos")
    hp = sosfiltfilt(sos, x)
    keep = ~_span_mask(len(x), fs, noise)
    if subtract and rpeaks is not None and len(rpeaks) >= 10:
        hp = subtract_beats(hp, fs, rpeaks, blank_ms)
        blank_ms = (min(blank_ms[0], SUBTRACT_RESIDUAL_MS[0]),
                    min(blank_ms[1], SUBTRACT_RESIDUAL_MS[1]))
    if rpeaks is not None and len(rpeaks):
        a, b = int(round(blank_ms[0] * fs / 1000)), int(round(blank_ms[1] * fs / 1000))
        pk = np.asarray(rpeaks, dtype=np.int64)
        offs = np.arange(-a, b)
        idx = (pk[:, None] + offs[None, :]).ravel()
        keep[idx[(idx >= 0) & (idx < len(x))]] = False
    sd = _robust_sd(hp[keep]) or float(np.std(hp)) or 1.0
    big = np.abs(hp) > 6.0 * sd
    # Detection: every sample beyond 6 robust SD left out (QRS residues).
    keep_det = keep & ~big
    # Amplitude: only those within 10 ms of the blanked span (a sigh's
    # burst is large too).
    near = np.zeros(len(x), dtype=bool)
    if rpeaks is not None and len(rpeaks):
        m = int(round(0.010 * fs))
        offs = np.arange(-a - m, b + m)
        idx = (pk[:, None] + offs[None, :]).ravel()
        near[idx[(idx >= 0) & (idx < len(x))]] = True
    keep_amp = keep & ~(near & big)
    step = max(1, int(round(fs / ENV_FS)))
    n = len(x) // step
    if n < 4:
        raise ValueError("The trace is too short.")
    tt = (np.arange(n) + 0.5) * step / fs
    power = _minus_beat_residue(hp * hp, pk if rpeaks is not None and len(rpeaks) else None)

    def rms(mask: np.ndarray) -> np.ndarray:
        e2 = np.where(mask, power, 0.0)[:n * step].reshape(n, step)
        cnt = mask[:n * step].reshape(n, step).sum(1)
        ok = cnt >= max(1, step // 4)
        if ok.sum() < 4:
            raise ValueError("Too little signal between the beats.")
        env = np.full(n, np.nan)
        env[ok] = np.sqrt(e2[ok].sum(1) / cnt[ok])
        return np.interp(tt, tt[ok], env[ok])
    env = rms(keep_det)
    if with_amplitude:
        return tt, env, rms(keep_amp)
    return tt, env


def _smooth(env: np.ndarray, hi: float = 8.0) -> np.ndarray:
    """The envelope band-passed 0.1 Hz – *hi* (mirrored 3 s at the ends: no
    dip from the high-pass edge)."""
    hi = min(hi, 0.45 * ENV_FS)
    pad = int(min(len(env) - 1, 3 * ENV_FS))
    return sosfiltfilt(butter(2, [0.1, hi], btype="band", fs=ENV_FS, output="sos"),
                       env - np.median(env), padtype="even", padlen=pad)


def _smooth_hi(dom: float, hr_hz: "Optional[float]") -> float:
    """The low-pass of the smoothed envelope: 4× the breathing rhythm (2–8 Hz),
    below the heart rate (0.6×) so the beats' residue does not ripple it."""
    hi = float(np.clip(4.0 * dom, 2.0, 8.0))
    if hr_hz and hr_hz > 0:
        hi = min(hi, max(1.5 * dom, 0.6 * hr_hz))
    return hi


def _fundamental(f: np.ndarray, p: np.ndarray, rate_range_hz: "tuple[float, float]"
                 ) -> float:
    """The breathing rhythm: the frequency whose harmonics (×1…×5, weights
    0.8^k) hold the most power (subharmonic summation). Short bursts give a
    comb of harmonics, often stronger than the rhythm itself: the highest
    peak alone may be a harmonic."""
    cand = f[(f >= rate_range_hz[0]) & (f <= rate_range_hz[1])]
    if not len(cand):
        raise ValueError("The trace is too short to find a breathing rhythm.")
    score = np.zeros(len(cand))
    df = float(f[1] - f[0]) if len(f) > 1 else 0.05
    for k in range(1, 6):
        fk = k * cand
        ok = fk <= f[-1]
        # the largest power within ±1 bin of each harmonic
        vals = np.maximum.reduce([np.interp(fk + d * df, f, p) for d in (-1, 0, 1)])
        score += np.where(ok, (0.8 ** (k - 1)) * vals, 0.0)
    return float(cand[int(np.argmax(score))])


def _dominant(smooth: np.ndarray, rate_range_hz: "tuple[float, float]"
              ) -> "tuple[float, float]":
    """(breathing rhythm, rhythmicity): the share of the 0.1–8 Hz power of
    the envelope within ±0.15 Hz of the rhythm and its harmonics (1 = a pure
    rhythm, ~0 = no rhythm)."""
    nper = int(min(len(smooth), 4096))
    f, p = welch(smooth, fs=ENV_FS, nperseg=nper)
    dom = _fundamental(f, p, rate_range_hz)
    band = (f >= 0.1) & (f <= 8.0)
    tot = p[band].sum()
    near = np.zeros(len(f), dtype=bool)
    for k in range(1, 6):
        near |= np.abs(f - k * dom) <= max(0.15, 0.1 * dom)
    return dom, float(p[near & band].sum() / tot) if tot > 0 else 0.0


def _smoothed(env: np.ndarray, rpeaks: "Optional[Sequence[int]]", fs: float,
              rate_range_hz: "tuple[float, float]") -> "tuple[np.ndarray, float]":
    """(smoothed envelope, breathing rhythm): smoothed up to 8 Hz to find the
    rhythm, then again with a low-pass fitted to it (_smooth_hi)."""
    first = _smooth(env)
    dom = _dominant(first, rate_range_hz)[0]
    hr_hz = None
    if rpeaks is not None and len(rpeaks) > 2:
        hr_hz = float(fs) / float(np.median(np.diff(np.asarray(rpeaks))))
    return _smooth(env, _smooth_hi(dom, hr_hz)), dom


def _local_fastest(smooth: np.ndarray, rate_range_hz: "tuple[float, float]",
                   win_s: float = 60.0) -> float:
    """The fastest of the rhythms of 60 s windows (half overlapping), so that
    the peak spacing allows a rhythm that speeds up; at most 1.25× the
    rhythm of the whole trace."""
    glob = _dominant(smooth, rate_range_hz)[0]
    n = int(win_s * ENV_FS)
    if len(smooth) < 2 * n:
        return glob
    doms = [_dominant(smooth[i:i + n], rate_range_hz)
            for i in range(0, len(smooth) - n + 1, n // 2)]
    good = [d for d, r in doms if r > 0.3] or [glob]
    return float(min(max(np.max(good), glob), 1.25 * glob))


LOCAL_MAX_X = 3.0       # a 60 s window's rhythm counts up to 3× the whole trace's


def _local_rhythm(smooth: np.ndarray, rate_range_hz: "tuple[float, float]",
                  win_s: float = 60.0) -> np.ndarray:
    """The breathing rhythm around each sample (Hz): that of the 60 s windows
    (half overlapping) where it is clear (rhythmicity > 0.3), interpolated
    between their centres; never below _local_fastest (the spacing it set for
    the whole trace), at most LOCAL_MAX_X × the whole trace's rhythm. A
    breathing that speeds up a lot over a long recording keeps one breath per
    cycle where it is fast."""
    floor = _local_fastest(smooth, rate_range_hz, win_s)
    glob = _dominant(smooth, rate_range_hz)[0]
    n = int(win_s * ENV_FS)
    if len(smooth) < 2 * n:
        return np.full(len(smooth), floor)
    centres, hz = [], []
    for i in range(0, len(smooth) - n + 1, n // 2):
        d, r = _dominant(smooth[i:i + n], rate_range_hz)
        if r > 0.3:
            centres.append(i + n // 2)
            hz.append(min(d, LOCAL_MAX_X * glob))
    if not centres:
        return np.full(len(smooth), floor)
    loc = np.interp(np.arange(len(smooth)), centres, hz)
    return np.maximum(loc, floor)


def _space(pk: np.ndarray, prom: np.ndarray, min_gap: np.ndarray
           ) -> "tuple[np.ndarray, np.ndarray]":
    """Of peaks closer than *min_gap* (samples, at each peak), the most
    prominent (find_peaks' distance rule, with a gap that varies)."""
    keep = np.zeros(len(pk), bool)
    kept: "list[int]" = []                 # sorted sample positions kept
    import bisect
    for j in np.argsort(-prom, kind="stable"):
        p, g = int(pk[j]), float(min_gap[j])
        k = bisect.bisect_left(kept, p)
        if (k < len(kept) and kept[k] - p < g) or (k > 0 and p - kept[k - 1] < g):
            continue
        kept.insert(k, p)
        keep[j] = True
    return pk[keep], prom[keep]


FILL_PROM = 0.5         # a breath brought back: this share of its neighbours' prominence


def _fill_between(pk: np.ndarray, prom: np.ndarray, all_pk: np.ndarray,
                  all_prom: np.ndarray, period: np.ndarray
                  ) -> "tuple[np.ndarray, np.ndarray]":
    """Breaths the spacing dropped where the breathing briefly speeds up (a
    stimulation, an arousal: twice the rhythm of the minute around it): a
    peak in the middle of two breaths (30–70 % of the gap, each half ≥ 0.35
    of the local period), at least half as prominent as the weaker of the
    two, comes back; again until none does."""
    prom_of = dict(zip(all_pk.tolist(), all_prom.tolist()))
    for _ in range(8):
        add = []
        for a, b in zip(pk[:-1], pk[1:]):
            gap, per = b - a, float(period[a])
            if gap < 0.84 * per:
                continue
            m = (all_pk > a + 0.3 * gap) & (all_pk < b - 0.3 * gap)
            if not m.any():
                continue
            j = int(np.argmax(np.where(m, all_prom, -1.0)))
            c = int(all_pk[j])
            if (all_prom[j] >= FILL_PROM * min(prom_of[int(a)], prom_of[int(b)])
                    and min(c - a, b - c) >= 0.35 * per):
                add.append(j)
        if not add:
            break
        pk = np.r_[pk, all_pk[add]]
        prom = np.r_[prom, all_prom[add]]
        o = np.argsort(pk)
        pk, prom = pk[o], prom[o]
    return pk, prom


def _find(tt: np.ndarray, smooth: np.ndarray, fastest_hz: "float | np.ndarray", k: float
          ) -> "tuple[np.ndarray, np.ndarray]":
    """Envelope peak indices and their prominences, one per cycle;
    *fastest_hz*: the rhythm (one value, or one per sample) that sets the
    smallest spacing allowed (0.6 of its period)."""
    loc = np.broadcast_to(np.asarray(fastest_hz, dtype=float), smooth.shape)
    prom_min = k * (_robust_sd(smooth) or float(np.std(smooth)) or 1e-12)
    pk, props = find_peaks(smooth, prominence=prom_min)
    prom = props["prominences"]
    if len(pk) > 1:
        all_pk, all_prom = pk, prom          # the pool _fill_between draws from
        pk, prom = _space(pk, prom, 0.6 * ENV_FS / loc[pk])
        pk, prom = _fill_between(pk, prom, all_pk, all_prom, ENV_FS / loc)
    if len(pk) > 2:     # far weaker than the usual burst: a ripple, not a breath
        # (against the upper quartile: when half the peaks are ripples, the
        # median is a ripple too)
        weak = prom < 0.3 * np.percentile(prom, 75)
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


# ── movement: large activity that is not breathing ──────────────────────

MOVEMENT_X = 4.0        # the activity's running median above 4× its usual level …
MOVEMENT_WIN_S = 0.5    # … (median over 0.5 s: a breath's burst, ≤ 0.15 s, does not lift it)
MOVEMENT_MIN_S = 0.3    # … for at least 0.3 s
MOVEMENT_PAD_S = 0.2    # each stretch widened by 0.2 s on both sides


def movement_spans(signal: np.ndarray, fs: float, rpeaks: "Optional[Sequence[int]]",
                   blank_ms: "tuple[float, float]" = QRS_BLANK_MS,
                   noise: "Optional[Sequence[tuple[float, float]]]" = None
                   ) -> "list[tuple[float, float]]":
    """Stretches (s from the start) where the fast activity between the
    beats stays far above its usual level for longer than a breath: a
    movement, a scratch, a struggle. Its power (spread over every
    frequency, and lasting) swamps the breathing rhythm: left in, the
    rhythm found was the slow come-and-go of these bursts (~0.2 Hz) and
    the envelope, smoothed to that rhythm, lost the breaths (41 of ~300 on
    the golden recording). Found on the default EMG band, the large
    samples kept (emg_envelope's amplitude envelope); the *noise* the user
    marked is already left out."""
    from scipy.ndimage import median_filter

    tt, _env, amp = emg_envelope(signal, fs, rpeaks, band=EMG_BAND_HZ, blank_ms=blank_ms,
                                 with_amplitude=True, noise=noise)
    rm = median_filter(amp, size=int(MOVEMENT_WIN_S * ENV_FS) | 1, mode="nearest")
    base = float(np.median(rm))
    if not np.isfinite(base) or base <= 0:
        return []
    hot = rm > MOVEMENT_X * base
    if noise:
        hot &= ~_span_mask(len(tt), ENV_FS, noise)
    out: "list[tuple[float, float]]" = []
    edges = np.flatnonzero(np.diff(np.r_[0, hot.astype(np.int8), 0]))
    end = float(len(signal)) / float(fs)
    for i, j in zip(edges[::2], edges[1::2]):
        if (j - i) / ENV_FS >= MOVEMENT_MIN_S:
            a = max(0.0, float(tt[i]) - MOVEMENT_PAD_S)
            b = min(end, float(tt[j - 1]) + MOVEMENT_PAD_S)
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], b)
            else:
                out.append((a, b))
    return out


def movement_note(spans: "Sequence[tuple[float, float]]") -> str:
    """The note that says which stretches movement_spans left out."""
    if not spans:
        return ""
    total = sum(b - a for a, b in spans)
    where = ", ".join(f"{a:.1f}–{b:.1f} s" for a, b in spans[:4])
    more = f" and {len(spans) - 4} more" if len(spans) > 4 else ""
    return (f"{len(spans)} stretch{'es' if len(spans) > 1 else ''} of large activity "
            f"(movement?) left out, {total:.1f} s: {where}{more}. Mark them as noise to "
            "keep them out of the other results too.")


def _with_movement(signal: np.ndarray, fs: float, rpeaks: "Optional[Sequence[int]]",
                   blank_ms: "tuple[float, float]",
                   noise: "Optional[Sequence[tuple[float, float]]]", auto_movement: bool
                   ) -> "tuple[Optional[list[tuple[float, float]]], list[tuple[float, float]]]":
    """(*noise* with the movement stretches added, the movement stretches)."""
    if not auto_movement:
        return (list(noise) if noise else None), []
    try:
        mv = movement_spans(signal, fs, rpeaks, blank_ms=blank_ms, noise=noise)
    except ValueError:      # too short / fs too low: the detection says why
        mv = []
    merged = sorted(list(noise or []) + mv)
    return (merged or None), mv


def detect_breaths(signal: np.ndarray, fs: float, rpeaks: "Optional[Sequence[int]]",
                   band: "tuple[float, float]" = EMG_BAND_HZ,
                   rate_range_hz: "tuple[float, float]" = RATE_RANGE_HZ,
                   k_prominence: float = 0.5,
                   blank_ms: "tuple[float, float]" = QRS_BLANK_MS,
                   noise: "Optional[Sequence[tuple[float, float]]]" = None,
                   subtract: bool = False, auto_movement: bool = True) -> Breaths:
    """The breathing bursts of *signal* (see the module docstring); none
    inside the *noise* stretches (s from the start), which are left out of
    the envelope, its rhythm and its thresholds; *subtract*: the average
    beat taken off instead of the blanking (emg_envelope); *auto_movement*:
    the stretches of movement (movement_spans) left out the same way."""
    noise, mv = _with_movement(signal, fs, rpeaks, blank_ms, noise, auto_movement)
    tt, env, env_amp = emg_envelope(signal, fs, rpeaks, band=band, blank_ms=blank_ms,
                                    with_amplitude=True, noise=noise, subtract=subtract)
    notes: "list[str]" = [movement_note(mv)] if mv else []
    smooth, _d = _smoothed(env, rpeaks, fs, rate_range_hz)
    dom, _r = _dominant(smooth, rate_range_hz)
    pk, prom = _find(tt, smooth, _local_rhythm(smooth, rate_range_hz), k_prominence)
    if noise and len(pk):
        out = _span_mask(len(tt), ENV_FS, noise)
        pk, prom = pk[~out[pk]], prom[~out[pk]]
    amp = np.zeros(len(pk))
    if len(pk):
        # The burst's edges on the envelope smoothed up to 8 Hz only (the
        # low-pass fitted to the rhythm widens the peaks): its own maximum
        # within ±60 ms of the breath, half its prominence on each side.
        fine = _smooth(env, 8.0)
        w = int(0.06 * ENV_FS)
        pk_f = np.array([max(0, p - w) + int(np.argmax(fine[max(0, p - w):p + w + 1]))
                         for p in pk])
        _w, _h, left, right = peak_widths(fine, pk_f, rel_height=0.5)
        t_on, t_off = np.interp(left, np.arange(len(tt)), tt), np.interp(right, np.arange(len(tt)), tt)
        # each burst's amplitude: its RMS above the median level, on the
        # envelope that keeps the large samples
        base = float(np.median(env_amp))
        for i, (l_, r_) in enumerate(zip(left, right)):
            seg = env_amp[int(np.floor(l_)):int(np.ceil(r_)) + 1]
            amp[i] = max(0.0, float(np.sqrt(np.mean(seg * seg))) - base) if len(seg) else 0.0
    else:
        t_on = t_off = np.array([])
        notes.append("No breathing burst found.")
    return Breaths(t_peak=tt[pk], t_on=np.asarray(t_on), t_off=np.asarray(t_off),
                   prominence=np.asarray(prom, dtype=float), env_t=tt, envelope=env,
                   smooth=smooth, dominant_hz=dom, notes=notes, amplitude=amp,
                   movement=mv)


# ── per-recording settings ──────────────────────────────────────────────

BAND_LOWS = (50.0, 100.0, 150.0, 250.0)
RHYTHM_AGREE = 0.15     # two bands' rhythms agree within 15 %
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
              rate_range_hz: "tuple[float, float]" = RATE_RANGE_HZ,
              noise: "Optional[Sequence[tuple[float, float]]]" = None,
              subtract: bool = False, auto_movement: bool = True) -> Tuning:
    """The settings for this recording, tried on up to four 60 s windows
    spread over it:

    * blanking window: blanking_window();
    * band: of BAND_LOWS × BAND_HIGHS (high ≥ 2× low, below 0.45 fs), the
      one whose envelope has the clearest breathing rhythm (rhythmicity,
      averaged over the windows), among the bands whose rhythm agrees with
      the one most bands find (RHYTHM_AGREE);
    * k: of K_GRID, the one whose bursts are most regular and closest to
      one per cycle of the dominant rhythm (score = regularity − |found −
      expected| / expected); on a tie, the one nearest 0.5.

    The *noise* stretches (s from the start) are left out; *subtract* and
    *auto_movement*: as detect_breaths.
    """
    x = np.asarray(signal, dtype=np.float64)
    pk_all = np.asarray(rpeaks, dtype=np.int64)
    fs = float(fs)
    blank = blanking_window(x, fs, pk_all)
    noise, _mv = _with_movement(x, fs, pk_all, blank, noise, auto_movement)
    wins = _windows(len(x), fs)
    parts = []
    for s0, s1 in wins:
        rp = pk_all[(pk_all >= s0) & (pk_all < s1)] - s0
        t0, t1 = s0 / fs, s1 / fs
        nz = [(max(a, t0) - t0, min(b, t1) - t0) for a, b in (noise or ()) if b > t0 and a < t1]
        parts.append((x[s0:s1], rp, nz))
    tried: "list[dict]" = []
    found: "list[tuple[float, float, tuple[float, float], list]]" = []
    bands = sorted({(lo, min(hi, 0.45 * fs)) for lo in BAND_LOWS for hi in BAND_HIGHS
                    if min(hi, 0.45 * fs) >= 2 * lo})
    for lo, hi_c in bands:
        try:
            envs = [_smoothed(emg_envelope(seg, fs, rp, band=(lo, hi_c), blank_ms=blank,
                                           noise=nz, subtract=subtract)[1],
                              rp, fs, rate_range_hz)[0]
                    for seg, rp, nz in parts]
            doms = [_dominant(e, rate_range_hz) for e in envs]
            rh = float(np.mean([r for _d, r in doms]))
            dom = float(np.median([d for d, _r in doms]))
        except ValueError:
            continue
        tried.append({"band": (lo, hi_c), "rhythmicity": round(rh, 3),
                      "rhythm_hz": round(dom, 3)})
        found.append((rh, dom, (lo, hi_c), envs))
    if not found:
        raise ValueError(f"No band fits a sampling rate of {fs:g} Hz.")
    # The rhythm most bands agree on (within RHYTHM_AGREE): a band whose low
    # edge lets in the ECG's own energy, or a slow drift, can show a clear
    # but slow "rhythm" (~0.2 Hz, where the harmonics' windows hold all the
    # low frequencies) that is not the breathing. The clearest band among
    # those that agree is kept.
    def _agree(a: float, b: float) -> bool:
        return abs(a - b) <= RHYTHM_AGREE * max(a, b)
    support = [(sum(1 for f in found if _agree(f[1], g[1])),
                sum(f[0] for f in found if _agree(f[1], g[1]))) for g in found]
    ref_dom = found[max(range(len(found)), key=lambda i: support[i])][1]
    rh, _dom, band, envs = max((f for f in found if _agree(f[1], ref_dom)),
                               key=lambda f: f[0])
    best_k: "Optional[tuple]" = None
    for k in K_GRID:
        scores, regs = [], []
        for e in envs:
            dom, _r = _dominant(e, rate_range_hz)
            tt = np.arange(len(e)) / ENV_FS
            pk, _p = _find(tt, e, _local_rhythm(e, rate_range_hz), k)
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


# ── metrics over a window ───────────────────────────────────────────────

LONG_FACTOR = 2.0       # an interval ≥ 2× the local median interval: flagged
LARGE_FACTOR = 2.5      # a burst ≥ 2.5× the median amplitude: flagged

# (key, name, unit) of breath_metrics, in display order. The names all say
# "breath" / "breathing" (ecg.core.metric_families files them under Breathing).
BREATH_METRICS: "list[tuple[str, str, str]]" = [
    ("br_rate",     "Breathing rate (median)",   "/min"),
    ("br_rate_mean", "Breathing rate (mean)",    "/min"),
    ("br_iv_mean",  "Breath interval, mean",     "ms"),
    ("br_iv_sd",    "Breath interval SD",        "ms"),
    ("br_iv_cv",    "Breath interval CV",        "%"),
    ("br_iv_rmssd", "Breath interval RMSSD",     "ms"),
    ("br_burst_ms", "Breath burst duration",     "ms"),
    ("br_amp",      "Breath burst amplitude",    ""),
    ("br_n",        "Breaths (n)",               ""),
    ("br_excluded", "Breaths in noise (n)",      ""),
]


def _local_median(iv: np.ndarray, half: int = 4) -> np.ndarray:
    """The median of each value with its *half* neighbours each side (fewer
    at the ends). The middle in one vectorised pass: an hour of breaths is
    thousands of intervals, and the review asks for this on every edit."""
    iv = np.asarray(iv, dtype=float)
    n = len(iv)
    out = np.empty(n)
    w = 2 * half + 1
    if n >= w:
        from numpy.lib.stride_tricks import sliding_window_view
        out[half:n - half] = np.median(sliding_window_view(iv, w), axis=1)
        ends = list(range(half)) + list(range(n - half, n))
    else:
        ends = list(range(n))
    for j in ends:
        out[j] = np.median(iv[max(0, j - half):j + half + 1])
    return out


def _memo(res: "Breaths", name: str, deps: "tuple", make: Any) -> Any:
    """make(), kept on *res* while the arrays *deps* are the same objects
    (the views redraw and the tiles ask many times for what only an edit
    or a new detection changes; replacing an array recomputes)."""
    store = res.__dict__.setdefault("_memo", {})
    hit = store.get(name)
    if hit is not None and len(hit[0]) == len(deps) and all(
            a is b for a, b in zip(hit[0], deps)):
        return hit[1]
    val = make()
    store[name] = (deps, val)
    return val


def _fine(res: "Breaths") -> np.ndarray:
    """The activity smoothed to 8 Hz, where an added breath snaps to."""
    return _memo(res, "fine", (res.envelope,),
                 lambda: _smooth(res.envelope, 8.0) if len(res.envelope) else np.array([]))


def flags(res: Breaths) -> "tuple[np.ndarray, np.ndarray]":
    """(boolean per interval: a long one, boolean per breath: a large burst)."""
    iv = res.intervals
    long_ = iv >= LONG_FACTOR * _local_median(iv) if len(iv) > 2 else np.zeros(len(iv), bool)
    pr = res.amplitude if len(res.amplitude) == res.n else res.prominence
    med = float(np.median(pr)) if len(pr) else 0.0
    large = (pr >= LARGE_FACTOR * med if len(pr) > 2 and med > 0
             else np.zeros(len(pr), bool))
    return long_, large


# ── the doubts, and what is left out of the analysis ──────────────
# The rules above only flag: a long interval can be a missed burst or a real
# gap, a large burst a deep breath or noise (a movement, the cable). They are
# doubts for the user to look at, nothing more: every breath is in the
# analysis unless the user marks the stretch as noise (an annotation among
# the edits, {"op": "noise", "t_start", "t_end"}, seconds from the trace
# start). In a noise stretch, a breath whose peak lies in it leaves every
# statistic, an interval that touches it leaves the interval statistics.
#
# Sessions of earlier versions kept a decision per flagged event instead
# ({"kind", "t", "ok"}, the "review"): an excluded one still counts, as the
# noise over that event (legacy_noise), and the Breathing tab turns them
# into noise stretches.
MATCH_S = 0.25          # an old decision applies to the event of its kind within this
NOISE_OP = "noise"


def noise_spans(items: "Optional[Sequence[dict]]") -> "list[tuple[float, float]]":
    """The noise stretches (start, end), s from the trace start, among
    *items* (edits; anything else in the list is ignored)."""
    out = []
    for e in items or ():
        if e.get("op") == NOISE_OP:
            try:
                a, b = float(e["t_start"]), float(e["t_end"])
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(a) and np.isfinite(b) and b > a:
                out.append((a, b))
    return sorted(out)


def legacy_noise(res: "Optional[Breaths]", review: "Optional[Sequence[dict]]"
                 ) -> "list[dict]":
    """The noise stretches that stand for the events an older session
    excluded: a burst, its own span (the breath and its two intervals out);
    an interval, the time strictly between its two breaths (the interval
    out, the breaths in)."""
    out: "list[dict]" = []
    if res is None or not review:
        return out
    for c in candidates(res):
        if decision(c, review) is not False:
            continue
        if c["kind"] == "burst":
            a, b = c["t"], c["t_end"]
        else:
            gap = c["t_end"] - c["t"]
            a, b = c["t"] + 0.01 * gap, c["t_end"] - 0.01 * gap
        out.append({"op": NOISE_OP, "t_start": round(float(a), 4),
                    "t_end": round(float(b), 4)})
    return out


def exclusions(analysis: Any) -> "list[dict]":
    """What leaves breaths out of the analysis for *analysis* (an
    AnalysisState): its noise stretches, and the decisions of an older
    session not turned into noise yet. What kept, breath_metrics,
    rate_series and the coupling take as *review*."""
    edits = list(getattr(analysis, "breathing_edits", None) or [])
    review = list(getattr(analysis, "breathing_review", None) or [])
    return review + [e for e in edits if e.get("op") == NOISE_OP]


def in_noise(c: dict, spans: "Sequence[tuple[float, float]]") -> bool:
    """A flagged event touched by a noise stretch (its doubt settled)."""
    return any(c["t"] < b and c["t_end"] > a for a, b in spans)


MAYBE_PROM = 0.1        # a possible breath: ≥ this share of the median prominence
# (only offered to the user, who adds it or not: lenient)


def peaks_basis(rpeaks: "Optional[Sequence[int]]") -> "tuple[int, int]":
    """The R peaks the breaths were found between, as (count, checksum): a
    peak moved or replaced changes it even when the count stays (the QRS
    blanking, the heart rate and the coupling follow the peaks)."""
    import zlib
    if rpeaks is None:
        return (0, 0)
    a = np.ascontiguousarray(np.asarray(rpeaks, dtype=np.int64))
    return (int(a.size), zlib.crc32(a.tobytes()))


def possible_breath(res: Breaths, t_a: float, t_b: float) -> "Optional[float]":
    """The time (s) of the most prominent bump of the smoothed activity in the
    middle of a long interval (30–70 % of it), when it reaches MAYBE_PROM of
    the breaths' median prominence: a weak breath the detection left out,
    for the user to add or not. None: no such bump."""
    tt = res.env_t
    if not len(tt) or not res.n:
        return None
    gap = t_b - t_a
    i0, i1 = np.searchsorted(tt, [t_a + 0.3 * gap, t_b - 0.3 * gap])
    lo, hi = max(0, i0 - 5), min(len(tt), i1 + 5)   # a margin: the bump's slopes
    if hi - lo < 3:
        return None
    pk, _p = find_peaks(res.smooth[lo:hi])
    pk = pk[(pk + lo >= i0) & (pk + lo < i1)] + lo
    if not len(pk):
        return None
    # prominence on the trace around it (the whole interval each side)
    prom = peak_prominences(res.smooth, pk, wlen=2 * int(gap * ENV_FS) + 1)[0]
    j = int(np.argmax(prom))
    if prom[j] < MAYBE_PROM * float(np.median(res.prominence)):
        return None
    return float(tt[pk[j]])


def candidates(res: "Optional[Breaths]") -> "list[dict]":
    """The events the rules flag, in time order: {"kind": "interval" |
    "burst", "t": start (s from the trace start; an interval: the breath
    before it), "t_end" (an interval: the breath after it; a burst: its end),
    "i" (index of the breath, an interval: the one before it), "ratio" (to
    the median it is compared with); an interval also has "maybe" (the time
    of a possible breath in its middle, possible_breath, or None)}."""
    if res is None or not res.n:
        return []
    found = _memo(res, "candidates", (res.t_peak, res.t_on, res.t_off, res.amplitude,
                                      res.prominence, res.smooth, res.env_t),
                  lambda: _candidates(res))
    return [dict(c) for c in found]


def _candidates(res: Breaths) -> "list[dict]":
    long_, large = flags(res)
    out: "list[dict]" = []
    iv = res.intervals
    if long_.any():
        med = _local_median(iv)
        for i in np.flatnonzero(long_):
            out.append({"kind": "interval", "t": float(res.t_peak[i]),
                        "t_end": float(res.t_peak[i + 1]), "i": int(i),
                        "ratio": float(iv[i] / med[i]) if med[i] > 0 else float("nan"),
                        "maybe": possible_breath(res, float(res.t_peak[i]),
                                                 float(res.t_peak[i + 1]))})
    if large.any():
        pr = res.amplitude if len(res.amplitude) == res.n else res.prominence
        m = float(np.median(pr))
        for i in np.flatnonzero(large):
            out.append({"kind": "burst", "t": float(res.t_on[i]), "t_end": float(res.t_off[i]),
                        "i": int(i), "ratio": float(pr[i] / m) if m > 0 else float("nan")})
    out.sort(key=lambda c: c["t"])
    return out


def decision(cand: "dict", review: "Optional[Sequence[dict]]") -> "Optional[bool]":
    """True included, False excluded, None not looked at yet (kept)."""
    best, best_d = None, MATCH_S
    for d in review or ():
        if d.get("kind") == cand["kind"]:
            dt = abs(float(d.get("t", 1e18)) - cand["t"])
            if dt <= best_d:
                best, best_d = bool(d.get("ok")), dt
    return best


def set_decision(review: "list[dict]", cand: "dict", ok: "Optional[bool]") -> None:
    """Record (or, ok None, forget) the user's decision on *cand*, in place."""
    review[:] = [d for d in review if not (d.get("kind") == cand["kind"]
                                           and abs(float(d.get("t", 1e18)) - cand["t"]) <= MATCH_S)]
    if ok is not None:
        review.append({"kind": cand["kind"], "t": round(cand["t"], 4), "ok": bool(ok)})


def kept(res: Breaths, review: "Optional[Sequence[dict]]"
         ) -> "tuple[np.ndarray, np.ndarray, int]":
    """(breath in the analysis, per breath; interval in the analysis, per
    interval; number of breaths left out). *review*: the exclusions (see
    exclusions): noise stretches, and an older session's decisions."""
    n = res.n
    b_ok, i_ok = np.ones(n, bool), np.ones(max(0, n - 1), bool)
    spans = noise_spans(review) + noise_spans(legacy_noise(res, [
        d for d in review or () if d.get("op") is None]))
    tp = res.t_peak
    for a, b in spans:
        b_ok &= ~((tp >= a) & (tp <= b))
        if n > 1:
            i_ok &= ~((tp[:-1] < b) & (tp[1:] > a))
    if n > 1:
        i_ok &= b_ok[:-1] & b_ok[1:]
    return b_ok, i_ok, int((~b_ok).sum())


def breath_metrics(res: "Optional[Breaths]", t_lo: float = 0.0,
                   t_hi: "Optional[float]" = None,
                   review: "Optional[Sequence[dict]]" = None) -> "dict[str, float]":
    """BREATH_METRICS of the breaths whose peak lies in [t_lo, t_hi) (seconds
    from the start of the trace; t_hi None = its end), without the breaths
    and intervals in noise (*review*: see exclusions). An interval counts
    when both its breaths are inside; nan where too few breaths."""
    out = {k: float("nan") for k, _n, _u in BREATH_METRICS}
    if res is None or not res.n:
        out["br_n"] = 0.0
        out["br_excluded"] = 0.0
        return out
    hi = float(res.env_t[-1]) if t_hi is None else float(t_hi)
    inside = (res.t_peak >= t_lo) & (res.t_peak < hi)
    b_ok, i_ok, _n = kept(res, review)
    out["br_excluded"] = float((inside & ~b_ok).sum())     # breaths in noise
    m = inside & b_ok
    idx = np.flatnonzero(m)
    n = len(idx)
    out["br_n"] = float(n)
    if n:
        out["br_burst_ms"] = float(np.median(res.duration_ms[idx]))
        amp = res.amplitude if len(res.amplitude) == res.n else res.prominence
        out["br_amp"] = float(np.median(amp[idx]))
    # intervals whose two breaths are in the window, not excluded
    iv_m = inside[:-1] & inside[1:] & i_ok
    iv = res.intervals[iv_m]
    if len(iv) >= 1:
        out["br_rate"] = 60.0 / float(np.median(iv))
        out["br_rate_mean"] = 60.0 / float(np.mean(iv))
        out["br_iv_mean"] = 1000.0 * float(np.mean(iv))
    if len(iv) >= 2:
        out["br_iv_sd"] = 1000.0 * float(np.std(iv, ddof=1))
        out["br_iv_cv"] = 100.0 * float(np.std(iv, ddof=1) / np.mean(iv))
        # successive differences between two adjacent intervals both kept
        all_iv = res.intervals
        pair = iv_m[:-1] & iv_m[1:]
        d = np.diff(all_iv)[pair]
        if len(d):
            out["br_iv_rmssd"] = 1000.0 * float(np.sqrt(np.mean(d * d)))
    return out


def rate_series(res: Breaths, review: "Optional[Sequence[dict]]" = None
                ) -> "tuple[np.ndarray, np.ndarray]":
    """(time of each breath from the second, breaths / min of its interval),
    the intervals in noise left out."""
    if res.n < 2:
        return np.array([]), np.array([])
    _b, i_ok, _n = kept(res, review)
    return res.t_peak[1:][i_ok], 60.0 / res.intervals[i_ok]


# ── breaths added or removed by the user ──────────────────────────
# A noisy stretch can give a false burst, a weak breath can be missed: the
# user removes the one and adds the other on the trace. The edits are kept by
# time (a list of {"op": "add" | "remove", "t"}, seconds from the trace start,
# in the order made), so they apply again after finding the breaths with
# other settings: a removal to the breath it is within EDIT_MATCH_S of, an
# addition unless the top of the activity it snaps to is a breath already.
# An addition with "exact": True (Shift+click) is put where it was made, not
# snapped, even right next to a breath.
#
# Breaths close together: a click removes a breath only on it (within
# pick_s, which the trace narrows to a few pixels, never farther than
# PICK_SHARE of the way to the next breath, and nearer it than to a missed
# breath's top of the activity), and an addition snaps to a top
# of the activity that is not a breath yet (a local maximum standing out by
# TOP_SHARE of a breath's usual height, more than SAME_S from every breath),
# the one nearest the click.
EDIT_MATCH_S = 0.15
SNAP_S = 0.12           # an added breath moves to the top of the activity within this
SAME_S = 0.05           # a top of the activity this close to a breath is that breath
PICK_SHARE = 0.4        # a click removes a breath no farther than this share of the gap
TOP_SHARE = 0.2         # a top of the activity stands out by this share of a breath's height
EXACT_SAME_S = 0.005    # an exact addition this close to a breath is that breath


def _snap(res: Breaths, t: float, fine: np.ndarray, peaks: "Sequence[float]"
          ) -> "tuple[Optional[int], float]":
    """Where an addition at *t* goes, on the activity (smoothed to 8 Hz):
    (its index, nan) at the top of the activity within SNAP_S that is not
    a breath of *peaks* yet, the nearest to *t*; (None, the breath) when
    the only top there is that breath. With no top in reach (the activity
    only rises or falls there), its highest point, unless a breath is
    within EDIT_MATCH_S of it."""
    tt = res.env_t
    pk_arr = np.asarray(peaks, dtype=float)
    w = int(round(SNAP_S * ENV_FS))
    c = int(np.clip(np.searchsorted(tt, t), 0, len(tt) - 1))
    lo, hi = max(0, c - w), min(len(tt), c + w + 1)
    ctx = int(round(0.5 * ENV_FS))         # the prominence seen over half a second more
    off = max(0, lo - ctx)
    found, _ = find_peaks(fine[off:min(len(fine), hi + ctx)],
                          prominence=TOP_SHARE * _typical_height(res, fine))
    tops = [int(k) + off for k in found if lo <= int(k) + off < hi]
    if tops:
        free = [k for k in tops
                if not len(pk_arr) or np.min(np.abs(pk_arr - tt[k])) > SAME_S]
        if free:
            return min(free, key=lambda k: abs(float(tt[k]) - t)), float("nan")
        k = tops[int(np.argmin([abs(float(tt[k]) - t) for k in tops]))]
        return None, float(pk_arr[np.argmin(np.abs(pk_arr - tt[k]))])
    pk = lo + int(np.argmax(fine[lo:hi]))
    if len(pk_arr):
        j = int(np.argmin(np.abs(pk_arr - tt[pk])))
        if abs(pk_arr[j] - tt[pk]) <= EDIT_MATCH_S:
            return None, float(pk_arr[j])
    return pk, float("nan")


def _typical_height(res: Breaths, fine: np.ndarray) -> float:
    """The median height of the detected breaths over the activity's
    median (0: none detected)."""
    if not res.n or not len(res.env_t):
        return 0.0
    det = np.searchsorted(res.env_t, res.t_peak).clip(0, len(res.env_t) - 1)
    return float(np.median(np.maximum(fine[det] - float(np.median(fine)), 0.0)))


def _burst_at(res: Breaths, pk: int, fine: np.ndarray, peaks: "Sequence[float]" = ()
              ) -> "tuple[float, float, float, float, float]":
    """(peak, onset, offset, prominence, amplitude) of a burst put at the
    index *pk* of the activity: its edges at half its height (no farther
    than 0.3 s, nor past halfway to the breaths *peaks* beside it), its
    amplitude scaled like the detected ones."""
    tt = res.env_t
    import warnings
    with warnings.catch_warnings():        # an exact addition need not be on a top
        warnings.simplefilter("ignore")
        _w, _h, left, right = peak_widths(fine, [pk], rel_height=0.5)
    idx = np.arange(len(tt))
    half = 0.3 * ENV_FS                    # a burst edge no farther than 0.3 s
    left_, right_ = max(float(left[0]), pk - half), min(float(right[0]), pk + half)
    t_on, t_off = float(np.interp(left_, idx, tt)), float(np.interp(right_, idx, tt))
    p_t = float(tt[pk])
    pk_arr = np.asarray(peaks, dtype=float)
    before, after = pk_arr[pk_arr < p_t], pk_arr[pk_arr > p_t]
    lo_b = (float(before.max()) + p_t) / 2 if len(before) else -np.inf
    hi_b = (float(after.min()) + p_t) / 2 if len(after) else np.inf
    if t_off <= t_on:
        t_on, t_off = p_t - 0.02, p_t + 0.02
    t_on, t_off = max(t_on, lo_b), min(t_off, hi_b)   # never past halfway to a neighbour
    base = float(np.median(fine))
    height = max(0.0, float(fine[pk]) - base)
    prom = max(0.0, float(res.smooth[pk]) - float(np.median(res.smooth)))
    # amplitude on the scale of the detected bursts: their median amplitude
    # times this burst's height over their median height (same envelope)
    amp = 0.0
    if res.n and len(res.amplitude) == res.n:
        h_det = _typical_height(res, fine)
        if h_det > 0:
            amp = float(np.median(res.amplitude)) * height / h_det
    return p_t, t_on, t_off, prom, amp


def _addition(res: Breaths, t: float, fine: np.ndarray, peaks: "Sequence[float]",
              exact: bool = False):
    """The burst an addition at *t* gives (see _burst_at), or (None, the
    breath already there)."""
    tt = res.env_t
    if exact:
        pk = int(np.argmin(np.abs(tt - t)))
        pk_arr = np.asarray(peaks, dtype=float)
        if len(pk_arr):
            j = int(np.argmin(np.abs(pk_arr - tt[pk])))
            if abs(pk_arr[j] - tt[pk]) <= EXACT_SAME_S:
                return None, float(pk_arr[j])
    else:
        pk, there = _snap(res, t, fine, peaks)
        if pk is None:
            return None, there
    return _burst_at(res, pk, fine, peaks), float("nan")


def apply_edits(res: "Optional[Breaths]", edits: "Optional[Sequence[dict]]"
                ) -> "Optional[Breaths]":
    """*res* with the user's *edits* applied (see above); *res* itself when
    there are none. The breaths added are marked in .manual."""
    if res is None or not edits:
        return res
    from dataclasses import replace
    n0 = res.n
    amp0 = res.amplitude if len(res.amplitude) == n0 else np.zeros(n0)
    cols = {"t_peak": list(res.t_peak), "t_on": list(res.t_on), "t_off": list(res.t_off),
            "prominence": list(res.prominence), "amplitude": list(amp0),
            "manual": [False] * n0}
    fine = _fine(res)
    for e in edits:
        t = float(e.get("t", np.nan))
        if not np.isfinite(t):
            continue
        tp = np.asarray(cols["t_peak"])
        if e.get("op") == "remove":
            j = int(np.argmin(np.abs(tp - t))) if len(tp) else -1
            if j >= 0 and abs(tp[j] - t) <= EDIT_MATCH_S:
                for v in cols.values():
                    del v[j]
        elif e.get("op") == "add" and len(fine) and len(res.env_t):
            burst, _there = _addition(res, t, fine, tp, bool(e.get("exact")))
            if burst is None:
                continue                        # a breath is already there
            p, on, off, pr, a = burst
            k = int(np.searchsorted(tp, p))
            for key, v in (("t_peak", p), ("t_on", on), ("t_off", off), ("prominence", pr),
                           ("amplitude", a), ("manual", True)):
                cols[key].insert(k, v)
    out = {k: np.asarray(v, dtype=bool if k == "manual" else float) for k, v in cols.items()}
    return replace(res, **out)


def _pick(res: Breaths, t: float, pick_s: float) -> int:
    """The breath of *res* a click at *t* is on (-1: none): within *pick_s*,
    and no farther than PICK_SHARE of the way to the breath beside it."""
    if not res.n:
        return -1
    tp = res.t_peak
    j = int(np.argmin(np.abs(tp - t)))
    gaps = [float(tp[j] - tp[j - 1])] if j > 0 else []
    gaps += [float(tp[j + 1] - tp[j])] if j + 1 < res.n else []
    reach = min([pick_s] + [PICK_SHARE * g for g in gaps if g > 0])
    return j if abs(float(tp[j]) - t) <= reach else -1


def edit_preview(res: "Optional[Breaths]", t: float, pick_s: float = EDIT_MATCH_S,
                 exact: bool = False) -> dict:
    """What a click at *t* (s from the trace start) on the edited breaths
    *res* would do, shown before it is made: {"op": "remove", "t": the
    breath's peak, "manual": added by the user}; {"op": "add", "t": the peak
    it snaps to, "t_on", "t_off": its burst}; {"op": "exists", "t": the
    breath the top of the activity there already is}. *pick_s*: how near a
    breath a click removes it; *exact* (Shift+click): an addition right
    there, never a removal."""
    if res is not None and res.n and not exact:
        j = _pick(res, t, pick_s)
        if j >= 0 and len(res.envelope) and len(res.env_t):
            # a top of the activity not a breath yet nearer the click than
            # the breath: the click is on a missed breath, not on that one
            top, _there = _snap(res, t, _fine(res), res.t_peak)
            if top is not None and (abs(float(res.env_t[top]) - t)
                                    < abs(float(res.t_peak[j]) - t)):
                j = -1
        if j >= 0:
            p = float(res.t_peak[j])
            man = res.manual if len(res.manual) == res.n else np.zeros(res.n, bool)
            return {"op": "remove", "t": p, "manual": bool(man[j]),
                    "t_on": float(res.t_on[j]), "t_off": float(res.t_off[j])}
    if res is not None and len(res.envelope) and len(res.env_t):
        burst, there = _addition(res, t, _fine(res), res.t_peak if res.n else (), exact)
        if burst is None:
            return {"op": "exists", "t": there}
        p, on, off, _pr, _a = burst
        return {"op": "add", "t": float(p), "t_on": on, "t_off": off, "exact": exact}
    return {"op": "add", "t": float(t), "t_on": float(t), "t_off": float(t), "exact": exact}


def toggle_edit(edits: "list[dict]", res: "Optional[Breaths]", t: float,
                pick_s: float = EDIT_MATCH_S, exact: bool = False) -> str:
    """A click at *t* (s from the trace start) on the edited breaths *res*:
    on a breath, remove it (a breath the user added: forget that addition);
    elsewhere, add one, unless the top of the activity there is a breath
    already (edit_preview). *exact* (Shift+click): add one right at *t*.
    Changes *edits* in place; returns "added", "removed" or "exists"
    (nothing changed)."""
    pv = edit_preview(res, t, pick_s, exact)
    if pv["op"] == "exists":
        return "exists"
    if pv["op"] == "remove":
        p = pv["t"]
        if pv["manual"]:
            adds = [i for i, e in enumerate(edits) if e.get("op") == "add"
                    and abs(float(e.get("t", 1e18)) - p) <= SNAP_S + EDIT_MATCH_S]
            if adds:
                best = min(adds, key=lambda i: abs(float(edits[i]["t"]) - p))
                del edits[best]
                return "removed"
        edits.append({"op": "remove", "t": round(p, 4)})
        return "removed"
    if exact:
        edits.append({"op": "add", "t": round(float(pv["t"]), 4), "exact": True})
    else:
        edits.append({"op": "add", "t": round(float(t), 4)})
    return "added"
