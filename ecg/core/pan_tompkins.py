"""
ecg.core.pan_tompkins
─────────────────────
The Pan-Tompkins QRS detector (Pan & Tompkins 1985, IEEE Trans Biomed Eng
32(3):230-236) with its time constants set for the mouse. No UI imports.

The stages are the article's: band-pass, five-point derivative, squaring,
moving-window integration, then adaptive thresholds on both the integrated
and the band-passed signal, search-back of a missed beat and T-wave
discrimination. What differs from the article:

===========================  ========  ========
Constant                      Article   Here
===========================  ========  ========
Minimum R-R interval          200 ms    50 ms
Integration window            150 ms    50 ms
T-wave discrimination         360 ms    75 ms
Band-pass                     5-15 Hz   60-200 Hz
Step of the derivative        5 ms      1 ms
===========================  ========  ========

The first three were given by the user (2026-12-28). The last two are this
app's choice, checked on real recordings: a mouse QRS lasts ~10 ms, a human one ~90 ms, so its energy
is about ten times higher in frequency. The filters are zero-phase
(the recording is analysed offline), so no delay has to be taken off.

One rule is added. The article's thresholds follow the last beats, so an
artifact much larger than the R waves leaves them too high for every beat
after it, to the end of the recording. After RELEARN_S without a beat they
are learnt again from the trace that follows; a true pause, where nothing
reaches a fifth of the recording's usual beat, is left empty.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from ecg.core.detection import _topographic_prominences

log = logging.getLogger("ecg")

MIN_RR_MS = 50.0
INTEGRATION_MS = 50.0
T_WAVE_MS = 75.0
BAND_HZ = (60.0, 200.0)
DERIV_STEP_MS = 1.0
LEARNING_S = 2.0            # the article's learning phase
LEARNING_WINDOW_S = 0.5     # one beat at least, down to 120 bpm
RELEARN_S = 1.0             # no beat for this long: learn the thresholds again
RELEARN_FLOOR = 0.2 ** 2    # × the usual beat's energy (a fifth of its height)
SEARCH_BACK_RATIO = 1.66    # × the mean RR: a beat was missed
RR_REGULAR = (0.92, 1.16)   # × the mean RR: the regular intervals
# The R of the trace is searched from 8 ms before to 4 ms after the peak of the
# band-passed signal: that one is sometimes the wave that follows the R by 6 ms.
SNAP_MS = (8.0, 4.0)


def integrated_signal(signal: np.ndarray, fs: float,
                      band_hz: "tuple[float, float]" = BAND_HZ,
                      integration_ms: float = INTEGRATION_MS,
                      ) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """(band-passed, derivative, integrated) signals of the first stages."""
    x = np.asarray(signal, dtype=float)
    hi = min(band_hz[1], 0.45 * fs)
    sos = butter(2, [min(band_hz[0], hi / 2.0), hi], btype="bandpass", fs=fs, output="sos")
    bp = sosfiltfilt(sos, x, padlen=min(len(x) - 1, 3 * (2 * len(sos) + 1)))
    k = max(1, int(round(DERIV_STEP_MS / 1000.0 * fs)))
    p = np.pad(bp, 2 * k, mode="edge")
    n = len(bp)
    # y(n) = [2x(n+2) + x(n+1) - x(n-1) - 2x(n-2)] / 8
    deriv = (2 * p[4 * k:4 * k + n] + p[3 * k:3 * k + n] - p[k:k + n] - 2 * p[:n]) / 8.0
    w = max(1, int(round(integration_ms / 1000.0 * fs)))
    c = np.concatenate([[0.0], np.cumsum(deriv ** 2)])
    lo = np.clip(np.arange(n) - w // 2, 0, n)
    hi_i = np.clip(np.arange(n) - w // 2 + w, 0, n)
    return bp, deriv, (c[hi_i] - c[lo]) / w


def _beat_level(amp: np.ndarray, pos: np.ndarray, lo: float, hi: float, fs: float) -> float:
    """How high a beat is between samples *lo* and *hi*: the median of the
    largest *amp* in each LEARNING_WINDOW_S (0.0 when there is none)."""
    a, b = np.searchsorted(pos, [lo, hi])
    if a >= b:
        return 0.0
    win = ((pos[a:b] - lo) // (LEARNING_WINDOW_S * fs)).astype(int)
    top = np.zeros(int(win[-1]) + 1)
    np.maximum.at(top, win, amp[a:b])
    return float(np.median(top[np.unique(win)]))


def _qrs_marks(bp_amp: np.ndarray, slope: np.ndarray, mwi_amp: np.ndarray,
               pos: np.ndarray, fs: float, min_rr_ms: float, t_wave_ms: float) -> "list[int]":
    """Indices of the candidates that are QRS complexes: the article's
    decision rules, one candidate after the other."""
    learning = LEARNING_S * fs
    start = float(pos[0])
    spk_i = _beat_level(mwi_amp, pos, start, start + learning, fs)
    spk_f = _beat_level(bp_amp, pos, start, start + learning, fs)
    npk_i, npk_f = 0.1 * spk_i, 0.1 * spk_f
    floor = RELEARN_FLOOR * _beat_level(mwi_amp, pos, start, float(pos[-1]) + 1.0, fs)
    min_rr = min_rr_ms / 1000.0 * fs
    t_win = t_wave_ms / 1000.0 * fs
    qrs: "list[int]" = []
    recent: "list[float]" = []      # the last 8 RR
    regular: "list[float]" = []     # the last 8 within RR_REGULAR
    rr_ref = 0.0                    # mean of the regular ones

    def thresholds() -> "tuple[float, float]":
        return npk_i + 0.25 * (spk_i - npk_i), npk_f + 0.25 * (spk_f - npk_f)

    def is_t_wave(i: int) -> bool:
        return bool(qrs) and pos[i] - pos[qrs[-1]] < t_win and slope[i] < 0.5 * slope[qrs[-1]]

    def accept(i: int, weight: float) -> None:
        nonlocal spk_i, spk_f, rr_ref
        spk_i += weight * (mwi_amp[i] - spk_i)
        spk_f += weight * (bp_amp[i] - spk_f)
        if qrs:
            rr = float(pos[i] - pos[qrs[-1]])
            recent.append(rr)
            del recent[:-8]
            if not rr_ref or RR_REGULAR[0] * rr_ref <= rr <= RR_REGULAR[1] * rr_ref:
                regular.append(rr)
                del regular[:-8]
                rr_ref = sum(regular) / len(regular)
            elif len(recent) == 8 and all(
                    not RR_REGULAR[0] * rr_ref <= r <= RR_REGULAR[1] * rr_ref for r in recent):
                # The rate changed for good: follow it.
                regular[:] = recent
                rr_ref = float(np.median(recent))
        qrs.append(i)

    last_noise = -1
    quiet_from, quiet_i = start, 0      # the last beat, or the last learning since
    i, n = 0, len(pos)
    while i < n:
        # ── Learn again: the thresholds were left too high ───────────────
        if qrs and pos[qrs[-1]] > quiet_from:
            quiet_from, quiet_i = float(pos[qrs[-1]]), qrs[-1] + 1
        if pos[i] - quiet_from > RELEARN_S * fs:
            lvl_i = _beat_level(mwi_amp, pos, quiet_from + 1.0, quiet_from + learning, fs)
            lvl_f = _beat_level(bp_amp, pos, quiet_from + 1.0, quiet_from + learning, fs)
            back = quiet_i
            quiet_from, quiet_i = float(pos[i]), i
            if floor < lvl_i < spk_i:
                spk_i, npk_i = lvl_i, 0.1 * lvl_i
                spk_f, npk_f = lvl_f, 0.1 * lvl_f
                i, last_noise = back, back - 1
                continue
        # ── Search-back: no beat for 1.66 × the mean RR ──────────────────
        if qrs and rr_ref and pos[i] - pos[qrs[-1]] > SEARCH_BACK_RATIO * rr_ref:
            t_i, t_f = thresholds()
            best = -1
            for j in range(max(qrs[-1] + 1, last_noise + 1), i):
                if (pos[j] - pos[qrs[-1]] >= min_rr and mwi_amp[j] > 0.5 * t_i
                        and bp_amp[j] > 0.5 * t_f and not is_t_wave(j)
                        and (best < 0 or mwi_amp[j] > mwi_amp[best])):
                    best = j
            if best >= 0:
                accept(best, 0.25)
                i = best + 1
                continue
            last_noise = i - 1
        t_i, t_f = thresholds()
        if qrs and pos[i] - pos[qrs[-1]] < min_rr:
            i += 1
            continue
        if mwi_amp[i] > t_i and bp_amp[i] > t_f and not is_t_wave(i):
            accept(i, 0.125)
        else:
            npk_i += 0.125 * (mwi_amp[i] - npk_i)
            npk_f += 0.125 * (bp_amp[i] - npk_f)
        i += 1
    return qrs


def detect_peaks_pan_tompkins(
    signal: np.ndarray,
    fs: float,
    min_rr_ms: float = MIN_RR_MS,
    integration_ms: float = INTEGRATION_MS,
    t_wave_ms: float = T_WAVE_MS,
    band_hz: "tuple[float, float]" = BAND_HZ,
) -> "tuple[np.ndarray, np.ndarray, float]":
    """R peaks of *signal* (R waves positive) by the mouse Pan-Tompkins.

    Returns (peaks, prominences, P10 of the prominences), as the other
    detectors do, so the Threshold slider means the same thing.
    """
    x = np.asarray(signal, dtype=float)
    empty = np.array([], dtype=int), np.array([]), 0.0
    if len(x) < max(10, int(0.2 * fs)) or not np.any(x != x[0]):
        return empty
    bp, deriv, mwi = integrated_signal(x, fs, band_hz, integration_ms)
    marks, _ = find_peaks(mwi, distance=max(1, int(round(min_rr_ms / 1000.0 * fs))))
    if len(marks) == 0:
        return empty

    # The QRS of a mark is within half an integration window of it.
    half = max(1, int(round(integration_ms / 2000.0 * fs)))
    at = np.array([max(0, m - half) + int(np.argmax(bp[max(0, m - half):m + half + 1]))
                   for m in marks])
    # Two marks can point at the same QRS: one candidate, the higher mark.
    pos, inv = np.unique(at, return_inverse=True)
    amp = np.zeros(len(pos))
    np.maximum.at(amp, inv, mwi[marks])
    q = max(1, int(round(0.005 * fs)))
    slope = np.array([np.max(np.abs(deriv[max(0, p - q):p + q + 1])) for p in pos])

    qrs = _qrs_marks(np.maximum(bp[pos], 0.0), slope, amp, pos, fs, min_rr_ms, t_wave_ms)
    if not qrs:
        return empty

    # ── The R peak on the trace itself ────────────────────────────────────
    pre, post = (max(1, int(round(ms / 1000.0 * fs))) for ms in SNAP_MS)
    peaks = np.unique([max(0, p - pre) + int(np.argmax(x[max(0, p - pre):p + post + 1]))
                       for p in pos[qrs]]).astype(int)
    proms = _topographic_prominences(x, peaks, fs)
    log.info("detect_peaks_pan_tompkins: %d R-peaks  fs=%.0f Hz", len(peaks), fs)
    return peaks, proms, float(np.percentile(proms, 10))
