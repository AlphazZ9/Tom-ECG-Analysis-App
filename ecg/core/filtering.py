"""
ecg.core.filtering
──────────────────
Signal-processing helpers: bandpass, notch, normalise, display downsampling.
No UI imports — pure NumPy / SciPy.
"""
from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch

from ecg.core.models import MouseECG

log = logging.getLogger("ecg")


# ════════════════════════════════════════════════════════════
#  FILTERS
# ════════════════════════════════════════════════════════════

def bandpass_band(lo: float, hi: float, fs: float) -> "Optional[tuple[float, float]]":
    """The (low, high) cut-offs in Hz ``bandpass`` actually applies at *fs*:
    each normalised cut-off is clipped to [0.01, 0.99] × Nyquist. None when
    the clipped band is degenerate (the filter is then skipped)."""
    nyq = fs / 2
    lo_norm = max(0.01, min(lo / nyq, 0.99))
    hi_norm = max(0.01, min(hi / nyq, 0.99))
    if lo_norm >= hi_norm:
        return None
    return lo_norm * nyq, hi_norm * nyq


def bandpass(
    signal: np.ndarray,
    fs: float,
    lo: float = MouseECG.BP_LO_HZ,
    hi: float = MouseECG.BP_HI_HZ,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter.

    Returns the signal unchanged if the passband is degenerate.
    """
    nyq = fs / 2
    band = bandpass_band(lo, hi, fs)
    if band is None:
        log.warning("bandpass: degenerate passband [%.4f, %.4f] — skipped",
                    max(0.01, min(lo / nyq, 0.99)), max(0.01, min(hi / nyq, 0.99)))
        return signal
    b, a = butter(3, [band[0] / nyq, band[1] / nyq], btype="band")  # type: ignore[misc]
    return filtfilt(b, a, signal)


def filter_description(params: "Optional[dict]", fs: "Optional[float]" = None,
                       failed: "Sequence[str]" = ()) -> str:
    """What the preview pipeline (SignalController.compute_preview_bundle)
    applies for *params* (FilterParams.to_dict() keys: no_filter, lp / hp
    = band-pass low / high cut-off in Hz, notch, clean_method) -- recorded
    with the detection so the reports state the filters the peaks and
    intervals were measured on, not the current widget values.

    With *fs* the band-pass is the one ``bandpass`` really applies: cut-offs
    clipped to [0.01, 0.99] × Nyquist are stated as clipped, and a
    degenerate band as skipped.

    *failed*: the steps that raised and were left out ("band-pass", "notch",
    "ecg_clean"), stated as not applied."""
    p = params or {}
    if p.get("no_filter", False):
        return "none (raw signal, z-score normalised)"
    try:
        lo = float(p.get("lp", MouseECG.BP_LO_HZ))
        hi = float(p.get("hp", MouseECG.BP_HI_HZ))
        band = bandpass_band(lo, hi, float(fs)) if fs else (lo, hi)
        if band is None:
            parts = [f"band-pass {lo:g}–{hi:g} Hz skipped (degenerate band "
                     f"at fs = {float(fs):g} Hz)"]  # type: ignore[arg-type]
        else:
            elo, ehi = band
            text = (f"Butterworth band-pass {elo:.4g}–{ehi:.4g} Hz "
                    f"(order 3, zero-phase)")
            if abs(elo - lo) > 1e-6 or abs(ehi - hi) > 1e-6:
                text += (f" — {lo:g}–{hi:g} Hz entered, clipped to "
                         f"[0.01, 0.99] × Nyquist at fs = {float(fs):g} Hz")  # type: ignore[arg-type]
            parts = [text]
    except (TypeError, ValueError, ZeroDivisionError):
        parts = ["Butterworth band-pass (order 3, zero-phase)"]
    if "band-pass" in failed:
        parts = ["band-pass not applied (failed)"]
    if p.get("notch", p.get("notch_filter", False)):
        parts.append("50 Hz notch " + ("not applied (failed)" if "notch" in failed else "(Q = 30)"))
    method = p.get("clean_method", "neurokit")
    if method != "none":
        parts.append(f"NeuroKit2 ecg_clean ({method})"
                     + (" not applied (failed)" if "ecg_clean" in failed else ""))
    return " + ".join(parts)


def recorded_filter_text(filter_text: "Optional[str]", no_filter_mode: bool) -> str:
    """The filters line of the reports: the recorded *filter_text*
    (filter_description at detection) or, when it was not recorded (e.g.
    a signal prepared before it was), what *no_filter_mode* still tells."""
    if filter_text:
        return filter_text
    if no_filter_mode:
        return filter_description({"no_filter": True})
    return "band-pass + NeuroKit2 ecg_clean (cut-offs not recorded)"


def notch(signal: np.ndarray, fs: float, freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    """Zero-phase IIR notch filter (default: 50 Hz mains rejection).

    Raises
    ------
    ValueError
        If *freq* is not strictly within (0, fs/2).
    """
    nyq = fs / 2.0
    if not (0.0 < freq < nyq):
        raise ValueError(
            f"Notch frequency {freq:.1f} Hz must be in (0, {nyq:.1f}) Hz "
            f"for fs={fs:.0f} Hz. "
            "Check Signal › Sampling rate or disable the notch filter."
        )
    b, a = iirnotch(freq / nyq, q)
    return filtfilt(b, a, signal)


def normalize(signal: np.ndarray) -> np.ndarray:
    """Return zero-mean unit-variance signal. No-op if std ≈ 0."""
    std = signal.std()
    if std < 1e-10:
        log.warning("normalize: signal std ≈ 0 — returning unchanged")
        return signal
    return (signal - signal.mean()) / std



# The high-pass the waves are delineated on when the detection signal is
# filtered (baseline wander only): NeuroKit's ecg_clean adds a 20 ms moving
# average and Pan-Tompkins / Elgendi keep 5-20 Hz (PR 35 -> 24 ms on 15 -
# STIM OPTO DMX), and even a 500 Hz low-pass smooths the 1-sample notches of
# a fragmented mouse QRS (PR 35 -> 39 ms there). No low-pass.
DELINEATION_HIGHPASS_HZ: float = 0.5


def delineation_signal(
    raw: "Optional[np.ndarray]",
    filtered: np.ndarray,
    fs: float,
    no_filter_mode: bool,
    rpeaks: "Optional[np.ndarray]" = None,
    notch_on: bool = False,
) -> "tuple[np.ndarray, str]":
    """(signal, description) the P / QRS / T landmarks are measured on.

    The detection signal itself when it is unfiltered (no-filter mode).
    Otherwise the raw signal high-passed at ``DELINEATION_HIGHPASS_HZ`` (plus the
    notch when the detection used one), normalised and given the polarity of
    the detection signal at its R peaks: the filters that help find R peaks
    reshape the waves around them. The detection signal when there is no raw
    signal of the same length."""
    if no_filter_mode or raw is None or len(raw) != len(filtered):
        return filtered, ("detection signal (unfiltered)" if no_filter_mode
                          else "detection signal (filtered)")
    sig = np.asarray(raw, dtype=float)
    sig = np.where(np.isfinite(sig), sig, 0.0)
    # Not ``bandpass``: it clips its low cut-off to 1 % of Nyquist (10 Hz at
    # 2 kHz), which reshapes the P and T waves.
    from scipy.signal import butter as _butter, sosfiltfilt
    lo = DELINEATION_HIGHPASS_HZ
    sig = sosfiltfilt(_butter(2, lo, btype="high", fs=fs, output="sos"), sig)
    desc = f"raw signal, high-pass {lo:g} Hz"
    if notch_on:
        try:
            sig = notch(sig, fs)
            desc += " + 50 Hz notch"
        except ValueError as exc:
            log.warning("delineation notch skipped: %s", exc)
    sig = normalize(sig)
    rp = np.asarray(rpeaks if rpeaks is not None else [], dtype=int)
    rp = rp[(rp >= 0) & (rp < len(sig))]
    if len(rp):
        same = np.sign(np.median(sig[rp])) == np.sign(np.median(filtered[rp]))
    else:
        same = float(np.dot(sig, filtered)) >= 0
    if not same:
        sig = -sig
    return sig, desc + " (not the detection filters)"


def delineation_scale(raw: "Optional[np.ndarray]", sig: np.ndarray,
                      rpeaks: "Optional[np.ndarray]" = None) -> float:
    """Factor from the normalised delineation signal *sig* back to the raw
    signal's units: the least-squares gain of the raw signal (high-passed
    as *sig* is, so baseline drift does not weigh) on *sig* around the R
    peaks, sign dropped. 1.0 when there is no raw signal of that length."""
    if raw is None or len(raw) != len(sig):
        return 1.0
    x = np.asarray(raw, dtype=float)
    x = np.where(np.isfinite(x), x, 0.0)
    rp = np.asarray(rpeaks if rpeaks is not None else [], dtype=int)
    if len(rp):
        h = 40                                   # samples around each R
        idx = (rp[:, None] + np.arange(-h, h + 1)[None, :]).ravel()
        idx = idx[(idx >= 0) & (idx < len(x))]
    else:
        idx = np.arange(len(x))
    a, b = x[idx] - np.mean(x[idx]), np.asarray(sig, dtype=float)[idx]
    b = b - np.mean(b)
    den = float(np.dot(b, b))
    return abs(float(np.dot(a, b)) / den) if den > 0 else 1.0


# ════════════════════════════════════════════════════════════
#  DISPLAY DOWNSAMPLING
# ════════════════════════════════════════════════════════════

def downsample_for_display(arr: np.ndarray, max_points: int = 6_000,
                            is_time: bool = False) -> np.ndarray:
    """Decimate *arr* to at most *max_points* preserving signal extrema.

    Each bucket produces 2 output points: the min-amplitude sample and the
    max-amplitude sample, emitted in chronological order.  This guarantees
    narrow spikes are never dropped and consecutive points are always in time
    order so matplotlib draws short vertical strokes instead of sawtooth lines.
    """
    n = len(arr)
    if n <= max_points:
        return arr
    bucket   = max(1, n // (max_points // 2))
    n_trim   = (n // bucket) * bucket
    reshaped = arr[:n_trim].reshape(-1, bucket)
    n_buckets = reshaped.shape[0]

    if is_time:
        left  = reshaped[:, 0]
        right = reshaped[:, bucket - 1]
        out   = np.empty(n_buckets * 2, dtype=arr.dtype)
        out[0::2] = left
        out[1::2] = right
    else:
        argmins = reshaped.argmin(axis=1)
        argmaxs = reshaped.argmax(axis=1)
        base    = np.arange(n_buckets) * bucket
        idx_min = base + argmins
        idx_max = base + argmaxs
        first   = np.where(idx_min <= idx_max, idx_min, idx_max)
        second  = np.where(idx_min <= idx_max, idx_max, idx_min)
        out     = np.empty(n_buckets * 2, dtype=arr.dtype)
        out[0::2] = arr[first]
        out[1::2] = arr[second]
    return out


def downsample_xy_for_display(
    x: np.ndarray,
    y: np.ndarray,
    max_points: int = 6_000,
) -> "tuple[np.ndarray, np.ndarray]":
    """Gap-preserving counterpart of ``downsample_for_display`` for an
    (x, y) line whose NaN entries are gaps -- e.g. a tachogram with its
    excluded RR intervals set to NaN so matplotlib breaks the line there.

    Each bucket emits its finite min and max at their own x (in x order),
    plus a NaN point before, between or after them wherever the bucket has a
    gap, so the drawn line still breaks at every gap. (downsample_for_display
    on y alone returns the NaN itself as the bucket's extreme and drops the
    bucket's values, and decimating x and y separately pairs extremes with
    the wrong x.) Inputs of at most *max_points* come back unchanged; the
    last, partial bucket is kept as is.
    """
    x = np.asarray(x, dtype=np.float64).flatten()
    y = np.asarray(y, dtype=np.float64).flatten()
    n = len(y)
    if n <= max_points or len(x) != n:
        return x, y
    bucket = max(1, n // max(1, max_points // 3))
    n_b    = n // bucket
    n_trim = n_b * bucket
    Y   = y[:n_trim].reshape(n_b, bucket)
    X   = x[:n_trim].reshape(n_b, bucket)
    gap = np.isnan(Y)
    i_min  = np.where(gap, np.inf, Y).argmin(axis=1)
    i_max  = np.where(gap, -np.inf, Y).argmax(axis=1)
    first  = np.minimum(i_min, i_max)
    second = np.maximum(i_min, i_max)
    rows   = np.arange(n_b)
    col    = np.arange(bucket)[None, :]
    before  = (gap & (col < first[:, None])).any(axis=1)
    between = (gap & (col > first[:, None]) & (col < second[:, None])).any(axis=1)
    after   = (gap & (col > second[:, None])).any(axis=1)
    x1, y1 = X[rows, first],  Y[rows, first]
    x2, y2 = X[rows, second], Y[rows, second]
    nan = np.full(n_b, np.nan)
    # Five slots per bucket: [gap?] first [gap?] second [gap?]
    xs = np.column_stack([x1, x1, x2, x2, x2])
    ys = np.column_stack([nan, y1, nan, y2, nan])
    keep = np.column_stack([before, np.ones(n_b, bool), between, second != first, after])
    x_out = np.concatenate([xs[keep], x[n_trim:]])
    y_out = np.concatenate([ys[keep], y[n_trim:]])
    return x_out, y_out


def break_line_at_gaps(
    x:        np.ndarray,
    y:        np.ndarray,
    max_step: float,
) -> "tuple[np.ndarray, np.ndarray]":
    """(x, y) with a NaN point inserted wherever two consecutive x values
    are more than *max_step* apart, so matplotlib breaks the line there
    instead of drawing a straight segment across the hole -- e.g. the
    rolling/epoch HRV timelines, whose skipped windows (too few valid RR
    intervals) leave no row. The inserted x is the midpoint of the gap.
    Unchanged when nothing is farther apart than *max_step*.
    """
    x = np.asarray(x, dtype=np.float64).flatten()
    y = np.asarray(y, dtype=np.float64).flatten()
    if len(x) < 2 or len(x) != len(y):
        return x, y
    gaps = np.flatnonzero(np.diff(x) > max_step)
    if len(gaps) == 0:
        return x, y
    x_mid = (x[gaps] + x[gaps + 1]) / 2.0
    return (np.insert(x, gaps + 1, x_mid),
            np.insert(y, gaps + 1, np.full(len(gaps), np.nan)))


def downsample_signal(
    signal: np.ndarray,
    fs_in: float,
    fs_out: float = 10_000.0,
) -> "tuple[np.ndarray, float]":
    """Downsample *signal* from *fs_in* to *fs_out* Hz using scipy decimate.

    Returns (resampled_signal, actual_fs_out).
    If fs_in <= fs_out, returns the signal unchanged.
    """
    from scipy.signal import decimate as _decimate
    if fs_in <= fs_out:
        return signal.copy(), fs_in
    factor = int(round(fs_in / fs_out))
    if factor < 2:
        return signal.copy(), fs_in
    # scipy.decimate applies anti-aliasing filter before decimation
    out = _decimate(signal, factor, ftype="fir", zero_phase=True)
    actual_fs = fs_in / factor
    log.info(
        "downsample_signal: %d Hz → %d Hz  (factor %d,  %d→%d samples)",
        int(fs_in), int(actual_fs), factor, len(signal), len(out),
    )
    return np.asarray(out, dtype=np.float64), actual_fs


def sg_filter(
    signal: np.ndarray,
    fs: float,
    window_ms: float = 20.0,
    polyorder: int = 3,
) -> np.ndarray:
    """Apply a zero-phase Savitzky–Golay smoothing filter.

    Parameters
    ----------
    window_ms  : Filter window length in milliseconds (default 20 ms ≈ 2 × QRS width).
    polyorder  : Polynomial order (default 3 gives good impulse preservation).
    """
    from scipy.signal import savgol_filter as _savgol
    if len(signal) < polyorder + 1:
        raise ValueError(
            f"sg_filter: signal has only {len(signal)} sample(s), "
            f"need at least {polyorder + 1} for polyorder={polyorder}"
        )
    window_samples = int(round(window_ms / 1000.0 * fs))
    if window_samples < polyorder + 1:
        window_samples = polyorder + 1
    # savgol_filter requires odd window length
    if window_samples % 2 == 0:
        window_samples += 1
    # Also requires window_length <= len(signal) -- shrink to fit rather than
    # let scipy raise an opaque ValueError deep in the call stack.
    if window_samples > len(signal):
        window_samples = len(signal) if len(signal) % 2 == 1 else len(signal) - 1
    log.debug("sg_filter: window=%d samples (%.1f ms at %d Hz)", window_samples, window_ms, int(fs))
    return np.asarray(
        _savgol(signal, window_length=window_samples, polyorder=polyorder,
               mode="interp"), dtype=np.float64)


def sg_derivative_signal(
    signal: np.ndarray,
    fs: float,
    window_ms: float = 20.0,
    polyorder: int = 3,
    deriv: int = 1,
) -> np.ndarray:
    """Compute the first derivative of *signal* via Savitzky–Golay differentiation.

    This is more noise-robust than a simple np.diff because the SG filter
    simultaneously smooths and differentiates in a single convolution.
    The output is the instantaneous slope (mV/s equivalent), which has a
    sharp positive peak aligned to the ascending R-wave upstroke.
    """
    from scipy.signal import savgol_filter as _savgol
    if len(signal) < polyorder + 1:
        raise ValueError(
            f"sg_derivative_signal: signal has only {len(signal)} sample(s), "
            f"need at least {polyorder + 1} for polyorder={polyorder}"
        )
    window_samples = int(round(window_ms / 1000.0 * fs))
    if window_samples < polyorder + 1:
        window_samples = polyorder + 1
    if window_samples % 2 == 0:
        window_samples += 1
    # Also requires window_length <= len(signal) -- shrink to fit rather than
    # let scipy raise an opaque ValueError deep in the call stack.
    if window_samples > len(signal):
        window_samples = len(signal) if len(signal) % 2 == 1 else len(signal) - 1
    return np.asarray(
        _savgol(
            signal,
            window_length=window_samples,
            polyorder=polyorder,
            deriv=deriv,
            delta=1.0 / fs,
            mode="interp",
        ), dtype=np.float64)
