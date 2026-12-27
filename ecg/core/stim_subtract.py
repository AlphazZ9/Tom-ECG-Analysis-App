"""Subtraction of the stimulation pulses from the trace, before detection.

During electrical stimulation each pulse adds a spike of about 1 ms to the
ECG. Taller than the R waves, the spikes are what the detectors follow, and
the beats themselves are missed; dropping the peaks on a pulse afterwards
(ecg.core.stim_artifacts) does not bring those beats back.

The spike is close to the sampling step, so it is sampled at another point of
its course at each pulse: its height, even its sign, change from one pulse to
the next, and one mean spike does not fit them. Two shapes do (the first two
principal components of the pulses that fall between beats). They are fitted to
each pulse together with the median beat, at whatever delay fits best: a pulse
on a QRS is then told from it, and only the pulse's part is subtracted.

The file says when each pulse was sent (Spike2 event channels). Samples more
than SPIKE_MS away from a pulse are never changed.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ecg.core.detection import apply_threshold, fix_polarity
from ecg.core.filtering import normalize
from ecg.core.models import MouseECG

SPIKE_MS = (-2.0, 4.0)      # the samples a pulse changes, from its time
LEARN_MS = (-6.0, 10.0)     # around a pulse, where its shape is learnt
FIT_MS = (-14.0, 18.0)      # around a pulse, where shape and beat are fitted
BEAT_HALF_MS = 12.0         # each side of the R, the median beat
REFERENCE_S = 60.0          # of trace the median beat is taken from
CLEAR_MS = 100.0            # between that trace and the nearest pulse
MIN_BEATS = 10
MIN_PULSES = 20             # to learn their shape from
MIN_FS = 500.0              # below, a pulse is a single sample
CALM_PERCENT = 60.0         # pulses kept to learn from: the least disturbed
BEAT_SCALE = (0.5, 1.6)     # height of a beat under a pulse / the median beat
MIN_BEAT_GAIN = 0.5         # a beat is there if it halves what is left over
TALL_PERCENT = 95.0         # a spike is caught at its height once in a while:
MIN_SPIKE = 2.2             # the tall ones / what is left beside a calm pulse.
                            # On 12 recordings: 0.5–2.1 at times without a
                            # pulse, 2.5–18 with, and 1.8 in one whose pulses
                            # hardly show (nothing gained by subtracting them)


class StimSubtraction(NamedTuple):
    """*signal*: the trace without its pulses (the one given when nothing was
    subtracted); *n_done* of the *n_pulses* in the trace; *reason* why not
    when none was."""
    signal: np.ndarray
    n_done: int
    n_pulses: int
    reason: str = ""


def _offsets(lo_ms: float, hi_ms: float, fs: float) -> np.ndarray:
    return np.arange(round(lo_ms * fs / 1000.0), round(hi_ms * fs / 1000.0) + 1)


def _median_beat(x: np.ndarray, fs: float, k: np.ndarray, min_rr_ms: float) -> "np.ndarray | None":
    """The median beat of the REFERENCE_S before the first pulse of *k*, or
    after the last when they hold too few beats. Taken on the upward and on
    the downward wave, whichever lines the beats up better (the taller
    median): it does not depend on Invert signal."""
    span, clear = int(REFERENCE_S * fs), round(CLEAR_MS * fs / 1000.0)
    z = _offsets(-BEAT_HALF_MS, BEAT_HALF_MS, fs)
    for lo, hi in ((k[0] - span, k[0] - clear), (k[-1] + clear, k[-1] + span)):
        part = x[max(0, lo):max(0, hi)]
        if len(part) < fs or np.ptp(part) == 0:
            continue
        found = []
        for down in (False, True):
            sig, _inv, cands, proms = fix_polarity(normalize(part), fs, min_rr_ms,
                                                   force_polarity=down)
            beats = np.asarray(apply_threshold(sig, cands, proms, 0.5, fs=fs)[0], dtype=np.int64)
            beats = beats[(beats + z[0] >= 0) & (beats + z[-1] < len(part))]
            if len(beats) >= MIN_BEATS:
                found.append(np.median(part[beats[:, None] + z], axis=0))
        if found:
            beat = max(found, key=np.ptp)
            edge = np.abs(z) * 1000.0 / fs >= BEAT_HALF_MS - 1.0
            return beat - np.median(beat[edge])
    return None


def subtract_stim_pulses(x: np.ndarray, fs: float, pulses_s: np.ndarray,
                         min_rr_ms: float = MouseECG.MIN_RR_MS) -> StimSubtraction:
    """*x* (raw trace, any unit) without the pulses sent at *pulses_s* (s)."""
    x = np.asarray(x, dtype=np.float64)
    k = np.round(np.asarray(pulses_s, dtype=np.float64) * fs).astype(np.int64)
    k = np.sort(k[(k >= 0) & (k < len(x))])
    # The same pulse written on two channels, a fraction of a ms apart.
    k = k[np.diff(k, prepend=-len(x)) > fs / 1000.0]
    n = len(k)

    def nothing(reason: str) -> StimSubtraction:
        return StimSubtraction(x, 0, n, reason)

    if not n:
        return nothing("no stimulation pulse")
    if fs < MIN_FS:
        return nothing(f"sampling rate under {MIN_FS:g} Hz")
    if n < MIN_PULSES:
        return nothing(f"fewer than {MIN_PULSES} pulses")
    fit = _offsets(*FIT_MS, fs)
    # Another pulse inside the fitted stretch would be taken for a beat.
    apart = np.diff(k, prepend=k[0] - len(x), append=k[-1] + len(x))
    free = (apart[:-1] >= fit[-1]) & (apart[1:] >= fit[-1])
    use = k[free & (k + fit[0] >= 0) & (k + fit[-1] < len(x))]
    if len(use) < MIN_PULSES:
        return nothing(f"pulses less than {FIT_MS[1]:g} ms apart")
    beat = _median_beat(x, fs, k, min_rr_ms)
    if beat is None:
        return nothing(f"fewer than {MIN_BEATS} beats before and after the stimulation")

    # The shapes, from the pulses no beat disturbs.
    learn = _offsets(*LEARN_MS, fs)
    around = x[use[:, None] + learn]
    around = around - np.median(around, axis=1, keepdims=True)
    ms = learn * 1000.0 / fs
    spike = (ms >= SPIKE_MS[0]) & (ms < SPIKE_MS[1])
    beside = np.abs(around[:, ~spike]).max(axis=1)
    limit = np.percentile(beside, CALM_PERCENT)
    calm = beside <= limit
    if limit > 0.5 * np.ptp(beat):
        return nothing("a beat falls on most pulses")
    height = np.abs(around[calm][:, spike]).max(axis=1)
    if np.percentile(height, TALL_PERCENT) < MIN_SPIKE * limit:
        return nothing("the pulses leave no spike on the trace")
    shapes = np.linalg.svd(around[calm], full_matrices=False)[2][:2]
    p = np.zeros((2, len(fit)))
    in_spike = (fit >= round(SPIKE_MS[0] * fs / 1000.0)) & (fit <= round(SPIKE_MS[1] * fs / 1000.0))
    p[:, in_spike] = shapes[:, np.isin(learn, fit[in_spike])]

    # Each pulse: shapes + level, then with the beat at each delay.
    trace = x[use[:, None] + fit]
    level = np.ones(len(fit))
    z = _offsets(-BEAT_HALF_MS, BEAT_HALF_MS, fs)

    def fitted(columns: "list[np.ndarray]") -> "tuple[np.ndarray, np.ndarray]":
        m = np.column_stack(columns)
        c = trace @ np.linalg.pinv(m).T
        return c, ((trace - c @ m.T) ** 2).sum(axis=1)

    alone, left_alone = fitted([*p, level])
    best, left = np.zeros((len(use), 2)), np.full(len(use), np.inf)
    for d in range(fit[0], fit[-1] + 1, max(1, round(fs / 2000.0))):
        c, rest = fitted([*p, level, np.interp(fit, z + d, beat, left=0.0, right=0.0)])
        better = (c[:, 3] > BEAT_SCALE[0]) & (c[:, 3] < BEAT_SCALE[1]) & (rest < left)
        best[better], left[better] = c[better, :2], rest[better]
    weight = np.where((left < MIN_BEAT_GAIN * left_alone)[:, None], best, alone[:, :2])
    out = x.copy()
    np.subtract.at(out, use[:, None] + fit[in_spike], weight @ p[:, in_spike])
    return StimSubtraction(out, len(use), n)


def stim_subtraction_text(done: StimSubtraction) -> str:
    """What was done, for the Filters row of the reports; "" without a pulse
    in the trace."""
    if not done.n_pulses:
        return ""
    if not done.n_done:
        return f"stimulation pulses: not subtracted ({done.reason})"
    return (f"stimulation pulses: {done.n_done} of {done.n_pulses} subtracted before "
            f"detection ({SPIKE_MS[0]:g} to +{SPIKE_MS[1]:g} ms around each)")
