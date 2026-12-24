"""Stimulation artifacts taken for R peaks (reliability audit, 2026-12-24).

During electrical stimulation each pulse leaves a spike on the ECG that can
be as tall as an R wave, and the detectors count some of them: the heart rate
under stimulation reads too high. The file says when each pulse was sent
(Spike2 event channels), which is what tells such a peak from a heart beat: a
premature beat has another shape too, but does not fall on a pulse.

A peak is an artifact when it is within PULSE_TOL_MS of a pulse AND its
surroundings do not look like the median beat (Pearson correlation under
MIN_CORR, the pulse's own spike left out). A real beat that a pulse falls on
keeps its QRS around the spike, and stays.

On the raw trace only. The filters spread each spike over some 20 ms: the
beats next to a pulse no longer look like the median one, and real ones were
removed (measured on six recordings), so nothing is removed with Filtering on.
"""
from __future__ import annotations

import re
from typing import Mapping, Optional, Sequence

import numpy as np

PULSE_TOL_MS = 1.5
MIN_CORR = 0.7
WINDOW_MS = 12.0        # each side of the peak
SPIKE_MS = 2.0          # each side, left out: the pulse's own spike
MIN_BEATS = 10          # beats away from the pulses the median beat needs

# "STIM SUB", "Stim", "stimulus 2"... : a word starting with "stim".
_STIM_NAME = re.compile(r"(?<![a-z])stim", re.IGNORECASE)


def stim_pulses(markers: "Optional[Mapping[str, Sequence[float]]]") -> np.ndarray:
    """Times (s, sorted) of the pulses of every stimulation channel of
    *markers* ({channel: [times]}, loaders.read_spike2_markers)."""
    times = [np.asarray(t, dtype=np.float64) for name, t in (markers or {}).items()
             if _STIM_NAME.search(name) and len(t)]
    return np.unique(np.concatenate(times)) if times else np.zeros(0)


def _distance_s(peaks_s: np.ndarray, pulses_s: np.ndarray) -> np.ndarray:
    """Time from each peak to its nearest pulse."""
    i = np.searchsorted(pulses_s, peaks_s)
    before = np.abs(peaks_s - pulses_s[np.clip(i - 1, 0, len(pulses_s) - 1)])
    after = np.abs(pulses_s[np.clip(i, 0, len(pulses_s) - 1)] - peaks_s)
    return np.minimum(before, after)


def stim_artifact_mask(peaks: np.ndarray, beats: np.ndarray, signal: np.ndarray,
                       fs: float, pulses_s: np.ndarray) -> np.ndarray:
    """True for the *peaks* that are stimulation artifacts. *beats*: the peaks
    accepted as beats, whose median (away from the pulses) is the shape
    compared with. Nothing is flagged without pulses, or without MIN_BEATS
    beats away from them."""
    peaks = np.asarray(peaks, dtype=np.int64)
    beats = np.asarray(beats, dtype=np.int64)
    out = np.zeros(len(peaks), dtype=bool)
    if not len(pulses_s) or not len(peaks):
        return out
    half = max(2, int(round(WINDOW_MS / 1000.0 * fs)))
    offsets = np.arange(-half, half + 1)
    offsets = offsets[np.abs(offsets) > max(1, int(round(SPIKE_MS / 1000.0 * fs)))]

    def inside(p: np.ndarray) -> np.ndarray:
        return (p >= half) & (p < len(signal) - half)

    on_pulse = np.flatnonzero(inside(peaks)
                              & (_distance_s(peaks / fs, pulses_s) <= PULSE_TOL_MS / 1000.0))
    clear = beats[inside(beats)]
    clear = clear[_distance_s(clear / fs, pulses_s) > 2 * WINDOW_MS / 1000.0]
    if not len(on_pulse) or len(clear) < MIN_BEATS:
        return out
    beat = np.median(signal[clear[:, None] + offsets], axis=0)
    beat = beat - beat.mean()
    around = signal[peaks[on_pulse][:, None] + offsets]
    around = around - around.mean(axis=1, keepdims=True)
    norm = np.sqrt((around ** 2).sum(axis=1) * (beat ** 2).sum())
    # A flat surrounding (norm 0) has no beat in it.
    corr = np.divide(around @ beat, norm, out=np.zeros(len(on_pulse)), where=norm > 0)
    out[on_pulse] = corr < MIN_CORR
    return out


def stim_artifacts_text(n_removed: int, n_pulses: int, filtered: bool = False) -> str:
    """What the option did, for the Filters row of the reports."""
    if filtered:
        return "stimulation artifacts: not removed (Filtering on)"
    if not n_pulses:
        return "stimulation artifacts: none removed (no stimulation pulse in the file)"
    return (f"stimulation artifacts: {n_removed} peak{'s' if n_removed != 1 else ''} removed "
            f"(within {PULSE_TOL_MS:g} ms of a stimulation pulse, correlation with the "
            f"median beat < {MIN_CORR:g})")
