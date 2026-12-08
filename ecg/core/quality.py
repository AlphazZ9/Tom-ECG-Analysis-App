"""The signal quality score shown in the Signal quality panel and exported as
"Signal quality" (P1-2 of the 2026 audit, docs/audit/PHASE3_CONCEPTION.md).

The score it replaces multiplied the mean beat correlation by the number of
beats found over the number expected at 500 bpm: any other heart rate lowered
it (a clean 324 bpm recording read 64, "fair"), and before Analyze it used
1 - CV of RR, which reads a physiological sinus arrhythmia as noise.

Now, on the trace of duration D with noisy regions (marked by hand, or the
gaps of missing samples) of total length N:

* M, morphology: median Pearson r of the beats with the beat template,
  clipped to [0, 1] (``sample_beat_corr``: at most 300 beats spread over the
  trace, outside the noisy regions, so it is the same before and after
  Analyze and cheap enough for every threshold change).
* K, completeness: 1 - T_missed / (D - N). T_missed = sum of (RR - m) over the
  RR longer than 1.6 m, m being the running median of 15 RR -- the time
  where beats are missing. RR overlapping a noisy region are left out.
* E, extras: the fraction of RR shorter than 0.5 m (peaks that are not beats).

score = round(100 x M x K x (1 - E)), independent of the heart rate.
Coverage C = (D - N) / D, the analysable part, is shown beside it, not in it:
an excellent trace with a noisy region marked stays "good", and the user sees
separately how much was left out. The score is a displayed indicator only:
no other result depends on it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

import numpy as np
from scipy.ndimage import median_filter

from ecg.core.analysis import _scored_beats, _two_pass_template
from ecg.core.models import MouseECG

MAX_SAMPLED_BEATS = 300
RUNNING_MEDIAN_RR = 15
MISSED_RR_FACTOR = 1.6
EXTRA_RR_FACTOR = 0.5
MIN_RR = 5                   # fewer intervals than this: no score

# Words of the score (Signal quality panel). See the calibration table in
# docs/METHODS.md, "Signal quality score".
GOOD_FROM = 80
FAIR_FROM = 50


@dataclass(frozen=True)
class Quality:
    """The score and its parts (all in [0, 1] but the score, 0-100)."""
    score: int
    morphology: float
    completeness: float
    extras: float
    coverage: float
    n_beats_scored: int
    n_rr: int

    @property
    def word(self) -> str:
        return quality_word(self.score)


def quality_word(score: Optional[int]) -> str:
    if score is None:
        return ""
    return "good" if score >= GOOD_FROM else ("fair" if score >= FAIR_FROM else "poor")


def _regions(regions: "Optional[Iterable[Mapping[str, Any]]]", duration_s: float
             ) -> "list[tuple[float, float]]":
    """The noisy regions as merged (start, end) in s, clipped to the trace."""
    spans = []
    for r in regions or ():
        try:
            a, b = float(r["t_start"]), float(r["t_end"])
        except (KeyError, TypeError, ValueError):
            continue
        a, b = max(a, 0.0), min(b, duration_s)
        if np.isfinite(a) and np.isfinite(b) and b > a:
            spans.append((a, b))
    spans.sort()
    merged: "list[list[float]]" = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _in_regions(t: np.ndarray, spans: "list[tuple[float, float]]") -> np.ndarray:
    hit = np.zeros(len(t), dtype=bool)
    for a, b in spans:
        hit |= (t >= a) & (t <= b)
    return hit


def sample_beat_corr(cleaned: np.ndarray, peaks: np.ndarray, fs: float,
                     rr_min_ms: float = MouseECG.RR_MIN_MS,
                     rr_max_ms: float = MouseECG.RR_MAX_MS,
                     noise_regions: "Optional[Iterable[Mapping[str, Any]]]" = None,
                     max_beats: int = MAX_SAMPLED_BEATS) -> np.ndarray:
    """Correlation with the beat template of at most *max_beats* beats spread
    evenly over the trace, outside the noisy regions -- the same beat window
    and two-pass template as compute_beat_correlation, on a sample."""
    peaks = np.sort(np.asarray(peaks, dtype=np.int64).ravel())
    if len(peaks) < 3 or cleaned is None or not (fs and fs > 0):
        return np.array([], dtype=float)
    half_win, valid = _scored_beats(len(cleaned), peaks, fs, rr_min_ms, rr_max_ms)
    spans = _regions(noise_regions, len(cleaned) / fs)
    if spans:
        valid = valid[~_in_regions(valid / fs, spans)]
    if len(valid) < 3:
        return np.array([], dtype=float)
    take = np.unique(np.linspace(0, len(valid) - 1, min(max_beats, len(valid))).round()
                     .astype(np.int64))
    matrix = np.asarray(cleaned, dtype=float)[valid[take][:, None]
                                              + np.arange(-half_win, half_win)]
    _, _, corr = _two_pass_template(matrix)
    return np.asarray(corr, dtype=float)


def signal_quality(peaks: np.ndarray, fs: float, n_samples: int,
                   beat_corr: "Optional[np.ndarray]",
                   noise_regions: "Optional[Iterable[Mapping[str, Any]]]" = None
                   ) -> "Optional[Quality]":
    """The score of *peaks* (samples) on a trace of *n_samples*; None when
    there is too little to judge (fewer than MIN_RR intervals outside the
    noisy regions, no beat scored, or no analysable time)."""
    if not (fs and fs > 0) or n_samples <= 0 or beat_corr is None:
        return None
    corr = np.asarray(beat_corr, dtype=float)
    corr = corr[np.isfinite(corr)]
    if len(corr) == 0:
        return None
    duration = n_samples / fs
    spans = _regions(noise_regions, duration)
    noisy = sum(b - a for a, b in spans)
    clean = duration - noisy
    if clean <= 0:
        return None
    t = np.sort(np.asarray(peaks, dtype=float).ravel()) / fs
    rr = np.diff(t)
    keep = rr > 0
    for a, b in spans:                                  # RR overlapping a region
        keep &= ~((t[1:] > a) & (t[:-1] < b))
    rr = rr[keep]
    if len(rr) < MIN_RR:
        return None
    m = median_filter(rr, size=min(RUNNING_MEDIAN_RR, len(rr)), mode="nearest")
    long_ = rr > MISSED_RR_FACTOR * m
    missed = float(np.sum(rr[long_] - m[long_]))
    k = float(np.clip(1.0 - missed / clean, 0.0, 1.0))
    e = float(np.mean(rr < EXTRA_RR_FACTOR * m))
    mo = float(np.mean(np.clip(corr, 0.0, 1.0)))
    return Quality(score=int(round(100.0 * mo * k * max(0.0, 1.0 - 2.0 * e))), morphology=mo,
                   completeness=k, extras=e, coverage=clean / duration,
                   n_beats_scored=len(corr), n_rr=len(rr))
