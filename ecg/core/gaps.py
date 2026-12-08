"""Missing samples (NaN / ±inf) in a recording: found at load, bridged only
so the filters and the detectors can run, and turned into noisy regions so
that no result rests on the bridge.

A file with a dropout (logger pause, a lost packet, a channel exported with
NaN) used to make the whole normalised trace NaN: no peak, and a green
"0 peaks" status. Now:

* ``repair_gaps`` returns the trace with each run of non-finite samples
  replaced by a straight line between its finite neighbours (the edge value
  at either end) and the runs found -- [i0, i1) sample indices;
* ``drop_in_gaps`` removes the R-peak candidates inside a gap or within
  GAP_MARGIN_S of it (the bridge has no beat; a filter edge next to it may
  look like one);
* ``gap_noise_regions`` gives the noisy regions ({t_start, t_end, note,
  auto}) that cover each gap plus the margin: every RR interval overlapping
  one is left out of HR / HRV (analysis.noise_breaks), the breathing search
  skips them. A user may still delete one; ``merge_gap_regions`` replaces
  only the automatic ones when the trace is reloaded or re-cropped.

Times are seconds from the start of the (cropped) trace, the base of every
noisy region.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

import numpy as np

GAP_MARGIN_S = 0.05
GAP_NOTE = "Missing samples"


def find_gaps(x: np.ndarray) -> np.ndarray:
    """Runs of non-finite samples as an (n, 2) int64 array of [i0, i1)."""
    bad = ~np.isfinite(np.asarray(x, dtype=np.float64))
    if not bad.any():
        return np.zeros((0, 2), dtype=np.int64)
    d = np.diff(np.concatenate(([0], bad.view(np.int8), [0])))
    return np.column_stack((np.flatnonzero(d == 1), np.flatnonzero(d == -1))).astype(np.int64)


def repair_gaps(x: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """(*x* with every gap bridged linearly, the gaps). *x* is returned as
    float64 and unchanged (same values) when it has no gap. Raises
    ValueError when no sample is finite."""
    x = np.asarray(x, dtype=np.float64)
    gaps = find_gaps(x)
    if len(gaps) == 0:
        return x, gaps
    good = np.isfinite(x)
    if not good.any():
        raise ValueError("The signal has no valid sample (every value is NaN or infinite) — "
                         "wrong channel or a damaged file.")
    idx = np.arange(len(x))
    out = x.copy()
    out[~good] = np.interp(idx[~good], idx[good], x[good])
    return out, gaps


def missing_seconds(gaps: np.ndarray, fs: float) -> float:
    return float(np.sum(gaps[:, 1] - gaps[:, 0]) / fs) if len(gaps) and fs else 0.0


def gaps_text(gaps: "Optional[np.ndarray]", fs: float) -> str:
    """'2 gaps of missing samples (1.25 s)' -- '' without a gap."""
    if gaps is None or len(gaps) == 0:
        return ""
    n = len(gaps)
    return f"{n} gap{'s' if n > 1 else ''} of missing samples ({missing_seconds(gaps, fs):.3g} s)"


def drop_in_gaps(peaks: np.ndarray, gaps: "Optional[np.ndarray]", fs: float,
                 margin_s: float = GAP_MARGIN_S) -> np.ndarray:
    """Bool mask over *peaks* (sample indices): True where the peak is kept,
    i.e. outside every gap widened by *margin_s* on both sides."""
    p = np.asarray(peaks, dtype=np.int64).ravel()
    keep = np.ones(len(p), dtype=bool)
    if gaps is None or len(gaps) == 0 or len(p) == 0:
        return keep
    m = int(round(margin_s * fs))
    for i0, i1 in np.asarray(gaps, dtype=np.int64):
        keep &= ~((p >= i0 - m) & (p < i1 + m))
    return keep


def gap_noise_regions(gaps: "Optional[np.ndarray]", fs: float, n_samples: int,
                      margin_s: float = GAP_MARGIN_S) -> "list[dict]":
    """One automatic noisy region per gap, widened by *margin_s* and clipped
    to the trace; overlapping ones merged."""
    if gaps is None or len(gaps) == 0 or not fs:
        return []
    end = n_samples / float(fs)
    spans: "list[list[float]]" = []
    for i0, i1 in np.asarray(gaps, dtype=np.int64):
        a, b = max(0.0, i0 / fs - margin_s), min(end, i1 / fs + margin_s)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    return [{"t_start": round(a, 4), "t_end": round(b, 4), "note": GAP_NOTE, "auto": True}
            for a, b in spans]


def merge_gap_regions(regions: "Iterable[Mapping[str, Any]]",
                      auto: "Iterable[Mapping[str, Any]]") -> "list[dict]":
    """The noisy regions marked by hand, plus *auto* (the current gaps'),
    sorted by start: the automatic regions of an earlier load are dropped."""
    kept = [dict(r) for r in regions if not r.get("auto")]
    return sorted(kept + [dict(r) for r in auto], key=lambda r: float(r["t_start"]))
