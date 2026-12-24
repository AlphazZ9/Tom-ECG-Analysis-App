"""
ecg.core.peak_scoring
─────────────────────
How well a set of detected R-peaks matches reference peaks (peaks a person
corrected by hand, or the true beats of a synthetic recording).

Each reference peak is matched to at most one detected peak within a
tolerance (closest pairs first). From the matches:

    TP   reference peaks found          FN   reference peaks missed
    FP   detected peaks with no match
    Se   sensitivity  = TP / (TP + FN)  (share of the beats found)
    PPV  positive predictive value = TP / (TP + FP)  (share of the peaks
         marked that are real beats)
    F1   2·Se·PPV / (Se + PPV)

and the timing error of the matched pairs (detected − reference, ms).

Regions excluded from the reference (noisy regions, the edges of the
recording) are left out on both sides, so that beats a person did not mark
there count neither as missed nor as extra.

Pure numpy: used by tools/detection_benchmark.py and the CI test of the
detectors on synthetic recordings (tests/core/test_detection_benchmark.py).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

# Shorter than the R-to-J distance of a mouse beat (about 7 ms): a J wave taken
# for the R is an error. At the wide tolerance it is not: a detector right at
# 10 ms but not at 5 ms marks another wave.
DEFAULT_TOLERANCE_MS = 5.0
WIDE_TOLERANCE_MS = 10.0
# Peaks this close to the start or end are not scored: filters and the
# candidate search treat the edges differently, and a half-beat at the edge
# is a matter of convention, not of detection quality.
DEFAULT_EDGE_S = 0.25


@dataclass
class PeakScore:
    n_ref: int
    n_det: int
    tp: int
    fn: int
    fp: int
    se: float                 # NaN without reference peaks
    ppv: float                # NaN without detected peaks
    f1: float
    err_mean_ms: float        # signed: detected − reference
    err_median_abs_ms: float
    err_p95_abs_ms: float

    def as_dict(self) -> dict:
        return asdict(self)


def match_peaks(
    ref: np.ndarray, det: np.ndarray, tol_samples: float,
) -> "tuple[np.ndarray, np.ndarray]":
    """Indices (into *ref* and *det*, both sorted) of the matched pairs: one
    to one, |det − ref| ≤ *tol_samples*, closest pairs first."""
    ref = np.asarray(ref, dtype=np.int64)
    det = np.asarray(det, dtype=np.int64)
    if len(ref) == 0 or len(det) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    # Candidate pairs: each detected peak with its neighbours on either side
    # in the reference (the closest one is always among them).
    pos = np.searchsorted(ref, det)
    cand_r: "list[np.ndarray]" = []
    cand_d: "list[np.ndarray]" = []
    d_idx = np.arange(len(det))
    for shift in (-1, 0):
        r = pos + shift
        ok = (r >= 0) & (r < len(ref))
        cand_r.append(r[ok])
        cand_d.append(d_idx[ok])
    r_all = np.concatenate(cand_r)
    d_all = np.concatenate(cand_d)
    dist = np.abs(det[d_all] - ref[r_all])
    keep = dist <= tol_samples
    r_all, d_all, dist = r_all[keep], d_all[keep], dist[keep]
    order = np.lexsort((d_all, dist))          # closest first, stable
    used_r = np.zeros(len(ref), dtype=bool)
    used_d = np.zeros(len(det), dtype=bool)
    out_r: "list[int]" = []
    out_d: "list[int]" = []
    for k in order:
        r, d = int(r_all[k]), int(d_all[k])
        if used_r[r] or used_d[d]:
            continue
        used_r[r] = used_d[d] = True
        out_r.append(r)
        out_d.append(d)
    pairs = np.argsort(out_r, kind="stable")
    return (np.asarray(out_r, dtype=np.int64)[pairs],
            np.asarray(out_d, dtype=np.int64)[pairs])


def _scored_mask(
    peaks: np.ndarray, n_samples: Optional[int], edge: int,
    excluded: "Sequence[tuple[int, int]]",
) -> np.ndarray:
    keep = np.ones(len(peaks), dtype=bool)
    if edge > 0:
        keep &= peaks >= edge
        if n_samples is not None:
            keep &= peaks < n_samples - edge
    for a, b in excluded:
        keep &= ~((peaks >= a) & (peaks <= b))
    return keep


def score_peaks(
    ref: "Iterable[int]", det: "Iterable[int]", fs: float,
    tol_ms: float = DEFAULT_TOLERANCE_MS,
    n_samples: Optional[int] = None,
    edge_s: float = DEFAULT_EDGE_S,
    excluded: "Sequence[tuple[int, int]]" = (),
) -> PeakScore:
    """Score detected peaks *det* against reference peaks *ref* (sample
    indices at *fs*). *excluded*: (start, end) sample ranges left out on both
    sides; *n_samples*: the recording's length, for the end edge."""
    ref_a = np.unique(np.asarray(list(ref), dtype=np.int64))
    det_a = np.unique(np.asarray(list(det), dtype=np.int64))
    edge = int(round(edge_s * fs))
    tol = tol_ms * fs / 1000.0
    # A detected peak just outside an excluded region can still match a
    # reference peak just inside it: match first, then drop the pairs and
    # peaks outside the scored zone together.
    r_idx, d_idx = match_peaks(ref_a, det_a, tol)
    ref_in = _scored_mask(ref_a, n_samples, edge, excluded)
    det_in = _scored_mask(det_a, n_samples, edge, excluded)
    pair_in = ref_in[r_idx] | det_in[d_idx]
    r_idx, d_idx = r_idx[pair_in], d_idx[pair_in]
    matched_r = np.zeros(len(ref_a), dtype=bool)
    matched_r[r_idx] = True
    matched_d = np.zeros(len(det_a), dtype=bool)
    matched_d[d_idx] = True
    tp = int(len(r_idx))
    fn = int(np.sum(ref_in & ~matched_r))
    fp = int(np.sum(det_in & ~matched_d))
    n_ref = tp + fn
    n_det = tp + fp
    se = tp / n_ref if n_ref else float("nan")
    ppv = tp / n_det if n_det else float("nan")
    f1 = (2 * se * ppv / (se + ppv)) if n_ref and n_det and (se + ppv) > 0 else float("nan")
    err = (det_a[d_idx] - ref_a[r_idx]) * 1000.0 / fs
    if len(err):
        e_mean = float(np.mean(err))
        e_med = float(np.median(np.abs(err)))
        e_p95 = float(np.percentile(np.abs(err), 95))
    else:
        e_mean = e_med = e_p95 = float("nan")
    return PeakScore(n_ref, n_det, tp, fn, fp, se, ppv, f1, e_mean, e_med, e_p95)


def pool_scores(scores: "Sequence[PeakScore]") -> Optional[PeakScore]:
    """All recordings together: counts summed, Se / PPV / F1 from the sums
    (each beat weighs the same). Timing errors: means of the recordings'
    values, weighted by their matches. None for an empty list."""
    if not scores:
        return None
    tp = sum(s.tp for s in scores)
    fn = sum(s.fn for s in scores)
    fp = sum(s.fp for s in scores)
    n_ref, n_det = tp + fn, tp + fp
    se = tp / n_ref if n_ref else float("nan")
    ppv = tp / n_det if n_det else float("nan")
    f1 = (2 * se * ppv / (se + ppv)) if n_ref and n_det and (se + ppv) > 0 else float("nan")

    def _wmean(attr: str) -> float:
        vals = [(getattr(s, attr), s.tp) for s in scores
                if s.tp and np.isfinite(getattr(s, attr))]
        w = sum(n for _v, n in vals)
        return float(sum(v * n for v, n in vals) / w) if w else float("nan")

    return PeakScore(n_ref, n_det, tp, fn, fp, se, ppv, f1,
                     _wmean("err_mean_ms"), _wmean("err_median_abs_ms"),
                     _wmean("err_p95_abs_ms"))


def mean_rate_bpm(peaks: "Iterable[int]", fs: float) -> Optional[float]:
    """Heart rate from the median RR of *peaks*; None with fewer than 3."""
    p = np.unique(np.asarray(list(peaks), dtype=np.int64))
    if len(p) < 3 or not fs:
        return None
    rr = np.diff(p) * 1000.0 / fs
    return float(60000.0 / np.median(rr))


# Heart-rate bands of the summary (bpm): anaesthesia / bradycardia up to
# fast awake rates.
RATE_BANDS: "tuple[tuple[float, float], ...]" = (
    (0, 350), (350, 450), (450, 550), (550, 650), (650, 10_000))


def rate_band_label(rate: Optional[float]) -> str:
    if rate is None:
        return "unknown"
    for lo, hi in RATE_BANDS:
        if lo <= rate < hi:
            if lo == 0:
                return f"< {hi:.0f} bpm"
            if hi >= 10_000:
                return f"≥ {lo:.0f} bpm"
            return f"{lo:.0f}–{hi:.0f} bpm"
    return "unknown"
