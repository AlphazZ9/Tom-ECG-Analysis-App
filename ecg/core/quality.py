"""Signal quality, as shown in the Signal quality panel and exported: how much
background noise there is, and how many artifacts hinder reading the R peaks.

On the filtered trace and its accepted R peaks, noisy regions (marked by hand,
or the gaps of missing samples) left out:

* R height: |R - baseline|, the baseline being the median of the trace between
  the two R peaks; compared with its running median over 51 beats.
* Background noise: what changes from one beat to the next. The trace 50 to
  30 % of an RR before the R, minus the same stretch before the next R, linear
  trend removed: its SD over sqrt(2), in % of the R height. The P and T waves,
  which come back at each beat, cancel out, so the heart rate hardly counts.
  Median over at most 500 pairs spread over the trace: a few bursts do not
  move it.
* Artifact: between two R peaks (12 ms around each left out), a deflection
  above 50 % of the R height, as something to be taken for an R; or an R less
  than half or more than twice the usual height. It lasts as long as the trace
  around it stays disturbed: 10 ms steps, away from the QRS, whose peak-to-peak
  is above 10 % of the R height. (On its own such a disturbance is not an
  artifact: the small bursts of each breath are that size and hide no R.)
  Artifacts less than 1 s apart are one.
* Possible missed beat, said apart since it is about the detection, not the
  signal: an RR longer than 1.6 times the running median of 15 RR. A true
  pause looks the same. When such an interval holds more deflections than
  there are beats missing, or one longer than a QRS, it is an artifact instead.

There is no overall score: it read "good" on recordings whose missed beats
multiplied RMSSD by 7. Displayed only: no other result depends on any of this.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

import numpy as np
from scipy.ndimage import median_filter

ARTIFACT_FRACTION = 0.5      # of the R height
R_HEIGHT_RANGE = (0.5, 2.0)  # x the usual height
QRS_GUARD_S = 0.012
MERGE_S = 1.0
TAIL_STEP_S = 0.010
TAIL_FRACTION = 0.10         # of the R height, peak-to-peak in a step
RUNNING_MEDIAN_RR = 15
RUNNING_MEDIAN_HEIGHT = 51
MISSED_RR_FACTOR = 1.6
QUIET_WINDOW = (0.5, 0.3)    # of the RR interval, back from the R
MAX_NOISE_INTERVALS = 500
MIN_RR = 5                   # fewer intervals than this: nothing said

ARTIFACT = "artifact"
MISSED = "missed"

CHECK_TOLERANCE_S = 0.3      # a peak corrected in a place moves its ends by about an RR


@dataclass(frozen=True)
class Place:
    """Somewhere to look at (s, from the start of the trace)."""
    t_start: float
    t_end: float
    kind: str                # ARTIFACT or MISSED


@dataclass(frozen=True)
class Quality:
    noise_pct: float         # background noise, % of the R height
    artifact_s: float        # time of the RR intervals the artifacts touch
    coverage: float          # part of the trace outside the noisy regions
    places: "tuple[Place, ...]"      # artifacts and possible missed beats, in time

    def count(self, kind: str) -> int:
        return sum(p.kind == kind for p in self.places)

    @property
    def n_artifacts(self) -> int:
        return self.count(ARTIFACT)

    @property
    def n_missed(self) -> int:
        return self.count(MISSED)


def check_mark(place: Place) -> "dict[str, Any]":
    """The mark kept (session included) for a place the user looked at."""
    return {"t_start": round(place.t_start, 3), "t_end": round(place.t_end, 3), "kind": place.kind}


def mark_covers(mark: "Mapping[str, Any]", place: Place) -> bool:
    """Whether *mark* was put on *place*, whose ends may have moved a little
    since with the peaks. One that grew further has something new in it."""
    return (mark.get("kind") == place.kind
            and place.t_start >= float(mark["t_start"]) - CHECK_TOLERANCE_S
            and place.t_end <= float(mark["t_end"]) + CHECK_TOLERANCE_S)


def is_checked(place: Place, marks: "Iterable[Mapping[str, Any]]") -> bool:
    return any(mark_covers(m, place) for m in marks)


def plural(n: int, name: str) -> str:
    return f"{n} {name}{'' if n == 1 else 's'}"


def quality_text(q: "Optional[Quality]") -> str:
    """The panel's values in one line (the Excel cover)."""
    if q is None:
        return "—"
    return (f"background noise {q.noise_pct:.1f} % of R height · "
            f"{plural(q.n_artifacts, 'artifact')} ({q.artifact_s:.1f} s) · "
            f"{plural(q.n_missed, 'possible missed beat')}")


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


def _noise_pct(x: np.ndarray, a: np.ndarray, b: np.ndarray, height: np.ndarray) -> float:
    pairs = np.flatnonzero(a[1:] == b[:-1])             # an interval and the next one
    if not len(pairs):
        return float("nan")
    take = pairs[np.unique(np.linspace(0, len(pairs) - 1, min(MAX_NOISE_INTERVALS, len(pairs)))
                           .round().astype(np.int64))]
    out = []
    for i in take:
        rr = min(b[i] - a[i], b[i + 1] - a[i + 1])
        back = np.arange(-int(QUIET_WINDOW[0] * rr), -int(QUIET_WINDOW[1] * rr))
        if len(back) < 4 or not height[i] > 0:
            continue
        d = x[b[i] + back] - x[b[i + 1] + back]
        d = d - d.mean()
        t = back - back.mean()
        out.append(np.std(d - t * (t @ d) / (t @ t)) / np.sqrt(2.0) / height[i])
    return 100.0 * float(np.median(out)) if out else float("nan")


def _more_than_beats(over: np.ndarray, guard: int, n_beats: int) -> bool:
    """Whether the samples set in *over* are more than *n_beats* QRS: more
    groups than that (samples within *guard* being one), or a longer one."""
    at = np.flatnonzero(over)
    groups = np.split(at, np.flatnonzero(np.diff(at) > guard) + 1)
    return len(groups) > n_beats or any(g[-1] - g[0] > 2 * guard for g in groups if len(g))


def _disturbed_until(x: np.ndarray, start: int, step: int, limit: float,
                     peaks: np.ndarray, guard: int) -> int:
    """The last sample of the disturbed stretch from *start*, going by *step*
    samples (negative: backwards). Steps touching a QRS say nothing: the
    stretch goes on past them only if the trace is disturbed there too."""
    end = pos = start
    while 0 <= pos + step < len(x):
        lo, hi = sorted((pos, pos + step))
        pos += step
        k = int(np.searchsorted(peaks, lo - guard))
        if k < len(peaks) and peaks[k] <= hi + guard:
            continue
        if np.ptp(x[lo:hi + 1]) <= limit:
            break
        end = pos
    return end


def _merge(spans: "list[list[int]]", new: "list[int]", gap: float) -> None:
    """Add *new* (first, last, start, stop) to *spans*, or to the last one when
    it is less than *gap* samples after it."""
    if spans and new[0] - spans[-1][1] <= gap:
        spans[-1][1] = max(spans[-1][1], new[1])
        spans[-1][3] = max(spans[-1][3], new[3])
    else:
        spans.append(new)


def signal_quality(signal: "Optional[np.ndarray]", peaks: "Optional[np.ndarray]",
                   fs: "Optional[float]",
                   noise_regions: "Optional[Iterable[Mapping[str, Any]]]" = None
                   ) -> "Optional[Quality]":
    """Quality of *signal* with its R *peaks* (samples); None when there is too
    little to judge (fewer than MIN_RR intervals outside the noisy regions)."""
    if signal is None or peaks is None or not (fs and fs > 0) or len(signal) == 0:
        return None
    x = np.asarray(signal)
    p = np.unique(np.asarray(peaks, dtype=np.int64).ravel())
    p = p[(p >= 0) & (p < len(x))]
    duration = len(x) / fs
    spans = _regions(noise_regions, duration)
    clean = duration - sum(b - a for a, b in spans)
    guard = max(1, int(round(QRS_GUARD_S * fs)))
    a, b = p[:-1], p[1:]
    keep = np.ones(len(a), dtype=bool)
    for lo, hi in spans:                                # RR overlapping a region
        keep &= ~((b / fs > lo) & (a / fs < hi))
    a, b = a[keep], b[keep]
    if len(a) < MIN_RR or clean <= 0:
        return None
    rr = (b - a).astype(float)
    usual_rr = median_filter(rr, size=min(RUNNING_MEDIAN_RR, len(rr)), mode="nearest")

    # Between the two QRS; an RR too short to have anything there is skipped.
    lo, hi = a + guard, b - guard
    room = np.flatnonzero(hi - lo >= 4)
    if len(room) < MIN_RR:
        return None
    a, b, lo, hi, rr, usual_rr = (v[room] for v in (a, b, lo, hi, rr, usual_rr))
    at = (lo[:, None] + (hi - 1 - lo)[:, None] * np.linspace(0.0, 1.0, 31)).astype(np.int64)
    base = np.median(x[at], axis=1)
    height = x[a] - base
    if np.median(height) < 0:
        height = -height
    usual = median_filter(height, size=min(RUNNING_MEDIAN_HEIGHT, len(height)), mode="nearest")
    edges = np.column_stack([lo, hi]).ravel()
    top = np.maximum.reduceat(x, edges)[::2] - base
    low = base - np.minimum.reduceat(x, edges)[::2]
    limit = ARTIFACT_FRACTION * usual

    big = np.maximum(top, low) > limit
    odd_r = (height < R_HEIGHT_RANGE[0] * usual) | (height > R_HEIGHT_RANGE[1] * usual)
    missed = rr > MISSED_RR_FACTOR * usual_rr
    for i in np.flatnonzero(missed & big):
        big[i] = _more_than_beats(np.abs(x[lo[i]:hi[i]] - base[i]) > limit[i], guard,
                                  max(1, int(round(rr[i] / usual_rr[i])) - 1))
        missed[i] = not big[i]

    step = max(4, int(round(TAIL_STEP_S * fs)))
    half_step = step // 2
    tail = TAIL_FRACTION * usual
    found: "list[list[int]]" = []        # first, last, start and end of the RR touched
    for i in np.flatnonzero(big | odd_r):
        over = (np.flatnonzero(np.abs(x[lo[i]:hi[i]] - base[i]) > limit[i]) + lo[i]
                if big[i] else np.array([a[i]]))
        _merge(found, [int(a[i] if odd_r[i] else over[0]), int(over[-1]), int(a[i]), int(b[i])],
               MERGE_S * fs)
    whole: "list[list[int]]" = []        # with the disturbed trace around them
    for first, last, start, stop in found:
        level = float(tail[np.searchsorted(a, start)])
        # From just outside the deflection itself (an isolated spike is short).
        first = min(first, half_step + _disturbed_until(x, first - half_step, -step, level, p, guard))
        last = max(last, _disturbed_until(x, last + half_step, step, level, p, guard) - half_step)
        _merge(whole, [first, last, min(start, first), max(stop, last)], MERGE_S * fs)
    places = [Place(t0 / fs, t1 / fs, ARTIFACT) for t0, t1, _a, _b in whole]
    places += [Place(a[i] / fs, b[i] / fs, MISSED) for i in np.flatnonzero(missed)
               if not any(t0 < b[i] and t1 > a[i] for t0, t1, _a, _b in whole)]
    places.sort(key=lambda q: (q.t_start, q.t_end))
    return Quality(noise_pct=_noise_pct(x, a, b, usual),
                   artifact_s=float(sum(e - s for _t0, _t1, s, e in whole)) / fs,
                   coverage=clean / duration, places=tuple(places))
