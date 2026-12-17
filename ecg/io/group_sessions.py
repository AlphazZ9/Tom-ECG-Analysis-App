"""
ecg.io.group_sessions
─────────────────────
The Pre/Post segments of a saved session, without reopening its file: the
beats are rebuilt from the session's RR series (results ``rr_ms`` /
``rr_t_s`` / ``rr_valid``), the windows come from the session's Compare
segments rows, or from a configuration placed at the session's own stim
(its annotation, segment_plan.find_stim), and every segment is computed as
Compare segments does (compute_segment_stats, block means, quality flags).

Lets "From an experiment…" of the Group tab fill the Group sheet (one row
per mouse, every segment) as well as the whole-recording and time-course
lines, so a group no longer has to be made recording by recording.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from ecg.core.models import MouseECG
from ecg.core.segment_plan import (
    MAX_SEGMENTS, SegmentTemplate, apply_config, comparison_pairs, describe_rule,
    find_stim, quality_flags, reference_comparators,
)

# The "Segments" choice of From an experiment… that keeps each session's
# own Compare segments rows.
AS_SAVED = "As saved in each session"
# Beats rebuilt at this rate when the session does not say its own (the
# times are kept to 0.1 ms).
FALLBACK_FS = 10_000.0


def beats_from_results(results: "Optional[dict]", fs: "Optional[float]"
                       ) -> "Optional[dict]":
    """The beats of a session's results: {"rpeaks" (samples at *fs*),
    "fs", "breaks" (a sample inside each interval left out although within
    the RR bounds: it spanned a removed beat), "rr_min_ms", "rr_max_ms",
    "t0", "t1" (first and last beat, s)}. None without an RR series.

    rr_t_s is the time of each interval's END beat, so the beats are the
    first interval's start then every rr_t_s."""
    from ecg.core.analysis import recorded_rr_max
    r = results or {}
    rr = r.get("rr_ms")
    t = r.get("rr_t_s")
    if rr is None or t is None:
        return None
    rr = np.asarray(rr, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    if len(rr) == 0 or len(rr) != len(t) or not np.all(np.isfinite(t)):
        return None
    fs = float(fs) if fs and math.isfinite(float(fs)) and float(fs) > 0 else FALLBACK_FS
    beats_t = np.concatenate([[t[0] - rr[0] / 1000.0], t])
    rpeaks = np.round(beats_t * fs).astype(np.int64)
    hr = r.get("hr") or {}
    try:
        lo = float(hr.get("rr_min_ms", MouseECG.RR_MIN_MS))
    except (TypeError, ValueError):
        lo = float(MouseECG.RR_MIN_MS)
    hi = recorded_rr_max(hr)
    valid = r.get("rr_valid")
    breaks = np.array([], dtype=np.int64)
    if valid is not None and len(np.asarray(valid).ravel()) == len(rr):
        v = np.asarray(valid, dtype=bool).ravel()
        inside = np.isfinite(rr) & (rr >= lo) & (rr <= hi)
        span = np.flatnonzero(~v & inside)
        breaks = ((rpeaks[span] + rpeaks[span + 1]) // 2).astype(np.int64)
    return {"rpeaks": rpeaks, "fs": fs, "breaks": breaks, "rr_min_ms": lo,
            "rr_max_ms": hi, "t0": float(beats_t[0]), "t1": float(beats_t[-1])}


def session_bands(results: "Optional[dict]", default: "Sequence[Any]"
                  ) -> "tuple[tuple, tuple, tuple]":
    """(vlf, lf, hf) the session's frequency HRV was computed with (kept in
    its attrs), else *default*."""
    fd = (results or {}).get("hrv_freq")
    bands = getattr(fd, "attrs", {}).get("bands") if fd is not None else None
    try:
        vlf, lf, hf = (tuple(float(x) for x in b) for b in bands)      # type: ignore[union-attr]
        if all(len(b) == 2 for b in (vlf, lf, hf)):
            return vlf, lf, hf
    except (TypeError, ValueError):
        pass
    d = tuple(tuple(b) for b in default)
    return d[0], d[1], d[2]


def _num(v: "Any") -> "Optional[float]":
    try:
        f = float(str(v).replace(",", ".")) if isinstance(v, str) else float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _windows(rows: "Any") -> "list[tuple[str, float, float]]":
    """[(label, from, to)] of saved rows; [] when one is not a window."""
    out = []
    for r in rows or []:
        if not (isinstance(r, (list, tuple)) and len(r) == 3):
            return []
        lo, hi = _num(r[1]), _num(r[2])
        if lo is None or hi is None or not hi > lo:
            return []
        out.append(("" if r[0] is None else str(r[0]), lo, hi))
    return out


def _rows_of(setup: "Any") -> "list[tuple[str, float, float]]":
    """The windows of a session's Compare segments setup: those of the
    comparison shown when it ran, else the rows typed when they are all
    windows (end > start); [] otherwise."""
    if not isinstance(setup, dict):
        return []
    run = setup.get("run")
    rows = _windows(run.get("rows")) if isinstance(run, dict) else []
    return rows or _windows(setup.get("rows"))


def session_block_s(state: dict) -> float:
    """The block length of the session's Compare segments (s), else the default."""
    setup = state.get("compare_segments")
    for src in ((setup or {}).get("run") if isinstance(setup, dict) else None, setup):
        v = _num(src.get("block_s")) if isinstance(src, dict) else None
        if v is not None and v > 0:
            return v
    return float(MouseECG.SEGMENT_BLOCK_S)


def _stim_of(setup: "Any") -> "Optional[float]":
    return _num(setup.get("stim")) if isinstance(setup, dict) else None


def session_windows(state: dict, config: "Optional[SegmentTemplate]" = None
                    ) -> "tuple[list[tuple[str, float, float]], str] | str":
    """(windows, where they come from) of one saved session, or the reason
    there are none (text).

    Without *config*: the session's own Compare segments rows. With one:
    its windows placed at the session's stim, found by the configuration's
    rule (its annotation; a marker needs the file, so the session's Stim at
    is used then), else the Stim at saved with the session."""
    setup = state.get("compare_segments")
    if config is None:
        rows = _rows_of(setup)
        if not rows:
            return "no Compare segments rows saved in the session"
        return rows[:MAX_SEGMENTS], "rows saved in the session"
    stim, how = None, ""
    rule = config.stim
    if rule is not None and rule.kind == "annotation":
        stim = find_stim(rule, state.get("annotations") or [], {})
        if stim is not None:
            how = describe_rule(rule)
    if stim is None:
        stim = _stim_of(setup)
        if stim is not None:
            how = "Stim at saved in the session"
    if stim is None:
        if rule is not None:
            return f"not found: {describe_rule(rule)}, and no Stim at saved"
        return "no Stim at saved in the session"
    dur = float("inf")
    windows = [(w.label, w.lo, w.hi) for w in apply_config(config, stim, dur)]
    return windows, f"'{config.name}' at {stim:g} s ({how})"


def session_comparison(results: dict, fs: "Optional[float]",
                       windows: "Sequence[tuple[str, float, float]]",
                       bands: "Sequence[Any]", block_s: float = MouseECG.SEGMENT_BLOCK_S,
                       ref: "int | str" = 0) -> "tuple[list[dict], list[list[str]], list[str]] | str":
    """The segments of *windows* computed on the session's beats, as
    Compare segments would: (segs, quality flags, notes), or the reason
    they cannot be (text). A window beyond the analysed beats is noted
    (its beats are only those Analyze kept)."""
    from ecg.core.analysis import compare_segments, compute_segment_stats
    b = beats_from_results(results, fs)
    if b is None:
        return "no RR series in the session (saved before Analyze)"
    vlf, lf, hf = (tuple(x) for x in bands)
    notes = []
    segs = []
    for label, lo, hi in windows:
        if lo < b["t0"] - 1.0 or hi > b["t1"] + 1.0:
            notes.append(f"{label}: beyond the analysed beats "
                         f"({b['t0']:.0f}–{b['t1']:.0f} s)")
        segs.append(compute_segment_stats(
            np.zeros(0), b["rpeaks"], b["fs"], lo, hi, label, lf_band=lf, hf_band=hf,
            vlf_band=vlf, rr_min_ms=b["rr_min_ms"], rr_max_ms=b["rr_max_ms"],
            breaks=b["breaks"], block_s=block_s, intervals=results.get("intervals")))
    comps = reference_comparators(len(segs), ref)
    for j, k in comparison_pairs(comps):
        compare_segments(segs[j], segs[k])
    flags = quality_flags(segs, None, comparators=comps)
    return segs, flags, notes
