"""The Breathing tab's results in the exports (experimental).

One builder for every export: the Excel sheet "Breathing (experimental)",
the rows of the Metrics sheet / text report (ecg.core.metric_table) and the
CSV of the Breathing tab read the same BreathingExport. UI-free: it takes the
breaths, the exclusions (noise stretches), the settings they were found with
and the R peaks.

Experimental: the breaths are found from the respiratory muscles' activity
between the beats (ecg.experimental.respiration), not measured; every
export says so above the numbers.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from ecg.core.analysis import (breathing_alias_text, breathing_band_text, mean_hr_bpm,
                              rr_interval_series)
from ecg.core.models import MouseECG
from ecg.experimental import breath_hr as bh
from ecg.experimental import respiration as resp

log = logging.getLogger("ecg")

SHEET = "Breathing (experimental)"
EXPERIMENTAL_NOTE = (
    "Experimental. The breaths are found from the respiratory muscles' activity "
    "between the beats of the ECG trace, not measured: check them in the Breathing "
    "tab (doubts, noise stretches) before using these numbers.")

# (key, name, unit): the summary, in this order (the Group table's rows too)
SUMMARY_METRICS: "list[tuple[str, str, str]]" = [*resp.BREATH_METRICS, *bh.COUPLING_METRICS]


@dataclass
class BreathingExport:
    """What goes out of the Breathing tab."""
    state: str                                  # up to date / out of date
    settings: "list[tuple[str, Any]]"           # (label, value)
    summary: "dict[str, float]"                 # SUMMARY_METRICS key -> value (nan: missing)
    breaths: pd.DataFrame                       # one row per breath
    n_breaths: int = 0
    notes: "list[str]" = field(default_factory=list)

    def metric_rows(self) -> "list[tuple[str, str, str, float]]":
        """(key, name, unit, value) of the summary (metric_table's
        breathing rows)."""
        return [(k, n, u, self.summary.get(k, float("nan"))) for k, n, u in SUMMARY_METRICS]


def _mean_hr(rpeaks: "Optional[np.ndarray]", fs: float,
             breaks: "Optional[np.ndarray]" = None,
             rr_bounds: "Optional[tuple[float, float]]" = None) -> float:
    """Mean heart rate (bpm) over the intervals HRV keeps, or NaN.

    Only used to say whether the breathing is past half of it (Nyquist of a
    series sampled once per beat); no result rests on it.
    """
    if rpeaks is None or len(rpeaks) < 4 or not np.isfinite(fs) or fs <= 0:
        return float("nan")
    try:
        lo, hi = rr_bounds or (MouseECG.RR_MIN_MS, MouseECG.HRV_RR_MAX_DEFAULT_MS)
        rr = rr_interval_series(np.asarray(rpeaks), float(fs), lo, hi, breaks=breaks)
        return mean_hr_bpm(rr["rr_ms"][rr["valid"]])
    except Exception as exc:            # never stops an export
        log.debug("breathing export: mean heart rate not computed: %s", exc)
        return float("nan")


def breath_rows(res: "Optional[resp.Breaths]", review: "Optional[Sequence[dict]]",
                t0: float = 0.0) -> "list[dict]":
    """One dict per breath, times from the recording start (+ *t0*, the time
    of the trace's first sample): Breaths.rows() with each doubt ("" none,
    "doubt", or "in noise") and whether the breath and the interval before
    it are in the analysis. The Breathing tab's CSV."""
    rows = res.rows() if res is not None else []
    if not rows:
        return rows
    assert res is not None
    iv_s: "dict[int, str]" = {}
    burst_s: "dict[int, str]" = {}
    spans = resp.noise_spans(review)
    for c in resp.candidates(res):
        st = "in noise" if resp.in_noise(c, spans) else "doubt"
        (iv_s if c["kind"] == "interval" else burst_s)[c["i"]] = st
    b_ok, i_ok, _n = resp.kept(res, review)
    for i, r in enumerate(rows):
        for key in ("t_on_s", "t_peak_s", "t_off_s"):
            r[key] = round(r[key] + t0, 4)
        r["long_interval_before"] = iv_s.get(i - 1, "")
        r["large_burst"] = burst_s.get(i, "")
        r["breath_in_analysis"] = "yes" if b_ok[i] else "no"
        r["interval_in_analysis"] = ("" if i == 0 else "yes" if i_ok[i - 1] else "no")
    return rows


def _settings_rows(settings: "Optional[dict]", edits: "Sequence[dict]",
                   review: "Sequence[dict]", n_peaks: int) -> "list[tuple[str, Any]]":
    st = settings or {}
    out: "list[tuple[str, Any]]" = []
    band = st.get("band")
    if band:
        out.append(("EMG band", f"{float(band[0]):g}–{float(band[1]):g} Hz"))
    blank = st.get("blank_ms")
    if blank:
        out.append(("QRS blanking", f"−{float(blank[0]):g} / +{float(blank[1]):g} ms "
                                    "around each R peak"))
    if st.get("k") is not None:
        out.append(("Sensitivity k", float(st["k"])))
    if "subtract" in st:
        out.append(("Average beat subtracted", "yes" if st.get("subtract") else "no"))
    if "tuned" in st:
        out.append(("Settings", "auto-tuned for this recording" if st.get("tuned")
                    else "typed in the Breathing tab"))
    out.append(("Found between", f"{n_peaks} R peaks"))
    spans = resp.noise_spans(review)
    out.append(("Noise stretches", f"{len(spans)} ({sum(b - a for a, b in spans):.1f} s)"
                if spans else "none"))
    n_add = sum(1 for e in edits if e.get("op") == "add")
    n_rem = sum(1 for e in edits if e.get("op") == "remove")
    out.append(("Edited by the user", f"{n_add} added, {n_rem} removed"))
    return out


def build(res: "Optional[resp.Breaths]", review: "Sequence[dict]", settings: "Optional[dict]",
          edits: "Sequence[dict]", rpeaks: "Optional[np.ndarray]", fs: float,
          t0: float = 0.0, state: str = "up to date",
          n_peaks: "Optional[int]" = None, breaks: "Optional[np.ndarray]" = None,
          rr_bounds: "Optional[tuple[float, float]]" = None,
          bands: "Optional[Sequence]" = None) -> "Optional[BreathingExport]":
    """The export of breaths *res* (None without breaths). *review*: the
    exclusions (respiration.exclusions); *edits*: the user's annotations;
    *rpeaks* / *fs*: the R peaks, for the heart rate with the breathing (not
    given when *state* is not up to date: the breaths were found between
    other peaks). *n_peaks*: how many R peaks the breaths were found between
    (default: those of *rpeaks*). *breaks* / *rr_bounds*: the RR intervals
    HRV leaves out; *bands*: its (vlf, lf, hf), to say where the breathing is."""
    if res is None or not res.n:
        return None
    summary = resp.breath_metrics(res, review=review)
    notes: "list[str]" = []
    nan_coupling = {k: float("nan") for k, _n, _u in bh.COUPLING_METRICS}
    if state != "up to date":
        # The breaths were found between other R peaks: the heart rate of the
        # current peaks does not go with them.
        summary.update(nan_coupling)
        notes.append("Found on earlier R peaks: run the Breathing tab again for the "
                     "current peaks. Heart rate with the breathing not given.")
    else:
        cp = None
        try:
            cp = bh.coupling(res, rpeaks, float(fs), review,
                             breaks=breaks, rr_bounds=rr_bounds)
            summary.update(bh.coupling_metrics(cp))
        except Exception as exc:        # the breaths still go out, without the coupling
            log.warning("breathing export: heart rate with the breathing not computed: %s", exc)
            summary.update(nan_coupling)
            notes.append(f"Heart rate with the breathing not computed: {exc}")
        # Aliasing first: a folded-back peak is not in the band it looks to be in.
        alias_note = breathing_alias_text(summary.get("br_rate"),
                                          _mean_hr(rpeaks, fs, breaks, rr_bounds))
        if alias_note:
            notes.append(alias_note)
        else:
            band_note = breathing_band_text(summary.get("br_rate"), bands)
            if band_note:
                notes.append(band_note)
        n_alias = int(getattr(cp, "hf_aliased", 0) or 0) if cp is not None else 0
        if n_alias:
            notes.append(f"HF power at the breathing rate: {n_alias} window(s) of "
                         f"{bh.HF_WIN_S:.0f} s left out because the breathing was past half "
                         "the heart rate there.")
    rows = breath_rows(res, review, t0)
    if n_peaks is None:
        n_peaks = len(rpeaks) if rpeaks is not None else 0
    settings_rows = _settings_rows(settings, edits, review, n_peaks)
    mv = list(getattr(res, "movement", None) or [])
    settings_rows.append(("Movement left out (automatic)",
                          f"{len(mv)} ({sum(b - a for a, b in mv):.1f} s)" if mv else "none"))
    return BreathingExport(
        state=state,
        settings=settings_rows,
        summary=summary, breaths=pd.DataFrame(rows), n_breaths=len(rows), notes=notes)


def from_app(app: Any) -> "Optional[BreathingExport]":
    """The export of the recording open (None without breaths)."""
    an = getattr(app, "analysis", None)
    res = getattr(an, "breathing", None)
    if res is None or not getattr(res, "n", 0):
        return None
    state_fn = getattr(app, "_breathing_state", None)
    state = state_fn() if state_fn is not None else "up to date"
    t = app.signal.time
    t0 = float(t[0]) if t is not None and len(t) else 0.0
    basis = getattr(an, "breathing_basis", None)
    n_peaks = (int(basis[0]) if state != "up to date" and isinstance(basis, (tuple, list))
               and len(basis) == 2 and basis[0] else None)
    return build(res, resp.exclusions(an), getattr(an, "breathing_settings", None),
                 list(getattr(an, "breathing_edits", None) or []),
                 app.detection.rpeaks_ok, float(app.signal.fs), t0, state, n_peaks,
                 **rr_options(app), bands=results_bands(app))


def rr_options(app: Any) -> "dict[str, Any]":
    """coupling's *breaks* and *rr_bounds*: the RR intervals HRV leaves out
    in the recording open. Main thread only."""
    ctrl = getattr(app, "analysis_ctrl", None)
    if ctrl is None:
        return {"breaks": None, "rr_bounds": None}
    return {"breaks": ctrl.hrv_breaks(), "rr_bounds": ctrl.hrv_rr_bounds(quiet=True)}


def rr_options_key(opts: "dict[str, Any]") -> tuple:
    """rr_options as a comparable key."""
    b = opts["breaks"]
    return (None if b is None else np.asarray(b).tobytes(), opts["rr_bounds"])


def results_bands(app: Any) -> "Optional[Sequence]":
    """The (vlf, lf, hf) of the frequency HRV computed, or of the preset."""
    fd = (getattr(app.analysis, "results", None) or {}).get("hrv_freq")
    bands = (getattr(fd, "attrs", None) or {}).get("bands") if fd is not None else None
    ctrl = getattr(app, "analysis_ctrl", None)
    return bands or (ctrl.get_freq_bands() if ctrl is not None else None)
