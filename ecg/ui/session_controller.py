# -*- coding: utf-8 -*-
"""
session_controller.py
----------------------
SessionController -- persisting and restoring the .ecgsession JSON cache
(filter params, results, annotations, UI state) and the SQLite recent-
recordings registry.
"""
from __future__ import annotations

import dataclasses
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional
from tkinter import messagebox

import numpy as np
import pandas as pd

from ecg.core.gaps import repair_gaps
from ecg.core.analysis import ENSEMBLE_BEATS_DEFAULT, normalize_ensemble_beats
from ecg.core.models import FilterParams, MouseECG, QTC_FORMULA_LABELS, normalize_qtc_formula, max_rr_entry_text
from ecg.core.analysis import (
    mean_hr_bpm, migrate_legacy_results, rebuild_beat_corr_times,
    recompute_qtc_column, signal_crop_info,
)
from ecg.io.loaders import (
    load_mat_signal, read_spike2_marker_codes, read_spike2_markers, _serialise_results, _deserialise_results,
)
from ecg.io.session import load_session, save_session, delete_session
from ecg.io.subject_name import is_default_subject
from ecg.io.db import _DB_AVAILABLE, upsert_recording, set_verified
from ecg.core.ml_detector import (
    save_training_sample, delete_training_sample, training_example_state,
)
from ecg.core.wave_template import WaveTemplate
from ecg.ui import unsaved
from ecg.ui.app_async import recording_changed
from ecg.ui.ml_examples import BUSY_MESSAGE
from ecg.ui.theme import GREEN, MUTED, ORANGE, RED, toggle_style
from ecg.ui.tab_keys import (
    TAB_DETECTION, TAB_HRV, TAB_MORPHOLOGY, TAB_EVENTS, TAB_REPORT,
    time_course_mode,
)

if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

log = logging.getLogger("ecg")

# Status line when ecg.io.db could not write the recording's row.
REGISTRY_FAILED = "recent recordings list not updated (locked or not writable, see the log)"

# Migration map: pre-Phase-5 plain tab names -> Phase-5 emoji-prefixed
# names. CTkTabview uses the display string itself as the lookup key (no
# separate internal id), so a .ecgsession file saved before this phase
# still has the old plain name in "current_tab". Applied once, where the
# raw saved string is first read, so every downstream consumer already
# sees a current-format name. Old->new only; anything already in the new
# format (or unrecognized) passes through unchanged via .get(x, x).
_TAB_KEY_MAP = {
    "Detection":     TAB_DETECTION,
    "HRV":           TAB_HRV,
    # Merged into one flow; the two former tabs open it.
    "Intervals":     TAB_MORPHOLOGY,
    "Beat Template": TAB_MORPHOLOGY,
    "Arrhythmias":   TAB_EVENTS,
    "Abnormal Events": TAB_EVENTS,
    # Replaced by Report, with what it held.
    "Summary":       TAB_REPORT,
    # The emoji names themselves, retired when the tab bar got its state glyph.
    "📈 Detection":       TAB_DETECTION,
    "💓 HRV":             TAB_HRV,
    "📏 Intervals":       TAB_MORPHOLOGY,
    "〰 Beat Template":   TAB_MORPHOLOGY,
    "⚠ Abnormal Events": TAB_EVENTS,
    "📋 Summary":         TAB_REPORT,
    # "Arrhythmias" tab was renamed to "Abnormal Events" (less clinically-
    # loaded wording for a mouse study) -- map the pre-rename emoji name
    # forward too, same one-old-format-per-generation pattern as above.
    "⚠ Arrhythmias": TAB_EVENTS,
}


def template_info_text(wt: WaveTemplate) -> str:
    """Morphology & Intervals label: the recording's wave template provenance."""
    return f"Template: {wt.provenance()}"


def pending_template_info_text() -> str:
    """Morphology & Intervals label for a recording with no template yet: the
    saved default (or built-in) template its next Intervals run starts from.
    Quiet: refreshed on every file load, it must not log the "saved default
    not used" warning each time (Intervals reports that once per session)."""
    wt, notice = WaveTemplate.load_default_checked(quiet=True)
    unused = "; saved default not used" if notice else ""
    return (f"Template: {wt.provenance()}"
            f" (used at the next measure{unused})")


def wave_template_from_session(state: dict) -> "WaveTemplate | None":
    """The recording's wave template saved in a session *state* (None for
    sessions saved before templates were kept per recording -- the saved
    default template is then used at the next Intervals run)."""
    raw = state.get("wave_template")
    return WaveTemplate.from_dict(raw) if isinstance(raw, dict) else None


PACING_COLOR = "#14B8A6"


def pacing_as_annotations(periods: "Any") -> "list[dict]":
    """The pacing periods of a session saved before 6.2 ({t_start, t_end,
    note}) as annotations, so they keep driving nothing but stay visible and
    can now align time courses and event-locked analyses."""
    out: "list[dict]" = []
    for p in periods or []:
        try:
            t0, t1 = float(p["t_start"]), float(p["t_end"])
        except (KeyError, TypeError, ValueError):
            continue
        out.append({"t_start": t0, "t_end": t1,
                    "label": str(p.get("note") or "").strip() or "Pacing",
                    "color": PACING_COLOR})
    return out


def breathing_to_session(analysis: Any) -> "Optional[dict]":
    """The Breathing tab's work worth keeping: the settings the breaths were
    found with and the annotations (breaths added or removed, noise
    stretches; an older session's decisions on the flagged events too);
    None: nothing yet."""
    out = {}
    settings = getattr(analysis, "breathing_settings", None)
    if settings:
        out["settings"] = dict(settings)
    for key, attr in (("review", "breathing_review"), ("edits", "breathing_edits")):
        items = list(getattr(analysis, attr, None) or [])
        if items:
            out[key] = [dict(d) for d in items]
    return out or None


def breathing_from_session(state: dict) -> dict:
    """breathing_to_session's dict, checked (older sessions: empty)."""
    raw = state.get("breathing")
    if not isinstance(raw, dict):
        return {}
    out: dict = {}
    st = raw.get("settings")
    try:
        if isinstance(st, dict):
            out["settings"] = {"band": [float(v) for v in st["band"]][:2],
                               "blank_ms": [float(v) for v in st["blank_ms"]][:2],
                               "k": float(st["k"]), "tuned": bool(st.get("tuned", False))}
    except (KeyError, TypeError, ValueError) as exc:
        log.warning("Breathing settings in the session not readable (%s): defaults used", exc)
        out["settings_unreadable"] = True
    out["review"] = [{"kind": str(d["kind"]), "t": float(d["t"]),
                      "ok": None if d.get("ok") is None else bool(d["ok"])}
                     for d in raw.get("review") or []
                     if isinstance(d, dict) and "kind" in d and "t" in d]
    out["edits"] = []
    for d in raw.get("edits") or []:
        if not isinstance(d, dict):
            continue
        try:
            if d.get("op") in ("add", "remove") and "t" in d:
                out["edits"].append({"op": str(d["op"]), "t": float(d["t"]),
                                     **({"exact": True} if d.get("exact") else {})})
            elif d.get("op") == "noise" and "t_start" in d and "t_end" in d:
                out["edits"].append({"op": "noise", "t_start": float(d["t_start"]),
                                     "t_end": float(d["t_end"])})
        except (TypeError, ValueError):
            continue
    return out


def restore_entry(w: Any, val: Any) -> None:
    """Put *val* back into the entry *w* after a UI rebuild; an empty value
    shows the entry's placeholder again. CTkEntry.delete wipes the
    placeholder shown and, on an entry never focused yet (CTk starts it as
    focused), does not put it back: the analysis window's From / To (whose
    placeholders "0" and the signal end state the window) came back blank
    after a theme toggle."""
    w.delete(0, "end")
    if str(val):    # an insert, even of "", hides the placeholder
        w.insert(0, str(val))
        return
    show = getattr(w, "_activate_placeholder", None)
    if callable(show):
        show()


class SessionController:
    def __init__(self, app: "ECGApp") -> None:
        self.app = app

    def snapshot_params(self) -> dict:
        """Read every widget value on the main thread and return a plain dict snapshot.

        Delegates to ``FilterParams.from_widgets`` so that the field list is
        maintained in exactly one place (the FilterParams dataclass).  Any new
        parameter added to FilterParams is automatically picked up here and in
        _collect_session_state / _restore_session_worker.
        """
        params = FilterParams.from_widgets(self.app).to_dict()
        # Analysis window is independent from FilterParams (not a detection param)
        params["analysis_t_start"] = self.app.analysis.t_start
        params["analysis_t_end"]   = self.app.analysis.t_end
        # SG window is a Recording setting, not a FilterParams field, but the
        # SG + Derivative detector reads it from this dict (default 20 ms).
        params["sg_window_ms"] = self.app._safe_float(
            getattr(self.app, "ent_sg_window_ms", None), 20.0)
        return params

    def add_recent(self, path: str) -> None:
        if path in self.app.session.recent_files:
            self.app.session.recent_files.remove(path)
        self.app.session.recent_files.insert(0, path)
        self.app.session.recent_files = self.app.session.recent_files[:8]

    def try_restore_session(self, path: str) -> None:
        """If a saved session exists for *path*, offer to restore it.

        Fully async, including the existence/deserialize check itself: even
        just parsing a large previously-analyzed .ecgsession JSON (full
        rr_df/beat_corr/peak_amps/intervals arrays reconstructed from plain
        JSON lists) can take a noticeable fraction of a second to multiple
        seconds, and this used to run synchronously on the main thread
        BEFORE _start_async ever spun up a worker thread -- so opening any
        file with a saved session blocked with zero progress feedback
        before the "Restoring…" state even had a chance to appear. Now the
        load_session() call itself is the worker; the Yes/No prompt and the
        decision to restore vs. call load_raw_only() happen in its on_done
        callback, on the main thread once the parse is complete. This
        replaces the previous synchronous True/False return contract --
        load_path() now always defers to this method for what happens next
        (restore, or fall through to a raw load) instead of deciding it
        inline based on a return value that's no longer available
        synchronously.
        """
        # The recording this check / restore is for: another file opened
        # meanwhile owns the state, and must not get this file's session
        # (results, annotations, peak edits) -- nor its prompt.
        gen = getattr(self.app, "_generation", 0)

        def _stale() -> bool:
            if recording_changed(self.app, gen, "Session restore"):
                return True
            if self.app.signal.filepath != path:
                log.info("Session restore: stale result discarded (file changed)")
                return True
            return False

        def _check_worker():
            return load_session(path)

        def _check_done(state):
            if _stale():
                return
            if state is None:
                self.update_session_ui(has_session=False)
                self.app._load_raw_only()
                return

            saved_at = state.get("saved_at", "unknown time")
            n_beats  = state.get("n_beats", "?")
            moved    = state.get("moved_from")
            was_at   = f"  Saved when the file was at:\n  {moved}\n" if moved else ""
            answer   = messagebox.askyesno(
                "Session found",
                f"A saved analysis was found for this file:\n\n"
                f"  Saved:  {saved_at}\n"
                f"  Beats:  {n_beats}\n{was_at}\n"
                f"Restore it?  (No = load raw signal — click Detect Peaks to re-run)",
                parent=self.app,
            )
            if _stale():
                return
            if not answer:
                self.update_session_ui(has_session=True)
                self.app._load_raw_only()
                return

            # ── Restauration asynchrone — le reload + _compute_preview_bundle peut
            # prendre 3–10 s ──
            # _restore_state_from_session est réellement découpée en deux :
            #   _restore_session_worker() : partie lourde, pure — reload .mat +
            #       _compute_preview_bundle — AUCUNE écriture sur self ni sur les
            #       widgets Tkinter. Tourne dans le thread BG lancé par _start_async.
            #   _on_restore_session_done(): toutes les écritures sur self et les
            #       widgets (y compris _run_detection, _draw_detail, etc.).
            #       Tourne sur le thread principal via after(0, …).
            self.app._start_async(
                self.app.btn_preview, "Restoring…", "Restoring session…",
                lambda: self.restore_session_worker(state, path),
                lambda bundle: self.on_restore_session_done(
                    bundle, saved_at, gen=gen, path=path),
                pass_result=True,
            )

        self.app._start_async(
            self.app.btn_preview, "Checking…", "",
            _check_worker, _check_done,
            pass_result=True, busy_detail="Looking for a saved session",
        )

    def restore_session_worker(self, state: dict, path: "str | None" = None) -> dict:
        """Background worker — MUST NOT write to self or touch any Tkinter widget.

        Reloads the raw signal from the original .mat file and re-runs the
        pure ``_compute_preview_bundle`` static method with the saved filter
        parameters. Returns a plain bundle; ``_on_restore_session_done``
        writes every field to ``self`` (and to widgets) on the main thread.

        Session restore previously ran entirely in the background thread
        (including dozens of widget .configure/.delete/.insert calls and
        _draw_detail()), which is unsafe — Tkinter/Tcl objects must only be
        touched from the main thread. This mirrors the _preview_worker /
        _on_preview_done split used elsewhere in the app.

        *path* is the file the session belongs to, captured on the main
        thread (None: the current file) -- signal.filepath read here would
        be another file's if one were opened while this runs.
        """
        if path is None:
            path = self.app.signal.filepath
        if path is None:
            raise RuntimeError("No file loaded — cannot restore session.")

        fs = int(state["fs"])

        # ── Parse saved filter params via FilterParams.from_dict ────────
        # from_dict tolerates missing keys with safe defaults, so old session
        # files (saved before any new field was added) restore without error.
        # fp = the widget values at save time (restored onto the widgets);
        # prep = the params the saved signal / peaks / results were prepared
        # with (SignalState.prepare_params). They differ when the cut-offs,
        # notch or crop were edited after detection without re-detecting:
        # the signal is rebuilt from prep, so the restored results and their
        # Filters / Signal crop provenance rows match. Sessions saved before
        # prepare_params was recorded fall back to the widget values.
        fp = FilterParams.from_dict(state.get("filter_params", {}))
        prep_raw = state.get("prepare_params")
        prep = FilterParams.from_dict(prep_raw) if isinstance(prep_raw, dict) else fp

        try:
            sig_raw, detected_ch, _, detected_fs = load_mat_signal(path, prep.channel, session_fs=fs)
        except Exception as exc:
            raise RuntimeError(f"Could not reload signal from {path}: {exc}") from exc

        if detected_fs is not None:
            fs = int(detected_fs)
            fs_source = "file"
        else:
            # "session": saved before the source was, never confirmed (the
            # app then took the rate of the file opened before).
            fs_source = "entered" if state.get("fs_source") == "entered" else "session"

        # Apply the same time-crop the saved signal was prepared with
        i0 = int(prep.t_start * fs) if prep.t_start > 0 else 0
        i1 = int(prep.t_end   * fs) if prep.t_end   > 0 else len(sig_raw)
        signal_crop = signal_crop_info(prep.t_start, prep.t_end, len(sig_raw) / fs)
        # Spike2 markers re-read from the file (not saved in the session).
        markers = read_spike2_markers(path, prep.t_start, prep.t_end)
        marker_codes = read_spike2_marker_codes(path, prep.t_start, prep.t_end)
        sig_raw = sig_raw[i0:i1]
        # Missing samples bridged as at load (ecg.core.gaps); the session's
        # noisy regions (automatic ones included) are restored as saved.
        sig_raw, gaps = repair_gaps(sig_raw)
        n_samples = len(sig_raw)

        # ── Re-run signal processing with saved filter params (pure/static) ──
        # prep.to_dict() produces the "notch" key (not "notch_filter") that
        # _compute_preview_bundle expects.
        prepare_params = prep.to_dict()
        # Not a FilterParams field (see compute_preview_bundle): carried over
        # so the SG + Derivative candidates use the saved window.
        if isinstance(prep_raw, dict) and prep_raw.get("sg_window_ms") is not None:
            prepare_params["sg_window_ms"] = prep_raw["sg_window_ms"]
        signal_bundle = self.app._compute_preview_bundle(sig_raw, fs, prepare_params, gaps=gaps,
                                                         markers=markers)
        # The analysis window the saved results were computed on -- not the
        # window entries, which may have been applied since without
        # re-running Analyze. Older sessions did not save it: the entries
        # are then the best remaining guess. None without results.
        aw = state.get("analysed_window")
        if not state.get("results"):
            analysed_window = None
        elif isinstance(aw, (list, tuple)) and len(aw) == 2:
            analysed_window = (float(aw[0] or 0.0), float(aw[1] or 0.0))
        else:
            analysed_window = (float(state.get("analysis_t_start", 0.0)),
                               float(state.get("analysis_t_end",   0.0)))

        results_raw  = state.get("results")
        results      = _deserialise_results(results_raw) if results_raw else None
        # Results saved by an older version: recompute the HR stats under
        # the current definitions and note a legacy (arbitrary-unit) spectrum.
        legacy_notes = migrate_legacy_results(results)
        for _note in legacy_notes:
            log.info("Session restore: %s", _note)
        # A filter or a detector that failed this time: the peaks are not those
        # of the saved results.
        prepare_warning = signal_bundle.get("detector_warning")
        # The polarity of the trace just prepared. A session saved while Auto
        # and Wavelet could undo Invert signal gets its trace the other way up.
        saved_inverted = bool(state.get("signal_inverted", False))
        signal_inverted = bool(signal_bundle.get("inverted", saved_inverted))
        turned_over = bool(prepare_params.get("invert_signal")
                           and saved_inverted and not signal_inverted)
        if turned_over:
            legacy_notes = list(legacy_notes or []) + [
                "Invert signal is now obeyed, the trace is the other way up: "
                "check it, then Detect Peaks and Analyze again"]
        epoch_raw    = state.get("epoch_df")
        rolling_raw  = state.get("rolling_hrv_df")

        return {
            "fs":               fs,
            "fs_source":        fs_source,
            "n_samples":        n_samples,
            "detected_ch":      detected_ch,
            "signal_raw":       sig_raw,
            "signal_bundle":    signal_bundle,
            "signal_crop":      signal_crop,
            "markers":          markers,
            "marker_codes":     marker_codes,
            "filter_params":    fp,
            "thresh_amp":       float(state.get("threshold", float(state.get("thresh_amp", 0.5)))),
            # The slider FRACTION (0.01-2.0, apply_threshold()'s thresh_frac
            # param) -- distinct from thresh_amp above, which is the
            # DERIVED absolute amplitude (thresh_frac * local median
            # prominence, can be e.g. 5.7). Sessions saved before this field
            # existed only have thresh_amp under the "threshold" key, so
            # fall back to the slider's own default (0.5) rather than
            # re-running detection with an amplitude value in the fraction
            # slot -- apply_threshold() would then accept almost no peaks
            # (any prominence >= amplitude * median_prominence).
            "thresh_frac":      float(state.get("threshold_frac", 0.5)),
            "manual_excluded":  set(int(x) for x in state.get("manual_excluded", [])),
            "manual_added":     set(int(x) for x in state.get("manual_added",    [])),
            "checked_places":   [dict(m) for m in state.get("checked_places") or []],
            "signal_inverted":  signal_inverted,
            "trace_turned_over": turned_over,
            "prepare_warning":  prepare_warning,
            "prepare_failed":   bool(signal_bundle.get("prepare_failed")),
            "no_filter_mode":   bool(state.get("no_filter_mode",  fp.no_filter)),
            "verified_for_training": bool(state.get("verified_for_training", False)),
            "results":          results,
            "legacy_notes":     legacy_notes,
            "breathing":        breathing_from_session(state),
            "artifact_report":  state.get("artifact_report"),
            "artifact_candidates": state.get("artifact_candidates", []),
            "epoch_df":         pd.DataFrame(epoch_raw)   if epoch_raw   is not None else None,
            "rolling_hrv_df":   pd.DataFrame(rolling_raw) if rolling_raw is not None else None,
            # Pacing periods of older sessions (drawn only, no effect on any
            # result) come back as annotations.
            "annotations":      list(state.get("annotations", []))
                                + pacing_as_annotations(state.get("pacing_periods")),
            "noise_regions":    list(state.get("noise_regions", [])),
            "analysis_t_start": float(state.get("analysis_t_start", 0.0)),
            "analysis_t_end":   float(state.get("analysis_t_end",   0.0)),
            "analysed_window":  analysed_window,
            # What each module was computed on (absent in older sessions).
            "freshness_basis":  state.get("freshness_basis"),
            # The context strip's times (absent in older sessions).
            "computed_at":      state.get("computed_at"),
            "peaks_edited_at":  state.get("peaks_edited_at"),
            "report_include":   state.get("report_include"),
            "nav_pos":          float(state.get("nav_pos", 0.0)),
            "edit_mode":        bool(state.get("edit_mode", False)),
            "current_tab":      _TAB_KEY_MAP.get(
                state.get("current_tab", "Detection"),
                state.get("current_tab", "Detection")),
            "qtc_formula":      normalize_qtc_formula(state.get("qtc_formula", "mitchell")),
            # None in a session saved before the rolling median.
            "ensemble_beats":   state.get("ensemble_beats"),
            # None in a session saved before the choice.
            "freq_band_preset": state.get("freq_band_preset"),
            # None when the session names no mode: the current one stays. An
            # older session may hold the two values this replaced.
            "time_course_mode": time_course_mode(state.get("time_course_mode"),
                                                 state.get("hrv_current_view"),
                                                 state.get("autonomic_subview")),
            "windowed_view":    state.get("windowed_view") or {},
            # The ticks of Epochs and Sliding (absent in older sessions).
            "epoch_metrics":    state.get("epoch_metrics"),
            "roll_metrics":     state.get("roll_metrics"),
            # Raw: absent in sessions saved before the Autonomic view (then
            # None -- the current parameters stay); normalised on apply,
            # where an invalid key keeps the current value.
            "autonomic_params": state.get("autonomic_params"),
            # Same for the Event-locked panel (label filter, pre / post, z).
            "event_locked_params": state.get("event_locked_params"),
            # Subject ID, SG window, raw / filtered view (absent in older sessions).
            "recording_fields": state.get("recording_fields"),
            # The Compare segments rows / reference / view and whether the
            # comparison was run (absent in older sessions: None, nothing
            # restored). Its statistics are not saved: re-run on restore.
            "compare_segments": state.get("compare_segments"),
            # Which filter_params keys the session holds: only those are
            # written back to widgets the restore did not always set.
            "filter_keys":      sorted(state.get("filter_params", {}) or {}),
            # The recording's own wave template (with its provenance).
            "wave_template":    wave_template_from_session(state),
        }

    def _restore_freq_band(self, saved: object) -> None:
        """The LF band selector after a restore: the session's preset. One
        saved before the choice names none and used LF from 0.4 Hz: the preset
        in effect stays, and values from other bands read out of date."""
        if saved not in MouseECG.FREQ_BAND_CHOICES:
            return
        self.app.analysis.freq_band_preset = str(saved)
        cb = getattr(self.app, "cb_freq_band", None)
        if cb is not None:
            cb.set(str(saved))

    def _restore_ensemble_beats(self, saved: object) -> None:
        """The N control after a restore: the session's N. A session older
        than the option names none: the N in effect stays (N is app-wide, so
        setting it to the old session's per-beat 1 measured every recording
        loaded afterwards per beat); its per-beat intervals stay as they are,
        labelled per beat, and out of date when that N is above 1."""
        if saved is None:
            return
        n = normalize_ensemble_beats(saved, ENSEMBLE_BEATS_DEFAULT)
        self.app.analysis.ensemble_beats = n
        ent = getattr(self.app, "ent_ensemble", None)
        if ent is not None:
            ent.delete(0, "end")
            ent.insert(0, str(n))

    def on_restore_session_done(self, bundle: dict, saved_at: str,
                                gen: "int | None" = None,
                                path: "str | None" = None) -> None:
        """Write all restored state to self and to widgets — main thread only.

        Counterpart to ``_restore_session_worker``. This is the ONLY place
        that writes session-restore state to ``self``/widgets, exactly as
        ``_on_preview_done`` is the sole writer after ``_preview_worker``.

        *gen* / *path*: the recording the restore started on (None: no
        check). Another file opened meanwhile: the bundle is dropped.
        """
        if gen is not None and recording_changed(self.app, gen, "Session restore"):
            return
        if path is not None and self.app.signal.filepath != path:
            log.info("Session restore: stale result discarded (file changed)")
            return
        # Clear figure cache on session restore
        self.app.ui.figure_cache.clear()

        fs        = bundle["fs"]
        n_samples = bundle["n_samples"]
        self.app.signal.fs  = fs
        self.app.signal.fs_source = bundle.get("fs_source")

        self.app.signal.raw = bundle["signal_raw"]
        # The channel the restored template belongs to (a later re-detection
        # on another channel drops it, see SignalController.on_preview_done).
        self.app.signal.channel = bundle.get("detected_ch")
        self.app.signal.time       = np.arange(n_samples) / fs
        self.app.ui.nav_pos    = 0.0

        sb = bundle["signal_bundle"]
        self.app.signal.raw_norm = sb["signal_raw_norm"]
        self.app.signal.filtered      = sb["signal_flt"]
        self.app.signal.gaps          = sb.get("gaps")
        self.app.detection.all_candidates       = sb["all_cands"]
        self.app.detection.all_prominences       = sb["all_proms"]
        self.app.signal.no_filter_mode  = sb["no_filter_mode"]
        self.app.signal.filter_text     = sb.get("filter_text")
        self.app.signal.prepare_params  = sb.get("prepare_params")
        self.app.signal.crop            = bundle.get("signal_crop")
        self.app.signal.markers         = bundle.get("markers") or {}
        self.app.signal.marker_codes    = bundle.get("marker_codes") or {}
        self.app.signal.inverted = sb.get("inverted", False)

        # ── Restore user-edited state (session values win over freshly
        # recomputed ones, matching the original restore order) ──────────
        self.app.detection.thresh_amp      = bundle["thresh_amp"]
        self.app.detection.manual_excluded = set(bundle["manual_excluded"])
        self.app.detection.checked_places  = list(bundle.get("checked_places") or [])
        self.app.detection.manual_added    = set(bundle["manual_added"])
        self.app.signal.inverted = bundle["signal_inverted"]
        self.app.signal.no_filter_mode  = bundle["no_filter_mode"]
        # The training cache says whether this recording is an example; the
        # session's own flag (older sessions, no cache) is only a fallback.
        self.app.session.verified_for_training = self.is_training_example(
            self.app.signal.filepath, default=bundle["verified_for_training"])
        self.sync_verified_switch()

        # ── Restore analysis results (DataFrames already deserialised) ───
        self.app.analysis.results         = bundle["results"]
        self.app.analysis.artifact_report = bundle["artifact_report"]
        self.app.analysis.artifact_candidates = bundle["artifact_candidates"]
        self.app.analysis.epoch_df        = bundle["epoch_df"]
        self.app.analysis.rolling_hrv_df  = bundle["rolling_hrv_df"]
        self.app.analysis.windowed_view   = dict(bundle.get("windowed_view") or {})
        self.app.analysis.annotations     = list(bundle["annotations"])
        self.app.analysis.noise_regions   = list(bundle["noise_regions"])
        # Breathing: the decisions, the edits and the settings (the breaths
        # themselves are found again when the tab opens).
        br = bundle.get("breathing") or {}
        self.app.analysis.breathing_review = list(br.get("review", []))
        self.app.analysis.breathing_edits = list(br.get("edits", []))
        self.app.analysis.breathing_settings = br.get("settings")
        self.app.analysis.breathing = None
        self.app.analysis.breathing_detected = None
        refresh_br = getattr(self.app, "_refresh_breathing_tab", None)
        if refresh_br is not None:
            refresh_br()
        # Per-recording wave template (None for older sessions: the saved
        # default is loaded at the next Intervals run).
        self.app.analysis.wave_template   = bundle.get("wave_template")
        # The peaks are re-detected below: any Autonomic result is stale.
        # Its saved parameters are restored (old sessions: unchanged).
        self.app.analysis_ctrl.invalidate_autonomic(peaks_changed=False)
        self.app.analysis_ctrl.apply_autonomic_params(bundle.get("autonomic_params"))
        ectl = getattr(self.app, "event_ctrl", None)
        if ectl is not None:
            ectl.apply_params(bundle.get("event_locked_params"))

        self.app.analysis.t_start = bundle["analysis_t_start"]
        self.app.analysis.t_end   = bundle["analysis_t_end"]
        # The window the restored results were computed on (see
        # restore_session_worker), not necessarily the entries above.
        self.app.analysis.analysed_window = (
            bundle.get("analysed_window") if bundle["results"] is not None else None)
        # Sync analysis window entry widgets with restored values
        if self.app.ent_analysis_t0 is not None:
            self.app.ent_analysis_t0.delete(0, "end")  # type: ignore[union-attr]
            if self.app.analysis.t_start > 0:
                self.app.ent_analysis_t0.insert(0, str(self.app.analysis.t_start))  # type: ignore[union-attr]
        if self.app.ent_analysis_t1 is not None:
            self.app.ent_analysis_t1.delete(0, "end")  # type: ignore[union-attr]
            if self.app.analysis.t_end > 0:
                self.app.ent_analysis_t1.insert(0, str(self.app.analysis.t_end))  # type: ignore[union-attr]

        # ── Restore UI state ─────────────────────────────────────────────
        self.app.ui.nav_pos = bundle["nav_pos"]
        self.app._sync_nav_pos_entry()
        formula = normalize_qtc_formula(bundle.get("qtc_formula", "mitchell"))
        # App state is the formula in effect (survives a UI rebuild, read
        # by the exports and the next session save); the selector mirrors it.
        self.app.analysis.qtc_formula = formula
        if self.app.cb_qtc_formula is not None:
            self.app.cb_qtc_formula.set(QTC_FORMULA_LABELS[formula])
        self._restore_ensemble_beats(bundle.get("ensemble_beats"))
        self._restore_freq_band(bundle.get("freq_band_preset"))
        # Recompute the saved QTc from the saved QT/RR with the restored
        # formula: sessions saved before the QTc formulas were corrected hold
        # values from the old cube-root "Mitchell" (really Fridericia) or
        # from Hodges (all NaN in mice), which both map to the corrected
        # Mitchell formula now.
        _results = self.app.analysis.results
        if _results is not None and _results.get("intervals") is not None:
            try:
                _results["intervals"] = recompute_qtc_column(
                    _results["intervals"], formula)
            except Exception as _exc:
                log.debug("restore QTc recompute failed: %s", _exc, exc_info=True)

        saved_edit = bundle["edit_mode"]
        if saved_edit != self.app.detection.edit_mode:
            self.app._toggle_edit_mode()

        # ── Restore threshold slider and re-apply detection ──────────────
        # Pre-existing bug (found while verifying an unrelated fix, not
        # something introduced this session): this used to read
        # self.app.detection.thresh_amp -- the DERIVED absolute amplitude
        # (e.g. 5.7) -- and feed it back in as if it were the slider
        # fraction (0.01-2.0). Restoring a session therefore set the slider
        # to a wildly out-of-range value and re-ran detection with
        # apply_threshold()'s thresh_frac=5.7, which accepts essentially no
        # peaks (prominence >= 5.7x the local median) -- every restored
        # session silently ended up with 0 accepted peaks. bundle
        # ["thresh_frac"] (see restore_session_worker) is the actual
        # fraction that was on the slider when the session was saved.
        thr = bundle["thresh_frac"]
        if self.app.sl_thr is not None:
            try:
                self.app.sl_thr.set(float(thr))  # type: ignore[union-attr]
                self.app.ent_thr.delete(0, "end")  # type: ignore[union-attr]
                self.app.ent_thr.insert(0, f"{float(thr):.3f}")  # type: ignore[union-attr]
            except Exception as _exc:
                log.debug("restore threshold slider/entry failed: %s", _exc, exc_info=True)

        # ── Resync FILTERS sidebar widgets from the restored FilterParams ──
        # signal.no_filter_mode/.inverted (state) are already set above, and
        # signal_bundle was computed from the saved prepare_params (equal to
        # these widget values unless they were edited after detection) -- but
        # nothing previously wrote ent_lp/ent_hp/sw_notch/sw_filtering/
        # sw_invert_signal/cb_clean back onto the actual widgets, so they'd
        # keep showing whatever was on screen before the restore even though
        # it no longer matches what produced the restored plot.
        fp = bundle.get("filter_params")
        if fp is not None:
            # ent_lp/ent_hp/sw_notch/cb_clean may currently be disabled --
            # sw_filtering defaults OFF at build time and a startup
            # self.after(50, ...) call (app.py:798) dims them before this
            # ever runs. Writing to a disabled CTkEntry/CTkComboBox is a
            # silent no-op, and CTkSwitch.select()/.deselect() explicitly
            # no-op when self._state is DISABLED -- so force them enabled
            # here; _on_filtering_toggle() below then sets the *correct*
            # final enabled/disabled state from the restored fp.no_filter,
            # same as it would after any manual toggle.
            try:
                self.app.ent_lp.configure(state="normal")  # type: ignore[union-attr]
                self.app.ent_lp.delete(0, "end")  # type: ignore[union-attr]
                self.app.ent_lp.insert(0, str(fp.lp))  # type: ignore[union-attr]
                self.app.ent_hp.configure(state="normal")  # type: ignore[union-attr]
                self.app.ent_hp.delete(0, "end")  # type: ignore[union-attr]
                self.app.ent_hp.insert(0, str(fp.hp))  # type: ignore[union-attr]
            except Exception as _exc:
                log.debug("restore filter cutoff entries failed: %s", _exc, exc_info=True)
            # Min / Max R-R as saved: the restored peaks were detected with
            # this min_rr_ms, and [min_rr_ms, max_rr_ms] are the HRV bounds
            # the next Analyze should use (the restored results record the
            # bounds they were computed with in hr["rr_min_ms"/"rr_max_ms"]).
            for attr, val in (("ent_minrr", f"{fp.min_rr_ms:g}"),
                              ("ent_maxrr", max_rr_entry_text(fp.max_rr_ms))):
                w = getattr(self.app, attr, None)
                if w is None:
                    continue
                try:
                    w.configure(state="normal")
                    w.delete(0, "end")
                    w.insert(0, val)
                except Exception as _exc:
                    log.debug("restore %s failed: %s", attr, _exc, exc_info=True)
            for w, val in (
                (self.app.sw_notch, fp.notch_filter),
                (self.app.sw_filtering, not fp.no_filter),
                (self.app.sw_invert_signal, fp.invert_signal),
                (getattr(self.app, "sw_stim_artifacts", None), fp.stim_artifacts),
            ):
                try:
                    if w is None:
                        continue
                    w.configure(state="normal")  # sw_notch may be dimmed; see note above
                    w.select() if val else w.deselect()
                except Exception as _exc:
                    log.debug("restore filter switch failed: %s", _exc, exc_info=True)
            try:
                self.app.cb_clean.configure(state="normal")  # type: ignore[union-attr]
                self.app.cb_clean.set(fp.clean_method)  # type: ignore[union-attr]
            except Exception as _exc:
                log.debug("restore cb_clean failed: %s", _exc, exc_info=True)
            # sw_filtering's value just changed above -- resync the greying
            # of the dependent cutoff/notch/clean-method widgets (and the
            # "Processing" summary) to match, same as the Parameters
            # dialog's Apply path already does. Must run LAST so it's the
            # one setting the final enabled/disabled state.
            try:
                self.app._on_filtering_toggle()
            except Exception as _exc:
                log.debug("restore on_filtering_toggle failed: %s", _exc, exc_info=True)
            self.restore_detection_widgets(fp, bundle.get("filter_keys") or ())
        self.apply_recording_fields(bundle.get("recording_fields"))
        self.restore_fs_entry(fs)

        self.app._run_detection(thr)
        # Re-detection rebuilt the peaks from the full candidate set, which
        # brings back every beat the saved artifact correction removed --
        # re-apply those removals, so the peaks (and the HRV breaks derived
        # from them) match the restored results again.
        n_reapplied = self.app.analysis_ctrl.reapply_artifact_removals()
        if n_reapplied and self.app.lbl_npeaks is not None:
            # after(0): run_detection queued its own (uncorrected) count first
            _n = len(self.app.detection.rpeaks_ok)
            self.app.after(0, lambda: self.app.lbl_npeaks.configure(  # type: ignore[union-attr]
                text=f"Peaks detected: {_n}  (after correction)",
                text_color=GREEN if _n > 10 else RED))

        # Results from older versions did not record which beats the
        # template scored: rebuild those times from the restored peaks so
        # the quality curve, the Poor-shape-match tile and the RR CSV agree
        # (when that cannot be done unambiguously all three leave it out).
        quality_note = self.restore_beat_quality_times(bundle)
        # What the results rest on, relative to these (re-detected) peaks.
        fresh = getattr(self.app, "freshness", None)
        if fresh is not None:
            fresh.stamp_restored(bundle.get("freshness_basis"),
                                 peaks_moved=bool(bundle.get("trace_turned_over")
                                                  or bundle.get("prepare_failed")))
        ui = getattr(self.app, "ui", None)
        if ui is not None:
            ui.computed_at = bundle.get("computed_at")
            ui.peaks_edited_at = bundle.get("peaks_edited_at")
            include = bundle.get("report_include")
            ui.report_include = dict(include) if isinstance(include, dict) else {}

        # ── Enable analysis buttons ──────────────────────────────────────
        self.app._set_save_session_enabled(True)
        self.app._set_result_btns_enabled(
            True, ("btn_run_freq", "btn_run_nonlin", "btn_run_dfa", "btn_run_ivl"))

        n_beats = len(self.app.detection.rpeaks_ok) if self.app.detection.rpeaks_ok is not None else 0
        # The restored results' RR-exclusion disclosure, in orange, as after
        # Analyze (the persistent labels are re-derived below).
        excl_note = (self.app.analysis_ctrl.exclusion_status_note()
                     if self.app.analysis.results is not None else "")
        # Older-version results brought to the current definitions (or a
        # legacy spectrum to re-run), said once here.
        legacy = "; ".join(list(bundle.get("legacy_notes") or [])
                           + ([quality_note] if quality_note else []))
        legacy_note = f"  |  older session: {legacy}" if legacy else ""
        if (bundle.get("breathing") or {}).get("settings_unreadable"):
            legacy_note += "  |  Breathing settings not readable: defaults used"
        if bundle.get("prepare_warning"):
            legacy_note = f"  |  {bundle['prepare_warning']}{legacy_note}"
        if bundle.get("fs_source") == "session":
            # First: the status line is narrow, and every value depends on it.
            legacy_note = (f"  |  {fs} Hz is not in the file: check it "
                           f"(Detect Peaks asks for it){legacy_note}")
        self.app._set_status(
            f"Session restored — {n_beats} beats  |  "
            f"{n_samples / fs:.0f} s recording  |  results ready{excl_note}{legacy_note}",
            ORANGE if (excl_note or legacy_note) else GREEN)

        # ── Render ───────────────────────────────────────────────────────
        self.app._draw_detail(self.app.ui.nav_pos)
        self.app._update_ann_count()
        self.app._update_noise_count()
        # Time course: the frames the session brought back (no-op without),
        # on the mode it was saved on.
        show_mode = getattr(self.app, "_show_time_mode", None)
        if show_mode is not None:
            self.restore_window_ticks(bundle)
            self.app.analysis_ctrl.show_epochs()
            self.app.analysis_ctrl.show_rolling()
            if bundle.get("time_course_mode"):
                show_mode(bundle["time_course_mode"])
        # Restore active tab
        try:
            saved_tab = bundle["current_tab"]
            self.app.tabs.set(saved_tab)
        except Exception as e:
            log.debug("Failed to restore tab from session: %s", e)
        # Compare segments: the setup saved, its comparison re-run on the
        # restored peaks (now if the tab is open, else when it is opened).
        restore_cmp = getattr(self.app, "_restore_compare_setup", None)
        if restore_cmp is not None:
            try:
                restore_cmp(bundle.get("compare_segments"))
            except Exception as exc:
                log.warning("Compare segments setup not restored: %s", exc, exc_info=True)
        if self.app.analysis.results is not None:
            self.app.after(100, self.app._draw_all_results)
            pass  # interpretation removed
            # Analysis-window label (with its RR-exclusion line) and the
            # Frequency / Non-linear labels -- including why a spectrum was
            # withheld (its reason is restored with the hrv_freq attrs).
            self.app.analysis_ctrl.refresh_result_labels(
                freq_done_label="Loaded from session ✓")
        self.app._update_kpis()
        self.update_session_ui(has_session=True, saved_at=saved_at)
        # The experiment the session names (else asked), then: the work
        # restored is the saved one (ecg.ui.unsaved).
        from ecg.ui import experiment_controller
        fields = bundle.get("recording_fields")
        experiment_controller.after_open(
            self.app, (fields or {}).get("project_name") if isinstance(fields, dict) else None)
        unsaved.mark_saved(self.app)

    def restore_fs_entry(self, fs: int) -> None:
        """The Sampling rate field and its source for a restored session. A
        rate never confirmed counts as not entered: Detect Peaks asks."""
        ctrl = getattr(self.app, "signal_ctrl", None)
        if ctrl is None:
            return
        if self.app.signal.fs_source == "file":
            ctrl.apply_detected_fs(fs)
            return
        ctrl._set_fs_entry(str(int(fs)))
        self.app._fs_autofill = str(int(fs)) if self.app.signal.fs_source == "session" else None
        ctrl.show_fs_source()

    def restore_window_ticks(self, bundle: dict) -> None:
        """The metric ticks of Epochs and Sliding as saved, so the next Compute
        keeps the columns on screen (compute_epochs builds its frame from them).
        A session without them: what its frames were computed with, else the
        current ticks stay."""
        view = bundle.get("windowed_view") or {}
        for attr, saved_key, view_key in (("_epoch_metrics", "epoch_metrics", "epochs"),
                                          ("_roll_metrics", "roll_metrics", "rolling")):
            ticks = getattr(self.app, attr, None) or {}
            saved = bundle.get(saved_key)
            if not isinstance(saved, dict):
                active = (view.get(view_key) or {}).get("active")
                saved = {m: m in active for m in ticks} if active else {}
            for metric, on in saved.items():
                cb = ticks.get(metric)
                if cb is not None:
                    cb.select() if on else cb.deselect()

    def restore_beat_quality_times(self, bundle: dict) -> str:
        """Rebuild beat_corr_t_s of restored results from an older version
        (rebuild_beat_corr_times) from the restored peaks inside the
        analysed window and the filtered signal length. Returns a status
        note when the beats scored stay unknown, "" otherwise."""
        r = self.app.analysis.results
        if not r or r.get("beat_corr") is None or r.get("beat_corr_t_s") is not None:
            return ""
        rp = self.app.detection.rpeaks_ok
        flt = self.app.signal.filtered
        fs = self.app.signal.fs
        if rp is not None and flt is not None and fs:
            rp = np.asarray(rp, dtype=np.int64)
            aw = bundle.get("analysed_window") or (0.0, 0.0)
            t0, t1 = float(aw[0] or 0.0), float(aw[1] or 0.0)
            mask = rp / fs >= t0
            if t1 > 0:
                mask &= rp / fs <= t1
            if rebuild_beat_corr_times(r, len(flt), rp[mask], fs):
                log.info("Session restore: beat-quality times rebuilt")
                return ""
        log.info("Session restore: beat-quality times unknown")
        # beat_quality_times / noisy_time_pct then still pair by position
        # when no edge beat was left out (exact); otherwise they are empty.
        return "beat-quality times not recorded (re-run Analyze for the quality curve)"

    def current_filter_params_dict(self) -> dict:
        """Return a serialisable filter-params dict, reading from widgets if available.

        Safe to call at any point — uses FilterParams defaults for any widget
        not yet built (e.g. during early startup or after a rebuild).
        """
        try:
            # Happy path: all widgets are built and readable
            fp = FilterParams.from_widgets(self.app)
            # Preserve the last-used no_filter state from self in case the
            # toggle widget is temporarily inconsistent during a rebuild.
            fp = dataclasses.replace(fp, no_filter=self.app.signal.no_filter_mode)
            return fp.to_dict()
        except Exception:
            # Widget not yet built — return safe defaults carrying known state
            return FilterParams(no_filter=self.app.signal.no_filter_mode).to_dict()

    def safe_get_tab(self) -> str:
        """Return the current tab name, or 'Detection' if not yet built."""
        try:
            return self.app.tabs.get()
        except Exception:
            return TAB_DETECTION

    def collect_session_state(self) -> dict:
        """Gather all serialisable app state into a flat dict.

        Signal arrays (signal_flt, signal_raw_norm, all_cands, all_proms) are
        intentionally NOT stored.  They are derived entirely from the .mat file
        and the filter parameters; _restore_session_worker re-runs
        _compute_preview_bundle to reconstruct them in < 2 s.  This keeps session
        files small (< 200 KB for a typical recording) regardless of recording length.

        Previously (v3) the session stored the full filtered signal as a Python
        list (~58 MB for 10 min at 2 kHz, ~346 MB for 1 h), making auto-save
        impractical and restore slow.
        """
        state: dict = {
            "saved_at":        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "fs":              int(self.app.signal.fs),
            "fs_source":       getattr(self.app.signal, "fs_source", None),
            "threshold":       float(self.app.detection.thresh_amp),
            # The actual slider fraction, saved separately from the derived
            # amplitude above (see restore_session_worker's thresh_frac
            # comment for why conflating the two broke session restore).
            "threshold_frac":  float(self.app.sl_thr.get()) if self.app.sl_thr is not None else 0.5,
            "manual_excluded": list(self.app.detection.manual_excluded),
            "manual_added":    list(self.app.detection.manual_added),
            "no_filter_mode":  self.app.signal.no_filter_mode,
            "signal_inverted": self.app.signal.inverted,
            "verified_for_training": self.app.session.verified_for_training,
            # Filter params — use FilterParams.from_widgets so the field list
            # is maintained in a single place.  Falls back to defaults for any
            # widget that hasn't been built yet (e.g. called during startup).
            "filter_params":   self.current_filter_params_dict(),
            # Beat count stored for the restore-dialog display only
            "n_beats":         len(self.app.detection.rpeaks_ok) if self.app.detection.rpeaks_ok is not None else 0,
            # UI state that must survive a session restore
            "nav_pos":         self.app.ui.nav_pos,
            "edit_mode":       self.app.detection.edit_mode,
            "current_tab":     self.safe_get_tab(),
            "qtc_formula":    normalize_qtc_formula(self.app._qtc_formula()),
            "ensemble_beats": self.app.analysis_ctrl.ensemble_beats(),
            "freq_band_preset": getattr(self.app.analysis, "freq_band_preset", None),
            "analysis_t_start": self.app.analysis.t_start,
            "analysis_t_end":   self.app.analysis.t_end,
        }
        # What the signal / peaks were prepared with (filters, crop) -- the
        # restore re-prepares from it, so the results keep their provenance.
        prep = getattr(self.app.signal, "prepare_params", None)
        if prep is not None:
            state["prepare_params"] = dict(prep)
        if self.app.analysis.results is not None:
            state["results"] = _serialise_results(self.app.analysis.results)
            # The window the results were computed on (the entries above
            # can have been applied since without re-running Analyze).
            aw = self.app.analysis.analysed_window
            if aw is not None:
                state["analysed_window"] = [float(aw[0] or 0.0), float(aw[1] or 0.0)]
        # Only the removals still in effect on the current peaks: restore
        # re-detects the peaks and re-applies these, so it must not remove
        # beats that have come back since (threshold change, re-detection).
        artifact_report = self.app.analysis_ctrl.current_artifact_report()
        if artifact_report is not None:
            state["artifact_report"] = artifact_report
        if self.app.analysis.artifact_candidates:
            state["artifact_candidates"] = self.app.analysis.artifact_candidates
        if self.app.analysis.epoch_df is not None and not self.app.analysis.epoch_df.empty:
            state["epoch_df"] = self.app.analysis.epoch_df.to_dict(orient="list")
        if self.app.analysis.rolling_hrv_df is not None and not self.app.analysis.rolling_hrv_df.empty:
            state["rolling_hrv_df"] = self.app.analysis.rolling_hrv_df.to_dict(orient="list")
        if self.app.analysis.windowed_view:
            state["windowed_view"] = self.app.analysis.windowed_view
        for attr, key in (("_epoch_metrics", "epoch_metrics"), ("_roll_metrics", "roll_metrics")):
            ticks = getattr(self.app, attr, None)
            if ticks:
                state[key] = {m: bool(cb.get()) for m, cb in ticks.items()}
        fresh = getattr(self.app, "freshness", None)
        if fresh is not None:
            state["freshness_basis"] = fresh.saved_basis()
        ui = getattr(self.app, "ui", None)
        if ui is not None:
            state["computed_at"] = ui.computed_at
            state["peaks_edited_at"] = ui.peaks_edited_at
            state["report_include"] = ui.report_include
            state["time_course_mode"] = ui.time_course_mode
        if self.app.analysis.annotations:
            state["annotations"] = self.app.analysis.annotations
        if self.app.detection.checked_places:
            state["checked_places"] = self.app.detection.checked_places
        if self.app.analysis.noise_regions:
            state["noise_regions"] = self.app.analysis.noise_regions
        br = breathing_to_session(self.app.analysis)
        if br:
            state["breathing"] = br
        # The recording's wave template: restoring the session restores the
        # windows (and provenance) its delineation used / will use.
        if self.app.analysis.wave_template is not None:
            state["wave_template"] = self.app.analysis.wave_template.to_dict()
        # Autonomic parameters (window, method, ks, kp, LF/HF) as
        # entered; the result itself is cheap to recompute and not saved.
        state["autonomic_params"] = self.app.analysis_ctrl.autonomic_widget_params()
        ectl = getattr(self.app, "event_ctrl", None)
        if ectl is not None:
            state["event_locked_params"] = ectl.widget_params()
        state["recording_fields"] = self.recording_fields()
        # Compare segments: rows, block, reference, view, jitter and the
        # windows of the comparison shown (re-run on restore, not stored).
        snap_cmp = getattr(self.app, "_compare_setup_snapshot", None)
        if snap_cmp is not None:
            try:
                cmp_setup = snap_cmp()
            except Exception as exc:
                log.debug("compare setup not saved: %s", exc, exc_info=True)
                cmp_setup = None
            if cmp_setup is not None:
                state["compare_segments"] = cmp_setup
        return state

    # FilterParams.to_dict's detection_method key -> the Method combobox label.
    _METHOD_LABELS = {"auto": "Auto (NeuroKit2)", "sg_derivative": "SG + Derivative",
                      "wavelet": "Wavelet (CWT)", "envelope_max": "Envelope Max",
                      "pan_tompkins": "Pan-Tompkins (mouse)",
                      "ml": "ML Detector"}

    def restore_detection_widgets(self, fp: FilterParams, saved_keys) -> None:
        """The FilterParams widgets the restore above does not write: method,
        SG target fs, auto-correction, channel, rate and crop, as saved (the
        signal itself is re-prepared from prepare_params either way). Only the
        keys the session holds: an older one leaves the others as they are."""
        keys = set(saved_keys)
        dm = FilterParams(detection_method=fp.detection_method).to_dict()["detection_method"]
        cb = getattr(self.app, "cb_det_method", None)
        if "detection_method" in keys and cb is not None:
            label = self._METHOD_LABELS[dm]
            cb.set(label)
            self.app._on_det_method_change(label)
        for key, attr, val in (("sg_target_fs", "ent_sg_target_fs", str(fp.sg_target_fs)),
                               ("channel", "ent_channel", fp.channel),
                               ("fs", "ent_fs", str(fp.fs)),
                               ("t_start", "ent_t_start", f"{fp.t_start:g}"),
                               ("t_end", "ent_t_end", f"{fp.t_end:g}")):
            w = getattr(self.app, attr, None)
            if key not in keys or w is None:
                continue
            try:
                w.delete(0, "end")
                w.insert(0, val)
            except Exception as exc:
                log.debug("restore %s failed: %s", attr, exc, exc_info=True)
        sw = getattr(self.app, "sw_artifact", None)
        if "artifact_correction" in keys and sw is not None:
            sw.select() if fp.artifact_correction else sw.deselect()

    # Settings of the Recording sheet / Filters popover that FilterParams
    # does not hold (it holds the ones the signal and the peaks depend on).
    # Absent from sessions saved before: the widgets then keep their values.
    _RECORDING_ENTRIES = (("subject", "ent_subject"), ("sex", "ent_sex"),
                          ("sg_window_ms", "ent_sg_window_ms"))
    # Entries the file name fills (SignalController.autofill_subject_from_name)
    # -> the app attribute holding the value it put there.
    _AUTOFILL_MARKERS = {"ent_subject": "_subject_autofill", "ent_sex": "_sex_autofill"}

    def recording_fields(self) -> dict:
        out: dict = {}
        for key, attr in self._RECORDING_ENTRIES:
            w = getattr(self.app, attr, None)
            if w is not None:
                out[key] = w.get()
        sw = getattr(self.app, "sw_show_raw", None)
        if sw is not None:
            out["show_raw"] = bool(sw.get())
        ent = getattr(self.app, "ent_project_name", None)
        if ent is not None:
            out["project_name"] = ent.get()
        return out

    def _channel_digits(self) -> "str | None":
        """The digits of the open channel's name, as the old subject-from-
        channel rule joined them (SignalController.on_preview_done)."""
        ch = getattr(getattr(self.app, "signal", None), "channel", None)
        if not ch:
            ent = getattr(self.app, "ent_channel", None)
            try:
                ch = ent.get() if ent is not None else None
            except Exception:
                ch = None
        if not ch:
            return None
        name = re.sub(r"\[\d+\]$", "", str(ch))
        return "".join(c for c in name if c.isdigit()) or None

    def apply_recording_fields(self, fields: object) -> None:
        """Write recording_fields() back; anything missing or unreadable keeps
        the widget's current value."""
        if not isinstance(fields, dict):
            return
        for key, attr in self._RECORDING_ENTRIES:
            w = getattr(self.app, attr, None)
            val = fields.get(key)
            if w is None or not isinstance(val, str):
                continue
            marker = self._AUTOFILL_MARKERS.get(attr)
            try:
                if marker is not None:
                    cur = w.get().strip()
                    auto = getattr(self.app, marker, None)
                    # A session saved with the placeholder (or no sex) does
                    # not erase what the file name just gave.
                    empty = (not val.strip() or (attr == "ent_subject"
                                                 and is_default_subject(val)))
                    if empty and auto and cur == auto:
                        continue
                    # Sessions saved before the file-name rule may hold the
                    # channel's digits ("Baseline_STIM_BNST_206_Ch6" ->
                    # 2066), which the old channel rule put there: the
                    # subject the file name just gave wins over them.
                    if (attr == "ent_subject" and auto and cur == auto
                            and val.strip() != auto
                            and val.strip() == self._channel_digits()):
                        continue
                w.delete(0, "end")
                if val:
                    w.insert(0, val)
                if marker is not None:
                    # The recording's own value: the next file opened may
                    # replace it, as one read from the file name.
                    setattr(self.app, marker, val.strip() or None)
            except Exception as exc:
                log.debug("restore %s failed: %s", attr, exc, exc_info=True)
        sw = getattr(self.app, "sw_show_raw", None)
        if sw is not None and isinstance(fields.get("show_raw"), bool):
            sw.select() if fields["show_raw"] else sw.deselect()
            self.app.ui.show_raw = fields["show_raw"]
        # The project spans many recordings: the session's fills an empty
        # entry, never replaces the one being worked under.
        ent = getattr(self.app, "ent_project_name", None)
        project = fields.get("project_name")
        if ent is not None and isinstance(project, str) and project and not ent.get().strip():
            try:
                ent.insert(0, project)
                self.app._on_project_name_change()
            except Exception as exc:
                log.debug("restore project name failed: %s", exc, exc_info=True)

    @staticmethod
    def is_training_example(filepath: "str | None", default: bool = False) -> bool:
        """Whether *filepath* has a cached training example. *default* when it
        cannot be told (no file)."""
        if not filepath:
            return default
        from ecg.io.session import _file_fingerprint
        return training_example_state(_file_fingerprint(filepath), None) != "absent"

    def add_training_example(self) -> None:
        """Add the open recording to the ML training examples, now: caches its
        corrected R-peaks as training data (or replaces the cached ones after
        the peaks were edited) and sets the registry's verified flag.

        Needs no .ecgsession file or export stats. Runs in the background via
        _start_async: feature extraction over the whole signal is the single
        most expensive step of the ML feature, so it must not freeze the UI.
        """
        if self.app.signal.filepath is None:
            messagebox.showwarning("No file", "Open a file first.")
            return
        if (self.app.signal.filtered is None or self.app.detection.rpeaks_ok is None
                or len(self.app.detection.rpeaks_ok) == 0):
            messagebox.showwarning("Not ready", "Detect the peaks first (any method).")
            return

        # Snapshot on the main thread rather than letting the worker read
        # self.app.signal/self.app.detection live -- if the user opens a
        # different file while this worker is still running,
        # reset_for_new_file() nulls those attributes out mid-save.
        filepath  = self.app.signal.filepath
        filtered  = self.app.signal.filtered
        fs        = self.app.signal.fs
        rpeaks_ok = self.app.detection.rpeaks_ok
        gen = getattr(self.app, "_generation", 0)
        updating = self.is_training_example(filepath)

        self.app._start_async(
            self.app.btn_ml_example, "Saving…",
            "Updating the training example…" if updating else "Adding the training example…",
            lambda: self.save_for_training_worker(filepath, filtered, fs, rpeaks_ok),
            lambda result: self.on_save_for_training_done(result, gen=gen, updated=updating),
            pass_result=True,
        )

    # Former name (the "📥 Save for training" button).
    save_for_training_only = add_training_example

    def save_for_training_worker(
        self, filepath: str, filtered: np.ndarray, fs: int, rpeaks_ok: np.ndarray,
    ) -> dict:
        """Background worker for add_training_example -- no widget access."""
        def _prog(pct: int, msg: str) -> None:
            self.app.after(0, lambda p=pct, m=msg: self.app._set_progress(p, m))

        from ecg.io.session import _file_fingerprint
        fp = _file_fingerprint(filepath)
        n_cand = save_training_sample(
            fp, filtered, fs, rpeaks_ok, progress_cb=_prog, source_path=filepath)
        registry_ok = not _DB_AVAILABLE or set_verified(filepath, True) is not False
        return {"n_cand": n_cand, "n_peaks": int(len(rpeaks_ok)), "registry_ok": registry_ok}

    def on_save_for_training_done(self, result: dict, gen: "int | None" = None,
                                  updated: bool = False) -> None:
        """Main thread: sync state/widgets after save_for_training_worker.

        *gen*: the recording it was saved for (None: no check). Another file
        opened meanwhile must not get that file's verified flag."""
        n_peaks = result.get("n_peaks")
        what = f"{n_peaks} peaks" if n_peaks is not None else f"{result['n_cand']} candidates"
        if gen is not None and recording_changed(
                self.app, gen, "Training example",
                msg=f"Training example saved ({what}), for the recording open "
                    "before this one."):
            self.app.refresh_ml_status()
            return
        self.app.session.verified_for_training = True
        self.sync_verified_switch()
        self.app.refresh_ml_status()
        self.app._set_status(
            f"{'Training example updated' if updated else 'Added to the training examples'}"
            f" — {what}. Retrain the model (Train model…) to use it."
            + ("" if result.get("registry_ok", True) else f"  |  {REGISTRY_FAILED}"),
            GREEN if result.get("registry_ok", True) else ORANGE)

    def remove_training_example(self, confirm: bool = True) -> bool:
        """Take the open recording out of the training examples: deletes its
        cached .npz and clears the registry flag, after a confirmation."""
        filepath = self.app.signal.filepath
        if filepath is None:
            return False
        if getattr(self.app, "_async_busy", False):
            # A running Add / Update / Save Session may be writing this very
            # example: it would write it back (and set the flag) after the
            # removal. The buttons are disabled meanwhile; this is the guard.
            self.app._set_status(BUSY_MESSAGE, ORANGE)
            return False
        if confirm and not messagebox.askyesno(
                "Remove training example",
                f"Remove {Path(filepath).name} from the ML training examples?\n\n"
                "Its corrected peaks stay in the recording and its session; the "
                "model changes only when you train it again.", icon="warning"):
            return False
        from ecg.io.session import _file_fingerprint
        delete_training_sample(_file_fingerprint(filepath))
        registry_ok = not _DB_AVAILABLE or set_verified(filepath, False) is not False
        self.app.session.verified_for_training = False
        self.sync_verified_switch()
        self.app.refresh_ml_status()
        self.app._set_status(
            f"{Path(filepath).name} removed from the training examples."
            + ("" if registry_ok else f"  |  {REGISTRY_FAILED}"),
            MUTED if registry_ok else ORANGE)
        return True

    def save_session(self, then: "Optional[Callable[[], None]]" = None) -> None:
        """Serialise full analysis state to a .ecgsession cache file and update registry.

        *then*: run on the main thread once the session is written (the
        "Save the session?" question before leaving a recording,
        ecg.ui.unsaved); not run when the save fails or another recording
        was opened meanwhile.

        collect_session_state() reads widget values, so it must stay on
        the main thread; everything after that point (JSON write, sqlite
        upsert, ML training-cache refresh) only touches plain self.app.*
        dataclass state, so it runs in a background thread via
        _start_async -- mirroring the _preview_worker / _on_preview_done
        split. This used to run entirely on the main thread and would
        visibly freeze the UI, worst case when the recording is a training
        example whose peaks changed: save_training_sample() runs full-signal
        candidate generation + feature extraction inline, which is the
        single most expensive step in this whole feature.
        """
        if self.app.signal.filepath is None:
            messagebox.showwarning("No file", "Open a file first.")
            return
        if self.app.signal.filtered is None:
            messagebox.showwarning("Not ready", "Click Detect Peaks first.")
            return

        state = self.collect_session_state()   # main-thread widget reads
        # The work this save holds: an edit made while it is written stays
        # unsaved (ecg.ui.unsaved), not counted as saved by its end.
        saved_work = unsaved.fingerprint(unsaved.work_state(self.app))

        # Snapshot on the main thread rather than letting the worker read
        # self.app.signal live -- if the user opens a different file while
        # this worker is still running, reset_for_new_file() nulls these
        # attributes out mid-save.
        filepath = self.app.signal.filepath
        filtered = self.app.signal.filtered
        project_name = (self.app.ent_project_name.get().strip()
                         if self.app.ent_project_name is not None else "")
        # Everything else the worker reads (registry stats, notes, verified
        # flag, the peaks of the training sample), for the same reason: read
        # live, a file opened mid-save gave this file's registry row the new
        # file's notes / flag / no stats, and deleted its training sample.
        snap = self.save_snapshot()
        gen = getattr(self.app, "_generation", 0)

        self.app._start_async(
            self.app.btn_save_session, "Saving…", "Saving session…",
            lambda: self.save_session_worker(state, filepath, filtered, project_name, snap),
            lambda result: self.on_save_session_done(result, gen=gen, then=then,
                                                     saved_work=saved_work),
            pass_result=True,
        )

    def save_snapshot(self) -> dict:
        """Main thread: the app state save_session_worker needs besides the
        session dict -- references only (each is reassigned, never mutated in
        place, when the recording changes)."""
        sig = self.app.signal
        results = self.app.analysis.results
        return {
            "results":   dict(results) if results else None,
            "n_time":    len(sig.time) if sig.time is not None else None,
            "fs":        sig.fs,
            "rpeaks_ok": self.app.detection.rpeaks_ok,
            "notes":     self.app.session.recording_notes,
            "verified":  self.app.session.verified_for_training,
        }

    def save_session_worker(self, state: dict, filepath: str, filtered: np.ndarray,
                             project_name: str = "", snap: "dict | None" = None) -> dict:
        """Background worker for save_session -- MUST NOT touch Tkinter widgets.

        *snap* is save_snapshot() taken on the main thread when the save
        started (None: taken now, for a caller already on the main thread)."""
        if snap is None:
            snap = self.save_snapshot()
        results, rpeaks_ok, fs = snap["results"], snap["rpeaks_ok"], snap["fs"]

        def _prog(pct: int, msg: str) -> None:
            self.app.after(0, lambda p=pct, m=msg: self.app._set_progress(p, m))

        _prog(5, "Writing session file…")
        out_path = save_session(filepath, state)

        from ecg.io.session import _file_fingerprint
        fp = _file_fingerprint(filepath)

        # ── SQLite registry upsert ────────────────────────────────────
        registry_ok = True
        if _DB_AVAILABLE:
            _prog(20, "Updating registry…")
            _stats: dict = {}
            _rr_sparkline = None
            if results:
                _rdf = results.get("rr_df")
                # "hrv_time" is the results key used everywhere else in the
                # app (plot_controller.py, export_controller.py) -- this
                # site read the nonexistent "hrv_td" instead, so sdnn/rmssd
                # were silently never written to the registry.
                _hrv = results.get("hrv_time")
                if _rdf is not None and len(_rdf):
                    # 60000 / mean NN -- the app-wide mean-HR definition
                    _stats["hr_mean"] = mean_hr_bpm(_rdf["RR_ms"].to_numpy(dtype=float))
                    # Downsampled here (already on the background thread,
                    # and rr_df is already in memory) so the Recent-
                    # recordings popup can draw its sparkline straight from
                    # this row instead of re-opening and deserializing the
                    # full .ecgsession file per row. Same 200-point cap
                    # make_sparkline() itself applies, done once at save
                    # time rather than once per popup-open.
                    if "RR_ms" in _rdf.columns:
                        _rr_vals = _rdf["RR_ms"].to_numpy()
                        _rr_vals = _rr_vals[np.isfinite(_rr_vals)]
                        if len(_rr_vals) > 200:
                            _idx = np.linspace(0, len(_rr_vals) - 1, 200).astype(int)
                            _rr_vals = _rr_vals[_idx]
                        if len(_rr_vals) >= 2:
                            _rr_sparkline = [round(float(v), 2) for v in _rr_vals]
                if _hrv is not None and "HRV_SDNN" in _hrv.columns:
                    _stats["sdnn"]  = float(_hrv["HRV_SDNN"].values[0])
                if _hrv is not None and "HRV_RMSSD" in _hrv.columns:
                    _stats["rmssd"] = float(_hrv["HRV_RMSSD"].values[0])
                if snap["n_time"] is not None and fs:
                    _stats["duration_s"] = float(snap["n_time"]) / fs
                if rpeaks_ok is not None:
                    _stats["n_peaks"] = int(len(rpeaks_ok))
            registry_ok = upsert_recording(
                filepath=filepath,
                fingerprint=fp,
                session_path=str(out_path),
                stats=_stats,
                notes=snap["notes"],
                verified_for_training=snap["verified"],
                project_name=project_name,
                rr_sparkline=_rr_sparkline,
            )

        # ── ML training-data cache ─────────────────────────────────────
        # Save Session never adds or removes a training example (that is
        # the panel's one button). It only keeps an existing example in
        # sync: when the recording is one and its peaks were edited since
        # it was cached (or the cache predates storing the peaks), the
        # cached sample is refreshed with the peaks being saved.
        n_cand = None
        try:
            if snap["verified"] and rpeaks_ok is not None and len(rpeaks_ok):
                if training_example_state(fp, rpeaks_ok) in ("changed", "unknown"):
                    n_cand = save_training_sample(
                        fp, filtered, fs, rpeaks_ok, progress_cb=_prog,
                        source_path=filepath)
                    log.info("ML training example refreshed for %s (%d candidates)",
                              filepath, n_cand)
        except Exception as exc:
            log.warning("ML training-data cache update failed: %s", exc)

        _prog(100, "Done")
        return {"out_path": out_path, "saved_at": state["saved_at"],
                "registry_ok": registry_ok is not False}

    def on_save_session_done(self, result: dict, gen: "int | None" = None,
                             then: "Optional[Callable[[], None]]" = None,
                             saved_work: "Optional[str]" = None) -> None:
        """Main thread: write UI state after save_session_worker completes.

        *gen*: the recording the save started on (None: no check). The save
        is done either way; another file opened meanwhile keeps its own
        dirty flag and session label."""
        if gen is not None and recording_changed(
                self.app, gen, "Save Session",
                msg=f"Session saved — {Path(result['out_path']).name} "
                    "(the recording open before this one)"
                    + ("" if result.get("registry_ok", True) else f"  |  {REGISTRY_FAILED}")):
            self.app.refresh_ml_status()
            return
        self.app.session.dirty = False
        self.update_session_ui(has_session=True, saved_at=result["saved_at"])
        self.app.refresh_ml_status()
        name = Path(result["out_path"]).name
        if result.get("registry_ok", True):
            self.app._set_status(f"Session saved — {name}", GREEN)
        else:
            self.app._set_status(f"Session saved — {name}  |  {REGISTRY_FAILED}", ORANGE)
        if saved_work is not None:
            self.app._saved_work = saved_work     # what was written, not what is now
        else:
            unsaved.mark_saved(self.app)
        if then is not None:
            # Edited while the session was written: ask again rather than
            # leave with the edit unsaved.
            self.app.after_idle(lambda: unsaved.leave(self.app, "going on", then)
                                if unsaved.has_unsaved_work(self.app) else then())

    def delete_session(self) -> None:
        """Delete the session cache file for the current file."""
        if self.app.signal.filepath is None:
            return
        deleted = delete_session(self.app.signal.filepath)
        if deleted:
            self.update_session_ui(has_session=False)
            self.app._set_status("Session cache deleted.", MUTED)
        else:
            self.app._set_status("No session cache to delete.", MUTED)

    def sync_verified_switch(self) -> None:
        """Reflect the open recording's training-example state on the ML
        section's button (Add / ✓ In training examples — Remove / Update).

        Called after loading a file, restoring a session or a UI rebuild,
        since the widget must not carry over the previous recording's state.
        Never changes the state it mirrors.
        """
        refresh = getattr(self.app, "_refresh_ml_example", None)
        if refresh is None:
            return
        try:
            refresh(force=True)
        except Exception as exc:
            log.debug("sync_verified_switch failed: %s", exc)

    def sync_edit_mode_widgets(self) -> None:
        """Reflect detection.edit_mode / edit_free_placement on the Edit Peaks
        and Free Placement buttons and the click hint (same looks as
        DetectionController.toggle_edit_mode / toggle_free_placement).

        Called after a UI rebuild: the buttons are recreated OFF and the
        hint unpacked, whatever the live modes are.
        """
        det = self.app.detection
        btn = getattr(self.app, "btn_edit_mode", None)
        hint = getattr(self.app, "lbl_edit_hint", None)
        try:
            if btn is not None:
                if det.edit_mode:
                    btn.configure(text="Edit Mode ON", **toggle_style(True, warn=True))
                else:
                    btn.configure(text="Edit Peaks", **toggle_style(False))
            if hint is not None:
                if det.edit_mode:
                    hint.pack(side="left", padx=(4, 0))
                else:
                    hint.pack_forget()
        except Exception as exc:
            log.debug("sync edit-mode widgets failed: %s", exc, exc_info=True)
        btn_fp = getattr(self.app, "btn_free_placement", None)
        if btn_fp is None:
            return
        try:
            if det.edit_free_placement:
                btn_fp.configure(text="Free Placement ON",
                                 **toggle_style(True, warn=True))
            else:
                btn_fp.configure(text="Free Placement", **toggle_style(False))
        except Exception as exc:
            log.debug("sync free-placement button failed: %s", exc, exc_info=True)

    def sync_filter_preview_switch(self) -> None:
        """Reflect ui.filter_preview_on on the Preview filtering switch: the
        overlay is drawn from that flag, so a switch rebuilt OFF over a live
        overlay took two clicks to remove it."""
        sw = getattr(self.app, "sw_filter_preview", None)
        if sw is None:
            return
        try:
            if self.app.ui.filter_preview_on:
                sw.select()
            else:
                sw.deselect()
        except Exception as exc:
            log.debug("sync_filter_preview_switch failed: %s", exc)

    def update_session_ui(self, has_session: bool,
                           saved_at: str = "") -> None:
        """Update the session info label and button states."""
        if self.app.lbl_session_info is None:
            return
        if has_session and saved_at:
            self.app.lbl_session_info.configure(  # type: ignore[union-attr]
                text=f"✓ Session saved  {saved_at}", text_color=GREEN)
        elif has_session:
            self.app.lbl_session_info.configure(  # type: ignore[union-attr]
                text="✓ Session file exists for this recording", text_color=GREEN)
        else:
            self.app.lbl_session_info.configure(  # type: ignore[union-attr]
                text="No session saved for this file", text_color=MUTED)
        # Update wave template info label. A new recording has no template
        # yet (reset_for_new_file): show the one its next Intervals run
        # would start from -- never the previous recording's -- without
        # assigning it.
        if self.app.lbl_template_info is not None:
            wt = self.app.analysis.wave_template
            if wt is not None:
                self.app.lbl_template_info.configure(  # type: ignore[union-attr]
                    text=template_info_text(wt),
                    text_color=MUTED if wt.source == "default" else GREEN)
            else:
                self.app.lbl_template_info.configure(  # type: ignore[union-attr]
                    text=pending_template_info_text(), text_color=MUTED)

    # Widgets a UI rebuild (theme toggle) snapshots and restores, wherever
    # they live: Recording sheet, detection bar, Filters popover, context
    # strip (analysis window), quality panel, tabs.
    _SNAPSHOT_ENTRIES = (
        "ent_project_name", "ent_channel", "ent_subject", "ent_sex", "ent_fs", "ent_t_start",
        "ent_t_end", "ent_lp", "ent_hp", "ent_minrr", "ent_maxrr",
        "ent_epoch", "ent_overlap", "ent_roll_win", "ent_roll_step",
        "ent_thr", "ent_window", "ent_analysis_t0", "ent_analysis_t1",
        "ent_sg_target_fs", "ent_sg_window_ms", "ent_entropy_cap")
    # sw_permissive lives only in its widget (read at Measure intervals), so
    # it must be carried over or a rebuild silently returns to strict bounds.
    # sw_filter_preview and the ML training-example button are not listed:
    # they mirror state (ui / training cache) and are re-synced from it by
    # restore_ui_state.
    _SNAPSHOT_SWITCHES = ("sw_show_raw", "sw_filtering", "sw_notch", "sw_invert_signal",
                          "sw_stim_artifacts",
                          "sw_artifact", "sw_epoch", "sw_permissive")

    def snapshot_ui_state(self) -> dict:
        """Capture all editable widget values before a UI rebuild."""
        s: dict = {}
        for attr in self._SNAPSHOT_ENTRIES:
            try:
                s[attr] = getattr(self.app, attr).get()
            except Exception:
                s[attr] = ""
        for attr in self._SNAPSHOT_SWITCHES:
            try:
                s[attr] = bool(getattr(self.app, attr).get())
            except Exception:
                s[attr] = False
        for attr in ("_roll_metrics", "_epoch_metrics"):
            try:
                s[attr] = {m: bool(cb.get()) for m, cb in getattr(self.app, attr).items()}
            except Exception:
                s[attr] = {}
        try:
            s["sl_thr"] = float(self.app.sl_thr.get())  # type: ignore[union-attr]
        except Exception:
            s["sl_thr"] = 0.5
        try:
            s["cb_clean"] = self.app.cb_clean.get()  # type: ignore[union-attr]
        except Exception:
            s["cb_clean"] = "none"
        try:
            s["cb_det_method"] = self.app.cb_det_method.get() if self.app.cb_det_method is not None else "SG + Derivative"
        except Exception:
            s["cb_det_method"] = "SG + Derivative"
        try:
            s["current_tab"] = self.app.tabs.get()
        except Exception:
            s["current_tab"] = TAB_DETECTION
        s["edit_mode"] = self.app.detection.edit_mode
        s["nav_pos"]   = self.app.ui.nav_pos
        s["rrhr_strip_visible"] = self.app.ui.rrhr_strip_visible
        s["show_spike_markers"] = self.app.ui.show_spike_markers
        # Autonomic parameters as typed (even before a Compute) -- read
        # tolerantly, an unreadable entry keeps the stored value.
        try:
            s["autonomic_params"] = self.app.analysis_ctrl.autonomic_widget_params()
        except Exception as exc:
            log.debug("snapshot autonomic params failed: %s", exc, exc_info=True)
        try:
            ectl = getattr(self.app, "event_ctrl", None)
            if ectl is not None:
                s["event_locked_params"] = ectl.widget_params()
        except Exception as exc:
            log.debug("snapshot event-locked params failed: %s", exc, exc_info=True)
        # Compare segments rows typed (and the comparison shown): the
        # rebuilt tab would start from its defaults otherwise.
        try:
            snap_cmp = getattr(self.app, "_compare_setup_snapshot", None)
            if snap_cmp is not None:
                s["compare_segments"] = snap_cmp()
        except Exception as exc:
            log.debug("snapshot compare setup failed: %s", exc, exc_info=True)
        return s

    def restore_ui_state(self, s: dict) -> None:
        """Restore widget values captured before a UI rebuild."""
        for attr in self._SNAPSHOT_ENTRIES:
            val = s.get(attr)
            if val is None:
                continue
            try:
                w = getattr(self.app, attr, None)
                if w is None:
                    continue
                restore_entry(w, val)
            except Exception as _exc:
                log.debug("_restore_ui_state entry %s: %s", attr, _exc)
        # ent_project_name's restored text doesn't auto-propagate to its top-
        # bar mirror label (that label was just rebuilt fresh at "—") --
        # explicitly resync it, same as the file-info/peak-count labels below.
        self.app._on_project_name_change()
        self.app._update_topbar_filename()

        for attr in ("_roll_metrics", "_epoch_metrics"):
            for metric, on in (s.get(attr) or {}).items():
                cb = (getattr(self.app, attr, None) or {}).get(metric)
                if cb is not None:
                    cb.select() if on else cb.deselect()
        for attr in self._SNAPSHOT_SWITCHES:
            if attr not in s:
                continue        # a snapshot older than the switch
            try:
                w = getattr(self.app, attr)
                if s.get(attr):
                    w.select()
                else:
                    w.deselect()
            except Exception as _exc:
                log.debug("restore switch '%s' failed: %s", attr, _exc, exc_info=True)

        try:
            self.app.sl_thr.set(float(s.get("sl_thr", 0.5)))  # type: ignore[union-attr]
        except Exception as _exc:
            log.debug("restore sl_thr failed: %s", _exc, exc_info=True)
        try:
            self.app.cb_clean.set(s.get("cb_clean", "none"))  # type: ignore[union-attr]
        except Exception as _exc:
            log.debug("restore cb_clean failed: %s", _exc, exc_info=True)
        # Resync FILTER SETTINGS greying + the "Processing" summary now that
        # sw_filtering/sw_notch/cb_clean are all back to their saved values.
        try:
            self.app._on_filtering_toggle()
        except Exception as _exc:
            log.debug("restore _on_filtering_toggle failed: %s", _exc, exc_info=True)
        try:
            if self.app.cb_det_method is not None:
                dm = s.get("cb_det_method", "SG + Derivative")
                if str(dm).startswith("SG + Derivative"):
                    dm = "SG + Derivative"     # was "SG + Derivative (10 kHz)"
                self.app.cb_det_method.set(dm)
                self.app._on_det_method_change(dm)
        except Exception as _exc:
            log.debug("cb_det_method restore: %s", _exc)
        try:
            self.app.tabs.set(s.get("current_tab", TAB_DETECTION))
        except Exception as _exc:
            log.debug("restore current_tab failed: %s", _exc, exc_info=True)
        # Re-apply non-widget state
        self.app.ui.nav_pos  = float(s.get("nav_pos",  0.0))
        saved_rrhr_visible = bool(s.get("rrhr_strip_visible", False))
        if saved_rrhr_visible != self.app.ui.rrhr_strip_visible:
            self.app._toggle_rrhr_strip()
        # "left_panel_collapsed" / "right_panel_collapsed" of a snapshot taken
        # with the sidebars: nothing to restore, both panels are gone.
        saved_show_spikes = bool(s.get("show_spike_markers", True))
        if saved_show_spikes != self.app.ui.show_spike_markers:
            self.app._toggle_spike_markers()

        saved_edit = s.get("edit_mode", False)
        if bool(saved_edit) != self.app.detection.edit_mode:
            self.app._toggle_edit_mode()
        # The rebuilt widgets start in their OFF look while the state they
        # mirror survives the rebuild: redraw them from that state. Comparing
        # the snapshot with the live flag (above) can't do it -- both are the
        # same value, so the toggle never ran and the button read "Edit Peaks"
        # while clicks still edited peaks.
        self.sync_edit_mode_widgets()
        self.sync_verified_switch()
        self.sync_filter_preview_switch()
        if "autonomic_params" in s:
            try:
                self.app.analysis_ctrl.apply_autonomic_params(s["autonomic_params"])
            except Exception as exc:
                log.debug("restore autonomic params failed: %s", exc, exc_info=True)
        ectl = getattr(self.app, "event_ctrl", None)
        if "event_locked_params" in s and ectl is not None:
            try:
                ectl.apply_params(s["event_locked_params"])
            except Exception as exc:
                log.debug("restore event-locked params failed: %s", exc, exc_info=True)
        if s.get("compare_segments") is not None:
            try:
                self.app._restore_compare_setup(s["compare_segments"])
            except Exception as exc:
                log.debug("restore compare setup failed: %s", exc, exc_info=True)
