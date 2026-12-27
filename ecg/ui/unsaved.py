"""Work not saved in the session: asked about before it is lost.

Opening another recording (Open, the recent files, Choose… for another
channel) or closing the window resets every result and edit of the
recording open. When something there is not in its saved session -- peaks
added or removed by hand, noisy regions, annotations, breaths corrected,
the Compare segments rows, the Recording sheet, results computed -- the app
first asks "Save the session?": Save (then go on once it is written), Don't
save, or Cancel.

What counts is a fingerprint of the user's work, taken when the session is
saved or restored (``mark_saved``) and compared when leaving. It holds only
what a person decides (``work_state``): the results themselves are counted
as "there are results", not by value, so a recomputation after a restore,
a breath auto-tune or a view change does not make a restored session look
unsaved. With no saved session yet the question comes only once there is
work (results, a hand edit, an annotation...), not after Open or Detect
Peaks alone.

Analyze all can also save the session when it ends (Parameters, "Analyze
all includes": *Save the session when Analyze all ends*; off by default;
ecg.io.analyze_all_prefs).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tkinter as tk
from tkinter import messagebox
from typing import Any, Callable, Optional

from ecg.core.gaps import GAP_NOTE
from ecg.ui import theme

log = logging.getLogger("ecg")


def _call(fn: Any, default: Any = None) -> Any:
    if not callable(fn):
        return default
    try:
        return fn()
    except Exception as exc:          # a widget destroyed by a rebuild, a tab not built
        log.debug("unsaved work: %s not read (%s)", getattr(fn, "__name__", fn), exc)
        return default


def work_state(app: Any) -> "Optional[dict]":
    """The user's work on the recording open, as plain values (None: no
    recording open, or its signal not prepared: nothing a session holds)."""
    sig = getattr(app, "signal", None)
    if sig is None or getattr(sig, "filepath", None) is None or getattr(sig, "filtered", None) is None:
        return None
    det = app.detection
    an = app.analysis
    sc = getattr(app, "session_ctrl", None)
    ac = getattr(app, "analysis_ctrl", None)
    sl = getattr(app, "sl_thr", None)
    noise = [dict(r) for r in (an.noise_regions or [])
             if isinstance(r, dict) and str(r.get("note") or "") != GAP_NOTE]
    return {
        "file": sig.filepath,
        "manual_excluded": sorted(int(x) for x in (det.manual_excluded or [])),
        "manual_added": sorted(int(x) for x in (det.manual_added or [])),
        "checked_places": [dict(m) for m in (getattr(det, "checked_places", None) or [])],
        "threshold_frac": round(float(_call(getattr(sl, "get", None), 0.5) or 0.5), 6),
        "signal_inverted": bool(getattr(sig, "inverted", False)),
        "filter_params": _call(getattr(sc, "current_filter_params_dict", None), {}),
        "artifact_report": _call(getattr(ac, "current_artifact_report", None)),
        "annotations": [dict(a) for a in (an.annotations or []) if isinstance(a, dict)],
        "noise_regions": noise,
        "breathing_review": [dict(d) for d in (getattr(an, "breathing_review", None) or [])],
        "breathing_edits": [dict(d) for d in (getattr(an, "breathing_edits", None) or [])],
        "recording_fields": _call(getattr(sc, "recording_fields", None), {}),
        "compare_segments": _compare_work(_call(getattr(app, "_compare_setup_snapshot", None))),
        "analysis_window": [an.t_start, an.t_end],
        "freq_band_preset": getattr(an, "freq_band_preset", None),
        "has_results": an.results is not None,
    }


# The Compare segments setup a person decides: the windows, the stimulus
# time, the reference, the colours, the block size (not the view shown).
_COMPARE_KEYS = ("rows", "stim", "ref", "colors", "block_s", "ran")


def _compare_work(setup: "Optional[dict]") -> "Optional[dict]":
    """The Compare segments setup as work: None until a comparison was run
    or a stimulus time typed (the rows the tab offers when first opened are
    not work, and the tab is built by just looking at it)."""
    if not isinstance(setup, dict) or not (setup.get("ran") or str(setup.get("stim") or "").strip()):
        return None
    return {k: setup.get(k) for k in _COMPARE_KEYS}


def has_work(state: "Optional[dict]") -> bool:
    """Something in *state* that a session would keep and a click does not
    give back: results, a hand edit, an annotation, a noisy region..."""
    if not state:
        return False
    return bool(state["has_results"] or state["manual_excluded"] or state["manual_added"]
                or state["annotations"] or state["noise_regions"] or state["artifact_report"]
                or state["checked_places"] or state["breathing_review"] or state["breathing_edits"]
                or state["compare_segments"])


def fingerprint(state: "Optional[dict]") -> "Optional[str]":
    if state is None:
        return None
    text = json.dumps(state, sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def mark_saved(app: Any) -> None:
    """The work as it stands is the one in the session (saved or restored)."""
    app._saved_work = fingerprint(work_state(app))


def forget(app: Any) -> None:
    """A new recording: nothing saved for it yet."""
    app._saved_work = None


def has_unsaved_work(app: Any) -> bool:
    state = work_state(app)
    if state is None:
        return False
    saved = getattr(app, "_saved_work", None)
    if saved is None:
        return has_work(state)
    return fingerprint(state) != saved


def _ask(app: Any, title: str, message: str) -> "Optional[bool]":
    """True (save), False (don't) or None (stay). A question macOS closes
    without an answer raises TclError: it is asked once more on its own, not
    attached to the window; failing again counts as staying, for no answer
    must never lose the work."""
    for where in ({"parent": app}, {}):
        try:
            return messagebox.askyesnocancel(title, message, icon="warning", **where)
        except tk.TclError as exc:
            log.warning("Save the session? not answered (%s)", exc or "dialog closed")
    return None


def leave(app: Any, action: str, proceed: Callable[[], None]) -> None:
    """Run *proceed* (open another file, close the window) once the work of
    the recording open is safe: at once when nothing is unsaved; else ask.
    Save: the session is written, then *proceed* runs (not when the save
    fails: its error is shown and the recording stays open). Don't save:
    *proceed* runs. Cancel: nothing."""
    if not has_unsaved_work(app):
        proceed()
        return
    name = os.path.basename(app.signal.filepath or "") or "this recording"
    answer = _ask(
        app, "Unsaved changes",
        f"{name} has changes that are not in its saved session "
        f"(peak edits, annotations, noisy regions, segments or results).\n\n"
        f"Save the session before {action}?\n\n"
        "Yes: save, then go on.   No: go on without saving.   Cancel: stay.")
    if answer is None:
        app._set_status("Kept open — nothing lost", theme.MUTED)
        return
    if answer is False:
        log.info("Unsaved changes of %s left (%s)", name, action)
        proceed()
        return
    if getattr(app, "_async_busy", False):
        app._set_status("Another operation is running — save the session once it ends",
                        theme.ORANGE)
        return
    # *proceed* runs only once the save is written (SessionController.
    # on_save_session_done); a save that fails shows its error and drops it.
    app.session_ctrl.save_session(then=proceed)
