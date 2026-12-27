# -*- coding: utf-8 -*-
"""
detection_controller.py
-------------------------
DetectionController -- applying the amplitude threshold to peak candidates,
manual peak edit mode (click-to-exclude/add), undo/redo, hover preview, and
signal-quality scoring.
"""
from __future__ import annotations

import datetime as dt
import logging
import threading
from tkinter import messagebox
from typing import TYPE_CHECKING, Optional

import numpy as np

import customtkinter as ctk  # type: ignore[import-untyped]
import tkinter as tk

from ecg.core.models import MouseECG
from ecg.core.detection import (
    apply_threshold, peak_agreement_counts,
    active_removed_samples, drop_removed_peaks,
    detect_peaks_wavelet, detect_peaks_sg_derivative, detect_peaks_envelope_max,
)
from ecg.core.ml_detector import detect_peaks_ml, MLPeakModel, NoModelError
from ecg.core.quality import MISSED, Place, check_mark, is_checked, mark_covers, signal_quality
from ecg.ui.mac_input import keys
from ecg.ui.ml_examples import NO_MODEL_STATUS
from ecg.ui.theme import (
    BLUE, BORDER, BORDER2, GREEN, LIGHT, MUTED, ORANGE, RED,
)
from ecg.ui.theme import CYAN, toggle_style
from ecg.ui.dialogs import MethodAgreementDialog
from ecg.ui.hover_layer import layer_for

if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

log = logging.getLogger("ecg")


def hover_marker(fig, samp: int, near: bool, fs: float, sig) -> list:
    """The edit preview on the detail plot: where a click would put a peak
    (cyan; orange: it replaces a peak nearby), with its time. Artists that
    leave the plot's limits alone (the layer draws them over its render)."""
    from matplotlib.lines import Line2D
    if not fig.axes or not (0 <= samp < len(sig)):
        return []
    ax = fig.axes[0]
    t, amp = samp / fs, float(sig[samp])
    lo, hi = ax.get_xlim()
    if not (min(lo, hi) <= t <= max(lo, hi)):
        return []
    col = ORANGE if near else CYAN
    guide = ax.add_artist(Line2D([t, t], [0, 1], transform=ax.get_xaxis_transform(),
                                 color=col, lw=1.0, ls="--", alpha=0.65, zorder=8))
    dot = ax.add_artist(Line2D([t], [amp], marker="D", ms=12, ls="none", color=col,
                               alpha=0.8, mec="white", mew=1.4, zorder=10))
    label = ax.annotate(f"{t:.3f} s  " + ("→ replaces nearby peak" if near else "→ add here"),
                        xy=(t, amp), xytext=(0, 14), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color=col, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col,
                                  alpha=0.85, lw=0.8), zorder=11, annotation_clip=False)
    return [guide, dot, label]


class DetectionController:
    def __init__(self, app: "ECGApp") -> None:
        self.app = app

    def update_undo_btns(self) -> None:
        """Update the toolbar's undo/redo buttons (single global pair, shared
        by the Detection and Events tabs)."""
        n_u, n_r = len(self.app.detection.edit_undo), len(self.app.detection.edit_redo)
        for attr, n in [("btn_toolbar_undo", n_u), ("btn_toolbar_redo", n_r)]:
            try:
                btn = getattr(self.app, attr)
                key = "undo" if "undo" in attr else "redo"
                sym = "↩" if key == "undo" else "↪"
                self.app._set_btn_enabled(btn, bool(n), "secondary")
                btn.configure(
                    text=f"{sym} {key.title()} ({n})" if n else f"{sym} {key.title()}")
            except Exception as e:
                log.debug("undo/redo button configure failed: %s", e)

    def run_detection(self, thresh: float | None = None) -> int:
        """Apply current threshold to pre-computed candidates.

        Parameters
        ----------
        thresh : float | None
            If supplied, use this value directly (safe from a background
            thread).  If None, read ``self.app.sl_thr`` — only safe to call
            from the main thread.

        Returns the number of accepted peaks.  Fast — no signal processing.
        All Tkinter widget *writes* are marshalled through ``after(0, …)``
        so this method is safe to call from either thread.
        """
        if self.app.signal.filtered is None or self.app.detection.all_candidates is None or self.app.detection.all_prominences is None:
            return 0

        if thresh is None:
            thresh = float(self.app.sl_thr.get())   # main-thread-only path  # type: ignore[union-attr]

        accepted, rejected, thresh_amp = apply_threshold(
            self.app.signal.filtered, self.app.detection.all_candidates, self.app.detection.all_prominences, thresh,
            fs=self.app.signal.fs)

        # ── Apply manual exclusions ──────────────────────────────
        if self.app.detection.manual_excluded:
            manual_excl_mask = np.array([p in self.app.detection.manual_excluded for p in accepted], dtype=bool)
            self.app.detection.rpeaks_manual_excl = accepted[manual_excl_mask] if manual_excl_mask.any() else np.array([], int)
            accepted = accepted[~manual_excl_mask]
        else:
            self.app.detection.rpeaks_manual_excl = np.array([], dtype=int)

        # ── Merge manually-added peaks ───────────────────────────
        # Added peaks are never in the candidate set; they bypass all thresholds.
        # They are removed from the exclusion set if present (can't be both).
        if self.app.detection.manual_added:
            added_arr = np.array(sorted(self.app.detection.manual_added), dtype=int)
            self.app.detection.rpeaks_manual_added = added_arr
            # Remove from exclusion set if mistakenly present
            self.app.detection.manual_excluded -= self.app.detection.manual_added
            # Merge and sort
            accepted = np.unique(np.concatenate([accepted, added_arr]))
        else:
            self.app.detection.rpeaks_manual_added = np.array([], dtype=int)

        prev_ok = self.app.detection.rpeaks_ok

        # ── Re-apply artifact removals still in effect ───────────
        # Artifact Review and Analyze's auto-correction write the corrected
        # peaks straight into rpeaks_ok, not into the manual sets, so the
        # rebuild above (full candidate set) brings every removed beat back
        # on the next click / undo / threshold nudge while the "removed"
        # markers stay drawn. Drop again the removals whose beat was still
        # absent from the peaks before this rebuild: a beat that is already
        # back (a fresh Detect Peaks, or re-added by hand) stays back, and
        # hand-added peaks are never dropped.
        arep = self.app.analysis.artifact_report
        removed = arep.get("removed_samples") if isinstance(arep, dict) else None
        if removed and prev_ok is not None and len(prev_ok) and len(accepted):
            actrl_tol = getattr(self.app, "analysis_ctrl", None)
            tol = (actrl_tol.break_tol_samples() if actrl_tol is not None
                   else max(1, int(round(0.005 * float(self.app.signal.fs or 1.0)))))
            still = active_removed_samples(removed, prev_ok, tol)
            if len(still):
                kept = drop_removed_peaks(accepted, still, tol,
                                          protected=self.app.detection.manual_added)
                if len(kept) != len(accepted):
                    accepted = kept.astype(np.asarray(accepted).dtype, copy=False)
        self.app.detection.rpeaks_ok  = accepted
        self.app.detection.rpeaks_rej = rejected
        self.app.detection.thresh_amp = thresh_amp
        n = len(accepted)

        # A changed peak set makes the Autonomic result stale. The edit
        # paths drop it explicitly before re-detecting, like the core
        # results; this catches every other caller (e.g. the Abnormal
        # Events viewer's edit mode). Widget work stays on the main thread.
        actrl = getattr(self.app, "analysis_ctrl", None)
        if (actrl is not None
                and getattr(self.app.analysis, "autonomic_result", None) is not None
                and not actrl._same_peaks(prev_ok, accepted)):
            if threading.current_thread() is threading.main_thread():
                actrl.invalidate_autonomic()
            else:
                self.app.after(0, actrl.invalidate_autonomic)

        # Widget writes: always on main thread via after(0, ...)
        color = GREEN if n > 10 else RED
        self.app.after(0, lambda _n=n, _c=color: self.app.lbl_npeaks.configure(  # type: ignore[union-attr]
            text=f"Peaks detected: {_n}", text_color=_c))
        # Reflect the resulting normalised amplitude next to the fraction so
        # "Threshold: 0.50" doesn't look disconnected from the amber line on
        # the plot -- both now read the same "fraction -> norm. amplitude".
        if getattr(self.app, "lbl_thr_hint", None) is not None:
            self.app.after(0, lambda _t=thresh, _a=thresh_amp: self.app.lbl_thr_hint.configure(  # type: ignore[union-attr]
                text=f"Current: {_t:.2f} → ≈{_a:.2f} norm. of the median R-peak "
                     "height. Lower = more peaks."))
        # Enable the artifact review button as soon as peaks are available
        self.app.after(0, lambda: self.app._set_review_artifacts_enabled(n > 4))  # type: ignore[union-attr]
        if self.app.btn_check_agreement is not None:
            self.app.after(0, lambda: self.app._set_check_agreement_enabled(n > 4))  # type: ignore[union-attr]
        # Keep the HRV tab's RR/HR tachogram live -- same "no Core Analysis
        # dependency" idea as the Detection tab's own RR/HR mini-
        # strip, so adding/removing a peak (or a threshold change) doesn't
        # blank it until the next Analyze click.
        self.app.after(0, self.app.plot_ctrl.refresh_live_rr)
        self.update_signal_quality(accepted)
        return n

    def update_signal_quality(self, accepted: "Optional[np.ndarray]") -> None:
        """Background noise, artifacts and possible missed beats of the trace
        with its current peaks (ecg.core.quality), noisy regions left out;
        None with too few beats. Well under 0.1 s for an hour of recording."""
        sig = self.app.signal
        self.app.detection.sig_quality = signal_quality(
            sig.filtered, accepted, sig.fs, self.app.analysis.noise_regions)

    def set_place_checked(self, place: Place, checked: bool) -> None:
        """Mark a place of the quality panel as looked at, or take the mark
        off. Display only: neither the peaks nor any result change."""
        det = self.app.detection
        if checked == is_checked(place, det.checked_places):
            return
        if checked:
            det.checked_places = det.checked_places + [check_mark(place)]
        else:
            det.checked_places = [m for m in det.checked_places if not mark_covers(m, place)]
        self.app.session.dirty = True

    def check_refused_beats(self) -> None:
        """A beat refused in Review artifacts was looked at: its "missed
        beat?" is checked."""
        q, fs = self.app.detection.sig_quality, self.app.signal.fs
        if q is None or not fs:
            return
        times = [s / fs for s in self.app.analysis_ctrl.refused_missed_beats()]
        for place in q.places:
            if place.kind == MISSED and any(place.t_start < t < place.t_end for t in times):
                self.set_place_checked(place, True)

    def on_det_method_change(self, choice: str) -> None:
        """Show/hide SG options frame based on selected detection method."""
        if self.app._sg_frame is not None:
            if "SG" in choice or "Derivative" in choice:
                self.app._sg_frame.pack(fill="x")
            else:
                self.app._sg_frame.pack_forget()

        # ML Detector needs a trained model before it can run. Its section in
        # the Signal quality panel is always there (examples are prepared
        # with the other methods); choosing the method without a model opens
        # it and says what to do (absent from test doubles without that panel).
        # Its status line says so while Method = ML Detector (and stops
        # saying it on another Method): refreshed on every change.
        if getattr(self.app, "lbl_ml_status", None) is not None:
            self.app.refresh_ml_status()
            if choice == "ML Detector" and not MLPeakModel.exists():
                expand = getattr(self.app, "_set_ml_expanded", None)
                if expand is not None:
                    expand(True)
                self.app._set_status(NO_MODEL_STATUS, ORANGE)

    def on_filtering_toggle(self) -> None:
        """Grey out (not hide) FILTER SETTINGS -- notch/band-pass/cleaning
        -- when Filtering is off, and refresh the "Processing" summary.

        Visible either way, so the user can see/set values in advance;
        only interaction is blocked. Distinct from the always-interactive
        DISPLAY & PREVIEW group above it (sw_show_raw/sw_invert_signal/
        sw_filter_preview), which apply regardless of this switch.
        """
        filtering_on = bool(self.app.sw_filtering.get())
        g = self.app._filter_advanced_group
        if g is not None:
            self._set_group_availability(g, filtering_on)
        self.app._update_filter_summary()

    def _set_group_availability(self, frame, available: bool) -> None:
        """Recursively enable/disable every widget under `frame`.

        CTkEntry/CTkComboBox dim automatically via state="disabled". CTkSwitch
        does NOT -- its _draw() only fades the text label, the track/button
        colours stay identical to the enabled look -- so its colours are
        explicitly swapped too: BLUE=enabled+on, BORDER2=enabled+off (the
        _switch() construction defaults), BORDER/LIGHT=unavailable, a third,
        visually distinct "can't touch this" state regardless of the
        switch's underlying on/off value. CTkLabel/CTkFrame don't support
        state= at all -- configure() failures on those are expected no-ops.
        """
        new_state = "normal" if available else "disabled"
        for widget in frame.winfo_children():
            try:
                if isinstance(widget, ctk.CTkSwitch):
                    if available:
                        widget.configure(state=new_state, progress_color=BLUE,
                                          button_color=BORDER2, text_color=MUTED)
                    else:
                        widget.configure(state=new_state, progress_color=BORDER,
                                          button_color=BORDER, text_color=LIGHT)
                else:
                    widget.configure(state=new_state)
            except Exception as e:
                log.debug("widget.configure(state) failed: %s", e)
            self._set_group_availability(widget, available)

    def on_show_raw_toggle(self) -> None:
        """Switch the overview and detail plots between raw and filtered signals.

        The raw signal is normalised (zero-mean, unit-variance) to match
        the amplitude scale of the filtered signal so that peak markers
        remain visually coherent regardless of which view is active.
        No re-processing is needed — both arrays are pre-computed.
        """
        self.app.ui.show_raw = bool(self.app.sw_show_raw.get())
        if self.app.signal.filtered is not None:
            self.app._draw_detail(self.app.ui.nav_pos)

    def mark_peaks_edited(self) -> None:
        """Note the time of a manual peak change, for the context strip."""
        ui = getattr(self.app, "ui", None)
        if ui is not None:
            ui.peaks_edited_at = dt.datetime.now().isoformat(timespec="seconds")

    def push_edit_undo(self) -> None:
        """Snapshot state before a destructive edit action."""
        self.mark_peaks_edited()
        snap = (frozenset(self.app.detection.manual_excluded), frozenset(self.app.detection.manual_added))
        self.app.detection.edit_undo.append(snap)
        if len(self.app.detection.edit_undo) > self.app._EDIT_UNDO_LIMIT:
            self.app.detection.edit_undo.pop(0)
        self.app.detection.edit_redo.clear()
        self.update_undo_btns()

    def _drop_results(self) -> None:
        """Discard the results and everything on screen derived from them.
        No-op when there are none. A plot chain still running on them stops by
        itself (run_plot_chain)."""
        if self.app.analysis.results is None:
            return
        self.app.analysis.results  = None
        self.app.analysis.epoch_df = None
        self.app._reset_kpis()
        self.app._reset_result_plots()
        self.app._reset_hrv_readouts()

    def _invalidate_stale_results(self) -> None:
        """Call right before actually committing a peak-set change.

        Rather than leaving SDNN/RMSSD/HRV tables/Poincaré/Report/every
        export showing the pre-edit numbers until the user remembers to
        click Analyze all again. Must only be called on a code path that is
        actually about to change the accepted-peak set -- calling it
        unconditionally on click, before knowing whether the click will hit
        a peak, wipes results for a no-op click.
        """
        self._drop_results()
        # Outside the guard: the Autonomic view needs only peaks, so its
        # result can exist without core results.
        self.app.analysis_ctrl.invalidate_autonomic()

    # A noisy-region change is an entry of its own on the same undo stack:
    # ("noise", regions before it). Undoing it puts the regions back without
    # re-running detection (the peaks did not change).
    NOISE_ENTRY = "noise"

    def _noise_snapshot(self) -> tuple:
        return (self.NOISE_ENTRY, tuple(dict(r) for r in self.app.analysis.noise_regions))

    def push_noise_undo(self) -> None:
        """Snapshot the noisy regions before one is added or removed."""
        self.app.detection.edit_undo.append(self._noise_snapshot())
        if len(self.app.detection.edit_undo) > self.app._EDIT_UNDO_LIMIT:
            self.app.detection.edit_undo.pop(0)
        self.app.detection.edit_redo.clear()
        self.update_undo_btns()

    def _restore_noise(self, entry: tuple, verb: str) -> None:
        self.app.analysis.noise_regions = [dict(r) for r in entry[1]]
        self.app._noise_regions_changed()
        self.app._set_status(f"{verb} the last noisy-region change "
                             f"({len(self.app.analysis.noise_regions)} noisy region(s))", ORANGE)
        self.update_undo_btns()

    def undo_edit(self, _event=None) -> None:
        """Ctrl+Z — restore previous peak-edit state."""
        if not self.app.detection.edit_undo:
            self.app._set_status("Nothing to undo.", MUTED)
            return
        if self.app.detection.edit_undo[-1][0] == self.NOISE_ENTRY:
            self.app.detection.edit_redo.append(self._noise_snapshot())
            self._restore_noise(self.app.detection.edit_undo.pop(), "Undone")
            return
        cur = (frozenset(self.app.detection.manual_excluded), frozenset(self.app.detection.manual_added))
        self.app.detection.edit_redo.append(cur)
        excl, added = self.app.detection.edit_undo.pop()
        self.app.detection.manual_excluded = set(excl)
        self.app.detection.manual_added    = set(added)
        self.mark_peaks_edited()
        self.apply_edit_state()
        n = len(self.app.detection.edit_undo)
        self.app._set_status(f"Undone  ({str(n) + ' left' if n else 'none'})  — {keys('Ctrl+Y')} to redo", ORANGE)
        self.update_undo_btns()

    def redo_edit(self, _event=None) -> None:
        """Ctrl+Y — rétablir après undo."""
        if not self.app.detection.edit_redo:
            self.app._set_status("Nothing to redo.", MUTED)
            return
        if self.app.detection.edit_redo[-1][0] == self.NOISE_ENTRY:
            self.app.detection.edit_undo.append(self._noise_snapshot())
            self._restore_noise(self.app.detection.edit_redo.pop(), "Redone")
            return
        cur = (frozenset(self.app.detection.manual_excluded), frozenset(self.app.detection.manual_added))
        self.app.detection.edit_undo.append(cur)
        excl, added = self.app.detection.edit_redo.pop()
        self.app.detection.manual_excluded = set(excl)
        self.app.detection.manual_added    = set(added)
        self.mark_peaks_edited()
        self.apply_edit_state()
        self.app._set_status(f"Redone  ({len(self.app.detection.edit_redo)} remaining)", ORANGE)
        self.update_undo_btns()

    def apply_edit_state(self) -> None:
        if self.app.signal.filtered is not None and self.app.detection.all_candidates is not None:
            # Undo/redo change the accepted-peak set just like a direct
            # edit does -- same stale-HRV invalidation as on_detail_click.
            self._drop_results()
            self.app.analysis_ctrl.invalidate_autonomic()
            self.run_detection(float(self.app.sl_thr.get()))  # type: ignore[union-attr]
            self.app._draw_detail(self.app.ui.nav_pos)
            # Also refresh the arrhythmia ECG viewer if an event is selected
            if self.app.analysis.arr_selected_idx >= 0 and self.app.analysis.arrhythmia_events:
                self.app._draw_arr_detail()

    def toggle_edit_mode(self) -> None:
        """Toggle the click-to-exclude edit mode on/off."""
        self.app.detection.edit_mode = not self.app.detection.edit_mode
        if self.app.detection.edit_mode:
            self.app.btn_edit_mode.configure(text="Edit Mode ON", **toggle_style(True, warn=True))
            self.app.lbl_edit_hint.pack(side="left", padx=(4, 0))  # SPACE_S in app.py
        else:
            self.app.btn_edit_mode.configure(text="Edit Peaks", **toggle_style(False))
            self.app.lbl_edit_hint.pack_forget()
            self.clear_hover()
            if self.app.detection.edit_noise_mode:
                self.toggle_noise_mode()
            # Also turn off free placement when leaving edit mode
            if self.app.detection.edit_free_placement:
                self.app.detection.edit_free_placement = False
                try:
                    self.app.btn_free_placement.configure(
                        text="Free Placement", **toggle_style(False))
                except (tk.TclError, AttributeError):
                    log.debug("Free Placement button not reset", exc_info=True)
        if self.app.signal.filtered is not None:
            self.app._draw_detail(self.app.ui.nav_pos)

    # ── Mark Noise: drag over a stretch too noisy to trust ───────────────
    # A shorter drag is a click, not a region: on screen, since a single spike
    # is marked by a drag of 20-40 ms; in seconds without a screen position.
    NOISE_MIN_PX = 5
    NOISE_MIN_S = 0.05

    def toggle_noise_mode(self) -> None:
        """Mark Noise on/off. On, a left drag on the detail view marks a noisy
        region (its RR intervals left out of HR / HRV) and a right-click on
        one removes it; peak editing waits until it is off. Turns Edit mode
        on when needed."""
        det = self.app.detection
        det.edit_noise_mode = not det.edit_noise_mode
        self._noise_drag = None
        btn = getattr(self.app, "btn_mark_noise", None)
        if det.edit_noise_mode:
            self.clear_hover()
            if not det.edit_mode:
                self.toggle_edit_mode()
            if btn is not None:
                btn.configure(text="Mark Noise ON", **toggle_style(True, warn=True))
            self.app._set_status(
                "Mark Noise ON — drag over a noisy stretch to leave its RR intervals out of "
                "HR / HRV; right-click a noisy region to remove it.", ORANGE)
        else:
            if btn is not None:
                btn.configure(text="Mark Noise", **toggle_style(False))
            self.app._set_status("Mark Noise OFF — clicks edit peaks again.", MUTED)

    def _noise_press(self, event) -> None:
        t = float(event.xdata)
        regions = self.app.analysis.noise_regions
        if event.button == 3:
            hit = [i for i, r in enumerate(regions)
                   if float(r["t_start"]) <= t <= float(r["t_end"])]
            if hit:
                self.push_noise_undo()
                for i in reversed(hit):
                    del regions[i]
                self.app._noise_regions_changed()
                self.app._set_status(f"Noisy region at {t:.2f} s removed.", GREEN)
            return
        if event.button != 1:
            return
        ax = event.inaxes
        span = None
        if ax is not None:
            span = ax.axvspan(t, t, facecolor="#9AA0A6", edgecolor="#5F6368", hatch="///",
                              alpha=0.35, linewidth=0, zorder=0.6)
        self._noise_drag = {"t0": t, "ax": ax, "span": span, "x0": getattr(event, "x", None)}

    def _noise_motion(self, event) -> bool:
        drag = getattr(self, "_noise_drag", None)
        if not drag or event.xdata is None or drag["span"] is None:
            return bool(drag)
        a, b = sorted((drag["t0"], float(event.xdata)))
        try:
            drag["span"].set_x(a)
            drag["span"].set_width(b - a)
            drag["ax"].figure.canvas.draw_idle()
        except (tk.TclError, ValueError, AttributeError):
            log.debug("noise drag span not redrawn", exc_info=True)
        return True

    def on_detail_release(self, event) -> None:
        drag = getattr(self, "_noise_drag", None)
        self._noise_drag = None
        if not drag:
            return
        if drag["span"] is not None:
            try:
                drag["span"].remove()
            except (ValueError, NotImplementedError, AttributeError):
                log.debug("noise drag span already removed", exc_info=True)
        t1 = float(event.xdata) if event.xdata is not None else drag["t0"]
        a, b = sorted((drag["t0"], t1))
        if self.app.signal.fs and self.app.signal.filtered is not None:
            b = min(b, len(self.app.signal.filtered) / float(self.app.signal.fs))
        a = max(a, 0.0)
        x0, x1 = drag.get("x0"), getattr(event, "x", None)
        click = (b - a < self.NOISE_MIN_S if x0 is None or x1 is None
                 else abs(x1 - x0) < self.NOISE_MIN_PX or b - a < 0.001)
        if click:
            self.app._set_status("Mark Noise: nothing marked — hold the button and drag over "
                                 "the noisy stretch.", MUTED)
            self.app._draw_detail(self.app.ui.nav_pos)
            return
        self.push_noise_undo()
        self.app.analysis.noise_regions.append(
            {"t_start": round(a, 3), "t_end": round(b, 3), "note": ""})
        self.app.analysis.noise_regions.sort(key=lambda r: float(r["t_start"]))
        self.app._noise_regions_changed()
        self.app._set_status(
            f"Noisy region {a:.2f}–{b:.2f} s marked: its RR intervals are left out of HR / "
            f"HRV at the next Analyze ({keys('Ctrl+Z')} to undo).", GREEN)

    def sync_edit_buttons(self) -> None:
        """Edit Peaks, Free Placement and Mark Noise (and their hint) drawn
        as their mode is: after a file change reset the modes, the buttons
        kept showing ON."""
        det = self.app.detection
        specs = (("btn_edit_mode", det.edit_mode, "Edit Mode ON", "Edit Peaks"),
                 ("btn_free_placement", det.edit_free_placement,
                  "Free Placement ON", "Free Placement"),
                 ("btn_mark_noise", det.edit_noise_mode, "Mark Noise ON", "Mark Noise"))
        for attr, on, text_on, text_off in specs:
            btn = getattr(self.app, attr, None)
            if btn is None:
                continue
            try:
                btn.configure(text=text_on if on else text_off,
                              **toggle_style(on, warn=True) if on else toggle_style(False))
            except Exception as exc:
                log.debug("sync_edit_buttons %s: %s", attr, exc)
        hint = getattr(self.app, "lbl_edit_hint", None)
        if hint is not None:
            try:
                if det.edit_mode:
                    hint.pack(side="left", padx=(4, 0))
                else:
                    hint.pack_forget()
            except Exception as exc:
                log.debug("sync_edit_buttons hint: %s", exc)

    def toggle_free_placement(self) -> None:
        """Toggle free-placement mode: bypass proximity constraint when adding peaks.

        When active, right-clicking adds a peak at the local max *regardless* of
        how close it is to an existing peak.  This is useful for very high-rate
        signals or for correcting closely-spaced double-peaks.

        Note: edit mode must be active for this to have any effect.
        """
        self.app.detection.edit_free_placement = not self.app.detection.edit_free_placement
        if self.app.detection.edit_free_placement:
            self.app.btn_free_placement.configure(
                text="Free Placement ON", **toggle_style(True, warn=True))
            self.app._set_status(
                "Free Placement ON — R-click places a peak at the exact click position, "
                "no snapping, no proximity guard.", ORANGE)
        else:
            self.app.btn_free_placement.configure(text="Free Placement", **toggle_style(False))
            self.app._set_status("Free Placement OFF — normal proximity guard restored.", MUTED)

    def clear_manual_exclusions(self) -> None:
        """Re-include all manually excluded peaks, remove all manually added peaks."""
        if not self.app.detection.manual_excluded and not self.app.detection.manual_added:
            return
        self.push_edit_undo()
        n_excl  = len(self.app.detection.manual_excluded)
        n_added = len(self.app.detection.manual_added)
        self.app.detection.manual_excluded.clear()
        self.app.detection.manual_added.clear()
        # Invalidate any previous analysis — peaks have changed
        self._drop_results()
        self.app.analysis_ctrl.invalidate_autonomic()
        self.app.detection.rpeaks_manual_excl  = np.array([], dtype=int)
        self.app.detection.rpeaks_manual_added = np.array([], dtype=int)
        if self.app.signal.filtered is not None and self.app.detection.all_candidates is not None:
            self.run_detection(float(self.app.sl_thr.get()))  # type: ignore[union-attr]
            self.app._draw_detail(self.app.ui.nav_pos)
        self.app.lbl_npeaks.configure(  # type: ignore[union-attr]
            text=f"Peaks detected: {len(self.app.detection.rpeaks_ok) if self.app.detection.rpeaks_ok is not None else 0}",
            text_color=GREEN,
        )
        self.app._set_status(
            f"Manual edits cleared — {n_excl} exclusion(s), {n_added} addition(s) removed.",
            GREEN)

    def on_detail_motion(self, event) -> None:
        """Track mouse position in edit mode and compute the preview peak position.

        In normal mode: snaps to the local maximum within ±tol_samp and shows
        an orange/red marker if it would land too close to an existing peak.
        In free placement mode: the preview follows the cursor exactly (no
        snapping) and is always shown in the "ok" colour.

        Redraws are throttled to 30 ms (≈33 fps) via after().
        """
        if self.app.detection.edit_mode and self.app.detection.edit_noise_mode:
            self._noise_motion(event)
            return
        if (not self.app.detection.edit_mode or event.xdata is None
                or self.app.signal.filtered is None or self.app.signal.fs is None):
            self.clear_hover()
            return

        fs         = self.app.signal.fs
        click_time = float(event.xdata)
        click_samp = int(np.clip(round(click_time * fs), 0, len(self.app.signal.filtered) - 1))

        # Free placement: follow the cursor exactly, no snapping, always "ok"
        if self.app.detection.edit_free_placement:
            new_samp = click_samp
            near     = False
        else:
            try:
                win = float(self.app.ent_window.get())
            except Exception:
                win = 2.0
            tol_samp = int(max(MouseECG.MIN_RR_MS / 1000 / 2, win * 0.03) * fs)

            # Snap to local maximum within ±tol_samp
            sig = self.app.signal.filtered
            lo  = max(0, click_samp - tol_samp)
            hi  = min(len(sig), click_samp + tol_samp + 1)
            new_samp = lo + int(np.argmax(sig[lo:hi]))

            # Show warning colour if this would land too close to an existing peak
            near = False
            if self.app.detection.rpeaks_ok is not None and len(self.app.detection.rpeaks_ok):
                min_sep = int(MouseECG.MIN_RR_MS / 1000 * fs * 0.5)
                near    = int(np.min(np.abs(self.app.detection.rpeaks_ok - new_samp))) < min_sep

        self.app.detection.hover_samp      = new_samp
        self.app.detection.hover_samp_near = near
        self.flush_hover_redraw()

    def clear_hover(self) -> None:
        """No preview marker (edit mode off, the mouse off the trace)."""
        self.app.detection.hover_samp = None
        self.app.detection.hover_samp_near = False
        slot = self.app._slots.get("detail") if hasattr(self.app, "_slots") else None
        if slot is not None:
            layer_for(slot).hide()

    def flush_hover_redraw(self) -> None:
        """The preview marker at hover_samp, moved on a HoverLayer over the
        detail plot's last render: the figure is not redrawn for it (a full
        render of a long trace at every mouse motion left the marker
        trailing behind the cursor)."""
        self.app.ui.hover_after_id = None
        slot = self.app._slots.get("detail") if hasattr(self.app, "_slots") else None
        samp = self.app.detection.hover_samp
        sig = self.app.signal.filtered
        if slot is None or samp is None or sig is None or not self.app.detection.edit_mode:
            if slot is not None:
                layer_for(slot).hide()
            return
        near = bool(self.app.detection.hover_samp_near)
        layer_for(slot).show((int(samp), near),
                             lambda fig: hover_marker(fig, int(samp), near,
                                                      float(self.app.signal.fs), sig))

    def on_detail_click(self, event) -> None:
        """Edit-mode click handler for the detail view.

        Left-click  (button 1) near an existing peak → toggle exclusion
        Right-click (button 3) anywhere              → add peak at local max,
                                                       or remove if clicking
                                                       a manually-added peak

        Only active when ``_edit_mode`` is True.
        """
        if not self.app.detection.edit_mode:
            return
        if event.xdata is None or self.app.signal.filtered is None:
            return
        if self.app.detection.edit_noise_mode:
            self._noise_press(event)
            return
        if self.app.detection.rpeaks_ok is None:
            return

        fs         = self.app.signal.fs
        click_time = float(event.xdata)      # seconds
        click_samp = int(round(click_time * fs))
        click_samp = int(np.clip(click_samp, 0, len(self.app.signal.filtered) - 1))

        # ── Tolerance ────────────────────────────────────────────────────────
        try:
            win = float(self.app.ent_window.get())
        except Exception:
            win = 2.0
        # Half the minimum RR interval (in seconds) is a natural click radius
        tol_s    = max(MouseECG.MIN_RR_MS / 1000 / 2, win * 0.03)
        tol_samp = int(tol_s * fs)

        is_left  = (event.button == 1)
        is_right = (event.button == 3)

        # ──────────────────────────────────────────────────────────────────────
        #  RIGHT-CLICK: add a new peak, or remove an existing manually-added one
        # ──────────────────────────────────────────────────────────────────────
        if is_right:
            # Every branch below this point commits a change (add/remove/
            # replace) -- unlike the left-click branch, there's no no-op
            # path here, so invalidating unconditionally is safe.
            self._invalidate_stale_results()

            # ── FREE PLACEMENT: always add at the exact clicked sample ────────
            # All guards (proximity, remove-nearby, local-max snapping) are
            # bypassed.  The peak lands precisely where the user clicked.
            if self.app.detection.edit_free_placement:
                new_samp = click_samp
                self.push_edit_undo()
                self.app.detection.manual_added.add(new_samp)
                self.app.detection.manual_excluded.discard(new_samp)
                self.run_detection(float(self.app.sl_thr.get()))  # type: ignore[union-attr]
                n_ok    = len(self.app.detection.rpeaks_ok) if self.app.detection.rpeaks_ok is not None else 0
                n_added = len(self.app.detection.manual_added)
                self.app._set_status(
                    f"[Free] Added peak at {new_samp / fs:.3f} s  |  "
                    f"Total added: {n_added}  |  Accepted: {n_ok}  "
                    "— click Analyze all to refresh HRV.",
                    BLUE,
                )
                self.app._draw_detail(self.app.ui.nav_pos)
                return

            # ── NORMAL MODE ───────────────────────────────────────────────────
            # First check if click is near a manually-added peak → remove it
            if self.app.detection.rpeaks_manual_added is not None and len(self.app.detection.rpeaks_manual_added):
                dists = np.abs(self.app.detection.rpeaks_manual_added - click_samp)
                nearest_i = int(np.argmin(dists))
                if dists[nearest_i] <= tol_samp:
                    peak_to_remove = int(self.app.detection.rpeaks_manual_added[nearest_i])
                    self.push_edit_undo()
                    self.app.detection.manual_added.discard(peak_to_remove)
                    self.run_detection(float(self.app.sl_thr.get()))  # type: ignore[union-attr]
                    n_ok = len(self.app.detection.rpeaks_ok) if self.app.detection.rpeaks_ok is not None else 0
                    self.app._set_status(
                        f"Removed manually added peak at {click_time:.3f} s  |  "
                        f"Accepted: {n_ok}  — click Analyze all to refresh HRV.",
                        ORANGE,
                    )
                    self.app._draw_detail(self.app.ui.nav_pos)
                    return

            # Snap to local maximum within ±tol_samp of click
            sig      = self.app.signal.filtered
            lo       = max(0, click_samp - tol_samp)
            hi       = min(len(sig), click_samp + tol_samp + 1)
            seg      = sig[lo:hi]
            local_max_offset = int(np.argmax(seg))
            new_samp = lo + local_max_offset

            # If too close to existing accepted peak → replace it
            # (exclude the old one, add the new one) instead of refusing.
            if self.app.detection.rpeaks_ok is not None and len(self.app.detection.rpeaks_ok):
                min_sep_samp = int(MouseECG.MIN_RR_MS / 1000 * fs * 0.5)
                dists_ok     = np.abs(self.app.detection.rpeaks_ok - new_samp)
                nearest_idx  = int(np.argmin(dists_ok))
                nearest_dist = int(dists_ok[nearest_idx])
                if nearest_dist < min_sep_samp:
                    # Replace: exclude the nearby peak, add the new one
                    old_peak = int(self.app.detection.rpeaks_ok[nearest_idx])
                    self.push_edit_undo()
                    self.app.detection.manual_excluded.add(old_peak)
                    self.app.detection.manual_added.discard(old_peak)
                    self.app.detection.manual_added.add(new_samp)
                    self.app.detection.manual_excluded.discard(new_samp)
                    self.run_detection(float(self.app.sl_thr.get()))  # type: ignore[union-attr]
                    n_ok = len(self.app.detection.rpeaks_ok) if self.app.detection.rpeaks_ok is not None else 0
                    self.app._set_status(
                        f"Replaced peak {old_peak/fs:.3f} s → {new_samp/fs:.3f} s  "
                        f"({nearest_dist/fs*1000:.1f} ms apart)  |  Accepted: {n_ok}  "
                        "— click Analyze all to refresh HRV.",
                        ORANGE,
                    )
                    self.app._draw_detail(self.app.ui.nav_pos)
                    return

            self.push_edit_undo()
            self.app.detection.manual_added.add(new_samp)
            # If this sample was previously excluded, unexclude it
            self.app.detection.manual_excluded.discard(new_samp)
            self.run_detection(float(self.app.sl_thr.get()))  # type: ignore[union-attr]
            n_ok    = len(self.app.detection.rpeaks_ok) if self.app.detection.rpeaks_ok is not None else 0
            n_added = len(self.app.detection.manual_added)
            self.app._set_status(
                f"Added peak at {new_samp / fs:.3f} s (snapped to local max)  |  "
                f"Total added: {n_added}  |  Accepted: {n_ok}  "
                "— click Analyze all to refresh HRV.",
                ORANGE,
            )
            self.app._draw_detail(self.app.ui.nav_pos)
            return

        # ──────────────────────────────────────────────────────────────────────
        #  LEFT-CLICK: toggle exclusion of the nearest existing peak
        # ──────────────────────────────────────────────────────────────────────
        if not is_left:
            return

        # Pool: all accepted peaks + all currently excluded peaks
        # (manually added peaks are excluded from toggle — use right-click to remove)
        added_set  = self.app.detection.manual_added
        base_ok    = np.array([p for p in self.app.detection.rpeaks_ok if p not in added_set], int) \
                     if self.app.detection.rpeaks_ok is not None else np.array([], int)
        excl_arr   = self.app.detection.rpeaks_manual_excl if self.app.detection.rpeaks_manual_excl is not None \
                     else np.array([], int)
        candidates = np.concatenate([base_ok, excl_arr])
        if len(candidates) == 0:
            return

        times_s   = candidates / fs
        distances = np.abs(times_s - click_time)
        nearest_i = int(np.argmin(distances))

        if distances[nearest_i] > tol_s:
            return   # click not close enough to any peak

        # Past this point the click is guaranteed to toggle a peak's
        # exclusion -- safe to invalidate now (not unconditionally at the
        # top of the handler, which would also wipe results for the two
        # no-op returns above).
        self._invalidate_stale_results()

        peak_idx = int(candidates[nearest_i])

        self.push_edit_undo()
        if peak_idx in self.app.detection.manual_excluded:
            self.app.detection.manual_excluded.discard(peak_idx)
        else:
            self.app.detection.manual_excluded.add(peak_idx)

        self.run_detection(float(self.app.sl_thr.get()))  # type: ignore[union-attr]
        n_ok   = len(self.app.detection.rpeaks_ok)  if self.app.detection.rpeaks_ok   is not None else 0
        n_excl = len(self.app.detection.manual_excluded)
        self.app._set_status(
            f"Manual exclusions: {n_excl}  |  Accepted peaks: {n_ok}  "
            "— click Analyze all to refresh HRV.",
            ORANGE,
        )
        self.app._draw_detail(self.app.ui.nav_pos)

    def on_threshold_slide(self, value: float) -> None:
        """Called continuously while the slider is being dragged.

        Widget label and entry are updated immediately for visual feedback.
        Detection and redraws are debounced (80 ms) so rapid drag events do
        not flood the rendering pipeline — especially important for long
        recordings where apply_threshold() + two canvas draws take ~50 ms.
        """
        self.app.lbl_thr.configure(text=f"Threshold:  {value:.3f}")
        self.app.ent_thr.delete(0, "end")  # type: ignore[union-attr]
        self.app.ent_thr.insert(0, f"{value:.3f}")  # type: ignore[union-attr]

        if self.app.signal.filtered is None or self.app.detection.all_candidates is None:
            return

        # Cancel any previously scheduled update and reschedule
        if self.app.ui.thr_debounce_id is not None:
            self.app.after_cancel(self.app.ui.thr_debounce_id)
        self.app.ui.thr_debounce_id = self.app.after(80, lambda v=value: self.apply_threshold_ui(v))

    def apply_threshold_ui(self, value: float) -> None:
        """Run detection and refresh plots — called after debounce delay.

        Always executes on the main thread (scheduled via after()), so it is
        safe to read the slider and write widgets directly.
        """
        self.app.ui.thr_debounce_id = None
        # Peaks are about to change — invalidate stale results
        self._drop_results()
        self.app.analysis_ctrl.invalidate_autonomic()
        self.run_detection(value)
        self.app._draw_detail(self.app.ui.nav_pos)

    def on_threshold_entry(self, event=None) -> None:
        """Called when the user types a value in the exact-threshold entry.

        Applies immediately — no debounce — since this is a deliberate commit.
        """
        try:
            value = max(0.01, min(2.0, float(self.app.ent_thr.get())))  # type: ignore[union-attr]
            self.app.sl_thr.set(value)  # type: ignore[union-attr]
            self.app.lbl_thr.configure(text=f"Threshold:  {value:.3f}")
            if self.app.signal.filtered is not None and self.app.detection.all_candidates is not None:
                self.apply_threshold_ui(value)
        except ValueError:
            pass

    def check_method_agreement(self) -> None:
        """Cross-check the active detection result against independently
        implemented detectors run on the same (already filtered) signal.

        A beat several DIFFERENT algorithms all miss is a far stronger
        "this one is questionable" signal than any single method's own
        confidence -- this is complementary to that per-peak confidence,
        not a replacement for it.

        Deliberately excludes "Auto" and whichever method is currently
        active from the comparison set: re-running the active method
        against itself would trivially "agree" on every beat, and Auto's
        candidate generation is entangled with fix_polarity()'s own
        polarity vote in a way that doesn't cleanly separate into a
        standalone re-invocation. Wavelet, SG+Derivative, and Envelope Max
        are independent implementations already; the ML detector joins
        them when a trained model exists. Any method that's unavailable
        (no PyWavelets, no trained model, or a genuine failure) is skipped
        with a reason shown to the user rather than silently dropped.
        """
        if self.app.signal.filtered is None or self.app.detection.rpeaks_ok is None \
                or len(self.app.detection.rpeaks_ok) == 0:
            messagebox.showwarning("Not ready", "Click Detect Peaks first.")
            return

        # Snapshot on the main thread -- the worker runs in a background
        # thread and must not touch Tk widgets or shared self.app.* state
        # that a new file load could reset mid-run.
        sig       = self.app.signal.filtered
        fs        = self.app.signal.fs
        primary   = self.app.detection.rpeaks_ok.copy()
        min_rr_ms = self.app._safe_float(self.app.ent_minrr, MouseECG.MIN_RR_MS)
        active    = (self.app.cb_det_method.get()
                     if self.app.cb_det_method is not None else "").lower()
        tolerance_samples = max(1, int(round(0.010 * fs)))  # 10 ms snap tolerance

        if self.app.lbl_agreement_status is not None:
            self.app.lbl_agreement_status.configure(
                text="  Running other detectors…", text_color=ORANGE)

        def _worker() -> dict:
            other_peaks: "list[np.ndarray]" = []
            methods_run: "list[str]" = []
            methods_skipped: "list[str]" = []

            def _try(name: str, active_key: str, fn) -> None:
                if active_key in active:
                    methods_skipped.append(f"{name} (already the active method)")
                    return
                try:
                    peaks, _proms, _t = fn()
                    other_peaks.append(np.asarray(peaks))
                    methods_run.append(f"{name} ({len(peaks)} peaks)")
                except Exception as exc:
                    methods_skipped.append(f"{name} ({exc})")

            _try("Wavelet", "wavelet",
                 lambda: detect_peaks_wavelet(sig, fs, min_rr_ms=min_rr_ms))
            _try("SG+Derivative", "sg",
                 lambda: detect_peaks_sg_derivative(sig, fs, min_rr_ms=min_rr_ms))
            _try("Envelope Max", "envelope",
                 lambda: detect_peaks_envelope_max(sig, fs, min_rr_ms=min_rr_ms))
            if "ml" in active or "machine" in active:
                methods_skipped.append("ML Detector (already the active method)")
            else:
                try:
                    model = MLPeakModel.load()
                    peaks, _proms, _t = detect_peaks_ml(sig, fs, model)
                    other_peaks.append(np.asarray(peaks))
                    methods_run.append(f"ML Detector ({len(peaks)} peaks)")
                except NoModelError:
                    methods_skipped.append("ML Detector (no model trained yet)")
                except Exception as exc:
                    methods_skipped.append(f"ML Detector ({exc})")

            if not other_peaks:
                return {"ok": False, "methods_skipped": methods_skipped}

            counts     = peak_agreement_counts(primary, other_peaks, tolerance_samples)
            n_methods  = len(other_peaks)
            n_disagree = int(np.sum(counts == 0))
            n_full     = int(np.sum(counts == n_methods))
            histogram  = [int(np.sum(counts == k)) for k in range(n_methods + 1)]
            return {
                "ok": True,
                "methods_run": methods_run,
                "methods_skipped": methods_skipped,
                "n_methods": n_methods,
                "n_beats": len(primary),
                "n_disagree": n_disagree,
                "n_full": n_full,
                "histogram": histogram,
                "disagree_samples": primary[counts == 0],
            }

        def _done(result: dict) -> None:
            if self.app.detection.rpeaks_ok is None:
                return
            if not result.get("ok"):
                reason = "; ".join(result.get("methods_skipped", [])) or "no other methods available"
                if self.app.lbl_agreement_status is not None:
                    self.app.lbl_agreement_status.configure(
                        text=f"  Agreement check: {reason}", text_color=ORANGE)
                self.app._set_status(f"Cross-method agreement: {reason}", ORANGE)
                return

            self.app.detection.agreement_disagree_samples = result["disagree_samples"]
            n_beats     = result["n_beats"]
            n_disagree  = result["n_disagree"]
            pct_confirmed = 100.0 * (n_beats - n_disagree) / max(n_beats, 1)
            summary = (
                f"{result['n_methods']} other method(s) · "
                f"{pct_confirmed:.0f}% beats confirmed by ≥1 other · "
                f"{n_disagree} unconfirmed"
            )
            self.app.detection.agreement_summary = summary
            self.app.detection.agreement_pct = pct_confirmed
            self.app.detection.agreement_peaks = primary
            if self.app.lbl_agreement_status is not None:
                color = (GREEN if n_disagree == 0
                         else ORANGE if pct_confirmed >= 90 else RED)
                self.app.lbl_agreement_status.configure(text=f"  {summary}", text_color=color)
            skipped = result.get("methods_skipped", [])
            skipped_note = ("  ·  skipped: " + ", ".join(skipped)) if skipped else ""
            self.app._set_status(
                f"Cross-method agreement done — {summary}{skipped_note}", GREEN)
            self.app._draw_detail()
            MethodAgreementDialog(self.app, result=result, fs=fs)

        self.app._start_async_result(
            self.app.btn_check_agreement, "Checking…", _worker, _done)
