# -*- coding: utf-8 -*-
"""
signal_controller.py
----------------------
SignalController -- loading raw signals, filtering/polarity/peak-candidate
computation (the pure DSP pipeline), the raw-only and full preview flows
(background worker + main-thread state writer pairs), the analysis-window
crop, and the live filter-preview overlay.
"""
from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING, Callable, Optional
from tkinter import messagebox

import numpy as np
import tkinter as tk

from ecg.core.analysis import signal_crop_info
from ecg.core.gaps import drop_in_gaps, gap_noise_regions, gaps_text, merge_gap_regions, repair_gaps
from ecg.core.models import FilterParams, MouseECG
from ecg.core.filtering import bandpass, filter_description, notch, normalize
from ecg.core.detection import (
    fix_polarity, apply_threshold,
    detect_peaks_sg_derivative, detect_peaks_wavelet, detect_peaks_envelope_max,
)
from ecg.core.ml_detector import (
    detect_peaks_ml, list_training_files, MLPeakModel, NoModelError,
    rate_outside_training, recording_rate_bpm, training_rate_range,
)
from ecg.core.pan_tompkins import detect_peaks_pan_tompkins
from ecg.core.stim_artifacts import stim_artifact_mask, stim_artifacts_text, stim_pulses
from ecg.core.stim_subtract import stim_subtraction_text, subtract_stim_pulses
from ecg.ui.ml_examples import NO_MODEL_STATUS, out_of_range_status
from ecg.io.loaders import (
    list_channel_choices, load_mat_signal, read_spike2_marker_codes, read_spike2_markers,
)
from ecg.io.db import _DB_AVAILABLE, get_notes
from ecg.io.subject_name import (
    DEFAULT_SUBJECT, is_default_subject, subject_from_filename,
)
from ecg.ui import unsaved
from ecg.ui.app_async import recording_changed
from ecg.ui.channel_dialog import ECG_LIKE_SCORE
from ecg.ui.fs_dialog import SamplingRateDialog, parse_rate
from ecg.ui.session_controller import pending_template_info_text
from ecg.ui.theme import BLUE, GREEN, LIGHT, MUTED, ORANGE, RED, nk
from ecg.ui.tab_keys import TAB_DETECTION

if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

log = logging.getLogger("ecg")


def _detector_failed(name: str, why: str = "see the log") -> str:
    """The status line of a detector that raised: no peak is not a result."""
    return f"{name} detection failed ({why}): no peaks. Choose another detection method"


class SignalController:
    def __init__(self, app: "ECGApp") -> None:
        self.app = app
        # The file whose channel the user chose (ChannelChoiceDialog): no
        # channel name is assumed, the first load of a file asks for one.
        self._channel_chosen_for: Optional[str] = None
        # Shown on the status line once the raw signal of a channel opened
        # without asking (the most ECG-like) is loaded.
        self._auto_channel_note: str = ""

    # ── Channel choice ───────────────────────────────────────────────────

    def needs_channel_choice(self) -> bool:
        """True while the open file's channel has not been chosen: neither
        picked in the dialog nor restored from a saved session."""
        path = self.app.signal.filepath
        return bool(path) and self.app.signal.channel is None \
            and self._channel_chosen_for != path

    def _set_channel_entry(self, name: str) -> None:
        ent = getattr(self.app, "ent_channel", None)
        if ent is None:
            return
        try:
            ent.delete(0, "end")
            ent.insert(0, name)
        except Exception as exc:
            log.debug("Could not update channel entry: %s", exc)

    def choose_channel(self, on_chosen: "Callable[[str], None]",
                       always_ask: bool = False) -> None:
        """List the open file's channels in the background, then let the
        user pick the one to analyse; *on_chosen(name)* once picked (the
        Channel field then holds it). A file with a single analysable
        channel takes it without asking; with none, nothing is loaded and
        the reason is shown. The top channel is taken without asking when
        it looks like an ECG (the list only when none does); *always_ask*
        (Change channel…) shows the list anyway."""
        path = self.app.signal.filepath
        if not path:
            return
        gen = getattr(self.app, "_generation", 0)
        name = os.path.basename(path)

        def _done(choices: "list[dict]") -> None:
            if recording_changed(self.app, gen, "Channel list") \
                    or self.app.signal.filepath != path:
                return
            ok = [c for c in choices if c.get("analysable")]

            def _take(ch: str) -> None:
                if self.app.signal.filepath != path:
                    return
                self._channel_chosen_for = path
                self._set_channel_entry(ch)
                on_chosen(ch)

            if not ok:
                lines = "\n".join(f"  • {c['name']}: {c.get('reason')}" for c in choices)
                self.app._set_status(f"{name}: no channel can be analysed", RED)
                messagebox.showerror(
                    "No analysable channel",
                    f"No channel of {name} can be analysed.\n\n{lines or '  (no signal channel)'}",
                    parent=self.app)
                return
            if len(ok) == 1 and not always_ask:
                log.info("%s: only analysable channel %r taken", name, ok[0]["name"])
                _take(ok[0]["name"])
                return
            if not always_ask and ok[0].get("ecg_score", 0.0) >= ECG_LIKE_SCORE:
                log.info("%s: most ECG-like channel %r opened", name, ok[0]["name"])
                self._auto_channel_note = (
                    f"Channel {ok[0]['name']} opened (it looks most like an ECG) — "
                    "not the right one? Open ▾ > Change channel…")
                _take(ok[0]["name"])
                return

            def _cancel() -> None:
                self.app._set_status(
                    f"No channel chosen for {name} — Open ▾ > Change channel… "
                    "to pick one", ORANGE)

            from ecg.ui.channel_dialog import ChannelChoiceDialog
            current = ""
            ent = getattr(self.app, "ent_channel", None)
            if ent is not None:
                try:
                    current = ent.get()
                except Exception:
                    current = ""
            # The experiment is asked in the same window when the file has
            # none yet (ecg.ui.experiment_controller): one window, not two.
            from ecg.io import experiments as ex
            from ecg.ui import experiment_controller
            ask_exp = experiment_controller.should_ask(self.app, path)
            ent_p = getattr(self.app, "ent_project_name", None)
            ChannelChoiceDialog(
                self.app, name, choices, on_choose=_take, on_cancel=_cancel,
                current=current,
                experiments=ex.known() if ask_exp else None,
                experiment_current=ent_p.get().strip() if ent_p is not None else "",
                on_experiment=lambda choice: experiment_controller.chosen_at_open(
                    self.app, path, choice))

        self.app._start_async(
            self.app.btn_preview, "Reading…", f"Reading the channels of {name}…",
            lambda: list_channel_choices(path), _done, pass_result=True,
        )

    def change_channel(self) -> None:
        """Choose… beside Channel: pick another channel of the open file and
        load it in place of the current one (its peaks and results are
        dropped, after a confirmation when there are any)."""
        path = self.app.signal.filepath
        if not path:
            messagebox.showwarning("No file", "Open a recording first.", parent=self.app)
            return

        def _chosen(ch: str) -> None:
            if ch == self.app.signal.channel and self.app.signal.raw is not None:
                return
            has_work = (self.app.detection.rpeaks_ok is not None
                        or self.app.analysis.results is not None)
            if has_work and not messagebox.askyesno(
                    "Change channel",
                    f"Load channel {ch} in place of {self.app.signal.channel}?\n\n"
                    "The peaks and results of the current channel are cleared "
                    "(a saved session is kept until you save again).",
                    parent=self.app):
                self._set_channel_entry(self.app.signal.channel or "")
                return
            self.load_path(path, channel=ch)

        self.choose_channel(_chosen, always_ask=True)

    @staticmethod
    def compute_preview_bundle(
        sig_raw:     np.ndarray,
        fs:          int,
        params:      dict,
        progress_cb: "Optional[Callable[[int, str], None]]" = None,
        gaps:        "Optional[np.ndarray]" = None,
        markers:     "Optional[dict]" = None,
    ) -> dict:
        """``_preview_bundle`` plus ``filter_text``: the filters applied
        (filter_description at *fs*, i.e. the cut-offs bandpass really
        uses), stored as SignalState.filter_text so the reports state the
        filters the peaks were detected on -- and ``prepare_params``, the
        FilterParams snapshot they were prepared with (SignalState.
        prepare_params): a session restore re-prepares the signal from it
        rather than from widget values edited after detection.

        *markers* (the file's event channels) say when the stimulation pulses
        were sent. With ``subtract_stim`` they are subtracted from the trace
        the filters and the detection get; the raw trace shown stays the
        recorded one. The option "Remove stimulation artifacts" then drops
        peaks from the candidates, so that no threshold brings them back."""
        failed: "list[str]" = []
        subtraction = None
        if params.get("subtract_stim", False):
            try:
                subtraction = subtract_stim_pulses(
                    sig_raw, fs, stim_pulses(markers), float(params["min_rr_ms"]))
            except Exception as exc:
                log.warning("stimulation pulses not subtracted: %s", exc, exc_info=True)
                failed.append("stimulation pulse subtraction")
        subtracted = subtraction is not None and subtraction.n_done > 0
        bundle = SignalController._preview_bundle(
            subtraction.signal if subtraction is not None and subtracted else sig_raw,
            fs, params, progress_cb, failed)
        if subtracted:
            bundle["signal_raw_norm"] = normalize(np.asarray(sig_raw, dtype=float))
        if failed:
            warnings = [f"Filter not applied: {', '.join(failed)} (see the log)",
                        bundle.get("detector_warning")]
            bundle["detector_warning"] = "  ·  ".join(w for w in warnings if w)
        # A session restored like this has other peaks than its saved results.
        bundle["prepare_failed"] = bool(failed) or bool(
            bundle.get("detector_warning") and not len(bundle["all_cands"]))
        if gaps is not None and len(gaps):
            # *sig_raw* is bridged across its gaps (ecg.core.gaps): no R peak
            # is taken from a bridge or the filter edges next to it.
            keep = drop_in_gaps(bundle["all_cands"], gaps, fs)
            bundle["all_cands"] = np.asarray(bundle["all_cands"])[keep]
            bundle["all_proms"] = np.asarray(bundle["all_proms"])[keep]
        bundle["gaps"] = gaps if gaps is not None else np.zeros((0, 2), dtype=np.int64)
        bundle["filter_text"] = filter_description(params, fs, failed)
        if subtraction is not None and subtraction.n_pulses:
            bundle["filter_text"] += "; " + stim_subtraction_text(subtraction)
            bundle["stim_subtraction"] = subtraction._replace(signal=np.zeros(0))
        if params.get("stim_artifacts", False):
            pulses, cands = stim_pulses(markers), np.asarray(bundle["all_cands"])
            beats, _rej, _amp = apply_threshold(
                bundle["signal_flt"], cands, bundle["all_proms"],
                float(params.get("thresh", 0.5)), fs=fs)
            filtered = not params.get("no_filter", False)
            artifact = stim_artifact_mask(cands, beats, bundle["signal_flt"], fs,
                                          pulses[:0] if filtered else pulses)
            bundle["all_cands"] = cands[~artifact]
            bundle["all_proms"] = np.asarray(bundle["all_proms"])[~artifact]
            # Counted among the peaks accepted: the others were not beats anyway.
            bundle["n_stim_artifacts"] = int(np.isin(cands[artifact], beats).sum())
            bundle["filter_text"] += "; " + stim_artifacts_text(bundle["n_stim_artifacts"],
                                                                len(pulses), filtered)
        try:
            bundle["prepare_params"] = FilterParams.from_dict(params).to_dict()
            # sg_window_ms is a Recording entry, not a FilterParams field: kept
            # beside it so a session restore rebuilds the SG + Derivative
            # candidates with the window they were detected with.
            if params.get("sg_window_ms") is not None:
                bundle["prepare_params"]["sg_window_ms"] = params["sg_window_ms"]
        except (TypeError, ValueError):
            bundle["prepare_params"] = None
        return bundle

    @staticmethod
    def _preview_bundle(
        sig_raw:     np.ndarray,
        fs:          int,
        params:      dict,
        progress_cb: "Optional[Callable[[int, str], None]]" = None,
        failed:      "Optional[list[str]]" = None,
    ) -> dict:
        """Pure computation — no access to *self*, no Tkinter calls.

        Filters, normalises, fixes polarity, and finds all R-peak candidates.
        Returns a plain dict that ``_on_preview_done`` writes to ``self.*``
        atomically on the main thread.

        *failed* collects the filter steps that raised and were left out.
        A detector that raised gives no peak and a ``detector_warning``.

        This separation is the thread-safety contract:
        * Background workers call this method and return the bundle.
        * Only the main thread writes instance variables.
        """
        def _prog(pct: int, msg: str) -> None:
            if progress_cb:
                progress_cb(pct, msg)

        failed = failed if failed is not None else []
        no_filter = params.get("no_filter", False)
        sig = sig_raw.copy()

        _prog(5, "Normalising raw signal…")
        signal_raw_norm = normalize(sig)

        if no_filter:
            log.info("_compute_preview_bundle: no_filter=True — skipping bandpass/notch/ecg_clean")
        else:
            _prog(10, "Bandpass filtering…")
            try:
                sig = bandpass(sig, fs, params["lp"], params["hp"])
            except Exception as exc:
                log.warning("bandpass skipped: %s", exc)
                failed.append("band-pass")

            if params["notch"]:
                _prog(25, "Notch filtering…")
                try:
                    sig = notch(sig, fs)
                except Exception as exc:
                    log.warning("notch skipped: %s — check fs vs notch frequency", exc)
                    failed.append("notch")

            if params["clean_method"] != "none":
                _prog(35, "NeuroKit2 clean…")
                try:
                    assert nk is not None  # NK_AVAILABLE guard checked by caller
                    sig = nk.ecg_clean(sig, sampling_rate=fs,
                                       method=params["clean_method"])
                except Exception as exc:
                    log.warning("nk.ecg_clean skipped: %s", exc)
                    failed.append("ecg_clean")

        _prog(45, "Normalising filtered signal…")
        sig = normalize(np.asarray(sig, dtype=float))

        # ── Manual polarity override ─────────────────────────────────────
        # If the user has explicitly toggled "Inverser signal", flip the
        # signal, and the automatic polarity is not asked (force_pol below):
        # the user's choice stands with every detector.
        if params.get("invert_signal", False):
            sig = -sig
            log.info("_compute_preview_bundle: user-requested signal inversion applied")

        # Raw/no-filter mode: if the user explicitly asked to detect on the
        # unfiltered signal, or inverted it by hand, honor that choice by
        # forcing fix_polarity to leave the signal as-is instead of
        # silently re-flipping it via the automatic polarity vote.
        force_pol = False if (no_filter or params.get("invert_signal", False)) else None

        def _polarity_prog(pct: int, msg: str) -> None:
            _prog(45 + int(pct * 0.50), msg)

        # ── Detection method ─────────────────────────────────────────────
        det_method = params.get("detection_method", "auto")

        if "wavelet" in det_method.lower() or "cwt" in det_method.lower():
            # ── Wavelet (CWT) pipeline ────────────────────────────────────
            # fix_polarity AVANT la détection : le détecteur wavelet (comme SG)
            # travaille sur la dérivée positive → il faut que les R-peaks soient
            # positifs dans le signal, sinon seuls les artefacts positifs sont détectés.
            _prog(48, "Polarity correction…")
            sig, inverted, _, _ = fix_polarity(sig, fs, params["min_rr_ms"], force_polarity=force_pol)
            _prog(50, "CWT — separating noise / QRS / J-wave…")
            warning: Optional[str] = None
            try:
                peaks_wt, proms_wt, _t_amp_wt = detect_peaks_wavelet(
                    sig,
                    fs=fs,
                    min_rr_ms=params["min_rr_ms"],
                    peak_distance_ms=params.get("peak_distance_ms", MouseECG.PEAK_DISTANCE_MS),
                )
            except ImportError:
                log.warning("PyWavelets non installé — pip install PyWavelets")
                warning = _detector_failed("Wavelet", "PyWavelets is not installed")
                peaks_wt  = np.array([], dtype=int)
                proms_wt  = np.array([])
                _t_amp_wt  = 0.0
            except Exception as exc:
                log.warning("Wavelet detection failed: %s", exc)
                warning = _detector_failed("Wavelet")
                peaks_wt  = np.array([], dtype=int)
                proms_wt  = np.array([])
                _t_amp_wt  = 0.0

            _prog(95, f"Wavelet candidates: {len(peaks_wt):,}")
            return {
                "signal_raw_norm": signal_raw_norm,
                "signal_flt":      sig,
                "no_filter_mode":  no_filter,
                "all_cands":       peaks_wt,
                "all_proms":       proms_wt if len(proms_wt) else np.ones(len(peaks_wt)),
                "inverted":        inverted,
                "detector_warning": warning,
            }

        if "sg" in det_method.lower() or "deriv" in det_method.lower():
            # ── SG + Derivative pipeline ──────────────────────────────────
            # fix_polarity automatique si l'utilisateur n'a pas déjà inversé
            # manuellement (évite la double inversion). Le détecteur SG
            # requiert des R positifs (upstroke = dérivée positive).
            if not params.get("invert_signal", False):
                _prog(48, "Polarity correction…")
                sig, inverted, _, _ = fix_polarity(sig, fs, params["min_rr_ms"], force_polarity=force_pol)
            else:
                inverted = False  # utilisateur a géré la polarité manuellement
            _prog(50, "SG derivative detection…")
            warning = None
            try:
                sg_window_ms = float(params.get("sg_window_ms", 20.0))
            except (TypeError, ValueError):
                sg_window_ms = 20.0

            try:
                peaks_sg, proms_sg, _t_amp_sg = detect_peaks_sg_derivative(
                    sig,
                    fs=fs,
                    sg_window_ms=sg_window_ms,
                    min_rr_ms=params["min_rr_ms"],
                    peak_distance_ms=params.get("peak_distance_ms", MouseECG.PEAK_DISTANCE_MS),
                    target_fs=float(params.get("sg_target_fs", 10000)),
                )
            except Exception as exc:
                log.warning("SG+derivative detection failed: %s", exc)
                warning = _detector_failed("SG + Derivative")
                peaks_sg = np.array([], dtype=int)
                proms_sg = np.array([])
                _t_amp_sg = 0.0

            _prog(95, f"SG+Deriv candidates: {len(peaks_sg):,}")
            return {
                "signal_raw_norm": signal_raw_norm,
                "signal_flt":      sig,
                "no_filter_mode":  no_filter,
                "all_cands":       peaks_sg,
                "all_proms":       proms_sg if len(proms_sg) else np.ones(len(peaks_sg)),
                "inverted":        inverted,
                "detector_warning": warning,
            }

        if "envelope" in det_method.lower() or "max" in det_method.lower():
            # ── Envelope Max pipeline ─────────────────────────────────────
            # Détection par maximum local d'amplitude — robuste aux signaux
            # saturés (ADC clipping) et aux morphologies atypiques où la
            # dérivée SG est peu discriminante.
            # fix_polarity requis : le détecteur sélectionne les maxima → les
            # R-peaks doivent être des extrema positifs dans le signal.
            if not params.get("invert_signal", False):
                _prog(48, "Polarity correction…")
                sig, inverted, _, _ = fix_polarity(sig, fs, params["min_rr_ms"], force_polarity=force_pol)
            else:
                inverted = False
            _prog(55, "Envelope Max detection…")
            warning = None
            try:
                peaks_em, proms_em, _t_amp_em = detect_peaks_envelope_max(
                    sig,
                    fs=fs,
                    min_rr_ms=params["min_rr_ms"],
                    peak_distance_ms=params.get("peak_distance_ms", MouseECG.PEAK_DISTANCE_MS),
                )
            except Exception as exc:
                log.warning("Envelope Max detection failed: %s", exc)
                warning = _detector_failed("Envelope Max")
                peaks_em = np.array([], dtype=int)
                proms_em = np.array([])
                _t_amp_em = 0.0

            _prog(95, f"Envelope Max candidates: {len(peaks_em):,}")
            return {
                "signal_raw_norm": signal_raw_norm,
                "signal_flt":      sig,
                "no_filter_mode":  no_filter,
                "all_cands":       peaks_em,
                "all_proms":       proms_em if len(proms_em) else np.ones(len(peaks_em)),
                "inverted":        inverted,
                "detector_warning": warning,
            }

        if "tompkins" in det_method.lower():
            # ── Pan-Tompkins (mouse) pipeline ─────────────────────────────
            # Its own minimum R-R interval (50 ms), not Min RR: that one is
            # part of the published method, and Min RR still bounds the HRV.
            if not params.get("invert_signal", False):
                _prog(48, "Polarity correction…")
                sig, inverted, _, _ = fix_polarity(sig, fs, params["min_rr_ms"], force_polarity=force_pol)
            else:
                inverted = False
            _prog(55, "Pan-Tompkins detection…")
            warning = None
            try:
                peaks_pt, proms_pt, _t_amp_pt = detect_peaks_pan_tompkins(sig, fs=fs)
            except Exception as exc:
                log.warning("Pan-Tompkins detection failed: %s", exc)
                warning = _detector_failed("Pan-Tompkins")
                peaks_pt = np.array([], dtype=int)
                proms_pt = np.array([])

            _prog(95, f"Pan-Tompkins candidates: {len(peaks_pt):,}")
            return {
                "signal_raw_norm": signal_raw_norm,
                "signal_flt":      sig,
                "no_filter_mode":  no_filter,
                "all_cands":       peaks_pt,
                "all_proms":       proms_pt,
                "inverted":        inverted,
                "detector_warning": warning,
            }

        if "ml" in det_method.lower() or "machine" in det_method.lower():
            # ── ML Detector pipeline ──────────────────────────────────────
            # Classifier-based detection, trained from the user's own
            # verified/corrected recordings (see ecg.core.ml_detector).
            # Same polarity requirement as the other detectors: features
            # (prominence, amplitude, upstroke slope...) all assume the
            # R-wave is a positive-going deflection.
            if not params.get("invert_signal", False):
                _prog(48, "Polarity correction…")
                sig, inverted, _, _ = fix_polarity(sig, fs, params["min_rr_ms"], force_polarity=force_pol)
            else:
                inverted = False
            detector_warning: Optional[str] = None
            ml_no_model = False

            def _ml_prog(pct: int, msg: str) -> None:
                # Rescale detect_peaks_ml's own 0-100 stage progress into the
                # 55-95 slice of the overall preview-bundle progress bar, so
                # its checkpoints (crucially, the candidate count) actually
                # reach the UI instead of sitting on one static message for
                # however long candidate generation + feature extraction take.
                _prog(55 + int(pct * 0.40), msg)

            try:
                model = MLPeakModel.load()
                peaks_ml, proms_ml, _t_amp_ml = detect_peaks_ml(sig, fs, model, progress_cb=_ml_prog)
                # A rate the model never saw in training: its peaks deserve a look.
                if model is not None:
                    rate_range = (training_rate_range(model.meta)
                                  or training_rate_range(model.meta, list_training_files()))
                    rate = recording_rate_bpm(peaks_ml, fs)
                    if rate is not None and rate_range is not None \
                            and rate_outside_training(rate, rate_range):
                        detector_warning = out_of_range_status(rate, rate_range)
            except NoModelError as exc:
                # No trained model yet: the status bar points at the panel's
                # ML section, which opens and says what to do (the whole
                # NO_MODEL_MESSAGE does not fit the status bar).
                log.warning("ML detector: %s", exc)
                detector_warning = NO_MODEL_STATUS
                ml_no_model = True
                peaks_ml = np.array([], dtype=int)
                proms_ml = np.array([])
                _t_amp_ml = 0.0
            except RuntimeError as exc:
                # Degenerate signal -- a clearly different situation from
                # "detection failed on this signal", surfaced distinctly so
                # the user isn't left guessing why 0 peaks were found.
                log.warning("ML detector: %s", exc)
                detector_warning = str(exc)
                peaks_ml = np.array([], dtype=int)
                proms_ml = np.array([])
                _t_amp_ml = 0.0
            except Exception as exc:
                log.warning("ML detection failed: %s", exc)
                detector_warning = _detector_failed("ML")
                peaks_ml = np.array([], dtype=int)
                proms_ml = np.array([])
                _t_amp_ml = 0.0

            _prog(95, f"ML Detector candidates: {len(peaks_ml):,}")
            return {
                "signal_raw_norm": signal_raw_norm,
                "signal_flt":      sig,
                "no_filter_mode":  no_filter,
                "all_cands":       peaks_ml,
                "all_proms":       proms_ml if len(proms_ml) else np.ones(len(peaks_ml)),
                "inverted":        inverted,
                "detector_warning": detector_warning,
                "ml_no_model":     ml_no_model,
            }

        # ── Auto (NeuroKit2) pipeline — original path ─────────────────────
        sig_out, inverted, cands, proms = fix_polarity(
            sig, fs, params["min_rr_ms"], progress_cb=_polarity_prog, force_polarity=force_pol)

        _prog(95, f"Candidates found: {len(cands):,}")

        return {
            "signal_raw_norm": signal_raw_norm,
            "signal_flt":      sig_out,
            "no_filter_mode":  no_filter,
            "all_cands":       cands,
            "all_proms":       proms,
            "inverted":        inverted,
        }

    def prepare_signal(
        self,
        params: dict,
        progress_cb: "Optional[Callable[[int, str], None]]" = None,
    ) -> None:
        """Filter, normalise, and fix polarity. Writes results to self.

        Thin wrapper around the pure ``_compute_preview_bundle`` for callers
        that already have signal data on self and are running on the main
        thread. Not currently called anywhere in the app — session restore
        now calls ``_compute_preview_bundle`` directly from
        ``_restore_session_worker`` (a background thread) and writes the
        result to self from ``_on_restore_session_done`` (main thread) —
        kept for any future main-thread caller that wants the write-to-self
        convenience.

        The background preview path uses ``_compute_preview_bundle`` directly
        and writes to self only from ``_on_preview_done`` (main thread).
        """
        if self.app.signal.raw is None:
            return
        bundle = self.compute_preview_bundle(
            self.app.signal.raw, self.app.signal.fs, params, progress_cb,
            gaps=self.app.signal.gaps, markers=self.app.signal.markers)
        self.app.signal.raw_norm  = bundle["signal_raw_norm"]
        self.app.signal.filtered       = bundle["signal_flt"]
        self.app.signal.no_filter_mode   = bundle["no_filter_mode"]
        self.app.signal.filter_text      = bundle.get("filter_text")
        self.app.signal.prepare_params   = bundle.get("prepare_params")
        self.app.detection.all_candidates        = bundle["all_cands"]
        self.app.detection.all_prominences        = bundle["all_proms"]
        self.app.signal.inverted  = bundle.get("inverted", False)

    def load_raw_only(self) -> None:
        """Load the file and display ONLY the raw signal.

        No bandpass/notch/NK-clean, no polarity correction, no detection —
        just the samples read from disk, windowed by the Analysis window
        fields if set, and z-score normalised purely for display scale.

        This is what runs automatically when a file is opened.  The user
        must click '1 ▶ Preview Detection' to run the actual DSP + detection
        pipeline (see _preview / _preview_worker).
        """
        if not self.app.signal.filepath:
            return
        if self.needs_channel_choice():
            self.choose_channel(lambda _ch: self.load_raw_only())
            return
        params = dict(self.app._snapshot_params(), fs_entered=self.entered_fs())
        # The recording this load is for: a result landing on another one
        # is dropped (see recording_changed).
        gen = getattr(self.app, "_generation", 0)
        self.app._start_async(
            self.app.btn_preview, "Loading…", "Loading raw signal…",
            lambda: self.load_raw_worker(params),
            lambda bundle: self.on_raw_load_done(bundle, gen=gen),
            pass_result=True,
        )

    def load_raw_worker(self, params: dict) -> dict:
        """Background worker — loads the file, returns the RAW signal only.

        Deliberately mirrors only the first few steps of _preview_worker
        (file read + time-window crop). It stops before any filtering,
        polarity correction, or detection call.
        """
        if self.app.signal.filepath is None:
            raise ValueError("No file loaded.")

        def _prog(pct: int, msg: str) -> None:
            self.app.after(0, lambda p=pct, m=msg: self.app._set_progress(p, m))

        _prog(10, "Loading signal from file…")
        sig, detected_ch, _, detected_fs = load_mat_signal(
            self.app.signal.filepath, params["channel"])

        fs = int(detected_fs) if detected_fs is not None else params.get("fs_entered")
        if fs is None:
            return {"needs_fs": len(sig), "detected_ch": detected_ch}

        t0 = params["t_start"]
        t1 = params["t_end"]
        i0 = int(t0 * fs) if t0 > 0 else 0
        i1 = int(t1 * fs) if t1 > 0 else len(sig)
        # The load-time crop in file time: every time in the reports is
        # relative to its start (disclosed as the "Signal crop" row).
        signal_crop = signal_crop_info(t0, t1, len(sig) / fs if fs else None)
        sig = sig[i0:i1]
        # Missing samples bridged for the filters; they become noisy regions.
        sig, gaps = repair_gaps(sig)
        # Spike2 marker channels in this signal's time base ({} otherwise).
        markers = read_spike2_markers(self.app.signal.filepath, t0, t1)
        marker_codes = read_spike2_marker_codes(self.app.signal.filepath, t0, t1)

        if sig.std() < 1e-10:
            raise ValueError("Signal is flat — wrong channel.")

        n_samples = len(sig)
        dur_s     = n_samples / fs
        _prog(70, f"Signal loaded — {dur_s:.0f} s  ({n_samples:,} samples)")

        # ONLY processing step: z-score normalisation for display scale.
        # This is not a "filter" — it never changes morphology, polarity,
        # or which sample is the maximum; it's purely an axis convenience,
        # identical to what "Show raw signal" already displayed pre-preview.
        signal_raw_norm = normalize(sig)
        _prog(100, "Raw signal ready")

        return {
            "fs":           fs,
            "signal_raw":   sig,
            "signal_raw_norm": signal_raw_norm,
            "gaps":         gaps,
            "dur_s":        dur_s,
            "signal_crop":  signal_crop,
            "markers":      markers,
            "marker_codes": marker_codes,
            "detected_ch":  detected_ch,
            "detected_fs":  detected_fs,
            "requested_ch": params["channel"],
            "fs_from_file": detected_fs is not None,
        }

    def on_raw_load_done(self, bundle: dict, gen: "int | None" = None) -> None:
        """Write raw-only state on the main thread and draw the raw trace.

        Mirrors the bookkeeping parts of _on_preview_done (channel/fs
        feedback, KPI reset, status message) but explicitly leaves every
        detection/filtering field at None — signal_flt, all_cands,
        rpeaks_ok, thresh_amp, etc. — so the rest of the app's existing
        "not previewed yet" guards (which already check for None) behave
        correctly until the user clicks Preview Detection.

        *gen* is the recording generation the load started on (None: no
        check): another file opened meanwhile owns the state now.
        """
        if gen is not None and recording_changed(self.app, gen, "Load"):
            return
        if bundle.get("needs_fs"):
            self.ask_fs(bundle, self.load_raw_only)
            return
        fs        = bundle["fs"]
        sig_raw   = bundle["signal_raw"]
        n_samples = len(sig_raw)

        self.app.signal.fs               = fs
        self.app.signal.fs_source = "file" if bundle["fs_from_file"] else "entered"
        self.app.signal.raw       = sig_raw
        self.app.signal.raw_norm  = bundle["signal_raw_norm"]
        self.app.signal.gaps      = bundle.get("gaps")
        self.app.signal.filtered       = None
        self.app.signal.time             = np.arange(n_samples) / fs
        self.app.detection.all_candidates        = None
        self.app.detection.all_prominences        = None
        self.app.signal.no_filter_mode   = True
        self.app.signal.filter_text      = None
        self.app.signal.prepare_params   = None
        self.app.signal.crop             = bundle.get("signal_crop")
        self.app.signal.markers          = bundle.get("markers") or {}
        self.app.signal.marker_codes     = bundle.get("marker_codes") or {}
        self.app.signal.inverted  = False
        self.app.signal.raw_only_loaded  = True
        self.app.ui.nav_pos          = 0.0
        self.app.detection.rpeaks_ok            = None
        self.app.detection.rpeaks_rej           = None
        self.app.detection.thresh_amp           = 0.0
        self.app.detection.rpeaks_manual_excl   = np.array([], dtype=int)
        self.app.detection.rpeaks_manual_added  = np.array([], dtype=int)
        self.app.detection.manual_excluded.clear()
        self.app.detection.checked_places.clear()
        self.app.detection.manual_added.clear()
        # The undo/redo snapshots are edit sets of the peaks just dropped:
        # Ctrl+Z must not bring them back onto this recording.
        self.app.detection.edit_undo.clear()
        self.app.detection.edit_redo.clear()
        self.app.detection_ctrl.update_undo_btns()
        self.app.analysis.results       = None
        self.app.analysis.epoch_df      = None
        self.app.analysis.annotations   = []
        self.app.analysis.noise_regions = gap_noise_regions(bundle.get("gaps"), fs, n_samples)
        self.app.analysis.wave_template = None
        self.app.signal.channel = bundle.get("detected_ch")
        self.app.session.dirty = False
        self.app._generation    = getattr(self.app, "_generation", 0) + 1
        self.app._reset_kpis()
        self.app._reset_result_plots()
        self.app._reset_tab_status_labels()
        self.app.analysis_ctrl.invalidate_autonomic(peaks_changed=False)
        self.app.freshness.reset()
        self.app.ui.computed_at = None
        self.app.ui.peaks_edited_at = None

        if bundle["detected_ch"] != bundle["requested_ch"]:
            if self.app.ent_channel is not None:
                try:
                    self.app.ent_channel.delete(0, "end")
                    self.app.ent_channel.insert(0, bundle["detected_ch"])
                except Exception as _exc:
                    log.debug("Could not update channel entry: %s", _exc)
            self.app.lbl_file.configure(  # type: ignore[union-attr]
                text=f"Auto: {bundle['detected_ch']}", text_color=ORANGE)
        if bundle["fs_from_file"]:
            self.apply_detected_fs(bundle["detected_fs"])
        else:
            self.show_fs_source()

        if self.app.lbl_npeaks is not None:
            self.app.lbl_npeaks.configure(  # type: ignore[union-attr]
                text="Peaks detected: — (click Detect Peaks)", text_color=MUTED)
        if self.app.btn_review_art is not None:
            self.app._set_review_artifacts_enabled(False)
        self.app.detection.agreement_disagree_samples = None
        self.app.detection.agreement_summary = ""
        self.app.detection.agreement_pct = None
        self.app.detection.agreement_peaks = None
        if self.app.btn_check_agreement is not None:
            self.app._set_check_agreement_enabled(False)
        if self.app.lbl_agreement_status is not None:
            self.app.lbl_agreement_status.configure(  # type: ignore[union-attr]
                text="  Not run yet", text_color=LIGHT)

        dur = bundle["dur_s"]
        # The "Kept as typed" note first: the status line is narrow.
        kept = self._take_subject_kept_note()
        kept = f"{kept[5:]}  ·  " if kept else ""
        gap_note = gaps_text(bundle.get("gaps"), fs)
        if gap_note:
            gap_note = (f"{gap_note}, marked as noise: no peak or result is taken "
                        "from them  ·  ")
            log.warning("%s: %s", self.app.signal.filepath, gap_note)
        auto_note, self._auto_channel_note = self._auto_channel_note, ""
        auto_note = f"{auto_note}  ·  " if auto_note else ""
        self.app._set_status(
            f"{gap_note}{kept}{auto_note}Raw signal loaded — {dur:.0f} s  |  {fs} Hz  "
            "→ click Detect Peaks to filter and find R-peaks.",
            ORANGE if (kept or gap_note) else BLUE)
        self.app.tabs.set(TAB_DETECTION)
        self.app._update_ann_count()
        self.app._update_noise_count()
        self.app._update_topbar_filename()
        # Its experiment (ecg.ui.experiment_controller): asked once per file.
        from ecg.ui import experiment_controller
        experiment_controller.after_open(self.app)
        self.app.ui.nav_pos = 0.0
        self.app._sync_nav_pos_entry()
        if self.app.lbl_sig_duration is not None:
            self.app.lbl_sig_duration.configure(  # type: ignore[union-attr]
                text=f"total duration: {dur:.1f} s", text_color=MUTED)
        self.app._draw_detail()

        self.app.analysis.t_start = 0.0
        self.app.analysis.t_end   = 0.0
        self.app._show_window_in_entries()
        if self.app.lbl_analysis_window is not None:
            self.app.lbl_analysis_window.configure(  # type: ignore[union-attr]
                text=f"Raw signal loaded  ·  {dur:.1f} s  ·  not yet analysed",
                text_color=MUTED)

    def preview(self, then_analyze: bool = False) -> None:
        """Load, filter, and detect peaks — fast, no HRV.

        then_analyze=True (set by run_analysis() when Analyze is clicked
        with no peaks yet) chains straight into Core Analysis once
        detection succeeds, instead of leaving the user to notice peaks
        are ready and click Analyze all again.
        """
        if not self.app.signal.filepath:
            # Nothing loaded yet -- open the file picker directly rather
            # than just telling the user to. then_analyze is dropped here:
            # the user still has to trigger detection once a file is
            # chosen, same as clicking Detect Peaks by hand.
            self.app._open_file()
            return
        if self.needs_channel_choice():
            self.choose_channel(lambda _ch: self.preview(then_analyze))
            return
        # Snapshot widget values on the main thread before spawning background work.
        params = dict(self.app._snapshot_params(), fs_entered=self.entered_fs())
        # The recording this detection is for: a result landing on another
        # one is dropped (see recording_changed).
        gen = getattr(self.app, "_generation", 0)
        # pass_result=True: worker returns a bundle; _on_preview_done receives it.
        # This ensures ALL shared state writes happen on the main thread only.
        self.app._start_async(
            self.app.btn_preview, "Loading…", "Loading signal…",
            lambda: self.preview_worker(params),
            lambda bundle: self.on_preview_done(bundle, then_analyze=then_analyze, gen=gen),
            pass_result=True,
        )

    def preview_worker(self, params: dict) -> dict:
        """Background worker — MUST NOT write to self.

        Loads and processes the signal, then returns a plain data bundle.
        All instance-variable writes happen in ``_on_preview_done`` on the
        main thread, preventing data races with Tk resize/redraw callbacks.
        """
        if self.app.signal.filepath is None:
            raise ValueError("No file loaded.")

        def _prog(pct: int, msg: str) -> None:
            """Thread-safe progress update — schedules on the main thread."""
            self.app.after(0, lambda p=pct, m=msg: self.app._set_progress(p, m))

        _prog(2, "Loading signal from file…")
        sig, detected_ch, _, detected_fs = load_mat_signal(
            self.app.signal.filepath, params["channel"])

        # The file's rate, else the one entered for this file; never a default.
        fs = int(detected_fs) if detected_fs is not None else params.get("fs_entered")
        if fs is None:
            return {"needs_fs": len(sig), "detected_ch": detected_ch}
        params = dict(params, fs=fs)     # what prepare_params records

        # Estimation automatique min_rr supprimée.

        t0 = params["t_start"]
        t1 = params["t_end"]
        i0 = int(t0 * fs) if t0 > 0 else 0
        i1 = int(t1 * fs) if t1 > 0 else len(sig)
        # The load-time crop in file time: every time in the reports is
        # relative to its start (disclosed as the "Signal crop" row).
        signal_crop = signal_crop_info(t0, t1, len(sig) / fs if fs else None)
        sig = sig[i0:i1]
        # Missing samples bridged for the filters; they become noisy regions.
        sig, gaps = repair_gaps(sig)
        # Spike2 marker channels in this signal's time base ({} otherwise).
        markers = read_spike2_markers(self.app.signal.filepath, t0, t1)
        marker_codes = read_spike2_marker_codes(self.app.signal.filepath, t0, t1)

        if sig.std() < 1e-10:
            raise ValueError("Signal is flat — wrong channel.")

        n_samples = len(sig)
        dur_s     = n_samples / fs
        _prog(5, f"Signal loaded — {dur_s:.0f} s  ({n_samples:,} samples)")

        # _compute_preview_bundle does all DSP — pure, no self writes
        def _prep_prog(pct: int, msg: str) -> None:
            _prog(5 + int(pct * 0.85), msg)

        signal_bundle = self.compute_preview_bundle(sig, fs, params, _prep_prog, gaps=gaps,
                                                   markers=markers)

        # Run threshold detection on the computed candidates (pure computation)
        thresh = params["thresh"]
        accepted, rejected, thresh_amp = apply_threshold(
            signal_bundle["signal_flt"],
            signal_bundle["all_cands"],
            signal_bundle["all_proms"],
            thresh,
            fs=fs,
        )

        _prog(100, "Done")

        return {
            # Signal identity
            "fs":              fs,
            "signal_raw":      sig,
            "dur_s":           dur_s,
            "signal_crop":     signal_crop,
            "markers":         markers,
            "marker_codes":    marker_codes,
            "detected_ch":     detected_ch,
            "detected_fs":     detected_fs,
            "requested_ch":    params["channel"],
            "fs_from_file":    detected_fs is not None,
            "thresh":          thresh,
            # Prepared signal bundle
            **signal_bundle,
            # Detection results
            "rpeaks_ok":       accepted,
            "rpeaks_rej":      rejected,
            "thresh_amp":      thresh_amp,
            "recommended_min_rr_ms": None,
        }

    # ── The rate of a file that does not give it ─────────────────────────

    def _set_fs_entry(self, text: str) -> None:
        ent = getattr(self.app, "ent_fs", None)
        if ent is None:
            return
        try:
            ent.delete(0, "end")
            ent.insert(0, text)
        except Exception as exc:
            log.debug("ent_fs update failed: %s", exc, exc_info=True)

    def entered_fs(self) -> "Optional[int]":
        """The rate the user gave for the open file, None when there is none:
        field empty or not a rate, or holding what the app wrote there itself
        (another channel's rate, an old session's: app._fs_autofill)."""
        ent = getattr(self.app, "ent_fs", None)
        text = ent.get().strip() if ent is not None else ""
        if text == getattr(self.app, "_fs_autofill", None):
            return None
        return parse_rate(text)

    def ask_fs(self, bundle: dict, retry: "Callable[[], None]") -> None:
        """Main thread: the file gives no rate and none was entered. Nothing
        is loaded until the user gives it; *retry* then runs."""
        path = self.app.signal.filepath
        name = os.path.basename(path or "")
        self.app._set_status(f"{name}: sampling rate not in the file — enter it to go on", ORANGE)

        def _rate(fs: int) -> None:
            if self.app.signal.filepath != path:
                return
            self.app._fs_autofill = None
            self._set_fs_entry(str(fs))
            retry()

        def _cancel() -> None:
            if self.app.signal.filepath != path:
                return
            self.app.ui.running_modules.clear()
            self.app._set_status(
                f"No sampling rate for {name}: nothing computed — click Detect Peaks "
                "to enter it", ORANGE)

        SamplingRateDialog(self.app, name, bundle.get("detected_ch") or "",
                           bundle["needs_fs"], on_rate=_rate, on_cancel=_cancel)

    def show_fs_source(self) -> None:
        """Under the Sampling rate field: where a rate not read from the file
        comes from."""
        source = self.app.signal.fs_source
        try:
            self.app.lbl_fs_source.configure(
                text=("From an older session, not in the file — check it"
                      if source == "session" else "Entered by hand (not in the file)"),
                text_color=ORANGE if source == "session" else MUTED)
        except Exception as exc:
            log.debug("lbl_fs_source configure failed: %s", exc)

    def apply_detected_fs(self, fs: float) -> None:
        """Update the fs entry and source label on the main thread."""
        self._set_fs_entry(str(int(fs)))
        self.app._fs_autofill = str(int(fs))
        self.app.lbl_fs_source.configure(
            text=f"✓ Auto-detected from file: {int(fs)} Hz",
            text_color=GREEN)

    def on_preview_done(self, bundle: dict, then_analyze: bool = False,
                        gen: "int | None" = None) -> None:
        """Atomically write all signal state on the main thread, then draw.

        This is the ONLY place that should assign signal/peak instance variables
        after a preview.  Because it runs via after(0, …) (scheduled by
        _start_async after the background worker finishes), it is guaranteed to
        execute on the Tk main thread with no concurrent background writes.

        *gen* is the recording generation the detection started on (None: no
        check): another file opened meanwhile owns the state now.
        """
        if gen is not None and recording_changed(self.app, gen, "Detect Peaks"):
            return
        if bundle.get("needs_fs"):
            self.ask_fs(bundle, lambda: self.preview(then_analyze))
            return
        fs        = bundle["fs"]
        sig_raw   = bundle["signal_raw"]
        n_samples = len(sig_raw)

        # ── Atomic state update (main thread) ────────────────────────────────
        self.app.signal.fs              = fs
        self.app.signal.fs_source = "file" if bundle["fs_from_file"] else "entered"
        self.app.signal.raw      = sig_raw
        self.app.signal.raw_norm = bundle["signal_raw_norm"]
        self.app.signal.gaps     = bundle.get("gaps")
        # The crop may have changed: the automatic regions follow the gaps,
        # the ones marked by hand stay.
        self.app.analysis.noise_regions = merge_gap_regions(
            self.app.analysis.noise_regions, gap_noise_regions(bundle.get("gaps"), fs, n_samples))
        self.app.signal.filtered      = bundle["signal_flt"]
        self.app.signal.time            = np.arange(n_samples) / fs
        self.app.detection.all_candidates       = bundle["all_cands"]
        self.app.detection.all_prominences       = bundle["all_proms"]
        self.app.signal.no_filter_mode  = bundle["no_filter_mode"]
        self.app.signal.filter_text     = bundle.get("filter_text")
        self.app.signal.prepare_params  = bundle.get("prepare_params")
        self.app.signal.crop            = bundle.get("signal_crop")
        self.app.signal.markers         = bundle.get("markers") or {}
        self.app.signal.marker_codes    = bundle.get("marker_codes") or {}
        self.app.signal.inverted = bundle.get("inverted", False)
        self.app.signal.raw_only_loaded = False
        # recommended_min_rr_ms supprimé — ent_minrr non modifié automatiquement.
        self.app.ui.nav_pos         = 0.0
        # Peak detection results (computed in worker from pure candidates)
        self.app.detection.rpeaks_ok           = bundle["rpeaks_ok"]
        self.app.detection.rpeaks_rej          = bundle["rpeaks_rej"]
        self.app.detection.thresh_amp          = bundle["thresh_amp"]
        self.app.detection.rpeaks_manual_excl  = np.array([], dtype=int)
        self.app.detection.rpeaks_manual_added = np.array([], dtype=int)
        # Manual peak edits are indices into a *specific* detection run --
        # a re-run with different filter/threshold/SG settings can produce
        # a materially different candidate set, so preserving old indices
        # against it risks silently excluding/adding the wrong beats. They
        # ARE always cleared here (correct), but if there was something to
        # lose, note it below rather than discarding it with no trace.
        _had_manual_edits = bool(self.app.detection.manual_excluded or
                                 self.app.detection.manual_added)
        self.app.detection.manual_excluded.clear()
        self.app.detection.checked_places.clear()
        self.app.detection.manual_added.clear()
        # Their undo/redo snapshots go with them: they hold edit sets of the
        # previous run, and Ctrl+Z would put those old exclusions/additions
        # back onto the new detection (and drop its results again).
        self.app.detection.edit_undo.clear()
        self.app.detection.edit_redo.clear()
        self.app.detection_ctrl.update_undo_btns()
        self.app.ui.peaks_edited_at = None     # those edits are gone (context strip)
        # Invalidate all previous analysis state — new file, clean slate
        self.app.analysis.results       = None
        self.app.analysis.epoch_df      = None
        # Annotations/noisy regions are NOT cleared here -- they're time-
        # ranges scoped to the recording, not to one detection run, so
        # they stay valid across a re-detect on the SAME file (changing SG
        # window, threshold, etc.). The genuine new-file case is already
        # handled by reset_for_new_file() (called from load_path() before
        # this ever runs); clearing them here too meant typing an ordinary
        # space into an annotation's own label field -- which triggers
        # this same Detect-Peaks pipeline via the global Space shortcut --
        # silently deleted every annotation and noisy region on the file.
        # The wave template is NOT reset here either: it belongs to the
        # recording (chosen / calibrated by the user, kept in its session),
        # not to one detection run. A new file gets a fresh one from
        # reset_for_new_file(). A different CHANNEL of the same file is a
        # different recording (often another animal, see the Subject
        # auto-fill below): its template was fitted on the previous
        # channel's beats, so it is dropped -- the next Intervals run starts
        # from the saved default, as for a new file.
        _prev_ch = self.app.signal.channel
        _new_ch = bundle.get("detected_ch")
        _template_dropped = (self.app.analysis.wave_template is not None
                             and _prev_ch is not None and _new_ch != _prev_ch)
        if _template_dropped:
            self.app.analysis.wave_template = None
            log.info("Wave template dropped: channel changed %s -> %s",
                     _prev_ch, _new_ch)
        self.app.signal.channel = _new_ch
        self.app.session.dirty = False
        # Increment generation so any in-flight bg workers discard their results
        self.app._generation    = getattr(self.app, "_generation", 0) + 1
        # Reset UI to blank state
        self.app._reset_kpis()
        self.app._reset_result_plots()
        self.app._reset_tab_status_labels()
        self.app._reset_hrv_readouts()
        self.app.analysis_ctrl.invalidate_autonomic()

        # ── UI feedback for auto-detected channel / fs ────────────────────────
        def _subject_from_channel(name: str) -> Optional[str]:
            # A column of a multi-column variable ("data[1]", see
            # loaders._split_channels): its index is not a subject number.
            name = re.sub(r"\[\d+\]$", "", name)
            digits = "".join(ch for ch in name if ch.isdigit())
            return digits if digits else None

        if bundle["detected_ch"] != bundle["requested_ch"]:
            if self.app.ent_channel is not None:
                try:
                    self.app.ent_channel.delete(0, "end")
                    self.app.ent_channel.insert(0, bundle["detected_ch"])
                except Exception as _exc:
                    log.debug("Could not update channel entry: %s", _exc)

            if self.app.ent_subject is not None:
                subject_id = _subject_from_channel(bundle["detected_ch"])
                current_subject = self.app.ent_subject.get().strip()
                # Only over the placeholder: a subject read from the file
                # name (autofill_subject_from_name) or typed is kept.
                if subject_id and (not current_subject or is_default_subject(current_subject)):
                    try:
                        self.app.ent_subject.delete(0, "end")
                        self.app.ent_subject.insert(0, subject_id)
                        # Put there by the app: the next file may replace it.
                        self.app._subject_autofill = subject_id
                    except Exception as _exc:
                        log.debug("Could not update subject entry: %s", _exc)

            self.app.lbl_file.configure(  # type: ignore[union-attr]
                text=f"Auto: {bundle['detected_ch']}", text_color=ORANGE)
        if bundle["fs_from_file"]:
            self.apply_detected_fs(bundle["detected_fs"])
        else:
            self.show_fs_source()

        # Update peak count label and signal quality
        n = len(self.app.detection.rpeaks_ok)  # type: ignore[union-attr]
        color = GREEN if n > 10 else RED
        if self.app.lbl_npeaks is not None:
            self.app.lbl_npeaks.configure(text=f"Peaks detected: {n}", text_color=color)  # type: ignore[union-attr]
        if self.app.btn_review_art is not None:
            self.app._set_review_artifacts_enabled(n > 4)
        # Same rule as after a threshold change (run_detection): the check
        # needs peaks only. Detect Peaks used to leave it disabled until then.
        if self.app.btn_check_agreement is not None:
            self.app._set_check_agreement_enabled(n > 4)
        self.app._update_signal_quality(self.app.detection.rpeaks_ok)  # type: ignore[union-attr]
        # Artifact review sits in the always-visible Signal quality panel,
        # beside the peaks it edits: nothing to open.

        dur = bundle["dur_s"]
        detector_warning = bundle.get("detector_warning")
        edits_note = ("  ·  previous manual peak edits cleared (re-detected)"
                      if _had_manual_edits else "")
        if _template_dropped:
            edits_note += (f"  ·  wave template of channel {_prev_ch} dropped "
                           f"(channel {_new_ch} starts from the saved default)")
            if getattr(self.app, "lbl_template_info", None) is not None:
                self.app.lbl_template_info.configure(  # type: ignore[union-attr]
                    text=pending_template_info_text(), text_color=MUTED)
        kept = self._take_subject_kept_note()
        edits_note += kept
        gap_note = gaps_text(bundle.get("gaps"), fs)
        if gap_note:
            edits_note += f"  ·  {gap_note} marked as noise"
            kept = kept or gap_note
        subtraction = bundle.get("stim_subtraction")
        if subtraction is not None:
            sub_note = (f"{subtraction.n_done} stimulation pulses subtracted (Show raw signal "
                        "off to see the trace used)" if subtraction.n_done else
                        f"stimulation pulses not subtracted ({subtraction.reason})")
            edits_note += f"  ·  {sub_note}"
            kept = kept or sub_note
        n_stim = bundle.get("n_stim_artifacts")
        if n_stim is not None:
            if not bundle.get("no_filter_mode"):
                stim_note = "stimulation artifacts not removed (Filtering is on)"
            elif not len(stim_pulses(bundle.get("markers"))):
                stim_note = "no stimulation pulse in this file: no artifact removed"
            else:
                stim_note = f"{n_stim} stimulation artifact{'s' if n_stim != 1 else ''} removed"
            edits_note += f"  ·  {stim_note}"
            kept = kept or stim_note
        if detector_warning:
            self.app._set_status(detector_warning + edits_note, ORANGE)
            if bundle.get("ml_no_model"):
                expand = getattr(self.app, "_set_ml_expanded", None)
                if expand is not None:
                    expand(True)
                refresh = getattr(self.app, "refresh_ml_status", None)
                if refresh is not None and getattr(self.app, "lbl_ml_status", None) is not None:
                    refresh()
        else:
            self.app._set_status(
                f"Signal ready — {n} peaks  |  {dur:.0f} s  |  {fs} Hz  "
                f"→ adjust threshold then click Analyze all.{edits_note}",
                ORANGE if kept else GREEN)
        self.app.tabs.set(TAB_DETECTION)
        self.app._update_ann_count()   # refresh count (annotations persist across re-detect)
        self.app._update_noise_count()
        # A trace whose R waves look negative: the Polarity? chip suggests
        # inverting it (raw view has no auto-flip; a manual flip may be wrong).
        hint = getattr(self.app, "_update_polarity_hint", None)
        if callable(hint):
            hint()
        # Sync nav bar
        self.app.ui.nav_pos = 0.0
        self.app._sync_nav_pos_entry()
        if self.app.lbl_sig_duration is not None:
            self.app.lbl_sig_duration.configure(  # type: ignore[union-attr]
                text=f"total duration: {dur:.1f} s", text_color=MUTED)
        self.app._draw_detail()
        # HRV tab's RR/HR tachogram is live from rpeaks_ok/fs alone (see
        # PlotController.refresh_live_rr) -- same "no Core Analysis
        # dependency" reasoning as the Detection tab's own mini-strip just
        # drawn above, so it doesn't need to wait for Analyze either.
        self.app.plot_ctrl.refresh_live_rr()

        # Reset analysis window on new signal load and update feedback label
        self.app.analysis.t_start = 0.0
        self.app.analysis.t_end   = 0.0
        self.app._show_window_in_entries()
        if self.app.lbl_analysis_window is not None:
            self.app.lbl_analysis_window.configure(  # type: ignore[union-attr]
                text=f"Full signal  ·  {n} peaks  ·  {dur:.1f} s",
                text_color=MUTED)

        # Chain back into Analyze (see run_analysis()'s "no peaks yet" path)
        # now that detection has produced a usable peak set. Below 5 peaks,
        # run_analysis()'s own "Too few peaks" guard applies -- let the user
        # see that dialog and adjust settings instead of looping silently.
        if then_analyze and n >= 5:
            self.app.analysis_ctrl.run_analysis()

    def windowed_peaks(self) -> "Optional[np.ndarray]":
        """Return a copy of _rpeaks_ok filtered to the current analysis window.

        If no window is set (both bounds = 0), returns the full array.
        Returns None if _rpeaks_ok is None.

        This is the single source of truth for all analysis methods
        (_run_freq, _run_nonlinear, _run_intervals, _run_arrhythmia_analysis,
        _compute_epochs, _compute_rolling_hrv) — they all call this instead of
        doing ``self.app.detection.rpeaks_ok.copy()`` directly.
        """
        if self.app.detection.rpeaks_ok is None or self.app.signal.fs is None:
            return None
        rp = self.app.detection.rpeaks_ok.copy()
        t0 = self.app.analysis.t_start
        t1 = self.app.analysis.t_end
        if t0 <= 0 and t1 <= 0:
            return rp          # no window — full signal
        fs   = self.app.signal.fs
        mask = rp / fs >= t0
        if t1 > 0:
            mask &= rp / fs <= t1
        return rp[mask]

    def apply_analysis_window(self) -> None:
        """Read the analysis window entries and store in _analysis_t_start/_end.

        Updates the feedback label with the peak count inside the window.
        Does NOT re-run detection or analysis — the window is applied on
        the next Core Analysis run.
        """
        if self.app.ent_analysis_t0 is None or self.app.ent_analysis_t1 is None:
            return

        try:
            t0_raw = self.app.ent_analysis_t0.get().strip()  # type: ignore[union-attr]
            t1_raw = self.app.ent_analysis_t1.get().strip()  # type: ignore[union-attr]
            t0 = float(t0_raw) if t0_raw else 0.0
            t1 = float(t1_raw) if t1_raw else 0.0
        except ValueError:
            self.app._set_status("Invalid window — enter numeric values.", RED)
            return

        # Validate
        if t1 > 0 and t0 >= t1:
            self.app._set_status("Start bound must be less than the end bound.", RED)
            return
        if self.app.signal.time is not None and t1 > float(self.app.signal.time[-1]) + 0.1:
            self.app._set_status(
                f"End bound exceeds the signal duration ({self.app.signal.time[-1]:.1f} s).", ORANGE)

        self.app.analysis.t_start = t0
        self.app.analysis.t_end   = t1

        # Feedback: count peaks in window
        if self.app.detection.rpeaks_ok is not None and self.app.signal.fs is not None:
            fs = self.app.signal.fs
            t_end_eff = float(self.app.signal.time[-1]) if (self.app.signal.time is not None and t1 == 0) else t1
            mask = (self.app.detection.rpeaks_ok / fs >= t0)
            if t1 > 0:
                mask &= (self.app.detection.rpeaks_ok / fs <= t1)
            n = int(mask.sum())
            dur = (t_end_eff - t0) if t1 > 0 else (float(self.app.signal.time[-1]) - t0 if self.app.signal.time is not None else 0)
            label_txt = (f"✓  {n} peaks  ·  {t0:.1f} s → {t_end_eff:.1f} s  ({dur:.1f} s)"
                         if t0 > 0 or t1 > 0
                         else f"✓  {n} peaks  ·  full signal")
            color = GREEN if n >= 5 else ORANGE
        else:
            label_txt = "✓  Window applied — run analysis"
            color = MUTED

        if self.app.lbl_analysis_window is not None:
            self.app.lbl_analysis_window.configure(  # type: ignore[union-attr]
                text=label_txt, text_color=color)

        self.app._set_status(
            "Analysis window updated — click Analyze all to refresh.", BLUE)
        self._flag_autonomic_window()

    def _flag_autonomic_window(self) -> None:
        """An Autonomic result computed on another analysis window is now
        stale: its status label says so (it is not dropped -- like the core
        results, it stays until recomputed)."""
        ctrl = getattr(self.app, "analysis_ctrl", None)
        if ctrl is not None and hasattr(ctrl, "refresh_autonomic_status"):
            try:
                ctrl.refresh_autonomic_status()
            except Exception as exc:
                log.debug("autonomic status refresh failed: %s", exc)

    def reset_analysis_window(self) -> None:
        """Reset analysis window to full signal."""
        self.app.analysis.t_start = 0.0
        self.app.analysis.t_end   = 0.0
        self.app._show_window_in_entries()
        if self.app.lbl_analysis_window is not None:
            # Recompute peak count for full signal
            if self.app.detection.rpeaks_ok is not None:
                n = len(self.app.detection.rpeaks_ok)
                dur = float(self.app.signal.time[-1]) if self.app.signal.time is not None else 0
                self.app.lbl_analysis_window.configure(  # type: ignore[union-attr]
                    text=f"✓  Full signal  ·  {n} peaks  ·  {dur:.1f} s",
                    text_color=GREEN)
            else:
                self.app.lbl_analysis_window.configure(  # type: ignore[union-attr]
                    text="", text_color=MUTED)
        self.app._set_status("Analysis window reset — full signal.", MUTED)
        self._flag_autonomic_window()

    def compute_filter_preview_segment(
        self, t_start: float, t_end: float,
    ) -> "Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]":
        """Compute a live-filtered preview of the signal over [t_start, t_end].

        Operates ONLY on the visible window (+ a short margin to absorb
        filtfilt edge transients) using the CURRENT filter widget values
        (HP/LP cutoffs, notch, clean method) — never on the full recording.
        This is intentionally cheap: it never touches ``self.app.signal.filtered``
        or any detection state, so it's safe to recompute on every redraw
        without affecting Preview Detection / Run Full Analysis results.

        Returns (t_slice, raw_slice_norm, filt_slice_norm), or None if the
        raw signal isn't loaded yet or the window is too short to filter.
        """
        if self.app.signal.raw is None or self.app.signal.fs is None or self.app.signal.time is None:
            return None
        fs = self.app.signal.fs

        margin = 1.0  # seconds — absorbs filtfilt edge transients
        lo_t = max(0.0, t_start - margin)
        hi_t = min(float(self.app.signal.time[-1]), t_end + margin)
        lo_i = int(lo_t * fs)
        hi_i = int(hi_t * fs)
        if hi_i - lo_i < int(0.5 * fs):
            return None  # too short to filter meaningfully

        seg_raw = np.asarray(self.app.signal.raw[lo_i:hi_i], dtype=float)

        lp_v         = self.app._safe_float(self.app.ent_lp, MouseECG.BP_LO_HZ)
        hp_v         = self.app._safe_float(self.app.ent_hp, MouseECG.BP_HI_HZ)
        notch_on     = bool(self.app.sw_notch.get()) if self.app.sw_notch is not None else False
        clean_method = self.app.cb_clean.get() if self.app.cb_clean is not None else "none"

        seg = seg_raw.copy()
        try:
            seg = bandpass(seg, fs, lp_v, hp_v)
        except Exception as exc:
            log.debug("filter preview: bandpass skipped — %s", exc)
        if notch_on:
            try:
                seg = notch(seg, fs)
            except Exception as exc:
                log.debug("filter preview: notch skipped — %s", exc)
        try:
            if nk is not None and clean_method != "none":
                seg = nk.ecg_clean(seg, sampling_rate=fs, method=clean_method)
        except Exception as exc:
            log.debug("filter preview: ecg_clean skipped — %s", exc)

        seg      = normalize(np.asarray(seg, dtype=float))
        raw_norm = normalize(seg_raw)

        # Trim the margin back off — only the visible window is returned
        off0 = int(round((t_start - lo_t) * fs))
        off1 = off0 + int(round((t_end - t_start) * fs))
        off1 = min(off1, len(seg), len(raw_norm))
        off0 = min(off0, off1)
        t_slice = self.app.signal.time[lo_i:hi_i][off0:off1]
        return t_slice, raw_norm[off0:off1], seg[off0:off1]

    def on_filter_preview_toggle(self) -> None:
        """Toggle the before/after filter overlay and redraw."""
        self.app.ui.filter_preview_on = bool(self.app.sw_filter_preview.get()) if self.app.sw_filter_preview is not None else False
        self.app._draw_detail()

    def refresh_filter_preview(self) -> None:
        """Recompute the filter-preview overlay with current widget values.

        Bound to HP/LP entry <Return>/<FocusOut> and notch/clean-method
        changes — the preview segment isn't auto-reactive to keystrokes,
        only re-evaluated on these discrete commit events, matching how
        the rest of the sidebar (Preview Detection button) already works.

        Deliberately a no-op when `filter_preview_on` is False -- editing
        lp/hp/notch/clean-method has no visible effect until the user
        enables "Preview filter effect" or clicks "Preview Detection". This
        is the existing convention, not a bug: any new filter widget should
        call this same method on change (see ent_lp/ent_hp/sw_notch/cb_clean
        bindings in app.py's FILTERS section) rather than forcing the
        overlay on, to keep behaviour consistent across the panel.
        """
        if self.app.ui.filter_preview_on:
            self.app._draw_detail()

    def load_path(self, path: str, channel: "Optional[str]" = None,
                  ask_save: bool = True) -> None:
        """Open *path*: restore its saved session (asked), else load its raw
        signal once the user has chosen the channel. *channel* (Choose…
        beside Channel on the open file): load that channel directly, no
        session restore and no channel question. *ask_save*: when the
        recording open has work not in its session, ask first whether to
        save it (ecg.ui.unsaved); False once that is settled."""
        # A job is running on the current recording: refuse before resetting
        # anything. Resetting now would put this file's name on the old
        # file's data (the job's result lands afterwards), and this file's
        # own load would be refused by the busy guard anyway -- it would
        # never be read.
        if getattr(self.app, "_async_busy", False):
            self.app._set_status(
                f"Another operation is running — open {os.path.basename(path)} "
                "again once it finishes", ORANGE)
            return
        if not os.path.exists(path):
            messagebox.showerror("Not found", f"File not found:\n{path}")
            return
        if ask_save and unsaved.has_unsaved_work(self.app):
            what = (f"loading channel {channel}" if channel
                    else f"opening {os.path.basename(path)}")
            unsaved.leave(self.app, what,
                          lambda: self.load_path(path, channel=channel, ask_save=False))
            return
        # Full reset before loading a new file so the app looks exactly like
        # it did at startup — no stale results, plots, or arrhythmia cards
        # from the previous recording.
        # Another channel of the same file: the rate given for it stays.
        kept_fs = (self.entered_fs() if path == self.app.signal.filepath
                   and self.app.signal.fs_source == "entered" else None)
        self.reset_for_new_file()
        if kept_fs is not None:
            self._set_fs_entry(str(kept_fs))
        self.app.signal.filepath = path
        self._channel_chosen_for = path if channel else None
        if channel:
            self._set_channel_entry(channel)
        self.app.session.recording_notes = get_notes(path) if _DB_AVAILABLE else ""
        # Mirrors recording_notes above: the registry is the authoritative
        # source (also backs the ML training dialog's file list), the
        # session JSON is a fallback restored below when sqlite is unavailable.
        # "Is a training example" is the training cache's answer (the
        # registry's verified_for_training flag mirrors it: older registries
        # may hold the flag without a cached example).
        self.app.session.verified_for_training = self.app.session_ctrl.is_training_example(path)
        self.app.session_ctrl.sync_verified_switch()
        self.app.lbl_file.configure(text=os.path.basename(path), text_color=GREEN)  # type: ignore[union-attr]
        # Subject and sex from the file name; a saved session of the file
        # then restores its own (apply_recording_fields).
        self.autofill_subject_from_name(path)
        self.app._add_recent(path)
        if channel:
            self.load_raw_only()
            return
        # ── Try to restore a previously saved session ───────────────
        # Fully async now (including the session-file check itself) --
        # try_restore_session decides on its own, once the check completes,
        # whether to restore or fall through to load_raw_only(); there's no
        # synchronous answer to branch on here any more.
        self.app._try_restore_session(path)

    def _take_subject_kept_note(self) -> str:
        """The "Kept as typed" note of autofill_subject_from_name, once (the
        loading status lines replace the one it set), as a status suffix."""
        note = getattr(self.app, "_subject_kept_note", "") or ""
        self.app._subject_kept_note = ""
        return f"  ·  {note}" if note else ""

    def autofill_subject_from_name(self, path: str) -> None:
        """Fill the Subject ID and Sex entries from the name of *path*
        (ecg.io.subject_name: "Stim BNST - 1146 F.smr" gives 1146 and F),
        each one only while it holds what the app put there: empty, the
        placeholder ("subject_01"), or the value auto-filled for the
        previous file (app._subject_autofill / _sex_autofill). A value typed
        by the user is never replaced. An auto-filled subject the new name
        does not give goes back to the placeholder, an auto-filled sex to
        empty: they belonged to the previous file."""
        app = self.app
        subject, sex = subject_from_filename(path)
        kept: "list[str]" = []      # typed values the name contradicts
        ent = getattr(app, "ent_subject", None)
        if ent is not None:
            try:
                cur = ent.get().strip()
                auto = getattr(app, "_subject_autofill", None)
                was_auto = bool(auto) and cur == auto
                if not cur or is_default_subject(cur) or was_auto:
                    new = subject or (DEFAULT_SUBJECT if was_auto else cur)
                    if new != cur:
                        ent.delete(0, "end")
                        ent.insert(0, new)
                    app._subject_autofill = subject
                elif subject and cur != subject:
                    kept.append(f"subject {cur} (the file name says {subject})")
            except Exception as exc:
                log.debug("Could not fill the subject from the file name: %s", exc)
        ent = getattr(app, "ent_sex", None)
        if ent is not None:
            try:
                cur = ent.get().strip()
                auto = getattr(app, "_sex_autofill", None)
                if not cur or (bool(auto) and cur == auto):
                    new = sex or ""
                    if new != cur:
                        ent.delete(0, "end")
                        if new:
                            ent.insert(0, new)
                    app._sex_autofill = sex
                elif sex and cur.upper() != sex:
                    kept.append(f"sex {cur} (the file name says {sex})")
            except Exception as exc:
                log.debug("Could not fill the sex from the file name: %s", exc)
        app._subject_kept_note = ""
        if kept:
            # The typed value stays, but say so: it may belong to the
            # previous animal.
            note = "Kept as typed: " + "; ".join(kept) + "."
            app._subject_kept_note = note
            set_status = getattr(app, "_set_status", None)
            if callable(set_status):
                try:
                    set_status(note, ORANGE)
                except Exception as exc:
                    log.debug("subject-kept status failed: %s", exc)
        try:
            app._update_topbar_filename()
        except Exception as exc:
            log.debug("topbar filename refresh failed: %s", exc)

    def reset_for_new_file(self) -> None:
        """Reset ALL analysis state and UI to the startup blank slate.

        Called every time a new file is opened so there is zero carry-over
        from the previous recording.  Sidebar *parameter* widgets (channel,
        thresholds, filters) are intentionally kept — users typically
        want the same settings for consecutive recordings from the same rig.
        The sampling rate is not a setting but a property of the file: it is
        cleared, and read from the next file or asked.

        IMPORTANT: must NOT call _init_state() — that method also zeroes out
        all widget-reference attributes (ent_channel, ent_fs, …) which are
        already live in the UI, causing AttributeError on the next snapshot.
        Only data variables are reset here.
        """
        unsaved.forget(self.app)          # nothing saved yet for the next file
        # ── 1. Data-only state reset (no widget refs) ─────────────────────
        self.app.signal.filepath             = None
        self.app.signal.raw           = None
        self.app.signal.raw_norm      = None
        self.app.signal.filtered           = None
        self.app.signal.time                 = None
        self.app.signal.fs_source            = None
        self.app._fs_autofill                = None
        self._set_fs_entry("")
        if getattr(self.app, "lbl_fs_source", None) is not None:
            self.app.lbl_fs_source.configure(text="")
        self.app.detection.rpeaks_ok            = None
        self.app.detection.rpeaks_rej           = None
        self.app.detection.all_candidates            = None
        self.app.detection.all_prominences            = None
        self.app.detection.thresh_amp           = 0.0
        self.app.analysis.results              = None
        self.app.analysis.epoch_df             = None
        self.app.analysis.rolling_hrv_df       = None
        self.app.analysis.windowed_view        = {}
        self.app.analysis_ctrl.invalidate_autonomic(peaks_changed=False)
        self.app.freshness.reset()
        self.app.ui.computed_at = None
        self.app.ui.peaks_edited_at = None
        self.app.analysis.t_start      = 0.0
        self.app.analysis.t_end        = 0.0
        self.app._show_window_in_entries()
        if self.app.ui.hover_after_id is not None:
            try:
                self.app.after_cancel(self.app.ui.hover_after_id)
            except (tk.TclError, ValueError):
                log.debug("hover job already gone", exc_info=True)
        self.app.detection.hover_samp       = None
        self.app.detection.hover_samp_near  = False
        self.app.ui.hover_after_id   = None
        self.app.analysis.breathing            = None
        self.app.analysis.breathing_tuning     = None
        self.app.analysis.breathing_basis      = None
        self.app.analysis.breathing_review     = []
        self.app.analysis.breathing_detected   = None
        self.app.analysis.breathing_edits      = []
        self.app.analysis.breathing_settings   = None
        refresh_br = getattr(self.app, "_refresh_breathing_tab", None)
        if refresh_br is not None:
            refresh_br()
        self.app.analysis.arrhythmia_events    = []
        self.app.analysis.arrhythmia_tsv       = ""
        self.app.analysis.premature_summary    = None
        self.app.analysis.arrhythmia_basis     = None
        self.app.analysis.arrhythmia_run       = None
        self.app.analysis.arr_selected_idx     = -1
        self.app.analysis.arr_nav_pos          = 0.0
        self.app.analysis.arr_win              = 3.0
        self.app.analysis.arr_edit_mode        = False
        self.app.detection.sig_quality          = None
        self.app.analysis.artifact_report      = None
        self.app.analysis.artifact_candidates  = []
        self.app.detection.manual_excluded      = set()
        self.app.detection.checked_places       = []
        self.app.detection.rpeaks_manual_excl   = None
        self.app.detection.manual_added         = set()
        self.app.detection.rpeaks_manual_added  = None
        self.app.detection.edit_mode            = False
        self.app.detection.edit_free_placement  = False
        self.app.detection.edit_noise_mode      = False
        self.app.detection.edit_undo            = []
        self.app.detection.edit_redo            = []
        self.app.ui.nav_pos              = 0.0
        self.app.signal.inverted      = False
        self.app.signal.channel       = None
        self.app.signal.markers       = {}
        self.app.signal.marker_codes  = {}
        self.app.signal.raw_only_loaded      = False
        self.app.ui.thr_debounce_id      = None
        self.app.analysis.annotations          = []
        self.app.analysis.noise_regions       = []
        self.app.signal.gaps                  = None
        self.app.ui.tsv_store            = {}
        self.app.analysis.wave_template        = None
        # The Compare segments setup belongs to the previous recording: a
        # setup waiting to be applied (restored session, tab not opened
        # since) and the old tab's rows are never carried to this one. A
        # session of the new file restores its own after the load.
        self.app._compare_pending_setup = None
        self.app._compare_setup_getter  = None
        self.app._compare_setup_key     = None
        self.app._compare_refresh_stim  = None
        self.app.session.dirty        = False
        self.app.session.verified_for_training = False
        self.app._generation           = getattr(self.app, "_generation", 0) + 1  # invalidate async workers
        self.app.ui.running_modules.clear()
        # The edit buttons follow the modes just reset (they kept showing ON).
        for sync in (getattr(self.app.detection_ctrl, "sync_edit_buttons", None),
                     getattr(self.app.analysis_ctrl, "sync_arr_edit_btn", None)):
            if callable(sync):
                try:
                    sync()
                except Exception as exc:
                    log.debug("edit buttons not synced after a file change: %s", exc)

        # ── 2. Result plots → placeholder ────────────────────────────────
        for slot in self.app._slots.values():
            try:
                slot._draw_fn = None
                slot._show_placeholder()
            except Exception as e:
                log.debug("slot placeholder reset failed: %s", e)

        # ── 3. KPI bar ────────────────────────────────────────────────────
        for lbl in self.app._kpi.values():
            try:
                lbl.configure(text="—", text_color=MUTED)
            except Exception as e:
                log.debug("KPI label reset failed: %s", e)

        self.app.plot_ctrl.reset_rhythm_view()
        if getattr(self.app, "lbl_qtc_rr", None) is not None:
            self.app.lbl_qtc_rr.configure(text="")

        # ── 4. Status labels ──────────────────────────────────────────────
        self.app._set_status("File loaded — run Detection", MUTED)
        self.app._set_progress(0, "")
        if self.app.lbl_file is not None:
            self.app.lbl_file.configure(text="Loading…", text_color=MUTED)  # type: ignore[union-attr]

        # ── 5. Sidebar detection status ───────────────────────────────────
        if self.app.lbl_npeaks is not None:
            self.app.lbl_npeaks.configure(  # type: ignore[union-attr]
                text="Run detection", text_color=MUTED)

        # ── 6. Disable per-tab on-demand buttons ─────────────────────────
        try:
            self.app._set_result_btns_enabled(
                False, ("btn_run_freq", "btn_run_nonlin", "btn_run_ivl",
                        "btn_run_arrhythmia", "btn_save_session"))
        except Exception as e:
            log.debug("widget disable failed: %s", e)

        # ── 7. Per-tab status labels ──────────────────────────────────────
        if self.app.lbl_freq_status is not None:
            self.app.lbl_freq_status.configure(  # type: ignore[union-attr]
                text="  Click Analyze all first", text_color=MUTED)
        if self.app.lbl_nonlin_status is not None:
            self.app.lbl_nonlin_status.configure(  # type: ignore[union-attr]
                text="  Click Analyze all first", text_color=MUTED)
        if self.app.lbl_ivl_status is not None:
            self.app.lbl_ivl_status.configure(  # type: ignore[union-attr]
                text="  Click Analyze all first", text_color=MUTED)
        if self.app.lbl_arrhythmia_status is not None:
            self.app.lbl_arrhythmia_status.configure(  # type: ignore[union-attr]
                text="  Click Analyze all first", text_color=MUTED)
        if self.app.lbl_roll_status is not None:
            self.app.lbl_roll_status.configure(  # type: ignore[union-attr]
                text="  Click Analyze all first", text_color=MUTED)

        # ── 8. Textboxes ──────────────────────────────────────────────────
        for tb_attr in ("txt_rr", "txt_td", "txt_fd", "txt_nl"):
            tb = getattr(self.app, tb_attr, None)
            if tb is not None:
                try:
                    self.app._set_textbox(tb, "")
                except Exception as e:
                    log.debug("_set_textbox clear failed: %s", e)
        # The tables, their Copy for Excel and labels of Epochs and Sliding.
        self.app.analysis_ctrl.clear_epochs_view()
        self.app.analysis_ctrl.clear_rolling_view()

        # ── 9. Arrhythmia event cards ─────────────────────────────────────
        if self.app._arr_card_widgets is not None:
            for w in self.app._arr_card_widgets:
                try:
                    w.destroy()
                except tk.TclError:
                    log.debug("event card already destroyed", exc_info=True)
            self.app._arr_card_widgets.clear()
        self.app.analysis_ctrl.refresh_premature_label()
        self.app.analysis_ctrl.refresh_events_head()
        sync = getattr(self.app, "_sync_arr_edit_btn", None)
        if sync is not None:
            sync()      # edit mode is off (above): so are the button and hint
        for name in ("arr_ribbon", "arr_detail"):
            slot = self.app._slots.get(name)
            if slot is not None:
                slot._draw_fn = None
                slot._show_placeholder()
        if self.app.lbl_arr_event_title is not None:
            try:
                self.app.lbl_arr_event_title.configure(  # type: ignore[union-attr]
                    text="← Click on an event", text_color=MUTED)
            except Exception as e:
                log.debug("lbl_arr_event_title reset failed: %s", e)

        # ── 9b. Interpretation cards ──────────────────────────────────────
        # Détruire TOUS les enfants du scroll (groupes + cartes) pour éviter
        # que des frames grises orphelines restent visibles après un nouveau fichier.
        # interpretation tab removed — no-op
        self.app._interp_cards = {}
        self.app._interp_ref_labels = {}

        # ── 10. Session UI ────────────────────────────────────────────────
        self.app._update_session_ui(has_session=False)

        # ── 11. Disconnect RR click handler ──────────────────────────────
        if self.app.ui.rr_click_cid is not None:
            try:
                self.app._slots["rr"].canvas.mpl_disconnect(self.app.ui.rr_click_cid)
            except Exception as e:
                log.debug("mpl_disconnect (rr_click_cid) failed: %s", e)
            self.app.ui.rr_click_cid = None

        # ── 12. Switch to Detection tab so user lands in the right place ──
        try:
            self.app.tabs.set(TAB_DETECTION)
        except Exception as e:
            log.debug("tabs.set Detection (reset) failed: %s", e)
