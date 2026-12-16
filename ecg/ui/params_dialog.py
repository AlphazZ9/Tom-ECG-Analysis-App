# -*- coding: utf-8 -*-
"""
ecg.ui.params_dialog
--------------------
ECGApp advanced-parameters dialog.
Mixin of ECGApp (see ecg/ui/app.py).
"""
from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING
import customtkinter as ctk  # type: ignore[import-untyped]
import tkinter as tk
from ecg.ui.theme import (
    PANEL, CARD, BORDER, BORDER2, MUTED, LIGHT, RED, BLUE, GREEN,
    ORANGE, BLUE_DARK, PURPLE, ORANGE_DARK, SPACE_XS, SPACE_S,
    SPACE_M, SPACE_L, FONT_LABEL, FONT_SMALL, FONT_KPI_LABEL, FONT_SIDEBAR_HDR,
)
from ecg.ui.theme import combo_style, input_style
from ecg.ui.theme import button_style
from ecg.io import analyze_all_prefs, channel_prefs

log = logging.getLogger("ecg")

# Mixin of ECGApp: `self: ECGApp` shows pyright the whole app surface, so a
# typo in self.xxx is reported. It is deliberately not a supertype of this
# class, which is the one check switched off here.
# pyright: reportGeneralTypeIssues=false
if TYPE_CHECKING:
    from ecg.ui.app import ECGApp


class ParamsDialogMixin:
    """ECGApp advanced-parameters dialog."""

    def _open_params_dialog(self: ECGApp) -> None:
        """Open a dedicated floating parameters window with all settings clearly grouped."""
        win = ctk.CTkToplevel(self)
        win.title("Parameters")
        win.geometry("540x720")
        win.configure(fg_color=PANEL)
        win.resizable(True, True)
        win.grab_set()
        win.lift()

        scroll = ctk.CTkScrollableFrame(win, fg_color=PANEL,
                                        scrollbar_button_color=BORDER,
                                        scrollbar_button_hover_color=BORDER2)
        scroll.pack(fill="both", expand=True, padx=0, pady=0)
        s = scroll
        px = dict(padx=SPACE_L)

        def _sec(title: str, color: str = BLUE) -> ctk.CTkFrame:
            hdr = ctk.CTkFrame(s, fg_color=PANEL, corner_radius=8)
            hdr.pack(fill="x", padx=SPACE_M, pady=(SPACE_M, SPACE_XS))
            ctk.CTkFrame(hdr, height=3, fg_color=color, corner_radius=2).pack(fill="x")
            ctk.CTkLabel(hdr, text=title, font=FONT_SIDEBAR_HDR,
                         text_color=color, anchor="w").pack(padx=SPACE_M, pady=(SPACE_S, SPACE_S), fill="x")
            body = ctk.CTkFrame(s, fg_color=CARD, corner_radius=6)
            body.pack(fill="x", padx=SPACE_M, pady=(0, SPACE_S))
            return body

        def _row_entry(parent, label: str, widget_attr: str) -> ctk.CTkEntry:
            row = ctk.CTkFrame(parent, fg_color="transparent")
            row.pack(fill="x", **px, pady=(SPACE_S, 0))
            row.columnconfigure(1, weight=1)
            ctk.CTkLabel(row, text=label, font=FONT_SMALL, text_color=MUTED,
                         anchor="w", width=160).grid(row=0, column=0, sticky="w")
            # Mirror value from the main window's widget
            src: Optional[ctk.CTkEntry] = getattr(self, widget_attr, None)
            default = src.get() if src is not None else ""
            ent = ctk.CTkEntry(row, **input_style())
            ent.insert(0, default)
            ent.grid(row=0, column=1, sticky="ew", padx=(SPACE_S, 0))
            return ent

        def _row_switch(parent, label: str, widget_attr: str) -> ctk.CTkSwitch:
            src: Optional[ctk.CTkSwitch] = getattr(self, widget_attr, None)
            is_on = bool(src.get()) if src is not None else False
            sw = ctk.CTkSwitch(parent, text=label, font=FONT_LABEL, text_color=MUTED,
                               progress_color=BLUE, button_color=BORDER2)
            if is_on:
                sw.select()
            sw.pack(**px, anchor="w", pady=(SPACE_S, SPACE_XS))
            return sw

        # ── FILE & SUBJECT ─────────────────────────────────────────────────
        f0 = _sec("File & Subject", BLUE_DARK)
        dlg_channel = _row_entry(f0, "Channel name",    "ent_channel")
        dlg_subject = _row_entry(f0, "Subject ID",      "ent_subject")
        # When a file opens: ask which channel to analyse (default), or open
        # the one that looks most like an ECG (Choose... still changes it).
        dlg_auto_ch = ctk.CTkSwitch(f0, text="Open the most ECG-like channel directly",
                                    font=FONT_LABEL, text_color=MUTED,
                                    progress_color=BLUE, button_color=BORDER2)
        if channel_prefs.open_most_ecg_like():
            dlg_auto_ch.select()
        dlg_auto_ch.pack(**px, anchor="w", pady=(SPACE_S, SPACE_XS))
        ctk.CTkLabel(
            f0,
            text="Off: the channels are listed each time a file opens. On: the channel "
                 "that looks like an ECG is opened without asking (asked when none does); "
                 "Choose… beside Channel loads another one.",
            font=FONT_KPI_LABEL, text_color=LIGHT,
            anchor="w", wraplength=480, justify="left",
        ).pack(**px, pady=(0, SPACE_S), fill="x")
        ctk.CTkFrame(f0, height=6, fg_color="transparent").pack()

        # ── SIGNAL ────────────────────────────────────────────────────────
        f1 = _sec("Signal", ORANGE_DARK)
        dlg_fs      = _row_entry(f1, "Sampling rate (Hz)", "ent_fs")
        dlg_t_start = _row_entry(f1, "Start crop (s)",     "ent_t_start")
        dlg_t_end   = _row_entry(f1, "End crop (s)",       "ent_t_end")
        dlg_show_raw = _row_switch(f1, "Show raw signal (vs filtered)", "sw_show_raw")
        ctk.CTkFrame(f1, height=6, fg_color="transparent").pack()

        # ── FILTERS ───────────────────────────────────────────────────────
        f2 = _sec("Filters", PURPLE)
        dlg_filtering = _row_switch(f2, "Filtering", "sw_filtering")
        dlg_notch     = _row_switch(f2, "Notch 50 Hz", "sw_notch")
        dlg_invert    = _row_switch(f2, "Invert signal polarity", "sw_invert_signal")
        # Labelled Low/High to match the Filters popover -- see the comment
        # there on why (matches filtering.py's bandpass(lo, hi)
        # naming, avoids HP/LP filter-type jargon at a glance).
        dlg_hp = _row_entry(f2, "Low cutoff (Hz)",  "ent_lp")
        dlg_lp = _row_entry(f2, "High cutoff (Hz)", "ent_hp")

        # Clean method
        row_cm = ctk.CTkFrame(f2, fg_color="transparent")
        row_cm.pack(fill="x", **px, pady=(SPACE_S, SPACE_S))
        row_cm.columnconfigure(1, weight=1)
        ctk.CTkLabel(row_cm, text="NK2 clean method:", font=FONT_SMALL, text_color=MUTED,
                     anchor="w", width=160).grid(row=0, column=0, sticky="w")
        _clean_src: Optional[ctk.CTkComboBox] = getattr(self, "cb_clean", None)
        _clean_val = _clean_src.get() if _clean_src is not None else "neurokit"
        dlg_clean = ctk.CTkComboBox(
            row_cm,
            values=["neurokit", "pantompkins1985",
                                            "elgendi2010", "hamilton2002", "biosppy"],
            **combo_style(),
        )
        dlg_clean.set(_clean_val)
        dlg_clean.grid(row=0, column=1, sticky="ew", padx=(SPACE_S, 0))
        ctk.CTkFrame(f2, height=6, fg_color="transparent").pack()

        # ── DETECTION (SG options) ──────────────────────────────────────────
        # Min R-R, Method and Threshold used to be mirrored here too, each a
        # second copy of a sidebar control that already applies live -- the
        # threshold slider especially, since this dialog's copy didn't even
        # re-run detection until Apply & Close, so it could show a value the
        # detector had never actually used. They now have exactly one home:
        # the Signal & Detection bar. The SG+Derivative sub-params are
        # mirrored here too (their own home: the Filters popover).
        f3 = _sec("Detection (SG options)", RED)
        ctk.CTkLabel(f3, text="Min / Max RR, Method and Threshold: the detection bar of Signal & Detection.",
                     font=FONT_KPI_LABEL, text_color=LIGHT,
                     anchor="w", wraplength=480, justify="left").pack(**px, pady=(SPACE_S, 0), fill="x")
        dlg_sg_target_fs = _row_entry(f3, "SG target fs (Hz)", "ent_sg_target_fs")
        dlg_sg_window_ms = _row_entry(f3, "SG window (ms)",    "ent_sg_window_ms")
        ctk.CTkLabel(f3, text="Signal is resampled to this rate, then differentiated; "
                             "window should span about one QRS complex",
                     font=FONT_KPI_LABEL, text_color=LIGHT,
                     anchor="w", wraplength=480, justify="left").pack(**px, pady=(0, SPACE_XS), fill="x")
        ctk.CTkLabel(f3, text="SG+Deriv: downsample → Savitzky-Golay derivative → R detection\n"
                             "Wavelet: CWT separates noise / QRS / J-wave (pip install PyWavelets)\n"
                             "Envelope Max: local maxima — best for clipped/saturated signals",
                     font=FONT_KPI_LABEL, text_color=LIGHT,
                     anchor="w", wraplength=480, justify="left").pack(**px, pady=(0, SPACE_S), fill="x")
        ctk.CTkFrame(f3, height=6, fg_color="transparent").pack()

        # ── ARTIFACTS ─────────────────────────────────────────────────────
        f4 = _sec("⚠️  Artifacts", ORANGE)
        dlg_artifact = _row_switch(f4, "Auto-correct when you click Analyze all (OFF by default)", "sw_artifact")
        ctk.CTkLabel(
            f4,
            text="OFF recommended — use 'Review Artifacts' button for full interactive control.\n"
                 "Auto-correct removes detected ectopic/non-physiological beats without review.",
            font=FONT_KPI_LABEL, text_color=LIGHT,
            anchor="w", wraplength=480, justify="left",
        ).pack(**px, pady=(0, SPACE_M), fill="x")

        # ── ANALYZE ALL ───────────────────────────────────────────────────
        # What the Analyze all chain includes beyond core, epochs, autonomic
        # and events (ecg.ui.pipeline); kept between sessions.
        f5 = _sec("Analyze all includes", BLUE)
        aa_prefs = analyze_all_prefs.load()
        dlg_aa: "dict[str, ctk.CTkSwitch]" = {}
        for key, label in (("intervals", "Morphology & intervals (the longest step)"),
                           ("breathing", "Breathing (experimental)")):
            sw = ctk.CTkSwitch(f5, text=label, font=FONT_LABEL, text_color=MUTED,
                               progress_color=BLUE, button_color=BORDER2)
            if aa_prefs[key]:
                sw.select()
            sw.pack(**px, anchor="w", pady=(SPACE_S, SPACE_XS))
            dlg_aa[key] = sw
        sw_save = ctk.CTkSwitch(f5, text="Save the session when Analyze all ends",
                                font=FONT_LABEL, text_color=MUTED,
                                progress_color=BLUE, button_color=BORDER2)
        if aa_prefs[analyze_all_prefs.SAVE_SESSION]:
            sw_save.select()
        sw_save.pack(**px, anchor="w", pady=(SPACE_S, SPACE_XS))
        dlg_aa[analyze_all_prefs.SAVE_SESSION] = sw_save
        ctk.CTkLabel(
            f5,
            text="Core analysis, epochs, autonomic and events are always included. "
                 "Each tab keeps its own button to compute it alone. Opening another "
                 "file or closing the app asks first when the work is not saved.",
            font=FONT_KPI_LABEL, text_color=LIGHT,
            anchor="w", wraplength=480, justify="left",
        ).pack(**px, pady=(0, SPACE_M), fill="x")

        # ── Buttons ───────────────────────────────────────────────────────
        ctk.CTkFrame(s, height=1, fg_color=BORDER).pack(fill="x", padx=SPACE_M, pady=(SPACE_M, SPACE_S))
        btn_row = ctk.CTkFrame(s, fg_color="transparent")
        btn_row.pack(fill="x", padx=SPACE_M, pady=(0, SPACE_M))

        def _apply():
            """Write all dialog values back to the main window's widgets."""
            _write = lambda attr, val: (
                getattr(self, attr).delete(0, "end") or
                getattr(self, attr).insert(0, val)
            ) if getattr(self, attr, None) is not None else None

            # With Filtering OFF the main window greys out its FILTER SETTINGS
            # group (state="disabled"), and a disabled entry, combobox or
            # switch silently ignores delete/insert/set/select -- so the
            # cutoffs, cleaning method and notch set here were dropped.
            # Enable them for the write-back; _on_filtering_toggle() below
            # restores their availability from the new Filtering state.
            for attr in ("ent_lp", "ent_hp", "cb_clean", "sw_notch"):
                w = getattr(self, attr, None)
                if w is not None:
                    try:
                        w.configure(state="normal")
                    except (tk.TclError, ValueError, AttributeError):
                        log.debug("%s not re-enabled", attr, exc_info=True)

            _write("ent_channel",  dlg_channel.get())
            _write("ent_subject",  dlg_subject.get())
            _write("ent_fs",       dlg_fs.get())
            _write("ent_t_start",  dlg_t_start.get())
            _write("ent_t_end",    dlg_t_end.get())
            _write("ent_lp",       dlg_hp.get())
            _write("ent_hp",       dlg_lp.get())

            # SG params
            _write("ent_sg_target_fs", dlg_sg_target_fs.get())
            _write("ent_sg_window_ms", dlg_sg_window_ms.get())

            # ComboBoxes
            if self.cb_clean is not None:
                self.cb_clean.set(dlg_clean.get())

            # Switches
            for sw_attr, dlg_sw in [
                ("sw_filtering",    dlg_filtering),
                ("sw_notch",        dlg_notch),
                ("sw_invert_signal",dlg_invert),
                ("sw_show_raw",     dlg_show_raw),
                ("sw_artifact",     dlg_artifact),
            ]:
                w = getattr(self, sw_attr, None)
                if w is None:
                    continue
                if dlg_sw.get():
                    w.select()
                else:
                    w.deselect()

            self._on_filtering_toggle()
            self._on_show_raw_toggle()
            if not channel_prefs.save({"open_most_ecg_like": bool(dlg_auto_ch.get())}):
                self._set_status("Parameters applied — the channel choice could not be "
                                 "saved (see the log)", ORANGE)
                win.destroy()
                return
            if not analyze_all_prefs.save({k: bool(sw.get()) for k, sw in dlg_aa.items()}):
                self._set_status("Parameters applied — what Analyze all includes could "
                                 "not be saved (see the log)", ORANGE)
                win.destroy()
                return
            self._set_status("Parameters applied ✓", GREEN)
            win.destroy()

        ctk.CTkButton(
            btn_row,
            text="✔  Apply & Close",
            command=_apply,
            **button_style("primary"),
        ).pack(
            side="left", padx=(0, SPACE_M))
        ctk.CTkButton(
            btn_row,
            text="✗  Cancel",
            command=win.destroy,
            **button_style("secondary"),
        ).pack(side="left")
