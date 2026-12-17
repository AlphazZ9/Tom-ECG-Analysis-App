# -*- coding: utf-8 -*-
"""
ecg.ui.params_dialog
--------------------
ECGApp Parameters dialog: the app's preferences, kept between sessions
(how a file opens, artifact auto-correction, what Analyze all includes).

The settings of the recording open each have one home, which the dialog
names instead of copying them (a second copy could disagree with the first):
channel, subject, experiment, sampling rate and crop in the Recording sheet
(click the file name in the header); filters, polarity, raw / filtered and
the SG options in Filters of the Signal & Detection bar; method, threshold
and RR bounds in that bar.
Mixin of ECGApp (see ecg/ui/app.py).
"""
from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING
import customtkinter as ctk  # type: ignore[import-untyped]
from ecg.ui.theme import (
    PANEL, CARD, BORDER, BORDER2, MUTED, LIGHT, TEXT, BLUE, GREEN, ORANGE, SPACE_XS,
    SPACE_S, SPACE_M, SPACE_L, FONT_LABEL, FONT_KPI_LABEL, FONT_SIDEBAR_HDR,
)
from ecg.ui.theme import button_style
from ecg.io import analyze_all_prefs, channel_prefs

log = logging.getLogger("ecg")

# Mixin of ECGApp: `self: ECGApp` shows pyright the whole app surface, so a
# typo in self.xxx is reported. It is deliberately not a supertype of this
# class, which is the one check switched off here.
# pyright: reportGeneralTypeIssues=false
if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

WHERE_ARE_THE_OTHERS = (
    "Settings of the recording open: channel, subject, experiment, sampling rate and "
    "crop in the Recording sheet (click the file name, top left); filters, polarity "
    "and the SG options in Filters, and method, threshold and RR bounds in the bar "
    "of Signal & Detection.")


class ParamsDialogMixin:
    """ECGApp Parameters dialog (the app's preferences)."""

    def _open_params_dialog(self: ECGApp) -> None:
        """The preferences window: Apply & Close saves them."""
        win = ctk.CTkToplevel(self)
        win.title("Parameters")
        win.geometry("540x560")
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

        def _sec(title: str) -> ctk.CTkFrame:
            ctk.CTkLabel(s, text=title.upper(), font=FONT_SIDEBAR_HDR, text_color=MUTED,
                         anchor="w").pack(fill="x", padx=SPACE_L, pady=(SPACE_M, SPACE_XS))
            body = ctk.CTkFrame(s, fg_color=CARD, corner_radius=6)
            body.pack(fill="x", padx=SPACE_M, pady=(0, SPACE_S))
            return body

        def _switch(parent, label: str, on: bool) -> ctk.CTkSwitch:
            sw = ctk.CTkSwitch(parent, text=label, font=FONT_LABEL, text_color=TEXT,
                               progress_color=BLUE, button_color=BORDER2)
            if on:
                sw.select()
            sw.pack(**px, anchor="w", pady=(SPACE_S, SPACE_XS))
            return sw

        def _note(parent, text: str, bottom: int = SPACE_S) -> None:
            ctk.CTkLabel(parent, text=text, font=FONT_KPI_LABEL, text_color=LIGHT,
                         anchor="w", wraplength=480, justify="left"
                         ).pack(**px, pady=(0, bottom), fill="x")

        ctk.CTkLabel(s, text=WHERE_ARE_THE_OTHERS, font=FONT_KPI_LABEL, text_color=MUTED,
                     anchor="w", wraplength=500, justify="left"
                     ).pack(fill="x", padx=SPACE_L, pady=(SPACE_M, 0))

        # ── Opening a file ──
        f0 = _sec("Opening a file")
        dlg_auto_ch = _switch(f0, "Open the most ECG-like channel directly",
                              channel_prefs.open_most_ecg_like())
        _note(f0, "Off: the channels are listed each time a file opens. On: the channel "
                  "that looks like an ECG is opened without asking (asked when none does); "
                  "Choose… beside Channel loads another one.")

        # ── Artifacts ──
        f4 = _sec("Artifacts")
        src_art: Optional[ctk.CTkSwitch] = getattr(self, "sw_artifact", None)
        dlg_artifact = _switch(f4, "Auto-correct when you click Analyze all (off by default)",
                               bool(src_art.get()) if src_art is not None else False)
        _note(f4, "Off recommended: Review artifacts (Signal & Detection) shows each "
                  "correction. Auto-correct removes ectopic or non-physiological beats "
                  "without review.", SPACE_M)

        # ── Analyze all ──
        # What the Analyze all chain includes beyond core, epochs, autonomic
        # and events (ecg.ui.pipeline); kept between sessions.
        f5 = _sec("Analyze all includes")
        aa_prefs = analyze_all_prefs.load()
        dlg_aa: "dict[str, ctk.CTkSwitch]" = {}
        for key, label in (("intervals", "Morphology & intervals (the longest step)"),
                           ("breathing", "Breathing (experimental)")):
            dlg_aa[key] = _switch(f5, label, bool(aa_prefs[key]))
        dlg_aa[analyze_all_prefs.SAVE_SESSION] = _switch(
            f5, "Save the session when Analyze all ends",
            bool(aa_prefs[analyze_all_prefs.SAVE_SESSION]))
        _note(f5, "Core analysis, epochs, autonomic and events are always included. "
                  "Each tab keeps its own button to compute it alone. Opening another "
                  "file or closing the app asks first when the work is not saved.", SPACE_M)

        # ── Buttons ──
        ctk.CTkFrame(s, height=1, fg_color=BORDER).pack(fill="x", padx=SPACE_M, pady=(SPACE_M, SPACE_S))
        btn_row = ctk.CTkFrame(s, fg_color="transparent")
        btn_row.pack(fill="x", padx=SPACE_M, pady=(0, SPACE_M))

        def _apply() -> None:
            sw = getattr(self, "sw_artifact", None)
            if sw is not None:
                if dlg_artifact.get():
                    sw.select()
                else:
                    sw.deselect()
            if not channel_prefs.save({"open_most_ecg_like": bool(dlg_auto_ch.get())}):
                self._set_status("Parameters applied — the channel choice could not be "
                                 "saved (see the log)", ORANGE)
                win.destroy()
                return
            if not analyze_all_prefs.save({k: bool(w.get()) for k, w in dlg_aa.items()}):
                self._set_status("Parameters applied — what Analyze all includes could "
                                 "not be saved (see the log)", ORANGE)
                win.destroy()
                return
            self._set_status("Parameters applied ✓", GREEN)
            win.destroy()

        ctk.CTkButton(btn_row, text="Apply & Close", command=_apply,
                      **button_style("primary")).pack(side="left", padx=(0, SPACE_M))
        ctk.CTkButton(btn_row, text="Cancel", command=win.destroy,
                      **button_style("secondary")).pack(side="left")
