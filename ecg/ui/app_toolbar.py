# -*- coding: utf-8 -*-
"""
ecg.ui.app_toolbar
------------------
ECGApp toolbar construction and button-state helpers.
Mixin of ECGApp (see ecg/ui/app.py).
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING
import customtkinter as ctk  # type: ignore[import-untyped]
import tkinter as tk
import tkinter.font as tkfont
from ecg.ui.theme import (
    THEME, NK_AVAILABLE, BG, PANEL, BORDER, TEXT, MUTED, BLUE,
    ORANGE, COLOR_PRIMARY, SPACE_XS, SPACE_S, SPACE_M, SPACE_L, FONT_SMALL, FONT_LABEL,
    FONT_SIDEBAR_HDR, FONT_HINT, FONT_TITLE,
    FONT_CARD_TITLE, button_style, disabled_style, BTN_H, BTN_H_LG, RADIUS, APP_ICON_DIR,
)

from ecg.ui.tabbar import LEGEND_ORDER, STATE_GLYPHS

log = logging.getLogger("ecg")

# Width of the header's progress slot (px): the bar and its stage label.
PROGRESS_SLOT_W = 300
# Widest text of the header's file chip (px at font scale 1): a longer file
# name is cut in its middle (bench…mat), channel and rate kept whole.
FILE_CHIP_TEXT_W = 320

# Mixin of ECGApp: `self: ECGApp` shows pyright the whole app surface, so a
# typo in self.xxx is reported. It is deliberately not a supertype of this
# class, which is the one check switched off here.
# pyright: reportGeneralTypeIssues=false
if TYPE_CHECKING:
    from ecg.ui.app import ECGApp


def _fit_labels(button, labels) -> None:
    """Once *button* is shown, widen it (if need be) so the longest of
    *labels* (its busy labels) fits as its own label does: the ratio of the
    measured text widths, applied to the width it takes, so the font
    scaling of the screen cancels out."""
    def _fit(_e=None) -> None:
        try:
            button.unbind("<Map>", bind_id)
            font = button.cget("font")
            f = font if isinstance(font, tkfont.Font) else tkfont.Font(font=font)
            own = f.measure(str(button.cget("text")))
            widest = max(f.measure(t) for t in labels)
            scale = float(button._get_widget_scaling())
            px = button.winfo_width() / scale
            # Screen pixels per measured unit, from the label as drawn.
            drawn = button._text_label.winfo_reqwidth() if button._text_label else 0
            k = drawn / own if own > 0 and drawn > 0 else 1.0
            if drawn > 0:
                # What CTk adds around the text: a longer label fits in the
                # widened button up to that padding (freeze_button_width).
                button._natural_pad = button.winfo_width() - drawn
            if own > 0 and widest > own and px > 1:
                button.configure(width=int(round(px + (widest - own) * k / scale + 2)))
        except Exception as exc:        # a font Tk cannot measure: as it was
            log.debug("busy label width: %s", exc)
    bind_id = button.bind("<Map>", _fit, add="+")


class ToolbarMixin:
    """ECGApp toolbar construction and button-state helpers."""

    # ─── KPI bar ──────────────────────────────────────────────

    def _app_mark(self: ECGApp, parent):
        """The app's icon at the left of the header, at the title's height.
        The 48 px drawing (thick strokes) reads best this small; CTkImage
        scales it for HiDPI screens. Falls back to the mockup's ECG mark when
        the icon files are missing (a source checkout without assets)."""
        size = int(round(26 * THEME.font_scale))
        png = APP_ICON_DIR / "icon_48.png"
        if png.exists():
            try:
                from PIL import Image
                img = Image.open(png)
                self._header_icon = ctk.CTkImage(light_image=img, dark_image=img,
                                                 size=(size, size))
                return ctk.CTkLabel(parent, text="", image=self._header_icon,
                                    width=size, height=size)
            except Exception as exc:     # never block the window for an icon
                log.debug("header icon not loaded: %s", exc)
        mark = tk.Canvas(parent, width=22, height=22, bg=PANEL, highlightthickness=0, bd=0)
        # The mockup's mark: the path M2 12h4l2-6 4 12 3-9 2 3h5 on a 24 grid.
        pts = [(2, 12), (6, 12), (8, 6), (12, 18), (15, 9), (17, 12), (22, 12)]
        mark.create_line(*[c * 22 / 24 for p in pts for c in p], fill=BLUE, width=2,
                         capstyle="round", joinstyle="round")
        return mark

    def _build_toolbar(self: ECGApp) -> None:
        """Header spanning the full window width: identity and file chip on
        the left, the commands on the right.

        There is no sidebar any more: the file chip opens the Recording sheet
        (channel, rate, subject, crop...), the ▾ beside Open the recent files,
        and ⋯ the rarely used commands (Parameters, Theme, shortcuts, reset,
        clear session cache) -- see app_header_menus.py.

        btn_preview/btn_run/btn_save_session keep their attribute names:
        session_controller.py/signal_controller.py/analysis_controller.py all
        reference them by name for busy-state text swaps ("Loading…",
        "Analysing…", "Saving…", "Restoring…").
        """
        bar = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=0)
        bar.pack(side="top", fill="x")
        ctk.CTkFrame(bar, height=1, fg_color=BORDER).pack(side="bottom", fill="x")

        # The mockup's header: 10 px above and below 40 px commands, 24 px
        # side margins, controls 8 px apart, one blue primary (Analyze all).
        h_lg = int(round(BTN_H_LG * THEME.font_scale))
        row = ctk.CTkFrame(bar, fg_color="transparent", height=h_lg + 2 * 10)
        row.pack(fill="x", padx=24 - SPACE_S)
        row.pack_propagate(False)
        gap = (0, SPACE_M)

        # Right cluster packed first: when the window is narrow, pack takes
        # the room from the file chip (packed last), never from a command.
        right = ctk.CTkFrame(row, fg_color="transparent")
        right.pack(side="right")

        # Progress: a slot of fixed size between the file chip and the
        # commands, always in the layout. _start_async places its content and
        # _stop_progress removes it (place / place_forget inside a frame that
        # does not propagate): nothing else in the window moves, where a row
        # packed and unpacked under the header shifted every tab each time.
        self._prog_slot = ctk.CTkFrame(row, fg_color="transparent", width=PROGRESS_SLOT_W,
                                       height=h_lg)
        # Packed after the identity (below): when the window is narrow the
        # slot gives way first, the file chip keeps its width.
        self._prog_slot.pack_propagate(False)
        self._prog_row = ctk.CTkFrame(self._prog_slot, fg_color="transparent")
        self.progress = ctk.CTkProgressBar(
            self._prog_row, height=4, mode="determinate",
            progress_color=COLOR_PRIMARY, fg_color=BORDER, corner_radius=2,
        )
        self.progress.set(0)
        self.progress.pack(side="top", fill="x", pady=(SPACE_S, SPACE_XS))
        self.lbl_progress = ctk.CTkLabel(
            self._prog_row, text="", font=FONT_HINT, text_color=MUTED, anchor="w", height=16)
        self.lbl_progress.pack(side="top", fill="x")

        def cmd(parent, text, command, kind="secondary", width=0, **kw):
            b = ctk.CTkButton(parent, text=text, command=command, width=width,
                              **{**button_style(kind, large=True), **kw})
            b.pack(side="left", padx=gap)
            return b

        # ── Open ▾ (one control: no gap between the two halves) ──────────
        open_pair = self._toolbar_chip(right)
        open_pair.pack(side="left", padx=gap)
        ctk.CTkButton(open_pair, text="Open", width=64, command=self._open_file,
                      **button_style("secondary", large=True)).pack(side="left")
        self.btn_recent = ctk.CTkButton(
            open_pair, text="▾", width=h_lg, command=self._toggle_recent_menu,
            **{**button_style("secondary", large=True), "font": FONT_LABEL})
        self.btn_recent.pack(side="left", padx=(1, 0))
        self._bind_hover_tip(self.btn_recent, "Recent files")

        # Open is a one-time setup step and Detect Peaks a step towards the
        # analysis: both white; Analyze all is the one blue command.
        self.btn_preview = cmd(right, "Detect Peaks", self._preview)
        self.btn_run = cmd(right, "Analyze all", self._analyze_all,
                           "primary" if NK_AVAILABLE else "secondary",
                           state="normal" if NK_AVAILABLE else "disabled")
        if not NK_AVAILABLE:
            self.btn_run.configure(**disabled_style())
            self._bind_hover_tip(self.btn_run, "pip install neurokit2 to enable", ORANGE)
        else:
            self._bind_hover_tip(
                self.btn_run,
                "Every module, one after the other: core analysis (Frequency and "
                "Non-linear HRV), epochs, autonomic, intervals, events, breathing. "
                "Reads Stop while it runs. Intervals and Breathing can be left out "
                "(⋯ › Parameters). Each tab keeps its own button.")

        # Starts disabled, until a session exists to save --
        # _set_save_session_enabled() restores the enabled look.
        self.btn_save_session = cmd(right, "Save Session", self._save_session,
                                    state="disabled")
        self.btn_save_session.configure(**disabled_style())
        self._bind_hover_tip(
            self.btn_save_session,
            "Keep your work on this recording (peaks, edits, annotations, settings) "
            "to take it up again later (Ctrl+S). Writes no result file.")
        # The result files, apart from the session (experiment_controller).
        self.btn_save_results = cmd(right, "Save results", self._save_results,
                                    state="disabled")
        self.btn_save_results.configure(**disabled_style())
        self._bind_hover_tip(
            self.btn_save_results,
            "Write this recording's results (HR, HRV, comparison...) in Excel and Prism "
            "(Ctrl+Shift+S): in the experiment's folder (the mouse's folder, the group "
            "and segmentation files), else in a folder you choose.")

        # Wide enough for their busy labels: the label swap while a job
        # runs then moves nothing (app_async.freeze_button_width keeps the
        # width; a longer label is cut to it).
        for btn, labels in ((self.btn_preview, ("Loading…", "Restoring…")),
                            (self.btn_run, ("Analysing…", "Stop")),
                            (self.btn_save_session, ("Saving…",))):
            _fit_labels(btn, labels)

        self.btn_toolbar_export = cmd(right, "Export…", self._show_export)
        self._bind_hover_tip(self.btn_toolbar_export,
                             "Report tab: what goes in the exports, and the formats")

        # ── Undo / Redo (Ctrl+Z / Ctrl+Y) ─────────────────────────────────
        self.btn_toolbar_undo = cmd(right, "↩ Undo", self._undo_edit, state="disabled")
        self.btn_toolbar_redo = cmd(right, "↪ Redo", self._redo_edit, state="disabled")
        for b in (self.btn_toolbar_undo, self.btn_toolbar_redo):
            b.configure(**disabled_style())

        # ── ⋯: Parameters, Theme, light / dark, shortcuts, reset, cache ───
        self.btn_more_menu = cmd(right, "⋯", self._toggle_more_menu, width=h_lg,
                                 font=FONT_CARD_TITLE)
        self.btn_more_menu.pack_configure(padx=0)
        self._bind_hover_tip(
            self.btn_more_menu,
            "Parameters, theme, keyboard shortcuts, reset to mouse defaults, clear session cache")

        # ── Identity: app icon, app name, project, file chip ──────────────
        left = ctk.CTkFrame(row, fg_color="transparent")
        left.pack(side="left", fill="x", expand=True, padx=(0, SPACE_L))
        self._prog_slot.pack(side="right", padx=(SPACE_M, SPACE_L))
        mark = self._app_mark(left)
        mark.pack(side="left", padx=(0, 10))
        ctk.CTkLabel(left, text="ECG Analysis", font=FONT_TITLE, text_color=TEXT,
                     anchor="w").pack(side="left", padx=(0, 4))
        # The version, so which build is running is never in doubt.
        from ecg import __version__
        self.lbl_app_version = ctk.CTkLabel(left, text=f"v{__version__}", font=FONT_SMALL,
                                            text_color=MUTED, anchor="w")
        self.lbl_app_version.pack(side="left", padx=(0, 10))
        self.lbl_topbar_project = ctk.CTkLabel(
            left, text="", width=0, font=FONT_SIDEBAR_HDR, text_color=MUTED, anchor="w")
        self.lbl_topbar_project.pack(side="left", padx=(0, SPACE_M))
        self._bind_hover_tip(self.lbl_topbar_project,
                             "The recording's experiment (its Project): click to change it")
        self.lbl_topbar_project.bind("<Button-1>", lambda _e: self._choose_experiment())

        # The file chip: file · channel · rate, opening the Recording sheet.
        # A frame of labels rather than a CTkButton, so the text set by
        # _update_topbar_filename() is the file identity alone (no "▾").
        # Sized to its text, which _update_topbar_filename keeps under
        # FILE_CHIP_TEXT_W by cutting the file name in its middle; the full
        # name shows on hover.
        h = int(round(BTN_H * THEME.font_scale))
        self.file_chip = ctk.CTkFrame(left, fg_color=BG, corner_radius=RADIUS, border_width=1,
                                      border_color=BORDER, height=h)
        self.file_chip.pack(side="left")
        chevron = ctk.CTkLabel(self.file_chip, text="▾", font=FONT_LABEL, text_color=MUTED,
                               width=16, height=h - 4)
        chevron.pack(side="right", padx=(SPACE_XS, SPACE_M), pady=2)
        self.lbl_topbar_file = ctk.CTkLabel(
            self.file_chip, text="No file loaded", font=FONT_LABEL, text_color=TEXT,
            anchor="w", height=h - 4)
        self.lbl_topbar_file.pack(side="left", fill="x", expand=True, padx=(10, 0), pady=2)
        for w in (self.file_chip, self.lbl_topbar_file, chevron):
            w.bind("<Button-1>", lambda _e: self._toggle_recording_sheet())
            w.configure(cursor="hand2")
            self._bind_hover_tip(
                w, "Recording: channel, sampling rate, subject, project, crop, notes, session")
            self._bind_float_tip(w, self._topbar_file_tip, delay_ms=300)

        # ── Status readout -- the app's single non-modal feedback channel.
        # Built by _build_status_label in the slack of the tab row: kept
        # single-line and truncated to fit (see _fit_status_text()).
        self._status_font = tkfont.Font(font=FONT_SMALL)
        self.lbl_status = None
        self._status_text, self._status_color = "Ready", MUTED
        self._status_display_raw, self._status_display_color = "Ready", MUTED

    def _build_status_label(self: ECGApp, bar) -> None:
        """The status readout, in the slack of the tab row *bar*."""
        self.lbl_status = ctk.CTkLabel(
            bar, text="Ready", font=FONT_SMALL, text_color=MUTED,
            anchor="w", justify="left")
        self.lbl_status.pack(side="left", fill="x", expand=True, padx=(SPACE_L, SPACE_S))
        # Bound to *bar*, not lbl_status itself -- its size only changes from an
        # actual window resize, whereas lbl_status's own size could in principle
        # shift in response to its own .configure(text=...) call, which would
        # re-trigger this handler and risk a layout feedback loop.
        bar.bind("<Configure>", lambda _e: self._refresh_status_text(), add="+")
        # Cut short to fit: the whole message on hover.
        self._bind_float_tip(self.lbl_status, self._status_tip_text, delay_ms=250)
        # The legend's glyphs, once their texts gave the heads the room.
        legend_tip = "  ·  ".join(f"{STATE_GLYPHS[s]} {s}" for s in LEGEND_ORDER)
        for glyph, _text in getattr(self.tabs, "_legend", ()):
            self._bind_float_tip(glyph, lambda: legend_tip if self.tabs._legend_compact else "",
                                 delay_ms=250)

    def _status_tip_text(self: ECGApp) -> str:
        """The status message when the readout shows it cut short ("…")."""
        lbl = self.lbl_status
        raw = getattr(self, "_status_display_raw", "") or ""
        if lbl is None or lbl.cget("text") == raw:
            return ""
        return raw

    def _set_btn_enabled(self: ECGApp, btn, enabled: bool, kind: str = "primary") -> None:
        """Enable/disable *btn* and swap its look to match: its *kind* of
        button_style() when enabled, disabled_style() when not.

        CTkButton's default disabled treatment only dims the text, not the
        background, so a disabled button with a saturated fg_color still
        reads as clickable. Call this instead of a bare
        `.configure(state=...)` at every site that flips a button's
        availability.
        """
        if btn is None:
            return
        # Reconfiguring a CTkButton redraws it (~15 ms with its border): the
        # tick and every detection step ask for the same look again and again.
        want = (bool(enabled), kind)
        if getattr(btn, "_ecg_look", None) == want and (btn.cget("state") == "normal") == enabled:
            return
        btn._ecg_look = want
        if enabled:
            look = button_style(kind)
            btn.configure(state="normal", fg_color=look["fg_color"],
                          hover_color=look["hover_color"], text_color=look["text_color"],
                          border_width=look["border_width"],
                          border_color=look.get("border_color", look["fg_color"]))
        else:
            btn.configure(state="disabled", **disabled_style())

    def _set_save_session_enabled(self: ECGApp, enabled: bool) -> None:
        """Enable/disable Save and swap its look to match -- see _set_btn_enabled."""
        self._set_btn_enabled(self.btn_save_session, enabled, "secondary")
        if getattr(self, "btn_save_results", None) is not None:
            self._set_btn_enabled(self.btn_save_results, enabled, "secondary")

    def _set_check_agreement_enabled(self: ECGApp, enabled: bool) -> None:
        """Enable/disable Check Agreement and swap its look to match."""
        self._set_btn_enabled(self.btn_check_agreement, enabled, "secondary")

    def _set_review_artifacts_enabled(self: ECGApp, enabled: bool) -> None:
        """Enable/disable Review Artifacts and swap its look to match (the
        mockup's white bordered button: opening the review is not the
        panel's main action)."""
        self._set_btn_enabled(self.btn_review_art, enabled, "secondary")

    # Button kind of the on-demand per-tab compute buttons plus Save
    # Session, keyed by attribute name -- shared by every "unlock after
    # Analyze" / "reset for new file" call site so they all get the
    # muted-vs-active treatment above instead of a bare
    # `.configure(state=...)` loop that leaves a disabled button just as
    # saturated as an enabled one.
    _RESULT_BTN_KINDS: "dict[str, str]" = {
        "btn_run_freq":       "primary",
        "btn_run_nonlin":     "primary",
        "btn_run_dfa":        "secondary",
        "btn_run_ivl":        "primary",
        "btn_run_arrhythmia": "primary",
        "btn_save_session":   "secondary",
        "btn_save_results":   "secondary",
    }

    def _set_result_btns_enabled(self: ECGApp, enabled: bool, attrs: "tuple[str, ...]") -> None:
        """Apply _set_btn_enabled() to each button name in *attrs*."""
        for attr in attrs:
            btn = getattr(self, attr, None)
            if btn is None:
                continue
            self._set_btn_enabled(btn, enabled, self._RESULT_BTN_KINDS.get(attr, "secondary"))
