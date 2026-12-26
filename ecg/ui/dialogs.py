# -*- coding: utf-8 -*-
"""
ecg.ui.dialogs
--------------
All CTk dialog/toplevel classes:
  ThemeDialog, ArtifactReviewDialog,
  AnnotationDialog, AnnotationManagerDialog, ..., CalibrationDialog
  (cohort ks / kp calibration of the Autonomic CSI / CPI).
"""
from __future__ import annotations

import logging
from datetime import datetime
from matplotlib.figure import Figure
from pathlib import Path
from typing import Any, Callable, Optional, TYPE_CHECKING

import customtkinter as ctk  # type: ignore[import-untyped]
import tkinter as tk
from tkinter import filedialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

from ecg.ui.theme import (
    THEME, ThemeConfig, apply_theme_config, CHART_PALETTES, chart_palette_swatches,
    BG, PANEL, CARD, BORDER, BORDER2, TEXT, MUTED, PLOT,
    RED, BLUE, GREEN, ORANGE, PURPLE, TEAL, PINK, CYAN, AMBER,
    GRAY, GRAY_LIGHT, ARTIFACT_TYPE_COLOR,
    FONT_TITLE, FONT_LABEL, FONT_SMALL,
    FONT_BTN_PRIMARY, FONT_SIDEBAR_HDR,
    FONT_HINT, FONT_KPI_LABEL, FONT_CARD_TITLE, FONT_SUBSECTION,
    FONT_DIALOG_TITLE, FONT_MONO,
)
from ecg.ui.theme import combo_style, input_style
from ecg.ui.theme import button_style, disabled_style
from ecg.core.models import MouseECG
from ecg.core.ml_detector import (
    list_training_files, delete_training_sample,
    train_model, MLPeakModel, MIN_EXAMPLES_RECOMMENDED, training_rate_range,
)
from ecg.io.session import _file_fingerprint
from ecg.ui.ml_examples import BUSY_MESSAGE as ML_BUSY_MESSAGE
from ecg.ui.ml_examples import (
    status_text as ml_status_text, train_gate as ml_train_gate,
    train_result_text as ml_train_result_text, rate_range_text,
)
from ecg.io.db import (
    _DB_AVAILABLE, verified_recordings, set_verified,
    export_event_rows_csv, list_event_labels, list_event_rows,
)
from ecg.io.export import ANNOTATION_COLORS
from ecg.ui.event_locked_view import (
    AGGREGATIONS, CALIBRATION_RULE_NOTE, DEFAULT_AGGREGATION, PSEUDO_REPLICATION_NOTE, apply_caveats, apply_plan, calibration_text,
    cohort_calibration, config_label, config_of, config_options,
    default_calibration_label, draw_calibration, in_sample, registry_frame,
    row_config, tests_frame,
)
from ecg.ui.tab_keys import TAB_DETECTION

if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

log = logging.getLogger("ecg")

class ThemeDialog(ctk.CTkToplevel):
    """Appearance settings panel.

    Layout
    ------
    Top   : title bar + subtitle
    Left  : the 2 preset cards (Light / Dark), each showing a mini colour
            swatch strip (BG / PANEL / accent) + name + description
    Right : font size slider, then the chart colour palettes
            (CHART_PALETTES: the charts only, with either preset)
    Bottom: Apply / Save as Default / Close

    Applying immediately calls app._rebuild_ui(); closing without saving
    discards the preview.
    """

    _SWATCH_KEYS = ("BG", "PANEL", "CARD", "BLUE", "RED", "GREEN")

    def __init__(self, parent: "ECGApp") -> None:
        super().__init__(parent)
        self.title("Appearance Settings")
        self.geometry("980x640")
        self.resizable(True, True)
        self.grab_set()

        self._app       = parent
        self._working   = ThemeConfig.load()   # copy to work with
        self._working.apply_preset(THEME.preset_name)
        self._working.font_scale = THEME.font_scale
        self._working.chart_palette = THEME.chart_palette

        self._saved = False

        self._build()
        self._highlight_active_preset()

    # ── UI construction ─────────────────────────────────────────────────────

    def _build(self) -> None:
        self.configure(fg_color=PANEL)

        # Title bar
        hdr = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=0, height=56)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        ctk.CTkLabel(hdr, text="Appearance", font=FONT_DIALOG_TITLE,
                     text_color=TEXT, anchor="w").pack(side="left", padx=20, pady=12)
        ctk.CTkLabel(hdr, text="Choose Light or Dark, and the colours of the charts",
                     font=FONT_SMALL, text_color=MUTED, anchor="w").pack(
                         side="left", padx=(0, 20), pady=12)

        # Main area
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=16, pady=(12, 0))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=0)
        body.columnconfigure(2, weight=2)
        body.rowconfigure(0, weight=1)

        # LEFT: preset grid
        self._build_preset_panel(body)

        # Divider
        ctk.CTkFrame(body, width=1, fg_color=BORDER).grid(
            row=0, column=1, sticky="ns", padx=12, pady=4)

        # RIGHT: font + accent controls
        self._build_controls_panel(body)

        # Bottom bar
        self._build_bottom_bar()

    def _build_preset_panel(self, parent) -> None:
        left = ctk.CTkFrame(parent, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew")

        ctk.CTkLabel(left, text="COLOUR PRESETS",
                     font=FONT_SIDEBAR_HDR, text_color=MUTED,
                     anchor="w").pack(fill="x", padx=4, pady=(0, 8))

        grid = ctk.CTkFrame(left, fg_color="transparent")
        grid.pack(fill="both", expand=True)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        self._preset_btns: "dict[str, ctk.CTkFrame]" = {}
        row, col = 0, 0
        for name, preset in ThemeConfig.PRESETS.items():
            card = self._make_preset_card(grid, name, preset)
            card.grid(row=row, column=col, sticky="nsew", padx=5, pady=5)
            grid.rowconfigure(row, weight=1)
            self._preset_btns[name] = card
            col += 1
            if col > 1:
                col = 0
                row += 1

    def _make_preset_card(self, parent, name: str, preset: dict) -> ctk.CTkFrame:
        is_dark = preset.get("is_dark", False)
        bg      = preset.get("BG",    "#F0F0F0")
        panel   = preset.get("PANEL", GRAY_LIGHT)
        card_c  = preset.get("CARD",  "#FFFFFF")
        blue    = preset.get("BLUE",  "#1A56DB")
        red     = preset.get("RED",   "#C62828")
        green   = preset.get("GREEN", "#1B5E20")
        muted_c = preset.get("MUTED", "#64748B")
        desc    = preset.get("description", "")

        outer = ctk.CTkFrame(parent, fg_color=panel, corner_radius=10,
                             border_width=2, border_color=BORDER)
        outer.bind("<Button-1>", lambda e, n=name: self._select_preset(n))

        # Colour swatch strip
        swatch_row = tk.Frame(outer, bg=panel, height=28)
        swatch_row.pack(fill="x", padx=10, pady=(10, 6))
        swatch_row.pack_propagate(False)
        for color in (bg, panel, card_c, blue, red, green):
            f = tk.Frame(swatch_row, bg=color, width=22, height=22)
            f.pack(side="left", padx=2)
            f.bind("<Button-1>", lambda e, n=name: self._select_preset(n))

        # Name + dark/light badge
        name_row = ctk.CTkFrame(outer, fg_color="transparent")
        name_row.pack(fill="x", padx=10)
        ctk.CTkLabel(name_row, text=name, font=FONT_CARD_TITLE,
                     text_color=TEXT, anchor="w").pack(side="left")
        badge_col  = "#2E3440" if is_dark else "#E8ECF2"
        badge_text = "dark" if is_dark else "light"
        badge_fc   = "#ECEFF4" if is_dark else "#555F6E"
        ctk.CTkLabel(name_row,
                     text=f"  {badge_text}  ",
                     font=FONT_KPI_LABEL, fg_color=badge_col, text_color=badge_fc,
                     corner_radius=4).pack(side="left", padx=(6, 0))

        # Description
        ctk.CTkLabel(outer, text=desc, font=FONT_HINT, text_color=muted_c,
                     anchor="w", wraplength=220, justify="left").pack(
                         fill="x", padx=10, pady=(4, 10))

        outer.bind("<Button-1>", lambda e, n=name: self._select_preset(n))
        return outer

    def _build_controls_panel(self, parent) -> None:
        right = ctk.CTkScrollableFrame(parent, fg_color="transparent",
                                        scrollbar_button_color=BORDER,
                                        scrollbar_button_hover_color=BORDER2,
                                        width=280)
        right.grid(row=0, column=2, sticky="nsew", pady=0)

        # ── Font size slider ──────────────────────────────────────────────────
        # Font family is not user-configurable -- the app is locked to one
        # fixed system font (_detect_system_font()) for uniformity. Size
        # stays adjustable since that's an accessibility need, not a style
        # choice.
        ctk.CTkLabel(right, text="FONT SIZE", font=FONT_SIDEBAR_HDR,
                     text_color=MUTED, anchor="w").pack(fill="x", padx=8, pady=(4, 4))

        size_row = ctk.CTkFrame(right, fg_color="transparent")
        size_row.pack(fill="x", padx=8, pady=(0, 2))
        ctk.CTkLabel(size_row, text="A", font=FONT_KPI_LABEL, text_color=MUTED).pack(side="left")

        self._size_label = ctk.CTkLabel(size_row, text=f"{self._working.font_scale:.2f}x",
                                         font=FONT_SMALL, text_color=TEXT, width=48)
        self._size_label.pack(side="right")

        self._scale_slider = ctk.CTkSlider(
            right, from_=0.75, to=1.50,  # type: ignore[arg-type]
            number_of_steps=15,
            command=self._on_scale_change,
            fg_color=BORDER, progress_color=BLUE,
            button_color=TEXT, button_hover_color=MUTED,
        )
        self._scale_slider.set(self._working.font_scale)
        self._scale_slider.pack(fill="x", padx=8, pady=(0, 16))

        # ── Chart colours ─────────────────────────────────────────────────────
        # The charts only: the window keeps the preset's colours. Colours
        # that mean something (threshold, rejected peaks, artefacts, noise)
        # stay the same in every palette.
        ctk.CTkLabel(right, text="CHART COLOURS", font=FONT_SIDEBAR_HDR,
                     text_color=MUTED, anchor="w").pack(fill="x", padx=8, pady=(4, 0))
        ctk.CTkLabel(right, text="Traces and series of the charts and exported figures. "
                                 "Red thresholds, rejected peaks, artefacts and noise "
                                 "keep their colours.",
                     font=FONT_HINT, text_color=MUTED, anchor="w", justify="left",
                     wraplength=250).pack(fill="x", padx=8, pady=(0, 6))
        self._palette_rows: "dict[str, ctk.CTkFrame]" = {}
        self._palette_swatches: "dict[str, list]" = {}
        for name, pal in CHART_PALETTES.items():
            row = self._make_palette_row(right, name, pal)
            row.pack(fill="x", padx=6, pady=3)
            self._palette_rows[name] = row
        self._highlight_active_palette()

    def _make_palette_row(self, parent, name: str, pal: dict) -> ctk.CTkFrame:
        row = ctk.CTkFrame(parent, fg_color=CARD, corner_radius=8,
                           border_width=2, border_color=BORDER)
        pick = lambda e, n=name: self._select_palette(n)  # noqa: E731
        strip = tk.Frame(row, bg=CARD, height=18)
        strip.pack(fill="x", padx=8, pady=(8, 4))
        strip.pack_propagate(False)
        swatches = []
        for k in range(9):   # trace, R peaks, filtered | the six series
            f = tk.Frame(strip, width=22, height=14)
            f.pack(side="left", padx=(1, 8) if k == 2 else 1)
            f.bind("<Button-1>", pick)
            swatches.append(f)
        self._palette_swatches[name] = swatches
        title = ctk.CTkLabel(row, text=name, font=FONT_SMALL, text_color=TEXT,
                             anchor="w", height=18)
        title.pack(fill="x", padx=8)
        desc = ctk.CTkLabel(row, text=pal.get("description", ""), font=FONT_HINT,
                            text_color=MUTED, anchor="w", justify="left", wraplength=230,
                            height=16)
        desc.pack(fill="x", padx=8, pady=(0, 6))
        for w in (row, strip, title, desc):
            w.bind("<Button-1>", pick)
        self._paint_palette_swatches(name, strip)
        return row

    def _paint_palette_swatches(self, name: str, strip=None) -> None:
        """The palette's colours as drawn on a plot of the chosen preset."""
        preset = ThemeConfig.PRESETS[self._working.preset_name]
        if strip is not None:
            strip.configure(bg=preset["PANEL"])
        for f, color in zip(self._palette_swatches[name],
                            chart_palette_swatches(name, self._working.is_dark)):
            f.configure(bg=color)

    def _build_bottom_bar(self) -> None:
        bar = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=0, height=56)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        ctk.CTkFrame(bar, height=1, fg_color=BORDER).pack(fill="x", side="top")

        ctk.CTkButton(
            bar,
            text="Close",
            width=90,
            command=self.destroy,
            **button_style("secondary"),
        ).pack(side="right", padx=12, pady=10)
        ctk.CTkButton(
            bar,
            text="Save as Default",
            width=130,
            command=self._save_default,
            **button_style("secondary", font=FONT_SIDEBAR_HDR),
        ).pack(side="right", padx=(0, 6), pady=10)
        ctk.CTkButton(
            bar,
            text="Apply",
            width=100,
            command=self._apply,
            **button_style("primary"),
        ).pack(side="right", padx=(0, 6), pady=10)

        self._preview_lbl = ctk.CTkLabel(
            bar,
            text=f"Active: {THEME.preset_name}  |  charts: {THEME.chart_palette}  |  "
                 f"scale: {THEME.font_scale:.2f}x",
            font=FONT_HINT, text_color=MUTED, anchor="w")
        self._preview_lbl.pack(side="left", padx=16)

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _highlight_active_palette(self) -> None:
        active = self._working.chart_palette
        for name, row in self._palette_rows.items():
            row.configure(border_color=BLUE if name == active else BORDER,
                          border_width=3 if name == active else 2)

    def _highlight_active_preset(self) -> None:
        active = self._working.preset_name
        for name, card in self._preset_btns.items():
            card.configure(border_color=BLUE if name == active else BORDER,
                           border_width=3 if name == active else 2)

    # ── Event handlers ────────────────────────────────────────────────────────

    def _select_preset(self, name: str) -> None:
        self._working.apply_preset(name)
        self._highlight_active_preset()
        for pal_name, swatches in self._palette_swatches.items():
            self._paint_palette_swatches(pal_name, swatches[0].master)
        self._update_preview_label()

    def _select_palette(self, name: str) -> None:
        self._working.chart_palette = name
        self._highlight_active_palette()
        self._update_preview_label()

    def _on_scale_change(self, val: float) -> None:
        self._working.font_scale = round(float(val), 2)
        self._size_label.configure(text=f"{self._working.font_scale:.2f}x")
        self._update_preview_label()

    def _update_preview_label(self) -> None:
        self._preview_lbl.configure(
            text=f"Preview: {self._working.preset_name}  |  "
                 f"charts: {self._working.chart_palette}  |  "
                 f"scale: {self._working.font_scale:.2f}x")

    def _apply(self) -> None:
        """Apply the working config to the live app (rebuild UI).

        _rebuild_ui() calls ctk.set_appearance_mode() which invalidates
        CTk widget handles inside this dialog.  We therefore close the
        dialog first, then rebuild the main window.
        """
        global THEME
        THEME.apply_preset(self._working.preset_name)
        THEME.font_scale = self._working.font_scale
        THEME.chart_palette = self._working.chart_palette
        # Destroy dialog before rebuilding so CTk appearance change
        # does not invalidate this window's widget handles mid-flight.
        self.destroy()
        self._app._park_focus()
        apply_theme_config(THEME)
        self._app._rebuild_ui()

    def _save_default(self) -> None:
        """Apply + persist to disk."""
        # Copy the working config into THEME *before* saving: _apply() does
        # this copy too, but only after save() would already have written
        # the previously active theme to disk.
        THEME.apply_preset(self._working.preset_name)
        THEME.font_scale = self._working.font_scale
        THEME.chart_palette = self._working.chart_palette
        THEME.save()
        self._saved = True
        self._apply()   # destroys self; no widget access after this line


# The wave template's file paths live in ecg.core.wave_template only
# (WAVE_TEMPLATE_PATH): one place to monkeypatch, one writer (the explicit
# "Save as default template").


class ArtifactReviewDialog(ctk.CTkToplevel):
    """Modal dialog that walks through each detected artifact for review.

    For each candidate the user sees:
      • A 1.5 s context window of the filtered ECG signal
      • The suspect peak highlighted in red, neighbours in green
      • RR interval values + deviation from local median
      • Type label (Non-physiological / Ectopic / Duplicate)
      • Keep / Remove buttons — decision stored immediately

    After reviewing all candidates (or clicking "Apply All"), calling
    ``get_result()`` returns the updated candidate list for
    ``apply_artifact_decisions()``.
    """

    _TYPE_LABEL = {
        "nonphysio": "Non-physiological (outside HR bounds)",
        "ectopic":   "Ectopic beat (premature: RR shorter than local median)",
        "duplicate": "Duplicate / sub-minimum interval",
        "missed":    "Missed beat (RR about twice the local median): a beat is proposed here",
    }

    def __init__(
        self,
        parent,
        signal: np.ndarray,
        rpeaks: np.ndarray,
        fs: float,
        candidates: list[dict],
        rr_min_ms: float = MouseECG.RR_MIN_MS,
        window_beats: int = 11,
    ):
        super().__init__(parent)
        self.title("Artifact Review")
        self.geometry("960x640")
        self.minsize(820, 520)
        self.configure(fg_color=PANEL)
        self.grab_set()          # modal
        self.focus_force()

        self._sig        = signal
        self._rpeaks     = np.asarray(rpeaks, dtype=int)
        self._fs         = fs
        self._candidates = [dict(c) for c in candidates]   # deep copy
        self._rr_min_ms  = rr_min_ms
        self._window_beats = window_beats   # local-median window, for the info-panel help text
        self._idx        = 0      # current candidate index
        self._result     = None   # set when dialog closes

        if not self._candidates:
            # Nothing to review — close immediately
            self.after(0, self._finish)
            return

        self._build_ui()
        self._show_candidate(0)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── UI construction ───────────────────────────────────────

    def _build_ui(self) -> None:
        n = len(self._candidates)

        # ── Header bar ──────────────────────────────────────────
        hdr = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=0, height=52)
        hdr.pack(fill="x", side="top")
        hdr.pack_propagate(False)

        self.lbl_title = ctk.CTkLabel(
            hdr, text="", font=FONT_BTN_PRIMARY, text_color=TEXT)
        self.lbl_title.pack(side="left", padx=16, pady=10)

        self.lbl_counter = ctk.CTkLabel(
            hdr, text=f"0 / {n}", font=FONT_SMALL, text_color=MUTED)
        self.lbl_counter.pack(side="right", padx=16)

        # ── Progress bar ────────────────────────────────────────
        self.progress = ctk.CTkProgressBar(self, height=4, corner_radius=0,
                                            fg_color=BORDER, progress_color=ORANGE)
        self.progress.set(0)
        self.progress.pack(fill="x")

        # ── Main content (plot left, info right) ─────────────────
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=12, pady=8)
        content.grid_rowconfigure(0, weight=1)
        content.grid_columnconfigure(0, weight=3)   # plot
        content.grid_columnconfigure(1, weight=1)   # info panel

        # ── Signal plot ─────────────────────────────────────────
        plot_card = ctk.CTkFrame(content, fg_color=PANEL, corner_radius=6)
        plot_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        plot_card.grid_rowconfigure(0, weight=1)
        plot_card.grid_columnconfigure(0, weight=1)

        self.fig = Figure(figsize=(8, 4), dpi=96, facecolor=PLOT["bg"],
                          tight_layout=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_card)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew",
                                          padx=4, pady=4)

        # ── Info + controls panel ───────────────────────────────
        info = ctk.CTkFrame(content, fg_color=CARD, corner_radius=6)
        info.grid(row=0, column=1, sticky="nsew")
        info.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(info, text="ARTIFACT INFO", font=FONT_SUBSECTION,
                     text_color=MUTED).grid(row=0, column=0, sticky="w",
                                            padx=12, pady=(12, 4))

        self.lbl_type = ctk.CTkLabel(info, text="", font=FONT_SMALL,
                                      text_color=ORANGE, wraplength=200,
                                      justify="left", anchor="w")
        self.lbl_type.grid(row=1, column=0, sticky="w", padx=12, pady=(0, 8))

        # Metric rows
        self._metric_labels = {}
        for row_i, (key, label) in enumerate([
            ("sample_t",  "Time"),
            ("rr_prev",   "RR before"),
            ("rr_next",   "RR after"),
            ("rr_ref",    "Local median"),
            ("deviation", "Deviation"),
        ], start=2):
            ctk.CTkLabel(info, text=label, font=FONT_SMALL,
                         text_color=MUTED, anchor="w").grid(
                row=row_i, column=0, sticky="w", padx=12, pady=1)
            lbl = ctk.CTkLabel(info, text="—", font=FONT_SIDEBAR_HDR,
                                text_color=TEXT, anchor="w")
            lbl.grid(row=row_i + 1, column=0, sticky="w", padx=20, pady=(0, 4))
            self._metric_labels[key] = lbl

        # Short static explanation of the metrics above -- there was
        # previously no in-dialog way to judge whether a deviation % is
        # borderline or clearly artifactual.
        ctk.CTkLabel(
            info,
            text=(f"Deviation = |RR − local median| ÷ local median, where "
                  f"the local median is taken over the surrounding "
                  f"{self._window_beats} beats.\n"
                  f"Red > 30% deviation  ·  Orange ≤ 30%"),
            font=FONT_HINT, text_color=MUTED, wraplength=200,
            justify="left", anchor="w").grid(
                row=12, column=0, sticky="w", padx=12, pady=(0, 8))

        # Decision indicator
        ctk.CTkFrame(info, height=1, fg_color=BORDER).grid(
            row=13, column=0, sticky="ew", padx=12, pady=8)
        ctk.CTkLabel(info, text="DECISION", font=FONT_SUBSECTION,
                     text_color=MUTED).grid(row=14, column=0, sticky="w",
                                             padx=12, pady=(0, 4))
        self.lbl_decision = ctk.CTkLabel(info, text="Remove",
                                          font=FONT_BTN_PRIMARY,
                                          text_color=RED)
        self.lbl_decision.grid(row=15, column=0, sticky="w", padx=12, pady=(0, 8))

        # Keep / Remove toggle buttons
        btn_frame = ctk.CTkFrame(info, fg_color="transparent")
        btn_frame.grid(row=16, column=0, sticky="ew", padx=10, pady=(0, 8))
        btn_frame.grid_columnconfigure(0, weight=1)
        btn_frame.grid_columnconfigure(1, weight=1)

        self.btn_keep = ctk.CTkButton(
            btn_frame,
            text="✓  Keep",
            command=lambda: self._set_decision("keep"),
            **button_style("primary", font=FONT_CARD_TITLE),
        )
        self.btn_keep.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.btn_remove = ctk.CTkButton(
            btn_frame,
            text="✕  Remove",
            command=lambda: self._set_decision("remove"),
            **button_style("danger", font=FONT_CARD_TITLE),
        )
        self.btn_remove.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # Spacer
        info.grid_rowconfigure(17, weight=1)

        # ── Navigation bar (bottom) ──────────────────────────────
        nav = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=0, height=54)
        nav.pack(fill="x", side="bottom")
        nav.pack_propagate(False)

        ctk.CTkButton(
            nav,
            text="◀  Prev",
            width=90,
            command=self._prev,
            **button_style("secondary"),
        ).pack(side="left", padx=10, pady=10)

        ctk.CTkButton(
            nav,
            text="Next  ▶",
            width=90,
            command=self._next,
            **button_style("secondary"),
        ).pack(side="left", padx=(0, 10), pady=10)

        ctk.CTkButton(
            nav,
            text="Remove All",
            width=130,
            command=self._remove_all,
            **button_style("primary"),
        ).pack(side="left", padx=(0, 6), pady=10)

        ctk.CTkButton(
            nav,
            text="✓  Keep All",
            width=110,
            command=self._keep_all,
            **button_style("primary"),
        ).pack(side="left", padx=(0, 10), pady=10)

        self.lbl_summary = ctk.CTkLabel(
            nav, text="", font=FONT_SMALL, text_color=MUTED)
        self.lbl_summary.pack(side="left", padx=10)

        ctk.CTkLabel(
            nav, text="←→ navigate · K keep · R remove",
            font=FONT_HINT, text_color=MUTED).pack(side="left", padx=10)

        ctk.CTkButton(
            nav,
            text="✓  Apply Decisions",
            width=150,
            command=self._finish,
            **button_style("danger", font=FONT_CARD_TITLE),
        ).pack(side="right", padx=10, pady=9)

        # Keyboard shortcuts
        self.bind("<Left>",  lambda e: self._prev())
        self.bind("<Right>", lambda e: self._next())
        self.bind("<k>",     lambda e: self._set_decision("keep"))
        self.bind("<r>",     lambda e: self._set_decision("remove"))

    # ── Candidate navigation ──────────────────────────────────

    def _show_candidate(self, idx: int) -> None:
        """Render the signal context and update info panel for candidate idx."""
        self._idx = max(0, min(idx, len(self._candidates) - 1))
        c   = self._candidates[self._idx]
        n   = len(self._candidates)
        fs  = self._fs
        sig = self._sig

        # ── Progress / counter ───────────────────────────────────
        self.progress.set((self._idx + 1) / n)
        self.lbl_counter.configure(
            text=f"{self._idx + 1} / {n}  "
                 f"({sum(1 for x in self._candidates if x['decision'] == 'remove')} to remove)")

        type_str = self._TYPE_LABEL.get(c["type"], c["type"])
        color    = ARTIFACT_TYPE_COLOR.get(c["type"], BLUE if c["type"] == "missed" else ORANGE)
        # A missed beat is added or skipped, not removed or kept.
        missed = c["type"] == "missed"
        self.btn_keep.configure(text="Skip" if missed else "✓  Keep")
        self.btn_remove.configure(text="＋  Add beat" if missed else "✕  Remove")
        self.lbl_title.configure(
            text=f"Artifact #{self._idx + 1}  —  {c['type'].capitalize()}",
            text_color=color)
        self.lbl_type.configure(text=type_str, text_color=color)

        # ── Metric labels ─────────────────────────────────────────
        t_sec = c["sample"] / fs
        self._metric_labels["sample_t"].configure(text=f"{t_sec:.3f} s")
        self._metric_labels["rr_prev"].configure(
            text="—" if np.isnan(c["rr_prev_ms"])
            else f"{c['rr_prev_ms']:.1f} ms  ({60000/max(c['rr_prev_ms'],1):.0f} bpm)")
        self._metric_labels["rr_next"].configure(
            text="—" if np.isnan(c["rr_next_ms"])
            else f"{c['rr_next_ms']:.1f} ms  ({60000/max(c['rr_next_ms'],1):.0f} bpm)")
        self._metric_labels["rr_ref"].configure(
            text="—" if np.isnan(c["rr_ref_ms"])
            else f"{c['rr_ref_ms']:.1f} ms  ({60000/max(c['rr_ref_ms'],1):.0f} bpm)")
        self._metric_labels["deviation"].configure(
            text=f"{c['deviation']*100:.1f} %",
            text_color=RED if c["deviation"] > 0.3 else ORANGE)

        self._update_decision_ui(c["decision"])

        # ── Signal plot ───────────────────────────────────────────
        ctx_s   = 1.2            # seconds of context on each side
        ctx_smp = int(ctx_s * fs)
        samp    = c["sample"]
        lo_smp  = max(0, samp - ctx_smp)
        hi_smp  = min(len(sig) - 1, samp + ctx_smp)

        time_slice = np.arange(lo_smp, hi_smp) / fs
        sig_slice  = sig[lo_smp:hi_smp]

        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(PLOT["axes"])
        self.fig.patch.set_facecolor(PLOT["bg"])

        # Signal trace
        ax.plot(time_slice, sig_slice, color=PLOT["signal"], lw=0.9, zorder=2)

        # Find rpeaks in window (excluding current)
        mask_win = (self._rpeaks >= lo_smp) & (self._rpeaks < hi_smp)
        nbr_peaks = self._rpeaks[mask_win]

        # Draw neighbour peaks (green)
        for rp in nbr_peaks:
            if rp != samp:
                ax.axvline(rp / fs, color=GREEN, lw=1.0, alpha=0.7, zorder=3)
                ax.scatter([rp / fs], [sig[rp]], color=GREEN, s=50,
                           zorder=4, marker="^")

        # Draw suspect peak (red)
        ax.axvline(samp / fs, color=color, lw=1.5, alpha=0.9, zorder=5)
        ax.scatter([samp / fs], [sig[samp]], color=color, s=100,
                   zorder=6, marker="^",
                   label="Proposed beat" if c["type"] == "missed" else "Suspect beat")

        # RR interval annotations
        rp_arr = np.sort(nbr_peaks)
        idx_in_window = np.searchsorted(rp_arr, samp)
        if idx_in_window > 0:
            prev_rp = rp_arr[idx_in_window - 1]
            mid = (prev_rp + samp) / (2 * fs)
            ax.annotate(f"{(samp-prev_rp)/fs*1000:.0f} ms",
                        xy=(mid, sig_slice.max() * 0.92),
                        ha="center", color=MUTED,
                        bbox=dict(boxstyle="round,pad=0.2", fc=CARD, ec="none", alpha=0.8))
        if idx_in_window < len(rp_arr) - 1:
            next_rp = rp_arr[idx_in_window + 1]
            mid = (samp + next_rp) / (2 * fs)
            ax.annotate(f"{(next_rp-samp)/fs*1000:.0f} ms",
                        xy=(mid, sig_slice.max() * 0.92),
                        ha="center", color=MUTED,
                        bbox=dict(boxstyle="round,pad=0.2", fc=CARD, ec="none", alpha=0.8))

        # Reference RR band (median ± 20%)
        if not np.isnan(c["rr_ref_ms"]):
            ref_s = c["rr_ref_ms"] / 1000
            lo_ref = samp / fs - ref_s * (1 + 0.20)
            hi_ref = samp / fs + ref_s * (1 + 0.20)
            ax.axvspan(lo_ref, hi_ref, color=BLUE, alpha=0.05, zorder=1)

        ax.set_xlabel("Time (s)", color=PLOT["muted"])
        ax.set_ylabel("Amplitude (norm.)", color=PLOT["muted"])
        ax.set_xlim(lo_smp / fs, hi_smp / fs)
        ax.tick_params(colors=PLOT["muted"], labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(PLOT["border"])
        ax.grid(True, color=PLOT["grid"], lw=0.5, alpha=0.6)

        title = f"Beat at {t_sec:.3f} s  —  {c['type']}  (deviation {c['deviation']*100:.1f}%)"
        ax.set_title(title, color=color, loc="left")

        self.canvas.draw_idle()
        self._update_summary_label()

    def _update_decision_ui(self, decision: str) -> None:
        missed = self._candidates[self._idx]["type"] == "missed" if self._candidates else False
        if decision == "keep":
            self.lbl_decision.configure(text="Skip" if missed else "✓  Keep", text_color=GREEN)
            self.btn_keep.configure(fg_color=GREEN)
            self.btn_remove.configure(fg_color=BORDER)
        elif decision == "add":
            self.lbl_decision.configure(text="＋  Add beat", text_color=BLUE)
            self.btn_keep.configure(fg_color=BORDER)
            self.btn_remove.configure(fg_color=BLUE)
        else:
            self.lbl_decision.configure(text="✕  Remove", text_color=RED)
            self.btn_keep.configure(fg_color=BORDER)
            self.btn_remove.configure(fg_color=RED)

    def _update_summary_label(self) -> None:
        n_remove = sum(1 for c in self._candidates if c["decision"] == "remove")
        n_add    = sum(1 for c in self._candidates if c["decision"] == "add")
        n_keep   = sum(1 for c in self._candidates if c["decision"] == "keep")
        self.lbl_summary.configure(
            text=f"  {n_remove} to remove  ·  {n_add} to add  ·  {n_keep} kept / skipped")

    # ── Actions ───────────────────────────────────────────────

    def _set_decision(self, decision: str) -> None:
        # The Remove button adds a missed beat.
        if decision == "remove" and self._candidates[self._idx]["type"] == "missed":
            decision = "add"
        self._candidates[self._idx]["decision"] = decision
        self._update_decision_ui(decision)
        self._update_summary_label()
        self.lbl_counter.configure(
            text=f"{self._idx + 1} / {len(self._candidates)}  "
                 f"({sum(1 for x in self._candidates if x['decision'] == 'remove')} to remove)")

    def _prev(self) -> None:
        if self._idx > 0:
            self._show_candidate(self._idx - 1)

    def _next(self) -> None:
        if self._idx < len(self._candidates) - 1:
            self._show_candidate(self._idx + 1)

    def _keep_all(self) -> None:
        for c in self._candidates:
            c["decision"] = "keep"
        self._show_candidate(self._idx)

    def _remove_all(self) -> None:
        for c in self._candidates:
            c["decision"] = "add" if c["type"] == "missed" else "remove"
        self._show_candidate(self._idx)

    def _finish(self) -> None:
        self._result = self._candidates
        plt.close(self.fig)
        self.grab_release()
        self.destroy()

    def _on_close(self) -> None:
        """Window closed by user — treat as cancel (keep original decisions)."""
        self._result = None
        plt.close(self.fig)
        self.grab_release()
        self.destroy()

    def get_result(self) -> "list[dict] | None":
        """Return the reviewed candidate list, or None if dialog was cancelled."""
        return self._result


# ════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ════════════════════════════════════════════════════════════

# ─── Interprétation ──────────────────────────────────────────

# Knowledge base: every parameter with its meaning, units, normal range (mouse)
# and interpretation thresholds.
# Format: {key: (label, unit, ref_lo, ref_hi, description, significance)}
class AnnotationDialog(ctk.CTkToplevel):
    """Modal dialog to add or edit a single time-period annotation.

    Fields: start time (s), end time (s), label text, colour picker.
    On OK, calls *on_save(ann_dict)* with the validated annotation dict.
    """

    def __init__(self, parent, on_save: "Callable[[dict], None]",
                 existing: "Optional[dict]" = None,
                 t_max: float = 1e6,
                 default_start: "Optional[float]" = None,
                 default_end: "Optional[float]" = None) -> None:
        super().__init__(parent)
        self.title("Add annotation" if existing is None else "Edit annotation")
        self.resizable(False, False)
        self.grab_set()
        self._on_save = on_save
        self._t_max   = t_max
        self._color_var = tk.StringVar(value=(existing or {}).get("color", ANNOTATION_COLORS[0][0]))

        pad = dict(padx=12, pady=6)

        # ── Form grid ─────────────────────────────────────────────────────
        # New annotations (no `existing`) prefill Start/End from the caller's
        # default_start/default_end -- the currently visible Detection-view
        # window -- so the common case (annotate what's on screen) needs no
        # typing; editing an existing annotation still shows its own values.
        row = 0
        ctk.CTkLabel(self, text="Start (s):", anchor="e").grid(
            row=row, column=0, sticky="e", **pad)
        self._ent_start = ctk.CTkEntry(self, width=110, **input_style())
        start_val = (existing or {}).get("t_start", default_start)
        self._ent_start.insert(0, "" if start_val is None else f"{start_val:.3f}")
        self._ent_start.grid(row=row, column=1, sticky="w", **pad)

        row += 1
        ctk.CTkLabel(self, text="End (s):", anchor="e").grid(
            row=row, column=0, sticky="e", **pad)
        self._ent_end = ctk.CTkEntry(self, width=110, **input_style())
        end_val = (existing or {}).get("t_end", default_end)
        self._ent_end.insert(0, "" if end_val is None else f"{end_val:.3f}")
        self._ent_end.grid(row=row, column=1, sticky="w", **pad)

        row += 1
        ctk.CTkLabel(self, text="Label:", anchor="e").grid(
            row=row, column=0, sticky="e", **pad)
        self._ent_label = ctk.CTkEntry(self, width=220, **input_style())
        self._ent_label.insert(0, (existing or {}).get("label", ""))
        self._ent_label.grid(row=row, column=1, sticky="w", **pad)

        row += 1
        ctk.CTkLabel(self, text="Colour:", anchor="e").grid(
            row=row, column=0, sticky="e", **pad)
        color_frame = ctk.CTkFrame(self, fg_color="transparent")
        color_frame.grid(row=row, column=1, sticky="w", padx=12, pady=4)
        for hex_col, name in ANNOTATION_COLORS:
            rb = ctk.CTkRadioButton(
                color_frame, text=name, value=hex_col,
                variable=self._color_var,
                fg_color=hex_col, hover_color=hex_col,
                font=FONT_SMALL)
            rb.pack(anchor="w", pady=1)

        row += 1
        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.grid(row=row, column=0, columnspan=2, pady=(4, 10))
        ctk.CTkButton(btn_frame, text="OK", width=90,
                      command=self._ok).pack(side="left", padx=6)
        ctk.CTkButton(
            btn_frame,
            text="Cancel",
            width=90,
            command=self.destroy,
            **button_style("secondary"),
        ).pack(side="left", padx=6)

        self._ent_start.focus_set()
        self.bind("<Return>", lambda _: self._ok())
        self.bind("<Escape>", lambda _: self.destroy())

    def _ok(self) -> None:
        try:
            t0 = float(self._ent_start.get())
            t1 = float(self._ent_end.get())
        except ValueError:
            messagebox.showerror("Invalid input", "Start and end must be numbers (seconds).",
                                 parent=self)
            return
        if t0 >= t1:
            messagebox.showerror("Invalid range",
                                 "Start must be less than end.", parent=self)
            return
        if t0 < 0 or t1 > self._t_max + 1:
            messagebox.showwarning("Out of range",
                                   f"Times are outside the recording (0 – {self._t_max:.1f} s).",
                                   parent=self)
            return
        ann = {
            "t_start": round(t0, 4),
            "t_end":   round(t1, 4),
            "label":   self._ent_label.get().strip(),
            "color":   self._color_var.get(),
        }
        self._on_save(ann)
        self.destroy()



class AnnotationManagerDialog(ctk.CTkToplevel):
    """Dialog listing all annotations with Add / Edit / Delete buttons.

    Shows the full list in a scrollable table; changes are applied
    immediately to the parent app's _annotations list and the plots
    are redrawn after each change.
    """

    ROW_H = 36

    def __init__(self, parent: "ECGApp") -> None:
        super().__init__(parent)
        self.title("Annotations")
        self.geometry("760x420")
        self.resizable(True, True)
        self.grab_set()
        self.configure(fg_color=PANEL)
        self._app = parent

        # ── Toolbar ───────────────────────────────────────────────────────
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(side="top", fill="x", padx=10, pady=(8, 4))
        ctk.CTkButton(
            bar,
            text="＋  Add annotation",
            width=140,
            command=self._add,
            **button_style("primary"),
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            bar,
            text="Edit selected",
            width=130,
            command=self._edit,
            **button_style("secondary"),
        ).pack(side="left", padx=2)
        ctk.CTkButton(
            bar,
            text="Delete selected",
            width=140,
            command=self._delete,
            **button_style("secondary", text_color=RED),
        ).pack(side="left", padx=(6, 0))
        btn_suggest = ctk.CTkButton(
            bar,
            text="Suggest from channels…",
            width=0,
            command=self._suggest,
            **button_style("secondary"),
        )
        btn_suggest.pack(side="right")
        bind_tip = getattr(parent, "_bind_hover_tip", None)
        if callable(bind_tip):
            bind_tip(btn_suggest, "Annotations from the file's marker and keyboard channels "
                                  "and from the stimulus pulses of its other channels "
                                  "(Spike2 .smr or MATLAB export): you pick which to add")

        # ── Scrollable list ───────────────────────────────────────────────
        self._list_frame = ctk.CTkScrollableFrame(self, fg_color=CARD)
        self._list_frame.pack(side="top", fill="both", expand=True,
                              padx=10, pady=(0, 8))

        self._row_vars: "list[tk.BooleanVar]" = []
        self._refresh()

    def _refresh(self) -> None:
        for w in self._list_frame.winfo_children():
            w.destroy()
        self._row_vars = []

        anns = self._app._annotations
        if not anns:
            ctk.CTkLabel(self._list_frame, text="No annotations yet.",
                         text_color=MUTED).pack(padx=12, pady=20)
            return

        # Header
        hdr = ctk.CTkFrame(self._list_frame, fg_color=BORDER, height=28, corner_radius=4)
        hdr.pack(fill="x", padx=2, pady=(0, 2))
        for txt, w in [("", 30), ("Start (s)", 90), ("End (s)", 90),
                       ("Duration", 80), ("Label", 240), ("Colour", 80)]:
            ctk.CTkLabel(hdr, text=txt, width=w, font=FONT_SUBSECTION,
                         text_color=TEXT).pack(side="left", padx=3)

        for i, ann in enumerate(anns):
            row = ctk.CTkFrame(self._list_frame,
                               fg_color=CARD if i % 2 == 0 else BG,
                               height=self.ROW_H, corner_radius=0)
            row.pack(fill="x", padx=2, pady=1)
            var = tk.BooleanVar(value=False)
            self._row_vars.append(var)
            ctk.CTkCheckBox(row, text="", variable=var, width=30,
                            checkbox_width=16, checkbox_height=16, font=FONT_SMALL
                            ).pack(side="left", padx=(4, 0))
            dur = ann["t_end"] - ann["t_start"]
            for txt, w in [
                (f"{ann['t_start']:.3f}", 90),
                (f"{ann['t_end']:.3f}",   90),
                (f"{dur:.3f} s",           80),
                (ann.get("label", ""),    240),
            ]:
                ctk.CTkLabel(row, text=txt, width=w,
                             font=FONT_SMALL, text_color=TEXT,
                             anchor="w").pack(side="left", padx=3)
            # Colour swatch
            swatch = tk.Label(row, bg=ann.get("color", GRAY),
                              width=4, relief="flat")
            swatch.pack(side="left", padx=(4, 2), ipady=8)

    def _add(self) -> None:
        t_max = float(self._app._time[-1]) if self._app._time is not None else 1e6
        # Prefill from the Detection view's currently visible window (nav_pos
        # .. nav_pos+window) so the common case -- annotate what's on screen
        # -- needs no typing. Falls back to no default when nothing is loaded.
        default_start = default_end = None
        if self._app._time is not None:
            try:
                win = float(self._app.ent_window.get())
            except Exception:
                win = 2.0
            default_start = self._app.ui.nav_pos
            default_end   = min(t_max, default_start + win)
        def _save(ann: dict) -> None:
            self._app._annotations.append(ann)
            self._app._session_dirty = True
            self._app._draw_detail()
            self._app._update_ann_count()
            self._refresh()
        AnnotationDialog(self, on_save=_save, t_max=t_max,
                         default_start=default_start, default_end=default_end)

    def _suggest(self) -> None:
        if not getattr(self._app.signal, "filepath", None):
            messagebox.showinfo("Suggest annotations", "Open a recording first.", parent=self)
            return
        from ecg.ui.annotation_suggest_dialog import AnnotationSuggestDialog

        def _add(anns: "list[dict]") -> None:
            self._app._annotations.extend(anns)
            self._app._annotations.sort(key=lambda a: float(a["t_start"]))
            self._app._session_dirty = True
            self._app._draw_detail()
            self._app._update_ann_count()
            self._refresh()
        AnnotationSuggestDialog(self, self._app, _add)

    def _selected_indices(self) -> "list[int]":
        return [i for i, v in enumerate(self._row_vars) if v.get()]

    def _edit(self) -> None:
        sel = self._selected_indices()
        if not sel:
            messagebox.showinfo("No selection", "Tick one annotation to edit.", parent=self)
            return
        if len(sel) > 1:
            messagebox.showinfo("Multiple selected",
                                "Select exactly one annotation to edit.", parent=self)
            return
        idx = sel[0]
        existing = dict(self._app._annotations[idx])
        t_max = float(self._app._time[-1]) if self._app._time is not None else 1e6
        def _save(ann: dict) -> None:
            self._app._annotations[idx] = ann
            self._app._session_dirty = True
            self._app._draw_detail()
            self._app._update_ann_count()
            self._refresh()
        AnnotationDialog(self, on_save=_save, existing=existing, t_max=t_max)

    def _delete(self) -> None:
        sel = self._selected_indices()
        if not sel:
            messagebox.showinfo("No selection", "Tick annotation(s) to delete.", parent=self)
            return
        if not messagebox.askyesno("Confirm delete",
                                   f"Delete {len(sel)} annotation(s)?", parent=self):
            return
        for i in sorted(sel, reverse=True):
            del self._app._annotations[i]
        self._app._session_dirty = True
        self._app._draw_detail()
        self._app._update_ann_count()
        self._refresh()


class NoiseRegionDialog(ctk.CTkToplevel):
    """Modal dialog to add or edit a single noisy region (its RR intervals
    are left out of HR and HRV).

    Fields: start time (s), end time (s), note text. No colour picker --
    every noisy region shares one fixed render colour (see draw_detail()).
    On OK, calls *on_save(period_dict)* with the validated period dict.
    """

    def __init__(self, parent, on_save: "Callable[[dict], None]",
                 existing: "Optional[dict]" = None,
                 t_max: float = 1e6,
                 default_start: "Optional[float]" = None,
                 default_end: "Optional[float]" = None) -> None:
        super().__init__(parent)
        self.title("Add noisy region" if existing is None else "Edit noisy region")
        self.resizable(False, False)
        self.grab_set()
        self._on_save = on_save
        self._t_max   = t_max

        pad = dict(padx=12, pady=6)

        # New periods (no `existing`) prefill Start/End from the caller's
        # default_start/default_end -- the currently visible Detection-view
        # window -- see AnnotationDialog above for the same convention.
        row = 0
        ctk.CTkLabel(self, text="Start (s):", anchor="e").grid(
            row=row, column=0, sticky="e", **pad)
        self._ent_start = ctk.CTkEntry(self, width=110, **input_style())
        start_val = (existing or {}).get("t_start", default_start)
        self._ent_start.insert(0, "" if start_val is None else f"{start_val:.3f}")
        self._ent_start.grid(row=row, column=1, sticky="w", **pad)

        row += 1
        ctk.CTkLabel(self, text="End (s):", anchor="e").grid(
            row=row, column=0, sticky="e", **pad)
        self._ent_end = ctk.CTkEntry(self, width=110, **input_style())
        end_val = (existing or {}).get("t_end", default_end)
        self._ent_end.insert(0, "" if end_val is None else f"{end_val:.3f}")
        self._ent_end.grid(row=row, column=1, sticky="w", **pad)

        row += 1
        ctk.CTkLabel(self, text="Note:", anchor="e").grid(
            row=row, column=0, sticky="e", **pad)
        self._ent_note = ctk.CTkEntry(self, width=220, **input_style())
        self._ent_note.insert(0, (existing or {}).get("note", ""))
        self._ent_note.grid(row=row, column=1, sticky="w", **pad)

        row += 1
        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.grid(row=row, column=0, columnspan=2, pady=(4, 10))
        ctk.CTkButton(btn_frame, text="OK", width=90,
                      command=self._ok).pack(side="left", padx=6)
        ctk.CTkButton(
            btn_frame,
            text="Cancel",
            width=90,
            command=self.destroy,
            **button_style("secondary"),
        ).pack(side="left", padx=6)

        self._ent_start.focus_set()
        self.bind("<Return>", lambda _: self._ok())
        self.bind("<Escape>", lambda _: self.destroy())

    def _ok(self) -> None:
        try:
            t0 = float(self._ent_start.get())
            t1 = float(self._ent_end.get())
        except ValueError:
            messagebox.showerror("Invalid input", "Start and end must be numbers (seconds).",
                                 parent=self)
            return
        if t0 >= t1:
            messagebox.showerror("Invalid range",
                                 "Start must be less than end.", parent=self)
            return
        if t0 < 0 or t1 > self._t_max + 1:
            messagebox.showwarning("Out of range",
                                   f"Times are outside the recording (0 – {self._t_max:.1f} s).",
                                   parent=self)
            return
        period = {
            "t_start": round(t0, 4),
            "t_end":   round(t1, 4),
            "note":    self._ent_note.get().strip(),
        }
        self._on_save(period)
        self.destroy()


class NoiseRegionManagerDialog(ctk.CTkToplevel):
    """Dialog listing all noisy regions with Add/Edit/Delete.

    Shows the full list in a scrollable table; changes are applied
    immediately to the parent app's _noise_regions list and the plots
    are redrawn after each change.
    """

    ROW_H = 36

    def __init__(self, parent: "ECGApp") -> None:
        super().__init__(parent)
        self.title("Noisy regions")
        self.geometry("580x420")
        self.resizable(True, True)
        self.grab_set()
        self.configure(fg_color=PANEL)
        self._app = parent

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(side="top", fill="x", padx=10, pady=(8, 4))
        ctk.CTkButton(
            bar,
            text="＋  Add noisy region",
            width=150,
            command=self._add,
            **button_style("primary"),
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            bar,
            text="Edit selected",
            width=130,
            command=self._edit,
            **button_style("secondary"),
        ).pack(side="left", padx=2)
        ctk.CTkButton(
            bar,
            text="Delete selected",
            width=140,
            command=self._delete,
            **button_style("secondary", text_color=RED),
        ).pack(side="left", padx=(6, 0))

        self._list_frame = ctk.CTkScrollableFrame(self, fg_color=CARD)
        self._list_frame.pack(side="top", fill="both", expand=True,
                              padx=10, pady=(0, 8))

        self._row_vars: "list[tk.BooleanVar]" = []
        self._refresh()

    def _refresh(self) -> None:
        for w in self._list_frame.winfo_children():
            w.destroy()
        self._row_vars = []

        periods = self._app._noise_regions
        if not periods:
            ctk.CTkLabel(self._list_frame, text="No noisy regions yet.",
                         text_color=MUTED).pack(padx=12, pady=20)
            return

        hdr = ctk.CTkFrame(self._list_frame, fg_color=BORDER, height=28, corner_radius=4)
        hdr.pack(fill="x", padx=2, pady=(0, 2))
        for txt, w in [("", 30), ("Start (s)", 90), ("End (s)", 90),
                       ("Duration", 80), ("Note", 240)]:
            ctk.CTkLabel(hdr, text=txt, width=w, font=FONT_SUBSECTION,
                         text_color=TEXT).pack(side="left", padx=3)

        for i, pp in enumerate(periods):
            row = ctk.CTkFrame(self._list_frame,
                               fg_color=CARD if i % 2 == 0 else BG,
                               height=self.ROW_H, corner_radius=0)
            row.pack(fill="x", padx=2, pady=1)
            var = tk.BooleanVar(value=False)
            self._row_vars.append(var)
            ctk.CTkCheckBox(row, text="", variable=var, width=30,
                            checkbox_width=16, checkbox_height=16, font=FONT_SMALL
                            ).pack(side="left", padx=(4, 0))
            dur = pp["t_end"] - pp["t_start"]
            for txt, w in [
                (f"{pp['t_start']:.3f}", 90),
                (f"{pp['t_end']:.3f}",   90),
                (f"{dur:.3f} s",          80),
                (pp.get("note", ""),    240),
            ]:
                ctk.CTkLabel(row, text=txt, width=w,
                             font=FONT_SMALL, text_color=TEXT,
                             anchor="w").pack(side="left", padx=3)

    def _add(self) -> None:
        t_max = float(self._app._time[-1]) if self._app._time is not None else 1e6
        # Prefill from the Detection view's currently visible window -- see
        # AnnotationManagerDialog._add() for the same convention.
        default_start = default_end = None
        if self._app._time is not None:
            try:
                win = float(self._app.ent_window.get())
            except Exception:
                win = 2.0
            default_start = self._app.ui.nav_pos
            default_end   = min(t_max, default_start + win)
        def _save(period: dict) -> None:
            self._app.detection_ctrl.push_noise_undo()
            self._app._noise_regions.append(period)
            self._app._noise_regions_changed()
            self._refresh()
        NoiseRegionDialog(self, on_save=_save, t_max=t_max,
                           default_start=default_start, default_end=default_end)

    def _selected_indices(self) -> "list[int]":
        return [i for i, v in enumerate(self._row_vars) if v.get()]

    def _edit(self) -> None:
        sel = self._selected_indices()
        if not sel:
            messagebox.showinfo("No selection", "Tick one noisy region to edit.", parent=self)
            return
        if len(sel) > 1:
            messagebox.showinfo("Multiple selected",
                                "Select exactly one noisy region to edit.", parent=self)
            return
        idx = sel[0]
        existing = dict(self._app._noise_regions[idx])
        t_max = float(self._app._time[-1]) if self._app._time is not None else 1e6
        def _save(period: dict) -> None:
            self._app.detection_ctrl.push_noise_undo()
            self._app._noise_regions[idx] = period
            self._app._noise_regions_changed()
            self._refresh()
        NoiseRegionDialog(self, on_save=_save, existing=existing, t_max=t_max)

    def _delete(self) -> None:
        sel = self._selected_indices()
        if not sel:
            messagebox.showinfo("No selection", "Tick noisy region(s) to delete.", parent=self)
            return
        if not messagebox.askyesno("Confirm delete",
                                   f"Delete {len(sel)} noisy region(s)?", parent=self):
            return
        self._app.detection_ctrl.push_noise_undo()
        for i in sorted(sel, reverse=True):
            del self._app._noise_regions[i]
        self._app._noise_regions_changed()
        self._refresh()


# ════════════════════════════════════════════════════════════════════════
#  MLTrainingDialog — train/retrain the ML R-peak detector
# ════════════════════════════════════════════════════════════════════════

class MLTrainingDialog(ctk.CTkToplevel):
    """Modal dialog: how to train the ML detector, its training examples
    (each removable) and the Train button, with the result in plain words.

    Operates only on the pooled ml_training/*.npz cache and the persisted
    model (ecg.core.ml_detector) -- independent of whichever recording (if
    any) is currently open in the main window, except that removing the open
    recording's example updates its button in the main window.
    """

    ROW_H = 30
    HOW_TO = (
        "1.  Detect the peaks with another method (SG + Derivative, Wavelet…) "
        "and correct them (Edit Peaks, Review artifacts).",
        "2.  Click “Add recording to training examples” (Signal quality panel, "
        "ML DETECTOR).",
        f"3.  Repeat for at least {MIN_EXAMPLES_RECOMMENDED} recordings, from "
        "different animals / sessions.",
        "4.  Click Train model below.",
        "5.  For new recordings choose Method = ML Detector, and check its peaks "
        "with Check agreement.",
    )

    def __init__(self, parent):
        super().__init__(parent)
        self._app = parent
        self.title("ML R-Peak Detector")
        # 760 px tall where there is room; on a 768-px screen that pushed
        # Train and Close under the taskbar. The list scrolls and the buttons
        # are packed bottom-first, so a shorter window loses nothing.
        try:
            scaling = float(self._get_window_scaling())
        except (AttributeError, TypeError, ValueError):
            scaling = 1.0
        scaling = max(scaling, 0.1)
        screen_h = self.winfo_screenheight()           # pixels, like x / y
        height = max(480, min(760, int(screen_h / scaling) - 100))   # unscaled
        y = max(0, (screen_h - int(height * scaling) - 60) // 2)
        self.geometry(f"620x{height}+{max(0, parent.winfo_rootx() + 40)}+{y}")
        self.minsize(520, min(520, height))
        self.resizable(True, True)
        self.configure(fg_color=BG)
        self.grab_set()
        self.focus_force()

        ctk.CTkLabel(self, text="ML R-Peak Detector", font=FONT_TITLE,
                     text_color=TEXT, anchor="w").pack(fill="x", padx=20, pady=(20, 4))
        ctk.CTkLabel(
            self, text="The ML detector learns what an R-peak looks like from "
                       "recordings whose peaks you corrected: the training examples.",
            font=FONT_SMALL, text_color=MUTED, anchor="w", justify="left",
            wraplength=570).pack(fill="x", padx=20, pady=(0, 6))
        howto = ctk.CTkFrame(self, fg_color=CARD, corner_radius=8,
                             border_width=1, border_color=BORDER)
        howto.pack(fill="x", padx=20, pady=(0, 10))
        ctk.CTkLabel(howto, text="How to train", font=FONT_LABEL, text_color=TEXT,
                     anchor="w").pack(fill="x", padx=14, pady=(10, 2))
        for step in self.HOW_TO:
            ctk.CTkLabel(howto, text=step, font=FONT_SMALL, text_color=TEXT,
                         anchor="w", justify="left", wraplength=550
                         ).pack(fill="x", padx=14, pady=0)
        ctk.CTkFrame(howto, fg_color="transparent", height=8).pack()

        self._lbl_verified = ctk.CTkLabel(
            self, text="", font=FONT_LABEL, text_color=TEXT,
            anchor="w", justify="left", wraplength=570)
        self._lbl_verified.pack(fill="x", padx=20, pady=(0, 2))
        self._lbl_model = ctk.CTkLabel(
            self, text="", font=FONT_SMALL, text_color=MUTED,
            anchor="w", justify="left", wraplength=570)
        self._lbl_model.pack(fill="x", padx=20, pady=(0, 8))

        # ── Close / Train, bottom first: they keep their room whatever the
        # list's length ──────────────────────────────────────────────────
        ctk.CTkButton(
            self,
            text="Close",
            command=self.destroy,
            **button_style("secondary"),
        ).pack(side="bottom", fill="x", padx=20, pady=(0, 20))
        self.btn_train = ctk.CTkButton(
            self,
            text="▶  Train model",
            command=self._train,
            **button_style("primary"),
        )
        self.btn_train.pack(side="bottom", fill="x", padx=20, pady=(0, 8))
        self._lbl_gate = ctk.CTkLabel(
            self, text="", font=FONT_SMALL, text_color=ORANGE,
            anchor="w", justify="left", wraplength=570)
        self._lbl_gate.pack(side="bottom", fill="x", padx=20, pady=(0, 4))
        self._lbl_result = ctk.CTkLabel(
            self, text="", font=FONT_SMALL, text_color=MUTED,
            anchor="w", justify="left", wraplength=570)
        self._lbl_result.pack(side="bottom", fill="x", padx=20, pady=(0, 6))

        # ── Hold-out confusion matrix (hidden until a trained model with
        # this data exists -- older models saved before this feature won't
        # have it in their meta) ──────────────────────────────────────────
        self._cm_frame = ctk.CTkFrame(self, fg_color=CARD, corner_radius=8,
                                       border_width=1, border_color=BORDER)
        self._cm_fig = Figure(figsize=(2.4, 1.8), dpi=90,
                              facecolor=PLOT["bg"], tight_layout=True)
        self._cm_canvas = FigureCanvasTkAgg(self._cm_fig, master=self._cm_frame)
        self._cm_canvas.get_tk_widget().pack(side="left", padx=(10, 4), pady=10)
        self._lbl_cm_metrics = ctk.CTkLabel(
            self._cm_frame, text="", font=FONT_SMALL, text_color=TEXT,
            anchor="w", justify="left", wraplength=300)
        self._lbl_cm_metrics.pack(side="left", fill="x", expand=True,
                                   padx=(4, 10), pady=10)
        # Not packed yet -- _maybe_show_confusion_matrix() packs/unpacks it.

        # ── Training examples ───────────────────────────────────────────
        self._lbl_list = ctk.CTkLabel(self, text="Training examples", font=FONT_LABEL,
                                      text_color=TEXT, anchor="w")
        self._lbl_list.pack(fill="x", padx=20, pady=(0, 2))
        cols = ctk.CTkFrame(self, fg_color="transparent")
        cols.pack(fill="x", padx=22, pady=(0, 2))
        for text, width, expand in (("Recording", 0, True), ("Added", 90, False),
                                    ("Peaks", 60, False), ("Rate", 70, False),
                                    ("", 70, False)):
            ctk.CTkLabel(cols, text=text, font=FONT_HINT, text_color=MUTED,
                         width=width, anchor="w").pack(side="left", padx=4,
                                                       fill="x", expand=expand)
        self._list_frame = ctk.CTkScrollableFrame(self, fg_color=CARD)
        self._list_frame.pack(fill="both", expand=True, padx=20, pady=(0, 8))

        self._refresh_stats()

    # ── Data ────────────────────────────────────────────────────────────
    def _examples(self) -> "list[dict]":
        """list_training_files() with each example's file name and path: the
        path cached with it, else the registry's row with its fingerprint."""
        files = list_training_files()
        by_fingerprint: "dict[str, dict]" = {}
        if _DB_AVAILABLE and any(not e.get("source_path") for e in files):
            for row in verified_recordings(limit=1000):
                by_fingerprint[row.get("fingerprint", "")] = row
        out = []
        for e in files:
            path = e.get("source_path") or (by_fingerprint.get(e["fingerprint"]) or {}).get("filepath")
            name = Path(path).name if path else f"Unknown file ({e['fingerprint'][:12]}…)"
            out.append({**e, "filepath": path or None, "name": name})
        return out

    def _refresh_stats(self) -> None:
        examples = self._examples()
        model = MLPeakModel.load()
        meta = model.meta if model is not None else None
        _short, full, tone = ml_status_text(examples, meta)
        self._lbl_verified.configure(
            text=full, text_color=GREEN if tone == "ok" else (ORANGE if tone == "warn" else TEXT))
        if meta is not None:
            acc = meta.get("holdout_accuracy")
            acc_txt = (f" — {acc * 100:.0f} % of candidate peaks classified correctly on "
                       "held-out data (recordings kept aside to check it)"
                       if isinstance(acc, (int, float)) else "")
            rate_range = training_rate_range(meta, examples)
            rate_txt = (f" Heart rates it was trained on: {rate_range_text(rate_range)} — "
                        "a recording far outside them gets a warning after detection."
                        if rate_range is not None else "")
            self._lbl_model.configure(
                text=f"Current model: trained {str(meta.get('trained_at', '?'))[:16].replace('T', ' ')} "
                     f"on {meta.get('n_training_files', '?')} training examples{acc_txt}.{rate_txt}")
            self._maybe_show_confusion_matrix(
                meta.get("holdout_confusion_matrix"),
                meta.get("holdout_precision", 0.0), meta.get("holdout_recall", 0.0),
                meta.get("holdout_f1", 0.0), meta.get("holdout_n_test", 0))
        else:
            # The status line above already says there is no model.
            self._lbl_model.configure(text="")
            self._maybe_show_confusion_matrix(None, 0.0, 0.0, 0.0, 0)
        ok, gate = ml_train_gate(len(examples))
        # Disabled: the shared disabled look, not a blue fill that reads
        # as clickable.
        self.btn_train.configure(state="normal" if ok else "disabled",
                                 **(button_style("primary") if ok else disabled_style()))
        self._lbl_gate.configure(text=gate, text_color=ORANGE if ok else RED)
        self._lbl_list.configure(text=f"Training examples ({len(examples)})")
        self._refresh_file_list(examples)

    def _maybe_show_confusion_matrix(
        self, cm: "Optional[list]", precision: float, recall: float,
        f1: float, n_test: int,
    ) -> None:
        """Render the hold-out confusion matrix, or hide the panel if absent
        (older saved models predate this field)."""
        if not cm:
            self._cm_frame.pack_forget()
            return
        cm_arr = np.asarray(cm, dtype=int)
        ax = self._cm_fig.axes[0] if self._cm_fig.axes else self._cm_fig.add_subplot(111)
        ax.clear()
        ax.imshow(cm_arr, cmap="Blues", vmin=0)
        labels = ["Not a peak", "R-peak"]
        ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=7)
        ax.set_yticks([0, 1]); ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("Model says", fontsize=7, color=PLOT.get("muted", MUTED))
        ax.set_ylabel("Your peaks", fontsize=7, color=PLOT.get("muted", MUTED))
        vmax = max(cm_arr.max(), 1)
        for r in range(2):
            for c in range(2):
                v = int(cm_arr[r, c])
                ax.text(c, r, str(v), ha="center", va="center", fontsize=10,
                        color="white" if v > vmax * 0.5 else "black")
        ax.tick_params(colors=PLOT.get("muted", MUTED))
        for spine in ax.spines.values():
            spine.set_visible(False)
        self._cm_fig.suptitle("Check on held-out data", fontsize=8,
                              color=PLOT.get("text", TEXT))
        self._cm_canvas.draw()

        self._lbl_cm_metrics.configure(
            text=f"Found {recall * 100:.0f} % of your R-peaks.\n"
                 f"{precision * 100:.0f} % of the peaks it marked are yours.\n"
                 f"Checked on {n_test:,} candidate peaks of recordings kept aside.")
        # before= keeps it above the examples list (packed after it, top-down).
        self._cm_frame.pack(fill="x", padx=20, pady=(0, 8), before=self._lbl_list)

    def _refresh_file_list(self, examples: "Optional[list[dict]]" = None) -> None:
        """Repopulate the scrollable list of training examples: file name,
        date added, number of peaks, mean rate, and a Remove button."""
        for w in self._list_frame.winfo_children():
            w.destroy()
        if examples is None:
            examples = self._examples()
        self._row_buttons: "list[ctk.CTkButton]" = []
        if not examples:
            ctk.CTkLabel(self._list_frame,
                         text="No training examples yet — see step 2 above.",
                         text_color=MUTED).pack(padx=12, pady=16)
            return

        for i, entry in enumerate(examples):
            row = ctk.CTkFrame(self._list_frame,
                               fg_color=CARD if i % 2 == 0 else BG,
                               height=self.ROW_H, corner_radius=0)
            row.pack(fill="x", padx=2, pady=1)
            ctk.CTkLabel(row, text=entry["name"], font=FONT_SMALL, text_color=TEXT,
                         anchor="w").pack(side="left", padx=(6, 4), fill="x", expand=True)
            added = str(entry.get("added_at", ""))[:10]
            rate = entry.get("rate_bpm")
            for text, width in ((added, 90), (f"{entry.get('n_peaks', 0):,}", 60),
                                (f"{rate:.0f} bpm" if rate else "—", 70)):
                ctk.CTkLabel(row, text=text, font=FONT_HINT, text_color=MUTED,
                             width=width, anchor="w").pack(side="left", padx=4)
            btn = ctk.CTkButton(
                row,
                text="Remove",
                width=70,
                command=lambda e=entry: self._remove_file(e["fingerprint"], e["filepath"],
                                                          e["name"]),
                **button_style("danger"),
            )
            btn.pack(side="left", padx=(4, 6))
            self._row_buttons.append(btn)

    def _remove_file(self, fingerprint: str, filepath: "Optional[str]",
                     name: str = "", confirm: bool = True) -> bool:
        """Take one recording out of the training examples (after a
        confirmation): drop its .npz cache and registry flag.

        Does not retrain automatically -- the model changes the next time
        Train model is clicked (the status then suggests a retrain).
        """
        if self._main_window_busy():
            return False
        if confirm and not messagebox.askyesno(
                "Remove training example",
                f"Remove {name or 'this recording'} from the training examples?\n\n"
                "The model changes only when you train it again.",
                icon="warning", parent=self):
            return False
        delete_training_sample(fingerprint)
        if filepath and _DB_AVAILABLE and set_verified(filepath, False) is False:
            messagebox.showwarning(
                "Remove training example",
                "The example is removed, but the recent recordings list could not "
                "be updated (locked or not writable, see the log).", parent=self)
        # The open recording: its example button follows.
        app = self._app
        open_path = getattr(getattr(app, "signal", None), "filepath", None)
        if open_path and (open_path == filepath or _file_fingerprint(open_path) == fingerprint):
            app.session.verified_for_training = False
            app.session_ctrl.sync_verified_switch()
        self._refresh_stats()
        return True

    def _main_window_busy(self) -> bool:
        """A job of the main window (Add / Update an example, Save Session)
        may be writing a training example: removing it now would be undone
        by that job, and training would read it half written. Says so in the
        dialog, which is where the user is looking."""
        if not getattr(self._app, "_async_busy", False):
            return False
        self._lbl_result.configure(
            text=f"{ML_BUSY_MESSAGE}: an operation of the main window is still running.",
            text_color=ORANGE)
        return True

    def _train(self) -> None:
        if self._main_window_busy():
            return
        self.btn_train.configure(state="disabled", text="Training…")  # type: ignore[union-attr]
        self.update_idletasks()
        try:
            result = train_model()
        finally:
            self.btn_train.configure(state="normal", text="▶  Train model")  # type: ignore[union-attr]
        self._lbl_result.configure(text=ml_train_result_text(result),
                                   text_color=GREEN if result.get("ok") else ORANGE)
        self._refresh_stats()


class MethodAgreementDialog(ctk.CTkToplevel):
    """Non-modal report window for a cross-method agreement check.

    DetectionController.check_method_agreement() runs whichever of
    Wavelet / SG+Derivative / Envelope Max / ML AREN'T the currently
    active method and counts, per accepted beat, how many of them also
    found a matching peak. The sidebar status label only has room for a
    one-line summary; this window shows the full per-method breakdown,
    the agreement-count distribution, and a jump-to-beat list for every
    beat none of the other methods confirmed. Left non-modal (no
    grab_set()) so the user can click "View" on several beats in a row
    without the dialog blocking the main plot each time.
    """

    MAX_ROWS = 300

    def __init__(self, parent: "ECGApp", result: dict, fs: float) -> None:
        super().__init__(parent)
        self._app = parent
        self._fs = fs
        self.title("Cross-Method Agreement")
        self.geometry("520x700")
        self.minsize(440, 460)
        self.resizable(True, True)
        self.configure(fg_color=BG)
        self.lift()
        self.focus_force()

        n_methods  = result["n_methods"]
        n_beats    = result["n_beats"]
        n_disagree = result["n_disagree"]
        pct_confirmed = 100.0 * (n_beats - n_disagree) / max(n_beats, 1)
        color = (GREEN if n_disagree == 0
                 else ORANGE if pct_confirmed >= 90 else RED)

        # ── Header ───────────────────────────────────────────────────
        hdr = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=0)
        hdr.pack(fill="x", side="top")
        ctk.CTkLabel(hdr, text="Cross-Method Agreement", font=FONT_BTN_PRIMARY,
                     text_color=TEXT, anchor="w").pack(fill="x", padx=16, pady=(12, 2))
        ctk.CTkLabel(
            hdr, text=f"{pct_confirmed:.0f}% of {n_beats} beats confirmed by "
                      f"≥ 1 other method  ·  {n_disagree} unconfirmed",
            font=FONT_SMALL, text_color=color, anchor="w"
        ).pack(fill="x", padx=16, pady=(0, 12))

        # ── Close ────────────────────────────────────────────────────
        # Packed with side="bottom" *before* the flexible middle content
        # below so it always reserves its slice of the cavity -- packing
        # it last (side="top", default) let a tall methods/breakdown/list
        # stack squeeze it down past the window's bottom edge.
        ctk.CTkButton(
            self,
            text="Close",
            command=self.destroy,
            **button_style("secondary"),
        ).pack(side="bottom", fill="x", padx=16, pady=16)

        # ── Methods compared ─────────────────────────────────────────
        methods_card = ctk.CTkFrame(self, fg_color=CARD, corner_radius=8)
        methods_card.pack(fill="x", padx=16, pady=(12, 8))
        ctk.CTkLabel(methods_card, text="METHODS COMPARED", font=FONT_SUBSECTION,
                     text_color=MUTED, anchor="w").pack(fill="x", padx=12, pady=(10, 4))
        rows = ([(f"✔  {m}", TEXT) for m in result.get("methods_run", [])]
                + [(f"—  {m}", MUTED) for m in result.get("methods_skipped", [])])
        for i, (txt, col) in enumerate(rows):
            ctk.CTkLabel(methods_card, text=txt, font=FONT_SMALL, text_color=col,
                         anchor="w", wraplength=460, justify="left"
                         ).pack(fill="x", padx=12, pady=(1, 10 if i == len(rows) - 1 else 1))

        # ── Agreement breakdown ──────────────────────────────────────
        hist_card = ctk.CTkFrame(self, fg_color=CARD, corner_radius=8)
        hist_card.pack(fill="x", padx=16, pady=(0, 8))
        ctk.CTkLabel(hist_card, text="AGREEMENT BREAKDOWN", font=FONT_SUBSECTION,
                     text_color=MUTED, anchor="w").pack(fill="x", padx=12, pady=(10, 6))
        histogram = result.get("histogram") or []
        max_count = max(histogram) if histogram else 1
        for k in range(len(histogram) - 1, -1, -1):
            beats_k = histogram[k]
            label = ("All %d agree" % n_methods) if k == n_methods else \
                    ("None agree" if k == 0 else f"{k} of {n_methods} agree")
            row = ctk.CTkFrame(hist_card, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=2)
            ctk.CTkLabel(row, text=label, font=FONT_SMALL, text_color=TEXT,
                         width=110, anchor="w").pack(side="left")
            bar = ctk.CTkProgressBar(
                row, height=10, corner_radius=4, fg_color=BORDER,
                progress_color=(GREEN if k == n_methods else
                                RED if k == 0 else ORANGE))
            bar.set((beats_k / max_count) if max_count else 0)
            bar.pack(side="left", fill="x", expand=True, padx=8)
            ctk.CTkLabel(row, text=str(beats_k), font=FONT_SMALL, text_color=MUTED,
                         width=36, anchor="e").pack(side="left")
        ctk.CTkFrame(hist_card, fg_color="transparent", height=8).pack()

        # ── Unconfirmed-beat list ────────────────────────────────────
        list_wrap = ctk.CTkFrame(self, fg_color="transparent")
        list_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 8))
        ctk.CTkLabel(list_wrap, text=f"UNCONFIRMED BEATS ({n_disagree})",
                     font=FONT_SUBSECTION, text_color=MUTED, anchor="w"
                     ).pack(fill="x", pady=(0, 4))

        disagree_samples = result.get("disagree_samples")
        if disagree_samples is None or len(disagree_samples) == 0:
            empty = ctk.CTkFrame(list_wrap, fg_color=CARD, corner_radius=8)
            empty.pack(fill="both", expand=True)
            ctk.CTkLabel(empty, text="✔  Every accepted beat was confirmed by "
                                     "at least one other method.",
                         font=FONT_SMALL, text_color=GREEN, wraplength=440,
                         justify="left").pack(padx=16, pady=14)
        else:
            scroll = ctk.CTkScrollableFrame(
                list_wrap, fg_color=CARD, corner_radius=8,
                scrollbar_button_color=BORDER,
                scrollbar_button_hover_color=BORDER2)
            scroll.pack(fill="both", expand=True)
            times = sorted(float(s) / fs for s in disagree_samples)
            for i, t in enumerate(times[:self.MAX_ROWS]):
                row = ctk.CTkFrame(scroll, fg_color=CARD if i % 2 == 0 else BG,
                                   corner_radius=0)
                row.pack(fill="x", pady=1)
                ctk.CTkLabel(row, text=f"t = {t:.3f} s", font=FONT_SMALL,
                             text_color=TEXT, anchor="w").pack(
                                 side="left", padx=(10, 4), pady=6)
                ctk.CTkButton(
                    row,
                    text="→ View",
                    width=70,
                    command=lambda t=t: self._jump_to(t),
                    **button_style("secondary"),
                ).pack(side="right", padx=(4, 10), pady=4)
            if len(times) > self.MAX_ROWS:
                ctk.CTkLabel(
                    scroll, text=f"… {len(times) - self.MAX_ROWS} more not shown "
                                 f"(showing the first {self.MAX_ROWS} by time)",
                    font=FONT_SMALL, text_color=MUTED
                ).pack(fill="x", pady=6)

    def _jump_to(self, t: float) -> None:
        """Center the Detection tab's view on beat time *t* (seconds)."""
        app = self._app
        try:
            sig_dur = float(app.signal.time[-1]) if app.signal.time is not None else t
            try:
                win = float(app.ent_window.get())  # type: ignore[union-attr]
            except Exception:
                win = 2.0
            app.ui.nav_pos = max(0.0, min(t - win / 2, max(0.0, sig_dur - win)))
            app._sync_nav_pos_entry()
            try:
                app.tabs.set(TAB_DETECTION)
            except Exception as e:
                log.debug("tabs.set Detection failed: %s", e)
            app._draw_detail()
            self.lift()
            self.focus_force()
        except Exception:
            log.exception("MethodAgreementDialog: jump-to-beat failed")


class CohortTrendsDialog(ctk.CTkToplevel):
    """Plots HR mean / SDNN / RMSSD across every recording in the SQLite
    registry, so recordings saved once and never revisited again become
    comparable across a whole study instead of staying siloed per-file.

    Points are grouped/coloured by "Project name" (the sidebar entry
    ecg.ui.app._on_project_name_change tracks) since that field is
    already meant to span many recordings in one working session --
    recordings with no project name are grouped under "Ungrouped" in a
    neutral grey rather than claiming a colour from the cycle.
    """

    _PALETTE = [BLUE, GREEN, ORANGE, PURPLE, TEAL, PINK, CYAN, AMBER, RED]

    def __init__(self, parent, rows: "list[dict]") -> None:
        super().__init__(parent)
        self.title("Cohort Trends")
        self.geometry("820x680")
        self.minsize(600, 480)
        self.resizable(True, True)
        self.configure(fg_color=PANEL)
        self.lift()
        self.focus_force()

        ctk.CTkLabel(self, text="Cohort Trends", font=FONT_BTN_PRIMARY,
                     text_color=TEXT, anchor="w").pack(fill="x", padx=16, pady=(14, 2))
        ctk.CTkLabel(
            self, text="Heart rate, SDNN, and RMSSD across every saved "
                      "recording in the registry, ordered by save time and "
                      "coloured by Experiment.",
            font=FONT_SMALL, text_color=MUTED, anchor="w"
        ).pack(fill="x", padx=16, pady=(0, 10))

        usable = [r for r in rows if r.get("saved_at")]
        if not usable:
            ctk.CTkLabel(
                self, text="No cohort data yet — save a session for at "
                          "least one recording to start building trends.",
                font=FONT_SMALL, text_color=MUTED, wraplength=600,
                justify="left").pack(padx=16, pady=40)
            return

        plot_card = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=6)
        plot_card.pack(fill="both", expand=True, padx=16, pady=(0, 16))

        fig = Figure(figsize=(7.6, 6.4), dpi=96, facecolor=PLOT["bg"], tight_layout=True)
        canvas = FigureCanvasTkAgg(fig, master=plot_card)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

        self._draw(fig, usable)
        canvas.draw()

    def _draw(self, fig: Figure, rows: "list[dict]") -> None:
        fig.patch.set_facecolor(PLOT["bg"])

        def _parse(ts: str):
            try:
                return datetime.fromisoformat(ts)
            except Exception:
                return None

        parsed = [(r, _parse(r.get("saved_at", ""))) for r in rows]
        parsed = [(r, dt) for r, dt in parsed if dt is not None]
        parsed.sort(key=lambda item: item[1])

        groups: "dict[str, list[tuple[dict, Any]]]" = {}
        for r, dt in parsed:
            key = (r.get("project_name") or "").strip() or "Ungrouped"
            groups.setdefault(key, []).append((r, dt))
        names = sorted(k for k in groups if k != "Ungrouped")
        colors = {name: self._PALETTE[i % len(self._PALETTE)]
                  for i, name in enumerate(names)}
        colors["Ungrouped"] = MUTED

        specs = [
            ("hr_mean", "Heart rate (bpm)", "HR"),
            ("sdnn",    "SDNN (ms)",        "SDNN"),
            ("rmssd",   "RMSSD (ms)",       "RMSSD"),
        ]
        axes = fig.subplots(3, 1, sharex=True)
        for ax, (key, ylabel, short) in zip(axes, specs):
            n_present = 0
            for name, items in groups.items():
                pts = [(dt, r[key]) for r, dt in items if r.get(key) is not None]
                n_present += len(pts)
                if not pts:
                    continue
                xs, ys = zip(*pts)
                col = colors[name]
                if len(pts) > 1:
                    ax.plot(xs, ys, "-", color=col, alpha=0.5, lw=1.2, zorder=2)
                ax.scatter(xs, ys, color=col, s=28, zorder=3, label=name,
                          edgecolors=PLOT["bg"], linewidths=0.6)
            # Most existing registry rows predate SDNN/RMSSD being saved at
            # all -- say so, instead of leaving a sparse plot that reads as
            # a bug rather than old data waiting to be backfilled.
            n_missing = len(rows) - n_present
            if n_missing:
                ax.text(0.99, 0.05,
                        f"{short} missing for {n_missing} of {len(rows)} "
                        "recordings — save session again to backfill",
                        transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=7, color=PLOT["muted"], style="italic")
            ax.set_facecolor(PLOT["axes"])
            ax.set_ylabel(ylabel, color=PLOT["muted"], fontsize=9)
            ax.tick_params(colors=PLOT["muted"], labelsize=8)
            for sp in ax.spines.values():
                sp.set_color(PLOT["border"])
            ax.grid(True, color=PLOT["grid"], lw=0.5, alpha=0.6)

        # One shared legend on the top subplot -- the colour mapping is
        # identical across all three, repeating it three times would just
        # be noise. Anchored above the axes (not "upper left" inside it) so
        # it never overprints the earliest data points.
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            by_label = dict(zip(labels, handles))
            axes[0].legend(by_label.values(), by_label.keys(),
                          framealpha=0, loc="lower left",
                          bbox_to_anchor=(0.0, 1.02, 1.0, 0.08), mode="expand",
                          fontsize=7, ncol=min(4, len(by_label)))

        axes[-1].set_xlabel("Saved at", color=PLOT["muted"], fontsize=9)
        fig.autofmt_xdate(rotation=25)


class CalibrationDialog(ctk.CTkToplevel):
    """Cohort calibration of the CSI / CPI gains ks / kp (Time course >
    Autonomic > Calibrate ks/kp...), after Candia-Rivera et al.,
    J Physiol 2025.

    Reads the event-locked rows saved to the calibration registry (label and
    project filters, one method / window configuration at a time), and
    shows, per event or per subject mean: the paired Wilcoxon Z(k) of CSI
    (from ΔD and ΔSD2) and of CPI (from ΔD and ΔSD1) for k = 1..20 with
    the knee marked, the counts, and the pre vs post tests of CSI and CPI
    at the CURRENT gains (Bonferroni over the two indices). The label
    filter opens on the label with the most events (one condition
    contrast, as the paper's rest vs dobutamine); "All labels" pools them
    and says so. "Apply" writes the knees into the Autonomic view's
    entries -- after a confirmation when a knee sits on a reversed Z(k)
    stretch or labels are pooled -- and nothing is recomputed until
    Compute is pressed there; the tests at gains chosen on these events
    are then marked in-sample. All statistics are pure helpers in
    ecg.ui.event_locked_view; this window only reads its widgets and
    draws. Non-modal, so the main window stays usable.
    """

    ALL = "All labels"

    def __init__(self, parent, ks: float, kp: float,
                 config: "Optional[tuple]" = None, project: str = "",
                 on_apply: "Optional[Callable[[float, float], None]]" = None) -> None:
        super().__init__(parent)
        self.title("Calibrate ks / kp — calibration registry")
        self.geometry("1080x860")
        self.minsize(820, 620)
        self.resizable(True, True)
        self.configure(fg_color=PANEL)
        self.lift()
        self.focus_force()
        self._app = parent
        self._ks, self._kp = float(ks), float(kp)
        self._on_apply = on_apply
        self._want_config = (config_of(config[0], config[1])
                             if config is not None else None)
        self._rows: "list[dict]" = []
        self._frame = registry_frame([])
        self._configs: "dict[str, tuple]" = {}
        self._cal = None
        self._apply_values: "tuple[float, float]" = (self._ks, self._kp)
        self._build(project)
        self._reload()

    # ── UI ───────────────────────────────────────────────────────────────

    def _build(self, project: str) -> None:
        ctk.CTkLabel(self, text="Calibrate ks / kp on the calibration registry",
                     font=FONT_BTN_PRIMARY, text_color=TEXT, anchor="w"
                     ).pack(fill="x", padx=16, pady=(14, 2))
        ctk.CTkLabel(
            self, text=CALIBRATION_RULE_NOTE + "  " + PSEUDO_REPLICATION_NOTE,
            font=FONT_SMALL, text_color=MUTED, anchor="w", justify="left",
            wraplength=1020).pack(fill="x", padx=16, pady=(0, 8))

        # ── Filters ──
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=16, pady=(0, 4))
        ctk.CTkLabel(bar, text="Label:", font=FONT_SMALL, text_color=MUTED).pack(side="left")
        self._cb_label = ctk.CTkComboBox(
            bar,
            width=180,
            state="readonly",
            values=[self.ALL] + list_event_labels(),
            command=lambda _v: self._reload(),
            **combo_style(),
        )
        self._cb_label.set(self._default_label(project))
        self._cb_label.pack(side="left", padx=(6, 14))
        ctk.CTkLabel(bar, text="Project:", font=FONT_SMALL, text_color=MUTED).pack(side="left")
        self._ent_project = ctk.CTkEntry(
            bar,
            width=160,
            placeholder_text="(all projects)",
            **input_style(),
        )
        if project:
            self._ent_project.insert(0, project)
        self._ent_project.pack(side="left", padx=(6, 4))
        self._ent_project.bind("<Return>", lambda _e: self._reload())
        ctk.CTkButton(
            bar,
            text="↻ Load",
            width=70,
            command=self._reload,
            **button_style("secondary"),
        ).pack(side="left", padx=(0, 14))
        ctk.CTkLabel(bar, text="Configuration:", font=FONT_SMALL,
                     text_color=MUTED).pack(side="left")
        self._cb_config = ctk.CTkComboBox(
            bar,
            width=230,
            state="readonly",
            values=["—"],
            command=lambda _v: self._recompute(),
            **combo_style(),
        )
        self._cb_config.pack(side="left", padx=(6, 0))

        agg = ctk.CTkFrame(self, fg_color="transparent")
        agg.pack(fill="x", padx=16, pady=(2, 4))
        ctk.CTkLabel(agg, text="Aggregation:", font=FONT_SMALL,
                     text_color=MUTED).pack(side="left")
        self._agg_var = tk.StringVar(value=DEFAULT_AGGREGATION)
        for key, label in AGGREGATIONS.items():
            ctk.CTkRadioButton(agg, text=label, value=key, variable=self._agg_var,
                               font=FONT_SMALL, command=self._recompute
                               ).pack(side="left", padx=(10, 0))
        self._lbl_counts = ctk.CTkLabel(agg, text="", font=FONT_SMALL,
                                        text_color=TEXT, anchor="e")
        self._lbl_counts.pack(side="right")
        # Valid events per label of the project (the label filter's choices).
        self._lbl_labels = ctk.CTkLabel(self, text="", font=FONT_HINT,
                                        text_color=MUTED, anchor="w", justify="left",
                                        wraplength=1020)
        self._lbl_labels.pack(fill="x", padx=16, pady=(0, 2))

        # ── Bottom bar (packed before the flexible middle, so it always shows) ──
        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.pack(side="bottom", fill="x", padx=16, pady=(4, 14))
        self._btn_apply = ctk.CTkButton(
            bottom,
            text="Apply",
            command=self._apply,
            **button_style("primary"),
        )
        self._btn_apply.pack(side="left")
        ctk.CTkButton(
            bottom,
            text="Copy results",
            command=self._copy,
            **button_style("secondary"),
        ).pack(side="left", padx=(8, 0))
        ctk.CTkButton(
            bottom,
            text="Calibration data CSV…",
            command=self._export,
            **button_style("secondary"),
        ).pack(side="left", padx=(8, 0))
        ctk.CTkButton(
            bottom,
            text="Close",
            command=self.destroy,
            width=90,
            **button_style("secondary"),
        ).pack(side="right")
        # Copy / export feedback (the Apply note below stays visible).
        self._lbl_status = ctk.CTkLabel(bottom, text="", font=FONT_HINT,
                                        text_color=GREEN, anchor="w")
        self._lbl_status.pack(side="left", padx=(12, 0))
        self._lbl_apply = ctk.CTkLabel(
            self, text=("Apply writes the knee values into the Autonomic view's ks / kp "
                        "entries; it does not recompute anything until you press "
                        "Compute there (and then Compute event-locked)."),
            font=FONT_HINT, text_color=MUTED, anchor="w", justify="left", wraplength=1020)
        self._lbl_apply.pack(side="bottom", fill="x", padx=16)

        # ── Z(k) plot + results ──
        plot_card = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=6)
        plot_card.pack(fill="both", expand=True, padx=16, pady=(4, 4))
        self._fig = Figure(figsize=(9.6, 3.6), dpi=96, facecolor=PLOT["bg"],
                           layout="constrained")
        self._canvas = FigureCanvasTkAgg(self._fig, master=plot_card)
        self._canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)
        self._txt = ctk.CTkTextbox(self, font=FONT_MONO, fg_color=CARD, text_color=TEXT,
                                   border_width=0, height=250, wrap="none")
        self._txt.pack(fill="x", padx=16, pady=(0, 4))

    # ── data ─────────────────────────────────────────────────────────────

    def _filters(self) -> "tuple[Optional[str], Optional[str]]":
        lab = self._cb_label.get()
        proj = self._ent_project.get().strip()
        return (None if lab == self.ALL else lab), (proj or None)

    def _reload(self) -> None:
        """Read the registry with the label / project filters, list its
        configurations, then recompute."""
        label, project = self._filters()
        self._rows = list_event_rows(label=label, project_name=project, valid_only=True)
        self._frame = registry_frame(self._rows)
        counts = self._label_counts(project)
        self._lbl_labels.configure(
            text=("Valid events per label: "
                  + ", ".join(f"{lab} ({n})" for lab, n in counts.items())
                  + ("   ⚠ “All labels” pools different condition contrasts — the "
                     "paper calibrated on one (rest vs dobutamine)."
                     if label is None and len(counts) > 1 else ""))
            if counts else "",
            text_color=ORANGE if (label is None and len(counts) > 1) else MUTED)
        opts = config_options(self._frame)
        # Read the chosen config tuple from the *old* name map: the names
        # embed the event count, which changes with the filters, so looking
        # the old name up in the new map would lose the user's choice.
        current = self._configs.get(self._cb_config.get())
        self._configs = {f"{config_label(cfg)}   ({n} events)": cfg for cfg, n in opts}
        names = list(self._configs) or ["—"]
        pick = next((n for n, c in self._configs.items() if c == current), None)
        if pick is None and self._want_config is not None:
            pick = next((n for n, c in self._configs.items() if c == self._want_config), None)
        self._cb_config.configure(values=names)
        self._cb_config.set(pick or names[0])
        try:                                    # labels saved since the dialog opened
            self._cb_label.configure(values=[self.ALL] + list_event_labels())
        except Exception as exc:
            log.debug("CalibrationDialog: label list: %s", exc)
        self._recompute()

    def _recompute(self) -> None:
        cfg = self._configs.get(self._cb_config.get())
        agg = self._agg_var.get()
        try:
            cal = cohort_calibration(self._frame, self._ks, self._kp,
                                     aggregation=agg, config=cfg)
        except Exception as exc:
            log.exception("CalibrationDialog: calibration failed")
            self._set_text(f"  Calibration failed: {exc}")
            return
        self._cal = cal
        c = cal.counts
        self._lbl_counts.configure(
            text=(f"n events = {c['n_events']}  ·  n subjects = {c['n_subjects']}  ·  "
                  f"n recordings = {c['n_recordings']}"),
            text_color=TEXT if c["n_events"] else ORANGE)
        self._fig.clear()
        self._fig.patch.set_facecolor(PLOT["bg"])
        draw_calibration(self._fig, cal)
        self._canvas.draw_idle()
        if not self._rows:
            label, project = self._filters()
            filt = " matching the filters" if (label or project) else ""
            self._set_text(
                f"  No valid event-locked row in the calibration registry{filt}.\n\n"
                "  For each recording: Time course > Autonomic > Compute, then below it "
                "Compute event-locked, then Save for calibration (with the "
                "Subject ID and Project set in the Recording sheet: click the file name in the header).")
        else:
            self._set_text(calibration_text(cal))
        ks, kp, text, enabled = apply_plan(cal)
        self._apply_values = (ks, kp)
        self._btn_apply.configure(text=text, state="normal" if enabled else "disabled")

    def _set_text(self, text: str) -> None:
        self._txt.configure(state="normal")
        self._txt.delete("1.0", "end")
        self._txt.insert("1.0", text)
        self._txt.configure(state="disabled")

    # ── actions ──────────────────────────────────────────────────────────

    @staticmethod
    def _label_counts(project: "Optional[str]") -> "dict[str, int]":
        """Valid registry events per label (of *project*, None = all), most
        first."""
        from ecg.ui.event_locked_view import label_counts
        try:
            return label_counts(registry_frame(
                list_event_rows(project_name=project or None, valid_only=True)))
        except Exception as exc:
            log.debug("CalibrationDialog: label counts: %s", exc)
            return {}

    def _default_label(self, project: str) -> str:
        """The label with the most valid events (one contrast), else All."""
        lab = default_calibration_label(self._label_counts(project.strip() or None))
        return lab if lab is not None else self.ALL

    def _apply(self) -> None:
        if self._cal is not None:
            caveats = apply_caveats(self._cal)
            if caveats and not messagebox.askyesno(
                    "Apply these gains?",
                    "\n\n".join(caveats)
                    + "\n\nWrite them into the Autonomic view anyway?",
                    icon="warning", parent=self):
                return
        ks, kp = self._apply_values
        if self._on_apply is not None:
            self._on_apply(ks, kp)
        self._ks, self._kp = float(ks), float(kp)
        self._recompute()
        ins = in_sample(self._cal) if self._cal is not None else {}
        self._lbl_apply.configure(
            text=(f"✓ ks = {ks:g}, kp = {kp:g} written to the Autonomic view — not "
                  "applied yet: press Compute there to recompute CSI / CPI. The "
                  "tests below are now at these gains"
                  + (" — IN-SAMPLE (chosen on these same events, so their p-values "
                     "are optimistic): select another project or label to test them."
                     if any(ins.values()) else ".")),
            text_color=ORANGE if any(ins.values()) else GREEN)

    def _copy(self) -> None:
        if self._cal is None:
            return
        df = tests_frame(self._cal)
        tsv = self._app._df_to_tsv(df) if hasattr(self._app, "_df_to_tsv") else df.to_csv(sep="\t", index=False)
        knees = "\t".join(f"knee_{k}\t{v:g}" for k, v in self._cal.knees.items())
        self.clipboard_clear()
        self.clipboard_append(tsv + "\n" + knees)
        self._lbl_status.configure(text="Results copied as TSV — paste into Excel ✓")

    def _export(self) -> None:
        cfg = self._configs.get(self._cb_config.get())
        rows = [r for r in self._rows if cfg is None or row_config(r) == cfg]
        if not rows:
            messagebox.showinfo("Nothing to export", "No registry row matches the filters.",
                                parent=self)
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = filedialog.asksaveasfilename(
            parent=self, defaultextension=".csv",
            initialfile=f"event_locked_cohort_{ts}.csv",
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")],
            title="Export the cohort's event-locked rows as CSV")
        if not path:
            return
        try:
            n = export_event_rows_csv(path, rows)
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc), parent=self)
            return
        self._lbl_status.configure(text=f"Exported {n} row(s) → {Path(path).name} ✓")

