# -*- coding: utf-8 -*-
"""
ecg.ui.tab_detection
--------------------
ECGApp Signal & Detection tab construction, with the signal-quality panel.
Mixin of ECGApp (see ecg/ui/app.py).
"""
from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any
import customtkinter as ctk  # type: ignore[import-untyped]
import tkinter as tk
from ecg.ui.theme import (
    BG, TEXT, MUTED, LIGHT, PLOT, ORANGE, GREEN, RED, SPACE_XS, SPACE_S, SPACE_M, SPACE_L,
    FONT_LABEL, FONT_SMALL, FONT_HINT, FONT_CARD_TITLE,
    FONT_KPI_LABEL, FONT_SUBSECTION,
)
from ecg.ui.theme import (
    THEME, card_style, cell_style, HAIRLINE, FONT_SECTION_HDR, FONT_SCORE, FONT_BODY, FONT_KPI_VALUE, PAGE_PAD_X,
    PAGE_PAD_Y, PAGE_GAP, CARD_PAD,
)
from ecg.ui.theme import input_style
from ecg.ui.theme import BTN_H, button_style, disabled_style, toggle_style
from ecg.core.detection import detect_rr_artifacts
from ecg.core.models import MouseECG
from ecg.core.quality import quality_word
from ecg.ui.ctk_compat import label_room
from ecg.ui.mac_input import keys
from ecg.ui.plots import CanvasSlot
from ecg.ui.tab_keys import TAB_DETECTION
from ecg.ui import ml_examples

# Mixin of ECGApp: `self: ECGApp` shows pyright the whole app surface, so a
# typo in self.xxx is reported. It is deliberately not a supertype of this
# class, which is the one check switched off here.
# pyright: reportGeneralTypeIssues=false
if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

QUALITY_PANEL_W = 320
# Below this the quality plots' ticks and labels overlap.
QUALITY_PLOT_MIN_H = 70


log = logging.getLogger("ecg")



def _wrap_beside(value, note) -> None:
    """Wrap *note* to the width its row leaves beside *value* (read once the
    layout is settled: the row's first sizes are not its last)."""
    def _apply() -> None:
        try:
            room = note.master.winfo_width() - value.winfo_width() - 6 - 4
            if room > 40 and note.cget("wraplength") != room:
                note.configure(wraplength=room)
        except (tk.TclError, ValueError) as exc:
            log.debug("note wrap: %s", exc)
    try:
        note.after_idle(_apply)
    except tk.TclError as exc:
        log.debug("note wrap: %s", exc)

class TabDetectionMixin:
    """ECGApp Signal & Detection tab construction."""

    _artifact_count_seen: Any = None     # ((id, n peaks), n candidates)
    _artifact_count_busy = False

    def _build_tab_detection(self: ECGApp) -> None:
        t = self.tabs.tab(TAB_DETECTION)

        # Layout (top → bottom, all pack):
        #   detection bar (method, threshold, Min / Max RR, chips) -- see
        #                 app_detection_bar.py; on this tab only
        #   nav bar     (fill=x, no expand) — time navigation controls
        #   thin separator
        #   detail toolbar (fill=x, no expand)
        #   detail plot + RR strip, signal-quality panel on their right

        # The mockup's page: cards on the grey, the detection card on top,
        # then the signal card and the Signal quality card side by side.
        page = ctk.CTkFrame(t, fg_color="transparent")
        page.pack(side="top", fill="both", expand=True, padx=PAGE_PAD_X,
                  pady=(PAGE_PAD_Y, PAGE_PAD_Y))
        self._build_detection_bar(page)
        body = ctk.CTkFrame(page, fg_color="transparent")
        body.pack(side="top", fill="both", expand=True)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)
        sig_card = ctk.CTkFrame(body, **card_style())
        sig_card.grid(row=0, column=0, sticky="nsew", padx=(0, PAGE_GAP))
        t = ctk.CTkFrame(sig_card, fg_color="transparent")
        t.pack(fill="both", expand=True, padx=SPACE_L, pady=SPACE_L)

        # ── Navigation bar ────────────────────────────────────────────────
        # Transport | Position & Zoom | Readout (docked right).
        nav = ctk.CTkFrame(t, fg_color="transparent", corner_radius=0,
                           height=button_style()["height"])
        nav.pack(side="top", fill="x")
        nav.pack_propagate(False)

        # ── Transport chip: jump/step controls ──────────────────────────
        transport_chip = self._toolbar_chip(nav)
        transport_chip.pack(side="left", padx=(0, SPACE_S))

        btn_nav_reset = ctk.CTkButton(
            transport_chip,
            text="⏮",
            width=36,
            command=self._nav_reset,
            **button_style("secondary"),
        )
        btn_nav_reset.pack(side="left", padx=(SPACE_S, SPACE_XS))
        self._bind_hover_tip(btn_nav_reset, "Jump to start")

        btn_nav_big_back = ctk.CTkButton(
            transport_chip,
            text="◀◀",
            width=44,
            command=lambda: self._navigate_big(-1),
            **button_style("secondary"),
        )
        btn_nav_big_back.pack(side="left", padx=(0, SPACE_S))
        self._bind_hover_tip(btn_nav_big_back, "Big step back")

        btn_nav_back = ctk.CTkButton(
            transport_chip,
            text="◀",
            width=36,
            command=lambda: self._navigate(-1),
            **button_style("secondary"),
        )
        btn_nav_back.pack(side="left", padx=(0, SPACE_M))
        self._bind_hover_tip(btn_nav_back, "Step back")

        btn_nav_fwd = ctk.CTkButton(
            transport_chip,
            text="▶",
            width=36,
            command=lambda: self._navigate(+1),
            **button_style("secondary"),
        )
        btn_nav_fwd.pack(side="left", padx=(0, SPACE_S))
        self._bind_hover_tip(btn_nav_fwd, "Step forward")

        btn_nav_big_fwd = ctk.CTkButton(
            transport_chip,
            text="▶▶",
            width=44,
            command=lambda: self._navigate_big(+1),
            **button_style("secondary"),
        )
        btn_nav_big_fwd.pack(side="left", padx=(0, SPACE_XS))
        self._bind_hover_tip(btn_nav_big_fwd, "Big step forward")

        btn_nav_end = ctk.CTkButton(
            transport_chip,
            text="⏭",
            width=36,
            command=self._nav_end,
            **button_style("secondary"),
        )
        btn_nav_end.pack(side="left", padx=(0, SPACE_S))
        self._bind_hover_tip(btn_nav_end, "Jump to end")

        # ── Position & Zoom chip: current position + window size ────────
        pos_chip = self._toolbar_chip(nav)
        pos_chip.pack(side="left", padx=(0, SPACE_S))

        lbl_nav_pos = ctk.CTkLabel(pos_chip, text="t =", font=FONT_SMALL,
                     text_color=MUTED)
        lbl_nav_pos.pack(side="left", padx=(SPACE_S, SPACE_XS))
        self.ent_nav_pos = ctk.CTkEntry(pos_chip, width=72, placeholder_text="0.000", **input_style())
        self.ent_nav_pos.pack(side="left", padx=(0, SPACE_XS))  # type: ignore[union-attr]
        ctk.CTkLabel(pos_chip, text="s", font=FONT_SMALL,
                     text_color=MUTED).pack(side="left")
        _pos_tip = "Visible window start time — type a value and press Go (or Enter) to jump there"
        self._bind_hover_tip(lbl_nav_pos, _pos_tip)
        self._bind_hover_tip(self.ent_nav_pos, _pos_tip)
        ctk.CTkButton(
            pos_chip,
            text="Go",
            width=48,
            command=self._nav_goto,
            **button_style("primary"),
        ).pack(side="left", padx=(SPACE_S, SPACE_L))
        # Bind Enter key on the position field
        self.ent_nav_pos.bind("<Return>", lambda _e: self._nav_goto())  # type: ignore[union-attr]

        ctk.CTkLabel(pos_chip, text="Window:", font=FONT_SMALL,
                     text_color=MUTED).pack(side="left", padx=(0, SPACE_S))
        self.ent_window = ctk.CTkEntry(pos_chip, width=48, **input_style())
        self.ent_window.insert(0, "2")
        self.ent_window.pack(side="left", padx=(0, SPACE_XS))
        self._bind_hover_tip(self.ent_window, "Visible window duration (s)")
        # Redraw on Enter/blur, matching ent_nav_pos's <Return> binding above --
        # otherwise a typed window size only takes effect once the user also
        # clicks Go or an arrow button.
        self.ent_window.bind("<Return>", lambda _e: self._draw_detail())
        self.ent_window.bind("<FocusOut>", lambda _e: self._draw_detail())
        ctk.CTkLabel(pos_chip, text="s", font=FONT_SMALL,
                     text_color=MUTED).pack(side="left", padx=(0, SPACE_S))

        # ── Spike stepper chip: walk the HRV tab's flagged-beat list ────
        # Previously the only way to work through several suspicious beats
        # was to right-click each one on the Rhythm & HRV tachogram; this
        # walks the same app.ui.rr_spike_times list (populated by
        # PlotController.plot_rr()) without leaving the Detection tab.
        spike_chip = self._toolbar_chip(nav)
        spike_chip.pack(side="left", padx=(0, SPACE_S))
        ctk.CTkLabel(spike_chip, text="Spike:", font=FONT_SMALL,
                     text_color=MUTED).pack(side="left", padx=(SPACE_S, SPACE_XS))
        btn_spike_prev = ctk.CTkButton(
            spike_chip,
            text="◀",
            width=28,
            command=lambda: self._step_spike(-1),
            **button_style("secondary"),
        )
        btn_spike_prev.pack(side="left", padx=(0, SPACE_XS))
        self._bind_hover_tip(btn_spike_prev, "Previous suspicious beat")
        btn_spike_next = ctk.CTkButton(
            spike_chip,
            text="▶",
            width=28,
            command=lambda: self._step_spike(+1),
            **button_style("secondary"),
        )
        btn_spike_next.pack(side="left", padx=(0, SPACE_S))
        self._bind_hover_tip(btn_spike_next, "Next suspicious beat")

        # ── Readout chip: duration, docked to the bar's right edge ──────
        readout_chip = self._toolbar_chip(nav)
        readout_chip.pack(side="right", padx=(SPACE_S, 0))
        self.lbl_sig_duration = ctk.CTkLabel(
            readout_chip, text="", font=FONT_SMALL, text_color=MUTED, anchor="w")
        self.lbl_sig_duration.pack(side="left", padx=SPACE_S)  # type: ignore[union-attr]

        # Separator
        tk.Frame(t, height=1, bg=HAIRLINE).pack(side="top", fill="x", pady=SPACE_M)

        # Detail toolbar (fixed height)
        hdr = ctk.CTkFrame(t, fg_color="transparent", height=button_style()["height"])
        hdr.pack(side="top", fill="x", pady=(0, SPACE_M))
        hdr.pack_propagate(False)

        ctk.CTkLabel(hdr, text="ECG SIGNAL", font=FONT_SECTION_HDR,
                     text_color=MUTED).pack(side="left", anchor="w", padx=(0, SPACE_L))

        # ── Edit tools chip ───────────────────────────────────────────────
        edit_chip = self._toolbar_chip(hdr)
        edit_chip.pack(side="left", padx=(0, SPACE_S))
        self.btn_edit_mode = ctk.CTkButton(
            edit_chip,
            text="Edit Peaks",
            width=96,
            command=self._toggle_edit_mode,
            **button_style("secondary"),
        )
        self.btn_edit_mode.pack(side="left", padx=(0, SPACE_M))
        self.lbl_edit_hint = ctk.CTkLabel(
            edit_chip,
            text=keys("L-click: exclude/restore   R-click: add   Ctrl+Z: undo"),
            font=FONT_HINT, text_color=ORANGE,
        )
        # Undo/Redo used to be duplicated here (and again on the Abnormal
        # Events tab) alongside the toolbar's own pair -- three widgets for
        # one shared edit_undo/edit_redo stack. The toolbar pair (always
        # visible, works from any tab) is now the only one.
        self.btn_clear_excl = ctk.CTkButton(
            edit_chip,
            text="Clear Edits",
            width=100,
            command=self._clear_manual_exclusions,
            # Quiet and red, apart from Edit Peaks: it drops every manual edit.
            **button_style("link", text_color=RED),
        )
        self.btn_clear_excl.pack(side="left", padx=(SPACE_S, SPACE_M))

        # ── Free Placement chip (bypass proximity guard) ──────────────────
        fp_chip = self._toolbar_chip(hdr)
        fp_chip.pack(side="left", padx=(0, SPACE_S))
        self.btn_free_placement = ctk.CTkButton(
            fp_chip,
            text="Free Placement",
            width=118,
            command=self._toggle_free_placement,
            **button_style("secondary"),
        )
        self.btn_free_placement.pack(side="left", padx=(0, SPACE_M))
        _h = button_style()["height"]
        _fp_tip = ctk.CTkButton(fp_chip, text="?", width=_h, command=lambda: None,
                                **button_style("secondary", font=FONT_CARD_TITLE,
                                               corner_radius=_h // 2))
        _fp_tip.pack(side="left", padx=(0, SPACE_M))
        self._bind_hover_tip(
            _fp_tip,
            "Free Placement: right-click adds a peak at the exact clicked position — "
            "no snapping, no proximity guard, works even on top of existing peaks.")
        self.btn_mark_noise = ctk.CTkButton(
            fp_chip,
            text="Mark Noise",
            width=104,
            command=self._toggle_noise_mode,
            **button_style("secondary"),
        )
        self.btn_mark_noise.pack(side="left", padx=(0, SPACE_M))
        self._bind_hover_tip(
            self.btn_mark_noise,
            "Mark Noise (Edit mode): drag on the trace over a stretch too noisy to "
            "trust; its RR intervals are left out of HR and HRV, so it is not read as a "
            "heart-rate decrease. Right-click a noisy region to remove it. All of them: "
            "the Noise chip above.")

        # Annotations and noisy regions: chips of the detection bar above.

        # ── RR/HR/Quality strip toggle ───────────────────────────────────────
        rrhr_chip = self._toolbar_chip(hdr)
        rrhr_chip.pack(side="left")
        _rrhr_on = self.ui.rrhr_strip_visible
        self.btn_toggle_rrhr = ctk.CTkButton(
            rrhr_chip,
            text="RR/HR/Quality",
            width=118,
            command=self._toggle_rrhr_strip,
            **{**button_style("secondary"), **toggle_style(_rrhr_on)},
        )
        self.btn_toggle_rrhr.pack(side="left")  # type: ignore[union-attr]

        # Full-recording scrubber strip, directly above the detail plot
        # (Audacity/Premiere-style position indicator). Fixed height
        # (pack_propagate(False), mirroring nav/hdr) rather than fill=both.
        # The RR of the whole recording + draggable viewport cursor (see draw_overview()).
        ov_frame = tk.Frame(t, bg=PLOT["bg"], bd=0, highlightthickness=1,
                            highlightbackground=HAIRLINE, height=72)
        ov_frame.pack(side="top", fill="x", pady=(0, SPACE_M))
        ov_frame.pack_propagate(False)
        self._slots["overview"] = CanvasSlot(ov_frame, 14, 0.5, toolbar=False)
        self._slots["overview"].canvas.mpl_connect(
            "button_press_event", self._on_overview_click)
        self._slots["overview"].canvas.mpl_connect(
            "motion_notify_event", self._on_overview_motion)
        self._slots["overview"].canvas.mpl_connect(
            "button_release_event", self._on_overview_release)
        # The matplotlib canvas covers ov_frame entirely, so the hover-tip
        # must bind to its Tk widget directly -- Enter/Leave don't bubble
        # from a covering child to an ancestor frame in Tkinter.
        self._bind_hover_tip(
            self._slots["overview"].canvas.get_tk_widget(),
            "Wheel: zoom · drag strip: scrub")

        # Plot area — detail trace (~70%) + synced RR/HR strip (~30%),
        # grid-managed so both share the remaining space proportionally
        # (same grid_rowconfigure(weight=N) idiom already used by
        # _build_hrv_view_rr's RR-tachogram/stats split).
        self.plot_area = ctk.CTkFrame(t, fg_color="transparent")
        self.plot_area.pack(side="top", fill="both", expand=True)
        self.plot_area.grid_rowconfigure(0, weight=7)
        self.plot_area.grid_rowconfigure(1, weight=3 if self.ui.rrhr_strip_visible else 0)
        self.plot_area.grid_columnconfigure(0, weight=1)
        self._build_quality_panel(body)

        det_frame = tk.Frame(self.plot_area, bg=PLOT["bg"], bd=0, highlightthickness=1,
                             highlightbackground=HAIRLINE)
        det_frame.grid(row=0, column=0, sticky="nsew", pady=(0, SPACE_S))
        self._slots["detail"] = CanvasSlot(det_frame, 12, 6.5, toolbar=True)

        self._slots["detail"].canvas.mpl_connect(
            "scroll_event", self._on_detail_scroll)
        self._slots["detail"].canvas.mpl_connect(
            "button_press_event", self._on_detail_click)
        self._hover_motion_cid = self._slots["detail"].canvas.mpl_connect(
            "motion_notify_event", self._on_detail_motion)
        self._slots["detail"].canvas.mpl_connect(
            "button_release_event", self._on_detail_release)

        # RR/HR strip — synced to the same nav window as the detail plot,
        # via ECGApp._draw_detail()'s fan-out (see draw_detail_rrhr()).
        # Show/hide is toggled by btn_toggle_rrhr in the hdr toolbar above.
        self.subplot_frame = tk.Frame(self.plot_area, bg=PLOT["bg"], bd=0, highlightthickness=1,
                                      highlightbackground=HAIRLINE)
        self.subplot_frame.grid(row=1, column=0, sticky="nsew")
        if not self.ui.rrhr_strip_visible:
            self.subplot_frame.grid_remove()
        self._slots["detail_rrhr"] = CanvasSlot(self.subplot_frame, 12, 2.8, toolbar=False)
        # SG options (Filters popover) follow the Method combobox's default;
        # they exist only now.
        self._on_det_method_change(self.cb_det_method.get())

    def _build_quality_panel(self: ECGApp, parent) -> None:
        """Quality belongs next to the signal it judges. Values come from
        plot_quality_panel() once core results exist; the score and the
        detector agreement from _refresh_quality_live()."""
        # Its width follows the font size, so its labels fit at any scale.
        panel_w = int(QUALITY_PANEL_W * THEME.font_scale)
        panel = ctk.CTkFrame(parent, width=panel_w, **card_style())
        panel.grid(row=0, column=1, sticky="ns")
        panel.pack_propagate(False)

        # On a Mac the labels bring part of the margins around them.
        room = label_room()
        # The mockup's card: title, the score in 40 px, then grey stat cells
        # two by two (11 px label, 18 px value), 16 px inside the card.
        ctk.CTkLabel(panel, text="SIGNAL QUALITY", font=FONT_SECTION_HDR, text_color=MUTED,
                     anchor="w", height=16).pack(fill="x", padx=CARD_PAD,
                                                 pady=(CARD_PAD - 4 - room, 0))

        score_row = ctk.CTkFrame(panel, fg_color="transparent")
        score_row.pack(fill="x", padx=CARD_PAD)
        self._quality_vals = {}
        self._quality_vals["sq_score"] = ctk.CTkLabel(
            score_row, text="—", font=FONT_SCORE, text_color=TEXT, anchor="w", height=48)
        self._quality_vals["sq_score"].pack(side="left")
        self.lbl_quality_word = ctk.CTkLabel(
            score_row, text="", font=FONT_BODY, text_color=MUTED, anchor="w")
        self.lbl_quality_word.pack(side="left", padx=(SPACE_M, 0), pady=(SPACE_M, 0))

        grid = ctk.CTkFrame(panel, fg_color="transparent")
        grid.pack(fill="x", padx=CARD_PAD, pady=(0, SPACE_S - room))
        grid.grid_columnconfigure((0, 1), weight=1, uniform="q")
        cell_w = (panel_w - 2 * CARD_PAD - 10) // 2 - 20
        for i, (key, label) in enumerate((
                ("sq_corr", "Template correlation"),
                ("sq_noisy_time", "Time below 0.90"),
                ("sq_badbeats", "Beats below 0.90"),
                ("sq_agree", "Detectors agree"))):
            cell = ctk.CTkFrame(grid, **cell_style())
            cell.grid(row=i // 2, column=i % 2, sticky="nsew",
                      padx=(0, 10) if i % 2 == 0 else 0, pady=(0, 10))
            ctk.CTkLabel(cell, text=label, font=FONT_KPI_LABEL, text_color=MUTED,
                         anchor="w", height=14).pack(anchor="w", padx=10, pady=(8 - room, 0))
            # The value stays one line; what it rests on (1/1636 beats) or
            # how to get it, small, beside it (no height more for the panel).
            vrow = ctk.CTkFrame(cell, fg_color="transparent")
            vrow.pack(anchor="w", fill="x", padx=10, pady=(2 - room, 8 - room))
            val = ctk.CTkLabel(vrow, text="—", font=FONT_KPI_VALUE, text_color=TEXT, anchor="w",
                               wraplength=cell_w, justify="left", height=22)
            val.pack(side="left")
            sub = ctk.CTkLabel(vrow, text="", font=FONT_HINT, text_color=MUTED, anchor="sw",
                               justify="left", height=22)
            sub.pack(side="left", padx=(6, 0))
            val.sub_label = sub
            # A note longer than the room beside the value ("run Check
            # agreement" in a narrow panel) wraps under itself, never cut.
            vrow.bind("<Configure>", lambda _e, v=val, s=sub: _wrap_beside(v, s), add="+")
            self._quality_vals[key] = val
        # The mockup has four cells; the auto-correction (also stated in the
        # context strip) is one line under them.
        row = ctk.CTkFrame(panel, fg_color="transparent")
        row.pack(fill="x", padx=CARD_PAD, pady=(0, SPACE_S - room))
        ctk.CTkLabel(row, text="Auto-corrected", font=FONT_KPI_LABEL, text_color=MUTED,
                     anchor="w", height=18).pack(side="left")
        self._quality_vals["sq_artifact"] = ctk.CTkLabel(
            row, text="—", font=FONT_LABEL, text_color=TEXT, anchor="w", height=18,
            wraplength=panel_w - 2 * CARD_PAD - 100, justify="left")
        self._quality_vals["sq_artifact"].pack(side="left", padx=(SPACE_M, 0))
        self._bind_hover_tip(
            self._quality_vals["sq_agree"],
            "Beats confirmed by at least one other detector, after Check detector "
            "agreement (below)")

        # The curve's title is packed before the rows at the bottom: pack
        # gives room in packing order, so it stays on screen (saying why the
        # curve is missing) when the open ML section leaves the plots none.
        time_head = ctk.CTkLabel(panel, text="Template correlation over time",
                                 font=FONT_KPI_LABEL, text_color=MUTED, anchor="w", height=14)
        time_head.pack(side="top", fill="x", padx=CARD_PAD)

        # Bottom next: the two plots share what is left.
        self._build_quality_actions(panel)

        plots = ctk.CTkFrame(panel, fg_color="transparent")
        plots.pack(side="top", fill="both", expand=True, padx=CARD_PAD - SPACE_XS)
        plots.grid_columnconfigure(0, weight=1)
        self._quality_plots = plots
        for row, (key, title) in enumerate((("quality_time", "Template correlation over time"),
                                            ("quality_hist", "Template correlation histogram"))):
            if row == 0:
                head = time_head
            else:
                head = ctk.CTkLabel(plots, text=title, font=FONT_KPI_LABEL, text_color=MUTED,
                                    anchor="w", height=14)
                head.grid(row=2 * row, column=0, sticky="ew", padx=SPACE_XS)
            plots.grid_rowconfigure(2 * row + 1, weight=1)
            box = tk.Frame(plots, bg=PLOT["bg"], bd=0, highlightthickness=1,
                           highlightbackground=HAIRLINE, height=60)
            box.grid(row=2 * row + 1, column=0, sticky="nsew", pady=(0, SPACE_XS))
            box.pack_propagate(False)
            self._slots[key] = CanvasSlot(box, 2.6, 1.0, toolbar=False)
            if row == 0:
                self._quality_time_rows = (head, box)
        # The histogram gives its room to the ML section when it is open
        # (_set_ml_expanded) and,
        # on a short window, to the curve over time (_fit_quality_plots).
        self._quality_hist_rows = (head, box)
        self._quality_hist_wanted = True
        # Open or closed as the UI state says (kept across a rebuild).
        self._set_ml_expanded(bool(getattr(getattr(self, "ui", None), "ml_section_open", False)),
                              remember=False)
        # The panel too: plots squeezed flat from the start never get a
        # <Configure> of their own (their size stays 1 px).
        for w in (plots, panel):
            w.bind("<Configure>", lambda _e: self._fit_quality_plots(), add="+")
        # Opening the ML section can leave the plots no room at all: pack then
        # unmaps them without a <Configure> (their height stays the old one),
        # and maps them back after it.
        for ev in ("<Unmap>", "<Map>"):
            plots.bind(ev, lambda _e: self._fit_quality_plots(), add="+")

    def _build_quality_actions(self: ECGApp, panel) -> None:
        """What acts on the peaks' quality, under the plots: artifact review,
        auto-correction, detector agreement, and the ML detector's training
        examples (always there, collapsed by default: _set_ml_expanded)."""
        wrap = int(QUALITY_PANEL_W * THEME.font_scale) - 2 * CARD_PAD
        actions = ctk.CTkFrame(panel, fg_color="transparent")
        # The ML section under it closes the card: its bottom margin is the
        # card's (CARD_PAD - 4 in all), so the collapsed header costs one row.
        actions.pack(side="bottom", fill="x", padx=CARD_PAD, pady=(0, SPACE_XS))
        self._quality_actions = actions
        # Review and agreement share one row: every row here is taken from the
        # correlation plot above on a 768-px screen.
        buttons = ctk.CTkFrame(actions, fg_color="transparent")
        buttons.pack(fill="x", pady=(SPACE_XS, 0))
        buttons.grid_columnconfigure((0, 1), weight=1, uniform="qa")
        # One review button (the sidebar's ARTIFACTS one and this panel's were
        # two entry points to the same dialog): btn_review_art is the name the
        # controllers enable and swap to "Detecting…".
        # Built with an explicit muted fg_color (see _set_btn_enabled) rather
        # than relying on CTkButton's default disabled treatment, which only
        # dims the text and left this looking clickable while disabled.
        self.btn_review_art = ctk.CTkButton(
            buttons,
            text="Review artifacts",
            command=self._open_artifact_review,
            state="disabled",
            **{**button_style("secondary"), **disabled_style()},
        )
        self.btn_review_art.grid(row=0, column=0, sticky="ew", padx=(0, SPACE_XS))
        self.btn_review_quality = self.btn_review_art
        self._bind_hover_tip(self.btn_review_art,
                             "Detect + review every artifact. Click Detect Peaks first.")
        self.sw_artifact = self._switch(actions, "Auto-correct artifacts on Analyze all",
                                        dict(padx=0), default_on=False)
        self._bind_hover_tip(self.sw_artifact, "OFF by default — use Review for full control")
        self.btn_check_agreement = ctk.CTkButton(
            buttons,
            text="Check agreement",
            command=self._check_method_agreement,
            state="disabled",
            **{**button_style("secondary"), **disabled_style()},
        )
        self.btn_check_agreement.grid(row=0, column=1, sticky="ew")
        self._bind_hover_tip(
            self.btn_check_agreement,
            "Check detector agreement: cross-check accepted beats against other "
            "detection methods")
        self.lbl_agreement_status = ctk.CTkLabel(
            actions, text="  Not run yet", font=FONT_KPI_LABEL, text_color=LIGHT,
            anchor="w", wraplength=wrap, justify="left", height=16)
        self.lbl_agreement_status.pack(fill="x")

        # ── ML detector: training examples, whatever the Method ──
        # Its explanations are floating tooltips (_bind_float_tip): the status
        # bar holds only a few words on a 1366-px screen.
        # Examples are prepared with the other methods, before any model
        # exists: the section is always there. Collapsed it is one row (title
        # + a short status), so the quality plots keep their room on a
        # 768-px screen; its open/closed state is kept in self.ui.
        ml = ctk.CTkFrame(panel, fg_color=BG, corner_radius=6)
        # side="bottom" stacks from the bottom up: before=actions puts it
        # under them.
        ml.pack(side="bottom", fill="x", padx=SPACE_M, pady=(0, CARD_PAD - 4 - SPACE_XS),
                before=actions)
        self._ml_frame = ml
        head = ctk.CTkFrame(ml, fg_color="transparent", cursor="hand2")
        head.pack(fill="x", padx=SPACE_S)
        self._ml_head = head
        self.lbl_ml_title = ctk.CTkLabel(head, text="ML DETECTOR  ▸", font=FONT_SUBSECTION,
                                         text_color=MUTED, anchor="w", height=16)
        self.lbl_ml_title.pack(side="left")
        self.lbl_ml_short = ctk.CTkLabel(head, text="", font=FONT_KPI_LABEL, text_color=MUTED,
                                         anchor="e", height=16)
        self.lbl_ml_short.pack(side="right")
        for w in (head, self.lbl_ml_title, self.lbl_ml_short):
            w.bind("<Button-1>", lambda _e: self._toggle_ml_section(), add="+")
            self._bind_float_tip(w, ml_examples.TIP_HEADER)

        body = ctk.CTkFrame(ml, fg_color="transparent")
        self._ml_body = body          # packed by _set_ml_expanded
        self.lbl_ml_status = ctk.CTkLabel(
            body, text="No model yet", font=FONT_KPI_LABEL, height=16,
            text_color=MUTED, anchor="w", wraplength=wrap - SPACE_M, justify="left")
        self.lbl_ml_status.pack(fill="x", padx=SPACE_S, pady=(0, SPACE_XS))
        self._ml_status_full = ""
        self._bind_float_tip(
            self.lbl_ml_status,
            lambda: "\n\n".join(t for t in (self._ml_status_full, ml_examples.TIP_STATUS) if t))
        row = ctk.CTkFrame(body, fg_color="transparent")
        row.pack(fill="x", padx=SPACE_S, pady=(0, SPACE_XS))
        row.grid_columnconfigure(0, weight=1)
        # Compact buttons (BTN_H - 4): open, this section shares a 768-px
        # screen's panel with the score, the cells and the review buttons.
        ml_btn_h = int(round((BTN_H - 4) * THEME.font_scale))
        # The one training-example action: Add / ✓ In examples — Remove /
        # Update (peaks edited), see ml_examples.example_button.
        self.btn_ml_example = ctk.CTkButton(
            row, text=ml_examples.BTN_ADD, command=self._on_ml_example_click,
            state="disabled",
            **{**button_style("secondary"), **disabled_style(), "height": ml_btn_h})
        self.btn_ml_example.grid(row=0, column=0, sticky="ew")
        self._ml_example_tip = ml_examples.TIP_ADD
        self._bind_float_tip(self.btn_ml_example, lambda: self._ml_example_tip)
        self.btn_ml_remove = ctk.CTkButton(
            row, text=ml_examples.BTN_REMOVE_SHORT, width=int(70 * THEME.font_scale),
            command=self._remove_training_example,
            **{**button_style("secondary"), "height": ml_btn_h})
        self.btn_ml_remove.grid(row=0, column=1, sticky="e", padx=(SPACE_XS, 0))
        self.btn_ml_remove.grid_remove()
        self._bind_float_tip(self.btn_ml_remove, ml_examples.TIP_REMOVE)
        self.lbl_ml_hint = ctk.CTkLabel(
            body, text="", font=FONT_KPI_LABEL, text_color=LIGHT, anchor="w",
            wraplength=wrap - SPACE_M, justify="left", height=16)
        self._ml_hint_row = row      # the hint packs right after this row
        self.btn_train_ml = ctk.CTkButton(
            body,
            text=ml_examples.BTN_TRAIN,
            command=self._open_ml_training_dialog,
            **{**button_style("primary"), "height": ml_btn_h},
        )
        self.btn_train_ml.pack(fill="x", padx=SPACE_S, pady=(0, SPACE_S))
        self._bind_float_tip(self.btn_train_ml, ml_examples.TIP_TRAIN)
        self._ml_example_seen = None
        self.after(0, self.refresh_ml_status)

    def _toggle_ml_section(self: ECGApp) -> None:
        frame = getattr(self, "_ml_body", None)
        if frame is not None:
            self._set_ml_expanded(not bool(frame.winfo_manager()))

    def _set_ml_expanded(self: ECGApp, expanded: bool, remember: bool = True) -> None:
        """Open or close the ML DETECTOR section (its header stays). Open, it
        takes the correlation histogram's room, so the curve over time keeps a
        readable height on a 768-px screen (_fit_quality_plots)."""
        body = getattr(self, "_ml_body", None)
        if body is None:
            return
        if expanded and not body.winfo_manager():
            body.pack(fill="x")
        elif not expanded and body.winfo_manager():
            body.pack_forget()
        self.lbl_ml_title.configure(text="ML DETECTOR  ▾" if expanded else "ML DETECTOR  ▸")
        ui = getattr(self, "ui", None)
        if remember and ui is not None:
            ui.ml_section_open = bool(expanded)
        self._quality_hist_wanted = not expanded
        self._fit_quality_plots()

    def _refresh_ml_example(self: ECGApp, force: bool = False) -> None:
        """The training-example button for the open recording: Add, ✓ In
        training examples — Remove, or Update when the peaks were edited after
        it was added. Cheap on the shell tick: the cached example is read again
        only when the peaks, the file or the cache changed."""
        btn = getattr(self, "btn_ml_example", None)
        if btn is None:
            return
        if getattr(self, "_async_busy", False):
            # A job may be writing this recording's example (Add / Update, or
            # Save Session refreshing it): removing it now would be undone by
            # that job. Both buttons wait; seen again once the job is over.
            self._set_btn_enabled(btn, False, "secondary")
            self._set_btn_enabled(self.btn_ml_remove, False, "secondary")
            self._ml_example_seen = None
            return
        sig = getattr(self, "signal", None)
        det = getattr(self, "detection", None)
        path = getattr(sig, "filepath", None)
        rp = getattr(det, "rpeaks_ok", None)
        state = "absent"
        mtime = None
        if path:
            from ecg.io.session import _file_fingerprint
            from ecg.core.ml_detector import training_example_path, training_example_state
            fp = _file_fingerprint(path)
            try:
                mtime = training_example_path(fp).stat().st_mtime
            except OSError:
                mtime = None
            seen = self._ml_example_seen
            if (not force and seen is not None and seen[0] == path and seen[1] is rp
                    and seen[2] == mtime):
                return
            state = "absent" if mtime is None else training_example_state(fp, rp)
        elif not force and self._ml_example_seen == (None, None, None):
            return
        self._ml_example_seen = (path, rp, mtime)
        look = ml_examples.example_button(bool(path), 0 if rp is None else len(rp), state)
        self._ml_example_mode = look.mode
        self._ml_example_tip = look.tip
        if btn.cget("text") != look.text:
            btn.configure(text=look.text)
        kind = "primary" if look.mode in ("add", "update") else "secondary"
        self._set_btn_enabled(btn, look.enabled, kind)
        self._set_btn_enabled(self.btn_ml_remove, True, "secondary")
        if look.show_remove:
            self.btn_ml_remove.grid()
        else:
            self.btn_ml_remove.grid_remove()
        hint = self.lbl_ml_hint
        text = look.hint
        if text and path and getattr(self, "_ml_no_model_note", False):
            text = ""       # the status line above already says what to do
        if text:
            hint.configure(text=text)
            if not hint.winfo_manager():
                hint.pack(fill="x", padx=SPACE_S, pady=(0, SPACE_XS), after=self._ml_hint_row)
        elif hint.winfo_manager():
            hint.pack_forget()

    def _on_ml_example_click(self: ECGApp) -> None:
        mode = getattr(self, "_ml_example_mode", "none")
        if mode in ("add", "update"):
            self._add_training_example()
        elif mode == "remove":
            self._remove_training_example()

    def _fit_quality_plots(self: ECGApp) -> None:
        """Show the histogram only when both plots get a readable height
        (QUALITY_PLOT_MIN_H each); otherwise the curve over time takes it all."""
        plots = getattr(self, "_quality_plots", None)
        if plots is None:
            return
        h = plots.winfo_height()
        # The curve's title sits above the plots frame (always on screen); the
        # histogram's is inside it: its own height, which grows with the font.
        curve_h = QUALITY_PLOT_MIN_H + SPACE_XS
        row_h = curve_h + max(14, self._quality_hist_rows[0].winfo_reqheight())
        # Not laid out yet: 1 px with the panel unmapped. With the panel shown,
        # 1 px means squeezed flat (pack even unmaps a frame left no room).
        known = h > 1 or bool(plots.master.winfo_ismapped())
        if plots.master.winfo_ismapped() and not plots.winfo_ismapped():
            h = 0       # squeezed out by pack: winfo_height() is stale
        # A curve squeezed below that height is unreadable: its title says why
        # it is missing rather than drawing a sliver.
        curve = not known or h >= curve_h
        hist = self._quality_hist_wanted and (not known or h >= curve_h + row_h)
        head, box = self._quality_time_rows
        if curve != bool(box.winfo_manager()):
            if curve:
                box.grid()
                head.configure(text="Template correlation over time")
                # Back from a squeeze (a <Map> of the plots): Tk's grid could
                # keep the width it had while unmapped (1 px), leaving the
                # curve unmapped. Laying the grid out again once idle fixes it.
                plots.after_idle(lambda: plots.winfo_exists() and plots.grid_columnconfigure(0, weight=1))
            else:
                box.grid_remove()
                head.configure(text="Template correlation over time: "
                                    "taller window needed")
            plots.grid_rowconfigure(1, weight=1 if curve else 0)
        head, box = self._quality_hist_rows
        if hist != bool(box.winfo_manager()):
            for w in self._quality_hist_rows:
                if hist:
                    w.grid()
                else:
                    w.grid_remove()
            plots.grid_rowconfigure(3, weight=1 if hist else 0)

    def _artifact_candidate_count(self: ECGApp, rp) -> int:
        """How many candidates Review would list on these peaks: the same call as
        _open_artifact_review, read only, on its own thread so the tick stays cheap.
        0 until it is known."""
        if rp is None or self._signal_flt is None or len(rp) < 4:
            return 0
        key = (id(rp), len(rp))
        seen = self._artifact_count_seen
        if seen is not None and seen[0] == key:
            return seen[1]
        if not self._artifact_count_busy and not getattr(self, "_async_busy", False):
            self._artifact_count_busy = True
            args = (rp.copy(), self._fs, float(self._safe_float(self.ent_minrr, MouseECG.RR_MIN_MS)),
                    self.analysis_ctrl.hrv_rr_bounds(quiet=True)[1], self._signal_flt)

            def work() -> None:
                try:
                    found = detect_rr_artifacts(args[0], args[1], rr_min_ms=args[2], rr_max_ms=args[3],
                                                window_beats=11, dev_threshold=0.20, signal=args[4])
                    self._artifact_count_seen = (key, len(found))
                except Exception as exc:  # the button only loses its count
                    log.debug("artifact count failed: %s", exc)
                    self._artifact_count_seen = (key, 0)
                finally:
                    self._artifact_count_busy = False

            threading.Thread(target=work, daemon=True).start()
        return seen[1] if seen is not None else 0

    def _refresh_quality_live(self: ECGApp) -> None:
        """What follows the peaks rather than the results: the score, the last
        Check Agreement while still on these peaks, the review button."""
        det = self.detection
        score = det.sig_quality
        vals = self._quality_vals
        if score is None:
            text, word, color = "—", "", TEXT
        else:
            # Words and thresholds: ecg.core.quality (calibrated, docs/METHODS.md).
            word = quality_word(score)
            color = {"good": GREEN, "fair": ORANGE}.get(word, RED)
            text, word = f"{score}", f"/ 100 · {word}"
            cov = det.quality_coverage()
            if cov is not None and cov < 0.9995:
                # Noisy regions / gaps are outside the score: said beside it.
                word += f" · {100 * cov:.0f} % analysable"
        if vals["sq_score"].cget("text") != text or self.lbl_quality_word.cget("text") != word:
            vals["sq_score"].configure(text=text, text_color=color)
            self.lbl_quality_word.configure(text=word)

        rp = det.rpeaks_ok
        agree = "—"
        if (det.agreement_pct is not None and rp is not None
                and self.analysis_ctrl._same_peaks(det.agreement_peaks, rp)):
            agree = f"{det.agreement_pct:.1f}%"
        if vals["sq_agree"].cget("text") != agree:
            vals["sq_agree"].configure(text=agree)
        sub = getattr(vals["sq_agree"], "sub_label", None)
        hint = ("run Check agreement" if agree == "—" and rp is not None and len(rp)
                else "beats confirmed" if agree != "—" else "")
        if sub is not None and sub.cget("text") != hint:
            sub.configure(text=hint)

        n_cand = self._artifact_candidate_count(rp)
        # Half the panel's width: "Review 12 artifacts" still fits.
        label = (f"Review {n_cand} artifact{'s' if n_cand > 1 else ''}"
                 if n_cand else "Review artifacts")
        btn = self.btn_review_quality
        if getattr(self, "_async_busy", False):
            return      # the button may be showing a job's "Detecting…"
        if btn.cget("text") != label:
            btn.configure(text=label)
        enabled = rp is not None and len(rp) > 4
        if (btn.cget("state") == "normal") != enabled:
            self._set_btn_enabled(btn, enabled, "secondary")
        self._refresh_ml_example()
