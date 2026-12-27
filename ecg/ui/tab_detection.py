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
from typing import TYPE_CHECKING, Any, Optional
import customtkinter as ctk  # type: ignore[import-untyped]
import tkinter as tk
from ecg.ui.theme import (
    BG, TEXT, MUTED, LIGHT, PLOT, ORANGE, RED, SPACE_XS, SPACE_S, SPACE_M, SPACE_L,
    FONT_LABEL, FONT_SMALL, FONT_HINT, FONT_CARD_TITLE,
    FONT_KPI_LABEL, FONT_SUBSECTION,
)
from ecg.ui.theme import (
    THEME, card_style, cell_style, HAIRLINE, FONT_SECTION_HDR, FONT_KPI_VALUE, PAGE_PAD_X,
    PAGE_PAD_Y, PAGE_GAP, CARD_PAD,
)
from ecg.ui.theme import input_style
from ecg.ui.theme import BTN_H, button_style, disabled_style, toggle_style
from ecg.core.detection import detect_rr_artifacts
from ecg.core.models import MouseECG
from ecg.core.quality import ARTIFACT, CHECK_TOLERANCE_S, MISSED, Place, is_checked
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
# Below this the list of places shows no more than a row or two.
QUALITY_LIST_MIN_H = 70
PLACES_TITLE = "Places to check"
CHECK_TEXT, UNCHECK_TEXT = "✓ Checked", "Uncheck"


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

        # ── RR/HR strip toggle ───────────────────────────────────────
        rrhr_chip = self._toolbar_chip(hdr)
        rrhr_chip.pack(side="left")
        _rrhr_on = self.ui.rrhr_strip_visible
        self.btn_toggle_rrhr = ctk.CTkButton(
            rrhr_chip,
            text="RR/HR",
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
        """Quality belongs next to the signal it judges: how much background
        noise, how many artifacts, and where they are (ecg.core.quality). It
        follows the peaks (_refresh_quality_live); only the auto-correction
        line follows the results."""
        # Its width follows the font size, so its labels fit at any scale.
        panel_w = int(QUALITY_PANEL_W * THEME.font_scale)
        panel = ctk.CTkFrame(parent, width=panel_w, **card_style())
        panel.grid(row=0, column=1, sticky="ns")
        panel.pack_propagate(False)

        # On a Mac the labels bring part of the margins around them.
        room = label_room()
        # The mockup's card: title, then grey stat cells two by two (11 px
        # label, 18 px value), 16 px inside the card.
        ctk.CTkLabel(panel, text="SIGNAL QUALITY", font=FONT_SECTION_HDR, text_color=MUTED,
                     anchor="w", height=16).pack(fill="x", padx=CARD_PAD,
                                                 pady=(CARD_PAD - 4 - room, 0))

        self._quality_vals = {}
        grid = ctk.CTkFrame(panel, fg_color="transparent")
        grid.pack(fill="x", padx=CARD_PAD, pady=(SPACE_S, SPACE_S - room))
        grid.grid_columnconfigure((0, 1), weight=1, uniform="q")
        cell_w = (panel_w - 2 * CARD_PAD - 10) // 2 - 20
        for i, (key, label) in enumerate((
                ("sq_noise", "Background noise"),
                ("sq_n_artifacts", "Artifacts"),
                ("sq_missed", "Missed beats?"),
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

        for key, tip in (
                ("sq_noise", "What changes from one beat to the next between the waves, in % of the "
                             "R height (lower is better)"),
                ("sq_n_artifacts", "Deflections above half the R height between two beats, or R "
                                 "peaks of an unusual height; less than 1 s apart = one"),
                ("sq_missed", "RR longer than 1.6 times those around it: a beat not detected, "
                              "or a true pause")):
            self._bind_hover_tip(self._quality_vals[key], tip)

        # The list's title is packed before the rows at the bottom: pack
        # gives room in packing order, so it stays on screen (saying why the
        # list is missing) when the open ML section leaves the list none.
        head = ctk.CTkFrame(panel, fg_color="transparent")
        head.pack(side="top", fill="x", padx=CARD_PAD)
        self.btn_place_checked = ctk.CTkButton(
            head, text=CHECK_TEXT, width=84, command=self._toggle_place_checked, state="disabled",
            **{**button_style("secondary", height=20, font=FONT_KPI_LABEL), **disabled_style()})
        self.btn_place_checked.pack(side="right")
        self._bind_hover_tip(
            self.btn_place_checked,
            "Selected place looked at, its peaks are right: ticks it and goes to the next one "
            "(Space in the list). Changes no result; to leave a place out of HR / HRV, use Mark Noise")
        self.lbl_places = ctk.CTkLabel(head, text=PLACES_TITLE, font=FONT_KPI_LABEL,
                                       text_color=MUTED, anchor="w", height=14)
        self.lbl_places.pack(side="left", fill="x", expand=True)

        # Bottom next: the list takes what is left.
        self._build_quality_actions(panel)

        holder = ctk.CTkFrame(panel, fg_color="transparent")
        holder.pack(side="top", fill="both", expand=True, padx=CARD_PAD, pady=(SPACE_XS, SPACE_XS))
        holder.grid_columnconfigure(0, weight=1)
        holder.grid_rowconfigure(0, weight=1)
        box = tk.Frame(holder, bg=PLOT["bg"], bd=0, highlightthickness=1,
                       highlightbackground=HAIRLINE, height=60)
        box.grid(row=0, column=0, sticky="nsew")
        box.pack_propagate(False)
        self.list_places = tk.Listbox(
            box, activestyle="none", exportselection=False, bd=0, highlightthickness=0,
            bg=PLOT["bg"], fg=PLOT["text"], selectbackground=PLOT["signal"],
            selectforeground=PLOT["bg"],
            font=(THEME.font_family, -int(round(12 * THEME.font_scale))))
        bar = ctk.CTkScrollbar(box, command=self.list_places.yview, width=12)
        self.list_places.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.list_places.pack(side="left", fill="both", expand=True, padx=(SPACE_S, 0))
        self.list_places.bind("<<ListboxSelect>>", lambda _e: self._show_selected_place())
        self.list_places.bind("<space>", lambda _e: self._toggle_place_checked() or "break")
        self._bind_hover_tip(self.list_places, "Click a place to see it on the trace")
        self._quality_holder, self._quality_list_box = holder, box
        self._places: "tuple[Place, ...]" = ()
        self._places_of: Any = None
        self._places_marks: "list[dict]" = []
        # Open or closed as the UI state says (kept across a rebuild).
        self._set_ml_expanded(bool(getattr(getattr(self, "ui", None), "ml_section_open", False)),
                              remember=False)
        # The panel too: a list squeezed flat from the start never gets a
        # <Configure> of its own (its size stays 1 px).
        for w in (holder, panel):
            w.bind("<Configure>", lambda _e: self._fit_places(), add="+")
        # Opening the ML section can leave the list no room at all: pack then
        # unmaps it without a <Configure> (its height stays the old one),
        # and maps it back after it.
        for ev in ("<Unmap>", "<Map>"):
            holder.bind(ev, lambda _e: self._fit_places(), add="+")

    def _show_selected_place(self: ECGApp) -> None:
        place = self._selected_place()
        self._refresh_check_button()
        if place is not None:
            self.nav_ctrl.show_time((place.t_start + place.t_end) / 2)

    def _selected_place(self: ECGApp) -> "Optional[Place]":
        picked = self.list_places.curselection()
        return self._places[picked[0]] if picked and picked[0] < len(self._places) else None

    def _refresh_check_button(self: ECGApp) -> None:
        """Checked / Uncheck, as the selected place is; off without one."""
        place, btn = self._selected_place(), self.btn_place_checked
        done = place is not None and is_checked(place, self.detection.checked_places)
        text = UNCHECK_TEXT if done else CHECK_TEXT
        if btn.cget("text") != text:
            btn.configure(text=text)
        if (btn.cget("state") == "normal") != (place is not None):
            self._set_btn_enabled(btn, place is not None, "secondary")

    def _toggle_place_checked(self: ECGApp) -> None:
        """Tick the selected place and show the next one still to check (the
        first ones again after the last), or take its tick off."""
        place = self._selected_place()
        if place is None:
            return
        at = self._places.index(place)
        done = not is_checked(place, self.detection.checked_places)
        self.detection_ctrl.set_place_checked(place, done)
        self._refresh_quality_live()
        if done:
            marks, n = self.detection.checked_places, len(self._places)
            for i in [*range(at + 1, n), *range(at)]:
                if not is_checked(self._places[i], marks):
                    self.list_places.selection_clear(0, "end")
                    self.list_places.selection_set(i)
                    self.list_places.see(i)
                    self._show_selected_place()
                    return
        self._draw_detail()

    def _fill_places(self: ECGApp, q: Any) -> None:
        """List the places of *q* (ecg.core.quality.Quality), in time order,
        those checked ticked. The selected one stays selected, and the list
        where it was scrolled, when the peaks or the ticks change."""
        marks = self.detection.checked_places
        if q is self._places_of and marks == self._places_marks:
            return
        was, top = self._selected_place(), self.list_places.yview()[0]
        self._places_of = q
        self._places_marks = list(marks)
        self._places = q.places if q is not None else ()
        box = self.list_places
        box.delete(0, "end")
        for i, p in enumerate(self._places):
            long_ = p.kind == ARTIFACT and p.t_end - p.t_start >= 1.0
            when = f"{p.t_start:.1f}–{p.t_end:.1f} s" if long_ else f"{p.t_start:.1f} s"
            done = is_checked(p, marks)
            box.insert("end", f"{'✓ ' if done else ''}{when}   "
                              f"{'artifact' if p.kind == ARTIFACT else 'missed beat?'}")
            if done or p.kind != ARTIFACT:
                box.itemconfigure(i, foreground=PLOT["muted"] if done else ORANGE)
            if (was is not None and not box.curselection() and p.kind == was.kind
                    and p.t_start <= was.t_end + CHECK_TOLERANCE_S
                    and p.t_end >= was.t_start - CHECK_TOLERANCE_S):
                box.selection_set(i)
        box.yview_moveto(top)
        self._refresh_check_button()
        self._fit_places()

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
        # + a short status), so the list of places keeps its room on a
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
        takes room from the list of places (_fit_places)."""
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
        self._fit_places()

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

    def _fit_places(self: ECGApp) -> None:
        """Show the list of places only at a readable height
        (QUALITY_LIST_MIN_H); its title says how many there are, or why the
        list is missing."""
        holder = getattr(self, "_quality_holder", None)
        if holder is None:
            return
        h = holder.winfo_height()
        # Not laid out yet: 1 px with the panel unmapped. With the panel shown,
        # 1 px means squeezed flat (pack even unmaps a frame left no room).
        known = h > 1 or bool(holder.master.winfo_ismapped())
        if holder.master.winfo_ismapped() and not holder.winfo_ismapped():
            h = 0       # squeezed out by pack: winfo_height() is stale
        shown = not known or h >= QUALITY_LIST_MIN_H
        n = len(self._places)
        left = n - sum(is_checked(p, self._places_marks) for p in self._places)
        title = PLACES_TITLE
        if n:
            title += f" ({left} left of {n})" if left < n else f" ({n})"
        if not shown:
            title += ": taller window needed"
        elif self._places_of is not None and not self._places:
            title += ": none"
        if self.lbl_places.cget("text") != title:
            self.lbl_places.configure(text=title)
        box = self._quality_list_box
        if shown != bool(box.winfo_manager()):
            if shown:
                box.grid()
                # Back from a squeeze (a <Map> of the holder): Tk's grid could
                # keep the width it had while unmapped (1 px). Laying the grid
                # out again once idle fixes it.
                holder.after_idle(lambda: holder.winfo_exists()
                                  and holder.grid_columnconfigure(0, weight=1))
            else:
                box.grid_remove()

    def _artifact_candidate_count(self: ECGApp, rp) -> int:
        """How many candidates Review would list on these peaks: the same call as
        _open_artifact_review, read only, on its own thread so the tick stays cheap.
        Those kept in an earlier review are not counted again. 0 until it is known."""
        if rp is None or self._signal_flt is None or len(rp) < 4:
            return 0
        kept = self.analysis_ctrl.kept_in_review()
        key = (id(rp), len(rp), frozenset(kept))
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
                    self._artifact_count_seen = (
                        key, sum((c["type"], int(c["sample"])) not in kept for c in found))
                except Exception as exc:  # the button only loses its count
                    log.debug("artifact count failed: %s", exc)
                    self._artifact_count_seen = (key, 0)
                finally:
                    self._artifact_count_busy = False

            threading.Thread(target=work, daemon=True).start()
        return seen[1] if seen is not None else 0

    def _refresh_quality_live(self: ECGApp) -> None:
        """What follows the peaks rather than the results: noise, artifacts and
        possible missed beats, the last Check Agreement while still on these
        peaks, the review button."""
        det = self.detection
        vals = self._quality_vals
        q = det.sig_quality
        left_out = 100.0 * (1.0 - q.coverage) if q is not None else 0.0
        note = f"{left_out:.1f} % left out" if left_out >= 0.05 else ""
        done = [p.kind for p in (q.places if q is not None else ())
                if is_checked(p, det.checked_places)]
        ticked = {k: f"{done.count(k)} checked" if k in done else "" for k in (ARTIFACT, MISSED)}
        for key, text, sub_text, color in (
                ("sq_noise", f"{q.noise_pct:.1f} %", "of R height", TEXT),
                ("sq_n_artifacts", f"{q.n_artifacts}",
                 " · ".join(s for s in (f"{q.artifact_s:.1f} s" if q.n_artifacts else "",
                                        ticked[ARTIFACT], note)
                            if s), TEXT),
                ("sq_missed", f"{q.n_missed}", ticked[MISSED],
                 ORANGE if q.n_missed > done.count(MISSED) else TEXT),
        ) if q is not None else ((k, "—", "", TEXT) for k in
                                 ("sq_noise", "sq_n_artifacts", "sq_missed")):
            if (vals[key].cget("text"), vals[key].cget("text_color")) != (text, color):
                vals[key].configure(text=text, text_color=color)
            if vals[key].sub_label.cget("text") != sub_text:
                vals[key].sub_label.configure(text=sub_text)
        self._fill_places(q)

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
