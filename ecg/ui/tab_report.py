# -*- coding: utf-8 -*-
"""
ecg.ui.tab_report
-----------------
ECGApp Report tab: provenance, what the report holds (module, state, key result,
Include), the exports and the text report. It reads everything from the export
controller, so the screen and the exports cannot disagree.
Mixin of ECGApp (see ecg/ui/app.py).
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.core.metric_table import REPORT_BREATHING, REPORT_BREATHING_LABEL, REPORT_MODULES
from ecg.core.models import QT_REPORTED
from ecg.ui.mac_input import keys
from ecg.ui.freshness import NOT_COMPUTED
from ecg.ui.popover import Popover, menu_button
from ecg.ui.tab_keys import TAB_REPORT
from ecg.ui.tabbar import STATE_GLYPHS, state_color
from ecg.ui.widgets import autohide_scrollbar
from ecg.ui.popover import help_button
from ecg.ui.theme import (
    CARD, BORDER, BORDER2, TEXT, MUTED, BLUE, BLUE_HOVER, ORANGE, SPACE_XS, SPACE_S,
    SPACE_M, FONT_SMALL, FONT_MONO, FONT_CARD_TITLE,
)
from ecg.ui.theme import (
    BG, HAIRLINE, RADIUS, CARD_RADIUS, card_style, button_style, FONT_BODY, FONT_SECTION_HDR, FONT_LABEL,
    PAGE_PAD_X, PAGE_PAD_Y, PAGE_GAP, CARD_PAD,
)

# Mixin of ECGApp: `self: ECGApp` shows pyright the whole app surface, so a
# typo in self.xxx is reported. It is deliberately not a supertype of this
# class, which is the one check switched off here.
# pyright: reportGeneralTypeIssues=false
if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

log = logging.getLogger("ecg")

_TEXT_OPEN = "▾  Text report"
_TEXT_CLOSED = "▸  Text report"
_PROVENANCE_LABELS = tuple(
    lb for lb in ("File", "Subject", "Analysis window", "Filters", "RR bounds", "Excluded RR",
                  "Artifact correction", "HRV bands", "QTc formula", "Autonomic")
    if QT_REPORTED or lb != "QTc formula")        # no QTc while QT is not reported
_NOTE = ("This screen, the text report, the PDF and the Metrics tables of Excel and Prism "
         "read one table: each value with its unit, its basis n and its state. The other "
         "Excel sheets and Prism tables hold the series those values come from.")


class TabReportMixin:
    """ECGApp Report tab construction and refresh."""

    def _build_tab_report(self: ECGApp) -> None:
        """Built the first time the tab is opened (its widgets are its own:
        nothing else reads them, and _refresh_report waits for them), not at
        start-up, where it cost 0.8 s."""
        lazy = getattr(self, "_lazy_tabs", None)
        if lazy is not None and self.tabs.get() != TAB_REPORT:
            lazy[TAB_REPORT] = self._build_tab_report_now
            return
        self._build_tab_report_now()

    def _build_tab_report_now(self: ECGApp) -> None:
        t = self.tabs.tab(TAB_REPORT)
        t.grid_rowconfigure(0, weight=1)
        t.grid_columnconfigure(0, weight=1)
        page = ctk.CTkScrollableFrame(t, fg_color=BG, scrollbar_button_color=BORDER,
                                      scrollbar_button_hover_color=BORDER2)
        page.grid(row=0, column=0, sticky="nsew")
        autohide_scrollbar(page)
        page.grid_columnconfigure(0, weight=2, uniform="report")
        page.grid_columnconfigure(1, weight=3, uniform="report")
        self._report_seen = None

        self._build_report_provenance(page)
        self._build_report_modules(page)

        # ── Text report, closed by default ───────────────────
        self.btn_report_text = ctk.CTkButton(
            page, text=_TEXT_CLOSED, command=self._toggle_report_text, anchor="w",
            fg_color="transparent", hover_color=BORDER, text_color=MUTED,
            font=FONT_SECTION_HDR, height=button_style()["height"], corner_radius=RADIUS)
        self.btn_report_text.grid(row=1, column=0, columnspan=2, sticky="w",
                                  padx=PAGE_PAD_X - SPACE_M, pady=(PAGE_GAP, 0))
        # The text box is made when it is first opened (closed by default;
        # a CTkTextbox costs some 0.35 s to make): its text waits meanwhile.
        self._report_page = page
        self.txt_report = None
        self._report_text = ""
        self._apply_report_text_open()
        self._refresh_report(force=True)

    def _report_card(self: ECGApp, page, column: int, title: str) -> ctk.CTkFrame:
        card = ctk.CTkFrame(page, **card_style())
        card.grid(row=0, column=column, sticky="nsew",
                  padx=(PAGE_PAD_X, PAGE_GAP // 2) if column == 0
                  else (PAGE_GAP // 2, PAGE_PAD_X), pady=(PAGE_PAD_Y, 0))
        ctk.CTkLabel(card, text=title.upper(), font=FONT_SECTION_HDR, text_color=MUTED,
                     anchor="w").pack(fill="x", padx=CARD_PAD, pady=(CARD_PAD - 4, SPACE_M))
        return card

    def _build_report_provenance(self: ECGApp, page) -> None:
        card = self._report_card(page, 0, "Provenance")
        grid = ctk.CTkFrame(card, fg_color="transparent")
        grid.pack(fill="both", expand=True, padx=CARD_PAD, pady=(0, CARD_PAD))
        grid.grid_columnconfigure(1, weight=1)
        self._report_provenance: "dict[str, ctk.CTkLabel]" = {}
        for i, label in enumerate(_PROVENANCE_LABELS):
            ctk.CTkLabel(grid, text=label, font=FONT_LABEL, text_color=MUTED, anchor="nw",
                         height=22).grid(row=i, column=0, sticky="nw", padx=(0, SPACE_M))
            value = ctk.CTkLabel(grid, text="—", font=FONT_BODY, text_color=TEXT, anchor="nw",
                                 justify="left", height=22)
            value.grid(row=i, column=1, sticky="ew")
            self._report_provenance[label] = value
        grid.bind("<Configure>", lambda e: self._wrap_report_labels(
            self._report_provenance.values(), e.width, 130))

    def _build_report_modules(self: ECGApp, page) -> None:
        card = self._report_card(page, 1, "What is in this report")
        table = ctk.CTkFrame(card, fg_color="transparent")
        table.pack(fill="x", padx=CARD_PAD)
        table.grid_columnconfigure(2, weight=1)
        for col, head in enumerate(("Module", "State", "Key result", "Include")):
            ctk.CTkLabel(table, text=head, font=FONT_SMALL, text_color=MUTED, anchor="w",
                         height=20).grid(row=0, column=col, sticky="w", padx=(0, SPACE_M))
        self._report_state_vals: "dict[str, ctk.CTkLabel]" = {}
        self._report_result_vals: "dict[str, ctk.CTkLabel]" = {}
        self._report_include_ticks: "dict[str, ctk.CTkCheckBox]" = {}
        for i, m in enumerate(REPORT_MODULES):
            row = 2 * i + 2
            ctk.CTkFrame(table, height=1, fg_color=BORDER if i == 0 else HAIRLINE).grid(
                row=row - 1, column=0, columnspan=4, sticky="ew", pady=SPACE_XS)
            ctk.CTkLabel(table, text=m.label, font=FONT_CARD_TITLE, text_color=TEXT, anchor="nw",
                         height=20).grid(row=row, column=0, sticky="nw", padx=(0, SPACE_M))
            state = ctk.CTkLabel(table, text=NOT_COMPUTED, font=FONT_SMALL, text_color=MUTED,
                                 anchor="nw", height=20)
            state.grid(row=row, column=1, sticky="nw", padx=(0, SPACE_M))
            result = ctk.CTkLabel(table, text="—", font=FONT_SMALL, text_color=TEXT, anchor="nw",
                                  justify="left", height=20)
            result.grid(row=row, column=2, sticky="ew", padx=(0, SPACE_M))
            tick = ctk.CTkCheckBox(table, text="", width=24, height=20, checkbox_width=18,
                                   checkbox_height=18, fg_color=BLUE, hover_color=BLUE_HOVER,
                                   command=lambda k=m.key: self._on_report_include(k))
            tick.grid(row=row, column=3, sticky="n")
            tick._ecg_border = tick.cget("border_color")
            self._report_state_vals[m.key] = state
            self._report_result_vals[m.key] = result
            self._report_include_ticks[m.key] = tick
        table.bind("<Configure>", lambda e: self._wrap_report_labels(
            self._report_result_vals.values(), e.width, 330))
        # The Breathing tab (experimental): its state and result here, and
        # its Include (a line of its own: its state is the Breathing tab's).
        n = len(REPORT_MODULES)
        ctk.CTkFrame(table, height=1, fg_color=HAIRLINE).grid(
            row=2 * n + 1, column=0, columnspan=4, sticky="ew", pady=SPACE_XS)
        ctk.CTkLabel(table, text=REPORT_BREATHING_LABEL, font=FONT_CARD_TITLE, text_color=TEXT,
                     anchor="nw", height=20).grid(row=2 * n + 2, column=0, sticky="nw",
                                                   padx=(0, SPACE_M))
        self._report_br_state = ctk.CTkLabel(table, text="", font=FONT_SMALL, text_color=MUTED,
                                             anchor="nw", height=20)
        self._report_br_state.grid(row=2 * n + 2, column=1, sticky="nw", padx=(0, SPACE_M))
        self._report_br_result = ctk.CTkLabel(table, text="—", font=FONT_SMALL, text_color=TEXT,
                                              anchor="nw", justify="left", height=20)
        self._report_br_result.grid(row=2 * n + 2, column=2, sticky="ew", padx=(0, SPACE_M))
        tick = ctk.CTkCheckBox(table, text="", width=24, height=20, checkbox_width=18,
                               checkbox_height=18, fg_color=BLUE, hover_color=BLUE_HOVER,
                               command=lambda: self._on_report_include(REPORT_BREATHING))
        tick.grid(row=2 * n + 2, column=3, sticky="n")
        tick._ecg_border = tick.cget("border_color")
        self._report_include_ticks[REPORT_BREATHING] = tick

        bar = ctk.CTkFrame(card, fg_color="transparent")
        bar.pack(fill="x", padx=CARD_PAD, pady=(CARD_PAD, SPACE_S))
        # The same words and order as every tab's exports: Excel…, Prism…,
        # then the other formats and the copy.
        ctk.CTkLabel(bar, text="EXPORT", font=FONT_SECTION_HDR, text_color=MUTED
                     ).pack(side="left", padx=(0, SPACE_M))
        for text, command, kind in (("Excel…", self._export_excel, "primary"),
                                    ("Prism…", self._export_prism, "accent"),
                                    ("PDF…", self._export_pdf_report, "secondary"),
                                    (".txt…", self._save_report_txt, "secondary"),
                                    ("Copy text", self._copy_report, "secondary")):
            ctk.CTkButton(
                bar,
                text=text,
                command=command,
                width=0,
                **button_style(kind),
            ).pack(side="left", padx=(0, SPACE_M))
        # The optional exports (the right panel's EXPORTS held them): one
        # click further, the three above being the ones a report needs.
        self.btn_report_more = ctk.CTkButton(
            bar,
            text="More ▾",
            command=self._toggle_report_more,
            width=80,
            **button_style("secondary"),
        )
        self.btn_report_more.pack(side="left")
        help_button(bar, "Where the values come from", _NOTE, side="left", padx=(SPACE_M, 0))
        self._bind_hover_tip(self.btn_report_more,
                             "RR intervals CSV, figures (PNG), everything (ZIP), events PDF")
        self.report_more = Popover(self, title="More exports")
        for text, command in (
                (keys("RR intervals CSV  (Ctrl+Shift+E)"), self._export_rr_csv),
                ("Figures (PNG)", self._export_figures),
                ("Everything (ZIP: Excel + figures)", self._export_zip),
                ("Events PDF", self._export_arrhythmia_pdf)):
            menu_button(self.report_more.body, text, self._menu_command(self.report_more, command))
        self.lbl_report_left_out = ctk.CTkLabel(card, text="", font=FONT_SMALL, text_color=ORANGE,
                                                anchor="w", justify="left", height=0)
        self.lbl_report_left_out.pack(fill="x", padx=SPACE_M)
        ctk.CTkFrame(card, fg_color="transparent", height=SPACE_S).pack(fill="x")
        card.bind("<Configure>", lambda e: self._wrap_report_labels(
            (self.lbl_report_left_out,), e.width, 40))

    @staticmethod
    def _wrap_report_labels(labels, width: int, room: int) -> None:
        """Long values wrap in the room their column has. CTk pixels are scaled
        ones: its wraplength takes unscaled ones like the event's width here."""
        for lbl in labels:
            scale = lbl._get_widget_scaling() if hasattr(lbl, "_get_widget_scaling") else 1.0
            wrap = max(120, int(width / scale) - room)
            if lbl.cget("wraplength") != wrap:
                lbl.configure(wraplength=wrap)

    # ── Handlers ─────────────────────────────────────────────

    def _toggle_report_more(self: ECGApp) -> None:
        self.report_more.toggle(self.btn_report_more)

    def _on_report_include(self: ECGApp, key: str) -> None:
        """A tick is kept with the state it was given in (see include_choices)."""
        tick = self._report_include_ticks[key]
        state = self.export_ctrl.report_line_states()[key]
        self.ui.report_include[key] = [bool(tick.get()), state]
        self._refresh_report(force=True)

    def _toggle_report_text(self: ECGApp) -> None:
        self.ui.report_text_open = not self.ui.report_text_open
        self._apply_report_text_open()

    def _apply_report_text_open(self: ECGApp) -> None:
        if self.ui.report_text_open:
            if self.txt_report is None:
                self.txt_report = ctk.CTkTextbox(
                    self._report_page, font=FONT_MONO, fg_color=CARD, text_color=TEXT,
                    border_width=1, border_color=BORDER, corner_radius=CARD_RADIUS, height=380)
                self.txt_report.grid(row=2, column=0, columnspan=2, sticky="ew",
                                     padx=PAGE_PAD_X, pady=(SPACE_S, PAGE_PAD_Y))
                self._set_textbox(self.txt_report, self._report_text)
            self.txt_report.grid()
        elif self.txt_report is not None:
            self.txt_report.grid_remove()
        self.btn_report_text.configure(text=_TEXT_OPEN if self.ui.report_text_open else _TEXT_CLOSED)

    # ── Refresh ──────────────────────────────────────────────

    def _refresh_report_breathing(self: ECGApp) -> None:
        """The Breathing line: experimental, in the exports when ticked."""
        lbl = getattr(self, "_report_br_result", None)
        if lbl is None:
            return
        state_fn = getattr(self, "_breathing_state", None)
        state = state_fn() if state_fn is not None else NOT_COMPUTED
        res = getattr(self.analysis, "breathing", None)
        text = "—"
        if res is not None and getattr(res, "n", 0):
            from ecg.experimental.respiration import breath_metrics, exclusions
            m = breath_metrics(res, review=exclusions(self.analysis))
            # The breaths in the analysis (those in noise left out), as the rate.
            n_kept = m.get("br_n", float("nan"))
            n_txt = f"{n_kept:.0f}" if n_kept == n_kept else str(res.n)   # nan: the count
            text = f"{n_txt} breaths · {m['br_rate']:.0f} /min"
        choices = self.export_ctrl.report_choices()
        included = choices.get(REPORT_BREATHING, False)
        # Breaths searched for and none found: nothing to export, no tick.
        can = state != NOT_COMPUTED and res is not None and getattr(res, "n", 0) > 0
        text += ("  ·  experimental: in the exports" if included and can
                 else "  ·  experimental: left out of the exports" if can
                 else "  ·  experimental: no breath to export" if state != NOT_COMPUTED
                 else "  ·  experimental")
        shown = f"{STATE_GLYPHS[state]} {state}"
        if self._report_br_state.cget("text") != shown:
            self._report_br_state.configure(text=shown, text_color=state_color(state))
        if lbl.cget("text") != text:
            lbl.configure(text=text, text_color=MUTED)
        tick = self._report_include_ticks.get(REPORT_BREATHING)
        if tick is not None:
            # Only what changed: this runs twice a second, and each configure
            # or select redraws the box (a hitch in a scroll on Windows).
            look = ("normal" if can else "disabled",
                    getattr(tick, "_ecg_border", BORDER2) if can else HAIRLINE)
            if getattr(tick, "_ecg_look", None) != look:
                tick.configure(state=look[0], border_color=look[1])
                tick._ecg_look = look
            on = bool(included and can)
            if bool(tick.get()) != on:
                if on:
                    tick.select()
                else:
                    tick.deselect()

    def _refresh_report(self: ECGApp, force: bool = False) -> None:
        """Bring the tab up to date when it is the one on screen (*force*: in
        any case). Costs a table build only when something behind it changed:
        it runs on the shell's tick."""
        if getattr(self, "_report_result_vals", None) is None:
            return
        if not force and self.tabs.get() != TAB_REPORT:
            return
        self._refresh_report_breathing()
        ctrl = self.export_ctrl
        seen = ctrl.report_signature()
        if seen == self._report_seen:
            return
        self._report_seen = seen
        view = ctrl.report_view()
        for label, value in view.provenance:
            self._report_provenance[label].configure(text=value)
        for line in view.lines:
            self._report_state_vals[line.key].configure(
                text=f"{STATE_GLYPHS[line.state]} {line.state}", text_color=state_color(line.state))
            self._report_result_vals[line.key].configure(text=line.result)
            tick = self._report_include_ticks[line.key]
            # Not computed: nothing to include, and the box says so (greyed).
            tick.configure(state="normal" if line.can_include else "disabled",
                           border_color=(getattr(tick, "_ecg_border", BORDER2)
                                         if line.can_include else HAIRLINE))
            if line.include:
                tick.select()
            else:
                tick.deselect()
        self.lbl_report_left_out.configure(
            text=f"Left out of the exports: {', '.join(view.left_out)}" if view.left_out else "")
        self._report_text = view.text
        if self.txt_report is not None:
            self._set_textbox(self.txt_report, view.text)
