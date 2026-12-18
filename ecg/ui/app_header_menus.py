# -*- coding: utf-8 -*-
"""
ecg.ui.app_header_menus
-----------------------
What the header opens: the Recording sheet (file chip), the recent files
(▾ beside Open) and the ⋯ menu, in groups: Analysis (Parameters, reset to
mouse defaults), Appearance (Theme, light / dark), Help (shortcuts, log
folder), then Clear session cache set apart in red.

The sheet's entries are the ones the left sidebar used to hold, under the same
attribute names (ent_channel, ent_fs, ent_subject, ent_project_name,
ent_t_start, ent_t_end, lbl_fs_source, lbl_file, lbl_npeaks,
lbl_session_info): they exist from startup, so sessions, FilterParams and the
controllers read and write them whether the sheet is open or not.
Mixin of ECGApp (see ecg/ui/app.py).
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.core.models import MouseECG
from ecg.io.subject_name import normalise_sex
from ecg.ui.popover import Popover, menu_button, menu_section, menu_separator
from ecg.ui.theme import (
    BORDER, MUTED, LIGHT, BLUE, RED, SPACE_XS, SPACE_S, SPACE_M,
    FONT_SMALL, FONT_KPI_LABEL, FONT_HINT, FONT_CARD_TITLE,
)
from ecg.ui.theme import input_style, THEME
from ecg.ui.theme import button_style

# Mixin of ECGApp: `self: ECGApp` shows pyright the whole app surface, so a
# typo in self.xxx is reported. It is deliberately not a supertype of this
# class, which is the one check switched off here.
# pyright: reportGeneralTypeIssues=false
if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

_SHEET_ENTRY_W = 200
_RECENT_SHOWN = 8


class HeaderMenusMixin:
    """ECGApp Recording sheet, recent files and ⋯ menu."""

    def _build_header_menus(self: ECGApp) -> None:
        self._build_recording_sheet()
        self.more_menu = Popover(self)
        b = self.more_menu.body
        run = lambda command: self._menu_command(self.more_menu, command)  # noqa: E731
        dark = bool(getattr(THEME, "is_dark", False))

        menu_section(b, "Analysis", first=True)
        menu_button(b, "Parameters…", run(self._open_params_dialog))
        menu_button(b, "Reset to mouse ECG defaults", run(self._reset_params))

        menu_section(b, "Appearance")
        menu_button(b, "Theme…", run(self._open_theme_dialog))
        menu_button(b, "Switch to light mode" if dark else "Switch to dark mode",
                    run(self._toggle_dark_live))

        menu_section(b, "Help")
        menu_button(b, "Keyboard shortcuts", run(self._show_shortcuts_help), shortcut="F1")
        menu_button(b, "Open log folder", run(self._open_log_folder))

        # Apart and in red: the one entry that throws something away.
        menu_separator(b)
        menu_button(b, "Clear session cache…", run(self._confirm_clear_session), danger=True)

        self.recent_menu = Popover(self, on_open=self._fill_recent_menu)

        # The header's Export…: the recording's exports in one click (the
        # same as the Report tab's), each tab keeping its own for its table.
        self.export_menu = Popover(self)
        e = self.export_menu.body
        run_e = lambda command: self._menu_command(self.export_menu, command)  # noqa: E731
        menu_section(e, "This recording", first=True)
        menu_button(e, "Excel…", run_e(self._export_excel))
        menu_button(e, "Prism…", run_e(self._export_prism))
        menu_button(e, "PDF report…", run_e(self._export_pdf_report))
        menu_separator(e)
        menu_button(e, "Choose what goes in (Report tab)", run_e(self._open_report_tab))

    def _open_log_folder(self: ECGApp) -> None:
        """The folder of the log file (ecg.logging_setup): what to send with a
        bug report."""
        from ecg.logging_setup import log_path, open_log_folder
        try:
            folder = open_log_folder()
        except OSError as exc:
            self._set_status(f"Could not open the log folder: {exc}", RED)
            return
        where = log_path()
        self._set_status(f"Log folder opened: {folder}" if where else
                         f"Log folder opened: {folder} (no log file this session)", MUTED)

    def _confirm_clear_session(self: ECGApp) -> None:
        """Ask before deleting the open recording's session cache (peak
        edits, exclusions, segments): it cannot be undone."""
        if getattr(self.signal, "filepath", None) is None:
            self._set_status("No recording open: no session cache to clear.", MUTED)
            return
        from tkinter import messagebox
        name = os.path.basename(str(self.signal.filepath))
        if messagebox.askyesno(
                "Clear session cache",
                f"Delete the saved session of {name}?\n\n"
                "Its parameters, peak edits and results "
                "are lost. This cannot be undone.",
                icon="warning", default="no", parent=self):
            self._delete_session()

    @staticmethod
    def _menu_command(popover: Popover, command):
        """Close the menu first: the command may open a modal dialog."""
        def run() -> None:
            popover.close()
            command()
        return run

    # ── Recording sheet ──────────────────────────────────────────

    def _sheet_entry(self: ECGApp, parent, row: int, col: int, label: str, attr: str,
                     default: str) -> ctk.CTkEntry:
        """Label above an entry in cell (row, col); bound to self.ent_<attr>."""
        cell = ctk.CTkFrame(parent, fg_color="transparent")
        cell.grid(row=row, column=col, sticky="new", padx=(0, SPACE_M) if col == 0 else 0,
                  pady=(0, SPACE_S))
        ctk.CTkLabel(cell, text=label, font=FONT_SMALL, text_color=MUTED,
                     anchor="w", height=18).pack(fill="x")
        ent = ctk.CTkEntry(cell, width=_SHEET_ENTRY_W, **input_style())
        ent.insert(0, default)
        ent.pack(fill="x")
        setattr(self, f"ent_{attr}", ent)
        return ent

    def _build_recording_sheet(self: ECGApp) -> None:
        self.recording_sheet = Popover(self, title="Recording")
        b = self.recording_sheet.body

        self.lbl_file = ctk.CTkLabel(
            b, text="No file loaded", font=FONT_CARD_TITLE, text_color=MUTED,
            anchor="w", justify="left", wraplength=2 * _SHEET_ENTRY_W)
        self.lbl_file.pack(fill="x")
        self.lbl_npeaks = ctk.CTkLabel(
            b, text="Peaks detected: —", font=FONT_SMALL, text_color=BLUE, anchor="w")
        self.lbl_npeaks.pack(fill="x", pady=(0, SPACE_S))

        g = ctk.CTkFrame(b, fg_color="transparent")
        g.pack(fill="x")
        g.grid_columnconfigure((0, 1), weight=1, uniform="sheet")

        # Channel (no name assumed: chosen when a file opens), with the
        # choice of another channel of the open file beside it.
        ch = self._sheet_entry(g, 0, 0, "Channel", "channel", "")
        ch.pack_configure(side="left", fill="x", expand=True)
        ch.configure(width=_SHEET_ENTRY_W - 60)
        ctk.CTkButton(
            ch.master,
            text="Choose…",
            width=70,
            command=lambda: self.signal_ctrl.change_channel(),
            **button_style("secondary"),
        ).pack(side="left", padx=(SPACE_XS, 0))
        # Sampling rate, with where it came from (file or entered) under it.
        self._sheet_entry(g, 0, 1, "Sampling rate (Hz)", "fs", str(MouseECG.FS_DEFAULT))
        self.lbl_fs_source = ctk.CTkLabel(
            self.ent_fs.master, text="", font=FONT_KPI_LABEL, text_color=MUTED,
            anchor="w", justify="left", wraplength=_SHEET_ENTRY_W)
        self.lbl_fs_source.pack(fill="x")

        # Subject ID with the animal's sex (M / F / empty) beside it, both
        # filled from the file name while they hold what the app put there
        # (SignalController.autofill_subject_from_name).
        sub = self._sheet_entry(g, 1, 0, "Subject ID  ·  Sex (M / F)", "subject", "subject_01")
        sub.pack_configure(side="left", fill="x", expand=True)
        sub.configure(width=_SHEET_ENTRY_W - 60)
        # No placeholder text: CTkEntry does not show it again after a
        # delete, so an emptied field would look unlike a fresh one.
        self.ent_sex = ctk.CTkEntry(sub.master, width=54, **input_style())
        self.ent_sex.pack(side="left", padx=(SPACE_XS, 0))
        self._bind_hover_tip(
            self.ent_sex, "Sex of the animal: M (male), F (female) or empty. Read from the "
            "file name (a standalone M or F next to the number: '1146 F', 'M_206') "
            "unless typed here; written to the group table.")
        for seq in ("<FocusOut>", "<Return>"):      # the file chip shows it
            self.ent_subject.bind(seq, lambda _e: self._update_topbar_filename())  # type: ignore[union-attr]
            self.ent_sex.bind(seq, lambda _e: self._normalise_sex_entry())
        # Project name (shown as the Experiment, ecg.ui.experiment_controller): a label spanning the whole working session (many
        # recordings), not per-recording metadata like Subject ID --
        # reset_for_new_file() never touches it, so it survives opening a
        # different recording in the same session.
        self._sheet_entry(g, 1, 1, "Experiment", "project_name", "")
        self.ent_project_name.bind("<FocusOut>", self._on_project_name_change)  # type: ignore[union-attr]
        self.ent_project_name.bind("<Return>", self._on_project_name_change)  # type: ignore[union-attr]
        # Crop: what part of the file is read at all (0 = start / end), unlike
        # the analysis window of the context strip, which is a part of it.
        self._sheet_entry(g, 2, 0, "Crop start (s)", "t_start", "0")
        self._sheet_entry(g, 2, 1, "Crop end (s)", "t_end", "0")
        ctk.CTkLabel(b, text="Crop: the part of the file read at Detect Peaks (0 = start / end).",
                     font=FONT_KPI_LABEL, text_color=LIGHT, anchor="w", justify="left",
                     wraplength=2 * _SHEET_ENTRY_W).pack(fill="x", pady=(0, SPACE_S))

        ctk.CTkButton(
            b,
            text="Notes (this recording)…",
            anchor="w",
            command=self._menu_command(
                          self.recording_sheet, self._open_notes_dialog),
            **button_style("secondary"),
        ).pack(fill="x")

        ctk.CTkFrame(b, height=1, fg_color=BORDER).pack(fill="x", pady=SPACE_S)
        self.lbl_session_info = ctk.CTkLabel(
            b, text="No session saved for this file", font=FONT_HINT,
            text_color=MUTED, anchor="w", justify="left", wraplength=2 * _SHEET_ENTRY_W)
        self.lbl_session_info.pack(fill="x")
        ctk.CTkLabel(b, text="Clear session cache: ⋯ menu", font=FONT_KPI_LABEL,
                     text_color=LIGHT, anchor="w").pack(fill="x")

    def _normalise_sex_entry(self: ECGApp) -> None:
        """'f', 'female', 'femelle'... typed in the Sex entry become 'F' (and
        the same for M); anything else is left as typed."""
        ent = getattr(self, "ent_sex", None)
        if ent is None:
            return
        text = ent.get()
        norm = normalise_sex(text)
        if norm != text:
            ent.delete(0, "end")
            if norm:
                ent.insert(0, norm)

    def _toggle_recording_sheet(self: ECGApp) -> None:
        self.recording_sheet.toggle(self.file_chip)

    def _open_recording_sheet(self: ECGApp) -> None:
        """Open (never close) the sheet: the fs warning points to it."""
        sheet = getattr(self, "recording_sheet", None)
        if sheet is not None and not sheet.is_open():
            sheet.open(self.file_chip)

    # ── ⋯ menu / recent files ────────────────────────────────────

    def _toggle_more_menu(self: ECGApp) -> None:
        self.more_menu.toggle(self.btn_more_menu)

    def _toggle_export_menu(self: ECGApp) -> None:
        self.export_menu.toggle(self.btn_toolbar_export)

    def _open_report_tab(self: ECGApp) -> None:
        from ecg.ui.tab_keys import TAB_REPORT
        self.tabs.set(TAB_REPORT)

    def _toggle_recent_menu(self: ECGApp) -> None:
        self.recent_menu.toggle(self.btn_recent)

    def _fill_recent_menu(self: ECGApp) -> None:
        """Change channel… (a file open), the last files opened (newest
        first), then the full registry view."""
        b = self.recent_menu.body
        for child in b.winfo_children():
            child.destroy()
        if getattr(self.signal, "filepath", None):
            # The channel opened is the most ECG-like one: another one of
            # the same file in one click (the list of its channels).
            menu_button(b, "Change channel…", self._menu_command(
                self.recent_menu, lambda: self.signal_ctrl.change_channel()))
            ctk.CTkFrame(b, height=1, fg_color=BORDER).pack(fill="x", pady=SPACE_XS)
        paths = [p for p in self._recent if os.path.exists(p)][:_RECENT_SHOWN]
        if not paths:
            ctk.CTkLabel(b, text="No recent files yet", font=FONT_SMALL, text_color=MUTED,
                         anchor="w").pack(fill="x", pady=(0, SPACE_XS))
        for p in paths:
            btn = menu_button(b, os.path.basename(p), self._menu_command(
                self.recent_menu, lambda p=p: self._load_path(p)))
            self._bind_hover_tip(btn, p)
        ctk.CTkFrame(b, height=1, fg_color=BORDER).pack(fill="x", pady=SPACE_XS)
        menu_button(b, "All recent recordings (stats, cohort trends)…",
                    self._menu_command(self.recent_menu, self._open_recent))
