"""The experiment of a recording, asked when it is opened (ecg.io.experiments):
one of the experiments of this computer, a new one (name, date, where its
folder goes), an existing experiment folder, or none (an isolated recording)."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Any, Callable, Optional

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.io import experiments as ex
from ecg.ui.theme import (
    FONT_HINT, FONT_SMALL, FONT_SUBSECTION, LIGHT, MUTED, PANEL, TEXT, button_style,
    input_style,
)

NONE = "\x00none"        # the radio value of "No experiment"


class ExperimentDialog(ctk.CTkToplevel):
    """Modal choice; *on_choose(experiment or None)* on Use; closing the
    window keeps what was there (*on_cancel()* when given)."""

    def __init__(self, parent: Any, filename: str, current: str,
                 on_choose: "Callable[[Optional[ex.Experiment]], None]",
                 on_cancel: "Optional[Callable[[], None]]" = None) -> None:
        super().__init__(parent)
        self.title("Experiment of this recording")
        self.configure(fg_color=PANEL)
        self.resizable(False, False)
        self.transient(parent.winfo_toplevel())
        self._on_choose, self._on_cancel = on_choose, on_cancel
        self._exps: "dict[str, ex.Experiment]" = {}
        self._parent_dir = ex.last_parent()

        ctk.CTkLabel(self, text=filename, font=FONT_SUBSECTION, text_color=TEXT,
                     anchor="w").pack(fill="x", padx=14, pady=(12, 0))
        ctk.CTkLabel(self, text="Which experiment is this recording part of? Its files "
                                "(this mouse, the group, each segmentation) are kept in the "
                                "experiment's folder each time the session is saved.",
                     font=FONT_SMALL, text_color=MUTED, anchor="w", justify="left",
                     wraplength=460).pack(fill="x", padx=14, pady=(0, 8))
        self._var = tk.StringVar(value=NONE)
        self._box = ctk.CTkFrame(self, fg_color="transparent")
        self._box.pack(fill="x", padx=14)
        self._fill_list(current)

        # ── a new experiment ──
        new = ctk.CTkFrame(self, fg_color="transparent")
        new.pack(fill="x", padx=14, pady=(12, 0))
        ctk.CTkLabel(new, text="New experiment", font=FONT_SUBSECTION, text_color=TEXT,
                     anchor="w").grid(row=0, column=0, columnspan=4, sticky="w")
        ctk.CTkLabel(new, text="Name", font=FONT_SMALL, text_color=MUTED
                     ).grid(row=1, column=0, sticky="w", padx=(0, 6))
        self.ent_name = ctk.CTkEntry(new, width=220, placeholder_text="e.g. Opto BNST",
                                     **input_style())
        self.ent_name.grid(row=1, column=1, sticky="w")
        ctk.CTkLabel(new, text="Date", font=FONT_SMALL, text_color=MUTED
                     ).grid(row=1, column=2, sticky="w", padx=(10, 6))
        self.ent_date = ctk.CTkEntry(new, width=100, **input_style())
        self.ent_date.insert(0, ex.today())
        self.ent_date.grid(row=1, column=3, sticky="w")
        self.lbl_parent = ctk.CTkLabel(new, text="", font=FONT_HINT, text_color=MUTED,
                                       anchor="w")
        self.lbl_parent.grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ctk.CTkButton(new, text="Folder…", width=0, command=self._pick_parent,
                      **button_style("secondary")).grid(row=2, column=3, sticky="e", pady=(4, 0))
        self.btn_create = ctk.CTkButton(new, text="Create", width=0, command=self._create,
                                        **button_style("secondary"))
        self.btn_create.grid(row=1, column=4, sticky="w", padx=(8, 0))
        self._show_parent()

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=14, pady=(14, 12))
        self.btn_use = ctk.CTkButton(bar, text="Use", width=0, command=self._ok,
                                     **button_style("primary"))
        self.btn_use.pack(side="right")
        ctk.CTkButton(bar, text="Open an experiment folder…", width=0,
                      command=self._open_folder, **button_style("secondary")
                      ).pack(side="left")
        self.bind("<Escape>", lambda _e: self._cancel())
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.after(10, self._modal)

    # ── the list ──
    def _fill_list(self, select: str = "") -> None:
        for w in self._box.winfo_children():
            w.destroy()
        exps = ex.known()
        self._exps = {e.folder: e for e in exps}
        pick = None
        for e in exps:
            if select and e.name.strip().casefold() == select.strip().casefold():
                pick = e.folder
                break
        if pick is None and select != NONE and exps and not select:
            pick = exps[0].folder               # the last used
        for e in exps:
            ctk.CTkRadioButton(self._box, text=e.label, value=e.folder, variable=self._var,
                               font=FONT_SUBSECTION, text_color=TEXT).pack(anchor="w", pady=(6, 0))
            ctk.CTkLabel(self._box, text=e.folder, font=FONT_HINT, text_color=LIGHT,
                         anchor="w").pack(anchor="w", padx=(28, 0))
        ctk.CTkRadioButton(self._box, text="No experiment (isolated recording)", value=NONE,
                           variable=self._var, font=FONT_SUBSECTION, text_color=TEXT
                           ).pack(anchor="w", pady=(6, 0))
        self._var.set(pick or NONE)

    def _show_parent(self) -> None:
        self.lbl_parent.configure(text=f"Folder: {self._parent_dir}" if self._parent_dir
                                  else "Folder: choose where the experiment folder goes")

    def _pick_parent(self) -> None:
        d = filedialog.askdirectory(parent=self, title="Where to keep the experiment's folder",
                                    initialdir=self._parent_dir or None)
        if d:
            self._parent_dir = d
            self._show_parent()

    def _create(self) -> None:
        name = self.ent_name.get().strip()
        if not name:
            messagebox.showwarning("Experiment", "Type the experiment's name.", parent=self)
            return
        if not self._parent_dir:
            self._pick_parent()
            if not self._parent_dir:
                return
        try:
            exp = ex.create(name, self.ent_date.get().strip(), self._parent_dir)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Experiment", str(exc), parent=self)
            return
        self.ent_name.delete(0, "end")
        self._fill_list(exp.name)

    def _open_folder(self) -> None:
        d = filedialog.askdirectory(parent=self, title="An experiment folder")
        if not d:
            return
        exp = ex.read_folder(d)
        if exp is None:
            messagebox.showwarning("Experiment", "This folder is not an experiment's "
                                   f"(no {ex.INFO_FILE} in it).", parent=self)
            return
        ex.remember(exp)
        self._fill_list(exp.name)

    def _modal(self) -> None:
        try:
            self.lift()
            self.focus_force()
            self.grab_set()
        except tk.TclError:
            pass

    def chosen(self) -> "Optional[ex.Experiment]":
        return self._exps.get(self._var.get())

    def _ok(self) -> None:
        exp = self.chosen()
        self.destroy()
        self._on_choose(exp)

    def _cancel(self) -> None:
        self.destroy()
        if self._on_cancel is not None:
            self._on_cancel()
