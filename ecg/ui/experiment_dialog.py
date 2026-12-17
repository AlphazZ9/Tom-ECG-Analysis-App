"""The experiment of a recording, asked when it is opened (ecg.io.experiments):
one of the experiments of this computer, a new one (a name and a date), or
none (an isolated recording)."""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox
from typing import Any, Callable, Optional

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.io import experiments as ex
from ecg.ui.theme import (
    FONT_SMALL, FONT_SUBSECTION, MUTED, PANEL, TEXT, button_style,
    input_style,
)

NONE = "\x00none"        # the radio value of "No experiment"


class ExperimentDialog(ctk.CTkToplevel):
    """Modal choice; *on_choose(experiment or None)* on Use; closing the
    window keeps what was there (*on_cancel()* when given). Each experiment
    of the list can be renamed (its saved recordings follow: *on_rename(old,
    new)* tells the app) or taken out of the list (*on_delete(name)*)."""

    def __init__(self, parent: Any, filename: str, current: str,
                 on_choose: "Callable[[Optional[ex.Experiment]], None]",
                 on_cancel: "Optional[Callable[[], None]]" = None,
                 on_rename: "Optional[Callable[[str, str], None]]" = None,
                 on_delete: "Optional[Callable[[str], None]]" = None) -> None:
        super().__init__(parent)
        self.title("Experiment of this recording")
        self.configure(fg_color=PANEL)
        self.resizable(False, False)
        self.transient(parent.winfo_toplevel())
        self._on_choose, self._on_cancel = on_choose, on_cancel
        self._on_rename, self._on_delete = on_rename, on_delete
        self._app = parent
        self._exps: "dict[str, ex.Experiment]" = {}

        ctk.CTkLabel(self, text=filename, font=FONT_SUBSECTION, text_color=TEXT,
                     anchor="w").pack(fill="x", padx=14, pady=(12, 0))
        ctk.CTkLabel(self, text="Which experiment is this recording part of? The app keeps "
                                "the list and offers it again at each file; the Group tab "
                                "then builds the comparison from the mice of an experiment "
                                "(From an experiment…).",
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
        self.btn_create = ctk.CTkButton(new, text="Create", width=0, command=self._create,
                                        **button_style("secondary"))
        self.btn_create.grid(row=1, column=4, sticky="w", padx=(8, 0))
        self.ent_name.bind("<Return>", lambda _e: self._create())

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=14, pady=(14, 12))
        self.btn_use = ctk.CTkButton(bar, text="Use", width=0, command=self._ok,
                                     **button_style("primary"))
        self.btn_use.pack(side="right")
        self.bind("<Escape>", lambda _e: self._cancel())
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.after(10, self._modal)

    # ── the list ──
    def _fill_list(self, select: str = "") -> None:
        for w in self._box.winfo_children():
            w.destroy()
        exps = ex.known()
        self._exps = {e.name: e for e in exps}
        pick = None
        for e in exps:
            if select and e.name.strip().casefold() == select.strip().casefold():
                pick = e.name
                break
        if select == NONE:
            pick = None
        elif pick is None and exps and not select:
            pick = exps[0].name                 # the last used
        self._rows: "dict[str, ctk.CTkFrame]" = {}
        for e in exps:
            row = ctk.CTkFrame(self._box, fg_color="transparent")
            row.pack(fill="x", pady=(6, 0))
            self._rows[e.name] = row
            self._show_row(row, e)
        ctk.CTkRadioButton(self._box, text="No experiment (isolated recording)", value=NONE,
                           variable=self._var, font=FONT_SUBSECTION, text_color=TEXT
                           ).pack(anchor="w", pady=(6, 0))
        self._var.set(pick or NONE)

    def _show_row(self, row: "ctk.CTkFrame", e: "ex.Experiment") -> None:
        for w in row.winfo_children():
            w.destroy()
        ctk.CTkRadioButton(row, text=e.label, value=e.name, variable=self._var,
                           font=FONT_SUBSECTION, text_color=TEXT).pack(side="left")
        ctk.CTkButton(row, text="Delete", width=0, command=lambda: self._delete(e),
                      **button_style("secondary")).pack(side="right")
        ctk.CTkButton(row, text="Rename", width=0, command=lambda: self._edit(row, e),
                      **button_style("secondary")).pack(side="right", padx=(0, 6))

    def _edit(self, row: "ctk.CTkFrame", e: "ex.Experiment") -> None:
        """The row as a name and a date to change, OK / Cancel."""
        for w in row.winfo_children():
            w.destroy()
        ent_n = ctk.CTkEntry(row, width=200, **input_style())
        ent_n.insert(0, e.name)
        ent_n.pack(side="left")
        ent_d = ctk.CTkEntry(row, width=100, **input_style())
        ent_d.insert(0, e.date)
        ent_d.pack(side="left", padx=(6, 0))

        def ok() -> None:
            self._rename(e, ent_n.get(), ent_d.get())
        ctk.CTkButton(row, text="Cancel", width=0, command=lambda: self._show_row(row, e),
                      **button_style("secondary")).pack(side="right")
        ctk.CTkButton(row, text="OK", width=0, command=ok,
                      **button_style("primary")).pack(side="right", padx=(0, 6))
        ent_n.bind("<Return>", lambda _e: ok())
        ent_d.bind("<Return>", lambda _e: ok())
        ent_n.focus_set()
        self._editing = (ent_n, ent_d, ok)     # tests

    def _rename(self, e: "ex.Experiment", name: str, day: str) -> None:
        if getattr(self._app, "_async_busy", False):
            # A Save Session under way would write the old name back.
            messagebox.showinfo("Experiment", "Wait for the current operation (a session "
                                "being saved...) to end, then rename.", parent=self)
            return
        picked = self._var.get()
        try:
            new = ex.rename(e.name, name, day)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Experiment", str(exc), parent=self)
            return
        if self._on_rename is not None and new.name != e.name:
            self._on_rename(e.name, new.name)
        self._fill_list(new.name if picked == e.name else picked)

    def _delete(self, e: "ex.Experiment") -> None:
        n = ex.recordings_of(e.name)
        held = (f"\n\nIts {n} saved recording{'s' if n != 1 else ''} keep their session and "
                f"the name “{e.name}”: create the experiment again with that name to find "
                "them." if n else "")
        if not messagebox.askyesno("Delete the experiment",
                                   f"Take “{e.label}” out of the list?{held}", parent=self):
            return
        picked = self._var.get()
        ex.delete(e.name)
        if self._on_delete is not None:
            self._on_delete(e.name)
        self._fill_list(NONE if picked == e.name else picked)

    def _create(self) -> None:
        name = self.ent_name.get().strip()
        if not name:
            messagebox.showwarning("Experiment", "Type the experiment's name.", parent=self)
            return
        try:
            exp = ex.create(name, self.ent_date.get().strip())
        except (OSError, ValueError) as exc:
            messagebox.showerror("Experiment", str(exc), parent=self)
            return
        self.ent_name.delete(0, "end")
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
