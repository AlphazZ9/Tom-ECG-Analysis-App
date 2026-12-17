"""Channel choice when a recording is opened: no channel name is assumed (the
app used to look for one called "ECG"). The file's channels are listed, the
analysable ones to pick from (the one that looks most like an ECG on top),
the others greyed out with the reason they cannot be analysed."""
from __future__ import annotations

import tkinter as tk
from typing import Any, Callable, Optional

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.ui.theme import (
    FONT_HINT, FONT_SMALL, FONT_SUBSECTION, LIGHT, MUTED, PANEL, TEXT, button_style,
    combo_style,
)

# ECG-likeness (loaders._ecg_likeness) above which a channel is said to look
# like an ECG: a mouse ECG scores 100+ on 20 s, other signals 0-5.
ECG_LIKE_SCORE = 20.0


def _fmt_duration(s: "Optional[float]") -> str:
    if s is None:
        return ""
    if s >= 3600:
        return f"{int(s // 3600)} h {int(s % 3600 // 60):02d} min"
    if s >= 60:
        return f"{int(s // 60)} min {int(round(s % 60)):02d} s"
    return f"{s:.1f} s"


def describe(entry: dict) -> str:
    """One line of what the channel holds: rate, duration, ECG look."""
    parts = []
    if entry.get("fs"):
        parts.append(f"{entry['fs']:g} Hz")
    else:
        parts.append(f"{entry['n']:,} samples (rate not in the file)")
    dur = _fmt_duration(entry.get("duration_s"))
    if dur:
        parts.append(dur)
    if not entry.get("analysable"):
        parts.append(f"cannot be analysed: {entry.get('reason') or '?'}")
    elif entry.get("ecg_score", 0.0) >= ECG_LIKE_SCORE:
        parts.append("looks like an ECG")
    return "  ·  ".join(parts)


def preselect(choices: "list[dict]", current: str = "") -> "Optional[str]":
    """The channel ticked when the dialog opens: the one entered in the
    Channel field when the file has it (same rig as the last file), else the
    first analysable (the most ECG-like)."""
    ok = [c["name"] for c in choices if c.get("analysable")]
    cur = (current or "").strip().lower()
    for name in ok:
        if cur and name.lower() == cur:
            return name
    return ok[0] if ok else None


# The experiment list of the dialog (*experiments* given): no experiment,
# one of this computer's, or a new one (the experiment dialog opens after).
EXP_NONE = "No experiment (isolated recording)"
EXP_NEW = "New experiment…"


def experiment_values(experiments: "list[Any]") -> "list[str]":
    """The entries of the Experiment list: the known ones (last used first),
    then no experiment and a new one."""
    return [e.label for e in experiments] + [EXP_NONE, EXP_NEW]


class ChannelChoiceDialog(ctk.CTkToplevel):
    """Modal list of the file's channels; *on_choose(name)* on Load, nothing
    on Cancel (then *on_cancel()* when given). With *experiments* (the
    experiments of this computer), the recording's experiment is chosen in
    the same window: *on_experiment(choice)* is called before *on_choose*,
    *choice* an experiment's name, EXP_NONE or EXP_NEW."""

    def __init__(self, parent: Any, filename: str, choices: "list[dict]",
                 on_choose: "Callable[[str], None]",
                 on_cancel: "Optional[Callable[[], None]]" = None,
                 current: str = "",
                 experiments: "Optional[list[Any]]" = None,
                 experiment_current: str = "",
                 on_experiment: "Optional[Callable[[str], None]]" = None) -> None:
        super().__init__(parent)
        self.title("Choose the channel to analyse")
        self.configure(fg_color=PANEL)
        self.resizable(False, False)
        self.transient(parent.winfo_toplevel())
        self._on_choose, self._on_cancel = on_choose, on_cancel
        self._var = tk.StringVar(value=preselect(choices, current) or "")

        ctk.CTkLabel(self, text=filename, font=FONT_SUBSECTION, text_color=TEXT,
                     anchor="w").pack(fill="x", padx=14, pady=(12, 0))
        ctk.CTkLabel(self, text="Which channel holds the signal to analyse?",
                     font=FONT_SMALL, text_color=MUTED, anchor="w"
                     ).pack(fill="x", padx=14, pady=(0, 8))
        box = ctk.CTkFrame(self, fg_color="transparent")
        box.pack(fill="x", padx=14)
        self.radios: "dict[str, ctk.CTkRadioButton]" = {}
        for c in choices:
            ok = bool(c.get("analysable"))
            rb = ctk.CTkRadioButton(box, text=c["name"], value=c["name"],
                                    variable=self._var, font=FONT_SUBSECTION,
                                    state="normal" if ok else "disabled",
                                    text_color=TEXT, text_color_disabled=LIGHT)
            rb.pack(anchor="w", pady=(6, 0))
            ctk.CTkLabel(box, text=describe(c), font=FONT_HINT,
                         text_color=MUTED if ok else LIGHT, anchor="w"
                         ).pack(anchor="w", padx=(28, 0))
            self.radios[c["name"]] = rb

        # The recording's experiment, in the same window (one question less).
        self._on_experiment = on_experiment
        self._exp_by_label: "dict[str, str]" = {}
        self.cb_experiment: "Optional[ctk.CTkComboBox]" = None
        if experiments is not None:
            self._exp_by_label = {e.label: e.name for e in experiments}
            values = experiment_values(experiments)
            pick = EXP_NONE
            cur = (experiment_current or "").strip().casefold()
            for e in experiments:
                if cur and e.name.strip().casefold() == cur:
                    pick = e.label
                    break
            else:
                if experiments and not cur:
                    pick = experiments[0].label        # the last used
            exp_row = ctk.CTkFrame(self, fg_color="transparent")
            exp_row.pack(fill="x", padx=14, pady=(14, 0))
            ctk.CTkLabel(exp_row, text="Experiment", font=FONT_SUBSECTION, text_color=TEXT,
                         anchor="w").pack(side="left")
            self.cb_experiment = ctk.CTkComboBox(exp_row, width=300, values=values,
                                                 state="readonly", **combo_style())
            self.cb_experiment.set(pick)
            self.cb_experiment.pack(side="left", padx=(10, 0))
            ctk.CTkLabel(self, text="The Group tab builds a comparison from the mice of "
                                    "an experiment (From an experiment…).",
                         font=FONT_HINT, text_color=MUTED, anchor="w"
                         ).pack(fill="x", padx=14, pady=(2, 0))

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=14, pady=(14, 12))
        self.btn_load = ctk.CTkButton(bar, text="Load channel", width=0,
                                      command=self._ok, **button_style("primary"))
        self.btn_load.pack(side="right")
        ctk.CTkButton(bar, text="Cancel", width=0, command=self._cancel,
                      **button_style("secondary")).pack(side="right", padx=(0, 6))
        if not self._var.get():
            self.btn_load.configure(state="disabled")
        self.bind("<Return>", lambda _e: self._ok())
        self.bind("<Escape>", lambda _e: self._cancel())
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.after(10, self._modal)

    def _modal(self) -> None:
        try:
            self.lift()
            self.focus_force()
            self.grab_set()
        except tk.TclError:
            pass    # not viewable yet / closed

    def chosen(self) -> str:
        return self._var.get()

    def chosen_experiment(self) -> "Optional[str]":
        """The experiment chosen (its name, EXP_NONE or EXP_NEW); None when
        the dialog does not ask for it."""
        if self.cb_experiment is None:
            return None
        label = self.cb_experiment.get()
        return self._exp_by_label.get(label, label)

    def _ok(self) -> None:
        name = self._var.get()
        if not name:
            return
        exp = self.chosen_experiment()
        self.destroy()
        if exp is not None and self._on_experiment is not None:
            self._on_experiment(exp)
        self._on_choose(name)

    def _cancel(self) -> None:
        self.destroy()
        if self._on_cancel is not None:
            self._on_cancel()
