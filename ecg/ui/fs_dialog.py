"""The sampling rate of a recording whose file does not give it: asked before
anything is computed. Every interval, rate and HRV value scales with it, so
it is never assumed (not even from the file opened before)."""
from __future__ import annotations

import math
import tkinter as tk
from typing import Any, Callable, Optional

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.ui.theme import (
    FONT_HINT, FONT_SMALL, FONT_SUBSECTION, MUTED, PANEL, TEXT, button_style, input_style,
)


def parse_rate(text: str) -> "Optional[int]":
    """The rate typed (whole Hz, as the app works), None if it is not one."""
    try:
        v = float((text or "").strip().replace(",", "."))
    except ValueError:
        return None
    return int(v) if math.isfinite(v) and v >= 1 else None


def duration_text(n_samples: int, fs: "Optional[int]") -> str:
    """What the rate typed makes of the recording: the check at hand."""
    if not fs:
        return f"{n_samples:,} samples"
    s = n_samples / fs
    dur = (f"{int(s // 3600)} h {int(s % 3600 // 60):02d} min" if s >= 3600
           else f"{int(s // 60)} min {int(s % 60):02d} s" if s >= 60 else f"{s:.1f} s")
    return f"{n_samples:,} samples at {fs} Hz = a recording of {dur}"


class SamplingRateDialog(ctk.CTkToplevel):
    """Modal; *on_rate(fs)* on Use this rate, else *on_cancel()*."""

    def __init__(self, parent: Any, filename: str, channel: str, n_samples: int,
                 on_rate: "Callable[[int], None]",
                 on_cancel: "Callable[[], None]") -> None:
        super().__init__(parent)
        self.title("Sampling rate not in the file")
        self.configure(fg_color=PANEL)
        self.resizable(False, False)
        self.transient(parent.winfo_toplevel())
        self._n, self._on_rate, self._on_cancel = n_samples, on_rate, on_cancel

        ctk.CTkLabel(self, text=f"{filename}  ·  {channel}", font=FONT_SUBSECTION,
                     text_color=TEXT, anchor="w").pack(fill="x", padx=14, pady=(12, 0))
        ctk.CTkLabel(self, text="This file does not give its sampling rate. Enter the rate it was "
                                "recorded at: heart rate, intervals and HRV all depend on it.",
                     font=FONT_SMALL, text_color=MUTED, anchor="w", justify="left",
                     wraplength=420).pack(fill="x", padx=14, pady=(0, 8))
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=14)
        ctk.CTkLabel(row, text="Sampling rate (Hz)", font=FONT_SUBSECTION,
                     text_color=TEXT).pack(side="left")
        self.entry = ctk.CTkEntry(row, width=120, **input_style())
        self.entry.pack(side="left", padx=(10, 0))
        self.lbl_duration = ctk.CTkLabel(self, text=duration_text(n_samples, None),
                                         font=FONT_HINT, text_color=MUTED, anchor="w")
        self.lbl_duration.pack(fill="x", padx=14, pady=(4, 0))

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=14, pady=(14, 12))
        self.btn_use = ctk.CTkButton(bar, text="Use this rate", width=0, command=self._ok,
                                     state="disabled", **button_style("primary"))
        self.btn_use.pack(side="right")
        ctk.CTkButton(bar, text="Cancel", width=0, command=self._cancel,
                      **button_style("secondary")).pack(side="right", padx=(0, 6))
        self.entry.bind("<KeyRelease>", lambda _e: self.refresh())
        self.bind("<Return>", lambda _e: self._ok())
        self.bind("<Escape>", lambda _e: self._cancel())
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.after(10, self._modal)

    def _modal(self) -> None:
        try:
            self.lift()
            self.grab_set()
            self.entry.focus_set()
        except tk.TclError:
            pass    # not viewable yet / closed

    def refresh(self) -> None:
        fs = parse_rate(self.entry.get())
        self.lbl_duration.configure(text=duration_text(self._n, fs))
        self.btn_use.configure(state="normal" if fs else "disabled")

    def _ok(self) -> None:
        fs = parse_rate(self.entry.get())
        if fs is None:
            return
        self.destroy()
        self._on_rate(fs)

    def _cancel(self) -> None:
        self.destroy()
        self._on_cancel()
