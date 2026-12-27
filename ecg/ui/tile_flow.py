# -*- coding: utf-8 -*-
"""
ecg.ui.tile_flow
----------------
A strip of stat tiles that always shows its texts whole: each tile gets at
least the width of its title and of its value with the unit, the explanation
under them wraps in the tile, and the tiles go on a second row (a third...)
when the strip is too narrow for one.

``rows()`` and ``share()`` are the arithmetic, without Tk.
"""
from __future__ import annotations

import logging
import math
import tkinter as tk
from typing import Any, Optional, Sequence

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.ui.theme import (
    FONT_HINT, FONT_KPI_LABEL, FONT_KPI_VALUE, MUTED, TEXT, cell_style,
)

log = logging.getLogger("ecg")

GAP = 6             # px between two tiles
PAD = 10            # px between a tile's side and its texts
NOTE_MIN = 150      # px: an explanation is not wrapped narrower than this


def _greedy(mins: "Sequence[int]", width: int, gap: int) -> "list[list[int]]":
    out: "list[list[int]]" = []
    used = 0
    for i, m in enumerate(mins):
        if out and used + gap + m <= width:
            out[-1].append(i)
            used += gap + m
        else:
            out.append([i])
            used = m
    return out


def rows(mins: "Sequence[int]", width: int, gap: int = GAP) -> "list[list[int]]":
    """The tiles (their indices, in order) of each row: as few rows as the
    *mins* widths allow in *width*, then as even as possible."""
    best = _greedy(mins, width, gap)
    lo, hi = max(mins, default=0), width
    while lo < hi:                  # the narrowest strip with as many rows
        mid = (lo + hi) // 2
        got = _greedy(mins, mid, gap)
        if len(got) <= len(best):
            best, hi = got, mid
        else:
            lo = mid + 1
    return best


def share(mins: "Sequence[int]", wants: "Sequence[int]", width: int,
          gap: int = GAP) -> "list[int]":
    """The widths of one row's tiles, filling *width*: the room left over the
    *mins* goes first to the tiles that *want* more, then to all alike."""
    n = len(mins)
    out = list(mins)
    left = max(0, width - gap * (n - 1) - sum(mins))
    lack = [max(0, w - m) for m, w in zip(mins, wants)]
    total = sum(lack)
    if total:
        give = min(left, total)
        out = [m + give * k // total for m, k in zip(mins, lack)]
        left = max(0, width - gap * (n - 1) - sum(out))
    return [w + left // n + (1 if i < left % n else 0) for i, w in enumerate(out)]


class Tile(ctk.CTkFrame):
    """A title, a value with its unit, and an explanation under them."""

    def __init__(self, master: Any, title: str, unit: str = "",
                 note_min: int = NOTE_MIN) -> None:
        super().__init__(master, **cell_style())
        self.note_min = note_min
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self.title_label = ctk.CTkLabel(self, text=title, font=FONT_KPI_LABEL,
                                        text_color=MUTED, anchor="w", height=14)
        self.title_label.grid(row=0, column=0, columnspan=2, sticky="w", padx=PAD, pady=(6, 0))
        self.value_label = ctk.CTkLabel(self, text="—", font=FONT_KPI_VALUE,
                                        text_color=TEXT, anchor="w", height=22, width=0)
        self.value_label.grid(row=1, column=0, sticky="w", padx=(PAD, 4), pady=(0, 6))
        self.unit_label = ctk.CTkLabel(self, text=unit, font=FONT_HINT, text_color=MUTED,
                                       anchor="w", height=22, width=0)
        self.unit_label.grid(row=1, column=1, sticky="w", padx=(0, PAD), pady=(0, 6))
        self.note_label = ctk.CTkLabel(self, text="", font=FONT_HINT, text_color=MUTED,
                                       anchor="nw", justify="left", height=14, width=0)

    def set_note(self, text: str) -> None:
        self.note_label.configure(text=text)
        if text:
            self.note_label.grid(row=2, column=0, columnspan=2, sticky="nw",
                                 padx=PAD, pady=(0, 6))
        else:
            self.note_label.grid_forget()

    def widths(self) -> "tuple[int, int]":
        """(the least width that cuts nothing, the width with the explanation
        unwrapped), in screen px."""
        s = float(self._get_widget_scaling())
        # The text inside each CTkLabel: it knows its size at once, the
        # CTkLabel around it only once Tk has laid it out.
        title, value, unit, note = (
            int(w._label.winfo_reqwidth()) for w in
            (self.title_label, self.value_label, self.unit_label, self.note_label))
        least = max(title + round(2 * PAD * s), value + unit + round((2 * PAD + 4) * s))
        want = least
        text = self.note_label.cget("text")
        if text:
            from tkinter import font as tkfont
            f = tkfont.Font(root=self, font=self.note_label._label.cget("font"))
            full = max(f.measure(line) for line in text.split("\n"))
            want = max(least, full + round((2 * PAD + 4) * s))
            least = max(least, min(want, round((self.note_min + 2 * PAD) * s)))
        return least + 2, want + 2      # + 2: the rounding of the scaled margins

    def wrap(self, width: int) -> None:
        """Wrap the explanation for a tile *width* screen px wide."""
        s = float(self._get_widget_scaling())
        at = max(40, int(width / s) - 2 * PAD - 2)
        if self.note_label.cget("wraplength") != at:
            self.note_label.configure(wraplength=at)


class TileFlow(ctk.CTkFrame):
    """The strip: add() the tiles, then refit() after changing their texts.

    It takes the width it is given and never asks for one: the tiles are in a
    frame placed inside it, which only passes its height on. Asking for the
    width just laid out (or a few px more, the time the texts wrap again), it
    moved the size of a window that follows its content, which laid the tiles
    out again, without end: the window froze."""

    def __init__(self, master: Any) -> None:
        super().__init__(master, fg_color="transparent", width=1, height=1)
        self._inner = ctk.CTkFrame(self, fg_color="transparent", width=1, height=1)
        self._inner.place(x=0, y=0, relwidth=1.0)
        self._inner.bind("<Configure>", lambda _e: self._follow_height())
        self.tiles: "list[Tile]" = []
        self.layout_rows: "list[list[int]]" = []
        self._done: "Optional[tuple]" = None
        self._job: "Optional[str]" = None
        self._ncol = 0
        self.bind("<Configure>", lambda _e: self.refit())

    def add(self, title: str, unit: str = "", note_min: int = NOTE_MIN) -> Tile:
        t = Tile(self._inner, title, unit, note_min)
        t.grid(row=0, column=len(self.tiles), sticky="nsew")
        self.tiles.append(t)
        return t

    def _follow_height(self) -> None:
        h = math.ceil(self._inner.winfo_height() / float(self._get_widget_scaling()))
        if h != self.cget("height"):
            self.configure(height=h)

    def refit(self) -> None:
        """Lay the tiles out again, once, when Tk is next idle."""
        if self._job is None:
            self._job = self.after_idle(self._fit)

    def destroy(self) -> None:
        if self._job is not None:
            try:
                self.after_cancel(self._job)
            except (tk.TclError, ValueError):
                log.debug("tiles: layout job already gone", exc_info=True)
            self._job = None
        super().destroy()

    def _fit(self) -> None:
        self._job = None
        # The strip's own width, never an event's (see compare_segments._rewrap).
        width = int(self.winfo_width())
        if width < 50 or not self.tiles:        # not on screen yet
            return
        sizes = [t.widths() for t in self.tiles]
        # The same width and texts: nothing to do. The layout below changes
        # the height, whose <Configure> comes back here and stops.
        if self._done == (width, sizes):
            return
        self._done = (width, sizes)
        s = float(self._get_widget_scaling())
        gap = round(GAP * s)
        mins, wants = [a for a, _b in sizes], [b for _a, b in sizes]
        self.layout_rows = rows(mins, width, gap)
        spans = []                      # (tile, row, left, right), in px
        for r, row in enumerate(self.layout_rows):
            x = 0
            for i, w in zip(row, share([mins[i] for i in row], [wants[i] for i in row],
                                       width, gap)):
                spans.append((i, r, x, x + w))
                x += w + gap
        # One grid for all the rows: a column between any two tile sides.
        edges = sorted({e for _i, _r, a, b in spans for e in (a, b)})
        for c in range(max(self._ncol, len(edges) - 1)):
            self._inner.grid_columnconfigure(
                c, minsize=edges[c + 1] - edges[c] if c < len(edges) - 1 else 0)
        self._ncol = len(edges) - 1
        for i, r, a, b in spans:
            t = self.tiles[i]
            t.wrap(b - a)
            t.grid(row=r, column=edges.index(a), columnspan=edges.index(b) - edges.index(a),
                   sticky="nsew", pady=(0 if r == 0 else GAP, 0))
