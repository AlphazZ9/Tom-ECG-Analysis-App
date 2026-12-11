# -*- coding: utf-8 -*-
"""
ecg.ui.popover
--------------
Popover: a panel floating over the main window under the control that opened
it (the file chip, the Filters chip, the header's ⋯, Report > More...).

Its widgets are built once with the window and only shown or hidden, so every
setting it holds exists from startup: a session saves and restores it, and the
controllers write to it, whether it is open or not. A click outside it or
Escape closes it; a second click on its anchor closes it too.
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

import customtkinter as ctk  # type: ignore[import-untyped]
import tkinter as tk

from ecg.ui.theme import (
    CARD, BORDER, BORDER2, TEXT, MUTED, SPACE_XS, SPACE_S, SPACE_M, FONT_SIDEBAR_HDR,
    FONT_BTN_SEC,
)

log = logging.getLogger("ecg")

_GAP = 4         # px between the anchor and the panel
_MARGIN = 8      # px kept free at the window's edges


def _inside(widget_path: str, container) -> bool:
    """True when the Tk path *widget_path* is *container* or one of its children."""
    try:
        own = str(container)
    except Exception:
        return False
    return widget_path == own or widget_path.startswith(own + ".")


class Popover(ctk.CTkFrame):
    """Floating panel with a title row; content goes in ``.body``.

    *root* is the toplevel it floats over (placed, not a separate window, so it
    moves and themes with it). *on_open* runs before each opening, for content
    that follows the app's state (the recent files list).
    """

    def __init__(self, root, title: str = "", on_open: "Optional[Callable[[], None]]" = None,
                 width: int = 0) -> None:
        super().__init__(root, fg_color=CARD, corner_radius=8, border_width=1,
                         border_color=BORDER2)
        self._host = root
        self._anchor = None
        self._on_open = on_open
        self._is_open = False
        if title:
            head = ctk.CTkFrame(self, fg_color="transparent")
            head.pack(fill="x", padx=SPACE_M, pady=(SPACE_S, 0))
            ctk.CTkLabel(head, text=title.upper(), font=FONT_SIDEBAR_HDR, text_color=MUTED,
                         anchor="w").pack(side="left")
            ctk.CTkButton(head, text="✕", width=26, height=22, font=FONT_BTN_SEC,
                          fg_color="transparent", hover_color=BORDER, text_color=MUTED,
                          corner_radius=6, command=self.close).pack(side="right")
        self.body = ctk.CTkFrame(self, fg_color="transparent", width=width or 200, height=10)
        self.body.pack(fill="both", expand=True, padx=SPACE_M, pady=(SPACE_XS, SPACE_M))
        _register(root, self)

    # ── open / close ─────────────────────────────────────────────

    def is_open(self) -> bool:
        return self._is_open

    def open(self, anchor=None) -> None:
        """Show under *anchor* (the last one when None), kept inside the window."""
        if anchor is not None:
            self._anchor = anchor
        if self._on_open is not None:
            self._on_open()
        for other in _popovers(self._host):
            if other is not self and other.is_open():
                other.close()
        self._is_open = True
        self._place()
        self.lift()

    def close(self) -> None:
        if self._is_open:
            self._is_open = False
            self.place_forget()

    def toggle(self, anchor=None) -> None:
        if self._is_open:
            self.close()
        else:
            self.open(anchor)

    def _place(self) -> None:
        """Under the anchor's left edge, moved left / up when it would leave
        the window. place() takes unscaled CTk units; winfo_* returns pixels."""
        root = self._host
        root.update_idletasks()
        x = y = _MARGIN
        if self._anchor is not None:
            try:
                x = self._anchor.winfo_rootx() - root.winfo_rootx()
                y = self._anchor.winfo_rooty() - root.winfo_rooty() + self._anchor.winfo_height() + _GAP
            except tk.TclError:
                log.debug("popover anchor gone; placed at the margin", exc_info=True)
        scale = self._get_widget_scaling()
        self.place(x=x / scale, y=y / scale)
        self.update_idletasks()
        w, h = self.winfo_reqwidth(), self.winfo_reqheight()
        x = max(_MARGIN, min(x, root.winfo_width() - w - _MARGIN))
        y = max(_MARGIN, min(y, root.winfo_height() - h - _MARGIN))
        self.place(x=x / scale, y=y / scale)

    def _outside_click(self, widget_path: str) -> None:
        if not self._is_open:
            return
        if _inside(widget_path, self):
            return
        # A click on the anchor: its own command toggles the popover.
        if self._anchor is not None and _inside(widget_path, self._anchor):
            return
        self.close()


# ── one binding per toplevel, shared by its popovers ────────────────────────
# Bound once (add="+") and never unbound: tkinter's unbind(seq, funcid) drops
# every binding of the sequence on some versions. Popovers destroyed by a UI
# rebuild leave the list on the next event.

def _popovers(root) -> "list[Popover]":
    found = getattr(root, "_ecg_popovers", [])
    alive = [p for p in found if _exists(p)]
    root._ecg_popovers = alive
    return alive


def _exists(p: Popover) -> bool:
    try:
        return bool(p.winfo_exists())
    except Exception:
        return False


def _register(root, popover: Popover) -> None:
    _popovers(root).append(popover)
    if getattr(root, "_ecg_popover_bound", False):
        return
    root._ecg_popover_bound = True

    def _click(event) -> None:
        path = str(event.widget)
        for p in _popovers(root):
            p._outside_click(path)

    def _escape(_event) -> None:
        for p in _popovers(root):
            p.close()

    root.bind("<Button-1>", _click, add="+")
    root.bind("<Escape>", _escape, add="+")


def close_all(root) -> None:
    for p in _popovers(root):
        p.close()


def menu_button(parent, text: str, command: Callable[[], None], *,
                shortcut: str = "", danger: bool = False) -> ctk.CTkButton:
    """A full-width flat row of a popover used as a menu.

    *shortcut* is shown muted at the row's right end (clicks on it still run
    *command*); *danger* paints the text red, for an action that throws
    something away. Colours are read from ecg.ui.theme at call time, so a
    menu rebuilt after Light / dark follows the new theme.
    """
    from ecg.ui import theme as th
    btn = ctk.CTkButton(parent, text=text, anchor="w", height=30, font=th.FONT_BTN_SEC,
                        fg_color="transparent", hover_color=th.BORDER,
                        text_color=th.RED if danger else th.TEXT,
                        corner_radius=6, command=command)
    btn.pack(fill="x", pady=(0, SPACE_XS))
    if shortcut:
        hint = ctk.CTkLabel(btn, text=shortcut, font=th.FONT_SMALL, text_color=th.MUTED,
                            fg_color="transparent", height=20)
        hint.place(relx=1.0, rely=0.5, x=-SPACE_M, anchor="e")
        # The label sits over the button: pass clicks and hover through.
        hint.bind("<Button-1>", lambda _e: btn.invoke())
        for seq, name in (("<Enter>", "_on_enter"), ("<Leave>", "_on_leave")):
            handler = getattr(btn, name, None)
            if handler is not None:
                hint.bind(seq, lambda _e, h=handler: h())
        btn.shortcut_label = hint
    return btn


def menu_section(parent, title: str, *, first: bool = False) -> ctk.CTkLabel:
    """A small muted uppercase heading over a group of menu rows, with a
    hairline above it unless it opens the menu (*first*)."""
    from ecg.ui import theme as th
    if not first:
        menu_separator(parent)
    lbl = ctk.CTkLabel(parent, text=title.upper(), font=th.FONT_MICRO, text_color=th.MUTED,
                       anchor="w", height=18)
    lbl.pack(fill="x", padx=(SPACE_S + 2, 0), pady=(0, SPACE_XS))
    return lbl


def menu_separator(parent) -> ctk.CTkFrame:
    """A hairline between two groups of menu rows."""
    from ecg.ui import theme as th
    line = ctk.CTkFrame(parent, height=1, fg_color=th.BORDER2, corner_radius=0)
    line.pack(fill="x", pady=(SPACE_S, SPACE_S))
    return line


def help_button(parent, title: str, text: str, *, side: "str | None" = "right",
                padx=(4, 0)) -> ctk.CTkButton:
    """A small "?" button in *parent* opening a Popover with *text*: the
    place for explanations read once (how to read a plot, what a mark
    means) that would otherwise sit on screen under every result.

    side=None leaves the button unplaced (for a grid layout).
    The Popover is kept on the button as ``.help_popover`` (its body can
    take more widgets) and the text label as ``.help_label``.
    """
    from ecg.ui.theme import button_style, FONT_HINT, FONT_SMALL
    pop = Popover(parent.winfo_toplevel(), title=title)
    lbl = ctk.CTkLabel(pop.body, text=text, font=FONT_HINT, text_color=TEXT, anchor="w",
                       justify="left", wraplength=480)
    lbl.pack(fill="x")
    btn = ctk.CTkButton(parent, text="?", width=26,
                        **button_style("secondary", height=26, font=FONT_SMALL,
                                       corner_radius=13))
    btn.configure(command=lambda: pop.toggle(btn))
    if side is not None:
        btn.pack(side=side, padx=padx)
    btn.help_popover = pop
    btn.help_label = lbl
    return btn
