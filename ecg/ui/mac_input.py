# -*- coding: utf-8 -*-
"""
ecg.ui.mac_input
----------------
What a mouse, a trackpad and the keyboard send differently on a Mac
(Tk 8.6, read in its macosx/ sources):

* the right button is Button-2 (Button-3 is the middle one, the other way
  round from Windows and Linux), and Ctrl+click means a right-click;
* the shortcuts use ⌘ (Command), not Ctrl;
* a trackpad has no notches: one swipe sends dozens of <MouseWheel> events
  of any size, and a sideways one sends them too, with the Shift bit set.
  Zooming once per event jumped from an hour to a few beats in one swipe.

Off a Mac every function here gives what the app did before.
"""
from __future__ import annotations

import sys
import time
import tkinter as tk
from typing import Any, Callable, Optional

IS_MAC = sys.platform == "darwin"

_SHIFT = 0x0001
_CONTROL = 0x0004


def right_click_sequences() -> "list[str]":
    """The Tk events that mean "right-click" here."""
    if IS_MAC:
        return ["<Button-3>", "<Button-2>", "<Control-Button-1>"]
    return ["<Button-3>"]


def reset_click_sequences() -> "list[str]":
    """The middle click; on a Mac also Option+click (a trackpad has no
    middle button)."""
    if IS_MAC:
        middle = "<Button-3>" if float(tk.TkVersion) < 8.7 else "<Button-2>"
        return [middle, "<Option-Button-1>"]
    return ["<Button-2>"]


RESET_CLICK = "⌥-click" if IS_MAC else "middle-click"


def is_ctrl_click(event: Any) -> bool:
    """A left click with Ctrl held, on a Mac: a right-click."""
    if not IS_MAC or getattr(event, "num", None) != 1:
        return False
    state = getattr(event, "state", 0)
    return isinstance(state, int) and bool(state & _CONTROL)


def keys(text: str) -> str:
    """*text* with its shortcuts as this system writes them (Ctrl+S -> ⌘S).
    Ctrl+M stays: ⌘M minimises the window on a Mac."""
    if not IS_MAC:
        return text
    return (text.replace("Ctrl+M", "\0").replace("Ctrl+Shift+", "⇧⌘")
            .replace("Ctrl+Y", "⇧⌘Z").replace("Ctrl+", "⌘").replace("\0", "Ctrl+M"))


def bind_command(widget: Any, letter: str, callback: "Callable[[Any], Any]",
                 shift: bool = False) -> None:
    """On a Mac, ⌘ + *letter* (⇧⌘ with *shift*) runs *callback*, as Ctrl
    does. Both cases of the letter: caps lock changes the one Tk reports."""
    if not IS_MAC:
        return
    mods = "Shift-Command" if shift else "Command"
    for k in (letter.lower(), letter.upper()):
        widget.bind(f"<{mods}-Key-{k}>", callback)


class WheelGate:
    """Turns a trackpad's stream of wheel events into notches.

    The first event of a gesture is one notch, so a wheel turned one click
    answers at once; then one per UNITS of movement, MIN_GAP_S apart at
    least, whatever the acceleration. A pause or a change of direction
    starts a new gesture. Sideways movement is never a notch."""

    UNITS = 3
    MIN_GAP_S = 0.1
    PAUSE_S = 0.2

    def __init__(self) -> None:
        self._sum = 0.0
        self._sign = 0
        self._last_event = float("-inf")
        self._last_notch = float("-inf")

    def notch(self, event: Any, now: "Optional[float]" = None) -> bool:
        """Whether *event* is a step of the zoom."""
        if not IS_MAC:
            return True
        delta = float(getattr(event, "delta", 0) or 0)
        state = getattr(event, "state", 0)
        if delta == 0 or (isinstance(state, int) and state & _SHIFT):
            return False
        now = time.monotonic() if now is None else now
        sign = 1 if delta > 0 else -1
        new = sign != self._sign or now - self._last_event > self.PAUSE_S
        self._last_event, self._sign = now, sign
        self._sum = 0.0 if new else self._sum + abs(delta)
        if not new and (self._sum < self.UNITS or now - self._last_notch < self.MIN_GAP_S):
            return False
        self._sum, self._last_notch = 0.0, now
        return True


WHEEL = WheelGate()          # one pointer, one gesture at a time
