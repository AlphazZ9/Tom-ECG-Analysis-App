# -*- coding: utf-8 -*-
"""
ecg.ui.ctk_compat
-----------------
Fixes for the customtkinter versions the app meets in the field.

customtkinter 6 runs a CTkButton's command on the mouse RELEASE, and only
when the button saw the pointer come in first (``_mouse_inside``, set by
``<Enter>``). On macOS with Tk 9 that ``<Enter>`` is not always sent: a
button drawn under the pointer (a popover, a rebuilt bar, a tab shown),
or after a redraw, never gets it, and the click does nothing until the
pointer leaves the button and comes back ("buttons that don't work").
customtkinter 5.2 ran the command on the press, without that check.

``apply()`` makes the release look where it happened: inside the part
clicked, it counts as inside. Nothing changes for versions without that
check (5.2: no ``_on_release``).

Every CTkScrollbar redraw (5.2 and 6) ends with ``update_idletasks()``,
and Tk calls the scrollbar's ``set`` each time the view it follows is laid
out again: each layout pass flushed every pending layout and redraw of the
whole window, from inside the one before. ``apply()`` drops that flush (Tk
draws the scrollbar at the next idle time anyway) and skips a ``set`` that
changes nothing. On macOS with Tk 9 this took 10 s off the window's
opening; Tk 9 itself still draws 20-40x slower than Tk 8.6 there, hence
the launcher's Python 3.12.11 (Tk 8.6) and the warning logged on Tk 9.
"""
from __future__ import annotations

import logging
import sys
import tkinter as tk
from typing import Any

import customtkinter as ctk  # type: ignore[import-untyped]

log = logging.getLogger("ecg")

_APPLIED = False
_OTHERS_DONE = False


def _inside(event: Any) -> bool:
    """True when the *event* (a release) happened over the widget it came to."""
    w = getattr(event, "widget", None)
    try:
        return (w is not None and 0 <= int(event.x) < int(w.winfo_width())
                and 0 <= int(event.y) < int(w.winfo_height()))
    except (tk.TclError, TypeError, ValueError, AttributeError):
        return False


def _patch_scrollbar() -> None:
    sb = ctk.CTkScrollbar
    draw, set_ = getattr(sb, "_draw", None), getattr(sb, "set", None)
    if draw is None or set_ is None or getattr(draw, "_ecg_compat", False):
        return

    def _draw(self: Any, *args: Any, **kwargs: Any) -> Any:
        canvas = getattr(self, "_canvas", None)
        if canvas is None:
            return draw(self, *args, **kwargs)
        own = canvas.__dict__.get("update_idletasks")
        canvas.update_idletasks = _no_flush      # this call only
        try:
            return draw(self, *args, **kwargs)
        finally:
            if own is not None:
                canvas.update_idletasks = own
            else:
                canvas.__dict__.pop("update_idletasks", None)

    def _set(self: Any, start_value: float, end_value: float) -> Any:
        try:
            same = (float(start_value), float(end_value)) == (
                float(self._start_value), float(self._end_value))
        except (AttributeError, TypeError, ValueError):
            same = False
        if same:
            return None
        return set_(self, start_value, end_value)

    _draw._ecg_compat = True                     # type: ignore[attr-defined]
    sb._draw, sb.set = _draw, _set


def _no_flush() -> None:
    return None


def _warn_slow_tk() -> None:
    if sys.platform == "darwin" and float(tk.TkVersion) >= 9.0:
        log.warning(
            "Tk %s on macOS draws far slower than Tk 8.6 (the app lags). "
            "Run it with Python 3.12.11 from uv (Tk 8.6), as 'Lancer ECG.command' "
            "does.", tk.TkVersion)


def apply() -> bool:
    """Patch CTkButton and CTkScrollbar once; True when the button patch
    applies to this version."""
    global _APPLIED, _OTHERS_DONE
    if not _OTHERS_DONE:
        _OTHERS_DONE = True
        _patch_scrollbar()
        _warn_slow_tk()
    btn = ctk.CTkButton
    orig = getattr(btn, "_on_release", None)
    if orig is None or _APPLIED:
        return _APPLIED
    if getattr(orig, "_ecg_compat", False):
        _APPLIED = True
        return True

    def _on_release(self: Any, event: Any = None) -> Any:
        if not getattr(self, "_mouse_inside", True) and _inside(event):
            self._mouse_inside = True
        return orig(self, event)

    _on_release._ecg_compat = True           # type: ignore[attr-defined]
    btn._on_release = _on_release
    _APPLIED = True
    log.debug("ctk_compat: CTkButton release fix applied (customtkinter %s)",
              getattr(ctk, "__version__", "?"))
    return True
