"""customtkinter 6 ran a button's command on release only after an <Enter>,
which macOS / Tk 9 does not always send: the click was lost."""
from __future__ import annotations

import tkinter as tk
from types import SimpleNamespace

import pytest

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.ui import ctk_compat


@pytest.fixture
def root():
    try:
        r = ctk.CTk()
    except tk.TclError:
        pytest.skip("no display")
    yield r
    r.destroy()


def test_a_release_on_the_button_clicks_it_without_an_enter_first(root):
    if not hasattr(ctk.CTkButton, "_on_release"):
        pytest.skip("this customtkinter runs the command on the press")
    assert ctk_compat.apply() and ctk_compat.apply()          # once, idempotent
    hits = []
    b = ctk.CTkButton(root, text="Go", command=lambda: hits.append(1))
    b.pack(padx=20, pady=20)
    root.update()
    c = b._canvas
    b._mouse_inside = False                       # no <Enter> came
    b._on_release(SimpleNamespace(widget=c, x=c.winfo_width() // 2, y=c.winfo_height() // 2))
    assert hits == [1]
    # released outside (dragged off): no click
    b._mouse_inside = False
    b._on_release(SimpleNamespace(widget=c, x=c.winfo_width() + 30, y=5))
    assert hits == [1]
    # disabled: no click
    b.configure(state="disabled")
    b._on_release(SimpleNamespace(widget=c, x=3, y=3))
    assert hits == [1]


def test_a_scrollbar_redraw_no_longer_flushes_the_whole_window(root):
    """Each CTkScrollbar redraw ran update_idletasks(): every layout pass
    flushed the whole window from inside the one before (35 s to open the
    window on macOS / Tk 9). A set that changes nothing is skipped."""
    ctk_compat.apply()
    sb = ctk.CTkScrollbar(root)
    sb.pack()
    root.update()
    flushes = []
    sb._canvas.update_idletasks = lambda: flushes.append(1)   # the old flush
    draws = []
    orig = type(sb)._draw
    sb._draw = lambda *a, **k: (draws.append(1), orig(sb, *a, **k))
    sb.set(0.0, 0.5)
    assert draws == [1] and flushes == []
    assert sb.get() == (0.0, 0.5)
    sb.set(0.0, 0.5)                                # nothing changes
    assert draws == [1]
    sb.set(0.25, 0.75)
    assert draws == [1, 1] and sb.get() == (0.25, 0.75)
    # our stand-in is back after each redraw
    assert sb._canvas.update_idletasks() is None and flushes == [1]


def test_the_tcl_library_is_found_from_a_venv(monkeypatch, tmp_path):
    """uv's Python <= 3.12.11 (Tk 8.6, which the macOS launcher installs)
    looks for init.tcl beside the venv: main() points Tcl at the base
    install's library, only when it is there and nothing set it."""
    import os
    import sys
    from ecg.__main__ import _point_tcl_at_its_library
    base = tmp_path / "py"
    (base / "lib" / f"tcl{tk.TclVersion}").mkdir(parents=True)
    (base / "lib" / f"tcl{tk.TclVersion}" / "init.tcl").write_text("")
    (base / "lib" / f"tk{tk.TkVersion}").mkdir(parents=True)
    (base / "lib" / f"tk{tk.TkVersion}" / "tk.tcl").write_text("")
    monkeypatch.setattr(sys, "base_prefix", str(base))
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    # Set first: deleting a variable that is not there records nothing to put
    # back, and the made-up library stayed for the rest of the run, where no
    # Tk window could open any more.
    monkeypatch.setenv("TCL_LIBRARY", "")
    monkeypatch.delenv("TCL_LIBRARY")
    monkeypatch.setenv("TK_LIBRARY", "/somewhere/else")
    _point_tcl_at_its_library()
    assert os.environ["TCL_LIBRARY"] == str(base / "lib" / f"tcl{tk.TclVersion}")
    assert os.environ["TK_LIBRARY"] == "/somewhere/else"          # left alone
    monkeypatch.delenv("TCL_LIBRARY")
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "nothing"))
    _point_tcl_at_its_library()
    assert "TCL_LIBRARY" not in os.environ
