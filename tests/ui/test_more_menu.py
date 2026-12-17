# -*- coding: utf-8 -*-
"""The header's ⋯ menu: grouped (Analysis, Appearance, Help) with Clear
session cache set apart in red and asking before it deletes anything."""
from __future__ import annotations

import pytest
import customtkinter as ctk


@pytest.fixture
def app():
    import tkinter as tk
    try:
        from ecg.ui.app import ECGApp
        a = ECGApp()
    except tk.TclError:
        pytest.skip("no display")
    a.update()
    yield a
    a.destroy()


def _rows(menu):
    """(kind, text) of the menu body's widgets, top to bottom."""
    out = []
    for w in menu.body.winfo_children():
        if isinstance(w, ctk.CTkButton):
            out.append(("item", w.cget("text")))
        elif isinstance(w, ctk.CTkLabel):
            out.append(("section", w.cget("text")))
        else:
            out.append(("line", ""))
    return out


def test_menu_is_grouped_with_the_destructive_entry_last(app):
    rows = _rows(app.more_menu)
    sections = [t for k, t in rows if k == "section"]
    assert sections == ["ANALYSIS", "APPEARANCE", "HELP"]
    items = [t for k, t in rows if k == "item"]
    assert items[:2] == ["Parameters…", "Reset to mouse ECG defaults"]
    assert items[-1] == "Clear session cache…"
    assert rows[-2][0] == "line"                     # set apart by a hairline
    # One style for every row: no leftover glyph icons.
    assert not any(t[:1] in "⌨↺" for t in items)


def test_shortcut_hint_and_danger_colour(app):
    from ecg.ui import theme as th
    btns = {w.cget("text"): w for w in app.more_menu.body.winfo_children()
            if isinstance(w, ctk.CTkButton)}
    assert btns["Keyboard shortcuts"].shortcut_label.cget("text") == "F1"
    assert btns["Clear session cache…"].cget("text_color") == th.RED


def test_clear_session_asks_first(app, monkeypatch):
    from tkinter import messagebox
    deleted = []
    monkeypatch.setattr(app, "_delete_session", lambda: deleted.append(1))
    app.signal.filepath = "/data/rec.mat"
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: False)
    app._confirm_clear_session()
    assert deleted == []
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: True)
    app._confirm_clear_session()
    assert deleted == [1]


def test_clear_session_without_recording_does_not_ask(app, monkeypatch):
    from tkinter import messagebox
    monkeypatch.setattr(messagebox, "askyesno",
                        lambda *a, **k: pytest.fail("asked with no recording"))
    app.signal.filepath = None
    app._confirm_clear_session()


def test_open_menu_offers_change_channel_once_a_file_is_open(app, monkeypatch):
    app._fill_recent_menu()
    assert ("item", "Change channel…") not in _rows(app.recent_menu)
    monkeypatch.setattr(app.signal, "filepath", "/tmp/rec.smr")
    called = []
    monkeypatch.setattr(app.signal_ctrl, "change_channel", lambda: called.append(1))
    app._fill_recent_menu()
    rows = _rows(app.recent_menu)
    assert rows[0] == ("item", "Change channel…")
    next(w for w in app.recent_menu.body.winfo_children()
         if isinstance(w, ctk.CTkButton) and w.cget("text") == "Change channel…").invoke()
    assert called == [1]
