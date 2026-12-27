"""Suggest annotations opens from the Annotations window, which holds the
grab: Tk on macOS drops the clicks of any toplevel but the one holding it."""
from __future__ import annotations

import time
import tkinter as tk
from types import SimpleNamespace as NS

import pytest

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.io import marker_prefs
from ecg.ui import annotation_suggest_dialog as asd


@pytest.fixture
def windows(monkeypatch, tmp_path):
    """(the window holding the grab, the suggestions opened from it)."""
    try:
        root = ctk.CTk()
    except tk.TclError:
        pytest.skip("no display")
    monkeypatch.setattr(marker_prefs, "PREFS_PATH", tmp_path / "prefs.json")
    found = [{"t_start": 10.0, "t_end": 11.0, "label": "Keyboard '0'", "source": "Keyboard",
              "code": "0"},
             {"t_start": 60.0, "t_end": 61.0, "label": "rec (1 pulse)", "source": "rec"}]
    monkeypatch.setattr(asd, "collect", lambda *a: (found, ["Keyboard", "rec"], {"0": 1}))
    app = NS(signal=NS(filepath="x.smr", channel="ECG", crop=None), _time=None,
             analysis=NS(annotations=[]))
    manager = ctk.CTkToplevel(root)
    manager.grab_set()
    dlg = asd.AnnotationSuggestDialog(manager, app, lambda anns: None)
    for _ in range(100):
        root.update()
        if dlg._rows:
            break
        time.sleep(0.02)
    yield manager, dlg
    root.destroy()


def _boxes(parent):
    out = [w for w in parent.winfo_children() if isinstance(w, ctk.CTkCheckBox)]
    for w in parent.winfo_children():
        if not isinstance(w, ctk.CTkCheckBox):
            out += _boxes(w)
    return out


def _click(box):
    box._canvas.event_generate("<Button-1>", x=5, y=5)
    box.update()


def test_the_window_takes_the_grab_and_gives_it_back(windows):
    manager, dlg = windows
    assert dlg.grab_current() is dlg
    dlg.destroy()
    assert manager.grab_current() is manager


def test_closing_both_windows_at_once_is_no_error(windows):
    manager, _dlg = windows
    manager.destroy()
    assert manager.master.grab_current() is None


def test_a_click_unticks_a_suggestion_a_channel_and_a_key(windows):
    _manager, dlg = windows
    _click(_boxes(dlg._list)[0])
    assert [v.get() for v, _e, _s in dlg._rows] == [False, True]
    _click(_boxes(dlg._chan_row)[1])
    assert marker_prefs.load_ignored_channels() == {"rec"}
    assert [s["source"] for _v, _e, s in dlg._rows] == ["Keyboard"]
    _click(_boxes(dlg._chan_row)[1])                # the row was rebuilt: tick it again
    assert marker_prefs.load_ignored_channels() == set() and len(dlg._rows) == 2
    _click(_boxes(dlg._keys_row)[0])
    assert marker_prefs.load_ignored_keys() == {"0"}
    assert [s["source"] for _v, _e, s in dlg._rows] == ["rec"]
