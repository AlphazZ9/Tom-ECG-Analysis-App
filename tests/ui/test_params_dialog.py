# -*- coding: utf-8 -*-
"""Parameters holds the app's preferences only: the settings of the
recording open (channel, rate, crop, filters, SG options) each have one home
elsewhere, which it names, so no second copy can disagree with the first."""
from __future__ import annotations

import tkinter as tk

import pytest

ctk = pytest.importorskip("customtkinter")

from ecg.io import analyze_all_prefs  # noqa: E402
from ecg.ui.params_dialog import WHERE_ARE_THE_OTHERS, ParamsDialogMixin  # noqa: E402


def _walk(w):
    for c in w.winfo_children():
        yield c
        yield from _walk(c)


class _Root(ParamsDialogMixin, ctk.CTk):
    pass


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(analyze_all_prefs, "save", lambda d: saved.setdefault("aa", d) or True)
    saved.clear()
    try:
        r = _Root()
        r.withdraw()
    except tk.TclError:
        pytest.skip("no display")
    r.sw_artifact = ctk.CTkSwitch(r, text="auto")
    r._set_status = lambda *a, **k: None
    yield r
    try:
        r.destroy()
    except tk.TclError:
        pass


saved: dict = {}


def test_no_setting_of_the_recording_is_copied_and_their_home_is_named(root):
    before = set(root.winfo_children())
    root._open_params_dialog()
    (win,) = [w for w in root.winfo_children() if w not in before]
    widgets = list(_walk(win))
    assert not [w for w in widgets if isinstance(w, (ctk.CTkEntry, ctk.CTkComboBox))]
    texts = [str(w.cget("text")) for w in widgets if isinstance(w, ctk.CTkLabel)]
    assert WHERE_ARE_THE_OTHERS in texts
    switches = {w.cget("text"): w for w in widgets if isinstance(w, ctk.CTkSwitch)}
    assert "Open the most ECG-like channel directly" not in switches   # always, now
    switches["Auto-correct when you click Analyze all (off by default)"].select()
    next(w for w in widgets if isinstance(w, ctk.CTkButton)
         and w.cget("text") == "Apply & Close").invoke()
    assert bool(root.sw_artifact.get())
    assert set(saved["aa"]) >= {"intervals", "breathing"}


def test_the_stim_pulse_subtraction_is_on_and_can_be_switched_off(root):
    from ecg.io import detection_prefs
    label = "Subtract the stimulation pulses before detection (on by default)"
    root._subtract_stim = detection_prefs.load()["subtract_stim"]
    for wanted in (False, True):
        before = set(root.winfo_children())
        root._open_params_dialog()
        (win,) = [w for w in root.winfo_children() if w not in before]
        widgets = list(_walk(win))
        sw = next(w for w in widgets if isinstance(w, ctk.CTkSwitch) and w.cget("text") == label)
        assert bool(sw.get()) is not wanted
        sw.toggle()
        next(w for w in widgets if isinstance(w, ctk.CTkButton)
             and w.cget("text") == "Apply & Close").invoke()
        assert root._subtract_stim is wanted
        assert detection_prefs.load() == {"subtract_stim": wanted}
