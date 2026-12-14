"""Opening a file no longer looks for a channel named "ECG": the first load
asks which channel to analyse (a file with one analysable channel takes it),
a session restore keeps its own channel, and Choose… loads another one."""
from __future__ import annotations

import tkinter as tk
from types import SimpleNamespace

import customtkinter as ctk  # type: ignore[import-untyped]
import pytest

from ecg.core.models import FilterParams
from ecg.ui import channel_dialog, signal_controller as sc_mod
from ecg.ui.signal_controller import SignalController

CHOICES = [
    {"name": "BIP", "fs": 2000.0, "n": 120000, "duration_s": 60.0, "analysable": True,
     "reason": "", "ecg_score": 138.4},
    {"name": "rec", "fs": 10000.0, "n": 600000, "duration_s": 60.0, "analysable": True,
     "reason": "", "ecg_score": 0.8},
    {"name": "HR", "fs": 2000.0, "n": 120000, "duration_s": 60.0, "analysable": False,
     "reason": "empty input (noise of a few ADC steps)", "ecg_score": 0.0},
]


def test_no_channel_name_is_assumed():
    assert FilterParams().channel == ""
    assert FilterParams.from_dict({}).channel == ""


def test_preselection_keeps_the_last_channel_or_takes_the_most_ecg_like():
    assert channel_dialog.preselect(CHOICES, "") == "BIP"
    assert channel_dialog.preselect(CHOICES, "ECG") == "BIP"
    assert channel_dialog.preselect(CHOICES, "REC") == "rec"
    assert channel_dialog.preselect(CHOICES, "hr") == "BIP"      # not analysable
    assert "looks like an ECG" in channel_dialog.describe(CHOICES[0])
    assert "cannot be analysed: empty input" in channel_dialog.describe(CHOICES[2])


class _Entry:
    def __init__(self, text=""):
        self.text = text

    def get(self):
        return self.text

    def delete(self, *_a):
        self.text = ""

    def insert(self, _i, s):
        self.text += s


def _app(path="rec.smr"):
    status = []
    app = SimpleNamespace(
        signal=SimpleNamespace(filepath=path, channel=None),
        ent_channel=_Entry("ECG"), btn_preview=None, _generation=0,
        _set_status=lambda msg, col=None: status.append(msg), status=status)

    def _start_async(_btn, _lbl, _msg, worker, on_done, pass_result=False, **_k):
        on_done(worker()) if pass_result else (worker(), on_done())
    app._start_async = _start_async
    return app


def test_a_single_analysable_channel_is_taken_without_asking(monkeypatch):
    app = _app()
    ctrl = SignalController(app)
    monkeypatch.setattr(sc_mod, "list_channel_choices", lambda _p: [CHOICES[0], CHOICES[2]])
    got = []
    assert ctrl.needs_channel_choice()
    ctrl.choose_channel(got.append)
    assert got == ["BIP"] and app.ent_channel.text == "BIP"
    assert not ctrl.needs_channel_choice()


def test_no_analysable_channel_loads_nothing(monkeypatch):
    app = _app()
    ctrl = SignalController(app)
    monkeypatch.setattr(sc_mod, "list_channel_choices", lambda _p: [CHOICES[2]])
    shown = []
    monkeypatch.setattr(sc_mod.messagebox, "showerror", lambda *a, **k: shown.append(a))
    got = []
    ctrl.choose_channel(got.append)
    assert got == [] and shown and "HR" in shown[0][1]
    assert ctrl.needs_channel_choice()


def test_a_restored_session_keeps_its_channel():
    app = _app()
    app.signal.channel = "BIP"          # set by the session restore
    assert not SignalController(app).needs_channel_choice()


def test_the_raw_load_waits_for_the_choice(monkeypatch):
    app = _app()
    ctrl = SignalController(app)
    asked = []
    monkeypatch.setattr(ctrl, "choose_channel", lambda then: asked.append(then))
    ctrl.load_raw_only()
    assert len(asked) == 1


def test_the_dialog_lists_every_channel_and_greys_out_the_empty_one():
    try:
        root = ctk.CTk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    try:
        got, cancelled = [], []
        dlg = channel_dialog.ChannelChoiceDialog(
            root, "15 - STIM OPTO NA.smr", CHOICES, on_choose=got.append,
            on_cancel=lambda: cancelled.append(1), current="")
        root.update()
        assert list(dlg.radios) == ["BIP", "rec", "HR"]
        assert dlg.radios["HR"].cget("state") == "disabled"
        assert dlg.chosen() == "BIP"
        dlg.radios["rec"].invoke()
        dlg.btn_load.invoke()
        assert got == ["rec"] and not cancelled
    finally:
        root.destroy()
