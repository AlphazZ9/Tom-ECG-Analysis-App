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


def test_the_preference_is_off_by_default_and_kept(tmp_path):
    from ecg.io import channel_prefs
    assert channel_prefs.open_most_ecg_like() is False
    assert channel_prefs.save({"open_most_ecg_like": True})
    assert channel_prefs.open_most_ecg_like() is True


def _dialogs(monkeypatch):
    shown = []
    monkeypatch.setattr(channel_dialog, "ChannelChoiceDialog",
                        lambda *a, **k: shown.append(a[2]))
    return shown


def test_with_the_preference_the_ecg_like_channel_opens_without_asking(monkeypatch):
    from ecg.io import channel_prefs
    channel_prefs.save({"open_most_ecg_like": True})
    shown = _dialogs(monkeypatch)
    monkeypatch.setattr(sc_mod, "list_channel_choices", lambda _p: CHOICES)
    app = _app()
    ctrl = SignalController(app)
    got = []
    ctrl.choose_channel(got.append)
    assert got == ["BIP"] and not shown
    assert "BIP opened" in ctrl._auto_channel_note
    # Choose… still lists them all.
    ctrl.choose_channel(got.append, always_ask=True)
    assert len(shown) == 1


def test_with_the_preference_no_ecg_like_channel_still_asks(monkeypatch):
    from ecg.io import channel_prefs
    channel_prefs.save({"open_most_ecg_like": True})
    shown = _dialogs(monkeypatch)
    flat = [dict(c, ecg_score=0.5) for c in CHOICES]
    monkeypatch.setattr(sc_mod, "list_channel_choices", lambda _p: flat)
    got = []
    SignalController(_app()).choose_channel(got.append)
    assert got == [] and len(shown) == 1


def test_without_the_preference_the_list_is_shown(monkeypatch):
    shown = _dialogs(monkeypatch)
    monkeypatch.setattr(sc_mod, "list_channel_choices", lambda _p: CHOICES)
    got = []
    SignalController(_app()).choose_channel(got.append)
    assert got == [] and len(shown) == 1


def test_the_same_window_asks_for_the_experiment():
    from ecg.io.experiments import Experiment
    try:
        root = ctk.CTk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    try:
        events = []
        exps = [Experiment("Opto BNST", "2026-12-01"), Experiment("Pilot", "")]
        dlg = channel_dialog.ChannelChoiceDialog(
            root, "rec.smr", CHOICES, on_choose=lambda n: events.append(("channel", n)),
            current="", experiments=exps,
            on_experiment=lambda c: events.append(("experiment", c)))
        root.update()
        assert dlg.cb_experiment.cget("values") == (
            ["Opto BNST (2026-12-01)", "Pilot", channel_dialog.EXP_NONE, channel_dialog.EXP_NEW])
        dlg.cb_experiment.set("Opto BNST (2026-12-01)")
        assert dlg.chosen_experiment() == "Opto BNST"
        dlg.btn_load.invoke()
        assert events == [("experiment", "Opto BNST"), ("channel", "BIP")]
    finally:
        root.destroy()


def test_without_experiments_the_window_asks_only_the_channel():
    try:
        root = ctk.CTk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    try:
        dlg = channel_dialog.ChannelChoiceDialog(root, "rec.smr", CHOICES,
                                                 on_choose=lambda n: None, current="")
        root.update()
        assert dlg.cb_experiment is None and dlg.chosen_experiment() is None
    finally:
        root.destroy()
