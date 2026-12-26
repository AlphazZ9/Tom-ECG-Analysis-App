"""What a Mac's trackpad, mouse and keyboard send (ecg.ui.mac_input). The Mac
side is switched on by hand, so these run on every system."""
from __future__ import annotations

import sys
import tkinter as tk
from types import SimpleNamespace

import pytest

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.core import delineation_pool
from ecg.ui import ctk_compat, mac_input, plots
from ecg.ui.theme import THEME


@pytest.fixture
def mac(monkeypatch):
    monkeypatch.setattr(mac_input, "IS_MAC", True)


@pytest.fixture
def root():
    try:
        r = ctk.CTk()
    except tk.TclError:
        pytest.skip("no display")
    r.geometry("500x400+0+0")
    yield r
    for after_id in r.tk.splitlist(r.tk.call("after", "info")):
        r.tk.call("after", "cancel", after_id)
    r.destroy()


def _ev(delta, state=0):
    return SimpleNamespace(delta=delta, state=state)


def test_a_swipe_is_a_few_notches_not_one_per_event(mac):
    gate = mac_input.WheelGate()
    # One second of a trackpad: an event every 16 ms, its speed rising and falling.
    notches = sum(gate.notch(_ev(1 + min(i, 60 - i) // 6), now=i * 0.016) for i in range(60))
    assert 5 <= notches <= 10


def test_a_wheel_turned_click_by_click_answers_each_time(mac):
    gate = mac_input.WheelGate()
    assert all(gate.notch(_ev(1), now=i * 0.3) for i in range(5))
    assert gate.notch(_ev(-1), now=1.21)              # turned back: at once


def test_a_sideways_swipe_or_an_empty_event_is_no_notch(mac):
    gate = mac_input.WheelGate()
    assert not gate.notch(_ev(5, state=1), now=0.0)
    assert not gate.notch(_ev(0), now=1.0)


def test_off_a_mac_every_event_is_a_notch(monkeypatch):
    monkeypatch.setattr(mac_input, "IS_MAC", False)
    gate = mac_input.WheelGate()
    assert all(gate.notch(_ev(120, state=1), now=0.0) for _ in range(5))
    assert mac_input.right_click_sequences() == ["<Button-3>"]
    assert mac_input.reset_click_sequences() == ["<Button-2>"]
    assert mac_input.keys("Ctrl+S") == "Ctrl+S"


def test_the_shortcuts_read_as_on_a_mac(mac):
    assert mac_input.keys("Ctrl+S, Ctrl+Shift+E, Ctrl+Z, Ctrl+Y, Ctrl+M") == \
        "⌘S, ⇧⌘E, ⌘Z, ⇧⌘Z, Ctrl+M"


def test_command_shortcuts_are_bound_with_both_cases(mac):
    bound = {}
    w = SimpleNamespace(bind=lambda seq, fn: bound.update({seq: fn}))
    mac_input.bind_command(w, "z", "undo")
    mac_input.bind_command(w, "z", "redo", shift=True)
    assert bound == {"<Command-Key-z>": "undo", "<Command-Key-Z>": "undo",
                     "<Shift-Command-Key-z>": "redo", "<Shift-Command-Key-Z>": "redo"}


def test_the_right_button_and_ctrl_click_open_the_menus(mac):
    assert {"<Button-2>", "<Control-Button-1>"} <= set(mac_input.right_click_sequences())


def test_the_reset_click_leaves_the_right_button_alone(mac, monkeypatch):
    """Rhythm & HRV: a right-click goes to the next spike. Bound to the reset
    on Button-2, which is the right button on a Mac, it reset the zoom."""
    monkeypatch.setattr(tk, "TkVersion", 8.6)
    assert mac_input.reset_click_sequences() == ["<Button-3>", "<Option-Button-1>"]


@pytest.mark.parametrize("mode, sent", [("", 2), ("zoom rect", 1)])
def test_ctrl_click_on_a_plot_is_a_right_click(root, mac, monkeypatch, mode, sent):
    """Edit Peaks: Ctrl+click left the beat out, as a left click does."""
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    seen = []
    monkeypatch.setattr(FigureCanvasTkAgg, "button_press_event",
                        lambda self, e, dblclick=False: seen.append(("down", e.num)))
    monkeypatch.setattr(FigureCanvasTkAgg, "button_release_event",
                        lambda self, e: seen.append(("up", e.num)))
    slot = plots.CanvasSlot(tk.Frame(root), 3, 2, toolbar=False)
    slot._toolbar = SimpleNamespace(mode=mode)
    slot.canvas.button_press_event(SimpleNamespace(num=1, state=4))
    slot.canvas.button_release_event(SimpleNamespace(num=1, state=0))   # Ctrl let go first
    slot.canvas.button_press_event(SimpleNamespace(num=1, state=0))     # a plain click
    assert seen == [("down", sent), ("up", sent), ("down", 1)]


def test_the_text_tables_use_a_fixed_width_font_of_the_system(root):
    """Consolas is not on a Mac: Tk took a proportional font instead."""
    import tkinter.font as tkfont
    family = THEME.mono_font(12)[0]
    assert family == ("Menlo" if sys.platform == "darwin" else "Consolas")
    if sys.platform == "darwin":
        f = tkfont.Font(root, font=THEME.mono_font(12))
        assert f.measure("iiii") == f.measure("MMMM")


def _mac_scrollable(monkeypatch):
    class Frame(ctk.CTkScrollableFrame):       # the patch, undone with the test
        pass
    monkeypatch.setattr(ctk, "CTkScrollableFrame", Frame)
    monkeypatch.setattr(ctk_compat.sys, "platform", "darwin")
    ctk_compat._patch_scrollable_frame()
    monkeypatch.undo()
    return Frame


def test_labels_leave_room_for_the_bottom_of_the_letters(root, monkeypatch):
    """Tk on macOS draws the text 1 point low: g, p and y lost their bottoms
    in every label as tall as its text."""
    monkeypatch.setattr(tk.Label, "__init__", tk.Label.__init__)       # undone with the test
    with monkeypatch.context() as m:
        m.setattr(ctk_compat.sys, "platform", "darwin")
        ctk_compat._patch_label_padding()
    room = ctk_compat.MAC_LABEL_PADY
    inner = [tk.Label(root, text="gpy"), ctk.CTkLabel(root, text="gpy")._label]
    inner += [cls(root, text="gpy")._text_label
              for cls in (ctk.CTkButton, ctk.CTkCheckBox, ctk.CTkSwitch, ctk.CTkRadioButton)]
    inner.append(ctk.CTkOptionMenu(root, values=["gpy"])._text_label)
    assert [int(str(w.cget("pady"))) for w in inner] == [room] * len(inner)
    # A label with more room keeps it.
    assert int(str(tk.Label(root, text="gpy", pady=8).cget("pady"))) == 8


def test_a_scrolling_page_shown_again_asks_to_be_drawn(root, monkeypatch):
    page = _mac_scrollable(monkeypatch)(root)
    page.pack(fill="both", expand=True)
    root.update()
    asked = []
    canvas = page._parent_canvas
    real = canvas.itemconfigure
    canvas.itemconfigure = lambda *a, **k: asked.append(a) or real(*a, **k)
    page.pack_forget()
    root.update()
    asked.clear()
    page.pack(fill="both", expand=True)
    root.update()
    assert (page._create_window_id,) in asked and page.winfo_ismapped()


def test_a_sideways_swipe_does_not_scroll_the_page(root, monkeypatch):
    cls = _mac_scrollable(monkeypatch)
    page = cls(root)
    page.pack(fill="both", expand=True)
    tk.Frame(page, width=100, height=3000).pack()
    root.update()
    # One notch on every system: 120 on Windows, button 5 on Linux (customtkinter 6).
    page._mouse_wheel_all(SimpleNamespace(widget=page, delta=-120, num=5, state=1))
    root.update()
    assert page._parent_canvas.yview()[0] == 0.0
    page._mouse_wheel_all(SimpleNamespace(widget=page, delta=-120, num=5, state=0))
    root.update()
    assert page._parent_canvas.yview()[0] > 0.0


VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               10000.
Pages active:                            200000.
Pages inactive:                          190000.
Pages speculative:                         1000.
Pages wired down:                         90000.
Pages purgeable:                           2000.
"""


def test_free_memory_is_read_on_a_mac():
    assert delineation_pool._vm_stat_free_mb(VM_STAT) == pytest.approx(203000 * 16384 / 2**20)
    assert delineation_pool._vm_stat_free_mb("?") is None
    assert (delineation_pool._free_memory_mb() or 0) > 0       # on this system


def test_app_nap_is_held_off_on_a_mac_only():
    from ecg.mac_activity import keep_awake
    assert keep_awake() is (sys.platform == "darwin")
    assert keep_awake() is (sys.platform == "darwin")       # asked once


def test_every_arrow_of_the_plots_is_drawn(recwarn):
    """Helvetica Neue has no arrows: each came out as an empty box."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    assert "DejaVu Sans" in plt.rcParams["font.family"]
    fig = Figure()
    FigureCanvasAgg(fig)
    fig.text(0.5, 0.5, "→ ↑ ↓ Δ")
    fig.canvas.draw()
    assert not [w for w in recwarn if "missing from" in str(w.message)]
