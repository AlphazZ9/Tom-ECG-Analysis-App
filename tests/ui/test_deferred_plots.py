"""A plot on a hidden tab draws when its tab is shown, or when flushed."""
from __future__ import annotations

import time
import tkinter as tk
import traceback

import pytest

from ecg.ui.plots import CanvasSlot


@pytest.fixture(scope="module")
def shown_root():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    root.geometry("400x300+-4000+0")        # shown, off screen
    root.update()
    if not root.winfo_viewable():
        root.destroy()
        pytest.skip("window not shown")
    yield root
    root.destroy()


def _slot_in(root, shown: bool):
    for w in root.winfo_children():         # one window for the module's tests
        w.destroy()
    page = tk.Frame(root, width=300, height=200)
    if shown:
        page.pack(fill="both", expand=True)
    slot = CanvasSlot(page, 3, 2, toolbar=False)
    root.update()
    return page, slot


def test_a_hidden_slot_draws_when_shown(shown_root):
    page, slot = _slot_in(shown_root, shown=False)
    calls = []
    slot.update(lambda fig: calls.append(fig.add_subplot(111)))
    shown_root.update()
    assert calls == []                      # nobody can see it: not drawn yet
    page.pack(fill="both", expand=True)     # its tab is shown
    end = time.monotonic() + 0.4            # drawn once its layout has settled
    while time.monotonic() < end and not calls:
        shown_root.update()
        time.sleep(0.01)
    assert len(calls) >= 1
    n = len(calls)
    slot.flush()                            # nothing left to draw
    assert len(calls) == n


def test_flush_draws_a_hidden_slot_for_an_export(shown_root):
    _page, slot = _slot_in(shown_root, shown=False)
    calls = []
    slot.update(lambda fig: calls.append(fig.add_subplot(111)))
    slot.flush()
    assert len(calls) == 1 and slot.fig.axes


def test_a_shown_slot_draws_at_once(shown_root):
    _page, slot = _slot_in(shown_root, shown=True)
    calls = []
    slot.update(lambda fig: calls.append(fig.add_subplot(111)))
    assert len(calls) == 1


def test_a_tab_shown_again_renders_its_new_figure_once(shown_root, monkeypatch):
    """A slot on a page shown again was drawn at once on <Map>, rendered,
    then resized and rendered again: each figure of a tab opened after
    Analyze all was rendered twice."""
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    page, slot = _slot_in(shown_root, shown=True)
    page.pack_forget()                        # its tab hidden
    shown_root.geometry("460x340")            # and the window resized meanwhile
    shown_root.update()
    calls, renders = [], []
    real = FigureCanvasTkAgg.draw

    def counted(canvas):
        if canvas is slot.canvas:
            w = canvas.get_tk_widget()        # said by the assertion below
            renders.append((round(time.monotonic() - start, 3), w.winfo_width(), w.winfo_height(),
                            slot._drawn_px, tuple(slot.fig.get_size_inches()),
                            [f.name for f in traceback.extract_stack()[-7:-1]]))
        return real(canvas)
    start = time.monotonic()
    monkeypatch.setattr(FigureCanvasTkAgg, "draw", counted)
    slot.update(lambda fig: calls.append(fig.add_subplot(111)))
    shown_root.update()
    assert calls == [] and renders == []      # hidden: nothing drawn yet
    page.pack(fill="both", expand=True)       # shown again
    end = time.monotonic() + 0.8              # the slot's own fits (80 ms) included
    while time.monotonic() < end:
        shown_root.update()
        time.sleep(0.01)
    # Drawn at once (an export reading .fig sees it), and again only because
    # the window was resized meanwhile; the slow part, the render, once.
    assert 1 <= len(calls) <= 2
    assert len(renders) == 1, "\n".join(map(str, renders))
    w = slot.canvas.get_tk_widget()
    fw, fh = slot.fig.get_size_inches() * slot.fig.dpi
    assert abs(fw - w.winfo_width()) < 3 and abs(fh - w.winfo_height()) < 3
    shown_root.geometry("400x300")


def test_one_wheel_handler_per_window_whatever_the_canvases(shown_root):
    """Matplotlib added a <MouseWheel> and a <Destroy> handler on the window
    for each canvas: every wheel notch ran one per canvas (45 in the app)."""
    page, _slot = _slot_in(shown_root, shown=True)
    for _ in range(5):
        CanvasSlot(page, 2, 1, toolbar=False)
    shown_root.update()
    assert len(shown_root.bind("<MouseWheel>").strip().splitlines()) == 1
    assert len(shown_root.bind("<Destroy>").strip().splitlines()) == 1


def test_the_wheel_still_reaches_matplotlib_on_the_canvas_under_it(shown_root):
    page, slot = _slot_in(shown_root, shown=True)
    other = CanvasSlot(page, 2, 1, toolbar=False)
    shown_root.update()
    seen = []
    slot.canvas.mpl_connect("scroll_event", lambda e: seen.append(("slot", e.step)))
    other.canvas.mpl_connect("scroll_event", lambda e: seen.append(("other", e.step)))
    w = slot.canvas.get_tk_widget()
    x = w.winfo_rootx() + w.winfo_width() // 2
    y = w.winfo_rooty() + w.winfo_height() // 2
    shown_root.event_generate("<Motion>", warp=True, x=x - shown_root.winfo_rootx(),
                              y=y - shown_root.winfo_rooty())
    shown_root.update()
    if w.winfo_containing(x, y) is not w:
        pytest.skip("pointer not over the canvas (window off screen)")
    w.event_generate("<MouseWheel>", delta=120, x=5, y=5, rootx=x, rooty=y)
    shown_root.update()
    assert seen == [("slot", 1.0)]


def test_a_render_asked_for_before_a_direct_one_is_not_made_twice(shown_root, monkeypatch):
    """Seen on the slow macOS machine: the end of the settling asked for a render
    when idle, the size check rendered at once, then the idle one ran as well."""
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    _page, slot = _slot_in(shown_root, shown=True)
    end = time.monotonic() + 0.8
    while time.monotonic() < end:
        shown_root.update()
        time.sleep(0.01)
    renders = []
    real = FigureCanvasTkAgg.draw
    monkeypatch.setattr(FigureCanvasTkAgg, "draw", lambda c: renders.append(c) or real(c))
    slot.canvas.draw_idle()
    slot.canvas.draw()
    shown_root.update()
    assert renders == [slot.canvas]
    slot.canvas.draw_idle()                   # a later request is still served
    shown_root.update()
    assert renders == [slot.canvas] * 2
