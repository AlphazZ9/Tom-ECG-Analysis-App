"""The edit preview markers (Signal detection, Breathing) move on a layer
over the figure's last render: the figure is not drawn again as the mouse
moves, and the marker stays across a redraw of the figure."""
from __future__ import annotations

import time
import tkinter as tk

import numpy as np
import pytest

import customtkinter as ctk  # type: ignore[import-untyped]


@pytest.fixture
def slot():
    try:
        r = ctk.CTk()
    except tk.TclError:
        pytest.skip("no display")
    from ecg.ui.plots import CanvasSlot
    r.geometry("900x600")
    s = CanvasSlot(r, 8, 5)
    s.update(lambda fig: fig.add_subplot(111).plot(np.arange(100)))
    # The slot fits its frame up to 600 ms after it is made, and draws the
    # figure if the size changed: let that pass before draws are counted.
    end = time.monotonic() + 0.8
    while time.monotonic() < end:
        r.update()
        time.sleep(0.01)
    yield s, r
    r.destroy()


def _marker(fig):
    from matplotlib.lines import Line2D
    ax = fig.axes[0]
    return [ax.add_artist(Line2D([50], [50], marker="o"))]


def test_the_marker_moves_without_drawing_the_figure(slot):
    from ecg.ui.hover_layer import layer_for
    s, r = slot
    draws = []
    s.canvas.mpl_connect("draw_event", lambda e: draws.append(1))
    s.canvas.draw()
    r.update()
    draws.clear()
    lay = layer_for(s)
    assert layer_for(s) is lay
    ylim = s.fig.axes[0].get_ylim()
    for k in range(5):
        lay.show(("at", k), _marker)
        r.update()
    assert lay.shown and len(lay._artists) == 1 and lay._artists[0].get_animated()
    assert draws == []                       # blitted, not drawn
    assert s.fig.axes[0].get_ylim() == ylim
    # the figure drawn again: the marker built again on the new axes
    s.update(lambda fig: fig.add_subplot(111).plot(np.arange(10)))
    r.update()
    assert lay._alive() and lay._artists[0].axes is s.fig.axes[0]
    lay.hide()
    assert not lay.shown and lay._artists == []
    s.update(lambda fig: fig.add_subplot(111).plot(np.arange(10)))
    r.update()
    assert lay._artists == []


def test_a_broken_marker_never_breaks_the_figure(slot):
    from ecg.ui.hover_layer import layer_for
    s, r = slot
    lay = layer_for(s)
    lay.show("x", lambda fig: 1 / 0)
    r.update()
    assert lay._artists == []


def test_the_peak_preview_does_not_redraw_the_detail_plot(slot):
    from types import SimpleNamespace
    from ecg.ui.detection_controller import DetectionController
    from ecg.ui.hover_layer import layer_for
    s, r = slot
    fs = 100.0
    sig = np.sin(np.arange(1000) / 10.0)
    s.update(lambda fig: fig.add_subplot(111).plot(np.arange(1000) / fs, sig))
    r.update()
    redraws = []
    app = SimpleNamespace(
        _slots={"detail": s}, after=r.after, after_cancel=r.after_cancel,
        _draw_detail=lambda *a, **k: redraws.append(1),
        detection=SimpleNamespace(edit_mode=True, edit_noise_mode=False,
                                  edit_free_placement=False, hover_samp=None,
                                  hover_samp_near=False, rpeaks_ok=np.array([157])),
        signal=SimpleNamespace(filtered=sig, fs=fs),
        ui=SimpleNamespace(hover_after_id=None),
        ent_window=SimpleNamespace(get=lambda: "10"))
    ctl = DetectionController(app)
    ax = s.fig.axes[0]
    for t in (1.0, 1.4, 2.2, 5.0):
        ctl.on_detail_motion(SimpleNamespace(xdata=t, inaxes=ax))
        r.update()
    lay = layer_for(s)
    assert redraws == [] and lay.shown
    assert any("add here" in a.get_text() or "replaces" in a.get_text()
               for a in lay._artists if hasattr(a, "get_text"))
    ctl.on_detail_motion(SimpleNamespace(xdata=None, inaxes=None))
    assert not lay.shown and app.detection.hover_samp is None and redraws == []
