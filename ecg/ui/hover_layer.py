"""A marker that follows the mouse over a figure without redrawing the figure.

An edit preview (where a click would put a peak or a breath) moves at every
mouse motion. Redrawing the whole figure for it costs a full render each time
(a long trace, its markers, its labels), which shows as a marker trailing
behind the cursor. Here the figure's last render is kept (on each draw), and
the marker's artists, made "animated" so a full render leaves them out, are
drawn onto a copy of it and blitted: only the marker costs anything.

The figure redrawn (fig.clear() then a new plot) drops the marker's artists
with their axes; the layer then builds them again from its *build* function,
so the marker stays where the mouse is across redraws.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Hashable, Optional, Sequence

log = logging.getLogger(__name__)

Build = Callable[[Any], "Sequence[Any]"]     # figure -> artists added to its axes


class HoverLayer:
    def __init__(self, canvas: Any) -> None:
        self.canvas = canvas
        self._bg: Any = None
        self._artists: "list[Any]" = []
        self._key: "Optional[Hashable]" = None
        self._build: "Optional[Build]" = None
        canvas.mpl_connect("draw_event", self._on_draw)
        try:                                  # already drawn: its render now
            if hasattr(canvas, "renderer"):
                self._bg = canvas.copy_from_bbox(canvas.figure.bbox)
        except Exception:
            self._bg = None

    @property
    def shown(self) -> bool:
        return self._key is not None

    # ── the artists ──────────────────────────────────────────────

    def _alive(self) -> bool:
        axes = self.canvas.figure.axes
        return bool(self._artists) and all(
            getattr(a, "axes", None) is not None and a.axes in axes for a in self._artists)

    def _drop(self) -> None:
        for a in self._artists:
            try:
                a.remove()
            except Exception:                 # its axes cleared with the figure
                pass
        self._artists = []

    def _make(self) -> None:
        self._drop()
        if self._build is None:
            return
        try:
            arts = list(self._build(self.canvas.figure) or ())
        except Exception as exc:              # a preview never breaks the figure
            log.debug("hover layer: %s", exc)
            arts = []
        for a in arts:
            a.set_animated(True)
        self._artists = arts

    def _paint(self) -> None:
        for a in self._artists:
            ax = getattr(a, "axes", None)
            try:
                (ax.draw_artist if ax is not None else self.canvas.figure.draw_artist)(a)
            except Exception as exc:
                log.debug("hover layer draw: %s", exc)

    # ── showing ──────────────────────────────────────────────────

    def show(self, key: Hashable, build: Build) -> None:
        """Show the marker *build* makes (artists added to the figure's
        axes); nothing to do when *key* is the one shown."""
        if key == self._key and self._alive():
            return
        self._key, self._build = key, build
        self._make()
        self._blit()

    def hide(self) -> None:
        if self._key is None and not self._artists:
            return
        self._key, self._build = None, None
        self._drop()
        self._blit()

    def _blit(self) -> None:
        fig = self.canvas.figure
        bg = self._bg
        if bg is None or getattr(self.canvas, "_stale_hidden", False):
            self.canvas.draw_idle()
            return
        try:
            self.canvas.restore_region(bg)
            self._paint()
            self.canvas.blit(fig.bbox)
        except Exception as exc:              # a backend without blitting
            log.debug("hover layer blit: %s", exc)
            self.canvas.draw_idle()

    def _on_draw(self, _event: Any) -> None:
        """A full render: keep it (without the marker), then the marker on it."""
        try:
            self._bg = self.canvas.copy_from_bbox(self.canvas.figure.bbox)
        except Exception:
            self._bg = None
        if self._key is None:
            return
        if not self._alive():
            self._make()
        self._paint()


def layer_for(slot: Any) -> HoverLayer:
    """The hover layer of a CanvasSlot (made the first time)."""
    lay = getattr(slot, "_hover_layer", None)
    if lay is None or lay.canvas is not slot.canvas:
        lay = HoverLayer(slot.canvas)
        slot._hover_layer = lay
    return lay
