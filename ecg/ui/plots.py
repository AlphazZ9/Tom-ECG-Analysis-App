# -*- coding: utf-8 -*-
"""
ecg.ui.plots
------------
Matplotlib-to-Tkinter bridge: CanvasSlot and style_axes().

CanvasSlot improvements over the original:
• Optional compact Y-scale bar (yscale_bar=True) with min/max entry fields
  + "Auto" reset.  The bar sits above the canvas and never takes figure space.
• Axes-limit read-back after each redraw so the fields always reflect the
  current view (even after matplotlib toolbar zoom/pan).
• set_ylim() / reset_ylim() public API so callers can programmatically
  set the range without rebuilding the figure.
"""
from __future__ import annotations

import logging
import time
import weakref
from typing import Any, Callable, Optional

import numpy as np
import matplotlib
import matplotlib.figure
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.backends._backend_tk import NavigationToolbar2Tk  # noqa: PLC2701


# Matplotlib binds two handlers on the toplevel for each canvas (<MouseWheel>
# to find the canvas under the pointer, <Destroy> to spot its own end). With
# some 45 canvases every wheel notch ran 45 handlers, each asking Tk for the
# window under the pointer, and every widget destroyed (a tab rebuilt) ran 45
# more. One handler per toplevel does both: it finds the canvas once.
# Keyed by (Tk interpreter, widget path): two Tk roots (tests) reuse paths.
_CANVAS_BY_PATH: "dict[tuple[int, str], weakref.ReferenceType]" = {}


def _canvas_key(widget: Any) -> "tuple[int, str]":
    return (id(widget.tk), str(widget))


def _dispatch_wheel(event: Any) -> None:
    try:
        under = event.widget.winfo_containing(event.x_root, event.y_root)
    except (tk.TclError, KeyError, AttributeError):
        return
    ref = _CANVAS_BY_PATH.get(_canvas_key(under)) if under is not None else None
    canvas = ref() if ref is not None else None
    if canvas is not None and WHEEL.notch(event):
        canvas.scroll_event_windows(event)


def _dispatch_destroy(event: Any) -> None:
    try:
        ref = _CANVAS_BY_PATH.pop(_canvas_key(event.widget), None)
    except AttributeError:                 # a window Python does not know (a string)
        return
    canvas = ref() if ref is not None else None
    if canvas is not None:
        from matplotlib.backend_bases import CloseEvent
        CloseEvent("close_event", canvas)._process()


# A page being scrolled with the wheel keeps scrolling when a zoomable panel
# comes under the pointer: the panel zooms only once the wheel has rested
# this long (s). The page otherwise stopped dead on each plot it brought
# under the pointer, and that plot zoomed (and was redrawn) instead.
SCROLL_LATCH_S = 0.4
_last_free_wheel = [float("-inf")]     # when the wheel last went past every panel


def _note_free_wheel(_event: Any = None) -> None:
    _last_free_wheel[0] = time.monotonic()


def _page_scrolling() -> bool:
    return time.monotonic() - _last_free_wheel[0] < SCROLL_LATCH_S


class _ShownCanvas(FigureCanvasTkAgg):
    """A Tk canvas that renders only when it can be seen. Matplotlib redraws
    a canvas on every <Configure>, hidden ones included: at start-up the
    canvases of the tabs not shown were rendered some 40 times for nothing.
    A render asked for while hidden (the window shown, the canvas not) is
    noted and made when the canvas is shown (CanvasSlot.flush / _fit). With
    the window itself not shown (tests, an export) it renders at once.

    A render made while its slot still waits to draw a new figure (a tab
    shown again: the canvas is resized first, which renders) draws that new
    figure, not the old one: each figure of a tab opened after Analyze all
    used to be rendered twice, the first time for nothing."""

    _stale_hidden = False
    _rendering = False
    _slot: "Optional[CanvasSlot]" = None

    def __init__(self, figure: Any, master: Any) -> None:
        root = master.winfo_toplevel()
        kept = {seq: root.bind(seq) for seq in ("<MouseWheel>", "<Destroy>")}
        super().__init__(figure, master=master)
        try:
            # Matplotlib's own two toplevel handlers go: the shared ones serve.
            for seq, script in kept.items():
                root.bind(seq, script)
            if not getattr(root, "_ecg_canvas_dispatch", False):
                root.bind("<MouseWheel>", _dispatch_wheel, add="+")
                root.bind("<Destroy>", _dispatch_destroy, add="+")
                root._ecg_canvas_dispatch = True   # type: ignore[attr-defined]
            _CANVAS_BY_PATH[_canvas_key(self.get_tk_widget())] = weakref.ref(self)
        except tk.TclError as exc:
            log.debug("canvas handlers left as matplotlib set them: %s", exc)

    # Ctrl+click is the right-click of a Mac's trackpad; matplotlib passes it
    # on as a left click, which left the beat out instead of adding one.
    _ctrl_click = False

    def button_press_event(self, event: Any, dblclick: bool = False) -> None:
        tb = getattr(self._slot, "_toolbar", None)
        self._ctrl_click = is_ctrl_click(event) and not getattr(tb, "mode", "")
        if self._ctrl_click:
            event.num = 2           # Tk's right button there; matplotlib makes it 3
        super().button_press_event(event, dblclick=dblclick)

    def button_release_event(self, event: Any) -> None:
        if self._ctrl_click and getattr(event, "num", None) == 1:
            event.num = 2
        self._ctrl_click = False
        super().button_release_event(event)

    def draw_idle(self) -> None:
        if self._rendering:
            return              # the render under way shows it
        super().draw_idle()

    def draw(self) -> None:
        w = self.get_tk_widget()
        try:
            hidden = bool(w.winfo_toplevel().winfo_viewable()) and not w.winfo_viewable()
        except tk.TclError:
            hidden = False
        if hidden:
            self._stale_hidden = True
            return
        slot = self._slot
        if slot is not None and slot._settling():
            # Its tab just shown: the layout is still settling (each pass
            # resizes the canvas, which renders). One render once it rests.
            self._stale_hidden = True
            slot._settle()
            return
        self._stale_hidden = False
        self._rendering = True
        try:
            if slot is not None and slot._pending is not None:
                slot.flush()    # the figure waiting for the tab, drawn now
            super().draw()
            self._drop_idle_draw()
        finally:
            self._rendering = False

    def _drop_idle_draw(self) -> None:
        """A render asked for when idle, before the one just made, would show
        the same figure again."""
        idle, self._idle_draw_id = getattr(self, "_idle_draw_id", None), None
        if idle:
            try:
                self.get_tk_widget().after_cancel(idle)
            except (tk.TclError, ValueError):
                log.debug("idle render already gone", exc_info=True)


import tkinter as tk

from ecg.ui.mac_input import WHEEL, is_ctrl_click, reset_click_sequences
from ecg.ui.theme import PLOT, PANEL, SPACE_XS, SPACE_S, SPACE_M, THEME, make_font

log = logging.getLogger("ecg")

# Apply matplotlib defaults once at import time. font.family matches the
# CTk chrome's THEME.font_family so chart text doesn't visually mismatch the
# surrounding UI -- a one-time value since font family is no longer
# user-changeable (no picker) and apply_theme_config() never re-pushes
# font.family (only colors), so this can't go stale.
plt.rcParams.update({
    # DejaVu Sans (matplotlib's own) for the signs the font lacks: Helvetica
    # Neue, on a Mac, has no arrows and drew an empty box for each.
    "font.family":     [THEME.font_family, "DejaVu Sans"],
    "font.size":        10,
    "axes.titlesize":   11,
    "axes.titleweight": "bold",
    "axes.labelsize":   10,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "legend.fontsize":  9,
    "legend.frameon":   False,
    "legend.borderpad": 0.4,
    "legend.labelspacing": 0.4,
    "axes.titlepad":    6,
    "axes.labelpad":    4,
    "xtick.major.pad":  4,
    "ytick.major.pad":  4,
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "grid.linewidth":   0.4,
    "lines.antialiased": True,
})

# Tk colours pulled from theme for the scale bar.
#
# These are DERIVED from PANEL/BG/TEXT/BORDER2/MUTED, not the theme names
# themselves -- theme._sync_to_submodules() refreshes PANEL/BG/etc. on this
# module directly after a theme switch, but has no way to know these four
# derived names exist or need recomputing from them. _on_theme_changed()
# below is called by theme.py right after that refresh (if defined), so the
# Y-scale bar picks up the new theme instead of freezing at whichever one
# was active when this module was first imported.
try:
    from ecg.ui.theme import BG, BORDER2, TEXT, MUTED
    _BAR_BG     = PANEL
    _ENTRY_BG   = BG
    _ENTRY_FG   = TEXT
    _ENTRY_BD   = BORDER2
    _LABEL_FG   = MUTED
except Exception:
    _BAR_BG = "#1E1E2E"; _ENTRY_BG = "#16161F"
    _ENTRY_FG = "#E0E0E0"; _ENTRY_BD = "#333355"; _LABEL_FG = "#888"


def _on_theme_changed() -> None:
    """Recompute the Y-scale-bar colours from the just-refreshed theme names."""
    global _BAR_BG, _ENTRY_BG, _ENTRY_FG, _ENTRY_BD, _LABEL_FG
    _BAR_BG   = PANEL
    _ENTRY_BG = BG
    _ENTRY_FG = TEXT
    _ENTRY_BD = BORDER2
    _LABEL_FG = MUTED


def fig_text_width_in(text: str, fontsize: float) -> float:
    """Width (inches) of one line of *text* at *fontsize* pt in the current
    matplotlib font (measured like ``wrap_fig_text``)."""
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.font_manager import FontProperties

    if not text:
        return 0.0
    renderer = RendererAgg(1, 1, 72)
    w = renderer.get_text_width_height_descent(text, FontProperties(size=fontsize),
                                               ismath=False)[0]
    return w / 72.0 / 0.98


def ellipsize_fig_text(text: str, width_in: float, fontsize: float) -> str:
    """*text* shortened in the middle ("…") so that it fits *width_in*
    inches at *fontsize* pt; unchanged when it already fits. For a file
    path in a one-line figure header (both ends -- the drive / top folder
    and the file name -- stay readable)."""
    if fig_text_width_in(text, fontsize) <= width_in:
        return text
    keep = len(text)
    while keep > 2:
        keep -= 1
        head = (keep + 1) // 2
        cand = f"{text[:head]}…{text[len(text) - (keep - head):]}"
        if fig_text_width_in(cand, fontsize) <= width_in:
            return cand
    return "…"


def wrap_fig_text(text: str, width_in: float, fontsize: float) -> str:
    """*text* with line breaks so that no line is wider than *width_in*
    inches at *fontsize* pt in the current matplotlib font (the one figure
    text is drawn with; measured with an offscreen
    Agg renderer at 72 dpi, i.e. in points; 2 % margin for hinting at other
    resolutions). Long single-line figure footers were otherwise clipped by
    the figure edge."""
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.font_manager import FontProperties

    max_pt = max(1.0, width_in * 72.0 * 0.98)
    renderer = RendererAgg(1, 1, 72)
    prop = FontProperties(size=fontsize)

    def _w(s: str) -> float:
        if not s:
            return 0.0
        return renderer.get_text_width_height_descent(s, prop, ismath=False)[0]

    lines: "list[str]" = []
    cur = ""
    for word in text.split(" "):
        cand = f"{cur} {word}" if cur else word
        if cur and _w(cand) > max_pt:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def centered_ylim(values, center: "Optional[float]" = None,
                  pad: float = 0.08) -> "Optional[tuple[float, float]]":
    """Y limits centred on *center* (default: the mean of *values*), wide
    enough for every finite value plus *pad* of the half-range: RR and HR
    plots put their mean on the middle of the axis. None without a finite
    value."""
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    c = float(np.mean(v)) if center is None or not np.isfinite(center) else float(center)
    half = float(np.max(np.abs(v - c)))
    if half <= 0:
        half = max(abs(c) * 0.05, 1.0)
    half *= 1.0 + pad
    return c - half, c + half


def style_axes(ax) -> None:
    """Apply the active PLOT theme to a matplotlib Axes object."""
    ax.set_facecolor(PLOT["axes"])
    ax.grid(True, color=PLOT["grid"], lw=0.4, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PLOT["border"])
    ax.spines["bottom"].set_color(PLOT["border"])
    ax.tick_params(colors=PLOT["muted"])
    # y=0.05 laissait un bandeau d'air visible au-dessus des pics les plus
    # hauts (ex. seuil de détection R-peak collé au bord du graphe). 0.03
    # garde assez de marge pour ne rien couper (markers, annotations texte)
    # tout en réduisant l'espace mort entre les données et le cadre.
    ax.margins(x=0.01, y=0.03)
    ax.xaxis.label.set_color(PLOT["text"])
    ax.yaxis.label.set_color(PLOT["text"])
    ax.title.set_color(PLOT["text"])


# ════════════════════════════════════════════════════════════
#  CANVAS MANAGER
# ════════════════════════════════════════════════════════════

class CanvasSlot:
    """Embeds a matplotlib Figure that auto-fits its Tk container.

    Design
    ------
    • self.frame is a plain tk.Frame — gives reliable <Configure> events.
    • Optional Y-scale bar (yscale_bar=True): a thin strip above the canvas
      with Y-min / Y-max entry fields and an "Auto" reset button.
      The bar reads back the actual axes limits after every redraw and after
      matplotlib toolbar zoom/pan (via idle_draw event).
    • Three deferred fits (50 / 200 / 600 ms) after construction.
    """

    _DPI      = 100
    # Espacement constrained_layout (en pouces).
    # _CL_PAD  = marge EXTERNE entre la figure et son cadre Tk (titre, labels
    #            d'axes, légendes en overlay). 0.06 est juste assez pour que
    #            rien ne soit coupé, sans laisser de bordure morte autour
    #            du canvas — la majorité des plots sont à un seul axes et
    #            n'ont pas besoin de plus.
    # _CL_SPACE = espace ENTRE sous-graphiques (hspace/wspace) sur les figures
    #            multi-axes (ex. RR+HR empilés, PSD+radar). Reste à 0.12 :
    #            assez pour que les titres de chaque sous-axe ne se touchent
    #            pas, sans créer un fossé visuel entre graphiques liés.
    _CL_PAD   = 0.06
    _CL_SPACE = 0.12

    # ── helpers ────────────────────────────────────────────────────────────

    def _set_cl_pads(self) -> None:
        try:
            self.fig.set_constrained_layout_pads(  # type: ignore[attr-defined]
                w_pad=self._CL_PAD, h_pad=self._CL_PAD,
                hspace=self._CL_SPACE, wspace=self._CL_SPACE,
            )
        except Exception as _e:
            log.debug("set_constrained_layout_pads: %s", _e)
        # Note: per-plot subplot spacing is applied by callers when needed.

    # ── construction ───────────────────────────────────────────────────────

    def __init__(self, parent: Any, width: float = 6, height: float = 4,
                 toolbar: bool = True, yscale_bar: bool = False,
                 placeholder: str = "Click Analyze all to display",
                 collapse_empty: bool = False, needs_recording: bool = True) -> None:
        self.frame = tk.Frame(parent, bg=PLOT["bg"], bd=0, highlightthickness=0)
        self.frame.pack(fill="both", expand=True)
        # collapse_empty: with nothing to show, one line of text instead of an
        # empty plot (what is under it moves up); the plot comes back with the
        # first real figure.
        self._collapse_empty:   bool             = collapse_empty
        self._collapsed:        bool             = False
        self._ph_label:         Any              = None
        self._tb_frame:         Any              = None
        self._unexpanded:       "list[tuple[str, Any, Any]]" = []

        self._draw_fn:          Any              = None
        self._resize_id:        Optional[str]    = None
        self._manual_ylim:      Optional[tuple]  = None   # (lo, hi) or None = auto
        self._yscale_bar:       bool             = yscale_bar
        self._yscale_cid:       Optional[int]    = None   # mpl event id
        self._placeholder_text: str              = placeholder
        self._is_placeholder:   bool             = False
        # False for a view of its own data (the Group tab): no prerequisite hint.
        self._needs_recording:  bool             = needs_recording
        # A slot on a hidden tab draws when it is shown (see _defer).
        self._pending:          Optional[str]    = None
        self._map_bound:        bool             = False

        # ── Optional Y-scale bar (above canvas) ───────────────────────────
        if yscale_bar:
            self._bar = tk.Frame(self.frame, bg=_BAR_BG, height=26,
                                 bd=0, highlightthickness=0)
            self._bar.pack(side="top", fill="x")
            self._bar.pack_propagate(False)

            tk.Label(self._bar, text="Y:", bg=_BAR_BG, fg=_LABEL_FG,
                     font=make_font(8)).pack(side="left", padx=(SPACE_M, SPACE_XS))

            # Min entry
            self._var_ylo = tk.StringVar(value="auto")
            self._ent_ylo = tk.Entry(
                self._bar, textvariable=self._var_ylo,
                width=7, bg=_ENTRY_BG, fg=_ENTRY_FG, relief="flat",
                highlightbackground=_ENTRY_BD, highlightthickness=1,
                insertbackground=_ENTRY_FG, font=make_font(8))
            self._ent_ylo.pack(side="left", padx=(0, SPACE_XS), pady=SPACE_S)

            tk.Label(self._bar, text="–", bg=_BAR_BG,
                     fg=_LABEL_FG, font=make_font(8)).pack(side="left")

            # Max entry
            self._var_yhi = tk.StringVar(value="auto")
            self._ent_yhi = tk.Entry(
                self._bar, textvariable=self._var_yhi,
                width=7, bg=_ENTRY_BG, fg=_ENTRY_FG, relief="flat",
                highlightbackground=_ENTRY_BD, highlightthickness=1,
                insertbackground=_ENTRY_FG, font=make_font(8))
            self._ent_yhi.pack(side="left", padx=(SPACE_XS, SPACE_M), pady=SPACE_S)

            # Auto reset button
            auto_btn = tk.Button(
                self._bar, text="Auto", bg=_BAR_BG, fg=_LABEL_FG,
                relief="flat", cursor="hand2",
                font=make_font(8), activebackground=_ENTRY_BD,
                command=self._on_yscale_auto)
            auto_btn.pack(side="left", padx=(0, SPACE_S))

            tk.Label(self._bar,
                     text="(edit Y min/max then press Enter  ·  or use toolbar zoom)",
                     bg=_BAR_BG, fg=_LABEL_FG,
                     font=make_font(7)).pack(side="left", padx=(SPACE_S, 0))

            # Bind Enter / FocusOut on both entries
            for ent in (self._ent_ylo, self._ent_yhi):
                ent.bind("<Return>",   self._on_yscale_commit)
                ent.bind("<KP_Enter>", self._on_yscale_commit)
                ent.bind("<FocusOut>", self._on_yscale_commit)
        else:
            self._bar = None  # type: ignore[assignment]

        # ── Canvas area ────────────────────────────────────────────────────
        self._cv_frame = tk.Frame(self.frame, bg=PLOT["bg"], bd=0, highlightthickness=0)
        self._cv_frame.pack(side="top", fill="both", expand=True)

        self.fig = matplotlib.figure.Figure(
            figsize=(width, height), dpi=self._DPI,
            facecolor=PLOT["bg"], layout="constrained")
        self._set_cl_pads()

        self.canvas = _ShownCanvas(self.fig, master=self._cv_frame)
        self.canvas._slot = self
        # No draw of the empty figure here: the placeholder below draws it
        # (or waits for the tab to be shown). A slot used to be drawn twice
        # at start-up, ~30 renders of nothing. The Tk canvas takes the plot
        # background meanwhile, so nothing white shows before the first draw.
        self.canvas.get_tk_widget().configure(bg=PLOT["bg"], highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # ── Matplotlib toolbar (below canvas) ──────────────────────────────
        if toolbar:
            tb_frame = tk.Frame(self.frame, bg=PANEL, bd=0, highlightthickness=0)
            tb_frame.pack(side="bottom", fill="x")
            self._tb_frame = tb_frame
            tb = NavigationToolbar2Tk(self.canvas, tb_frame, pack_toolbar=False)
            tb.configure(background=PANEL)
            tb.pack(fill="x")
            self._toolbar = tb
            # Zoom / pan with the toolbar: layout frozen, panels keep their size.
            self.canvas.mpl_connect("button_press_event", self._on_toolbar_press)
            # After any toolbar zoom/pan the limits change; read them back
            # into the Y-scale bar so the fields stay in sync.
            if yscale_bar:
                self._yscale_cid = self.canvas.mpl_connect(
                    "draw_event", self._on_mpl_draw)

        self.frame.bind("<Configure>", self._on_configure)

        for delay in (50, 200, 600):
            self.frame.after(delay, self._fit)

        self._show_placeholder()

    # ── Y-scale bar callbacks ──────────────────────────────────────────────

    def _on_yscale_commit(self, _event: Any = None) -> None:
        """Parse Y min/max entries and apply them to all axes in the figure."""
        if not self._yscale_bar:
            return
        try:
            lo_str = self._var_ylo.get().strip().lower()
            hi_str = self._var_yhi.get().strip().lower()
            if lo_str in ("", "auto") or hi_str in ("", "auto"):
                self._on_yscale_auto()
                return
            lo = float(lo_str)
            hi = float(hi_str)
            if lo >= hi:
                return
            self._manual_ylim = (lo, hi)
            self._apply_ylim()
        except (ValueError, AttributeError):
            pass  # non-numeric — ignore silently

    def _on_yscale_auto(self) -> None:
        """Reset y-limits to matplotlib auto-scale on all axes."""
        self._manual_ylim = None
        # As a wheel zoom: the panels keep their size and place.
        self._freeze_layout()
        for ax in self.fig.axes:
            ax.set_ylim(auto=True)
            ax.autoscale(enable=True, axis="y")
        self.canvas.draw_idle()
        self._readback_ylim()

    def _apply_ylim(self) -> None:
        """Apply self._manual_ylim to every axes that has a y-axis."""
        if self._manual_ylim is None:
            return
        lo, hi = self._manual_ylim
        axs = self.fig.axes
        if not axs:
            return
        # As a wheel zoom: the panels keep their size and place (the wider
        # tick labels of a new range would otherwise re-flow the figure).
        self._freeze_layout()
        # Apply only to the primary axes (first one); shared axes follow automatically
        axs[0].set_ylim(lo, hi)
        self.canvas.draw_idle()

    def _readback_ylim(self) -> None:
        """Update Y-scale bar fields from the current axes limits."""
        if not self._yscale_bar:
            return
        axs = self.fig.axes
        if not axs:
            return
        try:
            lo, hi = axs[0].get_ylim()
            self._var_ylo.set(f"{lo:.3g}")
            self._var_yhi.set(f"{hi:.3g}")
        except (tk.TclError, ValueError, AttributeError):
            log.debug("y-limit entries not updated", exc_info=True)

    def _on_mpl_draw(self, _event: Any = None) -> None:
        """Called after any matplotlib draw (including toolbar zoom/pan)."""
        if self._manual_ylim is None:
            self._readback_ylim()

    # ── Public API ─────────────────────────────────────────────────────────

    def set_ylim(self, lo: float, hi: float) -> None:
        """Programmatically set the y range and update the bar fields."""
        self._manual_ylim = (lo, hi)
        self._apply_ylim()
        if self._yscale_bar:
            self._var_ylo.set(f"{lo:.3g}")
            self._var_yhi.set(f"{hi:.3g}")

    def reset_ylim(self) -> None:
        """Reset to auto-scale and clear the bar fields."""
        self._on_yscale_auto()

    # ── Resize logic ───────────────────────────────────────────────────────

    def _on_configure(self, _event: Any) -> None:
        if self._resize_id is not None:
            try:
                self.frame.after_cancel(self._resize_id)
            except (tk.TclError, ValueError):
                log.debug("resize job already gone", exc_info=True)
        self._resize_id = self.frame.after(80, self._fit)

    def _fit(self) -> None:
        self._resize_id = None
        try:
            px_w = self._cv_frame.winfo_width()
            px_h = self._cv_frame.winfo_height()
        except Exception as e:
            log.debug("winfo size not ready: %s", e)
            return
        if px_w < 80 or px_h < 50:
            return
        # The figure's own dpi, not _DPI: the Tk canvas renders at _DPI times
        # the screen's scaling (device pixel ratio: 1.25 / 1.5 on a scaled
        # Windows display) and resizes the figure with it on every
        # <Configure>. Sizing with _DPI made the two disagree: the figure
        # came out larger than its frame (cut right and bottom) and was
        # resized and redrawn back and forth, visibly.
        dpi = float(self.fig.dpi) or float(self._DPI)
        new_w = px_w / dpi
        new_h = px_h / dpi
        cur_w, cur_h = self.fig.get_size_inches()
        if self._settling():
            return                     # its tab just shown: _settled draws it
        if (self._pending is not None or getattr(self.canvas, "_stale_hidden", False)) \
                and not self._hidden():
            # Shown with a draw still waiting (its tab opened: <Map> does not
            # always reach a slot nested in a page that was only hidden).
            if abs(new_w - cur_w) * dpi >= 3 or abs(new_h - cur_h) * dpi >= 3:
                self.fig.set_size_inches(new_w, new_h, forward=True)
            self.flush()
            return
        drawn = getattr(self, "_drawn_px", None)
        if (abs(new_w - cur_w) * dpi < 3 and abs(new_h - cur_h) * dpi < 3
                and (drawn is None or (abs(drawn[0] - px_w) < 3 and abs(drawn[1] - px_h) < 3))):
            return
        if abs(new_w - cur_w) * dpi >= 3 or abs(new_h - cur_h) * dpi >= 3:
            self.fig.set_size_inches(new_w, new_h, forward=True)
        if self._draw_fn is not None:
            self._redraw()
        else:
            self.canvas.draw_idle()

    # ── Drawing ────────────────────────────────────────────────────────────

    # ── Deferred drawing ───────────────────────────────────────────────────
    # Drawing a figure nobody can see (another tab) costs the same as drawing
    # one on screen, and Analyze lands results for every tab at once: a slot
    # on a hidden tab of a shown window keeps its draw function and draws
    # when it is mapped (its tab shown), or when flush() asks (an export
    # reading .fig). With the window itself not shown (start-up, tests) it
    # draws at once, as before.

    # Set by the app while it builds its tabs: a placeholder of a tab not
    # shown then waits for the tab (some 35 renders of "Click Analyze all to
    # display" at start-up otherwise, ~1 s), drawn by the size check or the
    # tab change once shown. A real figure is never held back by it.
    building: bool = False

    # Set by the app: what has to be done before any result can be shown
    # (no recording open, no R peaks yet), or None when nothing is missing.
    # An empty slot then says that rather than its own action, which would
    # not work yet. Re-read at each placeholder draw; refresh_placeholder()
    # redraws a slot still empty when the answer changes.
    prerequisite: "Optional[Callable[[], Optional[str]]]" = None

    def _empty_text(self) -> str:
        fn = CanvasSlot.prerequisite
        if fn is not None and self._needs_recording:
            try:
                hint = fn()
            except Exception as exc:          # a half-built app: the slot's own text
                log.debug("empty-state hint unavailable: %s", exc)
                hint = None
            if hint:
                return hint
        return self._placeholder_text

    def refresh_placeholder(self) -> None:
        """Redraw the empty state if this slot shows one (its text may change)."""
        if self._is_placeholder:
            self._show_placeholder()

    def _hidden(self) -> bool:
        try:
            return (bool(self.frame.winfo_toplevel().winfo_viewable())
                    and not self.frame.winfo_viewable())
        except tk.TclError:
            return False

    def _defer(self, kind: str) -> None:
        self._pending = kind
        if not self._map_bound:
            self.frame.bind("<Map>", lambda _e: self._flush_when_laid_out(), add="+")
            self._map_bound = True

    def _flush_when_laid_out(self) -> None:
        """Shown: draw what waits once the canvas has its size. A slot
        shown again is mapped before its canvas is resized: drawn at once,
        the figure was laid out at the old size, rendered, then drawn and
        rendered again at the new one. The render asked here runs after the
        resize and draws the figure waiting (_ShownCanvas.draw)."""
        if self._pending is None:
            return
        if self._collapsed and self._pending != "draw":
            self.flush()               # an empty state: no canvas to render
            return
        # The figure is drawn now (what reads .fig sees it at once), its
        # render waits for the layout to settle.
        self._settle_since = time.monotonic()
        self._settle()
        self.flush()

    # A tab shown is laid out in several passes, each resizing the canvases
    # of its plots: their figure waits until no resize came for SETTLE_MS
    # (SETTLE_MAX_MS at most), then is drawn and rendered once.
    SETTLE_MS = 40
    SETTLE_MAX_MS = 300
    _settle_id: Optional[str] = None
    _settle_since: float = float("-inf")

    def _settling(self) -> bool:
        return self._settle_id is not None

    def _settle(self) -> None:
        if (time.monotonic() - self._settle_since) * 1000.0 > self.SETTLE_MAX_MS:
            if self._settle_id is not None:
                return                 # waited long enough: it fires as set
        elif self._settle_id is not None:
            try:
                self.frame.after_cancel(self._settle_id)
            except (tk.TclError, ValueError):
                pass
        try:
            self._settle_id = self.frame.after(self.SETTLE_MS, self._settled)
        except tk.TclError:
            self._settle_id = None
            self.flush()

    def _settled(self) -> None:
        self._settle_id = None
        try:
            drawn = getattr(self, "_drawn_px", None)
            w, h = self._cv_frame.winfo_width(), self._cv_frame.winfo_height()
            if (self._draw_fn is not None and not self._is_placeholder and drawn is not None
                    and not self._hidden() and w >= 80 and h >= 50
                    and (abs(drawn[0] - w) >= 3 or abs(drawn[1] - h) >= 3)):
                self._redraw()             # the size changed since: laid out again
            elif self._pending is not None or getattr(self.canvas, "_stale_hidden", False):
                self.canvas.draw_idle()    # the render held back (_ShownCanvas.draw)
        except tk.TclError:
            pass

    def flush(self) -> None:
        """Draw what was deferred, if anything (before reading .fig)."""
        kind, self._pending = self._pending, None
        if kind == "draw":
            self._redraw(force=True)
        elif kind == "placeholder":
            self._show_placeholder(force=True)
        elif getattr(self.canvas, "_stale_hidden", False):
            self.canvas.draw()          # a render asked for while hidden

    def _redraw(self, force: bool = False) -> None:
        # While the app builds no recording is loaded: what a tab draws then
        # is its empty state, which waits for the tab like a placeholder.
        if not force and (self._hidden() or CanvasSlot.building):
            self._defer("draw")
            return
        self._pending = None
        if self._collapsed and self._draw_fn is not None:
            self._set_collapsed(False)
        self._note_drawn_size()
        self.fig.clear()
        if getattr(self, "_layout_frozen", False):
            # A zoom (wheel or toolbar) froze the layout: a full redraw lays it out again.
            self.fig.set_layout_engine("constrained")
            self._layout_frozen = False
        self.fig.patch.set_facecolor(PLOT["bg"])
        self._set_cl_pads()
        if self._draw_fn is None:
            self.canvas.draw_idle()
            return
        try:
            self._draw_fn(self.fig)
            # Zoomable (wheel or toolbar): room for wider tick labels, so the
            # frozen layout of a zoom never overlaps them.
            if getattr(self, "_wheel_zoom", False) or getattr(self, "_toolbar", None) is not None:
                self._reserve_ytick_room()
        except Exception as exc:
            log.exception("CanvasSlot draw error")
            ax = self.fig.add_subplot(111)
            ax.set_facecolor(PLOT["axes"])
            ax.text(0.5, 0.5, f"Draw error:\n{exc}",
                    ha="center", va="center", color="#D32F2F",
                    transform=ax.transAxes, wrap=True)
        # Re-apply manual ylim if set, then read back the actual limits
        if self._manual_ylim is not None:
            self._apply_ylim()
        else:
            # Small delay — axes may not have final limits yet right after draw
            self.frame.after(50, self._readback_ylim)
        self.canvas.draw_idle()

    def _note_drawn_size(self) -> None:
        """The frame size the figure is drawn for: _fit redraws (the draw
        function may depend on it) only when the frame changes from it."""
        try:
            self._drawn_px = (self._cv_frame.winfo_width(), self._cv_frame.winfo_height())
        except Exception:
            self._drawn_px = None

    def _set_collapsed(self, on: bool) -> None:
        """One line of text in place of the plot (on), or the plot back."""
        if on == self._collapsed:
            return
        self._collapsed = on
        try:
            if on:
                if self._ph_label is None:
                    self._ph_label = tk.Label(self.frame, text=self._empty_text(),
                                              bg=PLOT["bg"], fg=PLOT["muted"],
                                              font=make_font(9), anchor="w", padx=12, pady=8)
                self._ph_label.configure(text=self._empty_text())
                self._cv_frame.pack_forget()
                for f in (self._tb_frame, self._bar):
                    if f is not None:
                        f.pack_forget()
                self._ph_label.pack(side="top", fill="x")
                # The slot and the frame holding it stop taking the room left:
                # packed to expand, on a grid row with weight, or of a fixed height.
                self._unexpanded = []
                for w in (self.frame, self.frame.master):
                    try:
                        mgr = w.winfo_manager()
                        if mgr == "pack" and int(w.pack_info().get("expand", 0)):
                            w.pack_configure(expand=False, fill="x")
                            self._unexpanded.append(("pack", w, None))
                        elif mgr == "grid" and w is self.frame.master:
                            row = int(w.grid_info()["row"])
                            weight = int(w.master.grid_rowconfigure(row)["weight"])
                            if weight:
                                w.master.grid_rowconfigure(row, weight=0)
                                self._unexpanded.append(("grid", w.master, (row, weight)))
                        if w is self.frame.master and not w.pack_propagate():
                            h = int(w.cget("height"))
                            self._ph_label.update_idletasks()
                            w.configure(height=self._ph_label.winfo_reqheight() + 2)
                            self._unexpanded.append(("height", w, h))
                    except (tk.TclError, ValueError, KeyError, AttributeError):
                        pass
            else:
                if self._ph_label is not None:
                    self._ph_label.pack_forget()
                for kind, w, arg in self._unexpanded:
                    try:
                        if kind == "pack":
                            w.pack_configure(expand=True, fill="both")
                        elif kind == "grid":
                            w.grid_rowconfigure(arg[0], weight=arg[1])
                        else:
                            w.configure(height=arg)
                    except tk.TclError:
                        pass
                self._unexpanded = []
                if self._tb_frame is not None:
                    self._tb_frame.pack(side="bottom", fill="x")
                self._cv_frame.pack(side="top", fill="both", expand=True)
                if self._bar is not None:
                    self._bar.pack(side="top", fill="x", before=self._cv_frame)
        except tk.TclError as exc:
            log.debug("collapse: %s", exc)

    def _show_placeholder(self, force: bool = False) -> None:
        self._is_placeholder = True
        if self._collapse_empty and self._collapsed and self._ph_label is not None:
            self._ph_label.configure(text=self._empty_text())
        if self._collapse_empty:
            self._set_collapsed(True)
        if not force and (self._hidden() or CanvasSlot.building):
            self._defer("placeholder")
            return
        self._pending = None
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(PLOT["axes"])
        # Wrapped to the figure's width: in a small figure (Signal quality)
        # one long line was cut at both edges.
        import textwrap
        text = self._empty_text()
        try:
            w_pt = float(self.fig.get_figwidth()) * 72.0
            n = max(16, int(w_pt * 0.9 / (9 * 0.55)))
            text = "\n".join(textwrap.wrap(text, n)) or text
        except (TypeError, ValueError):
            pass
        ax.text(0.5, 0.5, text,
                ha="center", va="center", color=PLOT["muted"],
                transform=ax.transAxes, fontsize=9, linespacing=1.4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(PLOT["border"])
        self.canvas.draw_idle()

    # ── Mouse-wheel zoom of the Y axis ────────────────────────────────────
    WHEEL_ZOOM_IN = 0.8          # Y span factor per wheel notch away from you
    WHEEL_MIN_SPAN = 0.01        # deepest zoom: 1 % of the span as drawn
    YTICK_ROOM = "000.00"        # the widest tick label a zoom may show

    def _reserve_ytick_room(self) -> None:
        """Lay the figure out for tick labels as wide as YTICK_ROOM, with an
        invisible label of that width beside each Y axis: zooming then never
        widens the labels past the room left for them, so the frozen layout
        (enable_wheel_yzoom) needs no change and nothing overlaps the axis
        title. Offsets ("+1.4e2") are turned off for the same reason."""
        from matplotlib.transforms import offset_copy
        for ax in self.fig.axes:
            if not (ax.get_visible() and ax.yaxis.get_visible()):
                continue
            ticks = ax.yaxis.get_major_ticks()
            if not ticks:
                continue
            try:
                ax.ticklabel_format(axis="y", useOffset=False)
            except (AttributeError, ValueError):
                pass                       # not a ScalarFormatter: leave it
            t0 = ticks[0]
            size = t0.label1.get_fontsize()
            shift = t0.get_tick_padding() + t0.get_pad()
            ax.text(0.0, 0.5, self.YTICK_ROOM, fontsize=size, ha="right", va="center",
                    alpha=0.0, transform=offset_copy(ax.transAxes, fig=self.fig,
                                                     x=-shift, units="points"))
            # The axis title follows the tick labels left as they widen: keep
            # its room too, beyond the widest labels (≈0.62 em per digit).
            label = ax.yaxis.label
            if label.get_text():
                x_lab = shift + 0.62 * size * len(self.YTICK_ROOM) + ax.yaxis.labelpad
                ax.text(0.0, 0.5, label.get_text(), fontsize=label.get_fontsize(),
                        rotation=90, ha="right", va="center", alpha=0.0,
                        transform=offset_copy(ax.transAxes, fig=self.fig,
                                              x=-x_lab, units="points"))

    def _freeze_layout(self) -> None:
        """constrained_layout re-flows the figure on every draw: a zoom or pan
        that changes the width of the tick labels ("140" -> "142.5" ->
        "143.25") would move and shrink the panels. The positions it last
        computed are kept until the next full redraw (_redraw)."""
        if not getattr(self, "_layout_frozen", False):
            engine = self.fig.get_layout_engine()
            if engine is not None and type(engine).__name__ == "ConstrainedLayoutEngine":
                self.fig.set_layout_engine("none")
                self._layout_frozen = True

    def _on_toolbar_press(self, _event: Any = None) -> None:
        """A press with the toolbar's zoom or pan tool on: the layout is
        frozen first, so the zoom does not resize the panels."""
        tb = getattr(self, "_toolbar", None)
        if tb is not None and str(getattr(tb, "mode", "")):
            self._freeze_layout()

    def enable_wheel_yzoom(self) -> None:
        """Mouse wheel over a panel zooms its Y axis around the pointer (away
        from you: in, towards you: out) -- both axes of an equal-aspect panel
        (Poincaré), and with it every such panel sharing its ranges; the
        middle button (Option+click on a Mac) restores the limits as drawn. Bound on the canvas widget and ending the
        event there, so the wheel does not also scroll an enclosing page
        (CTkScrollableFrame) or reach matplotlib's own wheel handler. While
        the page is being scrolled (a notch within SCROLL_LATCH_S that no
        panel took) the wheel goes on scrolling it instead."""
        w = self.canvas.get_tk_widget()
        self._wheel_zoom = True
        root = w.winfo_toplevel()
        if not getattr(root, "_ecg_wheel_latch", False):
            # A notch no panel took (it ends its own with "break"): a page scrolls.
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                w.bind_all(seq, _note_free_wheel, add="+")
            root._ecg_wheel_latch = True      # type: ignore[attr-defined]
        if self._draw_fn is not None:        # already drawn: lay it out for the room
            self._redraw()

        def _axes_at(x: int, y: int) -> "tuple[Any, float, float]":
            # Tk y runs down from the widget's top, matplotlib's display y up
            # from the figure's bottom.
            yd = w.winfo_height() - y
            for ax in self.fig.axes:
                if ax.get_visible() and ax.bbox.contains(x, yd):
                    xc, yc = ax.transData.inverted().transform((x, yd))
                    return ax, float(xc), float(yc)
            return None, float("nan"), float("nan")

        def _square(ax: Any) -> bool:
            # An equal-aspect plot (Poincaré): zooming Y alone would reshape
            # its box to keep the aspect, so both axes zoom together.
            asp = ax.get_aspect()
            return asp == "equal" or (isinstance(asp, (int, float)) and asp == 1.0)

        def _group(ax: Any) -> "list[Any]":
            """*ax* and, when square, every square panel showing the same
            ranges: side-by-side Poincaré panels keep one common scale."""
            if not _square(ax):
                return [ax]
            lims = (ax.get_xlim(), ax.get_ylim())
            return [a for a in self.fig.axes if a is ax or (
                a.get_visible() and _square(a) and (a.get_xlim(), a.get_ylim()) == lims)]

        _freeze_layout = self._freeze_layout

        def _zoom(x: int, y: int, zoom_in: bool) -> str:
            if _page_scrolling():
                return ""                         # the page goes on scrolling
            ax, xc, yc = _axes_at(x, y)
            if ax is None or not np.isfinite(yc):
                return ""
            _freeze_layout()
            square = _square(ax)
            group = _group(ax)
            for a in group:
                if not hasattr(a, "_wheel_home_ylim"):
                    a._wheel_home_ylim = a.get_ylim()   # type: ignore[attr-defined]
                    a._wheel_home_xlim = a.get_xlim()   # type: ignore[attr-defined]
            f = self.WHEEL_ZOOM_IN if zoom_in else 1.0 / self.WHEEL_ZOOM_IN
            lo, hi = ax.get_ylim()
            h_lo, h_hi = ax._wheel_home_ylim       # type: ignore[attr-defined]
            if zoom_in and (hi - lo) * f < self.WHEEL_MIN_SPAN * abs(h_hi - h_lo):
                return "break"                    # deepest zoom reached
            new_y = (yc - (yc - lo) * f, yc + (hi - yc) * f)
            if square:
                xlo, xhi = ax.get_xlim()
                new_x = (xc - (xc - xlo) * f, xc + (xhi - xc) * f)
            for a in group:
                a.set_ylim(*new_y)
                if square:
                    a.set_xlim(*new_x)
            self.canvas.draw_idle()
            return "break"

        def _on_wheel(e: Any) -> str:          # Windows / macOS
            # Outside a panel ("" = carry on) the page scrolls as before.
            if _axes_at(e.x, e.y)[0] is not None and not _page_scrolling() \
                    and not WHEEL.notch(e):
                return "break"             # between two notches of a trackpad
            return _zoom(e.x, e.y, e.delta > 0)

        def _on_middle(e: Any) -> "Optional[str]":
            ax, _xc, _yc = _axes_at(e.x, e.y)
            if ax is None or getattr(ax, "_wheel_home_ylim", None) is None:
                return None
            for a in _group(ax):
                home_y = getattr(a, "_wheel_home_ylim", None)
                if home_y is None:
                    continue
                a.set_ylim(*home_y)
                if _square(a):
                    a.set_xlim(*a._wheel_home_xlim)   # type: ignore[attr-defined]
            self.canvas.draw_idle()
            return "break"

        w.bind("<MouseWheel>", _on_wheel)
        w.bind("<Button-4>", lambda e: _zoom(e.x, e.y, True))    # X11
        w.bind("<Button-5>", lambda e: _zoom(e.x, e.y, False))
        for seq in reset_click_sequences():
            w.bind(seq, _on_middle)

    def update(self, draw_fn: Any) -> None:
        """Store *draw_fn* and immediately render it.

        draw_fn(fig) receives the matplotlib Figure and must populate it.
        Replayed automatically on resize.  Must be called from the main thread.
        """
        self._draw_fn = draw_fn
        self._is_placeholder = False
        self._redraw()