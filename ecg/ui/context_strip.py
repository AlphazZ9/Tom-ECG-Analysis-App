# -*- coding: utf-8 -*-
"""
ecg.ui.context_strip
--------------------
The strip above every tab (what the numbers on screen rest on: window, beats,
RR bounds, exclusions, artifact correction, QTc formula, computed and edited
times), and the per-tab states on the tab bar.

Everything is derived from existing state on a short tick rather than pushed
from each code path: window, bounds and formula can change through many
widgets, and a missed hook would leave a stale state on screen. A refresh only
reads; nothing here computes a metric. Mixin of ECGApp (see ecg/ui/app.py).
"""
from __future__ import annotations

import contextlib
import datetime as dt
import logging
import tkinter as tk
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.core.analysis import QTC_FORMULA_LABELS, normalize_qtc_formula, rr_bounds_text
from ecg.core.models import QT_REPORTED
from ecg.core.metric_table import MISSING, MetricTable, build_metric_table
from ecg.ui.freshness import COMPUTING, NOT_COMPUTED, OUT_OF_DATE, UP_TO_DATE, combine_states
from ecg.ui.tabbar import STATE_GLYPHS, state_color
from ecg.ui.tab_keys import TAB_COMPARE, TAB_DETECTION, TAB_MODULES, TAB_REPORT
from ecg.ui.theme import (
    THEME, CARD, BORDER, TEXT, MUTED, SPACE_XS, SPACE_S, FONT_SMALL, STRIP_BG, ACCENT_TEXT, WARN_TEXT, STRIP_EDGE,
    input_style,
)

# pyright: reportGeneralTypeIssues=false
if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

log = logging.getLogger("ecg")

REFRESH_MS = 500
# Ticks without a job before a chain that stopped no longer shows as computing:
# long enough for the plots a job draws before the next one starts.
_RUNNING_GRACE_TICKS = 10
_ROW_H = 22

# A view's own status line -> the module it reports on.
_STATUS_LINES = (("lbl_freq_status", "frequency"), ("lbl_nonlin_status", "nonlinear"),
                 ("lbl_ivl_status", "intervals"), ("lbl_roll_status", "rolling"),
                 ("lbl_epoch_count", "epochs"), ("lbl_auto_status", "autonomic"),
                 ("lbl_evt_status", "event_locked"), ("lbl_arrhythmia_status", "events"))

# What a shell tick refreshes, in order (see ContextStripMixin._refresh_shell).
_SHELL_REFRESHES = ("_refresh_tab_states", "_refresh_context_strip", "_refresh_quality_live",
                    "_refresh_time_banner", "_refresh_morphology", "_refresh_events_readout",
                    "_refresh_status_lines", "_update_topbar_filename", "_refresh_report",
                    "_refresh_compare_if_open", "_refresh_empty_states",
                    "_refresh_compute_states", "_refresh_group_recording")

# Empty states (CanvasSlot.prerequisite): the first step still to do.
EMPTY_NO_RECORDING = "Open a recording to start: Open, top right (the Group tab needs none)"
EMPTY_NO_PEAKS = "Find the R peaks first: Detect Peaks or Analyze all, top right"

TONE_HEAD = "head"
TONE_NORMAL = "normal"
TONE_WARN = "warn"
TONE_MUTED = "muted"


_KIND_KEYS = ("fg_color", "hover_color", "text_color", "border_width", "border_color", "font")


def set_compute_button_kind(btn: Any, kind: str) -> None:
    """*btn* in the primary (something to compute) or secondary (up to date)
    look; a disabled button keeps its look (app_async greys it while busy)."""
    try:
        btn._compute_kind = kind      # also read by _set_btn_enabled
        if not btn.winfo_exists() or str(btn.cget("state")) == "disabled":
            return
        from ecg.ui.theme import button_style
        style = button_style(kind)
        if str(btn.cget("fg_color")) == str(style["fg_color"]):
            return
        btn.configure(**{k: style[k] for k in _KIND_KEYS if k in style})
        btn._ecg_look = (True, kind)
    except tk.TclError:
        pass


@dataclass(frozen=True)
class StripField:
    key: str
    text: str
    tone: str = TONE_NORMAL


def _font(bold: bool = False) -> tuple:
    # Plain Tk labels here (cheap to reflow); a negative size is in pixels, the
    # unit the CTk fonts around them use.
    size = -int(round(12 * THEME.font_scale))
    return (THEME.font_family, size, "bold") if bold else (THEME.font_family, size)


def _number(v: float) -> str:
    return f"{float(v):.1f}".rstrip("0").rstrip(".")


def window_text(window: Any, signal_end_s: "Optional[float]") -> str:
    """'0–300 s': *window* as stored, 0 meaning signal start / end."""
    t0, t1 = window if window is not None else (0.0, 0.0)
    t0 = float(t0 or 0.0)
    t1 = float(t1 or 0.0) or signal_end_s
    if t1 is None:
        return MISSING
    return f"{_number(t0)}–{_number(t1)} s"


def exclusion_field(t: "Optional[MetricTable]", noisy: bool = False) -> StripField:
    """How many RR intervals HRV left out and why, from the table's rr.* rows."""
    if t is None or not t.has("rr.n_excluded"):
        return StripField("excluded", f"RR excluded: {MISSING}", TONE_MUTED)
    n = int(t.value("rr.n_excluded"))
    if n <= 0:
        return StripField("excluded", "0 RR excluded")
    parts = [f"{int(t.value(key, 0))} {name}" for key, name in (
        ("rr.n_too_short", "too short"), ("rr.n_too_long", "too long"),
        ("rr.n_spanning_removed",
         "in a noisy region or across a removed or missed beat" if noisy
         else "spanning a removed or missed beat")) if t.value(key, 0)]
    parts.append(f"{float(t.value('rr.excluded_pct', 0.0)):.2f} %")
    return StripField("excluded", f"{n} RR excluded ({' · '.join(parts)})", TONE_WARN)


def artifact_field(t: MetricTable) -> StripField:
    if not t.has("artifact.removed"):
        return StripField("artifact", "Artifact correction: not applied")
    n = int(t.value("artifact.removed"))
    return StripField("artifact", "Artifact correction: "
                      + (f"{n} beat{'s' if n != 1 else ''} removed" if n else "no beat removed"))


def times_text(computed_at: "Optional[str]", edited_at: "Optional[str]",
               now: "Optional[dt.datetime]" = None) -> str:
    """'Computed 14:32 · peaks edited 14:35'; the date is added when not today."""
    now = now or dt.datetime.now()

    def fmt(iso: "Optional[str]") -> str:
        try:
            when = dt.datetime.fromisoformat(str(iso))
        except ValueError:
            return ""
        return when.strftime("%H:%M" if when.date() == now.date() else "%Y-%m-%d %H:%M")

    parts = []
    if computed_at and fmt(computed_at):
        parts.append(f"Computed {fmt(computed_at)}")
    if edited_at and fmt(edited_at):
        parts.append(f"peaks edited {fmt(edited_at)}")
    return " · ".join(parts)


def context_fields(results: "Optional[dict]", table: "Optional[MetricTable]",
                   artifact_table: MetricTable, has_signal: bool, n_peaks: "Optional[int]",
                   window: Any, signal_end_s: "Optional[float]",
                   current_rr: "tuple[float, float]", qtc_formula: str,
                   noisy: bool = False) -> "list[StripField]":
    """The strip's fields. With core results they say what those were computed
    on; without, what the next Analyze would use."""
    if not has_signal:
        head = "No recording"
    else:
        head = "Analysed" if results is not None else "Not analysed"
    if results is not None and table is not None and table.has("hr.n_beats"):
        n_peaks = int(table.value("hr.n_beats"))
    lo, hi = current_rr
    if table is not None and table.has("rr.rr_min_ms"):
        lo, hi = table.value("rr.rr_min_ms"), table.value("rr.rr_max_ms")
    return [
        StripField("head", head, TONE_HEAD),
        StripField("window", f"Window {window_text(window, signal_end_s) if has_signal else MISSING}"),
        StripField("beats", f"{n_peaks if n_peaks is not None else MISSING} peaks"),
        StripField("rr", f"RR bounds {rr_bounds_text(lo, hi, 1)}"),
        exclusion_field(table, noisy),
        artifact_field(artifact_table),
    ] + ([StripField("qtc", "QTc: " + QTC_FORMULA_LABELS[normalize_qtc_formula(qtc_formula)])]
         if QT_REPORTED else [])          # no QTc while QT is not reported


def pending_window_field(results: "Optional[dict]", analysed: Any, applied: Any,
                         signal_end_s: "Optional[float]") -> "Optional[StripField]":
    """With core results, a window applied since they were computed: the
    window entries already show it, so the strip says what the numbers on
    screen still rest on. None otherwise."""
    if results is None:
        return None
    done, new = window_text(analysed, signal_end_s), window_text(applied, signal_end_s)
    if done == new:
        return None
    return StripField("window_pending", f"Results on {done}: Analyze to use {new}", TONE_WARN)


def unapplied_window_field(typed: "tuple[str, str]", applied: Any) -> "Optional[StripField]":
    """Window entries that do not say the applied window (typed, not yet
    applied): the entries stand where the strip states the window, so the
    strip says the next Analyze would not use them. None when they agree."""
    try:
        t0, t1 = (float(v.strip()) if v.strip() else 0.0 for v in typed)
    except ValueError:
        t0 = t1 = float("nan")
    a0, a1 = applied if applied is not None else (0.0, 0.0)
    if abs(t0 - float(a0 or 0.0)) < 1e-9 and abs(t1 - float(a1 or 0.0)) < 1e-9:
        return None
    return StripField("window_unapplied", "Window typed, not applied: Enter or Apply", TONE_WARN)


def tab_states(states: "dict[str, str]", has_peaks: bool,
               running: "Iterable[str]" = ()) -> "dict[str, str]":
    """Tab -> state. Signal & Detection judges the peaks themselves: they are
    current as soon as they exist, whatever was computed from them. A tab with
    a module in *running* is computing, whatever its parts say; Report holds
    them all, so it is computing as soon as one of them is."""
    running = set(running)
    out = {TAB_DETECTION: UP_TO_DATE if has_peaks else NOT_COMPUTED}
    # Compare segments computes on demand from the peaks: their state.
    out[TAB_COMPARE] = out[TAB_DETECTION]
    for tab, modules in TAB_MODULES.items():
        out[tab] = (COMPUTING if running.intersection(modules)
                    else combine_states(states[m] for m in modules))
    if running:
        out[TAB_REPORT] = COMPUTING
    return out


class ContextStrip(tk.Frame):
    """Fields left to right, wrapping onto further rows when they do not fit;
    the times docked right. A field can be shown by an editor instead of its
    text (set_editor): the analysis window is edited in place."""

    def __init__(self, parent) -> None:
        # The mockup's strip: pale blue, 8 px above and below, 24 px margins.
        super().__init__(parent, bg=STRIP_BG, bd=0, highlightthickness=0)
        tk.Frame(self, height=1, bg=BORDER).pack(side="bottom", fill="x")
        self._times = tk.Label(self, text="", bg=STRIP_BG, fg=MUTED, font=_font())
        self._times.pack(side="right", anchor="n", padx=(SPACE_S, 24), pady=8)
        self._flow = tk.Frame(self, bg=STRIP_BG, height=_ROW_H, bd=0, highlightthickness=0)
        self._flow.pack(side="left", fill="x", expand=True, padx=(24, 0), pady=8)
        self._flow.bind("<Configure>", lambda _e: self._reflow())
        self._labels: "dict[str, tk.Label]" = {}
        self._editors: "dict[str, tk.Misc]" = {}
        self._fields: "list[StripField]" = []

    @property
    def flow(self) -> tk.Frame:
        """The parent of the fields, and of an editor given to set_editor."""
        return self._flow

    def set_editor(self, key: str, widget) -> None:
        """*widget* (a child of .flow) stands where field *key* would; the
        field's text still counts in text()."""
        self._editors[key] = widget
        widget.bind("<Configure>", lambda _e: self.after_idle(self._reflow), add="+")

    def _item(self, key: str):
        return self._editors.get(key) or self._labels[key]

    @staticmethod
    def _color(tone: str) -> str:
        return {TONE_HEAD: ACCENT_TEXT, TONE_WARN: WARN_TEXT, TONE_MUTED: MUTED}.get(tone, TEXT)

    def show(self, fields: "list[StripField]", times: str) -> None:
        if fields != self._fields:
            self._fields = list(fields)
            shown = {f.key for f in fields}
            for key, lbl in self._labels.items():
                if key not in shown:
                    lbl.place_forget()      # a field that comes and goes
            for f in fields:
                if f.key in self._editors:
                    continue
                lbl = self._labels.get(f.key)
                if lbl is None:
                    lbl = self._labels[f.key] = tk.Label(self._flow, bg=STRIP_BG, bd=0)
                lbl.configure(text=f.text, fg=self._color(f.tone), font=_font(f.tone == TONE_HEAD))
            self._reflow()
        if self._times.cget("text") != times:
            self._times.configure(text=times)
            self.after_idle(self._reflow)

    def text(self) -> str:
        return " | ".join(f.text for f in self._fields)

    def times(self) -> str:
        return self._times.cget("text")

    def _reflow(self) -> None:
        width = self._flow.winfo_width()
        if width <= 1:
            return
        # At least one label's own height: the Theme dialog scales the font.
        row_h = max([_ROW_H] + [self._item(f.key).winfo_reqheight() for f in self._fields])
        x = y = 0
        for f in self._fields:
            lbl = self._item(f.key)
            w = lbl.winfo_reqwidth()
            if x and x + w > width:
                x, y = 0, y + row_h + 6         # 6 px between wrapped rows
            lbl.place(x=x, y=y, height=row_h)
            x += w + 20                     # the mockup's 20 px between fields
        if int(self._flow.cget("height")) != y + row_h:  # noqa: SIM102
            self._flow.configure(height=y + row_h)


class ContextStripMixin:
    """ECGApp: the context strip and the per-tab states."""

    _status_lines_saved: "dict[str, tuple]" = {}

    def _build_context_strip(self: ECGApp, parent) -> None:
        self._status_lines_saved = {}
        self._t1_placeholder = None
        # Built but not shown (removed from the screen at the user's request):
        # its fields and the analysis-window entries are still kept up to date
        # by the code that reads them (sessions, tab states, Report).
        self.context_strip = ContextStrip(parent)
        self._build_window_editor(self.context_strip)

    def _build_window_editor(self: ECGApp, strip: ContextStrip) -> None:
        """The analysis window, edited where it is stated: From / To (empty =
        signal start / end), Apply, Full. Same entries and handlers as the
        sidebar's Analysis window had (ent_analysis_t0/t1, Apply / Full)."""
        ed = tk.Frame(strip.flow, bg=STRIP_BG, bd=0, highlightthickness=0)
        tk.Label(ed, text="Window", bg=STRIP_BG, fg=TEXT, font=_font()).pack(side="left",
                                                                           padx=(0, 6))
        # The mockup's compact bold entries with a blue edge.
        entry = dict(width=58, **input_style(strip=True))
        self.ent_analysis_t0 = ctk.CTkEntry(ed, placeholder_text="0", **entry)
        self.ent_analysis_t0.pack(side="left")
        tk.Label(ed, text="–", bg=STRIP_BG, fg=TEXT, font=_font()).pack(side="left", padx=SPACE_XS)
        self.ent_analysis_t1 = ctk.CTkEntry(ed, placeholder_text="end", **entry)
        self.ent_analysis_t1.pack(side="left")
        tk.Label(ed, text="s", bg=STRIP_BG, fg=TEXT, font=_font()).pack(side="left",
                                                                      padx=(SPACE_XS, 6))
        for ent in (self.ent_analysis_t0, self.ent_analysis_t1):
            ent.bind("<Return>", lambda _e: self._apply_analysis_window())
            self._bind_hover_tip(ent, "Analysis window (s): empty = signal start / end. "
                                      "Enter or Apply, then Analyze.")
        # Apply and Full: the strip's small white buttons with blue text.
        button = dict(height=entry["height"], font=_font(), corner_radius=4, fg_color=CARD,
                      hover_color=STRIP_BG, text_color=ACCENT_TEXT, border_width=1,
                      border_color=STRIP_EDGE)
        ctk.CTkButton(ed, text="Apply", width=52, command=self._apply_analysis_window,
                      **button).pack(side="left", padx=(0, 6))
        btn_full = ctk.CTkButton(ed, text="Full", width=44,
                                 command=self._reset_analysis_window, **button)
        btn_full.pack(side="left")
        self._bind_hover_tip(btn_full, "Analysis window = the whole signal")
        strip.set_editor("window", ed)
        # The feedback the sidebar printed under these entries is the strip's
        # own fields now (window, peaks, RR excluded, pending window).
        self.lbl_analysis_window = None

    def _show_window_in_entries(self: ECGApp) -> None:
        """The entries say the applied window (empty = signal start / end).
        Called where the window is reset to the full signal (new file, Detect
        Peaks): entries left as typed would state a window nothing rests on."""
        for ent, value in ((getattr(self, "ent_analysis_t0", None), self.analysis.t_start),
                           (getattr(self, "ent_analysis_t1", None), self.analysis.t_end)):
            if ent is None:
                continue
            ent.delete(0, "end")
            if value and value > 0:
                ent.insert(0, _number(value))
            else:
                # CTk shows a placeholder again only on focus-out: an emptied
                # To entry would hide the signal end it stands for. Never
                # while typing in it (the placeholder would be typed into).
                show = getattr(ent, "_activate_placeholder", None)
                try:
                    focus = str(self.focus_get() or "")
                except Exception:     # a dialog's focus can be a destroyed widget
                    focus = ""
                if show is not None and not (focus and focus.startswith(str(ent))):
                    show()

    def _refresh_window_placeholder(self: ECGApp, signal_end_s: "Optional[float]") -> None:
        """An empty To entry shows the signal end it stands for (greyed).
        Never while typing in it: CTk would write the placeholder into it."""
        ent = getattr(self, "ent_analysis_t1", None)
        text = _number(signal_end_s) if signal_end_s else "end"
        if ent is None or text == self._t1_placeholder:
            return
        try:
            focus = self.focus_get()
        except Exception:     # a dialog's focus can be a destroyed widget
            focus = None
        if focus is not None and str(focus).startswith(str(ent)):
            return
        ent.configure(placeholder_text=text)
        self._t1_placeholder = text

    def _bind_tab_state_hints(self: ECGApp) -> None:
        """Hovering a tab says its state and why, in the status bar; what that
        one line cannot hold opens in full under the tab."""
        for name in self.tabs.names():
            for w in self.tabs.head_widgets(name):
                self._bind_hover_tip(w, lambda n=name: self.tabs.state_text(n))
                w.bind("<Enter>", lambda _e, n=name: self._show_tab_hint(n))
                w.bind("<Leave>", lambda _e: self.tabs.hide_hint())

    def _show_tab_hint(self: ECGApp, name: str) -> None:
        text = self.tabs.state_text(name)
        if self._fit_status_text(text) != text:
            self.tabs.show_hint(name)

    def _start_shell_tick(self: ECGApp) -> None:
        self._refresh_shell()
        self.after(REFRESH_MS, self._start_shell_tick)

    def _refresh_shell(self: ECGApp) -> None:
        """Strip, tab states and the quality panel's live fields. Never raises:
        it runs on a timer, possibly while a job is landing.

        Each refresh runs on its own: one that fails (a widget not built yet, a
        job half landed) is logged and skipped, and the ones after it still run.
        A single shared try once let one failing step silence the Report and
        Compare refreshes on every tick. The Rhythm & HRV page has no banner of
        its own to refresh: its out-of-date state is on the tab and its status
        lines, both refreshed here."""
        fresh = getattr(self, "freshness", None)
        with (fresh.one_basis() if fresh is not None else contextlib.nullcontext()):
            for name in _SHELL_REFRESHES:
                try:
                    getattr(self, name)()
                except Exception as exc:
                    log.debug("shell refresh %s skipped: %s", name, exc, exc_info=True)

    def _add_compute_state(self: ECGApp, btn, source: "tuple[str, ...] | Callable[[], str]") -> Any:
        """The state of what *btn* computes, right after it in its row: the
        tab bar's glyphs and words (● up to date, ◆ out of date, ○ not
        computed, ◐ computing). *source* is the freshness modules the button
        computes, or a function giving the state. Refreshed by the shell tick."""
        lbl = ctk.CTkLabel(btn.master, text="", font=FONT_SMALL, text_color=MUTED, anchor="w")
        try:
            side = btn.pack_info().get("side", "left")
        except Exception:                   # not packed (yet): beside it anyway
            side = "left"
        lbl.pack(side=side, after=btn, padx=(SPACE_S, SPACE_S))
        if not hasattr(self, "_compute_states"):
            self._compute_states = []
        self._compute_states.append((lbl, source))
        # A blue (primary) compute button turns quiet while what it computes
        # is up to date, so the one action still to do stands out.
        try:
            from ecg.ui import theme as _th
            if str(btn.cget("fg_color")) == str(_th.BLUE):
                lbl._compute_btn = btn
                btn._compute_kind = "primary"
        except Exception as exc:
            log.debug("compute button style not tracked: %s", exc)
        self._apply_compute_state(lbl, source, self._running_modules())
        return lbl

    def _compute_state_of(self: ECGApp, source, running: "set[str]") -> str:
        if callable(source):
            return source()
        if any(m in running for m in source):
            return COMPUTING
        return combine_states(self.freshness.status(m).state for m in source)

    def _apply_compute_state(self: ECGApp, lbl, source, running: "set[str]") -> None:
        state = self._compute_state_of(source, running)
        text = f"{STATE_GLYPHS[state]} {state}"
        if lbl.cget("text") != text:
            lbl.configure(text=text, text_color=state_color(state))
        btn = getattr(lbl, "_compute_btn", None)
        if btn is not None:
            set_compute_button_kind(btn, "secondary" if state == UP_TO_DATE else "primary")

    def _refresh_compute_states(self: ECGApp) -> None:
        """Every compute button's state; one whose widgets a rebuild
        destroyed is dropped."""
        items = getattr(self, "_compute_states", None)
        if not items:
            return
        running = self._running_modules()
        kept = []
        for lbl, source in items:
            try:
                if not lbl.winfo_exists():
                    continue
                self._apply_compute_state(lbl, source, running)
            except tk.TclError:
                continue
            except Exception as exc:
                log.debug("compute state not refreshed: %s", exc)
            kept.append((lbl, source))
        self._compute_states = kept

    def _empty_state_hint(self: ECGApp) -> "Optional[str]":
        """What an empty figure says while a step before its own is missing:
        no recording open, or no R peaks yet. None once both are there (each
        figure then names its own action)."""
        if getattr(self.signal, "raw", None) is None:
            return EMPTY_NO_RECORDING
        rp = self.detection.rpeaks_ok
        if rp is None or len(rp) == 0:
            return EMPTY_NO_PEAKS
        return None

    def _refresh_empty_states(self: ECGApp) -> None:
        """Empty figures redrawn when that hint changes (a file opened, peaks
        found or cleared); nothing to do on the other ticks."""
        hint = self._empty_state_hint()
        if hint == getattr(self, "_empty_hint_shown", "unset"):
            return
        self._empty_hint_shown = hint
        for slot in list(self._slots.values()):
            try:
                slot.refresh_placeholder()
            except Exception as exc:
                log.debug("empty state not refreshed: %s", exc)

    def _refresh_compare_if_open(self: ECGApp) -> None:
        if self.tabs.get() == TAB_COMPARE:
            # A new file or new peaks while the tab is open: rebuilt for them.
            self._refresh_compare_tab()

    def _refresh_tab_states(self: ECGApp) -> None:
        fresh = self.freshness
        statuses = {m: fresh.status(m) for m in fresh.states()}
        rp = self.detection.rpeaks_ok
        running = self._running_modules()
        per_tab = tab_states({m: s.state for m, s in statuses.items()},
                             rp is not None and len(rp) > 0, running)
        for tab, state in per_tab.items():
            reasons: "tuple[str, ...]" = ()
            for m in TAB_MODULES.get(tab, ()):
                if m in running:
                    reasons += (f"{m.replace('_', ' ')}: computing",)
                reasons += tuple(f"{m.replace('_', ' ')}: {why}" for why in statuses[m].reasons)
                # One state per tab: its hint says which parts that state leaves out.
                if state == UP_TO_DATE and statuses[m].state == NOT_COMPUTED:
                    reasons += (f"{m.replace('_', ' ')}: not computed",)
            self.tabs.set_state(tab, state, reasons)

    def _refresh_status_lines(self: ECGApp) -> None:
        """A view's own status line says what its last run gave. While that module is
        out of date the state on the tab speaks alone: the line is emptied, and comes
        back when the state does (an undo), unless a job or a reset wrote another."""
        saved = self._status_lines_saved
        running = self.ui.running_modules
        for attr, module in _STATUS_LINES:
            lbl = getattr(self, attr, None)
            if lbl is None:
                continue
            stale = self.freshness.status(module).state == OUT_OF_DATE and module not in running
            text = lbl.cget("text")
            if stale and text:
                saved[attr] = (text, lbl.cget("text_color"))
                lbl.configure(text="")
            elif not stale and not text and attr in saved:
                text, color = saved.pop(attr)
                lbl.configure(text=text, text_color=color)
            elif not stale and text:
                saved.pop(attr, None)

    def _running_modules(self: ECGApp) -> "set[str]":
        """ui.running_modules, dropped once no job has run for a while: a chain
        stops without saying so when a job fails or the busy guard refuses it."""
        ui = self.ui
        if ui.running_modules:
            if getattr(self, "_async_busy", False):
                ui.running_idle_ticks = 0
            else:
                ui.running_idle_ticks += 1
                if ui.running_idle_ticks > _RUNNING_GRACE_TICKS:
                    ui.running_modules.clear()
        return ui.running_modules

    def _context_table(self: ECGApp) -> "tuple[Optional[MetricTable], MetricTable]":
        """(table of the core results, table of the removals still in effect,
        as a session saves them), rebuilt only when the results, the report or
        the peaks change: the tick must stay cheap. rpeaks_ok is reassigned,
        never mutated in place (DetectionState)."""
        a = self.analysis
        r, rep, rp = a.results, a.artifact_report, self.detection.rpeaks_ok
        cached = getattr(self, "_context_table_cache", None)
        if cached is not None and cached[0] is r and cached[1] is rep and cached[2] is rp:
            return cached[3], cached[4]
        table = build_metric_table(r, asymmetry=None) if r is not None else None
        art = build_metric_table(None, artifact_report=self.analysis_ctrl.current_artifact_report())
        self._context_table_cache = (r, rep, rp, table, art)
        return table, art

    def _refresh_context_strip(self: ECGApp) -> None:
        a, sig = self.analysis, self.signal
        table, art = self._context_table()
        peaks = self._windowed_peaks()
        ctrl = self.plot_ctrl
        end = ctrl._signal_end_s()
        analysed = ctrl._report_window() if a.results is not None else (a.t_start, a.t_end)
        fields = context_fields(
            a.results, table, art, has_signal=sig.filtered is not None or sig.raw is not None,
            n_peaks=len(peaks) if peaks is not None else None,
            window=analysed, signal_end_s=end,
            current_rr=self.analysis_ctrl.hrv_rr_bounds(quiet=True),
            qtc_formula=self._qtc_formula(),
            noisy=bool(getattr(a, "noise_regions", None)))
        pending = pending_window_field(a.results, analysed, (a.t_start, a.t_end), end)
        if pending is not None:
            fields.insert([f.key for f in fields].index("window") + 1, pending)
        t0e, t1e = getattr(self, "ent_analysis_t0", None), getattr(self, "ent_analysis_t1", None)
        if t0e is not None and t1e is not None and (sig.filtered is not None or sig.raw is not None):
            typed = unapplied_window_field((t0e.get(), t1e.get()), (a.t_start, a.t_end))
            if typed is not None:
                fields.insert([f.key for f in fields].index("window") + 1, typed)
        self.context_strip.show(fields, times_text(self.ui.computed_at, self.ui.peaks_edited_at))
        self._refresh_window_placeholder(end)
