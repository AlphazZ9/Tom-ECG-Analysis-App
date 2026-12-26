# -*- coding: utf-8 -*-
"""
ecg.ui.app
----------
ECGApp -- the main application window (CustomTkinter CTk).
Imports all other ecg.* modules and wires them together.
"""
from __future__ import annotations

import logging
import os
import sys

import customtkinter as ctk  # type: ignore[import-untyped]
import tkinter as tk

import matplotlib
import matplotlib.figure
import matplotlib.ticker
if __name__ == "__main__":
    matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
# numpy 2.x may expose only trapezoid; ensure np.trapz alias exists.
if not hasattr(np, "trapz"):
    if hasattr(np, "trapezoid"):
        np.trapz = np.trapezoid  # type: ignore[attr-defined]
    else:
        def _trapz(y, x=None, dx=1.0, axis=-1):
            y_arr = np.asanyarray(y)
            if x is None:
                n = y_arr.shape[axis]
                x = np.arange(n, dtype=float) * dx
            else:
                x = np.asanyarray(x)
            # Broadcasting rules apply; use numpy.diff and slicing
            slice_all = [slice(None)] * y_arr.ndim
            slice1 = slice_all.copy(); slice2 = slice_all.copy()
            slice1[axis] = slice(1, None)
            slice2[axis] = slice(0, -1)
            dx_arr = np.diff(x)
            y_avg = (y_arr[tuple(slice1)] + y_arr[tuple(slice2)]) / 2.0
            return np.sum(y_avg * dx_arr, axis=axis)
        np.trapz = _trapz  # type: ignore[attr-defined]

from PIL import Image, ImageTk
from ecg.io.session import session_exists
# Before any button is made: customtkinter 6 on macOS / Tk 9 drops clicks.
from ecg.ui import ctk_compat
ctk_compat.apply()
from ecg.ui.theme import (
    THEME, apply_theme_config, APP_ICON_PATH, APP_ICON_DIR, APP_ICON_ICO, PANEL, BLUE, GREEN, BG, BORDER,
)
from ecg.ui.dialogs import ThemeDialog
from ecg.ui.mac_input import bind_command

from ecg.ui.app_state_props import StateProps
from ecg.ui.app_toolbar import ToolbarMixin
from ecg.ui.app_header_menus import HeaderMenusMixin
from ecg.ui.app_detection_bar import DetectionBarMixin
from ecg.ui.app_async import AsyncMixin
from ecg.ui.app_helpers import HelpersMixin
from ecg.ui.app_delegates import DelegatesMixin
from ecg.ui.params_dialog import ParamsDialogMixin
from ecg.ui.compare_segments import CompareSegmentsMixin
from ecg.ui.tab_detection import TabDetectionMixin
from ecg.ui.tab_hrv import TabHrvMixin
from ecg.ui.tab_time_course import TabTimeCourseMixin
from ecg.ui.tab_events import TabEventsMixin
from ecg.ui.tab_morphology import TabMorphologyMixin
from ecg.ui.tab_report import TabReportMixin
from ecg.ui.tab_group import TabGroupMixin
from ecg.ui.tab_breathing import BreathingTabMixin
from ecg.ui.tab_keys import TAB_ORDER, TABS_APART
from ecg.ui.plots import CanvasSlot
from ecg.ui.tabbar import TabBar
from ecg.ui.context_strip import ContextStripMixin

log = logging.getLogger("ecg")


class ECGApp(
    StateProps,
    ToolbarMixin,
    HeaderMenusMixin,
    DetectionBarMixin,
    AsyncMixin,
    HelpersMixin,
    DelegatesMixin,
    ParamsDialogMixin,
    CompareSegmentsMixin,
    TabDetectionMixin,
    TabHrvMixin,
    TabTimeCourseMixin,
    TabEventsMixin,
    TabGroupMixin,
    BreathingTabMixin,
    TabMorphologyMixin,
    TabReportMixin,
    ContextStripMixin,
    ctk.CTk,
):

    def __init__(self) -> None:
        super().__init__()
        from ecg import __version__
        self.title(f"ECG Analysis {__version__}")
        self.geometry("1920x1080")
        # Width floor: the header's commands (packed first, see
        # _build_toolbar) need ~1100 px and the Signal & Detection bar about
        # as much; with no sidebar the tabs get the whole width.
        self.minsize(1280, 720)
        # Open maximised: "zoomed" on Windows and macOS; Linux (X11) has no
        # such state and maximises with the -zoomed attribute instead.
        self.after(100, self._maximise)
        self.configure(fg_color=PANEL)

        # Forward declarations for widgets built during _build() — lets Pylance
        # know these attributes exist even though they're assigned later.
        # (declaration moved to _init_state)
        self.ent_subject:  ctk.CTkEntry
        self.ent_fs:       ctk.CTkEntry
        self.ent_epoch:    ctk.CTkEntry
        self.ent_overlap:  ctk.CTkEntry
        self.txt_td:       ctk.CTkTextbox
        self.txt_fd:       ctk.CTkTextbox

        self._load_icon()
        self._init_state()
        self._build()
        self._bind_keyboard_shortcuts()
        self._start_shell_tick()
        # Closing the window (and Quit on macOS) first asks to save the work
        # of the recording open when its session does not hold it.
        self.protocol("WM_DELETE_WINDOW", self._on_close_request)
        if sys.platform == "darwin":
            try:
                self.createcommand("::tk::mac::Quit", self._on_mac_quit)
            except tk.TclError:
                log.debug("macOS Quit command not set", exc_info=True)

    def _on_mac_quit(self) -> None:
        """⌘Q, Quit in the Dock or the menu. Asked from the event loop, not
        from here: macOS is still handling the quit, and an error raised in
        this command ends mainloop(), so the app closed without saving."""
        self.after(10, self._on_close_request)

    def _on_close_request(self) -> None:
        from ecg.ui import unsaved
        if getattr(self, "_close_asked", False):
            return                      # the question is already on screen
        self._close_asked = True
        try:
            unsaved.leave(self, "closing the app", self.destroy)
        finally:
            self._close_asked = False

    # ─── Startup helpers ──────────────────────────────────────


    def _maximise(self) -> None:
        try:
            self.state("zoomed")
        except tk.TclError:
            try:
                self.attributes("-zoomed", True)
            except tk.TclError:
                pass
    def _load_icon(self) -> None:
        """The app's icon on this window, its dialogs and the taskbar.

        Every size is passed to iconphoto so each place picks the drawing
        made for it (the 16-48 px ones have thicker strokes). On Windows the
        .ico is set too: CustomTkinter otherwise replaces the title-bar icon
        of the window -- and of every CTkToplevel dialog -- with its own
        200 ms after creation, unless iconbitmap() was called."""
        if not APP_ICON_PATH:
            return
        try:
            photos = []
            for size in (256, 48, 32, 16):
                png = APP_ICON_DIR / f"icon_{size}.png"
                if png.exists():
                    photos.append(ImageTk.PhotoImage(Image.open(png)))
            if photos:
                # Kept on self: Tk shows nothing once a PhotoImage is collected.
                self._icon_photos = photos
                self.iconphoto(True, *photos)  # type: ignore[arg-type]
            if sys.platform.startswith("win") and APP_ICON_ICO:
                self.iconbitmap(default=APP_ICON_ICO)
                self.iconbitmap(APP_ICON_ICO)
                ico = APP_ICON_ICO
                ctk.CTkToplevel._windows_set_titlebar_icon = (  # type: ignore[method-assign]
                    lambda top: top.iconbitmap(ico))
        except Exception as exc:
            log.debug("App icon not loaded: %s", exc)

    # ════════════════════════════════════════════════════════
    #  UI CONSTRUCTION
    # ════════════════════════════════════════════════════════

    def _build(self) -> None:
        self.update_idletasks()
        # Packed on self, side="top": the header spans the full window width.
        self._build_toolbar()
        # Before the tabs: they read the Recording sheet's entries
        # (ent_subject...) while being built. Popovers are lifted when shown.
        self._build_header_menus()
        # Keyboard navigation shortcuts (active when focus is on the main
        # window -- guarded against firing while the focus is actually in a
        # text entry, where Left/Right must move the text cursor instead).
        self.bind("<Left>",  lambda e: None if self._typing_in_entry() else self._kb_navigate(-1))
        self.bind("<Right>", lambda e: None if self._typing_in_entry() else self._kb_navigate(+1))
        # Breathing doubts: A adds the possible breath of the long interval shown
        # (the tab checks it is the one shown)
        for key in "a":
            for k in (key, key.upper()):
                self.bind(f"<KeyPress-{k}>", lambda e, k=key: None if self._typing_in_entry()
                          else self._breathing_key(k))

        # No sidebar and no right panel: the context strip and the tabs take
        # the whole width. What they held lives in the header (file chip ->
        # Recording sheet, ▾ recent files, ⋯ menu), the context strip
        # (analysis window), the Signal & Detection bar and quality panel, and
        # Report > More.
        # The status bar along the bottom edge, packed before the workspace so
        # it keeps its row when the window is short: the app's one-line
        # feedback channel, with the room the crowded tab row never left it.
        self.status_bar = ctk.CTkFrame(self, fg_color=BG, corner_radius=0, height=26,
                                       border_width=0)
        self.status_bar.pack(side="bottom", fill="x")
        self.status_bar.pack_propagate(False)
        ctk.CTkFrame(self.status_bar, fg_color=BORDER, height=1,
                     corner_radius=0).pack(side="top", fill="x")
        self.main = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=0)
        self.main.pack(side="top", fill="both", expand=True)
        self._build_context_strip(self.main)
        self._build_tabs(self.main)
        # Apply the default state immediately so the Filters popover's
        # FILTER SETTINGS are greyed out at startup (Filtering is OFF by default).
        self.after(50, self._on_filtering_toggle)
        # Global keyboard shortcuts -- guarded the same way as Left/Right
        # above: Ctrl+Z is the near-universal native-undo instinct, so
        # without this guard typing in a field (Project name, Subject ID,
        # Channel) and hitting Ctrl+Z out of habit silently undoes a peak
        # edit instead of the text.
        self.bind("<Control-z>", lambda e: None if self._typing_in_entry() else self._undo_edit(e))
        self.bind("<Control-Z>", lambda e: None if self._typing_in_entry() else self._undo_edit(e))
        self.bind("<Control-y>", lambda e: None if self._typing_in_entry() else self._redo_edit(e))
        self.bind("<Control-Y>", lambda e: None if self._typing_in_entry() else self._redo_edit(e))
        def _undo(e): return None if self._typing_in_entry() else self._undo_edit(e)
        def _redo(e): return None if self._typing_in_entry() else self._redo_edit(e)
        bind_command(self, "z", _undo)
        bind_command(self, "z", _redo, shift=True)
        bind_command(self, "y", _redo)

    # ─── Tabs ─────────────────────────────────────────────────

    def _build_tabs(self, parent) -> None:
        self.tabs = TabBar(parent, command=self._on_main_tab_changed)
        self.tabs.pack(fill="both", expand=True)
        for name in TAB_ORDER:
            self.tabs.add(name, apart=name in TABS_APART)
        self._build_status_label(self.status_bar)

        # Tabs whose widgets nothing else reads are built when first opened:
        # their builders wait here (ecg.ui.tab_time_course._on_main_tab_changed).
        self._lazy_tabs: "dict[str, object]" = {}
        # An empty figure says what is missing first (no file, no peaks).
        CanvasSlot.prerequisite = self._empty_state_hint
        CanvasSlot.building = True
        try:
            self._build_tabs_content()
        finally:
            CanvasSlot.building = False
        # The tab shown draws its placeholders now; the others when opened.
        self.after_idle(self._flush_shown_slots)
        self._bind_tab_state_hints()

    def _build_tabs_content(self) -> None:
        self._build_tab_detection()
        self._build_tab_hrv_unified()
        self._build_tab_time_course()
        self._build_tab_compare()
        self._build_tab_morphology()
        self._build_tab_arrhythmias()
        self._build_tab_breathing()
        self._build_tab_group()
        self._build_tab_report()

    # ════════════════════════════════════════════════════════
    #  APPEARANCE / THEME
    # ════════════════════════════════════════════════════════

    def _open_theme_dialog(self) -> None:
        """Open the appearance settings dialog."""
        dlg = ThemeDialog(self)
        self.wait_window(dlg)

    def _snapshot_ui_state(self) -> dict:
        """Capture all editable widget values before a UI rebuild."""
        return self.session_ctrl.snapshot_ui_state()

    def _restore_ui_state(self, s: dict) -> None:
        """Restore widget values captured before a UI rebuild."""
        self.session_ctrl.restore_ui_state(s)

    def _park_focus(self) -> None:
        """Move the focus to the window. Call before changing the appearance mode
        when a rebuild follows: CTk restores the focus it finds there one tick
        later (on Windows), which fails on a widget the rebuild has destroyed."""
        self.focus_set()

    def _rebuild_ui(self) -> None:
        """Destroy and recreate the entire widget tree with the current theme.

        All application data (signal, results, peaks) is preserved.
        Widget values (threshold, filter settings, etc.) are snapshot and
        restored.  Matplotlib figures are closed before destruction to avoid
        memory leaks.
        """
        # Capture widget values
        ui_state = self._snapshot_ui_state()

        # Close all matplotlib figures before destroying their canvas widgets
        for slot in self._slots.values():
            try:
                plt.close(slot.fig)
            except Exception as _exc:
                log.debug("plt.close(slot.fig) failed: %s", _exc, exc_info=True)

        # Destroy the existing UI
        for child in self.winfo_children():
            try:
                child.destroy()
            except (tk.TclError, AttributeError):
                log.debug("widget already destroyed during the rebuild", exc_info=True)

        # Reset widget registries
        self._slots = {}
        self._kpi   = {}

        # Rebuild from scratch using updated globals
        self._build()

        # Restore widget values
        self._restore_ui_state(ui_state)

        # Restore file info label
        if self._filepath:
            if self.lbl_file is not None:
                self.lbl_file.configure(  # type: ignore[union-attr]
                    text=os.path.basename(self._filepath), text_color=GREEN)
        if self._rpeaks_ok is not None:
            n = len(self._rpeaks_ok)
            if self.lbl_npeaks is not None:
                self.lbl_npeaks.configure(text=f"Peaks detected: {n}", text_color=GREEN)  # type: ignore[union-attr]

        # Restore session / template labels. A recording without a template
        # yet keeps none: it is created at the next Intervals run / Landmarks
        # opening (recording_wave_template, which reports an unused saved
        # default); the label shows the one that would be used.
        if not self._session_dirty:
            self._session_dirty = False
        has_session = bool(
            self._filepath and session_exists(self._filepath))
        self._update_session_ui(has_session=has_session)

        # Enable action buttons if data is ready
        if self._signal_flt is not None and self.btn_save_session is not None:
            self._set_save_session_enabled(True)
        if self._results is not None:
            self._set_result_btns_enabled(
                True, ("btn_run_freq", "btn_run_nonlin", "btn_run_dfa", "btn_run_ivl"))
            if self.btn_save_session is not None:
                self._set_save_session_enabled(True)

        # Repaint signal and results
        apply_theme_config(THEME)
        if self._signal_flt is not None:
            self._draw_detail(self._nav_pos)
        if self._results is not None:
            self.after(80, self._draw_all_results)
            pass  # interpretation removed
        self._update_kpis()
        # The rebuilt analysis-window / Frequency / Non-linear labels start
        # at their defaults: re-derive them from the results, so the orange
        # RR-exclusion line and a withheld spectrum's reason survive a theme
        # toggle (no-op without results).
        self.analysis_ctrl.refresh_result_labels()
        # Time course: results need only peaks (not core results), and their
        # rebuilt views start blank -- redraw them (no-op without a result).
        self.analysis_ctrl.show_epochs()
        self.analysis_ctrl.show_rolling()
        self.analysis_ctrl.show_autonomic()
        self.event_ctrl.show()
        # Events: cards, ribbon and readout of the last classification; the
        # rebuilt tab starts blank, and the zoom on the selected event with it.
        self.analysis_ctrl.show_events()
        # Pre-existing gap, not introduced by the Phase 1 top-bar rework:
        # the correlation badge was never repainted after a theme toggle
        # before, so it silently went blank on every _rebuild_ui(). Cheap
        # fix while already touching this exact code path.
        # Same class of gap: the detection bar's Annotations / Noise chips
        # need a refresh after a full rebuild -- valid here since _build()
        # (called above) has already fully rebuilt every tab and popover.
        self._update_ann_count()
        self._update_noise_count()
        self._refresh_shell()

    # ════════════════════════════════════════════════════════
    #  11. LIVE THEME TOGGLE (no restart needed)
    # ════════════════════════════════════════════════════════

    def _toggle_dark_live(self) -> None:
        """Switch Light <-> Dark and rebuild the UI without restarting.

        Goes through apply_preset() (not a raw THEME.is_dark flip) so colors
        and is_dark change together -- a bare flip left CTk's native dark
        chrome sitting over the light preset's actual colors.
        """
        from ecg.ui.theme import THEME, apply_theme_config
        THEME.apply_preset("Dark" if not THEME.is_dark else "Light")
        self._park_focus()
        apply_theme_config(THEME)
        THEME.save()
        ui_state = self._snapshot_ui_state()
        self._rebuild_ui()
        self._restore_ui_state(ui_state)
        mode = "Dark" if THEME.is_dark else "Light"
        self._set_status(f"Theme: {mode} mode applied", BLUE)


# ════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()

    # The one start-up path (log file, error handlers, Tcl paths, the
    # NeuroKit2 check): ecg.__main__.main().
    from ecg.__main__ import main
    main()
