"""Retake the user guide's screenshots (docs/screenshots) from the real app.

    python tools/screenshots.py [RECORDING] [--out DIR] [--only 04,05] [--list]

RECORDING is any file the app opens. Without it, the synthetic recording
"ectopic_450" of tests/golden/recordings.py is written to a temporary folder
and used: the layout is then right but the content differs from the guide's
(no markers, so the Event-locked shot shows its empty state). For the guide,
use the recording the pictures were made from.

The app is driven as a user would: open the file, Analyze all, then for each
shot the tab, its view, a zoom or a scroll, and a grab of the window (or of
the Parameters dialog). The window is set to 1666 x 919, the size of the
current pictures. Each shot is written as <name>.png in --out (default
docs/screenshots); --only takes the leading numbers of the names.

The grab reads the screen (Pillow's ImageGrab): on macOS the terminal needs
the Screen Recording permission; on Linux an X display (Xvfb works, with a
screen at least 1666 x 919, or the right edge comes out black). Nothing
else is written; HOME is not changed, so your own preferences and theme are
used: point HOME at an empty folder for the default look.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Optional

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

WINDOW = (1666, 919)
STEP_TIMEOUT_S = 300.0
DEFAULT_RECORDING = "ectopic_450"


@dataclass(frozen=True)
class Shot:
    name: str                        # file name without .png
    tab: str
    mode: Optional[str] = None       # Time course view
    window_s: Optional[float] = None  # Detection: visible window (s)
    at_s: Optional[float] = None     # Detection: window start (s)
    scroll: float = 0.0              # fraction of the page scrolled down
    params: bool = False             # grab the Parameters dialog instead


def shots() -> "list[Shot]":
    from ecg.ui.tab_keys import (MODE_AUTONOMIC, MODE_EPOCHS, MODE_SLIDING,
                                 TAB_DETECTION, TAB_EVENTS, TAB_HRV,
                                 TAB_MORPHOLOGY, TAB_REPORT, TAB_TIME_COURSE)
    return [
        Shot("01_detection_overview", TAB_DETECTION, window_s=10.0, at_s=0.0),
        Shot("02_detection_zoom_normal", TAB_DETECTION, window_s=2.0, at_s=60.0),
        Shot("03_detection_zoom_bradycardia", TAB_DETECTION, window_s=4.0, at_s=246.0),
        Shot("04_rhythm_hrv", TAB_HRV),
        Shot("05_rhythm_metrics", TAB_HRV, scroll=0.45),
        Shot("06_rhythm_nonlinear", TAB_HRV, scroll=1.0),
        Shot("08_time_epochs", TAB_TIME_COURSE, mode=MODE_EPOCHS),
        Shot("09_time_sliding", TAB_TIME_COURSE, mode=MODE_SLIDING),
        Shot("14_time_autonomic", TAB_TIME_COURSE, mode=MODE_AUTONOMIC),
        Shot("15_time_event_locked", TAB_TIME_COURSE, mode=MODE_AUTONOMIC, scroll=1.0),
        Shot("10_morphology_intervals", TAB_MORPHOLOGY),
        Shot("11_events", TAB_EVENTS),
        Shot("12_report", TAB_REPORT),
        Shot("13_parameters_dialog", TAB_DETECTION, params=True),
        Shot("13b_parameters_experimental_context", TAB_DETECTION, params=True, scroll=1.0),
    ]


def _scrollable_canvas(widget) -> Any:
    """The canvas of the first CTkScrollableFrame under *widget*, if any."""
    import customtkinter as ctk
    stack = [widget]
    while stack:
        w = stack.pop(0)
        if isinstance(w, ctk.CTkScrollableFrame):
            return w._parent_canvas
        stack.extend(w.winfo_children())
    return None


def _grab(widget, path: str) -> None:
    from PIL import ImageGrab
    widget.update_idletasks()
    x, y = widget.winfo_rootx(), widget.winfo_rooty()
    w, h = widget.winfo_width(), widget.winfo_height()
    ImageGrab.grab(bbox=(x, y, x + w, y + h)).save(path)


def run(recording: str, out_dir: str, wanted: "list[Shot]") -> "list[str]":
    """Take *wanted* in one app; return the errors (empty when all went well)."""
    from ecg.ui.app import ECGApp

    errors: "list[str]" = []
    app = ECGApp()
    app.geometry(f"{WINDOW[0]}x{WINDOW[1]}+0+0")
    app.report_callback_exception = (
        lambda e, v, tb: errors.append("".join(traceback.format_exception(e, v, tb))))
    app._show_error_dialog = lambda op, exc, tb: errors.append(f"{op}: {tb}")

    def busy() -> bool:
        return bool(getattr(app, "_async_busy", False) or getattr(app, "_br_busy", False)
                    or getattr(app.ui, "running_modules", None))

    def show(shot: Shot) -> None:
        app.tabs.set(shot.tab)
        if shot.mode is not None:
            app._show_time_mode(shot.mode)
        if shot.window_s is not None:
            app.ent_window.delete(0, "end")
            app.ent_window.insert(0, f"{shot.window_s:g}")
            app.ent_nav_pos.delete(0, "end")
            app.ent_nav_pos.insert(0, f"{shot.at_s or 0.0:g}")
            app.nav_ctrl.nav_goto()
        if shot.params:
            app._open_params_dialog()

    def take(shot: Shot) -> None:
        target = app
        if shot.params:
            import customtkinter as ctk
            tops = [w for w in app.winfo_children()
                    if isinstance(w, ctk.CTkToplevel) and w.title() == "Parameters"]
            target = tops[-1]
        canvas = _scrollable_canvas(target if shot.params
                                    else app.tabs.tab(shot.tab))
        if shot.scroll and canvas is not None:
            canvas.yview_moveto(shot.scroll)
        target.update()
        _grab(target, os.path.join(out_dir, shot.name + ".png"))
        print(f"  {shot.name}.png", flush=True)
        if canvas is not None and not shot.params:
            canvas.yview_moveto(0.0)
        if shot.params:
            target.grab_release()
            target.destroy()

    steps: "list[tuple[str, Callable[[], Any], Optional[Callable[[], bool]]]]" = [
        ("load", lambda: app._load_path(recording),
         lambda: getattr(app.signal, "raw", None) is not None),
        ("analyze all", app._analyze_all,
         lambda: getattr(app, "_analyze_all_pipeline", None) is None),
    ]
    for shot in wanted:
        steps.append((f"show {shot.name}", lambda s=shot: show(s), None))
        steps.append((f"take {shot.name}", lambda s=shot: take(s), None))

    def start(i: int) -> None:
        if i == len(steps):
            app.quit()
            return
        name, fn, _done = steps[i]
        try:
            fn()
        except Exception:
            errors.append(f"{name}: {traceback.format_exc()}")
        app.after(300, lambda: wait(i, time.time()))

    def wait(i: int, t0: float) -> None:
        name, _fn, done = steps[i]
        ok = not busy() and (done is None or done())
        if not ok and time.time() - t0 < STEP_TIMEOUT_S:
            app.after(50, lambda: wait(i, t0))
            return
        if not ok:
            errors.append(f"{name}: timed out after {STEP_TIMEOUT_S:.0f} s")
        app.after(400, lambda: start(i + 1))       # let the plots draw

    app.update()
    app.after(1000, lambda: start(0))
    app.mainloop()
    try:
        app.destroy()
    except Exception:  # the pictures are taken; a teardown error is not one of them
        pass
    return errors


def main(argv: "Optional[list[str]]" = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recording", nargs="?", help="file to open (default: synthetic)")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "screenshots"))
    ap.add_argument("--only", default="", help="comma-separated leading numbers, e.g. 04,13b")
    ap.add_argument("--list", action="store_true", help="list the shots and stop")
    args = ap.parse_args(argv)

    every = shots()
    if args.list:
        for s in every:
            print(s.name)
        return 0
    keys = [k.strip() for k in args.only.split(",") if k.strip()]
    wanted = [s for s in every if not keys or s.name.split("_")[0] in keys]
    if not wanted:
        print(f"no shot matches --only {args.only}", file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)

    recording = args.recording
    if recording is None:
        from tests.golden.recordings import write_all
        recording = write_all(tempfile.mkdtemp(prefix="ecg_shots_"))[DEFAULT_RECORDING]
        print(f"synthetic recording: {recording}")
    errors = run(recording, args.out, wanted)
    for e in errors:
        print(e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
