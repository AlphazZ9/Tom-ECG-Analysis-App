"""The app's log file and its handlers of unexpected errors.

Before this module the app configured no logging: ``log.warning`` /
``log.info`` messages went nowhere useful, an exception in a Tk callback was
printed to stderr -- which a windowed build sends to the null device -- and a
crash in a worker thread vanished. Now:

* ``setup_logging()`` (first thing in ``python -m ecg``) writes the "ecg"
  logger (INFO and up) and every other one (WARNING and up, Python warnings
  included) to a rotating file, 5 x 1 MB, in ``log_dir()``:
  macOS ~/Library/Logs/TomECG, Windows %LOCALAPPDATA%\\TomECG\\Logs, Linux
  $XDG_STATE_HOME/tomecg/logs (~/.local/state/tomecg/logs). Each start
  writes a header (version, OS, Python, Tk, the scientific libraries).
  WARNING and up still go to stderr when there is one.
* ``sys.excepthook`` / ``threading.excepthook`` log an uncaught exception
  with its traceback.
* ``install_tk_handler(app)`` replaces Tk's ``report_callback_exception``:
  the error is logged and shown in the app's error dialog (once a minute at
  most, so a failing redraw cannot bury the user in dialogs), naming the log
  file. Nothing is swallowed: every one is in the log.

If the log folder cannot be written, the app still starts; the reason is
printed to stderr and ``log_path()`` is None.
"""
from __future__ import annotations

import logging
import logging.handlers
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Optional

LOG_NAME = "ecg.log"
MAX_BYTES = 1_000_000
BACKUPS = 4                      # 5 files with the current one
DIALOG_INTERVAL_S = 60.0
_FORMAT = "%(asctime)s %(levelname)-7s %(name)s %(threadName)s: %(message)s"

_state: "dict[str, Any]" = {"path": None, "handler": None, "last_dialog": -1e9}


def log_dir() -> Path:
    """Where the log files go, by OS (see the module docstring)."""
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Logs" / "TomECG"
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")
        return Path(base) / "TomECG" / "Logs"
    base = os.environ.get("XDG_STATE_HOME") or str(home / ".local" / "state")
    return Path(base) / "tomecg" / "logs"


def log_path() -> Optional[Path]:
    """The current log file, None when logging to a file is off."""
    return _state["path"]


def _versions() -> str:
    from importlib.metadata import PackageNotFoundError, version
    parts = []
    for name in ("numpy", "scipy", "pandas", "neurokit2", "matplotlib", "customtkinter"):
        try:
            parts.append(f"{name} {version(name)}")
        except PackageNotFoundError:
            parts.append(f"{name} -")
    return ", ".join(parts)


def _header() -> str:
    try:
        from ecg import __version__
    except Exception:  # an import error here must not stop the log
        __version__ = "?"
    try:
        import tkinter
        tk_v = f"Tk {tkinter.TkVersion}"
    except Exception:
        tk_v = "Tk -"
    frozen = " (frozen build)" if getattr(sys, "frozen", False) else ""
    return (f"Tom ECG Analysis {__version__}{frozen} -- {platform.platform()}, "
            f"Python {platform.python_version()}, {tk_v}; {_versions()}")


def setup_logging(directory: "Optional[Path]" = None, console: bool = True) -> Optional[Path]:
    """Start logging to the rotating file in *directory* (default log_dir()).
    Idempotent: a second call returns the same path. Returns None (and says
    why on stderr) when the file cannot be opened."""
    if _state["handler"] is not None:
        return _state["path"]
    root = logging.getLogger()
    root.setLevel(logging.WARNING)
    logging.getLogger("ecg").setLevel(logging.INFO)
    fmt = logging.Formatter(_FORMAT)
    path: Optional[Path] = None
    try:
        folder = Path(directory) if directory is not None else log_dir()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / LOG_NAME
        fh = logging.handlers.RotatingFileHandler(
            path, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8", delay=False)
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)
        root.addHandler(fh)
        _state["handler"] = fh
    except OSError as exc:
        path = None
        _state["handler"] = False          # tried: do not try again
        print(f"Tom ECG Analysis: no log file ({exc})", file=sys.stderr)
    if console and sys.stderr is not None and getattr(sys.stderr, "name", "") != os.devnull:
        sh = logging.StreamHandler(sys.stderr)
        sh.setLevel(logging.WARNING)
        sh.setFormatter(fmt)
        root.addHandler(sh)
    logging.captureWarnings(True)
    _state["path"] = path
    install_excepthooks()
    logging.getLogger("ecg").info("start: %s", _header())
    return path


def install_excepthooks() -> None:
    """Log any exception no one caught, in the main thread or a worker."""
    def _sys_hook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        logging.getLogger("ecg").critical("Uncaught exception", exc_info=(exc_type, exc, tb))
        sys.__excepthook__(exc_type, exc, tb)

    def _thread_hook(args):
        if args.exc_type is SystemExit:
            return
        logging.getLogger("ecg").error(
            "Uncaught exception in thread %s", getattr(args.thread, "name", "?"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook


def install_tk_handler(app: Any) -> None:
    """Tk callback errors: logged with their traceback, and shown in the app's
    error dialog at most once every DIALOG_INTERVAL_S (the others are logged
    only, and the status line says so)."""
    def _report(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        logging.getLogger("ecg").error("Error in a Tk callback\n%s", text.rstrip())
        now = time.monotonic()
        if now - _state["last_dialog"] < DIALOG_INTERVAL_S:
            _set_status(app, f"Another unexpected error: {exc} (see the log)")
            return
        _state["last_dialog"] = now
        where = log_path()
        detail = text + (f"\nLog file: {where}" if where else "")
        try:
            app._show_error_dialog("", exc, detail)     # "Operation failed"
        except Exception:
            logging.getLogger("ecg").exception("The error dialog itself failed")

    app.report_callback_exception = _report


def _set_status(app: Any, text: str) -> None:
    try:
        from ecg.ui.theme import RED
        app._set_status(text, RED)
    except Exception:
        logging.getLogger("ecg").debug("status line unavailable", exc_info=True)


def open_log_folder() -> str:
    """Open the log folder in the file manager; returns the folder (raises
    OSError when it cannot be opened)."""
    folder = log_path().parent if log_path() is not None else log_dir()
    folder.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("win"):
        os.startfile(str(folder))  # type: ignore[attr-defined]
    else:
        import subprocess
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])
    return str(folder)


def shutdown_for_tests() -> None:
    """Remove the handlers this module added (tests only)."""
    root = logging.getLogger()
    for h in list(root.handlers):
        if h is _state["handler"] or isinstance(h, logging.StreamHandler) and h.formatter \
                and h.formatter._fmt == _FORMAT:
            root.removeHandler(h)
            h.close()
    logging.captureWarnings(False)
    sys.excepthook = sys.__excepthook__
    threading.excepthook = threading.__excepthook__
    _state.update(path=None, handler=None, last_dialog=-1e9)
