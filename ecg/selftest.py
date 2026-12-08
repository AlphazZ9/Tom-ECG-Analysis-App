"""``--self-test``: check that this copy of the app can start and compute.

Run by the build workflow on every standalone app it produces (Windows and
both macOS builds), so a build that cannot start -- a missing library, data
file or DLL, a broken Tk -- fails the build instead of reaching users. A user
can run it too, to tell "the app is broken" from "this PC blocks it"::

    "Tom ECG Analysis.exe" --self-test --report C:\\Temp\\selftest.txt
    "/Applications/Tom ECG Analysis.app/Contents/MacOS/Tom ECG Analysis" --self-test
    python -m ecg --self-test

Each step is reported OK or FAIL with the error; the exit code is 0 when
every step passed, 1 otherwise. The report goes to the console when there is
one and to ``--report PATH`` (default: ``self_test.txt`` in the log folder,
since the Windows app has no console). It changes no setting and writes no
file but the report and the usual log.
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path
from typing import Callable, List, Optional, Tuple

FLAG = "--self-test"
REPORT_FLAG = "--report"


def _square(x: int) -> int:
    """Run in a worker process (module level: it must be importable there)."""
    return x * x


def _imports() -> str:
    import customtkinter
    import matplotlib
    import neurokit2
    import numpy
    import pandas
    import scipy
    import sklearn
    return (f"numpy {numpy.__version__}, scipy {scipy.__version__}, "
            f"pandas {pandas.__version__}, matplotlib {matplotlib.__version__}, "
            f"scikit-learn {sklearn.__version__}, neurokit2 {neurokit2.__version__}, "
            f"customtkinter {customtkinter.__version__}")


def _detection() -> str:
    """A synthetic 20 s mouse ECG at 600 bpm through the app's default
    filters and threshold: one peak per beat (within 2 %)."""
    import numpy as np

    from ecg.core.detection import apply_threshold
    from ecg.core.models import FilterParams
    from ecg.experimental.breath_eval import synthetic
    from ecg.ui.signal_controller import SignalController

    s = synthetic(dur=20.0, fs=2000.0, hr_bpm=600.0, seed=3, artefacts=0, pauses=0)
    b = SignalController.compute_preview_bundle(
        np.asarray(s.x, dtype=float), int(s.fs), FilterParams().to_dict())
    acc, _, _ = apply_threshold(b["signal_flt"], b["all_cands"], b["all_proms"], 0.5, s.fs)
    n, ref = len(acc), len(s.rpeaks)
    if abs(n - ref) > 0.02 * ref:
        raise RuntimeError(f"{n} peaks detected, {ref} expected")
    return f"{n} peaks / {ref} beats"


def _process_pool() -> str:
    """Worker processes as the long delineations start them ('spawn'): in a
    frozen app each one re-runs the executable."""
    import concurrent.futures as cf
    import multiprocessing as mp
    with cf.ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as ex:
        got = list(ex.map(_square, range(4), timeout=120))
    if got != [0, 1, 4, 9]:
        raise RuntimeError(f"workers returned {got}")
    return "2 workers"


def _window() -> str:
    """The main window built and drawn once, then closed."""
    from ecg.ui.app import ECGApp
    app = ECGApp()
    try:
        app.update()
        title = app.title()
    finally:
        app.destroy()
    return f"window '{title}'"


STEPS: "List[Tuple[str, Callable[[], str]]]" = [
    ("libraries", _imports),
    ("R-peak detection", _detection),
    ("worker processes", _process_pool),
    ("main window", _window),
]


def _report_path(argv: "List[str]") -> Path:
    if REPORT_FLAG in argv:
        i = argv.index(REPORT_FLAG)
        if i + 1 < len(argv):
            return Path(argv[i + 1])
    from ecg.logging_setup import log_dir
    return log_dir() / "self_test.txt"


def run(argv: "Optional[List[str]]" = None,
        steps: "Optional[List[Tuple[str, Callable[[], str]]]]" = None) -> int:
    """Run every step (a failed one does not stop the others), write the
    report, return the exit code."""
    import platform

    from ecg import __version__
    argv = list(sys.argv[1:] if argv is None else argv)
    lines = [f"Tom ECG Analysis {__version__} self-test",
             f"Python {platform.python_version()} · {platform.platform()} · "
             f"{platform.machine()} · frozen={bool(getattr(sys, 'frozen', False))}"]
    failed = 0
    for name, fn in (STEPS if steps is None else steps):
        t0 = time.perf_counter()
        try:
            detail = fn()
            lines.append(f"OK    {name}: {detail} ({time.perf_counter() - t0:.1f} s)")
        except (Exception, SystemExit) as exc:
            failed += 1
            lines.append(f"FAIL  {name}: {type(exc).__name__}: {exc}")
            lines += ["      " + ln for ln in traceback.format_exc().rstrip().splitlines()]
    lines.append("SELF-TEST PASSED" if not failed else f"SELF-TEST FAILED ({failed} step(s))")
    text = "\n".join(lines) + "\n"
    path = _report_path(argv)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        text += f"Report: {path}\n"
    except OSError as exc:
        text += f"Report not written to {path}: {exc}\n"
    out = sys.__stdout__
    if out is not None:
        try:
            out.write(text)
            out.flush()
        except (OSError, ValueError):
            pass
    return 0 if not failed else 1
