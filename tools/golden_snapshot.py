"""Golden master: run the real app, headless, on the synthetic recordings of
tests/golden/recordings.py and write what it computed as JSON.

    python tools/golden_snapshot.py RECORDING.mat OUT.json [--tabs] [--timings]
    python tools/golden_snapshot.py --update     # rewrite tests/golden/*.json

One recording per process (a fresh app, nothing carried over). The steps are
those of a user: load, Analyze, then Time course (epochs), Autonomic,
Morphology & intervals, Events and Breathing, each waited for. The snapshot
is the metric table the Excel export writes (every row's value, basis and
state), the R peaks, the epoch table and the breathing result.

--tabs     afterwards open every tab once (the smoke test).
--timings  add each step's duration (seconds) under "timings" (not compared).

Any exception raised in a Tk callback, or reported in the app's error dialog,
is recorded under "errors"; the tests require it to be empty. HOME is the
caller's business: the tests point it at an empty folder so the user's own
detector model, wave template and preferences are not read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from typing import Any, Callable, Optional

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

STEP_TIMEOUT_S = 300.0


def _num(v):
    """JSON-safe number: NaN / inf as strings, numpy scalars as Python."""
    try:
        import numpy as np
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            v = float(v)
    except ImportError:  # pragma: no cover
        pass
    if isinstance(v, bool):
        return v
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return v
    if isinstance(v, int):
        return v
    return str(v)


VERSIONED = ("numpy", "scipy", "pandas", "neurokit2")


def library_versions() -> "dict[str, str]":
    """The versions of the libraries the numbers depend on: the references
    are made with the shipped ones (packaging/constraints.txt)."""
    from importlib.metadata import version
    return {name: version(name) for name in VERSIONED}


def snapshot(app) -> dict:
    import numpy as np
    from ecg.experimental import respiration as resp

    a = app.analysis
    out: dict = {"versions": library_versions()}
    rp = app.detection.rpeaks_ok
    rp = np.asarray(rp if rp is not None else [], dtype=np.int64)
    out["peaks"] = {"n": int(len(rp)),
                    "sha1": hashlib.sha1(rp.tobytes()).hexdigest()}
    out["noise_regions"] = [{k: _num(v) for k, v in sorted(r.items())}
                             for r in (getattr(a, "noise_regions", None) or [])]
    table = app.export_ctrl.metric_table()
    out["metrics"] = {
        r.key: {"value": _num(r.value), "basis_n": _num(r.basis_n),
                "basis_total": _num(r.basis_total), "state": r.state}
        for r in table.rows}
    ep = a.epoch_df
    if ep is not None and len(ep):
        cols = [c for c in ep.columns if np.issubdtype(ep[c].dtype, np.number)]
        out["epochs"] = {"n": int(len(ep)),
                         "mean": {c: _num(float(np.nanmean(ep[c].to_numpy(float))))
                                  if np.isfinite(ep[c].to_numpy(float)).any() else "nan"
                                  for c in cols}}
    br = getattr(a, "breathing", None)
    if br is not None:
        out["breathing"] = {"n": int(br.n),
                            "metrics": {k: _num(v) for k, v in resp.breath_metrics(br).items()}}
    return out


def run(path: str, tabs: bool) -> dict:
    """Drive the app inside its own mainloop (its worker threads hand their
    results back with after(), which needs the loop running)."""
    from ecg.ui.app import ECGApp

    errors: "list[str]" = []
    timings: "dict[str, float]" = {}
    out: dict = {}
    app = ECGApp()
    app.geometry("1500x950+0+0")

    def _cb_exc(exc, val, tb):
        errors.append("".join(traceback.format_exception(exc, val, tb)))
    app.report_callback_exception = _cb_exc
    app._show_error_dialog = lambda op, exc, tb: errors.append(f"{op}: {tb}")

    def busy() -> bool:
        return bool(getattr(app, "_async_busy", False) or getattr(app, "_br_busy", False)
                    or getattr(app.ui, "running_modules", None))

    steps: "list[tuple[str, Callable[[], Any], Optional[Callable[[], bool]]]]" = [
        ("load", lambda: app._load_path(path),
         lambda: getattr(app.signal, "raw", None) is not None),
        # The Analyze all button: core, epochs, autonomic, intervals, events
        # and breathing, one after the other (ecg.ui.pipeline). Done when
        # the chain has ended (its summary is in the snapshot).
        ("analyze all", app._analyze_all,
         lambda: getattr(app, "_analyze_all_pipeline", None) is None),
    ]

    def finish() -> None:
        try:
            out.update(snapshot(app))
        except Exception:
            errors.append(f"snapshot: {traceback.format_exc()}")
        if tabs:
            out["tabs"] = list(app.tabs._frames)
        app.quit()

    def start(i: int) -> None:
        if i == len(steps):
            if tabs and not out.get("_tabs_added"):
                out["_tabs_added"] = True
                steps.extend((f"tab {n}", (lambda n=n: app.tabs.set(n)), None)
                             for n in list(app.tabs._frames))
                if i < len(steps):
                    start(i)
                    return
            finish()
            return
        name, fn, done = steps[i]
        if os.environ.get("GOLDEN_TRACE"):
            print(f"step {name}", file=sys.stderr, flush=True)
        t0 = time.time()
        try:
            fn()
        except Exception:
            errors.append(f"{name}: {traceback.format_exc()}")
        app.after(300, lambda: wait(i, t0))

    def wait(i: int, t0: float) -> None:
        name, _fn, done = steps[i]
        ok = not busy() and (done is None or done())
        if not ok and time.time() - t0 < STEP_TIMEOUT_S:
            app.after(50, lambda: wait(i, t0))
            return
        if not ok:
            errors.append(f"{name}: timed out after {STEP_TIMEOUT_S:.0f} s")
        timings[name] = round(time.time() - t0, 2)
        if os.environ.get("GOLDEN_TRACE"):
            fr = getattr(app, "freshness", None)
            if fr is not None:
                print(f"  states {fr.states()}", file=sys.stderr, flush=True)
        app.after(200, lambda: start(i + 1))

    # Show the window before the loop: on Windows CTk.mainloop() otherwise
    # runs an update() of its own first (title bar colour), outside the
    # loop, and a job started from an after() fired inside it would hand its
    # result back while Tk is not in the main loop (RuntimeError).
    app.update()
    app.after(1000, lambda: start(0))
    app.mainloop()
    out.pop("_tabs_added", None)
    out["errors"] = errors
    last = getattr(app, "_analyze_all_last", None)
    if last is not None:                    # each step of Analyze all
        timings.update({f"  {k}": v for k, v in last.timings.items()})
        out["analyze_all"] = dict(last.outcome)
    out["timings"] = timings
    try:
        app.destroy()
    except Exception:  # the snapshot is taken; a teardown error is not a result
        pass
    return out


GOLDEN_DIR = os.path.join(ROOT, "tests", "golden")


def run_isolated(recording: str, out: str, tabs: bool = False, timings: bool = False,
                 timeout: float = 900.0, watchdog: float = 0.0) -> dict:
    """Run one recording in a fresh process whose HOME is an empty folder
    (the user's detector model, wave template and preferences are not read)
    and return its snapshot.

    *watchdog* (seconds, 0 = none): past it the child prints the stack of
    every thread and exits, and the error raised here carries that stack --
    so a run that hangs says where, before an outer timeout kills it
    silently."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as home:
        env = dict(os.environ, HOME=home, USERPROFILE=home)
        if watchdog > 0:
            env["GOLDEN_WATCHDOG_S"] = str(watchdog)
        cmd = [sys.executable, os.path.abspath(__file__), recording, out]
        cmd += ["--tabs"] * tabs + ["--timings"] * timings
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            raise RuntimeError(f"golden_snapshot timed out after {timeout:.0f} s:\n{err[-8000:]}") from None
    if proc.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f"golden_snapshot failed ({proc.returncode}):\n{proc.stderr[-8000:]}")
    with open(out, encoding="utf-8") as fh:
        return json.load(fh)


def update_all() -> None:
    """Regenerate tests/golden/<name>.json from the current code. Run it only
    when a change of results is intended, in an environment installed with
    packaging/constraints.txt (the shipped versions); the JSON diff goes in
    the PR."""
    import tempfile
    sys.path.insert(0, ROOT)
    from tests.golden.recordings import write_all
    with tempfile.TemporaryDirectory() as tmp:
        for name, path in write_all(tmp).items():
            snap = run_isolated(path, os.path.join(tmp, name + ".json"))
            if snap["errors"]:
                raise SystemExit(f"{name}: errors, golden not written:\n" + "\n".join(snap["errors"]))
            snap.pop("errors")
            snap.pop("analyze_all", None)       # how the run went, not a result
            dest = os.path.join(GOLDEN_DIR, name + ".json")
            with open(dest, "w", encoding="utf-8") as fh:
                json.dump(snap, fh, indent=1, sort_keys=True)
                fh.write("\n")
            print(f"wrote {os.path.relpath(dest, ROOT)}: {snap['peaks']['n']} peaks, "
                  f"{len(snap['metrics'])} metrics")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recording", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--tabs", action="store_true")
    ap.add_argument("--timings", action="store_true")
    ap.add_argument("--update", action="store_true",
                    help="regenerate tests/golden/*.json (intended result changes only)")
    a = ap.parse_args()
    if a.update:
        update_all()
        return
    if not (a.recording and a.out):
        ap.error("RECORDING and OUT are required (or --update)")
    watchdog = float(os.environ.get("GOLDEN_WATCHDOG_S") or 0)
    if watchdog > 0:                    # set by run_isolated(watchdog=...)
        import faulthandler
        faulthandler.dump_traceback_later(watchdog, exit=True)
    snap = run(a.recording, a.tabs)
    if not a.timings:
        snap.pop("timings", None)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(snap, fh, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
