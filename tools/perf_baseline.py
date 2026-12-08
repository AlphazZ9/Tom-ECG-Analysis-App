"""Time each step of the app (load, then Analyze all: core, epochs, autonomic, intervals,
events, breathing) on a synthetic recording of the length asked, headless,
in a fresh process. Informative only: no test depends on these numbers.

    python tools/perf_baseline.py [--minutes 30] [--hr 600] [--json OUT]

Run it before and after a change touching the pipeline and paste both tables
in the PR. Needs a display (Xvfb on Linux).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
import scipy.io

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from ecg.experimental.breath_eval import synthetic  # noqa: E402
from tools.golden_snapshot import run_isolated  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--hr", type=float, default=600.0)
    ap.add_argument("--json", help="also write the timings here")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        s = synthetic(dur=a.minutes * 60.0, hr_bpm=a.hr, seed=5)
        path = os.path.join(tmp, "perf.mat")
        scipy.io.savemat(path, {"ECG": s.x.astype(np.float64), "fs": s.fs})
        t0 = time.time()
        snap = run_isolated(path, os.path.join(tmp, "perf.json"), timings=True, timeout=3600)
        wall = time.time() - t0
    tm = snap["timings"]
    print(f"{a.minutes:g} min at {a.hr:g} bpm, {snap['peaks']['n']} peaks")
    # "analyze all" is the whole chain; the indented rows are its steps.
    order = ["load", "analyze all"] + [f"  {k}" for k in
                                       ("core", "epochs", "autonomic", "intervals", "events",
                                        "breathing")]
    for name, sec in sorted(tm.items(), key=lambda kv: (order + [kv[0]]).index(kv[0])):
        print(f"  {name:14} {sec:7.2f} s")
    total = sum(v for k, v in tm.items() if not k.startswith(" "))
    print(f"  {'all steps':14} {total:7.2f} s   (process, start-up included: {wall:.1f} s)")
    if snap["errors"]:
        print("errors:\n" + "\n".join(snap["errors"]))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"minutes": a.minutes, "hr": a.hr, "timings": tm, "wall_s": wall}, fh, indent=1)


if __name__ == "__main__":
    main()
