"""Breath detection benchmark on synthetic recordings whose breaths are known.

    python tools/breath_bench.py [--quick] [--seeds 3] [--dur 90]

Each recording (ecg.experimental.breath_eval.synthetic: a mouse ECG at
450–700 bpm, bursts of three sizes, weak ones, pauses, deep breaths, two
movement artefacts, R peaks jittered) is analysed with auto_tune then
detect_breaths, by each method:

* blank            the QRS blanked (the default before beat subtraction);
* blank + noise    the same, the artefacts annotated as noise;
* subtract + noise the average beat taken off, the artefacts annotated.

Printed: sensitivity, PPV, F1 and the median timing error per method and
burst size, averaged over heart rates and seeds, and the worst F1.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ecg.experimental import respiration as resp  # noqa: E402
from ecg.experimental.breath_eval import score, synthetic  # noqa: E402

METHODS = (("blank", False, False), ("blank + noise", True, False),
           ("subtract + noise", True, True))


def run(seeds: int, dur: float, hrs, amps, jitter: int) -> "dict":
    out: "dict" = {}
    for hr in hrs:
        for amp in amps:
            for seed in range(seeds):
                s = synthetic(dur=dur, hr_bpm=hr, burst_amp=amp, seed=seed,
                              jitter_samples=jitter)
                for name, use_noise, sub in METHODS:
                    nz = s.artefacts if use_noise else None
                    t = time.perf_counter()
                    try:
                        tu = resp.auto_tune(s.x, s.fs, s.rpeaks, noise=nz, subtract=sub)
                        r = resp.detect_breaths(s.x, s.fs, s.rpeaks, band=tu.band,
                                                blank_ms=tu.blank_ms, k_prominence=tu.k,
                                                noise=nz, subtract=sub)
                        sc = score(r.t_peak, s.breaths, s.artefacts)
                    except ValueError:
                        sc = {"sensitivity": 0.0, "ppv": 0.0, "f1": 0.0,
                              "timing_ms": float("nan")}
                    out.setdefault((name, amp), []).append(
                        (sc["sensitivity"], sc["ppv"], sc["f1"], sc["timing_ms"],
                         time.perf_counter() - t))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--dur", type=float, default=90.0)
    ap.add_argument("--jitter", type=int, default=1, help="R peak jitter (samples)")
    ap.add_argument("--quick", action="store_true", help="one heart rate, one seed")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    hrs = (600,) if a.quick else (450, 600, 700)
    seeds = 1 if a.quick else a.seeds
    amps = (0.12, 0.06, 0.03)
    res = run(seeds, a.dur, hrs, amps, a.jitter)
    print(f"{'method':18} {'burst':>6} {'sens':>6} {'ppv':>6} {'F1':>6} "
          f"{'worst':>6} {'timing':>8} {'time':>6}")
    for name, _n, _s in METHODS:
        for amp in amps:
            v = np.array(res[(name, amp)], dtype=float)
            m = np.nanmean(v, axis=0)
            print(f"{name:18} {amp:6.2f} {m[0]:6.3f} {m[1]:6.3f} {m[2]:6.3f} "
                  f"{v[:, 2].min():6.3f} {m[3]:6.1f}ms {m[4]:5.2f}s")


if __name__ == "__main__":
    main()
