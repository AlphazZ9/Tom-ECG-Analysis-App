"""The golden-master recordings: synthetic mouse ECGs rebuilt bit for bit
from a fixed seed, so no binary file is kept in the repository.

* ``breathing_600``  ecg.experimental.breath_eval.synthetic at 600 bpm:
  breathing bursts, two pauses, two movement artefacts.
* ``ectopic_450``    450 bpm with respiratory sinus arrhythmia, a P wave,
  six premature beats (each followed by a compensatory pause) and one
  dropped beat: exercises Events, the RR exclusions and the intervals.
* ``fast_700``       700 bpm, a lower signal-to-noise ratio, slow baseline
  wander.
* ``gaps_600``       ``breathing_600``'s generator (another seed) with missing
  samples: 1 s of NaN at 30 s, 3 ms at 70 s, one infinite sample at 95 s.

``write_all(folder)`` writes them as MATLAB v5 files (variables ``ECG`` and
``fs``), the format a user loads.
"""
from __future__ import annotations

import os

import numpy as np
import scipy.io

from ecg.experimental.breath_eval import synthetic

NAMES = ("breathing_600", "ectopic_450", "fast_700", "gaps_600")
FS = 2000.0
DURATION_S = 120.0


def _beat(fs: float, p_amp: float) -> "tuple[np.ndarray, int]":
    """P (−40 ms), QRS, T (+22 ms); the R peak's index in the array."""
    t = np.arange(int(-0.060 * fs), int(0.050 * fs)) / fs
    p = p_amp * np.exp(-((t + 0.040) / 0.005) ** 2)
    qrs = (1.0 * np.exp(-(t / 0.0018) ** 2)
           - 0.35 * np.exp(-((t + 0.0035) / 0.0015) ** 2)
           - 0.45 * np.exp(-((t - 0.004) / 0.0018) ** 2))
    tw = 0.18 * np.exp(-((t - 0.022) / 0.007) ** 2)
    return p + qrs + tw, int(np.argmin(np.abs(t)))


def _train(hr_bpm: float, seed: int, noise: float, wander: float,
           premature: int = 0, dropped: int = 0) -> np.ndarray:
    return train_with_truth(hr_bpm, seed, noise, wander, premature, dropped)[0]


def train_with_truth(hr_bpm: float, seed: int, noise: float, wander: float,
                     premature: int = 0, dropped: int = 0,
                     duration_s: float = DURATION_S) -> "tuple[np.ndarray, np.ndarray]":
    """``_train``'s recording and the sample index of every R peak placed in
    it (the truth the detectors are scored against). Same signal as
    ``_train`` for the same arguments and the default duration."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * FS)
    rr0 = 60.0 / hr_bpm
    times, t, k = [], 0.1, 0
    prem_at = set(rng.choice(np.arange(50, 600), size=premature, replace=False).tolist())
    drop_at = set(rng.choice(np.arange(650, 900), size=dropped, replace=False).tolist())
    while t < duration_s - 0.1:
        # RSA at 2.5 Hz (±3 %) and a slow LF drift (±4 %)
        rr = rr0 * (1.0 + 0.03 * np.sin(2 * np.pi * 2.5 * t)
                    + 0.04 * np.sin(2 * np.pi * 0.3 * t)
                    + 0.005 * rng.standard_normal())
        k += 1
        if k in prem_at:
            times.append(t + 0.65 * rr)           # premature ...
            t += 2.0 * rr                          # ... then compensatory pause
            continue
        if k not in drop_at:
            times.append(t)
        t += rr
    x = noise * rng.standard_normal(n)
    x += wander * np.sin(2 * np.pi * 0.2 * np.arange(n) / FS)
    shape, r0 = _beat(FS, p_amp=0.12)
    truth = []
    for tb in times:
        a = int(round(tb * FS)) - r0
        if 0 <= a and a + len(shape) <= n:
            x[a:a + len(shape)] += 5.0 * (1.0 + 0.02 * rng.standard_normal()) * shape
            truth.append(a + r0)
    return x, np.asarray(truth, dtype=np.int64)


def recordings() -> "dict[str, np.ndarray]":
    return {
        "breathing_600": synthetic(dur=DURATION_S, fs=FS, hr_bpm=600.0, seed=11).x,
        "ectopic_450": _train(450.0, seed=21, noise=0.03, wander=0.0, premature=6, dropped=1),
        "fast_700": _train(700.0, seed=31, noise=0.12, wander=0.4),
        "gaps_600": _with_gaps(synthetic(dur=DURATION_S, fs=FS, hr_bpm=600.0, seed=41).x),
    }


def _with_gaps(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    x[int(30.0 * FS): int(31.0 * FS)] = np.nan
    x[int(70.0 * FS): int(70.003 * FS)] = np.nan
    x[int(95.0 * FS)] = np.inf
    return x


def write_all(folder: str) -> "dict[str, str]":
    """Write every recording as ``<name>.mat`` in *folder*; name -> path."""
    os.makedirs(folder, exist_ok=True)
    out = {}
    for name, x in recordings().items():
        path = os.path.join(folder, f"{name}.mat")
        scipy.io.savemat(path, {"ECG": x.astype(np.float64), "fs": FS})
        out[name] = path
    return out
