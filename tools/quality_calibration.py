"""What the Signal quality panel says (ecg.core.quality) on known traces.

Synthetic mouse ECGs at 300 / 450 / 600 / 700 bpm, three noise levels, with
the peaks the app detects (default filters, threshold 0.50), then the same
with 1 % and 5 % of them removed (missed beats). Real recordings can be added
on the command line.

    python -m tools.quality_calibration [file.mat|file.smr ...]

Prints a Markdown table.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from ecg.core.detection import apply_threshold
from ecg.core.gaps import repair_gaps
from ecg.core.models import FilterParams, MouseECG
from ecg.core.quality import signal_quality
from ecg.ui.signal_controller import SignalController
from tests.golden.recordings import FS, _train

HRS = (300.0, 450.0, 600.0, 700.0)
NOISES = {"clean": 0.03, "noisy": 0.15, "very noisy": 0.4}
THRESH = 0.50


def detect(x: np.ndarray, fs: float) -> "tuple[np.ndarray, np.ndarray]":
    x, gaps = repair_gaps(np.asarray(x, dtype=float))
    b = SignalController.compute_preview_bundle(x, int(fs), FilterParams().to_dict(), gaps=gaps)
    peaks, _, _ = apply_threshold(b["signal_flt"], b["all_cands"], b["all_proms"], THRESH, fs)
    return b["signal_flt"], np.sort(np.asarray(peaks, dtype=np.int64))


def variants(peaks: np.ndarray, seed: int) -> "dict[str, np.ndarray]":
    rng = np.random.default_rng(seed)
    out = {"as detected": peaks}
    for pct in (1, 5):
        k = max(1, int(round(pct / 100 * len(peaks))))
        drop = rng.choice(np.arange(1, len(peaks) - 1), size=k, replace=False)
        out[f"{pct} % missed"] = np.delete(peaks, drop)
    return out


def row(name: str, case: str, flt: np.ndarray, peaks: np.ndarray, fs: float) -> str:
    q = signal_quality(flt, peaks, fs)
    if q is None:
        return f"| {name} | {case} | – | – | – | {len(peaks)} |"
    return (f"| {name} | {case} | {q.noise_pct:.1f} | {q.n_artifacts} ({q.artifact_s:.1f} s) "
            f"| {q.n_missed} | {len(peaks)} |")


def main(paths: "list[str]") -> None:
    print("| Recording | Peaks | Noise (% of R) | Artifacts | Possible missed | n |")
    print("|---|---|---|---|---|---|")
    for i, hr in enumerate(HRS):
        for j, (label, noise) in enumerate(NOISES.items()):
            x = _train(hr, seed=100 + 10 * i + j, noise=noise, wander=0.2)
            flt, peaks = detect(x, FS)
            for case, p in variants(peaks, seed=i * 10 + j).items():
                print(row(f"{int(hr)} bpm, {label}", case, flt, p, FS))
    for path in paths:
        from ecg.io.loaders import is_spike2_file, load_mat_signal, load_spike2_signal
        load = load_spike2_signal if is_spike2_file(path) else load_mat_signal
        x, _, _, fs = load(path, "ECG")
        fs = float(fs or MouseECG.FS_DEFAULT)
        flt, peaks = detect(x, fs)
        print(row(os.path.basename(path)[-24:], "as detected", flt, peaks, fs))


if __name__ == "__main__":
    main(sys.argv[1:])
