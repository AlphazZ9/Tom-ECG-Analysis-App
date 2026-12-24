"""Synthetic mouse ECGs whose beats are known, for the reliability reference
(tools/reliability_benchmark.py and the tests of this folder).

Unlike tests/golden/recordings.py (one sampling rate, bit-for-bit files for
the app), these are built at any sampling rate from beat times in seconds,
so the same beats can be sampled at 500 or 10 000 Hz, and the R peak is a
known time rather than a sample. Amplitudes are fractions of the R wave.

One beat: P (−32 ms), Q (−2.6 ms), R (0), S (+2.4 ms), J (+7.5 ms). The J
wave is the scenario's variable: normally 0.25 × R, up to larger than R.
The shapes are simplified: they rank detectors and show a regression, they
do not say how a detector does on a real recording.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

R_TO_J_MS = 7.5
NOISE_BAND_HZ = 500.0


def beat_times(duration_s: float, rr_ms: float = 120.0, sd_ms: float = 2.0,
               lf_ms: float = 0.0, hf_ms: float = 0.0, seed: int = 0) -> np.ndarray:
    """R-peak times (s): a mean RR, a random part (*sd_ms*) and two
    oscillations of the RR interval at 0.8 Hz (*lf_ms*) and 3 Hz (*hf_ms*)."""
    rng = np.random.default_rng(seed)
    t, out = 0.1, []
    while t < duration_s - 0.1:
        out.append(t)
        rr = (rr_ms + lf_ms * np.sin(2 * np.pi * 0.8 * t) + hf_ms * np.sin(2 * np.pi * 3.0 * t)
              + sd_ms * rng.standard_normal())
        t += rr / 1000.0
    return np.asarray(out)


def ecg(beats_s: np.ndarray, fs: float, duration_s: float, noise: float = 0.02,
        drift: float = 0.0, j_amp: float = 0.25, beat_amp: "np.ndarray | None" = None,
        inverted: bool = False, seed: int = 1) -> np.ndarray:
    """The trace of *beats_s* sampled at *fs*. *noise*: SD of a white noise
    limited to 500 Hz (the same SD whatever *fs*); *drift*: amplitude of a
    0.7 Hz baseline oscillation; *beat_amp*: one amplitude per beat."""
    from scipy.signal import butter, sosfiltfilt
    n = int(duration_s * fs)
    x = np.zeros(n)
    waves = ((0.12, -32.0, 4.0), (-0.08, -2.6, 0.8), (1.0, 0.0, 0.9),
             (-0.35, 2.4, 1.0), (j_amp, R_TO_J_MS, 3.0))        # amplitude, ms, SD ms
    amps = np.ones(len(beats_s)) if beat_amp is None else np.asarray(beat_amp, dtype=float)
    half = int(0.045 * fs)
    for t0, a in zip(beats_s, amps):
        c = int(round(t0 * fs))
        i = np.arange(max(0, c - half), min(n, c + half))
        ms = (i / fs - t0) * 1000.0
        for amp, pos, sd in waves:
            x[i] += a * amp * np.exp(-0.5 * ((ms - pos) / sd) ** 2)
    e = np.random.default_rng(seed).standard_normal(n)
    if fs / 2 > NOISE_BAND_HZ * 1.1:
        e = sosfiltfilt(butter(4, NOISE_BAND_HZ, fs=fs, output="sos"), e)
    x += noise * e / e.std()
    x += drift * np.sin(2 * np.pi * 0.7 * np.arange(n) / fs)
    return -x if inverted else x


@dataclass(frozen=True)
class Scenario:
    """One condition: how the beats and the trace are made, and the detection
    settings changed from the defaults (*params*, FilterParams keys)."""
    name: str
    label: str
    fs: float = 2000.0
    rr_ms: float = 120.0
    trace: dict = field(default_factory=dict)      # ecg() arguments
    small_beats: float = 0.0                       # share of beats at 0.4 x R
    pauses: int = 0                                # beats absent from the trace
    params: dict = field(default_factory=dict)

    def build(self, duration_s: float, seed: int) -> "tuple[np.ndarray, np.ndarray]":
        """(trace, true R times in s). An absent beat is not in the truth:
        a detector must not invent it."""
        beats = beat_times(duration_s, rr_ms=self.rr_ms, seed=seed)
        rng = np.random.default_rng(1000 + seed)
        inner = np.arange(5, len(beats) - 5)
        if self.pauses:
            beats = np.delete(beats, rng.choice(inner, self.pauses, replace=False))
            inner = np.arange(5, len(beats) - 5)
        amp = np.ones(len(beats))
        if self.small_beats:
            k = max(1, int(round(self.small_beats * len(beats))))
            amp[rng.choice(inner, k, replace=False)] = 0.4
        x = ecg(beats, self.fs, duration_s, beat_amp=amp, seed=100 + seed, **self.trace)
        return x, beats


FILTER_ON = {"no_filter": False}

SCENARIOS: "tuple[Scenario, ...]" = (
    Scenario("fs_500", "Propre, 500 Hz", fs=500.0),
    Scenario("fs_1000", "Propre, 1 000 Hz", fs=1000.0),
    Scenario("fs_2000", "Propre, 2 000 Hz"),
    Scenario("fs_5000", "Propre, 5 000 Hz", fs=5000.0),
    Scenario("fs_10000", "Propre, 10 000 Hz", fs=10000.0),
    Scenario("hr_300", "FC 300 bpm", rr_ms=200.0),
    Scenario("hr_700", "FC 700 bpm", rr_ms=60000.0 / 700.0),
    Scenario("noise_05", "Bruit 5 % du R", trace={"noise": 0.05}),
    Scenario("noise_10", "Bruit 10 % du R", trace={"noise": 0.10}),
    Scenario("noise_20", "Bruit 20 % du R", trace={"noise": 0.20}),
    Scenario("drift_05", "Dérive 0,5 × R", trace={"drift": 0.5}),
    Scenario("drift_10", "Dérive 1 × R", trace={"drift": 1.0}),
    Scenario("drift_20", "Dérive 2 × R", trace={"drift": 2.0}),
    Scenario("j_06", "Onde J 0,6 × R", trace={"j_amp": 0.6}),
    Scenario("j_08", "Onde J 0,8 × R", trace={"j_amp": 0.8}),
    Scenario("j_10", "Onde J 1,0 × R", trace={"j_amp": 1.0}),
    Scenario("j_12", "Onde J 1,2 × R", trace={"j_amp": 1.2}),
    Scenario("j_08_noise_10", "Onde J 0,8 × R, bruit 10 %", trace={"j_amp": 0.8, "noise": 0.10}),
    Scenario("pauses", "5 battements absents", pauses=5),
    Scenario("small_beats", "1 % de battements à 0,4 × R", small_beats=0.01),
    Scenario("inverted", "Tracé inversé", trace={"inverted": True}),
    Scenario("filter_1000", "Filtering ON, 1 000 Hz", fs=1000.0, params=FILTER_ON),
    Scenario("filter_2000", "Filtering ON, 2 000 Hz", params=FILTER_ON),
    Scenario("filter_10000", "Filtering ON, 10 000 Hz", fs=10000.0, params=FILTER_ON),
)
BY_NAME = {s.name: s for s in SCENARIOS}
