"""How well the breaths are found (experimental).

Two uses:

* **Against the user's annotations.** The breaths the detection found,
  against the breaths once the user corrected them (added, removed) outside
  the noise stretches: how much correcting the detection needed on this
  recording (correction_score). A breath the user added is one it missed; a
  breath the user removed, one it found wrongly.

* **On synthetic recordings whose breaths are known** (synthetic): a mouse
  ECG at a fast heart rate with its QRS and T, the R peaks found with a
  sample of jitter, breathing bursts of varying size (some weak), pauses,
  deep breaths, and movement artefacts. What a change to the detection is
  judged on before it is offered (tools/breath_bench.py).

A detected breath matches a reference one within TOL_S, each used once
(the nearest pairs first).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

TOL_S = 0.10            # a detected breath this close to a reference one is it


def match(det: np.ndarray, ref: np.ndarray, tol: float = TOL_S
          ) -> "tuple[np.ndarray, np.ndarray]":
    """(index into *det*, index into *ref*) of the matched pairs: each
    breath used once, the closest pairs first, within *tol* s."""
    det = np.asarray(det, dtype=float)
    ref = np.asarray(ref, dtype=float)
    if not len(det) or not len(ref):
        return np.array([], int), np.array([], int)
    j = np.searchsorted(ref, det)
    cand = []
    for i, jj in enumerate(j):
        for k in (jj - 1, jj):
            if 0 <= k < len(ref):
                d = abs(det[i] - ref[k])
                if d <= tol:
                    cand.append((d, i, k))
    cand.sort()
    used_d, used_r = set(), set()
    out_d, out_r = [], []
    for _d, i, k in cand:
        if i in used_d or k in used_r:
            continue
        used_d.add(i)
        used_r.add(k)
        out_d.append(i)
        out_r.append(k)
    o = np.argsort(out_r)
    return np.asarray(out_d, int)[o], np.asarray(out_r, int)[o]


def _outside(t: np.ndarray, spans: "Sequence[tuple[float, float]]") -> np.ndarray:
    t = np.asarray(t, dtype=float)
    ok = np.ones(len(t), bool)
    for a, b in spans:
        ok &= ~((t >= a) & (t <= b))
    return ok


def score(det: "Sequence[float]", ref: "Sequence[float]",
          noise: "Sequence[tuple[float, float]]" = (), tol: float = TOL_S) -> dict:
    """The detected breath times *det* against the reference *ref* (s),
    both outside the *noise* stretches: {"n_ref", "n_det", "tp", "fn", "fp",
    "sensitivity" (share of the reference found), "ppv" (share of the
    detected that are real), "f1", "timing_ms" (median |error| of the
    matched)}."""
    d = np.sort(np.asarray(det, dtype=float))
    r = np.sort(np.asarray(ref, dtype=float))
    d, r = d[_outside(d, noise)], r[_outside(r, noise)]
    i_d, i_r = match(d, r, tol)
    tp = len(i_d)
    nan = float("nan")
    sens = tp / len(r) if len(r) else nan
    ppv = tp / len(d) if len(d) else nan
    f1 = 2 * tp / (len(r) + len(d)) if len(r) + len(d) else nan
    err = np.abs(d[i_d] - r[i_r]) * 1000.0 if tp else np.array([])
    return {"n_ref": len(r), "n_det": len(d), "tp": tp, "fn": len(r) - tp,
            "fp": len(d) - tp, "sensitivity": sens, "ppv": ppv, "f1": f1,
            "timing_ms": float(np.median(err)) if len(err) else nan}


def correction_score(detected: "Optional[object]", edited: "Optional[object]",
                     noise: "Sequence[tuple[float, float]]" = ()) -> "Optional[dict]":
    """score() of the breaths as found (*detected*, a Breaths) against the
    breaths as the user left them (*edited*: added and removed), outside the
    *noise* stretches; None without breaths."""
    if detected is None or edited is None or not getattr(detected, "n", 0):
        return None
    return score(detected.t_peak, edited.t_peak, noise, tol=0.02)


# ── synthetic recordings whose breaths are known ───────────────────────

@dataclass
class Synthetic:
    x: np.ndarray                       # the trace
    fs: float
    rpeaks: np.ndarray                  # as a detector finds them (jittered)
    breaths: np.ndarray                 # the true breaths: their peak times (s)
    artefacts: "list[tuple[float, float]]" = field(default_factory=list)
    params: dict = field(default_factory=dict)


def _beat_shape(fs: float) -> "tuple[np.ndarray, int]":
    """One beat (QRS: fast biphasic waves; T: slow) and the R peak's index."""
    t = np.arange(int(-0.012 * fs), int(0.045 * fs)) / fs
    qrs = (1.0 * np.exp(-(t / 0.0018) ** 2)
           - 0.35 * np.exp(-((t + 0.0035) / 0.0015) ** 2)
           - 0.45 * np.exp(-((t - 0.004) / 0.0018) ** 2))
    tw = 0.18 * np.exp(-((t - 0.022) / 0.007) ** 2)
    return qrs + tw, int(np.argmin(np.abs(t)))


def synthetic(dur: float = 120.0, fs: float = 2000.0, hr_bpm: float = 550.0,
              br_hz: float = 2.5, seed: int = 0, weak: float = 0.25,
              burst_amp: float = 0.12, noise: float = 0.02,
              artefacts: int = 2, pauses: int = 2, jitter_samples: int = 1) -> Synthetic:
    """A synthetic mouse ECG of *dur* s: beats at *hr_bpm* (±5 % slow
    drift, QRS amplitude swinging with the breathing ±15 %), the R peaks
    jittered by up to *jitter_samples*; breathing bursts at *br_hz* (±10 %
    per cycle), 70–140 ms long, of lognormal size around *burst_amp*, a
    share *weak* of them at a third of it; *pauses* gaps of ~3 cycles,
    a deep breath every ~40 cycles; *artefacts* movement bursts (1–2 s of
    large broadband activity) whose breaths do not count."""
    rng = np.random.default_rng(seed)
    n = int(dur * fs)
    x = noise * rng.standard_normal(n)
    # breathing
    times = []
    t = 0.3
    k = 0
    pause_at = set(rng.choice(np.arange(20, max(21, int(dur * br_hz) - 10)),
                              size=pauses, replace=False).tolist()) if pauses else set()
    while t < dur - 0.3:
        times.append(t)
        k += 1
        gap = (1.0 / br_hz) * (1.0 + 0.10 * rng.standard_normal())
        if k in pause_at:
            gap *= 3.2
        t += max(0.5 / br_hz, gap)
    breaths = np.asarray(times)
    resp_phase = np.zeros(n)
    for tb in breaths:
        L = rng.uniform(0.07, 0.14)
        a, b = int((tb - L / 2) * fs), int((tb + L / 2) * fs)
        a, b = max(0, a), min(n, b)
        if b - a < 8:
            continue
        amp = burst_amp * float(np.exp(0.3 * rng.standard_normal()))
        if rng.random() < weak:
            amp /= 3.0
        if rng.random() < 1.0 / 40:
            amp *= 3.0                                   # a deep breath
        x[a:b] += amp * rng.standard_normal(b - a) * np.hanning(b - a)
        resp_phase[a:b] += np.hanning(b - a)
    # beats
    shape, r0 = _beat_shape(fs)
    rr0 = 60.0 / hr_bpm
    drift = 1.0 + 0.05 * np.sin(2 * np.pi * np.arange(n) / fs / 47.0)
    beats = []
    t = 0.05
    while t < dur - 0.06:
        beats.append(int(t * fs))
        t += rr0 * drift[int(t * fs)]
    beats = np.asarray(beats)
    from scipy.ndimage import uniform_filter1d
    swing = uniform_filter1d(resp_phase, int(0.3 * fs))
    swing = swing / (swing.max() or 1.0)
    for p in beats:
        a = p - r0
        if a < 0 or a + len(shape) > n:
            continue
        g = 5.0 * (1.0 + 0.15 * swing[p]) * (1.0 + 0.03 * rng.standard_normal())
        x[a:a + len(shape)] += g * shape
    # movement artefacts
    spans = []
    for _ in range(artefacts):
        a_t = rng.uniform(5.0, dur - 7.0)
        L = rng.uniform(1.0, 2.0)
        a, b = int(a_t * fs), int((a_t + L) * fs)
        x[a:b] += 0.6 * rng.standard_normal(b - a) * np.hanning(b - a) ** 0.3
        spans.append((a_t, a_t + L))
    rp = beats + rng.integers(-jitter_samples, jitter_samples + 1, size=len(beats))
    return Synthetic(x=x, fs=fs, rpeaks=rp, breaths=breaths, artefacts=spans,
                     params=dict(dur=dur, fs=fs, hr_bpm=hr_bpm, br_hz=br_hz, seed=seed,
                                 weak=weak, burst_amp=burst_amp))
