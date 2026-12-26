# -*- coding: utf-8 -*-
"""Breath–heart coupling measured on real recordings.

    python tools/coupling_bench.py --search "D:\\01_Expériences" [--out coupling]

Every .smr / .mat under the folders given is opened on its most ECG-like
channel, the beats are detected as Detect Peaks does (Auto, the app's
defaults), the breaths as the Breathing tab does (auto-tune, the average
beat taken off), and the coupling is measured over the whole recording and
in windows of --window seconds (ecg.experimental.breath_hr.phase_locking).

Two controls are printed with it:

* shifted: the recording's own breaths moved by half the window inside it
  (the breathing keeps its rhythm, the beats stay where they are);
* crossed: the breaths of the next recording against these beats.

Both should sit near 0 where the score is real. Nothing is written outside
--out; the recordings are only read.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ecg.core.models import FilterParams  # noqa: E402
from ecg.experimental import breath_hr as bh  # noqa: E402
from ecg.experimental import respiration as resp  # noqa: E402

WINDOW_S = 120.0


def find_recordings(folders: "list[str]") -> "list[Path]":
    out: "list[Path]" = []
    for top in folders:
        for dirpath, _dirs, files in os.walk(top):
            for f in sorted(files):
                if f.lower().endswith((".smr", ".mat")) and not f.startswith("."):
                    out.append(Path(dirpath) / f)
    return sorted(out)


def load(path: Path) -> "tuple[np.ndarray, float, str]":
    """(trace, sampling rate, channel) of the most ECG-like channel."""
    from ecg.io.loaders import load_mat_signal
    sig, used, _all, fs = load_mat_signal(str(path), "")
    return np.asarray(sig, dtype=float), float(fs), str(used)


def beats(sig: np.ndarray, fs: float) -> np.ndarray:
    from tools.detection_benchmark import detect
    params = FilterParams().to_dict()
    params["detection_method"] = "auto"
    return detect(sig, fs, params)


def breaths(sig: np.ndarray, fs: float, pk: np.ndarray) -> "resp.Breaths":
    tu = resp.auto_tune(sig, fs, pk, subtract=True)
    return resp.detect_breaths(sig, fs, pk, band=tu.band, blank_ms=tu.blank_ms,
                               k_prominence=tu.k, subtract=True)


def shifted(res: "resp.Breaths", by_s: float) -> "resp.Breaths":
    """The same breaths moved *by_s* later, wrapped around the recording:
    the breathing keeps its rhythm, but no longer falls where it did."""
    import copy
    end = float(res.env_t[-1]) if len(res.env_t) else float(res.t_peak[-1])
    out = copy.copy(res)
    t = np.sort((res.t_peak + by_s) % max(end, 1e-9))
    keep = np.r_[True, np.diff(t) > 0.05]
    out.t_peak = t[keep]
    out.t_on, out.t_off = out.t_peak - 0.05, out.t_peak + 0.05
    out.prominence = np.ones(len(out.t_peak))
    out.amplitude = np.ones(len(out.t_peak))
    out.manual = np.array([], dtype=bool)
    return out


def windows(res: "resp.Breaths", pk: np.ndarray, fs: float, win_s: float
            ) -> "tuple[float, float, int]":
    """(median score over the windows, its median absolute deviation, how
    many windows were scored) of *win_s* second windows."""
    end = float(res.env_t[-1]) if len(res.env_t) else 0.0
    vals = []
    for a in np.arange(0.0, max(end - win_s, 0.0) + 1e-9, win_s):
        v = bh.phase_locking(res, pk, fs, (), float(a), float(a + win_s))["plv"]
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan"), 0
    v = np.asarray(vals)
    return float(np.median(v)), float(np.median(np.abs(v - np.median(v)))), len(v)


def measure(path: Path, win_s: float) -> dict:
    t0 = time.perf_counter()
    sig, fs, channel = load(path)
    pk = beats(sig, fs)
    res = breaths(sig, fs, pk)
    whole = bh.phase_locking(res, pk, fs)
    med, mad, n_win = windows(res, pk, fs, win_s)
    rr = np.diff(pk) / fs
    return {"file": path.name, "folder": str(path.parent), "channel": channel,
            "fs_hz": fs, "duration_s": round(len(sig) / fs, 1),
            "hr_bpm": round(60.0 / float(np.median(rr)), 1) if len(rr) else float("nan"),
            "breaths": res.n, "breath_rate_per_min": round(res.rate_bpm, 1),
            "coupling": round(whole["plv"], 3), "swing_bpm": round(whole["amp_bpm"], 2),
            "peak_pct": round(whole["phase_pct"], 1), "cycles": whole["n_cycles"],
            "coupling_windows": round(med, 3), "windows_mad": round(mad, 3),
            "n_windows": n_win,
            "shifted": round(bh.phase_locking(shifted(res, win_s / 2), pk, fs)["plv"], 3),
            "seconds": round(time.perf_counter() - t0, 1),
            "_res": res, "_pk": pk, "_fs": fs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--search", action="append", required=True,
                    help="folder to walk (may be given more than once)")
    ap.add_argument("--window", type=float, default=WINDOW_S,
                    help=f"window of the per-window score (s, default {WINDOW_S:g})")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many recordings")
    ap.add_argument("--out", default="coupling", help="where the CSV goes (without .csv)")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    paths = find_recordings(a.search)
    if a.limit:
        paths = paths[:a.limit]
    if not paths:
        print("No .smr / .mat found.")
        return
    rows: "list[dict]" = []
    for i, p in enumerate(paths, 1):
        try:
            row = measure(p, a.window)
        except Exception as exc:          # a recording that cannot be read
            print(f"{i:3d}/{len(paths)} {p.name}: {exc}")
            continue
        rows.append(row)
        print(f"{i:3d}/{len(paths)} {row['file'][:38]:38s} {row['channel'][:8]:8s} "
              f"HR {row['hr_bpm']:5.0f} br {row['breath_rate_per_min']:5.1f}/min  "
              f"coupling {row['coupling']:5.3f} (windows {row['coupling_windows']:5.3f} "
              f"± {row['windows_mad']:.3f}, n={row['n_windows']:3d})  "
              f"swing {row['swing_bpm']:5.2f} bpm at {row['peak_pct']:4.1f} %  "
              f"shifted {row['shifted']:5.3f}  [{row['seconds']:.0f} s]")
    # crossed: each recording's beats against the next recording's breaths
    for i, row in enumerate(rows):
        other = rows[(i + 1) % len(rows)]
        if other is row:
            row["crossed"] = float("nan")
            continue
        try:
            row["crossed"] = round(bh.phase_locking(
                other["_res"], row["_pk"], row["_fs"])["plv"], 3)
        except Exception:                 # pragma: no cover - a short recording
            row["crossed"] = float("nan")
    keys = [k for k in rows[0] if not k.startswith("_")]
    out = Path(a.out).with_suffix(".csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in keys})
    col = np.array([r["coupling"] for r in rows], dtype=float)
    sh = np.array([r["shifted"] for r in rows], dtype=float)
    cr = np.array([r.get("crossed", np.nan) for r in rows], dtype=float)
    print(f"\n{len(rows)} recording(s) · coupling median {np.nanmedian(col):.3f} "
          f"({np.nanmin(col):.3f}–{np.nanmax(col):.3f}) · shifted {np.nanmedian(sh):.3f} "
          f"· crossed {np.nanmedian(cr):.3f}\nwrote {out}")


if __name__ == "__main__":
    main()
