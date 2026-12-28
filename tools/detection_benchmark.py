"""Benchmark of the R-peak detectors against peaks corrected by hand.

The reference is the ML Detector's training examples: adding a recording to
them keeps its corrected R-peaks, fs and file path (~/.ecg_sessions/
ml_training/*.npz). For each of those recordings, every detector is run the
way Detect Peaks runs it (same filters, polarity, candidates and threshold,
default settings), and its peaks are scored against the corrected ones:

    Se    share of your peaks it found
    PPV   share of its peaks that are yours
    F1    both in one number
    err   timing error of the matched peaks (detector − yours, ms)

The channel, crop, fs and polarity come from the recording's saved session
when there is one (never its peaks); its noisy regions are left out of the
score on both sides. Everything else uses the app's defaults (threshold
0.50), so the numbers say what Detect Peaks gives before any correction.

The ML Detector is scored by cross-validation: each recording is detected
with a model trained on the *other* recordings' examples (5 groups by
default), never with the model that has seen it.

Usage (from the repository folder, in the app's Python):

    python -m tools.detection_benchmark                 # every example
    python -m tools.detection_benchmark --out bench     # + CSV / Markdown files
    python -m tools.detection_benchmark --remap "D:\\old=E:\\new"
    python -m tools.detection_benchmark --search "D:\\01_Expériences"  # moved files
    python -m tools.detection_benchmark --methods auto wavelet --limit 5

Nothing is written outside --out; the app's files are only read.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ecg.core.detection import apply_threshold  # noqa: E402
from ecg.core.gaps import repair_gaps  # noqa: E402
from ecg.core.models import FilterParams  # noqa: E402
from ecg.core.peak_scoring import (  # noqa: E402
    DEFAULT_TOLERANCE_MS, RATE_BANDS, WIDE_TOLERANCE_MS, PeakScore, pool_scores, rate_band_label,
    score_peaks,
)

METHODS: "dict[str, str]" = {
    "auto": "Auto (NeuroKit2)",
    "sg_derivative": "SG + Derivative",
    "wavelet": "Wavelet (CWT)",
    "envelope_max": "Envelope Max",
    "pan_tompkins": "Pan-Tompkins (mouse)",
    "ml": "ML Detector (cross-validated)",
}


# ════════════════════════════════════════════════════════════
#  DETECTION — Detect Peaks without the window
# ════════════════════════════════════════════════════════════

def detect_on_trace(sig_raw: np.ndarray, fs: float,
                    params: dict) -> "tuple[np.ndarray, np.ndarray]":
    """The accepted peaks Detect Peaks gives for *sig_raw* (already cropped)
    with *params* (FilterParams.to_dict(), detection_method set), and the
    trace they are on (the app's filtered signal)."""
    from ecg.ui.signal_controller import SignalController

    sig, gaps = repair_gaps(np.asarray(sig_raw, dtype=float))
    bundle = SignalController.compute_preview_bundle(sig, int(fs), params, gaps=gaps)
    accepted, _rej, _amp = apply_threshold(
        bundle["signal_flt"], bundle["all_cands"], bundle["all_proms"],
        float(params.get("thresh", 0.5)), fs=fs)
    return np.sort(np.asarray(accepted, dtype=np.int64)), bundle["signal_flt"]


def detect(sig_raw: np.ndarray, fs: float, params: dict) -> np.ndarray:
    """The peaks of detect_on_trace alone."""
    return detect_on_trace(sig_raw, fs, params)[0]


@contextlib.contextmanager
def ml_model_in_use(model: Any) -> Iterator[None]:
    """Make Detect Peaks' ML branch use *model* instead of the saved one."""
    import ecg.ui.signal_controller as sc

    real = sc.MLPeakModel

    class _Shim:
        @staticmethod
        def load() -> Any:
            return model

    sc.MLPeakModel = _Shim  # type: ignore[misc,assignment]
    try:
        yield
    finally:
        sc.MLPeakModel = real  # type: ignore[misc]


# ════════════════════════════════════════════════════════════
#  REFERENCE RECORDINGS
# ════════════════════════════════════════════════════════════

@dataclass
class Reference:
    fingerprint: str
    source_path: str
    rpeaks: np.ndarray
    fs: float
    npz: Path
    # Filled from the file and its session:
    path: str = ""
    signal: Optional[np.ndarray] = None
    params: dict = field(default_factory=dict)
    excluded: "list[tuple[int, int]]" = field(default_factory=list)
    note: str = ""          # why it is not benchmarked
    warning: str = ""       # benchmarked, but worth a look


def remap_path(path: str, remaps: "list[tuple[str, str]]") -> str:
    """*path* with the first matching OLD prefix replaced by NEW (case-
    insensitive, either slash)."""
    norm = path.replace("\\", "/")
    for old, new in remaps:
        o = old.replace("\\", "/").rstrip("/")
        if norm.lower().startswith(o.lower()):
            return new.rstrip("/\\") + norm[len(o):]
    return path


def index_recordings(folders: "list[str]") -> "dict[str, list[str]]":
    """{file name (lower case): [paths]} of every .smr / .mat under *folders*."""
    index: "dict[str, list[str]]" = {}
    for top in folders:
        for dirpath, _dirs, files in os.walk(top):
            for f in files:
                if f.lower().endswith((".smr", ".mat")):
                    index.setdefault(f.lower(), []).append(os.path.join(dirpath, f))
    return index


def find_moved(path: str, index: "dict[str, list[str]]") -> Optional[str]:
    """The file of *path* in *index* (same name), when it was moved: the
    candidate sharing the most trailing folder names with *path*."""
    parts = [p for p in path.replace("\\", "/").split("/") if p]
    if not parts:
        return None
    hits = index.get(parts[-1].lower(), [])
    if not hits:
        return None

    def shared(c: str) -> int:
        cp = [p.lower() for p in c.replace("\\", "/").split("/") if p]
        n = 0
        for a, b in zip(reversed(cp), reversed([p.lower() for p in parts])):
            if a != b:
                break
            n += 1
        return n

    return max(hits, key=shared)


def training_references(folder: Optional[Path] = None) -> "list[Reference]":
    """Every training example that kept its peaks, fs and path."""
    from ecg.core import ml_detector

    folder = folder or ml_detector.TRAINING_DATA_DIR
    out: "list[Reference]" = []
    for f in sorted(Path(folder).glob("*.npz")):
        try:
            with np.load(f) as d:
                if not {"rpeaks", "fs", "source_path"} <= set(d.files):
                    print(f"  skip {f.name}: cached by an older version "
                          "(no peaks / path kept) — Update it in the app", file=sys.stderr)
                    continue
                out.append(Reference(f.stem, str(d["source_path"]),
                                     np.sort(np.asarray(d["rpeaks"], dtype=np.int64)),
                                     float(d["fs"]), f))
        except Exception as exc:  # one unreadable cache must not stop the run
            print(f"  skip {f.name}: {exc}", file=sys.stderr)
    return out


def saved_session(ref: Reference) -> Optional[dict]:
    """The app's saved session of the recording, read-only: the one saved
    under the name and fingerprint the example was added with (the
    fingerprint names the example), wherever the file is now. Never
    ecg.io.session.load_session, which looks the session up by the file's
    current path and moves aside a session it finds stale."""
    from ecg.core.models import SESSION_DIR, SESSION_SUFFIX
    from ecg.io.session import _session_decode_hook

    stem = Path(ref.source_path.replace("\\", "/")).stem
    sp = SESSION_DIR / f"{stem}_{ref.fingerprint}{SESSION_SUFFIX}"
    if not sp.is_file():
        return None
    with open(sp, encoding="utf-8") as fh:
        payload = json.load(fh, object_hook=_session_decode_hook)
    state = payload.get("state") if isinstance(payload, dict) else None
    return state if isinstance(state, dict) else None


def load_reference_signal(ref: Reference, remaps: "list[tuple[str, str]]",
                          index: "Optional[dict[str, list[str]]]" = None) -> bool:
    """Read the recording of *ref* as the app did when its peaks were
    corrected (channel, crop, fs, polarity of its saved session). False,
    with ref.note set, when it cannot be read."""
    from ecg.io.loaders import load_mat_signal

    path = remap_path(ref.source_path, remaps)
    if index and not os.path.exists(path):
        path = find_moved(path, index) or path
    ref.path = path
    if not path or not os.path.exists(path):
        ref.note = f"file not found: {path or '(no path)'}"
        return False
    state = None
    try:
        state = saved_session(ref)
        if state is None:
            ref.warning = ("no saved session found: default channel, crop and polarity, "
                           "no noisy regions left out")
    except Exception as exc:
        ref.warning = f"session unreadable ({exc}): default channel, crop and polarity"
    prep_raw = (state or {}).get("prepare_params") or (state or {}).get("filter_params") or {}
    saved = FilterParams.from_dict(prep_raw) if prep_raw else FilterParams()
    try:
        sig, _ch, _keys, fs_file = load_mat_signal(path, saved.channel, session_fs=ref.fs)
    except Exception as exc:
        ref.note = f"could not read the file: {exc}"
        return False
    fs = float(fs_file) if fs_file else float((state or {}).get("fs") or ref.fs)
    if abs(fs - ref.fs) > 0.5:
        ref.note = f"fs of the file ({fs:g}) differs from the example's ({ref.fs:g})"
        return False
    i0 = int(saved.t_start * fs) if saved.t_start > 0 else 0
    i1 = int(saved.t_end * fs) if saved.t_end > 0 else len(sig)
    ref.signal = np.asarray(sig[i0:i1], dtype=float)
    # Default detection settings; only what says which signal the peaks
    # were corrected on is taken from the session.
    params = FilterParams().to_dict()
    params.update(channel=saved.channel, fs=int(fs), t_start=saved.t_start,
                  t_end=saved.t_end, invert_signal=saved.invert_signal)
    ref.params = params
    for r in (state or {}).get("noise_regions", []) or []:
        try:
            a, b = float(r["t_start"]), float(r["t_end"])
        except (KeyError, TypeError, ValueError):
            continue
        ref.excluded.append((int(a * fs), int(b * fs)))
    if len(ref.rpeaks) and ref.rpeaks[-1] >= len(ref.signal):
        ref.note = ("the corrected peaks go past the end of the signal "
                    "(another channel or crop?)")
        return False
    return True


# ════════════════════════════════════════════════════════════
#  ML DETECTOR BY CROSS-VALIDATION
# ════════════════════════════════════════════════════════════

def ml_fold_models(refs: "list[Reference]", n_folds: int) -> "dict[str, Any]":
    """{fingerprint: model trained without that recording}. Recordings are
    split into *n_folds* groups; each group is detected with a model
    trained on all the other training examples (including those not
    benchmarked)."""
    from sklearn.ensemble import RandomForestClassifier

    from ecg.core import ml_detector

    all_files = sorted(ml_detector.TRAINING_DATA_DIR.glob("*.npz"))
    feats: "dict[str, tuple[np.ndarray, np.ndarray]]" = {}
    for f in all_files:
        try:
            with np.load(f) as d:
                feats[f.stem] = (np.nan_to_num(d["features"], nan=0.0, posinf=0.0,
                                               neginf=0.0), d["labels"])
        except Exception as exc:
            print(f"  ML: skip {f.name}: {exc}", file=sys.stderr)
    fps = [r.fingerprint for r in refs if r.fingerprint in feats]
    if len(feats) < 3 or not fps:
        return {}
    n_folds = max(2, min(n_folds, len(fps)))
    rng = np.random.default_rng(0)
    order = rng.permutation(len(fps))
    folds = [[fps[i] for i in order[k::n_folds]] for k in range(n_folds)]
    out: "dict[str, Any]" = {}
    for k, held in enumerate(folds, 1):
        train = [fp for fp in feats if fp not in held]
        X = np.concatenate([feats[fp][0] for fp in train])
        y = np.concatenate([feats[fp][1] for fp in train])
        if len(np.unique(y)) < 2:
            continue
        print(f"  ML: training fold {k}/{n_folds} on {len(train)} examples…",
              file=sys.stderr, flush=True)
        # The app's estimator (ml_detector.train_model).
        clf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=2,
                                     class_weight="balanced", random_state=0, n_jobs=-1)
        clf.fit(X, y)
        model = ml_detector.MLPeakModel(clf, {"training_fingerprints": train,
                                              "training_rate_range_bpm": [0, 1e9]})
        for fp in held:
            out[fp] = model
    return out


# ════════════════════════════════════════════════════════════
#  RUN + REPORT
# ════════════════════════════════════════════════════════════

@dataclass
class Row:
    name: str
    method: str
    rate_bpm: Optional[float]
    score: Optional[PeakScore]
    seconds: float
    note: str = ""
    wide: Optional[PeakScore] = None        # the same peaks at WIDE_TOLERANCE_MS


def run(refs: "list[Reference]", methods: "list[str]", tol_ms: float,
        ml_models: "dict[str, Any]") -> "list[Row]":
    from ecg.core.peak_scoring import mean_rate_bpm

    rows: "list[Row]" = []
    for i, ref in enumerate(refs, 1):
        name = Path(ref.path or ref.source_path).name or ref.fingerprint[:12]
        rate = mean_rate_bpm(ref.rpeaks, ref.fs)
        print(f"[{i}/{len(refs)}] {name} ({rate:.0f} bpm)" if rate else
              f"[{i}/{len(refs)}] {name}", file=sys.stderr, flush=True)
        assert ref.signal is not None
        for m in methods:
            params = dict(ref.params, detection_method=m)
            t0 = time.time()
            try:
                if m == "ml":
                    model = ml_models.get(ref.fingerprint)
                    if model is None:
                        rows.append(Row(name, m, rate, None, 0.0,
                                        "no cross-validated model (too few examples)"))
                        continue
                    with ml_model_in_use(model):
                        peaks = detect(ref.signal, ref.fs, params)
                else:
                    peaks = detect(ref.signal, ref.fs, params)
            except Exception as exc:
                rows.append(Row(name, m, rate, None, time.time() - t0, f"failed: {exc}"))
                continue
            sc, wide = (score_peaks(ref.rpeaks, peaks, ref.fs, tol_ms=tol,
                                    n_samples=len(ref.signal), excluded=ref.excluded)
                        for tol in (tol_ms, WIDE_TOLERANCE_MS))
            note = ""
            if sc.se < 0.5 and sc.ppv < 0.5:
                note = "almost nothing matches: other channel, crop or polarity?"
            rows.append(Row(name, m, rate, sc, time.time() - t0, note, wide))
            print(f"    {METHODS[m]:<30} Se {_pct(sc.se)}  PPV {_pct(sc.ppv)}  "
                  f"({time.time() - t0:.1f} s)", file=sys.stderr, flush=True)
    return rows


def _pct(v: float) -> str:
    return "  –  " if v is None or not math.isfinite(v) else f"{100 * v:5.1f} %"


def _ms(v: float) -> str:
    return "–" if v is None or not math.isfinite(v) else f"{v:+.1f}"


def summary_markdown(rows: "list[Row]", methods: "list[str]", tol_ms: float,
                     skipped: "list[Reference]",
                     warned: "Sequence[Reference]" = ()) -> str:
    n_rec = len({r.name for r in rows})
    lines = [
        "# R-peak detection benchmark",
        "",
        f"{n_rec} recordings with hand-corrected peaks; a detected peak counts "
        f"when it is within ±{tol_ms:g} ms of a corrected one. Default settings "
        "(threshold 0.50), noisy regions left out. Se: share of your peaks "
        "found; PPV: share of the detector's peaks that are yours. F1 is also given "
        f"at ±{WIDE_TOLERANCE_MS:g} ms: clearly higher there, the detector marks "
        "another wave of the beat (J for R).",
        "",
        "## All recordings",
        "",
        f"| Detector | Se | PPV | F1 | F1 at ±{WIDE_TOLERANCE_MS:g} ms | Missed | Extra | Timing error (ms, mean) "
        "| \\|error\\| median (ms, mean of the recordings') | Worst recording (F1) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in methods:
        rs = [r for r in rows if r.method == m and r.score is not None]
        p = pool_scores([r.score for r in rs if r.score is not None])
        if p is None:
            lines.append(f"| {METHODS[m]} | – | – | – | – | – | – | – | – | – |")
            continue
        worst = min(rs, key=lambda r: r.score.f1 if r.score and math.isfinite(r.score.f1)
                    else -1.0)
        pw = pool_scores([r.wide for r in rs if r.wide is not None])
        wf1 = worst.score.f1 if worst.score else float("nan")
        lines.append(
            f"| {METHODS[m]} | {_pct(p.se)} | {_pct(p.ppv)} | {_pct(p.f1)} "
            f"| {_pct(pw.f1) if pw else '–'} | {p.fn:,} "
            f"| {p.fp:,} | {_ms(p.err_mean_ms)} | {p.err_median_abs_ms:.1f} "
            f"| {worst.name} ({_pct(wf1).strip()}) |")
    order = [rate_band_label(float(lo)) for lo, _hi in RATE_BANDS] + ["unknown"]
    present = {rate_band_label(r.rate_bpm) for r in rows}
    bands = [b for b in order if b in present]
    lines += ["", "## By heart rate (F1)", "",
              "| Heart rate | Recordings | " + " | ".join(METHODS[m] for m in methods) + " |",
              "|---|---|" + "---|" * len(methods)]
    for b in bands:
        cells = []
        n_b = len({r.name for r in rows if rate_band_label(r.rate_bpm) == b})
        for m in methods:
            p = pool_scores([r.score for r in rows if r.method == m and r.score is not None
                             and rate_band_label(r.rate_bpm) == b])
            cells.append(_pct(p.f1).strip() if p else "–")
        lines.append(f"| {b} | {n_b} | " + " | ".join(cells) + " |")
    notes = [r for r in rows if r.note]
    if notes or skipped or warned:
        lines += ["", "## To check", ""]
        for ref in warned:
            lines.append(f"- {Path(ref.path or ref.source_path).name}: {ref.warning}")
        for r in notes:
            lines.append(f"- {r.name} · {METHODS[r.method]}: {r.note}")
        for ref in skipped:
            lines.append(f"- {Path(ref.source_path).name or ref.fingerprint[:12]}: "
                         f"not benchmarked — {ref.note}")
    return "\n".join(lines) + "\n"


def write_csv(rows: "list[Row]", path: Path) -> None:
    keys = ["n_ref", "n_det", "tp", "fn", "fp", "se", "ppv", "f1", "err_mean_ms",
            "err_median_abs_ms", "err_p95_abs_ms"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["recording", "detector", "rate_bpm", *keys, "f1_wide", "seconds", "note"])
        for r in rows:
            d = r.score.as_dict() if r.score else {}
            w.writerow([r.name, r.method,
                        "" if r.rate_bpm is None else round(r.rate_bpm, 1),
                        *[("" if k not in d else (round(d[k], 5) if isinstance(d[k], float)
                                                  else d[k])) for k in keys],
                        "" if r.wide is None else round(r.wide.f1, 5),
                        round(r.seconds, 2), r.note])


def main(argv: "Optional[list[str]]" = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    ap.add_argument("--tolerance-ms", type=float, default=DEFAULT_TOLERANCE_MS)
    ap.add_argument("--remap", action="append", default=[], metavar="OLD=NEW",
                    help="replace a path prefix (recordings moved or another drive letter)")
    ap.add_argument("--search", action="append", default=[], metavar="FOLDER",
                    help="look for moved recordings by file name in this folder "
                         "(and its subfolders)")
    ap.add_argument("--examples", type=Path, default=None,
                    help="training examples folder (default: the app's)")
    ap.add_argument("--limit", type=int, default=0, help="first N recordings only")
    ap.add_argument("--ml-folds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=None,
                    help="folder for benchmark.md and benchmark.csv")
    a = ap.parse_args(argv)
    remaps = []
    for r in a.remap:
        if "=" not in r:
            ap.error(f"--remap needs OLD=NEW, got {r!r}")
        old, new = r.split("=", 1)
        remaps.append((old, new))

    refs = training_references(a.examples)
    if a.limit:
        refs = refs[:a.limit]
    if not refs:
        print("No training examples with their peaks: add corrected recordings to "
              "the ML Detector's training examples in the app first.", file=sys.stderr)
        return 1
    index = index_recordings(a.search) if a.search else None
    ok, skipped, seen = [], [], {}
    for ref in refs:
        if not load_reference_signal(ref, remaps, index):
            skipped.append(ref)
            continue
        # The same recording added twice (two paths): scored once. Same
        # file name and the very same corrected peaks at the same fs.
        key = (os.path.basename(ref.path).lower(), ref.fs,
               hashlib.sha256(np.asarray(ref.rpeaks, dtype=np.int64).tobytes()).hexdigest())
        if key in seen:
            ref.note = f"same recording and peaks as {seen[key]} (added twice)"
            skipped.append(ref)
            continue
        seen[key] = ref.fingerprint[:8]
        ok.append(ref)
    print(f"{len(ok)} recordings to benchmark, {len(skipped)} skipped.", file=sys.stderr)
    for ref in skipped:
        print(f"  skipped {Path(ref.source_path).name}: {ref.note}", file=sys.stderr)
    if not ok:
        return 1
    if a.examples is not None and "ml" in a.methods:
        from ecg.core import ml_detector
        ml_detector.TRAINING_DATA_DIR = a.examples
    ml_models = ml_fold_models(ok, a.ml_folds) if "ml" in a.methods else {}
    rows = run(ok, a.methods, a.tolerance_ms, ml_models)
    md = summary_markdown(rows, a.methods, a.tolerance_ms, skipped,
                          [r for r in ok if r.warning])
    print(md)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "benchmark.md").write_text(md, encoding="utf-8")
        write_csv(rows, a.out / "benchmark.csv")
        print(f"Written: {a.out / 'benchmark.md'}, {a.out / 'benchmark.csv'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
