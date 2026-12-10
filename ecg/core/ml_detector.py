"""
ecg.core.ml_detector
─────────────────────
Classical-ML R-peak detector, trained from recordings the user has manually
reviewed and marked "verified for training".

Two-stage design, matching how the other three detectors in detection.py
report results:
    1. A fixed, permissive candidate generator (scipy.signal.find_peaks with
       a low prominence floor) — used identically at training-label time and
       at inference time, so the classifier always sees the same candidate
       distribution regardless of which detector produced the recording's
       original review pass.
    2. Per-candidate feature extraction, reusing detection.py's existing pure
       morphology helpers (_topographic_prominences, _extended_morphology_
       descriptors) plus a few new features local to this module (raw
       amplitude, inter-candidate timing).
    3. A trained scikit-learn classifier scores each candidate; accepted
       candidates become the returned R-peaks.

Model persistence uses a small JSON metadata sidecar plus a skops artifact.
Only the expected RandomForestClassifier and its tree type are trusted while
loading. load() never raises -- missing or corrupt files mean "no model yet".

Training data itself is never a raw signal on disk: adding a recording to the
training examples extracts features+labels for it immediately (signal and accepted R-peaks are
already in memory in the running app) into a small per-file .npz cache under
SESSION_DIR / "ml_training". Training just pools every cached file and fits a
classifier -- it never needs to reopen or re-filter the original recordings.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from scipy.signal import find_peaks

from ecg.core.models import MouseECG, SESSION_DIR
from ecg.core.detection import (
    _topographic_prominences, _extended_morphology_descriptors, _prominence_wlen_samples,
)

log = logging.getLogger("ecg")

MODEL_PATH: Path = Path.home() / ".ecg_ml_detector.skops"
META_PATH:  Path = Path.home() / ".ecg_ml_detector.json"
LEGACY_MODEL_PATH: Path = Path.home() / ".ecg_ml_detector.joblib"
# One-deep rollback copy of whatever was deployed before the last retrain --
# see MLPeakModel.save().
MODEL_BACKUP_PATH: Path = Path.home() / ".ecg_ml_detector.skops.bak"
META_BACKUP_PATH:  Path = Path.home() / ".ecg_ml_detector.json.bak"
TRAINING_DATA_DIR: Path = SESSION_DIR / "ml_training"
_TRUSTED_SKOPS_TYPES = {"sklearn.tree._tree.Tree"}

# In-process cache for MLPeakModel.load(), keyed on MODEL_PATH's mtime.
# Without this, every refresh_ml_status() call -- fired on the ML Detector
# combobox selection, at startup, and after every Save Session -- pays a
# full joblib unpickle of the trained estimator just to read two floats off
# its meta dict. mtime-keyed rather than time-based so a retrain (which
# rewrites MODEL_PATH via save()) still invalidates it correctly.
_model_cache: "dict[str, Any]" = {"mtime": None, "model": None}

# Candidate within this many ms of an accepted R-peak counts as a positive
# training example.
LABEL_TOLERANCE_MS = 5.0

# Training needs whole recordings on both sides of the hold-out split (see
# _grouped_holdout_indices): 2 is the hard floor, 5 the advice the UI gives.
MIN_EXAMPLES_REQUIRED = 2
MIN_EXAMPLES_RECOMMENDED = 5

NO_MODEL_MESSAGE = (
    "ML Detector: no model is trained yet. Detect the peaks with another "
    "method and correct them, add the recording to the training examples "
    "(Signal quality panel, ML DETECTOR), repeat for at least 5 recordings, "
    "then click Train model…")


class NoModelError(RuntimeError):
    """detect_peaks_ml without a trained model (a RuntimeError, as before)."""

# find_peaks' `distance` constraint already bounds candidate count to
# roughly duration_ms / PEAK_DISTANCE_MS (~180k for a 2h recording at the
# app's default 40ms spacing) -- this cap is a defensive backstop, not the
# primary control, in case that assumption is ever violated (e.g. a custom
# PEAK_DISTANCE_MS override, or fs/duration combinations not anticipated
# here). Tripping it means something is genuinely degenerate about the
# input, not just "a long recording" -- see detect_peaks_ml's docstring.
MAX_CANDIDATES = 300_000

FEATURE_NAMES: "list[str]" = [
    "prominence", "amplitude",
    "width25", "width50", "width75",
    "curvature", "width_height_ratio", "slope_up", "slope_down",
    "dt_prev_ms", "dt_next_ms", "local_density",
]


# ════════════════════════════════════════════════════════════
#  CANDIDATE GENERATION + FEATURES
# ════════════════════════════════════════════════════════════

def _generate_candidates(signal: np.ndarray, fs: float) -> np.ndarray:
    """Permissive, fixed candidate generator.

    Deliberately not tied to whichever of the three existing detectors the
    user happened to use for a given file's initial review -- that varies
    file to file. A single, consistent generator keeps the feature
    distribution the classifier sees the same at training-label time and at
    inference time.

    Raises RuntimeError if the signal contains NaN/Inf: np.ptp() propagates
    NaN into the prominence floor, and scipy's prominence search around
    non-finite samples is undefined behaviour, not just "slow" -- this was
    observed to make the whole pipeline hang for minutes on a real
    recording instead of failing fast, so it's rejected explicitly here
    rather than silently sanitised (silently dropping/replacing bad
    samples would hide whatever upstream filtering step produced them).
    RuntimeError (not ValueError) specifically because signal_controller's
    ML dispatch branch catches RuntimeError to surface a clear message to
    the user instead of silently returning 0 peaks.
    """
    if len(signal) == 0:
        return np.array([], dtype=int)
    n_bad = int(np.count_nonzero(~np.isfinite(signal)))
    if n_bad:
        raise RuntimeError(
            f"Signal contains {n_bad:,} non-finite value(s) (NaN/Inf) -- "
            "cannot generate ML candidates. This usually means a filter "
            "step produced invalid output; check the channel/filter "
            "settings for this recording.")
    distance = max(1, int(round(MouseECG.PEAK_DISTANCE_MS / 1000.0 * fs)))
    sig_range = float(np.ptp(signal))
    prominence_floor = max(1e-9, 0.03 * sig_range)
    # wlen bounds the prominence search -- without it, this call is a real
    # catastrophic-slowdown risk on raw (unfiltered) signal with baseline
    # wander: observed ~130s -> ~0.1s (identical peak set) on a 95-min
    # recording. See MouseECG.PROMINENCE_WLEN_MS.
    peaks, _ = find_peaks(signal, distance=distance, prominence=prominence_floor,
                           wlen=_prominence_wlen_samples(fs))
    peaks = peaks.astype(int)
    if len(peaks) > MAX_CANDIDATES:
        raise RuntimeError(
            f"ML candidate generation produced {len(peaks):,} candidates, "
            f"over the {MAX_CANDIDATES:,} safety cap -- this points to a "
            "degenerate signal (e.g. a very flat/low-amplitude recording "
            "collapsing the prominence floor) rather than a normal long "
            "recording. Try a different detector, or check the signal "
            "quality for this file.")
    return peaks


def extract_features(signal: np.ndarray, candidates: np.ndarray, fs: float) -> np.ndarray:
    """Return an (n_candidates, len(FEATURE_NAMES)) array, column order fixed."""
    candidates = np.asarray(candidates, dtype=int)
    n = len(candidates)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES)))

    prominences = _topographic_prominences(signal, candidates, fs)
    morpho = _extended_morphology_descriptors(candidates, signal, fs, prominences)
    amplitude = signal[candidates].astype(float)

    t_ms = candidates.astype(float) / fs * 1000.0
    # Inter-candidate timing. Edge candidates (no previous/next) fall back to
    # the array's own median spacing rather than 0/inf, so they don't look
    # spuriously "crowded" or "isolated" just for sitting at the boundary.
    fallback = float(np.median(np.diff(t_ms))) if n > 1 else 0.0
    dt_prev = np.full(n, fallback)
    dt_next = np.full(n, fallback)
    if n > 1:
        dt_prev[1:] = np.diff(t_ms)
        dt_next[:-1] = np.diff(t_ms)

    # Local candidate density within +/-50ms (excluding self) -- vectorised
    # via searchsorted since `candidates` (and therefore t_ms) is already
    # sorted ascending by find_peaks.
    window_ms = 50.0
    lo_idx = np.searchsorted(t_ms, t_ms - window_ms, side="left")
    hi_idx = np.searchsorted(t_ms, t_ms + window_ms, side="right")
    local_density = (hi_idx - lo_idx - 1).astype(float)

    return np.column_stack([
        prominences, amplitude,
        morpho["width25"], morpho["width50"], morpho["width75"],
        morpho["curvature"], morpho["width_height_ratio"],
        morpho["slope_up"], morpho["slope_down"],
        dt_prev, dt_next, local_density,
    ])


def _label_candidates(candidates: np.ndarray, rpeaks_ok: np.ndarray, fs: float) -> np.ndarray:
    """Binary label per candidate: 1 if within LABEL_TOLERANCE_MS of an
    accepted R-peak, else 0.
    """
    n = len(candidates)
    if n == 0:
        return np.array([], dtype=int)
    rpeaks_sorted = np.sort(np.asarray(rpeaks_ok, dtype=int)) if len(rpeaks_ok) else np.array([], dtype=int)
    if len(rpeaks_sorted) == 0:
        return np.zeros(n, dtype=int)
    if len(rpeaks_sorted) == 1:
        min_dist = np.abs(candidates - rpeaks_sorted[0])
    else:
        idx = np.searchsorted(rpeaks_sorted, candidates)
        idx = np.clip(idx, 1, len(rpeaks_sorted) - 1)
        dist_left  = np.abs(candidates - rpeaks_sorted[idx - 1])
        dist_right = np.abs(candidates - rpeaks_sorted[idx])
        min_dist = np.minimum(dist_left, dist_right)
    tol_samples = max(1, int(round(LABEL_TOLERANCE_MS / 1000.0 * fs)))
    return (min_dist <= tol_samples).astype(int)


# ════════════════════════════════════════════════════════════
#  MODEL PERSISTENCE  (mirrors ecg.core.wave_template.WaveTemplate)
# ════════════════════════════════════════════════════════════

class MLPeakModel:
    """A trained classifier + its metadata.

    load() never raises -- any missing/corrupt model is reported as "no
    model trained yet" (returns None), the same never-raise contract
    WaveTemplate.load() follows for its own persisted file.
    """

    def __init__(self, estimator, meta: dict) -> None:
        self.estimator = estimator
        self.meta = meta

    def save(self) -> None:
        import skops.io as sio

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Keep whatever was previously deployed as a one-deep backup before
        # overwriting it, so a regression from a bad retrain isn't a total
        # loss -- it can be restored by hand from the .bak files.
        backed_up = False
        if MODEL_PATH.exists() and META_PATH.exists():
            MODEL_PATH.replace(MODEL_BACKUP_PATH)
            META_PATH.replace(META_BACKUP_PATH)
            backed_up = True
        try:
            sio.dump(self.estimator, MODEL_PATH)
            with open(META_PATH, "w", encoding="utf-8") as fh:
                json.dump(self.meta, fh, indent=2)
        except Exception:
            # The backup-then-write above isn't atomic: if the write fails
            # partway through, MODEL_PATH/META_PATH would otherwise be left
            # missing (already moved to .bak) while the new files are
            # incomplete -- every load()/exists() caller would then report
            # "no trained model" even though the previous one was fine.
            # Restore it instead of leaving that hole.
            if backed_up:
                if MODEL_BACKUP_PATH.exists():
                    MODEL_BACKUP_PATH.replace(MODEL_PATH)
                if META_BACKUP_PATH.exists():
                    META_BACKUP_PATH.replace(META_PATH)
            raise
        log.info("MLPeakModel saved -> %s", MODEL_PATH)

    @classmethod
    def load(cls) -> "Optional[MLPeakModel]":
        if not MODEL_PATH.exists() or not META_PATH.exists():
            _model_cache["mtime"] = None
            _model_cache["model"] = None
            if LEGACY_MODEL_PATH.exists():
                log.warning(
                    "Ignoring legacy joblib model at %s; retrain to save it in "
                    "the safe skops format", LEGACY_MODEL_PATH)
            return None
        try:
            mtime = MODEL_PATH.stat().st_mtime
            if _model_cache["model"] is not None and _model_cache["mtime"] == mtime:
                return _model_cache["model"]
            import skops.io as sio

            untrusted_types = set(sio.get_untrusted_types(file=MODEL_PATH))
            unexpected_types = untrusted_types - _TRUSTED_SKOPS_TYPES
            if unexpected_types:
                raise ValueError(
                    f"Model contains unsupported types: {sorted(unexpected_types)}")
            estimator = sio.load(file=MODEL_PATH, trusted=sorted(untrusted_types))
            from sklearn.ensemble import RandomForestClassifier
            if type(estimator) is not RandomForestClassifier:
                raise ValueError("Stored ML model is not a RandomForestClassifier")
            with open(META_PATH, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            model = cls(estimator, meta)
            _model_cache["mtime"] = mtime
            _model_cache["model"] = model
            return model
        except Exception as exc:
            log.warning("MLPeakModel.load failed: %s -- treating as untrained", exc)
            return None

    @staticmethod
    def exists() -> bool:
        return MODEL_PATH.exists() and META_PATH.exists()


# ════════════════════════════════════════════════════════════
#  DETECTOR — same return convention as the other 3 detectors
# ════════════════════════════════════════════════════════════

def detect_peaks_ml(
    signal: np.ndarray,
    fs: float,
    model: "Optional[MLPeakModel]" = None,
    progress_cb: "Optional[Callable[[int, str], None]]" = None,
) -> "tuple[np.ndarray, np.ndarray, float]":
    """R-peak detection via a trained classifier.

    Returns (peaks, prominences, thresh_amp) -- identical convention to
    detect_peaks_sg_derivative/_wavelet/_envelope_max, so this plugs into
    the same dispatcher.

    Raises RuntimeError if no trained model is available (mirrors
    _require_nk()'s pattern in analysis.py) -- the UI layer is responsible
    for catching this and showing a clear "not trained yet" message rather
    than silently falling back to another detector. Also raises (via
    _generate_candidates) on non-finite input or a pathological candidate
    count -- both surface through the same UI pathway as "no model yet",
    rather than grinding silently: a real recording was observed to hang
    for 600s+ with the previous static "scoring candidates…" message and
    no candidate-count visibility, indistinguishable from a normal but
    slow run until it was far too late to tell.

    *progress_cb*, if given, reports real stage checkpoints -- notably the
    candidate count as soon as it's known, which is the single most useful
    number for telling "this is just a big recording" apart from "this
    signal is degenerate" while a run is still in progress.
    """
    def _prog(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    if model is None:
        model = MLPeakModel.load()
    if model is None:
        raise NoModelError(NO_MODEL_MESSAGE)

    _prog(5, "Generating candidates…")
    candidates = _generate_candidates(signal, fs)
    if len(candidates) == 0:
        return np.array([], dtype=int), np.array([]), 0.0

    _prog(30, f"{len(candidates):,} candidates — extracting features…")
    feats = extract_features(signal, candidates, fs)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    _prog(80, f"Classifying {len(candidates):,} candidates…")
    proba = model.estimator.predict_proba(feats)[:, 1]
    mask  = proba >= 0.5
    order = np.argsort(candidates[mask])
    peaks = candidates[mask][order]
    # Real classifier confidence for each accepted peak, reordered to match
    # `peaks` -- returned in the "prominences" slot (same convention as the
    # other 4 detectors) rather than a recomputed topographic prominence.
    # apply_threshold()'s thresholding is scale-invariant (median-relative),
    # so a 0-1 confidence works exactly like an amplitude-scale prominence
    # there; the difference is this one is an actual per-beat "how sure is
    # the model" signal instead of a generic morphology proxy, which is what
    # the UI needs to let a user find "beats worth double-checking".
    confidence = proba[mask][order]

    _prog(95, "Finalising…")
    thresh_amp = float(np.percentile(confidence, 10)) if len(confidence) else 0.0
    return peaks, confidence, thresh_amp


# ════════════════════════════════════════════════════════════
#  TRAINING DATA CAPTURE
# ════════════════════════════════════════════════════════════

def save_training_sample(
    fingerprint: str, signal: np.ndarray, fs: float,
    rpeaks_ok: np.ndarray,
    progress_cb: "Optional[Callable[[int, str], None]]" = None,
    source_path: str = "",
) -> int:
    """Extract features+labels for one training example and cache them.

    Called immediately when the user adds the open recording to the
    training examples (or updates it) -- signal and rpeaks_ok are already
    in memory, so this never needs to reopen or re-filter anything later.

    Besides features/labels the .npz keeps the corrected peaks themselves
    (to tell later whether they were edited since), fs, the date added and
    the recording's path (for the examples list). Older caches hold only
    features/labels; every reader below treats those keys as optional.

    *progress_cb*, if given, is called with coarse (pct, message) stage
    checkpoints -- feature extraction has no natural per-item loop to
    report finer-grained progress from (it's vectorised, see
    extract_features), so callers driving a UI progress bar off this
    should rely on the caller-side heartbeat pulse to fill the gaps.

    Returns the number of labeled candidates saved (0 if the signal produced
    no candidates at all).
    """
    def _prog(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    _prog(10, "Generating candidates…")
    candidates = _generate_candidates(signal, fs)
    if len(candidates) == 0:
        return 0
    _prog(40, f"Extracting features ({len(candidates):,} candidates)…")
    feats  = extract_features(signal, candidates, fs)
    _prog(80, "Labeling against corrected R-peaks…")
    labels = _label_candidates(candidates, rpeaks_ok, fs)

    _prog(95, "Writing training cache…")
    TRAINING_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRAINING_DATA_DIR / f"{fingerprint}.npz"
    rp = np.sort(np.asarray(rpeaks_ok, dtype=np.int64))
    np.savez(out_path, features=feats, labels=labels, rpeaks=rp,
             fs=np.float64(fs),
             added_at=np.str_(datetime.now().isoformat(timespec="seconds")),
             source_path=np.str_(source_path or ""))
    log.info("ML training sample saved: %d candidates (%d positive) -> %s",
              len(candidates), int(labels.sum()), out_path)
    return int(len(candidates))


def delete_training_sample(fingerprint: str) -> None:
    """Remove a cached training sample (the user removes the example)."""
    p = TRAINING_DATA_DIR / f"{fingerprint}.npz"
    if p.exists():
        p.unlink()


def training_example_path(fingerprint: str) -> Path:
    return TRAINING_DATA_DIR / f"{fingerprint}.npz"


def _rate_bpm(rpeaks: "Optional[np.ndarray]", fs: "Optional[float]") -> "Optional[float]":
    """Mean heart rate of an example (60000 / mean RR), None when unknown."""
    if rpeaks is None or not fs or len(rpeaks) < 2:
        return None
    rr_ms = np.diff(np.sort(rpeaks)) / float(fs) * 1000.0
    rr_ms = rr_ms[rr_ms > 0]
    return float(60000.0 / rr_ms.mean()) if len(rr_ms) else None


def _example_entry(f: Path) -> dict:
    """Stats of one cached example; the keys newer caches add are optional."""
    with np.load(f) as data:
        labels = data["labels"]
        keys = set(data.files)
        rpeaks = data["rpeaks"] if "rpeaks" in keys else None
        fs = float(data["fs"]) if "fs" in keys else None
        added_at = str(data["added_at"]) if "added_at" in keys else ""
        source = str(data["source_path"]) if "source_path" in keys else ""
    mtime = f.stat().st_mtime
    if not added_at:
        added_at = datetime.fromtimestamp(mtime).isoformat(timespec="seconds")
    return {
        "fingerprint": f.stem,
        "n_samples": int(len(labels)),
        "n_positive": int(labels.sum()),
        # Older caches: the positive candidates stand in for the peak count.
        "n_peaks": int(len(rpeaks)) if rpeaks is not None else int(labels.sum()),
        "rate_bpm": _rate_bpm(rpeaks, fs),
        "added_at": added_at,
        "source_path": source,
        "mtime": mtime,
    }


def training_example_state(fingerprint: str, rpeaks: "Optional[np.ndarray]") -> str:
    """Whether the recording *fingerprint* is a training example, and whether
    *rpeaks* are still the peaks it was cached with:

        "absent"   no example cached for it
        "same"     cached with these very peaks (or *rpeaks* is None)
        "changed"  cached, but the peaks were edited since
        "unknown"  cached by an older version that did not keep the peaks
    """
    p = training_example_path(fingerprint)
    if not p.exists():
        return "absent"
    try:
        with np.load(p) as data:
            if "rpeaks" not in data.files:
                return "unknown"
            cached = data["rpeaks"]
    except Exception as exc:
        log.warning("training_example_state: could not read %s: %s", p, exc)
        return "unknown"
    if rpeaks is None:
        return "same"
    current = np.sort(np.asarray(rpeaks, dtype=np.int64))
    return "same" if np.array_equal(current, cached) else "changed"


def training_data_summary() -> dict:
    """Count cached files + total/positive samples, for the training dialog."""
    if not TRAINING_DATA_DIR.exists():
        return {"n_files": 0, "n_samples": 0, "n_positive": 0}
    n_samples = 0
    n_positive = 0
    files = list(TRAINING_DATA_DIR.glob("*.npz"))
    for f in files:
        try:
            with np.load(f) as data:
                n_samples += len(data["labels"])
                n_positive += int(data["labels"].sum())
        except Exception as exc:
            log.warning("training_data_summary: could not read %s: %s", f, exc)
    return {"n_files": len(files), "n_samples": n_samples, "n_positive": n_positive}


def list_training_files() -> "list[dict]":
    """Return per-example stats, most recently cached first.

    Used by the training dialog's examples list: fingerprint, n_samples,
    n_positive, n_peaks, rate_bpm (None when unknown), added_at (ISO),
    source_path ("" for caches older than that key -- callers then
    cross-reference the fingerprint against the sqlite registry) and mtime.
    """
    if not TRAINING_DATA_DIR.exists():
        return []
    out = []
    files = sorted(TRAINING_DATA_DIR.glob("*.npz"),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    for f in files:
        try:
            out.append(_example_entry(f))
        except Exception as exc:
            log.warning("list_training_files: could not read %s: %s", f, exc)
    return out


# ════════════════════════════════════════════════════════════
#  TRAINING
# ════════════════════════════════════════════════════════════

def _grouped_holdout_indices(
    labels: np.ndarray,
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Split whole recordings while keeping both classes in each partition."""
    from sklearn.model_selection import GroupShuffleSplit

    if len(np.unique(groups)) < 2:
        raise ValueError("At least two training examples (recordings) are required, "
                         "so one can be held out to check the model.")

    splitter = GroupShuffleSplit(n_splits=100, test_size=0.2, random_state=0)
    for train_idx, test_idx in splitter.split(np.zeros(len(labels)), labels, groups):
        if len(np.unique(labels[train_idx])) == 2 and len(np.unique(labels[test_idx])) == 2:
            return train_idx, test_idx
    raise ValueError(
        "Could not create a recording-level hold-out set containing both classes. "
        "Add more training examples.")

def train_model(min_samples: int = 50) -> dict:
    """Train (or retrain) the classifier from every cached verified file.

    Never raises -- always returns a dict the UI can display directly:
        {"ok": bool, "message": str, ...}
    and on success additionally: n_files, n_samples, accuracy, f1.
    """
    files = list(TRAINING_DATA_DIR.glob("*.npz")) if TRAINING_DATA_DIR.exists() else []
    if not files:
        return {"ok": False, "message":
                "No training examples yet. Detect and correct the peaks of a "
                "recording, then click “Add recording to training examples”."}

    X_parts: "list[np.ndarray]" = []
    y_parts: "list[np.ndarray]" = []
    group_parts: "list[np.ndarray]" = []
    rates: "list[float]" = []
    for f in files:
        try:
            with np.load(f) as data:
                features = data["features"]
                labels = data["labels"]
                if len(features) != len(labels):
                    raise ValueError("feature and label counts differ")
                X_parts.append(features)
                y_parts.append(labels)
                group_parts.append(np.full(len(labels), f.stem))
                if "rpeaks" in data.files and "fs" in data.files:
                    rate = _rate_bpm(data["rpeaks"], float(data["fs"]))
                    if rate is not None:
                        rates.append(rate)
        except Exception as exc:
            log.warning("train_model: skipping unreadable %s: %s", f, exc)
    if not X_parts:
        return {"ok": False, "message": "Cached training files could not be read."}

    X = np.nan_to_num(np.concatenate(X_parts, axis=0), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.concatenate(y_parts, axis=0)
    groups = np.concatenate(group_parts, axis=0)
    n_training_files = len(np.unique(groups))

    if len(y) < min_samples:
        return {"ok": False, "message":
                f"Only {len(y)} candidate peaks across {len(files)} training "
                f"example(s) -- need at least {min_samples}. Add a few more recordings."}
    if len(np.unique(y)) < 2:
        return {"ok": False, "message":
                "Training data has only one class (all peaks or all "
                "non-peaks) -- cannot train a classifier yet."}

    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                                      precision_score, recall_score)
    except ImportError:
        return {"ok": False, "message": "scikit-learn is required -- pip install scikit-learn skops"}

    try:
        train_idx, test_idx = _grouped_holdout_indices(y, groups)
    except ValueError as exc:
        return {"ok": False, "message": str(exc)}

    # Snapshot the currently-deployed model's hold-out stats (if any) before
    # this run's .save() overwrites them, so the caller can show a
    # before/after delta rather than silently replacing a possibly-better
    # model with a worse one.
    prev_model = MLPeakModel.load()
    prev_accuracy = prev_model.meta.get("holdout_accuracy") if prev_model else None
    prev_f1 = prev_model.meta.get("holdout_f1") if prev_model else None

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    def _make_clf() -> "RandomForestClassifier":
        return RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=2,
            class_weight="balanced", random_state=0, n_jobs=-1)

    clf = _make_clf()
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    accuracy  = float(accuracy_score(y_test, y_pred))
    f1        = float(f1_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall    = float(recall_score(y_test, y_pred, zero_division=0))
    # Rows/cols ordered [0, 1] = [non-peak, peak] regardless of which labels
    # are actually present in y_test, so the UI can always index it as
    # cm[actual][predicted] without checking clf.classes_ itself.
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

    # Recording-level hold-out metrics estimate generalization to unseen files;
    # the deployed model is then refit on all available labeled data.
    clf_final = _make_clf()
    clf_final.fit(X, y)

    meta = {
        "trained_at": datetime.now().isoformat(),
        "n_training_files": n_training_files,
        "n_training_samples": int(len(y)),
        # Which examples this model saw: the status says what changed since.
        "training_fingerprints": sorted(str(g) for g in np.unique(groups)),
        "n_positive": int(y.sum()),
        "feature_names": FEATURE_NAMES,
        "model_type": "RandomForestClassifier",
        "holdout_accuracy": round(accuracy, 4),
        "holdout_f1": round(f1, 4),
        "holdout_precision": round(precision, 4),
        "holdout_recall": round(recall, 4),
        "holdout_confusion_matrix": cm,
        "holdout_n_test": int(len(y_test)),
    }
    if rates:
        # The heart rates the model has seen: a recording far outside them
        # gets a warning after detection (rate_outside_training).
        meta["training_rate_range_bpm"] = [round(min(rates), 1), round(max(rates), 1)]
        meta["training_rate_known_files"] = len(rates)
    MLPeakModel(clf_final, meta).save()

    result = {
        "ok": True,
        "message": (f"Trained on {n_training_files} training examples "
                    f"({len(y):,} candidate peaks)."),
        "n_files": n_training_files, "n_samples": int(len(y)),
        "accuracy": accuracy, "f1": f1,
        "precision": precision, "recall": recall,
        "confusion_matrix": cm, "n_test": int(len(y_test)),
        "rate_range_bpm": meta.get("training_rate_range_bpm"),
    }
    if prev_accuracy is not None:
        result["previous_accuracy"] = prev_accuracy
        result["previous_f1"] = prev_f1
    return result


# ════════════════════════════════════════════════════════════
#  HEART-RATE RANGE OF THE TRAINING EXAMPLES
# ════════════════════════════════════════════════════════════

# A recording whose rate is this far (relative) outside the training range
# gets a warning: the model has seen nothing like it.
RATE_RANGE_MARGIN = 0.10


def training_rate_range(
    meta: "Optional[dict]", examples: "Optional[list[dict]]" = None,
) -> "Optional[tuple[float, float]]":
    """(min, max) mean heart rate (bpm) of the recordings the model was
    trained on; None when unknown.

    Models trained since this key keep it in their metadata. For older ones
    it is rebuilt from *examples* (list_training_files()) whose fingerprint
    is in the model's training_fingerprints, when they still exist and kept
    their peaks."""
    if not meta:
        return None
    stored = meta.get("training_rate_range_bpm")
    if isinstance(stored, (list, tuple)) and len(stored) == 2:
        try:
            lo, hi = float(stored[0]), float(stored[1])
            if np.isfinite(lo) and np.isfinite(hi) and 0 < lo <= hi:
                return lo, hi
        except (TypeError, ValueError):
            pass
    seen = meta.get("training_fingerprints")
    if not isinstance(seen, list) or not examples:
        return None
    seen_set = set(seen)
    rates = [float(e["rate_bpm"]) for e in examples
             if e.get("fingerprint") in seen_set
             and isinstance(e.get("rate_bpm"), (int, float))]
    return (min(rates), max(rates)) if rates else None


def recording_rate_bpm(peaks: "Optional[np.ndarray]", fs: float) -> "Optional[float]":
    """Heart rate of a detection, from the median RR (robust to a few missed
    or extra peaks); None with fewer than 3 peaks."""
    if peaks is None or len(peaks) < 3 or not fs:
        return None
    rr = np.diff(np.sort(np.asarray(peaks, dtype=float))) / float(fs) * 1000.0
    rr = rr[rr > 0]
    return float(60000.0 / np.median(rr)) if len(rr) else None


def rate_outside_training(
    rate_bpm: "Optional[float]", rate_range: "Optional[tuple[float, float]]",
    margin: float = RATE_RANGE_MARGIN,
) -> bool:
    """True when *rate_bpm* is more than *margin* (relative) below the
    lowest or above the highest training rate."""
    if rate_bpm is None or rate_range is None:
        return False
    lo, hi = rate_range
    return rate_bpm < lo * (1.0 - margin) or rate_bpm > hi * (1.0 + margin)
