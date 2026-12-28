"""Reliability reference: how each detector and the HRV do on synthetic ECGs
whose beats are known, and what the app computes on real recordings.

    python -m tools.reliability_benchmark                       run and print
    python -m tools.reliability_benchmark --update              rewrite the reference
    python -m tools.reliability_benchmark --compare             before (reference) / after
    python -m tools.reliability_benchmark --annotated FOLDER    recordings with their beats
    python -m tools.reliability_benchmark --recording F --channel BIP

The reference is tests/reliability/reference.json (compared by
tests/reliability/test_reference.py) and its readable form
docs/audit/FIABILITE_REFERENCE.md. A correction that moves a result shows in
--compare; its table goes in docs/audit/JOURNAL_FIABILITE.md.

Every detection goes through the app's own path
(SignalController.compute_preview_bundle, then apply_threshold), with the
default settings unless the scenario says otherwise.

Scores: a detected peak is right within the tolerance of a true R (one to
one). ±5 ms is the main tolerance: it is shorter than the R-to-J distance of
these signals (7.5 ms), so a J wave taken for the R is an error. ±10 ms, the
tolerance of tools/detection_benchmark.py, is given beside it: a peak right
at 10 ms but not at 5 ms is on another wave. RMSSD is compared with the one of
the true beat times.

The ML detector has no model in the repository: it is scored with one
trained here on other synthetic signals. That checks its code, and says
nothing of a model trained on real recordings.

Annotated recordings (--annotated): FOLDER holds pairs <name>.mat or .smr and
<name>.beats.csv, one column "time_s" of R-peak times in seconds from the
start of the file. Beats are scored between the first and the last annotated
one (−/+ half an RR). An optional <name>.channel.txt names the channel.
Recordings are only read.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecg.core.models import FilterParams  # noqa: E402
from ecg.core.peak_scoring import score_peaks  # noqa: E402
from tests.reliability.signals import BY_NAME, SCENARIOS, Scenario, beat_times, ecg  # noqa: E402
from tools.detection_benchmark import (  # noqa: E402
    METHODS, detect, detect_on_trace, ml_model_in_use,
)

REFERENCE = ROOT / "tests" / "reliability" / "reference.json"
REPORT = ROOT / "docs" / "audit" / "FIABILITE_REFERENCE.md"

DURATION_S = 60.0
SEEDS = (0, 1, 2)
TOL_MS, WIDE_TOL_MS = 5.0, 10.0
# Times are scored on a 10 µs grid, so the timing error is not rounded to a
# sample of the recording.
GRID_HZ = 100_000.0
SHORT_NAMES = {"auto": "Auto", "sg_derivative": "SG", "wavelet": "Wavelet",
               "envelope_max": "Envelope", "pan_tompkins": "Pan-Tompkins", "ml": "ML"}


# ════════════════════════════════════════════════════════════
#  DETECTION
# ════════════════════════════════════════════════════════════

def rmssd_ms(times_s: np.ndarray) -> float:
    d = np.diff(np.diff(np.asarray(times_s, dtype=float) * 1000.0))
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else float("nan")


def synthetic_ml_model() -> Any:
    """A model trained as the app does (same features, same estimator) on
    synthetic traces of other seeds and rates than the scenarios'."""
    from sklearn.ensemble import RandomForestClassifier

    from ecg.core import ml_detector

    feats, labels = [], []
    for k, (rr, noise, j) in enumerate(((170.0, 0.03, 0.25), (140.0, 0.08, 0.3),
                                        (120.0, 0.05, 0.4), (100.0, 0.10, 0.25),
                                        (90.0, 0.03, 0.3))):
        beats = beat_times(30.0, rr_ms=rr, seed=500 + k)
        x = ecg(beats, 2000.0, 30.0, noise=noise, j_amp=j, seed=600 + k)
        x = (x - x.mean()) / x.std()
        cands = ml_detector._generate_candidates(x, 2000.0)
        feats.append(ml_detector.extract_features(x, cands, 2000.0))
        labels.append(ml_detector._label_candidates(
            cands, np.round(beats * 2000.0).astype(np.int64), 2000.0))
    clf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=2,
                                 class_weight="balanced", random_state=0, n_jobs=1)
    clf.fit(np.nan_to_num(np.concatenate(feats), nan=0.0, posinf=0.0, neginf=0.0),
            np.concatenate(labels))
    return ml_detector.MLPeakModel(clf, {"training_rate_range_bpm": [0, 1e9]})


def detected_times(x: np.ndarray, fs: float, method: str, params: "Optional[dict]" = None,
                   model: Any = None) -> np.ndarray:
    """R-peak times (s) the app detects on *x* with the default settings
    changed by *params*."""
    p = dict(FilterParams().to_dict(), fs=int(fs), detection_method=method, **(params or {}))
    if method == "ml":
        with ml_model_in_use(model):
            return detect(x, fs, p) / fs
    return detect(x, fs, p) / fs


def score_times(true_s: np.ndarray, det_s: np.ndarray, duration_s: float, tol_ms: float):
    grid = lambda t: np.round(np.asarray(t) * GRID_HZ).astype(np.int64)     # noqa: E731
    return score_peaks(grid(true_s), grid(det_s), GRID_HZ, tol_ms=tol_ms,
                       n_samples=int(duration_s * GRID_HZ))


def _r(v: float, nd: int = 4) -> "Optional[float]":
    return round(float(v), nd) if v is not None and math.isfinite(v) else None


def run_scenario(sc: Scenario, method: str, model: Any = None,
                 seeds: "tuple[int, ...]" = SEEDS) -> dict:
    """The scores of one method on one scenario, all seeds together."""
    narrow, wide, true_v, det_v, seconds = [], [], [], [], 0.0
    for seed in seeds:
        x, beats = sc.build(DURATION_S, seed)
        t0 = time.perf_counter()
        det = detected_times(x, sc.fs, method, sc.params, model)
        seconds += time.perf_counter() - t0
        narrow.append(score_times(beats, det, DURATION_S, TOL_MS))
        wide.append(score_times(beats, det, DURATION_S, WIDE_TOL_MS))
        true_v.append(rmssd_ms(beats))
        det_v.append(rmssd_ms(det))
    from ecg.core.peak_scoring import pool_scores
    a, b = pool_scores(narrow), pool_scores(wide)
    f1 = lambda s: s.f1 if math.isfinite(s.f1) else 0.0                     # noqa: E731
    return {"n_beats": a.n_ref, "missed": a.fn, "extra": a.fp,
            "se": _r(100 * a.se, 2), "ppv": _r(100 * a.ppv, 2), "f1": _r(100 * f1(a), 2),
            "f1_10ms": _r(100 * f1(b), 2),
            "err_mean_ms": _r(b.err_mean_ms, 3), "err_p95_ms": _r(b.err_p95_abs_ms, 3),
            "rmssd_true_ms": _r(np.mean(true_v), 3), "rmssd_ms": _r(np.mean(det_v), 3),
            "seconds_per_min": _r(seconds / len(seeds) * 60.0 / DURATION_S, 3)}


# ════════════════════════════════════════════════════════════
#  HRV on known beats
# ════════════════════════════════════════════════════════════

HRV_VALUES = ("hr_bpm", "sdnn_ms", "rmssd_ms", "lf_ms2", "hf_ms2", "lf_hf")


def hrv(peaks: np.ndarray, fs: float, breaks: "Optional[np.ndarray]" = None,
        trace: "Optional[np.ndarray]" = None) -> dict:
    """What Analyze gives for these peaks with the default RR bounds. *trace*:
    the signal they were found on, where Analyze looks for missed beats."""
    from ecg.core.analysis import analyse_core, analyse_hrv_freq
    from ecg.core.models import MouseECG
    if len(peaks) < 4:          # fewer than 3 intervals: Analyze refuses them
        return {"n_peaks": int(len(peaks)), **dict.fromkeys(HRV_VALUES)}
    if trace is not None:
        from ecg.core.detection import missed_beat_breaks
        missed = missed_beat_breaks(peaks, trace, fs)
        if len(missed):
            breaks = missed if breaks is None else np.union1d(breaks, missed)
    kw = dict(rr_min_ms=MouseECG.RR_MIN_MS, rr_max_ms=MouseECG.HRV_RR_MAX_DEFAULT_MS,
              breaks=breaks)
    core = analyse_core(np.zeros(int(peaks[-1] + fs)), peaks, fs, **kw)
    freq = analyse_hrv_freq(peaks, fs, **kw)

    def get(df: Any, col: str) -> "Optional[float]":
        return _r(float(df[col].iloc[0]), 4) if col in df else None
    td = core["hrv_time"]
    return {"n_peaks": int(len(peaks)), "hr_bpm": _r(core["hr"]["mean"], 3),
            "sdnn_ms": get(td, "HRV_SDNN"), "rmssd_ms": get(td, "HRV_RMSSD"),
            "lf_ms2": get(freq, "HRV_LF"), "hf_ms2": get(freq, "HRV_HF"),
            "lf_hf": get(freq, "HRV_LFHF")}


HRV_LABELS = {
    "exact": "Série exacte (600 s, FC 500)",
    "missed_0.05%": "0,05 % de battements manqués",
    "missed_0.1%": "0,1 % de battements manqués",
    "missed_0.5%": "0,5 % de battements manqués",
    "missed_1%": "1 % de battements manqués",
    "missed_0.5%_corrected": "0,5 % manqués, correction automatique",
    "extra_0.5%": "0,5 % de faux pics",
    "extra_0.5%_corrected": "0,5 % de faux pics, correction automatique",
    "variable": "Forte variabilité, sans artefact",
    "variable_corrected": "Forte variabilité, correction automatique",
    "low_rmssd_500Hz": "RMSSD vrai 0,71 ms, R à 500 Hz",
    "low_rmssd_1000Hz": "RMSSD vrai 0,71 ms, R à 1 000 Hz",
    "low_rmssd_2000Hz": "RMSSD vrai 0,71 ms, R à 2 000 Hz",
    "low_rmssd_10000Hz": "RMSSD vrai 0,71 ms, R à 10 000 Hz",
    "breath_3Hz_at_500bpm": "RR modulé à 3 Hz, FC 500",
    "breath_3Hz_at_300bpm": "RR modulé à 3 Hz, FC 300",
    "breath_3Hz_at_240bpm": "RR modulé à 3 Hz, FC 240",
}


def hrv_cases() -> "dict[str, dict]":
    """HRV of beat series with known defects, on the trace of the real beats."""
    from ecg.core.detection import correct_rr_artifacts
    from ecg.core.models import MouseECG
    fs = 2000.0
    to_peaks = lambda t, f=fs: np.round(t * f).astype(np.int64)             # noqa: E731

    def corrected(p: np.ndarray, x: np.ndarray) -> dict:
        kept, rep = correct_rr_artifacts(p, fs, rr_max_ms=MouseECG.HRV_RR_MAX_DEFAULT_MS)
        br = np.asarray(rep["break_samples"], dtype=np.int64)
        return hrv(kept, fs, br if len(br) else None, x)

    out: "dict[str, dict]" = {}
    beats = beat_times(600.0, sd_ms=4.0, hf_ms=3.0, seed=0)
    p, x = to_peaks(beats), ecg(beats, fs, 600.0)
    out["exact"] = hrv(p, fs, trace=x)
    rng = np.random.default_rng(3)
    inner = np.arange(5, len(p) - 5)
    for pct in (0.05, 0.1, 0.5, 1):
        k = rng.choice(inner, max(1, int(round(pct / 100 * len(p)))), replace=False)
        out[f"missed_{pct:g}%"] = hrv(np.delete(p, k), fs, trace=x)
        if pct == 0.5:
            out["missed_0.5%_corrected"] = corrected(np.delete(p, k), x)
    k = rng.choice(inner, int(round(0.005 * len(p))), replace=False)
    extra = np.sort(np.concatenate([p, p[k] + int(0.045 * fs)]))
    out["extra_0.5%"] = hrv(extra, fs, trace=x)
    out["extra_0.5%_corrected"] = corrected(extra, x)
    beats = beat_times(600.0, sd_ms=12.0, hf_ms=10.0, seed=0)
    v, x = to_peaks(beats), ecg(beats, fs, 600.0)
    out["variable"] = hrv(v, fs, trace=x)
    out["variable_corrected"] = corrected(v, x)
    t = beat_times(600.0, sd_ms=0.5, seed=0)
    for f in (500.0, 1000.0, 2000.0, 10000.0):
        out[f"low_rmssd_{f:.0f}Hz"] = hrv(to_peaks(t, f), f)
    for bpm in (500, 300, 240):
        t = beat_times(600.0, rr_ms=60000.0 / bpm, sd_ms=0.0, hf_ms=3.0, seed=0)
        out[f"breath_3Hz_at_{bpm}bpm"] = hrv(to_peaks(t, 10000.0), 10000.0)
    return out


# ════════════════════════════════════════════════════════════
#  REAL RECORDINGS
# ════════════════════════════════════════════════════════════

def _load(path: Path, channel: str) -> "tuple[np.ndarray, float]":
    from ecg.io.loaders import load_mat_signal
    sig, used, _all, fs = load_mat_signal(str(path), channel)
    if channel and used != channel:
        raise ValueError(f"{path.name}: no channel {channel!r} (found {used!r})")
    if fs is None:
        raise ValueError(f"{path.name}: no sampling rate in the file")
    return np.asarray(sig, dtype=float), float(fs)


def read_beats(path: Path) -> np.ndarray:
    """The "time_s" column (seconds, sorted) of a .beats.csv file."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "time_s" not in rows[0]:
        raise ValueError(f"{path.name}: expected a column named time_s")
    t = np.sort(np.array([float(r["time_s"]) for r in rows]))
    if len(t) < 5:
        raise ValueError(f"{path.name}: at least 5 annotated beats are needed")
    return t


def annotated_pairs(folder: Path) -> "Iterator[tuple[Path, Path, str]]":
    """(recording, beats file, channel) of each annotated recording."""
    for beats in sorted(folder.glob("*.beats.csv")):
        stem = beats.name[:-len(".beats.csv")]
        rec = next((folder / (stem + e) for e in (".mat", ".smr") if (folder / (stem + e)).exists()),
                   None)
        if rec is None:
            print(f"{beats.name}: no {stem}.mat or {stem}.smr beside it", file=sys.stderr)
            continue
        ch = folder / (stem + ".channel.txt")
        yield rec, beats, ch.read_text(encoding="utf-8").strip() if ch.exists() else ""


def score_annotated(rec: Path, beats_csv: Path, channel: str, methods: "list[str]") -> "list[dict]":
    x, fs = _load(rec, channel)
    truth = read_beats(beats_csv)
    half = float(np.median(np.diff(truth))) / 2.0
    lo, hi = truth[0] - half, truth[-1] + half
    out = []
    for m in methods:
        t0 = time.perf_counter()
        det = detected_times(x, fs, m)
        sec = time.perf_counter() - t0
        det = det[(det >= lo) & (det <= hi)]
        grid = lambda t: np.round((np.asarray(t) - lo) * GRID_HZ).astype(np.int64)  # noqa: E731
        s, w = (score_peaks(grid(truth), grid(det), GRID_HZ, tol_ms=tol, edge_s=0.0)
                for tol in (TOL_MS, WIDE_TOL_MS))
        out.append({"recording": rec.stem, "method": m, "n_beats": s.n_ref, "missed": s.fn,
                    "extra": s.fp, "se": _r(100 * s.se, 2), "ppv": _r(100 * s.ppv, 2),
                    "f1": _r(100 * s.f1, 2), "f1_10ms": _r(100 * w.f1, 2),
                    "err_mean_ms": _r(w.err_mean_ms, 3), "err_p95_ms": _r(w.err_p95_abs_ms, 3),
                    "rmssd_true_ms": _r(rmssd_ms(truth), 3), "rmssd_ms": _r(rmssd_ms(det), 3),
                    "seconds_per_min": _r(sec / (len(x) / fs / 60.0), 3)})
    return out


def describe_recording(path: Path, channel: str, methods: "list[str]") -> "dict[str, dict]":
    """Current results on a recording without annotations: a snapshot to
    compare after a correction, not a score."""
    x, fs = _load(path, channel)
    out: "dict[str, dict]" = {}
    for filt in (False, True):
        for m in methods:
            p, trace = detect_on_trace(x, fs, dict(
                FilterParams().to_dict(), fs=int(fs), detection_method=m, no_filter=not filt))
            out[f"{SHORT_NAMES[m]}, Filtering {'ON' if filt else 'OFF'}"] = hrv(p, fs, trace=trace)
    return out


# ════════════════════════════════════════════════════════════
#  REFERENCE, REPORT, COMPARISON
# ════════════════════════════════════════════════════════════

def run_all(methods: "Optional[list[str]]" = None) -> dict:
    from tools.golden_snapshot import library_versions
    methods = methods or list(METHODS)
    model = synthetic_ml_model() if "ml" in methods else None
    for m in methods:           # first calls import and compile: not timed
        run_scenario(BY_NAME["fs_1000"], m, model, seeds=(0,))
    return {"versions": library_versions(),
            "settings": {"duration_s": DURATION_S, "seeds": list(SEEDS), "tol_ms": TOL_MS,
                         "wide_tol_ms": WIDE_TOL_MS},
            "detection": {sc.name: {m: run_scenario(sc, m, model) for m in methods}
                          for sc in SCENARIOS},
            "hrv": hrv_cases()}


# What counts as a change: below it, last digits of another CPU or library.
# One beat more or less always does (a single missed beat moves the HRV).
DETECTION_LIMITS = {"missed": 0, "extra": 0, "se": 0.5, "ppv": 0.5, "f1": 0.5, "f1_10ms": 0.5,
                    "err_mean_ms": 0.1, "err_p95_ms": 0.25}
HRV_REL_LIMIT = 0.01
RMSSD_REL_LIMIT = 0.05      # a beat more or less on 1500


def _moved(old: Any, new: Any, limit: float) -> bool:
    if old is None or new is None:
        return old is not new
    return abs(new - old) > limit


def differences(ref: dict, got: dict) -> "list[tuple[str, str, str, Any, Any]]":
    """(section, case, metric, before, after) of every result that moved.
    Only the cases present in *got* are compared; times never are."""
    out = []
    for sc, per_method in got["detection"].items():
        for m, new in per_method.items():
            old = ref["detection"].get(sc, {}).get(m)
            if old is None:
                out.append(("detection", f"{sc} / {m}", "case", None, "new"))
                continue
            case = f"{sc} / {m}"
            for key, lim in DETECTION_LIMITS.items():
                if _moved(old[key], new[key], lim):
                    out.append(("detection", case, key, old[key], new[key]))
            if _moved(old["rmssd_ms"], new["rmssd_ms"], RMSSD_REL_LIMIT * (old["rmssd_ms"] or 1)):
                out.append(("detection", case, "rmssd_ms", old["rmssd_ms"], new["rmssd_ms"]))
    for case, new in got["hrv"].items():
        old = ref["hrv"].get(case)
        if old is None:
            out.append(("hrv", case, "case", None, "new"))
            continue
        for key in new:
            if _moved(old[key], new[key], max(HRV_REL_LIMIT * abs(old[key] or 0), 0.005)):
                out.append(("hrv", case, key, old[key], new[key]))
    return out


def _fr(v: Any, nd: int = 1) -> str:
    return "—" if v is None else v if isinstance(v, str) else f"{v:.{nd}f}".replace(".", ",")


def comparison_markdown(ref: dict, got: dict) -> str:
    diff = differences(ref, got)
    if not diff:
        return "Aucun résultat n'a changé.\n"
    out = ["| Partie | Cas | Mesure | Avant | Après |", "| --- | --- | --- | --- | --- |"]
    for part, case, key, a, b in diff:
        out.append(f"| {part} | {case} | {key} | {_fr(a, 3)} | {_fr(b, 3)} |")
    return "\n".join(out) + "\n"


def report_markdown(res: dict) -> str:
    st, det = res["settings"], res["detection"]
    methods = list(next(iter(det.values())))
    head = "| Condition | " + " | ".join(SHORT_NAMES[m] for m in methods) + " |"
    rule = "| --- |" + " --- |" * len(methods)

    def table(cell) -> "list[str]":
        return [head, rule] + [
            f"| {BY_NAME[sc].label} | " + " | ".join(cell(det[sc][m]) for m in methods) + " |"
            for sc in det]
    out = [
        "# Référence de fiabilité (signaux synthétiques)", "",
        "Fichier écrit par `python -m tools.reliability_benchmark --update` : ne pas le modifier "
        "à la main. Il décrit l'app telle qu'elle est, défauts compris.", "",
        f"Chaque condition : {len(st['seeds'])} tracés de {st['duration_s']:.0f} s, réglages par "
        "défaut sauf mention. Un pic est juste s'il est à moins de "
        f"± {st['tol_ms']:.0f} ms du vrai R. Dans ces signaux l'onde J est 7,5 ms après le R : "
        "une onde J prise pour le R compte donc comme une erreur à ± 5 ms, mais pas à ± 10 ms.", "",
        "La colonne ML utilise un modèle entraîné ici sur d'autres signaux synthétiques. Elle ne "
        "dit rien d'un modèle entraîné sur de vrais enregistrements.", "",
        "## Détection : Se / PPV (%) à ± 5 ms", "",
        *table(lambda c: f"{_fr(c['se'])} / {_fr(c['ppv'])}"), "",
        "## F1 (%) à ± 5 ms, puis à ± 10 ms", "",
        *table(lambda c: f"{_fr(c['f1'])} ; {_fr(c['f1_10ms'])}"), "",
        "## Erreur temporelle (ms) : moyenne ; 95e centile de l'écart absolu", "",
        "Calculée sur les pics retrouvés à ± 10 ms.", "",
        *table(lambda c: f"{_fr(c['err_mean_ms'], 2)} ; {_fr(c['err_p95_ms'], 2)}"), "",
        "## RMSSD (ms) selon les pics détectés", "",
        "Moyenne des tracés ; entre parenthèses, le RMSSD des vrais battements.", "",
        *table(lambda c: f"{_fr(c['rmssd_ms'], 2)} ({_fr(c['rmssd_true_ms'], 2)})"), "",
        "## Temps de calcul (s par minute de tracé)", "",
        "Indicatif : il dépend de la machine et n'est vérifié par aucun test.", "",
        *table(lambda c: _fr(c["seconds_per_min"], 2)), "",
        "## VRC sur des battements connus", "",
        "| Cas | FC (bpm) | SDNN (ms) | RMSSD (ms) | LF (ms²) | HF (ms²) | LF/HF |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for case, v in res["hrv"].items():
        out.append(f"| {HRV_LABELS[case]} | {_fr(v['hr_bpm'])} | {_fr(v['sdnn_ms'], 2)} | "
                   f"{_fr(v['rmssd_ms'], 2)} | {_fr(v['lf_ms2'], 2)} | {_fr(v['hf_ms2'], 2)} | "
                   f"{_fr(v['lf_hf'], 2)} |")
    out += ["", "Versions : " + ", ".join(f"{k} {v}" for k, v in res["versions"].items()) + ".", ""]
    return "\n".join(out)


def main(argv: "Optional[list[str]]" = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--update", action="store_true", help="rewrite the reference and its report")
    ap.add_argument("--compare", action="store_true", help="what moved since the reference")
    ap.add_argument("--annotated", type=Path, metavar="FOLDER")
    ap.add_argument("--recording", type=Path, metavar="FILE")
    ap.add_argument("--channel", default="")
    args = ap.parse_args(argv)
    logging.disable(logging.WARNING)
    warnings.filterwarnings("ignore")
    # The person's own ML model is not used: tools/detection_benchmark.py
    # scores it, cross-validated.
    real = [m for m in METHODS if m != "ml"]
    if args.annotated:
        rows = [r for rec, b, ch in annotated_pairs(args.annotated)
                for r in score_annotated(rec, b, ch, real)]
        if not rows:
            print("No annotated recording found.", file=sys.stderr)
            return 1
        print("| " + " | ".join(rows[0]) + " |\n|" + " --- |" * len(rows[0]))
        for r in rows:
            print("| " + " | ".join("" if v is None else str(v) for v in r.values()) + " |")
        return 0
    if args.recording:
        print(json.dumps(describe_recording(args.recording, args.channel, real), indent=1))
        return 0
    res = run_all()
    if args.compare:
        print(comparison_markdown(json.loads(REFERENCE.read_text(encoding="utf-8")), res))
        return 0
    if args.update:
        REFERENCE.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n",
                             encoding="utf-8", newline="\n")
        REPORT.write_text(report_markdown(res), encoding="utf-8", newline="\n")
        print(f"Wrote {REFERENCE.relative_to(ROOT)} and {REPORT.relative_to(ROOT)}")
        return 0
    print(report_markdown(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
