# -*- coding: utf-8 -*-
"""
ecg.core.segment_plan
---------------------
Compare segments: windows placed relative to an event, saved as templates so
every animal of a group is cut the same way, and the quality checks of each
segment.

A template window is (label, ref, lo, hi): *ref* is "start" or "end" of the
event (an annotation, a stimulus) and lo / hi are offsets in seconds from it,
negative before. "Before / after, 5 min" is Before = start -300..0 and
After = end +30..+330: the 30 s after the stimulus, where the shock or the
movement corrupts the ECG, are left out.

Nothing here may import from ecg.ui.
"""
from __future__ import annotations

import bisect

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

TEMPLATES_PATH = Path.home() / ".ecg_segment_templates.json"
MAX_SEGMENTS = 6
REFS = ("start", "end")

# Quality thresholds of a segment (segment_quality / quality_flags).
QC_MIN_VALID_PCT = 80.0          # time covered by valid RR intervals, % of the window
QC_MIN_PAIRS = 200               # Poincaré pairs: SD1 / SD2 are unstable below
QC_DURATION_TOL = 0.02           # durations within 2 % of the segment each is compared with
QC_JUMP_FRAC = 0.20              # |RR_n+1 - RR_n| > 20 % of the median RR: an abrupt jump
QC_MAX_JUMP_PCT = 0.5            # more than 0.5 % of the pairs: missed / extra beats likely
QC_SD1_RATIO = 1.5               # SD1 > 1.5 x its trimmed value: driven by a few outlier pairs
QC_SD1_TRIM = 0.02               # trimmed SD1 leaves out the 2 % most extreme pairs
DEFAULT_ARTEFACT_MARGIN_S = 30.0


@dataclass(frozen=True)
class WindowSpec:
    label: str
    ref: str          # "start" | "end" of the event
    lo: float         # s from ref
    hi: float


@dataclass(frozen=True)
class StimRule:
    """Where the stimulus is in a recording: the *nth* (from 1) annotation
    labelled *name* (kind "annotation", label compared without case or
    surrounding spaces), or the *nth* train of the Spike2 marker channel
    *name* (kind "marker", marker_onsets)."""
    kind: str
    name: str
    nth: int = 1


STIM_KINDS = ("annotation", "marker")


@dataclass(frozen=True)
class SegmentTemplate:
    name: str
    windows: "tuple[WindowSpec, ...]"
    builtin: bool = False
    # A configuration may remember how its stim time was found (None: typed).
    stim: "Optional[StimRule]" = None


@dataclass(frozen=True)
class ResolvedWindow:
    label: str
    lo: float
    hi: float
    clamped: bool


def _w(label: str, ref: str, lo: float, hi: float) -> WindowSpec:
    return WindowSpec(label, ref, float(lo), float(hi))


BUILTIN_TEMPLATES: "tuple[SegmentTemplate, ...]" = (
    SegmentTemplate("Before / after, 5 min", (
        _w("Before", "start", -300, 0), _w("After", "end", 30, 330)), builtin=True),
    SegmentTemplate("Before / after, 10 min", (
        _w("Before", "start", -600, 0), _w("After", "end", 30, 630)), builtin=True),
    SegmentTemplate("Recovery: baseline, 0–5, 10–15, 25–30 min", (
        _w("Baseline", "start", -300, 0), _w("Post 0-5", "end", 30, 330),
        _w("Post 10-15", "end", 600, 900), _w("Post 25-30", "end", 1500, 1800)),
        builtin=True),
)


def resolve(template: SegmentTemplate, evt_start: float, evt_end: "Optional[float]",
            duration: float, window_s: "Optional[float]" = None) -> "list[ResolvedWindow]":
    """The windows of *template* in recording time, for an event at
    *evt_start* .. *evt_end* (a point event when *evt_end* is None), clamped
    to [0, *duration*].

    *window_s* gives every window that length instead of the template's,
    keeping the edge nearest the event: a window before it keeps its end
    (Before −300..0 → −60..0 for 60 s), a window after it keeps its start
    (After +30..+330 → +30..+90)."""
    evt_end = evt_start if evt_end is None else evt_end
    out = []
    for w in template.windows:
        t0 = evt_start if w.ref == "start" else evt_end
        lo, hi = t0 + w.lo, t0 + w.hi
        if window_s is not None and window_s > 0:
            if w.ref == "start" and w.hi <= 0:      # before the event: keep its end
                lo = hi - window_s
            else:                                   # during / after: keep its start
                hi = lo + window_s
        clo, chi = min(max(lo, 0.0), duration), min(max(hi, 0.0), duration)
        out.append(ResolvedWindow(w.label, clo, chi, (clo, chi) != (lo, hi)))
    return out


def template_from_windows(name: str, windows: "Iterable[tuple[str, float, float]]",
                          evt_start: float, evt_end: "Optional[float]") -> SegmentTemplate:
    """A template from windows in recording time: a window that starts at or
    after the event's end is placed from the end, any other from the start
    (so a stimulus of another length keeps the post windows after it)."""
    evt_end = evt_start if evt_end is None else evt_end
    specs = []
    for label, lo, hi in windows:
        ref = "end" if lo >= evt_end else "start"
        t0 = evt_end if ref == "end" else evt_start
        specs.append(_w(label, ref, round(lo - t0, 3), round(hi - t0, 3)))
    return SegmentTemplate(name.strip(), tuple(specs))


def _to_json(t: SegmentTemplate) -> dict:
    d: dict = {"name": t.name, "windows": [
        {"label": w.label, "ref": w.ref, "lo": w.lo, "hi": w.hi} for w in t.windows]}
    if t.stim is not None:
        d["stim"] = {"kind": t.stim.kind, "name": t.stim.name, "nth": t.stim.nth}
    return d


def _rule_from_json(d: Any) -> "Optional[StimRule]":
    """The stim rule of a saved configuration (None when absent or not
    readable: the configuration is still loaded, without it)."""
    if not isinstance(d, dict):
        return None
    try:
        rule = StimRule(str(d["kind"]), str(d["name"]).strip(), int(d.get("nth", 1)))
    except (KeyError, TypeError, ValueError):
        return None
    if rule.kind not in STIM_KINDS or not rule.name or rule.nth < 1:
        return None
    return rule


def _from_json(d: dict) -> "Optional[SegmentTemplate]":
    try:
        ws = tuple(_w(str(w["label"]), str(w["ref"]), float(w["lo"]), float(w["hi"]))
                   for w in d["windows"])
        name = str(d["name"]).strip()
    except (KeyError, TypeError, ValueError):
        return None
    if (not name or not ws or len(ws) > MAX_SEGMENTS
            or any(w.ref not in REFS or not (w.hi > w.lo) for w in ws)):
        return None
    return SegmentTemplate(name, ws, stim=_rule_from_json(d.get("stim")))


def load_templates(path: "Path | str" = TEMPLATES_PATH) -> "list[SegmentTemplate]":
    """The built-in templates, then the user's (an unreadable file or entry
    is skipped; a user template cannot take a built-in name)."""
    out = list(BUILTIN_TEMPLATES)
    names = {t.name for t in out}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    for d in data.get("templates", []) if isinstance(data, dict) else []:
        t = _from_json(d) if isinstance(d, dict) else None
        if t is not None and t.name not in names:
            out.append(t)
            names.add(t.name)
    return out


def save_template(template: SegmentTemplate,
                  path: "Path | str" = TEMPLATES_PATH) -> "list[SegmentTemplate]":
    """Add *template* to the user's templates (replacing one of the same
    name). Built-in names are refused. Returns load_templates()."""
    if template.name in {t.name for t in BUILTIN_TEMPLATES}:
        raise ValueError(f"'{template.name}' is a built-in template: choose another name")
    if _from_json(_to_json(template)) is None:
        raise ValueError("a template needs a name and 1 to "
                         f"{MAX_SEGMENTS} windows, each with end > start")
    user = [t for t in load_templates(path) if not t.builtin and t.name != template.name]
    user.append(template)
    Path(path).write_text(json.dumps({"templates": [_to_json(t) for t in user]},
                                     ensure_ascii=False, indent=1), encoding="utf-8")
    return load_templates(path)


def delete_template(name: str, path: "Path | str" = TEMPLATES_PATH) -> "list[SegmentTemplate]":
    user = [t for t in load_templates(path) if not t.builtin and t.name != name]
    Path(path).write_text(json.dumps({"templates": [_to_json(t) for t in user]},
                                     ensure_ascii=False, indent=1), encoding="utf-8")
    return load_templates(path)


# ── user configurations relative to the stimulus ─────────────────────────
# A configuration of the Compare segments tab is a user template whose
# windows are all placed from the stimulus time ("start" ref, offsets in s):
# saved once from the rows of one animal (stim at 1803 s), applied to
# another whose stimulus is elsewhere (rows at its stim + the offsets).

def user_templates(path: "Path | str" = TEMPLATES_PATH) -> "list[SegmentTemplate]":
    """The user's saved templates (configurations), built-ins left out."""
    return [t for t in load_templates(path) if not t.builtin]


def config_from_rows(name: str, rows: "Iterable[tuple[str, float, float]]",
                     stim: float, rule: "Optional[StimRule]" = None) -> SegmentTemplate:
    """A configuration from rows (label, from, to) in recording time, for a
    stimulus at *stim* s: every window an offset from it (lo - stim,
    hi - stim), in the order of the rows. *rule*: how the stim time was
    found (an annotation or a marker), kept so that another recording's
    stim time is found the same way (find_stim)."""
    specs = tuple(_w(str(label).strip(), "start", round(float(lo) - stim, 3),
                     round(float(hi) - stim, 3)) for label, lo, hi in rows)
    return SegmentTemplate(str(name).strip(), specs, stim=rule)


def apply_config(template: SegmentTemplate, stim: float,
                 duration: float) -> "list[ResolvedWindow]":
    """The windows of *template* at a stimulus at *stim* s, clamped to the
    recording [0, *duration*] (clamped=True for a window cut or outside)."""
    return resolve(template, float(stim), None, float(duration))


def default_stim(rows: "Iterable[tuple[str, Any, Any]]") -> "Optional[float]":
    """The start of the first row labelled Post... (the stimulus time a
    configuration is most likely saved against), None when there is none."""
    for label, lo, _hi in rows:
        if str(label).strip().lower().startswith("post"):
            try:
                v = float(lo)
            except (TypeError, ValueError):
                return None
            return v if math.isfinite(v) else None
    return None


def marker_onsets(times: "Sequence[float]", gap_s: float = 1.0
                  ) -> "list[tuple[float, int]]":
    """(onset, number of markers) of each train of *times*: markers closer
    than *gap_s* to the previous one belong to the same train (a 50 Hz
    stimulation train is one stimulus, at its first pulse)."""
    out: "list[tuple[float, int]]" = []
    last = None
    for t in sorted(float(x) for x in times):
        if last is not None and t - last < gap_s and out:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((t, 1))
        last = t
    return out


def marker_choices(markers: "dict[str, Sequence[float]]", max_n: int = 50,
                   gap_s: float = 1.0) -> "list[tuple[str, float]]":
    """The entries of the "Stim marker" picker: (text, time) grouped by
    channel, the first onsets of each (marker_onsets), *max_n* at most in
    all (shared between the channels that have markers)."""
    chans = [(name, marker_onsets(ts, gap_s)) for name, ts in (markers or {}).items()]
    chans = [(n, o) for n, o in chans if o]
    if not chans:
        return []
    per = max(1, max_n // len(chans))
    out = []
    for name, onsets in chans:
        for t, n in onsets[:per]:
            extra = f"  ×{n}" if n > 1 else ""    # a train of n pulses
            out.append((f"{name}  {t:.1f} s{extra}", t))
    return out[:max_n]


def _norm_label(text: Any) -> str:
    return " ".join(str(text or "").split()).casefold()


def annotation_onsets(annotations: "Iterable[dict]") -> "dict[str, list[tuple[str, float]]]":
    """The starts of the annotations, by label (compared without case or
    extra spaces): {key: [(label as written, t_start), ...]} in time order.
    An annotation without a label or a readable start is left out."""
    out: "dict[str, list[tuple[str, float]]]" = {}
    for a in annotations or ():
        try:
            t = float(a.get("t_start"))
        except (TypeError, ValueError, AttributeError):
            continue
        label = " ".join(str(a.get("label") or "").split())
        if not label or not math.isfinite(t):
            continue
        out.setdefault(_norm_label(label), []).append((label, t))
    for v in out.values():
        v.sort(key=lambda x: x[1])
    return out


def _ordinal(n: int) -> str:
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def describe_rule(rule: StimRule) -> str:
    """'the 1st “Stim” annotation', 'the 2nd train of marker DigMark'."""
    if rule.kind == "annotation":
        return f"the {_ordinal(rule.nth)} “{rule.name}” annotation"
    return f"the {_ordinal(rule.nth)} train of marker {rule.name}"


SAME_STIM_S = 0.5     # an annotation this close to a marker train's onset is that train


def _auto_label(label: str, channel: str) -> bool:
    """*label* is the one Annotations > Suggest from channels… gives a train
    of *channel*: the channel's name, alone or with "(n markers…)". One with
    a marker code (“Keyboard '1'”) is not: the channel's trains mix its
    codes, so that annotation names the stim better and is kept."""
    lb, ch = _norm_label(label), _norm_label(channel)
    return lb == ch or lb.startswith(ch + " (")


def stim_choices(annotations: "Iterable[dict]", markers: "dict[str, Sequence[float]]",
                 max_n: int = 50, gap_s: float = 1.0
                 ) -> "list[tuple[str, float, StimRule]]":
    """The entries of the "Stim from" picker: (text, time, rule), the
    annotations first (each occurrence of a label: “Stim #2  1803.0 s”),
    then the Spike2 marker trains (marker_choices); *max_n* at most.

    A stim is listed once: an annotation made from a marker train (its
    label the channel's, as Suggest from channels… writes it, and its start
    at the train's onset) is left out for that train, found by the marker
    channel in the next recording too; an annotation the user named
    otherwise (“Stim”) stays, and the train at its start is left out. A
    single marker at the onset of another channel's train is left out too."""
    chans = [(str(name), marker_onsets(ts, gap_s)) for name, ts in (markers or {}).items()]
    chans = [(n, o) for n, o in chans if o]
    dropped_trains: "set[tuple[str, int]]" = set()
    out: "list[tuple[str, float, StimRule]]" = []
    for occ in annotation_onsets(annotations).values():
        name = occ[0][0]
        for i, (_lb, t) in enumerate(occ, 1):
            same = [(ch, k) for ch, onsets in chans for k, (t0, _n) in enumerate(onsets, 1)
                    if abs(t0 - t) <= SAME_STIM_S]
            if any(_auto_label(name, ch) for ch, _k in same):
                continue                    # the marker entry stands for it
            dropped_trains.update(same)
            num = f" #{i}" if len(occ) > 1 else ""
            out.append((f"Annotation  {name}{num}  {t:.1f} s", t,
                        StimRule("annotation", name, i)))
    out.sort(key=lambda x: x[1])
    # A single marker of one channel (a key typed at the stim) at the onset
    # of another channel's train (the stim itself) is that stim: listed once,
    # as the train.
    trains = sorted((t2, other) for other, o2 in chans for t2, n2 in o2 if n2 > 1)
    train_t = [t2 for t2, _other in trains]
    for name, onsets in chans:
        for i, (t, n) in enumerate(onsets, 1):
            if n != 1:
                continue
            j = bisect.bisect_left(train_t, t - SAME_STIM_S)
            while j < len(trains) and train_t[j] <= t + SAME_STIM_S:
                if trains[j][1] != name:
                    dropped_trains.add((name, i))
                    break
                j += 1
    room = max_n - len(out)
    if chans and room > 0:
        per = max(1, room // len(chans))
        for name, onsets in chans:
            kept = [(i, t, n) for i, (t, n) in enumerate(onsets, 1)
                    if (name, i) not in dropped_trains]
            for i, t, n in kept[:per]:
                extra = f"  ×{n}" if n > 1 else ""
                out.append((f"{name}  {t:.1f} s{extra}", t, StimRule("marker", name, i)))
    return out[:max_n]


def find_stim(rule: StimRule, annotations: "Iterable[dict]",
              markers: "dict[str, Sequence[float]]", gap_s: float = 1.0
              ) -> "Optional[float]":
    """The stim time *rule* names in a recording (its annotations and
    markers), None when that annotation or marker train is not there."""
    if rule.kind == "annotation":
        occ = annotation_onsets(annotations).get(_norm_label(rule.name), [])
        return occ[rule.nth - 1][1] if 0 < rule.nth <= len(occ) else None
    if rule.kind == "marker":
        ts = (markers or {}).get(rule.name)
        if ts is None:      # the channel's name written differently
            ts = next((v for k, v in (markers or {}).items()
                       if _norm_label(k) == _norm_label(rule.name)), None)
        onsets = marker_onsets(ts or (), gap_s)
        return onsets[rule.nth - 1][0] if 0 < rule.nth <= len(onsets) else None
    return None


# ── quality of each segment ───────────────────────────────────────────────

def segment_quality(seg: dict) -> dict:
    """valid_pct: time covered by valid RR intervals, % of the window;
    n_pairs: Poincaré pairs; excluded_pct: RR intervals excluded, %;
    n_jumps: pairs whose two intervals differ by more than QC_JUMP_FRAC of
    the median RR (a missed or extra beat makes them, and they inflate SD1);
    sd1_robust: SD1 of the pairs less the QC_SD1_TRIM most extreme ones."""
    dur = float(seg.get("duration_s") or 0.0)
    rr = np.asarray(seg.get("rr_ms", ()), dtype=float)
    valid = float(100.0 * np.nansum(rr) / 1000.0 / dur) if dur > 0 else 0.0
    x = np.asarray(seg.get("pairs_x", ()), dtype=float)
    y = np.asarray(seg.get("pairs_y", ()), dtype=float)
    n_jumps, sd1_robust = 0, float("nan")
    if len(x) and len(x) == len(y):
        med = float(np.median(np.r_[x, y]))
        n_jumps = int(np.sum(np.abs(y - x) > QC_JUMP_FRAC * med))
        d = y - x
        # SD1 = SD(d) / sqrt 2. Trimmed of its 2 % most extreme pairs it moves
        # little on clean data (about 10 %, for a normal cloud), a lot when a
        # few missed or extra beats make it. (A MAD-based value would sit on
        # the 1 ms sampling grid.)
        dev = np.abs(d - np.median(d))
        keep = dev <= np.quantile(dev, 1.0 - QC_SD1_TRIM)
        sd1_robust = float(np.std(d[keep], ddof=1) / np.sqrt(2)) if keep.sum() > 2 else float("nan")
    return {"valid_pct": min(valid, 100.0),
            "n_pairs": int(len(x)), "n_jumps": n_jumps, "sd1_robust": sd1_robust,
            "excluded_pct": float(seg.get("excluded_pct", 0.0) or 0.0)}


# ── What each segment is compared with ───────────────────────────────────
# A comparison is described by its *comparators*: comparators[k] is the index
# of the segment that segment k is compared with (its Δ % and block-mean
# comparison), None for the reference, which has neither. None as a whole
# means every segment against the first, the behaviour before the reference
# could be chosen (and what old results hold).

PAIRWISE = "previous"           # reference_comparators: each against the one before
PAIRS = "pairs"                 # reference_comparators: 2 vs 1, 4 vs 3, 6 vs 5


def reference_comparators(n: int, reference: "int | str" = 0) -> "list[Optional[int]]":
    """The comparators of *n* segments: all against segment *reference*
    (an index; out of range falls back to the first), or each against the
    one before it when *reference* is PAIRWISE (S2 vs S1, S3 vs S2...), or
    within consecutive pairs when *reference* is PAIRS (S2 vs S1, S4 vs S3,
    S6 vs S5: before / after protocols entered Pre, Post, Pre, Post...; an
    odd last segment is left alone)."""
    if n <= 0:
        return []
    if reference == PAIRWISE:
        return [None] + list(range(n - 1))
    if reference == PAIRS:
        return [k - 1 if k % 2 else None for k in range(n)]
    r = int(reference) if isinstance(reference, int) and 0 <= reference < n else 0
    return [None if k == r else r for k in range(n)]


def resolve_comparators(comparators: "Optional[Sequence[Optional[int]]]",
                        n: int) -> "list[Optional[int]]":
    """*comparators* checked against *n* segments: the default (all against
    the first) when None or not one valid entry per segment, so a stale or
    hand-made list can never index out of range or compare a segment with
    itself."""
    if comparators is None or len(comparators) != n or not any(c is None for c in comparators):
        return reference_comparators(n)
    if any(c is not None and not (0 <= int(c) < n and int(c) != k)
           for k, c in enumerate(comparators)):
        return reference_comparators(n)
    return [None if c is None else int(c) for c in comparators]


def comparison_pairs(comparators: "Sequence[Optional[int]]") -> "list[tuple[int, int]]":
    """(comparator, segment) of every compared segment, in segment order: the
    order of the block-mean comparisons and of the Δ % columns."""
    return [(int(c), k) for k, c in enumerate(comparators) if c is not None]


def comparators_reference(comparators: "Sequence[Optional[int]]") -> "Optional[int | str]":
    """What *comparators* compare against: the index every compared segment
    shares, PAIRWISE when each is compared with the one before, PAIRS within
    consecutive pairs (where the readings agree, e.g. two segments, the index
    wins, then PAIRWISE), None for any other pattern."""
    pairs = comparison_pairs(comparators)
    if not pairs:
        return 0 if comparators else None
    refs = {j for j, _k in pairs}
    if len(refs) == 1:
        return next(iter(refs))
    comps = list(comparators)
    if comps == reference_comparators(len(comps), PAIRWISE):
        return PAIRWISE
    if comps == reference_comparators(len(comps), PAIRS):
        return PAIRS
    return None


def comparators_caption(comparators: "Sequence[Optional[int]]",
                        labels: "Sequence[str]") -> str:
    """One line saying what the Δ % are against, e.g. "Δ % against Post Stim
    1min" or "Δ % against the previous segment"."""
    ref = comparators_reference(comparators)
    if ref == PAIRWISE:
        return "Δ % against the previous segment (pairwise)"
    if ref == PAIRS:
        within = "  ·  ".join(f"{labels[k]} vs {labels[j]}"
                              for j, k in comparison_pairs(comparators)
                              if j < len(labels) and k < len(labels))
        return f"Δ % within pairs: {within}"
    if isinstance(ref, int) and 0 <= ref < len(labels):
        return f"Δ % against {labels[ref]}"
    return "Δ % against the segment named in each column"


def quality_flags(segs: "Sequence[dict]", event: "Optional[tuple[float, float]]" = None,
                  margin_s: float = DEFAULT_ARTEFACT_MARGIN_S,
                  comparators: "Optional[Sequence[Optional[int]]]" = None
                  ) -> "list[list[str]]":
    """Per segment, what makes it doubtful: an error, little valid RR, few
    Poincaré pairs, abrupt RR jumps (missed / extra beats), a duration other
    than that of the segment it is compared with (*comparators*, default the
    first: the reference, or the previous one pairwise), or an overlap with
    the event and the *margin_s* after it (stimulus artefact)."""
    comp = resolve_comparators(comparators, len(segs))
    out = []
    for i, s in enumerate(segs):
        flags: "list[str]" = []
        if s.get("error"):
            flags.append(str(s["error"]))
        q = segment_quality(s)
        if q["valid_pct"] < QC_MIN_VALID_PCT:
            flags.append(f"valid RR cover {q['valid_pct']:.0f} % of the window "
                         f"(< {QC_MIN_VALID_PCT:.0f} %)")
        if q["n_pairs"] < QC_MIN_PAIRS:
            flags.append(f"{q['n_pairs']} Poincaré pairs (< {QC_MIN_PAIRS})")
        if q["n_pairs"] and q["n_jumps"] > QC_MAX_JUMP_PCT / 100.0 * q["n_pairs"]:
            flags.append(f"{q['n_jumps']} abrupt RR jumps (> {QC_JUMP_FRAC:.0%} of the median): "
                         "check the peaks, they inflate SD1")
        sd1 = float(s.get("sd1", math.nan))
        rob = q["sd1_robust"]
        if np.isfinite(sd1) and np.isfinite(rob) and rob > 0 and sd1 > QC_SD1_RATIO * rob:
            flags.append(f"SD1 {sd1:.2f} ms is {sd1 / rob:.1f}× its value without the "
                         f"{QC_SD1_TRIM:.0%} most extreme pairs ({rob:.2f} ms): a few outlier "
                         "pairs drive it (check the peaks)")
        dur = float(s.get("duration_s") or 0.0)
        j = comp[i]
        ref_dur = float(segs[j].get("duration_s") or 0.0) if j is not None else 0.0
        if ref_dur > 0 and abs(dur - ref_dur) > QC_DURATION_TOL * ref_dur:
            # Unequal durations bias SDNN, LF and HF of the Δ % against it.
            other = str(segs[j].get("label") or "").strip()
            if not other:
                other = f"segment {j + 1}"
            elif sum(str(t.get("label") or "").strip() == other for t in segs) > 1:
                other = f"{other} (segment {j + 1})"    # two share the label
            flags.append(f"lasts {dur:.0f} s, not {ref_dur:.0f} s like {other} "
                         "(its comparison)")
        if event is not None:
            a, b = event[0], event[1] + max(0.0, margin_s)
            lo, hi = float(s.get("t_lo", math.nan)), float(s.get("t_hi", math.nan))
            if lo < b and hi > a:
                flags.append(f"overlaps the event or the {margin_s:g} s after it (artefact)")
        out.append(flags)
    return out


def unique_tags(labels: "Sequence[str]") -> "list[str]":
    """Column tags of the segments: their labels, or A, B, C... when two are
    the same, one is empty, or one is a column name of the exports ("Metric",
    "Item", "Value", "Segment", or starting "Δ%")."""
    labels = [str(lbl).strip() for lbl in labels]
    reserved = {"metric", "item", "value", "segment", "subject", "file", "template"}
    if (all(labels) and len(set(labels)) == len(labels)
            and not any(lbl.lower() in reserved or lbl.startswith("Δ%") for lbl in labels)):
        return labels
    return [chr(ord("A") + i) for i in range(len(labels))]
