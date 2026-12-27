# -*- coding: utf-8 -*-
"""
ecg.io.segment_export
---------------------
The exports of a Compare segments result, from one place: the metric table
(each segment, its Δ % against the segment it is compared with: the chosen
reference, the previous one pairwise, the first by default), the quality of each segment, the
per-block HR means, the RR series and the Poincaré pairs, as

* an Excel workbook (``write_xlsx``), or sheets added to the main workbook
  (``add_sheets``);
* a CSV of the metric table (``write_csv``) or tab-separated text for the
  clipboard (``comparison_tsv``);
* a GraphPad Prism file (``write_pzfx``: these tables and one Column table
  per metric, see ecg.io.prism_template), or tables for the main Prism file
  (``prism_tables``).

Nothing here may import from ecg.ui.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from ecg.core.metric_families import family_of
from ecg.io.safe_write import replacing

from ecg.core.segment_plan import (
    PAIRS, PAIRWISE, comparators_caption, comparators_reference, comparison_pairs,
    resolve_comparators, segment_quality, unique_tags,
)

# Prism XY tables are decimated past this many rows (as the main export does).
PRISM_MAX_ROWS = 20_000


@dataclass
class ComparisonResult:
    """One run of Compare segments, with what it was computed from."""
    segs: "list[dict]"                       # compute_segment_stats results
    metrics: "Sequence[tuple[str, str, str]]"  # (key, label, unit) rows of the table
    # compare_segments(segs[j], segs[k]) of each (j, k) of self.pairs, in order.
    cmps: "list[dict]" = field(default_factory=list)
    flags: "list[list[str]]" = field(default_factory=list)  # quality_flags
    template: str = ""
    subject: str = ""
    filepath: str = ""
    event: "Optional[tuple[float, float]]" = None
    artefact_margin_s: "Optional[float]" = None
    block_s: "Optional[float]" = None
    lf_band: "Optional[tuple[float, float]]" = None
    hf_band: "Optional[tuple[float, float]]" = None
    # What each segment is compared with (segment_plan.reference_comparators):
    # None = every segment against the first, as results kept before the
    # reference could be chosen.
    comparators: "Optional[list[Optional[int]]]" = None
    # Each segment's colour as chosen in the tab ("segK" a palette colour,
    # "#rrggbb" its own; compare_segments.segment_color_slots): None, by place.
    colors: "Optional[list[str]]" = None

    @property
    def tags(self) -> "list[str]":
        return unique_tags([s.get("label", "") for s in self.segs])

    @property
    def comps(self) -> "list[Optional[int]]":
        """The comparators, validated (the default when unset or stale)."""
        return resolve_comparators(self.comparators, len(self.segs))

    @property
    def pairs(self) -> "list[tuple[int, int]]":
        """(comparator, segment) index pairs, the order of cmps and Δ %."""
        return comparison_pairs(self.comps)

    @property
    def caption(self) -> str:
        """What the Δ % are against, in words."""
        return comparators_caption(self.comps, self.tags)


def _num(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return f


def delta_pct(ref: float, v: float) -> float:
    """(v − ref) / |ref| × 100; NaN when either is missing or ref is 0."""
    return (100.0 * (v - ref) / abs(ref)
            if np.isfinite(ref) and np.isfinite(v) and abs(ref) > 1e-9 else float("nan"))


def comparison_frame(res: ComparisonResult) -> "pd.DataFrame":
    """One row per metric: its label (with unit), the value of each segment
    (columns named by the segment labels) and the Δ % of each compared
    segment against its comparator ("Δ% Ref→Seg", res.pairs: against the
    first by default)."""
    tags = res.tags
    pairs = res.pairs
    dcols = [f"Δ% {tags[j]}→{tags[k]}" for j, k in pairs]
    rows = []
    for key, label, unit in res.metrics:
        row: "dict[str, Any]" = {"Metric": f"{label} ({unit})" if unit else label}
        vals = [_num(s.get(key)) for s in res.segs]
        for tag, v in zip(tags, vals):
            row[tag] = v
        for col, (j, k) in zip(dcols, pairs):
            row[col] = delta_pct(vals[j], vals[k])
        rows.append(row)
    cols = ["Metric", *tags, *dcols]
    return pd.DataFrame(rows, columns=cols)


# The main measures, whose Δ % get their own sheet and Prism tables
# (delta_frame): heart rate and RR, the HRV time and frequency domains, the
# Poincaré plot, the intervals and wave amplitudes, and when measured the
# breathing rate, the breath–HR coupling (score and swing) and the HF power
# at the breathing rate. Counts, durations, normalised units and the block
# rows stay in the full table; so do the place of the HR peak in the breath
# cycle (an angle: a % change of it means nothing) and the breathing peak
# over the bands beside it (already relative).
MAIN_DELTA_KEYS: "tuple[str, ...]" = (
    "hr_mean", "rr_mean", "sdnn", "rmssd", "pnn6", "lf", "hf", "lf_hf",
    "sd1", "sd2", "pr_median", "qrs_median",
    "p_amp", "r_amp", "s_amp", "j_amp", "t_amp", "br_rate",
    "rsa_plv", "rsa_plv_amp", "br_hf_ms2",
)
# Their labels in the comparison table (the titles of their Δ % tables,
# "Δ % SDNN", in Compare segments and the Group tab alike).
MAIN_DELTA_LABELS: "tuple[str, ...]" = (
    "Mean HR (60000/mean NN)", "Mean RR", "SDNN", "RMSSD", "pNN6", "LF power", "HF power",
    "LF/HF", "Poincaré SD1", "Poincaré SD2", "PR (median)", "QRS (median)",
    "P amplitude (median)", "R amplitude (median)", "S amplitude (median)",
    "J wave amplitude (median)", "T amplitude (median)", "Breathing rate (median)",
    "Breath–HR coupling", "HR swing coupled to the breath", "HF power at the breathing rate",
)
DELTA_TITLE = "Δ % (main metrics)"
DELTA_PREFIX = "Δ % "
# The Δ % of a main measure along every segment, the reference at 0 %
# (prism_template.course_tables): "Δ % SDNN · all segments".
COURSE_SUFFIX = " · all segments"


def main_metrics(res: ComparisonResult) -> "list[tuple[str, str, str]]":
    """The rows of res.metrics that are main measures (MAIN_DELTA_KEYS), in
    the table's order."""
    return [m for m in res.metrics if m[0] in MAIN_DELTA_KEYS]


def pair_names(res: ComparisonResult) -> "list[str]":
    """The name of each compared pair of res.pairs, "B vs A" (by label, with
    the tags when the labels repeat or are missing)."""
    from ecg.io.group_stats import pair_title
    tags = res.tags
    labels = [str(s.get("label") or "").strip() for s in res.segs]
    return [pair_title(tags[j], tags[k], labels[j], labels[k]) for j, k in res.pairs]


def delta_frame(res: ComparisonResult) -> "pd.DataFrame":
    """The Δ % of the main measures: one row per metric (its label, no unit:
    the values are percentages), one column per compared pair ("Post vs Pre":
    each segment against its comparator, res.pairs). Empty without a pair."""
    pairs = res.pairs
    cols = pair_names(res)
    rows = []
    for key, label, _unit in main_metrics(res):
        vals = [_num(s.get(key)) for s in res.segs]
        row: "dict[str, Any]" = {"Metric": label}
        for col, (j, k) in zip(cols, pairs):
            row[col] = delta_pct(vals[j], vals[k])
        rows.append(row)
    return pd.DataFrame(rows, columns=["Metric", *cols])


def quality_frame(res: ComparisonResult) -> "pd.DataFrame":
    """One row per segment: its window, beats and the quality checks."""
    flags = res.flags or [[] for _ in res.segs]
    rows = []
    for tag, s, f in zip(res.tags, res.segs, flags):
        q = segment_quality(s)
        rows.append({
            "Segment": tag, "Start (s)": _num(s.get("t_lo")), "End (s)": _num(s.get("t_hi")),
            "Duration (s)": _num(s.get("duration_s")), "Beats": s.get("n_beats"),
            "Valid RR (% of window)": round(q["valid_pct"], 1),
            "Excluded RR (%)": round(q["excluded_pct"], 1),
            "Poincaré pairs": q["n_pairs"], "Abrupt RR jumps": q["n_jumps"],
            "SD1 (ms)": _num(s.get("sd1")),
            "SD1 trimmed 2 % (ms)": round(q["sd1_robust"], 3) if np.isfinite(q["sd1_robust"]) else None,
            "QC": "; ".join(f) if f else "ok",
        })
    return pd.DataFrame(rows)


def blocks_frame(res: ComparisonResult) -> "pd.DataFrame":
    """One row per block of every segment (the block comparison's data)."""
    rows = []
    for tag, s in zip(res.tags, res.segs):
        blk = s.get("blocks") or {}
        for t0, n_rr, rr_m, hr_m in zip(blk.get("t_start", []), blk.get("n_rr", []),
                                        blk.get("rr_mean", []), blk.get("hr_mean", [])):
            rows.append({"Segment": tag, "Block start (s)": round(float(t0), 2),
                         "N RR": int(n_rr), "Mean RR (ms)": round(float(rr_m), 3),
                         "HR (bpm, 60000/mean NN)": round(float(hr_m), 2)})
    return pd.DataFrame(rows, columns=["Segment", "Block start (s)", "N RR",
                                       "Mean RR (ms)", "HR (bpm, 60000/mean NN)"])


def summary_rows(res: ComparisonResult, exported_at: str = "") -> "list[tuple[str, str]]":
    """What the comparison rests on and its block-mean summary, as (item,
    value) rows: subject, file, template / event (old results only), windows, bands, block
    length, what the Δ % are against, each compared pair's block-mean
    summary, and the descriptive caveat."""
    from ecg.core.analysis import segment_comparison_text
    tags = res.tags
    from ecg.core.analysis import delta_hr, hf_limit_text, lf_min_duration_s, rmssd_limit_text, short_window_text
    rows = [("Subject", res.subject or "—"),
            ("File", os.path.basename(res.filepath or "") or "—")]
    # The main measure first: the change of mean HR (60000 / mean NN).
    for j, k in res.pairs:
        d_bpm, d_pct = delta_hr(res.segs[j], res.segs[k])
        if np.isfinite(d_bpm):
            rows.append((f"Δ HR {tags[k]} vs {tags[j]}",
                         f"{d_bpm:+.1f} bpm ({d_pct:+.1f} %)  ·  "
                         f"{_num(res.segs[j].get('hr_mean')):.1f} → "
                         f"{_num(res.segs[k].get('hr_mean')):.1f} bpm"))
    # Template, event and artefact margin: only results made when the tab
    # still placed windows around an event carry them (the windows are now
    # always typed), so their rows appear only when set.
    if res.template:
        rows.append(("Template", res.template))
    if res.event is not None:
        rows.append(("Event (s)", f"{res.event[0]:g}–{res.event[1]:g}"))
        if res.artefact_margin_s is not None:
            rows.append(("Artefact margin (s)", f"{res.artefact_margin_s:g}"))
    for tag, s in zip(tags, res.segs):
        rows.append((f"Segment {tag} (s)", f"{_num(s.get('t_lo')):g}–{_num(s.get('t_hi')):g}"))
    ref = comparators_reference(res.comps)
    rows.append(("Reference", "previous segment (pairwise)" if ref == PAIRWISE else
                 "within pairs (2 vs 1, 4 vs 3, 6 vs 5)" if ref == PAIRS else
                 tags[ref] if isinstance(ref, int) and ref < len(tags) else
                 "per column" if tags else "—"))
    if len(tags) > 1:
        rows.append(("Δ %", res.caption))
    if res.lf_band:
        rows.append(("LF band (Hz)", f"{res.lf_band[0]:.2f}–{res.lf_band[1]:.2f}"))
        # LF needs 10 periods of its lower bound (values kept, only said).
        short = [f"{tag}: {_num(s.get('duration_s')):.0f}" for tag, s in zip(tags, res.segs)
                 if np.isfinite(_num(s.get("lf_hf")))
                 and short_window_text(None, res.lf_band, _num(s.get("duration_s")))]
        if short:
            rows.append((f"LF/HF uncertain, segment under {lf_min_duration_s(res.lf_band):.0f} s (s)",
                         "  ·  ".join(short)))
    if res.hf_band:
        rows.append(("HF band (Hz)", f"{res.hf_band[0]:.2f}–{res.hf_band[1]:.2f}"))
        # HF is only measurable up to half the heart rate of each segment.
        past = [f"{tag}: {_num(s.get('hr_mean')) / 120.0:.2f}" for tag, s in zip(tags, res.segs)
                if hf_limit_text(None, res.hf_band, _num(s.get("hr_mean")))]
        if past:
            rows.append(("HF measurable up to (Hz, half the heart rate)", "  ·  ".join(past)))
    # R placed to the sample raises a low RMSSD (values kept, only said).
    low = [f"{tag}: {_num(s.get('rmssd')):.2f}" for tag, s in zip(tags, res.segs)
           if s.get("fs_hz") and rmssd_limit_text(None, _num(s.get("rmssd")), s["fs_hz"])]
    if low:
        rows.append(("RMSSD limited by the sampling rate (ms)", "  ·  ".join(low)))
    if res.block_s:
        rows.append(("Block length (s)", f"{res.block_s:g}"))
    for (j, k), c in zip(res.pairs, res.cmps):
        rows.append((f"{tags[j]} vs {tags[k]}",
                     segment_comparison_text(c, tags[j], tags[k]).split("\n")[0]))
    if res.cmps:
        rows.append(("Note", str(res.cmps[0].get("note", ""))))
    n_flag = sum(1 for f in (res.flags or []) if f)
    rows.append(("Quality", f"{n_flag} segment(s) flagged — see the Quality sheet"
                 if n_flag else "every segment passed the checks"))
    if exported_at:
        rows.append(("Exported", exported_at))
    return rows


def comparison_tsv(res: ComparisonResult) -> str:
    """The metric table as tab-separated text (paste into Excel / Prism)."""
    df = comparison_frame(res)

    def cell(v: Any) -> str:
        if isinstance(v, float):
            return "" if not math.isfinite(v) else f"{v:.6g}"
        return str(v)
    lines = ["\t".join(df.columns)]
    lines += ["\t".join(cell(v) for v in row) for row in df.itertuples(index=False)]
    return "\n".join(lines)


def write_csv(res: ComparisonResult, path: str) -> None:
    # utf-8-sig: Excel opens a BOM-less UTF-8 CSV in the ANSI code page and
    # garbles the Δ, → and ² of the headers.
    comparison_frame(res).to_csv(path, index=False, float_format="%.6g", encoding="utf-8-sig")


# ── Excel ────────────────────────────────────────────────────────────────

def _rr_frame(s: dict) -> "pd.DataFrame":
    return pd.DataFrame({"Time (s)": np.asarray(s.get("t_rr", ()), dtype=float),
                         "RR (ms)": np.asarray(s.get("rr_ms", ()), dtype=float)})


def _poincare_frame(s: dict) -> "pd.DataFrame":
    return pd.DataFrame({"RR_n (ms)": np.asarray(s.get("pairs_x", ()), dtype=float),
                         "RR_n+1 (ms)": np.asarray(s.get("pairs_y", ()), dtype=float)})


def _sheet_name(base: str, used: "set[str]") -> str:
    """An Excel sheet name: ≤ 31 characters, none of []:*?/\\, unique."""
    name = "".join("_" if ch in '[]:*?/\\' else ch for ch in base)[:31] or "Sheet"
    stem, k = name, 2
    while name.lower() in used:
        suffix = f" ({k})"
        name = stem[:31 - len(suffix)] + suffix
        k += 1
    used.add(name.lower())
    return name


def _with_family(df: "pd.DataFrame") -> "pd.DataFrame":
    """The comparison with a Family column after Metric (Heart rate, HRV time
    domain...), for the Excel sheet only: the CSV, the clipboard and the
    Prism tables keep their layout."""
    if "Family" in df.columns:
        return df
    out = df.copy()
    out.insert(1, "Family", [family_of(m) for m in out["Metric"]])
    return out


def _sheets(res: ComparisonResult, exported_at: str,
            prefix: str = "") -> "list[tuple[str, pd.DataFrame]]":
    """(title, frame) of every sheet, the comparison first."""
    out = [(f"{prefix}Comparison", _with_family(comparison_frame(res)))]
    if res.pairs:
        out.append((f"{prefix}Δ %", delta_frame(res)))
    out += [(f"{prefix}Quality", quality_frame(res)),
           (f"{prefix}Summary", pd.DataFrame(summary_rows(res, exported_at),
                                             columns=["Item", "Value"])),
           (f"{prefix}Blocks", blocks_frame(res))]
    for tag, s in zip(res.tags, res.segs):
        out.append((f"{prefix}RR {tag}", _rr_frame(s)))
    for tag, s in zip(res.tags, res.segs):
        out.append((f"{prefix}Poincaré {tag}", _poincare_frame(s)))
    return out


def _format_sheet(ws: Any) -> None:
    from openpyxl.styles import Font
    ws.freeze_panes = "A2"
    for c in ws[1]:
        c.font = Font(bold=True)
    for col in ws.columns:
        width = max((len(str(c.value)) for c in col[:200] if c.value is not None), default=8)
        ws.column_dimensions[col[0].column_letter].width = min(width + 3, 70)


def write_xlsx(res: ComparisonResult, path: str, exported_at: str = "") -> None:
    """The whole comparison as a workbook: Comparison, Quality, Summary,
    Blocks, then the RR series and the Poincaré pairs of each segment."""
    used: "set[str]" = set()
    with replacing(path) as tmp, \
            pd.ExcelWriter(tmp, engine="openpyxl") as xw:
        for title, df in _sheets(res, exported_at):
            df.to_excel(xw, sheet_name=_sheet_name(title, used), index=False)
        for ws in xw.book.worksheets:
            _format_sheet(ws)


def add_sheets(wb: Any, res: ComparisonResult, exported_at: str = "") -> int:
    """Append the comparison's sheets, named "Seg …", to the openpyxl
    workbook *wb* (the main export). Returns the number of sheets added."""
    used = {ws.title.lower() for ws in wb.worksheets}
    n = 0
    for title, df in _sheets(res, exported_at, prefix="Seg "):
        ws = wb.create_sheet(_sheet_name(title, used))
        ws.append([str(c) for c in df.columns])
        for row in df.itertuples(index=False):
            ws.append([None if (isinstance(v, float) and not math.isfinite(v)) else
                       (v.item() if isinstance(v, np.generic) else v) for v in row])
        _format_sheet(ws)
        n += 1
    return n


# ── GraphPad Prism ───────────────────────────────────────────────────────

def _decimate(df: "pd.DataFrame", max_rows: int = PRISM_MAX_ROWS) -> "pd.DataFrame":
    if len(df) <= max_rows:
        return df
    step = int(math.ceil(len(df) / max_rows))
    return df.iloc[::step].reset_index(drop=True)


def prism_tables(res: ComparisonResult, prefix: str = ""
                 ) -> "list[tuple[str, pd.DataFrame, Any, bool]]":
    """(name, frame, x column or None, row titles) of the comparison's Prism
    tables:

    * Column "Comparison": one row per metric (row titles), one column per
      segment -- the values of this animal;
    * Column "Δ % (main metrics)": one row per main measure (row titles),
      one column per compared pair -- its Δ %;
    * Column "HR block means": one column per segment, a value per block --
      plot it as a scatter / box to see the within-recording spread;
    * XY "RR <segment>": time within the segment (s) vs RR (ms);
    * XY "Poincaré <segment>": RR_n vs RR_n+1 (ms).

    The x column is given by name for an XY table and 0 (none) for a
    Column table -- pzfx counts columns from 1."""
    tags = res.tags
    out: "list[tuple[str, pd.DataFrame, Any, bool]]" = []
    table = comparison_frame(res).set_index("Metric")[tags]
    out.append((f"{prefix}Comparison", table, 0, True))
    if res.pairs:
        out.append((f"{prefix}{DELTA_TITLE}", delta_frame(res).set_index("Metric"), 0, True))
    blocks = {}
    for tag, s in zip(tags, res.segs):
        blocks[tag] = pd.Series(np.asarray((s.get("blocks") or {}).get("hr_mean", []),
                                           dtype=float))
    if any(len(v) for v in blocks.values()):
        out.append((f"{prefix}HR block means (bpm)", pd.DataFrame(blocks), 0, False))
    for tag, s in zip(tags, res.segs):
        t = np.asarray(s.get("t_rr", ()), dtype=float)
        rr = np.asarray(s.get("rr_ms", ()), dtype=float)
        if len(t):
            df = pd.DataFrame({"Time in segment (s)": t - t[0], f"RR {tag} (ms)": rr})
            out.append((f"{prefix}RR {tag}", _decimate(df), "Time in segment (s)", False))
    for tag, s in zip(tags, res.segs):
        pf = _poincare_frame(s)
        if len(pf):
            pf.columns = ["RR_n (ms)", f"RR_n+1 {tag} (ms)"]
            out.append((f"{prefix}Poincaré {tag}", _decimate(pf), "RR_n (ms)", False))
    return out


def pzfx_notes(res: ComparisonResult, exported_at: str = "") -> "list[tuple[str, str]]":
    """The project notes of the comparison's Prism file: its summary rows,
    then the quality of each segment."""
    rows = summary_rows(res, exported_at)
    for _i, q in quality_frame(res).iterrows():
        rows.append((f"QC {q['Segment']}", str(q["QC"])))
    return rows


def write_pzfx(res: ComparisonResult, path: str, exported_at: str = "") -> int:
    """The comparison as a GraphPad Prism file: the comparison table, one
    Column table per metric (ecg.io.prism_template.result_tables: one column
    per segment, or one table per pair in Pairs mode), the HR block means,
    the RR series and the Poincaré pairs (``prism_tables``); its summary and
    quality in the project notes. Returns the tables written."""
    from ecg.io.prism_template import recording_tables, write_metric_pzfx
    return write_metric_pzfx(recording_tables(res), str(path),
                             notes=pzfx_notes(res, exported_at))
