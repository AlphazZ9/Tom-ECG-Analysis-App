# -*- coding: utf-8 -*-
"""
ecg.io.group_conditions
-----------------------
The Group tab's analyses *by condition*: one animal recorded several times,
once per condition (two drugs, two days, before / after a treatment), the
condition of each recording typed in the Animals sheet (column
``condition``). The unit stays the animal: the recordings of one subject
are paired across the conditions, never counted as separate animals.

* Whole recording: each metric compared between the conditions, paired by
  animal (Wilcoxon signed-rank and paired t for two conditions; Friedman
  and the one-way repeated-measures ANOVA, then Wilcoxon post-hoc pairs
  with Holm, for more).
* Pre/Post segments (one pair, or every segment against a reference):
  within each condition, as without conditions (Friedman / RM ANOVA over
  the segments, each segment vs the reference); between the conditions,
  the change of each segment from the reference, paired by animal; and the
  two-way repeated-measures ANOVA condition × segment (both within the
  animal, Greenhouse-Geisser).

Nothing here may import from ecg.ui.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ecg.core.metric_families import is_descriptive
from ecg.io.group_compare import (
    AN_SEGMENTS, AN_WHOLE, ALL_LABEL, DESCRIPTIVE, PAIRS_ALL, PAIRS_ONE, PAIRS_REF,
    GroupResult, _decimals, _display, _grouped_table, _holm_column, _num, _paired_table,
    check_rows,
    cohen_dz, describe, fmt_mean, fmt_p, friedman_p, metric_names, pct_change, pct_name,
    pct_table_title,
    segment_tags, whole_metrics, within_test,
)
from ecg.io.group_data import SHEET_SEGMENTS, SHEET_WHOLE
from ecg.io.group_stats import DEFAULT_METRICS, holm, smallest_wilcoxon_p, subject_text

BY_CONDITION = "Condition"


# ── which recording is which condition ─────────────────────────────────

def condition_map(animals: "pd.DataFrame"
                  ) -> "tuple[dict[tuple[str, str], tuple[str, str]], list[str], list[str]]":
    """({(subject, file): (subject, condition)} of the recordings used, the
    conditions in order, notes). A recording unticked, without a condition,
    or that shares its subject and condition with another one (which one to
    pair?) is left out, with a note; so is a subject in one condition only
    (nothing to pair it with). The conditions are in the order the table
    first lists them."""
    notes: "list[str]" = []
    unticked, no_cond = [], []
    seen: "dict[tuple[str, str], list[str]]" = {}
    for _, r in animals.iterrows():
        subject, file = str(r["subject"]), str(r["file"])
        if not bool(r.get("use", True)):
            unticked.append(f"{subject} ({file})")
            continue
        cond = subject_text(r.get("condition", ""))
        if not cond:
            no_cond.append(f"{subject} ({file})")
            continue
        seen.setdefault((subject, cond), []).append(file)
    if unticked:
        notes.append(f"Unticked in Animals, left out: {', '.join(unticked)}")
    if no_cond:
        notes.append(f"No condition, left out: {', '.join(no_cond)}")
    twice = {k: v for k, v in seen.items() if len(v) > 1}
    if twice:
        notes.append("One subject, one condition, several recordings, left out (give each "
                     "its own condition, or untick one): "
                     + "; ".join(f"{s} {c} ({', '.join(fs)})" for (s, c), fs in twice.items()))
    keep = {k: v[0] for k, v in seen.items() if len(v) == 1}
    conds_of: "dict[str, list[str]]" = {}
    for (s, c) in keep:
        conds_of.setdefault(s, []).append(c)
    alone = [f"{s} ({cs[0]})" for s, cs in conds_of.items() if len(cs) < 2]
    if alone:
        notes.append(f"In one condition only, so not paired, left out: {', '.join(alone)}")
    out = {(s, f): (s, c) for (s, c), f in keep.items() if len(conds_of[s]) >= 2}
    order = list(dict.fromkeys(c for _s, c in out.values()))
    return out, order, notes


def guess_conditions(animals: "pd.DataFrame") -> "dict[tuple[str, str], str]":
    """A condition for each recording of a subject recorded several times,
    from its file name: the words of the name that the subject's other files
    do not all have ('15 - STIM OPTO DMX.smr' and '15 - STIM OPTO NA.smr':
    DMX and NA). Only recordings without a condition; none when the names
    do not tell the files apart."""
    files: "dict[str, list[tuple[str, str]]]" = {}
    for _, r in animals.iterrows():
        files.setdefault(str(r["subject"]), []).append((str(r["file"]),
                                                       subject_text(r.get("condition", ""))))
    out: "dict[tuple[str, str], str]" = {}
    for subject, items in files.items():
        if len(items) < 2:
            continue
        words = {f: [w for w in re.split(r"[\s_\-.,;()]+", re.sub(r"\.[A-Za-z0-9]+$", "", f))
                     if w] for f, _c in items}
        common = set.intersection(*[{w.casefold() for w in ws} for ws in words.values()])
        guesses = {f: " ".join(w for w in ws if w.casefold() not in common)
                   for f, ws in words.items()}
        if any(not g for g in guesses.values()) or \
                len({g.casefold() for g in guesses.values()}) < len(guesses):
            continue
        for f, cond in items:
            if not cond:
                out[(subject, f)] = guesses[f]
    return out


# ── statistics ───────────────────────────────────────────────────────────

def _helmert(k: int) -> np.ndarray:
    """Orthonormal contrasts (k − 1 rows) orthogonal to the mean."""
    c = np.zeros((k - 1, k))
    for i in range(1, k):
        c[i - 1, :i] = 1.0
        c[i - 1, i] = -i
        c[i - 1] /= np.linalg.norm(c[i - 1])
    return c


def rm_anova_within(y: "np.ndarray", names: "tuple[str, str]" = ("A", "B")) -> "pd.DataFrame":
    """Two-way repeated-measures ANOVA, both factors within the animal: *y*
    is animals × levels of A × levels of B, no missing value (a single
    level of B: the one-way RM ANOVA of A). One row per effect (A, B,
    A × B; none for a factor with one level): Source, df1, df2, F, p,
    epsilon (Greenhouse-Geisser) and p GG. Each effect is tested on its
    orthonormal contrasts, the univariate RM ANOVA."""
    from scipy import stats
    y = np.asarray(y, dtype=float)
    cols = ["Source", "df1", "df2", "F", "p", "epsilon", "p GG"]
    if y.ndim != 3 or y.shape[0] < 2:
        return pd.DataFrame(columns=cols)
    n, a, b = y.shape
    flat = y.reshape(n, a * b)
    effects = []
    if a > 1:
        effects.append((names[0], np.kron(_helmert(a), np.ones((1, b)) / math.sqrt(b))))
    if b > 1:
        effects.append((names[1], np.kron(np.ones((1, a)) / math.sqrt(a), _helmert(b))))
    if a > 1 and b > 1:
        effects.append((f"{names[0]} × {names[1]}", np.kron(_helmert(a), _helmert(b))))
    rows = []
    for name, c in effects:
        z = flat @ c.T
        q = z.shape[1]
        zbar = z.mean(axis=0)
        ss_eff = n * float(np.sum(zbar ** 2))
        ss_err = float(np.sum((z - zbar) ** 2))
        df1, df2 = q, q * (n - 1)
        if not ss_err > 0:
            rows.append({"Source": name, "df1": df1, "df2": df2, "F": math.nan,
                         "p": math.nan, "epsilon": math.nan, "p GG": math.nan})
            continue
        f = (ss_eff / df1) / (ss_err / df2)
        p = float(stats.f.sf(f, df1, df2))
        eps = 1.0
        if q > 1:
            s = np.cov(z, rowvar=False, ddof=1)
            tr, tr2 = float(np.trace(s)), float(np.trace(s @ s))
            eps = max(1.0 / q, min(1.0, tr * tr / (q * tr2))) if tr2 > 0 else math.nan
        p_gg = float(stats.f.sf(f, eps * df1, eps * df2)) if math.isfinite(eps) else math.nan
        rows.append({"Source": name, "df1": df1, "df2": df2, "F": f, "p": p,
                     "epsilon": eps, "p GG": p_gg})
    return pd.DataFrame(rows, columns=cols)


def paired_conditions_test(by_cond: "Mapping[str, Mapping[str, float]]",
                           order: "Sequence[str]") -> "dict[str, Any]":
    """The conditions compared, paired by animal: *by_cond* is
    {condition: {subject: value}}. Two conditions: Wilcoxon signed-rank
    (and the paired t, dz) on the animals with both. More: Friedman and the
    one-way RM ANOVA on the animals with every condition, and each pair of
    conditions (Wilcoxon, Holm over the pairs)."""
    out: "dict[str, Any]" = {"test": "", "p": math.nan, "param test": "", "p param": math.nan,
                             "n": 0, "dz": math.nan, "post-hoc": []}
    if len(order) < 2:
        return out
    if len(order) == 2:
        c1, c2 = order
        both = [s for s in by_cond.get(c1, {}) if s in by_cond.get(c2, {})]
        x = [by_cond[c1][s] for s in both]
        y = [by_cond[c2][s] for s in both]
        w = within_test(x, y)
        out.update({"test": "paired Wilcoxon", "p": w["p"], "param test": "paired t",
                    "p param": w["p t"], "n": w["n"],
                    "dz": cohen_dz([b - a for a, b in zip(x, y)])})
        return out
    every = [s for s in by_cond.get(order[0], {})
             if all(s in by_cond.get(c, {}) for c in order)]
    y = np.array([[by_cond[c][s] for c in order] for s in every], dtype=float)
    y = y.reshape(len(every), len(order))
    out["test"], out["p"], out["n"] = "Friedman", friedman_p(y), len(every)
    an = rm_anova_within(y[:, :, None], ("Condition", ""))
    if len(an):
        out["param test"], out["p param"] = "RM ANOVA (GG)", float(an["p GG"].iloc[0])
    ph = []
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            a_, b_ = order[i], order[j]
            both = [s for s in by_cond.get(a_, {}) if s in by_cond.get(b_, {})]
            w = within_test([by_cond[a_][s] for s in both], [by_cond[b_][s] for s in both])
            ph.append({"pair": f"{b_} vs {a_}", "p": w["p"], "n": w["n"]})
    for r, q in zip(ph, holm([r["p"] for r in ph])):
        r["p Holm"] = q
    out["post-hoc"] = ph
    return out


def _test_text(t: "Mapping[str, Any]") -> str:
    text = f"{fmt_p(t['p'])} ({t['test']})" if t["test"] else "—"
    dz = t.get("dz", math.nan)
    if isinstance(dz, float) and math.isfinite(dz):
        text += f" · dz = {dz:.2f}"
    return text


def _posthoc_rows(ph: "Sequence[Mapping]", order: "Sequence[str]", metric: str,
                  indent: str = "    ") -> "list[dict]":
    out = []
    for r in ph:
        d = {"Test": f"{indent}post-hoc {r['pair']}", "_metric": metric,
             "p": f"{fmt_p(r['p'])} (paired Wilcoxon)", "p Holm": fmt_p(r["p Holm"]),
             "_p": r["p Holm"]}
        for c in order:
            d[c] = ""
        out.append(d)
    return out


def _small_n(ns: "Sequence[int]") -> "Optional[str]":
    ns = [n for n in ns if n > 0]
    if ns and min(ns) <= 5:
        n = min(ns)
        return (f"n = {n} animals: the smallest Wilcoxon p is {smallest_wilcoxon_p(n):.3g}; "
                "see also the paired t (Statistics… workbook)")
    return None


def _pick(available: "Sequence[str]", metrics: "Any", default_n: "Optional[int]" = None
          ) -> "list[str]":
    if metrics is None:
        return [m for m in DEFAULT_METRICS if m in available] or list(available[:default_n])
    if metrics == "all":
        return list(available)
    return [m for m in metrics if m in available]


def _need(cmap: "Mapping", notes: "Sequence[str]") -> None:
    if not cmap:
        raise ValueError("No animal recorded in two conditions: type each recording's "
                         "Condition in Animals (or Conditions from file names), one per "
                         "recording of the same subject."
                         + (" " + " ".join(notes) if notes else ""))


# ── Whole recording ──────────────────────────────────────────────────────

def analyse_whole_by_condition(sheets: "Mapping[str, pd.DataFrame]", animals: "pd.DataFrame",
                               metrics: "Optional[Sequence[str]]" = None) -> GroupResult:
    """Each whole-recording metric compared between the conditions, paired
    by animal."""
    df = sheets.get(SHEET_WHOLE)
    if df is None or df.empty:
        raise ValueError("The group table has no whole-recording metrics "
                         "(Group tab → Add open recording, after Analyze).")
    cmap, order, notes = condition_map(animals)
    _need(cmap, notes)
    names_m = _pick(whole_metrics(sheets), metrics, 8)
    rows, disp, prism = [], [], []
    per_animal: "dict[str, dict]" = {}
    fig_values: "dict[str, dict]" = {}
    ns: "list[int]" = []
    for m in names_m:
        by_c: "dict[str, dict[str, float]]" = {c: {} for c in order}
        for _, r in df.iterrows():
            key = (str(r["subject"]), str(r["file"]))
            v = _num(r.get(m))
            if key in cmap and math.isfinite(v):
                s, c = cmap[key]
                by_c[c][s] = float(v)
                per_animal.setdefault(s, {"subject": s})[f"{m} {c}"] = float(v)
        desc = is_descriptive(m)
        row: "dict[str, Any]" = {"Metric": m, "Tested": not desc}
        for c in order:
            mm, sem, n = describe(list(by_c[c].values()))
            row[f"{c} mean"], row[f"{c} SEM"], row[f"{c} n"] = mm, sem, n
        t = paired_conditions_test(by_c, order)
        row["test"], row["n paired"] = t["test"], t["n"]
        row["p"] = math.nan if desc else t["p"]
        row["param test"], row["p param"] = t["param test"], (math.nan if desc else t["p param"])
        row["dz"] = t["dz"]
        row["_ph"] = [] if desc else t["post-hoc"]
        if not desc:
            ns.append(t["n"])
        rows.append(row)
        subjects = sorted({s for c in order for s in by_c[c]}, key=str)
        prism.append(_paired_table(f"{m} · by condition", subjects,
                                   {c: [by_c[c].get(s, math.nan) for s in subjects]
                                    for c in order}))
        fig_values[m] = {(s, ""): [by_c[c].get(s, math.nan) for c in order] for s in subjects}
    stats = pd.DataFrame(rows)
    _holm_column(stats, "p", "p (Holm)")
    one = ["All animals"]
    for _, r in stats.iterrows():
        m = str(r["Metric"])
        dec = _decimals([r[f"{c} mean"] for c in order])
        d = {"Test": m, "_metric": m}
        for c in order:
            d[c] = fmt_mean(r[f"{c} mean"], r[f"{c} SEM"], int(r[f"{c} n"]), dec)
        if not bool(r["Tested"]):
            d["p"], d["p Holm"], d["_p"] = DESCRIPTIVE, "", math.nan
        else:
            d["p"] = _test_text({"p": r["p"], "test": r["test"], "dz": r["dz"]})
            d["p Holm"], d["_p"] = fmt_p(r["p (Holm)"]), r["p (Holm)"]
        disp.append(d)
        disp.extend(_posthoc_rows(r["_ph"], order, m))
    stats = stats.drop(columns=["_ph"])
    note = _small_n(ns)
    if note:
        notes.append(note)
    notes.append("By condition: the recordings of one animal are paired across the "
                 "conditions (the unit is the animal); Holm over the metrics")
    res = GroupResult(analysis=AN_WHOLE, by=BY_CONDITION, groups=list(order),
                      display=_display(disp, list(order)), stats=stats,
                      per_animal=pd.DataFrame(list(per_animal.values())), notes=notes,
                      prism=prism)
    res.figure = {"kind": "segments", "values": fig_values, "tags": list(order),
                  "gmap": {(s, ""): one[0] for v in fig_values.values() for (s, _f) in v},
                  "groups": one, "ref": "", "pct": False, "pct_metrics": [],
                  "metric": names_m[0] if names_m else ""}
    res.settings = [("Analysis", AN_WHOLE), ("By", BY_CONDITION),
                    ("Conditions", ", ".join(order))]
    return res


# ── Pre/Post segments ────────────────────────────────────────────────────

def analyse_segments_by_condition(sheets: "Mapping[str, pd.DataFrame]",
                                  animals: "pd.DataFrame", a: str, b: str = "",
                                  metrics: "Optional[Sequence[str]]" = None,
                                  pairs: str = PAIRS_ONE, leave_out: bool = True,
                                  pct: bool = False) -> GroupResult:
    """The segments by condition, paired by animal. *pairs* PAIRS_ONE: *b*
    against *a*; PAIRS_REF: every segment against *a*, the reference. Within
    each condition: Friedman / RM ANOVA over the segments (three or more)
    and each segment vs the reference (Wilcoxon, Holm over the
    comparisons). Between the conditions: each segment's change from the
    reference (Δ, or Δ % with *pct*), paired by animal (Holm over the
    metrics), and the RM ANOVA condition × segment."""
    if pairs == PAIRS_ALL:
        raise ValueError("By Condition: choose One pair or All vs reference "
                         "(All pairs compares the groups, not the conditions).")
    df = sheets.get(SHEET_SEGMENTS)
    if df is None or df.empty:
        raise ValueError("The group table has no segments (Compare segments → Add to group table).")
    df = df.reset_index(drop=True)
    all_tags = segment_tags(df)
    if a not in all_tags:
        raise ValueError("Choose the reference segment.")
    if pairs == PAIRS_REF:
        tags = list(all_tags)
    else:
        if b not in all_tags or b == a:
            raise ValueError("Choose two different segments of the table.")
        tags = [a, b]
    if len(tags) < 2:
        raise ValueError("The table holds fewer than two segments.")
    ref, ir = a, tags.index(a)
    others = [t for t in tags if t != ref]
    cmap, order, notes = condition_map(animals)
    _need(cmap, notes)
    # Rows to check (quality, template, duration), the subject on several
    # rows aside: that is the design here.
    doubtful: "dict[tuple[str, str], list[str]]" = {}
    for t in others:
        for c in check_rows(df, ref, t):
            probs = [p for p in c.problems if not p.startswith("no segment")
                     and "on several rows" not in p]
            if probs:
                have = doubtful.setdefault((c.subject, c.file), [])
                have.extend(p for p in probs if p not in have)
    listed = [f"{k[0]} ({k[1]}: {'; '.join(p)})" for k, p in doubtful.items() if k in cmap]
    if listed:
        notes.append(f"{'Left out' if leave_out else 'To check (kept)'}: " + ", ".join(listed))
    available = [m for m in metric_names(df, ref, others[0])
                 if all(f"{m} {t}" in df.columns for t in others)]
    names_m = _pick(available, metrics)
    # vals[m][condition][subject] = the values of its segments, in order.
    vals: "dict[str, dict[str, dict[str, list[float]]]]" = {m: {c: {} for c in order}
                                                            for m in names_m}
    for _i, r in df.iterrows():
        key = (str(r["subject"]), str(r["file"]))
        if key not in cmap or (leave_out and key in doubtful):
            continue
        s, c = cmap[key]
        for m in names_m:
            v = [_num(r.get(f"{m} {t}")) for t in tags]
            if any(math.isfinite(x) for x in v):
                vals[m][c][s] = v
    k_all = len(tags)
    multi_cond = len(order) > 1
    stat_rows, anova_rows, prism = [], [], []
    # One row per animal, a column per metric, condition and segment: the
    # layout to paste into Prism or Excel.
    per_animal: "dict[str, dict]" = {}
    fig_values: "dict[str, dict]" = {}
    ns: "list[int]" = []

    def change(v: "list[float]", j: int, as_pct: bool) -> float:
        return pct_change(v[ir], v[j]) if as_pct else v[j] - v[ir]

    for m in names_m:
        desc = is_descriptive(m)
        use_pct = pct and not desc
        row: "dict[str, Any]" = {"Metric": m, "Tested": not desc}
        row["_dec"] = _decimals([x for c in order for v in vals[m][c].values() for x in v])
        row["_dec_d"] = 1 if use_pct else _decimals(
            [v[j] - v[ir] for c in order for v in vals[m][c].values()
             for j in range(k_all) if j != ir])
        deltas: "dict[str, dict[str, dict[str, float]]]" = {t: {} for t in others}
        for c in order:
            sub = vals[m][c]
            for j, t in enumerate(tags):
                mm, sem, n = describe([v[j] for v in sub.values()])
                row[f"{c} {t} mean"], row[f"{c} {t} SEM"], row[f"{c} {t} n"] = mm, sem, n
            complete = [v for v in sub.values() if all(math.isfinite(x) for x in v)]
            y = np.array(complete, dtype=float).reshape(len(complete), k_all)
            row[f"{c} Friedman p"] = math.nan if desc else friedman_p(y)
            p_cmp = []
            for j, t in enumerate(tags):
                if j == ir:
                    continue
                d = {s: change(v, j, use_pct) for s, v in sub.items()}
                d = {s: x for s, x in d.items() if math.isfinite(x)}
                deltas[t][c] = d
                mm, sem, n = describe(list(d.values()))
                row[f"{c} Δ {t} mean"], row[f"{c} Δ {t} SEM"], row[f"{c} Δ {t} n"] = mm, sem, n
                w = within_test([0.0] * len(d), list(d.values()))
                row[f"{c} {t} vs {ref} Wilcoxon p"] = math.nan if desc else w["p"]
                row[f"{c} {t} vs {ref} paired t p"] = math.nan if desc else w["p t"]
                p_cmp.append(row[f"{c} {t} vs {ref} Wilcoxon p"])
                if not desc:
                    ns.append(w["n"])
            for t, q in zip(others, holm(p_cmp)):
                row[f"{c} {t} vs {ref} Wilcoxon p (Holm, comparisons)"] = q
            for s, v in sub.items():
                pa = per_animal.setdefault(s, {"subject": s})
                for j, t in enumerate(tags):
                    pa[f"{m} · {c} · {t}"] = v[j]
                    if j != ir:
                        pa[f"{pct_name(m, ref) if use_pct else 'Δ ' + m} · {c} · {t}"] = \
                            change(v, j, use_pct)
            subjects = sorted(sub, key=str)
            prism.append(_paired_table(f"{m} · {c}", subjects,
                                       {t: [sub[s][j] for s in subjects]
                                        for j, t in enumerate(tags)}))
        # Conditions × segments (rows: segments, a data set per condition,
        # each animal the same subcolumn in every one): Prism's two-way
        # ANOVA, repeated measures by both factors.
        if multi_cond and not desc:
            everyone = sorted({s for c in order for s in vals[m][c]}, key=str)
            none = [math.nan] * k_all
            for gt in (_grouped_table(f"{m} · by condition", tags, {
                           c: [(s, vals[m][c].get(s, none)) for s in everyone] for c in order}),
                       _grouped_table(f"{pct_table_title(m)} · by condition", others, {
                           c: [(s, [change(vals[m][c].get(s, none), j, True)
                                    for j in range(k_all) if j != ir]) for s in everyone]
                           for c in order}) if use_pct else None):
                if gt:
                    prism.append(gt)
        # Each segment by condition (rows: animals): the conditions side by
        # side at that segment, for a before-after graph in Prism.
        for jt, t in enumerate(tags):
            subj_t = sorted({s for c in order for s, v in vals[m][c].items()
                             if math.isfinite(v[jt])}, key=str)
            prism.append(_paired_table(f"{m} · {t} · by condition", subj_t,
                                       {c: [vals[m][c][s][jt] if s in vals[m][c] else math.nan
                                            for s in subj_t] for c in order}))
        for t in others:
            if desc:
                row[f"{t} conditions test"], row[f"{t} conditions p"] = "descriptive", math.nan
                row[f"_{t} ph"] = []
                continue
            pt = paired_conditions_test(deltas[t], order)
            row[f"{t} conditions test"], row[f"{t} conditions p"] = pt["test"], pt["p"]
            row[f"{t} conditions param test"] = pt["param test"]
            row[f"{t} conditions param p"] = pt["p param"]
            row[f"{t} conditions n"], row[f"{t} dz"] = pt["n"], pt["dz"]
            row[f"_{t} ph"] = pt["post-hoc"]
            subjects = sorted({s for c in order for s in deltas[t].get(c, {})}, key=str)
            title = f"{pct_table_title(m)} ({t})" if use_pct else f"Δ {m} ({t} − {ref})"
            prism.append(_paired_table(f"{title} · by condition", subjects,
                                       {c: [deltas[t].get(c, {}).get(s, math.nan)
                                            for s in subjects] for c in order}))
        # Condition × segment: the animals with every segment in every condition.
        row["condition × segment p GG"] = math.nan
        every = [s for s in vals[m][order[0]]
                 if all(s in vals[m][c] and all(math.isfinite(x) for x in vals[m][c][s])
                        for c in order)]
        if not desc and multi_cond and len(every) >= 2:
            y = np.array([[vals[m][c][s] for c in order] for s in every], dtype=float)
            an = rm_anova_within(y, ("Condition", "Segment"))
            if len(an):
                inter = an.loc[an["Source"] == "Condition × Segment"]
                if len(inter):
                    row["condition × segment p GG"] = float(inter["p GG"].iloc[0])
                an.insert(0, "Metric", m)
                an.insert(1, "n animals", len(every))
                anova_rows.append(an)
        row["n every condition and segment"] = len(every)
        fig_values[m] = {
            (s, c): ([change(v, j, True) if j != ir else (0.0 if v[ir] > 0 else math.nan)
                      for j in range(k_all)] if use_pct else list(v))
            for c in order for s, v in vals[m][c].items()}
        fig_values[m] = {k: v for k, v in fig_values[m].items()
                         if any(math.isfinite(x) for x in v)}
        stat_rows.append(row)
    stats = pd.DataFrame(stat_rows)
    for c in order:
        _holm_column(stats, f"{c} Friedman p", f"{c} Friedman p (Holm)")
    for t in others:
        _holm_column(stats, f"{t} conditions p", f"{t} conditions p (Holm)")
    disp: "list[dict]" = []
    arrow = " → ".join(tags)
    for _, r in stats.iterrows():
        m = str(r["Metric"])
        desc = not bool(r["Tested"])
        dec, dec_d = int(r["_dec"]), int(r["_dec_d"])
        use_pct = pct and not desc
        d1: "dict[str, Any]" = {"Test": f"{m}: {arrow}", "_metric": m}
        for c in order:
            cell = " → ".join(fmt_mean(r[f"{c} {t} mean"], r[f"{c} {t} SEM"],
                                       int(r[f"{c} {t} n"]), dec) for t in tags)
            if not desc and k_all >= 3:
                cell += f"   p = {fmt_p(r[f'{c} Friedman p (Holm)'])}"
            d1[c] = cell
        if desc:
            d1["p"], d1["p Holm"], d1["_p"] = DESCRIPTIVE, "", math.nan
        else:
            d1["p"] = ("within condition: Friedman (Holm)" if k_all >= 3
                       else "two segments: see the comparison")
            d1["p Holm"] = ""
            d1["_p"] = min([r[f"{c} Friedman p (Holm)"] for c in order
                            if math.isfinite(r[f"{c} Friedman p (Holm)"])], default=math.nan)
        disp.append(d1)
        if desc:
            continue
        if math.isfinite(r["condition × segment p GG"]):
            d_i = {"Test": "    condition × segment (RM ANOVA, GG)", "_metric": m,
                   "p": f"{fmt_p(r['condition × segment p GG'])} "
                        f"(n = {int(r['n every condition and segment'])})",
                   "p Holm": "", "_p": r["condition × segment p GG"]}
            for c in order:
                d_i[c] = ""
            disp.append(d_i)
        for t in others:
            what = f"Δ % {t} vs {ref}" if use_pct else f"{t} − {ref}"
            d2: "dict[str, Any]" = {"Test": f"    {what}", "_metric": m}
            for c in order:
                cell = fmt_mean(r[f"{c} Δ {t} mean"], r[f"{c} Δ {t} SEM"],
                                int(r[f"{c} Δ {t} n"]), dec_d)
                if cell != "—" and use_pct:
                    cell = cell.replace(" (", " % (", 1)
                cell += (f"   p = "
                         f"{fmt_p(r[f'{c} {t} vs {ref} Wilcoxon p (Holm, comparisons)'])}")
                d2[c] = cell
            d2["p"] = _test_text({"p": r[f"{t} conditions p"],
                                  "test": r[f"{t} conditions test"], "dz": r[f"{t} dz"]})
            d2["p Holm"] = fmt_p(r[f"{t} conditions p (Holm)"])
            d2["_p"] = r[f"{t} conditions p (Holm)"]
            disp.append(d2)
            disp.extend(_posthoc_rows(r[f"_{t} ph"], order, m, "        "))
    stats = stats.drop(columns=[c for c in stats.columns if str(c).startswith("_")],
                       errors="ignore")
    notes.append("By condition: the recordings of one animal are paired across the conditions "
                 "(the unit is the animal). Within each condition each segment vs " + ref
                 + " (Wilcoxon, Holm over the comparisons); between the conditions, the change "
                 "from " + ref + ", paired (Holm over the metrics); RM ANOVA condition × segment "
                 "on the animals with every segment in every condition")
    if pct:
        notes.append(f"Δ % of {ref} per animal and condition; the Friedman / RM ANOVA on the "
                     "values")
    note = _small_n(ns)
    if note:
        notes.append(note)
    anova = pd.concat(anova_rows, ignore_index=True) if anova_rows else pd.DataFrame()
    res = GroupResult(analysis=AN_SEGMENTS, by=BY_CONDITION, groups=list(order),
                      display=_display(disp, list(order)), stats=stats,
                      per_animal=pd.DataFrame(list(per_animal.values())), anova=anova,
                      notes=list(dict.fromkeys(notes)), prism=prism)
    res.figure = {"kind": "segments", "values": fig_values, "tags": list(tags), "ref": ref,
                  "gmap": {k: k[1] for v in fig_values.values() for k in v},
                  "pct": pct, "metric": names_m[0] if names_m else "",
                  "pct_metrics": [m for m in names_m if pct and not is_descriptive(m)]}
    res.settings = [("Analysis", AN_SEGMENTS), ("By", BY_CONDITION),
                    ("Conditions", ", ".join(order)),
                    ("Segments", f"{', '.join(others)} vs {ref}"),
                    ("Change", f"Δ % of {ref}" if pct else f"difference from {ref}"),
                    ("Rows to check", "left out" if leave_out else "kept (listed)")]
    return res


__all__ = ["BY_CONDITION", "ALL_LABEL", "condition_map", "guess_conditions", "rm_anova_within",
           "paired_conditions_test", "analyse_whole_by_condition",
           "analyse_segments_by_condition"]
