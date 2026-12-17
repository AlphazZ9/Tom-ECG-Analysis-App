"""Tables shown as text in the app (Epoch table, Window table, RR
distribution): columns with no value at all left out, whole numbers without
decimals, the others with two, a missing value as "—". Display only: the
Copy for Excel / TSV of each table keeps every column at full precision."""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

MISSING = "—"


def _cell(v: Any) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return MISSING
    if f == int(f) and abs(f) < 1e12:
        return f"{int(f)}"
    return f"{f:.2f}"


def frame_text(df: "pd.DataFrame") -> str:
    """*df* as an aligned text table (see the module)."""
    if df is None or df.empty:
        return ""
    keep = [c for c in df.columns if not df[c].isna().all()]
    d = df[keep]
    cols = [str(c) for c in keep]
    rows = [[_cell(v) for v in r] for r in d.itertuples(index=False, name=None)]
    widths = [max([len(c)] + [len(r[i]) for r in rows]) for i, c in enumerate(cols)]
    line = lambda cells: "  ".join(s.rjust(w) for s, w in zip(cells, widths))  # noqa: E731
    return "\n".join([line(cols)] + [line(r) for r in rows])


RR_SUMMARY_LABELS = {"count": "Valid RR (n)", "mean": "Mean (ms)", "std": "SD (ms)",
                     "min": "Min (ms)", "25%": "25th percentile (ms)",
                     "50%": "Median (ms)", "75%": "75th percentile (ms)",
                     "max": "Max (ms)", "excluded": "Excluded RR (n)"}


def rr_summary_text(desc: "pd.Series") -> str:
    """The RR distribution summary (pandas describe() plus 'excluded'), with
    readable names and units, counts without decimals."""
    items = [(RR_SUMMARY_LABELS.get(str(k), str(k)), _cell(v)) for k, v in desc.items()]
    w = max(len(k) for k, _ in items) if items else 0
    vw = max(len(v) for _, v in items) if items else 0
    return "\n".join(f"  {k:<{w}}  {v:>{vw}}" for k, v in items)
