"""Tables shown as text: empty columns out, counts without decimals."""
import math

import pandas as pd

from ecg.ui.table_text import MISSING, frame_text, rr_summary_text


def test_all_empty_columns_are_left_out_and_counts_have_no_decimals():
    df = pd.DataFrame({"Epoch": [1, 2], "Beats": [120.0, 118.0],
                       "HR (bpm)": [601.234, 598.5], "LF/HF": [math.nan, math.nan]})
    text = frame_text(df)
    assert "LF/HF" not in text
    assert "120" in text and "120.00" not in text
    assert "601.23" in text


def test_a_missing_value_reads_as_a_dash():
    df = pd.DataFrame({"a": [1.5, math.nan]})
    assert MISSING in frame_text(df)


def test_rr_summary_has_readable_names():
    desc = pd.Series({"count": 500.0, "mean": 100.123, "excluded": 3.0})
    text = rr_summary_text(desc)
    assert "Valid RR (n)" in text and "500" in text and "500.00" not in text
    assert "Mean (ms)" in text and "100.12" in text
    assert "Excluded RR (n)" in text
