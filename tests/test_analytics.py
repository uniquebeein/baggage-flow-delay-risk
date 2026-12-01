"""KPI helpers: statistics and mart shapes."""
import numpy as np
import pandas as pd

from baggage_flow.analytics import bank_label, rate_table, wilson_ci


def test_wilson_ci_contains_rate_and_stays_in_bounds():
    lo, hi = wilson_ci([0, 5, 50, 100], [100, 100, 100, 100])
    p = np.array([0, 0.05, 0.5, 1.0])
    assert (lo <= p).all() and (p <= hi).all()
    assert (lo >= 0).all() and (hi <= 1).all()
    assert lo[0] == 0 and hi[0] > 0          # zero events still gives a non-zero upper bound


def test_wilson_ci_narrows_with_more_data():
    lo1, hi1 = wilson_ci(10, 100)
    lo2, hi2 = wilson_ci(1000, 10000)
    assert (hi2 - lo2) < (hi1 - lo1)


def test_rate_table():
    df = pd.DataFrame({"g": ["a"] * 4 + ["b"] * 2, "is_mishandled": [1, 0, 0, 0, 1, 1]})
    t = rate_table(df, "g").set_index("g")
    assert t.loc["a", "n"] == 4 and t.loc["a", "events"] == 1 and t.loc["a", "rate"] == 0.25
    assert t.loc["b", "rate"] == 1.0


def test_bank_label_names_missing_bank():
    # off-bank flights must be labelled, not exported as an empty cell (Tableau shows that as Null)
    out = bank_label(pd.Series([1.0, np.nan, 5.0]))
    assert out.tolist() == ["1", "no bank", "5"]
    assert out.notna().all()
