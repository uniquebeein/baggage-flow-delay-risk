"""Inject realistic data-quality problems into the exported raw files.

Real operational data is never clean. Stage 2 of the project has to detect and fix these, so
they are injected on purpose (and documented in docs/data_dictionary.md):

* flights.airline_code     - ~1% lower-case / trailing whitespace ("vl ")
* bags.weight_kg           - ~0.5% missing, a few impossible values (0.0, 999.0)
* scan_events              - ~0.4% duplicate scans (same bag/event re-sent 0-3 s later)
                           - ~0.3% missing intermediate scans, ~0.2% missing LOADED scans
                           - one sorter tag reader (ATR_02) did not switch from summer to
                             winter time: its timestamps are +60 min for ~3 days after DST end
* mishandled_reports       - ~0.5% of report ids appear twice (re-filed with a later timestamp)
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd


def _dst_end(year: int) -> date:
    """Last Sunday of October (end of Central European Summer Time)."""
    d = date(year, 10, 31)
    return d - timedelta(days=(d.weekday() + 1) % 7)


def dirty_flights(flights: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    f = flights.copy()
    m = rng.random(len(f)) < 0.01
    f.loc[m, "airline_code"] = f.loc[m, "airline_code"].str.lower() + " "
    return f


def dirty_bags(bags: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    b = bags.copy()
    u = rng.random(len(b))
    b.loc[u < 0.005, "weight_kg"] = np.nan
    b.loc[(u >= 0.005) & (u < 0.0055), "weight_kg"] = 0.0
    b.loc[(u >= 0.0055) & (u < 0.006), "weight_kg"] = 999.0
    return b


def dirty_scan_events(ev: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    e = ev.copy()
    n = len(e)
    # 1) missing scans
    u = rng.random(n)
    intermediate = e["event_type"].isin(["SCREENING", "SORTER", "MAKEUP"]).to_numpy()
    drop = (intermediate & (u < 0.003)) | (e["event_type"].eq("LOADED").to_numpy() & (u < 0.002))
    e = e[~drop]
    # 2) duplicate scans
    dup = e.sample(frac=0.004, random_state=int(rng.integers(1 << 31)))
    dup = dup.assign(event_ts=dup["event_ts"] + pd.to_timedelta(rng.integers(0, 4, len(dup)), unit="s"))
    e = pd.concat([e, dup], ignore_index=True)
    # 3) clock drift on one tag reader after the DST switch
    start = e["event_ts"].min()
    dst = pd.Timestamp(_dst_end(start.year)) + pd.Timedelta(hours=3)
    drift = (e["location"].eq("ATR_02") & e["event_ts"].between(dst, dst + pd.Timedelta(days=3, hours=8)))
    e.loc[drift, "event_ts"] = e.loc[drift, "event_ts"] + pd.Timedelta(hours=1)
    return e.sort_values(["event_ts", "bag_tag"], kind="stable", ignore_index=True)


def dirty_reports(rep: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    dup = rep.sample(frac=0.005, random_state=int(rng.integers(1 << 31)))
    dup = dup.assign(reported_at=dup["reported_at"] + pd.to_timedelta(rng.integers(1, 4, len(dup)), unit="D"))
    return pd.concat([rep, dup], ignore_index=True).sort_values("reported_at", ignore_index=True)
