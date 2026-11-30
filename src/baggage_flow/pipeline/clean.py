"""Cleaning steps. Each function returns the cleaned table and a short log of what it changed,
so every correction is traceable (nothing is silently "fixed")."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import rules
from .checks import duplicate_scans, stage_order_violations


def clean_flights(f: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    f = f.copy()
    raw = f["airline_code"]
    f["airline_code"] = raw.str.strip().str.upper()
    return f, {"airline_code_normalised": int((raw != f["airline_code"]).sum())}


def clean_bags(b: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Impossible weights become missing (we do not invent a value - imputation, if needed,
    belongs to the modelling step); a flag keeps the information that the value was bad."""
    b = b.copy()
    w = b["weight_kg"]
    invalid = w.notna() & ~w.between(rules.WEIGHT_MIN_KG, rules.WEIGHT_MAX_KG)
    b["weight_status"] = np.select([w.isna(), invalid], ["MISSING", "INVALID"], "OK")
    b.loc[invalid, "weight_kg"] = np.nan
    return b, {"weight_missing": int(w.isna().sum()), "weight_invalid_set_to_null": int(invalid.sum())}


def detect_clock_drift(ev: pd.DataFrame) -> pd.DataFrame:
    """Find (reader, time window, offset) where a device's clock was wrong.

    1. Flag scans that are later than the bag's next-stage scan (physically impossible).
    2. Per device and hour, compute the share of such scans; hours above the threshold are
       suspicious. Neighbouring suspicious hours (gaps <= 12 h, e.g. quiet nights) form one window.
    3. Estimate the offset as the shift in the median time from the previous scan, compared
       with the same device outside the window, rounded to whole quarter-hours.
    """
    e = ev[["bag_tag", "event_type", "location", "event_ts"]].copy()
    e["violation"] = stage_order_violations(ev)
    e["hour"] = e["event_ts"].dt.floor("h")
    e["stage"] = e["event_type"].astype(str).map(rules.STAGE_ORDER)
    e = e.sort_values(["bag_tag", "stage", "event_ts"], kind="stable")
    e["gap_from_prev_min"] = e.groupby("bag_tag", sort=False)["event_ts"].diff().dt.total_seconds() / 60

    hourly = e.groupby(["location", "hour"], observed=True)["violation"].agg(["mean", "size"]).reset_index()
    bad = hourly[(hourly["mean"] > rules.CLOCK_VIOLATION_THRESHOLD) & (hourly["size"] >= 5)]
    windows = []
    for loc, g in bad.groupby("location", observed=True):
        hours = g["hour"].sort_values()
        group_id = (hours.diff() > pd.Timedelta(hours=12)).cumsum()
        for _, h in hours.groupby(group_id):
            start, end = h.min(), h.max() + pd.Timedelta(hours=1)
            dev = e[e["location"] == loc]
            inside = dev["event_ts"].between(start, end, inclusive="left")
            shift = dev.loc[inside, "gap_from_prev_min"].median() - dev.loc[~inside, "gap_from_prev_min"].median()
            offset = round(shift / 15) * 15
            windows.append({"location": loc, "start_ts": start, "end_ts": end,
                            "offset_min": int(offset), "n_hours_flagged": len(h)})
    return pd.DataFrame(windows, columns=["location", "start_ts", "end_ts", "offset_min", "n_hours_flagged"])


def clean_scan_events(ev: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    # 1) duplicates first: both copies of a duplicate carry the same (possibly wrong) clock,
    #    and leaving them in would confuse the previous-scan test of the drift correction
    dup = duplicate_scans(ev)
    ev = ev[~dup].reset_index(drop=True)
    # 2) clock drift
    drift = detect_clock_drift(ev)
    ev["ts_corrected"] = False
    if len(drift):
        # timestamp of the bag's previous-stage scan, used to validate each correction
        stage = ev["event_type"].astype(str).map(rules.STAGE_ORDER)
        order = ev.assign(stage=stage).sort_values(["bag_tag", "stage", "event_ts"], kind="stable")
        prev_ts = order.groupby("bag_tag", sort=False)["event_ts"].shift(1).reindex(ev.index)
        violation = stage_order_violations(ev)
    for w in drift.itertuples(index=False):
        offset = pd.Timedelta(minutes=w.offset_min)
        device = ev["location"].eq(w.location)
        in_window = device & ev["event_ts"].between(w.start_ts, w.end_ts, inclusive="left")
        # The window is only known to the hour. Inside it, correct a scan only if the corrected
        # time is still after the previous scan (keeps healthy scans at the edges untouched).
        # Quiet night hours can hide the true start/end, so in a margin around the window we
        # also correct scans that are provably wrong (later than the next-stage scan).
        margin = pd.Timedelta(hours=rules.CLOCK_EDGE_MARGIN_H)
        near = device & ev["event_ts"].between(w.start_ts - margin, w.end_ts + margin, inclusive="left") & ~in_window
        m = (in_window & (prev_ts.isna() | (ev["event_ts"] - offset >= prev_ts))) | (near & violation)
        ev.loc[m, "event_ts"] = ev.loc[m, "event_ts"] - offset
        ev.loc[m, "ts_corrected"] = True
    ev = ev.sort_values(["event_ts", "bag_tag"], kind="stable", ignore_index=True)
    log = {"clock_drift_windows": len(drift), "timestamps_corrected": int(ev["ts_corrected"].sum()),
           "duplicate_scans_removed": int(dup.sum())}
    return ev, log, drift


def clean_reports(rep: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """A re-filed claim is the same case: keep the first filing."""
    rep = rep.sort_values("reported_at", kind="stable")
    dup = rep["report_id"].duplicated(keep="first")
    return rep[~dup].reset_index(drop=True), {"duplicate_reports_removed": int(dup.sum())}


def clean_all(t: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict, pd.DataFrame]:
    c = dict(t)
    log: dict[str, int] = {}
    c["flights"], l1 = clean_flights(t["flights"])
    c["bags"], l2 = clean_bags(t["bags"])
    c["scan_events"], l3, drift = clean_scan_events(t["scan_events"])
    c["mishandled_reports"], l4 = clean_reports(t["mishandled_reports"])
    for part in (l1, l2, l3, l4):
        log.update(part)
    return c, log, drift
