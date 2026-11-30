"""Data-quality checks.

Every check returns how many rows it looked at and how many failed. The same checks run on
the raw data and again on the cleaned data, so the report shows what cleaning fixed - and
what it could not fix (e.g. a scan that was never recorded cannot be recreated).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import rules


@dataclass
class CheckResult:
    check_id: str
    table: str
    dimension: str          # completeness / validity / uniqueness / consistency / integrity
    description: str
    n_checked: int
    n_failed: int

    @property
    def pct_failed(self) -> float:
        return 100.0 * self.n_failed / self.n_checked if self.n_checked else 0.0


def stage_order_violations(events: pd.DataFrame) -> pd.Series:
    """True for a scan whose timestamp is later than a scan of a *later* stage of the same bag.

    Physically impossible: a bag cannot be sorted after it was already at the make-up chute.
    """
    e = events[["bag_tag", "event_type", "event_ts"]].copy()
    e["stage"] = e["event_type"].astype(str).map(rules.STAGE_ORDER)
    e = e.sort_values(["bag_tag", "stage", "event_ts"], kind="stable")
    next_ts = e.groupby("bag_tag", sort=False)["event_ts"].shift(-1)
    next_stage = e.groupby("bag_tag", sort=False)["stage"].shift(-1)
    violation = (next_stage > e["stage"]) & (next_ts < e["event_ts"])
    return violation.reindex(events.index).fillna(False).astype(bool)


def duplicate_scans(events: pd.DataFrame) -> pd.Series:
    """True for repeated scans of the same bag/event/location within DUPLICATE_WINDOW_S."""
    e = events.sort_values(["bag_tag", "event_type", "location", "event_ts"], kind="stable")
    same = (e[["bag_tag", "event_type", "location"]] == e[["bag_tag", "event_type", "location"]].shift()).all(axis=1)
    gap = e["event_ts"].diff().dt.total_seconds()
    dup = same & (gap <= rules.DUPLICATE_WINDOW_S)
    return dup.reindex(events.index).astype(bool)


def run_checks(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    f, b, ev, rep, out = t["flights"], t["bags"], t["scan_events"], t["mishandled_reports"], t["equipment_outages"]
    airlines = set(t["airlines"]["airline_code"])
    flight_ids = set(f["flight_id"])
    dep_ids = set(f.loc[f["direction"] == "DEP", "flight_id"])
    tags = set(b["bag_tag"])
    loaded_tags = set(ev.loc[ev["event_type"] == "LOADED", "bag_tag"])
    is_trf = b["bag_type"].eq("TRANSFER")
    cancelled = f["status"].eq("CANCELLED")
    w = b["weight_kg"]

    r = [
        CheckResult("FL01", "flights", "uniqueness", "flight_id is unique", len(f), int(f["flight_id"].duplicated().sum())),
        CheckResult("FL02", "flights", "validity", "airline_code exists in airlines master data", len(f), int((~f["airline_code"].isin(airlines)).sum())),
        CheckResult("FL03", "flights", "consistency", "actual_time is empty if and only if the flight is cancelled", len(f), int((f["actual_time"].isna() != cancelled).sum())),
        CheckResult("BG01", "bags", "uniqueness", "bag_tag is unique", len(b), int(b["bag_tag"].duplicated().sum())),
        CheckResult("BG02", "bags", "validity", "bag_tag is a 10-digit licence plate", len(b), int((~b["bag_tag"].str.fullmatch(r"\d{10}")).sum())),
        CheckResult("BG03", "bags", "integrity", "flight_id refers to a departure in flights", len(b), int((~b["flight_id"].isin(dep_ids)).sum())),
        CheckResult("BG04", "bags", "integrity", "inbound_flight_id (transfer) refers to a flight", int(is_trf.sum()), int((is_trf & ~b["inbound_flight_id"].isin(flight_ids)).sum())),
        CheckResult("BG05", "bags", "completeness", "weight_kg is filled", len(b), int(w.isna().sum())),
        CheckResult("BG06", "bags", "validity", f"weight_kg within {rules.WEIGHT_MIN_KG}-{rules.WEIGHT_MAX_KG} kg", int(w.notna().sum()), int((w.notna() & ~w.between(rules.WEIGHT_MIN_KG, rules.WEIGHT_MAX_KG)).sum())),
        CheckResult("SE01", "scan_events", "integrity", "bag_tag exists in bags", len(ev), int((~ev["bag_tag"].isin(tags)).sum())),
        CheckResult("SE02", "scan_events", "uniqueness", f"no duplicate scans within {rules.DUPLICATE_WINDOW_S} s", len(ev), int(duplicate_scans(ev).sum())),
        CheckResult("SE03", "scan_events", "consistency", "scan is not later than a later-stage scan of the same bag", len(ev), int(stage_order_violations(ev).sum())),
        CheckResult("SE04", "scan_events", "completeness", "every bag has at least one scan", len(b), int((~b["bag_tag"].isin(set(ev["bag_tag"]))).sum())),
        CheckResult("MR01", "mishandled_reports", "uniqueness", "report_id is unique", len(rep), int(rep["report_id"].duplicated().sum())),
        CheckResult("MR02", "mishandled_reports", "integrity", "bag_tag exists in bags", len(rep), int((~rep["bag_tag"].isin(tags)).sum())),
        CheckResult("MR03", "mishandled_reports", "consistency", "reported bag has no LOADED scan", len(rep), int(rep["bag_tag"].isin(loaded_tags).sum())),
        CheckResult("EO01", "equipment_outages", "validity", "end_ts is after start_ts", len(out), int((out["end_ts"] <= out["start_ts"]).sum())),
    ]
    df = pd.DataFrame([vars(x) | {"pct_failed": round(x.pct_failed, 3)} for x in r])
    return df


def compare(raw: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """Side-by-side: failures before and after cleaning."""
    m = raw.merge(clean[["check_id", "n_checked", "n_failed"]], on="check_id", suffixes=("_raw", "_clean"))
    m["status"] = np.select(
        [m["n_failed_raw"] == 0, m["n_failed_clean"] == 0],
        ["OK", "FIXED"], default="FLAGGED",
    )
    return m[["check_id", "table", "dimension", "description", "n_checked_raw", "n_failed_raw",
              "n_failed_clean", "status"]]
