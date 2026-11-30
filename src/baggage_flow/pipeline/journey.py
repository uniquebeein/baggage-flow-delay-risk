"""Bag journey: turn the scan log (many rows per bag) into ONE row per bag.

This is the central analytical table: it holds the timestamps of every stage, durations
between stages, flight context, data-quality flags and the outcome label.

Outcome label - "did the bag travel on its booked flight?"
Two imperfect sources must be reconciled:
* mishandled reports - the business view, but ~3% of cases are never reported and a few
  claims concern bags that did travel;
* scans - objective, but a LOADED scan is occasionally missed by the handler.

    LOADED scan?  report?  bag at make-up in time?   -> label            label_source
    yes           no       -                         -> ok               SCAN_LOADED
    yes           yes      -                         -> ok               FALSE_CLAIM
    no            yes      -                         -> mishandled       REPORT
    no            no       no / offloaded            -> mishandled       SCAN_INFERRED
    no            no       yes (comfortably)         -> ok               LOADED_UNSCANNED
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import rules

_FIRST_TS = ["CHECKIN", "INBOUND_UNLOAD", "TRANSFER_INPUT", "SCREENING", "SORTER", "EBS_STORE",
             "LOADED", "OFFLOADED"]


def _pivot_events(ev: pd.DataFrame) -> pd.DataFrame:
    e = ev.assign(event_type=ev["event_type"].astype(str))
    first = (e[e["event_type"].isin(_FIRST_TS)]
             .pivot_table(index="bag_tag", columns="event_type", values="event_ts", aggfunc="min")
             .reindex(columns=_FIRST_TS))     # keep every column even if an event never occurred
    first.columns = [f"ts_{c.lower()}" for c in first.columns]

    mk = e[e["event_type"] == "MAKEUP"].sort_values("event_ts")
    makeup = mk.groupby("bag_tag").agg(
        ts_makeup_first=("event_ts", "first"), ts_makeup_last=("event_ts", "last"),
        makeup_chute_last=("location", "last"), n_makeup_scans=("event_ts", "size"),
        n_makeup_chutes=("location", "nunique"),
    )
    makeup["makeup_chute_last"] = makeup["makeup_chute_last"].astype(str)

    def result(event_type: str, name: str) -> pd.Series:
        r = e[e["event_type"] == event_type].drop_duplicates("bag_tag").set_index("bag_tag")["result_code"]
        return r.astype(str).replace("nan", np.nan).rename(name)

    results = pd.concat([
        result("SCREENING", "screening_result"), result("SORTER", "sorter_result"),
        result("LOADED", "loaded_result"),
        e[e["event_type"] == "SCREENING"].drop_duplicates("bag_tag").set_index("bag_tag")["location"].astype(str).rename("screening_line"),
    ], axis=1)
    corrected = e.groupby("bag_tag")["ts_corrected"].any().rename("has_corrected_ts") \
        if "ts_corrected" in e else None
    out = first.join(makeup, how="outer").join(results, how="left")
    if corrected is not None:
        out = out.join(corrected)
    return out


def _minutes(a: pd.Series, b: pd.Series) -> pd.Series:
    return ((a - b).dt.total_seconds() / 60).round(1)


def build_bag_journey(c: dict[str, pd.DataFrame]) -> pd.DataFrame:
    bags, flights, ev = c["bags"], c["flights"], c["scan_events"]
    airports = c["airports"].set_index("iata_code")
    aircraft = c["aircraft_types"].set_index("aircraft_type")

    j = bags.join(_pivot_events(ev), on="bag_tag")

    dep = flights[flights["direction"] == "DEP"].set_index("flight_id")
    dep_cols = {"flight_date": "flight_date", "airline_code": "airline_code", "destination": "destination",
                "aircraft_type": "aircraft_type", "scheduled_time": "std_ts", "actual_time": "atd_ts",
                "terminal": "terminal", "stand_type": "dep_stand_type", "bank": "bank",
                "makeup_chute": "makeup_chute", "pax_count": "flight_pax"}
    j = j.join(dep[list(dep_cols)].rename(columns=dep_cols), on="flight_id")
    arr = flights[flights["direction"] == "ARR"].set_index("flight_id")
    arr_cols = {"origin": "inbound_origin", "scheduled_time": "sta_ts", "actual_time": "ata_ts",
                "stand_type": "inbound_stand_type", "aircraft_type": "inbound_aircraft_type"}
    j = j.join(arr[list(arr_cols)].rename(columns=arr_cols), on="inbound_flight_id")

    is_trf = j["bag_type"].eq("TRANSFER")
    body = j["aircraft_type"].map(aircraft["body"])
    wide = body.eq("WIDE")
    j["dep_body"] = body
    j["haul"] = j["destination"].map(airports["haul"])

    # ---------------- flight context ----------------
    j["dep_hour"] = j["std_ts"].dt.hour
    j["dep_delay_min"] = _minutes(j["atd_ts"], j["std_ts"])
    j["inbound_delay_min"] = _minutes(j["ata_ts"], j["sta_ts"])
    j["sched_connection_min"] = _minutes(j["std_ts"], j["sta_ts"])
    j["actual_connection_min"] = _minutes(j["atd_ts"], j["ata_ts"])
    j["checkin_lead_min"] = _minutes(j["std_ts"], j["ts_checkin"])

    # ---------------- process durations ----------------
    entry = j["ts_checkin"].fillna(j["ts_transfer_input"])
    j["ts_entry"] = entry
    j["entry_to_screening_min"] = _minutes(j["ts_screening"], entry)
    j["to_sorter_min"] = _minutes(j["ts_sorter"], j["ts_screening"].fillna(entry))
    j["sorter_to_makeup_min"] = _minutes(j["ts_makeup_first"], j["ts_sorter"])
    j["time_in_bhs_min"] = _minutes(j["ts_makeup_last"], entry)
    cutoff = np.where(is_trf, np.where(wide, rules.CUTOFF_TRANSFER["WIDE"], rules.CUTOFF_TRANSFER["NARROW"]),
                      np.where(wide, rules.CUTOFF_LOCAL["WIDE"], rules.CUTOFF_LOCAL["NARROW"]))
    j["makeup_cutoff_ts"] = j["atd_ts"] - pd.to_timedelta(cutoff, unit="min")
    # positive = bag was at its make-up this many minutes before the cut-off
    j["makeup_margin_min"] = _minutes(j["makeup_cutoff_ts"], j["ts_makeup_last"])

    # ---------------- flags ----------------
    one_stop = j["inbound_origin"].map(airports["one_stop_security"]).fillna(True).astype(bool)
    j["expects_screening"] = ~is_trf | ~one_stop
    j["is_missorted"] = j["n_makeup_chutes"].fillna(0) >= 2
    j["used_ebs"] = j["ts_ebs_store"].notna()
    j["is_hot_loaded"] = j["loaded_result"].eq("HOT_LOAD")
    j["is_offloaded"] = j["ts_offloaded"].notna()
    j["missing_screening_scan"] = j["expects_screening"] & j["ts_screening"].isna() & j["ts_sorter"].notna()
    j["missing_sorter_scan"] = ~j["is_oversize"] & j["ts_sorter"].isna() & j["ts_makeup_last"].notna()
    j["missing_makeup_scan"] = j["ts_makeup_last"].isna() & j["ts_loaded"].notna()
    j["has_corrected_ts"] = j.get("has_corrected_ts", False)
    j["has_corrected_ts"] = j["has_corrected_ts"].fillna(False).astype(bool)

    # ---------------- outcome label ----------------
    rep = c["mishandled_reports"].drop_duplicates("bag_tag").set_index("bag_tag")
    j["report_id"] = j["bag_tag"].map(rep["report_id"])
    j["report_reason"] = j["bag_tag"].map(rep["reason_code"])
    j["reported_at"] = j["bag_tag"].map(rep["reported_at"])
    has_loaded = j["ts_loaded"].notna()
    has_report = j["report_id"].notna()
    in_time = j["makeup_margin_min"] >= rules.UNSCANNED_LOAD_MARGIN_MIN
    j["label_source"] = np.select(
        [has_loaded & ~has_report, has_loaded & has_report, has_report,
         j["is_offloaded"] | ~in_time],
        ["SCAN_LOADED", "FALSE_CLAIM", "REPORT", "SCAN_INFERRED"],
        default="LOADED_UNSCANNED",
    )
    j["is_mishandled"] = j["label_source"].isin(["REPORT", "SCAN_INFERRED"])

    inferred_reason = np.select(
        [j["is_offloaded"], j["ts_makeup_last"].isna(), j["is_missorted"], is_trf,
         j["screening_result"].eq("L3_CLEAR")],
        ["WEIGHT_RESTRICTION", "TAG_LOST", "MISSORT", "MISSED_CONNECTION", "SECURITY_HOLD"],
        default="LATE_TO_MAKEUP",
    )
    j["mishandled_reason"] = np.where(
        j["label_source"].eq("REPORT"), j["report_reason"],
        np.where(j["label_source"].eq("SCAN_INFERRED"), inferred_reason, None),
    )
    return j.reset_index(drop=True)
