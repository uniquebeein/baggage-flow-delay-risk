"""Star-schema data model (the "gold" layer) for analysis and Power BI.

Facts (what happened, with measures)        Dimensions (who / what / when / where)
  fact_bag            one row per bag          dim_date        one row per day (+ weather)
  fact_flight         one row per movement     dim_airline
  fact_scan_event     one row per scan         dim_airport
  fact_equipment_outage one row per outage     dim_aircraft
                                               dim_event_type

fact_flight also acts as the flight dimension of fact_bag (bag -> its departure).
"""
from __future__ import annotations

import pandas as pd

from . import rules


def _date_key(s: pd.Series) -> pd.Series:
    return (s.dt.year * 10000 + s.dt.month * 100 + s.dt.day).astype("Int64")


def dim_date(flights: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    dates = pd.date_range(flights["flight_date"].min(), flights["flight_date"].max(), freq="D")
    d = pd.DataFrame({"date": dates})
    d.insert(0, "date_key", _date_key(d["date"]))
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.month
    d["month_name"] = d["date"].dt.month_name()
    d["iso_week"] = d["date"].dt.isocalendar().week.astype(int)
    d["day_of_week"] = d["date"].dt.isocalendar().day.astype(int)
    d["day_name"] = d["date"].dt.day_name()
    d["is_weekend"] = d["day_of_week"] >= 6
    mmdd = d["date"].dt.strftime("%m-%d")
    d["is_holiday_peak"] = mmdd.between(*rules.HOLIDAY_PEAK)
    w = weather.rename(columns={"condition": "weather_condition", "severity": "weather_severity"})
    return d.merge(w, on="date", how="left")


def dim_event_type() -> pd.DataFrame:
    return pd.DataFrame({
        "event_type": list(rules.STAGE_ORDER),
        "stage_order": list(rules.STAGE_ORDER.values()),
        "description": [rules.STAGE_DESCRIPTION[k] for k in rules.STAGE_ORDER],
    })


def fact_flight(flights: pd.DataFrame, bags: pd.DataFrame) -> pd.DataFrame:
    f = flights.copy()
    out = pd.DataFrame({
        "flight_id": f["flight_id"],
        "date_key": _date_key(f["flight_date"]),
        "direction": f["direction"],
        "airline_code": f["airline_code"],
        "flight_number": f["flight_number"],
        # the airport at the other end of the flight (the hub is always the other side)
        "airport_code": f["destination"].where(f["direction"] == "DEP", f["origin"]),
        "aircraft_type": f["aircraft_type"],
        "scheduled_ts": f["scheduled_time"],
        "actual_ts": f["actual_time"],
        "scheduled_hour": f["scheduled_time"].dt.hour,
        "delay_min": ((f["actual_time"] - f["scheduled_time"]).dt.total_seconds() / 60).round(1),
        "is_cancelled": f["status"].eq("CANCELLED"),
        "terminal": f["terminal"],
        "stand": f["stand"],
        "stand_type": f["stand_type"],
        "bank": f["bank"],
        "makeup_chute": f["makeup_chute"],
        "pax_count": f["pax_count"],
        "linked_flight_id": f["linked_flight_id"],
    })
    out["is_delayed_15"] = out["delay_min"] > 15           # industry on-time-performance definition

    dep_agg = bags.groupby("flight_id").agg(
        bags_total=("bag_tag", "size"),
        bags_transfer=("bag_type", lambda s: (s == "TRANSFER").sum()),
        bags_mishandled=("is_mishandled", "sum"),
    )
    arr_agg = bags[bags["bag_type"] == "TRANSFER"].groupby("inbound_flight_id").agg(
        bags_total=("bag_tag", "size"), bags_transfer=("bag_tag", "size"),
        bags_mishandled=("is_mishandled", "sum"),
    )
    agg = pd.concat([dep_agg, arr_agg])
    out = out.join(agg, on="flight_id")
    for col in ["bags_total", "bags_transfer", "bags_mishandled"]:
        out[col] = out[col].fillna(0).astype(int)
    return out


_BAG_COLUMNS = [
    # keys
    "bag_tag", "flight_id", "inbound_flight_id", "date_key", "airline_code", "destination",
    "inbound_origin", "aircraft_type",
    # bag attributes
    "bag_type", "is_priority", "is_oversize", "weight_kg", "weight_status", "checkin_channel",
    # flight context
    "terminal", "dep_stand_type", "inbound_stand_type", "bank", "haul", "dep_body", "dep_hour",
    "std_ts", "atd_ts", "dep_delay_min", "sta_ts", "ata_ts", "inbound_delay_min",
    "sched_connection_min", "actual_connection_min", "checkin_lead_min",
    # journey timestamps
    "ts_entry", "ts_checkin", "ts_inbound_unload", "ts_transfer_input", "ts_screening",
    "ts_sorter", "ts_ebs_store", "ts_makeup_first", "ts_makeup_last", "ts_loaded", "ts_offloaded",
    "makeup_cutoff_ts",
    # process results & durations
    "screening_line", "screening_result", "sorter_result", "n_makeup_scans",
    "entry_to_screening_min", "to_sorter_min", "sorter_to_makeup_min", "time_in_bhs_min",
    "makeup_margin_min",
    # flags
    "expects_screening", "used_ebs", "is_missorted", "is_hot_loaded", "is_offloaded",
    "missing_screening_scan", "missing_sorter_scan", "missing_makeup_scan", "has_corrected_ts",
    # outcome
    "is_mishandled", "label_source", "mishandled_reason", "report_id", "reported_at",
]


def fact_bag(journey: pd.DataFrame) -> pd.DataFrame:
    j = journey.copy()
    j["date_key"] = _date_key(j["flight_date"])
    return j[_BAG_COLUMNS]


def fact_scan_event(ev: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "event_id": ev["event_id"], "bag_tag": ev["bag_tag"],
        "event_type": ev["event_type"].astype(str), "location": ev["location"].astype(str),
        "event_ts": ev["event_ts"], "date_key": _date_key(ev["event_ts"]),
        "event_hour": ev["event_ts"].dt.hour, "result_code": ev["result_code"].astype(str).replace("nan", pd.NA),
        "ts_corrected": ev["ts_corrected"],
    })


def fact_equipment_outage(out: pd.DataFrame) -> pd.DataFrame:
    o = out.copy()
    o["date_key"] = _date_key(o["start_ts"])
    o["duration_min"] = ((o["end_ts"] - o["start_ts"]).dt.total_seconds() / 60).round(1)
    return o


def build_model(c: dict[str, pd.DataFrame], journey: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "dim_date": dim_date(c["flights"], c["weather_daily"]),
        "dim_airline": c["airlines"],
        "dim_airport": c["airports"],
        "dim_aircraft": c["aircraft_types"],
        "dim_event_type": dim_event_type(),
        "fact_flight": fact_flight(c["flights"], journey),
        "fact_bag": fact_bag(journey),
        "fact_scan_event": fact_scan_event(c["scan_events"]),
        "fact_equipment_outage": fact_equipment_outage(c["equipment_outages"]),
    }
