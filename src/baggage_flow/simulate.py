"""Run the whole simulation and export the raw "source system" files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import reference as ref
from .bags import generate_bags
from .config import SimulationConfig, minutes_to_timestamp
from .events import build_mishandled_reports, build_scan_events
from .flow import simulate_flow
from .quality import dirty_bags, dirty_flights, dirty_reports, dirty_scan_events
from .schedule import build_flights


def run_simulation(cfg: SimulationConfig) -> dict[str, pd.DataFrame]:
    """Simulate and return clean internal tables (times in float minutes)."""
    rng = cfg.rng()
    dep, arr, weather = build_flights(cfg, rng)
    bags = generate_bags(cfg, rng, dep, arr)
    bags["inbound_stand"] = np.where(
        bags["is_transfer"], arr["stand"].to_numpy()[bags["arr_idx"].clip(lower=0)], None
    )
    journeys, outages = simulate_flow(cfg, rng, bags, dep, arr)
    events = build_scan_events(journeys, dep, rng)
    reports = build_mishandled_reports(journeys, dep, rng)
    return {"departures": dep, "arrivals": arr, "weather": weather, "journeys": journeys,
            "outages": outages, "events": events, "reports": reports}


# ------------------------------------------------------------------------------ export
def to_raw_tables(sim: dict[str, pd.DataFrame], cfg: SimulationConfig) -> dict[str, pd.DataFrame]:
    """Shape the simulation into the raw extracts an analyst would receive."""
    ts = lambda x: minutes_to_timestamp(x, cfg).to_numpy()  # noqa: E731
    dep, arr = sim["departures"], sim["arrivals"]

    flights = pd.concat([
        pd.DataFrame({
            "flight_id": dep["flight_id"], "flight_date": dep["flight_date"], "direction": "DEP",
            "airline_code": dep["airline_code"], "flight_number": dep["flight_number"],
            "origin": ref.HUB, "destination": dep["destination"], "aircraft_type": dep["aircraft_type"],
            "scheduled_time": ts(dep["std_min"]), "actual_time": ts(dep["atd_min"]),
            "status": np.where(dep["is_cancelled"], "CANCELLED", "OPERATED"),
            "terminal": dep["terminal"], "stand": dep["stand"], "stand_type": dep["stand_type"],
            "makeup_chute": dep["makeup_chute"], "bank": dep["bank"].astype("Int64"),
            "pax_count": dep["pax_count"].astype("Int64"), "linked_flight_id": dep["inbound_flight_id"],
        }),
        pd.DataFrame({
            "flight_id": arr["flight_id"], "flight_date": arr["flight_date"], "direction": "ARR",
            "airline_code": arr["airline_code"], "flight_number": arr["flight_number"],
            "origin": arr["origin"], "destination": ref.HUB, "aircraft_type": arr["aircraft_type"],
            "scheduled_time": ts(arr["sta_min"]), "actual_time": ts(arr["ata_min"]),
            "status": np.where(arr["is_cancelled"], "CANCELLED", "OPERATED"),
            "terminal": arr["terminal"], "stand": arr["stand"], "stand_type": arr["stand_type"],
        }),
    ], ignore_index=True).sort_values(["scheduled_time", "flight_id"], ignore_index=True)

    j = sim["journeys"]
    bags = pd.DataFrame({
        "bag_tag": j["bag_tag"], "flight_id": j["flight_id"],
        "bag_type": np.where(j["is_transfer"], "TRANSFER", "LOCAL"),
        "inbound_flight_id": j["inbound_flight_id"], "is_priority": j["is_priority"],
        "is_oversize": j["is_oversize"], "weight_kg": j["weight_kg"],
        "checkin_channel": j["checkin_channel"],
    })

    ev = sim["events"]
    events = pd.DataFrame({
        "bag_tag": ev["bag_tag"], "event_type": ev["event_type"], "location": ev["location"],
        "event_ts": ts(ev["event_min"]), "result_code": ev["result_code"],
    })

    rep = sim["reports"]
    reports = pd.DataFrame({
        "report_id": rep["report_id"], "bag_tag": rep["bag_tag"], "flight_id": rep["flight_id"],
        "reason_code": rep["reason_code"], "reported_at": ts(rep["reported_min"]),
    })

    out = sim["outages"].sort_values("start_min", ignore_index=True)
    outages = pd.DataFrame({
        "outage_id": [f"OUT{i:04d}" for i in range(1, len(out) + 1)],
        "resource": out["resource"], "start_ts": ts(out["start_min"]), "end_ts": ts(out["end_min"]),
        "capacity_factor": out["capacity_factor"], "reason": out["reason"],
    })

    if cfg.inject_data_quality_issues:
        rng = np.random.default_rng(cfg.seed + 1)
        flights = dirty_flights(flights, rng)
        bags = dirty_bags(bags, rng)
        events = dirty_scan_events(events, rng)
        reports = dirty_reports(reports, rng)

    events.insert(0, "event_id", np.arange(1, len(events) + 1))
    return {
        "airports": ref.airports(), "airlines": ref.airlines(), "aircraft_types": ref.aircraft_types(),
        "weather_daily": sim["weather"], "flights": flights, "bags": bags, "scan_events": events,
        "mishandled_reports": reports, "equipment_outages": outages,
    }


def truth_table(sim: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bag-level ground truth (queue waits, root causes...). NOT something an airport would
    have - kept only to validate the data pipeline in later stages. Never use it as a feature."""
    cols = ["bag_tag", "flight_id", "is_transfer", "screening_resource", "screening_level",
            "screen_wait_min", "sorter_wait_min", "atr_read", "used_ebs", "missort", "hot_loaded",
            "tag_lost", "weight_offload", "is_loaded", "is_mishandled", "mishandled_reason"]
    return sim["journeys"][cols].copy()


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)


def sample_tables(tables: dict[str, pd.DataFrame], n_days: int = 3) -> dict[str, pd.DataFrame]:
    """First `n_days` of operations - small enough to version in git and inspect by eye."""
    f = tables["flights"]
    days = sorted(f["flight_date"].unique())[:n_days]
    flights = f[f["flight_date"].isin(days)]
    dep_ids = set(flights.loc[flights["direction"] == "DEP", "flight_id"])
    bags = tables["bags"][tables["bags"]["flight_id"].isin(dep_ids)]
    tags = set(bags["bag_tag"])
    last = pd.Timestamp(days[-1]) + pd.Timedelta(days=1)
    out = dict(tables)
    out.update(
        flights=flights, bags=bags,
        scan_events=tables["scan_events"][tables["scan_events"]["bag_tag"].isin(tags)],
        mishandled_reports=tables["mishandled_reports"][tables["mishandled_reports"]["bag_tag"].isin(tags)],
        weather_daily=tables["weather_daily"][tables["weather_daily"]["date"].isin(days)],
        equipment_outages=tables["equipment_outages"][tables["equipment_outages"]["start_ts"] < last],
    )
    return out
