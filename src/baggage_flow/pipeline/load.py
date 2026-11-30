"""Read the raw CSV extracts with explicit data types.

Never let pandas guess types for operational data:
* identifiers must stay strings - `bag_tag` "0812114796" would become the integer 812114796;
* timestamps are parsed with an explicit format (fast, and fails loudly on garbage);
* low-cardinality text columns become `category` (several times less memory).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TS_FORMAT = "%Y-%m-%d %H:%M:%S"

_SPECS: dict[str, dict] = {
    "airports": {"dtype": {"iata_code": str, "city": str, "country": str, "haul": str}},
    "airlines": {"dtype": {"airline_code": str, "airline_name": str, "business_model": str,
                           "numeric_code": str}},
    "aircraft_types": {"dtype": {"aircraft_type": str, "body": str}},
    "weather_daily": {"dtype": {"condition": str}, "dates": ["date"]},
    "flights": {
        "dtype": {"flight_id": str, "direction": str, "airline_code": str, "flight_number": str,
                  "origin": str, "destination": str, "aircraft_type": str, "status": str,
                  "terminal": str, "stand": str, "stand_type": str, "makeup_chute": str,
                  "bank": "Int64", "pax_count": "Int64", "linked_flight_id": str},
        "dates": ["flight_date"],
        "timestamps": ["scheduled_time", "actual_time"],
    },
    "bags": {
        "dtype": {"bag_tag": str, "flight_id": str, "bag_type": str, "inbound_flight_id": str,
                  "is_priority": bool, "is_oversize": bool, "weight_kg": float,
                  "checkin_channel": str},
    },
    "scan_events": {
        "dtype": {"event_id": "int64", "bag_tag": str, "event_type": "category",
                  "location": "category", "result_code": "category"},
        "timestamps": ["event_ts"],
    },
    "mishandled_reports": {
        "dtype": {"report_id": str, "bag_tag": str, "flight_id": str, "reason_code": str},
        "timestamps": ["reported_at"],
    },
    "equipment_outages": {
        "dtype": {"outage_id": str, "resource": str, "reason": str},
        "timestamps": ["start_ts", "end_ts"],
    },
}

TABLES = list(_SPECS)


def read_table(raw_dir: Path, name: str) -> pd.DataFrame:
    spec = _SPECS[name]
    df = pd.read_csv(Path(raw_dir) / f"{name}.csv", dtype=spec.get("dtype"))
    for col in spec.get("timestamps", []):
        df[col] = pd.to_datetime(df[col], format=TS_FORMAT)
    for col in spec.get("dates", []):
        df[col] = pd.to_datetime(df[col], format="%Y-%m-%d")
    return df


def load_raw(raw_dir: Path | str) -> dict[str, pd.DataFrame]:
    return {name: read_table(Path(raw_dir), name) for name in TABLES}
