"""KPI definitions and reusable aggregations.

One place defines every metric, so the notebook, the Tableau marts and any later report
compute *the same* number. KPIs follow airline-industry conventions where they exist:

* MBR - Mishandled Bag Rate per 1,000 passengers (the industry headline metric)
* mishandled rate per bag (local / transfer)
* OTP15 - on-time performance: share of flights departing/arriving <= 15 min late
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CONNECTION_BINS = [0, 45, 60, 75, 90, 120, 180, 300]
INBOUND_DELAY_BINS = [-60, 0, 15, 30, 60, 500]
INBOUND_DELAY_LABELS = ["early / on time", "1-15 min", "16-30 min", "31-60 min", "> 60 min"]
CHECKIN_LEAD_BINS = [40, 45, 50, 60, 75, 90, 120, 240]


def load_model(processed_dir: Path | str) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_parquet(p) for p in sorted(Path(processed_dir).glob("*.parquet"))}


# ------------------------------------------------------------------------------ statistics
def wilson_ci(events, n, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """95 % Wilson confidence interval for a proportion.

    Better than `p ± 1.96·sqrt(p(1-p)/n)` for small rates and small groups - it never goes
    below 0 and stays sensible when there are only a few events.
    """
    events, n = np.asarray(events, float), np.asarray(n, float)
    p = np.divide(events, n, out=np.zeros_like(events), where=n > 0)
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    lo, hi = np.clip(centre - half, 0, 1), np.clip(centre + half, 0, 1)
    # exact bounds at the edges (avoid 0.9999999 from floating-point rounding)
    return np.where(events == 0, 0.0, lo), np.where(events == n, 1.0, hi)


def rate_table(df: pd.DataFrame, by, target: str = "is_mishandled") -> pd.DataFrame:
    """Rate of `target` per group with count and 95 % CI."""
    g = df.groupby(by, observed=True)[target].agg(n="size", events="sum").reset_index()
    g["rate"] = g["events"] / g["n"]
    g["ci_low"], g["ci_high"] = wilson_ci(g["events"], g["n"])
    return g


# ------------------------------------------------------------------------------ headline KPIs
def kpi_summary(m: dict[str, pd.DataFrame]) -> pd.Series:
    b, f, o = m["fact_bag"], m["fact_flight"], m["fact_equipment_outage"]
    dep = f[(f["direction"] == "DEP") & ~f["is_cancelled"]]
    arr = f[(f["direction"] == "ARR") & ~f["is_cancelled"]]
    trf = b["bag_type"] == "TRANSFER"
    sorted_bags = b["sorter_result"].notna()
    return pd.Series({
        "departures operated": len(dep),
        "passengers": int(dep["pax_count"].sum()),
        "checked bags": len(b),
        "transfer share": trf.mean(),
        "mishandled bags": int(b["is_mishandled"].sum()),
        "MBR (per 1,000 pax)": b["is_mishandled"].sum() / dep["pax_count"].sum() * 1000,
        "mishandled rate - all": b["is_mishandled"].mean(),
        "mishandled rate - local": b.loc[~trf, "is_mishandled"].mean(),
        "mishandled rate - transfer": b.loc[trf, "is_mishandled"].mean(),
        "OTP15 departures": 1 - dep["is_delayed_15"].mean(),
        "OTP15 arrivals": 1 - arr["is_delayed_15"].mean(),
        "median time in BHS (min)": b["time_in_bhs_min"].median(),
        "p90 time in BHS (min)": b["time_in_bhs_min"].quantile(0.9),
        "tag read rate (ATR)": (b.loc[sorted_bags, "sorter_result"] == "ATR_READ").mean(),
        "mis-sort rate": b["is_missorted"].mean(),
        "equipment outages": len(o),
        "outage hours": o["duration_min"].sum() / 60,
    })


def daily_kpis(m: dict[str, pd.DataFrame]) -> pd.DataFrame:
    b, f, d = m["fact_bag"], m["fact_flight"], m["dim_date"]
    dep = f[(f["direction"] == "DEP") & ~f["is_cancelled"]]
    bag_day = b.groupby("date_key").agg(
        bags=("bag_tag", "size"), transfer_bags=("bag_type", lambda s: (s == "TRANSFER").sum()),
        mishandled=("is_mishandled", "sum"),
        mishandled_transfer=("is_mishandled", lambda s: s[b.loc[s.index, "bag_type"] == "TRANSFER"].sum()),
        median_time_in_bhs_min=("time_in_bhs_min", "median"),
    )
    flight_day = dep.groupby("date_key").agg(
        departures=("flight_id", "size"), pax=("pax_count", "sum"),
        otp15_dep=("is_delayed_15", lambda s: 1 - s.mean()), avg_dep_delay_min=("delay_min", "mean"),
    )
    out = d.set_index("date_key").join(flight_day).join(bag_day).reset_index()
    out["mishandled_rate"] = out["mishandled"] / out["bags"]
    out["mbr_per_1000_pax"] = out["mishandled"] / out["pax"] * 1000
    return out


# ------------------------------------------------------------------------------ helpers
def outage_exposure(b: pd.DataFrame, outages: pd.DataFrame, after_min: int = 30) -> pd.Series:
    """True if the bag passed the failed resource during an outage (or the backlog after it)."""
    exposed = np.zeros(len(b), dtype=bool)
    tail = pd.Timedelta(minutes=after_min)
    for o in outages.itertuples(index=False):
        if o.resource == "SORTER":
            ts = b["ts_sorter"]
        else:
            ts = b["ts_screening"].where(b["screening_line"] == o.resource)
        exposed |= ((ts >= o.start_ts) & (ts <= o.end_ts + tail)).to_numpy()
    return pd.Series(exposed, index=b.index, name="outage_exposed")


def add_buckets(b: pd.DataFrame) -> pd.DataFrame:
    """Readable bins used across the analysis and the marts."""
    b = b.copy()
    b["connection_bucket"] = pd.cut(b["sched_connection_min"], CONNECTION_BINS)
    b["inbound_delay_bucket"] = pd.cut(b["inbound_delay_min"], INBOUND_DELAY_BINS, labels=INBOUND_DELAY_LABELS)
    b["checkin_lead_bucket"] = pd.cut(b["checkin_lead_min"], CHECKIN_LEAD_BINS)
    return b


# ------------------------------------------------------------------------------ Tableau marts
def build_marts(m: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Small, pre-aggregated tables for the dashboard (Tableau Public works best with
    tidy, already-aggregated extracts)."""
    b = add_buckets(m["fact_bag"])
    b["outage_exposed"] = outage_exposure(b, m["fact_equipment_outage"])
    d = m["dim_date"][["date_key", "date", "weather_condition", "weather_severity", "is_holiday_peak"]]

    trf = b[b["bag_type"] == "TRANSFER"]
    conn = rate_table(trf, ["connection_bucket", "inbound_delay_bucket"])
    conn["connection_bucket"] = conn["connection_bucket"].astype(str)
    conn["inbound_delay_bucket"] = conn["inbound_delay_bucket"].astype(str)

    hourly = (b.assign(entry_hour=b["ts_entry"].dt.floor("h"))
              .groupby(["entry_hour", "bag_type"])
              .agg(bags=("bag_tag", "size"), mishandled=("is_mishandled", "sum"),
                   median_entry_to_screening_min=("entry_to_screening_min", "median"),
                   median_time_in_bhs_min=("time_in_bhs_min", "median"))
              .reset_index())

    root = (b[b["is_mishandled"]].groupby(["date_key", "airline_code", "bag_type", "mishandled_reason"])
            .size().rename("bags").reset_index().merge(d, on="date_key"))

    flights = m["fact_flight"].merge(m["dim_airline"][["airline_code", "airline_name"]], on="airline_code")
    flights["mishandled_rate"] = flights["bags_mishandled"] / flights["bags_total"].replace(0, np.nan)

    slim_cols = ["bag_tag", "flight_id", "date_key", "airline_code", "destination", "bag_type",
                 "is_priority", "is_oversize", "terminal", "haul", "bank", "dep_hour",
                 "sched_connection_min", "inbound_delay_min", "checkin_lead_min",
                 "screening_result", "sorter_result", "time_in_bhs_min", "outage_exposed",
                 "is_mishandled", "mishandled_reason"]
    return {
        "mart_daily_kpis": daily_kpis(m),
        "mart_connection_risk": conn,
        "mart_hourly_flow": hourly,
        "mart_root_cause": root,
        "mart_flights": flights,
        "mart_bags": b[slim_cols].merge(d, on="date_key"),
    }
