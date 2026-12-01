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
def _labelled_bins(values: pd.Series, edges: list, labels: list[str]) -> tuple[pd.Series, pd.Series]:
    """Readable bucket label + numeric sort key (Tableau sorts text alphabetically otherwise)."""
    cat = pd.cut(values, edges, labels=labels)
    return cat.astype(str).replace("nan", pd.NA), cat.cat.codes.replace(-1, pd.NA).add(1).astype("Int64")


def bank_label(bank: pd.Series) -> pd.Series:
    """Bank number as text, "no bank" for flights outside the connection banks.

    `fillna` on a string dtype rather than replacing "<NA>": from pandas 3 `astype(str)` keeps
    missing values missing, so a text replacement silently leaves them empty in the CSV.
    """
    return bank.astype("Int64").astype("string").fillna("no bank")


CONNECTION_LABELS = ["< 45", "45-60", "60-75", "75-90", "90-120", "120-180", "180-300"]
CHECKIN_LABELS = ["40-45", "45-50", "50-60", "60-75", "75-90", "90-120", "120-240"]


def build_marts(m: dict[str, pd.DataFrame], risk_scores: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Two tidy tables for Tableau, related on `flight_id`:

    * tableau_bags    - one row per bag (all filters, buckets, outcome, December risk score)
    * tableau_flights - one row per flight movement (passengers for MBR, delays for OTP)

    Booleans are exported as 0/1 so that SUM() counts them and AVG() gives a rate.
    """
    b = m["fact_bag"]
    d = m["dim_date"][["date_key", "date", "day_name", "weather_condition", "weather_severity", "is_holiday_peak"]]
    airlines = m["dim_airline"][["airline_code", "airline_name", "business_model"]]
    airports = m["dim_airport"][["iata_code", "city", "country"]]
    exposed = outage_exposure(b, m["fact_equipment_outage"])

    t = pd.DataFrame({
        "bag_tag": b["bag_tag"], "flight_id": b["flight_id"], "date_key": b["date_key"],
        "airline_code": b["airline_code"], "destination": b["destination"], "haul": b["haul"],
        "bag_type": b["bag_type"],
        "is_transfer": b["bag_type"].eq("TRANSFER").astype(int), "is_priority": b["is_priority"].astype(int),
        "is_oversize": b["is_oversize"].astype(int), "terminal": b["terminal"],
        "bank": bank_label(b["bank"]),
        "dep_hour": b["dep_hour"], "scheduled_departure": b["std_ts"],
        "sched_connection_min": b["sched_connection_min"], "inbound_delay_min": b["inbound_delay_min"],
        "checkin_lead_min": b["checkin_lead_min"], "screening_line": b["screening_line"],
        "screening_result": b["screening_result"], "sorter_result": b["sorter_result"],
        "time_in_bhs_min": b["time_in_bhs_min"], "outage_exposed": exposed.astype(int).to_numpy(),
        "mishandled": b["is_mishandled"].astype(int), "mishandled_reason": b["mishandled_reason"],
    })
    t["connection_bucket"], t["connection_bucket_order"] = _labelled_bins(t["sched_connection_min"], CONNECTION_BINS, CONNECTION_LABELS)
    t["inbound_delay_bucket"], t["inbound_delay_order"] = _labelled_bins(t["inbound_delay_min"], INBOUND_DELAY_BINS, INBOUND_DELAY_LABELS)
    t["checkin_lead_bucket"], t["checkin_lead_order"] = _labelled_bins(t["checkin_lead_min"], CHECKIN_LEAD_BINS, CHECKIN_LABELS)
    t = t.merge(d, on="date_key", how="left")
    t["is_holiday_peak"] = t["is_holiday_peak"].astype(int)
    t["week_start"] = t["date"] - pd.to_timedelta(t["date"].dt.weekday, unit="D")
    t = t.merge(airlines[["airline_code", "airline_name"]], on="airline_code", how="left")
    t = t.merge(airports.rename(columns={"iata_code": "destination", "city": "destination_city",
                                         "country": "destination_country"}), on="destination", how="left")

    if risk_scores is not None:
        rs = risk_scores[["bag_tag", "risk_score", "risk_band"]].copy()
        rs["risk_band"] = rs["risk_band"].astype(str)
        t = t.merge(rs, on="bag_tag", how="left")
        t["risk_band_order"] = t["risk_band"].map({"low": 1, "elevated": 2, "high": 3, "critical": 4}).astype("Int64")
        t["is_test_period"] = t["risk_score"].notna().astype(int)

    f = m["fact_flight"]
    flights = pd.DataFrame({
        "flight_id": f["flight_id"], "direction": f["direction"], "flight_number": f["flight_number"],
        "airline_code": f["airline_code"], "airport_code": f["airport_code"], "scheduled_time": f["scheduled_ts"],
        "date_key": f["date_key"], "delay_min": f["delay_min"], "is_cancelled": f["is_cancelled"].astype(int),
        # null for cancelled flights so that AVG() gives on-time performance of operated flights
        "on_time_15": (~f["is_delayed_15"]).astype(int).where(~f["is_cancelled"]),
        "pax_count": f["pax_count"], "bags_total": f["bags_total"], "bags_mishandled": f["bags_mishandled"],
    })
    flights = (flights.merge(airlines, on="airline_code", how="left")
               .merge(airports.rename(columns={"iata_code": "airport_code", "city": "airport_city"})[["airport_code", "airport_city"]],
                      on="airport_code", how="left")
               .merge(d[["date_key", "date"]], on="date_key", how="left"))
    return {"tableau_bags": t, "tableau_flights": flights}
