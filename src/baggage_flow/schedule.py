"""Flight schedule, weather and flight delays - the "AODB" (airport operational database) side.

Steps
1. Turn the route network (reference.ROUTES) into *templates*: one row per recurring flight.
2. Expand templates over every day of the period -> concrete departures & arrivals.
3. Draw daily weather, then arrival / departure delays and cancellations that depend on it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import reference as ref
from .config import MINUTES_PER_DAY, SimulationConfig

NIGHTSTOP_CUTOFF = 8 * 60 + 30   # departures before 08:30 use an aircraft parked overnight


def _hhmm(value: str) -> int:
    hours, minutes = value.split(":")
    return int(hours) * 60 + int(minutes)


# --------------------------------------------------------------------------------------
# 1. Templates
# --------------------------------------------------------------------------------------
def build_templates(rng: np.random.Generator) -> pd.DataFrame:
    aircraft = ref.aircraft_types().set_index("aircraft_type")
    counters: dict[str, int] = {}
    rows = []
    for spec in ref.ROUTES:
        airline = spec["airline"]
        if "banks" in spec:
            # inside a bank departures are spread -15..+25 min around the bank time
            dep_times = [
                _hhmm(ref.BANK_TIMES[b]) + int(rng.choice(np.arange(-15, 30, 5)))
                for b in spec["banks"]
            ]
            banks = list(spec["banks"])
        else:
            dep_times = [_hhmm(t) for t in spec["times"]]
            banks = [None] * len(dep_times)
        arr_times = spec.get("arr_times")
        turn = int(aircraft.loc[spec["aircraft"], "turn_min"])

        for k, dep_min in enumerate(dep_times):
            number = counters.get(airline, 99) + 2          # outbound odd, inbound even
            counters[airline] = number
            if arr_times is not None:
                arr_min, nightstop = _hhmm(arr_times[k]), False
            elif dep_min < NIGHTSTOP_CUTOFF:
                arr_min, nightstop = None, True             # aircraft arrives the evening before
            else:
                arr_min, nightstop = dep_min - turn, False
            rows.append(
                {
                    "airline_code": airline,
                    "dep_flight_number": f"{airline}{number}",
                    "arr_flight_number": f"{airline}{number + 1}",
                    "dest": spec["dest"],
                    "aircraft_type": spec["aircraft"],
                    "dep_min_of_day": dep_min,
                    "arr_min_of_day": arr_min,
                    "nightstop": nightstop,
                    "bank": banks[k],
                    "days": spec.get("days", "1234567"),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 2. Weather
# --------------------------------------------------------------------------------------
# P(severity = 0 normal / 1 moderate / 2 severe) per month, and typical temperature.
_SEVERITY_P = {10: [0.85, 0.12, 0.03], 11: [0.75, 0.20, 0.05], 12: [0.65, 0.25, 0.10]}
_MEAN_TEMP = {10: 10.0, 11: 5.0, 12: 1.0}


def build_weather(cfg: SimulationConfig, rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range(cfg.start_date, periods=cfg.n_days, freq="D")
    rows = []
    for d in dates:
        p = _SEVERITY_P.get(d.month, [0.8, 0.15, 0.05])
        severity = int(rng.choice(3, p=p))
        temp = round(_MEAN_TEMP.get(d.month, 8.0) + rng.normal(0, 3.5), 1)
        if severity == 0:
            condition = rng.choice(["CLEAR", "CLOUDY"])
        elif severity == 1:
            condition = rng.choice(["RAIN", "FOG"] + (["LIGHT_SNOW"] if temp < 2 else []))
        else:
            condition = "SNOW" if temp < 2 else "STORM"
        precip = 0.0 if condition in ("CLEAR", "CLOUDY", "FOG") else round(rng.gamma(2, 3 + 4 * severity), 1)
        snow = round(precip * rng.uniform(0.8, 1.5), 1) if "SNOW" in condition else 0.0
        rows.append(
            {"date": d.date(), "condition": str(condition), "severity": severity,
             "temp_c": temp, "precip_mm": precip, "snow_cm": snow}
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 3. Flights
# --------------------------------------------------------------------------------------
def _stand_ids(is_contact: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    contact = np.char.add("C", np.char.zfill(rng.integers(1, 19, len(is_contact)).astype(str), 2))
    remote = np.char.add("R", np.char.zfill(rng.integers(1, 25, len(is_contact)).astype(str), 2))
    return np.where(is_contact, contact, remote)


def _delay_mixture(n, rng, on_time_p, on_time_mu, on_time_sd, late_mean):
    """Most flights are roughly on time; the rest get a long-tailed (exponential) delay."""
    on_time = rng.random(n) < on_time_p
    return np.where(on_time, rng.normal(on_time_mu, on_time_sd, n), rng.exponential(late_mean))


def build_flights(cfg: SimulationConfig, rng: np.random.Generator):
    """Return (departures, arrivals, weather). Times are internal float minutes."""
    templates = build_templates(rng)
    weather = build_weather(cfg, rng)
    airports = ref.airports().set_index("iata_code")
    airlines = ref.airlines().set_index("airline_code")
    aircraft = ref.aircraft_types().set_index("aircraft_type")

    dates = pd.date_range(cfg.start_date, periods=cfg.n_days, freq="D")
    dep_rows, arr_rows = [], []
    for day_idx, d in enumerate(dates):
        day_start = (day_idx + 1) * MINUTES_PER_DAY      # +1: internal clock starts a day early
        for t in templates.itertuples(index=False):
            if str(d.isoweekday()) not in t.days:
                continue
            ymd = d.strftime("%Y%m%d")
            dep_id = f"{t.dep_flight_number}_{ymd}"
            arr_id = f"{t.arr_flight_number}_{ymd}"
            linked_arr = None
            if t.nightstop:
                # evening arrival that brings the aircraft for tomorrow morning (not linked)
                if day_idx > 0:
                    prev = dates[day_idx - 1].strftime("%Y%m%d")
                    arr_rows.append({"flight_id": f"{t.arr_flight_number}_{prev}",
                                     "flight_date": dates[day_idx - 1].date(),
                                     "airline_code": t.airline_code,
                                     "flight_number": t.arr_flight_number,
                                     "origin": t.dest, "aircraft_type": t.aircraft_type,
                                     "sta_min": day_start - MINUTES_PER_DAY + rng.integers(21 * 60 + 45, 23 * 60 + 30)})
            else:
                linked_arr = arr_id
                arr_rows.append({"flight_id": arr_id, "flight_date": d.date(),
                                 "airline_code": t.airline_code, "flight_number": t.arr_flight_number,
                                 "origin": t.dest, "aircraft_type": t.aircraft_type,
                                 "sta_min": day_start + t.arr_min_of_day})
            dep_rows.append({"flight_id": dep_id, "flight_date": d.date(),
                             "airline_code": t.airline_code, "flight_number": t.dep_flight_number,
                             "destination": t.dest, "aircraft_type": t.aircraft_type,
                             "bank": t.bank, "std_min": day_start + t.dep_min_of_day,
                             "inbound_flight_id": linked_arr})

    dep = pd.DataFrame(dep_rows)
    arr = pd.DataFrame(arr_rows)
    sev_by_date = weather.set_index("date")["severity"]
    cond_by_date = weather.set_index("date")["condition"]

    # ---------------- arrivals: delay & cancellation ----------------
    arr = arr.join(aircraft[["body", "seats"]], on="aircraft_type")
    arr["weather_severity"] = arr["flight_date"].map(sev_by_date).fillna(0).astype(int).values
    hour = ((arr["sta_min"] % MINUTES_PER_DAY) // 60).to_numpy()
    sev = arr["weather_severity"].to_numpy()
    is_long = arr["origin"].map(airports["haul"]).eq("LONG").to_numpy()
    late_mean = 16 + 12 * sev + 0.6 * np.maximum(0, hour - 8)      # delays build up during the day
    delay = _delay_mixture(len(arr), rng, 0.62, -4, 6, late_mean)
    delay = np.where(is_long, delay + rng.normal(-6, 12, len(arr)), delay)   # long haul: more spread
    arr["arr_delay_min"] = np.clip(delay, -30, 400).round(1)
    p_cancel = 0.006 + 0.02 * (sev == 2)
    arr["is_cancelled"] = rng.random(len(arr)) < p_cancel
    arr["ata_min"] = np.where(arr["is_cancelled"], np.nan, arr["sta_min"] + arr["arr_delay_min"])

    # ---------------- departures: delay & cancellation ----------------
    dep = dep.join(aircraft[["body", "seats", "turn_min", "min_turn_min"]], on="aircraft_type")
    dep["weather_severity"] = dep["flight_date"].map(sev_by_date).fillna(0).astype(int).values
    dep["weather_condition"] = dep["flight_date"].map(cond_by_date).values
    hour = ((dep["std_min"] % MINUTES_PER_DAY) // 60).to_numpy()
    sev = dep["weather_severity"].to_numpy()
    own = _delay_mixture(len(dep), rng, 0.66, 1, 4, 12 + 10 * sev + 0.5 * np.maximum(0, hour - 8))
    own = np.maximum(own, -3)

    # reactionary delay: a late inbound aircraft delays the outbound flight, minus turn slack
    inbound = arr.set_index("flight_id")
    in_delay = dep["inbound_flight_id"].map(inbound["arr_delay_min"]).fillna(0).to_numpy()
    in_cancel = dep["inbound_flight_id"].map(inbound["is_cancelled"]).fillna(False).astype(bool).to_numpy()
    slack = (dep["turn_min"] - dep["min_turn_min"]).to_numpy()
    reactionary = np.maximum(0, in_delay - slack)
    deicing = np.where(dep["weather_condition"].isin(["SNOW", "LIGHT_SNOW"]), rng.uniform(8, 25, len(dep)), 0)
    dep["reactionary_delay_min"] = reactionary.round(1)
    dep["dep_delay_min"] = np.clip(np.maximum(own, reactionary) + deicing, -5, 400).round(1)
    dep["is_cancelled"] = in_cancel | (rng.random(len(dep)) < 0.004)
    dep["atd_min"] = np.where(dep["is_cancelled"], np.nan, dep["std_min"] + dep["dep_delay_min"])

    # ---------------- stands, terminals, make-up chutes ----------------
    model = dep["airline_code"].map(airlines["business_model"])
    p_contact = model.map({"NETWORK": 0.75, "LOW_COST": 0.25, "LEISURE": 0.3}).to_numpy()
    p_contact = np.where(dep["body"].eq("WIDE"), 0.95, p_contact)
    dep["stand_type"] = np.where(rng.random(len(dep)) < p_contact, "CONTACT", "REMOTE")
    dep["stand"] = _stand_ids(dep["stand_type"].eq("CONTACT").to_numpy(), rng)
    dep["terminal"] = np.where(dep["destination"].map(airports["is_schengen"]), "T2", "T1")
    t2 = dep["terminal"].eq("T2").to_numpy()
    chute = np.where(t2, rng.integers(1, 29, len(dep)), rng.integers(29, 43, len(dep)))
    dep["makeup_chute"] = np.char.add("MU", np.char.zfill(chute.astype(str), 2))

    # arrivals linked to a departure share its stand (same aircraft); others get their own
    stand_of = dep.dropna(subset=["inbound_flight_id"]).set_index("inbound_flight_id")
    arr["stand"] = arr["flight_id"].map(stand_of["stand"])
    arr["stand_type"] = arr["flight_id"].map(stand_of["stand_type"])
    missing = arr["stand"].isna().to_numpy()
    own_contact = rng.random(missing.sum()) < 0.6
    arr.loc[missing, "stand_type"] = np.where(own_contact, "CONTACT", "REMOTE")
    arr.loc[missing, "stand"] = _stand_ids(own_contact, rng)
    arr["terminal"] = np.where(arr["origin"].map(airports["is_schengen"]), "T2", "T1")

    return dep, arr, weather
