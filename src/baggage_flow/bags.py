"""Passengers and checked bags.

For every operating departure we draw how many passengers fly, how many bags they check in,
which of those bags are *transfer* bags (arriving on another inbound flight) and, for local
bags, when the passenger dropped the bag at check-in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import reference as ref
from .config import SimulationConfig

# checked bags per passenger, by business model and haul
_BAGS_PER_PAX = {
    ("NETWORK", "SHORT"): 0.50, ("NETWORK", "MEDIUM"): 0.70, ("NETWORK", "LONG"): 1.15,
    ("LOW_COST", "SHORT"): 0.30, ("LOW_COST", "MEDIUM"): 0.35, ("LOW_COST", "LONG"): 0.40,
    ("LEISURE", "SHORT"): 0.85, ("LEISURE", "MEDIUM"): 0.95, ("LEISURE", "LONG"): 1.10,
}
# Minimum Connection Time at the hub (minutes) - connections shorter than this are not sold
MCT_SCHENGEN = 35
MCT_OTHER = 45
MAX_CONNECTION = 300


def _is_holiday_peak(dates: pd.Series) -> np.ndarray:
    d = pd.to_datetime(dates)
    return ((d.dt.month == 12) & (d.dt.day >= 19)).to_numpy()


def _connection_weight(conn_min: np.ndarray) -> np.ndarray:
    """How attractive a connection is to book: peaks around ~70 min, long tail to 5 h."""
    x = conn_min / 60.0
    return x**2 * np.exp(-conn_min / 35.0)


def generate_bags(cfg: SimulationConfig, rng: np.random.Generator,
                  dep: pd.DataFrame, arr: pd.DataFrame) -> pd.DataFrame:
    airports = ref.airports().set_index("iata_code")
    airlines = ref.airlines().set_index("airline_code")

    # ---------------- passengers & bag counts per departure ----------------
    model = dep["airline_code"].map(airlines["business_model"]).to_numpy()
    haul = dep["destination"].map(airports["haul"]).to_numpy()
    holiday = _is_holiday_peak(dep["flight_date"])
    # load factor ~ Beta: mean ~0.82 normally, ~0.90 in the Christmas peak
    lf = np.where(holiday, rng.beta(12, 1.3, len(dep)), rng.beta(8.2, 1.8, len(dep)))
    lf = np.where(model == "LOW_COST", np.minimum(1, lf + 0.05), lf)
    pax = np.where(dep["is_cancelled"], 0, np.round(dep["seats"].to_numpy() * lf)).astype(int)
    dep["pax_count"] = pax
    dep["load_factor"] = np.where(dep["is_cancelled"], np.nan, (pax / dep["seats"]).round(3))

    rate = np.array([_BAGS_PER_PAX[(m, h)] for m, h in zip(model, haul)])
    rate = rate * np.where(holiday, 1.15, 1.0)
    n_bags = rng.poisson(pax * rate)
    share = dep["airline_code"].map(airlines["transfer_share"]).to_numpy()
    n_trf = rng.binomial(n_bags, share)

    # ---------------- pick inbound flights for transfer bags ----------------
    alliance = set(airlines.index[airlines["alliance_member"]])
    arr_ok = arr[~arr["is_cancelled"] & arr["airline_code"].isin(alliance)]
    arr_by_date = {d: g for d, g in arr_ok.groupby("flight_date")}
    arr_pos = pd.Series(np.arange(len(arr)), index=arr["flight_id"])
    schengen = airports["is_schengen"]

    trf_dep_idx, trf_arr_idx = [], []
    for j in np.flatnonzero(n_trf > 0):
        row = dep.iloc[j]
        cands = arr_by_date.get(row["flight_date"])
        if cands is None:
            n_trf[j] = 0
            continue
        conn = row["std_min"] - cands["sta_min"].to_numpy()
        both_schengen = schengen[row["destination"]] & cands["origin"].map(schengen).to_numpy()
        mct = np.where(both_schengen, MCT_SCHENGEN, MCT_OTHER)
        ok = (conn >= mct) & (conn <= MAX_CONNECTION) & (cands["origin"].to_numpy() != row["destination"])
        if not ok.any():
            n_trf[j] = 0
            continue
        w = _connection_weight(conn[ok]) * cands["seats"].to_numpy()[ok]
        chosen = rng.choice(cands["flight_id"].to_numpy()[ok], size=n_trf[j], p=w / w.sum())
        trf_dep_idx.append(np.full(n_trf[j], j))
        trf_arr_idx.append(arr_pos[chosen].to_numpy())

    n_local = n_bags - n_trf
    local_dep_idx = np.repeat(np.arange(len(dep)), n_local)
    trf_dep_idx = np.concatenate(trf_dep_idx) if trf_dep_idx else np.array([], dtype=int)
    trf_arr_idx = np.concatenate(trf_arr_idx) if trf_arr_idx else np.array([], dtype=int)

    bags = pd.DataFrame({
        "dep_idx": np.concatenate([local_dep_idx, trf_dep_idx]).astype(int),
        "arr_idx": np.concatenate([np.full(len(local_dep_idx), -1), trf_arr_idx]).astype(int),
    })
    bags["is_transfer"] = bags["arr_idx"] >= 0
    bags = bags.sort_values(["dep_idx", "is_transfer"], kind="stable").reset_index(drop=True)
    n = len(bags)
    d = dep.iloc[bags["dep_idx"].to_numpy()]
    bags["flight_id"] = d["flight_id"].to_numpy()
    bags["inbound_flight_id"] = np.where(
        bags["is_transfer"], arr["flight_id"].to_numpy()[bags["arr_idx"].clip(lower=0)], None
    )

    # ---------------- bag tag: 10-digit IATA licence plate ----------------
    # '0' + 3-digit airline numeric code + 6-digit serial number
    numeric = d["airline_code"].map(airlines["numeric_code"]).to_numpy()
    serial = bags.groupby(d["airline_code"].to_numpy()).cumcount().to_numpy() + 100_000
    serial = (serial + rng.integers(0, 50_000)) % 1_000_000
    bags["bag_tag"] = np.char.add(np.char.add("0", numeric.astype(str)),
                                  np.char.zfill(serial.astype(str), 6))

    # ---------------- bag attributes ----------------
    b_model = d["airline_code"].map(airlines["business_model"]).to_numpy()
    b_haul = d["destination"].map(airports["haul"]).to_numpy()
    p_prio = np.select([b_model != "NETWORK", b_haul == "LONG"], [0.03, 0.18], 0.12)
    bags["is_priority"] = rng.random(n) < p_prio
    weight = rng.normal(15.5, 4.5, n) + np.where(b_haul == "LONG", 2.0, 0.0)
    bags["weight_kg"] = np.clip(weight, 2.5, 32).round(1)
    month = pd.to_datetime(d["flight_date"]).dt.month.to_numpy()
    bags["is_oversize"] = rng.random(n) < np.where(month == 12, 0.05, 0.03)   # skis, golf, prams

    # ---------------- check-in (local bags only) ----------------
    local = ~bags["is_transfer"].to_numpy()
    std = d["std_min"].to_numpy()
    close = np.where(b_haul == "LONG", 60, 40)               # check-in closes X min before STD
    scale = np.select([b_haul == "LONG", b_haul == "MEDIUM"], [45, 32], 28)
    lead = close + rng.gamma(2.0, scale, n)
    lead = np.minimum(lead, np.where(b_haul == "LONG", 240, 180))
    bags["checkin_min"] = np.where(local, std - lead, np.nan)

    sbd_p = np.where(b_model == "NETWORK", 0.45, 0.30)
    is_sbd = rng.random(n) < sbd_p
    bags["checkin_channel"] = np.where(local, np.where(is_sbd, "SELF_BAG_DROP", "COUNTER"), None)
    desk = np.char.zfill(rng.integers(1, 25, n).astype(str), 2)
    loc = np.char.add(np.char.add(d["terminal"].to_numpy().astype(str),
                                  np.where(is_sbd, "-SBD-", "-CKI-")), desk)
    bags["checkin_location"] = np.where(local, loc, None)
    return bags
