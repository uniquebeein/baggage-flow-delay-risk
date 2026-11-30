"""Turn simulated bag journeys into the raw records a real airport would have:

* scan_events          - one row per scan of a bag tag (baggage reconciliation / BHS logs)
* mishandled_reports   - claims filed at the destination when a bag did not arrive
                         (in reality: WorldTracer-style "AHL" files)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import reference as ref
from .flow import P_FALSE_REPORT, P_UNREPORTED


def build_scan_events(b: pd.DataFrame, dep: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    d = dep.iloc[b["dep_idx"].to_numpy()]
    n = len(b)
    chutes = d["makeup_chute"].to_numpy()
    stand = d["stand"].to_numpy()
    wrong_chute = np.char.add("MU", np.char.zfill(rng.integers(1, 43, n).astype(str), 2))
    wrong_chute = np.where(wrong_chute == chutes, "MU43", wrong_chute)
    atr_unit = np.char.add("ATR_0", rng.integers(1, 5, n).astype(str))
    trf_input = np.char.add("TRF-IN-", rng.integers(1, 3, n).astype(str))

    frames = []

    def add(mask, event_type, t, location, result=None):
        mask = np.asarray(mask, dtype=bool)
        frames.append(pd.DataFrame({
            "bag_tag": b["bag_tag"].to_numpy()[mask],
            "event_type": event_type,
            "location": np.asarray(location, dtype=object)[mask] if np.ndim(location) else location,
            "event_min": np.asarray(t, dtype=float)[mask],
            "result_code": (np.asarray(result, dtype=object)[mask] if np.ndim(result) else result),
        }))

    local = ~b["is_transfer"].to_numpy()
    trf = ~local
    add(local, "CHECKIN", b["checkin_min"], b["checkin_location"], b["checkin_channel"])
    add(trf, "INBOUND_UNLOAD", b["t_unload"], b["inbound_stand"])
    add(trf, "TRANSFER_INPUT", b["t_trf_input"], trf_input)
    screened = b["t_screen"].notna().to_numpy()
    add(screened, "SCREENING", b["t_screen"], b["screening_resource"],
        np.char.add(b["screening_level"].fillna("").to_numpy().astype(str), "_CLEAR"))
    sorted_ = b["t_sorted"].notna().to_numpy()
    add(sorted_, "SORTER", b["t_sorted"], atr_unit,
        np.where(b["atr_read"], "ATR_READ", "MANUAL_ENCODE"))
    ebs = b["used_ebs"].to_numpy()
    add(ebs, "EBS_STORE", b["t_makeup_arrive"], "EBS")
    missort = b["missort"].to_numpy()
    add(missort, "MAKEUP", b["t_makeup"], wrong_chute)                    # scanned at wrong chute
    has_makeup = b["t_makeup_final"].notna().to_numpy()
    add(has_makeup, "MAKEUP", b["t_makeup_final"], chutes)
    loaded = b["is_loaded"].to_numpy()
    add(loaded, "LOADED", b["t_loaded"], stand, np.where(b["hot_loaded"], "HOT_LOAD", None))
    offload = b["weight_offload"].to_numpy()
    add(offload, "OFFLOADED", d["atd_min"].to_numpy() - 10, stand, "WEIGHT_RESTRICTION")

    ev = pd.concat(frames, ignore_index=True)
    ev = ev.sort_values(["event_min", "bag_tag"], kind="stable", ignore_index=True)
    return ev


def build_mishandled_reports(b: pd.DataFrame, dep: pd.DataFrame,
                             rng: np.random.Generator) -> pd.DataFrame:
    airports = ref.airports().set_index("iata_code")
    d = dep.iloc[b["dep_idx"].to_numpy()]
    mishandled = b["is_mishandled"].to_numpy()
    n = len(b)
    # some real cases are never reported, and a few reports are filed for bags that did travel
    reported = (mishandled & (rng.random(n) >= P_UNREPORTED)) | (~mishandled & (rng.random(n) < P_FALSE_REPORT))
    r = b[reported]
    rd = d[reported]
    flight_time = rd["destination"].map(airports["distance_km"]).to_numpy() / 780 * 60 + 25
    reported_at = rd["atd_min"].to_numpy() + flight_time + rng.uniform(20, 120, len(r))
    reason = np.where(r["mishandled_reason"] == "", "UNKNOWN", r["mishandled_reason"])
    station = rd["destination"].to_numpy().astype(str)
    airline = rd["airline_code"].to_numpy().astype(str)
    serial = np.char.zfill(rng.permutation(np.arange(10_000, 10_000 + len(r)))[: len(r)].astype(str), 5)
    report_id = np.char.add(np.char.add(station, airline), serial)
    return pd.DataFrame({
        "report_id": report_id,
        "bag_tag": r["bag_tag"].to_numpy(),
        "flight_id": r["flight_id"].to_numpy(),
        "reason_code": reason,
        "reported_min": reported_at,
    }).sort_values("reported_min", ignore_index=True)
