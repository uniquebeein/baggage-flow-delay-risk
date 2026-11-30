"""The baggage journey through the hub's baggage handling system (BHS).

LOCAL bag (passenger starts the trip at the hub):
    CHECKIN -> [screening queue] SCREENING -> [sorter queue] SORTER -> (EBS_STORE) -> MAKEUP -> LOADED

TRANSFER bag (arrives on an inbound flight, connects to a departure):
    INBOUND_UNLOAD -> TRANSFER_INPUT -> (SCREENING if origin is not "one-stop security")
    -> SORTER -> (EBS_STORE) -> MAKEUP -> LOADED

Oversize bags (skis, prams...) skip the sorter and go via a manual out-of-gauge (OOG) line.

Key operational rules
* Make-up position for a flight opens 120 min (wide-body 180) before STD; bags that arrive
  earlier are parked in the Early Bag Storage (EBS).
* Make-up closes 25 min (wide-body 35) before the *actual* departure; a bag arriving later
  misses the flight unless it can be "hot loaded" by a late-bag runner.
* Transfer bags have a later cut-off (15 / 25 min) because they are driven to the aircraft.
  "Hot" transfers (scheduled connection < 75 min) are unloaded and driven first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import reference as ref
from .config import SimulationConfig
from .queueing import apply_outages, capacity_profile, draw_outages, fifo_queue, size_capacity

SCREEN_LEVEL_P = [0.85, 0.12, 0.03]          # L1 automatic clear / L2 operator / L3 manual search
SCREEN_LEVEL_P_OVERSIZE = [0.60, 0.30, 0.10]
ATR_READ_RATE = 0.975                        # automatic tag reader success rate at the sorter
P_TAG_LOST = 0.0004
P_LOADING_ERROR = 0.0008
P_FALSE_REPORT = 0.0002                      # bag travelled fine but a claim was filed anyway
P_UNREPORTED = 0.03                          # mishandled bag that never got a report
HOT_TRANSFER_MAX_CONN = 75                   # scheduled connection (min) below which bags get priority


def _u(rng, lo, hi, n):
    return rng.uniform(lo, hi, n)


def simulate_flow(cfg: SimulationConfig, rng: np.random.Generator, bags: pd.DataFrame,
                  dep: pd.DataFrame, arr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute every bag's timestamps & outcome. Returns (bags_with_times, outages)."""
    airports = ref.airports().set_index("iata_code")
    n = len(bags)
    b = bags.copy()
    d = dep.iloc[b["dep_idx"].to_numpy()]
    is_trf = b["is_transfer"].to_numpy()
    local = ~is_trf
    oversize = b["is_oversize"].to_numpy()
    prio = b["is_priority"].to_numpy()

    std = d["std_min"].to_numpy()
    etd = d["atd_min"].to_numpy()
    wide = d["body"].eq("WIDE").to_numpy()
    regional = d["body"].eq("REGIONAL").to_numpy()
    terminal = d["terminal"].to_numpy()
    contact = d["stand_type"].eq("CONTACT").to_numpy()
    severity = d["weather_severity"].to_numpy()

    # ---------------------------------------------------------------- entry into the BHS
    a = arr.iloc[b["arr_idx"].clip(lower=0).to_numpy()]
    ata = np.where(is_trf, a["ata_min"].to_numpy(), np.nan)
    in_wide = a["body"].eq("WIDE").to_numpy()
    in_contact = a["stand_type"].eq("CONTACT").to_numpy()
    in_sev = a["weather_severity"].to_numpy()
    sched_conn = std - a["sta_min"].to_numpy()
    hot = is_trf & (sched_conn < HOT_TRANSFER_MAX_CONN)
    # priority and hot-transfer bags are loaded in a separate container and come off first
    unload = np.where(prio | hot, _u(rng, 4, 10, n), _u(rng, 8, 25, n))
    unload *= np.where(in_wide, 1.3, 1.0) * np.where(in_sev == 2, 1.25, 1.0)
    t_unload = np.where(is_trf, ata + unload, np.nan)
    transport = np.where(in_contact, _u(rng, 6, 12, n), _u(rng, 10, 20, n))
    transport = np.where(hot, transport * 0.7, transport)
    t_trf_input = t_unload + transport
    one_stop = a["origin"].map(airports["one_stop_security"]).fillna(True).astype(bool).to_numpy()

    # ---------------------------------------------------------------- hold-baggage screening
    needs_screen = local | (is_trf & ~one_stop)
    resource = np.select(
        [~needs_screen, oversize, is_trf, terminal == "T1"],
        ["NONE", "SCR_OOG", "SCR_TRF", "SCR_T1"], "SCR_T2",
    )
    t_screen_arrive = np.where(local, b["checkin_min"].to_numpy() + _u(rng, 3, 6, n),
                               t_trf_input + _u(rng, 1, 3, n))
    t_queue_out = np.full(n, np.nan)
    outages = []
    for res in ["SCR_T1", "SCR_T2", "SCR_TRF"]:
        m = resource == res
        rate = size_capacity(t_screen_arrive[m], cfg, cfg.screening_capacity_percentile)
        out = draw_outages(res, cfg.screening_outages_per_day, cfg, rng)
        outages.append(out)
        cap = apply_outages(capacity_profile(rate, cfg), out)
        t_queue_out[m] = fifo_queue(t_screen_arrive[m], cap)
    m = resource == "SCR_OOG"                           # manual out-of-gauge screening, no queue
    t_queue_out[m] = t_screen_arrive[m] + _u(rng, 5, 15, m.sum())

    level_draw = rng.random(n)
    p = np.where(oversize[:, None], SCREEN_LEVEL_P_OVERSIZE, SCREEN_LEVEL_P)
    level = np.where(level_draw < p[:, 0], "L1", np.where(level_draw < p[:, 0] + p[:, 1], "L2", "L3"))
    proc = np.select([level == "L1", level == "L2"], [_u(rng, 0.3, 0.6, n), _u(rng, 1, 3, n)],
                     _u(rng, 8, 25, n))
    t_screen = np.where(needs_screen, t_queue_out + proc, np.nan)
    screen_wait = np.where(needs_screen, t_queue_out - t_screen_arrive, np.nan)
    level = np.where(needs_screen, level, None)
    t_after_screen = np.where(needs_screen, t_screen, t_trf_input)

    tag_lost = rng.random(n) < P_TAG_LOST            # tag torn off -> bag drops out of the system

    # ---------------------------------------------------------------- sorter
    to_sorter = ~oversize & ~tag_lost
    t_sort_arrive = t_after_screen + _u(rng, 1.5, 3.5, n)
    sort_rate = size_capacity(t_sort_arrive[to_sorter], cfg, cfg.sorter_capacity_percentile)
    sort_outages = draw_outages("SORTER", cfg.sorter_outages_per_day, cfg, rng)
    outages.append(sort_outages)
    cap = apply_outages(capacity_profile(sort_rate, cfg), sort_outages)
    t_sort_out = np.full(n, np.nan)
    t_sort_out[to_sorter] = fifo_queue(t_sort_arrive[to_sorter], cap)
    atr_read = rng.random(n) < ATR_READ_RATE
    t_sorted = np.where(to_sorter, t_sort_out + np.where(atr_read, _u(rng, 0.2, 0.5, n),
                                                          _u(rng, 4, 12, n)), np.nan)
    sorter_wait = np.where(to_sorter, t_sort_out - t_sort_arrive, np.nan)

    # ---------------------------------------------------------------- make-up
    t_makeup_arrive = np.where(oversize, t_after_screen + _u(rng, 10, 20, n), t_sorted + _u(rng, 2, 5, n))
    t_makeup_arrive = np.where(tag_lost, np.nan, t_makeup_arrive)
    makeup_open = std - np.where(wide, 180, 120)
    makeup_close = etd - np.where(is_trf, np.where(wide, 25, 15), np.where(wide, 35, 25))
    ebs = t_makeup_arrive < makeup_open
    t_makeup = np.where(ebs, makeup_open + _u(rng, 0, 15, n), t_makeup_arrive)

    # mis-sort: bag sent to the wrong chute, found and re-routed 15-45 min later
    p_missort = 0.0015 + 0.02 * (to_sorter & ~atr_read) + 0.003 * (sorter_wait > 10)
    missort = to_sorter & (rng.random(n) < p_missort)
    t_makeup_final = np.where(missort, t_makeup + _u(rng, 15, 45, n), t_makeup)

    # ---------------------------------------------------------------- loading
    on_time = t_makeup_final <= makeup_close
    late_by = t_makeup_final - makeup_close
    hot_load = (~on_time & (late_by <= 12)
                & (rng.random(n) < np.where(contact, 0.6, 0.35))
                & (t_makeup_final + 6 <= etd - 2))
    load_start = etd - np.where(wide, 60, 40)
    t_loaded = np.where(
        on_time,
        np.minimum(np.maximum(t_makeup_final + _u(rng, 5, 15, n), load_start + _u(rng, 0, 25, n)), etd - 5),
        t_makeup_final + _u(rng, 4, 8, n),
    )
    reached_aircraft = (on_time | hot_load) & ~tag_lost
    loading_error = reached_aircraft & (rng.random(n) < P_LOADING_ERROR)
    lf = d["load_factor"].to_numpy()
    weight_offload = reached_aircraft & regional & (severity == 2) & (lf > 0.9) & (rng.random(n) < 0.04)
    loaded = reached_aircraft & ~loading_error & ~weight_offload

    # ---------------------------------------------------------------- outcome & root cause
    late = ~on_time & ~hot_load & ~tag_lost
    reason = np.select(
        [tag_lost, missort & late, late & is_trf, late & (level == "L3"), late,
         loading_error, weight_offload],
        ["TAG_LOST", "MISSORT", "MISSED_CONNECTION", "SECURITY_HOLD", "LATE_TO_MAKEUP",
         "LOADING_ERROR", "WEIGHT_RESTRICTION"],
        default="",
    )

    b = b.assign(
        t_unload=t_unload, t_trf_input=t_trf_input, screening_resource=resource,
        t_screen_arrive=np.where(needs_screen, t_screen_arrive, np.nan), screen_wait_min=screen_wait,
        hot_transfer=hot, screening_level=level, t_screen=t_screen, tag_lost=tag_lost,
        t_sort_arrive=np.where(to_sorter, t_sort_arrive, np.nan), sorter_wait_min=sorter_wait,
        atr_read=np.where(to_sorter, atr_read, False), t_sorted=t_sorted,
        t_makeup_arrive=t_makeup_arrive, used_ebs=ebs, t_makeup=np.where(tag_lost, np.nan, t_makeup),
        missort=missort, t_makeup_final=np.where(tag_lost, np.nan, t_makeup_final),
        makeup_close_min=makeup_close, hot_loaded=hot_load & ~tag_lost,
        weight_offload=weight_offload, is_loaded=loaded,
        t_loaded=np.where(loaded, t_loaded, np.nan), mishandled_reason=reason,
    )
    b["is_mishandled"] = b["mishandled_reason"] != ""
    return b, pd.concat(outages, ignore_index=True)
