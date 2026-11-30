"""Capacity-constrained FIFO queues and equipment outages.

Each resource of the baggage system (screening lines, the sorter) is modelled as a FIFO queue
with a time-varying throughput `cap[m]` (bags per minute, one value per minute of the
simulation). A bag cannot leave the resource before
    * it has arrived, and
    * the previous bag has left + 1 / throughput (the time needed to process one bag).
When demand exceeds throughput (a bank peak, or an outage that sets throughput to 0) a backlog
forms and waiting times grow - exactly the mechanism behind real baggage delays.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MINUTES_PER_DAY, SimulationConfig

DAY_START, DAY_END = 5 * 60, 23 * 60      # 05:00-23:00 full staffing


def fifo_queue(arrival: np.ndarray, cap_per_min: np.ndarray) -> np.ndarray:
    """Return the time each bag leaves the resource (same order as `arrival`)."""
    order = np.argsort(arrival, kind="stable")
    arr_list = arrival[order].tolist()
    cap = cap_per_min.tolist()
    out = np.empty(len(arrival))
    done = []
    t_free = -1.0
    for a in arr_list:
        t = a if a > t_free else t_free
        m = int(t)
        while cap[m] <= 0:          # resource stopped -> wait for the next working minute
            m += 1
            t = float(m)
        t_free = t + 1.0 / cap[m]
        done.append(t_free)
    out[order] = done
    return out


def size_capacity(arrival: np.ndarray, cfg: SimulationConfig, percentile: float) -> float:
    """Throughput (bags/min) that covers `percentile` of daytime 15-minute demand windows."""
    counts = np.bincount(arrival.astype(int), minlength=cfg.total_minutes)[: cfg.total_minutes]
    rolling_15 = np.convolve(counts, np.ones(15), mode="same")
    minute_of_day = np.arange(cfg.total_minutes) % MINUTES_PER_DAY
    daytime = (minute_of_day >= DAY_START) & (minute_of_day < DAY_END) & (rolling_15 > 0)
    return float(np.quantile(rolling_15[daytime], percentile) / 15.0)


def capacity_profile(base_rate: float, cfg: SimulationConfig) -> np.ndarray:
    minute_of_day = np.arange(cfg.total_minutes) % MINUTES_PER_DAY
    daytime = (minute_of_day >= DAY_START) & (minute_of_day < DAY_END)
    return np.where(daytime, base_rate, base_rate * cfg.night_capacity_factor)


_OUTAGE_REASONS = {
    "SORTER": ["MECHANICAL_JAM", "SOFTWARE_FAULT", "POWER_DIP", "MOTOR_FAILURE"],
    "SCREENING": ["EDS_FAULT", "CONVEYOR_JAM", "NETWORK_LOSS"],
}


def draw_outages(resource: str, per_day: float, cfg: SimulationConfig,
                 rng: np.random.Generator) -> pd.DataFrame:
    """Random equipment outages: start time, duration and how much capacity is left."""
    n = rng.poisson(per_day * cfg.n_days)
    day = rng.integers(0, cfg.n_days, n)
    start = (day + 1) * MINUTES_PER_DAY + rng.uniform(DAY_START, DAY_END - 60, n)
    duration = np.clip(rng.lognormal(np.log(25), 0.6, n), 8, 150)
    factor = np.where(rng.random(n) < 0.4, 0.0, 0.5)          # full stop or one line down
    kind = "SORTER" if resource == "SORTER" else "SCREENING"
    return pd.DataFrame({
        "resource": resource,
        "start_min": start.round(1),
        "end_min": (start + duration).round(1),
        "capacity_factor": factor,
        "reason": rng.choice(_OUTAGE_REASONS[kind], n),
    }).sort_values("start_min", ignore_index=True)


def apply_outages(cap: np.ndarray, outages: pd.DataFrame) -> np.ndarray:
    cap = cap.copy()
    for o in outages.itertuples(index=False):
        cap[int(o.start_min): int(np.ceil(o.end_min))] *= o.capacity_factor
    return cap
