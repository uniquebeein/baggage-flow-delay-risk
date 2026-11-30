"""Global simulation settings.

Everything that changes the *shape* of the generated data lives here, so a run is fully
described by one `SimulationConfig` object (and is reproducible from its `seed`).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

MINUTES_PER_DAY = 1440


@dataclass(frozen=True)
class SimulationConfig:
    # --- period & reproducibility -------------------------------------------------------
    start_date: date = date(2025, 10, 1)   # Oct-Dec: autumn storms, snow, Christmas peak
    n_days: int = 92
    seed: int = 42

    # --- infrastructure sizing ----------------------------------------------------------
    # Capacity of each screening line is sized from demand (the "design peak" idea used in
    # airport planning): the line can process the 15-min load that is exceeded only in
    # (1 - percentile) of daytime windows. Above that, a queue builds up.
    screening_capacity_percentile: float = 0.95
    sorter_capacity_percentile: float = 0.995
    night_capacity_factor: float = 0.5     # reduced staffing 23:00-05:00

    # --- equipment outages (per resource, per day) --------------------------------------
    screening_outages_per_day: float = 0.20
    sorter_outages_per_day: float = 0.12

    # --- data quality noise injected into the *exported* raw files ----------------------
    inject_data_quality_issues: bool = True

    @property
    def origin(self) -> pd.Timestamp:
        """Time zero of the internal clock: midnight one day before the first flight day.

        Internally every timestamp is a float number of minutes since `origin`. Starting one
        day early keeps check-ins for early-morning flights of day 1 positive.
        """
        return pd.Timestamp(self.start_date - timedelta(days=1))

    @property
    def total_minutes(self) -> int:
        """Length of the internal minute grid (period + 1 day before + 2 days after)."""
        return (self.n_days + 3) * MINUTES_PER_DAY

    def rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)


def minutes_to_timestamp(minutes: np.ndarray | pd.Series, cfg: SimulationConfig) -> pd.Series:
    """Convert internal float minutes to real timestamps rounded to the second."""
    seconds = np.round(np.asarray(minutes, dtype=float) * 60.0)
    return pd.Series(cfg.origin + pd.to_timedelta(seconds, unit="s"))
