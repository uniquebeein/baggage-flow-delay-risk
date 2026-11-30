"""Sanity tests for the simulation: run a short period and check physical/business rules."""
import numpy as np
import pandas as pd
import pytest

from baggage_flow.bags import MCT_SCHENGEN
from baggage_flow.config import SimulationConfig
from baggage_flow.simulate import run_simulation, to_raw_tables

STAGE_ORDER = {"CHECKIN": 0, "INBOUND_UNLOAD": 0, "TRANSFER_INPUT": 1, "SCREENING": 2,
               "SORTER": 3, "EBS_STORE": 4, "MAKEUP": 5, "LOADED": 6, "OFFLOADED": 7}


@pytest.fixture(scope="module")
def sim():
    cfg = SimulationConfig(n_days=5, seed=123)
    return cfg, run_simulation(cfg)


def test_reproducible(sim):
    cfg, s = sim
    again = run_simulation(cfg)
    pd.testing.assert_frame_equal(s["events"], again["events"])


def test_bag_tags_unique_and_10_digits(sim):
    _, s = sim
    tags = s["journeys"]["bag_tag"]
    assert tags.is_unique
    assert tags.str.fullmatch(r"\d{10}").all()


def test_scan_events_follow_process_order(sim):
    _, s = sim
    ev = s["events"].sort_values(["bag_tag", "event_min"], kind="stable")
    rank = ev["event_type"].map(STAGE_ORDER)
    steps_back = rank.groupby(ev["bag_tag"]).diff() < 0
    assert not steps_back.any()


def test_loaded_before_departure(sim):
    _, s = sim
    j, dep = s["journeys"], s["departures"]
    atd = dep["atd_min"].to_numpy()[j["dep_idx"]]
    loaded = j["is_loaded"].to_numpy()
    assert (j["t_loaded"].to_numpy()[loaded] < atd[loaded]).all()


def test_transfer_connections_respect_mct(sim):
    _, s = sim
    j, dep, arr = s["journeys"], s["departures"], s["arrivals"]
    t = j[j["is_transfer"]]
    conn = dep["std_min"].to_numpy()[t["dep_idx"]] - arr["sta_min"].to_numpy()[t["arr_idx"]]
    assert conn.min() >= MCT_SCHENGEN


def test_no_bags_on_cancelled_flights(sim):
    _, s = sim
    cancelled = set(s["departures"].loc[s["departures"]["is_cancelled"], "flight_id"])
    assert not s["journeys"]["flight_id"].isin(cancelled).any()


def test_mishandled_rate_is_plausible(sim):
    _, s = sim
    rate = s["journeys"]["is_mishandled"].mean()
    assert 0.003 < rate < 0.05


def test_raw_export_has_expected_tables(sim):
    cfg, s = sim
    tables = to_raw_tables(s, cfg)
    assert {"flights", "bags", "scan_events", "mishandled_reports", "weather_daily",
            "equipment_outages", "airports", "airlines", "aircraft_types"} <= tables.keys()
    assert tables["scan_events"]["event_id"].is_unique
    assert np.issubdtype(tables["scan_events"]["event_ts"].dtype, np.datetime64)
