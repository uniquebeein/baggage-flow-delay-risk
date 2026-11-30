"""Stage 2 tests: run simulation -> raw files -> pipeline, and check that cleaning really
recovers the truth. The period covers the DST change, so the clock-drift fix is exercised."""
from datetime import date

import pandas as pd
import pytest

from baggage_flow.config import SimulationConfig, minutes_to_timestamp
from baggage_flow.simulate import run_simulation, to_raw_tables, truth_table, write_tables
from baggage_flow.pipeline.run import run_pipeline


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    cfg = SimulationConfig(start_date=date(2025, 10, 24), n_days=7, seed=7)
    sim = run_simulation(cfg)
    raw = tmp_path_factory.mktemp("raw")
    write_tables(to_raw_tables(sim, cfg), raw)
    (raw / "_truth").mkdir()
    truth_table(sim).to_parquet(raw / "_truth" / "bag_truth.parquet")
    res = run_pipeline(raw, tmp_path_factory.mktemp("processed"))
    return cfg, sim, res


def test_fixable_issues_are_fixed(result):
    _, _, res = result
    checks = res["checks"].set_index("check_id")
    for check in ["FL02", "BG06", "SE02", "SE03", "MR01"]:
        assert checks.loc[check, "n_failed_raw"] > 0, f"{check}: issue was not injected"
        assert checks.loc[check, "n_failed_clean"] == 0, f"{check}: not fixed"


def test_clock_drift_detected_and_corrected(result):
    cfg, sim, res = result
    drift = res["drift"]
    assert list(drift["location"]) == ["ATR_02"]
    assert drift["offset_min"].iloc[0] == 60

    true_ev = sim["events"].query("event_type == 'SORTER'")
    true_ts = pd.Series(minutes_to_timestamp(true_ev["event_min"], cfg).to_numpy(), index=true_ev["bag_tag"].to_numpy())
    ev = res["model"]["fact_scan_event"].query("event_type == 'SORTER' and location == 'ATR_02'")
    match = (ev["event_ts"].to_numpy() == true_ts.reindex(ev["bag_tag"]).to_numpy()).mean()
    assert match > 0.995


def test_label_matches_ground_truth(result):
    _, sim, res = result
    truth = sim["journeys"].set_index("bag_tag")["is_mishandled"]
    fb = res["model"]["fact_bag"]
    accuracy = (fb["is_mishandled"].to_numpy() == truth.reindex(fb["bag_tag"]).to_numpy()).mean()
    assert accuracy > 0.999


def test_star_schema_keys(result):
    _, _, res = result
    m = res["model"]
    fb, ff, dd = m["fact_bag"], m["fact_flight"], m["dim_date"]
    assert fb["bag_tag"].is_unique and ff["flight_id"].is_unique and dd["date_key"].is_unique
    assert fb["flight_id"].isin(ff["flight_id"]).all()
    assert fb["date_key"].isin(dd["date_key"]).all()
    assert ff["airline_code"].isin(m["dim_airline"]["airline_code"]).all()
    assert ff["airport_code"].isin(m["dim_airport"]["iata_code"]).all()
    assert m["fact_scan_event"]["event_type"].isin(m["dim_event_type"]["event_type"]).all()
