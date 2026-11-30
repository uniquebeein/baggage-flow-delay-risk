"""Stage 4 guards: no leakage, honest split, real-time features use only the past."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from baggage_flow import risk_model as rm
from baggage_flow.config import SimulationConfig
from baggage_flow.pipeline.run import run_pipeline
from baggage_flow.simulate import run_simulation, to_raw_tables, write_tables


def test_no_leaky_column_is_a_feature():
    assert not set(rm.FEATURES) & set(rm.LEAKY)
    assert rm.TARGET not in rm.FEATURES


def test_count_in_window_uses_only_the_past():
    t0 = np.datetime64("2025-10-01T10:00")
    events = np.array([t0 - np.timedelta64(40, "m"), t0 - np.timedelta64(10, "m"), t0, t0 + np.timedelta64(5, "m")])
    # window [t0-30min, t0): only the event 10 minutes before counts; t0 itself and later do not
    assert rm._count_in_window(events, np.array([t0]), 30)[0] == 1


def test_time_split_is_chronological():
    df = pd.DataFrame({"std_ts": pd.date_range("2025-10-01", "2025-12-31", freq="6h")})
    sp = rm.time_split(df)
    assert sp.train["std_ts"].max() < sp.valid["std_ts"].min()
    assert sp.valid["std_ts"].max() < sp.test["std_ts"].min()


@pytest.fixture(scope="module")
def model_data(tmp_path_factory):
    cfg = SimulationConfig(start_date=date(2025, 11, 10), n_days=28, seed=3)
    raw = tmp_path_factory.mktemp("raw")
    write_tables(to_raw_tables(run_simulation(cfg), cfg), raw)
    return run_pipeline(raw, tmp_path_factory.mktemp("processed"))["model"]


def test_features_and_model_beat_the_base_rate(model_data):
    df = rm.build_features(model_data)
    assert df[rm.FEATURES].shape[0] == len(model_data["fact_bag"])
    # decision point never after the bag's own first scan in the system
    assert (df["decision_ts"] <= df["ts_entry"].fillna(df["decision_ts"])).all()
    sp = rm.time_split(df)
    model = rm.boosting_model(max_iter=100).fit(sp.train[rm.FEATURES], sp.train[rm.TARGET])
    score = model.predict_proba(sp.test[rm.FEATURES])[:, 1]
    metrics = rm.evaluate(sp.test[rm.TARGET], score, "hgb")
    assert metrics["pr_auc"] > 5 * sp.test[rm.TARGET].mean()      # far better than random
