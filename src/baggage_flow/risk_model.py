"""Mishandled-bag risk model.

Decision point - WHEN is the bag scored? Only information available at that moment may be
used, otherwise the model "cheats" (data leakage) and is useless in operations.

* LOCAL bag    -> scored at check-in (bag drop).
* TRANSFER bag -> scored when the inbound aircraft lands (its delay is then exact).

Assumption: the expected departure delay (ETD published by the airline) is known at the
decision point and approximated here by the actual departure delay. The notebook measures
how much the model depends on it (ablation without that feature).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

TARGET = "is_mishandled"

NUMERIC = [
    "checkin_lead_min",        # local: how early the bag was dropped
    "sched_connection_min",    # transfer: booked connection
    "inbound_delay_min",       # transfer: delay of the inbound flight (exact at landing)
    "expected_dep_delay_min",  # ETD - STD (assumption: published ETD)
    "expected_connection_min", # transfer: time left between landing and expected departure
    "minutes_to_departure",    # time between the decision point and expected departure
    "bhs_load_30min",          # bags that entered the baggage system in the last 30 min
    "line_load_30min",         # ... into the same screening line
    "weight_kg", "pax_count", "dep_hour", "weather_severity",
]
CATEGORICAL = [
    "bag_type", "airline_code", "haul", "dep_body", "terminal", "dep_stand_type",
    "inbound_stand_type", "bank", "checkin_channel", "expected_line", "day_of_week",
]
BOOLEAN = ["is_priority", "is_oversize", "expects_screening", "is_holiday_peak", "outage_active"]
FEATURES = NUMERIC + CATEGORICAL + BOOLEAN

# Columns that are only known AFTER the decision point (or are the answer itself).
# A unit test asserts that none of them is ever used as a feature.
LEAKY = [
    "ts_screening", "ts_sorter", "ts_makeup_first", "ts_makeup_last", "ts_loaded", "ts_offloaded",
    "screening_result", "sorter_result", "time_in_bhs_min", "makeup_margin_min", "is_missorted",
    "is_hot_loaded", "is_offloaded", "used_ebs", "label_source", "mishandled_reason", "report_id",
    "reported_at", "actual_connection_min", "atd_ts",
]


# ------------------------------------------------------------------------------ features
def _count_in_window(event_ts: np.ndarray, query_ts: np.ndarray, minutes: int) -> np.ndarray:
    """For each query time t: number of events in [t - minutes, t)."""
    ev = np.sort(event_ts)
    hi = np.searchsorted(ev, query_ts, side="left")
    lo = np.searchsorted(ev, query_ts - np.timedelta64(minutes, "m"), side="left")
    return hi - lo


def build_features(m: dict[str, pd.DataFrame]) -> pd.DataFrame:
    b = m["fact_bag"].copy()
    d = m["dim_date"][["date_key", "day_of_week", "weather_severity", "is_holiday_peak"]]
    b = b.merge(d, on="date_key", how="left")
    flights = m["fact_flight"].set_index("flight_id")
    b["pax_count"] = b["flight_id"].map(flights["pax_count"]).astype(float)

    is_trf = b["bag_type"].eq("TRANSFER")
    b["decision_ts"] = b["ts_checkin"].where(~is_trf, b["ata_ts"])
    b["expected_dep_delay_min"] = b["dep_delay_min"]
    expected_dep = b["std_ts"] + pd.to_timedelta(b["expected_dep_delay_min"], unit="min")
    b["expected_connection_min"] = ((expected_dep - b["ata_ts"]).dt.total_seconds() / 60).where(is_trf)
    b["minutes_to_departure"] = (expected_dep - b["decision_ts"]).dt.total_seconds() / 60

    # expected screening line, known from terminal / origin at the decision point
    b["expected_line"] = np.select(
        [~b["expects_screening"], b["is_oversize"], is_trf, b["terminal"].eq("T1")],
        ["NONE", "SCR_OOG", "SCR_TRF", "SCR_T1"], "SCR_T2")

    # real-time load: bags that entered the system shortly before the decision point
    entry = b["ts_entry"].dropna().to_numpy()
    q = b["decision_ts"].to_numpy()
    b["bhs_load_30min"] = _count_in_window(entry, q, 30)
    b["line_load_30min"] = 0
    for line, g in b.groupby("expected_line"):
        entries = g["ts_entry"].dropna().to_numpy()
        b.loc[g.index, "line_load_30min"] = _count_in_window(entries, g["decision_ts"].to_numpy(), 30)

    # equipment outage already running at the decision point (known from the maintenance log)
    active = np.zeros(len(b), dtype=bool)
    for o in m["fact_equipment_outage"].itertuples(index=False):
        on_path = b["expected_line"].eq(o.resource) | (o.resource == "SORTER")
        active |= (on_path & (b["decision_ts"] >= o.start_ts) & (b["decision_ts"] < o.end_ts)).to_numpy()
    b["outage_active"] = active

    b["bank"] = b["bank"].astype("Int64").astype(str).replace("<NA>", "none")
    for c in CATEGORICAL:
        b[c] = b[c].astype(str).replace({"nan": "none", "None": "none"}).astype("category")
    for c in BOOLEAN:
        b[c] = b[c].astype(bool)
    return b


# ------------------------------------------------------------------------------ split
@dataclass
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def time_split(df: pd.DataFrame, valid_start="2025-11-16", test_start="2025-12-01") -> Split:
    """Train on the past, validate on the next 2 weeks, test on December.

    A random split would leak the future into training (same days, same flights, same
    weather) and overstate performance. December is also a harder month (peak + snow),
    so the test is honest about distribution shift.
    """
    day = df["std_ts"].dt.normalize()
    return Split(df[day < valid_start], df[(day >= valid_start) & (day < test_start)], df[day >= test_start])


# ------------------------------------------------------------------------------ models
def rule_baseline(df: pd.DataFrame) -> np.ndarray:
    """The rule an analyst would derive from the EDA (stage 3): 1 = flag the bag."""
    trf = df["bag_type"].eq("TRANSFER")
    risky_trf = trf & (df["sched_connection_min"] < 75) & (df["inbound_delay_min"] > 15)
    risky_local = ~trf & (df["checkin_lead_min"] < 50)
    return (risky_trf | risky_local).astype(float).to_numpy()


def logistic_model() -> Pipeline:
    """Interpretable baseline. Splines let it bend numeric effects (risk is not linear in
    connection time); missing-value indicators tell it *that* a value was missing."""
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                            SplineTransformer(n_knots=6, degree=3))
    pre = ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL),
        ("bool", "passthrough", BOOLEAN),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=1.0, max_iter=2000))])


def boosting_model(**params) -> HistGradientBoostingClassifier:
    """Gradient-boosted trees: capture interactions (connection x delay x load) on their own,
    handle missing values and categories natively."""
    defaults = dict(learning_rate=0.05, max_iter=600, max_leaf_nodes=31, min_samples_leaf=100,
                    l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=30, categorical_features="from_dtype", random_state=42)
    return HistGradientBoostingClassifier(**(defaults | params))


# ------------------------------------------------------------------------------ evaluation
def evaluate(y_true, score, name: str) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    out = {"model": name, "pr_auc": average_precision_score(y_true, score),
           "roc_auc": roc_auc_score(y_true, score)}
    if score.min() >= 0 and score.max() <= 1 and len(np.unique(score)) > 2:
        out["brier"] = brier_score_loss(y_true, score)
    if len(np.unique(score)) <= 2:
        # a yes/no rule has no ranking: report its single operating point instead of top-k
        flag = score > 0
        out.update(flag_share=flag.mean(), precision_at_flag=y_true[flag].mean(),
                   recall_at_flag=y_true[flag].sum() / max(y_true.sum(), 1))
        return out
    # operational view: flag the top 2 % / 5 % riskiest bags - how many failures are caught?
    for share in (0.02, 0.05):
        k = int(np.ceil(share * len(score)))
        top = np.argsort(-score, kind="stable")[:k]
        out[f"recall_top{int(share * 100)}pct"] = y_true[top].sum() / max(y_true.sum(), 1)
        out[f"precision_top{int(share * 100)}pct"] = y_true[top].mean()
    return out


def threshold_economics(y_true, score, cost_miss: float = 100.0, cost_action: float = 15.0,
                        action_success: float = 0.5) -> pd.DataFrame:
    """Expected saving of acting on every bag above a threshold.

    Assumptions (stated, adjustable): a mishandled bag costs `cost_miss` (courier delivery +
    compensation), a priority action (hot transfer, tail-to-tail drive) costs `cost_action`,
    and it saves the bag with probability `action_success`.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    rows = []
    for thr in np.unique(np.quantile(s, np.linspace(0.80, 0.999, 120))):
        flag = s >= thr
        tp = int((flag & (y == 1)).sum())
        saving = tp * action_success * cost_miss - flag.sum() * cost_action
        rows.append({"threshold": thr, "flagged": int(flag.sum()), "flagged_share": flag.mean(),
                     "caught": tp, "recall": tp / max(y.sum(), 1), "precision": tp / max(flag.sum(), 1),
                     "net_saving_eur": saving})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ end-to-end
NO_ETD = [f for f in FEATURES if f not in ("expected_dep_delay_min", "expected_connection_min",
                                           "minutes_to_departure")]


def train_and_evaluate(m: dict[str, pd.DataFrame], importance_sample: int = 60_000) -> dict:
    """1) compare models on the validation weeks, 2) refit on train+valid,
    3) evaluate once on the untouched December test set."""
    from sklearn.inspection import permutation_importance

    df = build_features(m)
    sp = time_split(df)
    y_tr, y_va, y_te = sp.train[TARGET], sp.valid[TARGET], sp.test[TARGET]

    valid_rows = [evaluate(y_va, rule_baseline(sp.valid), "rule (from EDA)")]
    lr = logistic_model().fit(sp.train[FEATURES], y_tr)
    valid_rows.append(evaluate(y_va, lr.predict_proba(sp.valid[FEATURES])[:, 1], "logistic regression"))
    hgb = boosting_model().fit(sp.train[FEATURES], y_tr)
    valid_rows.append(evaluate(y_va, hgb.predict_proba(sp.valid[FEATURES])[:, 1], "gradient boosting"))

    full = pd.concat([sp.train, sp.valid])
    lr = logistic_model().fit(full[FEATURES], full[TARGET])
    hgb = boosting_model().fit(full[FEATURES], full[TARGET])
    hgb_no_etd = boosting_model().fit(full[NO_ETD], full[TARGET])

    scores = {
        "rule (from EDA)": rule_baseline(sp.test),
        "logistic regression": lr.predict_proba(sp.test[FEATURES])[:, 1],
        "gradient boosting": hgb.predict_proba(sp.test[FEATURES])[:, 1],
        "gradient boosting, no ETD": hgb_no_etd.predict_proba(sp.test[NO_ETD])[:, 1],
    }
    test_rows = [evaluate(y_te, s, name) for name, s in scores.items()]
    by_type = [evaluate(y_te[mask], scores["gradient boosting"][mask.to_numpy()], bt)
               for bt, mask in ((bt, sp.test["bag_type"].eq(bt)) for bt in ("LOCAL", "TRANSFER"))]

    sample = sp.test.sample(min(importance_sample, len(sp.test)), random_state=0)
    imp = permutation_importance(hgb, sample[FEATURES], sample[TARGET], scoring="average_precision",
                                 n_repeats=3, random_state=0, n_jobs=-1)
    importance = (pd.DataFrame({"feature": FEATURES, "importance": imp.importances_mean,
                                "std": imp.importances_std})
                  .sort_values("importance", ascending=False, ignore_index=True))

    calib = pd.DataFrame({"p": scores["gradient boosting"], "y": y_te.to_numpy()})
    calib["bin"] = pd.cut(calib["p"], [0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
                          include_lowest=True)
    calib = calib.groupby("bin", observed=True).agg(predicted=("p", "mean"), observed=("y", "mean"),
                                                    bags=("y", "size")).reset_index()
    scored = sp.test[["bag_tag", "flight_id", "date_key", "std_ts", "airline_code", "bag_type", "dep_hour",
                      "sched_connection_min", "inbound_delay_min", "checkin_lead_min", TARGET,
                      "mishandled_reason"]].copy()
    scored["risk_score"] = scores["gradient boosting"]
    scored["risk_band"] = pd.cut(scored["risk_score"], [0, 0.05, 0.2, 0.5, 1.0], include_lowest=True,
                                 labels=["low", "elevated", "high", "critical"])
    return {
        "features": df, "split": sp, "models": {"logreg": lr, "hgb": hgb, "hgb_no_etd": hgb_no_etd},
        "valid_metrics": pd.DataFrame(valid_rows), "test_metrics": pd.DataFrame(test_rows),
        "test_by_type": pd.DataFrame(by_type), "importance": importance, "test_scores": scores,
        "calibration": calib,
        "economics": threshold_economics(y_te, scores["gradient boosting"]), "scored": scored,
    }
