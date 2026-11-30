# Logistics Baggage Flow Simulation & Delay Risk Modeling

End-to-end data analytics project: simulate the baggage handling system (BHS) of a mid-size
European hub airport, build an analytical data model on top of the raw operational data,
analyse where and why bags get mishandled, and train a model that predicts the risk of a bag
missing its flight.

**Stack:** Python · pandas · NumPy · scikit-learn · matplotlib · Tableau Public

## Roadmap

| Stage | Content | Status |
|------:|---------|--------|
| 1 | Baggage flow simulation → raw operational data (flights, bags, scan events, reports) | ✅ done |
| 2 | Data cleaning, data-quality checks, star-schema data model | ✅ done |
| 3 | Exploratory analysis & operational KPIs | ✅ done |
| 4 | Mishandled-bag risk model (scikit-learn) | ✅ done |
| + | Dashboard (Tableau Public) | in progress — [specification](docs/tableau_dashboard.md) |

## Stage 1 — the simulation

Why simulate? Real baggage data is confidential. A simulation built on how a hub really
works gives a dataset with realistic structure, realistic causes of failure — and realistic
mess.

**What is modelled**

* **Flight schedule (AODB)** — ~75 departures/day; the hub carrier flies in 5 connection
  *banks*, partners and long-haul carriers feed transfers, low-cost carriers fly point-to-point.
  Daily weather drives arrival/departure delays; a late inbound aircraft causes a
  *reactionary* delay of the next departure; snow adds de-icing time.
* **Passengers & bags** — load factor, bags per passenger by business model and haul,
  Christmas peak, priority and oversize bags; transfer bags are assigned to inbound flights
  with a connection ≥ the minimum connection time (MCT).
* **Baggage handling system** — every bag passes check-in → hold-baggage screening
  (L1/L2/L3) → sorter (automatic tag reading, manual encoding on no-read) → early bag
  storage → make-up chute → aircraft. Screening lines and the sorter are **FIFO queues with
  limited throughput**, sized like real infrastructure (to cover the 95th percentile of
  15-minute demand), so bank peaks and **random equipment outages** create backlogs.
* **Failures** — missed connections, late to make-up, long security inspection, mis-sorts,
  lost tags, loading errors, weight-restriction offloads; late bags can still be "hot loaded".

**Output** (`data/raw/`, 92 days, ~200 MB — see [data dictionary](docs/data_dictionary.md)):

| table | rows |
|---|---:|
| flights | 13.7k |
| bags | 543k |
| scan_events | 2.8M |
| mishandled_reports | 9.7k |

~1.8% of bags are mishandled (≈10 per 1,000 passengers; local 0.6%, transfer 6.1%).
Data-quality problems (duplicates, missing scans, a scanner clock off by one hour, bad weights,
inconsistent codes) are injected on purpose for stage 2.

A 3-day sample is versioned in [`data/sample/`](data/sample/); the full dataset is reproducible.

## Stage 2 — data quality & data model

`raw CSV → load (explicit types) → 17 data-quality checks → cleaning → bag journey → star schema (Parquet)`

| Issue found in raw data | Detected by | Fix |
|---|---|---|
| 135 flights with airline code like `"vl "` | integrity check vs master data | normalise |
| 3.2k missing / impossible bag weights | validity check | set to null + `weight_status` flag |
| 11k duplicate scans | same bag/event/location within 5 s | keep first |
| tag reader `ATR_02` 1 h ahead for 3 days after DST change | scans later than the next stage → per-device hourly anomaly | offset estimated (60 min) and corrected |
| re-filed, false and missing mishandled reports | report vs `LOADED` scan reconciliation | label built from both sources |

* The scan log (2.8M rows) is turned into **one row per bag** with stage timestamps, durations,
  flags and the outcome label — validated against simulation ground truth: **99.99 %** correct.
* Output: star schema — `fact_bag`, `fact_flight`, `fact_scan_event`, `fact_equipment_outage`
  + `dim_date` (with weather), `dim_airline`, `dim_airport`, `dim_aircraft`, `dim_event_type`.
  See the [data model](docs/data_model.md), the generated
  [data-quality report](reports/data_quality_report.md) and the walkthrough notebook
  [02_data_quality_and_model.ipynb](notebooks/02_data_quality_and_model.ipynb).

## Stage 3 — exploratory analysis & KPIs

Notebook: [03_eda_kpis.ipynb](notebooks/03_eda_kpis.ipynb) · metric definitions: [`analytics.py`](src/baggage_flow/analytics.py)
(all rates with 95 % Wilson confidence intervals).

| KPI | Value |
|---|---:|
| Mishandled bags per 1,000 passengers (MBR) | 10.3 |
| Mishandled rate — local / transfer bags | 0.6 % / 6.1 % |
| On-time performance (≤ 15 min) — departures / arrivals | 77 % / 82 % |
| Median / p90 time in the baggage system | 13 / 46 min |

**Key findings**

1. **71 % of mishandled bags are missed connections.** Transfer bags are 22 % of volume but fail 10× more often.
2. **The risk is concentrated and predictable:** 7 % of transfer bags — connection < 75 min *and* inbound flight
   > 15 min late — cause **66 %** of transfer failures. The inbound delay is known before landing.
3. **Point of no return:** below ~25 min of actual connection a bag almost never makes it; 50 % risk at ~32 min.
4. **Late check-in:** bags dropped < 60 min before departure are 12 % of local bags but 68 % of local failures.
5. **Bottlenecks:** screening time triples in the busiest 15-min windows of the non-Schengen and transfer lines;
   equipment outages and L3 security searches each raise the risk ~×2.5; December is structurally worse.
6. **Traps avoided:** airline comparison is confounded by transfer mix; remote stands look safer overall but are
   worse within each bag type (Simpson's paradox).

![Transfer risk by connection and inbound delay](reports/figures/connection_risk_heatmap.png)

## Stage 4 — mishandled-bag risk model

Notebook: [04_risk_model.ipynb](notebooks/04_risk_model.ipynb) · code: [`risk_model.py`](src/baggage_flow/risk_model.py)
· metrics: [model_metrics.md](reports/model_metrics.md)

**Decision point, no leakage.** Local bags are scored at check-in, transfer bags when the inbound aircraft lands —
only information available at that moment is used (schedule, inbound delay, expected departure delay, real-time
load of the screening line in the previous 30 min, running equipment outages). Post-decision columns are listed
in `LEAKY` and a test guarantees none of them becomes a feature.

**Honest evaluation.** Time-based split: train Oct – mid Nov, model selection on 16–30 Nov, a single final test on
December (peak season, never seen in training).

| December test | PR-AUC | flag top 2 % of bags → precision / recall |
|---|---:|---:|
| Rule derived from the EDA | 0.15 | (flags 5 %: 25 % / 57 %) |
| Logistic regression (splines) | 0.74 | 68 % / 66 % |
| **Gradient boosting** | **0.77** | **73 % / 70 %** |
| Gradient boosting without ETD (ablation) | 0.65 | 64 % / 61 % |

* Flagging ~120 bags a day for priority handling catches ~70 % of all failures. Under stated cost assumptions
  (€100 per mishandled bag, €15 per action, 50 % saved) that is **≈ €84k net saving in December**.
* Transfer bags are highly predictable (PR-AUC 0.94); local bags much less (0.31) — their failures happen after
  check-in, so a second scoring point after screening is the next step.
* Calibration is good for high-risk bags; December's distribution shift makes low/mid scores ~1.5–2× optimistic →
  recalibrate on recent weeks.
* Synthetic data has cleaner mechanisms than a real airport — the **method** is the deliverable.

![Precision-recall on December](reports/figures/precision_recall_test.png)

## How to run

```bash
make setup      # virtualenv + dependencies
make data       # full simulation -> data/raw (+ data/sample), ~10 s
make transform  # stage 2: clean + build the star schema -> data/processed (~30 s)
make train      # stage 4: train + evaluate the risk model (~30 s), export December risk scores
make marts      # Tableau tables (bags + flights) -> data/marts
make all        # everything above, from scratch
make test       # tests: simulation rules + pipeline recovers the truth
```

Custom run: `python scripts/generate_data.py --days 30 --seed 7 --out data/raw`

## Project structure

```
src/baggage_flow/
  config.py      simulation settings (period, seed, capacity sizing, outages)
  reference.py   airports, airlines, aircraft, route network
  schedule.py    flights, weather, delays, stands, make-up chutes
  bags.py        passengers, bags, transfer connections, check-in times
  queueing.py    FIFO queues with time-varying capacity, equipment outages
  flow.py        the bag journey through the BHS and failure root causes
  events.py      scan events and mishandled-bag reports
  quality.py     injected data-quality issues
  simulate.py    orchestration and export
  analytics.py   KPI definitions, confidence intervals, Tableau tables
  risk_model.py  features at the decision point, time split, models, evaluation, economics
  viz.py         shared chart style
  pipeline/      stage 2: load, rules, checks, clean, journey, model, run
scripts/generate_data.py   CLI - simulation
scripts/build_model.py     CLI - cleaning + data model
scripts/build_marts.py     CLI - dashboard tables
scripts/train_model.py     CLI - risk model
notebooks/                 analysis walkthroughs
reports/                   generated data-quality & model reports, key figures
tests/                      sanity tests (process order, MCT, reproducibility, ...)
docs/data_dictionary.md    raw layer
docs/data_model.md         processed layer (star schema)
docs/tableau_dashboard.md  dashboard specification
```
