<p align="center">
  <img src="assets/hero.png" alt="Baggage Flow & Delay Risk Modeling — transfer bags mishandled by connection time and inbound delay" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/-Python_3.10+-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/-pandas-150458?logo=pandas&logoColor=white" alt="pandas" />
  <img src="https://img.shields.io/badge/-NumPy-013243?logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/-scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/-Jupyter-F37626?logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/-Tableau-E97627?logo=tableau&logoColor=white" alt="Tableau" />
  <img src="https://img.shields.io/badge/-pytest-0A9EDC?logo=pytest&logoColor=white" alt="pytest" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/stages-4%2F4_done-2ea44f" alt="Stages 4 of 4 done" />
  <img src="https://img.shields.io/badge/tests-19_passing-2ea44f?logo=pytest&logoColor=white" alt="19 tests passing" />
  <img src="https://img.shields.io/badge/PR--AUC-0.77-2a78d6" alt="PR-AUC 0.77 on the December test" />
  <img src="https://img.shields.io/badge/label_accuracy-99.99%25-2a78d6" alt="Label accuracy 99.99%" />
  <img src="https://img.shields.io/badge/data-synthetic-8a8984" alt="Synthetic data" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license" /></a>
  <a href="https://public.tableau.com/app/profile/maksym.pyrizhkov/viz/BaggageFlowDelayRisk/Overview"><img src="https://img.shields.io/badge/Tableau_Public-live_dashboard-E97627?logo=tableau&logoColor=white" alt="Live dashboard on Tableau Public" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#key-results">Key results</a> ·
  <a href="#the-four-stages">The four stages</a> ·
  <a href="#dashboard">Dashboard</a> ·
  <a href="#project-structure">Structure</a>
</p>

> [!NOTE]
> **All data is synthetic.** Real baggage data is confidential, so the project starts by simulating a
> mid-size European hub airport. The simulation follows how a real baggage handling system (BHS) works —
> including its failure modes and its messy data — so every later step faces realistic problems.

# Baggage Flow & Delay Risk Modeling

An end-to-end data analytics project: simulate a hub airport's baggage handling system, turn 2.8 million
raw scan events into a clean analytical data model, find **where and why bags miss their flights**, and
train a model that flags the bags at risk early enough for the ground team to save them.

```text
simulate -> load -> 17 quality checks -> clean -> star schema -> KPIs & EDA -> risk model -> dashboard
```

> Simulate the mess. Clean it. Find the cause. Predict the risk.

| At a glance        |          Count | What it is                                                              |
| ------------------ | -------------: | ----------------------------------------------------------------------- |
| Simulated period   |        92 days | Oct – Dec 2025, including the Christmas peak                            |
| Checked bags       |           543k | Local and transfer bags across 13.7k flight movements                   |
| Scan events        |           2.8M | Every bag's journey: check-in → screening → sorter → make-up → aircraft |
| Data-quality checks|             17 | Uniqueness, validity, completeness, consistency, integrity              |
| Notebooks          |              3 | Data quality & model · EDA & KPIs · risk model                          |
| Tests              |             19 | Simulation rules, pipeline recovers the ground truth, no data leakage   |

<div align="center">

<table aria-label="Main project links">
<tr>
<td width="33%" align="center">
  <a href="notebooks/03_eda_kpis.ipynb"><strong>📓 Analysis notebooks</strong></a><br />
  <sub>EDA, KPIs with confidence intervals, risk model</sub>
</td>
<td width="33%" align="center">
  <a href="docs/data_model.md"><strong>🗂️ Data model</strong></a><br />
  <sub>Star schema · <a href="docs/data_dictionary.md">data dictionary</a></sub>
</td>
<td width="33%" align="center">
  <a href="https://public.tableau.com/app/profile/maksym.pyrizhkov/viz/BaggageFlowDelayRisk/Overview"><strong>📊 Live dashboard</strong></a><br />
  <sub>Tableau Public · <a href="docs/tableau_dashboard.md">how it was built</a></sub>
</td>
</tr>
</table>

</div>

## Key results

| KPI (Oct – Dec 2025)                                     |         Value |
| -------------------------------------------------------- | ------------: |
| Mishandled bags per 1,000 passengers (MBR)               |      **10.3** |
| Mishandled rate — local / transfer bags                  | 0.6 % / 6.1 % |
| On-time performance (≤ 15 min) — departures / arrivals   |   77 % / 82 % |
| Median / p90 time in the baggage system                  |   13 / 46 min |

1. **71 % of mishandled bags are missed connections.** Transfer bags are 22 % of volume but fail 10× more often.
2. **The risk is concentrated and predictable.** 7 % of transfer bags — connection < 75 min *and* inbound
   flight > 15 min late — cause **66 %** of transfer failures. The inbound delay is known before landing.
3. **Point of no return.** Below ~25 min of actual connection a bag almost never makes it; 50 % risk at ~32 min.
4. **Late check-in.** Bags dropped < 60 min before departure are 12 % of local bags but 68 % of local failures.
5. **Bottlenecks.** Equipment outages and L3 security searches each raise the risk ~×2.5; December is structurally worse.
6. **Traps avoided.** Airline comparison is confounded by transfer mix; remote stands look safer overall but are
   worse within each bag type (Simpson's paradox).

> [!TIP]
> **Business case.** Flagging ~120 bags a day for priority handling catches ~70 % of all failures.
> Under stated assumptions (€100 per mishandled bag, €15 per action, 50 % of actions succeed) that is
> **≈ €84k net saving in December alone**.

## Quick start

```bash
git clone https://github.com/uniquebeein/baggage-flow-delay-risk.git
cd baggage-flow-delay-risk
make setup      # virtualenv + dependencies
make all        # simulate -> clean & model -> train -> dashboard tables (a few minutes)
make test       # 19 tests
```

<details>
<summary><strong>Run step by step</strong></summary>

```bash
make data       # full simulation -> data/raw (+ data/sample), ~10 s
make transform  # stage 2: clean + build the star schema -> data/processed (~30 s)
make train      # stage 4: train + evaluate the risk model (~30 s), export December risk scores
make marts      # Tableau tables (bags + flights) -> data/marts
```

Custom simulation: `python scripts/generate_data.py --days 30 --seed 7 --out data/raw`

A 3-day sample is versioned in [`data/sample/`](data/sample/); everything else is reproducible from the seed.

</details>

## The four stages

| Stage | What                                                       | Output                                    | Status |
| ----: | ---------------------------------------------------------- | ----------------------------------------- | :----: |
|     1 | Baggage flow simulation                                    | raw flights, bags, scans, reports         |   ✅   |
|     2 | Data quality checks, cleaning, star-schema data model      | Parquet star schema + DQ report           |   ✅   |
|     3 | Exploratory analysis & operational KPIs                    | notebook, KPI definitions, figures        |   ✅   |
|     4 | Mishandled-bag risk model (scikit-learn)                   | model, December risk scores, economics    |   ✅   |
|     + | Dashboard (Tableau Public)                                 | [3 interactive dashboards](https://public.tableau.com/app/profile/maksym.pyrizhkov/viz/BaggageFlowDelayRisk/Overview)         |   ✅   |

### Stage 1 — the simulation

<details>
<summary><strong>What is modelled</strong></summary>

* **Flight schedule (AODB)** — ~75 departures/day; the hub carrier flies in 5 connection *banks*, partners and
  long-haul carriers feed transfers, low-cost carriers fly point-to-point. Daily weather drives delays; a late
  inbound aircraft causes a *reactionary* delay of the next departure; snow adds de-icing time.
* **Passengers & bags** — load factor, bags per passenger by business model and haul, Christmas peak, priority and
  oversize bags; transfer bags are assigned to inbound flights with a connection ≥ the minimum connection time (MCT).
* **Baggage handling system** — check-in → hold-baggage screening (L1/L2/L3) → sorter (automatic tag reading,
  manual encoding on no-read) → early bag storage → make-up chute → aircraft. Screening lines and the sorter are
  **FIFO queues with limited throughput**, sized like real infrastructure (95th percentile of 15-minute demand),
  so bank peaks and **random equipment outages** create backlogs.
* **Failures** — missed connections, late to make-up, long security inspection, mis-sorts, lost tags, loading
  errors, weight-restriction offloads; late bags can still be "hot loaded".

</details>

| Raw table          |  Rows |
| ------------------ | ----: |
| flights            | 13.7k |
| bags               |  543k |
| scan_events        |  2.8M |
| mishandled_reports |  9.7k |

~1.8 % of bags are mishandled (≈ 10 per 1,000 passengers). Data-quality problems are injected on purpose for
stage 2. Details: [data dictionary](docs/data_dictionary.md).

### Stage 2 — data quality & data model

```text
raw CSV -> load (explicit types) -> 17 data-quality checks -> cleaning -> bag journey -> star schema (Parquet)
```

| Issue found in raw data                                  | Detected by                                         | Fix                                     |
| -------------------------------------------------------- | --------------------------------------------------- | --------------------------------------- |
| 135 flights with airline code like `"vl "`               | integrity check vs master data                      | normalise                               |
| 3.2k missing / impossible bag weights                    | validity check                                      | null + `weight_status` flag             |
| 11k duplicate scans                                      | same bag / event / location within 5 s              | keep first                              |
| tag reader `ATR_02` 1 h ahead for 3 days after DST change | scans later than the next stage → hourly anomaly   | offset estimated (60 min) and corrected |
| re-filed, false and missing mishandled reports           | report vs `LOADED` scan reconciliation              | label built from both sources           |

The scan log is turned into **one row per bag** with stage timestamps, durations, flags and the outcome label —
validated against the simulation ground truth: **99.99 %** correct.
→ [data model](docs/data_model.md) · [data-quality report](reports/data_quality_report.md) ·
[notebook](notebooks/02_data_quality_and_model.ipynb)

### Stage 3 — exploratory analysis & KPIs

All rates come with 95 % Wilson confidence intervals; every metric is defined once in
[`analytics.py`](src/baggage_flow/analytics.py), so the notebook and the dashboard compute the same number.
→ [notebook](notebooks/03_eda_kpis.ipynb)

![Transfer risk by connection and inbound delay](reports/figures/connection_risk_heatmap.png)

### Stage 4 — mishandled-bag risk model

> [!IMPORTANT]
> **Decision point, no leakage.** Local bags are scored at check-in, transfer bags when the inbound aircraft
> lands — only information available at that moment is used. Post-decision columns are listed in `LEAKY`, and
> a test guarantees none of them becomes a feature. Time-based split: train Oct – mid Nov, select on 16–30 Nov,
> **one final test on December** (peak season, never seen in training).

| December test                            | PR-AUC | Flag top 2 % of bags → precision / recall |
| ---------------------------------------- | -----: | ----------------------------------------: |
| Rule derived from the EDA                |   0.15 |                (flags 5 %: 25 % / 57 %)   |
| Logistic regression (splines)            |   0.74 |                               68 % / 66 % |
| **Gradient boosting**                    | **0.77** |                         **73 % / 70 %** |
| Gradient boosting without ETD (ablation) |   0.65 |                               64 % / 61 % |

<details>
<summary><strong>What else the evaluation shows</strong></summary>

* Transfer bags are highly predictable (PR-AUC 0.94); local bags much less (0.31) — their failures happen after
  check-in, so a second scoring point after screening is the next step.
* Calibration is good for high-risk bags; December's distribution shift makes low/mid scores ~1.5–2× optimistic →
  recalibrate on recent weeks.
* Synthetic data has cleaner mechanisms than a real airport — the **method** is the deliverable.

</details>

→ [notebook](notebooks/04_risk_model.ipynb) · [`risk_model.py`](src/baggage_flow/risk_model.py) ·
[model metrics](reports/model_metrics.md)

![Precision-recall on December](reports/figures/precision_recall_test.png)

## Dashboard

**▶ [Open the live dashboard on Tableau Public](https://public.tableau.com/app/profile/maksym.pyrizhkov/viz/BaggageFlowDelayRisk/Overview)**

Three Tableau dashboards on two related tables (bags and flights, joined by a relationship to avoid fan-out):

| Dashboard        | Question it answers                                                         |
| ---------------- | --------------------------------------------------------------------------- |
| **Overview**     | How many bags do we mishandle, how is it trending, what are the root causes? |
| **Where & why**  | Which connections, check-in times, hours and outages drive the failures?    |
| **Risk model**   | If the team checks every bag above a risk threshold — what do we catch and save? |

<a href="https://public.tableau.com/app/profile/maksym.pyrizhkov/viz/BaggageFlowDelayRisk/Overview"><img src="assets/dashboard_overview.png" alt="Overview dashboard: KPIs, weekly MBR, root causes and rate by airline" width="100%" /></a>

<table aria-label="Other dashboards">
<tr>
<td width="50%" align="center">
  <a href="https://public.tableau.com/app/profile/maksym.pyrizhkov/viz/BaggageFlowDelayRisk/Wherewhy"><img src="assets/dashboard_where_why.png" alt="Where and why dashboard: transfer heatmap, late check-in, hourly profile, outage effect" width="100%" /></a><br />
  <sub><strong>Where &amp; why</strong> — connection × inbound delay heatmap, late check-in, bank hours, outages</sub>
</td>
<td width="50%" align="center">
  <a href="https://public.tableau.com/app/profile/maksym.pyrizhkov/viz/BaggageFlowDelayRisk/Riskmodel"><img src="assets/dashboard_risk_model.png" alt="Risk model dashboard: threshold slider, recall, precision, net saving, risk bands, at-risk list" width="100%" /></a><br />
  <sub><strong>Risk model</strong> — threshold slider drives recall, precision, workload and net saving</sub>
</td>
</tr>
</table>

Workbook: [`tableau/baggage_flow_dashboard.twb`](tableau/) (data from `make marts`) ·
build guide: [docs/tableau_dashboard.md](docs/tableau_dashboard.md).

## Project structure

<details>
<summary><strong>Show the tree</strong></summary>

```text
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
scripts/                   CLIs: generate_data, build_model, train_model, build_marts
notebooks/                 analysis walkthroughs (02 data quality, 03 EDA, 04 risk model)
reports/                   generated data-quality & model reports, key figures
tableau/                   Tableau workbook
tests/                     simulation rules, pipeline recovers the truth, no leakage
docs/                      data dictionary, data model, dashboard specification
```

</details>

<p align="center"><sub>Built as a data analyst portfolio project · Python · pandas · scikit-learn · Tableau</sub></p>
