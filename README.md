# Logistics Baggage Flow Simulation & Delay Risk Modeling

End-to-end data analytics project: simulate the baggage handling system (BHS) of a mid-size
European hub airport, build an analytical data model on top of the raw operational data,
analyse where and why bags get mishandled, and train a model that predicts the risk of a bag
missing its flight.

**Stack:** Python · pandas · NumPy · scikit-learn · (Power BI for the dashboard)

## Roadmap

| Stage | Content | Status |
|------:|---------|--------|
| 1 | Baggage flow simulation → raw operational data (flights, bags, scan events, reports) | ✅ done |
| 2 | Data cleaning, data-quality checks, star-schema data model | planned |
| 3 | Exploratory analysis & operational KPIs | planned |
| 4 | Mishandled-bag risk model (scikit-learn) | planned |
| + | Dashboard (Power BI) | planned |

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

## How to run

```bash
make setup      # virtualenv + dependencies
make data       # full simulation -> data/raw (+ data/sample), ~10 s
make test       # sanity tests of the simulation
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
scripts/generate_data.py   CLI
tests/                      sanity tests (process order, MCT, reproducibility, ...)
docs/data_dictionary.md
```
