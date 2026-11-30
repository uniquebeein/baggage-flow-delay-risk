# Data model — processed layer (`data/processed/`)

Built by `scripts/build_model.py` from the raw extracts. Format: Parquet (typed, compressed,
read natively by pandas and Power BI); add `--csv` for CSV copies.

## Layers

```
data/raw/        "bronze"  - extracts as received, with their defects
   │  load (explicit dtypes) → checks → clean → bag journey
   ▼
data/processed/  "gold"    - star schema for analysis, BI and modelling
reports/data_quality_report.md - what was checked and fixed on every run
```

## Star schema

```mermaid
erDiagram
    dim_date        ||--o{ fact_flight           : date_key
    dim_date        ||--o{ fact_bag              : date_key
    dim_date        ||--o{ fact_scan_event       : date_key
    dim_date        ||--o{ fact_equipment_outage : date_key
    dim_airline     ||--o{ fact_flight           : airline_code
    dim_airline     ||--o{ fact_bag              : airline_code
    dim_airport     ||--o{ fact_flight           : "iata_code = airport_code"
    dim_airport     ||--o{ fact_bag              : "iata_code = destination"
    dim_aircraft    ||--o{ fact_flight           : aircraft_type
    fact_flight     ||--o{ fact_bag              : "flight_id (departure)"
    fact_bag        ||--o{ fact_scan_event       : bag_tag
    dim_event_type  ||--o{ fact_scan_event       : event_type
```

| Table | Grain | Rows | Role |
|-------|-------|-----:|------|
| `fact_bag` | one checked bag | 543k | **main analytical table** - journey, durations, flags, outcome label |
| `fact_flight` | one flight movement (DEP or ARR) | 13.7k | delays/OTP; also the flight dimension of `fact_bag` |
| `fact_scan_event` | one (cleaned) scan | 2.79M | process / throughput analysis per stage and hour |
| `fact_equipment_outage` | one outage | 66 | BHS reliability |
| `dim_date` | one day | 92 | calendar + daily weather |
| `dim_airline`, `dim_airport`, `dim_aircraft` | master data | small | descriptive attributes |
| `dim_event_type` | one journey stage | 9 | stage order and description (sort scans in BI) |

**Why a star schema?** Facts hold events and numbers, dimensions hold descriptions. Every
question becomes "filter dimensions, aggregate a fact" - simple SQL / DAX, no duplicated
attributes, and exactly the shape Power BI is optimised for.

## fact_bag — key columns

| Group | Columns |
|-------|---------|
| Keys | `bag_tag` (PK), `flight_id` (departure), `inbound_flight_id`, `date_key`, `airline_code`, `destination`, `inbound_origin`, `aircraft_type` |
| Bag | `bag_type` LOCAL/TRANSFER, `is_priority`, `is_oversize`, `weight_kg`, `weight_status`, `checkin_channel` |
| Flight context | `std_ts`/`atd_ts`, `dep_delay_min`, `sta_ts`/`ata_ts`, `inbound_delay_min`, `sched_connection_min`, `actual_connection_min`, `checkin_lead_min`, `dep_hour`, `bank`, `haul`, `terminal`, stand types |
| Journey timestamps | `ts_entry`, `ts_checkin`, `ts_inbound_unload`, `ts_transfer_input`, `ts_screening`, `ts_sorter`, `ts_ebs_store`, `ts_makeup_first`, `ts_makeup_last`, `ts_loaded`, `ts_offloaded`, `makeup_cutoff_ts` |
| Durations (min) | `entry_to_screening_min`, `to_sorter_min`, `sorter_to_makeup_min`, `time_in_bhs_min`, `makeup_margin_min` (positive = at make-up this long before cut-off) |
| Process results | `screening_line`, `screening_result` (L1/L2/L3), `sorter_result` (ATR_READ / MANUAL_ENCODE), `n_makeup_scans` |
| Flags | `used_ebs`, `is_missorted`, `is_hot_loaded`, `is_offloaded`, `missing_*_scan`, `has_corrected_ts`, `expects_screening` |
| Outcome | `is_mishandled`, `label_source`, `mishandled_reason`, `report_id`, `reported_at` |

### Outcome label

| LOADED scan | report | at make-up in time | `is_mishandled` | `label_source` |
|---|---|---|---|---|
| yes | no | – | False | `SCAN_LOADED` |
| yes | yes | – | False | `FALSE_CLAIM` |
| no | yes | – | **True** | `REPORT` |
| no | no | no / offloaded | **True** | `SCAN_INFERRED` |
| no | no | yes (≥ 5 min before cut-off) | False | `LOADED_UNSCANNED` |

Validated against the simulation's ground truth: **99.99 %** of labels correct.

> ⚠️ **Leakage warning for stage 4.** Many columns are only known *after* the outcome
> (`ts_loaded`, `makeup_margin_min`, `report_*`, `label_source`, ...). A predictive model
> may only use what is known at prediction time - this is decided explicitly in stage 4.

## fact_flight — notes

* `airport_code` is the airport at the other end (destination for DEP, origin for ARR).
* `is_delayed_15` follows the industry on-time definition (> 15 min late).
* `bags_total`, `bags_transfer`, `bags_mishandled`: for **DEP** = bags booked on the flight;
  for **ARR** = transfer bags that arrived on it. Always filter by `direction` before summing,
  otherwise transfer bags are counted twice.

## Cleaning rules (summary)

| Issue | Rule |
|-------|------|
| airline code `"vl "` | `strip` + `upper` |
| weight missing / 0 / 999 | invalid → null, reason in `weight_status`; no imputation in this layer |
| duplicate scans | same bag + event + location within 5 s → keep first |
| reader clock drift | detect per device/hour (> 50 % impossible scans), estimate offset (60 min), correct only scans that stay after the previous scan |
| re-filed reports | keep first filing per `report_id` |
| false / missing reports | resolved by the label reconciliation above |

All business rules (cut-offs, thresholds, stage order) live in
[`src/baggage_flow/pipeline/rules.py`](../src/baggage_flow/pipeline/rules.py).
