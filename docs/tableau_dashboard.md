# Tableau dashboard — specification

Three dashboards on top of two tidy tables, built in Tableau Desktop / Tableau Public and
published to Tableau Public. Data: `make all` (or `make train && make marts`) writes
`data/marts/tableau_bags.csv` and `data/marts/tableau_flights.csv`.

![Wireframe](img/tableau_wireframe.png)

## 1. Data source

| Table | Grain | Rows | Used for |
|---|---|---:|---|
| `tableau_bags.csv` | one bag | 543k | every bag metric, buckets, December risk score |
| `tableau_flights.csv` | one flight movement | 13.7k | passengers (for MBR), on-time performance |

**Relationship** (logical layer, not a join): `tableau_bags.flight_id = tableau_flights.flight_id`.
Tableau aggregates each table at its own level of detail, so passengers are not multiplied by the
number of bags — the classic join fan-out problem is avoided.

Field types to check after connecting:
* `bag_tag`, `flight_id`, `date_key`, `bank` → **String** (dimension)
* `date`, `week_start` → Date; `scheduled_departure`, `scheduled_time` → Date & Time
* 0/1 flags (`mishandled`, `is_transfer`, `outage_exposed`, `is_test_period`, `on_time_15`, …) → Number (measure)

Before publishing to Tableau Public the data source must be an **extract** (Data Source tab → Extract).

## 2. Calculated fields

| Name | Formula | Meaning |
|---|---|---|
| `Bags` | `COUNT([Bag Tag])` | checked bags |
| `Mishandled Bags` | `SUM([Mishandled])` | bags that did not travel on their flight |
| `Mishandled Rate` | `SUM([Mishandled]) / COUNT([Bag Tag])` | share of bags mishandled |
| `MBR per 1000 Pax` | `SUM([Mishandled]) / SUM([Pax Count]) * 1000` | industry headline metric |
| `Transfer Mishandled Rate` | `SUM([Mishandled] * [Is Transfer]) / SUM([Is Transfer])` | rate for transfer bags |
| `OTP15 Departures` | `AVG(IF [Direction] = "DEP" THEN [On Time 15] END)` | share of departures ≤ 15 min late |
| **Parameter** `Risk Threshold` | Float, range 0.01 – 0.95, step 0.01, current value 0.23 | slider on dashboard 3 |
| `Flagged` | `IF [Risk Score] >= [Risk Threshold] THEN 1 ELSE 0 END` | bag is put on the priority list |
| `Caught` | `[Flagged] * [Mishandled]` | flagged and really at risk |
| `Recall` | `SUM([Caught]) / SUM([Mishandled])` | share of failures caught |
| `Precision` | `SUM([Caught]) / SUM([Flagged])` | share of flagged bags that really fail |
| `Flagged per Day` | `SUM([Flagged]) / COUNTD([Date])` | workload for the hot-transfer team |
| `Net Saving EUR` | `SUM([Caught]) * 0.5 * 100 - SUM([Flagged]) * 15` | assumptions: €100 per failure, €15 per action, 50 % saved |

## 3. Sheets

Sorting buckets: right-click the bucket field → *Sort* → *Sort by: Field* → `…_order`, Minimum.
Colours: single measure = blue `#2a78d6`; heatmap = sequential *Blue*; never a rainbow.

### Dashboard 1 · Overview
| Sheet | Columns | Rows | Marks | Notes |
|---|---|---|---|---|
| BAN Bags | – | – | Text: `Bags` | number format `#,##0` |
| BAN Mishandled | – | – | Text: `Mishandled Bags` | |
| BAN MBR | – | – | Text: `MBR per 1000 Pax` | format `0.0` |
| BAN Transfer rate | – | – | Text: `Transfer Mishandled Rate` | percentage, 1 decimal |
| BAN OTP15 | – | – | Text: `OTP15 Departures` | percentage, 0 decimals |
| MBR by week | `WEEK(Week Start)` (continuous) | `MBR per 1000 Pax` | Line | reference band 19–31 Dec labelled "Christmas peak" |
| Root causes | `Mishandled Bags` | `Mishandled Reason` | Bar | filter out Null; quick table calc *Percent of Total*; sort descending |
| Rate by airline | `Mishandled Rate` | `Airline Name`, `Bag Type` | Bar | Color: `Bag Type`; bars side by side — a rate must never be stacked (two rates do not add up) |

Number formats: `Bags`, `Mishandled Bags` → Number (Custom), 0 decimals, thousands separator;
`MBR per 1000 Pax` → 1 decimal; only the rates (`Mishandled Rate`, `Transfer Mishandled Rate`,
`OTP15 Departures`, `Recall`, `Precision`) → Percentage.

Filters (apply to *All using this data source*): `Date` (range), `Airline Name`, `Bag Type`.

### Dashboard 2 · Where & why
| Sheet | Columns | Rows | Marks | Notes |
|---|---|---|---|---|
| Transfer heatmap | `Inbound Delay Bucket` | `Connection Bucket` | Square; Color + Label: `Mishandled Rate` | filter `Is Transfer` = 1; both buckets sorted by their `_order` |
| Check-in lead | `Checkin Lead Bucket` | `Mishandled Rate` | Bar | filter `Bag Type` = LOCAL |
| Hourly profile | `Dep Hour` (discrete) | `Bags` / `Mishandled Rate` (two rows, **not** dual axis) | Bar | `Bags` divided by `COUNTD(Date)` → bags per day |
| Outage effect | `Outage Exposed` (discrete) | `Mishandled Rate` | Bar | alias 0 → "normal", 1 → "passed a failed machine" |

### Dashboard 3 · Risk model (December test)
All sheets: filter `Is Test Period` = 1. Show the `Risk Threshold` parameter control (slider).

| Sheet | Content |
|---|---|
| BANs | `Flagged per Day`, `Recall`, `Precision`, `Net Saving EUR` |
| Risk band check | Columns `Risk Band` (sorted by `Risk Band Order`), Rows `Mishandled Rate`, Label `Bags` — observed failure rate per predicted band (does the model rank correctly?) |
| At-risk list | Rows: `Scheduled Departure`, `Flight Id`, `Bag Tag`, `Connection Bucket`, `Inbound Delay Min`; Text: `Risk Score` (format %); filter `Flagged` = 1, `Is Transfer` = 1; sort by `Risk Score` descending; filters `Date`, `Bank` |

## 4. Layout & publishing
* Dashboard size: **Fixed 1366 × 900** (looks the same for every viewer on Tableau Public).
* Title on each dashboard + one sentence of insight (e.g. "7 % of transfer bags cause 66 % of transfer failures").
* Optionally combine the three dashboards into a **Story**.
* Publish: *Server → Tableau Public → Save to Tableau Public As…* (Tableau Public app: *File → Save to Tableau Public*).
  Data is synthetic, so a public workbook is fine. Put the link into the README.
