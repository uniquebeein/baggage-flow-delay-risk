"""Build the two tidy CSV tables for the Tableau dashboard (bags + flights, related on flight_id).

Usage:
    python scripts/build_marts.py --processed data/processed --out data/marts
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from baggage_flow.analytics import build_marts, kpi_summary, load_model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("data/marts"))
    args = p.parse_args()

    model = load_model(args.processed)
    scores_file = Path("data/model/bag_risk_scores.parquet")
    scores = pd.read_parquet(scores_file) if scores_file.exists() else None
    if scores is None:
        print("note: no risk scores yet - run `make train` first to include them")
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("mart_*.csv"):          # previous mart layout
        old.unlink()
    for name, df in build_marts(model, scores).items():
        df.to_csv(args.out / f"{name}.csv", index=False)
        print(f"  {name:<22} {len(df):>9,} rows")
    print(kpi_summary(model).round(4).to_string())


if __name__ == "__main__":
    main()
