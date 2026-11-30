"""Build small pre-aggregated CSV tables ("marts") for the Tableau Public dashboard.

Usage:
    python scripts/build_marts.py --processed data/processed --out data/marts
"""
from __future__ import annotations

import argparse
from pathlib import Path

from baggage_flow.analytics import build_marts, kpi_summary, load_model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("data/marts"))
    args = p.parse_args()

    model = load_model(args.processed)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in build_marts(model).items():
        df.to_csv(args.out / f"{name}.csv", index=False)
        print(f"  {name:<22} {len(df):>9,} rows")
    print(kpi_summary(model).round(4).to_string())


if __name__ == "__main__":
    main()
