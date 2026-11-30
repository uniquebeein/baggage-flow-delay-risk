"""Build the cleaned star-schema data model from the raw extracts.

Usage:
    python scripts/build_model.py --raw data/raw --out data/processed --report reports/data_quality_report.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

from baggage_flow.pipeline.run import run_pipeline


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--report", type=Path, default=Path("reports/data_quality_report.md"))
    p.add_argument("--csv", action="store_true", help="also write CSV copies (Parquet is always written)")
    args = p.parse_args()

    res = run_pipeline(args.raw, args.out, args.report, write_csv=args.csv)
    print(f"Pipeline finished in {res['seconds']:.1f}s -> {args.out}")
    for name, df in res["model"].items():
        print(f"  {name:<24} {len(df):>10,} rows")
    print(res["checks"][["check_id", "n_failed_raw", "n_failed_clean", "status"]].to_string(index=False))
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
