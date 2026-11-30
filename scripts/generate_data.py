"""Generate the raw dataset.

Usage:
    python scripts/generate_data.py --out data/raw --sample-out data/sample
    python scripts/generate_data.py --days 14 --seed 7 --out data/raw_small
"""
from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

from baggage_flow.config import SimulationConfig
from baggage_flow.simulate import run_simulation, sample_tables, to_raw_tables, truth_table, write_tables


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=date.fromisoformat, default=SimulationConfig.start_date)
    p.add_argument("--days", type=int, default=SimulationConfig.n_days)
    p.add_argument("--seed", type=int, default=SimulationConfig.seed)
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--sample-out", type=Path, default=None, help="also write a 3-day sample here")
    p.add_argument("--clean", action="store_true", help="do not inject data-quality issues")
    args = p.parse_args()

    cfg = SimulationConfig(start_date=args.start, n_days=args.days, seed=args.seed,
                           inject_data_quality_issues=not args.clean)
    t0 = time.perf_counter()
    sim = run_simulation(cfg)
    tables = to_raw_tables(sim, cfg)
    write_tables(tables, args.out)
    truth = truth_table(sim)
    (args.out / "_truth").mkdir(exist_ok=True)
    truth.to_parquet(args.out / "_truth" / "bag_truth.parquet", index=False)
    if args.sample_out:
        write_tables(sample_tables(tables), args.sample_out)

    j = sim["journeys"]
    print(f"Simulated {cfg.n_days} days in {time.perf_counter() - t0:.1f}s -> {args.out}")
    for name, df in tables.items():
        print(f"  {name:<20} {len(df):>10,} rows")
    print(f"  mishandled bags: {j['is_mishandled'].mean():.2%} "
          f"(local {j.loc[~j['is_transfer'], 'is_mishandled'].mean():.2%}, "
          f"transfer {j.loc[j['is_transfer'], 'is_mishandled'].mean():.2%})")


if __name__ == "__main__":
    main()
