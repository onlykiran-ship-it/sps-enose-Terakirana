"""Command-line entrypoints for E-NOSE SIGNAL LAB V2.0."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .inventory import dataset_inventory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E-NOSE SIGNAL LAB V2.0 Backend CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    inv_p = sub.add_parser("inventory", help="Run full 8-dataset ingestion & quality audit")
    inv_p.add_argument("--config", type=str, default=None, help="Path to config.toml")
    inv_p.add_argument("--output", type=str, default=None, help="Optional JSON report path")
    inv_p.add_argument("--limit", type=int, default=None, help="Optional max recordings per dataset")

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "inventory":
        out_path = Path(args.output) if args.output else (cfg.exports_root / "dataset_inventory_v2.json")
        report = dataset_inventory(cfg=cfg, max_recordings_per_dataset=args.limit, save_json_path=out_path)
        print(f"=== {report['app_name']} Inventory ({report['n_datasets']} datasets, {report['total_recordings']} recordings) ===")
        for d in report["datasets"]:
            print(
                f"[{d['order_index']:02d}] {d['dataset_id']:12s} | recs={d['n_recordings']:4d} "
                f"| N_med={d['median_n_samples']:6.1f} | gas={d['n_gas_channels']:2d} env={d['n_env_channels']:1d} "
                f"| axis={d['axis_type']:15s} | dt_reg={str(d['all_dt_regular']):5s} "
                f"| invalid={d['total_invalid_points']:6d} (err={d['total_error_codes']:6d}) "
                f"| spikes={d['total_spikes']:5d} | S&H={d['avg_sample_and_hold_pct']:5.1f}%"
            )
        print(f"Saved JSON report to: {out_path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
