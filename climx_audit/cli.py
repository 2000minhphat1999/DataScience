from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .inspect import audit_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only inventory and schema audit for ClimX NetCDF/Zarr data."
    )
    parser.add_argument("--input", required=True, type=Path, help="File or directory containing ClimX data")
    parser.add_argument("--output", type=Path, default=Path("reports"), help="Directory for audit reports")
    parser.add_argument(
        "--compute-stats",
        action="store_true",
        help="Compute min/max/mean/std and missing fractions; may require substantial I/O.",
    )
    parser.add_argument("--chunks", default="auto", help="xarray/Dask chunk setting (default: auto; use 'none' to disable)")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    chunks = None if args.chunks.lower() == "none" else args.chunks
    report = audit_path(args.input, compute_stats=args.compute_stats, chunks=chunks)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    pd.DataFrame(report["files"]).to_csv(args.output / "files.csv", index=False)
    pd.DataFrame(report["variables"]).to_csv(args.output / "variables.csv", index=False)

    print(f"Scanned files: {len(report['files'])}")
    print(f"Opened datasets: {sum(row['status'] == 'ok' for row in report['files'])}")
    print(f"Variables: {len(report['variables'])}")
    print(f"Report: {args.output.resolve() / 'audit.json'}")
    if report["errors"]:
        print(f"Errors: {len(report['errors'])} (see audit.json)")
    return 0 if not report["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
