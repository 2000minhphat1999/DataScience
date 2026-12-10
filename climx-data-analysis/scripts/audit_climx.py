#!/usr/bin/env python3
"""Read-only, chunk-aware audit for ClimX NetCDF and Zarr datasets."""
from __future__ import annotations

import argparse
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

NETCDF_SUFFIXES = {".nc", ".nc4", ".cdf"}


def discover(root: Path):
    found = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in NETCDF_SUFFIXES:
            found.append(path)
        elif path.is_dir() and path.suffix.lower() == ".zarr":
            found.append(path)
    return sorted(set(found))


def open_dataset(path: Path, chunks):
    if path.is_dir() or path.suffix.lower() == ".zarr":
        return xr.open_zarr(path, chunks=chunks, consolidated=None)
    return xr.open_dataset(path, chunks=chunks, decode_cf=True, mask_and_scale=True)


def json_safe(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.datetime64):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def file_size(path: Path):
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def scalar(data_array, method):
    value = getattr(data_array, method)()
    if hasattr(value.data, "compute"):
        value = value.compute()
    return value.item()


def audit_variable(name, data_array):
    row = {
        "variable": name,
        "dims": ",".join(data_array.dims),
        "shape": "x".join(map(str, data_array.shape)),
        "dtype": str(data_array.dtype),
        "units": data_array.attrs.get("units", ""),
    }
    if not np.issubdtype(data_array.dtype, np.number):
        row["scan_status"] = "SKIPPED_NON_NUMERIC"
        return row

    finite = np.isfinite(data_array)
    missing = data_array.isnull()
    finite_values = data_array.where(finite)
    row.update({
        "n_total": int(data_array.size),
        "n_missing": scalar(missing, "sum"),
        "n_finite": scalar(finite, "sum"),
        "n_nonfinite": scalar((~finite & ~missing).sum(), "sum"),
        "min": scalar(finite_values, "min"),
        "max": scalar(finite_values, "max"),
        "mean": scalar(finite_values, "mean"),
        "std": scalar(finite_values, "std"),
        "q01": float(finite_values.quantile(0.01).compute().item()),
        "median": float(finite_values.quantile(0.50).compute().item()),
        "q99": float(finite_values.quantile(0.99).compute().item()),
        "scan_status": "SCANNED",
    })
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Dataset root, e.g. /kaggle/input")
    parser.add_argument("--output", type=Path, default=Path("climx-audit"))
    parser.add_argument("--chunk", type=int, default=32, help="Chunk size for each dataset dimension")
    parser.add_argument("--skip-value-scan", action="store_true", help="Inspect metadata only")
    args = parser.parse_args()

    if args.chunk < 1:
        parser.error("--chunk must be >= 1")
    if not args.input.exists():
        parser.error(f"Input path does not exist: {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)
    files = discover(args.input)
    inventory, schemas, stats, errors = [], [], [], []

    for path in files:
        size = file_size(path)
        inventory.append({
            "path": str(path),
            "format": "zarr" if path.is_dir() else "netcdf",
            "size_bytes": size,
            "size_mb": round(size / 1024**2, 3),
        })
        try:
            metadata_ds = (
                xr.open_zarr(path, chunks=None, consolidated=None)
                if path.is_dir()
                else xr.open_dataset(path, chunks=None)
            )
            chunk_map = {dim: args.chunk for dim in metadata_ds.dims}
            metadata_ds.close()

            with open_dataset(path, chunk_map) as dataset:
                schema = {
                    "path": str(path),
                    "dimensions": dict(dataset.sizes),
                    "coordinates": {
                        key: {
                            "dims": list(value.dims),
                            "shape": list(value.shape),
                            "dtype": str(value.dtype),
                            "attrs": dict(value.attrs),
                        }
                        for key, value in dataset.coords.items()
                    },
                    "variables": {
                        key: {
                            "dims": list(value.dims),
                            "shape": list(value.shape),
                            "dtype": str(value.dtype),
                            "attrs": dict(value.attrs),
                        }
                        for key, value in dataset.data_vars.items()
                    },
                    "global_attributes": dict(dataset.attrs),
                }
                schemas.append(schema)

                if not args.skip_value_scan:
                    for name, variable in dataset.data_vars.items():
                        try:
                            stats.append({"file": str(path), **audit_variable(name, variable)})
                        except Exception as exc:
                            errors.append({
                                "file": str(path),
                                "variable": name,
                                "error": repr(exc),
                            })
        except Exception as exc:
            errors.append({
                "file": str(path),
                "error": repr(exc),
                "traceback": traceback.format_exc(limit=2),
            })

    pd.DataFrame(inventory).to_csv(args.output / "inventory.csv", index=False)
    pd.DataFrame(stats).to_csv(args.output / "statistics.csv", index=False)
    (args.output / "schema.json").write_text(
        json.dumps(schemas, indent=2, default=json_safe), encoding="utf-8"
    )

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_root": str(args.input),
        "files_found": len(files),
        "files_opened": len(schemas),
        "errors_count": len(errors),
        "value_scan": not args.skip_value_scan,
        "errors": errors,
        "notes": [
            "Source data was opened read-only.",
            "A full scan may require significant I/O and compute.",
            "Quantiles are computed per variable and may be expensive for large arrays.",
        ],
    }
    (args.output / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, default=json_safe), encoding="utf-8"
    )
    print(json.dumps({
        key: summary[key]
        for key in ("files_found", "files_opened", "errors_count", "value_scan")
    }, indent=2))
    print(f"Reports: {args.output.resolve()}")


if __name__ == "__main__":
    main()
