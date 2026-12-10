#!/usr/bin/env python3
"""Read-only, chunk-aware audit for ClimX NetCDF and Zarr datasets."""
from __future__ import annotations

import argparse
import json
import math
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

NETCDF_SUFFIXES = {".nc", ".nc4", ".cdf"}
ZARR_SUFFIXES = {".zarr"}


def discover(root: Path):
    found = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in NETCDF_SUFFIXES:
            found.append(p)
        elif p.is_dir() and p.suffix.lower() in ZARR_SUFFIXES:
            found.append(p)
    return sorted(set(found))


def open_dataset(path: Path, chunks):
    if path.is_dir() or path.suffix.lower() == ".zarr":
        return xr.open_zarr(path, chunks=chunks, consolidated=None)
    return xr.open_dataset(path, chunks=chunks, decode_cf=True, mask_and_scale=True)


def json_safe(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, (np.ndarray,)): return value.tolist()
    if isinstance(value, (np.datetime64,)): return str(value)
    if isinstance(value, (Path,)): return str(value)
    return str(value)


def file_size(path: Path):
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def scalar(da, method):
    value = getattr(da, method)()
    return value.compute().item() if hasattr(value.data, "compute") else value.item()


def audit_variable(name, da):
    row = {
        "variable": name, "dims": ",".join(da.dims),
        "shape": "x".join(map(str, da.shape)), "dtype": str(da.dtype),
        "units": da.attrs.get("units", ""),
    }
    if not np.issubdtype(da.dtype, np.number):
        row["scan_status"] = "SKIPPED_NON_NUMERIC"
        return row
    finite = np.isfinite(da)
    missing = da.isnull()
    row.update({
        "n_total": int(da.size),
        "n_missing": scalar(missing, "sum"),
        "n_finite": scalar(finite, "sum"),
        "n_nonfinite": scalar((~finite & ~missing).sum(), "sum"),
        "min": scalar(da.where(finite), "min"),
        "max": scalar(da.where(finite), "max"),
        "mean": scalar(da.where(finite), "mean"),
        "std": scalar(da.where(finite), "std"),
        "q01": float(da.where(finite).quantile(0.01).compute().item()),
        "median": float(da.where(finite).quantile(0.50).compute().item()),
        "q99": float(da.where(finite).quantile(0.99).compute().item()),
        "scan_status": "SCANNED",
    })
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="Dataset root, e.g. /kaggle/input")
    ap.add_argument("--output", type=Path, default=Path("climx-audit"))
    ap.add_argument("--chunk", type=int, default=32, help="Chunk size on the first dimension")
    ap.add_argument("--skip-value-scan", action="store_true", help="Inspect metadata only")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    files = discover(args.input)
    inventory, schemas, stats, errors = [], [], [], []
    for path in files:
        size = file_size(path)
        inventory.append({"path": str(path), "format": "zarr" if path.is_dir() else "netcdf",
                          "size_bytes": size, "size_mb": round(size / 1024**2, 3)})
        try:
            ds0 = xr.open_zarr(path, chunks=None, consolidated=None) if path.is_dir() else xr.open_dataset(path, chunks=None)
            dims = dict(ds0.sizes)
            chunk_map = {dim: args.chunk for dim in ds0.dims}
            ds0.close()
            ds = open_dataset(path, chunk_map)
            schema = {
                "path": str(path), "dimensions": dict(ds.sizes),
                "coordinates": {k: {"dims": list(v.dims), "shape": list(v.shape),
                                    "dtype": str(v.dtype), "attrs": dict(v.attrs)}
                                for k, v in ds.coords.items()},
                "variables": {k: {"dims": list(v.dims), "shape": list(v.shape),
                                  "dtype": str(v.dtype), "attrs": dict(v.attrs)}
                              for k, v in ds.data_vars.items()},
                "global_attributes": dict(ds.attrs),
            }
            schemas.append(schema)
            if not args.skip_value_scan:
                for name, da in ds.data_vars.items():
                    try:
                        stats.append({"file": str(path), **audit_variable(name, da)})
                    except Exception as exc:
                        errors.append({"file": str(path), "variable": name, "error": repr(exc)})
            ds.close()
        except Exception as exc:
            errors.append({"file": str(path), "error": repr(exc), "traceback": traceback.format_exc(limit=2)})

    pd.DataFrame(inventory).to_csv(args.output / "inventory.csv", index=False)
    pd.DataFrame(stats).to_csv(args.output / "statistics.csv", index=False)
    (args.output / "schema.json").write_text(json.dumps(schemas, indent=2, default=json_safe), encoding="utf-8")
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_root": str(args.input), "files_found": len(files),
        "files_opened": len(schemas), "errors_count": len(errors),
        "value_scan": not args.skip_value_scan, "errors": errors,
        "notes": ["Source data was opened read-only.",
                  "A full scan may require significant I/O and compute.",
                  "Quantiles are computed per variable and may be expensive for large arrays."]
    }
    (args.output / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=json_safe), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("files_found", "files_opened", "errors_count", "value_scan")}, indent=2))
    print(f"Reports: {args.output.resolve()}")


if __name__ == "__main__":
    main()
