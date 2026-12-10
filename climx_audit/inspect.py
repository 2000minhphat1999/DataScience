from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

DATA_EXTENSIONS = {".nc", ".nc4", ".cdf", ".h5", ".hdf5"}
ZARR_SUFFIX = ".zarr"
TARGET_VARIABLES = ("tas", "tasmax", "tasmin", "pr", "huss", "psl", "sfcWind")


def discover_data_paths(root: Path) -> list[Path]:
    """Find supported files and Zarr stores without descending into a Zarr store."""
    root = root.expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Input path does not exist: {root}")
    if root.is_file():
        return [root] if root.suffix.lower() in DATA_EXTENSIONS else []

    found: list[Path] = []
    for current, dirs, files in os.walk(root):
        current_path = Path(current)
        dirs[:] = sorted(
            d for d in dirs
            if not d.endswith(ZARR_SUFFIX) and d not in {".git", ".venv", "__pycache__"}
        )
        for dirname in sorted(os.listdir(current_path)):
            candidate = current_path / dirname
            if candidate.is_dir() and candidate.name.endswith(ZARR_SUFFIX):
                found.append(candidate)
        for filename in sorted(files):
            candidate = current_path / filename
            if candidate.suffix.lower() in DATA_EXTENSIONS:
                found.append(candidate)
    return sorted(set(found))


def _time_summary(ds: xr.Dataset) -> dict[str, Any]:
    if "time" not in ds.coords:
        return {"present": False}
    time = ds["time"]
    summary: dict[str, Any] = {
        "present": True,
        "size": int(time.size),
        "dtype": str(time.dtype),
    }
    if time.size:
        values = time.values
        summary["start"] = str(values[0])
        summary["end"] = str(values[-1])
        try:
            index = ds.indexes.get("time")
            summary["monotonic_increasing"] = bool(index.is_monotonic_increasing)
            summary["duplicate_count"] = int(index.duplicated().sum())
        except (TypeError, ValueError, AttributeError):
            summary["monotonic_increasing"] = None
            summary["duplicate_count"] = None
    return summary


def _safe_compute(value: xr.DataArray) -> float | None:
    try:
        result = value.compute().item()
        number = float(result)
        return number if np.isfinite(number) else None
    except (ValueError, TypeError, FloatingPointError):
        return None


def _variable_row(name: str, da: xr.DataArray, compute_stats: bool) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": name,
        "dims": list(da.dims),
        "shape": [int(size) for size in da.shape],
        "dtype": str(da.dtype),
        "units": da.attrs.get("units"),
        "long_name": da.attrs.get("long_name"),
        "is_competition_target": name in TARGET_VARIABLES,
    }
    if compute_stats:
        total = int(np.prod(da.shape, dtype=np.int64))
        missing = _safe_compute(da.isnull().sum())
        row["missing_count"] = int(missing) if missing is not None else None
        row["missing_fraction"] = (
            float(missing / total) if missing is not None and total else None
        )
        row["min"] = _safe_compute(da.min(skipna=True))
        row["max"] = _safe_compute(da.max(skipna=True))
        row["mean"] = _safe_compute(da.mean(skipna=True))
        row["std"] = _safe_compute(da.std(skipna=True))
    return row


def _open_dataset(path: Path, chunks: Any) -> xr.Dataset:
    if path.is_dir() and path.name.endswith(ZARR_SUFFIX):
        return xr.open_zarr(path, chunks=chunks)
    try:
        return xr.open_dataset(path, chunks=chunks)
    except (ValueError, OSError):
        # HDF5/NetCDF variants can require the h5netcdf engine.
        return xr.open_dataset(path, engine="h5netcdf", chunks=chunks)


def audit_dataset(path: Path, compute_stats: bool = False, chunks: Any = "auto") -> dict[str, Any]:
    with _open_dataset(path, chunks=chunks) as ds:
        variables = [
            _variable_row(name, ds[name], compute_stats)
            for name in sorted(ds.data_vars)
        ]
        coords = {
            name: {
                "dims": list(coord.dims),
                "shape": [int(size) for size in coord.shape],
                "dtype": str(coord.dtype),
                "units": coord.attrs.get("units"),
            }
            for name, coord in sorted(ds.coords.items())
        }
        return {
            "path": str(path),
            "status": "ok",
            "file_size_bytes": _path_size(path),
            "dimensions": {name: int(size) for name, size in ds.sizes.items()},
            "coordinates": coords,
            "time": _time_summary(ds),
            "data_variables": [row["name"] for row in variables],
            "variables": variables,
            "global_attributes": {str(k): str(v) for k, v in ds.attrs.items()},
        }


def _path_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def audit_path(root: Path, compute_stats: bool = False, chunks: Any = "auto") -> dict[str, Any]:
    paths = discover_data_paths(root)
    files: list[dict[str, Any]] = []
    variables: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for path in paths:
        try:
            result = audit_dataset(path, compute_stats=compute_stats, chunks=chunks)
            files.append({k: v for k, v in result.items() if k != "variables"})
            for row in result["variables"]:
                variables.append({"path": str(path), **row})
        except Exception as exc:  # record one bad file and continue auditing the rest
            message = f"{type(exc).__name__}: {exc}"
            files.append({
                "path": str(path),
                "status": "error",
                "file_size_bytes": _path_size(path),
                "error": message,
            })
            errors.append({"path": str(path), "error": message})

    return {
        "input": str(root),
        "compute_stats": compute_stats,
        "files": files,
        "variables": variables,
        "errors": errors,
        "summary": {
            "discovered_files": len(paths),
            "opened_files": sum(row["status"] == "ok" for row in files),
            "failed_files": len(errors),
            "variable_records": len(variables),
            "expected_target_variables": list(TARGET_VARIABLES),
            "missing_target_variables": sorted(
                set(TARGET_VARIABLES) - {row["name"] for row in variables}
            ),
        },
    }
