import json

import numpy as np
import pandas as pd
import xarray as xr

from climx_audit.inspect import audit_path, discover_data_paths


def test_discover_netcdf(tmp_path):
    ds = xr.Dataset(
        {"tas": (("time", "lat", "lon"), np.ones((3, 2, 4)))},
        coords={
            "time": pd.date_range("2000-01-01", periods=3),
            "lat": [10.0, 0.0],
            "lon": [100.0, 101.0, 102.0, 103.0],
        },
    )
    file_path = tmp_path / "sample.nc"
    ds.to_netcdf(file_path)

    paths = discover_data_paths(tmp_path)
    assert paths == [file_path]

    report = audit_path(tmp_path, compute_stats=True, chunks=None)
    assert report["summary"]["opened_files"] == 1
    assert report["variables"][0]["name"] == "tas"
    assert report["variables"][0]["is_competition_target"] is True
    assert report["variables"][0]["mean"] == 1.0
    assert report["files"][0]["time"]["monotonic_increasing"] is True
    json.dumps(report, default=str)


def test_missing_input_raises(tmp_path):
    missing = tmp_path / "does-not-exist"
    try:
        discover_data_paths(missing)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected FileNotFoundError")
