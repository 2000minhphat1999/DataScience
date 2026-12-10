# ClimX — Data Audit & Exploration

A lightweight, reproducible toolkit for inspecting the official **ClimX Main Track** data before model development.

> This repository folder is for data understanding and validation. It does not train a model or generate a competition submission.

## Competition facts

ClimX asks participants to emulate daily NorESM2-MM climate fields from the released forcing trajectories. The model must predict the seven daily target fields first; the 15 leaderboard climate-extreme indices must be derived from those daily predictions with the organizers' evaluation code. Direct prediction or post-processing of leaderboard indices is not allowed.

| Item | Official setup |
|---|---|
| Main track | Deterministic prediction |
| Lite data | About 800 MB; 12 × 18 spatial grid for prototyping |
| Full data | About 172 GB; 192 × 288 native grid |
| Training targets | Historical 1850–2014 and SSP1-2.6, SSP3-7.0, SSP5-8.5 for 2015–2100 |
| Test | Held-out SSP2-4.5 forcings; targets are withheld |
| Daily target variables | `tas`, `tasmax`, `tasmin`, `pr`, `huss`, `psl`, `sfcWind` |
| Main score | Region-wise nNSE over 15 climate-extreme indices |

Official sources: [ClimX website](https://ipl-uv.github.io/ClimX/), [Main Track on Kaggle](https://www.kaggle.com/competitions/climx-main-track), [organizer repository](https://github.com/IPL-UV/ClimX), [Hugging Face dataset](https://huggingface.co/datasets/isp-uv-es/ClimX).

## What the audit tool does

- inventories files and their sizes;
- opens NetCDF, NetCDF4, HDF5 and Zarr datasets with xarray;
- reports dimensions, coordinates, time coverage, variable names, units and dtypes;
- checks duplicate/non-monotonic time coordinates and missing values;
- optionally computes descriptive statistics (this can read a large amount of data);
- writes machine-readable JSON and CSV reports.

It does **not** assume that every file has the same schema or silently rename variables.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS:
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Point the tool at the directory where you placed the Kaggle ClimX data:

```bash
python -m climx_audit.cli --input /path/to/climx-data --output reports
```

For a deeper scan that computes min/max/mean/std and missing fractions:

```bash
python -m climx_audit.cli --input /path/to/climx-data --output reports --compute-stats
```

For a large full-resolution dataset, start without `--compute-stats`. Full reductions can be I/O intensive. Use a local disk with enough space and allow the process to finish.

Output:
- `reports/audit.json`: full report;
- `reports/files.csv`: file inventory;
- `reports/variables.csv`: one row per discovered data variable.

## Supported inputs

- `.nc`, `.nc4`, `.cdf`, `.h5`, `.hdf5`
- Zarr stores (`.zarr` directories)

The tool only reads data. It does not modify, rename, delete or upload source files.

## Validation status

- Unit tests cover file discovery, time-coordinate checks and report serialization.
- Real ClimX dataset execution is not claimed until run against a downloaded organizer-provided file.
