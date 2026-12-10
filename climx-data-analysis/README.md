# ClimX Data Analysis

A read-only, chunk-aware audit toolkit for the ClimX Kaggle competition dataset. It inventories NetCDF/Zarr inputs, inspects Xarray schemas and coordinates, computes variable-level statistics and missing/non-finite counts, and writes machine-readable CSV/JSON reports.

## Run on Kaggle

1. Open a Kaggle Notebook and attach **ClimX Main Track** dataset.
2. Clone this repository or copy this folder into the notebook.
3. Install dependencies if the environment does not already provide them:

```bash
pip install -r climx-data-analysis/requirements.txt
```

4. Run:

```bash
python climx-data-analysis/scripts/audit_climx.py --input /kaggle/input --output /kaggle/working/climx-audit
```

For large datasets, use a modest chunk size (default 32 along the first dimension). The audit is read-only and does not modify source data. Full variable scans can take substantial time and I/O; use `--skip-value-scan` for schema-only inspection.

## Outputs

- `inventory.csv`: discovered files and sizes.
- `schema.json`: dimensions, coordinates, variables, units and attributes.
- `statistics.csv`: count, missing/non-finite counts, min/max/mean/std and quantiles per variable.
- `audit_summary.json`: run metadata, warnings and file-level errors.

## Scope and limitations

This is a generic dataset audit, not a replacement for the official ClimX preprocessing or scoring code. It does not infer scenario labels from arbitrary filenames, alter calendars, resample forcing variables, normalize data, or calculate the official 15 climate indices. Confirm exact variable names, dimensions, calendar and units from the actual attached files before modeling. Statistics are computed over stored values; packed/scaled NetCDF variables are decoded by Xarray defaults.

## Expected data

The official ClimX workflow distinguishes historical data, training scenario data, and SSP2-4.5 test forcings. The toolkit reports what is actually present rather than assuming filenames or dimensions.
