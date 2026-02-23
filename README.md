# wb_landsat_v2

Utilities for Landsat Collection 2 Level 2 preprocessing and downloads using Google Earth Engine (GEE) plus local Python tools. Includes a ready-to-run script to query and download clipped GeoTIFFs without requiring Cloud billing (uses direct `getDownloadURL`).

## What This Repository Contains

- End-to-end scripts for querying, downloading, and stacking Landsat L2 imagery.
- Processing utilities for NDVI stacks, anomaly calculations, and time-series analysis.
- Notebooks that demonstrate full-stack workflows (stacking, anomalies, CCDC, visualization, and classification).

If you want to reproduce the notebook workflows, start with the environment setup below and then open the notebooks under `notebooks/`.

## Quick Start

- Create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate landsat_ee
```

- Authenticate and initialize Earth Engine (interactive OAuth):

```bash
python3 scripts/ee_setup.py --method interactive --project YOUR_GCP_PROJECT
```

Other auth options are available (service account, ADC). See below.

## Download Landsat Imagery

Use the example CLI to search Landsat L2 and download images clipped to your study area polygon or its bounding box.

- Dry-run (counts only, no downloads):

```bash
python3 scripts/download_landsat_example.py \
  --shapefile /path/to/study_area.shp \
  --start-date 1982-01-01 \
  --end-date 2025-12-31 \
  --max-cloud 100 \
  --project YOUR_GCP_PROJECT \
  --dry-run
```

- Full download (writes GeoTIFFs to `--output`):

```bash
python3 scripts/download_landsat_example.py \
  --shapefile /path/to/study_area.shp \
  --output ./landsat_downloads \
  --start-date 2020-01-01 \
  --end-date 2020-12-31 \
  --max-images 9999 \
  --max-cloud 40 \
  --collection all \
  --bands red nir qa_pixel \
  --project YOUR_GCP_PROJECT
```

### Options summary

- `--collection`: One of `all` (default), `LANDSAT/LT05/C02/T1_L2`, `LANDSAT/LE07/C02/T1_L2`, `LANDSAT/LC08/C02/T1_L2`, `LANDSAT/LC09/C02/T1_L2`.
- `--bands`: Semantic band names (per-image mapped to correct sensor bands). Supported: `blue`, `green`, `red`, `nir`, `swir1`, `swir2`, `qa_pixel`. If omitted, all bands are included.
- `--max-images`: Max images to download (cap large jobs).
- `--max-cloud`: Max scene cloud percent.
- `--dry-run`: Preview image count without downloading.
- `--overwrite`: Force re-download and overwrite existing files.

Notes:
- By default, the script skips already-downloaded images. Skipping is optimized by scanning the output folder first and comparing date prefixes; use `--overwrite` to force re-downloads.
- Downloads use Earth Engine’s `getDownloadURL` with AOI clipping, so a billing-enabled Cloud project is not required.

## Earth Engine Authentication

The helper script `scripts/ee_setup.py` standardizes EE auth/init.

- Interactive OAuth (local dev):

```bash
python3 scripts/ee_setup.py --method interactive --project YOUR_GCP_PROJECT
```

- Service account (CI/headless):

```bash
python3 scripts/ee_setup.py --method service-account \
  --service-account SA_EMAIL \
  --key-file /path/to/key.json \
  --project YOUR_GCP_PROJECT
```

- Application Default Credentials (ADC):

```bash
# First login with gcloud
gcloud auth application-default login

# Then initialize EE using ADC
python3 scripts/ee_setup.py --method appdefault --project YOUR_GCP_PROJECT
```

Tips:
- Do not put `ee.Authenticate()` or `ee.Initialize()` inside import-time package code. Run them in scripts or notebooks.
- If you have multiple Google accounts, ensure `gcloud` and EE use the intended one. Re-run auth if needed.

## Repository Layout

- `wb_landsat_v2/processing/landsat_download.py`: Core EE querying and download utilities.
- `wb_landsat_v2/processing/analysis.py`: NDVI detrending, anomaly calculation, and related analytics.
- `wb_landsat_v2/utils/`: Shared helpers (EE auth helpers, plotting, time-series utilities).
- `scripts/download_landsat_example.py`: CLI to run downloads.
- `scripts/ee_setup.py`: EE authentication/initialization helper.
- `notebooks/`: Place explorations; call `ee.Initialize()` in the notebook after authenticating once.

## Development Notes

- Python 3.12 environment defined in `environment.yml` (includes `earthengine-api`, `geopandas`, `rasterio`, `numpy`, etc.).
- Within the package, use absolute imports from `wb_landsat_v2`.
- The example script temporarily inserts the repo root into `sys.path` for local runs; for broader use, consider an editable install (`pip install -e .`).

## Troubleshooting

- “Not authorized” or auth errors: Re-run `scripts/ee_setup.py` with the correct `--project` and method. For ADC, ensure `gcloud` is logged in to the same account you intend to use.
- “Shapefile not found”: Ensure the path passed to `--shapefile` points to the `.shp` and that accompanying files (`.dbf`, `.shx`, etc.) are present.
- Slow re-runs: Use `--dry-run` to preview counts; the downloader is optimized to skip existing by date, but very large ranges still require time to query EE.

## Notebook Workflows

The notebook [notebooks/full_stack_analysis.ipynb](notebooks/full_stack_analysis.ipynb) contains a full end-to-end workflow:

1. Load cloud-masked NDVI stacks from NetCDF.
2. Detrend and compute pixel and domain anomalies.
3. Summarize seasonal (July/August) anomalies and apply temporal smoothing.
4. Compute per-pixel net-change metrics using rolling windows.
5. Train and apply an SVM for vineyard detection using anomaly-derived features.

Other notebooks in `notebooks/` focus on smaller explorations or plotting.

---

If you’d like, I can add a simple example notebook or expand the README with per-sensor band tables.

## Build NDVI Stacks (New)

You can estimate memory and build a time-stacked NDVI xarray from downloaded images in a directory:

```python
from wb_landsat_v2.processing import estimate_ratio_stack_memory, can_build_ratio_xarray, build_ratio_xarray

images_dir = "./landsat_downloads"

# Quick memory estimate
est = estimate_ratio_stack_memory(images_dir, include_cloud_mask=True)
print(est)

# Decide if it's safe (<= 70% of available RAM); include cloud mask bytes if building it
decision = can_build_ratio_xarray(images_dir, safety_fraction=0.7, include_cloud_mask=True)
print(decision["ok"], decision["total_bytes"], decision["available_bytes"]) 

if decision["ok"]:
  ds = build_ratio_xarray(images_dir, include_cloud_mask=True)
  print(ds)
```

Notes:
- NDVI uses sensor-specific band pairs (RED/NIR) per Landsat (5/7/8/9). L2 scaling is applied: `reflectance = DN*0.0000275 - 0.2`.
- All rasters are auto-aligned to the first image's grid (reproject/resample as needed) to stack cleanly.
- Optional `cloud_mask` (QA_PIXEL-derived) marks 1=cloud, 0=clear, 255=nodata. Including it adds ~1 byte/pixel to memory.

## AI Assistance

Portions of this codebase and documentation were drafted with the help of GitHub Copilot (GPT-5.2-Codex) based on user prompts. All outputs were reviewed, edited, and validated by the repository owner. If you have questions about specific sections, open an issue or comment on a PR.
