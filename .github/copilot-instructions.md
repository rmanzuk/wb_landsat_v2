# Copilot Instructions — wb_landsat_v2

Purpose: Help AI agents quickly contribute to this Landsat + Earth Engine Python repo by following the actual structure and workflows present here.

## Big Picture
- This is a Python package for Landsat preprocessing/analysis using Google Earth Engine and local raster/vector tools.
- Source code lives under `wb_landsat_v2/` with two subpackages: `processing/` (pipelines/steps) and `utils/` (helpers). Both currently only expose `__init__.py`.
- Notebooks go in `notebooks/` (currently empty); CLI/automation can live in `scripts/` (currently empty).

## Repository Layout
- `environment.yml`: Conda env (Python 3.12) with `earthengine-api`, `rasterio`, `geopandas`, `numpy`, `pandas`, `scipy`, `shapely`, `matplotlib`, `requests`, `ipython`.
- `wb_landsat_v2/processing/`: Add processing steps here (e.g., masking, compositing, feature extraction). Export selected symbols via `wb_landsat_v2/processing/__init__.py` when you add them.
- `wb_landsat_v2/utils/`: Put shared, side-effect-free helpers here (e.g., CRS handling, IO helpers). Export via `wb_landsat_v2/utils/__init__.py` as needed.

## Environment & Auth
- Create and activate the env:
  ```bash
  conda env create -f environment.yml
  conda activate landsat_ee
  ```
- Authenticate Earth Engine (required once per machine/user):
  ```python
  import ee
  ee.Authenticate()
  ee.Initialize()
  ```
  Do not run authentication in module import paths; perform it in notebooks, scripts, or an explicit setup function.

### EE Setup Script
- A helper script `scripts/ee_setup.py` standardizes Earth Engine auth/init. Examples:
  - Interactive OAuth (local):
    ```bash
    python3 scripts/ee_setup.py --method interactive --project YOUR_GCP_PROJECT
    ```
  - Service account (CI/headless):
    ```bash
    python3 scripts/ee_setup.py --method service-account \
      --service-account SA_EMAIL --key-file /path/key.json \
      --project YOUR_GCP_PROJECT
    ```
  - Application Default Credentials (ADC):
    ```bash
    gcloud auth application-default login
    python3 scripts/ee_setup.py --method appdefault --project YOUR_GCP_PROJECT
    ```
  - Utilities:
    ```bash
    # Clear cached user creds if you need to re-auth
    python3 scripts/ee_setup.py --method interactive --clear-credentials
    ```

## Coding Patterns (observed/expected from layout)
- Organize new processing code as pure functions in `wb_landsat_v2/processing/<topic>.py`; keep IO (disk/EE) at function boundaries.
- Put small, reusable helpers in `wb_landsat_v2/utils/<topic>.py` and import them where needed.
- When you add modules, optionally re-export in package `__init__.py` to support imports like:
  ```python
  from wb_landsat_v2.processing import cloud_mask
  ```

## Imports & Paths
- Within the package, use absolute imports rooted at `wb_landsat_v2` (Python package is resolvable from repo root when running via editor/pytest; for scripts/notebooks, add repo root to `PYTHONPATH` or use editable install if needed).

## Typical IO (enabled by env)
- Raster read:
  ```python
  import rasterio as rio
  with rio.open("/path/to.tif") as ds:
      arr = ds.read(1)
  ```
- Vector read:
  ```python
  import geopandas as gpd
  gdf = gpd.read_file("/path/to.shp")
  ```

## Working in Notebooks
- Place experiments in `notebooks/`. Start with:
  ```python
  import ee, wb_landsat_v2
  ee.Initialize()  # after ee.Authenticate() done once
  ```

## Testing & Scripts
- No tests or CLI are present yet. Prefer adding small reproducible scripts under `scripts/` or notebook demos under `notebooks/` that import from `wb_landsat_v2` rather than duplicating logic.

## Gotchas
- Python 3.12 is specified; ensure any added dependencies support it (not all geospatial libs historically did on new Python versions).
- Avoid Earth Engine auth or global initialization in import-time code. Prefer explicit setup in entrypoints.
