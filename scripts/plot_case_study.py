"""Generate case-study plots: stacked NDVI/anomaly time series and July anomaly comparisons.

This script reproduces the final two plots from notebooks/plot_case_study.ipynb
in a streamlined, scriptable form. It relies on local NDVI/anomaly computation
and uses plotting utilities from wb_landsat_v2.utils.plotting.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from wb_landsat_v2.processing.analysis import ndvi_monthly_anomaly
from wb_landsat_v2.utils import initialize_ee
from wb_landsat_v2.utils.plotting import setup_pdf_style, ensure_output_dir, save_figure_pdf, close_figure


def load_data(nc_path: Path) -> xr.Dataset:
    ds = xr.open_dataset(nc_path, engine="h5netcdf")
    return ds


def subset_to_shape(ds: xr.Dataset, shp_path: Path) -> tuple[xr.DataArray, xr.DataArray, dict]:
    import geopandas as gpd
    from rasterio.transform import Affine

    study_area = gpd.read_file(shp_path)
    ds_crs_str = ds.ndvi.attrs.get("crs", None)
    if ds_crs_str and study_area.crs != ds_crs_str:
        study_area = study_area.to_crs(ds_crs_str)

    minx, miny, maxx, maxy = study_area.total_bounds
    transform_array = ds.ndvi.attrs["transform"]
    transform = Affine(*transform_array[:6])
    inv_transform = ~transform
    minx_px, maxy_py = inv_transform * (minx, maxy)
    maxx_px, miny_py = inv_transform * (maxx, miny)

    x_start = max(0, int(np.ceil(minx_px)))
    x_end = min(ds.ndvi.shape[2], int(np.floor(maxx_px)) + 1)
    y_start = max(0, int(np.ceil(maxy_py)))
    y_end = min(ds.ndvi.shape[1], int(np.floor(miny_py)) + 1)

    ndvi_subset = ds.ndvi.isel(x=slice(x_start, x_end), y=slice(y_start, y_end))
    anom_pixel = ndvi_monthly_anomaly(ds, mask_clouds=True, climatology_scope="pixel")
    anom_pixel_subset = anom_pixel.isel(x=slice(x_start, x_end), y=slice(y_start, y_end))

    offsets = {
        "x_start": x_start,
        "y_start": y_start,
        "transform": transform,
        "crs": ds.ndvi.attrs.get("crs"),
    }

    return ndvi_subset, anom_pixel_subset, offsets


def _compute_pixel_lonlat(offsets: dict, row: int, col: int) -> tuple[float, float]:
    import geopandas as gpd
    from shapely.geometry import Point

    transform = offsets["transform"]
    abs_col = offsets["x_start"] + col
    abs_row = offsets["y_start"] + row
    x_utm, y_utm = transform * (abs_col + 0.5, abs_row + 0.5)
    pt_gdf = gpd.GeoDataFrame(geometry=[Point(x_utm, y_utm)], crs=offsets.get("crs"))
    pt_ll = pt_gdf.to_crs(4326)
    lon = float(pt_ll.geometry.iloc[0].x)
    lat = float(pt_ll.geometry.iloc[0].y)
    return lon, lat


def _frac_year_to_ts(y):
    year = int(np.floor(y))
    days = int(round((y - year) * 365.25))
    return pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=days)


def run_ccdc_for_pixel(
    lon: float,
    lat: float,
    start_date: str,
    end_date: str,
    project: str | None = None,
    allow_interactive: bool = True,
) -> tuple[list, list, list, list]:
    """Run GEE CCDC for a single lon/lat pixel and return coefs + segment dates."""
    try:
        import ee  # type: ignore
    except Exception as exc:  # noqa: BLE001
        print(f"EE import failed; skipping CCDC. Error: {exc}")
        return [], [], [], []

    try:
        initialize_ee(project=project, allow_interactive=allow_interactive)
    except Exception as exc:  # noqa: BLE001
        print(f"EE initialization failed; skipping CCDC. Error: {exc}")
        return [], [], [], []

    pt = ee.Geometry.Point([lon, lat])
    scale_factor = 0.0000275
    offset = -0.2

    def _mask_scale_l57(img):
        qa = img.select("QA_PIXEL")
        cloud = qa.bitwiseAnd(1 << 3).neq(0)
        shadow = qa.bitwiseAnd(1 << 4).neq(0)
        snow = qa.bitwiseAnd(1 << 5).neq(0)
        mask = cloud.Or(shadow).Or(snow).Not()
        renamed = (
            img.select(["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"], ["blue", "green", "red", "nir", "swir1", "swir2"])
            .multiply(scale_factor)
            .add(offset)
        )
        return (
            renamed.updateMask(mask)
            .copyProperties(img, ["system:time_start"])
            .set("system:time_start", img.get("system:time_start"))
        )

    def _mask_scale_l89(img):
        qa = img.select("QA_PIXEL")
        cloud = qa.bitwiseAnd(1 << 3).neq(0)
        shadow = qa.bitwiseAnd(1 << 4).neq(0)
        snow = qa.bitwiseAnd(1 << 5).neq(0)
        mask = cloud.Or(shadow).Or(snow).Not()
        renamed = (
            img.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"], ["blue", "green", "red", "nir", "swir1", "swir2"])
            .multiply(scale_factor)
            .add(offset)
        )
        return (
            renamed.updateMask(mask)
            .copyProperties(img, ["system:time_start"])
            .set("system:time_start", img.get("system:time_start"))
        )

    l5 = ee.ImageCollection("LANDSAT/LT05/C02/T1_L2").filterDate(start_date, end_date).filterBounds(pt).map(_mask_scale_l57)
    l7 = ee.ImageCollection("LANDSAT/LE07/C02/T1_L2").filterDate(start_date, end_date).filterBounds(pt).map(_mask_scale_l57)
    l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterDate(start_date, end_date).filterBounds(pt).map(_mask_scale_l89)
    l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterDate(start_date, end_date).filterBounds(pt).map(_mask_scale_l89)
    col = l5.merge(l7).merge(l8).merge(l9).sort("system:time_start")

    def _add_ndvi(img):
        red = img.select("red")
        nir = img.select("nir")
        ndvi = nir.subtract(red).divide(nir.add(red)).rename("ndvi")
        return img.addBands(ndvi)

    col = col.map(_add_ndvi)

    breakpoint_bands = ["ndvi", "red", "nir"]
    tmask_bands = ["red", "nir"]
    try:
        ccdc_img = ee.Algorithms.TemporalSegmentation.Ccdc(
            col,
            breakpoint_bands,
            tmask_bands,
            6,
            0.95,
            0.5,
            1,
            0.01,
            25000,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"CCDC failed to run: {exc}")
        return [], [], [], []

    try:
        rec = ccdc_img.sample(pt, scale=30).first()
        info = rec.toDictionary().getInfo() if rec is not None else {}
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to sample CCDC output: {exc}")
        return [], [], [], []

    if not info:
        print("No CCDC info returned for this pixel; skipping overlays.")
        return [], [], [], []

    def _as_ts_list(values):
        ts_list = []
        for val in values:
            try:
                ts_list.append(_frac_year_to_ts(float(val)))
            except Exception:
                continue
        return ts_list

    break_ts = _as_ts_list(info.get("tBreak", []) or [])
    start_ts = _as_ts_list(info.get("tStart", []) or [])
    end_ts = _as_ts_list(info.get("tEnd", []) or [])
    ndvi_coefs = info.get("ndvi_coefs", []) or []

    return ndvi_coefs, start_ts, end_ts, break_ts


def plot_stacked(
    ndvi_ts: xr.DataArray,
    anom_ts: xr.DataArray,
    ndvi_coefs: list,
    start_ts: list,
    end_ts: list,
    break_ts: list,
    output_dir: Path,
    filename: str,
) -> Path:
    from wb_landsat_v2.utils.time_series import compute_time_window_mask, apply_rolling_with_mask

    setup_pdf_style()
    window_months = 24
    ndvi_times = pd.DatetimeIndex(ndvi_ts["time"].values)
    mask = compute_time_window_mask(ndvi_times, window_months, center=True)
    ndvi_smoothed = apply_rolling_with_mask(ndvi_ts.values, mask, func="mean")

    time_pd = pd.to_datetime(anom_ts["time"].values)
    july_mask = xr.DataArray(time_pd.month == 7, coords={"time": anom_ts["time"]})
    anom_july = anom_ts.where(july_mask, drop=True)
    anom_july_times = pd.DatetimeIndex(anom_july["time"].values)
    mask_july = compute_time_window_mask(anom_july_times, window_months, center=True)
    anom_july_smoothed = apply_rolling_with_mask(anom_july.values, mask_july, func="mean")

    fig, (ax_ts, ax_ccdc) = plt.subplots(2, 1, figsize=(14, 5), sharex=True, constrained_layout=True, gridspec_kw={"hspace": 0.05})

    ax_ts.plot(ndvi_ts["time"].values, ndvi_smoothed, label="NDVI (2-yr smoothed)", color="green", linewidth=1.5, alpha=0.8)
    ax_ts.scatter(
        anom_july["time"].values,
        anom_july_smoothed,
        label="Anomaly (July, 2-yr smoothed)",
        color="blue",
        s=28,
        alpha=0.9,
    )
    ax_ts.axhline(0, color="black", linestyle="-", alpha=0.3, linewidth=0.8)
    ax_ts.set_ylabel("NDVI / Anomaly")
    ax_ts.set_title("NDVI, Anomaly, and CCDC Analysis (stacked)")
    ax_ts.legend(loc="upper left")
    ax_ts.grid(True, alpha=0.3)

    ax_ccdc.scatter(ndvi_ts["time"].values, ndvi_ts.values, color="gray", s=14, alpha=0.7, label="NDVI observations", zorder=2)

    if ndvi_coefs and start_ts:
        for seg_idx, (seg_start, seg_end) in enumerate(zip(start_ts, end_ts)):
            if seg_idx < len(ndvi_coefs):
                coefs = ndvi_coefs[seg_idx]
                seg_start_frac = seg_start.year + (seg_start.timetuple().tm_yday - 1) / 365.25
                seg_end_frac = seg_end.year + (seg_end.timetuple().tm_yday - 1) / 365.25
                seg_times_frac = np.linspace(seg_start_frac, seg_end_frac, 240)
                intercept = coefs[0] if len(coefs) > 0 else 0
                slope = coefs[1] if len(coefs) > 1 else 0
                frac_part = np.mod(seg_times_frac, 1.0)
                fitted = intercept + slope * seg_times_frac
                harmonic_pairs = max((len(coefs) - 2) // 2, 0)
                for k in range(1, harmonic_pairs + 1):
                    cos_c = coefs[2 + (k - 1) * 2]
                    sin_c = coefs[3 + (k - 1) * 2]
                    fitted += cos_c * np.cos(2 * np.pi * k * frac_part) + sin_c * np.sin(2 * np.pi * k * frac_part)
                seg_dates = [_frac_year_to_ts(fy) for fy in seg_times_frac]
                if len(seg_dates) == len(fitted):
                    ax_ccdc.plot(seg_dates, fitted, color="blue", linewidth=2.5, alpha=0.9, label="CCDC harmonic fit" if seg_idx == 0 else "")

    for i, t in enumerate(break_ts):
        ax_ccdc.axvline(t, color="red", linestyle="--", linewidth=2, alpha=0.8, label="Breakpoint" if i == 0 else "")
        ax_ts.axvline(t, color="red", linestyle="--", linewidth=2, alpha=0.8)

    for i, t in enumerate(start_ts):
        ax_ccdc.axvline(t, color="orange", linestyle=":", linewidth=1.5, alpha=0.5)
    for i, t in enumerate(end_ts):
        ax_ccdc.axvline(t, color="orange", linestyle=":", linewidth=1.5, alpha=0.5, label="Segment boundary" if i == 0 else "")

    ax_ccdc.set_xlabel("Time")
    ax_ccdc.set_ylabel("NDVI")
    ax_ccdc.legend(loc="best")
    ax_ccdc.grid(True, alpha=0.3)

    output_dir = ensure_output_dir(output_dir)
    path = save_figure_pdf(fig, output_dir, filename)
    close_figure(fig)
    return path


def plot_july_compare(anom_subset: xr.DataArray, year_1: int, year_2: int, output_dir: Path, filename: str) -> Path:
    setup_pdf_style()
    time_year1 = pd.Timestamp(f"{year_1}-07-15")
    time_year2 = pd.Timestamp(f"{year_2}-07-15")
    times = pd.to_datetime(anom_subset.time.values)
    idx1 = int(np.argmin(np.abs(times - time_year1)))
    idx2 = int(np.argmin(np.abs(times - time_year2)))
    anom1 = anom_subset.isel(time=idx1)
    anom2 = anom_subset.isel(time=idx2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    im1 = ax1.imshow(anom1, cmap="RdBu", vmin=-0.3, vmax=0.3)
    ax1.set_title(f"Anomaly - July {year_1}\n(Actual: {pd.to_datetime(anom1.time.values).strftime('%Y-%m-%d')})", fontsize=12)
    ax1.axis("off")
    plt.colorbar(im1, ax=ax1, label="NDVI Anomaly", fraction=0.046)

    im2 = ax2.imshow(anom2, cmap="RdBu", vmin=-0.3, vmax=0.3)
    ax2.set_title(f"Anomaly - July {year_2}\n(Actual: {pd.to_datetime(anom2.time.values).strftime('%Y-%m-%d')})", fontsize=12)
    ax2.axis("off")
    plt.colorbar(im2, ax=ax2, label="NDVI Anomaly", fraction=0.046)

    output_dir = ensure_output_dir(output_dir)
    path = save_figure_pdf(fig, output_dir, filename)
    close_figure(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description="Generate case-study plots for NDVI/anomaly and July comparisons.")
    parser.add_argument("--nc-path", type=Path, required=True, help="Path to NDVI NetCDF stack with mask.")
    parser.add_argument("--shapefile", type=Path, required=True, help="Shapefile for study area bounding box.")
    parser.add_argument("--row", type=int, default=9, help="Row index within subset for pixel time series.")
    parser.add_argument("--col", type=int, default=8, help="Column index within subset for pixel time series.")
    parser.add_argument("--year1", type=int, default=2006, help="First year for July anomaly comparison.")
    parser.add_argument("--year2", type=int, default=2016, help="Second year for July anomaly comparison.")
    parser.add_argument("--output-dir", type=Path, default=Path("plots"), help="Directory to save PDF outputs.")
    parser.add_argument("--ee-project", type=str, default=None, help="Optional GCP project ID for Earth Engine init.")
    parser.add_argument("--skip-ccdc", action="store_true", help="Skip running CCDC overlay (plots still generated).")
    parser.add_argument(
        "--ee-non-interactive",
        action="store_true",
        help="Disable interactive EE auth fallback (useful for headless runs).",
    )
    args = parser.parse_args()

    ds = load_data(args.nc_path)
    ndvi_subset, anom_pixel_subset, offsets = subset_to_shape(ds, args.shapefile)

    ndvi_pixel_ts = ndvi_subset.isel(y=args.row, x=args.col)
    anom_pixel_ts = anom_pixel_subset.isel(y=args.row, x=args.col)

    if args.skip_ccdc:
        ndvi_coefs: list = []
        start_ts: list = []
        end_ts: list = []
        break_ts: list = []
    else:
        lon, lat = _compute_pixel_lonlat(offsets, args.row, args.col)
        start_date = pd.to_datetime(str(ds.time.min().values)).strftime("%Y-%m-%d")
        end_date = pd.to_datetime(str(ds.time.max().values)).strftime("%Y-%m-%d")
        print(f"Running CCDC for pixel lon/lat=({lon:.6f}, {lat:.6f}) from {start_date} to {end_date}")
        ndvi_coefs, start_ts, end_ts, break_ts = run_ccdc_for_pixel(
            lon=lon,
            lat=lat,
            start_date=start_date,
            end_date=end_date,
            project=args.ee_project,
            allow_interactive=not args.ee_non_interactive,
        )

    stacked_path = plot_stacked(
        ndvi_ts=ndvi_pixel_ts,
        anom_ts=anom_pixel_ts,
        ndvi_coefs=ndvi_coefs,
        start_ts=start_ts,
        end_ts=end_ts,
        break_ts=break_ts,
        output_dir=args.output_dir,
        filename="stacked_ndvi_anomaly_ccdc.pdf",
    )

    july_path = plot_july_compare(
        anom_subset=anom_pixel_subset,
        year_1=args.year1,
        year_2=args.year2,
        output_dir=args.output_dir,
        filename="july_anomaly_compare.pdf",
    )

    print(f"Saved stacked plot: {stacked_path}")
    print(f"Saved July compare plot: {july_path}")


if __name__ == "__main__":
    main()
