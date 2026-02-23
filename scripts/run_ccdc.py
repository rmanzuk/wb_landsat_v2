"""
Run Google Earth Engine CCDC over an ROI for method comparison.

Prereqs
- Auth/init Earth Engine once (use scripts/ee_setup.py).
- A local ROI shapefile/GeoPackage with a single polygon AOI.

Example
  # 1) Authenticate (one-time per machine)
  #    Interactive OAuth
  #    python3 scripts/ee_setup.py --method interactive --project YOUR_GCP_PROJECT

  # 2) Run CCDC over ROI and export result to Google Drive
  python3 scripts/run_ccdc.py \
    --roi-shp /path/to/roi.shp \
    --start 1984-01-01 --end 2025-12-31 \
    --project YOUR_GCP_PROJECT \
    --export-drive-folder GEE-Exports \
    --export-name ccdc_case

Notes
- This script builds a harmonized Landsat SR ImageCollection (L5/7/8/9),
  masks clouds using QA_PIXEL, and runs ee.Algorithms.TemporalSegmentation.Ccdc.
- The raw CCDC output is a parameter-rich multi-array image. We export it as-is.
  You can further derive breakpoints, slopes, and fitted values in the GEE Code Editor
  or by extending this script (e.g., extracting per-band arrays and flattening).

References
- API: https://developers.google.com/earth-engine/apidocs/ee-algorithms-temporalsegmentation-ccdc
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import ee  # type: ignore
import geopandas as gpd
from shapely.geometry import mapping
from wb_landsat_v2.utils import initialize_ee


def _ensure_ee_initialized(project: str | None) -> None:
    # Delegate to shared utils initializer which handles env vars, ADC, and optional interactive auth
    try:
        initialize_ee(project=project, allow_interactive=True)
    except Exception as e:
        raise SystemExit(
            "Failed to initialize Earth Engine. Try: \n"
            "  gcloud auth application-default login && python3 scripts/ee_setup.py --method auto --project <PROJECT>\n"
            "or set EE_PROJECT and rerun.\n"
            f"Original error: {e}"
        )


def _shapefile_to_ee_geometry(path: str | Path) -> ee.Geometry:
    gdf = gpd.read_file(str(path))
    if gdf.empty:
        raise SystemExit("ROI file has no features.")
    # Use first feature; reproject to EPSG:4326 for EE geometry
    gdf_ll = gdf.to_crs(4326)
    geom = gdf_ll.geometry.iloc[0]
    geojson = mapping(geom)
    geom_type = geojson.get("type")
    if geom_type == "Polygon":
        return ee.Geometry.Polygon(geojson["coordinates"], proj=None, geodesic=True)
    elif geom_type == "MultiPolygon":
        return ee.Geometry.MultiPolygon(geojson["coordinates"], proj=None, geodesic=True)
    else:
        # Buffer a point/line minimally or error out
        raise SystemExit(f"Unsupported ROI geometry type: {geom_type}. Use a (Multi)Polygon.")


def _scale_and_mask_l57(img: ee.Image) -> ee.Image:
    # Landsat 5/7 C2 L2: scale SR reflectance to [0..1] approx using 0.0000275 and -0.2
    scale = 0.0000275
    offset = -0.2
    qa = img.select("QA_PIXEL")
    cloud = qa.bitwiseAnd(1 << 3).neq(0)
    shadow = qa.bitwiseAnd(1 << 4).neq(0)
    snow = qa.bitwiseAnd(1 << 5).neq(0)
    mask = cloud.Or(shadow).Or(snow).Not()
    renamed = (
        img.select(
            ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"],
            ["blue", "green", "red", "nir", "swir1", "swir2"],
        )
        .multiply(scale)
        .add(offset)
    )
    return (
        renamed.updateMask(mask)
        .copyProperties(img, ["system:time_start"])  # keep time for CCDC
        .set("system:time_start", img.get("system:time_start"))
    )


def _scale_and_mask_l89(img: ee.Image) -> ee.Image:
    # Landsat 8/9 C2 L2 bands mapping to harmonized names
    scale = 0.0000275
    offset = -0.2
    qa = img.select("QA_PIXEL")
    cloud = qa.bitwiseAnd(1 << 3).neq(0)
    shadow = qa.bitwiseAnd(1 << 4).neq(0)
    snow = qa.bitwiseAnd(1 << 5).neq(0)
    mask = cloud.Or(shadow).Or(snow).Not()
    renamed = (
        img.select(
            ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"],
            ["blue", "green", "red", "nir", "swir1", "swir2"],
        )
        .multiply(scale)
        .add(offset)
    )
    return (
        renamed.updateMask(mask)
        .copyProperties(img, ["system:time_start"])  # keep time for CCDC
        .set("system:time_start", img.get("system:time_start"))
    )


def build_landsat_sr_collection(start: str, end: str, roi: ee.Geometry) -> ee.ImageCollection:
    l5 = (
        ee.ImageCollection("LANDSAT/LT05/C02/T1_L2")
        .filterDate(start, end)
        .filterBounds(roi)
        .map(_scale_and_mask_l57)
    )
    l7 = (
        ee.ImageCollection("LANDSAT/LE07/C02/T1_L2")
        .filterDate(start, end)
        .filterBounds(roi)
        .map(_scale_and_mask_l57)
    )
    l8 = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterDate(start, end)
        .filterBounds(roi)
        .map(_scale_and_mask_l89)
    )
    l9 = (
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
        .filterDate(start, end)
        .filterBounds(roi)
        .map(_scale_and_mask_l89)
    )
    col = l5.merge(l7).merge(l8).merge(l9).sort("system:time_start")
    # Optional: restrict to ROI footprint to speed up
    col = col.map(lambda im: im.clip(roi))
    return col


def run_ccdc(collection: ee.ImageCollection) -> ee.Image:
    # Per API docs; use common reflective bands for breakpoint detection and TMask
    # The tmask_bands must be a subset of breakpoint_bands per API requirements.
    breakpoint_bands: List[str] = ["green", "red", "nir", "swir1", "swir2"]
    tmask_bands: List[str] = ["green", "swir1"]  # typical choice per docs
    min_observations = 6
    chi_sq_prob = 0.99
    min_years_scaler = 1.33
    date_format = 1  # fractional years
    lasso_lambda = 20.0
    max_iterations = 25000

    ccdc_img = ee.Algorithms.TemporalSegmentation.Ccdc(
        collection,
        breakpoint_bands,
        tmask_bands,
        min_observations,
        chi_sq_prob,
        min_years_scaler,
        date_format,
        lasso_lambda,
        max_iterations,
    )
    return ccdc_img


def export_to_drive(image: ee.Image, roi: ee.Geometry, folder: str, name: str, scale: int = 30, crs: str | None = None) -> None:
    task = ee.batch.Export.image.toDrive(
        image=image,
        description=name,
        folder=folder,
        fileNamePrefix=name,
        region=roi,
        scale=scale,
        crs=crs,
        maxPixels=1e13,
    )
    task.start()
    print(f"Started Drive export task: {task.id}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run GEE CCDC over an ROI and export results.")
    ap.add_argument("--roi-shp", required=True, help="Path to ROI shapefile/GeoPackage (single polygon).")
    ap.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    ap.add_argument("--project", default=None, help="GCP project for EE initialize (optional if default configured).")
    ap.add_argument("--export-drive-folder", default=None, help="Google Drive folder to export into.")
    ap.add_argument("--export-name", default="ccdc_result", help="Export file name prefix.")
    ap.add_argument("--scale", type=int, default=30, help="Export scale in meters (default 30).")
    ap.add_argument("--crs", default=None, help="Optional export CRS (e.g., EPSG:32636).")
    args = ap.parse_args()

    _ensure_ee_initialized(args.project)
    roi = _shapefile_to_ee_geometry(args.roi_shp)
    col = build_landsat_sr_collection(args.start, args.end, roi)

    # Quick sanity check: print count
    count = col.size().getInfo()
    print(f"Collection size: {count} images")

    ccdc_img = run_ccdc(col)
    print("CCDC image computed. Band names:")
    try:
        print(ccdc_img.bandNames().getInfo())
    except Exception:
        print("(Unable to fetch band names before export)")

    if args.export_drive_folder:
        export_to_drive(ccdc_img, roi, args.export_drive_folder, args.export_name, args.scale, args.crs)
        print("Export started. Monitor in the Earth Engine Tasks tab: https://code.earthengine.google.com/")
    else:
        print("No export destination specified. Skipping export.")


if __name__ == "__main__":
    main()
