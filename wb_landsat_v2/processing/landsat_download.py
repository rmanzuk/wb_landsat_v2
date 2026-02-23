"""
Landsat L2 download utilities for study areas defined by shapefiles.

Functions here query Earth Engine for Landsat Collection 2 Level 2 imagery,
filter by date and cloud cover, and download clipped GeoTIFFs to disk.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
from urllib.request import urlretrieve

import ee
import geopandas as gpd

# Semantic band name mapping for different Landsat sensors
BAND_MAPPING = {
    "LANDSAT/LC09/C02/T1_L2": {  # Landsat 9
        "blue": "SR_B2",
        "green": "SR_B3",
        "red": "SR_B4",
        "nir": "SR_B5",
        "swir1": "SR_B6",
        "swir2": "SR_B7",
        "qa_pixel": "QA_PIXEL",
    },
    "LANDSAT/LC08/C02/T1_L2": {  # Landsat 8
        "blue": "SR_B2",
        "green": "SR_B3",
        "red": "SR_B4",
        "nir": "SR_B5",
        "swir1": "SR_B6",
        "swir2": "SR_B7",
        "qa_pixel": "QA_PIXEL",
    },
    "LANDSAT/LE07/C02/T1_L2": {  # Landsat 7
        "blue": "SR_B1",
        "green": "SR_B2",
        "red": "SR_B3",
        "nir": "SR_B4",
        "swir1": "SR_B5",
        "swir2": "SR_B7",
        "qa_pixel": "QA_PIXEL",
    },
    "LANDSAT/LT05/C02/T1_L2": {  # Landsat 5
        "blue": "SR_B1",
        "green": "SR_B2",
        "red": "SR_B3",
        "nir": "SR_B4",
        "swir1": "SR_B5",
        "swir2": "SR_B7",
        "qa_pixel": "QA_PIXEL",
    },
}


def resolve_bands_for_product(
    semantic_bands: Optional[list[str]],
    product_id: str,
) -> Optional[list[str]]:
    """Resolve semantic band names using the product id to pick the sensor mapping.

    Parameters
    ----------
    semantic_bands : list[str] or None
        Semantic band names (e.g., ["red", "nir", "swir1"]). If None, returns None.
    product_id : str
        Landsat product id (e.g., "LC08_L2SP_012034_20220101_20220111_02_T1").

    Returns
    -------
    list[str] or None
        Sensor-specific band names or None if semantic_bands is None.
    """
    if semantic_bands is None:
        return None

    prefix = product_id.split("_")[0]
    prefix_to_collection = {
        "LC09": "LANDSAT/LC09/C02/T1_L2",
        "LC08": "LANDSAT/LC08/C02/T1_L2",
        "LE07": "LANDSAT/LE07/C02/T1_L2",
        "LT05": "LANDSAT/LT05/C02/T1_L2",
    }

    collection = prefix_to_collection.get(prefix)
    if collection is None:
        raise ValueError(f"Unrecognized product prefix '{prefix}' for product '{product_id}'")

    return resolve_band_names(semantic_bands, collection)


def resolve_band_names(
    semantic_bands: Optional[list[str]],
    collection: str,
) -> Optional[list[str]]:
    """Map semantic band names to actual sensor bands for a Landsat collection.

    Parameters
    ----------
    semantic_bands : list[str] or None
        Semantic band names (e.g., ["red", "nir", "swir1"]).
        If None, returns None (all bands downloaded).
    collection : str
        Landsat collection ID (e.g., "LANDSAT/LC08/C02/T1_L2").

    Returns
    -------
    list[str] or None
        Actual band names for the sensor (e.g., ["SR_B4", "SR_B5", "SR_B6"]).
        Returns None if semantic_bands is None.

    Raises
    ------
    ValueError
        If collection or band names are not recognized.
    """
    if semantic_bands is None:
        return None

    # When collection="all", defer to per-product resolution later.
    if collection == "all":
        return None

    if collection not in BAND_MAPPING:
        raise ValueError(
            f"Collection '{collection}' not in BAND_MAPPING. "
            f"Supported: {list(BAND_MAPPING.keys())}"
        )

    band_map = BAND_MAPPING[collection]
    resolved = []
    for band in semantic_bands:
        if band.lower() not in band_map:
            raise ValueError(
                f"Band '{band}' not recognized. "
                f"Supported for {collection}: {list(band_map.keys())}"
            )
        resolved.append(band_map[band.lower()])

    return resolved


def load_study_area(shapefile_path: str | Path) -> ee.Geometry:
    """Load a shapefile and return its bounds as an ee.Geometry.

    Parameters
    ----------
    shapefile_path : str or Path
        Path to the shapefile (.shp).

    Returns
    -------
    ee.Geometry
        Earth Engine geometry representing the shapefile bounds.
    """
    gdf = gpd.read_file(shapefile_path)
    bounds = gdf.total_bounds  # [minx, miny, maxx, maxy]
    return ee.Geometry.Rectangle([bounds[0], bounds[1], bounds[2], bounds[3]])


def query_landsat_l2(
    aoi: ee.Geometry,
    start_date: str,
    end_date: str,
    max_cloud_cover: float = 20.0,
    collection: str = "all",
) -> ee.ImageCollection:
    """Query Landsat L2 imagery over an AOI for a date range.

    Parameters
    ----------
    aoi : ee.Geometry
        Area of interest as an Earth Engine geometry.
    start_date : str
        Start date (e.g., "2022-06-01").
    end_date : str
        End date (e.g., "2022-08-31").
    max_cloud_cover : float, optional
        Maximum cloud cover percentage (default 20).
    collection : str, optional
        Landsat collection ID or sensor:
        - "all": Merge Landsat 5, 7, 8, 9 (default)
        - "LANDSAT/LT05/C02/T1_L2": Landsat 5 (1984–2012)
        - "LANDSAT/LE07/C02/T1_L2": Landsat 7 (1999–present)
        - "LANDSAT/LC08/C02/T1_L2": Landsat 8 (2013–present)
        - "LANDSAT/LC09/C02/T1_L2": Landsat 9 (2021–present)

    Returns
    -------
    ee.ImageCollection
        Filtered collection of Landsat images.
    """
    if collection == "all":
        # Merge all Landsat sensors
        col = (
            ee.ImageCollection("LANDSAT/LT05/C02/T1_L2")
            .merge(ee.ImageCollection("LANDSAT/LE07/C02/T1_L2"))
            .merge(ee.ImageCollection("LANDSAT/LC08/C02/T1_L2"))
            .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
        )
    else:
        col = ee.ImageCollection(collection)
    
    return (
        col
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUD_COVER", max_cloud_cover))
        .sort("CLOUD_COVER")
    )


def count_images(
    shapefile_path: str | Path,
    start_date: str,
    end_date: str,
    max_cloud_cover: float = 20.0,
    collection: str = "LANDSAT/C02/T1_L2",
) -> dict:
    """Count available images without downloading (dry-run).

    Parameters
    ----------
    shapefile_path : str or Path
        Path to the study area shapefile.
    start_date : str
        Start date (e.g., "2022-06-01").
    end_date : str
        End date (e.g., "2022-08-31").
    max_cloud_cover : float, optional
        Maximum cloud cover % (default 20).
    collection : str, optional
        Landsat collection ID (default: "LANDSAT/C02/T1_L2" for all sensors).

    Returns
    -------
    dict
        Dictionary with keys: "count", "start_date", "end_date", "cloud_cover", "collection"
    """
    aoi = load_study_area(shapefile_path)
    col = query_landsat_l2(aoi, start_date, end_date, max_cloud_cover, collection)
    count = col.size().getInfo()
    
    return {
        "count": count,
        "start_date": start_date,
        "end_date": end_date,
        "max_cloud_cover": max_cloud_cover,
        "collection": collection,
    }


def get_download_url(
    image: ee.Image,
    aoi: ee.Geometry,
    bands: Optional[list[str]] = None,
    scale: int = 30,
    format: str = "GEO_TIFF",
) -> str:
    """Generate a direct download URL for a clipped Landsat image.

    Parameters
    ----------
    image : ee.Image
        Earth Engine image to download.
    aoi : ee.Geometry
        Area of interest to clip the image.
    bands : list[str], optional
        List of actual band names to include (e.g., ["SR_B4", "SR_B5", "SR_B6"]).
        These should be the sensor-specific band names, typically resolved via
        resolve_band_names(). If None, all bands are included.
    scale : int, optional
        Pixel scale in meters (default 30 for Landsat).
    format : str, optional
        Output format: "GEO_TIFF", "ZIPPED_GEO_TIFF", "NPY" (default "GEO_TIFF").

    Returns
    -------
    str
        HTTPS URL for direct download.
    """
    if bands:
        image = image.select(bands)
    clipped = image.clip(aoi)
    return clipped.getDownloadURL(
        {
            "scale": scale,
            "region": aoi,
            "format": format,
        }
    )


def download_image(
    url: str,
    output_path: str | Path,
    verbose: bool = True,
    skip_existing: bool = True,
) -> bool:
    """Download an image from a URL and save to disk.

    Parameters
    ----------
    url : str
        HTTPS download URL.
    output_path : str or Path
        Output file path (.tif or .zip).
    verbose : bool, optional
        Print progress (default True).
    skip_existing : bool, optional
        Skip download if file already exists (default True).

    Returns
    -------
    bool
        True if downloaded (or already exists and skip_existing=True).
        False if not downloaded due to error or skip.
    """
    output_path = Path(output_path)
    
    # Check if file already exists
    if output_path.exists():
        if skip_existing:
            if verbose:
                size_mb = output_path.stat().st_size / 1e6
                print(f"File exists, skipping: {output_path} ({size_mb:.1f} MB)")
            return True
        else:
            if verbose:
                print(f"File exists, overwriting: {output_path}")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Downloading to {output_path}...")
    urlretrieve(url, output_path)
    if verbose:
        size_mb = output_path.stat().st_size / 1e6
        print(f"Downloaded {size_mb:.1f} MB")
    return True


def download_landsat_batch(
    shapefile_path: str | Path,
    output_dir: str | Path,
    start_date: str,
    end_date: str,
    max_images: int = 5,
    max_cloud_cover: float = 20.0,
    collection: str = "LANDSAT/LC08/C02/T1_L2",
    bands: Optional[list[str]] = None,
    verbose: bool = True,
    skip_existing: bool = True,
) -> list[Path]:
    """Batch download Landsat L2 images clipped to a study area.

    Parameters
    ----------
    shapefile_path : str or Path
        Path to the study area shapefile.
    output_dir : str or Path
        Directory to save GeoTIFFs.
    start_date : str
        Start date (e.g., "2022-06-01").
    end_date : str
        End date (e.g., "2022-08-31").
    max_images : int, optional
        Maximum images to download (default 5).
    max_cloud_cover : float, optional
        Maximum cloud cover % (default 20).
    collection : str, optional
        Landsat collection ID or sensor; use "all" to merge L5/L7/L8/L9 (default).
    bands : list[str], optional
        Semantic band names to download (e.g., ["red", "nir", "swir1"]).
        Automatically mapped to the correct sensor bands based on collection.
        If None, all bands are included.
    verbose : bool, optional
        Print progress (default True).
    skip_existing : bool, optional
        Skip downloading files that already exist (default True).

    Returns
    -------
    list[Path]
        Paths to downloaded files.
    """
    # Resolve semantic band names to sensor-specific bands
    resolved_bands = resolve_band_names(bands, collection)
    # Load study area
    aoi = load_study_area(shapefile_path)
    if verbose:
        bounds = aoi.bounds().getInfo()["coordinates"][0]
        print(f"Study area bounds: {bounds}")

    # Query imagery
    col = query_landsat_l2(aoi, start_date, end_date, max_cloud_cover, collection)
    size = col.size().getInfo()
    if verbose:
        print(f"Found {size} images (limit: {max_images})")

    # Pre-scan output directory for existing files to speed up skip checks
    output_dir = Path(output_dir)
    existing_files = set()
    if skip_existing and output_dir.exists():
        existing_files = {f.stem for f in output_dir.glob("*.tif")}  # stem = filename without extension
        if verbose and existing_files:
            print(f"Found {len(existing_files)} existing files, will skip metadata fetch for those")

    # Download up to max_images
    downloaded = []
    skipped = 0

    for i in range(min(max_images, size)):
        img = col.toList(col.size()).get(i)
        img_ee = ee.Image(img)

        # Get only date first (faster than full metadata)
        date_str = ee.Date(img_ee.get("system:time_start")).format("YYYY-MM-dd").getInfo()
        
        # Quick check: do any existing files start with this date?
        if skip_existing and existing_files:
            matching = [f for f in existing_files if f.startswith(date_str)]
            if matching:
                if verbose:
                    print(f"[{i+1}/{min(max_images, size)}] Skipping {date_str} (file exists)")
                skipped += 1
                # Add to downloaded list since it exists
                for match in matching:
                    downloaded.append(output_dir / f"{match}.tif")
                continue

        # Get full metadata only if we need to download
        product_id = img_ee.get("LANDSAT_PRODUCT_ID").getInfo() or f"LC08_{i:03d}"

        if verbose:
            cloud_cover = img_ee.get("CLOUD_COVER").getInfo()
            print(f"\n[{i+1}/{min(max_images, size)}] {product_id} ({date_str}, {cloud_cover:.1f}% cloud)")

        # Resolve bands: use pre-resolved if available, otherwise infer from product id (for collection="all")
        current_bands = resolved_bands
        if current_bands is None and bands is not None:
            current_bands = resolve_bands_for_product(bands, product_id)

        # Generate download URL and fetch
        url = get_download_url(img_ee, aoi, bands=current_bands)
        output_file = output_dir / f"{date_str}_{product_id}.tif"

        try:
            download_image(url, output_file, verbose=verbose, skip_existing=skip_existing)
            downloaded.append(output_file)
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"  Error downloading {product_id}: {exc}")

    if verbose:
        if skipped:
            print(f"\nSkipped {skipped} existing files")
        print(f"Downloaded {len(downloaded) - skipped} new images to {output_dir}")

    return downloaded
