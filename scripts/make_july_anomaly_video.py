"""Create a July NDVI anomaly video with plot outlines.

Usage:
  python3 scripts/make_july_anomaly_video.py \
    --nc-path /path/to/ndvi_stack_with_mask.nc \
    --shapefile /path/to/observed_plots_minimal.shp \
    --out-video /path/to/july_anomaly_video.mp4

Notes:
- Uses NDVI monthly anomalies ("residuals") from wb_landsat_v2.processing.analysis.ndvi_monthly_anomaly.
- Detrends NDVI before anomaly computation.
- Isolates July without annual averaging (multiple frames per year possible).
- Vineyard outlines appear starting with the first July observation of their establishment year.
- Non-vineyard outlines persist for the whole video.
- Color scale fixed to [-0.25, 0.25].
- Requires ffmpeg for MP4 output.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.animation import FFMpegWriter, FuncAnimation
from rasterio.transform import Affine
from shapely.geometry import Point
from shapely.ops import transform as shapely_transform
import geopandas as gpd

from wb_landsat_v2.processing.analysis import detrend_ndvi_with_spline, ndvi_monthly_anomaly


def add_repo_root(marker: str = "wb_landsat_v2", max_levels: int = 6) -> Path | None:
    p = Path.cwd().resolve()
    for _ in range(max_levels):
        if (p / marker).exists():
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
            return p
        p = p.parent
    return None


def geo_to_pixel(geometry, inv_transform: Affine):
    def transform_coords(x, y, z=None):
        px, py = inv_transform * (x, y)
        if z is None:
            return (px, py)
        return (px, py, z)

    return shapely_transform(transform_coords, geometry)


def build_outline_segments(gdf_pixel: gpd.GeoDataFrame):
    segments = []
    for _, row in gdf_pixel.iterrows():
        geom = row.geometry
        if geom is None:
            continue
        if geom.geom_type == "Polygon":
            xs, ys = geom.exterior.xy
            segments.append((np.array(xs), np.array(ys)))
        elif geom.geom_type == "MultiPolygon":
            for part in geom.geoms:
                xs, ys = part.exterior.xy
                segments.append((np.array(xs), np.array(ys)))
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a July NDVI anomaly video with plot outlines.")
    parser.add_argument("--nc-path", required=True, help="Path to NDVI stack NetCDF")
    parser.add_argument("--shapefile", required=True, help="Path to plot outlines shapefile")
    parser.add_argument("--out-video", required=True, help="Output video path (mp4)")
    parser.add_argument("--fps", type=int, default=1, help="Frames per second (default: 1)")
    parser.add_argument("--vmin", type=float, default=-0.25, help="Color scale minimum (default: -0.25)")
    parser.add_argument("--vmax", type=float, default=0.25, help="Color scale maximum (default: 0.25)")
    parser.add_argument("--month", type=int, default=7, help="Month to isolate (default: 7 for July)")
    args = parser.parse_args()

    add_repo_root()

    nc_path = Path(args.nc_path).expanduser().resolve()
    shp_path = Path(args.shapefile).expanduser().resolve()
    out_video = Path(args.out_video).expanduser().resolve()

    if not nc_path.exists():
        raise FileNotFoundError(f"NDVI stack not found: {nc_path}")
    if not shp_path.exists():
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")

    # Load NDVI stack
    ds = xr.open_dataset(nc_path, engine="h5netcdf")

    # Detrend NDVI before anomaly computation
    ndvi_detrended = detrend_ndvi_with_spline(ds["ndvi"], spline_s=0.5)
    ds_detrended = ds.copy()
    ds_detrended["ndvi"] = ndvi_detrended

    # Compute monthly anomalies (residuals)
    anom = ndvi_monthly_anomaly(ds_detrended, mask_clouds=True, climatology_scope="pixel")

    # Isolate target month (July) without annual averaging
    time_index = pd.DatetimeIndex(anom.time.values)
    month_mask = time_index.month == args.month
    anom_month = anom.isel(time=month_mask)

    if anom_month.time.size == 0:
        raise ValueError(f"No observations found for month={args.month}")

    obs_times = pd.to_datetime(anom_month.time.values)
    obs_years = obs_times.year
    first_idx_by_year = {}
    for idx, year in enumerate(obs_years):
        first_idx_by_year.setdefault(int(year), idx)

    # Prepare outlines
    observations = gpd.read_file(shp_path)

    ds_crs = ds.ndvi.attrs.get("crs")
    transform_array = ds.ndvi.attrs.get("transform")
    if transform_array is None:
        raise ValueError("Dataset is missing 'transform' attribute in ndvi variable")
    transform = Affine(*transform_array[:6])
    inv_transform = ~transform

    if ds_crs and str(observations.crs) != ds_crs:
        observations = observations.to_crs(ds_crs)

    observations = observations.explode(index_parts=False).reset_index(drop=True)

    vineyards = observations[~observations["vineyard_t"].isna()].reset_index(drop=True)
    others = observations[observations["vineyard_t"].isna()].reset_index(drop=True)

    vineyards_pixel = vineyards.copy()
    vineyards_pixel["geometry"] = vineyards.geometry.apply(lambda g: geo_to_pixel(g, inv_transform))

    others_pixel = others.copy()
    others_pixel["geometry"] = others.geometry.apply(lambda g: geo_to_pixel(g, inv_transform))

    vineyard_segments = build_outline_segments(vineyards_pixel)
    other_segments = build_outline_segments(others_pixel)

    vineyard_start_years = vineyards_pixel["vineyard_t"].values

    # Build a mapping from vineyard index to its outline segments
    vineyard_segment_groups = []
    if len(vineyards_pixel) > 0:
        for _, row in vineyards_pixel.iterrows():
            geom = row.geometry
            if geom is None:
                vineyard_segment_groups.append([])
                continue
            if geom.geom_type == "Polygon":
                xs, ys = geom.exterior.xy
                vineyard_segment_groups.append([(np.array(xs), np.array(ys))])
            elif geom.geom_type == "MultiPolygon":
                parts = []
                for part in geom.geoms:
                    xs, ys = part.exterior.xy
                    parts.append((np.array(xs), np.array(ys)))
                vineyard_segment_groups.append(parts)
            else:
                vineyard_segment_groups.append([])

    # Set up plot
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(anom_month.isel(time=0).values, cmap="RdYlGn", vmin=args.vmin, vmax=args.vmax,
                   origin="upper", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, label="NDVI anomaly")
    title = ax.set_title("", fontsize=12, fontweight="bold")

    ax.set_xlabel("Pixel X")
    ax.set_ylabel("Pixel Y")

    # Draw non-vineyard outlines once (persistent)
    for xs, ys in other_segments:
        ax.plot(xs, ys, color="cyan", linewidth=1.0, alpha=0.8)

    # Pre-create vineyard line artists (we'll toggle visibility by year)
    vineyard_line_artists = []
    for group in vineyard_segment_groups:
        artists = []
        for xs, ys in group:
            line, = ax.plot(xs, ys, color="blue", linewidth=1.5, alpha=0.9)
            artists.append(line)
        vineyard_line_artists.append(artists)

    def update(frame_idx: int):
        obs_time = obs_times[frame_idx]
        year = int(obs_time.year)
        data = anom_month.isel(time=frame_idx).values
        im.set_data(data)
        title.set_text(f"July NDVI Anomaly - {obs_time.strftime('%Y-%m-%d')}")

        # Update visibility of vineyard outlines
        first_idx_for_year = first_idx_by_year.get(year, 0)
        for i, artists in enumerate(vineyard_line_artists):
            start_year = vineyard_start_years[i]
            if not np.isfinite(start_year):
                visible = False
            else:
                start_year_int = int(start_year)
                if year > start_year_int:
                    visible = True
                elif year == start_year_int:
                    visible = frame_idx >= first_idx_for_year
                else:
                    visible = False
            for artist in artists:
                artist.set_visible(visible)

        return [im, title]

    anim = FuncAnimation(fig, update, frames=len(obs_times), interval=1000 // max(args.fps, 1), blit=False)

    out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=args.fps)
    anim.save(out_video.as_posix(), writer=writer)

    print(f"Saved video to: {out_video}")


if __name__ == "__main__":
    main()
