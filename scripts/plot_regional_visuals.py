#!/usr/bin/env python3
"""
Plot NDVI Analysis Results

Generates visualization plots from processed NDVI analysis:
1. Product map (low3_high2) with training plot outlines
2. Time series for a specific pixel showing low/high window detection
3. Crossplot: first 3yr positive run vs vineyard establishment year
4. Vineyard detection map colored by first 3yr positive run year
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import geopandas as gpd
from rasterio.transform import Affine
from shapely.geometry import Point
from shapely.ops import transform as shapely_transform
from scipy import stats

# Add repo root to path for imports
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from wb_landsat_v2.utils.plotting import setup_pdf_style, save_figure_pdf


def geo_to_pixel(geometry, inv_transform):
    """Convert geometry coordinates from geographic to pixel space"""
    def transform_coords(x, y, z=None):
        px, py = inv_transform * (x, y)
        if z is None:
            return (px, py)
        return (px, py, z)
    return shapely_transform(transform_coords, geometry)


def load_training_data(shapefile_path, ds_crs, transform):
    """Load training plot outlines and convert to pixel coordinates"""
    observations = gpd.read_file(shapefile_path)
    
    # Reproject if needed
    if str(observations.crs) != ds_crs:
        observations = observations.to_crs(ds_crs)
    
    # Explode MultiPolygons
    observations = observations.explode(index_parts=False).reset_index(drop=True)
    
    # Convert to pixel coordinates
    inv_transform = ~transform
    observations_pixel = observations.copy()
    observations_pixel['geometry'] = observations.geometry.apply(lambda geom: geo_to_pixel(geom, inv_transform))
    
    # Split into vineyards and other
    vineyards = observations_pixel[~observations_pixel['vineyard_t'].isna()].reset_index(drop=True)
    other = observations_pixel[observations_pixel['vineyard_t'].isna()].reset_index(drop=True)
    
    return vineyards, other


def plot_product_map(ds, vineyard_outlines, other_outlines, output_path):
    """Plot net change map with training outlines"""
    print("Plotting change map (low3_high2)...")
    
    # Get data
    change_var = "ndvi_anomaly_summer_mean3yr_change_low3_high2"
    
    change_data = ds[change_var].values
    
    # Create plot
    fig, ax = plt.subplots(figsize=(14, 10))
    
    im = ax.imshow(change_data, cmap='RdYlGn', origin='upper', aspect='auto')
    cbar = fig.colorbar(im, ax=ax, label='Net Change (Low 3yr → High 2yr)')
    
    ax.set_xlabel('Pixel X', fontsize=12)
    ax.set_ylabel('Pixel Y', fontsize=12)
    ax.set_title('Net NDVI Change (Low 3yr → High 2yr)\nwith Training Plot Outlines', 
                 fontsize=13, fontweight='bold')
    
    # Overlay training outlines
    for _, row in vineyard_outlines.iterrows():
        geom = row.geometry
        xs, ys = geom.exterior.xy
        ax.plot(xs, ys, color='blue', linewidth=1.5, alpha=0.8)
    
    for _, row in other_outlines.iterrows():
        geom = row.geometry
        xs, ys = geom.exterior.xy
        ax.plot(xs, ys, color='cyan', linewidth=1.5, alpha=0.8)
    
    # Legend
    legend_elements = [
        Line2D([0], [0], color='blue', linewidth=1.5, label=f'Vineyard training plots (n={len(vineyard_outlines)})'),
        Line2D([0], [0], color='cyan', linewidth=1.5, label=f'Other training plots (n={len(other_outlines)})')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10, framealpha=0.9)
    
    plt.tight_layout()
    
    # Save using proper PDF utilities
    output_path = Path(output_path)
    save_figure_pdf(fig, output_path.parent, output_path.name)
    print(f"  Saved: {output_path}")
    plt.close()


def plot_pixel_time_series(ds, pixel_y, pixel_x, output_path):
    """Plot time series for a specific pixel with window detection"""
    print(f"Plotting time series for pixel ({pixel_y}, {pixel_x})...")
    
    # Get data
    series_3yr = ds["ndvi_anomaly_summer_mean_3yr"]
    time_coords = ds.time.values
    time_years = pd.to_datetime(time_coords).year.values
    
    # Get time series for this pixel
    pixel_series = series_3yr.isel(y=pixel_y, x=pixel_x).values
    
    # Get rolling windows
    rolled_3yr = series_3yr.rolling(time=3, min_periods=3).mean()
    rolled_2yr = series_3yr.rolling(time=2, min_periods=2).mean()
    pixel_rolled_3yr = rolled_3yr.isel(y=pixel_y, x=pixel_x).values
    pixel_rolled_2yr = rolled_2yr.isel(y=pixel_y, x=pixel_x).values
    
    # Find the low and high windows (replicate detection logic)
    m = 2  # High window
    max_idx = np.nanargmax(pixel_rolled_2yr)
    high_start_idx = max(0, max_idx - m + 1)
    high_end_idx = max_idx
    
    n = 3  # Low window
    valid_mask = np.arange(len(pixel_rolled_3yr)) < high_start_idx
    valid_rolled_3yr = pixel_rolled_3yr.copy()
    valid_rolled_3yr[~valid_mask] = np.nan
    min_idx = np.nanargmin(valid_rolled_3yr)
    low_start_idx = max(0, min_idx - n + 1)
    low_end_idx = min_idx
    
    # Get first 3yr positive run
    first_3yr_var = "ndvi_anomaly_summer_mean3yr_change_low3_high2_first_3yr_positive_run_start_idx"
    positive_run_idx = ds[first_3yr_var].isel(y=pixel_y, x=pixel_x).values
    
    # Create plot
    fig, ax = plt.subplots(figsize=(12, 4))
    
    # Plot original series
    ax.plot(time_years, pixel_series, 'o-', color='gray', alpha=0.5, 
            markersize=4, label='3yr rolling mean', linewidth=1)
    
    # Highlight low window
    if low_start_idx <= low_end_idx < len(time_years):
        ax.axvspan(time_years[low_start_idx], time_years[low_end_idx], 
                   alpha=0.2, color='red', label=f'Low window (3yr): {time_years[low_start_idx]}-{time_years[low_end_idx]}')
        ax.plot(time_years[low_start_idx:low_end_idx+1], pixel_series[low_start_idx:low_end_idx+1], 
                'o-', color='darkred', markersize=6, linewidth=2)
    
    # Highlight high window
    if high_start_idx <= high_end_idx < len(time_years):
        ax.axvspan(time_years[high_start_idx], time_years[high_end_idx], 
                   alpha=0.2, color='green', label=f'High window (2yr): {time_years[high_start_idx]}-{time_years[high_end_idx]}')
        ax.plot(time_years[high_start_idx:high_end_idx+1], pixel_series[high_start_idx:high_end_idx+1], 
                'o-', color='darkgreen', markersize=6, linewidth=2)
    
    # Mark first 3yr positive run
    if np.isfinite(positive_run_idx):
        positive_run_idx = int(positive_run_idx)
        if 0 <= positive_run_idx < len(time_years):
            ax.axvline(time_years[positive_run_idx], color='purple', linestyle=':', linewidth=2, 
                       label=f'First 3yr positive run: {time_years[positive_run_idx]}')
    
    ax.set_xlabel('Year', fontsize=11)
    ax.set_ylabel('NDVI Anomaly (3yr mean)', fontsize=11)
    ax.set_title(f'NDVI Time Series: Pixel ({pixel_y}, {pixel_x})\nLow 3-Year / High 2-Year Window Detection', 
                 fontsize=12, fontweight='bold')
    ax.set_ylim(-0.2, 0.2)
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color='black', linestyle='-', linewidth=0.5, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()


def plot_crossplot(ds, vineyard_outlines, output_path):
    """Plot crossplot of first 3yr positive run vs vineyard establishment year
    
    Returns
    -------
    tuple or None
        (slope, intercept) of the regression line, or None if no valid data
    """
    print("Plotting crossplot...")
    
    # Get data
    start_idx_var = "ndvi_anomaly_summer_mean3yr_change_low3_high3_first_3yr_positive_run_start_idx"
    start_idx_data = ds[start_idx_var].values
    
    time_coords = ds.time.values
    time_years = pd.to_datetime(time_coords).year.values
    
    # Map pixels to vineyard_t values using spatial join for speed
    vineyard_t_values = []
    positive_run_years = []
    
    # Create pixel GeoDataFrame from vineyard bounds (faster than checking all pixels)
    for idx, row in vineyard_outlines.iterrows():
        geom = row.geometry
        vineyard_t = row['vineyard_t']
        minx, miny, maxx, maxy = geom.bounds
        
        # Get pixel range within polygon bounds
        x_min = max(0, int(np.floor(minx)))
        x_max = min(start_idx_data.shape[1], int(np.ceil(maxx)) + 1)
        y_min = max(0, int(np.floor(miny)))
        y_max = min(start_idx_data.shape[0], int(np.ceil(maxy)) + 1)
        
        # Check pixels within polygon bounds
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                point = Point(x + 0.5, y + 0.5)
                if geom.contains(point):
                    idx_val = start_idx_data[y, x]
                    if np.isfinite(idx_val):
                        idx_int = int(idx_val)
                        if 0 <= idx_int < len(time_years):
                            run_year = time_years[idx_int]
                            vineyard_t_values.append(vineyard_t)
                            positive_run_years.append(run_year)
    
    if len(vineyard_t_values) == 0:
        print("  Warning: No valid crossplot data found")
        return None
    
    # Remove outliers using IQR
    vineyard_t_array = np.array(vineyard_t_values)
    positive_run_array = np.array(positive_run_years)
    year_diff = positive_run_array - vineyard_t_array
    
    q1 = np.percentile(year_diff, 25)
    q3 = np.percentile(year_diff, 75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    outlier_mask = (year_diff >= lower_bound) & (year_diff <= upper_bound)
    vineyard_t_filtered = vineyard_t_array[outlier_mask]
    positive_run_filtered = positive_run_array[outlier_mask]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Add jitter
    rng = np.random.default_rng(42)
    jitter_scale = 0.15
    jittered_run = positive_run_filtered + rng.normal(0, jitter_scale, size=len(positive_run_filtered))
    jittered_vineyard = vineyard_t_filtered + rng.normal(0, jitter_scale, size=len(vineyard_t_filtered))
    
    # Scatter plot
    ax.scatter(jittered_run, jittered_vineyard, 
               c='darkgreen', s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    # Regression line with orthogonal residuals
    slope, intercept, r_value, _, _ = stats.linregress(positive_run_filtered, vineyard_t_filtered)
    
    orthogonal_residuals = np.abs(slope * positive_run_filtered - vineyard_t_filtered + intercept) / np.sqrt(slope**2 + 1)
    mean_orthogonal_error = np.mean(orthogonal_residuals)
    
    x_range = np.array([positive_run_filtered.min(), positive_run_filtered.max()])
    y_pred = slope * x_range + intercept
    
    ax.plot(x_range, y_pred, 'r-', linewidth=2, 
            label=f'Regression: y={slope:.2f}x+{intercept:.1f}\nR²={r_value**2:.3f}, Mean Error={mean_orthogonal_error:.2f} yr')
    
    ax.set_xlabel('Year of First 3-Year Positive Residual Run (NDVI)', fontsize=12)
    ax.set_ylabel('Vineyard Establishment Year (vineyard_t)', fontsize=12)
    ax.set_title(f'Initial Positive Residuals vs Vineyard Establishment\n(n={len(vineyard_t_filtered)}, outliers removed)', 
                 fontsize=13, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()
    
    # Return regression parameters for correction
    return slope, intercept


def main():
    parser = argparse.ArgumentParser(
        description="Plot NDVI analysis results (product map, time series, crossplot)"
    )
    parser.add_argument(
        "--nc-path",
        required=True,
        help="Path to the processed dataset with change detection variables"
    )
    parser.add_argument(
        "--shapefile",
        required=True,
        help="Path to the training observations shapefile"
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to save output plots"
    )
    parser.add_argument(
        "--pixel-y",
        type=int,
        default=100,
        help="Y coordinate of pixel for time series plot (default: 100)"
    )
    parser.add_argument(
        "--pixel-x",
        type=int,
        default=35,
        help="X coordinate of pixel for time series plot (default: 35)"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("NDVI Analysis Plots")
    print("=" * 60)
    
    # Setup plotting style
    setup_pdf_style()
    
    # Load dataset
    print(f"\nLoading dataset: {args.nc_path}")
    ds = xr.open_dataset(args.nc_path, engine="h5netcdf")
    print(f"  Dataset shape: {ds.dims}")
    
    # Get CRS and transform from dataset attributes or first variable
    ds_crs = ds.attrs.get('crs')
    transform_array = ds.attrs.get('transform')
    
    # Fallback: try to get from first variable if not in dataset attrs
    if ds_crs is None or transform_array is None:
        first_var = list(ds.data_vars)[0]
        ds_crs = ds_crs or ds[first_var].attrs.get('crs')
        transform_array = transform_array or ds[first_var].attrs.get('transform')
    
    if ds_crs is None or transform_array is None:
        raise ValueError("CRS and transform metadata not found in dataset. "
                        "Ensure the processed dataset includes these attributes.")
    
    transform = Affine(*transform_array[:6])
    
    # Load training data (for overlays only)
    print(f"\nLoading training plots: {args.shapefile}")
    vineyard_outlines, other_outlines = load_training_data(args.shapefile, ds_crs, transform)
    print(f"  Vineyard plots: {len(vineyard_outlines)}")
    print(f"  Other plots: {len(other_outlines)}")
    
    # === GENERATE PLOTS ===
    print("\n" + "=" * 60)
    print("Generating Plots")
    print("=" * 60 + "\n")
    
    # 1. Product map
    plot_product_map(
        ds, vineyard_outlines, other_outlines,
        output_dir / "product_map_low3_high2.pdf"
    )
    
    # 2. Time series
    plot_pixel_time_series(
        ds, args.pixel_y, args.pixel_x,
        output_dir / f"time_series_pixel_{args.pixel_y}_{args.pixel_x}.pdf"
    )
    
    # 3. Crossplot
    plot_crossplot(
        ds, vineyard_outlines,
        output_dir / "crossplot_positive_run_vs_establishment.pdf"
    )
    
    print("\n" + "=" * 60)
    print("Plot Generation Complete!")
    print("=" * 60)
    print(f"\nAll plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
