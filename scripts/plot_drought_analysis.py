#!/usr/bin/env python3
"""
Generate drought analysis plots: NDVI anomaly map and pixel time series.

This script loads climate and NDVI data, processes them to create observation-level
NDVI anomalies, and generates two publication-quality plots:
1. Spatial anomaly map for a target date (July 2000)
2. Time series comparison of precipitation and NDVI with monthly anomalies

Output PDFs are saved to the plots/ directory.
"""

import sys
from pathlib import Path
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyproj import Transformer

# Add repo root to path
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

from wb_landsat_v2.processing import (
    harmonize_landsat_ndvi,
    monthly_ndvi_mean,
    monthly_ndvi_climatology,
)
from wb_landsat_v2.utils import (
    get_ndvi_geographic_extent,
    compute_time_window_mask,
    apply_rolling_with_mask,
)
from wb_landsat_v2.utils.plotting import (
    setup_pdf_style,
    ensure_output_dir,
    save_figure_pdf,
    close_figure,
)


def load_and_prepare_data(climate_path, ndvi_path):
    """Load and prepare climate and NDVI data.
    
    Parameters
    ----------
    climate_path : str
        Path to climate NetCDF file
    ndvi_path : str
        Path to NDVI stack NetCDF file
    
    Returns
    -------
    dict
        Dictionary containing processed data arrays and metadata
    """
    print("Loading data...")
    
    # Load NDVI dataset
    ndvi_ds = xr.open_dataset(ndvi_path, engine="h5netcdf")
    
    # Get geographic extent and coordinates
    x_min, x_max, y_min, y_max, x_center, y_center, pixel_width, pixel_height = \
        get_ndvi_geographic_extent(ndvi_ds)
    
    # Extract EPSG code from NDVI CRS
    import re
    ndvi_crs = ndvi_ds['ndvi'].attrs.get('crs')
    match = re.search(r'EPSG:(\d+)', str(ndvi_crs))
    if match:
        ndvi_epsg = int(match.group(1))
    else:
        raise ValueError(f"Could not extract EPSG code from CRS: {ndvi_crs}")
    
    # Transform NDVI center to WGS84 for climate data selection
    transformer = Transformer.from_crs(f"EPSG:{ndvi_epsg}", "EPSG:4326", always_xy=True)
    lon_center, lat_center = transformer.transform(x_center, y_center)
    
    # Load climate data
    climate_ds = xr.open_dataset(climate_path)
    precip_da = climate_ds['tp']
    precip_da_selected = precip_da.sel(longitude=lon_center, latitude=lat_center, method='nearest')
    
    # Apply Landsat harmonization
    print("Harmonizing Landsat sensors...")
    ndvi_harmonized = harmonize_landsat_ndvi(ndvi_ds, target="ETM+", inplace=False)
    
    # Compute monthly climatology
    print("Computing NDVI climatology...")
    ndvi_climatology = monthly_ndvi_climatology(
        ndvi_harmonized,
        mask_clouds=True,
        cloud_values=(1, 255)
    )
    
    # Compute observation-level anomalies
    print("Computing NDVI anomalies...")
    ndvi_harmonized_vals = ndvi_harmonized['ndvi'].values
    ndvi_mask_vals = ndvi_harmonized['cloud_mask'].values
    times = pd.DatetimeIndex(ndvi_harmonized.time.values)
    months = times.month
    
    ndvi_anomaly = np.full_like(ndvi_harmonized_vals, np.nan, dtype=np.float32)
    
    for i, month in enumerate(months):
        clim = ndvi_climatology.isel(month=month-1).values
        obs = ndvi_harmonized_vals[i]
        mask = ndvi_mask_vals[i]
        valid = ~np.isin(mask, [1, 255])
        ndvi_anomaly[i, valid] = obs[valid] - clim[valid]
    
    ndvi_anomaly = xr.DataArray(
        ndvi_anomaly,
        coords=ndvi_harmonized['ndvi'].coords,
        dims=ndvi_harmonized['ndvi'].dims,
        attrs={'description': 'NDVI anomaly per observation (observation minus monthly climatology)'}
    )
    
    # Create coordinate arrays
    nrows, ncols = ndvi_ds['ndvi'].shape[1:3]
    x_coords = x_min + np.arange(ncols) * pixel_width + pixel_width / 2
    y_coords = y_max + np.arange(nrows) * pixel_height + pixel_height / 2
    
    # Convert precipitation to DataFrame
    precip_df = precip_da_selected.to_dataframe(name='precip')
    if isinstance(precip_df.index, pd.MultiIndex):
        precip_df = precip_df.reset_index()
        precip_df = precip_df.set_index('time')
        precip_df = precip_df[['precip']]
    
    print("Data preparation complete.")
    
    return {
        'ndvi_ds': ndvi_ds,
        'ndvi_harmonized': ndvi_harmonized,
        'ndvi_anomaly': ndvi_anomaly,
        'precip_df': precip_df,
        'x_coords': x_coords,
        'y_coords': y_coords,
        'x_min': x_min,
        'x_max': x_max,
        'y_min': y_min,
        'y_max': y_max,
        'ndvi_epsg': ndvi_epsg,
    }


def plot_anomaly_map(data, target_date, pixel1_coords, pixel2_coords, output_dir):
    """Generate and save NDVI anomaly map with pixel locations.
    
    Parameters
    ----------
    data : dict
        Dictionary containing processed data arrays
    target_date : str
        Target date for anomaly map (e.g., '2000-07-15')
    pixel1_coords : tuple
        (easting, northing) coordinates for pixel 1
    pixel2_coords : tuple
        (easting, northing) coordinates for pixel 2
    output_dir : str or Path
        Output directory for PDF
    
    Returns
    -------
    tuple
        (pixel1_x_idx, pixel1_y_idx, pixel2_x_idx, pixel2_y_idx)
    """
    print(f"\nGenerating anomaly map for {target_date}...")
    
    # Find closest date
    target = pd.Timestamp(target_date)
    time_diffs = np.abs(data['ndvi_anomaly'].time.values.astype('datetime64[D]') - target.to_datetime64())
    closest_idx = np.argmin(time_diffs)
    anomaly_slice = data['ndvi_anomaly'].isel(time=closest_idx)
    
    # Find pixel indices
    pixel1_x_idx = int(np.argmin(np.abs(data['x_coords'] - pixel1_coords[0])))
    pixel1_y_idx = int(np.argmin(np.abs(data['y_coords'] - pixel1_coords[1])))
    pixel2_x_idx = int(np.argmin(np.abs(data['x_coords'] - pixel2_coords[0])))
    pixel2_y_idx = int(np.argmin(np.abs(data['y_coords'] - pixel2_coords[1])))
    
    # Create figure
    fig, ax = plt.subplots(figsize=(3, 3))
    
    im = ax.imshow(anomaly_slice.values, cmap='RdBu', 
                   extent=[data['x_min'], data['x_max'], data['y_min'], data['y_max']],
                   aspect='equal', interpolation='nearest',
                   vmin=-0.25, vmax=0.25)
    
    # Add pixel markers
    ax.plot(data['x_coords'][pixel1_x_idx], data['y_coords'][pixel1_y_idx], 'o', 
            color='yellow', markersize=6, markeredgecolor='black', markeredgewidth=1)
    ax.plot(data['x_coords'][pixel2_x_idx], data['y_coords'][pixel2_y_idx], '^', 
            color='lime', markersize=6, markeredgecolor='black', markeredgewidth=1)
    
    ax.tick_params(labelsize=6)
    ax.ticklabel_format(style='plain', useOffset=False, axis='both')
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=5)
    
    plt.tight_layout()
    
    # Save
    save_figure_pdf(fig, output_dir, 'ndvi_anomaly_map.pdf')
    close_figure(fig)
    
    return pixel1_x_idx, pixel1_y_idx, pixel2_x_idx, pixel2_y_idx


def plot_time_series(data, pixel1_idx, pixel2_idx, 
                     pixel_window_months=24, precip_window_months=36, selected_month=7,
                     output_dir=None):
    """Generate and save time series plot with precipitation and NDVI anomalies.
    
    Parameters
    ----------
    data : dict
        Dictionary containing processed data arrays
    pixel1_idx : tuple
        (x_idx, y_idx) for pixel 1
    pixel2_idx : tuple
        (x_idx, y_idx) for pixel 2
    pixel_window_months : int, optional
        Rolling window size for NDVI (months), by default 24
    precip_window_months : int, optional
        Rolling window size for precipitation (months), by default 36
    selected_month : int, optional
        Month to filter anomalies (1-12), by default 7 (July)
    output_dir : str or Path, optional
        Output directory for PDF
    """
    print("\nGenerating time series plots...")
    
    pixel1_x_idx, pixel1_y_idx = pixel1_idx
    pixel2_x_idx, pixel2_y_idx = pixel2_idx
    
    # Extract pixel time series
    pixel1_ndvi = data['ndvi_harmonized']['ndvi'].isel(y=pixel1_y_idx, x=pixel1_x_idx)
    pixel1_mask = data['ndvi_harmonized']['cloud_mask'].isel(y=pixel1_y_idx, x=pixel1_x_idx)
    pixel1_anom = data['ndvi_anomaly'].isel(y=pixel1_y_idx, x=pixel1_x_idx)
    
    pixel2_ndvi = data['ndvi_harmonized']['ndvi'].isel(y=pixel2_y_idx, x=pixel2_x_idx)
    pixel2_mask = data['ndvi_harmonized']['cloud_mask'].isel(y=pixel2_y_idx, x=pixel2_x_idx)
    pixel2_anom = data['ndvi_anomaly'].isel(y=pixel2_y_idx, x=pixel2_x_idx)
    
    # Convert to DataFrames with cloud masking
    pixel1_ndvi_vals = pixel1_ndvi.values.copy()
    pixel1_ndvi_vals[np.isin(pixel1_mask.values, [1, 255])] = np.nan
    pixel1_ndvi_df = pd.DataFrame({'ndvi': pixel1_ndvi_vals}, 
                                   index=pd.DatetimeIndex(pixel1_ndvi.time.values))
    
    pixel1_anom_vals = pixel1_anom.values.copy()
    pixel1_anom_df = pd.DataFrame({'anomaly': pixel1_anom_vals}, 
                                   index=pd.DatetimeIndex(pixel1_anom.time.values))
    
    pixel2_ndvi_vals = pixel2_ndvi.values.copy()
    pixel2_ndvi_vals[np.isin(pixel2_mask.values, [1, 255])] = np.nan
    pixel2_ndvi_df = pd.DataFrame({'ndvi': pixel2_ndvi_vals}, 
                                   index=pd.DatetimeIndex(pixel2_ndvi.time.values))
    
    pixel2_anom_vals = pixel2_anom.values.copy()
    pixel2_anom_df = pd.DataFrame({'anomaly': pixel2_anom_vals}, 
                                   index=pd.DatetimeIndex(pixel2_anom.time.values))
    
    # Filter anomalies to selected month
    pixel1_anom_month = pixel1_anom_df[pixel1_anom_df.index.month == selected_month].dropna()
    pixel2_anom_month = pixel2_anom_df[pixel2_anom_df.index.month == selected_month].dropna()
    
    # Compute time windows and rolling aggregations
    pixel1_ndvi_mask = compute_time_window_mask(pixel1_ndvi_df.index, pixel_window_months, center=True)
    pixel2_ndvi_mask = compute_time_window_mask(pixel2_ndvi_df.index, pixel_window_months, center=True)
    precip_mask = compute_time_window_mask(data['precip_df'].index, precip_window_months, center=False)
    
    pixel1_ndvi_rolling = apply_rolling_with_mask(pixel1_ndvi_df['ndvi'].values, pixel1_ndvi_mask, func='mean')
    pixel2_ndvi_rolling = apply_rolling_with_mask(pixel2_ndvi_df['ndvi'].values, pixel2_ndvi_mask, func='mean')
    precip_cumsum = apply_rolling_with_mask(data['precip_df']['precip'].fillna(0).values, precip_mask, func='sum')
    
    # Convert to Series
    pixel1_ndvi_rolling = pd.Series(pixel1_ndvi_rolling, index=pixel1_ndvi_df.index)
    pixel2_ndvi_rolling = pd.Series(pixel2_ndvi_rolling, index=pixel2_ndvi_df.index)
    precip_cumsum_series = pd.Series(precip_cumsum, index=data['precip_df'].index)
    
    # Calculate overlap period
    overlap_start = max(pixel1_ndvi_df.index.min(), data['precip_df'].index.min())
    overlap_end = min(pixel1_ndvi_df.index.max(), data['precip_df'].index.max())
    
    # Create figure
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(6, 3), sharex=True)
    
    # Top: Precipitation
    ax1.plot(precip_cumsum_series.index, precip_cumsum_series, color='blue', linewidth=0.8)
    ax1.set_ylabel('Precip', fontsize=7, color='blue')
    ax1.tick_params(labelsize=6, labelbottom=False, labelcolor='blue')
    ax1.grid(True, alpha=0.2, linewidth=0.5)
    ax1.set_xlim(overlap_start, overlap_end)
    
    # Middle: Pixel 1
    ax2_twin = ax2.twinx()
    ax2.plot(pixel1_ndvi_rolling.index, pixel1_ndvi_rolling, color='green', linewidth=0.8)
    ax2_twin.scatter(pixel1_anom_month.index, pixel1_anom_month['anomaly'], 
                     color='red', s=15, marker='o', alpha=0.7, edgecolors='darkred', linewidth=0.5)
    ax2_twin.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    ax2.set_ylabel('NDVI', fontsize=7, color='green')
    ax2_twin.set_ylabel('Anom', fontsize=7, color='red')
    ax2.tick_params(axis='y', labelcolor='green', labelsize=6, labelbottom=False)
    ax2_twin.tick_params(axis='y', labelcolor='red', labelsize=6)
    ax2.grid(True, alpha=0.2, linewidth=0.5)
    ax2.set_xlim(overlap_start, overlap_end)
    
    # Bottom: Pixel 2
    ax3_twin = ax3.twinx()
    ax3.plot(pixel2_ndvi_rolling.index, pixel2_ndvi_rolling, color='green', linewidth=0.8)
    ax3_twin.scatter(pixel2_anom_month.index, pixel2_anom_month['anomaly'], 
                     color='red', s=15, marker='^', alpha=0.7, edgecolors='darkred', linewidth=0.5)
    ax3_twin.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    ax3.set_ylabel('NDVI', fontsize=7, color='green')
    ax3_twin.set_ylabel('Anom', fontsize=7, color='red')
    ax3.tick_params(axis='y', labelcolor='green', labelsize=6)
    ax3_twin.tick_params(axis='y', labelcolor='red', labelsize=6)
    ax3.tick_params(axis='x', labelsize=6)
    ax3.grid(True, alpha=0.2, linewidth=0.5)
    ax3.set_xlim(overlap_start, overlap_end)
    
    plt.tight_layout()
    
    # Save
    save_figure_pdf(fig, output_dir, 'ndvi_time_series.pdf')
    close_figure(fig)
    
    print(f"\nPixel 1 - NDVI ({pixel_window_months}mo avg): [{np.nanmin(pixel1_ndvi_rolling):.3f}, {np.nanmax(pixel1_ndvi_rolling):.3f}]")
    print(f"Pixel 1 - Month {selected_month} anomalies: mean={pixel1_anom_month['anomaly'].mean():.4f}")
    print(f"Pixel 2 - NDVI ({pixel_window_months}mo avg): [{np.nanmin(pixel2_ndvi_rolling):.3f}, {np.nanmax(pixel2_ndvi_rolling):.3f}]")
    print(f"Pixel 2 - Month {selected_month} anomalies: mean={pixel2_anom_month['anomaly'].mean():.4f}")


def main():
    """Main execution function."""
    # Configure plotting style
    setup_pdf_style()
    
    # Define paths
    climate_path = '/Users/rmanzuk/Princeton Dropbox/Ryan Manzuk/yesh_din_project/manuscript_v2/geospatial_files/west_bank_climate.nc'
    ndvi_path = '/Users/rmanzuk/Princeton Dropbox/Ryan Manzuk/yesh_din_project/manuscript_v2/geospatial_files/ndvi_stack_with_mask.nc'
    output_dir = repo_root / 'plots'
    
    # Ensure output directory exists
    ensure_output_dir(output_dir)
    
    # Load and prepare data
    data = load_and_prepare_data(climate_path, ndvi_path)
    
    # Define pixel locations (easting, northing) in meters
    pixel1_coords = (720000, 3545300)
    pixel2_coords = (721200, 3549500)
    
    # Generate plots
    pixel1_idx = plot_anomaly_map(data, '2000-07-15', pixel1_coords, pixel2_coords, output_dir)[:2]
    pixel2_idx = plot_anomaly_map(data, '2000-07-15', pixel1_coords, pixel2_coords, output_dir)[2:]
    
    # Re-find indices for time series (cleaner approach)
    pixel1_x_idx = int(np.argmin(np.abs(data['x_coords'] - pixel1_coords[0])))
    pixel1_y_idx = int(np.argmin(np.abs(data['y_coords'] - pixel1_coords[1])))
    pixel2_x_idx = int(np.argmin(np.abs(data['x_coords'] - pixel2_coords[0])))
    pixel2_y_idx = int(np.argmin(np.abs(data['y_coords'] - pixel2_coords[1])))
    
    plot_time_series(
        data,
        pixel1_idx=(pixel1_x_idx, pixel1_y_idx),
        pixel2_idx=(pixel2_x_idx, pixel2_y_idx),
        pixel_window_months=24,
        precip_window_months=36,
        selected_month=7,
        output_dir=output_dir
    )
    
    print(f"\nAll plots saved to: {output_dir}")


if __name__ == '__main__':
    main()
