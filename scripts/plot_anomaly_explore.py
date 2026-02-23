#!/usr/bin/env python3
"""
Generate NDVI anomaly exploration plots as PDFs.

This script loads a Landsat NDVI NetCDF stack, applies sensor harmonization,
calculates monthly anomalies, and generates summary visualization PDFs.

Usage:
    python scripts/plot_anomaly_explore.py <nc_path> <output_dir> [--year YEAR] [--month MONTH]

Example:
    python scripts/plot_anomaly_explore.py ndvi_stack_with_mask.nc ./plots --year 2021 --month 7
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import xarray as xr

# Add repo root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from wb_landsat_v2.processing import (
    harmonize_landsat_ndvi,
    monthly_ndvi_climatology,
    ndvi_monthly_anomaly,
)
from wb_landsat_v2.utils import get_ndvi_geographic_extent
from wb_landsat_v2.utils.plotting import setup_pdf_style, ensure_output_dir, save_figure_pdf, close_figure


def load_and_harmonize_data(nc_path, mask_clouds=True):
    """Load NetCDF dataset and apply sensor harmonization.
    
    Parameters
    ----------
    nc_path : str or Path
        Path to NetCDF file
    mask_clouds : bool, optional
        Whether to use cloud masking in subsequent processing, by default True
    
    Returns
    -------
    ds_harmonized : xr.Dataset
        Harmonized dataset
    """
    print(f"Loading NetCDF from {nc_path}...")
    ds = xr.open_dataset(nc_path, engine="h5netcdf")
    print(f"Dataset shape: {ds.ndvi.shape}")
    print(f"Sensors: {np.unique(ds.sensor.values)}")
    
    print("Applying sensor harmonization...")
    ds_harmonized = harmonize_landsat_ndvi(ds, inplace=False)
    print("Harmonization complete.")
    
    return ds_harmonized


def compute_anomalies(ds_harmonized):
    """Compute monthly climatology and pixel-wise anomalies.
    
    Parameters
    ----------
    ds_harmonized : xr.Dataset
        Harmonized NDVI dataset
    
    Returns
    -------
    tuple
        (anomaly_dataset, climatology_dataset) where:
        - anomaly_dataset: monthly anomalies (per-pixel climatology)
        - climatology_dataset: monthly climatology
    """
    print("Computing monthly climatology...")
    mclim = monthly_ndvi_climatology(ds_harmonized, mask_clouds=True)
    
    print("Computing pixel-wise monthly anomalies...")
    anom = ndvi_monthly_anomaly(ds_harmonized, mask_clouds=True)
    
    return anom, mclim


def plot_monthly_anomaly_distribution(anom, mclim, output_dir):
    """Create box-whisker plot with outlier count and climatology.
    
    Parameters
    ----------
    anom : xr.DataArray
        Monthly anomaly data (time, y, x)
    mclim : xr.DataArray
        Monthly climatology (month, y, x)
    output_dir : Path
        Output directory for PDF
    
    Returns
    -------
    Path
        Path to saved PDF
    """
    print("\nCreating monthly anomaly distribution plot...")
    
    # Prepare data for box plot
    anom_by_month = []
    month_labels = []
    outlier_counts = []
    
    for month in range(1, 13):
        month_data = anom.sel(time=anom.time.dt.month == month).values
        month_data_flat = month_data[~np.isnan(month_data)]
        anom_by_month.append(month_data_flat)
        month_labels.append(f"M{month}")
        
        # Calculate outliers using IQR method
        q1 = np.percentile(month_data_flat, 25)
        q3 = np.percentile(month_data_flat, 75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        n_outliers = np.sum((month_data_flat < lower_bound) | (month_data_flat > upper_bound))
        outlier_counts.append(n_outliers)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4, 6), sharey=True)
    
    # Left plot: Box-whisker plot
    bp = ax1.boxplot(anom_by_month, vert=False, labels=month_labels, patch_artist=True,
                     widths=0.6, notch=False, showmeans=True, showfliers=False)
    
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
        patch.set_alpha(0.7)
    for median in bp['medians']:
        median.set_color('darkred')
        median.set_linewidth(2)
    for mean in bp['means']:
        mean.set_marker('D')
        mean.set_markerfacecolor('green')
        mean.set_markersize(6)
    
    ax1.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax1.set_xlabel("NDVI Anomaly", fontsize=12)
    ax1.set_ylabel("Month", fontsize=12)
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Right plot: Outlier count and climatology
    ax2.plot(outlier_counts, range(1, len(outlier_counts) + 1), 'o-', 
             linewidth=2, markersize=8, color='darkblue', label='Outliers')
    ax2.set_xlabel("Number of Outliers", fontsize=12, color='darkblue')
    ax2.tick_params(axis='x', labelcolor='darkblue')
    ax2.grid(True, alpha=0.3, axis='x')
    
    # Add secondary x-axis for climatology
    ax2_twin = ax2.twiny()
    clim_means = [float(mclim.sel(month=m).mean().values) for m in range(1, 13)]
    ax2_twin.plot(clim_means, range(1, 13), 's-', linewidth=2, markersize=6, 
                  color='darkgreen', label='Mean NDVI', alpha=0.7)
    ax2_twin.set_xlabel("Mean NDVI Climatology", fontsize=12, color='darkgreen')
    ax2_twin.tick_params(axis='x', labelcolor='darkgreen')
    
    plt.tight_layout()
    
    # Save and close
    pdf_path = save_figure_pdf(fig, output_dir, 'monthly_anomaly_distribution.pdf')
    close_figure(fig)
    
    return pdf_path


def plot_anomaly_map(anom, ds_harmonized, target_year, target_month, output_dir):
    """Create georeferenced anomaly map for specified month/year.
    
    Parameters
    ----------
    anom : xr.DataArray
        Monthly anomaly data (time, y, x)
    ds_harmonized : xr.Dataset
        Harmonized dataset (for transform info)
    target_year : int
        Year to plot
    target_month : int
        Month to plot (1-12)
    output_dir : Path
        Output directory for PDF
    
    Returns
    -------
    Path
        Path to saved PDF
    """
    print(f"\nCreating {target_month:02d}/{target_year} anomaly map...")
    
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    # Filter data for target month/year
    time_mask = (anom.time.dt.year == target_year) & (anom.time.dt.month == target_month)
    time_filtered_anom = anom.sel(time=time_mask)
    
    if len(time_filtered_anom.time) == 0:
        print(f"  Warning: No data found for {month_names[target_month-1]} {target_year}")
        return None
    
    print(f"  Found {len(time_filtered_anom.time)} observations")
    mean_anomaly = time_filtered_anom.mean(dim="time")
    
    # Extract geographic extent
    fig, ax = plt.subplots(figsize=(10, 8))
    
    try:
        x_min, x_max, y_min, y_max, _, _ = get_ndvi_geographic_extent(ds_harmonized)
        has_transform = True
    except ValueError:
        has_transform = False
    
    if has_transform:
        
        im = ax.imshow(mean_anomaly.values, cmap="RdBu", vmin=-0.25, vmax=0.25,
                      extent=[x_min, x_max, y_min, y_max],
                      aspect='auto', interpolation='nearest')
        
        ax.set_xlabel("Easting (m)", fontsize=12)
        ax.set_ylabel("Northing (m)", fontsize=12)
    else:
        im = ax.imshow(mean_anomaly.values, cmap="RdBu", vmin=-0.25, vmax=0.25,
                      aspect='auto', interpolation='nearest')
        ax.set_xlabel("X (pixels)", fontsize=12)
        ax.set_ylabel("Y (pixels)", fontsize=12)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('NDVI Anomaly', fontsize=12)
    
    ax.set_title(f"Mean NDVI Anomaly - {month_names[target_month-1]} {target_year}", fontsize=14)
    ax.ticklabel_format(style='plain', useOffset=False, axis='both')
    
    plt.tight_layout()
    
    # Save and close
    filename = f"anomaly_map_{target_year:04d}_{target_month:02d}.pdf"
    pdf_path = save_figure_pdf(fig, output_dir, filename)
    close_figure(fig)
    
    return pdf_path


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Generate NDVI anomaly exploration plots as PDFs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/plot_anomaly_explore.py ndvi_stack_with_mask.nc ./plots
  python scripts/plot_anomaly_explore.py ndvi_stack_with_mask.nc ./plots --year 2022 --month 7
        """
    )
    
    parser.add_argument('nc_path', help='Path to NetCDF NDVI stack file')
    parser.add_argument('output_dir', help='Output directory for PDF plots')
    parser.add_argument('--year', type=int, default=2021, 
                       help='Year for anomaly map (default: 2021)')
    parser.add_argument('--month', type=int, default=7,
                       help='Month for anomaly map, 1-12 (default: 7)')
    
    args = parser.parse_args()
    
    # Validate inputs
    nc_path = Path(args.nc_path)
    if not nc_path.exists():
        print(f"Error: NetCDF file not found: {nc_path}", file=sys.stderr)
        return 1
    
    if not (1 <= args.month <= 12):
        print(f"Error: Month must be 1-12, got {args.month}", file=sys.stderr)
        return 1
    
    # Setup
    setup_pdf_style()
    output_path = ensure_output_dir(args.output_dir)
    print(f"Output directory: {output_path}\n")
    
    # Process data
    try:
        ds_harmonized = load_and_harmonize_data(nc_path)
        anom, mclim = compute_anomalies(ds_harmonized)
        
        # Generate plots
        plot_monthly_anomaly_distribution(anom, mclim, output_path)
        plot_anomaly_map(anom, ds_harmonized, args.year, args.month, output_path)
        
        print(f"\nAll plots saved to: {output_path}")
        return 0
    
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
