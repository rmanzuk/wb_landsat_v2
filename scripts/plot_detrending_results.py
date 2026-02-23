#!/usr/bin/env python3
"""Plot detrending results: original trend, spline fit, and corrected trend.

Example:
    python scripts/plot_detrending_results.py \
      --ndvi-data ndvi_stack.nc \
      --output plots/detrending_results.pdf \
      --spline-s 0.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import UnivariateSpline


# Add repo root so wb_landsat_v2 is importable when running as a script
repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from wb_landsat_v2.utils.plotting import (  # noqa: E402
    setup_pdf_style,
    ensure_output_dir,
    save_figure_pdf,
    close_figure,
)


def compute_detrending_components(
    ndvi_da: xr.DataArray, spline_s: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the components of detrending: original trend, spline fit, corrected trend.
    
    Parameters
    ----------
    ndvi_da : xr.DataArray
        Input NDVI data with time dimension
    spline_s : float
        Smoothing parameter for the spline fit
    
    Returns
    -------
    tuple
        (years, yearly_mean, spline_vals, corrected_mean, detrended_yearly)
    """
    # Compute annual mean NDVI across the study area
    mean_ts = ndvi_da.mean(dim=("y", "x"), skipna=True)
    yearly = mean_ts.groupby(mean_ts.time.dt.year).mean("time")

    years = yearly.year.values.astype(float)
    yearly_mean = yearly.values
    valid_mask = ~pd.isna(yearly_mean)

    # Fit spline to valid years
    spline = UnivariateSpline(years[valid_mask], yearly_mean[valid_mask], s=spline_s)
    spline_vals = spline(years)
    
    # Shift spline so minimum is 0 for cleaner visualization
    spline_vals_shifted = spline_vals - np.nanmin(spline_vals)
    
    # Compute corrected trend (original minus spline)
    detrended_yearly = yearly_mean - spline_vals_shifted
    
    # For visualization, also compute the corrected mean
    corrected_mean = yearly_mean - spline_vals_shifted

    return years, yearly_mean, spline_vals_shifted, corrected_mean, detrended_yearly


def plot_detrending(
    ndvi_path: str | Path,
    output_path: str | Path,
    spline_s: float = 0.5,
) -> None:
    """Plot detrending results with three panels: original, spline, and corrected.
    
    Parameters
    ----------
    ndvi_path : str or Path
        Path to NDVI xarray NetCDF file
    output_path : str or Path
        Path for output PDF (directory will be created if needed)
    spline_s : float
        Smoothing parameter for spline fit
    """
    # Setup plotting style
    setup_pdf_style()
    
    # Load NDVI data
    print(f"Loading NDVI data from {ndvi_path}...")
    ds = xr.open_dataset(ndvi_path, engine="h5netcdf")
    ndvi_da = ds["ndvi"]
    
    # Compute detrending components
    print(f"Computing detrending with spline smoothing parameter s={spline_s}...")
    years, yearly_mean, spline_vals, corrected_mean, detrended_yearly = compute_detrending_components(
        ndvi_da, spline_s=spline_s
    )
    
    # Create figure with single plot
    fig, ax = plt.subplots(figsize=(10, 4))
    
    # Plot all three components on the same graph
    ax.plot(years, yearly_mean, "o-", linewidth=2.5, markersize=6, 
            label="Annual mean NDVI", color="steelblue")
    ax.plot(years, spline_vals, "s-", linewidth=2.5, markersize=6, 
            label=f"Spline fit (s={spline_s})", color="red")
    ax.plot(years, detrended_yearly, "^-", linewidth=2.5, markersize=6, 
            label="Detrended NDVI", color="green")
    
    ax.axhline(y=0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_ylabel("NDVI", fontweight="bold", fontsize=12)
    ax.set_xlabel("Year", fontweight="bold", fontsize=12)
    ax.set_title("NDVI Detrending: Original, Spline Fit, and Corrected Trend", 
                 fontweight="bold", fontsize=13)
    ax.legend(loc="best", framealpha=0.95, fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(years.min() - 0.5, years.max() + 0.5)
    
    plt.tight_layout()
    
    # Save figure
    output_path = Path(output_path)
    output_dir = output_path.parent
    output_file = output_path.name
    filepath = save_figure_pdf(fig, output_dir, output_file)
    
    print(f"Detrending results plotted and saved to {filepath}")
    close_figure(fig)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot NDVI detrending results: original trend, spline fit, and corrected trend."
    )
    parser.add_argument(
        "--ndvi-data",
        required=True,
        help="Path to NDVI xarray NetCDF file (from build_ndvi_stack.py).",
    )
    parser.add_argument(
        "--output",
        default="plots/detrending_results.pdf",
        help="Output PDF path (default: plots/detrending_results.pdf).",
    )
    parser.add_argument(
        "--spline-s",
        type=float,
        default=0.5,
        help="Spline smoothing parameter (default: 0.5). Higher = smoother fit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    
    ndvi_path = Path(args.ndvi_data)
    if not ndvi_path.exists():
        print(f"NDVI file not found: {ndvi_path}", file=sys.stderr)
        return 1
    
    try:
        plot_detrending(
            ndvi_path=ndvi_path,
            output_path=args.output,
            spline_s=args.spline_s,
        )
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
