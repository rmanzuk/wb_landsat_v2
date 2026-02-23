"""Generate 4-panel figure showing NDVI climatology examples.

Top row: January and July climatology maps
Bottom row: Monthly time series for two example pixels
"""

import sys
from pathlib import Path
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Add repo root to path
repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from wb_landsat_v2.processing import harmonize_landsat_ndvi, monthly_ndvi_climatology
from wb_landsat_v2.utils import get_ndvi_geographic_extent
from wb_landsat_v2.utils.plotting import setup_pdf_style, save_figure_pdf, close_figure


def main():
    # === Setup plotting style ===
    setup_pdf_style()
    
    # === Configuration ===
    nc_path = '/Users/rmanzuk/Princeton Dropbox/Ryan Manzuk/yesh_din_project/manuscript_v2/geospatial_files/ndvi_stack_with_mask.nc'
    output_dir = repo_root / 'plots'
    
    # Pixel locations for time series
    pixel1_y, pixel1_x = 70, 230
    pixel2_y, pixel2_x = 200, 250
    
    # Years to highlight in time series
    year1, year2 = 1995, 2022
    
    # === Load and process data ===
    print("Loading NDVI dataset...")
    ds = xr.open_dataset(nc_path, engine="h5netcdf")
    
    print("Applying sensor harmonization...")
    ds_harmonized = harmonize_landsat_ndvi(ds, inplace=False)
    
    print("Computing monthly climatology...")
    mclim = monthly_ndvi_climatology(ds_harmonized, mask_clouds=True)
    
    print("Extracting geographic extent...")
    x_min, x_max, y_min, y_max, x_center, y_center, pixel_width, pixel_height = get_ndvi_geographic_extent(ds)
    
    # === Create figure ===
    print("Generating 4-panel figure...")
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 2, height_ratios=[2, 1], hspace=0.35, wspace=0.3)
    
    # Get climatology data
    jan_clim = mclim.sel(month=1)
    jul_clim = mclim.sel(month=7)
    
    # Shared colorbar limits
    vmin_clim = min(float(jan_clim.min().values), float(jul_clim.min().values))
    vmax_clim = max(float(jan_clim.max().values), float(jul_clim.max().values))
    
    # --- Top Left: January Climatology Map ---
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(jan_clim.values, cmap="YlGn", vmin=vmin_clim, vmax=vmax_clim,
                     extent=[x_min, x_max, y_min, y_max],
                     aspect='auto', interpolation='nearest')
    ax1.set_xlabel("Easting (m)", fontsize=10)
    ax1.set_ylabel("Northing (m)", fontsize=10)
    cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label('NDVI', fontsize=10)
    ax1.set_title("January NDVI Climatology", fontsize=12, fontweight='bold')
    ax1.ticklabel_format(style='plain', useOffset=False, axis='both')
    
    # --- Top Right: July Climatology Map ---
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(jul_clim.values, cmap="YlGn", vmin=vmin_clim, vmax=vmax_clim,
                     extent=[x_min, x_max, y_min, y_max],
                     aspect='auto', interpolation='nearest')
    ax2.set_xlabel("Easting (m)", fontsize=10)
    ax2.set_ylabel("Northing (m)", fontsize=10)
    cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label('NDVI', fontsize=10)
    ax2.set_title("July NDVI Climatology", fontsize=12, fontweight='bold')
    ax2.ticklabel_format(style='plain', useOffset=False, axis='both')
    
    # --- Bottom Left: Pixel 1 Time Series ---
    ax3 = fig.add_subplot(gs[1, 0])
    pix1_clim = mclim[:, pixel1_y, pixel1_x]
    ax3.plot(range(1, 13), pix1_clim.values, 'o-', linewidth=2, markersize=8,
             color='black', label='Climatology', zorder=3)
    
    # Add individual year observations
    year1_mask = ds_harmonized.time.dt.year == year1
    year1_data = ds_harmonized["ndvi"].sel(time=year1_mask)[:, pixel1_y, pixel1_x]
    year1_months = ds_harmonized.time.dt.month.sel(time=year1_mask).values
    ax3.plot(year1_months, year1_data.values, 's', markersize=6, alpha=0.7,
             label=f'{year1}', color='tab:blue')
    
    year2_mask = ds_harmonized.time.dt.year == year2
    year2_data = ds_harmonized["ndvi"].sel(time=year2_mask)[:, pixel1_y, pixel1_x]
    year2_months = ds_harmonized.time.dt.month.sel(time=year2_mask).values
    ax3.plot(year2_months, year2_data.values, '^', markersize=6, alpha=0.7,
             label=f'{year2}', color='tab:orange')
    
    ax3.set_xlabel("Month", fontsize=10)
    ax3.set_ylabel("NDVI", fontsize=10)
    ax3.set_title(f"Pixel ({pixel1_y}, {pixel1_x})", fontsize=12, fontweight='bold')
    ax3.set_xticks(range(1, 13))
    ax3.set_xticklabels(['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'])
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # --- Bottom Right: Pixel 2 Time Series ---
    ax4 = fig.add_subplot(gs[1, 1])
    pix2_clim = mclim[:, pixel2_y, pixel2_x]
    ax4.plot(range(1, 13), pix2_clim.values, 'o-', linewidth=2, markersize=8,
             color='black', label='Climatology', zorder=3)
    
    year1_data2 = ds_harmonized["ndvi"].sel(time=year1_mask)[:, pixel2_y, pixel2_x]
    ax4.plot(year1_months, year1_data2.values, 's', markersize=6, alpha=0.7,
             label=f'{year1}', color='tab:blue')
    
    year2_data2 = ds_harmonized["ndvi"].sel(time=year2_mask)[:, pixel2_y, pixel2_x]
    ax4.plot(year2_months, year2_data2.values, '^', markersize=6, alpha=0.7,
             label=f'{year2}', color='tab:orange')
    
    ax4.set_xlabel("Month", fontsize=10)
    ax4.set_ylabel("NDVI", fontsize=10)
    ax4.set_title(f"Pixel ({pixel2_y}, {pixel2_x})", fontsize=12, fontweight='bold')
    ax4.set_xticks(range(1, 13))
    ax4.set_xticklabels(['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'])
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    # Align y-axes for time series plots
    ylim_min = min(ax3.get_ylim()[0], ax4.get_ylim()[0])
    ylim_max = max(ax3.get_ylim()[1], ax4.get_ylim()[1])
    ax3.set_ylim(ylim_min, ylim_max)
    ax4.set_ylim(ylim_min, ylim_max)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save figure
    save_figure_pdf(fig, output_dir, 'climatology_examples')
    
    plt.show()
    close_figure(fig)


if __name__ == "__main__":
    main()
