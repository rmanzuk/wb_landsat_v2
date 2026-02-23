"""
Plot cropped Planet RGB satellite image to match NDVI dataset extent.
Outputs publication-quality PDF figure.
"""

import rasterio as rio
import xarray as xr
import numpy as np
import re
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import rasterio.warp

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from wb_landsat_v2.utils.ndvi_stack import get_ndvi_geographic_extent
from wb_landsat_v2.utils.plotting import setup_pdf_style, save_figure_pdf, close_figure


def plot_study_area(planet_image_path, ndvi_stack_path, output_dir='plots', output_filename='study_area_rgb'):
    """
    Load Planet RGB image and NDVI stack, crop RGB to NDVI extent, and save as PDF.
    
    Parameters
    ----------
    planet_image_path : str or Path
        Path to Planet GeoTIFF RGB image
    ndvi_stack_path : str or Path
        Path to NDVI NetCDF file
    output_dir : str or Path, optional
        Output directory for PDF, by default 'plots'
    output_filename : str, optional
        Output filename (without .pdf), by default 'study_area_rgb'
    
    Returns
    -------
    Path
        Path to saved PDF file
    """
    # Setup publication-quality plotting
    setup_pdf_style()
    
    # Load Planet image
    print("Loading Planet RGB image...")
    with rio.open(planet_image_path) as src:
        planet_rgb = src.read()
        planet_profile = src.profile
        planet_crs = src.crs
    print(f"  Shape: {planet_rgb.shape}")
    print(f"  CRS: {planet_crs}")
    
    # Load NDVI dataset
    print("\nLoading NDVI stack dataset...")
    ndvi_ds = xr.open_dataset(ndvi_stack_path)
    
    # Get geographic extent from NDVI
    x_min, x_max, y_min, y_max, x_center, y_center, pixel_width, pixel_height = get_ndvi_geographic_extent(ndvi_ds)
    
    # Get CRS information from NDVI
    ndvi_crs = ndvi_ds['ndvi'].attrs.get('crs')
    match = re.search(r'EPSG:(\d+)', str(ndvi_crs))
    if match:
        ndvi_epsg = int(match.group(1))
    else:
        raise ValueError(f"Could not extract EPSG code from CRS: {ndvi_crs}")
    
    print(f"  NDVI EPSG: {ndvi_epsg}")
    print(f"  X: [{x_min:.2f}, {x_max:.2f}]")
    print(f"  Y: [{y_min:.2f}, {y_max:.2f}]")
    
    # Store NDVI bounds
    ndvi_bounds = (x_min, y_min, x_max, y_max)
    
    # Handle CRS mismatch if needed
    if planet_crs.to_epsg() != ndvi_epsg:
        print(f"\nReprojecting NDVI bounds from EPSG:{ndvi_epsg} to EPSG:{planet_crs.to_epsg()}...")
        crop_bounds = rasterio.warp.transform_bounds(
            f"EPSG:{ndvi_epsg}", 
            planet_crs, 
            ndvi_bounds[0], ndvi_bounds[1], ndvi_bounds[2], ndvi_bounds[3]
        )
    else:
        crop_bounds = ndvi_bounds
    
    # Crop the Planet RGB image
    print("\nCropping Planet RGB to NDVI extent...")
    from rasterio.windows import from_bounds
    
    window = from_bounds(
        crop_bounds[0], crop_bounds[1], crop_bounds[2], crop_bounds[3],
        transform=planet_profile['transform']
    )
    
    cropped_bands = []
    for band_idx in range(1, planet_profile['count'] + 1):
        with rio.open(planet_image_path) as src:
            band_data = src.read(band_idx, window=window)
            cropped_bands.append(band_data)
    
    planet_rgb_cropped = np.array(cropped_bands)
    print(f"  Cropped shape: {planet_rgb_cropped.shape}")
    
    # Create figure
    print("\nCreating figure...")
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Normalize RGB bands to 0-1 for display
    rgb_display = np.moveaxis(planet_rgb_cropped, 0, -1).astype(float) / 255.0
    rgb_display = np.clip(rgb_display, 0, 1)
    
    # Display the RGB image with geographic coordinates
    ax.imshow(rgb_display, extent=[crop_bounds[0], crop_bounds[2], crop_bounds[1], crop_bounds[3]], 
              origin='lower', aspect='auto')
    
    ax.set_title(f"Study Area - Planet RGB\n({planet_rgb_cropped.shape[1]} x {planet_rgb_cropped.shape[2]} pixels)", 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    
    # Format axis ticks
    ax.ticklabel_format(style='plain', axis='both')
    for tick in ax.get_xticklabels():
        tick.set_rotation(45)
    
    plt.tight_layout()
    
    # Save PDF
    output_path = save_figure_pdf(fig, output_dir, output_filename)
    close_figure(fig)
    
    print(f"\nFigure saved to: {output_path}")
    ndvi_ds.close()
    
    return output_path


if __name__ == '__main__':
    # Default paths
    planet_image_path = '/Users/rmanzuk/Princeton Dropbox/Ryan Manzuk/yesh_din_project/manuscript_v2/geospatial_files/turmus_ayya_2026_psscene_visual/composite.tif'
    ndvi_stack_path = '/Users/rmanzuk/Princeton Dropbox/Ryan Manzuk/yesh_din_project/manuscript_v2/geospatial_files/ndvi_stack_with_mask.nc'
    output_dir = 'plots'
    
    plot_study_area(planet_image_path, ndvi_stack_path, output_dir, 'study_area_rgb')
