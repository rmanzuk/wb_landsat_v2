"""
Plot sensor harmonization: before/after histograms for LT05 and LC08 with similarity metric.

This script loads the NDVI stack, applies harmonization to convert LC08 (OLI) values
to LT05 (ETM+) equivalent, and visualizes the distribution shift with a similarity metric.
"""

import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from scipy.spatial.distance import jensenshannon
import sys
from pathlib import Path

# Add repo root to path for imports
def add_repo_root(marker: str = "wb_landsat_v2", max_levels: int = 10):
    p = Path(__file__).parent.resolve()
    for _ in range(max_levels):
        if (p / marker).exists() or (p.parent / marker).exists():
            candidate = p if (p / marker).exists() else p.parent
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return candidate
        p = p.parent
    raise RuntimeError(f"Could not find {marker} in parent directories")

repo_root = add_repo_root()

from wb_landsat_v2.processing import harmonize_landsat_ndvi
from wb_landsat_v2.utils.plotting import setup_pdf_style, save_figure_pdf

# Configure plotting style for publication-quality PDFs
setup_pdf_style()

# ============================================================================
# Configuration
# ============================================================================
# Path to NDVI stack NetCDF file
nc_path = '/Users/rmanzuk/Princeton Dropbox/Ryan Manzuk/yesh_din_project/manuscript_v2/geospatial_files/ndvi_stack_with_mask.nc'

# Sensors to compare: LT05 (ETM+) and LC08 (OLI)
SENSORS = ['LT05', 'LC08']

# Output plot directory and filename
output_dir = repo_root / 'plots'
output_filename = 'sensor_harmonization'

# ============================================================================
# Load and Process Data
# ============================================================================
print(f"Loading NDVI stack from {nc_path}...")
ds = xr.open_dataset(nc_path, engine="h5netcdf")

print("Applying harmonization...")
ds_harmonized = harmonize_landsat_ndvi(ds, inplace=False)

# ============================================================================
# Extract Data by Sensor
# ============================================================================
def extract_sensor_ndvi(dataset, sensor):
    """Extract flattened NDVI values for a given sensor, removing NaNs."""
    sensor_mask = dataset["sensor"] == sensor
    ndvi_data = dataset["ndvi"].values[sensor_mask]
    return ndvi_data[~np.isnan(ndvi_data)]

data_before = {sensor: extract_sensor_ndvi(ds, sensor) for sensor in SENSORS}
data_after = {sensor: extract_sensor_ndvi(ds_harmonized, sensor) for sensor in SENSORS}

# ============================================================================
# Calculate Similarity Metrics
# ============================================================================
def compute_histogram_distance(data1, data2, bins=50):
    """
    Compute Jensen-Shannon distance between two distributions.
    Returns distance (0=identical, 1=completely different) and similarity (0-1).
    """
    # Create normalized histograms
    hist1, bin_edges = np.histogram(data1, bins=bins, range=(0, 1), density=True)
    hist2, _ = np.histogram(data2, bins=bin_edges, density=True)
    
    # Normalize to probabilities
    hist1 = hist1 / np.sum(hist1)
    hist2 = hist2 / np.sum(hist2)
    
    # Compute Jensen-Shannon distance
    js_distance = jensenshannon(hist1, hist2)
    similarity = 1 - js_distance  # Convert to similarity (0-1)
    
    return js_distance, similarity

# Get sensor data
lt05_before = data_before['LT05']
lt05_after = data_after['LT05']
lc08_before = data_before['LC08']
lc08_after = data_after['LC08']

# Calculate similarity between LT05 and LC08 before harmonization
distance_before, similarity_before = compute_histogram_distance(lt05_before, lc08_before)

# Calculate similarity between LT05 and LC08 after harmonization
distance_after, similarity_after = compute_histogram_distance(lt05_after, lc08_after)

print(f"\nBefore harmonization (LT05 vs LC08):")
print(f"  Jensen-Shannon distance: {distance_before:.4f}")
print(f"  Similarity metric: {similarity_before:.4f}")
print(f"  N LT05: {len(lt05_before)}, N LC08: {len(lc08_before)}")

print(f"\nAfter harmonization (LT05 vs LC08):")
print(f"  Jensen-Shannon distance: {distance_after:.4f}")
print(f"  Similarity metric: {similarity_after:.4f}")
print(f"  N LT05: {len(lt05_after)}, N LC08: {len(lc08_after)}")

print(f"\nImprovement:")
print(f"  Distance reduction: {distance_before - distance_after:.4f}")
print(f"  Similarity gain: {similarity_after - similarity_before:.4f}")

# ============================================================================
# Create Comparison Plots
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Define colors
color_lt05 = '#1f77b4'
color_lc08 = '#ff7f0e'

# Common histogram parameters
hist_kwargs = {'bins': 50, 'range': (0, 1), 'alpha': 0.6, 'edgecolor': 'black', 'linewidth': 0.5}

# ---- Left plot: Before harmonization ----
ax = axes[0]
ax.hist(lt05_before, color=color_lt05, label='LT05 (ETM+)', **hist_kwargs)
ax.hist(lc08_before, color=color_lc08, label='LC08 (OLI)', **hist_kwargs)
ax.set_xlabel('NDVI', fontsize=12)
ax.set_ylabel('Frequency (density)', fontsize=12)
ax.set_title('Before Harmonization', fontsize=13, fontweight='bold')
ax.legend(fontsize=11, loc='upper right')
ax.grid(True, alpha=0.3)

# Add similarity metric
metric_text = f'JS distance: {distance_before:.4f}\nSimilarity: {similarity_before:.4f}'
ax.text(0.02, 0.97, metric_text, transform=ax.transAxes, fontsize=11, 
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# ---- Right plot: After harmonization ----
ax = axes[1]
ax.hist(lt05_after, color=color_lt05, label='LT05 (ETM+)', **hist_kwargs)
ax.hist(lc08_after, color=color_lc08, label='LC08 (OLI→ETM+)', **hist_kwargs)
ax.set_xlabel('NDVI', fontsize=12)
ax.set_ylabel('Frequency (density)', fontsize=12)
ax.set_title('After Harmonization', fontsize=13, fontweight='bold')
ax.legend(fontsize=11, loc='upper right')
ax.grid(True, alpha=0.3)

# Add similarity metric with improvement highlighted
metric_text = f'JS distance: {distance_after:.4f}\nSimilarity: {similarity_after:.4f}\nΔ similarity: +{similarity_after - similarity_before:.4f}'
ax.text(0.02, 0.97, metric_text, transform=ax.transAxes, fontsize=11, 
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

plt.suptitle('Landsat Sensor Harmonization: LT05 vs LC08', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()

# Save figure using utility function
save_figure_pdf(fig, output_dir, output_filename, bbox_inches='tight', pad_inches=0.1)
print("Done!")
plt.show()
