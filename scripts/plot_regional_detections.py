#!/usr/bin/env python3
"""
Train SVM Classifier on NDVI Change Detection

Handles:
1. Computing summer NDVI anomalies with detrending and outlier removal
2. Computing change detection metrics (low/high windows)
3. Training SVM classifier on change features
4. Applying SVM to generate classification map
5. Plotting SVM classification map with accuracy overlay
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, Normalize
import geopandas as gpd
from rasterio.transform import Affine
from shapely.geometry import Point
from shapely.ops import transform as shapely_transform
from scipy import ndimage
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Add repo root to path for imports
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from wb_landsat_v2.utils.plotting import setup_pdf_style
from wb_landsat_v2.processing.analysis import ndvi_monthly_anomaly, detrend_ndvi_with_spline
from wb_landsat_v2.processing import remove_temporal_outliers


def geo_to_pixel(geometry, inv_transform):
    """Convert geometry coordinates from geographic to pixel space"""
    def transform_coords(x, y, z=None):
        px, py = inv_transform * (x, y)
        if z is None:
            return (px, py)
        return (px, py, z)
    return shapely_transform(transform_coords, geometry)


def load_training_data(shapefile_path, ds_crs, transform):
    """Load and process training plot outlines"""
    observations = gpd.read_file(shapefile_path)
    
    # Reproject if needed
    if str(observations.crs) != ds_crs:
        observations = observations.to_crs(ds_crs)
    
    # Explode MultiPolygons
    observations = observations.explode(index_parts=False).reset_index(drop=True)
    
    # Split into vineyards and other
    vineyards = observations[~observations['vineyard_t'].isna()].reset_index(drop=True)
    other = observations[observations['vineyard_t'].isna()].reset_index(drop=True)
    
    # Convert to pixel coordinates
    inv_transform = ~transform
    vineyards_pixel = vineyards.copy()
    vineyards_pixel['geometry'] = vineyards.geometry.apply(lambda g: geo_to_pixel(g, inv_transform))
    other_pixel = other.copy()
    other_pixel['geometry'] = other.geometry.apply(lambda g: geo_to_pixel(g, inv_transform))
    
    return vineyards_pixel, other_pixel


def create_masks(vineyard_outlines, other_outlines, ny, nx):
    """Create binary masks for vineyard and other training pixels"""
    vineyard_mask = np.zeros((ny, nx), dtype=bool)
    other_mask = np.zeros((ny, nx), dtype=bool)
    
    # Fill vineyard mask
    for _, row in vineyard_outlines.iterrows():
        geom = row.geometry
        minx, miny, maxx, maxy = geom.bounds
        x_min = max(0, int(np.floor(minx)))
        x_max = min(nx, int(np.ceil(maxx)) + 1)
        y_min = max(0, int(np.floor(miny)))
        y_max = min(ny, int(np.ceil(maxy)) + 1)
        
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                point = Point(x + 0.5, y + 0.5)
                if geom.contains(point):
                    vineyard_mask[y, x] = True
    
    # Fill other mask
    for _, row in other_outlines.iterrows():
        geom = row.geometry
        minx, miny, maxx, maxy = geom.bounds
        x_min = max(0, int(np.floor(minx)))
        x_max = min(nx, int(np.ceil(maxx)) + 1)
        y_min = max(0, int(np.floor(miny)))
        y_max = min(ny, int(np.ceil(maxy)) + 1)
        
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                point = Point(x + 0.5, y + 0.5)
                if geom.contains(point):
                    other_mask[y, x] = True
    
    return vineyard_mask, other_mask


def compute_summer_anomalies(ds, outlier_threshold=0.1, temporal_window=5):
    """Compute summer NDVI anomalies with outlier removal and yearly averaging"""
    print("\n" + "=" * 60)
    print("Computing NDVI Anomalies")
    print("=" * 60)
    
    # Store original CRS and transform attributes for later
    original_crs = ds.ndvi.attrs.get('crs')
    original_transform = ds.ndvi.attrs.get('transform')
    
    # Detrend NDVI
    print("\nDetrending NDVI with spline (s=0.5)...")
    ndvi_detrended = detrend_ndvi_with_spline(ds.ndvi, spline_s=0.5)
    ds_detrended = ds.copy()
    ds_detrended["ndvi"] = ndvi_detrended
    
    # Compute anomalies
    print("Computing pixel climatology anomalies...")
    anom_pixel = ndvi_monthly_anomaly(ds_detrended, mask_clouds=True, climatology_scope="pixel")
    
    # Filter to summer months (July + August)
    print("\nFiltering to summer months (July + August)...")
    time_index = pd.DatetimeIndex(anom_pixel.time.values)
    july_mask = time_index.month == 7
    august_mask = time_index.month == 8
    summer_mask = july_mask | august_mask
    anom_pixel_summer = anom_pixel.isel(time=summer_mask)
    print(f"  Summer observations: {len(anom_pixel_summer.time)}")
    
    # Remove temporal outliers
    print(f"\nRemoving temporal outliers (threshold={outlier_threshold}, window={temporal_window})...")
    anom_pixel_summer = remove_temporal_outliers(
        anom_pixel_summer,
        threshold=outlier_threshold,
        temporal_window=temporal_window
    )
    
    # Average by year
    print("Averaging summer observations by year...")
    anom_pixel_summer_yearly = anom_pixel_summer.groupby(anom_pixel_summer.time.dt.year).mean('time')
    years = anom_pixel_summer_yearly.year.values
    summer_timestamps = [pd.Timestamp(f'{year}-07-15') for year in years]
    anom_pixel_summer_yearly = anom_pixel_summer_yearly.rename({'year': 'time'})
    anom_pixel_summer_yearly = anom_pixel_summer_yearly.assign_coords(time=summer_timestamps)
    print(f"  Final time series length: {len(anom_pixel_summer_yearly.time)} years")
    
    # Add smoothed variables
    print("\nComputing smoothed moving averages (2-5 year windows)...")
    windows = [2, 3, 4, 5]
    smoothed_vars = {}
    for w in windows:
        rolled = anom_pixel_summer_yearly.rolling(time=w, min_periods=w).mean()
        smoothed_vars[f"ndvi_anomaly_summer_mean_{w}yr"] = rolled
    
    # Build dataset
    anom_pixel_summer_yearly_ds = xr.Dataset({
        "ndvi_anomaly_summer": anom_pixel_summer_yearly,
        **smoothed_vars,
    })
    
    # Preserve CRS and transform attributes
    anom_pixel_summer_yearly_ds.attrs['crs'] = original_crs
    anom_pixel_summer_yearly_ds.attrs['transform'] = original_transform
    
    print(f"✓ Anomaly computation complete")
    return anom_pixel_summer_yearly_ds


def compute_change_detection(ds):
    """Compute per-pixel net change for various window combinations"""
    print("\n" + "=" * 60)
    print("Computing Change Detection Metrics")
    print("=" * 60)
    
    series_3yr = ds["ndvi_anomaly_summer_mean_3yr"]
    ntime = series_3yr.sizes.get("time", 0)
    ny, nx = series_3yr.shape[1:]
    time_coords = ds.time.values
    time_years = pd.to_datetime(time_coords).year.values
    
    change_vars = {}
    
    print(f"\nProcessing {ny} x {nx} grid with {ntime} time steps...")
    print("Computing all window combinations (m=1-5, n=1-5)...\n")
    
    # Compute all combinations like in the notebook
    for m in range(1, 6):
        if m > ntime:
            continue
        
        print(f"Processing high window size m={m}...")
        
        for n in range(1, 6):
            if n > ntime:
                continue
            
            print(f"  - Computing low window size n={n}...")
        
            rolled_m = series_3yr.rolling(time=m, min_periods=m).mean()
            rolled_n = series_3yr.rolling(time=n, min_periods=n).mean()
            rolled_2yr = series_3yr.rolling(time=2, min_periods=2).mean()
        
            high_m_values = np.full((ny, nx), np.nan)
            low_n_values = np.full((ny, nx), np.nan)
            max_2yr_increase = np.full((ny, nx), np.nan)
            first_3yr_positive_run_start_idx = np.full((ny, nx), np.nan)
        
            for y in range(ny):
                for x in range(nx):
                    pixel_rolled_m = rolled_m.isel(y=y, x=x).values
                    pixel_rolled_n = rolled_n.isel(y=y, x=x).values
                    pixel_rolled_2yr = rolled_2yr.isel(y=y, x=x).values
                    pixel_series = series_3yr.isel(y=y, x=x).values
                    
                    if not np.all(np.isnan(pixel_rolled_m)):
                        max_idx = np.nanargmax(pixel_rolled_m)
                        high_m_values[y, x] = pixel_rolled_m[max_idx]
                        high_start_idx = max(0, max_idx - m + 1)
                        
                        valid_mask = np.arange(len(pixel_rolled_n)) < high_start_idx
                        if np.any(valid_mask) and not np.all(np.isnan(pixel_rolled_n)):
                            valid_rolled_n = pixel_rolled_n.copy()
                            valid_rolled_n[~valid_mask] = np.nan
                            
                            if np.any(~np.isnan(valid_rolled_n)):
                                min_idx = np.nanargmin(valid_rolled_n)
                                low_n_values[y, x] = pixel_rolled_n[min_idx]
                                low_end_idx = min_idx
                                
                                if high_start_idx > low_end_idx + 1:
                                    valid_increase_mask = (np.arange(len(pixel_rolled_2yr)) > low_end_idx) & \
                                                         (np.arange(len(pixel_rolled_2yr)) < high_start_idx + 1)
                                    if np.any(valid_increase_mask):
                                        valid_2yr = pixel_rolled_2yr.copy()
                                        valid_2yr[~valid_increase_mask] = np.nan
                                        if np.any(~np.isnan(valid_2yr)):
                                            max_increase_idx = np.nanargmax(valid_2yr)
                                            max_increase_val = valid_2yr[max_increase_idx]
                                            increase_start_idx = max(0, max_increase_idx - 1)
                                            increase_start_val = pixel_rolled_2yr[increase_start_idx]
                                            max_2yr_increase[y, x] = max_increase_val - increase_start_val
                                
                                if high_start_idx > low_end_idx + 2:
                                    for start_idx in range(low_end_idx + 1, high_start_idx - 1):
                                        if start_idx + 2 < len(pixel_series):
                                            window = pixel_series[start_idx:start_idx + 3]
                                            if np.all(np.isfinite(window)) and np.all(window > 0):
                                                first_3yr_positive_run_start_idx[y, x] = start_idx
                                                break
            
            # Fill NaN with 0
            high_m_values = np.nan_to_num(high_m_values, nan=0.0)
            low_n_values = np.nan_to_num(low_n_values, nan=0.0)
            max_2yr_increase = np.nan_to_num(max_2yr_increase, nan=0.0)
            
            net_change = high_m_values - low_n_values
            
            # Create DataArrays
            net_change_da = xr.DataArray(net_change, dims=['y', 'x'], coords={'y': series_3yr.y, 'x': series_3yr.x})
            max_2yr_increase_da = xr.DataArray(max_2yr_increase, dims=['y', 'x'], coords={'y': series_3yr.y, 'x': series_3yr.x})
            first_3yr_positive_run_start_idx_da = xr.DataArray(first_3yr_positive_run_start_idx, dims=['y', 'x'], 
                                                                coords={'y': series_3yr.y, 'x': series_3yr.x})
            
            name = f"ndvi_anomaly_summer_mean3yr_change_low{n}_high{m}"
            change_vars[name] = net_change_da
            change_vars[f"{name}_max_2yr_increase"] = max_2yr_increase_da
            change_vars[f"{name}_first_3yr_positive_run_start_idx"] = first_3yr_positive_run_start_idx_da
            
            print(f"    -> {name}: {np.isfinite(net_change).sum()} valid pixels")
    
    # Merge change variables into dataset
    ds_with_change = ds.copy()
    for var_name, var_data in change_vars.items():
        ds_with_change[var_name] = var_data
    
    print(f"\n✓ Change detection complete")
    return ds_with_change


def train_svm_classifier(ds, vineyard_mask, other_mask, 
                        false_positive_penalty=3.0, decision_threshold=0.0, test_size=0.2, random_state=42):
    """Train SVM classifier on change detection features with train/test split"""
    print("\n" + "=" * 60)
    print("Training SVM Classifier")
    print("=" * 60)
    
    # Identify change variables
    all_vars = list(ds.data_vars)
    change_vars = [v for v in all_vars if v.startswith("ndvi_anomaly_summer_mean3yr_change_low") 
                   and not v.endswith("_max_2yr_increase") and "_idx" not in v]
    change_vars = sorted(change_vars)
    
    print(f"\nUsing {len(change_vars)} feature pairs:")
    for v in change_vars:
        print(f"  - {v}")
    
    # Build feature matrix
    vineyard_features = []
    other_features = []
    feature_names = []
    
    for change_var in change_vars:
        increase_var = f"{change_var}_max_2yr_increase"
        if increase_var not in ds.data_vars:
            continue
        
        change_data = ds[change_var].values
        increase_data = ds[increase_var].values
        
        vineyard_change = change_data[vineyard_mask]
        vineyard_increase = increase_data[vineyard_mask]
        other_change = change_data[other_mask]
        other_increase = increase_data[other_mask]
        
        vineyard_features.extend([vineyard_change, vineyard_increase])
        other_features.extend([other_change, other_increase])
        feature_names.extend([
            f"{change_var.replace('ndvi_anomaly_summer_mean3yr_change_', '')}_change",
            f"{change_var.replace('ndvi_anomaly_summer_mean3yr_change_', '')}_increase"
        ])
    
    vineyard_array = np.column_stack(vineyard_features)
    other_array = np.column_stack(other_features)
    
    vineyard_valid = ~np.any(np.isnan(vineyard_array), axis=1)
    other_valid = ~np.any(np.isnan(other_array), axis=1)
    
    X_vineyard = vineyard_array[vineyard_valid]
    X_other = other_array[other_valid]
    
    print(f"\nTotal samples (after removing NaN):")
    print(f"  Vineyards: {len(X_vineyard)}")
    print(f"  Other: {len(X_other)}")
    
    # Prepare training data
    X = np.vstack([X_vineyard, X_other])
    y = np.hstack([np.ones(len(X_vineyard)), np.zeros(len(X_other))])
    
    # Train/test split (stratified by class)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"\nTrain/Test Split ({(1-test_size)*100:.0f}% / {test_size*100:.0f}%):")
    print(f"  Training samples: {len(X_train)} (vineyard: {(y_train==1).sum()}, other: {(y_train==0).sum()})")
    print(f"  Test samples: {len(X_test)} (vineyard: {(y_test==1).sum()}, other: {(y_test==0).sum()})")
    
    # Standardize features on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train SVM with class weights
    class_weights = {0: false_positive_penalty, 1: 1.0}
    print(f"\nTraining SVM (false positive penalty: {false_positive_penalty}x)...")
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight=class_weights)
    svm.fit(X_train_scaled, y_train)
    
    # Evaluate on both training and test sets
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    
    for set_name, X_scaled, y_true in [("Training", X_train_scaled, y_train), ("Test", X_test_scaled, y_test)]:
        y_pred = svm.predict(X_scaled)
        
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        print(f"\n{set_name} Set:")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  Confusion Matrix:")
        print(f"    TP (True Positive):   {tp}")
        print(f"    FN (False Negative):  {fn}")
        print(f"    TN (True Negative):   {tn}")
        print(f"    FP (False Positive):  {fp}")
    
    print("\n✓ SVM training complete")
    return svm, scaler, feature_names, change_vars


def apply_svm_classification(ds, svm, scaler, change_vars, decision_threshold=0.0, 
                             min_island_size=7):
    """Apply SVM to all pixels and create classification map"""
    print("\n" + "=" * 60)
    print("Applying SVM Classification")
    print("=" * 60)
    
    ny, nx = ds.dims['y'], ds.dims['x']
    n_pixels = ny * nx
    
    # Build feature matrix for all pixels
    all_features = []
    for change_var_name in change_vars:
        increase_var_name = f"{change_var_name}_max_2yr_increase"
        if increase_var_name not in ds.data_vars:
            continue
        change_data = ds[change_var_name].values
        increase_data = ds[increase_var_name].values
        all_features.extend([change_data.ravel(), increase_data.ravel()])
    
    X_all = np.column_stack(all_features)
    valid_mask = ~np.any(np.isnan(X_all), axis=1)
    
    print(f"\nClassifying {valid_mask.sum():,} valid pixels (of {n_pixels:,})...")
    
    # Scale and predict
    X_all_scaled = np.full_like(X_all, np.nan)
    X_all_scaled[valid_mask] = scaler.transform(X_all[valid_mask])
    
    decision_values_all = np.full(n_pixels, -np.inf)
    decision_values_all[valid_mask] = svm.decision_function(X_all_scaled[valid_mask])
    y_pred_all = (decision_values_all > decision_threshold).astype(float)
    
    classified_map = y_pred_all.reshape(ny, nx)
    
    # Remove small vineyard islands
    print(f"Removing small vineyard islands (< {min_island_size} pixels)...")
    vineyard_binary = (classified_map == 1).astype(int)
    labeled_array, num_features = ndimage.label(vineyard_binary)
    component_sizes = np.bincount(labeled_array.ravel())
    small_islands = component_sizes < min_island_size
    
    n_removed_pixels = 0
    for label_id in range(1, len(small_islands)):
        if small_islands[label_id]:
            classified_map[labeled_array == label_id] = 0
            n_removed_pixels += component_sizes[label_id]
    
    n_vineyard = (classified_map == 1).sum()
    print(f"  Removed {n_removed_pixels} pixels from small islands")
    print(f"\n✓ Classification complete: {n_vineyard:,} vineyard pixels detected")
    
    return classified_map


def plot_svm_classification(classified_map, vineyard_mask, other_mask, 
                            vineyard_outlines, other_outlines, ds, output_path):
    """Plot SVM classification map with accuracy overlay"""
    print("Plotting SVM classification map...")
    setup_pdf_style()
    
    # Create accuracy map
    ny, nx = classified_map.shape
    accuracy_map = np.zeros((ny, nx))
    
    # Fill classifications
    non_training_mask = ~(vineyard_mask | other_mask)
    accuracy_map[(classified_map == 1) & non_training_mask] = 1  # Vineyard, not training
    accuracy_map[(classified_map == 0) & non_training_mask] = 2  # Other, not training
    accuracy_map[(classified_map == 1) & vineyard_mask] = 3  # True positive
    accuracy_map[(classified_map == 0) & vineyard_mask] = 4  # False negative
    accuracy_map[(classified_map == 0) & other_mask] = 5     # True negative
    accuracy_map[(classified_map == 1) & other_mask] = 6     # False positive
    
    # Count pixels
    n_tp = ((classified_map == 1) & vineyard_mask).sum()
    n_fn = ((classified_map == 0) & vineyard_mask).sum()
    n_tn = ((classified_map == 0) & other_mask).sum()
    n_fp = ((classified_map == 1) & other_mask).sum()
    
    print(f"  TP: {n_tp}, FN: {n_fn}, TN: {n_tn}, FP: {n_fp}")
    print(f"  Accuracy map unique values: {np.unique(accuracy_map)}")
    
    # Create plot
    fig, ax = plt.subplots(figsize=(14, 10))
    
    colors = ['white', 'lightgreen', 'plum', 'darkgreen', 'red', 'purple', 'orange']
    cmap = ListedColormap(colors)
    norm = Normalize(vmin=0, vmax=6)
    
    # Use imshow with colormap and norm for better PDF rendering
    im = ax.imshow(accuracy_map, cmap=cmap, norm=norm, origin='upper', aspect='auto', interpolation='nearest', rasterized=True)
    ax.set_xlabel('Pixel X', fontsize=12)
    ax.set_ylabel('Pixel Y', fontsize=12)
    ax.set_title(f'SVM Classification Map with Training Set Accuracy', 
                 fontsize=14, fontweight='bold')
    
    # Overlay outlines
    for _, row in vineyard_outlines.iterrows():
        geom = row.geometry
        xs, ys = geom.exterior.xy
        ax.plot(xs, ys, color='blue', linewidth=1.0, alpha=0.8)
    
    for _, row in other_outlines.iterrows():
        geom = row.geometry
        xs, ys = geom.exterior.xy
        ax.plot(xs, ys, color='cyan', linewidth=1.0, alpha=0.8)
    
    # Legend
    legend_elements = [
        Line2D([0], [0], marker='s', color='w', markerfacecolor='lightgreen', markersize=10, 
               label='Vineyard (non-training)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='plum', markersize=10, 
               label='Other (non-training)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='darkgreen', markersize=10, 
               label=f'True Positive (n={n_tp})'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='red', markersize=10, 
               label=f'False Negative (n={n_fn})'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='purple', markersize=10, 
               label=f'True Negative (n={n_tn})'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='orange', markersize=10, 
               label=f'False Positive (n={n_fp})'),
        Line2D([0], [0], color='blue', linewidth=1.5, label='Vineyard training outlines'),
        Line2D([0], [0], color='cyan', linewidth=1.5, label='Other training outlines')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9, framealpha=0.9)
    
    plt.tight_layout()
    
    # Save using proper PDF utilities with rasterization settings
    output_path = Path(output_path)
    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format='pdf', bbox_inches='tight', pad_inches=0.1, dpi=300)
    print(f"  Saved: {output_path}")
    plt.close()
    
    # Also save as PNG backup (map only, no axes)
    png_path = output_path.with_suffix('.png')
    plt.figure(figsize=(accuracy_map.shape[1]/100, accuracy_map.shape[0]/100), dpi=100)
    ax_png = plt.gca()
    ax_png.imshow(accuracy_map, cmap=cmap, norm=norm, origin='upper', aspect='auto', interpolation='nearest')
    ax_png.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(png_path, format='png', bbox_inches='tight', pad_inches=0)
    print(f"  Saved backup PNG: {png_path}")
    plt.close()


def plot_vineyard_year_map(ds, output_path):
    """Plot vineyard detections colored by first 3yr positive run year (pixel coordinates only)"""
    print("Plotting vineyard detection year map...")
    
    # Get data
    start_idx_var = "ndvi_anomaly_summer_mean3yr_change_low3_high3_first_3yr_positive_run_start_idx"
    start_idx_data = ds[start_idx_var].values
    
    time_coords = ds.time.values
    time_years = pd.to_datetime(time_coords).year.values
    
    # Create year map
    vineyard_year_map = np.full_like(start_idx_data, np.nan)
    
    ny, nx = start_idx_data.shape
    for y in range(ny):
        for x in range(nx):
            idx = start_idx_data[y, x]
            if np.isfinite(idx):
                idx = int(idx)
                if 0 <= idx < len(time_years):
                    detected_year = time_years[idx]
                    vineyard_year_map[y, x] = detected_year
    
    # Create plot
    fig, ax = plt.subplots(figsize=(14, 10))
    
    im = ax.imshow(vineyard_year_map, cmap='viridis', origin='upper', aspect='auto', vmin=2000)
    cbar = fig.colorbar(im, ax=ax, label='First 3yr Positive Run Year')
    
    ax.set_xlabel('Pixel X', fontsize=12)
    ax.set_ylabel('Pixel Y', fontsize=12)
    ax.set_title(f'Vineyard Detections Colored by First 3-Year Positive Run Year\n(n={np.isfinite(vineyard_year_map).sum()} vineyard pixels)', 
                 fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Train SVM classifier on NDVI change detection metrics"
    )
    parser.add_argument(
        "--nc-path",
        required=True,
        help="Path to the NDVI stack NetCDF file"
    )
    parser.add_argument(
        "--shapefile",
        required=True,
        help="Path to the training observations shapefile"
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to save output files"
    )
    parser.add_argument(
        "--output-nc",
        help="Optional: path to save the processed dataset with change detection variables"
    )
    parser.add_argument(
        "--outlier-threshold",
        type=float,
        default=0.1,
        help="NDVI anomaly deviation threshold for outlier removal (default: 0.1)"
    )
    parser.add_argument(
        "--temporal-window",
        type=int,
        default=5,
        help="Window size for temporal outlier detection (default: 5)"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("SVM Classifier Training Pipeline")
    print("=" * 60)
    
    # Setup plotting style
    setup_pdf_style()
    
    # Load dataset
    print(f"\nLoading dataset: {args.nc_path}")
    ds = xr.open_dataset(args.nc_path, engine="h5netcdf")
    print(f"  Dataset shape: {ds.dims}")
    
    # Get CRS and transform
    ds_crs = ds.ndvi.attrs.get('crs')
    transform_array = ds.ndvi.attrs['transform']
    transform = Affine(*transform_array[:6])
    
    # Load training data
    print(f"\nLoading training plots: {args.shapefile}")
    vineyard_outlines, other_outlines = load_training_data(args.shapefile, ds_crs, transform)
    print(f"  Vineyard plots: {len(vineyard_outlines)}")
    print(f"  Other plots: {len(other_outlines)}")
    
    # Create masks
    print("\nCreating pixel masks...")
    ny = ds.dims['y']
    nx = ds.dims['x']
    vineyard_mask, other_mask = create_masks(vineyard_outlines, other_outlines, ny, nx)
    print(f"  Vineyard pixels: {vineyard_mask.sum()}")
    print(f"  Other pixels: {other_mask.sum()}")
    
    # === RUN FULL PIPELINE ===
    
    # 1. Compute summer anomalies
    ds_anomalies = compute_summer_anomalies(ds, args.outlier_threshold, args.temporal_window)
    
    # 2. Compute change detection metrics
    ds_with_change = compute_change_detection(ds_anomalies)
    
    # 3. Train SVM classifier
    svm, scaler, feature_names, change_vars = train_svm_classifier(
        ds_with_change, vineyard_mask, other_mask
    )
    
    # 4. Apply classification
    classified_map = apply_svm_classification(
        ds_with_change, svm, scaler, change_vars
    )
    
    # 5. Plot SVM classification
    plot_svm_classification(
        classified_map, vineyard_mask, other_mask,
        vineyard_outlines, other_outlines, ds_with_change,
        output_dir / "svm_classification_map.pdf"
    )
    
    # 6. Plot vineyard detection year map
    plot_vineyard_year_map(
        ds_with_change,
        output_dir / "vineyard_detection_year_map.pdf"
    )
    
    # Optionally save dataset with change detection variables
    if args.output_nc:
        print(f"\nSaving processed dataset to: {args.output_nc}")
        ds_with_change.to_netcdf(args.output_nc, engine="h5netcdf")
        print("✓ Dataset saved")
    
    print("\n" + "=" * 60)
    print("SVM Training Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
