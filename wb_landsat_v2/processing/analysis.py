from pathlib import Path
from typing import Optional, Union

import numpy as np
import xarray as xr


def _cmask_bool(cm: xr.DataArray, cloud_values: tuple[int, ...]) -> xr.DataArray:
    """Return boolean mask where True means 'mask this pixel'.

    Treats both explicit cloud/nodata codes and NaNs (from _FillValue decoding) as masked.
    """
    is_nan = xr.apply_ufunc(np.isnan, cm)
    is_code = xr.apply_ufunc(np.isin, cm, np.array(cloud_values, dtype=cm.dtype))
    return xr.where(is_nan, True, is_code)


def _ensure_dataset(ds_or_path: Union[str, Path, xr.Dataset]) -> xr.Dataset:
    if isinstance(ds_or_path, (str, Path)):
        return xr.open_dataset(ds_or_path, engine="h5netcdf")
    return ds_or_path


def monthly_ndvi_mean(
    ds_or_path: Union[str, Path, xr.Dataset],
    mask_clouds: bool = True,
    cloud_values: tuple[int, ...] = (1, 255),
) -> xr.DataArray:
    """Compute per-pixel monthly average NDVI (month-year) as a time series.

    - If `mask_clouds` and `cloud_mask` exists, NDVI pixels where cloud_mask is in
      `cloud_values` are set to NaN before averaging.
    - Uses calendar months via resample('MS') for stable month-end timestamps.

    Returns an xarray.DataArray named 'ndvi' with dims (time, y, x).
    """
    ds = _ensure_dataset(ds_or_path)
    ndvi = ds["ndvi"]
    # Mask anomalous NDVI outside [-1, 1]
    ndvi = ndvi.where((ndvi >= -1.0) & (ndvi <= 1.0))
    if mask_clouds and "cloud_mask" in ds:
        cm = ds["cloud_mask"]
        # mask where cloud_mask is in codes OR is NaN (decoded _FillValue)
        mask = _cmask_bool(cm, cloud_values)
        ndvi = ndvi.where(~mask)

    # Monthly means per month-year
    monthly = ndvi.resample(time="MS").mean(skipna=True)
    monthly.name = "ndvi"
    return monthly


def remove_temporal_outliers(
    data: xr.DataArray,
    threshold: float = 0.1,
    temporal_window: int = 3,
) -> xr.DataArray:
    """Remove outliers from time series data based on rolling median deviation.
    
    For each pixel, flags values that deviate more than `threshold` from the 
    rolling median (computed over `temporal_window` consecutive time steps).
    Flagged values are set to NaN.
    
    Parameters
    ----------
    data : xr.DataArray
        Input data with time dimension first. Shape (time, y, x) or (time, ...).
    threshold : float, default=0.1
        Maximum absolute deviation from rolling median (in data units).
        For NDVI anomalies, typically 0.1-0.3.
    temporal_window : int, default=3
        Window size for rolling median (must be odd). Typical values: 3, 5.
    
    Returns
    -------
    xr.DataArray
        Data with outliers replaced by NaN.
    """
    import pandas as pd
    
    # Get shape and create copy
    data_values = data.values.copy()
    n_time = data_values.shape[0]
    
    if temporal_window > n_time:
        raise ValueError(f"temporal_window ({temporal_window}) cannot exceed time dimension ({n_time})")
    
    # Flatten spatial dimensions for iteration
    spatial_shape = data_values.shape[1:]
    data_flat = data_values.reshape(n_time, -1)  # (time, n_pixels)
    
    # Process each pixel
    for pix_idx in range(data_flat.shape[1]):
        ts = data_flat[:, pix_idx]
        valid_mask = np.isfinite(ts)
        
        if valid_mask.sum() < temporal_window:
            continue
        
        # Compute rolling median
        ts_series = pd.Series(ts)
        rolling_median = ts_series.rolling(
            window=temporal_window, center=True, min_periods=1
        ).median()
        
        # Compute deviation from rolling median
        deviation = np.abs(ts - rolling_median.values)
        
        # Flag outliers: values deviating > threshold from rolling median
        outlier_mask = (deviation > threshold) & valid_mask
        data_flat[outlier_mask, pix_idx] = np.nan
    
    # Reshape back to original spatial dimensions
    data_values = data_flat.reshape(data_values.shape)
    
    # Return as xarray with original coordinates
    return data.copy(data=data_values)


def monthly_ndvi_climatology(
    ds_or_path: Union[str, Path, xr.Dataset],
    mask_clouds: bool = True,
    cloud_values: tuple[int, ...] = (1, 255),
) -> xr.DataArray:
    """Compute per-pixel monthly NDVI climatology across all years.

    Returns an xarray.DataArray with dims (month, y, x) where month=1..12.
    """
    ds = _ensure_dataset(ds_or_path)
    ndvi = ds["ndvi"]
    # Mask anomalous NDVI outside [-1, 1]
    ndvi = ndvi.where((ndvi >= -1.0) & (ndvi <= 1.0))
    if mask_clouds and "cloud_mask" in ds:
        cm = ds["cloud_mask"]
        mask = _cmask_bool(cm, cloud_values)
        ndvi = ndvi.where(~mask)

    clim = ndvi.groupby("time.month").mean("time", skipna=True)
    clim = clim.rename({"month": "month"})
    clim.name = "ndvi"
    return clim


def ndvi_monthly_anomaly(
    ds_or_path: Union[str, Path, xr.Dataset],
    mask_clouds: bool = True,
    cloud_values: tuple[int, ...] = (1, 255),
    climatology_scope: str = "pixel",
) -> xr.DataArray:
    """Compute NDVI monthly anomaly for each observation.

    Definition: NDVI(time, y, x) minus monthly climatology for the corresponding calendar month.

    - `climatology_scope`: "pixel" uses per-pixel climatology (month, y, x);
      "domain" uses domain-mean climatology (month,) broadcast across y,x.
    - NDVI values outside [-1, 1] are masked to NaN prior to computation.
    - If `mask_clouds` and `cloud_mask` exists, pixels where cloud_mask is in `cloud_values`
      (default: 1=cloud, 255=nodata) or NaN are masked to NaN.

    Returns DataArray 'ndvi_anomaly' with dims (time, y, x).
    """
    ds = _ensure_dataset(ds_or_path)
    ndvi = ds["ndvi"]
    # Mask anomalous NDVI outside [-1, 1]
    ndvi = ndvi.where((ndvi >= -1.0) & (ndvi <= 1.0))
    if mask_clouds and "cloud_mask" in ds:
        cm = ds["cloud_mask"]
        mask = _cmask_bool(cm, cloud_values)
        ndvi = ndvi.where(~mask)

    # Monthly climatology computed on the masked NDVI
    if climatology_scope not in {"pixel", "domain"}:
        raise ValueError("climatology_scope must be 'pixel' or 'domain'")

    if climatology_scope == "pixel":
        clim = ndvi.groupby("time.month").mean("time", skipna=True)
        anomaly = ndvi.groupby("time.month") - clim
    else:
        # Domain-mean climatology: scalar per month, broadcast over y,x
        clim_dom = ndvi.groupby("time.month").mean(dim=("time", "y", "x"), skipna=True)
        anomaly = ndvi.groupby("time.month") - clim_dom

    anomaly.name = "ndvi_anomaly"
    anomaly.attrs.update({
        "long_name": "NDVI monthly anomaly",
        "description": "NDVI minus monthly climatology (per calendar month)",
        "units": "1",
        "masking": f"ndvi outside [-1,1] masked; cloud mask values {cloud_values} masked",
        "climatology_scope": climatology_scope,
    })
    return anomaly


def harmonize_landsat_ndvi(
    ds_or_path: Union[str, Path, xr.Dataset],
    target: str = "ETM+",
    oli_sensors: tuple[str, ...] = ("LC08", "LC09"),
    inplace: bool = False,
) -> xr.Dataset:
    """Harmonize NDVI values across Landsat sensors.

    Converts OLI sensor NDVI values (LC08, LC09) to ETM+ equivalent using
    the regression equation from Roy et al. (2016):
        OLI = 0.0235 + 0.9723 * ETM+
    
    Inverted to convert OLI to ETM+ equivalent:
        ETM+ = (OLI - 0.0235) / 0.9723

    Parameters
    ----------
    ds_or_path : Union[str, Path, xr.Dataset]
        Path to NetCDF file or xarray.Dataset with 'ndvi' and 'sensor' variables.
    target : str, default="ETM+"
        Target sensor standard. Currently only "ETM+" is supported.
    oli_sensors : tuple[str, ...], default=("LC08", "LC09")
        Sensor names to apply OLI→ETM+ conversion.
    inplace : bool, default=False
        If True, modify the Dataset in place. If False (default), return a copy.

    Returns
    -------
    xr.Dataset
        Dataset with harmonized NDVI values. Adds 'harmonized' attribute to ndvi variable.

    References
    ----------
    Roy, D.P., et al. (2016). "Characterization of Landsat-7 to Landsat-8 reflective 
    wavelength and normalized difference vegetation index continuity." 
    Remote Sensing of Environment, 185, 57-70.
    """
    ds = _ensure_dataset(ds_or_path)
    if not inplace:
        ds = ds.copy(deep=True)

    if "sensor" not in ds:
        raise ValueError("Dataset must have 'sensor' coordinate for harmonization")
    if "ndvi" not in ds:
        raise ValueError("Dataset must have 'ndvi' variable for harmonization")

    if target != "ETM+":
        raise NotImplementedError("Currently only target='ETM+' is supported")

    ndvi = ds["ndvi"]
    sensor = ds["sensor"]

    # Identify OLI observations
    oli_mask = xr.apply_ufunc(
        np.isin,
        sensor,
        np.array(oli_sensors, dtype=sensor.dtype),
        dask="parallelized",
        output_dtypes=[bool],
    )

    # Apply inverse transformation: ETM+ = (OLI - 0.0235) / 0.9723
    # Only where oli_mask is True
    ndvi_harmonized = xr.where(
        oli_mask,
        (ndvi - 0.0235) / 0.9723,
        ndvi,
    )

    ds["ndvi"] = ndvi_harmonized
    ds["ndvi"].attrs.update({
        "harmonized": "OLI sensors (LC08, LC09) converted to ETM+ equivalent",
        "harmonization_method": "Roy et al. (2016): ETM+ = (OLI - 0.0235) / 0.9723",
    })

    return ds


def detrend_ndvi_with_spline(ndvi_da: xr.DataArray, spline_s: float = 0.5) -> xr.DataArray:
    """Detrend NDVI by subtracting annual spline values (shifted so min=0).

    - Fits a smoothing spline to annual mean NDVI across the study area.
    - Shifts spline so its minimum is 0.
    - Subtracts the annual spline value from each observation by year.
    """
    import pandas as pd
    from scipy.interpolate import UnivariateSpline

    mean_ts = ndvi_da.mean(dim=("y", "x"), skipna=True)
    yearly = mean_ts.groupby(mean_ts.time.dt.year).mean("time")

    years = yearly.year.values.astype(float)
    values = yearly.values
    valid_mask = ~pd.isna(values)

    spline = UnivariateSpline(years[valid_mask], values[valid_mask], s=spline_s)
    spline_vals = spline(years)
    spline_vals = spline_vals - np.nanmin(spline_vals)

    # Map each time observation to its year’s spline value
    time_years = pd.to_datetime(ndvi_da.time.values).year.astype(float)
    year_to_spline = dict(zip(years, spline_vals))
    detrend_vals = np.array([year_to_spline.get(y, np.nan) for y in time_years])

    detrend_da = xr.DataArray(
        detrend_vals,
        dims=["time"],
        coords={"time": ndvi_da.time},
        name="ndvi_detrend",
    )

    return ndvi_da - detrend_da
