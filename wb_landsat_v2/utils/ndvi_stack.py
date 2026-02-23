"""Utilities for working with NDVI stack datasets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = Any


def get_ndvi_geographic_extent(ds: xr.Dataset) -> tuple[float, float, float, float, float, float, float, float]:
    """Extract geographic extent from NDVI dataset using transform attribute.
    
    Parses the affine transform stored in the 'ndvi' variable's attributes to
    calculate the geographic extent and center coordinates of the raster.
    
    Parameters
    ----------
    ds : xr.Dataset
        NDVI dataset with 'ndvi' variable containing 'transform' attribute.
        
    Returns
    -------
    tuple[float, float, float, float, float, float, float, float]
        (x_min, x_max, y_min, y_max, x_center, y_center, pixel_width, pixel_height) 
        in geographic coordinates. pixel_width and pixel_height give the resolution.
        
    Raises
    ------
    ValueError
        If the transform attribute cannot be extracted from the dataset.
        
    Examples
    --------
    >>> import xarray as xr
    >>> ds = xr.open_dataset('ndvi_stack.nc')
    >>> x_min, x_max, y_min, y_max, x_center, y_center, pw, ph = get_ndvi_geographic_extent(ds)
    >>> print(f"Center: ({x_center:.2f}, {y_center:.2f}), Resolution: {pw}m x {abs(ph)}m")
    """
    transform = None
    ndvi_var = ds['ndvi']
    transform_attr = ndvi_var.attrs.get('transform')
    
    if transform_attr is not None:
        # Handle numpy array format: [pixel_width, 0, x_origin, 0, -pixel_height, y_origin, 0, 0, 1]
        if hasattr(transform_attr, '__iter__') and not isinstance(transform_attr, str):
            # Numpy array or list format
            arr = np.asarray(transform_attr).flatten()
            if len(arr) == 9:
                # Affine matrix format [a, b, c, d, e, f, g, h, i]
                # Standard: [pixel_width, 0, x_origin, 0, -pixel_height, y_origin, ...]
                pixel_width = float(arr[0])
                x_origin = float(arr[2])
                pixel_height = float(arr[4])
                y_origin = float(arr[5])
                transform = (x_origin, pixel_width, 0, y_origin, 0, pixel_height)
            elif len(arr) == 6:
                # Already in rasterio format
                transform = tuple(float(x) for x in arr)
        else:
            # String format - parse as space-separated values
            parts = [float(x) for x in str(transform_attr).split()]
            if len(parts) == 9:
                pixel_width = float(parts[0])
                x_origin = float(parts[2])
                pixel_height = float(parts[4])
                y_origin = float(parts[5])
                transform = (x_origin, pixel_width, 0, y_origin, 0, pixel_height)
            elif len(parts) == 6:
                transform = tuple(float(x) for x in parts)
    
    if transform:
        # Get raster dimensions
        nrows, ncols = ds['ndvi'].shape[1:3]  # Skip time dimension
        height, width = nrows, ncols
        
        # Calculate geographic coordinates
        # transform = (x_origin, pixel_width, 0, y_origin, 0, pixel_height)
        x_origin, pixel_width, _, y_origin, _, pixel_height = transform
        
        # Extent
        x_min = x_origin
        y_max = y_origin
        x_max = x_origin + width * pixel_width
        y_min = y_origin + height * pixel_height
        
        # Center
        x_center = (x_min + x_max) / 2.0
        y_center = (y_min + y_max) / 2.0
        
        return x_min, x_max, y_min, y_max, x_center, y_center, pixel_width, pixel_height
    else:
        raise ValueError("Could not extract transform from NDVI dataset")
