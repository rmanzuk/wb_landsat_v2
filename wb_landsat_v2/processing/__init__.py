"""Processing pipelines and steps for Landsat preprocessing."""

from wb_landsat_v2.processing.landsat_download import (
    count_images,
    download_image,
    download_landsat_batch,
    get_download_url,
    load_study_area,
    query_landsat_l2,
)
from .building import (
    estimate_ratio_stack_memory,
    can_build_ratio_xarray,
    build_ratio_xarray,
)
from .analysis import (
    monthly_ndvi_mean,
    monthly_ndvi_climatology,
    ndvi_monthly_anomaly,
    remove_temporal_outliers,
    harmonize_landsat_ndvi,
    detrend_ndvi_with_spline,
)

__all__ = [
    "load_study_area",
    "query_landsat_l2",
    "count_images",
    "get_download_url",
    "download_image",
    "download_landsat_batch",
    "estimate_ratio_stack_memory",
    "can_build_ratio_xarray",
    "build_ratio_xarray",
    "monthly_ndvi_mean",
    "monthly_ndvi_climatology",
    "ndvi_monthly_anomaly",
    "harmonize_landsat_ndvi",
    "detrend_ndvi_with_spline",
]
