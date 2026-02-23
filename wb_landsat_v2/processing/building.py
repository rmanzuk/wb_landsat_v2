from __future__ import annotations

import os
import platform
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import rasterio as rio
from rasterio.warp import Resampling, reproject

try:
    import xarray as xr
except Exception:  # pragma: no cover - optional at import time
    xr = None  # type: ignore[assignment]


# Map Landsat product prefix to sensor-specific NIR/RED band ids in EE outputs
SENSOR_NDVI_BANDS = {
    "LC09": ("SR_B5", "SR_B4"),
    "LC08": ("SR_B5", "SR_B4"),
    "LE07": ("SR_B4", "SR_B3"),
    "LT05": ("SR_B4", "SR_B3"),
}

# Bits to flag as cloudy in QA_PIXEL (Landsat C2 L2):
# 1 (dilated cloud), 2 (cirrus), 3 (cloud), 4 (cloud shadow), 5 (snow)
CLOUDY_MASK_BITS = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)


@dataclass(frozen=True)
class ImageMeta:
    path: Path
    date: datetime
    product_id: str
    sensor_prefix: str  # e.g., LC08/LC09/LE07/LT05


def _parse_filename_metadata(path: Path) -> ImageMeta:
    """Parse date and product id from downloader filenames: YYYY-MM-dd_PRODUCTID.tif

    Falls back to best-effort parsing if the pattern differs.
    """
    stem = path.stem
    # Expected: 2020-01-15_LC08_L2SP_... .tif
    m = re.match(r"(\d{4}-\d{2}-\d{2})_(.+)", stem)
    if not m:
        # Fallback: just use mtime and unknown product id
        dt = datetime.fromtimestamp(path.stat().st_mtime)
        return ImageMeta(path=path, date=dt, product_id=stem, sensor_prefix="UNKNOWN")

    date_str, product_id = m.group(1), m.group(2)
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
    except Exception:
        dt = datetime.fromtimestamp(path.stat().st_mtime)

    sensor_prefix = product_id.split("_")[0] if "_" in product_id else product_id[:4]
    return ImageMeta(path=path, date=dt, product_id=product_id, sensor_prefix=sensor_prefix)


def _band_index_by_name(ds: rio.io.DatasetReader, names: Iterable[str]) -> Optional[int]:
    """Find 1-based band index by matching any of the provided names (case-insensitive)."""
    upper_names = {n.upper() for n in names}
    try:
        descs = ds.descriptions or []
    except Exception:
        descs = []
    for i, d in enumerate(descs, start=1):
        if d and d.strip().upper() in upper_names:
            return i

    for i in range(1, ds.count + 1):
        try:
            tags = ds.tags(i)
        except Exception:
            tags = {}
        for k in ("NAME", "BAND_NAME", "DESCRIPTION"):
            v = tags.get(k)
            if v and v.strip().upper() in upper_names:
                return i
    return None


def _band_index_from_names(ds: rio.io.DatasetReader, band_name: str) -> Optional[int]:
    """Return 1-based band index by matching GDAL band descriptions or tags.

    Tries `descriptions`; if unavailable, inspects per-band tags for a name-like value.
    Returns None if not found.
    """
    # First try rasterio's descriptions list
    try:
        descs = ds.descriptions or []
    except Exception:
        descs = []
    for i, d in enumerate(descs, start=1):
        if d and d.strip().upper() == band_name.upper():
            return i

    # Check band-level tags (NAME or BAND_NAME are common)
    for i in range(1, ds.count + 1):
        try:
            tags = ds.tags(i)
        except Exception:
            tags = {}
        for k in ("NAME", "BAND_NAME", "DESCRIPTION"):
            v = tags.get(k)
            if v and v.strip().upper() == band_name.upper():
                return i

    return None


def _available_memory_bytes() -> int:
    """Best-effort available memory in bytes without psutil.

    - macOS: parse `vm_stat`
    - Linux: parse `/proc/meminfo`
    - Windows: use ctypes GlobalMemoryStatusEx
    If any method fails, fall back to total memory via os.sysconf and return 50% as available.
    """
    try:
        # Prefer total memory as baseline
        total = 0
        if hasattr(os, "sysconf"):
            if "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
                total = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))

        system = platform.system().lower()
        if system == "darwin":  # macOS
            out = subprocess.check_output(["vm_stat"], text=True)
            page_size_line = next((ln for ln in out.splitlines() if "page size of" in ln), None)
            page_size = 4096
            if page_size_line:
                m = re.search(r"page size of (\d+) bytes", page_size_line)
                if m:
                    page_size = int(m.group(1))
            pages_free = 0
            pages_inactive = 0
            for ln in out.splitlines():
                if ln.strip().startswith("Pages free"):
                    pages_free = int(re.sub(r"[^0-9]", "", ln))
                if ln.strip().startswith("Pages inactive"):
                    pages_inactive = int(re.sub(r"[^0-9]", "", ln))
            avail = (pages_free + pages_inactive) * page_size
            return int(avail)

        if system == "linux":
            with open("/proc/meminfo", "r") as f:
                meminfo = f.read()
            mem_available_kb = 0
            for ln in meminfo.splitlines():
                if ln.startswith("MemAvailable:"):
                    mem_available_kb = int(re.sub(r"[^0-9]", "", ln))
                    break
            if mem_available_kb:
                return mem_available_kb * 1024

        if system == "windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return int(stat.ullAvailPhys)

        # Fallback: assume half of total is available
        return int(total * 0.5) if total else int(2e9)
    except Exception:
        return int(2e9)  # conservative 2GB default


def estimate_ratio_stack_memory(
    images_dir: str | Path,
    dtype: str = "float32",
    include_cloud_mask: bool = False,
) -> dict:
    """Estimate memory needed to build a stacked ratio (e.g., NDVI) array.

    Assumes all images have identical shape. Bytes = N * H * W * dtype_size.

    Returns a dict with: n_images, height, width, bytes_per_image, total_bytes, available_bytes, ok_70pct.
    """
    images = sorted(Path(images_dir).glob("*.tif"))
    if not images:
        raise FileNotFoundError(f"No .tif images found in {images_dir}")

    # Probe first image for shape
    with rio.open(images[0]) as ds0:
        height, width = ds0.height, ds0.width

    dtype_size = np.dtype(dtype).itemsize
    n = len(images)
    bytes_per_image = height * width * dtype_size
    mask_bytes_per_image = height * width * 1 if include_cloud_mask else 0
    total_bytes = n * (bytes_per_image + mask_bytes_per_image)
    avail = _available_memory_bytes()
    ok_70 = total_bytes <= 0.7 * avail

    return {
        "n_images": n,
        "height": height,
        "width": width,
        "dtype": dtype,
        "bytes_per_image": bytes_per_image,
        "mask_bytes_per_image": mask_bytes_per_image,
        "total_bytes": total_bytes,
        "available_bytes": avail,
        "ok_70pct": ok_70,
    }


def _scale_l2_sr(arr: np.ndarray) -> np.ndarray:
    """Apply Landsat L2 surface reflectance scale and offset.

    reflectance = DN * 0.0000275 - 0.2
    """
    return arr.astype("float32") * 0.0000275 - 0.2


def _infer_red_nir_indices(ds: rio.io.DatasetReader, sensor_prefix: str) -> Tuple[int, int]:
    """Find 1-based indices for RED and NIR bands by name; fallback to common orders.

    Prefers explicit band names; if missing and ds.count == 2 assume [RED, NIR];
    if ds.count >= 3 and a QA band likely present, assume [RED, NIR, QA, ...].
    """
    if sensor_prefix not in SENSOR_NDVI_BANDS:
        raise ValueError(f"Unsupported sensor prefix: {sensor_prefix}")

    nir_name, red_name = SENSOR_NDVI_BANDS[sensor_prefix]

    red_idx = _band_index_from_names(ds, red_name)
    nir_idx = _band_index_from_names(ds, nir_name)
    if red_idx and nir_idx:
        return red_idx, nir_idx

    # Fallbacks by band count and common download order (red, nir, qa)
    if ds.count == 2:
        return 1, 2
    if ds.count >= 3:
        return 1, 2

    raise RuntimeError("Unable to infer RED/NIR band indices for NDVI computation")


def _build_cloud_mask(qa: np.ndarray) -> np.ndarray:
    """Return uint8 mask: 1=cloudy, 0=clear, 255=nodata."""
    mask = np.full_like(qa, 255, dtype="uint8")
    nan_mask = np.isnan(qa)
    qa_safe = np.where(nan_mask, 0, qa).astype("uint32")
    cloudy = (qa_safe & CLOUDY_MASK_BITS) != 0
    mask = np.where(nan_mask, 255, cloudy.astype("uint8"))
    return mask


def _read_and_align_band(
    ds: rio.io.DatasetReader,
    band_index: int,
    ref_height: int,
    ref_width: int,
    ref_transform,
    ref_crs,
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    """Read a band as float32 and reproject/resize to the reference grid if needed."""
    src = ds.read(band_index, masked=True).astype("float32")

    same_grid = (
        ds.height == ref_height
        and ds.width == ref_width
        and ds.transform == ref_transform
        and str(ds.crs) == str(ref_crs)
    )

    if same_grid:
        return src.filled(np.nan)

    dst = np.full((ref_height, ref_width), np.nan, dtype="float32")
    reproject(
        source=src.filled(np.nan),
        destination=dst,
        src_transform=ds.transform,
        src_crs=ds.crs,
        dst_transform=ref_transform,
        dst_crs=ref_crs,
        resampling=resampling,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    return dst


def build_ratio_xarray(
    images_dir: str | Path,
    ratio: str = "ndvi",
    dtype: str = "float32",
    include_cloud_mask: bool = False,
) -> "xr.Dataset": # type: ignore
    """Build a stacked xarray DataArray for NDVI or other simple ratios.

        - Scans `images_dir` for .tif files produced by the downloader
        - Parses date and sensor from filenames
        - Applies L2 SR scaling, computes ratio, and stacks along time
        - Optionally attaches a `cloud_mask` variable (uint8) from QA_PIXEL

        Returns an xarray.Dataset with variables:
            - ndvi (time, y, x)
            - cloud_mask (time, y, x) when available; values: 1=cloud, 0=clear, 255=nodata

    Note: requires `xarray`. If not available, raises an ImportError with guidance.
    """
    if xr is None:
        raise ImportError(
            "xarray is required. Install it or add to environment.yml (dependencies: xarray)."
        )

    if ratio.lower() != "ndvi":
        raise NotImplementedError("Only 'ndvi' is currently implemented")

    images = sorted(Path(images_dir).glob("*.tif"))
    if not images:
        raise FileNotFoundError(f"No .tif images found in {images_dir}")

    metas: list[ImageMeta] = [_parse_filename_metadata(p) for p in images]

    # Probe shape and geotransform from first image (reference grid)
    with rio.open(images[0]) as ds0:
        height, width = ds0.height, ds0.width
        transform = ds0.transform
        crs = ds0.crs

    n = len(images)
    out = np.empty((n, height, width), dtype=dtype)
    cloud_masks = np.empty((n, height, width), dtype="uint8") if include_cloud_mask else None

    for i, (p, meta) in enumerate(zip(images, metas)):
        with rio.open(p) as ds:
            red_idx, nir_idx = _infer_red_nir_indices(ds, meta.sensor_prefix)

            # Read and align to reference grid (resample/reproject if needed)
            red = _scale_l2_sr(
                _read_and_align_band(ds, red_idx, height, width, transform, crs)
            )
            nir = _scale_l2_sr(
                _read_and_align_band(ds, nir_idx, height, width, transform, crs)
            )

            qa_arr = None
            if include_cloud_mask:
                # Prefer explicit band name; otherwise, if three-band inputs were downloaded
                # in order [RED, NIR, QA], assume band 3 is QA.
                qa_idx = _band_index_by_name(ds, ["QA_PIXEL"])
                if qa_idx is None and ds.count >= 3:
                    qa_idx = 3
                if qa_idx:
                    qa_arr = _read_and_align_band(
                        ds,
                        qa_idx,
                        height,
                        width,
                        transform,
                        crs,
                        resampling=Resampling.nearest,
                    )

            denom = (nir + red)
            ndvi = np.where(denom > 0, (nir - red) / denom, np.nan).astype(dtype)
            # Mask anomalous NDVI outside [-1, 1]
            ndvi = np.where((ndvi >= -1.0) & (ndvi <= 1.0), ndvi, np.nan).astype(dtype)
            out[i, :, :] = ndvi

            if include_cloud_mask:
                if qa_arr is None:
                    cloud_masks[i, :, :] = 255  # nodata if QA missing
                else:
                    cloud_masks[i, :, :] = _build_cloud_mask(qa_arr)

    # Build coordinates
    times = np.array([np.datetime64(m.date) for m in metas])
    sensors = np.array([m.sensor_prefix for m in metas], dtype=object)

    da = xr.DataArray(
        out,
        dims=("time", "y", "x"),
        coords={"time": times},
        name="ndvi",
        attrs={
            "crs": str(crs) if crs else None,
            "transform": tuple(transform) if transform else None,
            "scale": "L2 SR scaling applied: reflectance = DN*0.0000275 - 0.2",
            "masking": "NDVI values outside [-1,1] set to NaN",
        },
    )
    da = da.assign_coords(sensor=("time", sensors))

    data_vars = {"ndvi": da}

    if cloud_masks is not None:
        mask_da = xr.DataArray(
            cloud_masks,
            dims=("time", "y", "x"),
            coords={"time": times},
            name="cloud_mask",
            attrs={"description": "QA_PIXEL-derived cloud mask: 1=cloud,0=clear,255=nodata"},
        )
        mask_da = mask_da.assign_coords(sensor=("time", sensors))
        data_vars["cloud_mask"] = mask_da

    return xr.Dataset(data_vars=data_vars)


def can_build_ratio_xarray(
    images_dir: str | Path,
    ratio: str = "ndvi",
    safety_fraction: float = 0.7,
    dtype: str = "float32",
    include_cloud_mask: bool = False,
) -> dict:
    """Decide if there's enough memory to build the full ratio stack in-memory.

    Compares estimated total bytes to available memory * safety_fraction.
    Returns a dict summary and a boolean `ok` field.
    """
    if ratio.lower() != "ndvi":
        raise NotImplementedError("Only 'ndvi' is currently implemented")

    est = estimate_ratio_stack_memory(images_dir, dtype=dtype, include_cloud_mask=include_cloud_mask)
    threshold = int(est["available_bytes"] * float(safety_fraction))
    ok = est["total_bytes"] <= threshold
    return {
        **est,
        "safety_fraction": safety_fraction,
        "threshold_bytes": threshold,
        "ok": ok,
    }
