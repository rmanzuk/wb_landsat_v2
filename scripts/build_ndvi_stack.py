#!/usr/bin/env python3
"""Build an NDVI xarray stack from downloaded Landsat images.

Example:
    python scripts/build_ndvi_stack.py \
      --images-dir ./landsat_downloads \
      --safety-fraction 0.7 \
      --output ndvi_stack.nc

Use --check-only to just report memory estimates without building.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# Add repo root so wb_landsat_v2 is importable when running as a script
repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from wb_landsat_v2.processing import (  # noqa: E402
    build_ratio_xarray,
    can_build_ratio_xarray,
    estimate_ratio_stack_memory,
)

def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate memory and optionally build an NDVI xarray stack from downloaded images."
    )
    parser.add_argument(
        "--images-dir",
        required=True,
        help="Directory containing downloaded GeoTIFFs (from download_landsat_example.py).",
    )
    parser.add_argument(
        "--output",
        help="Optional output NetCDF path (e.g., ndvi_stack.nc). If omitted, no file is written.",
    )
    parser.add_argument(
        "--safety-fraction",
        type=float,
        default=0.7,
        help="Fraction of available RAM allowed for the stack (default: 0.7).",
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        help="Datatype for the stack (default: float32).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only report memory estimates; do not build the stack.",
    )
    parser.add_argument(
        "--cloud-mask",
        action="store_true",
        help="Include QA_PIXEL-derived cloud_mask variable (adds ~1 byte/pixel to memory).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Build even if the memory check fails the safety threshold.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    images_dir = Path(args.images_dir)
    if not images_dir.exists():
        print(f"Images directory not found: {images_dir}", file=sys.stderr)
        return 1

    # Memory estimate and decision
    est = estimate_ratio_stack_memory(
        images_dir,
        dtype=args.dtype,
        include_cloud_mask=args.cloud_mask,
    )
    decision = can_build_ratio_xarray(
        images_dir,
        safety_fraction=args.safety_fraction,
        dtype=args.dtype,
        include_cloud_mask=args.cloud_mask,
    )

    print("\n=== Memory Estimate ===")
    print(f"Images: {est['n_images']}")
    print(f"Shape: {est['height']} x {est['width']}")
    print(f"Dtype: {est['dtype']}")
    print(f"Bytes per image (data): {est['bytes_per_image']:,}")
    if args.cloud_mask:
        print(f"Bytes per image (cloud mask): {est['mask_bytes_per_image']:,}")
    print(f"Total bytes: {est['total_bytes']:,}")
    print(f"Available bytes: {est['available_bytes']:,}")
    print(f"Threshold (safety_fraction={args.safety_fraction}): {decision['threshold_bytes']:,}")
    print(f"OK to build: {decision['ok']}")

    if args.check_only:
        return 0

    if not decision["ok"] and not args.force:
        print("Not building stack: exceeds safety threshold. Use --force to override.")
        return 1

    try:
        ds = build_ratio_xarray(
            images_dir,
            ratio="ndvi",
            dtype=args.dtype,
            include_cloud_mask=args.cloud_mask,
        )
    except ImportError as exc:
        print(f"xarray is required: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"Error building NDVI stack: {exc}", file=sys.stderr)
        return 1

    print("\nBuilt NDVI stack:")
    print(ds)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Encoding to preserve dtypes and avoid NetCDF3 limitations
        encoding = {
            "ndvi": {"dtype": "float32"},
        }
        if args.cloud_mask and "cloud_mask" in ds:
            encoding["cloud_mask"] = {"dtype": "uint8", "_FillValue": 255}

        try:
            ds.to_netcdf(out_path, engine="h5netcdf", encoding=encoding)
            print(f"Saved to {out_path}")
        except Exception as exc:  # noqa: BLE001
            print(f"Error saving NetCDF: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())