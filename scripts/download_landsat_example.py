#!/usr/bin/env python3
"""
Example: Download Landsat L2 imagery clipped to a study area shapefile.

Before running:
1. Ensure your shapefile exists (e.g., study_area.shp)
2. Run Earth Engine auth: python scripts/ee_setup.py --method interactive --project YOUR_PROJECT
3. Run this script with the path to your shapefile

Usage
-----
    python scripts/download_landsat_example.py \\
        --shapefile /path/to/study_area.shp \\
        --output ./data/landsat_downloads \\
        --start-date 2022-06-01 \\
        --end-date 2022-08-31 \\
        --max-images 5 \\
        --max-cloud 20 \\
        --project YOUR_GCP_PROJECT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add repo root to path so we can import wb_landsat_v2
repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

import ee

from wb_landsat_v2.processing import count_images, download_landsat_batch


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Landsat L2 images clipped to a study area."
    )
    parser.add_argument(
        "--shapefile",
        required=True,
        help="Path to the study area shapefile (.shp).",
    )
    parser.add_argument(
        "--output",
        default="./landsat_downloads",
        help="Output directory for GeoTIFFs (default: ./landsat_downloads).",
    )
    parser.add_argument(
        "--start-date",
        default="2022-06-01",
        help="Start date (default: 2022-06-01).",
    )
    parser.add_argument(
        "--end-date",
        default="2022-08-31",
        help="End date (default: 2022-08-31).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=5,
        help="Max images to download (default: 5).",
    )
    parser.add_argument(
        "--max-cloud",
        type=float,
        default=20.0,
        help="Max cloud cover %% (default: 20).",
    )
    parser.add_argument(
        "--project",
        required=True,
        help="GCP project ID for Earth Engine.",
    )
    parser.add_argument(
        "--collection",
           default="all",
           help="Landsat sensor(s) to query (default: 'all' = Landsat 5/7/8/9). "
               "Options: 'all', 'LANDSAT/LT05/C02/T1_L2' (L5), 'LANDSAT/LE07/C02/T1_L2' (L7), "
               "'LANDSAT/LC08/C02/T1_L2' (L8), 'LANDSAT/LC09/C02/T1_L2' (L9).",
    )
    parser.add_argument(
        "--bands",
        nargs="+",
        default=None,
        help="Semantic band names to download (e.g., red nir swir1). "
             "Supported: blue, green, red, nir, swir1, swir2, qa_pixel. "
             "If omitted, all bands included.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip files that already exist (default: skip).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download and overwrite existing files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Count images without downloading (preview mode).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    # Initialize Earth Engine
    ee.Initialize(project=args.project)
    print(f"Initialized Earth Engine with project: {args.project}")

    # Verify shapefile exists
    if not Path(args.shapefile).exists():
        print(f"Error: Shapefile not found: {args.shapefile}", file=sys.stderr)
        return 1

    # Dry-run: count images only
    if args.dry_run:
        try:
            result = count_images(
                shapefile_path=args.shapefile,
                start_date=args.start_date,
                end_date=args.end_date,
                max_cloud_cover=args.max_cloud,
                collection=args.collection,
            )
            print("\n=== DRY RUN (Preview) ===")
            print(f"Collection: {result['collection']}")
            print(f"Date range: {result['start_date']} to {result['end_date']}")
            print(f"Max cloud cover: {result['max_cloud_cover']}%")
            print(f"Available images: {result['count']}")
            print(f"\nTo download all {result['count']} images, run without --dry-run")
            return 0
        except Exception as exc:  # noqa: BLE001
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    # Determine skip behavior
    skip_existing = not args.overwrite

    # Download batch
    try:
        downloaded = download_landsat_batch(
            shapefile_path=args.shapefile,
            output_dir=args.output,
            start_date=args.start_date,
            end_date=args.end_date,
            max_images=args.max_images,
            max_cloud_cover=args.max_cloud,
            collection=args.collection,
            bands=args.bands,
            verbose=True,
            skip_existing=skip_existing,
        )
        print(f"\nSuccess! Downloaded {len(downloaded)} images.")
        return 0
    except KeyboardInterrupt:
        print("Aborted by user.")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
