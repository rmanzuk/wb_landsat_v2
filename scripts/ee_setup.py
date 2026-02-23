#!/usr/bin/env python3
"""
Earth Engine setup helper for this repository.

Supports three authentication methods:
- interactive: Browser OAuth flow via `ee.Authenticate()`, then `ee.Initialize()`.
- service-account: Use a service account email + JSON key file.
- appdefault: Use Application Default Credentials (e.g., `gcloud auth application-default login`).

Examples
--------
Interactive OAuth (recommended for local use):
    python scripts/ee_setup.py --method interactive --project YOUR_GCP_PROJECT

Service account (headless, CI):
    python scripts/ee_setup.py --method service-account \
        --service-account SA_EMAIL --key-file /path/key.json \
        --project YOUR_GCP_PROJECT

Application Default Credentials (ADC):
    gcloud auth application-default login
    python scripts/ee_setup.py --method appdefault --project YOUR_GCP_PROJECT

Notes
-----
- Do NOT import or call this script from package modules. Run it as a one-off setup
  or from other entrypoints (scripts/notebooks) before Earth Engine use.
- The project id is optional for many workflows but can be required depending on your EE configuration.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional


def _log(msg: str, quiet: bool = False) -> None:
    if not quiet:
        print(msg, flush=True)


def clear_credentials(quiet: bool = False) -> bool:
    """Remove cached EE user credentials (~/.config/earthengine/credentials).

    Returns True if removed, False if not present.
    """
    path = os.path.expanduser("~/.config/earthengine/credentials")
    if os.path.exists(path):
        try:
            os.remove(path)
            _log(f"Removed cached credentials at {path}", quiet)
            return True
        except Exception as exc:  # noqa: BLE001
            _log(f"Warning: failed to remove credentials file: {exc}", quiet)
            return False
    _log("No cached credentials found to remove.", quiet)
    return False


def init_interactive(project: Optional[str], quiet: bool = False) -> None:
    import ee  # type: ignore

    _log("Starting interactive authentication (browser flow)...", quiet)
    ee.Authenticate()
    ee.Initialize(project=project)


def init_service_account(service_account: str, key_file: str, project: Optional[str], quiet: bool = False) -> None:
    import ee  # type: ignore

    if not os.path.exists(key_file):
        raise FileNotFoundError(f"Key file not found: {key_file}")
    _log(f"Initializing with service account: {service_account}", quiet)
    credentials = ee.ServiceAccountCredentials(service_account, key_file)
    ee.Initialize(credentials=credentials, project=project)


def init_appdefault(project: Optional[str], quiet: bool = False) -> None:
    import ee  # type: ignore
    import google.auth  # type: ignore

    _log("Using Application Default Credentials...", quiet)
    scopes = [
        "https://www.googleapis.com/auth/earthengine",
        "https://www.googleapis.com/auth/cloud-platform",
    ]
    credentials, detected_project = google.auth.default(scopes=scopes)
    ee.Initialize(credentials=credentials, project=project or detected_project)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Authenticate and initialize Google Earth Engine.")
    parser.add_argument(
        "--method",
        choices=["interactive", "service-account", "appdefault", "auto"],
        default="interactive",
        help="Auth method: interactive (default), service-account, appdefault, or auto (use utils initializer).",
    )
    parser.add_argument("--project", help="Optional Cloud project id to bill EE requests.")
    parser.add_argument("--quiet", action="store_true", help="Reduce console output.")
    parser.add_argument(
        "--clear-credentials",
        action="store_true",
        help="Delete cached user credentials before authenticating (interactive only).",
    )
    parser.add_argument("--service-account", help="Service account email (required for service-account method).")
    parser.add_argument("--key-file", help="Path to JSON key file (required for service-account method).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    try:
        if args.clear_credentials:
            clear_credentials(quiet=args.quiet)

        if args.method == "interactive":
            init_interactive(project=args.project, quiet=args.quiet)
        elif args.method == "service-account":
            if not args.service_account or not args.key_file:
                raise ValueError("--service-account and --key-file are required for service-account method")
            init_service_account(
                service_account=args.service_account,
                key_file=args.key_file,
                project=args.project,
                quiet=args.quiet,
            )
        elif args.method == "appdefault":
            init_appdefault(project=args.project, quiet=args.quiet)
        elif args.method == "auto":
            # Use the shared utils initializer that attempts direct init, ADC, then interactive
            from wb_landsat_v2.utils import initialize_ee

            initialize_ee(project=args.project, allow_interactive=True, quiet=args.quiet)
        else:
            raise ValueError(f"Unknown method: {args.method}")

        _log("Earth Engine is authenticated and initialized.", args.quiet)
        return 0
    except KeyboardInterrupt:
        _log("Aborted by user.", args.quiet)
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
