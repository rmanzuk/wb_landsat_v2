from __future__ import annotations

import os
from typing import Optional
import subprocess


def initialize_ee(project: Optional[str] = None, allow_interactive: bool = True, quiet: bool = False) -> None:
    """Initialize Google Earth Engine with sensible fallbacks.

    Initialization order:
    1) Use existing cached credentials (or service/ADC in environment) with optional project.
    2) Try Application Default Credentials via google.auth.default.
    3) If allowed, attempt interactive ee.Authenticate() and re-initialize.

    Project resolution order: explicit arg -> EE_PROJECT -> GOOGLE_CLOUD_PROJECT -> GCP_PROJECT.

    Raises RuntimeError if all attempts fail.
    """
    try:
        import ee  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("earthengine-api is not installed in this environment.") from exc

    def _log(msg: str) -> None:
        if not quiet:
            print(msg)

    def _gcloud_project() -> Optional[str]:
        try:
            out = subprocess.check_output(
                ["gcloud", "config", "get-value", "project", "--quiet"],
                stderr=subprocess.STDOUT,
                text=True,
            ).strip()
            if out and out.lower() != "(unset)":
                return out
        except Exception:
            return None
        return None

    proj = (
        project
        or os.getenv("EE_PROJECT")
        or os.getenv("GOOGLE_CLOUD_PROJECT")
        or os.getenv("GCP_PROJECT")
        or _gcloud_project()
    )

    # 1) Try direct Initialize (works if credentials already configured)
    try:
        if proj:
            ee.Initialize(project=proj)
        else:
            ee.Initialize()
        _log(f"Earth Engine initialized. Project={proj or '(default)'}")
        return
    except Exception as e1:  # noqa: BLE001
        last_err = e1
        _log(f"Direct ee.Initialize failed: {e1}")

    # 2) Try Application Default Credentials
    try:
        import google.auth  # type: ignore

        scopes = [
            "https://www.googleapis.com/auth/earthengine",
            "https://www.googleapis.com/auth/cloud-platform",
        ]
        credentials, detected_project = google.auth.default(scopes=scopes)
        effective_project = proj or detected_project or _gcloud_project()
        if effective_project:
            ee.Initialize(credentials=credentials, project=effective_project)
        else:
            # Some EE installations may accept Initialize with credentials only, but many require project now.
            # Attempt without project and let it raise if not supported.
            ee.Initialize(credentials=credentials)
        _log(f"Earth Engine initialized with ADC. Project={effective_project or '(default)'}")
        return
    except Exception as e2:  # noqa: BLE001
        last_err = e2
        _log(f"ADC initialization failed: {e2}")

    # 3) Optionally fallback to interactive browser auth
    if allow_interactive:
        try:
            _log("Attempting interactive authentication (browser flow)...")
            ee.Authenticate()
            effective_project = proj or _gcloud_project()
            if effective_project:
                ee.Initialize(project=effective_project)
            else:
                ee.Initialize()
            _log(f"Earth Engine initialized after interactive auth. Project={effective_project or '(default)'}")
            return
        except Exception as e3:  # noqa: BLE001
            last_err = e3
            _log(f"Interactive authentication failed: {e3}")

    raise RuntimeError(f"Failed to initialize Earth Engine. Last error: {last_err}")
