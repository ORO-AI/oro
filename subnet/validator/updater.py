"""Watchtower auto-update trigger and sandbox image refresh."""

from __future__ import annotations

import os
import subprocess
import time

import requests
from bittensor.utils.btlogging import logging

from subnet.sandbox import SANDBOX_IMAGE
from .version_collector import collect_service_versions

WATCHTOWER_URL = os.environ.get("ORO_WATCHTOWER_URL", "http://watchtower:8080")
WATCHTOWER_TOKEN = os.environ.get("WATCHTOWER_TOKEN", "oro-watchtower-token")
AUTO_UPDATE_ENABLED = os.environ.get("ORO_AUTO_UPDATE", "true").lower() in (
    "true",
    "1",
    "yes",
)


def check_for_updates(
    *,
    enabled: bool | None = None,
    watchtower_url: str = WATCHTOWER_URL,
    watchtower_token: str = WATCHTOWER_TOKEN,
    sandbox_image: str = SANDBOX_IMAGE,
) -> dict[str, str] | None:
    """Trigger Watchtower update check and pull the latest sandbox image.

    Called between evaluation cycles. All errors are caught — never crashes the
    main loop. After Watchtower restarts services, waits for proxy ``/health``
    before returning refreshed service image digests. Returns ``None`` if
    auto-updates are disabled.
    """
    is_enabled = AUTO_UPDATE_ENABLED if enabled is None else enabled
    if not is_enabled:
        return None

    try:
        logging.info("Triggering Watchtower update check...")
        resp = requests.get(
            f"{watchtower_url}/v1/update",
            headers={"Authorization": f"Bearer {watchtower_token}"},
            timeout=300,
        )
        if resp.ok:
            logging.info(
                f"Watchtower update check completed (status {resp.status_code})"
            )
        else:
            logging.warning(f"Watchtower update check returned {resp.status_code}")
    except requests.exceptions.ConnectionError:
        logging.debug("Watchtower not reachable, skipping update check")
    except Exception as e:
        logging.warning(f"Watchtower update check failed: {e}")

    # Wait for proxy to be healthy. Watchtower blocks during restarts but
    # doesn't wait for Docker healthchecks.
    for _ in range(30):
        try:
            if requests.get("http://proxy:80/health", timeout=5).ok:
                break
        except Exception:
            pass
        time.sleep(10)

    try:
        result = subprocess.run(
            ["docker", "pull", sandbox_image],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode != 0:
            logging.warning(f"Sandbox image pull failed: {result.stderr.strip()}")
    except (subprocess.SubprocessError, OSError, FileNotFoundError) as e:
        logging.warning(f"Sandbox image pull failed: {e}")

    return collect_service_versions()
