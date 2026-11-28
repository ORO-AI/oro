"""Validator-internal data types shared across modules."""

from __future__ import annotations

from typing import TypedDict


class ResourceMetrics(TypedDict, total=False):
    """Host resource utilisation snapshot reported on the heartbeat path."""

    cpu_pct: float
    ram_pct: float
    disk_pct: float
    docker_container_count: int
