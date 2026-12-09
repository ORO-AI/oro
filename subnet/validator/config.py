"""Validator CLI and environment configuration parsing."""

from __future__ import annotations

import argparse
import os
import sys

from bittensor.core.config import Config
from bittensor.core.subtensor import Subtensor
from bittensor.utils.btlogging import logging
from bittensor_wallet import Wallet


def parse_env_bool(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in ("true", "1", "yes"):
        return True
    if normalized in ("false", "0", "no"):
        return False
    raise SystemExit(f"{name} must be true or false, got {raw!r}")


def build_validator_config() -> Config:
    """Build and validate the Bittensor + ORO validator configuration."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace-dir",
        default=os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ),
        help="Path to the ORO workspace root directory.",
    )
    parser.add_argument(
        "--sandbox-timeout",
        type=int,
        default=int(os.environ.get("SANDBOX_TIMEOUT") or "1800"),
        help="Timeout in seconds for the entire sandbox subprocess (env: SANDBOX_TIMEOUT, default: 1800 = 30 min).",
    )
    parser.add_argument(
        "--sandbox-log-max-bytes",
        type=int,
        default=int(
            os.environ.get("SANDBOX_LOG_MAX_BYTES") or str(256 * 1024 * 1024)
        ),
        help=(
            "Max bytes captured per sandbox stdout/stderr log before truncation "
            "(env: SANDBOX_LOG_MAX_BYTES, default: 256 MiB). Bounds disk use so a "
            "runaway agent cannot fill the host."
        ),
    )
    parser.add_argument(
        "--validator-watchdog-timeout",
        type=float,
        default=float(os.environ.get("VALIDATOR_WATCHDOG_TIMEOUT") or "5400"),
        help=(
            "Seconds the main loop may go without progress before the watchdog "
            "aborts the process so the container restart policy recovers it "
            "(env: VALIDATOR_WATCHDOG_TIMEOUT, default: 5400 = 90 min). Must "
            "exceed the longest legitimate single iteration. 0 disables."
        ),
    )
    parser.add_argument(
        "--sandbox-max-workers",
        type=int,
        default=int(os.environ.get("SANDBOX_MAX_WORKERS") or "30"),
        help="Number of parallel problem workers in sandbox (env: SANDBOX_MAX_WORKERS).",
    )
    parser.add_argument(
        "--sandbox-problem-timeout",
        type=float,
        default=float(os.environ.get("SANDBOX_PROBLEM_TIMEOUT") or "300"),
        help="Timeout in seconds per problem in sandbox (env: SANDBOX_PROBLEM_TIMEOUT, default: 300 = 5 min).",
    )
    parser.add_argument(
        "--session-runtime-host",
        default=os.environ.get("ORO_SESSION_RUNTIME_HOST", "0.0.0.0"),
        help="Internal session HTTP bind host (env: ORO_SESSION_RUNTIME_HOST).",
    )
    parser.add_argument(
        "--session-runtime-port",
        type=int,
        default=int(os.environ.get("ORO_SESSION_RUNTIME_PORT", "9101")),
        help="Internal session HTTP port (env: ORO_SESSION_RUNTIME_PORT).",
    )
    parser.add_argument(
        "--session-model-timeout",
        type=float,
        default=float(os.environ.get("ORO_SESSION_SIMULATOR_TIMEOUT") or "60"),
        help=(
            "Timeout for each world model or search reading "
            "(env: ORO_SESSION_SIMULATOR_TIMEOUT)."
        ),
    )
    parser.add_argument(
        "--search-server-url",
        default=os.environ.get("SEARCH_SERVER_URL", "http://search-server:5632"),
        help="Search server that hosts world indexes (env: SEARCH_SERVER_URL).",
    )
    parser.add_argument(
        "--environment-runtime-enabled",
        action=argparse.BooleanOptionalAction,
        default=parse_env_bool("ORO_ENVIRONMENT_RUNTIME_ENABLED"),
        help=(
            "Enable the sealed environment runtime and its startup preflight "
            "(env: ORO_ENVIRONMENT_RUNTIME_ENABLED, default: false)."
        ),
    )
    parser.add_argument(
        "--cost-cutoff-mode",
        default=os.environ.get("COST_CUTOFF_MODE") or "shadow",
        help=(
            "Stop a run once its model spend reaches its key's budget: 'on' stops it, 'shadow' only "
            "logs when it would have, 'off' does neither (env: COST_CUTOFF_MODE, default: shadow)."
        ),
    )
    parser.add_argument(
        "--backend-url",
        default=os.environ.get("ORO_BACKEND_URL", "https://api.oroagents.com"),
        help="Backend API base URL (env: ORO_BACKEND_URL)",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=int(os.environ.get("ORO_POLL_INTERVAL", "30")),
        help="Seconds between work claim attempts when no work (env: ORO_POLL_INTERVAL)",
    )
    parser.add_argument(
        "--heartbeat-interval",
        type=int,
        default=int(os.environ.get("ORO_HEARTBEAT_INTERVAL", "8")),
        help="Seconds between heartbeats during execution (env: ORO_HEARTBEAT_INTERVAL)",
    )
    parser.add_argument(
        "--weight-update-interval",
        type=int,
        default=int(os.environ.get("ORO_WEIGHT_UPDATE_INTERVAL", "1320")),
        help=(
            "Seconds between weight-set attempts (env: ORO_WEIGHT_UPDATE_INTERVAL). "
            "Default 1320 (22 min) sits just above the on-chain 20-min "
            "WeightsSetRateLimit so every attempt lands."
        ),
    )
    parser.add_argument(
        "--reveal-period-epochs",
        type=int,
        default=int(os.environ.get("ORO_REVEAL_PERIOD_EPOCHS", "1")),
        help=(
            "Commit-reveal period in epochs, mirroring the on-chain "
            "commit_reveal_period (SN15 = 1). Used to derive the epoch index "
            "for the burn anchor (env: ORO_REVEAL_PERIOD_EPOCHS)."
        ),
    )
    parser.add_argument(
        "--netuid", type=int, default=15, help="The chain subnet uid."
    )
    Subtensor.add_args(parser)
    # bittensor's chain_endpoint flag has no env-var default. Docker-compose can't
    # emit `--subtensor.chain_endpoint` conditionally in a YAML list, and passing
    # an empty value makes bittensor route to `("unknown", "")` and crash on
    # connect, so inject it into argv here only when the env var is non-empty.
    endpoint = (os.environ.get("SUBTENSOR_CHAIN_ENDPOINT") or "").strip()
    if endpoint and "--subtensor.chain_endpoint" not in sys.argv:
        sys.argv.extend(["--subtensor.chain_endpoint", endpoint])
    logging.add_args(parser)
    Wallet.add_args(parser)
    config = Config(parser)
    if config.cost_cutoff_mode not in ("off", "shadow", "on"):
        raise SystemExit(f"COST_CUTOFF_MODE must be off, shadow or on, got {config.cost_cutoff_mode!r}")
    config.full_path = os.path.expanduser(
        "{}/{}/{}/netuid{}/validator".format(
            config.logging.logging_dir,
            config.wallet.name,
            config.wallet.hotkey,
            config.netuid,
        )
    )
    os.makedirs(config.full_path, exist_ok=True)
    return config
