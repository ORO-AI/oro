"""Sandbox container execution, agent download, and eval directory management."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import requests
from bittensor.utils.btlogging import logging

from subnet.sandbox import SANDBOX_LOGS_DIR, build_sandbox_command, host_path
from .bounded_io import (
    RunStoppedEarly,
    SandboxResourceExceeded,
    make_fs_usage_guard,
    read_text_lossy,
    run_capped,
)
from .metrics import SANDBOX_ACTIVE, SANDBOX_DURATION_SECONDS
from .models import SandboxMetadata

# Per-evaluation disk budget. While the sandbox runs, the validator watches the free
# space and free inodes of the evaluation filesystem; if the run consumes more than
# this much of either, the run is killed and that evaluation fails.
SANDBOX_RUN_MAX_DISK_BYTES = 2 * 1024 * 1024 * 1024
SANDBOX_RUN_MAX_INODES = 100_000


def rewrite_localhost_url(url: str) -> str:
    """Rewrite localhost URLs to host.docker.internal for Docker connectivity."""
    if url.startswith("http://localhost:"):
        return url.replace("http://localhost:", "http://host.docker.internal:", 1)
    return url


def ensure_eval_dir(workspace_dir: str | Path, eval_run_id_str: str) -> Path:
    """Return per-evaluation subdirectory under logs/, creating it if needed.

    Each evaluation gets its own directory so the sandbox only sees its own
    files — it cannot read other agents' code, problem files, or output.
    """
    d = Path(workspace_dir) / "logs" / f"eval_{eval_run_id_str}"
    d.mkdir(parents=True, exist_ok=True)
    # The sandbox executor runs as root without DAC_OVERRIDE; let it write here even
    # when the directory isn't root-owned. Tasks can't reach it (SANDBOX_LOGS_DIR).
    # The sticky bit keeps the validator's own files (logs, inputs) in place.
    os.chmod(d, 0o1777)
    return d


def download_agent(url: str, eval_dir: Path, eval_run_id: str) -> Optional[Path]:
    """Download agent file from URL to per-evaluation directory byte-for-byte."""
    try:
        url = rewrite_localhost_url(url)
        logging.info(f"Downloading agent from {url} for eval_run {eval_run_id}")
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        agent_path = eval_dir / "agent.py"
        # Raw bytes: response.text guesses the charset (S3 sends none) and
        # can mis-decode UTF-8 source, corrupting non-ASCII literals.
        agent_path.write_bytes(response.content)
        logging.info(f"Successfully downloaded agent to {agent_path}")
        return agent_path
    except requests.exceptions.RequestException as e:
        logging.error(f"Failed to download agent from {url}: {e}")
        return None
    except Exception as e:
        logging.error(f"Unexpected error downloading agent from {url}: {e}")
        return None


def kill_sandbox_container(eval_run_id: str) -> None:
    """Best-effort kill of the sandbox container left running after a timeout.

    Matches the ``--name`` set in :func:`build_sandbox_command`. The container
    is ``--rm`` so killing it also removes it. Never raises: if it already
    exited (the common case) ``docker kill`` just errors out harmlessly.
    """
    name = f"oro-sandbox-{eval_run_id}"
    try:
        result = subprocess.run(
            ["docker", "kill", name],
            capture_output=True,
            timeout=30,
        )
        if result.returncode == 0:
            logging.info(f"Killed orphaned sandbox container {name}")
    except Exception as e:
        logging.warning(f"Failed to kill sandbox container {name}: {e}")


def run_sandbox(
    *,
    eval_dir: Path,
    eval_run_id: str,
    workspace_dir: str | Path,
    sandbox_max_workers: int,
    sandbox_problem_timeout: float,
    sandbox_log_max_bytes: int,
    sandbox_timeout: int,
    inference_access_token: Optional[str] = None,
    inference_provider: Optional[str] = None,
    inference_base_url: Optional[str] = None,
    stop_event: threading.Event | None = None,
) -> tuple[Optional[Path], SandboxMetadata]:
    """Run sandbox container with bounded stdout/stderr and disk guards."""
    output_file = eval_dir / "output.jsonl"
    stdout_log = eval_dir / "sandbox_stdout.log"
    stderr_log = eval_dir / "sandbox_stderr.log"

    metadata: SandboxMetadata = {
        "exit_code": None,
        "duration_seconds": None,
        "stderr_tail": None,
    }

    eval_dir_host = host_path(str(eval_dir), workspace_dir=str(workspace_dir))

    cmd = build_sandbox_command(
        agent_host_path="",
        logs_host_path=eval_dir_host,
        problem_file_arg=f"{SANDBOX_LOGS_DIR}/problems.jsonl",
        output_path=f"{SANDBOX_LOGS_DIR}/output.jsonl",
        inference_access_token=inference_access_token,
        inference_provider=inference_provider,
        inference_base_url=inference_base_url,
        agent_container_path=f"{SANDBOX_LOGS_DIR}/agent.py",
        max_workers=sandbox_max_workers,
        timeout=sandbox_problem_timeout,
        container_name=f"oro-sandbox-{eval_run_id}",
    )

    logging.info(f"Running sandbox for eval_run {eval_run_id}")
    log_cmd = [
        arg.split("=")[0] + "=***"
        if any(s in arg for s in ("INFERENCE_ACCESS_TOKEN=",))
        else arg
        for arg in cmd
    ]
    logging.info(f"Sandbox command: {' '.join(log_cmd)}")

    SANDBOX_ACTIVE.inc()
    start_time = time.time()
    try:
        size_guard = make_fs_usage_guard(
            eval_dir,
            max_bytes=SANDBOX_RUN_MAX_DISK_BYTES,
            max_inodes=SANDBOX_RUN_MAX_INODES,
        )
        return _run_sandbox_inner(
            cmd=cmd,
            stdout_log=stdout_log,
            stderr_log=stderr_log,
            output_file=output_file,
            eval_run_id=eval_run_id,
            metadata=metadata,
            sandbox_log_max_bytes=sandbox_log_max_bytes,
            sandbox_timeout=sandbox_timeout,
            stop_event=stop_event,
            size_guard=size_guard,
        )
    finally:
        duration = time.time() - start_time
        SANDBOX_DURATION_SECONDS.observe(duration)
        metadata["duration_seconds"] = round(duration, 1)
        SANDBOX_ACTIVE.dec()


def _run_sandbox_inner(
    *,
    cmd: list[str],
    stdout_log: Path,
    stderr_log: Path,
    output_file: Path,
    eval_run_id: str,
    metadata: SandboxMetadata,
    sandbox_log_max_bytes: int,
    sandbox_timeout: int,
    stop_event: threading.Event | None = None,
    size_guard: Callable[[], str | None] | None = None,
) -> tuple[Optional[Path], SandboxMetadata]:
    try:
        returncode = run_capped(
            cmd,
            stdout_path=stdout_log,
            stderr_path=stderr_log,
            max_bytes=sandbox_log_max_bytes,
            timeout=sandbox_timeout,
            stop_event=stop_event,
            size_guard=size_guard,
        )
        metadata["exit_code"] = returncode

        if stderr_log.exists():
            stderr_content = read_text_lossy(stderr_log, sandbox_log_max_bytes)
            if stderr_content.strip():
                metadata["stderr_tail"] = stderr_content[-500:]
                log_fn = logging.error if returncode != 0 else logging.info
                log_fn(
                    f"Sandbox stderr for eval_run {eval_run_id}:\n{stderr_content}"
                )

        if stdout_log.exists():
            stdout_content = read_text_lossy(stdout_log, sandbox_log_max_bytes)
            if stdout_content.strip():
                logging.info(
                    f"Sandbox stdout for eval_run {eval_run_id}:\n{stdout_content}"
                )

        if returncode != 0:
            logging.error(
                f"Sandbox execution failed for eval_run {eval_run_id} (exit code: {returncode})"
            )
            if output_file.exists() and output_file.stat().st_size > 0:
                logging.info(
                    f"Sandbox exited with errors but output file exists for {eval_run_id}, "
                    "continuing with partial results"
                )
                return output_file, metadata
            return None, metadata

        if output_file.exists():
            logging.info(
                f"Sandbox completed successfully for eval_run {eval_run_id}"
            )
            return output_file, metadata

        logging.error(
            f"Output file not found after sandbox execution: {output_file}"
        )
        if stderr_log.exists():
            stderr_content = read_text_lossy(stderr_log, sandbox_log_max_bytes)
            if stderr_content.strip():
                logging.error(f"Sandbox stderr:\n{stderr_content}")
        return None, metadata

    except SandboxResourceExceeded as e:
        metadata["exit_code"] = -1
        metadata["stderr_tail"] = str(e)[-500:]
        logging.error(
            f"Sandbox exceeded its disk budget for eval_run {eval_run_id}: {e}"
        )
        kill_sandbox_container(eval_run_id)
        return None, metadata
    except RunStoppedEarly:
        metadata["exit_code"] = -1
        kill_sandbox_container(eval_run_id)
        return None, metadata
    except subprocess.TimeoutExpired:
        metadata["exit_code"] = -1
        kill_sandbox_container(eval_run_id)
        if stderr_log.exists():
            stderr_content = read_text_lossy(stderr_log, sandbox_log_max_bytes)
            if stderr_content.strip():
                metadata["stderr_tail"] = stderr_content[-500:]
        logging.warning(
            f"Sandbox suite timeout ({sandbox_timeout}s) hit for eval_run {eval_run_id}, "
            "checking for partial results"
        )
        if output_file.exists() and output_file.stat().st_size > 0:
            logging.info(
                f"Suite timed out but output file exists for {eval_run_id}, "
                "continuing with partial results"
            )
            return output_file, metadata
        return None, metadata
    except Exception as e:
        logging.error(f"Error running sandbox for eval_run {eval_run_id}: {e}")
        kill_sandbox_container(eval_run_id)
        return None, metadata
