import asyncio
import json
import os
import shutil
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import UUID

from bittensor.core.subtensor import Subtensor
from bittensor.utils.btlogging import logging
from bittensor_wallet import Wallet
from oro_env_runtime.pack import PackRefused
from oro_sdk.models.claim_work_response import ClaimWorkResponse
from oro_sdk.models.terminal_status import TerminalStatus
from oro_sdk.types import Unset
from src.agent.sandbox_executor import (
    merge_inference_stats,
    read_inference_stats,
)
from . import env_pack_loader, session_registry
from .backend_client import BackendClient, BackendError
from .backoff import ExponentialBackoff
from .bounded_io import MAX_SANDBOX_OUTPUT_BYTES, append_attempt
from .config import build_validator_config
from .drain import handle_drain_tick
from .environment_preflight import run_environment_preflight
from .episode_emitter import emit_finalized_results, load_inference_transcripts
from .generated_evaluation import (
    GENERATED_SCORE_SCHEMA,
    aggregate_results,
    claim_roster,
    summarize_agent_inference_usage,
    summarize_episode_resource_usage,
    write_problem_file,
)
from .generated_progress_reporter import GeneratedProgressReporter
from .heartbeat_manager import HeartbeatManager
from .host_specs import check_host_min_specs
from .metrics import (
    ACTIVE_RUNS,
    CLAIM_WORK_SECONDS,
    CLAIM_WORK_TOTAL,
)
from .models import CompletionRequest, SandboxMetadata
from .resource_collector import collect_resource_metrics
from .retry_queue import LocalRetryQueue
from .sandbox_runner import (
    download_agent as _download_agent_file,
    ensure_eval_dir,
    kill_sandbox_container,
    rewrite_localhost_url as _rewrite_localhost_url,
    run_sandbox as _run_sandbox_container,
)
from .session_service import SessionRuntime, SessionServer
from .token_validator import validate_inference_token, validation_model_for
from .updater import check_for_updates
from .version_collector import collect_service_versions
from .watchdog import ProgressWatchdog
from .weight_setter import WeightSetterThread

# Port the Prometheus /metrics endpoint listens on inside the container.
# Hardcoded because the bundled prometheus.yml scrapes this exact port; an
# operator-tunable arg adds surface area without buying anything.
METRICS_PORT = 9100


@dataclass(frozen=True)
class _EvaluationCompletion:
    score: float
    score_components: dict[str, Any]
    sandbox_metadata: SandboxMetadata


def _claim_string(work: ClaimWorkResponse, field_name: str) -> str | None:
    """Read a nullable claim field."""

    value = getattr(work, field_name, None)
    if value is None or isinstance(value, Unset):
        return None
    if isinstance(value, UUID):
        return str(value)
    if not isinstance(value, str) or not value:
        raise ValueError(f"claim field {field_name} must be a non-empty string")
    return value


def _claim_episode_nonces(work: ClaimWorkResponse) -> Any:
    """Read the claim's per-task episode nonces."""

    value = work.episode_nonces
    return None if value is None or isinstance(value, Unset) else value.additional_properties


def _claim_environment_binding(
    work: ClaimWorkResponse,
) -> str | None:
    """Return the immutable pack binding supplied by claim work.

    The pack sha is the sole frozen binding — content-addressed, so it cannot
    drift. Returns ``None`` for legacy work with no pack.
    """

    pack_sha256 = _claim_string(work, "env_pack_sha256")
    if pack_sha256 is None:
        return None
    if len(pack_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in pack_sha256
    ):
        raise ValueError("claim field env_pack_sha256 must be 64 lowercase hex chars")
    return pack_sha256


class Validator:
    def __init__(self):
        self.config = self.get_config()
        self.setup_logging()
        check_host_min_specs()
        self.setup_bittensor_objects()

        # Backend API client
        self.backend_client = BackendClient(
            base_url=self.config.backend_url,
            wallet=self.wallet,
        )

        # Retry queue for failed completions
        self.retry_queue = LocalRetryQueue(self.backend_client)

        # Backoff for transient errors
        self.backoff = ExponentialBackoff()

        # Collect Docker image digests for version tracking
        self.service_versions = collect_service_versions()

        self.session_runtime = SessionRuntime()
        self.session_server = SessionServer(
            self.session_runtime,
            host=self.config.session_runtime_host,
            port=self.config.session_runtime_port,
        )

    def get_config(self):
        return build_validator_config()

    def setup_logging(self):
        # Set up logging — default to INFO level so run activity is visible.
        if not self.config.logging.debug and not self.config.logging.trace:
            self.config.logging.info = True
        logging(config=self.config, logging_dir=self.config.full_path)
        logging.info(
            f"Running validator for subnet: {self.config.netuid} on network: {self.config.subtensor.network} with config:"
        )
        logging.info(self.config)

    def setup_bittensor_objects(self):
        # Build Bittensor validator objects.
        logging.info("Setting up Bittensor objects.")

        # Initialize wallet.
        self.wallet = Wallet(config=self.config)
        logging.info(f"Wallet: {self.wallet}")

        # Initialize subtensor.
        self.subtensor = Subtensor(config=self.config)
        logging.info(f"Subtensor: {self.subtensor}")

        # Initialize metagraph.
        self.metagraph = self.subtensor.metagraph(self.config.netuid)
        logging.info(f"Metagraph: {self.metagraph}")

        # Connect the validator to the network.
        if self.wallet.hotkey.ss58_address not in self.metagraph.hotkeys:
            logging.error(
                f"Your validator: {self.wallet} is not registered to chain connection: {self.subtensor} \nRun 'btcli register' and try again."
            )
            exit()
        else:
            # Each validator gets a unique identity (UID) in the network.
            self.my_subnet_uid = self.metagraph.hotkeys.index(
                self.wallet.hotkey.ss58_address
            )
            logging.info(f"Running validator on uid: {self.my_subnet_uid}")

    def _eval_dir(self, eval_run_id_str: str) -> Path:
        return ensure_eval_dir(self.config.workspace_dir, eval_run_id_str)

    @staticmethod
    def _simulator_inference_stats_file(eval_run_id_str: str) -> Path:
        """Validator-private counters; the sandbox cannot modify this file."""
        return Path("/tmp") / f"oro-simulator-inference-{eval_run_id_str}.jsonl"

    def download_agent(self, url: str, eval_run_id: str) -> Optional[Path]:
        return _download_agent_file(url, self._eval_dir(eval_run_id), eval_run_id)

    def run_sandbox(
        self,
        agent_path: Path,
        eval_run_id: str,
        inference_access_token: Optional[str] = None,
        inference_provider: Optional[str] = None,
        inference_base_url: Optional[str] = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[Optional[Path], SandboxMetadata]:
        return _run_sandbox_container(
            eval_dir=self._eval_dir(eval_run_id),
            eval_run_id=eval_run_id,
            workspace_dir=self.config.workspace_dir,
            sandbox_max_workers=self.config.sandbox_max_workers,
            sandbox_problem_timeout=self.config.sandbox_problem_timeout,
            sandbox_log_max_bytes=self.config.sandbox_log_max_bytes,
            sandbox_timeout=self.config.sandbox_timeout,
            inference_access_token=inference_access_token,
            inference_provider=inference_provider,
            inference_base_url=inference_base_url,
            stop_event=stop_event,
        )

    def _kill_sandbox_container(self, eval_run_id: str) -> None:
        kill_sandbox_container(eval_run_id)

    def _check_for_updates(self):
        versions = check_for_updates()
        if versions is not None:
            self.service_versions = versions

    def run(self):
        """Main validation loop - claims work from Backend and executes evaluations."""
        logging.info("Starting validator loop.")

        self.session_server.start()
        logging.info(
            "Session runtime listening on "
            f"{self.config.session_runtime_host}:{self.config.session_runtime_port}"
        )

        try:
            self._run_environment_preflight_if_enabled()
        except Exception:
            self.session_runtime.clear()
            self.session_server.stop()
            raise

        # Expose a /metrics endpoint for the bundled Prometheus to scrape.
        # Default registry already includes Python process collectors (CPU,
        # memory, fd count, GC). Bound to 0.0.0.0 inside the container; the
        # docker network keeps it off the public internet.
        from prometheus_client import start_http_server

        start_http_server(METRICS_PORT)
        logging.info(f"Prometheus /metrics server listening on :{METRICS_PORT}")

        # Track current execution state for debugging
        self._current_eval_run_id = None

        # Check for updates every 5 minutes even when idle
        UPDATE_CHECK_INTERVAL = 300
        self._last_update_check = 0

        weight_setter = WeightSetterThread(
            backend_client=self.backend_client,
            subtensor=self.subtensor,
            metagraph=self.metagraph,
            wallet=self.wallet,
            netuid=self.config.netuid,
            interval_seconds=self.config.weight_update_interval,
            reveal_period_epochs=self.config.reveal_period_epochs,
        )
        weight_setter.start()
        logging.info(
            f"Weight setter started (interval: {self.config.weight_update_interval}s)"
        )

        # Recover a wedged validator: if the loop stops making progress (e.g. the
        # host disk fills and an iteration hangs), abort so the container's
        # restart policy brings a fresh one up (ORO-1414).
        watchdog: Optional[ProgressWatchdog] = None
        if self.config.validator_watchdog_timeout > 0:
            watchdog = ProgressWatchdog(self.config.validator_watchdog_timeout)
            watchdog.start()
            logging.info(
                f"Watchdog started (timeout: {self.config.validator_watchdog_timeout}s)"
            )

        self._drain_state: dict = {}

        try:
            while True:
                if watchdog is not None:
                    watchdog.beat()
                try:
                    # Drain check sits ABOVE auto-update so a Watchtower
                    # image roll can't restart mid-drain (ORO-1150).
                    if handle_drain_tick(
                        self._drain_state,
                        self.retry_queue,
                        self.config.poll_interval,
                    ):
                        continue

                    # Check for image updates every 5 minutes
                    if time.time() - self._last_update_check >= UPDATE_CHECK_INTERVAL:
                        self._check_for_updates()
                        self._last_update_check = time.time()

                    # Log current state
                    if self._current_eval_run_id:
                        logging.warning(
                            f"Still tracking eval run {self._current_eval_run_id} - this should not happen!"
                        )

                    # Claim work from Backend
                    logging.info("Claiming work from Backend...")
                    with CLAIM_WORK_SECONDS.time():
                        try:
                            work = self.backend_client.claim_work(
                                service_versions=self.service_versions,
                                resource_metrics=collect_resource_metrics(),
                            )
                        except Exception:
                            CLAIM_WORK_TOTAL.labels(result="error").inc()
                            raise

                    if work is None:
                        CLAIM_WORK_TOTAL.labels(result="empty").inc()
                        logging.info(
                            f"No work available, sleeping {self.config.poll_interval}s"
                        )
                        time.sleep(self.config.poll_interval)
                        self.backoff.reset()
                        continue

                    CLAIM_WORK_TOTAL.labels(result="success").inc()
                    logging.info(
                        f"Claimed work: {work.eval_run_id} "
                        f"(agent_version={work.agent_version_id}, suite={work.suite_id})"
                    )
                    self.backoff.reset()

                    # Track the current run
                    self._current_eval_run_id = work.eval_run_id
                    ACTIVE_RUNS.inc()

                    # Execute evaluation cycle
                    logging.info(f"Starting evaluation cycle for {work.eval_run_id}")
                    try:
                        self.run_evaluation_cycle(work)
                    finally:
                        ACTIVE_RUNS.dec()
                    logging.info(f"Completed evaluation cycle for {work.eval_run_id}")

                    # Clear the tracking
                    self._current_eval_run_id = None

                    # Process any pending retries
                    if self.retry_queue.get_pending_count() > 0:
                        logging.info("Processing retry queue...")
                        self.retry_queue.process_pending()

                except BackendError as e:
                    if e.is_banned:
                        # Banned validators should poll infrequently — the ban won't
                        # be lifted for a while and frequent polling wastes resources.
                        ban_sleep = 300  # 5 minutes
                        logging.warning(
                            f"Validator is banned: {e}. "
                            f"Sleeping {ban_sleep}s before retrying."
                        )
                        time.sleep(ban_sleep)
                    elif e.is_transient:
                        sleep_time = self.backoff.next()
                        logging.warning(f"Backend unavailable: {e}")
                        logging.info(f"Backing off for {sleep_time:.1f}s")
                        time.sleep(sleep_time)
                    elif e.is_at_capacity:
                        # AT_CAPACITY should back off with jitter - either we have a stuck
                        # run or there's a race condition we need to wait out
                        sleep_time = self.backoff.next()
                        logging.warning(
                            f"At capacity (current tracked run: {self._current_eval_run_id}): {e}"
                        )
                        logging.info(f"Backing off for {sleep_time:.1f}s")
                        time.sleep(sleep_time)
                    else:
                        logging.error(f"Non-transient backend error: {e}")
                        time.sleep(5)

                except (TimeoutError, ConnectionError, OSError) as e:
                    # Network/system errors - log and retry
                    logging.warning(
                        f"Network/system error in main loop: {type(e).__name__}: {e}"
                    )
                    self._current_eval_run_id = None
                    time.sleep(5)

                except (TypeError, AttributeError, KeyError, ValueError) as e:
                    # Programming errors - these indicate bugs, log with full traceback
                    logging.error(
                        f"Programming error in main loop: {type(e).__name__}: {e}"
                    )
                    traceback.print_exc()
                    self._current_eval_run_id = None
                    time.sleep(5)

                except Exception as e:
                    # Catch-all for unexpected errors - log type for debugging
                    logging.error(
                        f"Unexpected error in main loop ({type(e).__name__}): {e}"
                    )
                    traceback.print_exc()
                    self._current_eval_run_id = None
                    time.sleep(5)

        except KeyboardInterrupt:
            logging.info("Keyboard interrupt detected, shutting down...")
        finally:
            self.session_runtime.clear()
            self.session_server.stop()
            if watchdog is not None:
                watchdog.stop()
            weight_setter.stop()
            logging.info("Validator stopped.")

    def _run_environment_preflight_if_enabled(self) -> dict[str, Any] | None:
        """Run the default-off environment gate before claiming miner work."""

        if not self.config.environment_runtime_enabled:
            logging.info("Environment runtime feature flag is disabled")
            return None
        summary = run_environment_preflight(
            runtime=self.session_runtime,
            run_dir=self._eval_dir("environment-preflight"),
            # run_sandbox mounts the eval dir of the id it is given: the one the preflight writes its inputs to.
            sandbox_runner=lambda agent, _run_id, _problems: self.run_sandbox(agent, "environment-preflight"),
        )
        logging.info(
            f"Environment preflight passed: {json.dumps(summary, sort_keys=True)}"
        )
        return summary

    def _create_environment_sessions(
        self,
        work: ClaimWorkResponse,
        *,
        inference_access_token: str,
    ) -> tuple[Any, list[dict[str, Any]], dict[str, str], str]:
        """Load the claimed delivery and open one session per delivery task."""

        pack_sha256 = _claim_environment_binding(work)
        delivery_id = _claim_string(work, "delivery_id")
        if pack_sha256 is None or delivery_id is None:
            raise ValueError("claim is not bound to a world delivery (legacy work)")

        # Race work loads the race delivery, presigned only to validators holding
        # an active run on the race; other work loads the qualifying delivery.
        race_id = _claim_string(work, "race_id")
        fetch_kwargs = {
            "expected_delivery_id": delivery_id,
            "download_url_rewriter": _rewrite_localhost_url,
        }
        if race_id is not None:
            loaded = asyncio.run(
                env_pack_loader.fetch_and_validate_race_pack(
                    race_id,
                    pack_sha256,
                    self.config.backend_url,
                    self.wallet.hotkey,
                    **fetch_kwargs,
                )
            )
        else:
            loaded = asyncio.run(
                env_pack_loader.fetch_and_validate_pack(
                    pack_sha256, self.config.backend_url, self.wallet.hotkey, **fetch_kwargs
                )
            )
        if loaded is None:
            # The Backend classifies exactly these texts as ours, not the agent's (failure_classification
            # _PACK_LOAD_FAILURE): a bad or unreachable delivery must never count against an agent.
            if race_id is not None:
                raise RuntimeError(f"race pack race_id={race_id} pack={pack_sha256} failed validation")
            raise RuntimeError(f"environment pack {pack_sha256} failed validation")
        roster = claim_roster(loaded.pack, delivery_id, _claim_episode_nonces(work))

        # The registry uploads every pack index to the search server first. A search server that is down
        # or refuses an index is ours, never the agent's: fail with the Backend's pack-failure text.
        try:
            registry = session_registry.SessionRegistry(
                loaded.pack,
                episode_nonces=roster,
                search_client=session_registry.SearchServerClient(
                    self.config.search_server_url
                ),
                timeout=self.config.session_model_timeout,
                inference_access_token=inference_access_token,
                inference_stats_file=str(
                    self._simulator_inference_stats_file(str(work.eval_run_id))
                ),
            )
        except Exception as exc:
            logging.error(f"Search index install failed for delivery {delivery_id}: {exc}")
            if race_id is not None:
                raise RuntimeError(f"race pack race_id={race_id} pack={pack_sha256} failed validation") from exc
            raise RuntimeError(f"environment pack {pack_sha256} failed validation") from exc
        try:
            sessions = [registry.start(task_id) for task_id in roster]
            session_file = self._eval_dir(str(work.eval_run_id)) / (
                "environment_sessions.json"
            )
            session_file.write_text(
                json.dumps(
                    {"schema_version": "oro.session_bootstrap.v1", "sessions": sessions},
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            os.chmod(session_file, 0o444)
            self.session_runtime.install(registry)
        except PackRefused as exc:
            # The runtime refused the verified delivery's files (e.g. the catalog changed on this host):
            # ours, never the agent's, so fail with the text the Backend classifies as a pack failure.
            registry.close()
            if race_id is not None:
                raise RuntimeError(f"race pack race_id={race_id} pack={pack_sha256} failed validation") from exc
            raise RuntimeError(f"environment pack {pack_sha256} failed validation") from exc
        except Exception:
            registry.close()
            raise
        logging.info(
            f"Provisioned {len(sessions)} sessions for evaluation {work.eval_run_id} "
            f"(delivery={delivery_id})"
        )
        return registry, sessions, roster, delivery_id

    def _emit_episode_records(
        self,
        work: ClaimWorkResponse,
        delivery_id: str,
        task_families: dict[str, str],
        records: list[dict[str, Any]],
        inference_transcripts: dict[str, dict[str, Any]],
        key_exhausted: bool,
    ) -> None:
        env_pack_sha256 = _claim_environment_binding(work)
        if env_pack_sha256 is None:
            raise ValueError("environment binding disappeared during evaluation")
        submitted = asyncio.run(
            emit_finalized_results(
                backend_url=self.config.backend_url,
                validator_keypair=self.wallet.hotkey,
                env_pack_sha256=env_pack_sha256,
                eval_run_id=str(work.eval_run_id),
                delivery_id=delivery_id,
                task_families=task_families,
                results=records,
                inference_transcripts=inference_transcripts,
                key_exhausted=key_exhausted,
                download_url_rewriter=_rewrite_localhost_url,
            )
        )
        logging.info(
            f"Persisted episode results for {work.eval_run_id}: "
            f"{submitted.get('counts', {})}"
        )

    def _run_generated_evaluation(
        self,
        work: ClaimWorkResponse,
        agent_path: Path,
        *,
        inference_access_token: str,
        inference_provider: str,
        inference_base_url: str,
    ) -> _EvaluationCompletion | None:
        """Run the agent against the claimed delivery and grade every episode."""

        eval_run_id = work.eval_run_id
        eval_run_id_str = str(eval_run_id)
        # The Backend still keys episode results by the run problems' families.
        task_families = {
            str(problem["task_id"]): str(problem["family"])
            for problem in self.backend_client.get_run_problems(eval_run_id)
        }
        registry, sessions, roster, delivery_id = self._create_environment_sessions(
            work,
            inference_access_token=inference_access_token,
        )
        output_path = self._eval_dir(eval_run_id_str) / "output.jsonl"
        sandbox_finished = False

        def emit_with_transcripts(batch: list[dict[str, Any]]) -> None:
            transcripts = (
                load_inference_transcripts(
                    output_path, secret_values=(inference_access_token,)
                )
                if output_path.exists()
                else {}
            )
            if not sandbox_finished and any(
                str(record.get("session_id")) not in transcripts for record in batch
            ):
                raise RuntimeError("inference transcript is not ready")
            self._emit_episode_records(
                work,
                delivery_id,
                task_families,
                batch,
                transcripts,
                registry.key_exhausted.is_set(),
            )

        reporter = GeneratedProgressReporter(registry, emit_with_transcripts)
        emission_failure: Exception | None = None
        try:
            reporter.start()
            try:
                problem_file = self._eval_dir(eval_run_id_str) / "problems.jsonl"
                write_problem_file(problem_file, sessions)
                sandbox_output, sandbox_metadata = self.run_sandbox(
                    agent_path,
                    eval_run_id_str,
                    inference_access_token=inference_access_token,
                    inference_provider=inference_provider,
                    inference_base_url=inference_base_url,
                    stop_event=registry.key_exhausted,
                )
            finally:
                reporter.stop()
            registry.finish_all()

            reruns = 0

            def rerun(rerun_sessions: list[dict[str, Any]]) -> None:
                # A fresh eval dir holding only the agent and the new problems:
                # nothing the first attempt wrote is visible to the re-run.
                nonlocal reruns
                reruns += 1
                rerun_id = f"{eval_run_id_str}-rerun-{reruns}"
                rerun_dir = self._eval_dir(rerun_id)
                shutil.rmtree(rerun_dir)
                rerun_dir = self._eval_dir(rerun_id)
                rerun_agent = rerun_dir / "agent.py"
                rerun_agent.write_bytes(agent_path.read_bytes())
                write_problem_file(rerun_dir / "problems.jsonl", rerun_sessions)
                try:
                    self.run_sandbox(
                        rerun_agent,
                        rerun_id,
                        inference_access_token=inference_access_token,
                        inference_provider=inference_provider,
                        inference_base_url=inference_base_url,
                        stop_event=registry.key_exhausted,
                    )
                    # Keep every attempt's transcripts and usage in the run's own files.
                    for name in ("output.jsonl", "inference_stats.jsonl"):
                        append_attempt(
                            self._eval_dir(eval_run_id_str) / name,
                            rerun_dir / name,
                            MAX_SANDBOX_OUTPUT_BYTES,
                        )
                finally:
                    shutil.rmtree(rerun_dir, ignore_errors=True)

            if sandbox_output and not registry.key_exhausted.is_set():
                registry.rerun_environment_faults(rerun)
            sandbox_finished = True
            records = registry.terminal_results(final=True)
            try:
                reporter.flush(records)
            except Exception as exc:
                emission_failure = exc
        finally:
            reporter.stop()
            self.session_runtime.clear(registry)

        if registry.key_exhausted.is_set():
            # The miner's run key ran out mid-run and the sandbox stopped early.
            # Score the finished episodes; unfinished roster tasks count as zero.
            logging.info(
                "Miner inference key exhausted; scoring completed episodes only"
            )
            sandbox_metadata = dict(sandbox_metadata)
            sandbox_metadata["_miner_inference_key_exhausted"] = True
        elif not sandbox_output:
            self._complete_with_failure(
                eval_run_id,
                TerminalStatus.FAILED,
                "Sandbox execution failed",
                sandbox_metadata=sandbox_metadata,
            )
            return None
        try:
            score = aggregate_results(records, roster)
        except ValueError as exc:
            self._complete_with_failure(
                eval_run_id,
                TerminalStatus.FAILED,
                str(exc),
                sandbox_metadata=sandbox_metadata,
            )
            return None
        if emission_failure is not None:
            logging.warning(
                f"Episode result persistence failed for {eval_run_id_str}; scoring "
                f"is unaffected: {type(emission_failure).__name__}: {emission_failure}"
            )
        logging.info(
            f"Generated evaluation score: {score:.6f} across {len(roster)} tasks"
        )
        try:
            eval_dir = self._eval_dir(eval_run_id_str)
            output_stats = read_inference_stats(str(output_path))
            sidecar_stats = read_inference_stats(
                str(eval_dir / "inference_stats.jsonl")
            )
            # The runner-owned output snapshot survives even when the shared
            # append-only sidecar is absent at finalization. Prefer it per
            # episode so the same agent calls are never counted twice.
            agent_stats = {
                problem_id: output_stats.get(problem_id, usage)
                for problem_id, usage in sidecar_stats.items()
            }
            agent_stats.update(output_stats)
            simulator_stats = read_inference_stats(
                str(self._simulator_inference_stats_file(eval_run_id_str))
            )
            by_episode = summarize_episode_resource_usage(
                records,
                merge_inference_stats(agent_stats, simulator_stats),
                inference_provider,
            )
            agent_by_episode = summarize_episode_resource_usage(
                records,
                agent_stats,
                inference_provider,
            )
            agent_inference = summarize_agent_inference_usage(
                agent_stats,
                inference_provider,
            )
        except Exception:
            logging.warning(
                "Unable to collect shadow episode inference usage",
                exc_info=True,
            )
        else:
            sandbox_metadata = dict(sandbox_metadata)
            sandbox_metadata["_shadow_resource_usage"] = {
                "by_episode": by_episode,
                "agent_by_episode": agent_by_episode,
                "agent_inference": agent_inference,
            }
        return _EvaluationCompletion(
            score=score,
            score_components={"schema_version": GENERATED_SCORE_SCHEMA},
            sandbox_metadata=sandbox_metadata,
        )

    def run_evaluation_cycle(self, work: ClaimWorkResponse):
        """Execute a single evaluation cycle for claimed work.

        Args:
            work: ClaimWorkResponse from SDK.
        """
        eval_run_id = work.eval_run_id  # UUID from SDK
        eval_run_id_str = str(eval_run_id)  # String for file paths/logging

        inference_provider: Optional[str] = None
        inference_access_token: Optional[str] = None
        inference_base_url: Optional[str] = None
        if not isinstance(work.inference_token, Unset) and work.inference_token:
            inference_provider = work.inference_token.provider
            inference_access_token = work.inference_token.access_token
            inference_base_url = work.inference_token.base_url
            logging.info(
                f"Using miner's {inference_provider} token for {eval_run_id_str} "
                f"(base_url={inference_base_url})"
            )
        else:
            logging.warning(
                f"No miner inference token for {eval_run_id_str}, cannot run inference"
            )

        agent_path = None
        sandbox_metadata: SandboxMetadata | None = None

        # Step 0: Verify miner inference token is present and valid
        if (
            not inference_access_token
            or not inference_base_url
            or not inference_provider
        ):
            self._complete_with_failure(
                eval_run_id,
                TerminalStatus.FAILED,
                "Miner has no inference token — cannot fund inference",
            )
            return

        # Validate the token can actually make inference calls
        token_valid, token_reason = self._validate_inference_token(
            inference_access_token,
            inference_base_url,
            self._validation_model_for(inference_provider),
        )
        if not token_valid:
            self._complete_with_failure(
                eval_run_id, TerminalStatus.FAILED, token_reason
            )
            return

        # Start heartbeat manager only after token validation passes
        heartbeat_mgr = HeartbeatManager(
            backend_client=self.backend_client,
            eval_run_id=eval_run_id,
            interval_seconds=self.config.heartbeat_interval,
            service_versions=self.service_versions,
            resource_metrics_provider=collect_resource_metrics,
        )
        heartbeat_mgr.start()
        logging.info(f"Heartbeat manager started for {eval_run_id_str}")

        try:
            self.session_runtime.set_inference_grant(
                eval_run_id_str,
                inference_access_token,
                work.inference_token.expires_at.timestamp(),
            )
            # Start from an empty directory, even after a crashed earlier attempt.
            shutil.rmtree(self._eval_dir(eval_run_id_str))
            # Step 1: Download agent code
            agent_path = self.download_agent(work.code_download_url, eval_run_id_str)
            if not agent_path:
                self._complete_with_failure(
                    eval_run_id, TerminalStatus.FAILED, "Download failed"
                )
                return

            completion = self._run_generated_evaluation(
                work,
                agent_path,
                inference_access_token=inference_access_token,
                inference_provider=inference_provider,
                inference_base_url=inference_base_url,
            )
            if completion is None:
                return
            sandbox_metadata = completion.sandbox_metadata

            self._complete_run(
                eval_run_id=eval_run_id,
                status=TerminalStatus.SUCCESS,
                score=completion.score,
                score_components=completion.score_components,
                sandbox_metadata=completion.sandbox_metadata,
            )

        except Exception as e:
            logging.error(f"Evaluation cycle failed: {e}")
            traceback.print_exc()
            self._complete_with_failure(
                eval_run_id,
                TerminalStatus.FAILED,
                str(e),
                sandbox_metadata=sandbox_metadata,
            )
        finally:
            self.session_runtime.clear_inference_grant()
            heartbeat_mgr.stop()
            if not heartbeat_mgr.is_healthy():
                logging.warning(f"Heartbeat failures occurred during {eval_run_id_str}")

            # Cleanup per-evaluation directory
            eval_dir = self._eval_dir(eval_run_id_str)
            if eval_dir.exists():
                try:
                    shutil.rmtree(eval_dir)
                except OSError as e:
                    logging.debug(f"Cleanup failed for {eval_dir}: {e}")
            try:
                self._simulator_inference_stats_file(eval_run_id_str).unlink(
                    missing_ok=True
                )
            except OSError as e:
                logging.debug(f"Simulator stats cleanup failed: {e}")

    def _handle_completion_backend_error(
        self,
        e: BackendError,
        request: CompletionRequest,
        *,
        label: str,
    ) -> bool:
        """Handle standard BackendError outcomes; return True if handled."""
        eval_run_id = request.eval_run_id
        if e.is_run_already_complete:
            logging.info(f"Run {eval_run_id} already complete, skipping")
            return True
        if e.is_not_run_owner:
            logging.warning(f"Lost ownership of run {eval_run_id}, skipping")
            return True
        if e.is_eval_run_not_found:
            logging.warning(f"Run {eval_run_id} not found, skipping")
            return True
        if e.is_transient:
            logging.warning(f"Backend unavailable for {label}, queueing retry: {e}")
            self.retry_queue.add(request)
            return True
        return False

    def _complete_run(
        self,
        eval_run_id: UUID,
        status: TerminalStatus,
        score: float,
        score_components: Optional[Dict[str, Any]] = None,
        sandbox_metadata: Optional[SandboxMetadata] = None,
    ) -> None:
        """Complete an evaluation run, with retry queue fallback."""
        if score_components is None:
            score_components = {"schema_version": GENERATED_SCORE_SCHEMA}

        try:
            result = self.backend_client.complete_run(
                eval_run_id=eval_run_id,
                status=status,
                score=score,
                score_components=score_components,
                sandbox_metadata=sandbox_metadata,
            )
            logging.info(
                f"Completed {eval_run_id}: {result.status}, "
                f"eligible={result.agent_version_became_eligible}"
            )
        except BackendError as e:
            request = CompletionRequest(
                eval_run_id=eval_run_id,
                status=status,
                validator_score=score,
                score_components=score_components,
                sandbox_metadata=sandbox_metadata,
            )
            if not self._handle_completion_backend_error(e, request, label="complete"):
                logging.error(f"Non-transient error completing run {eval_run_id}: {e}")
                if e.status_code is not None:
                    self._complete_with_failure(
                        eval_run_id,
                        TerminalStatus.FAILED,
                        f"Completion rejected by Backend (HTTP {e.status_code})",
                        sandbox_metadata=sandbox_metadata,
                    )

    @staticmethod
    def _validation_model_for(provider: str) -> str:
        return validation_model_for(provider)

    @staticmethod
    def _validate_inference_token(
        access_token: str, base_url: str, model: str
    ) -> tuple[bool, str]:
        return validate_inference_token(access_token, base_url, model)

    def _complete_with_failure(
        self,
        eval_run_id: UUID,
        status: TerminalStatus,
        reason: str,
        sandbox_metadata: Optional[SandboxMetadata] = None,
    ) -> None:
        """Report a failed evaluation to Backend, with retry queue fallback."""
        logging.error(f"Evaluation {eval_run_id} failed: {reason}")
        logging.info(f"Reporting failure to Backend with status={status.value}...")
        try:
            result = self.backend_client.complete_run(
                eval_run_id=eval_run_id,
                status=status,
                failure_reason=reason,
                sandbox_metadata=sandbox_metadata,
            )
            logging.info(
                f"Successfully completed failed run {eval_run_id}: "
                f"status={result.status}, work_item_closed={result.work_item.is_closed}"
            )
        except BackendError as e:
            request = CompletionRequest(
                eval_run_id=eval_run_id,
                status=status,
                failure_reason=reason,
                sandbox_metadata=sandbox_metadata,
            )
            if not self._handle_completion_backend_error(
                e, request, label="failure report"
            ):
                logging.error(
                    f"Non-transient error reporting failure for {eval_run_id}: {e} "
                    f"(status_code={e.status_code}, error_code={e.error_code})"
                )
        except Exception as e:
            if sandbox_metadata is not None:
                logging.warning(f"Reporting failure without sandbox metadata: {e}")
                self._complete_with_failure(eval_run_id, status, reason)
                return
            logging.error(
                f"Unexpected error reporting failure to Backend: {type(e).__name__}: {e}"
            )


# Run the validator.
if __name__ == "__main__":
    validator = Validator()
    validator.run()
