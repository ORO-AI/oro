"""Inference token pre-flight validation with 401 propagation-lag backoff."""

from __future__ import annotations

import json
import os
import random
import threading
import time
from typing import Any

import requests
from bittensor.utils.btlogging import logging

# Inference-token 401 retry backoff base (seconds). Multiplied by
# (attempt + 1) * random.uniform(0.5, 1.5) per sleep. Validated at process
# start so a malformed override fails the container fast rather than silently
# unwinding a claimed run into STALE. Clamped to [0.1, 30.0] to bound sleep
# budget safely relative to the Backend lease window.
_TOKEN_401_BACKOFF_BASE_DEFAULT = 5.0
_TOKEN_401_BACKOFF_BASE_MIN = 0.1
_TOKEN_401_BACKOFF_BASE_MAX = 30.0


def parse_token_401_backoff_base() -> float:
    raw = os.environ.get("ORO_TOKEN_401_BACKOFF_BASE", "").strip()
    if not raw:
        return _TOKEN_401_BACKOFF_BASE_DEFAULT
    try:
        val = float(raw)
    except ValueError as exc:
        raise SystemExit(
            f"ORO_TOKEN_401_BACKOFF_BASE must be numeric (seconds), got {raw!r}"
        ) from exc
    if not (_TOKEN_401_BACKOFF_BASE_MIN <= val <= _TOKEN_401_BACKOFF_BASE_MAX):
        raise SystemExit(
            f"ORO_TOKEN_401_BACKOFF_BASE={val} out of range "
            f"[{_TOKEN_401_BACKOFF_BASE_MIN}, {_TOKEN_401_BACKOFF_BASE_MAX}]"
        )
    return val


TOKEN_401_BACKOFF_BASE = parse_token_401_backoff_base()


def validation_model_for(provider: str) -> str:
    """Pick a small model present on each provider for the smoke-test."""
    if provider == "chutes":
        return "Qwen/Qwen3-32B-TEE"
    if provider == "openrouter":
        return "openai/gpt-oss-20b"
    raise ValueError(f"unknown inference provider: {provider}")


def validate_inference_token(
    access_token: str,
    base_url: str,
    model: str,
    *,
    backoff_base: float | None = None,
) -> tuple[bool, str]:
    """Smoke-test a minted inference token with a 1-token completion.

    Catches both invalid tokens (401) and zero-balance accounts (402)
    against any OpenAI-compatible chat/completions endpoint. On transient
    errors (5xx, timeout, 429), returns ``(True, "")`` to avoid failing runs
    unnecessarily.

    A freshly-minted scoped token can return 401 briefly while the provider
    propagates the newly-created key, so 401 is retried with linear-scaled
    jittered backoff before failing the run.
    """
    max_401_retries = 5
    base = TOKEN_401_BACKOFF_BASE if backoff_base is None else backoff_base
    jitter_low, jitter_high = 0.5, 1.5

    url = f"{base_url.rstrip('/')}/chat/completions"
    for attempt in range(max_401_retries + 1):
        try:
            resp = requests.post(
                url,
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1,
                },
                timeout=15,
            )
            if resp.status_code == 200:
                return True, ""
            if resp.status_code == 401:
                try:
                    body = (resp.text or "")[:500]
                except Exception:
                    body = ""
                if attempt < max_401_retries:
                    sleep_for = (
                        base * (attempt + 1) * random.uniform(jitter_low, jitter_high)
                    )
                    logging.warning(
                        f"Inference token 401 (attempt {attempt + 1}/"
                        f"{max_401_retries + 1}) — likely provider "
                        f"key-propagation lag, retrying in {sleep_for:.1f}s "
                        f"body={body!r}"
                    )
                    time.sleep(sleep_for)
                    continue
                logging.warning(
                    f"Inference token 401 on final attempt "
                    f"({max_401_retries + 1}/{max_401_retries + 1}), "
                    f"giving up — body={body!r}"
                )
                return False, "Inference token invalid or expired (HTTP 401)"
            if resp.status_code == 402:
                detail = resp.json().get("detail", {})
                msg = (
                    detail.get("message", str(detail))
                    if isinstance(detail, dict)
                    else str(detail)
                )
                return False, f"Inference account has no credits ({msg})"
            if resp.status_code == 429:
                return True, ""
            logging.warning(
                "Inference token validation inconclusive: status=%s url=%s",
                resp.status_code,
                url,
            )
            return True, ""
        except Exception as exc:
            logging.warning(
                "Inference token validation error against %s: %s", url, exc
            )
            return True, ""

    return False, "Inference token invalid or expired (HTTP 401)"


def key_spend_budget(access_token: str, base_url: str) -> float | None:
    """The run key's remaining spend limit in USD, as OpenRouter reports it (``GET /key``).

    ``None`` when the key has no limit or the lookup fails: the run then ends only when
    the key itself is refused.
    """
    try:
        resp = requests.get(
            f"{base_url.rstrip('/')}/key",
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=15,
        )
        resp.raise_for_status()
        remaining = resp.json()["data"]["limit_remaining"]
        return None if remaining is None else float(remaining)
    except Exception as exc:
        logging.warning(f"Inference key limit lookup failed: {type(exc).__name__}")
        return None


def reconcile_key_spend(registry: Any, access_token: str, base_url: str, done: threading.Event, interval: float = 10.0) -> None:
    """Until ``done``, add to the run's spend what the provider settled on its key beyond the proxy's reports."""
    while not done.wait(interval):
        remaining = key_spend_budget(access_token, base_url)
        if remaining is not None:
            registry.record_settled(registry.spend_budget_usd - remaining)


def log_cost_cutoff(registry: Any, run_id: str, access_token: str, base_url: str, settle: float = 30.0) -> None:
    """Log the run's ``cost_cutoff`` line, with what the provider finally billed its key.

    The key is read ``settle`` seconds after the last reported call, once the provider has settled it, and
    before the run completes and its key is disabled.
    """
    final_billed = None
    if registry.spend_budget_usd is not None:
        time.sleep(max(0.0, registry.last_report_at + settle - time.monotonic()))
        remaining = key_spend_budget(access_token, base_url)
        if remaining is not None:
            final_billed = round(registry.spend_budget_usd - remaining, 4)
    fields = {"run": run_id, **registry.cost_cutoff_fields(final_billed)}
    logging.info("cost_cutoff " + " ".join(f"{key}={json.dumps(value)}" for key, value in fields.items()))
