"""Tests for Validator._validate_inference_token and _validation_model_for."""

import os
import sys
import types
from unittest.mock import MagicMock, patch

import pytest
import requests


def _stub_bittensor_core():
    """Stub out bittensor.core.subtensor so validator.main can be imported."""
    if "bittensor.core.subtensor" not in sys.modules:
        bt_core = sys.modules.setdefault(
            "bittensor.core", types.ModuleType("bittensor.core")
        )
        subtensor_mod = types.ModuleType("bittensor.core.subtensor")
        subtensor_mod.Subtensor = MagicMock()
        sys.modules["bittensor.core.subtensor"] = subtensor_mod
        bt_core.subtensor = subtensor_mod


_stub_bittensor_core()

from validator.main import Validator  # noqa: E402
import threading  # noqa: E402

import time  # noqa: E402

from validator.token_validator import key_spend_budget, log_cost_cutoff, reconcile_key_spend  # noqa: E402


class TestValidationModelFor:
    def test_chutes_returns_expected_model(self):
        assert Validator._validation_model_for("chutes") == "Qwen/Qwen3-32B-TEE"

    def test_openrouter_returns_expected_model(self):
        assert Validator._validation_model_for("openrouter") == "openai/gpt-oss-20b"

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="unknown inference provider"):
            Validator._validation_model_for("unknown_provider")


class TestValidateInferenceToken:
    def _mock_resp(self, status_code: int, json_body: dict | None = None):
        mock = MagicMock()
        mock.status_code = status_code
        if json_body is not None:
            mock.json.return_value = json_body
        return mock

    def test_200_returns_valid(self):
        with patch("validator.token_validator.requests.post", return_value=self._mock_resp(200)):
            ok, reason = Validator._validate_inference_token(
                "tok", "https://llm.chutes.ai/v1", "Qwen/Qwen3-32B-TEE"
            )
        assert ok is True
        assert reason == ""

    def test_401_persists_fails_after_retries(self):
        # A genuinely-bad key stays 401 through every attempt → fails fast.
        # Retries the token smoke-test on 401 to absorb key-propagation lag.
        with (
            patch("validator.token_validator.time.sleep") as mock_sleep,
            patch(
                "validator.token_validator.requests.post", return_value=self._mock_resp(401)
            ) as mock_post,
        ):
            ok, reason = Validator._validate_inference_token(
                "tok", "https://llm.chutes.ai/v1", "Qwen/Qwen3-32B-TEE"
            )
        assert ok is False
        assert "401" in reason
        assert mock_post.call_count == 6  # 1 initial + 5 retries
        assert mock_sleep.call_count == 5

    def test_401_then_200_retries_and_passes(self):
        # A freshly-minted key that 401s from propagation lag, then goes live.
        with (
            patch("validator.token_validator.time.sleep") as mock_sleep,
            patch(
                "validator.token_validator.requests.post",
                side_effect=[self._mock_resp(401), self._mock_resp(200)],
            ) as mock_post,
        ):
            ok, reason = Validator._validate_inference_token(
                "tok", "https://llm.chutes.ai/v1", "Qwen/Qwen3-32B-TEE"
            )
        assert ok is True
        assert reason == ""
        assert mock_post.call_count == 2
        assert mock_sleep.call_count == 1

    def test_401_retry_uses_exponential_backoff_with_jitter(self):
        # Verify per-attempt sleep matches the shipped default at
        # jitter=1.0. Pin the literal sequence — env is explicitly
        # cleared so any runner with ORO_TOKEN_401_BACKOFF_BASE
        # exported still asserts the default constant.
        sleeps: list[float] = []
        with (
            patch("validator.token_validator.TOKEN_401_BACKOFF_BASE", 5.0),
            patch("validator.token_validator.time.sleep", side_effect=sleeps.append),
            patch("validator.token_validator.random.uniform", return_value=1.0),
            patch(
                "validator.token_validator.requests.post", return_value=self._mock_resp(401)
            ),
        ):
            Validator._validate_inference_token(
                "tok", "https://llm.chutes.ai/v1", "Qwen/Qwen3-32B-TEE"
            )
        assert sleeps == [5.0, 10.0, 15.0, 20.0, 25.0]

    def test_401_backoff_base_env_override(self):
        # Verify a valid override reaches the retry math. Pin jitter to
        # 1.0 so sleeps map 1:1 onto base * (i + 1).
        sleeps: list[float] = []
        with (
            patch("validator.token_validator.TOKEN_401_BACKOFF_BASE", 2.0),
            patch("validator.token_validator.time.sleep", side_effect=sleeps.append),
            patch("validator.token_validator.random.uniform", return_value=1.0),
            patch(
                "validator.token_validator.requests.post", return_value=self._mock_resp(401)
            ),
        ):
            Validator._validate_inference_token(
                "tok", "https://llm.chutes.ai/v1", "Qwen/Qwen3-32B-TEE"
            )
        assert sleeps == [2.0, 4.0, 6.0, 8.0, 10.0]

    def test_backoff_base_parse_defaults_when_unset(self):
        from validator.token_validator import parse_token_401_backoff_base as _parse_token_401_backoff_base

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ORO_TOKEN_401_BACKOFF_BASE", None)
            assert _parse_token_401_backoff_base() == 5.0

    def test_backoff_base_parse_accepts_valid(self):
        from validator.token_validator import parse_token_401_backoff_base as _parse_token_401_backoff_base

        with patch.dict(os.environ, {"ORO_TOKEN_401_BACKOFF_BASE": "3.5"}):
            assert _parse_token_401_backoff_base() == 3.5

    def test_backoff_base_parse_rejects_non_numeric(self):
        from validator.token_validator import parse_token_401_backoff_base as _parse_token_401_backoff_base

        with patch.dict(os.environ, {"ORO_TOKEN_401_BACKOFF_BASE": "5s"}):
            with pytest.raises(SystemExit, match="must be numeric"):
                _parse_token_401_backoff_base()

    def test_backoff_base_parse_rejects_negative(self):
        from validator.token_validator import parse_token_401_backoff_base as _parse_token_401_backoff_base

        with patch.dict(os.environ, {"ORO_TOKEN_401_BACKOFF_BASE": "-5"}):
            with pytest.raises(SystemExit, match="out of range"):
                _parse_token_401_backoff_base()

    def test_backoff_base_parse_rejects_zero(self):
        from validator.token_validator import parse_token_401_backoff_base as _parse_token_401_backoff_base

        with patch.dict(os.environ, {"ORO_TOKEN_401_BACKOFF_BASE": "0"}):
            with pytest.raises(SystemExit, match="out of range"):
                _parse_token_401_backoff_base()

    def test_backoff_base_parse_rejects_above_cap(self):
        from validator.token_validator import parse_token_401_backoff_base as _parse_token_401_backoff_base

        with patch.dict(os.environ, {"ORO_TOKEN_401_BACKOFF_BASE": "50"}):
            with pytest.raises(SystemExit, match="out of range"):
                _parse_token_401_backoff_base()

    def test_401_retry_jitter_bounds(self):
        # Verify jitter multiplier is drawn from [0.5, 1.5]. A
        # too-narrow range defeats the point of spreading the mint burst.
        with (
            patch("validator.token_validator.time.sleep"),
            patch("validator.token_validator.random.uniform") as mock_uniform,
            patch(
                "validator.token_validator.requests.post", return_value=self._mock_resp(401)
            ),
        ):
            mock_uniform.return_value = 1.0
            Validator._validate_inference_token(
                "tok", "https://llm.chutes.ai/v1", "Qwen/Qwen3-32B-TEE"
            )
        for call in mock_uniform.call_args_list:
            low, high = call.args
            assert 0.5 <= low < high <= 1.5

    def test_402_returns_invalid_with_message(self):
        json_body = {"detail": {"message": "insufficient balance"}}
        with patch(
            "validator.token_validator.requests.post",
            return_value=self._mock_resp(402, json_body),
        ):
            ok, reason = Validator._validate_inference_token(
                "tok", "https://llm.chutes.ai/v1", "Qwen/Qwen3-32B-TEE"
            )
        assert ok is False
        assert "insufficient balance" in reason

    def test_429_returns_valid(self):
        with patch("validator.token_validator.requests.post", return_value=self._mock_resp(429)):
            ok, reason = Validator._validate_inference_token(
                "tok", "https://llm.chutes.ai/v1", "Qwen/Qwen3-32B-TEE"
            )
        assert ok is True
        assert reason == ""

    def test_5xx_returns_valid(self):
        with patch("validator.token_validator.requests.post", return_value=self._mock_resp(503)):
            ok, reason = Validator._validate_inference_token(
                "tok", "https://llm.chutes.ai/v1", "Qwen/Qwen3-32B-TEE"
            )
        assert ok is True
        assert reason == ""

    def test_exception_returns_valid(self):
        with patch(
            "validator.token_validator.requests.post", side_effect=Exception("connection refused")
        ):
            ok, reason = Validator._validate_inference_token(
                "tok", "https://llm.chutes.ai/v1", "Qwen/Qwen3-32B-TEE"
            )
        assert ok is True
        assert reason == ""

    def test_url_built_from_base_url(self):
        mock_resp = self._mock_resp(200)
        with patch("validator.token_validator.requests.post", return_value=mock_resp) as mock_post:
            Validator._validate_inference_token(
                "tok", "https://llm.chutes.ai/v1", "Qwen/Qwen3-32B-TEE"
            )
        args, kwargs = mock_post.call_args
        assert args[0] == "https://llm.chutes.ai/v1/chat/completions"

    def test_url_strips_trailing_slash(self):
        mock_resp = self._mock_resp(200)
        with patch("validator.token_validator.requests.post", return_value=mock_resp) as mock_post:
            Validator._validate_inference_token(
                "tok", "https://llm.chutes.ai/v1/", "Qwen/Qwen3-32B-TEE"
            )
        args, kwargs = mock_post.call_args
        assert args[0] == "https://llm.chutes.ai/v1/chat/completions"

    def test_validate_inference_token_against_openrouter(self):
        """Verify the validator can smoke-test an OR-style endpoint."""
        mock_resp = self._mock_resp(200)
        with patch("validator.token_validator.requests.post", return_value=mock_resp) as mock_post:
            ok, reason = Validator._validate_inference_token(
                "sk-or-test", "https://openrouter.ai/api/v1", "openai/gpt-oss-20b"
            )

        assert ok is True
        assert reason == ""
        args, kwargs = mock_post.call_args
        assert args[0] == "https://openrouter.ai/api/v1/chat/completions"
        assert kwargs["json"]["model"] == "openai/gpt-oss-20b"


@pytest.mark.parametrize(
    ("reply", "budget"),
    [
        ({"data": {"limit": 5, "usage": 0.01, "limit_remaining": 4.99}}, 4.99),
        ({"data": {"limit": 2, "usage": 0, "limit_remaining": 2}}, 2.0),
        ({"data": {"limit": None, "limit_remaining": None}}, None),  # an unlimited key
        ({"data": {"limit_remaining": "n/a"}}, None),
        ({"error": "unexpected"}, None),
        (requests.ConnectionError("down"), None),
    ],
)
def test_key_spend_budget_is_the_keys_remaining_limit(reply, budget):
    resp = MagicMock()
    resp.json.return_value = reply
    with patch("validator.token_validator.requests.get", return_value=resp, side_effect=(
        reply if isinstance(reply, Exception) else None
    )) as get:
        assert key_spend_budget("sk-or-run", "https://openrouter.ai/api/v1/") == budget
    assert get.call_args.args[0] == "https://openrouter.ai/api/v1/key"
    assert get.call_args.kwargs["headers"] == {"Authorization": "Bearer sk-or-run"}


def test_reconcile_reports_the_spend_settled_since_the_start_until_done():
    done = threading.Event()
    registry = MagicMock(spend_budget_usd=5.0)
    readings = iter([4.0, None, 1.5])

    def remaining(token, base_url):
        value = next(readings, None)
        if value == 1.5:
            done.set()
        return value

    with patch("validator.token_validator.key_spend_budget", side_effect=remaining) as lookup:
        reconcile_key_spend(registry, "sk-or-run", "https://openrouter.ai/api/v1", done, interval=0)

    assert lookup.call_count == 3  # a failed lookup is skipped, not counted
    assert [c.args for c in registry.record_settled.call_args_list] == [(1.0,), (3.5,)]


@pytest.mark.parametrize(("budget", "remaining", "final_billed"), [(5.0, -0.0312, 5.0312), (5.0, None, None), (None, 1.0, None)])
def test_the_cutoff_line_reads_the_final_bill_once_the_last_call_settles(budget, remaining, final_billed):
    registry = MagicMock(spend_budget_usd=budget, last_report_at=time.monotonic())
    registry.cost_cutoff_fields.side_effect = lambda billed: {"final_billed": billed, "early": False}
    read_at = []

    def lookup(token, base_url):
        read_at.append(time.monotonic())
        return remaining

    with patch("validator.token_validator.key_spend_budget", side_effect=lookup), \
            patch("validator.token_validator.logging.info") as info:
        log_cost_cutoff(registry, "r1", "sk-or-run", "https://openrouter.ai/api/v1", settle=0.2)

    assert [t - registry.last_report_at >= 0.2 for t in read_at] == ([True] if budget else [])
    final = "null" if final_billed is None else final_billed
    info.assert_called_once_with(f'cost_cutoff run="r1" final_billed={final} early=false')
