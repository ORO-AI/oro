"""Unit tests for build_result_envelope sandbox output shape."""

from typing import List, Optional

from src.agent.sandbox_executor import ExecutionResult, build_result_envelope
from src.agent.sandbox_status import SandboxProblemStatus


def _make_result(
    success: bool,
    dialogue: Optional[List],
    execution_time: float,
    status: SandboxProblemStatus = SandboxProblemStatus.SUCCESS,
    error: Optional[str] = None,
    proxy_calls: Optional[List] = None,
    include_private_usage: bool = False,
) -> ExecutionResult:
    return ExecutionResult(
        query="find a laptop",
        success=success,
        result=dialogue,
        error=error,
        execution_time=execution_time,
        problem_id="11111111-1111-1111-1111-111111111111",
        status=status,
        proxy_calls=proxy_calls,
        include_private_usage=include_private_usage,
    )


class TestBuildResultEnvelopeFormat:
    def test_execution_time_recorded_at_envelope_level_without_mutating_dialogue(self):
        dialogue = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"},
        ]
        envelope = build_result_envelope(
            _make_result(success=True, dialogue=dialogue, execution_time=4.25)
        )
        assert envelope["execution_time"] == 4.25
        assert envelope["dialogue"] == dialogue

    def test_shadow_proxy_calls_excludes_attempt_entries(self):
        proxy_calls = [
            {"kind": "attempt", "path": "/inference/chat/completions", "status_code": 200},
            {"kind": "summary", "path": "/inference/chat/completions", "status_code": 200},
        ]
        envelope = build_result_envelope(
            _make_result(
                success=True,
                dialogue=[{"role": "assistant", "content": "ok"}],
                execution_time=1.5,
                proxy_calls=proxy_calls,
                include_private_usage=True,
            )
        )
        assert envelope["_shadow_proxy_calls"] == [proxy_calls[1]]

    def test_failure_emits_envelope_with_null_dialogue(self):
        envelope = build_result_envelope(
            _make_result(
                success=False,
                dialogue=None,
                execution_time=1.0,
                status=SandboxProblemStatus.FAILED,
                error="boom",
            )
        )
        assert isinstance(envelope, dict)
        assert envelope["status"] == "FAILED"
        assert envelope["dialogue"] is None
