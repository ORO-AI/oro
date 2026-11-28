"""Tests for local models (CompletionRequest only).

All other models (ClaimWorkResponse, HeartbeatResponse, etc.) are provided by
the oro-sdk and are tested within that package.
"""

from uuid import UUID

from oro_sdk.models.terminal_status import TerminalStatus

from validator.models import CompletionRequest


class TestCompletionRequest:
    """Tests for CompletionRequest - the only local model."""

    def test_to_dict(self):
        """Test serialization to dict for JSON persistence."""
        request = CompletionRequest(
            eval_run_id=UUID("12345678-1234-1234-1234-123456789012"),
            status=TerminalStatus.SUCCESS,
            validator_score=0.85,
            score_components={"schema_version": "oro.generated_run_score.v1"},
        )
        data = request.to_dict()
        assert data["eval_run_id"] == "12345678-1234-1234-1234-123456789012"
        assert data["terminal_status"] == "SUCCESS"
        assert data["validator_score"] == 0.85
        assert data["score_components"] == {"schema_version": "oro.generated_run_score.v1"}
        assert "results_s3_key" not in data

    def test_from_dict_ignores_legacy_keys(self):
        """Pre-existing on-disk retry queue JSON with results_s3_key still loads cleanly."""
        request = CompletionRequest.from_dict(
            {
                "eval_run_id": "12345678-1234-1234-1234-123456789012",
                "terminal_status": "SUCCESS",
                "validator_score": 0.7,
                "score_components": {"schema_version": "oro.generated_run_score.v1"},
                "results_s3_key": "logs/old.tar.gz",
                "unknown_legacy_field": True,
            }
        )
        assert request.eval_run_id == UUID("12345678-1234-1234-1234-123456789012")
        assert request.status == TerminalStatus.SUCCESS
        assert request.validator_score == 0.7
        assert request.score_components == {"schema_version": "oro.generated_run_score.v1"}
