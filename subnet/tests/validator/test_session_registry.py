"""World sessions in the validator: start, steps, idempotent replay, finish, grading and outside clients."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from pathlib import Path

import pytest
import requests
from oro_env_runtime import models

from subnet.tests.world_pack_fixture import StubModelClient, StubSearchClient, load_world_pack
from validator import session_registry
from validator.session_registry import (
    VALIDATOR_CALLER_HEADER,
    VALIDATOR_CALLER_SECRET,
    AgentInferenceBudgetError,
    HarnessExecutionError,
    InferenceProviderError,
    InvalidSessionError,
    ProxyModelClient,
    SearchServerClient,
    SessionRegistry,
)

NONCES = {"t1": "nonce-1", "t2": "nonce-2"}


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    return load_world_pack(tmp_path_factory.mktemp("world"))


@pytest.fixture
def clients():
    return StubModelClient(), StubSearchClient()


# Every test on this fixture holds with the cost cutoff off and in shadow: neither changes a run's outcome.
@pytest.fixture(params=["off", "shadow"])
def registry(pack, clients, request):
    with SessionRegistry(pack, episode_nonces=NONCES, model_client=clients[0], search_client=clients[1],
                         cost_cutoff_mode=request.param) as reg:
        yield reg


def _call(session_id: str, step: int, name: str, **args) -> dict:
    return {"session_id": session_id, "step": step, "action": {"name": name, "args": args}}


def test_start_returns_binding_and_an_openai_tool_policy_view(registry, pack) -> None:
    started = registry.start("t1", session_id="s1")

    assert started["session_id"] == "s1" and started["binding"] == {"session_id": "s1"}
    view = started["policy_view"]
    assert set(view) == {"query", "opening", "tools", "max_steps", "finished"}
    assert view["query"] == "Buy the item for t1."
    assert view["opening"] == {"greeting": "hello"}
    assert view["max_steps"] == pack.limits["max_steps"] and view["finished"] is False
    assert [t["type"] for t in view["tools"]] == ["function"] * 3
    assert [t["function"]["name"] for t in view["tools"]] == ["find", "ask", "buy"]
    assert set(view["tools"][0]["function"]) == {"name", "description", "parameters"}  # no handler ids


def test_policy_view_max_steps_is_the_tasks_own_limit_where_the_pack_states_one(tmp_path, clients) -> None:
    """A pack with per-task step budgets states each task's limit in its params (``max_steps``); policy_view serves
    that, not the pack-wide ceiling. A task without one, or a value outside 1..ceiling, gets the ceiling, as older
    packs do."""
    tasks = {"t1": {"greeting": "hello", "max_steps": 3}, "t2": {"greeting": "hi there"}}
    pack = load_world_pack(tmp_path, max_steps=6, tasks=tasks)
    with SessionRegistry(pack, episode_nonces=NONCES, model_client=clients[0], search_client=clients[1]) as reg:
        assert reg.start("t1")["policy_view"]["max_steps"] == 3
        assert reg.start("t2")["policy_view"]["max_steps"] == 6
    for bad in (0, 7, True, "3"):
        assert session_registry._task_max_steps({"params": {"max_steps": bad}}, 6) == 6


def test_start_rejects_unknown_tasks_missing_nonces_and_duplicate_sessions(pack, clients) -> None:
    with SessionRegistry(pack, episode_nonces={"t1": "n"}, model_client=clients[0], search_client=clients[1]) as reg:
        with pytest.raises(KeyError):
            reg.start("nope")
        with pytest.raises(ValueError, match="no episode nonce"):
            reg.start("t2")
        reg.start("t1", session_id="dup")
        with pytest.raises(InvalidSessionError):
            reg.start("t1", session_id="dup")


def test_indexes_are_uploaded_and_search_reaches_the_search_client(registry, pack, clients) -> None:
    index_id = pack.indexes["title"]["id"]
    assert index_id in clients[1].titles

    sid = registry.start("t1")["session_id"]
    result = registry.call(_call(sid, 1, "find", query="mug"))

    assert result == {"observation": {"ok": True, "ids": ["a", "b"]}, "finished": False, "step": 1, "replayed": False}
    assert clients[1].calls == [(index_id, "mug", {"k": 5})]


def test_a_correct_episode_is_graded_with_the_claim_nonce(registry, clients) -> None:
    sid = registry.start("t1")["session_id"]
    ask = registry.call(_call(sid, 1, "ask", text="which colour?"))
    buy = registry.call(_call(sid, 2, "buy", id="a"))

    assert ask["observation"] == {"reply": "I want the red one."}
    assert clients[0].calls[0][:2] == ("complete", "shopper-model")
    assert buy["finished"] is True and buy["step"] == 2
    with pytest.raises(InvalidSessionError, match="finished"):
        registry.call(_call(sid, 3, "find", query="mug"))

    [record] = registry.terminal_results()
    assert set(record) >= {"task_id", "session_id", "episode_nonce", "ledger", "verdict", "call_trace", "steps"}
    assert (record["task_id"], record["session_id"], record["episode_nonce"], record["steps"]) == ("t1", sid, "nonce-1", 2)
    assert record["verdict"]["score"] == 1.0 and record["verdict"]["category"] is None
    assert record["error"] is None
    episode = record["ledger"]["episode"]
    assert episode[0]["episode_nonce"] == "nonce-1" and episode[-1]["reason"] == "order"
    assert [(t["tool"], t["step"]) for t in record["call_trace"]] == [("ask", 1), ("buy", 2)]
    assert all(t["elapsed_ms"] >= 0 for t in record["call_trace"])
    assert registry.terminal_results() == [record]  # graded once, then cached


def test_replay_by_step_is_idempotent_and_bound_to_the_action(registry) -> None:
    sid = registry.start("t1")["session_id"]
    first = registry.call(_call(sid, 1, "find", query="red"))
    again = registry.call(_call(sid, 1, "find", query="red"))

    assert again == {**first, "replayed": True}
    with pytest.raises(InvalidSessionError, match="different action"):
        registry.call(_call(sid, 1, "find", query="blue"))
    with pytest.raises(InvalidSessionError, match="expected 2, got 3"):
        registry.call(_call(sid, 3, "find", query="blue"))
    assert registry.call(_call(sid, 2, "find", query="blue"))["step"] == 2


def test_grouped_actions_run_as_consecutive_steps_and_stop_at_finish(registry) -> None:
    sid = registry.start("t2")["session_id"]
    envelope = {"session_id": sid, "step": 1, "actions": [
        {"name": "find", "args": {"query": "blue"}},
        {"name": "buy", "args": {"id": "b"}},
        {"name": "find", "args": {"query": "red"}},  # never runs: the episode finished
    ]}
    result = registry.call(envelope)

    assert result["step"] == 2 and result["finished"] is True
    assert result["observations"] == [{"ok": True, "ids": ["b"]}, {"submitted": "b"}]
    assert result["observation"] == {"submitted": "b"}
    assert registry.call(envelope)["replayed"] is True
    [record] = registry.terminal_results()
    assert record["verdict"]["score"] == 1.0


def test_finish_all_stops_unfinished_episodes_and_seals_the_registry(registry) -> None:
    sid = registry.start("t1")["session_id"]
    idle = registry.start("t2")["session_id"]
    registry.call(_call(sid, 1, "find", query="mug"))
    assert registry.terminal_results() == []

    registry.finish_all()

    records = {r["session_id"]: r for r in registry.terminal_results()}
    assert set(records) == {sid, idle}
    for record in records.values():
        assert record["ledger"]["episode"][-1]["reason"] == "stopped"
        assert record["verdict"]["category"] == "did not finish"
    with pytest.raises(InvalidSessionError, match="finalized"):
        registry.call(_call(sid, 2, "find", query="mug"))
    with pytest.raises(RuntimeError):
        registry.start("t1")


def test_wall_seconds_runs_from_the_first_call_to_the_close(registry, monkeypatch) -> None:
    clock = iter([100.0, 103.5, 110.0, 200.0])  # first call, its close; first call, forced stop
    monkeypatch.setattr(session_registry, "time", SimpleNamespace(monotonic=lambda: next(clock), perf_counter=time.perf_counter))
    done = registry.start("t1")["session_id"]
    registry.call(_call(done, 1, "buy", id="a"))
    stopped = registry.start("t2")["session_id"]
    registry.call(_call(stopped, 1, "find", query="mug"))
    registry.finish_all()

    records = {r["session_id"]: r for r in registry.terminal_results()}
    assert records[done]["wall_seconds"] == 3.5
    assert records[stopped]["wall_seconds"] == 90.0


def test_a_never_started_episode_lasts_zero_seconds(registry) -> None:
    registry.start("t1")
    registry.finish_all()

    [record] = registry.terminal_results()
    assert record["wall_seconds"] == 0.0 and record["steps"] == 0


def test_envelope_validation(registry) -> None:
    sid = registry.start("t1")["session_id"]
    with pytest.raises(InvalidSessionError, match="unknown session_id"):
        registry.call(_call("forged", 1, "find", query="x"))
    with pytest.raises(InvalidSessionError, match="task_id"):
        registry.call({**_call(sid, 1, "find", query="x"), "task_id": "t2"})
    with pytest.raises(ValueError, match="step"):
        registry.call(_call(sid, 0, "find", query="x"))
    with pytest.raises(ValueError, match="exactly one"):
        registry.call({"session_id": sid, "step": 1})
    with pytest.raises(ValueError, match="actions must be"):
        registry.call({"session_id": sid, "step": 1, "actions": []})
    # Tool-level mistakes are observations, not transport errors.
    bad = registry.call(_call(sid, 1, "find", query=3))
    assert bad["observation"]["error"] == "invalid_arguments"
    assert registry.call(_call(sid, 2, "nope"))["observation"] == {"error": "unknown_tool"}


def test_a_runtime_failure_quarantines_the_session_without_a_verdict(registry, monkeypatch) -> None:
    sid = registry.start("t1")["session_id"]
    state = registry._sessions[sid]
    monkeypatch.setattr(state.session, "step", lambda *_a: (_ for _ in ()).throw(OSError("worker died")))

    with pytest.raises(HarnessExecutionError, match="quarantined"):
        registry.call(_call(sid, 1, "find", query="x"))
    with pytest.raises(InvalidSessionError, match="quarantined"):
        registry.call(_call(sid, 1, "find", query="x"))

    registry.finish_all()
    [record] = registry.terminal_results()
    assert record["verdict"] is None and record["error"] == "runtime step failed: OSError"
    assert "worker died" not in json.dumps(record)


def test_deeply_nested_arguments_are_an_invalid_step_not_a_voided_episode(registry) -> None:
    sid = registry.start("t1")["session_id"]
    deep: object = "x"
    for _ in range(950):  # parses as JSON, but would overflow the runtime's recursive check
        deep = {"q": deep}

    result = registry.call({"session_id": sid, "step": 1, "action": {"name": "find", "args": deep}})
    buy = registry.call(_call(sid, 2, "buy", id="a"))

    assert result["observation"]["error"] == "invalid_arguments" and result["finished"] is False
    assert buy["finished"] is True
    [record] = registry.terminal_results()
    assert record["error"] is None and record["verdict"]["score"] == 1.0
    action = next(r for r in record["ledger"]["episode"] if r["kind"] == "action")
    assert action["args"] == session_registry.TOO_DEEP


@pytest.mark.parametrize("args", [{"query": "\ud800"}, {"q": [{"\udfff": 1}]}])
def test_arguments_that_are_not_utf8_are_an_invalid_step_not_a_voided_episode(registry, args) -> None:
    sid = registry.start("t1")["session_id"]

    result = registry.call({"session_id": sid, "step": 1, "action": {"name": "find", "args": args}})
    buy = registry.call(_call(sid, 2, "buy", id="a"))

    assert result["observation"]["error"] == "invalid_arguments" and result["finished"] is False
    assert buy["finished"] is True
    [record] = registry.terminal_results()
    assert record["error"] is None and record["verdict"]["score"] == 1.0
    action = next(r for r in record["ledger"]["episode"] if r["kind"] == "action")
    assert action["args"] == session_registry.NOT_UTF8
    json.dumps(record).encode()


def test_a_tool_name_that_is_not_utf8_is_an_unknown_tool(registry) -> None:
    sid = registry.start("t1")["session_id"]

    result = registry.call({"session_id": sid, "step": 1, "action": {"name": "buy\ud800", "args": {}}})
    registry.call(_call(sid, 2, "buy", id="a"))

    assert result["observation"]["error"] == "unknown_tool" and result["finished"] is False
    [record] = registry.terminal_results()
    assert record["error"] is None and record["verdict"]["score"] == 1.0
    serialized = json.dumps(record, ensure_ascii=False)
    assert "\ud800" not in serialized and "buy\\ud800" not in json.dumps(record)
    serialized.encode()


def _faulting_grader(monkeypatch, faults: int) -> None:
    """The runtime's grader, returning an environment-fault verdict for the first ``faults`` gradings."""

    real, left = session_registry.runtime_session.grade_episode, [faults]

    def grade(pack, ledger, read):
        verdict = real(pack, ledger, read)
        if left[0]:
            left[0] -= 1
            verdict = {**verdict, "score": None, "category": "environment fault", "flags": ["environment_fault"]}
        return verdict

    monkeypatch.setattr(session_registry.runtime_session, "grade_episode", grade)


def _play_buy(registry):
    def run(sessions):
        for started in sessions:
            registry.call(_call(started["session_id"], 1, "buy", id="a"))
        return sessions

    return run


def test_an_environment_fault_reruns_the_episode_with_the_same_nonce(registry, monkeypatch) -> None:
    _faulting_grader(monkeypatch, faults=1)
    first = registry.start("t1")["session_id"]
    registry.call(_call(first, 1, "buy", id="a"))
    registry.finish_all()

    assert registry.terminal_results() == []  # held back: never reported as a score
    assert registry.environment_faults() == ["t1"]
    reruns = []
    registry.rerun_environment_faults(lambda sessions: reruns.append(_play_buy(registry)(sessions)))

    [[rerun]] = reruns
    [record] = registry.terminal_results()
    assert rerun["session_id"] != first and record["session_id"] == rerun["session_id"]
    assert record["episode_nonce"] == "nonce-1" and record["ledger"]["episode"][0]["episode_nonce"] == "nonce-1"
    assert record["verdict"]["score"] == 1.0 and record["error"] is None
    assert registry.environment_faults() == []


@pytest.mark.skipif(
    not hasattr(session_registry.runtime_session, "ENVIRONMENT_FAULT"), reason="runtime without environment faults"
)
def test_a_real_wall_clock_trip_is_rerun_not_scored(registry, monkeypatch) -> None:
    from oro_env_runtime import sandbox

    real, trips = sandbox.Sandbox.entry, [1]

    def entry(self, name, args, counters):
        if name == "call" and trips[0]:  # one slow handler call on the validator's machine
            trips[0] -= 1
            raise sandbox.BoundTrip("wall")
        return real(self, name, args, counters)

    monkeypatch.setattr(sandbox.Sandbox, "entry", entry)
    first = registry.start("t1")["session_id"]
    registry.call(_call(first, 1, "buy", id="a"))
    registry.finish_all()

    assert registry.environment_faults() == ["t1"] and registry.terminal_results() == []
    registry.rerun_environment_faults(_play_buy(registry))
    [record] = registry.terminal_results()
    assert record["session_id"] != first and record["episode_nonce"] == "nonce-1"
    assert record["verdict"]["score"] == 1.0


def test_final_results_report_a_fault_that_got_no_rerun_as_unscored(registry, monkeypatch) -> None:
    _faulting_grader(monkeypatch, faults=1)
    registry.call(_call(registry.start("t1")["session_id"], 1, "buy", id="a"))
    registry.finish_all()

    assert registry.terminal_results() == []  # progress: held back for its re-run
    [record] = registry.terminal_results(final=True)  # the run ends without one
    assert record["verdict"] is None and record["unscored"] == "environment"


def test_a_persistent_environment_fault_is_an_unscored_infrastructure_failure(registry, monkeypatch) -> None:
    _faulting_grader(monkeypatch, faults=99)
    registry.call(_call(registry.start("t1")["session_id"], 1, "buy", id="a"))
    registry.finish_all()
    runs = []
    registry.rerun_environment_faults(lambda sessions: runs.append(_play_buy(registry)(sessions)))

    assert len(runs) == session_registry.MAX_ENVIRONMENT_RERUNS
    [record] = registry.terminal_results()
    assert record["verdict"] is None and "environment fault persisted" in record["error"]
    assert record["unscored"] == "environment"
    with pytest.raises(InvalidSessionError, match="no environment fault"):
        registry.restart("t1")


def test_an_exhausted_inference_key_stops_calls(registry) -> None:
    sid = registry.start("t1")["session_id"]
    registry.key_exhausted.set()
    with pytest.raises(AgentInferenceBudgetError):
        registry.call(_call(sid, 1, "find", query="x"))


def _spend(registry, cost, status=200) -> None:
    registry.record_inference({"status": status, "usage": {"cost": cost}})


def _cutoff(pack, clients, mode, budget=5.0):
    return SessionRegistry(pack, episode_nonces=NONCES, model_client=clients[0], search_client=clients[1],
                           spend_budget_usd=budget, cost_cutoff_mode=mode)


@pytest.fixture
def budgeted(pack, clients):
    with _cutoff(pack, clients, "on") as reg:
        yield reg


def test_the_run_stops_when_its_recorded_spend_reaches_the_budget(budgeted) -> None:
    sid = budgeted.start("t1")["session_id"]
    _spend(budgeted, 4.0)
    _spend(budgeted, 0.99)
    for usage in (None, {}, {"cost": -1.0}, {"cost": float("nan")}, {"cost": True}, {"cost": "9"}):
        budgeted.record_inference({"status": 200, "usage": usage})  # no usable cost: counts nothing
    assert budgeted.spent_usd == pytest.approx(4.99) and not budgeted.key_exhausted.is_set()

    _spend(budgeted, 0.01)

    assert budgeted.key_exhausted.is_set()
    with pytest.raises(AgentInferenceBudgetError):
        budgeted.call(_call(sid, 1, "find", query="x"))


def test_spend_settled_on_the_key_but_never_reported_counts_toward_the_budget(budgeted) -> None:
    _spend(budgeted, 0.5)
    budgeted.record_settled(0.4)  # settlement lags the reports: nothing unreported yet
    assert budgeted.unreported_usd == 0.0
    budgeted.record_settled(1.0)  # $0.50 billed that no report carried
    _spend(budgeted, 3.0)
    budgeted.record_settled(2.0)  # a later, lagging reading never lowers it
    assert budgeted.unreported_usd == 0.5 and not budgeted.key_exhausted.is_set()

    _spend(budgeted, 1.0)  # reported $4.50 + unreported $0.50

    assert budgeted.key_exhausted.is_set()


def test_spend_on_the_miners_own_provider_key_counts_toward_the_budget(budgeted) -> None:
    byok = {"cost": 0.05, "is_byok": True, "cost_details": {"upstream_inference_cost": 1.0}}
    for _ in range(4):
        budgeted.record_inference({"status": 200, "usage": byok})
    # Not flagged BYOK: the upstream cost OpenRouter also fills in is not counted twice.
    budgeted.record_inference({"status": 200, "usage": {**byok, "is_byok": False}})
    assert budgeted.spent_usd == pytest.approx(4.25) and not budgeted.key_exhausted.is_set()

    budgeted.record_inference({"status": 200, "usage": byok})

    assert budgeted.key_exhausted.is_set()


def test_only_episodes_finished_before_the_cutoff_are_scored(budgeted) -> None:
    first, second = (budgeted.start(task)["session_id"] for task in ("t1", "t2"))
    budgeted.call(_call(first, 1, "buy", id="a"))  # finished, and correct, before the cutoff
    _spend(budgeted, 5.0)
    with pytest.raises(AgentInferenceBudgetError):
        budgeted.call(_call(second, 1, "buy", id="b"))  # would be correct, but comes after it

    budgeted.finish_all()

    scores = {r["task_id"]: (r["ledger"]["episode"][-1]["reason"], r["verdict"]["score"])
              for r in budgeted.terminal_results(final=True)}
    assert scores == {"t1": ("order", 1.0), "t2": ("stopped", 0.0)}


@pytest.mark.parametrize(("status", "error", "stops"), [
    (403, '{"error":{"code":403,"message":"Key limit exceeded"}}', True),
    (402, "Insufficient credits", True),
    (402, "This request requires more credits", True),
    (402, "reservation pending for in-flight requests", False),
    (402, "This request requires more credits, or fewer max_tokens. You requested up to 64000 tokens, "
          "but can only afford 9000.", False),
    (403, "forbidden", False),
    (429, "rate limited", False),
    (500, "Key limit exceeded", False),
])
def test_a_refused_key_stops_the_run_at_once(budgeted, status, error, stops) -> None:
    budgeted.record_inference({"status": status, "error": error})

    assert budgeted.key_exhausted.is_set() is stops and budgeted.spent_usd == 0.0


def test_a_run_under_its_budget_is_unchanged(budgeted) -> None:
    sid = budgeted.start("t1")["session_id"]
    for _ in range(49):
        _spend(budgeted, 0.1)

    assert budgeted.call(_call(sid, 1, "buy", id="a"))["finished"] is True
    [record] = budgeted.terminal_results(final=True)
    assert record["verdict"]["score"] == 1.0 and not budgeted.key_exhausted.is_set()


def test_without_a_budget_only_a_refused_key_stops_the_run(pack, clients) -> None:
    with _cutoff(pack, clients, "on", budget=None) as registry:
        _spend(registry, 1000.0)
        assert not registry.key_exhausted.is_set()
        registry.record_inference({"status": 403, "error": "Key limit exceeded"})
        assert registry.key_exhausted.is_set()


def test_in_shadow_an_over_budget_run_records_where_it_would_stop_and_runs_on(pack, clients) -> None:
    with _cutoff(pack, clients, "shadow") as shadow:
        before, after = (shadow.start(task)["session_id"] for task in ("t1", "t2"))
        _spend(shadow, 4.0)
        shadow.record_settled(4.5)  # $0.50 billed that no report carried
        assert shadow.call(_call(before, 1, "buy", id="a"))["finished"] is True
        _spend(shadow, 0.49)
        assert shadow.would_stop is None

        _spend(shadow, 0.02)  # reported $4.51 + unreported $0.50 crosses $5
        shadow.record_inference({"status": 403, "error": "Key limit exceeded"})  # the first trigger is kept
        _spend(shadow, 0.03)

        stop = shadow.would_stop
        assert (stop["reported"], stop["unreported"], stop["trigger"]) == (4.51, 0.5, "budget")
        assert stop["at"].endswith("+00:00")
        assert not shadow.key_exhausted.is_set()  # nothing is refused or closed early
        assert shadow.call(_call(after, 1, "buy", id="b"))["finished"] is True
        assert [r["verdict"]["score"] for r in shadow.terminal_results(final=True)] == [1.0, 1.0]
        fields = shadow.cost_cutoff_fields(5.05)
        assert fields["episodes_after_would_stop"] == 1 and fields["early"] is False
        assert fields["billed_at_stop"] == 5.02  # $0.03 was counted after the stop
        assert (fields["reported_end"], fields["unreported_end"]) == (4.54, 0.5)


def test_in_shadow_a_refused_key_is_recorded_and_the_run_goes_on(pack, clients) -> None:
    with _cutoff(pack, clients, "shadow") as shadow:
        _spend(shadow, 1.0)
        shadow.record_inference({"status": 403, "error": "Key limit exceeded"})
        assert shadow.would_stop["trigger"] == "refused" and shadow.would_stop["reported"] == 1.0
        assert not shadow.key_exhausted.is_set()


def test_off_never_stops_or_records_a_stop(pack, clients) -> None:
    with _cutoff(pack, clients, "off") as off:
        _spend(off, 1000.0)
        off.record_settled(2000.0)
        off.record_inference({"status": 403, "error": "Key limit exceeded"})
        assert (off.would_stop, off.key_exhausted.is_set()) == (None, False)


@pytest.mark.parametrize(("budget", "spend", "after", "final_billed", "billed_at_stop", "early"), [
    (5.0, 5.0, 0.0, 5.04, 5.04, False),  # billed over the budget: the stop was right
    (5.0, 5.0, 0.0, 4.995, 4.995, False),  # within a cent of it
    (5.0, 5.0, 0.0, 4.98, 4.98, True),  # stopped while the key still had money: an honest run cut short
    # In shadow the run spends on: $0.40 counted after the stop leaves $4.90 billed at it, so it was early
    # although the final bill is over the budget.
    (5.0, 5.0, 0.4, 5.3, 4.9, True),
    (5.0, 5.0, 0.4, 5.42, 5.02, False),
    (5.0, 4.0, 0.0, 4.0, None, False),  # never stopped
    (5.0, 5.0, 0.0, None, None, False),  # final bill unread
    (None, 0.0, 0.0, 1.0, 1.0, False),  # no budget (refusal only)
])
def test_early_marks_a_stop_while_the_bill_was_under_budget(pack, clients, budget, spend, after, final_billed,
                                                             billed_at_stop, early) -> None:
    with _cutoff(pack, clients, "shadow", budget=budget) as shadow:
        _spend(shadow, spend)
        if budget is None:
            shadow.record_inference({"status": 403, "error": "Key limit exceeded"})
        _spend(shadow, after)
        fields = shadow.cost_cutoff_fields(final_billed)
        assert fields["billed_at_stop"] == pytest.approx(billed_at_stop) and fields["early"] is early


def test_the_default_model_client_is_the_module_proxy_client(pack, monkeypatch, clients) -> None:
    built = []

    class Recording(StubModelClient):
        def __init__(self, token, **kwargs):
            super().__init__()
            built.append((token, kwargs))

    monkeypatch.setattr(session_registry, "ProxyModelClient", Recording)
    with SessionRegistry(pack, episode_nonces=NONCES, search_client=clients[1], inference_access_token="sk-or-run",
                         proxy_url="http://proxy.test", timeout=12.0) as reg:
        assert built[0][0] == "sk-or-run"
        assert built[0][1]["proxy_url"] == "http://proxy.test" and built[0][1]["key_exhausted_event"] is reg.key_exhausted
    with pytest.raises(ValueError):
        SessionRegistry(pack, episode_nonces=NONCES, search_client=clients[1])


def test_close_stops_every_sandbox_worker(pack, clients) -> None:
    reg = SessionRegistry(pack, episode_nonces=NONCES, model_client=clients[0], search_client=clients[1])
    sid = reg.start("t1")["session_id"]
    proc = reg._sessions[sid].session.box.proc
    reg.close()
    assert proc.poll() is not None
    with pytest.raises(InvalidSessionError):
        reg.call(_call(sid, 1, "find", query="x"))


# ---------------------------------------------------------------- SearchServerClient


class _Response:
    text = ""

    def __init__(self, status: int, body: dict | None = None) -> None:
        self.status_code, self._body = status, body or {}

    def json(self) -> dict:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


@pytest.fixture
def search_http(monkeypatch):
    log: list[tuple] = []
    search_statuses: list[int] = []

    def put(url, data, headers, timeout):
        log.append(("PUT", url, data.read(), headers))
        return _Response(201)

    def post(url, json, timeout):
        log.append(("POST", url, json))
        status = search_statuses.pop(0) if search_statuses else 200
        return _Response(status, {"hits": [{"id": "a", "score": 2.5}]})

    monkeypatch.setattr(session_registry.requests, "put", put)
    monkeypatch.setattr(session_registry.requests, "post", post)
    return log, search_statuses


def _index(tmp_path: Path) -> dict:
    archive = tmp_path / "title.archive"
    archive.write_bytes(b"index-bytes")
    return {"id": "f" * 64, "archive": str(archive), "settings": {"bm25": {"k1": 1.2, "b": 0.5}}}


def test_search_client_uploads_with_settings_and_posts_queries(tmp_path, search_http) -> None:
    log, _ = search_http
    client = SearchServerClient("http://search.test/")
    client.ensure(_index(tmp_path))
    hits = client.search("f" * 64, "red mug", {"k": 3, "all_terms": True}, 5.0)

    assert hits == [("a", 2.5)]
    method, url, body, headers = log[0]
    assert (method, url, body) == ("PUT", f"http://search.test/internal/worlds/{'f' * 64}", b"index-bytes")
    assert json.loads(headers["X-ORO-World-Settings"]) == {"bm25": {"k1": 1.2, "b": 0.5}}
    assert log[1] == ("POST", f"http://search.test/internal/worlds/{'f' * 64}/search",
                      {"query": "red mug", "params": {"k": 3, "all_terms": True}})


def test_search_client_reuploads_once_after_a_404(tmp_path, search_http) -> None:
    log, statuses = search_http
    client = SearchServerClient("http://search.test")
    client.ensure(_index(tmp_path))
    statuses.extend([404])
    assert client.search("f" * 64, "q", {}, 5.0) == [("a", 2.5)]
    assert [entry[0] for entry in log] == ["PUT", "POST", "PUT", "POST"]

    statuses.extend([404, 404])
    with pytest.raises(requests.HTTPError):
        client.search("f" * 64, "q", {}, 5.0)
    assert [entry[0] for entry in log[4:]] == ["POST", "PUT", "POST"]


# ---------------------------------------------------------------- ProxyModelClient


@pytest.fixture
def proxy_http(monkeypatch):
    sent: list[tuple] = []
    replies: list[_Response] = []

    def post(url, json, headers, timeout):
        sent.append((url, json, headers))
        return replies.pop(0)

    import src.agent.proxy_client as proxy_client

    monkeypatch.setattr(proxy_client.requests, "post", post)
    return sent, replies


def _ok(body: dict) -> _Response:
    return _Response(200, body)


def _fail(status: int, text: str) -> _Response:
    response = _Response(status)
    response.text = text
    return response


def _model_client(tmp_path, **kwargs) -> ProxyModelClient:
    return ProxyModelClient("sk-or-secret", proxy_url="http://proxy.test", inference_stats_file=str(tmp_path / "s.jsonl"), **kwargs)


def test_complete_uses_the_chat_route_with_the_validator_header(tmp_path, proxy_http) -> None:
    sent, replies = proxy_http
    replies.append(_ok({"choices": [{"message": {"content": "yes sk-or-secret"}}]}))

    text = _model_client(tmp_path).complete("m", "Hello", {"temperature": 0}, 5.0)

    assert text == "yes [REDACTED]"
    url, body, headers = sent[0]
    assert url == "http://proxy.test/inference/chat/completions"
    assert body == {"temperature": 0, "model": "m", "messages": [{"role": "user", "content": "Hello"}], "stream": False}
    assert headers[VALIDATOR_CALLER_HEADER] == VALIDATOR_CALLER_SECRET
    assert headers["Authorization"] == "Bearer sk-or-secret"


def test_decide_forwards_dict_questions_unchanged(tmp_path, proxy_http) -> None:
    sent, replies = proxy_http
    questions = {"q1": {"type": "noul", "text": "Did they confirm?", "lo": 0.3, "hi": 0.7}}
    replies.append(_ok({"answers": {"q1": 0.9}}))

    answers = _model_client(tmp_path).decide("typesafe/jev-1.13", {"messages": ["hi"]}, questions, {}, 5.0)

    assert answers == {"answers": {"q1": 0.9}}
    url, body, headers = sent[0]
    assert url == "http://proxy.test/inference/alpha/decisions"
    assert body == {"model": "typesafe/jev-1.13", "state": {"messages": ["hi"]}, "questions": questions}
    assert body["questions"] is questions
    assert headers[VALIDATOR_CALLER_HEADER] == VALIDATOR_CALLER_SECRET


def test_failures_raise_redacted_and_become_error_readings(tmp_path, proxy_http) -> None:
    _, replies = proxy_http
    exhausted = threading.Event()
    client = _model_client(tmp_path, key_exhausted_event=exhausted)

    replies.append(_fail(500, "boom sk-or-secret"))
    with pytest.raises(InferenceProviderError) as caught:
        client.complete("m", "p", {}, 5.0)
    assert "sk-or-secret" not in str(caught.value) and not exhausted.is_set()

    replies.append(_fail(402, "Insufficient credits"))
    with pytest.raises(InferenceProviderError):
        client.decide("m", {}, {}, {}, 5.0)
    assert exhausted.is_set()

    replies.append(_ok({"choices": []}))
    read = models.live_reader(client, StubSearchClient(), 5.0, 0)
    assert read("complete", {"model": "m", "prompt": "p", "params": {}}) == {"ok": False, "error": "error"}
