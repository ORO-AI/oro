"""A composite delivery (pack format 2, several worlds): each task runs and grades in its own world exactly as on
that world's single-world pack, and the claim, emitter and regrade checks hold for the composite."""

from __future__ import annotations

import pytest
from oro_env_runtime import canonical, pack as runtime_pack

from subnet.tests.world_pack_fixture import (
    KEYRING,
    OTHER_WORLD,
    WORLD,
    StubModelClient,
    StubSearchClient,
    archive_pack,
    build_composite_pack,
    build_world_pack,
    world_keyring,  # noqa: F401  (fixture)
)
from validator.env_pack_loader import load_delivery
from validator.episode_emitter import episode_payload, regrade
from validator.generated_evaluation import claim_roster
from validator.session_registry import SessionRegistry

# One scripted episode per task: right and wrong orders in each world, using that world's own tool names.
SCRIPTS = {
    "t1": [("ask", {"text": "which colour?"}), ("buy", {"id": "a"})],
    "t2": [("find", {"query": "mug"}), ("buy", {"id": "a"})],
    "u1": [("seek", {"query": "cup"}), ("take", {"id": "c"})],
    "u2": [("query", {"text": "which colour?"}), ("take", {"id": "c"})],
}
NONCES = {task_id: f"nonce-{task_id}" for task_id in SCRIPTS}
STEPS = {WORLD.world_id: 6, OTHER_WORLD.world_id: 3}


@pytest.fixture(scope="module")
def packs(tmp_path_factory):
    root = tmp_path_factory.mktemp("composite")
    sources = {
        world.world_id: runtime_pack.load_pack(
            build_world_pack(root / world.world_id, delivery_id=f"full-{world.world_id}", delivery_kind="full",
                             max_steps=STEPS[world.world_id], world=world),
            KEYRING,
        )
        for world in (WORLD, OTHER_WORLD)
    }
    return sources, build_composite_pack(root / "race", [(world, STEPS[world.world_id]) for world in (WORLD, OTHER_WORLD)])


def _run(pack, task_id: str) -> tuple[dict, dict]:
    """Run ``task_id``'s script through a registry over ``pack``; return its policy view and terminal record."""
    with SessionRegistry(pack, episode_nonces=NONCES, model_client=StubModelClient(),
                         search_client=StubSearchClient()) as registry:
        started = registry.start(task_id, session_id="s")
        for step, (name, args) in enumerate(SCRIPTS[task_id], 1):
            registry.call({"session_id": "s", "step": step, "action": {"name": name, "args": args}})
        registry.finish_all()
        (record,) = registry.terminal_results(final=True)
    return started["policy_view"], record


def _unbound(doc: dict) -> dict:
    """A verdict or ledger header without what binds it to the delivery that ran it."""
    return {k: v for k, v in doc.items() if k not in ("manifest_sha256", "delivery", "ledger_sha256")}


def _world_fields(ledger: dict) -> dict:
    """The ledger's world behaviour: everything but what binds its header to a delivery."""
    return {**ledger, "episode": [_unbound(ledger["episode"][0]), *ledger["episode"][1:]]}


@pytest.mark.usefixtures("world_keyring")
def test_each_task_runs_and_grades_in_its_own_world_as_on_its_single_world_pack(packs, tmp_path):
    sources, built = packs
    loaded = load_delivery(archive_pack(built, tmp_path / "race.tar.gz"), expected_delivery_id="race-1",
                           cache_root=tmp_path / "cache")
    composite = loaded.pack
    assert claim_roster(composite, "race-1", NONCES) == dict(sorted(NONCES.items()))

    verdicts = set()
    for task_id in SCRIPTS:
        world_id = composite.manifest["task_worlds"][task_id]
        view, record = _run(composite, task_id)
        source_view, source_record = _run(sources[world_id], task_id)

        assert view == source_view  # the task's own world's tools, opening and step limit
        # The verdict hashes its ledger, whose header names the delivery: all else is the source world's verdict.
        assert _unbound(record["verdict"]) == _unbound(source_record["verdict"]) != {}
        assert _world_fields(record["ledger"]) == _world_fields(source_record["ledger"])
        # Bound to the claimed delivery (its id) and the composite (its manifest digest), as the emitter requires.
        assert episode_payload(record, delivery_id="race-1")["task_id"] == task_id
        assert canonical.dumps(regrade(composite, record["ledger"])) == canonical.dumps(record["verdict"])
        verdicts.add((task_id, record["verdict"]["score"], record["verdict"]["category"]))

    assert verdicts == {("t1", 1.0, None), ("t2", 0.0, "request not met"),
                        ("u1", 1.0, None), ("u2", 0.25, "request not met")}


def test_every_worlds_indexes_are_uploaded_and_another_worlds_tool_is_unknown(packs):
    composite = runtime_pack.load_pack(packs[1], KEYRING)
    search = StubSearchClient()
    with SessionRegistry(composite, episode_nonces=NONCES, model_client=StubModelClient(),
                         search_client=search) as registry:
        sid = registry.start("u1")["session_id"]
        result = registry.call({"session_id": sid, "step": 1, "action": {"name": "find", "args": {"query": "mug"}}})
    assert set(search.titles) == {index["id"] for index in composite.indexes.values()} and len(search.titles) == 2
    assert result["finished"] is False and "ids" not in result["observation"]
