"""World search store, params and routes, with a fake searcher (no Java)."""

import gzip
import hashlib
import importlib.util
import io
import os
import sys
import tarfile
import types
from types import SimpleNamespace

import pytest

if (
    importlib.util.find_spec("flask") is None
):  # the store and search need Flask only for the routes
    sys.modules["flask"] = types.SimpleNamespace(
        Blueprint=None, jsonify=None, request=None
    )
from src.search_engine import worlds  # noqa: E402


class FakeSearcher:
    """Ranks documents (``id contents`` lines in ``index/docs``) by how many query words they hold."""

    def __init__(self, path):
        self.path, self.closed, self.bm25 = path, False, None
        lines = open(f"{path}/docs").read().splitlines()
        self.docs = [line.split(" ", 1) for line in lines]

    def set_bm25(self, k1, b):
        self.bm25 = (k1, b)

    def search(self, query, k):
        words = query[1].split() if isinstance(query, tuple) else query.split()
        scored = [
            (sum(w in text.split() for w in words), i, id_)
            for i, (id_, text) in enumerate(self.docs)
        ]
        if isinstance(query, tuple):
            scored = [
                s for s in scored if all(w in self.docs[s[1]][1].split() for w in words)
            ]
        ranked = sorted((s for s in scored if s[0]), key=lambda s: (-s[0], s[1]))
        return [
            SimpleNamespace(docid=id_, score=float(score))
            for score, _, id_ in ranked[:k]
        ]

    def close(self):
        self.closed = True


def archive(files):
    buf = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def world(text="a red shoe\nb blue shoe\nc red hat\n"):
    body = archive({"index/docs": text.encode()})
    return hashlib.sha256(body).hexdigest(), body


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(
        worlds, "_all_terms_query", lambda terms: ("all", " ".join(terms))
    )
    monkeypatch.setattr(worlds, "_analyzer", lambda: SimpleNamespace(analyze=str.split))
    return worlds.Worlds(tmp_path / "worlds", FakeSearcher, capacity=2, keep=3)


def test_install_search_and_bm25_settings(store):
    wid, body = world()
    assert store.install(wid, {"bm25": {"k1": 1.2}}, io.BytesIO(body)) is True
    assert store.install(wid, {"bm25": {"k1": 1.2}}, io.BytesIO(body)) is False
    w = store.get(wid)
    assert w.searcher.bm25 == (
        1.2,
        0.4,
    )  # the unpacked world keeps the settings it was installed with
    hits = worlds.search(w, "red: shoe!", {})["hits"]
    assert [h["id"] for h in hits] == [
        "a",
        "b",
        "c",
    ]  # a holds both words; b and c tie and rank by index order
    assert [h["id"] for h in worlds.search(w, "red shoe", {"k": 1})["hits"]] == ["a"]
    assert [
        h["id"] for h in worlds.search(w, "red shoe", {"all_terms": True})["hits"]
    ] == ["a"]
    assert worlds.search(w, " ~*? ", {}) == {"hits": []}


def test_default_and_custom_bm25(store, tmp_path):
    wid, body = world()
    store.install(wid, {"bm25": {"k1": 1.2, "b": 0.75}}, io.BytesIO(body))
    assert store.get(wid).searcher.bm25 == (1.2, 0.75)
    wid2, body2 = world("x y\n")
    store.install(wid2, {}, io.BytesIO(body2))
    assert store.get(wid2).searcher.bm25 == (0.9, 0.4)


def test_zero_bm25_weights_rank_by_term_rarity_alone(store):
    # Worlds that sort by query-word overlap draw k1 = b = 0; Lucene accepts any finite k1 >= 0.
    wid, body = world()
    store.install(wid, {"bm25": {"k1": 0.0, "b": 0.0}}, io.BytesIO(body))
    assert store.get(wid).searcher.bm25 == (0.0, 0.0)


@pytest.mark.parametrize(
    "bm25",
    [{"k1": "1"}, {"k1": -0.1}, {"k1": 10.5}, {"k1": float("nan")}, {"k1": float("inf")},
     {"b": -0.1}, {"b": 1.1}, {"b": True}, {"k1": False}, 5, [1]],
)  # fmt: skip
def test_bad_bm25_settings(store, bm25):
    wid, body = world()
    with pytest.raises(ValueError):
        store.install(wid, {"bm25": bm25}, io.BytesIO(body))
    assert list(store.root.iterdir()) == []


def test_reinstall_reuses_the_open_searcher(tmp_path):
    opened = []
    factory = lambda path: opened.append(FakeSearcher(path)) or opened[-1]  # noqa: E731
    store = worlds.Worlds(tmp_path / "worlds", factory, capacity=2, keep=3)
    wid, body = world()
    for _ in range(3):
        store.install(wid, {"bm25": {"k1": 1.2}}, io.BytesIO(body))
    assert [s.closed for s in opened] == [False]
    assert store.get(wid).searcher is opened[0]


def test_reinstall_with_other_settings_conflicts(store):
    wid, body = world()
    store.install(wid, {"bm25": {"k1": 1.2}}, io.BytesIO(body))
    store.install(
        wid, {"bm25": {"k1": 1.2, "b": 0.4}}, io.BytesIO(body)
    )  # the same effective weights
    for other in ({}, {"bm25": {"k1": 1.3}}):
        with pytest.raises(worlds.SettingsConflict):
            store.install(wid, other, io.BytesIO(body))
    assert store.get(wid).searcher.bm25 == (1.2, 0.4)


@pytest.mark.parametrize(
    "params",
    [
        {"k": 0},
        {"k": 1001},
        {"k": True},
        {"k": 2.0},
        {"k": "3"},
        {"all_terms": 1},
        {"all_terms": "yes"},
        None,
    ],
)
def test_bad_params(store, params):
    wid, body = world()
    store.install(wid, {}, io.BytesIO(body))
    with pytest.raises(ValueError):
        worlds.search(store.get(wid), "red", params)


def test_bad_query_and_bounds(store):
    wid, body = world()
    store.install(wid, {}, io.BytesIO(body))
    with pytest.raises(ValueError):
        worlds.search(store.get(wid), 7, {})
    assert len(worlds.search(store.get(wid), "shoe hat", {"k": 1000})["hits"]) == 3


def test_sha_mismatch_and_bad_id(store):
    wid, body = world()
    with pytest.raises(ValueError, match="sha256"):
        store.install(wid, {}, io.BytesIO(body + b"x"))
    with pytest.raises(ValueError):
        store.install("../" + wid[3:], {}, io.BytesIO(body))
    with pytest.raises(KeyError):
        store.get(wid)
    assert [p.name for p in store.root.iterdir()] == []


def test_archive_upload_size_is_bounded(store, monkeypatch):
    wid, body = world()
    monkeypatch.setattr(worlds, "MAX_ARCHIVE_BYTES", len(body) - 1, raising=False)

    with pytest.raises(ValueError, match="upload is too large"):
        store.install(wid, {}, io.BytesIO(body))

    assert list(store.root.iterdir()) == []


def test_archive_expanded_size_is_bounded(store, monkeypatch):
    body = archive({"index/docs": b"a red shoe\n"})
    monkeypatch.setattr(worlds, "MAX_BYTES", len(b"a red shoe\n") - 1)

    with pytest.raises(ValueError, match="archive is empty or too large"):
        store.install(hashlib.sha256(body).hexdigest(), {}, io.BytesIO(body))

    assert list(store.root.iterdir()) == []


def test_archive_member_count_is_bounded(store, monkeypatch):
    body = archive({"index/docs": b"a red shoe\n", "index/extra": b"x"})
    monkeypatch.setattr(worlds, "MAX_MEMBERS", 1, raising=False)

    with pytest.raises(ValueError, match="too many members"):
        store.install(hashlib.sha256(body).hexdigest(), {}, io.BytesIO(body))

    assert list(store.root.iterdir()) == []


def test_archive_expansion_limit_includes_pax_metadata(store, monkeypatch):
    info = tarfile.TarInfo("index/docs")
    info.size = 1
    raw = (
        tarfile.TarInfo.create_pax_global_header({"comment": "x" * 2048})
        + info.tobuf(format=tarfile.USTAR_FORMAT)
        + b"x"
        + b"\0" * 511
        + b"\0" * 1024
    )
    body = gzip.compress(raw, mtime=0)
    monkeypatch.setattr(worlds, "MAX_BYTES", len(raw) - 1)

    with pytest.raises(ValueError, match="archive is empty or too large"):
        store.install(hashlib.sha256(body).hexdigest(), {}, io.BytesIO(body))

    assert list(store.root.iterdir()) == []


def test_archive_rejects_negative_pax_member_size(store, monkeypatch):
    credit = tarfile.TarInfo("index/credit")
    docs = tarfile.TarInfo("index/docs")
    credit.size, docs.size = 0, 20
    raw = (
        tarfile.TarInfo.create_pax_global_header({"size": "-20"})
        + credit.tobuf(format=tarfile.USTAR_FORMAT)
        + tarfile.TarInfo.create_pax_global_header({"size": "20"})
        + docs.tobuf(format=tarfile.USTAR_FORMAT)
        + b"x" * 20
        + b"\0" * (512 - 20)
        + b"\0" * 1024
    )
    body = gzip.compress(raw, mtime=0)
    monkeypatch.setattr(worlds, "MAX_BYTES", len(raw))

    with pytest.raises(ValueError, match="unsafe archive member size"):
        store.install(hashlib.sha256(body).hexdigest(), {}, io.BytesIO(body))

    assert list(store.root.iterdir()) == []


@pytest.mark.parametrize(
    "files",
    [
        {"index/../evil": b"x"},
        {"/etc/evil": b"x"},
        {"evil": b"x"},
        {"index/sub/file": b"x"},
        {"other/file": b"x"},
        {"index/": b""},
        {},
    ],
)
def test_unsafe_archives(store, files):
    body = archive(files)
    with pytest.raises(ValueError):
        store.install(hashlib.sha256(body).hexdigest(), {}, io.BytesIO(body))
    assert [p.name for p in store.root.iterdir()] == []


def test_links_and_garbage_rejected(store):
    buf = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buf, mode="wb") as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        link = tarfile.TarInfo("index/docs")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tar.addfile(link)
    for body in (buf.getvalue(), b"not a tar", gzip.compress(b"not a tar")):
        with pytest.raises(ValueError):
            store.install(hashlib.sha256(body).hexdigest(), {}, io.BytesIO(body))


def test_failed_upload_leaves_no_temp_files(store):
    wid, body = world()

    class Broken(io.BytesIO):
        def read(self, n=-1):
            if self.tell():
                raise OSError("client went away")
            return super().read(10)

    with pytest.raises(OSError):
        store.install(wid, {}, Broken(body))
    assert list(store.root.iterdir()) == []


def test_unopenable_index_is_removed(tmp_path):
    def factory(path):
        raise RuntimeError("not a Lucene index")

    store = worlds.Worlds(tmp_path / "worlds", factory, capacity=2, keep=3)
    wid, body = world()
    with pytest.raises(RuntimeError):
        store.install(wid, {}, io.BytesIO(body))
    assert list(store.root.iterdir()) == []


def test_stale_temp_files_are_swept(store):
    store.root.mkdir(parents=True, exist_ok=True)
    stale, fresh = store.root / ".upload-stale", store.root / ".world-fresh"
    stale.write_bytes(b"x")
    fresh.mkdir()
    os.utime(stale, (0, 0))
    wid, body = world()
    store.install(wid, {}, io.BytesIO(body))
    assert {p.name for p in store.root.iterdir()} == {wid, fresh.name}


def test_lru_open_and_on_disk(store):
    ids = []
    for i in range(4):
        wid, body = world(f"d{i} word\n")
        store.install(wid, {}, io.BytesIO(body))
        ids.append(wid)
    assert list(store.open) == ids[2:]  # capacity 2 open searchers
    assert [store.get(i).searcher.closed for i in ids[2:]] == [False, False]
    on_disk = {p.name for p in store.root.iterdir()}
    assert on_disk == set(ids[1:])  # keep 3 unpacked worlds
    with pytest.raises(KeyError):
        store.get(ids[0])
    reopened = store.get(
        ids[1]
    )  # unpacked but closed: reopened from disk, evicting the oldest open one
    assert list(store.open) == [ids[3], ids[1]]
    assert worlds.search(reopened, "word", {})["hits"][0]["id"] == "d1"


@pytest.mark.parametrize("query", ["x" * 1025, "red \ud800"])
def test_bad_queries(store, query):
    wid, body = world()
    store.install(wid, {}, io.BytesIO(body))
    with pytest.raises(ValueError):
        worlds.search(store.get(wid), query, {})
    assert worlds.search(store.get(wid), "red " + "x" * 1020, {})["hits"]  # 1024 chars


@pytest.mark.parametrize("all_terms", [False, True])
def test_too_many_terms(store, monkeypatch, all_terms):
    monkeypatch.setattr(
        worlds, "_analyzer", lambda: SimpleNamespace(analyze=list)
    )  # one term per character
    wid, body = world()
    store.install(wid, {}, io.BytesIO(body))
    han = "".join(chr(0x4E00 + i) for i in range(1024))
    with pytest.raises(ValueError, match="terms"):
        worlds.search(store.get(wid), han, {"all_terms": all_terms})
    assert worlds.search(store.get(wid), han[1:], {"all_terms": all_terms}) == {
        "hits": []
    }


def test_another_process_sees_installed_worlds(store):
    wid, body = world()
    store.install(wid, {"bm25": {"b": 0.5}}, io.BytesIO(body))
    other = worlds.Worlds(store.root, FakeSearcher, capacity=2, keep=3)
    assert other.get(wid).searcher.bm25 == (0.9, 0.5)


@pytest.fixture
def client(store):
    if not getattr(sys.modules["flask"], "Flask", None):
        pytest.skip("Flask is not installed")
    from flask import Flask

    app = Flask(__name__)
    app.register_blueprint(worlds.blueprint(store))
    return app.test_client()


def test_routes(client):
    wid, body = world()
    settings = {"X-ORO-World-Settings": '{"bm25": {"k1": 1.0, "b": 0.5}}'}
    assert (
        client.put(f"/internal/worlds/{wid}", data=body, headers=settings).status_code
        == 201
    )
    assert (
        client.put(f"/internal/worlds/{wid}", data=body, headers=settings).status_code
        == 200
    )
    r = client.post(
        f"/internal/worlds/{wid}/search", json={"query": "red shoe", "params": {"k": 2}}
    )
    assert r.status_code == 200
    assert r.get_json() == {
        "hits": [{"id": "a", "score": 2.0}, {"id": "b", "score": 1.0}]
    }
    r = client.post(
        f"/internal/worlds/{wid}/search",
        json={"query": "red shoe", "params": {"all_terms": True}},
    )
    assert [h["id"] for h in r.get_json()["hits"]] == ["a"]
    assert (
        client.post(f"/internal/worlds/{wid}/search", json={"query": "red"}).status_code
        == 200
    )


def test_route_errors(client):
    wid, body = world()
    assert client.put(f"/internal/worlds/{wid}", data=body + b"x").status_code == 400
    assert client.put("/internal/worlds/nothex", data=body).status_code == 400
    assert (
        client.put(
            f"/internal/worlds/{wid}", data=body, headers={"X-ORO-World-Settings": "{"}
        ).status_code
        == 400
    )
    r = client.post(
        f"/internal/worlds/{wid}/search", json={"query": "red", "params": {}}
    )
    assert (r.status_code, r.get_json()) == (404, {"error": "unknown world"})
    assert client.put(f"/internal/worlds/{wid}", data=body).status_code == 201
    for payload in (
        {"query": "red", "params": {"k": 0}},
        {"query": 3},
        ["red"],
        {"query": "x" * 1025},
    ):
        assert (
            client.post(f"/internal/worlds/{wid}/search", json=payload).status_code
            == 400
        )
    r = client.post(f"/internal/worlds/{wid}/search", data='{"query": "red \\ud800"}',
                    headers={"Content-Type": "application/json"})  # fmt: skip
    assert r.status_code == 400


def test_route_settings_errors(client):
    wid, body = world()
    put = lambda bm25: client.put(f"/internal/worlds/{wid}", data=body,  # noqa: E731
                                  headers={"X-ORO-World-Settings": f'{{"bm25": {bm25}}}'})  # fmt: skip
    assert [
        put(x).status_code for x in ('{"k1": 11}', '{"b": 2}', '{"k1": NaN}', "5")
    ] == [400] * 4
    assert put('{"k1": 1.2}').status_code == 201
    assert put('{"k1": 1.2}').status_code == 200
    r = put('{"k1": 1.3}')
    assert r.status_code == 409 and "settings" in r.get_json()["error"]
