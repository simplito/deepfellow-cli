# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from deepfellow.server.utils.service_checks import (
    COUNT_TIMEOUT,
    EXEC_TIMEOUT,
    WRITE_TIMEOUT,
    DataSnapshot,
    ServiceCheckError,
    compare,
    exec_command,
    falkordb_save,
    falkordb_snapshot,
    milvus_snapshot,
    mongo_snapshot,
    qdrant_snapshot,
    run_mongosh,
    set_mongo_fcv,
)

QDRANT_EXEC = [
    "docker",
    "compose",
    "exec",
    "-T",
    "qdrant",
    "timeout",
    "30",
    "bash",
    "-c",
    "exec 3<>/dev/tcp/127.0.0.1/6333 && cat >&3 && cat <&3",
]
# The parts of a redis-cli command before its arguments: exec, `timeout`, and `sh -c <script> sh`.
REDIS_ARGS_START = 11
FALKORDB_MODULES = "name\ngraph\nver\n42206\npath\n/var/lib/falkordb/bin/falkordb.so\nargs\nTIMEOUT\n1000\n"

Responder = Callable[..., str]


def _http(status: int, body: Any) -> str:
    text = body if isinstance(body, str) else json.dumps(body)
    # run() reads output as text, so the header lines end with \n as Qdrant's \r\n.
    return f"HTTP/1.0 {status} OK\ncontent-type: application/json\n\n{text}"


def _qdrant(answers: dict[str, list[str | Exception]]) -> Responder:
    def respond(command: list[str], **kwargs: Any) -> str:
        method, path, _ = kwargs["input"].partition("\r\n")[0].split(" ")
        queue = answers[f"{method} {path}"]
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return respond


def _qdrant_answers(overrides: dict[str, list[str | Exception]] | None = None) -> dict[str, list[str | Exception]]:
    answers: dict[str, list[str | Exception]] = {
        "GET /readyz": [_http(200, "all shards are ready")],
        "GET /": [_http(200, {"title": "qdrant", "version": "1.16.3"})],
        "GET /collections": [_http(200, {"result": {"collections": [{"name": "docs"}]}})],
        "GET /aliases": [_http(200, {"result": {"aliases": [{"alias_name": "latest", "collection_name": "docs"}]}})],
        "GET /collections/docs": [_http(200, {"result": {"status": "green"}})],
        "POST /collections/docs/points/count": [_http(200, {"result": {"count": 500}})],
    }
    answers.update(overrides or {})
    return answers


def _requests(mock_run: mock.MagicMock) -> list[str]:
    return [call.kwargs["input"].partition("\r\n")[0] for call in mock_run.call_args_list]


class _Milvus:
    def __init__(self, load_states: dict[str, list[str]], unloadable: frozenset[str] = frozenset()) -> None:
        self.load_states = load_states
        self.unloadable = unloadable
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, command: list[str], **kwargs: Any) -> str:
        path = command[-1].removeprefix("http://localhost:19530/v2/vectordb/")
        body = json.loads(kwargs["input"])
        self.calls.append((path, body))
        name = body.get("collectionName", "")
        if path == "databases/list":
            return json.dumps({"code": 0, "data": ["default"]})
        if path == "collections/list":
            return json.dumps({"code": 0, "data": list(self.load_states)})
        if path == "collections/get_load_state":
            states = self.load_states[name]
            state = states.pop(0) if len(states) > 1 else states[0]
            return json.dumps({"code": 0, "data": {"loadState": state}})
        if path == "collections/load" and name in self.unloadable:
            return json.dumps({"code": 700, "message": f"index not found[collection={name}]"})
        if path == "entities/query":
            return json.dumps({"code": 0, "data": [{"count(*)": 3}]})
        return json.dumps({"code": 0, "data": {}})

    def paths(self) -> list[str]:
        return [f"{path} {body.get('collectionName', '')}".strip() for path, body in self.calls]


def _falkordb(answers: dict[str, list[str]]) -> Responder:
    def respond(command: list[str], **kwargs: Any) -> str:
        queue = answers[" ".join(command[REDIS_ARGS_START:])]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return respond


def _falkordb_answers(**overrides: list[str]) -> dict[str, list[str]]:
    answers = {
        "INFO persistence": ["# Persistence\nloading:0\nasync_loading:0\n"],
        "MODULE LIST": [FALKORDB_MODULES],
        "GRAPH.LIST": ["knowledge\n"],
        "GRAPH.RO_QUERY knowledge MATCH (n) RETURN count(n)": ["count(n)\n42\nCached execution: 0\n"],
        "GRAPH.RO_QUERY knowledge MATCH ()-[r]->() RETURN count(r)": ["count(r)\n7\nCached execution: 0\n"],
    }
    answers.update(overrides)
    return answers


def test_data_snapshot_to_dict_round_trips():
    snapshot = DataSnapshot(version="8.2.7", counts={"db.users": 3}, names=frozenset({"db.users"}), fcv="8.0")

    result = DataSnapshot.from_dict(json.loads(json.dumps(snapshot.to_dict())))

    assert result == snapshot


def test_compare_passes_for_the_same_data():
    before = DataSnapshot(version="1.15.5", counts={"docs": 500}, names=frozenset({"docs"}))
    after = DataSnapshot(version="1.16.3", counts={"docs": 500}, names=frozenset({"docs"}))

    compare("qdrant", before, after, (1, 16, 3))


def test_compare_lists_every_difference():
    before = DataSnapshot(version="1.15.5", counts={"docs": 500, "notes": 2}, names=frozenset({"docs", "notes"}))
    after = DataSnapshot(version="1.17.1", counts={"docs": 499, "new": 1}, names=frozenset({"docs", "new"}))

    with pytest.raises(ServiceCheckError) as exc_info:
        compare("qdrant", before, after, (1, 16, 3))

    assert str(exc_info.value) == (
        "The data in qdrant isn't the same as before the upgrade: it runs version 1.17.1, not 1.16.3; "
        "missing: notes; not there before: new; docs has 499, 500 before; new has 1, no count before; "
        "notes has no count, 2 before."
    )


def test_compare_skips_the_version_when_the_service_reports_none():
    snapshot = DataSnapshot(version="", counts={"default.c1": 3}, names=frozenset({"default.c1"}))

    compare("milvus", snapshot, snapshot, (2, 6, 25))


@pytest.mark.parametrize(("version", "expected"), [("v1.18.3", (1, 18)), ("8.2.12-rc0", (8, 2, 12))])
def test_compare_accepts_a_version_starting_with_the_expected_one(version: str, expected: tuple[int, ...]):
    after = DataSnapshot(version=version)

    compare("qdrant", DataSnapshot(version="1.0"), after, expected)


def test_exec_command_runs_in_the_service_container_reading_stdin():
    result = exec_command("qdrant")

    assert result == ["docker", "compose", "exec", "-T", "qdrant"]


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_qdrant_snapshot_reads_version_collections_aliases_and_exact_counts(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    mock_run.side_effect = _qdrant(_qdrant_answers())

    result = qdrant_snapshot(tmp_path, timeout=60)

    assert result == DataSnapshot(
        version="1.16.3", counts={"docs": 500}, names=frozenset({"docs", "alias:latest->docs"})
    )
    assert _requests(mock_run) == [
        "GET /readyz HTTP/1.0",
        "GET / HTTP/1.0",
        "GET /collections HTTP/1.0",
        "GET /aliases HTTP/1.0",
        "GET /collections/docs HTTP/1.0",
        "POST /collections/docs/points/count HTTP/1.0",
    ]


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_qdrant_snapshot_sends_an_unchunked_request_with_its_length(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    mock_run.side_effect = _qdrant(_qdrant_answers())

    qdrant_snapshot(tmp_path, timeout=60)

    assert mock_run.call_args == mock.call(
        [*QDRANT_EXEC[:6], str(COUNT_TIMEOUT), *QDRANT_EXEC[7:]],
        cwd=tmp_path,
        raises=ServiceCheckError,
        capture_output=True,
        input=(
            "POST /collections/docs/points/count HTTP/1.0\r\nHost: localhost\r\n"
            'Content-Type: application/json\r\nContent-Length: 15\r\n\r\n{"exact": true}'
        ),
        timeout=COUNT_TIMEOUT + 30,
    )
    assert mock_run.call_args_list[0] == mock.call(
        QDRANT_EXEC,
        cwd=tmp_path,
        raises=ServiceCheckError,
        capture_output=True,
        input="GET /readyz HTTP/1.0\r\nHost: localhost\r\n\r\n",
        timeout=EXEC_TIMEOUT + 30,
    )


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_qdrant_snapshot_quotes_collection_names_in_paths(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    answers = _qdrant_answers(
        {
            "GET /collections": [_http(200, {"result": {"collections": [{"name": "a b/c"}]}})],
            "GET /collections/a%20b%2Fc": [_http(200, {"result": {"status": "green"}})],
            "POST /collections/a%20b%2Fc/points/count": [_http(200, {"result": {"count": 1}})],
        }
    )
    mock_run.side_effect = _qdrant(answers)

    result = qdrant_snapshot(tmp_path, timeout=60)

    assert result.counts == {"a b/c": 1}


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_qdrant_snapshot_waits_while_qdrant_starts(mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path):
    mock_time.monotonic.return_value = 0
    answers = _qdrant_answers(
        {
            "GET /readyz": [
                ServiceCheckError("bash: connect: Connection refused"),
                _http(503, "some shards are not ready"),
                _http(200, "all shards are ready"),
            ]
        }
    )
    mock_run.side_effect = _qdrant(answers)

    qdrant_snapshot(tmp_path, timeout=60)

    assert _requests(mock_run)[:4] == ["GET /readyz HTTP/1.0"] * 3 + ["GET / HTTP/1.0"]
    assert mock_time.sleep.call_count == 2


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_qdrant_snapshot_raises_when_qdrant_is_not_ready_in_time(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.side_effect = [0, 30, 61]
    mock_run.side_effect = _qdrant(_qdrant_answers({"GET /readyz": [_http(503, "not ready")]}))

    with pytest.raises(ServiceCheckError) as exc_info:
        qdrant_snapshot(tmp_path, timeout=60)

    assert str(exc_info.value) == "qdrant isn't ready after 60 s: /readyz answered 503"


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_qdrant_snapshot_waits_through_yellow(mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path):
    mock_time.monotonic.return_value = 0
    statuses: list[str | Exception] = [
        _http(200, {"result": {"status": status}}) for status in ("yellow", "yellow", "green")
    ]
    mock_run.side_effect = _qdrant(_qdrant_answers({"GET /collections/docs": statuses}))

    result = qdrant_snapshot(tmp_path, timeout=60)

    assert result.counts == {"docs": 500}
    assert _requests(mock_run).count("GET /collections/docs HTTP/1.0") == 3
    assert "PATCH /collections/docs HTTP/1.0" not in _requests(mock_run)


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_qdrant_snapshot_restarts_paused_optimizers_once(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    statuses: list[str | Exception] = [
        _http(200, {"result": {"status": status}}) for status in ("grey", "grey", "green")
    ]
    answers = _qdrant_answers(
        {
            "GET /collections/docs": statuses,
            "PATCH /collections/docs": [_http(200, {"result": True})],
        }
    )
    mock_run.side_effect = _qdrant(answers)

    qdrant_snapshot(tmp_path, timeout=60)

    patches = [call for call in mock_run.call_args_list if call.kwargs["input"].startswith("PATCH")]
    assert len(patches) == 1
    assert patches[0].kwargs["input"].endswith('\r\n\r\n{"optimizers_config": {}}')


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_qdrant_snapshot_raises_for_a_red_collection(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    red = _http(200, {"result": {"status": "red", "optimizer_status": {"error": "segment broken"}}})
    mock_run.side_effect = _qdrant(_qdrant_answers({"GET /collections/docs": [red]}))

    with pytest.raises(ServiceCheckError) as exc_info:
        qdrant_snapshot(tmp_path, timeout=60)

    assert str(exc_info.value) == "qdrant: collection docs failed: {'error': 'segment broken'}"


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_qdrant_snapshot_raises_when_a_collection_stays_yellow(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.side_effect = [0, 10, 61]
    yellow = _http(200, {"result": {"status": "yellow"}})
    mock_run.side_effect = _qdrant(_qdrant_answers({"GET /collections/docs": [yellow]}))

    with pytest.raises(ServiceCheckError) as exc_info:
        qdrant_snapshot(tmp_path, timeout=60)

    assert str(exc_info.value) == "qdrant: collection docs is still yellow after 60 s"


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (
            _http(404, '{"status":{"error":"Not found"}}'),
            'qdrant: GET / answered 404: {"status":{"error":"Not found"}}',
        ),
        (_http(200, "not json"), "qdrant: unexpected answer to GET /: not json"),
        ("garbage", "qdrant: unexpected answer to GET /: 'garbage'"),
    ],
)
@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_qdrant_snapshot_raises_for_an_unexpected_answer(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, answer: str, message: str, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    mock_run.side_effect = _qdrant(_qdrant_answers({"GET /": [answer]}))

    with pytest.raises(ServiceCheckError) as exc_info:
        qdrant_snapshot(tmp_path, timeout=60)

    assert str(exc_info.value) == message


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_qdrant_snapshot_translates_an_exec_that_does_not_return(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    answers = _qdrant_answers({"GET /": [subprocess.TimeoutExpired(cmd="docker", timeout=60)]})
    mock_run.side_effect = _qdrant(answers)

    with pytest.raises(ServiceCheckError) as exc_info:
        qdrant_snapshot(tmp_path, timeout=60)

    assert str(exc_info.value) == "qdrant: GET / didn't finish within 30 s"


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_qdrant_snapshot_names_a_failure_without_a_message(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    mock_run.side_effect = _qdrant(_qdrant_answers({"GET /": [ServiceCheckError("")]}))

    with pytest.raises(ServiceCheckError) as exc_info:
        qdrant_snapshot(tmp_path, timeout=60)

    assert str(exc_info.value) == "qdrant: GET /: it failed without a message (or took more than 30 s)"


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_milvus_snapshot_sends_the_body_to_curl_on_stdin(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    mock_run.side_effect = _Milvus({})

    milvus_snapshot(tmp_path, flush=False, timeout=60)

    assert mock_run.call_args == mock.call(
        [
            *["docker", "compose", "exec", "-T", "milvus", "timeout", "30"],
            *["curl", "-sS", "-X", "POST", "-H", "Content-Type: application/json", "--data-binary", "@-"],
            "http://localhost:19530/v2/vectordb/collections/list",
        ],
        cwd=tmp_path,
        raises=ServiceCheckError,
        capture_output=True,
        input='{"dbName": "default"}',
        timeout=EXEC_TIMEOUT + 30,
    )


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_milvus_snapshot_flushes_each_collection_when_asked(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    milvus = _Milvus({"c1": ["LoadStateLoaded"]})
    mock_run.side_effect = milvus

    milvus_snapshot(tmp_path, flush=True, timeout=60)

    flushes = [call for call in mock_run.call_args_list if call.args[0][-1].endswith("collections/flush")]
    assert len(flushes) == 1
    assert flushes[0].kwargs["input"] == '{"dbName": "default", "collectionName": "c1"}'
    assert flushes[0].kwargs["timeout"] == WRITE_TIMEOUT + 30


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_milvus_snapshot_does_not_flush_when_not_asked(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    milvus = _Milvus({"c1": ["LoadStateLoaded"]})
    mock_run.side_effect = milvus

    milvus_snapshot(tmp_path, flush=False, timeout=60)

    assert "collections/flush c1" not in milvus.paths()


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_milvus_snapshot_loads_and_releases_collections_one_at_a_time(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    milvus = _Milvus(
        {
            "c1": ["LoadStateNotLoad", "LoadStateLoading", "LoadStateLoaded"],
            "c2": ["LoadStateNotLoad", "LoadStateLoaded"],
        }
    )
    mock_run.side_effect = milvus

    result = milvus_snapshot(tmp_path, flush=False, timeout=60)

    assert result == DataSnapshot(
        version="", counts={"default.c1": 3, "default.c2": 3}, names=frozenset({"default.c1", "default.c2"})
    )
    assert milvus.paths() == [
        "databases/list",
        "collections/list",
        "collections/get_load_state c1",
        "collections/load c1",
        "collections/get_load_state c1",
        "collections/get_load_state c1",
        "entities/query c1",
        "collections/release c1",
        "collections/get_load_state c2",
        "collections/load c2",
        "collections/get_load_state c2",
        "entities/query c2",
        "collections/release c2",
    ]
    assert milvus.calls[6][1] == {
        "dbName": "default",
        "collectionName": "c1",
        "filter": "",
        "outputFields": ["count(*)"],
        "consistencyLevel": "Strong",
    }


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_milvus_snapshot_leaves_a_loaded_collection_loaded(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    milvus = _Milvus({"c1": ["LoadStateLoaded"]})
    mock_run.side_effect = milvus

    milvus_snapshot(tmp_path, flush=False, timeout=60)

    assert "collections/load c1" not in milvus.paths()
    assert "collections/release c1" not in milvus.paths()


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_milvus_snapshot_compares_an_unloadable_collection_by_name_only(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    milvus = _Milvus({"noindex": ["LoadStateNotLoad"]}, unloadable=frozenset({"noindex"}))
    mock_run.side_effect = milvus

    result = milvus_snapshot(tmp_path, flush=False, timeout=60)

    assert result == DataSnapshot(version="", counts={}, names=frozenset({"default.noindex"}))
    assert "collections/release noindex" not in milvus.paths()


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_milvus_snapshot_releases_a_collection_that_does_not_load_in_time(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.side_effect = [0, 61]
    milvus = _Milvus({"c1": ["LoadStateNotLoad", "LoadStateLoading"]})
    mock_run.side_effect = milvus

    with pytest.raises(ServiceCheckError) as exc_info:
        milvus_snapshot(tmp_path, flush=False, timeout=60)

    assert str(exc_info.value) == "milvus: collection default.c1 isn't loaded after 60 s: LoadStateLoading"
    assert milvus.paths()[-1] == "collections/release c1"


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_milvus_snapshot_keeps_why_a_count_failed_when_the_release_fails_too(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.side_effect = [0, 61]
    milvus = _Milvus({"c1": ["LoadStateNotLoad", "LoadStateLoading"]})

    def answer(command: list[str], **kwargs: Any) -> str:
        if command[-1].endswith("collections/release"):
            return json.dumps({"code": 1, "message": "release refused"})
        return milvus(command, **kwargs)

    mock_run.side_effect = answer

    with pytest.raises(ServiceCheckError) as exc_info:
        milvus_snapshot(tmp_path, flush=False, timeout=60)

    assert str(exc_info.value) == "milvus: collection default.c1 isn't loaded after 60 s: LoadStateLoading"


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ('{"code": 1100, "message": "bad request"}', "milvus: databases/list for {} failed: bad request"),
        ("[1]", "milvus: databases/list for {} failed: [1]"),
        ("<html>", "milvus: unexpected answer to databases/list: <html>"),
    ],
)
@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_milvus_snapshot_raises_for_a_failed_request(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, answer: str, message: str, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    mock_run.return_value = answer

    with pytest.raises(ServiceCheckError) as exc_info:
        milvus_snapshot(tmp_path, flush=False, timeout=60)

    assert str(exc_info.value) == message


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_milvus_snapshot_raises_for_an_unexpected_count(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    milvus = _Milvus({"c1": ["LoadStateLoaded"]})

    def respond(command: list[str], **kwargs: Any) -> str:
        if command[-1].endswith("entities/query"):
            return '{"code": 0, "data": []}'
        return milvus(command, **kwargs)

    mock_run.side_effect = respond

    with pytest.raises(ServiceCheckError) as exc_info:
        milvus_snapshot(tmp_path, flush=False, timeout=60)

    assert str(exc_info.value) == "milvus: unexpected count of collection default.c1: []"


@mock.patch("deepfellow.server.utils.service_checks.run_mongosh")
def test_mongo_snapshot_reads_the_marked_line(mock_run_mongosh: mock.MagicMock, tmp_path: Path):
    data = {"version": "8.2.7", "fcv": "8.0", "counts": {"deepfellow.users": 3, "other.x": 1}}
    mock_run_mongosh.return_value = f"test> | | | DFJSON {json.dumps(data)}\n\ntest> "

    result = mongo_snapshot(tmp_path)

    assert result == DataSnapshot(
        version="8.2.7",
        counts={"deepfellow.users": 3, "other.x": 1},
        names=frozenset({"deepfellow.users", "other.x"}),
        fcv="8.0",
    )


@mock.patch("deepfellow.server.utils.service_checks.run_mongosh")
def test_mongo_snapshot_authenticates_with_the_container_root_account(mock_run_mongosh: mock.MagicMock, tmp_path: Path):
    mock_run_mongosh.return_value = 'DFJSON {"version": "8.2.7", "fcv": "8.2", "counts": {}}'

    mongo_snapshot(tmp_path)

    assert mock_run_mongosh.call_count == 1
    directory, statements = mock_run_mongosh.call_args.args
    assert directory == tmp_path
    assert mock_run_mongosh.call_args.kwargs == {"raises": ServiceCheckError, "timeout": COUNT_TIMEOUT}
    assert statements[0] == (
        'db.getSiblingDB("admin").auth(process.env.MONGO_INITDB_ROOT_USERNAME, process.env.MONGO_INITDB_ROOT_PASSWORD);'
    )
    assert 'if (["local", "config"].includes(d.name)) continue;' in "\n".join(statements)
    assert statements[-1] == 'print("DFJSON " + JSON.stringify(out));'


@pytest.mark.parametrize(
    ("output", "message"),
    [
        ("test> ", "mongo: unexpected output: 'test> '"),
        ("DFJSON [1]", "mongo: unexpected output: 'DFJSON [1]'"),
        ("DFJSON {", "mongo: unexpected output: 'DFJSON {'"),
        ('DFJSON {"version": "8.2.7"}', "mongo: unexpected output of the data check: {'version': '8.2.7'}"),
    ],
)
@mock.patch("deepfellow.server.utils.service_checks.run_mongosh")
def test_mongo_snapshot_raises_for_unexpected_output(
    mock_run_mongosh: mock.MagicMock, output: str, message: str, tmp_path: Path
):
    mock_run_mongosh.return_value = output

    with pytest.raises(ServiceCheckError) as exc_info:
        mongo_snapshot(tmp_path)

    assert str(exc_info.value) == message


@pytest.mark.parametrize(
    ("error", "message"),
    [
        ("Authentication failed.\n", "mongo: reading the data: Authentication failed."),
        ("", f"mongo: reading the data: mongosh failed without a message (or took more than {COUNT_TIMEOUT} s)"),
    ],
)
@mock.patch("deepfellow.server.utils.service_checks.run_mongosh")
def test_mongo_snapshot_names_what_failed(mock_run_mongosh: mock.MagicMock, error: str, message: str, tmp_path: Path):
    mock_run_mongosh.side_effect = ServiceCheckError(error)

    with pytest.raises(ServiceCheckError) as exc_info:
        mongo_snapshot(tmp_path)

    assert str(exc_info.value) == message


@mock.patch("deepfellow.server.utils.service_checks.run_mongosh", return_value='test> DFJSON {"ok": 1}\n')
def test_set_mongo_fcv_confirms_the_change(mock_run_mongosh: mock.MagicMock, tmp_path: Path):
    set_mongo_fcv(tmp_path, "8.2")

    assert mock_run_mongosh.call_count == 1
    statements = mock_run_mongosh.call_args.args[1]
    assert statements[-1] == (
        'print("DFJSON " + JSON.stringify('
        'db.adminCommand({"setFeatureCompatibilityVersion": "8.2", "confirm": true})));'
    )
    assert mock_run_mongosh.call_args.kwargs == {"raises": ServiceCheckError, "timeout": WRITE_TIMEOUT}


@mock.patch("deepfellow.server.utils.service_checks.run_mongosh", return_value='DFJSON {"ok": 0, "errmsg": "no"}')
def test_set_mongo_fcv_raises_when_mongo_refuses(mock_run_mongosh: mock.MagicMock, tmp_path: Path):
    with pytest.raises(ServiceCheckError) as exc_info:
        set_mongo_fcv(tmp_path, "8.2")

    assert str(exc_info.value) == (
        "mongo: setting the feature compatibility version 8.2 failed: {'ok': 0, 'errmsg': 'no'}"
    )


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_falkordb_snapshot_reads_graphs_counts_and_version(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    mock_run.side_effect = _falkordb(_falkordb_answers())

    result = falkordb_snapshot(tmp_path, timeout=60)

    assert result == DataSnapshot(
        version="4.22.6", counts={"knowledge:nodes": 42, "knowledge:edges": 7}, names=frozenset({"knowledge"})
    )


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_falkordb_snapshot_reads_the_password_inside_the_container(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    mock_run.side_effect = _falkordb(_falkordb_answers())

    falkordb_snapshot(tmp_path, timeout=60)

    assert mock_run.call_args == mock.call(
        [
            *["docker", "compose", "exec", "-T", "falkordb", "timeout", str(COUNT_TIMEOUT), "sh", "-c"],
            'case "$REDIS_ARGS" in "--requirepass "*) export REDISCLI_AUTH="${REDIS_ARGS#--requirepass }";; esac; '
            'exec redis-cli -e --no-auth-warning "$@"',
            *["sh", "GRAPH.RO_QUERY", "knowledge", "MATCH ()-[r]->() RETURN count(r)"],
        ],
        cwd=tmp_path,
        raises=ServiceCheckError,
        capture_output=True,
        input="",
        timeout=COUNT_TIMEOUT + 30,
    )


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_falkordb_snapshot_waits_until_the_data_is_loaded(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    answers = _falkordb_answers(
        **{"INFO persistence": ["# Persistence\nloading:1\n", "# Persistence\nloading:0\n"]},
    )
    responder = _falkordb(answers)

    def respond(command: list[str], **kwargs: Any) -> str:
        if mock_run.call_count == 1:
            raise ServiceCheckError("Could not connect to Redis at 127.0.0.1:6379: Connection refused")
        return responder(command, **kwargs)

    mock_run.side_effect = respond

    falkordb_snapshot(tmp_path, timeout=60)

    infos = [call for call in mock_run.call_args_list if call.args[0][REDIS_ARGS_START:] == ["INFO", "persistence"]]
    assert len(infos) == 3
    assert mock_time.sleep.call_count == 2


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_falkordb_snapshot_raises_when_still_loading_in_time(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.side_effect = [0, 61]
    mock_run.side_effect = _falkordb(_falkordb_answers(**{"INFO persistence": ["loading:1\n"]}))

    with pytest.raises(ServiceCheckError) as exc_info:
        falkordb_snapshot(tmp_path, timeout=60)

    assert str(exc_info.value) == "falkordb isn't ready after 60 s: still loading its data"


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_falkordb_snapshot_reads_an_install_without_graphs(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    mock_run.side_effect = _falkordb(_falkordb_answers(**{"GRAPH.LIST": ["\n"], "MODULE LIST": ["name\nvectorset\n"]}))

    result = falkordb_snapshot(tmp_path, timeout=60)

    assert result == DataSnapshot(version="", counts={}, names=frozenset())


@pytest.mark.parametrize(
    ("modules", "version"),
    [
        ("name\nvectorset\nver\n1\npath\n\nargs\n\n" + FALKORDB_MODULES, "4.22.6"),
        ("name\ngraph\nver\n41204\n", "4.12.4"),
        ("name\ngraph\npath\nx\nname\nother\nver\n5\n", ""),
        ("name\ngraph\nver\nunknown\n", ""),
    ],
)
@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_falkordb_snapshot_reads_the_graph_module_version(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, modules: str, version: str, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    mock_run.side_effect = _falkordb(_falkordb_answers(**{"MODULE LIST": [modules]}))

    result = falkordb_snapshot(tmp_path, timeout=60)

    assert result.version == version


@mock.patch("deepfellow.server.utils.service_checks.time")
@mock.patch("deepfellow.server.utils.service_checks.run")
def test_falkordb_snapshot_raises_for_an_unexpected_count(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_time.monotonic.return_value = 0
    answers = _falkordb_answers(**{"GRAPH.RO_QUERY knowledge MATCH (n) RETURN count(n)": ["count(n)\n"]})
    mock_run.side_effect = _falkordb(answers)

    with pytest.raises(ServiceCheckError) as exc_info:
        falkordb_snapshot(tmp_path, timeout=60)

    assert str(exc_info.value) == (
        "falkordb: unexpected answer to MATCH (n) RETURN count(n) on graph knowledge: 'count(n)\\n'"
    )


@mock.patch("deepfellow.server.utils.service_checks.run", return_value="OK\n")
def test_falkordb_save_saves_with_a_long_timeout(mock_run: mock.MagicMock, tmp_path: Path):
    falkordb_save(tmp_path)

    assert mock_run.call_count == 1
    assert mock_run.call_args.args[0][5:7] == ["timeout", str(WRITE_TIMEOUT)]
    assert mock_run.call_args.args[0][REDIS_ARGS_START:] == ["SAVE"]


@mock.patch("deepfellow.server.utils.service_checks.run", return_value="")
def test_falkordb_save_raises_when_not_ok(mock_run: mock.MagicMock, tmp_path: Path):
    with pytest.raises(ServiceCheckError) as exc_info:
        falkordb_save(tmp_path)

    assert str(exc_info.value) == "falkordb: SAVE answered ''"


MONGOSH = ["docker", "compose", "exec", "-T", "mongo", "mongosh", "--quiet"]


@mock.patch("deepfellow.server.utils.service_checks.run", return_value="DFJSON {}\n")
def test_run_mongosh_passes_wrapped_statements_on_stdin_and_returns_output(mock_run: mock.MagicMock, tmp_path: Path):
    # Act
    result = run_mongosh(tmp_path, ["a();", "b();"])

    # Assert
    assert result == "DFJSON {}\n"
    assert mock_run.call_count == 1
    assert mock_run.call_args == mock.call(
        MONGOSH,
        cwd=tmp_path,
        raises=ServiceCheckError,
        capture_output=True,
        input=(
            "try {\n  a();\n  b();\n} catch (error) {\n"
            '  process.stderr.write(String(error.message) + "\\n");\n  quit(1);\n}\n'
        ),
        timeout=None,
    )


@mock.patch("deepfellow.server.utils.service_checks.run", return_value="")
def test_run_mongosh_limits_mongosh_inside_the_container(mock_run: mock.MagicMock, tmp_path: Path):
    # Act
    run_mongosh(tmp_path, ["a();"], timeout=60)

    # Assert
    assert mock_run.call_count == 1
    assert mock_run.call_args.args[0] == [
        "docker",
        "compose",
        "exec",
        "-T",
        "mongo",
        "timeout",
        "60",
        "mongosh",
        "--quiet",
    ]
    assert mock_run.call_args.kwargs["timeout"] == 90


@mock.patch(
    "deepfellow.server.utils.service_checks.run", side_effect=subprocess.TimeoutExpired(cmd="docker", timeout=90)
)
def test_run_mongosh_raises_the_callers_error_when_exec_does_not_return(mock_run: mock.MagicMock, tmp_path: Path):
    # Act
    with pytest.raises(RuntimeError) as exc_info:
        run_mongosh(tmp_path, ["a();"], raises=RuntimeError, timeout=60)

    # Assert
    assert str(exc_info.value) == "mongosh didn't finish within 60 s"


@mock.patch("deepfellow.server.utils.service_checks.run", return_value=None)
def test_run_mongosh_returns_empty_output_when_nothing_was_captured(mock_run: mock.MagicMock, tmp_path: Path):
    # Act
    result = run_mongosh(tmp_path, ["a();"])

    # Assert
    assert result == ""


@mock.patch("deepfellow.server.utils.service_checks.run", return_value="")
def test_run_mongosh_passes_the_callers_error_to_run(mock_run: mock.MagicMock, tmp_path: Path):
    # Act
    run_mongosh(tmp_path, ["a();"], raises=RuntimeError)

    # Assert
    assert mock_run.call_args.kwargs["raises"] is RuntimeError
