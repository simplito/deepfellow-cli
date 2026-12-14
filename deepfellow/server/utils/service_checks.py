# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Data checks of the bundled services, taken before their upgrade and after each of its steps.

Each check reads what a service holds - its collections, databases or graphs, with exact counts - into a
`DataSnapshot`, and `compare()` tells what changed. The checks change no data, apart from the flush and save that
make what is on disk match what they count. They run only `docker compose exec`, each command under an in-container
`timeout`, and they read any credentials inside the container, so no secret is passed in arguments.
"""

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from deepfellow.common.echo import echo
from deepfellow.common.registry import parse_version
from deepfellow.common.system import run

# Seconds a single in-container command may take before `timeout` stops it.
EXEC_TIMEOUT = 30
# Seconds the CLI waits for `docker compose exec` beyond a command's own in-container `timeout`.
EXEC_GRACE = 30
# Counting may scan a whole collection; a flush or save writes everything that is still in memory.
COUNT_TIMEOUT = 600
WRITE_TIMEOUT = 1800
POLL_INTERVAL = 2.0
# Printed before the JSON a mongosh script returns, since mongosh also echoes the prompt and statement values.
MONGO_OUTPUT_MARKER = "DFJSON "

# The Qdrant image has bash but no curl: a raw HTTP/1.0 request (never chunked, closed after the answer) is sent
# through bash's /dev/tcp.
_QDRANT_REQUEST = ["bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/6333 && cat >&3 && cat <&3"]
_MILVUS_URL = "http://localhost:19530/v2/vectordb/"
# Reads the password the running container was started with; a password-less FalkorDB gets no AUTH.
_REDIS_CLI = (
    'case "$REDIS_ARGS" in "--requirepass "*) export REDISCLI_AUTH="${REDIS_ARGS#--requirepass }";; esac; '
    'exec redis-cli -e --no-auth-warning "$@"'
)
_MONGO_AUTH = (
    'db.getSiblingDB("admin").auth(process.env.MONGO_INITDB_ROOT_USERNAME, process.env.MONGO_INITDB_ROOT_PASSWORD);'
)
_MONGO_SNAPSHOT = [
    _MONGO_AUTH,
    "const out = {version: db.version(), counts: {},"
    " fcv: db.adminCommand({getParameter: 1, featureCompatibilityVersion: 1}).featureCompatibilityVersion.version};",
    "for (const d of db.adminCommand({listDatabases: 1}).databases) {",
    '  if (["local", "config"].includes(d.name)) continue;',
    "  const s = db.getSiblingDB(d.name);",
    '  for (const c of s.getCollectionInfos({type: "collection"})) {',
    '    if (c.name.startsWith("system.")) continue;',
    "    out.counts[`${d.name}.${c.name}`] = s.getCollection(c.name).countDocuments({});",
    "  }",
    "}",
    f'print("{MONGO_OUTPUT_MARKER}" + JSON.stringify(out));',
]


class ServiceCheckError(Exception):
    """Raised when a bundled service's data can't be read, or differs from before its upgrade."""


@dataclass(frozen=True)
class DataSnapshot:
    """What a bundled service holds, as its data check read it.

    Attributes:
        version: The version the service reports; empty when it can't tell (Milvus).
        counts: Exact count of each collection or graph, e.g. `deepfellow.users` or `graph:nodes`.
        names: Every collection, alias or graph, including those that can't be counted.
        fcv: MongoDB's feature compatibility version; `None` for the other services.
    """

    version: str
    counts: dict[str, int] = field(default_factory=dict)
    names: frozenset[str] = frozenset()
    fcv: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the snapshot as JSON-serialisable data, e.g. for the upgrade record."""
        return {"version": self.version, "counts": dict(self.counts), "names": sorted(self.names), "fcv": self.fcv}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DataSnapshot":
        """Read a snapshot back from what `to_dict` returned."""
        return cls(
            version=data["version"],
            counts={key: int(value) for key, value in data["counts"].items()},
            names=frozenset(data["names"]),
            fcv=data.get("fcv"),
        )


def compare(
    service: str, before: DataSnapshot, after: DataSnapshot, expected_version: tuple[int, ...] | None = None
) -> None:
    """Check that a service holds the same data as before, and runs the expected version.

    Args:
        service: The service name, for the message.
        before: The snapshot from before the upgrade.
        after: The snapshot taken now.
        expected_version: The version the step's image has, e.g. `(1, 16, 3)`; the reported version must start
            with it. Not checked when `None` or when the service reports no version.

    Raises:
        ServiceCheckError: Listing every difference.
    """
    differences = []
    if (
        expected_version is not None
        and after.version
        and (parse_version(after.version) or ())[: len(expected_version)] != expected_version
    ):
        expected = ".".join(str(part) for part in expected_version)
        differences.append(f"it runs version {after.version}, not {expected}")
    if missing := before.names - after.names:
        differences.append(f"missing: {', '.join(sorted(missing))}")
    if added := after.names - before.names:
        differences.append(f"not there before: {', '.join(sorted(added))}")
    for key in sorted(before.counts.keys() | after.counts.keys()):
        count_before, count_after = before.counts.get(key), after.counts.get(key)
        if count_before != count_after:
            differences.append(f"{key} has {_count_text(count_after)}, {_count_text(count_before)} before")
    if differences:
        raise ServiceCheckError(
            f"The data in {service} isn't the same as before the upgrade: {'; '.join(differences)}."
        )


def qdrant_snapshot(directory: Path, *, timeout: float) -> DataSnapshot:
    """Read Qdrant's collections, aliases and exact point counts, once every collection is green.

    Waits for Qdrant to be ready and for each collection's optimizers to finish, as a version upgrade may migrate
    or optimize segments first. A collection whose optimizers are paused (grey) is nudged once.

    Args:
        directory: The install directory, where `compose.yaml` is.
        timeout: Seconds to wait for Qdrant and its collections in total.

    Returns:
        Points per collection; the collections and `alias:<alias>-><collection>` as names.

    Raises:
        ServiceCheckError: When Qdrant isn't ready or a collection isn't green in time, a collection is red, or a
            request fails.
    """
    deadline = time.monotonic() + timeout
    _wait_for_qdrant(directory, deadline, timeout)
    version = str(_qdrant_result(directory, "GET", "/", key="version"))
    collections = sorted(item["name"] for item in _qdrant_result(directory, "GET", "/collections")["collections"])
    aliases = {
        f"alias:{item['alias_name']}->{item['collection_name']}"
        for item in _qdrant_result(directory, "GET", "/aliases")["aliases"]
    }
    counts = {}
    for collection in collections:
        _wait_for_green(directory, collection, deadline, timeout)
        path = f"/collections/{quote(collection, safe='')}/points/count"
        result = _qdrant_result(directory, "POST", path, {"exact": True}, timeout=COUNT_TIMEOUT)
        counts[collection] = int(result["count"])
    return DataSnapshot(version=version, counts=counts, names=frozenset(collections) | aliases)


def milvus_snapshot(directory: Path, *, flush: bool, timeout: float) -> DataSnapshot:
    """Read Milvus' databases and collections, and each collection's exact entity count.

    Collections are loaded one at a time, only for counting, and released again unless they were loaded before, so
    a large install never holds more in memory than it did. A collection that can't load (e.g. it has no index) is
    compared by name only.

    Args:
        directory: The install directory, where `compose.yaml` is.
        flush: Flush each collection first, so everything counted is in object storage; done before the upgrade.
        timeout: Seconds to wait for collections to load in total.

    Returns:
        Entities per `<database>.<collection>`; every collection as a name, the database Milvus reports no version.

    Raises:
        ServiceCheckError: When a request fails or a collection doesn't load in time.
    """
    deadline = time.monotonic() + timeout
    names = set()
    counts = {}
    for database in _milvus(directory, "databases/list", {}):
        for collection in _milvus(directory, "collections/list", {"dbName": database}):
            key = f"{database}.{collection}"
            target = {"dbName": database, "collectionName": collection}
            names.add(key)
            if flush:
                _milvus(directory, "collections/flush", target, timeout=WRITE_TIMEOUT)
            count = _milvus_count(directory, target, deadline, timeout)
            if count is not None:
                counts[key] = count
    return DataSnapshot(version="", counts=counts, names=frozenset(names))


def mongo_snapshot(directory: Path) -> DataSnapshot:
    """Read MongoDB's version, feature compatibility version and the documents in every collection.

    Skips the `local` and `config` databases and `system.*` collections, which MongoDB changes by itself.

    Args:
        directory: The install directory, where `compose.yaml` is.

    Returns:
        Documents per `<database>.<collection>`, with the collections as names.

    Raises:
        ServiceCheckError: When mongosh fails or its output can't be read.
    """
    data = _mongosh(directory, _MONGO_SNAPSHOT, what="reading the data", timeout=COUNT_TIMEOUT)
    try:
        counts = {str(key): int(value) for key, value in data["counts"].items()}
        return DataSnapshot(version=str(data["version"]), counts=counts, names=frozenset(counts), fcv=str(data["fcv"]))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ServiceCheckError(f"mongo: unexpected output of the data check: {data}") from exc


def set_mongo_fcv(directory: Path, fcv: str) -> None:
    """Set MongoDB's feature compatibility version, which a patch upgrade leaves as it was.

    Args:
        directory: The install directory, where `compose.yaml` is.
        fcv: The feature compatibility version, e.g. `8.2`.

    Raises:
        ServiceCheckError: When MongoDB refuses it.
    """
    command = json.dumps({"setFeatureCompatibilityVersion": fcv, "confirm": True})
    statements = [_MONGO_AUTH, f'print("{MONGO_OUTPUT_MARKER}" + JSON.stringify(db.adminCommand({command})));']
    what = f"setting the feature compatibility version {fcv}"
    result = _mongosh(directory, statements, what=what, timeout=WRITE_TIMEOUT)
    if result.get("ok") != 1:
        raise ServiceCheckError(f"mongo: setting the feature compatibility version {fcv} failed: {result}")


def falkordb_snapshot(directory: Path, *, timeout: float) -> DataSnapshot:
    """Read FalkorDB's graphs and the nodes and relationships in each, once it has loaded its data.

    Args:
        directory: The install directory, where `compose.yaml` is.
        timeout: Seconds to wait for FalkorDB to load its data.

    Returns:
        `<graph>:nodes` and `<graph>:edges` counts, with the graphs as names, and the graph module's version.

    Raises:
        ServiceCheckError: When FalkorDB doesn't load in time or a command fails.
    """
    _wait_for_falkordb(directory, time.monotonic() + timeout, timeout)
    version = _falkordb_version(_redis(directory, "MODULE", "LIST"))
    graphs = [line for line in _redis(directory, "GRAPH.LIST").splitlines() if line]
    counts = {}
    for graph in graphs:
        counts[f"{graph}:nodes"] = _graph_count(directory, graph, "MATCH (n) RETURN count(n)")
        counts[f"{graph}:edges"] = _graph_count(directory, graph, "MATCH ()-[r]->() RETURN count(r)")
    return DataSnapshot(version=version, counts=counts, names=frozenset(graphs))


def falkordb_save(directory: Path) -> None:
    """Write FalkorDB's data to disk, so the backup and the new version have all of it.

    Args:
        directory: The install directory, where `compose.yaml` is.

    Raises:
        ServiceCheckError: When the save fails.
    """
    output = _redis(directory, "SAVE", timeout=WRITE_TIMEOUT)
    if output.strip() != "OK":
        raise ServiceCheckError(f"falkordb: SAVE answered {output.strip()!r}")


def exec_command(service: str) -> list[str]:
    """Return the command that runs a command in a service's container, reading stdin."""
    return ["docker", "compose", "exec", "-T", service]


def _exec(
    directory: Path, service: str, command: list[str], *, what: str, stdin: str = "", timeout: int = EXEC_TIMEOUT
) -> str:
    """Run a command in a service's container under `timeout`, and return its stdout.

    Raises:
        ServiceCheckError: When the command fails, or exec doesn't return in time.
    """
    try:
        output = run(
            [*exec_command(service), "timeout", str(timeout), *command],
            cwd=directory,
            raises=ServiceCheckError,
            capture_output=True,
            input=stdin,
            timeout=timeout + EXEC_GRACE,
        )
    except subprocess.TimeoutExpired as exc:
        raise ServiceCheckError(f"{service}: {what} didn't finish within {timeout} s") from exc
    except ServiceCheckError as exc:
        reason = str(exc).strip() or f"it failed without a message (or took more than {timeout} s)"
        raise ServiceCheckError(f"{service}: {what}: {reason}") from exc
    return output or ""


def run_mongosh(
    directory: Path,
    statements: list[str],
    raises: type[Exception] = ServiceCheckError,
    timeout: int | None = None,
) -> str:
    """Run mongosh statements in the `mongo` container, passed on stdin so no secret shows up in arguments.

    The statements are wrapped in a `try`/`catch` that writes the error to stderr and does `quit(1)` - mongosh
    exits with 0 after an uncaught error in a stdin script, and its `print` and `console.error` both go to stdout.

    Args:
        directory: The install directory, where `compose.yaml` is.
        statements: The mongosh statements to run, in order.
        raises: The exception raised, with mongosh's stderr, when the statements fail.
        timeout: Seconds mongosh may run; it is then stopped inside the container. No limit when `None`.

    Returns:
        What mongosh printed. It echoes the value of each statement read from stdin, so callers mark their own
        output rather than reading the last line.

    Raises:
        Exception: `raises`, when mongosh fails or runs out of time.
    """
    body = "\n".join(f"  {statement}" for statement in statements)
    script = (
        f'try {{\n{body}\n}} catch (error) {{\n  process.stderr.write(String(error.message) + "\\n");\n  quit(1);\n}}\n'
    )
    exec_mongo = exec_command("mongo")
    command = [*exec_mongo, "mongosh", "--quiet"]
    if timeout is not None:
        # The in-container `timeout` stops mongosh itself; the CLI's own limit is only a backstop for exec.
        command = [*exec_mongo, "timeout", str(timeout), "mongosh", "--quiet"]
    try:
        output = run(
            command,
            cwd=directory,
            raises=raises,
            capture_output=True,
            input=script,
            timeout=None if timeout is None else timeout + EXEC_GRACE,
        )
    except subprocess.TimeoutExpired as exc:
        raise raises(f"mongosh didn't finish within {timeout} s") from exc
    return output or ""


def _qdrant_request(
    directory: Path, method: str, path: str, body: dict[str, Any] | None = None, *, timeout: int = EXEC_TIMEOUT
) -> tuple[int, str]:
    """Send one HTTP request to Qdrant inside its container, returning the status code and the body."""
    payload = json.dumps(body) if body is not None else ""
    headers = f"{method} {path} HTTP/1.0\r\nHost: localhost\r\n"
    if body is not None:
        headers += f"Content-Type: application/json\r\nContent-Length: {len(payload.encode())}\r\n"
    output = _exec(
        directory, "qdrant", _QDRANT_REQUEST, what=f"{method} {path}", stdin=f"{headers}\r\n{payload}", timeout=timeout
    )
    # run() reads output as text, which turns the header lines' \r\n into \n.
    head, separator, response_body = output.replace("\r\n", "\n").partition("\n\n")
    status_line = head.partition("\n")[0].split()
    if not separator or len(status_line) < 2 or not status_line[1].isdigit():
        raise ServiceCheckError(f"qdrant: unexpected answer to {method} {path}: {output[:200]!r}")
    return int(status_line[1]), response_body


def _qdrant_result(
    directory: Path,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    *,
    key: str = "result",
    timeout: int = EXEC_TIMEOUT,
) -> Any:
    """Send a request to Qdrant and return `key` from its JSON answer, which must be a success."""
    status, response_body = _qdrant_request(directory, method, path, body, timeout=timeout)
    if not 200 <= status < 300:
        raise ServiceCheckError(f"qdrant: {method} {path} answered {status}: {response_body[:200]}")
    try:
        return json.loads(response_body)[key]
    except (ValueError, KeyError, TypeError) as exc:
        raise ServiceCheckError(f"qdrant: unexpected answer to {method} {path}: {response_body[:200]}") from exc


def _wait_for_qdrant(directory: Path, deadline: float, timeout: float) -> None:
    """Wait until Qdrant reports ready; a refused connection or a restarting container counts as starting."""
    while True:
        try:
            status, _ = _qdrant_request(directory, "GET", "/readyz")
        except ServiceCheckError as exc:
            reason = str(exc)
        else:
            if status == 200:
                return
            reason = f"/readyz answered {status}"
        if time.monotonic() >= deadline:
            raise ServiceCheckError(f"qdrant isn't ready after {timeout:.0f} s: {reason}")
        echo.debug(f"Waiting for qdrant: {reason}")
        time.sleep(POLL_INTERVAL)


def _wait_for_green(directory: Path, collection: str, deadline: float, timeout: float) -> None:
    """Wait until a collection is green; paused optimizers (grey) are restarted once, red fails at once."""
    path = f"/collections/{quote(collection, safe='')}"
    nudged = False
    while True:
        info = _qdrant_result(directory, "GET", path)
        status = info.get("status")
        if status == "green":
            return
        if status == "red":
            raise ServiceCheckError(f"qdrant: collection {collection} failed: {info.get('optimizer_status')}")
        if status == "grey" and not nudged:
            # Grey means optimizations are pending but not running, as after a restart; any update restarts them.
            _qdrant_result(directory, "PATCH", path, {"optimizers_config": {}})
            nudged = True
        if time.monotonic() >= deadline:
            raise ServiceCheckError(f"qdrant: collection {collection} is still {status} after {timeout:.0f} s")
        echo.debug(f"Waiting for qdrant collection {collection}: {status}")
        time.sleep(POLL_INTERVAL)


def _milvus(directory: Path, path: str, body: dict[str, Any], *, timeout: int = EXEC_TIMEOUT) -> Any:
    """Send a request to Milvus' REST API inside its container, and return the `data` of its success answer."""
    command = ["curl", "-sS", "-X", "POST", "-H", "Content-Type: application/json", "--data-binary", "@-"]
    output = _exec(
        directory, "milvus", [*command, _MILVUS_URL + path], what=path, stdin=json.dumps(body), timeout=timeout
    )
    try:
        answer = json.loads(output)
    except ValueError as exc:
        raise ServiceCheckError(f"milvus: unexpected answer to {path}: {output[:200]}") from exc
    if not isinstance(answer, dict) or answer.get("code") != 0:
        message = answer.get("message", answer) if isinstance(answer, dict) else answer
        raise ServiceCheckError(f"milvus: {path} for {body} failed: {message}")
    return answer.get("data")


def _milvus_load_state(directory: Path, target: dict[str, str]) -> str:
    return str(_milvus(directory, "collections/get_load_state", target).get("loadState", ""))


def _milvus_count(directory: Path, target: dict[str, str], deadline: float, timeout: float) -> int | None:
    """Count a collection's entities, loading it first if needed; `None` when it can't be loaded."""
    name = f"{target['dbName']}.{target['collectionName']}"
    loaded_here = False
    if _milvus_load_state(directory, target) == "LoadStateNotLoad":
        try:
            _milvus(directory, "collections/load", target)
        except ServiceCheckError as exc:
            echo.debug(f"Milvus collection {name} can't be loaded, comparing its name only: {exc}")
            return None
        loaded_here = True
    try:
        # A query on a collection that is still loading counts nothing.
        while (load_state := _milvus_load_state(directory, target)) != "LoadStateLoaded":
            if time.monotonic() >= deadline:
                raise ServiceCheckError(f"milvus: collection {name} isn't loaded after {timeout:.0f} s: {load_state}")
            time.sleep(POLL_INTERVAL)
        query = {**target, "filter": "", "outputFields": ["count(*)"], "consistencyLevel": "Strong"}
        rows = _milvus(directory, "entities/query", query, timeout=COUNT_TIMEOUT)
        try:
            return int(rows[0]["count(*)"])
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise ServiceCheckError(f"milvus: unexpected count of collection {name}: {rows}") from exc
    finally:
        if loaded_here:
            # A failed release mustn't hide why the count failed; the collection only stays in memory.
            try:
                _milvus(directory, "collections/release", target)
            except ServiceCheckError as exc:
                echo.debug(f"Unable to release Milvus collection {name}: {exc}")


def _mongosh(directory: Path, statements: list[str], *, what: str, timeout: int) -> dict[str, Any]:
    """Run mongosh statements that print one JSON object after `MONGO_OUTPUT_MARKER`, and return that object."""
    try:
        output = run_mongosh(directory, statements, raises=ServiceCheckError, timeout=timeout)
    except ServiceCheckError as exc:
        reason = str(exc).strip() or f"mongosh failed without a message (or took more than {timeout} s)"
        raise ServiceCheckError(f"mongo: {what}: {reason}") from exc
    return _marked_json(output)


def _marked_json(output: str) -> dict[str, Any]:
    """Return the JSON object mongosh printed after `MONGO_OUTPUT_MARKER`."""
    for line in output.splitlines():
        _, marker, data = line.partition(MONGO_OUTPUT_MARKER)
        if marker:
            try:
                parsed = json.loads(data)
            except ValueError:
                break
            if isinstance(parsed, dict):
                return parsed
            break
    raise ServiceCheckError(f"mongo: unexpected output: {output[-200:]!r}")


def _redis(directory: Path, *args: str, timeout: int = EXEC_TIMEOUT) -> str:
    """Run a command with redis-cli in the FalkorDB container; arguments go in as they are, without quoting."""
    return _exec(directory, "falkordb", ["sh", "-c", _REDIS_CLI, "sh", *args], what=" ".join(args), timeout=timeout)


def _wait_for_falkordb(directory: Path, deadline: float, timeout: float) -> None:
    """Wait until FalkorDB has loaded its data; it answers other commands with an error until then."""
    while True:
        try:
            output = _redis(directory, "INFO", "persistence")
        except ServiceCheckError as exc:
            reason = str(exc)
        else:
            if "loading:0" in output.splitlines():
                return
            reason = "still loading its data"
        if time.monotonic() >= deadline:
            raise ServiceCheckError(f"falkordb isn't ready after {timeout:.0f} s: {reason}")
        echo.debug(f"Waiting for falkordb: {reason}")
        time.sleep(POLL_INTERVAL)


def _falkordb_version(module_list: str) -> str:
    """Read the graph module's version from `MODULE LIST` (`42206` is 4.22.6); empty when it isn't listed."""
    lines = [line.strip() for line in module_list.splitlines()]
    for index in range(len(lines) - 1):
        if lines[index] == "name" and lines[index + 1] == "graph":
            for key, value in zip(lines[index + 2 :: 2], lines[index + 3 :: 2], strict=False):
                if key == "name":
                    break
                if key == "ver" and value.isdigit():
                    number = int(value)
                    return f"{number // 10000}.{number // 100 % 100}.{number % 100}"
    return ""


def _graph_count(directory: Path, graph: str, query: str) -> int:
    """Run a counting query on a graph; its first reply line is the column name, the second the count."""
    output = _redis(directory, "GRAPH.RO_QUERY", graph, query, timeout=COUNT_TIMEOUT)
    lines = output.splitlines()
    if len(lines) < 2 or not lines[1].strip().isdigit():
        raise ServiceCheckError(f"falkordb: unexpected answer to {query} on graph {graph}: {output[:200]!r}")
    return int(lines[1])


def _count_text(count: int | None) -> str:
    return "no count" if count is None else str(count)
