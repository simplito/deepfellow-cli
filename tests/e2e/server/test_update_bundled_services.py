# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Upgrading the bundled services of an install made by an earlier CLI, with real Docker.

Every test starts from an install made by the CLI of an earlier release on its Server image (0.36, the last one with
the old service versions, or 0.33 for a Milvus on MinIO), puts data in its services, and updates or reinstalls it with
this CLI, as a customer does. The data must be the same on the bundled versions. The sandbox Docker daemon and the
other fixtures are in `conftest.py`.

It needs:

- `DF_E2E_SERVICE_UPGRADE=1`, as the tests pull several GB of images and take about half an hour once those are
  cached in the sandbox's volume, longer on the first run;
- a Docker engine that runs privileged containers, `git` with the tags `v0.36.0` and `v0.33.0`, and `uv`;
- network access, for the Server images 0.33, 0.36 and 0.42 and every image on the services' upgrade paths;
- `minio/minio:RELEASE.2024-12-18T13-15-44Z` in this machine's Docker for the Milvus on MinIO, as MinIO no longer
  publishes it (without it that test is skipped).

Optional: `DF_E2E_SERVICE_UPGRADE_LARGE_FILE=1` also runs a backup and restore of a file over 8 GiB, which needs
about 30 GB of free space in the work directory and Docker's.
"""

import json
import os
import subprocess
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pytest
import yaml

from deepfellow.common.config import read_env_file
from deepfellow.common.defaults import (
    DOCKER_COMPOSE_CONFIG_FILENAME,
    ETCD_IMAGE,
    FALKORDB_IMAGE,
    MILVUS_IMAGE,
    MONGO_IMAGE,
    QDRANT_IMAGE,
    QDRANT_UPGRADE_PATH,
    RABBITMQ_IMAGE,
    SEAWEEDFS_IMAGE,
    SERVICE_BACKUPS_SUBDIRECTORY,
    SERVICE_UPGRADE_RECORD,
    VOLUME_HELPER_IMAGE,
)
from deepfellow.server.utils.service_checks import (
    DataSnapshot,
    falkordb_snapshot,
    milvus_snapshot,
    mongo_snapshot,
    qdrant_snapshot,
)

from .conftest import (
    INFRA_DOCKER_NETWORK,
    MONGO_SERVER_IMAGE_042,
    SERVER_IMAGE_HUB,
    Cli,
    Sandbox,
    copy_image_from_host,
    current_cli,
    host_has_image,
    old_cli_in,
    output,
)

SERVICE_UPGRADE_ENV_NAME = "DF_E2E_SERVICE_UPGRADE"
LARGE_FILE_ENV_NAME = "DF_E2E_SERVICE_UPGRADE_LARGE_FILE"

# Skipped before any fixture runs, so a run of the other e2e tests doesn't start a sandbox for these.
pytestmark = pytest.mark.skipif(
    not os.environ.get(SERVICE_UPGRADE_ENV_NAME),
    reason=f"set {SERVICE_UPGRADE_ENV_NAME}=1 to run the upgrade of the bundled services (slow, pulls several GB)",
)

OLD_TAG = "v0.36.0"
OLD_SERVER_IMAGE = f"{SERVER_IMAGE_HUB}:{OLD_TAG}"
MINIO_TAG = "v0.33.0"
MINIO_SERVER_IMAGE = f"{SERVER_IMAGE_HUB}:{MINIO_TAG}"
# The MinIO image 0.33 installs; MinIO no longer publishes it, so it comes from this machine's Docker.
MINIO_IMAGE = "minio/minio:RELEASE.2024-12-18T13-15-44Z"
# The first release on MongoDB that runs with the bundled services; a move to PostgreSQL is optional on it.
TARGET_IMAGE = MONGO_SERVER_IMAGE_042
# The MongoDB image 0.36 installs, and what a floating `mongo:8` was when 0.2.0 made its installs.
MONGO_036_IMAGE = "mongo:8.2.7@sha256:7abfba0d07c9330373f8173981ea4d09cd8a82cdf0e86ccaf7008848d1d24f62"
FLOATING_MONGO_IMAGE = "mongo:8"

QDRANT_POINTS = 500
GRAPH_NODES = 100
GRAPH_EDGES = 50
MONGO_DOCUMENTS = 120
MILVUS_ROWS = 300
# Over 8 GiB, the largest file an old (ustar) tar header holds; SeaweedFS' volume files reach about 30 GB.
LARGE_FILE_MIB = 8400

QDRANT_STEPS_LINE = "qdrant: v1.15 -> v1.19.2 (through v1.16.3, v1.17.1, v1.18.3)"
INTERRUPTED_STEP = "Starting qdrant v1.17.1"
# Long enough for the step's image to be in compose.yaml, short of Qdrant being up on it.
INTERRUPT_DELAY = 3
CHECK_TIMEOUT = 1800


@dataclass(frozen=True)
class ServiceInstall:
    """A running Server install made by an earlier CLI, with this CLI to update or reinstall it."""

    directory: Path
    snapshot_directory: Path
    server_image: str
    old_cli: Cli
    cli: Cli
    sandbox: Sandbox

    def update(
        self, *arguments: str, yes: bool = True, expect_success: bool = True
    ) -> subprocess.CompletedProcess[str]:
        """Run `server update` to `TARGET_IMAGE` with this CLI, backing up under `snapshot_directory`."""
        return self.cli.run(*self.update_arguments(*arguments), yes=yes, expect_success=expect_success)

    def update_arguments(self, *arguments: str) -> list[str]:
        """The arguments of `server update` to `TARGET_IMAGE`, followed by `arguments`."""
        return [
            "server", "update",
            "--directory", str(self.directory),
            "--image", TARGET_IMAGE,
            "--skip-version-check",
            "--snapshot-dir", str(self.snapshot_directory),
            *arguments,
        ]  # fmt: skip

    def compose(self) -> dict[str, Any]:
        """The install's `compose.yaml`."""
        return yaml.safe_load((self.directory / DOCKER_COMPOSE_CONFIG_FILENAME).read_text())

    def compose_image(self, service: str) -> str:
        """The image of a service in `compose.yaml`; the Server's is set in `.env`."""
        if service == "server":
            return read_env_file(self.directory / ".env")["DF_SERVER_IMAGE"]
        return str(self.compose()["services"][service]["image"])

    def assert_images(self, images: dict[str, str]) -> None:
        """Check that each service is on its image, both in its configuration and in its running container."""
        assert {service: self.compose_image(service) for service in images} == images
        assert {service: self.sandbox.container_image(service) for service in images} == images

    def volume(self, container: str, mount: str) -> str:
        """The name of the Docker volume a container has at `mount`."""
        template = f'{{{{range .Mounts}}}}{{{{if eq .Destination "{mount}"}}}}{{{{.Name}}}}{{{{end}}}}{{{{end}}}}'
        return self.sandbox.docker("inspect", container, "--format", template).stdout.strip()

    def record_exists(self) -> bool:
        """Whether an unfinished upgrade of the bundled services left its record."""
        return (self.directory / SERVICE_UPGRADE_RECORD).exists()

    def backups(self, root: Path | None = None) -> list[Path]:
        """The backup directories of the upgrades, under `root` (default: the snapshot directory)."""
        backup_root = (root or self.snapshot_directory) / SERVICE_BACKUPS_SUBDIRECTORY
        return sorted(backup_root.iterdir()) if backup_root.is_dir() else []

    def snapshot(self, read: Callable[[Path], DataSnapshot]) -> DataSnapshot:
        """Read the data of a service with the CLI's own check, against the sandbox daemon."""
        with self.sandbox.as_docker_host():
            return read(self.directory)

    def on_network(self, script: str) -> str:
        """Run a Python script in a container of the install's Server image, on the install's network."""
        completed = self.sandbox.docker(
            "run", "--rm", "-i", "--network", INFRA_DOCKER_NETWORK, "--entrypoint", "python", self.server_image, "-",
            input=script,
        )  # fmt: skip
        return completed.stdout

    def seed_qdrant(self) -> None:
        """Put `QDRANT_POINTS` points in a Qdrant collection `e2e`."""
        self.on_network(_HTTP + _SEED_QDRANT.format(points=QDRANT_POINTS))

    def seed_milvus(self) -> None:
        """Put `MILVUS_ROWS` rows in a Milvus collection `e2e`, with an index, so it loads."""
        self.on_network(_HTTP + _SEED_MILVUS.format(rows=MILVUS_ROWS))

    def seed_falkordb(self) -> None:
        """Create a FalkorDB graph `e2e` of `GRAPH_NODES` nodes and `GRAPH_EDGES` edges."""
        query = f"UNWIND range(1, {GRAPH_EDGES}) AS i CREATE (:Item {{n: i}})-[:NEXT]->(:Item {{n: i + 1000}})"
        # The password is only in the container's REDIS_ARGS, so it stays out of the command line here.
        script = 'REDISCLI_AUTH="${REDIS_ARGS#--requirepass }" exec redis-cli -e --no-auth-warning "$@"'
        self.sandbox.docker("exec", "falkordb", "sh", "-c", script, "sh", "GRAPH.QUERY", "e2e", query)

    def seed_mongo(self) -> None:
        """Put `MONGO_DOCUMENTS` documents in the MongoDB collection `e2e.items`."""
        statement = (
            f'db.getSiblingDB("e2e").items.insertMany(Array.from({{length: {MONGO_DOCUMENTS}}}, (_, i) => ({{n: i}})))'
        )
        script = 'mongosh --quiet -u "$MONGO_INITDB_ROOT_USERNAME" -p "$MONGO_INITDB_ROOT_PASSWORD" --eval "$1"'
        self.sandbox.docker("exec", "mongo", "sh", "-c", script, "sh", statement)


class InstallFactory(Protocol):
    """Make a running install with the CLI of an earlier release (the `old_install` fixture)."""

    def __call__(
        self,
        *arguments: str,
        tag: str = OLD_TAG,
        server_image: str = OLD_SERVER_IMAGE,
        before_start: Callable[[ServiceInstall], None] | None = None,
        unpublished_image: str | None = None,
    ) -> ServiceInstall:
        """Install with `server install <arguments>` of the CLI of `tag`, run `before_start`, and start it.

        `unpublished_image`, which its registry no longer has, is copied from this machine's Docker (or the test is
        skipped); the install then fails only on its pull, the last thing it does.
        """
        ...


_HTTP = """
import json, time, urllib.request

def call(base, method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data, {"Content-Type": "application/json"}, method=method)
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)
"""

_SEED_QDRANT = """
qdrant = "http://qdrant:6333"
call(qdrant, "PUT", "/collections/e2e", {{"vectors": {{"size": 4, "distance": "Dot"}}}})
points = [{{"id": i, "vector": [i, 1, 2, 3], "payload": {{"n": i}}}} for i in range(1, {points} + 1)]
call(qdrant, "PUT", "/collections/e2e/points?wait=true", {{"points": points}})
"""

_SEED_MILVUS = """
milvus = "http://milvus:19530/v2/vectordb"
def milvus_call(path, body):
    result = call(milvus, "POST", path, body)
    if result.get("code") != 0:
        raise SystemExit(f"{{path}}: {{result}}")
    return result
# A quick-setup collection: an `id` primary key and a `vector` field, indexed and loaded.
milvus_call("/collections/create", {{"collectionName": "e2e", "dimension": 4}})
rows = [{{"id": i, "vector": [i, 1.0, 2.0, 3.0]}} for i in range(1, {rows} + 1)]
milvus_call("/entities/insert", {{"collectionName": "e2e", "data": rows}})
"""


@pytest.fixture
def old_install(request: pytest.FixtureRequest, sandbox: Sandbox, old_cli: Callable[[str], Path]) -> InstallFactory:
    """Make a running Server install with the CLI of an earlier release, in a sandbox daemon emptied first."""

    def make(
        *arguments: str,
        tag: str = OLD_TAG,
        server_image: str = OLD_SERVER_IMAGE,
        before_start: Callable[[ServiceInstall], None] | None = None,
        unpublished_image: str | None = None,
    ) -> ServiceInstall:
        sandbox.reset()
        if unpublished_image is not None:
            if not host_has_image(unpublished_image):
                pytest.skip(f"{unpublished_image} is no longer published; pull or load it here to run this test")
            copy_image_from_host(sandbox, unpublished_image)
        root = sandbox.work_directory / f"{request.node.name}-{uuid.uuid4().hex[:8]}"
        home = root / "home"
        home.mkdir(parents=True)
        cli_of_tag = old_cli_in(old_cli(tag), home, sandbox)
        installed = cli_of_tag.run(
            "server", "install",
            "--image", server_image,
            "--port", str(sandbox.server_port),
            "--infra-api-key", "e2e-not-used",
            *arguments,
            expect_success=unpublished_image is None,
        )  # fmt: skip
        if unpublished_image is not None:
            pulled = output(installed)
            failed_pull = f"Image {unpublished_image} Error pull access denied"
            assert installed.returncode == 1, pulled
            assert failed_pull in pulled, pulled
            assert pulled.count(" Error ") == 1, pulled
        install = ServiceInstall(
            directory=home / ".deepfellow" / "server",
            snapshot_directory=root / "snapshots",
            server_image=server_image,
            old_cli=cli_of_tag,
            cli=current_cli(home, sandbox),
            sandbox=sandbox,
        )
        if before_start is not None:
            before_start(install)
        cli_of_tag.run("server", "start", "--directory", str(install.directory))
        return install

    return make


def _set_compose_image(install: ServiceInstall, service: str, image: str) -> None:
    compose = install.compose()
    compose["services"][service]["image"] = image
    (install.directory / DOCKER_COMPOSE_CONFIG_FILENAME).write_text(yaml.safe_dump(compose, sort_keys=False))


def _read_qdrant(directory: Path) -> DataSnapshot:
    return qdrant_snapshot(directory, timeout=CHECK_TIMEOUT)


def _read_falkordb(directory: Path) -> DataSnapshot:
    return falkordb_snapshot(directory, timeout=CHECK_TIMEOUT)


def _read_milvus(directory: Path) -> DataSnapshot:
    return milvus_snapshot(directory, flush=False, timeout=CHECK_TIMEOUT)


def _assert_backup(backup: Path, archives: set[str]) -> None:
    assert {path.name for path in backup.iterdir()} == {*archives, "RESTORE.txt", "images.json"}


def test_update_from_036_upgrades_qdrant_falkordb_mongo_and_rabbitmq_keeping_their_data(
    old_install: InstallFactory,
) -> None:
    # Arrange
    install = old_install("--falkordb-active")
    install.seed_qdrant()
    install.seed_falkordb()
    install.seed_mongo()

    # Act
    updated = install.update()

    # Assert
    install.assert_images(
        {
            "qdrant": QDRANT_IMAGE,
            "falkordb": FALKORDB_IMAGE,
            "mongo": MONGO_IMAGE,
            "rabbitmq": RABBITMQ_IMAGE,
            "server": TARGET_IMAGE,
        }
    )
    assert QDRANT_STEPS_LINE in updated.stdout, output(updated)
    for step in ("v1.16.3 (1/4)", "v1.17.1 (2/4)", "v1.18.3 (3/4)", "v1.19.2 (4/4)"):
        assert f"Starting qdrant {step}" in updated.stdout, output(updated)
    assert install.snapshot(_read_qdrant).counts == {"e2e": QDRANT_POINTS}
    assert install.snapshot(_read_falkordb).counts == {"e2e:nodes": GRAPH_NODES, "e2e:edges": GRAPH_EDGES}
    mongo = install.snapshot(mongo_snapshot)
    assert (mongo.version, mongo.fcv, mongo.counts["e2e.items"]) == ("8.2.12", "8.2", MONGO_DOCUMENTS)
    [backup] = install.backups()
    _assert_backup(backup, {"qdrant_data.tar", "falkordb_data.tar", "mongo.tar"})
    assert not install.record_exists()
    assert "server" in install.sandbox.container_names()


def test_update_from_036_upgrades_milvus_stack_keeping_its_data_and_message_queue(
    old_install: InstallFactory,
) -> None:
    # Arrange
    install = old_install("--vectordb-type", "milvus")
    install.seed_milvus()

    # Act
    updated = install.update()

    # Assert
    install.assert_images(
        {"etcd": ETCD_IMAGE, "seaweedfs": SEAWEEDFS_IMAGE, "milvus": MILVUS_IMAGE, "server": TARGET_IMAGE}
    )
    assert install.snapshot(_read_milvus).counts == {"default.e2e": MILVUS_ROWS}, output(updated)
    assert "MQ_TYPE=woodpecker" in install.compose()["services"]["milvus"]["environment"]
    owner = install.sandbox.docker(
        "run", "--rm", "-v", f"{install.volume('seaweedfs', '/data')}:/data", VOLUME_HELPER_IMAGE,
        "stat", "-c", "%u:%g", "/data",
    )  # fmt: skip
    assert owner.stdout.strip() == "1000:1000"
    [backup] = install.backups()
    _assert_backup(backup, {"etcd.tar", "seaweedfs.tar", "milvus.tar", "mongo.tar"})
    assert not install.record_exists()


def test_update_interrupted_during_qdrant_step_is_continued_by_next_update(old_install: InstallFactory) -> None:
    # Arrange
    install = old_install()
    install.seed_qdrant()

    # Act
    interrupted = install.cli.run_interrupted(INTERRUPTED_STEP, *install.update_arguments(), delay=INTERRUPT_DELAY)
    record_left = install.record_exists()
    image_left = install.compose_image("qdrant")
    refused_start = install.cli.run("server", "start", "--directory", str(install.directory), expect_success=False)
    continued = install.update()

    # Assert
    assert interrupted.returncode == 130, output(interrupted)
    assert "Upgrading qdrant stopped at qdrant/qdrant:v1.17.1@" in interrupted.stdout, output(interrupted)
    assert "To continue:" in interrupted.stdout, output(interrupted)
    assert record_left
    assert image_left == QDRANT_UPGRADE_PATH[1], output(interrupted)
    assert refused_start.returncode == 1, output(refused_start)
    assert "upgrade of the bundled services is unfinished" in output(refused_start)
    assert "through v1.17.1, v1.18.3" in continued.stdout, output(continued)
    assert "Backing up server_qdrant_data" not in continued.stdout, output(continued)
    install.assert_images({"qdrant": QDRANT_IMAGE, "server": TARGET_IMAGE})
    assert install.snapshot(_read_qdrant).counts == {"e2e": QDRANT_POINTS}
    assert len(install.backups()) == 1
    assert not install.record_exists()
    # It ran before the interrupted update stopped it.
    assert "server" in install.sandbox.container_names()


def test_update_non_interactive_without_yes_keeps_bundled_service_images(old_install: InstallFactory) -> None:
    # Arrange
    install = old_install()
    images_before = {service: install.compose_image(service) for service in ("qdrant", "mongo", "rabbitmq")}

    # Act
    updated = install.update(yes=False)

    # Assert
    assert "upgrades them only with --yes" in output(updated)
    install.assert_images({**images_before, "server": TARGET_IMAGE})
    assert install.backups() == []
    assert not install.record_exists()


def _move_to_postgres(install: ServiceInstall) -> None:
    """Move the install's data to PostgreSQL with this CLI, keeping the services as they are: a reinstall needs it."""
    install.update("--migrate-database", "--skip-service-upgrade")
    assert install.compose_image("qdrant") == "qdrant/qdrant:v1.15"


def _reinstall(install: ServiceInstall, *arguments: str) -> subprocess.CompletedProcess[str]:
    reinstalled = install.cli.run(
        "server", "install",
        "--directory", str(install.directory),
        "--force-install",
        "--image", TARGET_IMAGE,
        "--port", str(install.sandbox.server_port),
        "--infra-api-key", "e2e-not-used",
        "--falkordb-active",
        "--skip-version-check",
        *arguments,
    )  # fmt: skip
    install.cli.run("server", "start", "--directory", str(install.directory))
    return reinstalled


def test_reinstall_upgrades_bundled_services_before_rewriting_compose(old_install: InstallFactory) -> None:
    # Arrange
    install = old_install("--falkordb-active")
    install.seed_qdrant()
    install.seed_falkordb()
    _move_to_postgres(install)

    # Act
    reinstalled = _reinstall(install)

    # Assert
    assert QDRANT_STEPS_LINE in reinstalled.stdout, output(reinstalled)
    install.assert_images(
        {"qdrant": QDRANT_IMAGE, "falkordb": FALKORDB_IMAGE, "rabbitmq": RABBITMQ_IMAGE, "server": TARGET_IMAGE}
    )
    assert install.snapshot(_read_qdrant).counts == {"e2e": QDRANT_POINTS}
    assert install.snapshot(_read_falkordb).counts == {"e2e:nodes": GRAPH_NODES, "e2e:edges": GRAPH_EDGES}
    [backup] = install.backups(install.cli.home / ".deepfellow" / "db-snapshots")
    _assert_backup(backup, {"qdrant_data.tar", "falkordb_data.tar"})
    assert not install.record_exists()


def test_reinstall_with_skip_service_upgrade_keeps_bundled_service_images(old_install: InstallFactory) -> None:
    # Arrange
    install = old_install("--falkordb-active")
    install.seed_qdrant()
    _move_to_postgres(install)

    # Act
    _reinstall(install, "--skip-service-upgrade")

    # Assert
    install.assert_images(
        {"qdrant": "qdrant/qdrant:v1.15", "falkordb": "falkordb/falkordb:v4.12.4", "server": TARGET_IMAGE}
    )
    assert install.snapshot(_read_qdrant).counts == {"e2e": QDRANT_POINTS}
    assert install.backups(install.cli.home / ".deepfellow" / "db-snapshots") == []


def _floating_mongo_on_8_2_7(install: ServiceInstall) -> None:
    """Name the floating `mongo:8` in compose, as 0.2.0 did, and have it be 8.2.7, as it was then."""
    install.sandbox.docker("tag", MONGO_036_IMAGE, FLOATING_MONGO_IMAGE)
    _set_compose_image(install, "mongo", FLOATING_MONGO_IMAGE)


def _floating_mongo_from_registry(install: ServiceInstall) -> None:
    """Name the floating `mongo:8` in compose, as 0.2.0 did, as it is in the registry today (8.3 or newer)."""
    install.sandbox.docker("image", "rm", FLOATING_MONGO_IMAGE, check=False)
    install.sandbox.docker("pull", "--quiet", FLOATING_MONGO_IMAGE, timeout=1800)
    _set_compose_image(install, "mongo", FLOATING_MONGO_IMAGE)


def test_update_upgrades_floating_mongo_8_on_8_2(old_install: InstallFactory) -> None:
    # Arrange
    install = old_install(before_start=_floating_mongo_on_8_2_7)
    install.seed_mongo()

    # Act
    updated = install.update()

    # Assert
    assert "mongo: 8 -> 8.2.12" in updated.stdout, output(updated)
    install.assert_images({"mongo": MONGO_IMAGE})
    mongo = install.snapshot(mongo_snapshot)
    assert (mongo.version, mongo.fcv, mongo.counts["e2e.items"]) == ("8.2.12", "8.2", MONGO_DOCUMENTS)


def test_update_keeps_floating_mongo_8_on_newer_version_pinned(old_install: InstallFactory) -> None:
    # Arrange
    install = old_install(before_start=_floating_mongo_from_registry)
    install.seed_mongo()
    version = install.snapshot(mongo_snapshot).version
    if tuple(int(part) for part in version.split(".")[:2]) <= (8, 2):
        pytest.skip(f"{FLOATING_MONGO_IMAGE} is MongoDB {version} in the registry today, not 8.3 or newer")

    # Act
    updated = install.update()

    # Assert
    assert "mongo: 8, pinned to the digest it runs" in updated.stdout, output(updated)
    pinned = install.compose_image("mongo")
    assert pinned.startswith(f"mongo:{version}@sha256:"), pinned
    assert install.sandbox.container_image("mongo") == pinned
    mongo = install.snapshot(mongo_snapshot)
    assert (mongo.version, mongo.counts["e2e.items"]) == (version, MONGO_DOCUMENTS)


def test_update_from_033_upgrades_milvus_on_minio_backing_up_minio(old_install: InstallFactory) -> None:
    # Arrange
    install = old_install(
        "--vectordb-type", "milvus", tag=MINIO_TAG, server_image=MINIO_SERVER_IMAGE, unpublished_image=MINIO_IMAGE
    )  # fmt: skip
    install.seed_milvus()

    # Act
    updated = install.update()

    # Assert
    install.assert_images({"etcd": ETCD_IMAGE, "minio": MINIO_IMAGE, "milvus": MILVUS_IMAGE, "server": TARGET_IMAGE})
    assert "seaweedfs" not in install.compose()["services"]
    assert install.snapshot(_read_milvus).counts == {"default.e2e": MILVUS_ROWS}, output(updated)
    [backup] = install.backups()
    _assert_backup(backup, {"etcd.tar", "minio.tar", "milvus.tar", "mongo.tar"})


@pytest.mark.skipif(
    not os.environ.get(LARGE_FILE_ENV_NAME), reason=f"set {LARGE_FILE_ENV_NAME}=1 to back up a file over 8 GiB"
)
def test_update_backs_up_file_over_8_gib_so_it_restores_whole(old_install: InstallFactory) -> None:
    # Arrange
    install = old_install()
    volume = install.volume("qdrant", "/qdrant/storage")
    # Random, so neither sparse handling nor compression shrinks it; outside Qdrant's own directories.
    write = f"mkdir /data/e2e-large && head -c {LARGE_FILE_MIB}M /dev/urandom > /data/e2e-large/file"
    install.sandbox.docker("run", "--rm", "-v", f"{volume}:/data", VOLUME_HELPER_IMAGE, "sh", "-c", write, timeout=3600)
    checksum = "sha256sum /data/e2e-large/file | cut -d' ' -f1"
    written = install.sandbox.docker("run", "--rm", "-v", f"{volume}:/data", VOLUME_HELPER_IMAGE, "sh", "-c", checksum)

    # Act
    install.update()

    # Assert
    [backup] = install.backups()
    restored = "e2e-restored"
    install.sandbox.docker("volume", "create", restored)
    extract = (
        "tar --numeric-owner -xf /backup/qdrant_data.tar -C /data && sha256sum /data/e2e-large/file | cut -d' ' -f1"
    )
    restored_checksum = install.sandbox.docker(
        "run", "--rm", "-v", f"{restored}:/data", "-v", f"{backup}:/backup:ro", VOLUME_HELPER_IMAGE,
        "sh", "-c", extract,
        timeout=3600,
    )  # fmt: skip
    assert restored_checksum.stdout.strip() == written.stdout.strip() != ""
    assert json.loads((backup / "images.json").read_text())["qdrant"]["images"] == {"qdrant": "qdrant/qdrant:v1.15"}
