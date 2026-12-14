# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Fixtures for the end-to-end tests of `server update`: moving a MongoDB install to PostgreSQL, and upgrading the
bundled services (`test_update_bundled_services.py`, which says what it needs itself).

The tests run the CLI as a customer does, as a subprocess, against a Docker daemon of their own: a `docker:dind`
container. The fixed `container_name`s of a Server install (`server`, `mongo`, ...) therefore don't collide with an
install on this machine, which the tests never touch. The starting installs are made by the CLI of an earlier release
(unpacked from its git tag with `git archive`) on its Server image, as customers made them; for the move to PostgreSQL
that is the last release before 0.42 (`v0.41.0`).

The move to PostgreSQL needs:

- `DF_E2E_MIGRATION_TARGET_IMAGE`: the Server image to update to, with a tag (e.g. the 0.43 or 0.44 candidate). The
  sandbox daemon pulls it; if the registry doesn't have it, it is copied from this machine's Docker and installed with
  `--local-image`. It must run on PostgreSQL only (0.43 on): a 0.43 one moves the data as part of the update, and
  one newer than 0.43 has no migration tools, so the update goes through the newest 0.43 release from the registry
  first. Such an image must
  be in the registry: a local one is refused on an install on MongoDB, so the tests skip;
- a Docker engine that runs privileged containers, `git` with the tag `v0.41.0`, and `uv`;
- network access, for the images a Server install uses (MongoDB, PostgreSQL, RabbitMQ, Server 0.41 and 0.42).

Optional:

- `DF_E2E_MIGRATION_WORK_DIRECTORY`, the directory for the installs and snapshots of every test here (default: a
  pytest temporary directory). The sandbox daemon mounts it at the same path, so it must be a directory the Docker
  engine sees at that path (not, e.g., a `/tmp` private to a sandboxed shell);
- `DF_E2E_SANDBOX_NAME`, the name the sandbox container starts with and the name of its image cache volume (with
  `-images`); default `dfcliit-migration`.

The sandbox daemon keeps its images in the `dfcliit-migration-images` volume (by default), so a later run doesn't pull
them again; `docker volume rm dfcliit-migration-images` frees the space. Runs at once would share it: run one at a
time, or give each its own `DF_E2E_SANDBOX_NAME`.
"""

import contextlib
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from deepfellow.common.config import read_env_file
from deepfellow.common.registry import image_tag
from deepfellow.common.version import parse_major_minor
from deepfellow.server.utils.postgres_migration import MIGRATION_WAYPOINT_VERSION, ImageSupport, image_support

TARGET_IMAGE_ENV_NAME = "DF_E2E_MIGRATION_TARGET_IMAGE"
WORK_DIRECTORY_ENV_NAME = "DF_E2E_MIGRATION_WORK_DIRECTORY"
SANDBOX_NAME_ENV_NAME = "DF_E2E_SANDBOX_NAME"

SERVER_IMAGE_HUB = "hub.simplito.com/deepfellow/deepfellow-server"
OLD_CLI_TAG = "v0.41.0"
OLD_SERVER_IMAGE = f"{SERVER_IMAGE_HUB}:v0.41.0"
MONGO_SERVER_IMAGE_042 = f"{SERVER_IMAGE_HUB}:v0.42.0"

ADMIN_EMAIL = "admin@example.com"
ADMIN_PASSWORD = "E2e-Migration-Passw0rd!"
ORGANIZATION_NAME = "Created on MongoDB"

DIND_IMAGE = "docker:dind"
SANDBOX_NAME = "dfcliit-migration"
INFRA_DOCKER_NETWORK = "deepfellow-infra-net"

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def free_port() -> int:
    """A TCP port nothing on this machine listens on now."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _base_environment() -> dict[str, str]:
    """This process's environment without what could send a command at an install of this machine.

    `DF_*` names reach the CLI, `COMPOSE_*` ones change the Docker Compose project, `DOCKER_*` ones the daemon,
    and `VIRTUAL_ENV` the Python the CLI's `uv`/`docker` children see.
    """
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("DF_", "COMPOSE_", "DOCKER_")) and key != "VIRTUAL_ENV"
    }


def _host_docker(*arguments: str, timeout: int = 120, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run `docker` against this machine's own daemon (only to run the sandbox and copy images into it)."""
    environment = _base_environment()
    if "DOCKER_HOST" in os.environ:
        environment["DOCKER_HOST"] = os.environ["DOCKER_HOST"]
    completed = subprocess.run(
        ["docker", *arguments], capture_output=True, text=True, timeout=timeout, check=False, env=environment
    )
    if check and completed.returncode != 0:
        pytest.fail(f"docker {' '.join(arguments)} failed:\n{completed.stdout}\n{completed.stderr}")
    return completed


@dataclass(frozen=True)
class Sandbox:
    """The test's own Docker daemon, and the one Server port it publishes on this machine.

    A Server install publishes its other ports (MongoDB, PostgreSQL, ...) inside the sandbox daemon only; the CLI
    reaches the Server API through `server_port`, published on this machine at the same number.
    """

    docker_host: str
    server_port: int
    work_directory: Path

    def environment(self, home: Path | None = None) -> dict[str, str]:
        """The environment for a process that talks to the sandbox daemon, with `HOME` moved to `home`."""
        environment = _base_environment()
        environment["DOCKER_HOST"] = self.docker_host
        # A moved HOME would hide the registry logins of this machine.
        environment["DOCKER_CONFIG"] = os.environ.get("DOCKER_CONFIG", str(Path.home() / ".docker"))
        # Wide enough that rich never wraps a line the tests look for.
        environment["COLUMNS"] = "1000"
        if home is not None:
            environment["HOME"] = str(home)
        return environment

    def docker(
        self, *arguments: str, timeout: int = 600, check: bool = True, input: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run one `docker` command against the sandbox daemon, with `input` on its stdin."""
        completed = subprocess.run(
            ["docker", *arguments],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=self.environment(),
            input=input,
        )
        if check and completed.returncode != 0:
            pytest.fail(f"docker {' '.join(arguments)} failed:\n{completed.stdout}\n{completed.stderr}")
        return completed

    def reset(self) -> None:
        """Remove every container, volume and network of the sandbox daemon, keeping its images."""
        containers = self.docker("ps", "-aq").stdout.split()
        if containers:
            self.docker("rm", "-f", *containers)
        self.docker("volume", "prune", "-af")
        self.docker("network", "prune", "-f")
        self.docker("network", "create", INFRA_DOCKER_NETWORK)

    def container_image(self, container: str) -> str:
        """The image a container of the sandbox daemon was created from."""
        return self.docker("inspect", container, "--format", "{{.Config.Image}}").stdout.strip()

    def container_names(self) -> list[str]:
        """The names of the running containers of the sandbox daemon."""
        return self.docker("ps", "--format", "{{.Names}}").stdout.split()

    @contextlib.contextmanager
    def as_docker_host(self) -> Iterator[None]:
        """Point the CLI's own code, called in this process, at the sandbox daemon while in the block."""
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("DOCKER_HOST", self.docker_host)
            patch.setenv("DOCKER_CONFIG", self.environment()["DOCKER_CONFIG"])
            yield


@dataclass(frozen=True)
class Cli:
    """One version of the CLI, run as a subprocess on a sandbox `HOME`, against the sandbox daemon."""

    python: Path
    cwd: Path
    home: Path
    sandbox: Sandbox

    def command(self, *arguments: str, yes: bool = True) -> list[str]:
        """The command line of `deepfellow --yes --non-interactive <arguments>`, without `--yes` unless `yes`."""
        flags = ["--yes", "--non-interactive"] if yes else ["--non-interactive"]
        return [str(self.python), "-m", "deepfellow.main", *flags, *arguments]

    def run(
        self, *arguments: str, expect_success: bool = True, timeout: int = 1800, yes: bool = True
    ) -> subprocess.CompletedProcess[str]:
        """Run the CLI and return the finished process; fail the test if it exits non-zero and `expect_success`."""
        completed = subprocess.run(
            self.command(*arguments, yes=yes),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            cwd=self.cwd,
            env=self.sandbox.environment(self.home),
        )
        if expect_success and completed.returncode != 0:
            pytest.fail(f"deepfellow {' '.join(arguments)} exited {completed.returncode}:\n{output(completed)}")
        return completed

    def run_interrupted(
        self, marker: str, *arguments: str, timeout: int = 1800, delay: float = 0
    ) -> subprocess.CompletedProcess[str]:
        """Run the CLI and send it SIGTERM (as a closed SSH session does) once a line of its output has `marker`.

        With `delay`, the signal is sent that many seconds after the line, so that the step the line announces is
        under way.

        Returns:
            The finished process, its stdout holding the output (with stderr) up to its end.
        """
        lines: list[str] = []
        signalled = False
        with subprocess.Popen(
            self.command(*arguments),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=self.cwd,
            env=self.sandbox.environment(self.home),
            start_new_session=True,
        ) as process:
            assert process.stdout is not None

            def kill() -> None:
                """Kill the CLI with its children, which ends the read below even when nothing writes a line."""
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)

            watchdog = threading.Timer(timeout, kill)
            watchdog.start()
            terminate = threading.Timer(delay, process.send_signal, (signal.SIGTERM,))
            try:
                for line in process.stdout:
                    lines.append(line)
                    if not signalled and marker in line:
                        terminate.start()
                        signalled = True
                returncode = process.wait(timeout=60)
            finally:
                watchdog.cancel()
                terminate.cancel()
                kill()
        if not signalled:
            pytest.fail(f"no output line had {marker!r}:\n{''.join(lines)}")
        return subprocess.CompletedProcess(process.args, returncode, "".join(lines), "")


def output(completed: subprocess.CompletedProcess[str]) -> str:
    """The stdout and stderr of a finished process, for a failure message or a check."""
    return f"{completed.stdout}{completed.stderr}"


@dataclass(frozen=True)
class TargetImage:
    """The Server image the installs are updated to, and what it offers a MongoDB install."""

    image: str
    local_image: bool
    support: ImageSupport
    through_waypoint: bool = False


def _is_newer_than_waypoint(image: str) -> bool:
    """Whether `image` is newer than the migration waypoint (0.43), so a MongoDB install goes through 0.43 to it."""
    tag = image_tag(image)
    version = parse_major_minor(tag) if tag else None
    return version is not None and version > MIGRATION_WAYPOINT_VERSION


@dataclass(frozen=True)
class MongoInstall:
    """A Server install on MongoDB made by the CLI of 0.41, running, with an admin and an organization."""

    directory: Path
    snapshot_directory: Path
    server_url: str
    organization_id: str
    old_cli: Cli
    cli: Cli
    sandbox: Sandbox

    def env(self) -> dict[str, str]:
        """The install's `.env`."""
        return read_env_file(self.directory / ".env")

    def organization_ids(self) -> list[str]:
        """The ids of the organizations the running Server lists to the admin (the CLI's stored login)."""
        listed = self.cli.run("server", "organization", "list", "--url", self.server_url)
        return re.findall(r"^id: (\S+)$", listed.stdout, flags=re.MULTILINE)

    def create_organization(self, name: str) -> str:
        """Create an organization through the running Server and return its id."""
        created = self.cli.run("server", "organization", "create", name, "--url", self.server_url)
        return _organization_id(created)


def _organization_id(completed: subprocess.CompletedProcess[str]) -> str:
    found = re.search(r"^id: (\S+)$", completed.stdout, flags=re.MULTILINE)
    if found is None:
        pytest.fail(f"no organization id in:\n{output(completed)}")
    return found.group(1)


def _require_tools() -> None:
    for tool in ("docker", "git", "uv"):
        if shutil.which(tool) is None:
            pytest.skip(f"`{tool}` is not on PATH, and this test needs it")
    if _host_docker("info", "--format", "{{.ServerVersion}}", timeout=30, check=False).returncode != 0:
        pytest.skip("no Docker daemon answers, and this test runs the CLI against one")


@pytest.fixture(scope="session")
def target_image_name() -> str:
    """The Server image to update to, from `DF_E2E_MIGRATION_TARGET_IMAGE`; skips the test without it."""
    image = os.environ.get(TARGET_IMAGE_ENV_NAME, "")
    if not image:
        pytest.skip(f"set {TARGET_IMAGE_ENV_NAME} to the Server image to update to, with a tag, to run this test")
    if ":" not in image.rsplit("/", 1)[-1]:
        pytest.fail(f"{TARGET_IMAGE_ENV_NAME} must name an image with a tag, not {image!r}")
    return image


@pytest.fixture(scope="session")
def work_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The directory for the installs and snapshots, mounted in the sandbox daemon at the same path.

    Each test module skips itself unless asked to run, so this is only reached when a test runs.
    """
    _require_tools()
    configured = os.environ.get(WORK_DIRECTORY_ENV_NAME)
    if not configured:
        return tmp_path_factory.mktemp("migration").resolve()
    directory = Path(configured).expanduser().resolve() / f"run-{uuid.uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    return directory


@pytest.fixture(scope="session")
def sandbox(work_directory: Path) -> Iterator[Sandbox]:
    """A `docker:dind` daemon of the test's own, on a free port, that sees `work_directory` at the same path."""
    api_port, server_port = free_port(), free_port()
    sandbox_name = os.environ.get(SANDBOX_NAME_ENV_NAME) or SANDBOX_NAME
    name = f"{sandbox_name}-{uuid.uuid4().hex[:8]}"
    _host_docker(
        "run", "-d", "--name", name, "--privileged",
        "-e", "DOCKER_TLS_CERTDIR=",
        # dind mounts a tmpfs over its /tmp unless /tmp is a mount already, which would hide a work directory there
        # (pytest's default): the sandbox daemon would then bind empty directories in place of the install's files.
        "--tmpfs", "/tmp",
        "-p", f"127.0.0.1:{api_port}:2375",
        "-p", f"127.0.0.1:{server_port}:{server_port}",
        "-v", f"{work_directory}:{work_directory}",
        "-v", f"{sandbox_name}-images:/var/lib/docker",
        DIND_IMAGE,
        timeout=600,
    )  # fmt: skip
    try:
        sandbox = Sandbox(f"tcp://127.0.0.1:{api_port}", server_port, work_directory)
        deadline = time.monotonic() + 120
        while sandbox.docker("info", timeout=10, check=False).returncode != 0:
            if time.monotonic() > deadline:
                logs = _host_docker("logs", name, check=False)
                pytest.fail(f"the sandbox Docker daemon didn't start:\n{logs.stdout}{logs.stderr}")
            time.sleep(1)
        yield sandbox
    finally:
        _host_docker("rm", "-f", name, check=False)


@pytest.fixture(scope="session")
def old_cli(work_directory: Path) -> Callable[[str], Path]:
    """Unpack the CLI of a release by its git tag, with its dependencies in its own `.venv`, and return its directory.

    Each tag is unpacked once a session; a tag git doesn't have skips the test.
    """
    directories: dict[str, Path] = {}

    def unpack(tag: str) -> Path:
        if tag in directories:
            return directories[tag]
        directory = work_directory / f"cli-{tag}"
        archive = subprocess.run(
            ["git", "archive", tag], capture_output=True, cwd=REPOSITORY_ROOT, check=False, timeout=120
        )
        if archive.returncode != 0:
            pytest.skip(f"git has no tag {tag} (`git fetch --tags`): {archive.stderr.decode(errors='replace')}")
        directory.mkdir()
        subprocess.run(["tar", "-x", "-C", str(directory)], input=archive.stdout, check=True, timeout=120)
        subprocess.run(
            ["uv", "sync", "--frozen", "--no-dev", "--quiet"],
            cwd=directory,
            env=_base_environment(),
            check=True,
            timeout=600,
        )
        directories[tag] = directory
        return directory

    return unpack


@pytest.fixture(scope="session")
def old_cli_directory(old_cli: Callable[[str], Path]) -> Path:
    """The CLI of 0.41, unpacked from its git tag, with its dependencies installed in its own `.venv`."""
    return old_cli(OLD_CLI_TAG)


def old_cli_in(directory: Path, home: Path, sandbox: Sandbox) -> Cli:
    """The CLI unpacked in `directory` (see `old_cli`), run on `home` against the sandbox daemon."""
    return Cli(directory / ".venv" / "bin" / "python", directory, home, sandbox)


def current_cli(home: Path, sandbox: Sandbox) -> Cli:
    """This CLI, run on `home` against the sandbox daemon."""
    return Cli(Path(sys.executable), REPOSITORY_ROOT, home, sandbox)


def _install_old_server(old_cli: Cli, server_port: int) -> Path:
    """Install Server 0.41 on MongoDB with the CLI of 0.41 and return its directory; it isn't started."""
    old_cli.run(
        "server", "install",
        "--image", OLD_SERVER_IMAGE,
        "--port", str(server_port),
        "--infra-api-key", "e2e-not-used",
        "--no-vectordb-active",
    )  # fmt: skip
    return old_cli.home / ".deepfellow" / "server"


def host_has_image(image: str) -> bool:
    """Whether this machine's Docker has `image`."""
    return _host_docker("image", "inspect", image, check=False).returncode == 0


def copy_image_from_host(sandbox: Sandbox, image: str) -> None:
    """Copy `image` from this machine's Docker into the sandbox daemon."""
    if not host_has_image(image):
        pytest.fail(f"{image} is neither in its registry nor in this machine's Docker")
    with subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE, env=_base_environment()) as save:
        subprocess.run(
            ["docker", "load", "--quiet"], stdin=save.stdout, env=sandbox.environment(), check=True, timeout=1200
        )
        if save.wait(timeout=60) != 0:
            pytest.fail(f"docker save {image} failed")


@pytest.fixture(scope="session")
def target(target_image_name: str, sandbox: Sandbox, old_cli_directory: Path, work_directory: Path) -> TargetImage:
    """The image to update to, present in the sandbox daemon, and what it offers a MongoDB install.

    What it offers is asked the CLI's own check, on an install of 0.41 made only for it. An image newer than 0.43
    isn't asked: the update goes through 0.43, which moves the data.
    """
    local_image = sandbox.docker("pull", "--quiet", target_image_name, timeout=1800, check=False).returncode != 0
    if _is_newer_than_waypoint(target_image_name):
        if local_image:
            pytest.skip(
                f"{target_image_name} isn't in its registry, and an install on MongoDB refuses a local image newer "
                "than 0.43: push it to the registry to run this test"
            )
        return TargetImage(target_image_name, local_image=False, support=ImageSupport.NONE, through_waypoint=True)
    if local_image:
        copy_image_from_host(sandbox, target_image_name)
    sandbox.reset()
    probe_home = work_directory / "probe-home"
    probe_home.mkdir()
    probe = old_cli_in(old_cli_directory, probe_home, sandbox)
    directory = _install_old_server(probe, sandbox.server_port)
    with sandbox.as_docker_host():
        support = image_support(directory, target_image_name)
    if support is not ImageSupport.REQUIRED:
        pytest.fail(f"{target_image_name} doesn't move a MongoDB install to PostgreSQL: use a 0.43 or newer image")
    return TargetImage(target_image_name, local_image, support)


@pytest.fixture
def mongo_install(
    request: pytest.FixtureRequest, sandbox: Sandbox, old_cli_directory: Path, target: TargetImage
) -> MongoInstall:
    """A running Server 0.41 on MongoDB, installed by the CLI of 0.41, with an admin, logged in, and an organization.

    The sandbox daemon is emptied first, so each test starts from a fresh install.
    """
    sandbox.reset()
    root = sandbox.work_directory / f"{request.node.name}-{uuid.uuid4().hex[:8]}"
    home = root / "home"
    home.mkdir(parents=True)
    old_cli = old_cli_in(old_cli_directory, home, sandbox)
    server_url = f"http://localhost:{sandbox.server_port}"
    directory = _install_old_server(old_cli, sandbox.server_port)
    old_cli.run("server", "start", "--directory", str(directory))
    old_cli.run(
        "server", "create-admin", "Admin", ADMIN_EMAIL, "--password", ADMIN_PASSWORD, "--directory", str(directory)
    )
    old_cli.run("server", "login", "--url", server_url, "--email", ADMIN_EMAIL, "--password", ADMIN_PASSWORD)
    created = old_cli.run("server", "organization", "create", ORGANIZATION_NAME, "--url", server_url)
    return MongoInstall(
        directory=directory,
        snapshot_directory=root / "snapshots",
        server_url=server_url,
        organization_id=_organization_id(created),
        old_cli=old_cli,
        cli=current_cli(home, sandbox),
        sandbox=sandbox,
    )
