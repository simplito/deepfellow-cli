# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Moving a server install between MongoDB and PostgreSQL (`server database migrate` / `rollback`).

Every step that touches data runs in a one-off container of the installed server image
(`docker compose run --rm --no-deps -T server ...`), so it reaches the same databases with the same
environment as the server and the host needs nothing but Docker. The install itself is rewritten
here: during a migration it briefly has both backends (the steps need both), and only after a
successful cutover is it switched to PostgreSQL only. The backend left behind keeps its Docker
volume and has its `.env` values kept aside in `<backend>-rollback.env`, never in `.env`.
"""

import os
import stat
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from deepfellow.common.config import env_to_dict, read_env_file, read_env_file_to_dict, save_env_file
from deepfellow.common.defaults import (
    DB_BACKEND_MONGO,
    DB_BACKEND_POSTGRES,
    DF_MONGO_DB,
    DF_POSTGRES_DB,
    DF_POSTGRES_PORT,
    DF_POSTGRES_URL,
    DOCKER_COMPOSE_CONFIG_FILENAME,
    DOCKER_COMPOSE_MONGO_DB,
    DOCKER_COMPOSE_POSTGRES,
    DOCKER_COMPOSE_SERVER_MONGO_ENVS,
    DOCKER_COMPOSE_SERVER_POSTGRES_ENVS,
    LEGACY_DB_BACKEND,
    MIGRATION_IMAGE_PIN_ENV,
    MONGO_DB_INIT_SH,
    MONGO_ENV_KEYS,
    MONGO_IMAGE,
    MONGO_ROLLBACK_ENV,
    MONGO_ROLLBACK_SERVICE,
    POSTGRES_ENV_KEYS,
    POSTGRES_IMAGE,
    POSTGRES_ROLLBACK_ENV,
    POSTGRES_TLS_ENV_KEYS,
    POSTGRES_WRITTEN_MARKER,
)
from deepfellow.common.docker import (
    DockerError,
    add_network_to_service,
    ensure_network,
    get_docker_network,
    load_compose_file,
    resolve_compose_volume_name,
    save_compose_file,
    volume_exists_or_raise,
)
from deepfellow.common.echo import echo
from deepfellow.common.exceptions import DockerNetworkError
from deepfellow.common.files import write_file_atomically
from deepfellow.common.generate import generate_password
from deepfellow.common.registry import image_tag, split_release_tag
from deepfellow.common.system import run, run_teed
from deepfellow.server.utils.configure import configure_postgres

SERVER_PYTHON = "./.venv/bin/python"
SNAPSHOT_MOUNT = "/snapshots"
SNAPSHOT_MARKER_SUFFIX = ".verified.json"
SNAPSHOT_REPORT_SUFFIX = ".report.txt"
# The last DeepFellow Server release that runs on MongoDB, which a rollback runs (see `mongo_rollback_image()`).
LAST_MONGO_SERVER_VERSION = (0, 42)
LAST_MONGO_SERVER_TAG = "v0.42.0"
# Kept with the MongoDB settings in `mongo-rollback.env`: the image a rollback pins again, and the snapshot.
PREVIOUS_IMAGE_KEY = "DF_SERVER_IMAGE"
SNAPSHOT_KEY = "DF_MONGO_SNAPSHOT"
# Kept in `migration-image-pin.env` while a migration has its new image pinned: the replaced image and the new one.
REPLACED_IMAGE_KEY = "DF_REPLACED_SERVER_IMAGE"
PINNED_IMAGE_KEY = "DF_PINNED_SERVER_IMAGE"
INIT_MONGO_SH = "init-mongo.sh"
# Exit codes of the server's migration scripts.
EXIT_REFUSED = 1
EXIT_COULD_NOT_RUN = 2
# Exit codes of the image check: the image lacks the migration scripts or the MongoDB tools; it has them, but
# no `prepare-source` (it still runs on MongoDB and applies the MongoDB migrations at startup itself).
_EXIT_IMAGE_UNSUPPORTED = 3
_EXIT_IMAGE_NOT_POSTGRES_ONLY = 4
# Neither the CLI nor DeepFellow Server creates the role and the database on an external PostgreSQL:
# only the image of a local one does, at its first start.
EXTERNAL_POSTGRES_SETUP = (
    "DeepFellow doesn't create the role and the database on an external PostgreSQL. Before the migration, "
    "an administrator creates them, e.g.:\n"
    "  CREATE ROLE deepfellow LOGIN PASSWORD '...';\n"
    "  CREATE DATABASE deepfellow OWNER deepfellow;"
)
# Exit code of the external PostgreSQL check when DeepFellow Server's user can't create its tables.
_EXIT_POSTGRES_NO_CREATE = 3

_DISPOSABLE_MONGO_USER = "snapshotcheck"
_DISPOSABLE_MONGO_READY_SECONDS = 120
_DISPOSABLE_POSTGRES_USER = "dryrun"
_DISPOSABLE_POSTGRES_READY_SECONDS = 120
_DATABASE_ENV_PREFIXES = ("DF_DB_BACKEND=", "DF_MONGO_", "DF_POSTGRES_")
_SERVER_SERVICES = ("server", "nightshift")
_DB_BACKEND_ENV = "DF_DB_BACKEND=${DF_DB_BACKEND}"
_POSTGRES_TLS_ENVS = [
    env for env in DOCKER_COMPOSE_SERVER_POSTGRES_ENVS if env.split("=", 1)[0] in POSTGRES_TLS_ENV_KEYS
]


class ImageSupport(Enum):
    """What a server image offers a MongoDB install: no migration, an optional one, or a required one."""

    # It lacks the migration scripts or the MongoDB tools.
    NONE = "none"
    # It has them and still runs on MongoDB (0.42): the migration is the operator's choice.
    OPTIONAL = "optional"
    # It runs on PostgreSQL only (0.43 on): updating a MongoDB install to it includes the migration.
    REQUIRED = "required"


class MigrationError(Exception):
    """A step of moving the install between databases failed; the message says which and why."""


class MigrationStepError(MigrationError):
    """A server script exited non-zero."""

    def __init__(self, step: str, returncode: int) -> None:
        """Remember the failed step and its exit code."""
        self.step = step
        self.returncode = returncode
        if returncode == EXIT_REFUSED:
            reason = "refused or found problems"
        elif returncode == EXIT_COULD_NOT_RUN:
            reason = "could not run"
        else:
            reason = f"failed with exit code {returncode}"
        super().__init__(f"The {step} {reason} - see its output above.")


# =========
# Install state
# =========


def get_db_backend(directory: Path) -> str:
    """Return the install's `DF_DB_BACKEND`; an install from before the choice is on MongoDB."""
    return read_env_file(directory / ".env").get("DF_DB_BACKEND") or LEGACY_DB_BACKEND


def record_legacy_db_backend(directory: Path) -> bool:
    """Write `DF_DB_BACKEND=mongo` to an install from before the backend choice, and pass it to the server.

    Such an install relies on the server's own default backend; recording it keeps the install on
    MongoDB even if that default changes. `server` and `nightshift` get it on their next start.

    Returns:
        Whether the install was changed.
    """
    env_file = directory / ".env"
    if read_env_file(env_file).get("DF_DB_BACKEND"):
        return False
    save_env_file(env_file, {"DF_DB_BACKEND": LEGACY_DB_BACKEND}, quiet=True)
    compose = load_compose_file(_compose_file(directory))
    for name in _SERVER_SERVICES:
        service = compose["services"].get(name)
        if service is not None and _DB_BACKEND_ENV not in service.get("environment", []):
            service["environment"] = [*service.get("environment", []), _DB_BACKEND_ENV]
    save_compose_file(compose, _compose_file(directory), quiet=True)
    return True


def add_postgres_tls_envs(directory: Path) -> bool:
    """Pass the PostgreSQL TLS settings to `server` and `nightshift` of an install on PostgreSQL.

    An install from before `DF_POSTGRES_SSLMODE` and `DF_POSTGRES_SSLROOTCERT` passes only the other
    `DF_POSTGRES_*` variables. A variable the service already has, also with a value written into
    `compose.yaml` by hand, is left as it is. A service whose `environment` is a mapping only gets a
    warning. `server` and `nightshift` get them on their next start.

    Returns:
        Whether they were added and `.env` sets one of them, so the server must be restarted to use it.
    """
    if get_db_backend(directory) != DB_BACKEND_POSTGRES:
        return False
    compose = load_compose_file(_compose_file(directory))
    changed = False
    for name in _SERVER_SERVICES:
        service = compose["services"].get(name)
        if service is None:
            continue
        environment = service.get("environment") or []
        names = {env.split("=", 1)[0] for env in environment}
        missing = [env for env in _POSTGRES_TLS_ENVS if env.split("=", 1)[0] not in names]
        if not missing:
            continue
        if not isinstance(environment, list):
            echo.warning(
                f"The '{name}' service in compose.yaml sets `environment` as a mapping - add "
                f"{', '.join(env.split('=', 1)[0] for env in missing)} to it by hand to use the PostgreSQL TLS "
                "settings."
            )
            continue
        service["environment"] = [*environment, *missing]
        changed = True
    if not changed:
        return False
    save_compose_file(compose, _compose_file(directory), quiet=True)
    env = read_env_file(directory / ".env")
    return any(env.get(key) for key in POSTGRES_TLS_ENV_KEYS)


def has_mongo_rollback(directory: Path) -> bool:
    """Whether a migrated install still has its MongoDB settings kept aside for a rollback."""
    return (directory / MONGO_ROLLBACK_ENV).is_file()


def _kept_mongo_values(directory: Path) -> dict[str, str]:
    rollback_file = directory / MONGO_ROLLBACK_ENV
    return read_env_file(rollback_file) if rollback_file.is_file() else {}


def previous_server_image(directory: Path) -> str | None:
    """Return the server image the install ran on MongoDB, which a rollback pins again, if recorded."""
    return _kept_mongo_values(directory).get(PREVIOUS_IMAGE_KEY) or None


def recorded_snapshot(directory: Path) -> Path | None:
    """Return the MongoDB snapshot the install was migrated from, if recorded."""
    snapshot = _kept_mongo_values(directory).get(SNAPSHOT_KEY)
    return Path(snapshot) if snapshot else None


def server_image(directory: Path) -> str:
    """Return the server image the install's `.env` pins (`DF_SERVER_IMAGE`), or `""`."""
    return read_env_file(directory / ".env").get("DF_SERVER_IMAGE", "")


def mongo_rollback_image(image: str) -> str:
    """Return the server image that runs on the MongoDB data once `prepare-source` changed it.

    `prepare-source` applies MongoDB migrations that a release older than 0.42 doesn't know and misreads
    (`m038` inverts `require_approval`), so such a release is replaced with 0.42, the last release on
    MongoDB, which applies any migration it still lacks at startup. An image without a release tag
    (`latest`, a local build) is kept: its version can't be told.

    Returns:
        `image`, or the same image repository with the `LAST_MONGO_SERVER_TAG` tag.
    """
    tag = image_tag(image)
    release = split_release_tag(tag) if tag else None
    if release is None or release[0][:2] >= LAST_MONGO_SERVER_VERSION:
        return image
    repository = image.partition("@")[0].rpartition(":")[0]
    return f"{repository}:{LAST_MONGO_SERVER_TAG}"


def record_image_pin(directory: Path, replaced_image: str, new_image: str) -> None:
    """Record, before a migration pins `new_image`, the image it replaces (see `pre_migration_image()`)."""
    save_env_file(
        directory / MIGRATION_IMAGE_PIN_ENV,
        {REPLACED_IMAGE_KEY: replaced_image, PINNED_IMAGE_KEY: new_image},
        docker_note=False,
        quiet=True,
    )


def forget_image_pin(directory: Path) -> None:
    """Drop the record of `record_image_pin()`, once the replaced image is pinned again or no longer needed."""
    (directory / MIGRATION_IMAGE_PIN_ENV).unlink(missing_ok=True)


def pre_migration_image(directory: Path) -> str:
    """Return the image the install ran before a migration pinned a new one; `server_image()` without one.

    A migration cut off before it could pin the replaced image again (power loss, kill -9) leaves
    the new one in `.env`; the record of `record_image_pin()` still names the replaced one, so the
    next migration keeps that one for a rollback. Trusted only while `.env` pins the image it recorded.
    """
    pinned = server_image(directory)
    record_file = directory / MIGRATION_IMAGE_PIN_ENV
    record = read_env_file(record_file) if record_file.is_file() else {}
    if record.get(PINNED_IMAGE_KEY) == pinned and record.get(REPLACED_IMAGE_KEY):
        return record[REPLACED_IMAGE_KEY]
    return pinned


def assert_mongo_volume_kept(directory: Path) -> None:
    """Check that the MongoDB data volume a rollback goes back to still exists.

    Only a local MongoDB (its kept settings have a root account) has a volume. Were it removed since
    the migration (e.g. with `docker volume rm`), Compose would create an empty one and DeepFellow
    Server would start healthy on no data. Changes nothing.

    Raises:
        MigrationError: If the volume is gone, or its existence can't be confirmed.
    """
    mongo_env = read_env_file(directory / MONGO_ROLLBACK_ENV)
    if not mongo_env.get("DF_MONGO_INITDB_ROOT_USERNAME"):
        return
    volume_name = resolve_compose_volume_name(directory, DB_BACKEND_MONGO)
    if volume_name is None:
        raise MigrationError("Unable to find out the name of the MongoDB data volume - is Docker running?")
    try:
        exists = volume_exists_or_raise(volume_name)
    except DockerError as exc:
        raise MigrationError(f"Unable to check the MongoDB data volume '{volume_name}': {exc}") from exc
    if not exists:
        raise MigrationError(
            f"The MongoDB data volume '{volume_name}' no longer exists, so there is no MongoDB data to go back to: "
            "DeepFellow Server would start on an empty MongoDB. It stays on PostgreSQL."
        )


def assert_rollback_possible(directory: Path) -> str:
    """Check that a migrated install can go back to MongoDB: its data volume and its previous image. Changes nothing.

    Returns:
        The server image that ran on MongoDB, which the rollback pins again.

    Raises:
        MigrationError: If the MongoDB data volume is gone, or the previous image isn't recorded.
    """
    assert_mongo_volume_kept(directory)
    previous_image = previous_server_image(directory)
    if previous_image is None:
        raise MigrationError(
            f"{(directory / MONGO_ROLLBACK_ENV).as_posix()} doesn't record the DeepFellow Server image that ran on "
            f"MongoDB ({PREVIOUS_IMAGE_KEY}); add it there, then try again."
        )
    return previous_image


def volume_size(volume_name: str, image: str) -> int | None:
    """Return the size of a Docker volume's content in bytes, or `None` if it can't be found out. Changes nothing.

    Measured with `du` in a throwaway container of `image` (a server image: it has `du`), the volume
    mounted read-only and no network.
    """
    command = ["docker", "run", "--rm", "--network", "none", "-v", f"{volume_name}:/data:ro"]
    command += ["--entrypoint", "du", image, "-sb", "/data"]
    try:
        output = run(command, raises=MigrationError, capture_output=True)
        return int((output or "").split()[0])
    except (MigrationError, IndexError, ValueError) as exc:
        echo.debug(f"Unable to measure the volume '{volume_name}': {exc}")
        return None


def kept_database_volumes(directory: Path) -> list[str]:
    """Return the backends (`mongo`, `postgres`) whose local data volume a migration or rollback left behind.

    Such a volume is no longer a service volume of the install, so `docker compose down -v` doesn't
    remove it; its credentials are only in `<backend>-rollback.env`. An external database has no volume.
    """
    kept = []
    mongo_file = directory / MONGO_ROLLBACK_ENV
    # Only a local MongoDB has its own root account.
    if mongo_file.is_file() and read_env_file(mongo_file).get("DF_MONGO_INITDB_ROOT_USERNAME"):
        kept.append(DB_BACKEND_MONGO)
    if _kept_postgres_is_local(directory):
        kept.append(DB_BACKEND_POSTGRES)
    return kept


def _kept_postgres_is_local(directory: Path) -> bool:
    """Whether `postgres-rollback.env` holds the settings of a local PostgreSQL, i.e. of a kept `postgres` volume."""
    postgres_file = directory / POSTGRES_ROLLBACK_ENV
    return postgres_file.is_file() and _is_local_postgres(read_env_file(postgres_file))


def _is_local_postgres(env: Mapping[str, str]) -> bool:
    return env.get("DF_POSTGRES_URL", DF_POSTGRES_URL) == DF_POSTGRES_URL


def postgres_may_hold_data(directory: Path, postgres_url: str, postgres_database_name: str) -> bool:
    """Whether a cutover has written to this PostgreSQL database since it last held nothing.

    Set when a cutover starts and kept through a rollback, so a later migration to the same database
    asks before the cutover deletes those rows. Another database (e.g. an external one given this time)
    holds nobody's rows from this install, so its rows are never offered for deletion. A migration that
    failed before its cutover leaves PostgreSQL empty and doesn't set it.
    """
    marker = directory / POSTGRES_WRITTEN_MARKER
    if not marker.is_file():
        return False
    written = read_env_file(marker)
    return written.get("DF_POSTGRES_URL") == postgres_url and written.get("DF_POSTGRES_DB") == postgres_database_name


def mark_postgres_written(directory: Path, postgres_url: str, postgres_database_name: str) -> None:
    """Record that a cutover is about to write to this PostgreSQL database (see `postgres_may_hold_data()`)."""
    _keep_aside(
        directory,
        POSTGRES_WRITTEN_MARKER,
        {"DF_POSTGRES_URL": postgres_url, "DF_POSTGRES_DB": postgres_database_name},
    )


def installed_postgres_target(directory: Path) -> tuple[str, str]:
    """Return the URL and database name of the PostgreSQL in the install's `.env` (as `add_postgres()` wrote them)."""
    env = read_env_file(directory / ".env")
    return env.get("DF_POSTGRES_URL", DF_POSTGRES_URL), env.get("DF_POSTGRES_DB", DF_POSTGRES_DB)


def _compose_file(directory: Path) -> Path:
    return directory / DOCKER_COMPOSE_CONFIG_FILENAME


def local_database_services(directory: Path) -> list[str]:
    """Return the install's local database services (`mongo`, `postgres`) present in `compose.yaml`."""
    services = load_compose_file(_compose_file(directory)).get("services", {})
    return [name for name in (DB_BACKEND_MONGO, DB_BACKEND_POSTGRES) if name in services]


# =========
# Docker
# =========


def _run_or_raise(command: list[str], directory: Path, message: str, **kwargs: Any) -> str | None:
    """Run `command` in the install directory, raising `MigrationError(message)` on failure."""
    try:
        return run(command, cwd=directory, raises=MigrationError, **kwargs)
    except MigrationError as exc:
        echo.debug(f"{message}: {exc}")
        raise MigrationError(message) from exc


def run_server_script(
    directory: Path,
    step: str,
    command: Sequence[str],
    snapshot_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    quiet: bool = False,
    image: str | None = None,
    report: Path | None = None,
) -> None:
    """Run `command` in a one-off container of the install's `server` service.

    The container gets the service's environment, network and mounts, but none of its dependencies
    are started (`--no-deps`): the databases are started beforehand. Its output goes to the
    terminal unless `quiet`. It gets no stdin: `compose run` would otherwise read the CLI's, taking
    answers meant for the prompts that follow.

    Args:
        directory: The server install directory.
        step: Name of the step for the error message, e.g. "snapshot".
        command: Command to run in the container, e.g. `[SERVER_PYTHON, "-m", ...]`.
        snapshot_dir: Host directory mounted at `/snapshots`, if any.
        env: Extra variables for the container. Their values are handed over in the environment of
            the `docker` process, not on its command line, so they don't show up in the process list.
        quiet: Whether to hide the command's output.
        image: Server image to run instead of the install's `DF_SERVER_IMAGE`.
        report: File the output is also appended to (owner-only).

    Raises:
        MigrationStepError: If the command exits non-zero.
        MigrationError: If Docker can't run it.
        KeyboardInterrupt: If interrupted; the container is removed first, since it isn't tied to the
            `docker compose` client a SIGTERM/SIGHUP stops.
    """
    container = f"df-{step.replace(' ', '-')}-{generate_password(8).lower()}"
    cmd = ["docker", "compose", "run", "--rm", "--no-deps", "-T", "--name", container]
    if snapshot_dir is not None:
        cmd += ["-v", f"{snapshot_dir.as_posix()}:{SNAPSHOT_MOUNT}"]
    for key in env or {}:
        cmd += ["-e", key]
    cmd += ["server", *command]
    # Compose takes its own environment over `.env` for `${DF_SERVER_IMAGE}`.
    process_env = {**(env or {}), **({"DF_SERVER_IMAGE": image} if image else {})}
    returncode = 0
    try:
        if report is None:
            run(cmd, cwd=directory, raises=MigrationError, extra_env=process_env, quiet=quiet, stdin=subprocess.DEVNULL)
        else:
            returncode = run_teed(cmd, report, cwd=directory, extra_env=process_env)
    except KeyboardInterrupt:
        _remove_container(container)
        raise
    except OSError as exc:
        raise MigrationError(f"Unable to run the {step}: {exc}") from exc
    except MigrationError as exc:
        cause = exc.__cause__
        if isinstance(cause, subprocess.CalledProcessError):
            raise MigrationStepError(step, cause.returncode) from exc
        raise MigrationError(f"Unable to run the {step}: {exc}") from exc
    if returncode:
        raise MigrationStepError(step, returncode)


def _remove_container(name: str) -> None:
    """Force-remove a one-off container, if it still runs. Failures are only reported."""
    try:
        run(["docker", "rm", "-f", name], raises=MigrationError, quiet=True)
    except MigrationError as exc:
        echo.warning(f"Unable to remove the container '{name}' - remove it with `docker rm -f {name}`: {exc}")


def _server_script(module: str, *args: str) -> list[str]:
    return [SERVER_PYTHON, "-m", f"server.scripts.{module}", *args]


def _check_image(directory: Path, image: str | None = None) -> int:
    """Run the image check in `image` (default: the installed one) and return its exit code (0, 3 or 4).

    0 means a PostgreSQL-only image: it has the migration scripts, the MongoDB tools and `prepare-source`.

    Raises:
        MigrationError: If the check itself can't run.
    """
    check = (
        "import shutil, sys\n"
        "try:\n"
        "    import server.scripts.cutover, server.scripts.mongo_snapshot\n"
        "    from server.scripts.migrate_mongo_to_postgres import build_parser\n"
        "except ImportError:\n"
        f"    sys.exit({_EXIT_IMAGE_UNSUPPORTED})\n"
        "if not (shutil.which('mongodump') and shutil.which('mongorestore')):\n"
        f"    sys.exit({_EXIT_IMAGE_UNSUPPORTED})\n"
        f"sys.exit(0 if 'prepare-source' in build_parser().format_help() else {_EXIT_IMAGE_NOT_POSTGRES_ONLY})\n"
    )
    try:
        # `compose run` fails on a missing external network; create it so that isn't mistaken for an old image.
        ensure_network(get_docker_network(directory))
    except DockerNetworkError as exc:
        raise MigrationError(f"Unable to prepare the Docker network: {exc}") from exc
    try:
        run_server_script(directory, "image check", [SERVER_PYTHON, "-c", check], quiet=True, image=image)
    except MigrationStepError as exc:
        if exc.returncode not in (_EXIT_IMAGE_UNSUPPORTED, _EXIT_IMAGE_NOT_POSTGRES_ONLY):
            raise MigrationError(
                f"Unable to check the DeepFellow Server image {image or ''} (exit code {exc.returncode}). "
                "Run with --debug for details."
            ) from exc
        return exc.returncode
    return 0


def image_support(directory: Path, image: str | None = None) -> ImageSupport:
    """Return what `image` (default: the installed one) offers a MongoDB install: no, optional or required migration.

    A PostgreSQL-only image (required) migrates with `prepare-source`: it no longer applies the MongoDB
    migrations itself. An image that still runs on MongoDB (optional) applies them at startup.

    Raises:
        MigrationError: If the check can't run (e.g. the image isn't pulled yet).
    """
    returncode = _check_image(directory, image)
    if returncode == 0:
        return ImageSupport.REQUIRED
    if returncode == _EXIT_IMAGE_NOT_POSTGRES_ONLY:
        return ImageSupport.OPTIONAL
    return ImageSupport.NONE


def is_postgres_only_image(directory: Path, image: str) -> bool:
    """Whether `image` runs on PostgreSQL only, so updating a MongoDB install to it includes the migration.

    Such an image migrates with `prepare-source`: it no longer applies the MongoDB migrations itself.

    Raises:
        MigrationError: If the check can't run (e.g. the image isn't pulled yet).
    """
    return image_support(directory, image) is ImageSupport.REQUIRED


def assert_image_supports_migration(directory: Path) -> bool:
    """Check that the installed server image ships the migration scripts and the MongoDB tools.

    Returns:
        Whether the image needs `prepare-source` before the snapshot (a PostgreSQL-only image).

    Raises:
        MigrationError: If the image predates the migration, or the check itself can't run.
    """
    support = image_support(directory)
    if support is ImageSupport.NONE:
        raise MigrationError(
            "The installed DeepFellow Server image can't migrate to PostgreSQL. "
            "Run `deepfellow server update` first: it updates the image and moves the data or offers to."
        )
    return support is ImageSupport.REQUIRED


def prepare_source(directory: Path) -> None:
    """Apply the MongoDB migrations of the installed (PostgreSQL-only) server image to MongoDB.

    The server used to apply them at startup; on PostgreSQL only it no longer can. Writes to MongoDB,
    so it runs with the server and Nightshift stopped, before the snapshot.

    Raises:
        MigrationError: If it fails.
    """
    run_server_script(directory, "MongoDB preparation", _server_script("migrate_mongo_to_postgres", "prepare-source"))


def mongo_data_size(directory: Path) -> int:
    """Return the size of the install's MongoDB data in bytes (`dbStats` `dataSize`), roughly that of a snapshot.

    Asked in a one-off container of the installed server image, with the server's MongoDB settings.
    A local MongoDB is started first if it isn't running. The container gets no stdin (see
    `run_server_script()`). Changes nothing.

    Raises:
        MigrationError: If MongoDB can't be reached or the answer isn't a size.
    """
    if DB_BACKEND_MONGO in local_database_services(directory):
        start_services(directory, [DB_BACKEND_MONGO])
    code = (
        "import os\n"
        "from urllib.parse import quote_plus\n"
        "from pymongo import MongoClient\n"
        "env = os.environ\n"
        "user, password = quote_plus(env.get('DF_MONGO_USER', '')), quote_plus(env.get('DF_MONGO_PASSWORD', ''))\n"
        "client = MongoClient(f\"mongodb://{user}:{password}@{env['DF_MONGO_URL']}\", serverSelectionTimeoutMS=15000)\n"
        "print(int(client[env.get('DF_MONGO_DB') or 'deepfellow'].command('dbStats')['dataSize']))\n"
    )
    command = ["docker", "compose", "run", "--rm", "--no-deps", "-T", "server", SERVER_PYTHON, "-c", code]
    output = _run_or_raise(
        command,
        directory,
        "Unable to find out the size of the MongoDB data.",
        capture_output=True,
        stdin=subprocess.DEVNULL,
    )
    try:
        return int((output or "").strip().splitlines()[-1])
    except (IndexError, ValueError) as exc:
        raise MigrationError(f"Unable to find out the size of the MongoDB data: unexpected answer {output!r}.") from exc


def start_services(directory: Path, services: Sequence[str]) -> None:
    """Start `services` and wait until they are healthy.

    Raises:
        MigrationError: If they don't start.
    """
    if not services:
        return
    try:
        ensure_network(get_docker_network(directory))
    except DockerNetworkError as exc:
        raise MigrationError(f"Unable to prepare the Docker network: {exc}") from exc
    _run_or_raise(
        ["docker", "compose", "up", "-d", "--wait", *services],
        directory,
        f"Unable to start {', '.join(services)}.",
    )


def stop_server_services(directory: Path) -> None:
    """Stop `server` and, when installed, `nightshift`, so nothing writes to the database.

    Raises:
        MigrationError: If they can't be stopped.
    """
    installed = load_compose_file(_compose_file(directory)).get("services", {})
    services = [name for name in _SERVER_SERVICES if name in installed]
    _run_or_raise(["docker", "compose", "stop", *services], directory, "Unable to stop DeepFellow Server.")


def remove_service_container(directory: Path, service: str) -> None:
    """Stop and remove `service`'s container, keeping its volume. Failures are only reported."""
    try:
        run(["docker", "compose", "rm", "-s", "-f", service], cwd=directory, raises=MigrationError, quiet=True)
    except MigrationError as exc:
        echo.warning(f"Unable to remove the '{service}' container: {exc}")


@contextmanager
def disposable_mongo(network: str) -> Iterator[str]:
    """Run a temporary, unpublished MongoDB on the install's network; removed on exit whatever happens.

    Args:
        network: The install's Docker network.

    Yields:
        The MongoDB URI of the temporary instance, with its random root credentials.

    Raises:
        MigrationError: If it doesn't start.
    """
    name = f"df-snapshot-check-{generate_password(8).lower()}"
    password = generate_password(24)
    credentials = {"MONGO_INITDB_ROOT_USERNAME": _DISPOSABLE_MONGO_USER, "MONGO_INITDB_ROOT_PASSWORD": password}
    try:
        try:
            run(
                [
                    "docker",
                    "run",
                    "-d",
                    "--rm",
                    "--name",
                    name,
                    "--network",
                    network,
                    *[arg for key in credentials for arg in ("-e", key)],
                    MONGO_IMAGE,
                ],
                raises=MigrationError,
                extra_env=credentials,
                capture_output=True,
            )
        except MigrationError as exc:
            raise MigrationError(f"Unable to start a temporary MongoDB for the snapshot check: {exc}") from exc
        _wait_for_mongo(name)
        yield f"mongodb://{_DISPOSABLE_MONGO_USER}:{password}@{name}:27017/?authSource=admin"
    finally:
        try:
            run(["docker", "rm", "-f", "-v", name], raises=MigrationError, capture_output=True)
        except MigrationError as exc:
            echo.warning(
                f"Unable to remove the temporary MongoDB container '{name}' - remove it with `docker rm -f {name}`."
            )
            echo.debug(str(exc))


def _wait_for_mongo(name: str) -> None:
    """Wait until the temporary MongoDB accepts connections on its network address.

    Pinged by container name, not localhost: during its first start the image runs an init-only
    `mongod` bound to localhost, which must not be mistaken for the real one.
    """
    ping = ["docker", "exec", name, "mongosh", "--quiet", "--host", name, "--eval", "db.runCommand({ping: 1}).ok"]
    deadline = time.monotonic() + _DISPOSABLE_MONGO_READY_SECONDS
    while time.monotonic() < deadline:
        try:
            run(ping, raises=MigrationError, capture_output=True)
        except MigrationError:
            time.sleep(1)
        else:
            return
    raise MigrationError("The temporary MongoDB for the snapshot check did not start in time.")


@contextmanager
def disposable_postgres(network: str) -> Iterator[dict[str, str]]:
    """Run a temporary, unpublished PostgreSQL on the install's network; removed with its data on exit whatever happens.

    For a dry run on an install that has no PostgreSQL yet: the dry run needs one to build its
    temporary schema in, and this one changes nothing of the install.

    Args:
        network: The install's Docker network.

    Yields:
        The server's `DF_POSTGRES_*` variables for the temporary instance, with a random password.

    Raises:
        MigrationError: If it doesn't start.
    """
    name = f"df-dry-run-postgres-{generate_password(8).lower()}"
    password = generate_password(24)
    credentials = {
        "POSTGRES_USER": _DISPOSABLE_POSTGRES_USER,
        "POSTGRES_PASSWORD": password,
        "POSTGRES_DB": DF_POSTGRES_DB,
    }
    try:
        try:
            run(
                [
                    "docker",
                    "run",
                    "-d",
                    "--rm",
                    "--name",
                    name,
                    "--network",
                    network,
                    *[arg for key in credentials for arg in ("-e", key)],
                    POSTGRES_IMAGE,
                ],
                raises=MigrationError,
                extra_env=credentials,
                capture_output=True,
            )
        except MigrationError as exc:
            raise MigrationError(f"Unable to start a temporary PostgreSQL for the dry run: {exc}") from exc
        _wait_for_postgres(name)
        yield {
            "DF_POSTGRES_URL": f"{name}:5432",
            "DF_POSTGRES_USER": _DISPOSABLE_POSTGRES_USER,
            "DF_POSTGRES_PASSWORD": password,
            "DF_POSTGRES_DB": DF_POSTGRES_DB,
        }
    finally:
        try:
            run(["docker", "rm", "-f", "-v", name], raises=MigrationError, capture_output=True)
        except MigrationError as exc:
            echo.warning(
                f"Unable to remove the temporary PostgreSQL container '{name}' - "
                f"remove it with `docker rm -f -v {name}`."
            )
            echo.debug(str(exc))


def _wait_for_postgres(name: str) -> None:
    """Wait until the temporary PostgreSQL accepts TCP connections.

    Over TCP, not the socket: during its first start the image runs an init-only server that
    listens on the socket alone, which must not be mistaken for the real one.
    """
    ready = ["docker", "exec", name, "pg_isready", "-h", "127.0.0.1", "-U", _DISPOSABLE_POSTGRES_USER]
    deadline = time.monotonic() + _DISPOSABLE_POSTGRES_READY_SECONDS
    while time.monotonic() < deadline:
        try:
            run(ready, raises=MigrationError, capture_output=True)
        except MigrationError:
            time.sleep(1)
        else:
            return
    raise MigrationError("The temporary PostgreSQL for the dry run did not start in time.")


def take_snapshot(directory: Path, snapshot_dir: Path) -> Path:
    """Dump the install's MongoDB into `snapshot_dir` and verify the dump in a disposable MongoDB.

    The directory is made owner-only (`0700`); the server's script creates the archive owner-only.
    Both the archive and its `.verified.json` marker are kept; a failed dump or check deletes them.

    Args:
        directory: The server install directory, its MongoDB running.
        snapshot_dir: Host directory for the snapshot.

    Returns:
        The archive's path on the host.

    Raises:
        MigrationError: If the dump or its verification fails.
    """
    try:
        snapshot_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        snapshot_dir.chmod(0o700)
    except OSError as exc:
        raise MigrationError(f"Unable to use the snapshot directory {snapshot_dir.as_posix()}: {exc}") from exc
    archive_name = f"mongo-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.archive"
    archive_in_container = f"{SNAPSHOT_MOUNT}/{archive_name}"

    archive = snapshot_dir / archive_name
    marker = snapshot_marker(archive)
    try:
        run_server_script(
            directory, "snapshot", _server_script("mongo_snapshot", "dump", archive_in_container), snapshot_dir
        )

        echo.info("Checking the snapshot in a temporary MongoDB...")
        database = read_env_file(directory / ".env").get("DF_MONGO_DB") or DF_MONGO_DB
        with disposable_mongo(get_docker_network(directory)) as restore_uri:
            # The URI goes in the environment, and only the container's shell puts it on a command line.
            verify = _server_script(
                "mongo_snapshot", "verify", archive_in_container, "--restore-db", f"{database}_test"
            )
            run_server_script(
                directory,
                "snapshot check",
                ["sh", "-c", 'exec "$@" --restore-uri "$DF_SNAPSHOT_RESTORE_URI"', "sh", *verify],
                snapshot_dir,
                env={"DF_SNAPSHOT_RESTORE_URI": restore_uri},
            )
    except BaseException:
        discard_snapshot(archive)
        raise
    if not archive.exists() or not marker.exists():
        discard_snapshot(archive)
        raise MigrationError(f"The snapshot or its verification marker is missing from {snapshot_dir.as_posix()}.")
    _give_snapshot_to_host_user(directory, snapshot_dir, [archive, marker])
    return archive


def snapshot_marker(archive: Path) -> Path:
    """Return the path of `archive`'s `.verified.json` marker."""
    return archive.with_name(f"{archive.name}{SNAPSHOT_MARKER_SUFFIX}")


def snapshot_report(archive: Path) -> Path:
    """Return the path of the report (dry run and cutover output) of the migration that took `archive`."""
    return archive.with_name(f"{archive.name}{SNAPSHOT_REPORT_SUFFIX}")


def failed_reports(snapshot_dir: Path) -> list[Path]:
    """Return the reports in `snapshot_dir` whose snapshot is gone: those of failed migrations."""
    if not snapshot_dir.is_dir():
        return []
    return sorted(
        report
        for report in snapshot_dir.glob(f"*{SNAPSHOT_REPORT_SUFFIX}")
        if not report.with_name(report.name.removesuffix(SNAPSHOT_REPORT_SUFFIX)).exists()
    )


def discard_snapshot(archive: Path) -> None:
    """Delete the snapshot of a migration that didn't go through, and its marker. Failures are only reported.

    Only for an attempt that left MongoDB in use and unchanged: the snapshot is then a stale copy
    of the live data. The snapshot of a successful migration is always kept.
    """
    for path in (archive, snapshot_marker(archive)):
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            echo.warning(f"Unable to delete {path.as_posix()} from the failed migration - delete it by hand.")
            echo.debug(str(exc))


def _give_snapshot_to_host_user(directory: Path, snapshot_dir: Path, files: Sequence[Path]) -> None:
    """Make the snapshot files owned by the host user when the container left them unreadable.

    With rootful Docker the server container runs as root, so its owner-only files are root's.
    They are handed over with `chown` in the same container. Rootless Docker already maps the
    container's root to the host user, so the files are readable and nothing runs. A failure only
    warns: the snapshot itself is fine.
    """
    unreadable = [path for path in files if not os.access(path, os.R_OK)]
    if not unreadable or not hasattr(os, "getuid"):
        return
    owner = f"{os.getuid()}:{os.getgid()}"
    paths = [f"{SNAPSHOT_MOUNT}/{path.name}" for path in unreadable]
    try:
        run_server_script(directory, "snapshot ownership change", ["chown", owner, *paths], snapshot_dir, quiet=True)
    except MigrationError as exc:
        echo.warning(
            f"The snapshot in {snapshot_dir.as_posix()} is owned by root; "
            f"run `sudo chown {owner} {snapshot_dir.as_posix()}/*` to read it."
        )
        echo.debug(str(exc))


def rehearse_migration(
    directory: Path, skip_unmappable: bool, report: Path | None = None, postgres_env: Mapping[str, str] | None = None
) -> None:
    """Run the migration into a temporary PostgreSQL schema (dry run).

    Args:
        directory: The server install directory.
        skip_unmappable: Pass `--skip-unmappable`.
        report: File its output is also appended to.
        postgres_env: `DF_POSTGRES_*` of another PostgreSQL than the install's, e.g. a `disposable_postgres()`.

    Raises:
        MigrationError: If it fails.
    """
    args = ["migrate", "--dry-run"] + (["--skip-unmappable"] if skip_unmappable else [])
    run_server_script(
        directory, "dry run", _server_script("migrate_mongo_to_postgres", *args), env=postgres_env, report=report
    )


def run_cutover(
    directory: Path,
    archive: Path,
    allow_drift: bool,
    skip_unmappable: bool,
    wipe_target: bool = False,
    report: Path | None = None,
) -> None:
    """Copy MongoDB into PostgreSQL with the server's cutover, gated on the verified snapshot.

    `wipe_target` lets the cutover delete rows PostgreSQL already holds (from an earlier migration
    that was rolled back, or one that failed partway); without it the cutover refuses. Its output
    is also appended to `report`, if given.

    Raises:
        MigrationError: If the cutover refuses or fails.
    """
    args = [f"{SNAPSHOT_MOUNT}/{archive.name}"]
    if allow_drift:
        args.append("--allow-drift")
    if skip_unmappable:
        args.append("--skip-unmappable")
    if wipe_target:
        args.append("--wipe-target")
    run_server_script(directory, "cutover", _server_script("cutover", *args), archive.parent, report=report)


# =========
# Install rewrites
# =========


def _set_server_database_envs(compose: dict[str, Any], envs: Sequence[str], keep: Sequence[str] = ()) -> None:
    """Give `server` and `nightshift` `envs` as their database variables, plus the entries in `keep`."""
    for name in _SERVER_SERVICES:
        service = compose["services"].get(name)
        if service is None:
            continue
        environment = [
            env for env in service.get("environment", []) if not env.startswith(_DATABASE_ENV_PREFIXES) or env in keep
        ]
        environment += [env for env in envs if env not in environment]
        service["environment"] = environment


def _set_server_dependency(compose: dict[str, Any], dependency: str, present: bool) -> None:
    """Add or remove `dependency` (healthy) in the `depends_on` of `server` and `nightshift`."""
    for name in _SERVER_SERVICES:
        service = compose["services"].get(name)
        if service is None:
            continue
        depends_on = service.setdefault("depends_on", {})
        if present:
            depends_on[dependency] = {"condition": "service_healthy"}
        else:
            depends_on.pop(dependency, None)
        if not depends_on:
            del service["depends_on"]


def _add_service(compose: dict[str, Any], directory: Path, template: dict[str, Any], volume: str) -> None:
    name, service = next(iter(template.items()))
    service = deepcopy(service)
    add_network_to_service(service, get_docker_network(directory))
    compose["services"][name] = service
    volumes = compose.get("volumes") or {}
    volumes[volume] = None
    compose["volumes"] = volumes


def _remove_service(compose: dict[str, Any], name: str) -> None:
    """Drop service `name` and its volume entry; the Docker volume itself and its data stay."""
    compose["services"].pop(name, None)
    volumes = compose.get("volumes") or {}
    volumes.pop(name, None)
    compose["volumes"] = volumes


def _env_values(env: Mapping[str, str], keys: Sequence[str]) -> dict[str, str]:
    return {key: env[key] for key in keys if key in env}


def _resolve_postgres(
    directory: Path, postgres_url: str, postgres_database_name: str, local: bool | None = None
) -> tuple[bool, str, str, dict[str, Any]]:
    """Return whether the PostgreSQL is external, its URL and database name, and the earlier attempt's settings.

    See `add_postgres()` for how an earlier attempt's PostgreSQL is reused and what `local` means.
    """
    given = postgres_url != DF_POSTGRES_URL
    previous = _previous_postgres_env(directory)
    previous_url = str(previous.get("df_postgres_url") or DF_POSTGRES_URL)
    previous_external = previous_url != DF_POSTGRES_URL
    custom = given or (previous_external if local is None else not local)
    if custom and not given and previous_external:
        # The external one the earlier attempt migrated to.
        postgres_url = previous_url
        if postgres_database_name == DF_POSTGRES_DB:
            postgres_database_name = str(previous.get("df_postgres_db") or DF_POSTGRES_DB)
    elif custom != previous_external or postgres_url != previous_url:
        # Another PostgreSQL than the earlier attempt's: its credentials must not be offered (or sent) to this one.
        previous = {}
    return custom, postgres_url, postgres_database_name, previous


def resolve_postgres_target(
    directory: Path,
    postgres_url: str = DF_POSTGRES_URL,
    postgres_database_name: str = DF_POSTGRES_DB,
    local: bool | None = None,
) -> tuple[str, str]:
    """Return the URL and database name `add_postgres()` will use, as far as known before it asks anything.

    A database name not given falls back to the earlier attempt's, as `add_postgres()` does; an
    external PostgreSQL may still be given another one at its prompt (see `installed_postgres_target()`).
    """
    _, postgres_url, postgres_database_name, previous = _resolve_postgres(
        directory, postgres_url, postgres_database_name, local
    )
    if postgres_database_name == DF_POSTGRES_DB:
        postgres_database_name = str(previous.get("df_postgres_db") or DF_POSTGRES_DB)
    return postgres_url, postgres_database_name


def add_postgres(
    directory: Path,
    postgres_url: str = DF_POSTGRES_URL,
    postgres_port: int = DF_POSTGRES_PORT,
    postgres_database_name: str = DF_POSTGRES_DB,
    postgres_username: str = "",
    postgres_password: str = "",
    local: bool | None = None,
) -> None:
    """Add PostgreSQL to a MongoDB install, next to MongoDB, for the migration steps.

    `DF_DB_BACKEND` stays `mongo`. The PostgreSQL of an earlier attempt is reused: its settings kept
    by a rollback or a failed migration, or still in `.env` after a migration that was killed. A
    local one keeps its credentials (its volume still holds them), otherwise new ones are generated.
    An external one is used when `postgres_url` differs from the default, or when `local` is False;
    without a URL it is the one the earlier attempt used, if any, otherwise its URL is asked for.
    `local=None` follows the earlier attempt. `postgres_database_name` alone names the local one's database.

    Raises:
        typer.BadParameter: If a given password is a placeholder the server refuses.
        typer.Exit: If a stale `postgres` volume is found and the operator doesn't remove it.
    """
    custom, postgres_url, postgres_database_name, previous = _resolve_postgres(
        directory, postgres_url, postgres_database_name, local
    )
    postgres_env = configure_postgres(
        directory,
        custom,
        postgres_username,
        postgres_password,
        postgres_url,
        postgres_database_name,
        previous,
        postgres_port,
    )
    # Referenced by the server's environment from now on; an install from before the choice has none yet.
    save_env_file(directory / ".env", {"DF_DB_BACKEND": DB_BACKEND_MONGO, **postgres_env}, quiet=True)

    compose = load_compose_file(_compose_file(directory))
    if not custom:
        _add_service(compose, directory, DOCKER_COMPOSE_POSTGRES, DB_BACKEND_POSTGRES)
        _set_server_dependency(compose, DB_BACKEND_POSTGRES, present=True)
    current = [
        env
        for service in _SERVER_SERVICES
        for env in compose["services"].get(service, {}).get("environment", [])
        if env.startswith(_DATABASE_ENV_PREFIXES)
    ]
    _set_server_database_envs(
        compose, [*DOCKER_COMPOSE_SERVER_MONGO_ENVS, *DOCKER_COMPOSE_SERVER_POSTGRES_ENVS], current
    )
    save_compose_file(compose, _compose_file(directory), quiet=True)


def previous_postgres_is_external(directory: Path) -> bool:
    """Whether an earlier migration attempt of this install used an external PostgreSQL."""
    return str(_previous_postgres_env(directory).get("df_postgres_url") or DF_POSTGRES_URL) != DF_POSTGRES_URL


def check_external_postgres(directory: Path) -> None:
    """Check that DeepFellow Server can use the install's external PostgreSQL. Changes nothing.

    Connects from a one-off container of the `server` service, so from where the server will: with
    its network and its `DF_POSTGRES_*` settings. The user must log in to the database and be able
    to create tables in its `public` schema, where the cutover creates them.

    Raises:
        MigrationError: If it can't, with what an administrator has to set up.
    """
    check = (
        "import asyncio, os, sys\n"
        "import asyncpg\n"
        "host, _, port = os.environ['DF_POSTGRES_URL'].rpartition(':')\n"
        "if not host:\n"
        "    host, port = port, '5432'\n"
        "def tls():\n"
        "    try:\n"
        "        from server.core.config import load_config\n"
        "        from server.core.postgres import postgres_ssl\n"
        "    except ImportError:\n"
        "        return None\n"
        "    return postgres_ssl(load_config())\n"
        "async def check():\n"
        "    connection = await asyncpg.connect(\n"
        "        host=host, port=int(port), user=os.environ['DF_POSTGRES_USER'],\n"
        "        password=os.environ['DF_POSTGRES_PASSWORD'], database=os.environ['DF_POSTGRES_DB'], ssl=tls(),\n"
        "        timeout=10,\n"
        "    )\n"
        "    try:\n"
        "        return await connection.fetchval(\"SELECT has_schema_privilege('public', 'CREATE')\")\n"
        "    finally:\n"
        "        await connection.close()\n"
        "try:\n"
        "    can_create = asyncio.run(check())\n"
        "except Exception as exc:\n"
        "    print(f'{type(exc).__name__}: {exc}', file=sys.stderr)\n"
        "    sys.exit(1)\n"
        f"sys.exit(0 if can_create else {_EXIT_POSTGRES_NO_CREATE})\n"
    )
    env = read_env_file_to_dict(directory / ".env")
    target = (
        f"the PostgreSQL at {env.get('df_postgres_url')} (user {env.get('df_postgres_user')}, "
        f"database {env.get('df_postgres_db')})"
    )
    try:
        run_server_script(directory, "PostgreSQL check", [SERVER_PYTHON, "-c", check])
    except MigrationStepError as exc:
        if exc.returncode == _EXIT_POSTGRES_NO_CREATE:
            raise MigrationError(
                f"DeepFellow Server's user can't create tables in the public schema of {target}. "
                "Make it the owner of the database (ALTER DATABASE ... OWNER TO ...), or grant it CREATE on that "
                "schema, then try again."
            ) from exc
        raise MigrationError(
            f"Unable to connect to {target} - see the error above. Check the address and the credentials, and "
            f"that the server can reach it. {EXTERNAL_POSTGRES_SETUP}"
        ) from exc


def _previous_postgres_env(directory: Path) -> dict[str, Any]:
    """Return the `DF_POSTGRES_*` settings of an earlier attempt, keys lowercased, or `{}`.

    Those kept aside in `postgres-rollback.env` win; otherwise those still in `.env`, left there by
    a migration that was killed before it could take them back.
    """
    kept = read_env_file_to_dict(directory / POSTGRES_ROLLBACK_ENV)
    if kept:
        return kept
    return env_to_dict(_env_values(read_env_file(directory / ".env"), POSTGRES_ENV_KEYS))


def remove_postgres(directory: Path) -> None:
    """Undo `add_postgres()`: back to the MongoDB-only install.

    The server's own MongoDB entries in `compose.yaml` stay as they were, including ones added by hand.
    The `postgres` volume is kept, and so are the `DF_POSTGRES_*` values (in `postgres-rollback.env`):
    the volume holds those credentials, so a retried migration can reuse them. `DF_POSTGRES_SSLMODE`
    and `DF_POSTGRES_SSLROOTCERT` stay in `.env`.
    """
    kept = _env_values(read_env_file(directory / ".env"), POSTGRES_ENV_KEYS)
    if kept:  # Nothing to keep when `add_postgres()` failed before writing them; don't clobber an older file.
        _keep_postgres_aside(directory, kept)
    compose = load_compose_file(_compose_file(directory))
    _remove_service(compose, DB_BACKEND_POSTGRES)
    _set_server_dependency(compose, DB_BACKEND_POSTGRES, present=False)
    mongo_envs = [
        env
        for service in _SERVER_SERVICES
        for env in compose["services"].get(service, {}).get("environment", [])
        if env.startswith(("DF_DB_BACKEND=", "DF_MONGO_"))
    ]
    _set_server_database_envs(compose, DOCKER_COMPOSE_SERVER_MONGO_ENVS, mongo_envs)
    save_compose_file(compose, _compose_file(directory), quiet=True)
    save_env_file(directory / ".env", {"DF_DB_BACKEND": DB_BACKEND_MONGO}, quiet=True, remove=POSTGRES_ENV_KEYS)


def _keep_aside(directory: Path, filename: str, values: Mapping[str, str]) -> None:
    """Write a backend's `.env` values to its rollback file (`0600`), replacing an older one."""
    rollback_file = directory / filename
    rollback_file.unlink(missing_ok=True)
    save_env_file(rollback_file, values, docker_note=False, quiet=True)


def _keep_postgres_aside(directory: Path, values: Mapping[str, str]) -> None:
    """Write the `DF_POSTGRES_*` values to `postgres-rollback.env`, unless that holds a local PostgreSQL's.

    The settings of a local PostgreSQL are the only copy of its kept volume's credentials, and they
    let `prune` find that volume; those of an external one, used since, don't replace them.
    """
    if _is_local_postgres(values) or not _kept_postgres_is_local(directory):
        _keep_aside(directory, POSTGRES_ROLLBACK_ENV, values)
        return
    echo.warning(
        f"The settings of the external PostgreSQL at {values.get('DF_POSTGRES_URL')} are not kept: "
        f"{POSTGRES_ROLLBACK_ENV} keeps those of the local PostgreSQL, whose data volume is still there. "
        "Pass --postgres-url and its credentials again to migrate to the external one."
    )


# Every install file `switch_to_postgres_only()` and `switch_to_mongo_only()` write or delete.
_SWITCHED_FILES = (
    DOCKER_COMPOSE_CONFIG_FILENAME,
    ".env",
    MONGO_ROLLBACK_ENV,
    MONGO_ROLLBACK_SERVICE,
    POSTGRES_ROLLBACK_ENV,
    INIT_MONGO_SH,
    POSTGRES_WRITTEN_MARKER,
    MIGRATION_IMAGE_PIN_ENV,
)


@contextmanager
def _all_or_nothing(directory: Path, names: Sequence[str] = _SWITCHED_FILES) -> Iterator[None]:
    """Put the install files `names` back as they were if the block fails or is interrupted.

    So a switch that fails partway (a full disk, a signal) never leaves `compose.yaml` and `.env`
    disagreeing on the backend. A file that can't be put back is only reported.
    """
    saved: dict[Path, tuple[str, int] | None] = {}
    for name in names:
        path = directory / name
        saved[path] = (path.read_text(), stat.S_IMODE(path.stat().st_mode)) if path.is_file() else None
    try:
        yield
    except BaseException:
        for path, original in saved.items():
            try:
                if original is None:
                    path.unlink(missing_ok=True)
                else:
                    write_file_atomically(path, original[0])
                    path.chmod(original[1])
            except OSError as exc:
                echo.warning(f"Unable to restore {path.as_posix()}: {exc}")
        raise


def switch_to_postgres_only(directory: Path, previous_image: str = "", archive: Path | None = None) -> None:
    """Make PostgreSQL the install's only backend after a successful cutover.

    `DF_DB_BACKEND=postgres`; the `mongo` service, its `depends_on`, `init-mongo.sh` and the
    `DF_MONGO_*` variables leave the install. The variables go to `mongo-rollback.env`, with
    `previous_image` (the server image that ran on MongoDB, pinned again by a rollback) and the
    `archive` of the snapshot; the `mongo` volume stays, unmounted; the `mongo` service goes to
    `mongo-rollback.yaml`, so a rollback restores it with its image and any edits. All or nothing:
    a failure leaves the install files as they were.
    """
    env_file = directory / ".env"
    with _all_or_nothing(directory):
        env = read_env_file(env_file)
        kept = _env_values(env, MONGO_ENV_KEYS)
        if previous_image:
            kept[PREVIOUS_IMAGE_KEY] = previous_image
        if archive is not None:
            kept[SNAPSHOT_KEY] = archive.as_posix()
        _keep_aside(directory, MONGO_ROLLBACK_ENV, kept)

        compose = load_compose_file(_compose_file(directory))
        mongo_service = compose["services"].get(DB_BACKEND_MONGO)
        if mongo_service is not None:
            write_file_atomically(
                directory / MONGO_ROLLBACK_SERVICE,
                yaml.dump({DB_BACKEND_MONGO: mongo_service}, default_flow_style=False, sort_keys=False, width=1000),
            )
        _remove_service(compose, DB_BACKEND_MONGO)
        _set_server_dependency(compose, DB_BACKEND_MONGO, present=False)
        _set_server_database_envs(compose, DOCKER_COMPOSE_SERVER_POSTGRES_ENVS)
        save_compose_file(compose, _compose_file(directory), quiet=True)

        save_env_file(env_file, {"DF_DB_BACKEND": DB_BACKEND_POSTGRES}, quiet=True, remove=MONGO_ENV_KEYS)
        (directory / INIT_MONGO_SH).unlink(missing_ok=True)
        # Kept while it names a local PostgreSQL's volume the install no longer uses (it migrated to an external one).
        if _is_local_postgres(env) or not _kept_postgres_is_local(directory):
            (directory / POSTGRES_ROLLBACK_ENV).unlink(missing_ok=True)
        # PostgreSQL is the install's database now; a rollback marks it again.
        (directory / POSTGRES_WRITTEN_MARKER).unlink(missing_ok=True)
        # The new image stays: the replaced one is now in `mongo-rollback.env`.
        forget_image_pin(directory)


def switch_to_mongo_only(directory: Path) -> None:
    """Make MongoDB the install's only backend again, from the settings kept by the migration.

    The `mongo` service comes back on its kept volume (when it was local), with the `DF_MONGO_*`
    variables from `mongo-rollback.env`; `DF_DB_BACKEND=mongo`, and the server image that ran on
    MongoDB is pinned again (when recorded). The `postgres` service and the
    `DF_POSTGRES_*` variables leave the install: the variables go to `postgres-rollback.env`, the
    `postgres` volume stays. `DF_POSTGRES_SSLMODE` and `DF_POSTGRES_SSLROOTCERT` stay in `.env`.
    The `mongo` service is the one the migration kept in `mongo-rollback.yaml`, or the current
    template without it. All or nothing: a failure leaves the install files as they were.

    Raises:
        MigrationError: If `mongo-rollback.env` is missing.
    """
    rollback_file = directory / MONGO_ROLLBACK_ENV
    if not rollback_file.is_file():
        raise MigrationError(f"{rollback_file.as_posix()} is missing - there is no MongoDB to go back to.")
    env_file = directory / ".env"
    with _all_or_nothing(directory):
        mongo_env = read_env_file(rollback_file)
        postgres_env = _env_values(read_env_file(env_file), POSTGRES_ENV_KEYS)
        _keep_postgres_aside(directory, postgres_env)

        compose = load_compose_file(_compose_file(directory))
        _remove_service(compose, DB_BACKEND_POSTGRES)
        _set_server_dependency(compose, DB_BACKEND_POSTGRES, present=False)
        # Only a local MongoDB has its own root account.
        if mongo_env.get("DF_MONGO_INITDB_ROOT_USERNAME"):
            init_mongo_path = directory / INIT_MONGO_SH
            init_mongo_path.write_text(MONGO_DB_INIT_SH)
            init_mongo_path.chmod(0o755)
            kept_service = load_compose_file(directory / MONGO_ROLLBACK_SERVICE)
            template = kept_service if DB_BACKEND_MONGO in kept_service else DOCKER_COMPOSE_MONGO_DB
            _add_service(compose, directory, template, DB_BACKEND_MONGO)
            _set_server_dependency(compose, DB_BACKEND_MONGO, present=True)
        _set_server_database_envs(compose, DOCKER_COMPOSE_SERVER_MONGO_ENVS)
        save_compose_file(compose, _compose_file(directory), quiet=True)

        restored = _env_values(mongo_env, (*MONGO_ENV_KEYS, PREVIOUS_IMAGE_KEY))
        save_env_file(env_file, {**restored, "DF_DB_BACKEND": DB_BACKEND_MONGO}, quiet=True, remove=POSTGRES_ENV_KEYS)
        mark_postgres_written(
            directory,
            postgres_env.get("DF_POSTGRES_URL", DF_POSTGRES_URL),
            postgres_env.get("DF_POSTGRES_DB", DF_POSTGRES_DB),
        )
        rollback_file.unlink()
        (directory / MONGO_ROLLBACK_SERVICE).unlink(missing_ok=True)
