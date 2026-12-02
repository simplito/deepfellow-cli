# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Server database status typer command."""

import time
from pathlib import Path

import typer

from deepfellow.common.defaults import DB_BACKEND_POSTGRES
from deepfellow.common.docker import resolve_compose_volume_name
from deepfellow.common.echo import echo
from deepfellow.common.install import assert_docker
from deepfellow.server.database.migrate import format_size
from deepfellow.server.utils.options import directory_option
from deepfellow.server.utils.postgres_migration import (
    MONGO_ROLLBACK_ENV,
    MigrationError,
    assert_rollback_possible,
    get_db_backend,
    has_mongo_rollback,
    kept_database_volumes,
    recorded_snapshot,
    server_image,
    volume_size,
)
from deepfellow.server.utils.validation import check_server_directory

app = typer.Typer()

_MINUTE = 60
_HOUR = 60 * _MINUTE
_DAY = 24 * _HOUR


def format_age(seconds: float) -> str:
    """Return an age in seconds as e.g. `3 days`, `5 hours` or `12 minutes`."""
    for unit, length in (("day", _DAY), ("hour", _HOUR), ("minute", _MINUTE)):
        if seconds >= length:
            count = int(seconds // length)
            return f"{count} {unit}{'s' if count > 1 else ''}"
    return "less than a minute"


def _rollback_status(directory: Path, backend: str) -> str:
    """Say whether `server database rollback` can go back to MongoDB, and if not, why."""
    if backend != DB_BACKEND_POSTGRES:
        return "not possible: the install is on MongoDB"
    if not has_mongo_rollback(directory):
        return f"not possible: no MongoDB kept from a migration ({MONGO_ROLLBACK_ENV})"
    try:
        previous_image = assert_rollback_possible(directory)
    except MigrationError as exc:
        return f"not possible: {exc}"
    return f"possible, to MongoDB and {previous_image}"


def _snapshot_status(directory: Path) -> str:
    """Describe the MongoDB snapshot the install was migrated from: path, age and size."""
    snapshot = recorded_snapshot(directory)
    if snapshot is None:
        return "none recorded"
    try:
        stat = snapshot.stat()
    except OSError:
        return f"{snapshot.as_posix()} (missing)"
    return f"{snapshot.as_posix()} ({format_age(time.time() - stat.st_mtime)} old, {format_size(stat.st_size)})"


def _kept_volumes_status(directory: Path) -> list[str]:
    """Describe the data volumes a migration or rollback kept: name and size."""
    lines = []
    image = server_image(directory)
    for backend in kept_database_volumes(directory):
        name = resolve_compose_volume_name(directory, backend) or backend
        size = volume_size(name, image) if image else None
        lines.append(f"  {name} ({backend}): {format_size(size) if size is not None else 'size unknown'}")
    return lines


def print_database_status(directory: Path) -> None:
    """Print the install's database backend, server image, rollback state, snapshot and kept volumes. Changes nothing.

    Args:
        directory: The server install directory.
    """
    backend = get_db_backend(directory)
    image = server_image(directory) or "unknown"
    volumes = _kept_volumes_status(directory)
    echo.info(
        f"Database: {backend}\n"
        f"Server image: {image.rsplit(':', 1)[-1]} ({image})\n"
        f"Rollback to MongoDB: {_rollback_status(directory, backend)}\n"
        f"MongoDB snapshot: {_snapshot_status(directory)}\n"
        "Kept data volumes:" + ("\n" + "\n".join(volumes) if volumes else " none")
    )


@app.command()
def status(directory: Path = directory_option(exists=True)) -> None:
    """Show which database DeepFellow Server uses, and what a migration kept for a rollback."""
    check_server_directory(directory)
    assert_docker()
    print_database_status(directory)
