# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Server database cleanup typer command."""

from pathlib import Path

import typer

from deepfellow.common.defaults import (
    DB_BACKEND_MONGO,
    DB_BACKEND_POSTGRES,
    DF_SERVER_SNAPSHOT_DIRECTORY,
    MONGO_ROLLBACK_SERVICE,
)
from deepfellow.common.docker import DockerError, remove_volume, resolve_compose_volume_name, volume_exists_or_raise
from deepfellow.common.echo import echo
from deepfellow.common.exceptions import reraise_if_debug
from deepfellow.common.install import assert_docker
from deepfellow.common.state import state
from deepfellow.server.utils.options import directory_option
from deepfellow.server.utils.postgres_migration import (
    MONGO_ROLLBACK_ENV,
    failed_reports,
    get_db_backend,
    has_mongo_rollback,
    kept_database_volumes,
    recorded_snapshot,
    snapshot_marker,
    snapshot_report,
)
from deepfellow.server.utils.validation import check_server_directory

app = typer.Typer()


def _kept_mongo_volume(directory: Path) -> str | None:
    """Return the name of the MongoDB data volume a migration kept, if it still exists.

    Raises:
        DockerError: If Docker can't tell whether it exists.
    """
    if DB_BACKEND_MONGO not in kept_database_volumes(directory):
        return None
    name = resolve_compose_volume_name(directory, DB_BACKEND_MONGO)
    if name is None:
        raise DockerError("Unable to find out the name of the MongoDB data volume - is Docker running?")
    return name if volume_exists_or_raise(name) else None


def _kept_for_rollback(directory: Path) -> tuple[str | None, list[Path]]:
    """Return the MongoDB data volume and the files a migration kept for a rollback (snapshot, settings).

    Raises:
        typer.Exit: If Docker can't tell whether the volume exists.
    """
    if not has_mongo_rollback(directory):
        return None, []
    try:
        volume = _kept_mongo_volume(directory)
    except DockerError as exc:
        echo.error(f"Unable to check the MongoDB data volume: {exc}")
        reraise_if_debug(exc)
    snapshot = recorded_snapshot(directory)
    snapshot_files = [snapshot, snapshot_marker(snapshot), snapshot_report(snapshot)] if snapshot else []
    rollback_files = [directory / MONGO_ROLLBACK_ENV, directory / MONGO_ROLLBACK_SERVICE]
    return volume, [path for path in snapshot_files + rollback_files if path.exists()]


def _remove_files(paths: list[Path]) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            echo.warning(f"Unable to remove {path.as_posix()} - remove it by hand: {exc}")


def cleanup_database(directory: Path, *, force: bool = False, snapshot_dir: Path | None = None) -> None:
    """Remove what a migration kept for a rollback, and the reports of failed migrations.

    What a rollback needs (the MongoDB volume, the snapshot, `mongo-rollback.env`) is removed only
    from an install on PostgreSQL. The reports of failed migrations (`*.report.txt` without their
    snapshot) are looked for in `snapshot_dir` and next to the recorded snapshot.

    Args:
        directory: The server install directory.
        force: Don't ask.
        snapshot_dir: A directory the snapshots of failed migrations were taken in; the default one if `None`.

    Raises:
        typer.Exit: If the install is on MongoDB with nothing to clean up, the operator declines, or
            the volume can't be removed.
    """
    on_postgres = get_db_backend(directory) == DB_BACKEND_POSTGRES
    volume, kept_files = _kept_for_rollback(directory) if on_postgres else (None, [])
    snapshot = recorded_snapshot(directory)
    snapshot_dirs = {snapshot_dir or DF_SERVER_SNAPSHOT_DIRECTORY, *([snapshot.parent] if snapshot else [])}
    reports = sorted({report for folder in snapshot_dirs for report in failed_reports(folder)} - set(kept_files))
    if not on_postgres and not reports:
        echo.error(
            "DeepFellow Server still uses MongoDB, so its data is not cleaned up. "
            "`deepfellow server database migrate` moves it to PostgreSQL (from 0.43 `deepfellow server update` does)."
        )
        raise typer.Exit(1)
    if not (volume or kept_files or reports):
        echo.info("Nothing to clean up: no MongoDB is kept from a migration, and no report of a failed one.")
        return

    rollback_kept = bool(volume or kept_files)
    removed = ([f"the MongoDB data volume '{volume}'"] if volume else []) + [
        path.as_posix() for path in kept_files + reports
    ]
    what = (["what the migration kept for a rollback"] if rollback_kept else []) + (
        ["the reports of failed migrations"] if reports else []
    )
    echo.warning(
        f"This removes {' and '.join(what)}:\n  "
        + "\n  ".join(removed)
        + ("\nRolling back to MongoDB is no longer possible afterwards." if rollback_kept else "")
    )
    # Deletes the only copies of the MongoDB data, so the global --yes doesn't answer it.
    if not force and not echo.confirm("Remove them?", default=False, ignore_yes=True):
        echo.info("Cleanup cancelled; nothing was removed. Pass --force to clean up unattended.")
        raise typer.Exit(1 if state.non_interactive else 0)

    if volume:
        try:
            remove_volume(volume)
        except DockerError as exc:
            echo.error(f"Unable to remove the MongoDB data volume '{volume}'; nothing was removed: {exc}")
            reraise_if_debug(exc)
    _remove_files(kept_files + reports)
    echo.success("Removed." + (" Rolling back to MongoDB is no longer possible." if rollback_kept else ""))


@app.command()
def cleanup(
    directory: Path = directory_option(exists=True),
    force: bool = typer.Option(False, "--force", help="Don't ask before removing."),
    snapshot_dir: Path = typer.Option(
        DF_SERVER_SNAPSHOT_DIRECTORY, help="Directory the MongoDB snapshots were taken in (for failed migrations)."
    ),
) -> None:
    """Remove what a migration kept for a rollback, and the reports of failed migrations."""
    check_server_directory(directory)
    assert_docker()
    cleanup_database(directory, force=force, snapshot_dir=snapshot_dir.expanduser().absolute())
