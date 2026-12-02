# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Server database migrate typer command."""

import signal
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType

import typer

from deepfellow.common.defaults import (
    DB_BACKEND_MONGO,
    DB_BACKEND_POSTGRES,
    DF_POSTGRES_DB,
    DF_POSTGRES_PORT,
    DF_POSTGRES_URL,
    DF_SERVER_SNAPSHOT_DIRECTORY,
)
from deepfellow.common.echo import echo
from deepfellow.common.exceptions import DockerNetworkError, reraise_if_debug
from deepfellow.common.install import assert_docker
from deepfellow.common.state import state
from deepfellow.server.utils.docker import start_server
from deepfellow.server.utils.mongo_migration import is_legacy_mongo_install
from deepfellow.server.utils.options import directory_option
from deepfellow.server.utils.postgres_migration import (
    EXIT_REFUSED,
    MONGO_ROLLBACK_ENV,
    MigrationError,
    MigrationStepError,
    add_postgres,
    assert_image_supports_migration,
    discard_snapshot,
    get_db_backend,
    installed_postgres_target,
    local_database_services,
    mark_postgres_written,
    postgres_may_hold_data,
    rehearse_migration,
    remove_postgres,
    remove_service_container,
    resolve_postgres_target,
    run_cutover,
    start_services,
    stop_server_services,
    switch_to_postgres_only,
    take_snapshot,
)
from deepfellow.server.utils.validation import check_server_directory

app = typer.Typer()

DRIFT_ADVICE = (
    "If the cutover refused because MongoDB changed since the snapshot, something still wrote to it - make sure "
    "nothing else uses this MongoDB and run the migration again (or pass --allow-drift to accept those changes "
    "being left out)."
)
# Only given without --wipe-postgres, so when no earlier migration of this install wrote to this PostgreSQL
# database (`postgres_may_hold_data()` turns --wipe-postgres on): the rows are someone else's data.
NOT_EMPTY_ADVICE = (
    "If the cutover refused because PostgreSQL already holds rows, they aren't from a migration of this install - "
    "migrate to an empty database (e.g. another --postgres-database-name). --wipe-postgres would delete those rows; "
    "use it only if they are no longer needed."
)


def _check_can_migrate(directory: Path) -> None:
    """Refuse an install that isn't on MongoDB or whose image can't run the migration. Changes nothing.

    Raises:
        MigrationError: With the reason.
    """
    backend = get_db_backend(directory)
    if backend != DB_BACKEND_MONGO:
        raise MigrationError(f"DeepFellow Server already uses {backend}; there is nothing to migrate.")
    if is_legacy_mongo_install(directory):
        raise MigrationError(
            "MongoDB still uses its root account for DeepFellow Server. Run `deepfellow server update` first, "
            "then try again."
        )
    assert_image_supports_migration(directory)


def _restore_mongo_install(directory: Path, added_local_postgres: bool, server_stopped: bool) -> None:
    """Take back what the migration added, leaving the install on MongoDB, and offer to start it if it was stopped.

    If the install files can't be restored, the operator is told how to finish by hand and the
    server is left stopped: its `compose.yaml` and `.env` may not agree on a backend.
    """
    if added_local_postgres:
        remove_service_container(directory, DB_BACKEND_POSTGRES)
    try:
        remove_postgres(directory)
    except OSError as exc:
        echo.error(f"The install couldn't be switched back to MongoDB only: {exc}")
        echo.info(
            "MongoDB's data is unchanged. Fix the cause, then remove the `postgres` service and the DF_POSTGRES_* "
            f"variables from {(directory / 'compose.yaml').as_posix()}, set DF_DB_BACKEND=mongo in "
            f"{(directory / '.env').as_posix()} and start DeepFellow Server with `deepfellow server start`."
        )
        return
    echo.warning("DeepFellow Server still uses MongoDB; its data is unchanged.")
    if server_stopped and echo.confirm("Start DeepFellow Server again?", default=True):
        try:
            start_server(directory)
        except (DockerNetworkError, typer.Exit) as exc:
            echo.error("Unable to start DeepFellow Server - start it with `deepfellow server start`.")
            echo.debug(str(exc))


def _confirm_wipe_postgres() -> None:
    """Ask before a migration that would delete what PostgreSQL holds from an earlier attempt.

    Only asked when an earlier cutover wrote to PostgreSQL (rolled back, or failed partway): the
    cutover refuses a PostgreSQL that holds rows, and those rows may be the only copy of writes
    made to PostgreSQL before a rollback, so the global --yes doesn't answer it.

    Raises:
        typer.Exit: If the operator declines (exit code 1 when non-interactive, so scripts see it; 0 when a
            person declined, e.g. the migration `server update` offers, whose update did succeed).
    """
    echo.warning(
        "PostgreSQL may still hold data from an earlier migration. "
        "The migration deletes it before copying MongoDB again - including anything written to PostgreSQL "
        "before a rollback."
    )
    if echo.confirm("Delete the data PostgreSQL holds and migrate again?", default=False, ignore_yes=True):
        return
    echo.info("Migration cancelled; nothing was changed. Pass --wipe-postgres to migrate unattended.")
    raise typer.Exit(1 if state.non_interactive else 0)


def _confirm_migration() -> None:
    """Ask before stopping the server for the migration; without `--yes` a non-interactive run doesn't go ahead.

    Raises:
        typer.Exit: If the operator declines (exit code 1 when non-interactive, so scripts see it).
    """
    if echo.confirm("Migrate DeepFellow Server from MongoDB to PostgreSQL now?", default=False):
        return
    echo.info("Migration cancelled; nothing was changed.")
    if state.non_interactive:
        echo.info("Pass --yes to migrate without asking.")
        raise typer.Exit(1)
    raise typer.Exit(0)


def _report_failed_step(exc: BaseException, allow_drift: bool, wipe_postgres: bool) -> None:
    """Print why a migration step failed and, for a refused cutover, the likely ways forward."""
    if isinstance(exc, MigrationError | OSError | DockerNetworkError):
        echo.error(str(exc))
    if isinstance(exc, MigrationStepError) and exc.step == "cutover" and exc.returncode == EXIT_REFUSED:
        for advice, applies in ((DRIFT_ADVICE, not allow_drift), (NOT_EMPTY_ADVICE, not wipe_postgres)):
            if applies:
                echo.info(advice)


@contextmanager
def _interrupt_on_termination() -> Iterator[None]:
    """Turn SIGTERM and SIGHUP (e.g. a closed SSH session) into `KeyboardInterrupt` while the block runs.

    So a migration stopped that way takes back what it added, like one stopped with Ctrl-C.
    """

    def interrupt(signum: int, frame: FrameType | None) -> None:  # noqa: ARG001
        raise KeyboardInterrupt

    signums = [signal.SIGTERM] + ([signal.SIGHUP] if hasattr(signal, "SIGHUP") else [])
    previous = {signum: signal.signal(signum, interrupt) for signum in signums}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _switch_install_to_postgres(directory: Path, archive: Path) -> None:
    """After a successful cutover, make PostgreSQL the install's only backend.

    Raises:
        typer.Exit: If the install files can't be rewritten; the operator is told how to finish by hand.
    """
    try:
        # Interruptible like the steps before it, so a SIGTERM still lets the switch put the install files back.
        with _interrupt_on_termination():
            # While `mongo` is still a service of the install, so Compose knows it.
            if DB_BACKEND_MONGO in local_database_services(directory):
                remove_service_container(directory, DB_BACKEND_MONGO)
            switch_to_postgres_only(directory)
    except (OSError, MigrationError, KeyboardInterrupt) as exc:
        echo.error(
            "The data was migrated to PostgreSQL and verified, but the install couldn't be switched to it"
            + (" (interrupted)." if isinstance(exc, KeyboardInterrupt) else f": {exc}")
        )
        echo.info(
            f"MongoDB and the snapshot {archive.as_posix()} are unchanged, and the install still has both databases, "
            f"on MongoDB. Fix the cause, then set DF_DB_BACKEND=postgres in {(directory / '.env').as_posix()} and "
            "start DeepFellow Server with `deepfellow server start`."
        )
        if isinstance(exc, KeyboardInterrupt):
            raise typer.Exit(130) from exc
        reraise_if_debug(exc)


def migrate_database(
    directory: Path,
    *,
    allow_drift: bool = False,
    skip_unmappable: bool = False,
    snapshot_dir: Path = DF_SERVER_SNAPSHOT_DIRECTORY,
    postgres_url: str = DF_POSTGRES_URL,
    postgres_port: int = DF_POSTGRES_PORT,
    postgres_database_name: str = DF_POSTGRES_DB,
    postgres_username: str = "",
    postgres_password: str = "",
    wipe_postgres: bool = False,
    confirmed: bool = False,
) -> None:
    """Move a MongoDB install to PostgreSQL: snapshot, dry run, cutover, then PostgreSQL only.

    Stops at the first failed step with the install back on MongoDB, as it was. The backend is
    switched only after the cutover succeeded.

    Args:
        directory: The server install directory.
        allow_drift: Pass `--allow-drift` to the cutover.
        skip_unmappable: Pass `--skip-unmappable` to the dry run and the cutover.
        snapshot_dir: Where to keep the MongoDB snapshot.
        postgres_url: `host:port` of an external PostgreSQL; the default adds a local one.
        postgres_port: Host port to publish a local PostgreSQL on.
        postgres_database_name: PostgreSQL database name, of the local or the external one.
        postgres_username: PostgreSQL username; generated for a local one when empty.
        postgres_password: PostgreSQL password; generated for a local one when empty.
        wipe_postgres: Don't ask; let the cutover delete rows PostgreSQL holds from an earlier migration.
        confirmed: The operator already agreed to migrate, so don't ask again.

    Raises:
        typer.Exit: If the install can't be migrated, the operator declines, or a step fails.
    """
    try:
        _check_can_migrate(directory)
    except MigrationError as exc:
        echo.error(str(exc))
        reraise_if_debug(exc)

    echo.warning(
        "DeepFellow Server and Nightshift will be stopped for the whole migration: a MongoDB snapshot, a dry run and "
        "the copy into PostgreSQL. It takes longer the more data there is, and the snapshot needs free disk space "
        f"in {snapshot_dir.as_posix()} for a copy of the MongoDB data."
    )
    if not confirmed:
        _confirm_migration()
    # Only the database an earlier cutover wrote to: the rows of another one are someone else's data.
    wipe_asked = not wipe_postgres and postgres_may_hold_data(
        directory, *resolve_postgres_target(directory, postgres_url, postgres_database_name)
    )
    if wipe_asked:
        _confirm_wipe_postgres()
        wipe_postgres = True

    added_local_postgres = False
    server_stopped = False
    archive: Path | None = None
    try:
        with _interrupt_on_termination():
            add_postgres(
                directory, postgres_url, postgres_port, postgres_database_name, postgres_username, postgres_password
            )
            added_local_postgres = DB_BACKEND_POSTGRES in local_database_services(directory)
            target = installed_postgres_target(directory)
            if wipe_asked and not postgres_may_hold_data(directory, *target):
                # The external PostgreSQL's prompt was given another database than the one agreed to wipe.
                wipe_postgres = False
            server_stopped = True  # Set first: a failed stop may still have stopped some of the services.
            stop_server_services(directory)
            start_services(directory, local_database_services(directory))
            archive = take_snapshot(directory, snapshot_dir)
            rehearse_migration(directory, skip_unmappable)
            mark_postgres_written(directory, *target)
            run_cutover(directory, archive, allow_drift, skip_unmappable, wipe_postgres)
    except (MigrationError, OSError, DockerNetworkError, KeyboardInterrupt, typer.Exit, typer.BadParameter) as exc:
        _report_failed_step(exc, allow_drift, wipe_postgres)
        if archive is not None:
            discard_snapshot(archive)
        _restore_mongo_install(directory, added_local_postgres, server_stopped)
        if isinstance(exc, typer.Exit | typer.BadParameter):
            raise
        if isinstance(exc, KeyboardInterrupt):
            raise typer.Exit(130) from exc
        reraise_if_debug(exc)

    _switch_install_to_postgres(directory, archive)
    echo.success("DeepFellow Server now uses PostgreSQL.")
    echo.info(
        f"MongoDB snapshot: {archive.as_posix()} (kept, also after `deepfellow server uninstall`).\n"
        f"The MongoDB data volume and its settings ({MONGO_ROLLBACK_ENV}) are kept: "
        "`deepfellow server database rollback` goes back to MongoDB. `deepfellow server uninstall` doesn't remove "
        "that volume (`prune` does); remove it with `docker volume rm` once it is no longer needed - rolling back "
        "is no longer possible then."
    )
    start_server(directory)


@app.command()
def migrate(
    directory: Path = directory_option(exists=True),
    allow_drift: bool = typer.Option(
        False, "--allow-drift", help="Migrate even if MongoDB changed since the snapshot (those changes are left out)."
    ),
    skip_unmappable: bool = typer.Option(
        False,
        "--skip-unmappable",
        help="Migrate even if some documents can't be mapped to PostgreSQL (they're skipped).",
    ),
    snapshot_dir: Path = typer.Option(
        DF_SERVER_SNAPSHOT_DIRECTORY, help="Directory for the MongoDB snapshot, kept after the migration."
    ),
    postgres_url: str = typer.Option(
        DF_POSTGRES_URL, help="host:port of an external PostgreSQL to migrate to. Default: a local one is added."
    ),
    postgres_port: int = typer.Option(DF_POSTGRES_PORT, help="Host port to publish the local PostgreSQL on."),
    postgres_database_name: str = typer.Option(DF_POSTGRES_DB, help="The name of the PostgreSQL database to use"),
    postgres_username: str = typer.Option("", help="Username for PostgreSQL authentication"),
    postgres_password: str = typer.Option("", help="Password for PostgreSQL authentication"),
    wipe_postgres: bool = typer.Option(
        False,
        "--wipe-postgres",
        help="Don't ask: delete what PostgreSQL holds from an earlier migration (e.g. one that was rolled back).",
    ),
) -> None:
    """Move DeepFellow Server's data from MongoDB to PostgreSQL."""
    check_server_directory(directory)
    assert_docker()
    migrate_database(
        directory,
        allow_drift=allow_drift,
        skip_unmappable=skip_unmappable,
        snapshot_dir=snapshot_dir.expanduser().absolute(),
        postgres_url=postgres_url,
        postgres_port=postgres_port,
        postgres_database_name=postgres_database_name,
        postgres_username=postgres_username,
        postgres_password=postgres_password,
        wipe_postgres=wipe_postgres,
    )
