# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Server database rollback typer command."""

from pathlib import Path

import typer

from deepfellow.common.defaults import DB_BACKEND_POSTGRES
from deepfellow.common.echo import echo
from deepfellow.common.exceptions import reraise_if_debug
from deepfellow.common.install import assert_docker
from deepfellow.server.utils.docker import refuse_while_service_upgrade_unfinished, start_server
from deepfellow.server.utils.options import directory_option
from deepfellow.server.utils.postgres_migration import (
    MONGO_ROLLBACK_ENV,
    POSTGRES_ROLLBACK_ENV,
    MigrationError,
    assert_rollback_possible,
    get_db_backend,
    has_mongo_rollback,
    local_database_services,
    remove_service_container,
    stop_server_services,
    switch_to_mongo_only,
)
from deepfellow.server.utils.validation import check_server_directory

app = typer.Typer()


def rollback_database(directory: Path, *, discard_postgres_writes: bool = False) -> None:
    """Switch a migrated install back to MongoDB only and its previous image, on the data MongoDB had at the cutover.

    Args:
        directory: The server install directory.
        discard_postgres_writes: Don't ask; accept that writes made to PostgreSQL since the migration are lost.

    Raises:
        typer.Exit: If there is nothing to roll back, the operator declines, or the switch fails.
    """
    # Before anything is changed: its end starts DeepFellow Server, on services that may be half-upgraded.
    refuse_while_service_upgrade_unfinished(directory, "The install can't go back to MongoDB. Nothing was changed.")
    backend = get_db_backend(directory)
    if backend != DB_BACKEND_POSTGRES or not has_mongo_rollback(directory):
        echo.error(
            f"There is no MongoDB to go back to: the install uses {backend}"
            + ("." if backend != DB_BACKEND_POSTGRES else f" and has no {MONGO_ROLLBACK_ENV} from a migration.")
        )
        raise typer.Exit(1)
    try:
        previous_image = assert_rollback_possible(directory)
    except MigrationError as exc:
        echo.error(str(exc))
        reraise_if_debug(exc)

    echo.warning(
        f"Going back to MongoDB and {previous_image}: DeepFellow Server will use the data MongoDB had at the "
        "migration. Anything written to PostgreSQL since then is NOT carried back to MongoDB."
    )
    # Discards what PostgreSQL accepted since the migration, so the global --yes doesn't answer it.
    if not discard_postgres_writes and not echo.confirm(
        "Switch DeepFellow Server back to MongoDB?", default=False, ignore_yes=True
    ):
        echo.info("Rollback cancelled; nothing was changed. Pass --discard-postgres-writes to roll back unattended.")
        raise typer.Exit(1)

    try:
        stop_server_services(directory)
    except MigrationError as exc:
        echo.error(f"{exc} Nothing was changed: DeepFellow Server still uses PostgreSQL, and may still be running.")
        echo.info("Fix the cause and run `deepfellow server database rollback` again.")
        reraise_if_debug(exc)
    try:
        # While `postgres` is still a service of the install, so Compose knows it.
        if DB_BACKEND_POSTGRES in local_database_services(directory):
            remove_service_container(directory, DB_BACKEND_POSTGRES)
        switch_to_mongo_only(directory)
    except (MigrationError, OSError) as exc:
        echo.error(f"The install couldn't be switched back to MongoDB: {exc}")
        echo.info(
            "DeepFellow Server is stopped and still set up for PostgreSQL; the PostgreSQL and MongoDB data volumes "
            "are unchanged. Fix the cause and "
            "run `deepfellow server database rollback` again. If it can't be run again, finish by hand: copy the "
            f"variables from {(directory / MONGO_ROLLBACK_ENV).as_posix()} into {(directory / '.env').as_posix()}, "
            "set DF_DB_BACKEND=mongo there, make sure `compose.yaml` has the `mongo` service (for a local MongoDB) "
            "and the server's DF_MONGO_* variables, then start it with `deepfellow server start`."
        )
        reraise_if_debug(exc)
    echo.success(f"DeepFellow Server uses MongoDB again, on {previous_image}.")
    echo.info(
        f"The PostgreSQL data volume and its settings ({POSTGRES_ROLLBACK_ENV}) are kept; "
        "`deepfellow server database migrate` (from 0.43 also `deepfellow server update`) migrates again from the "
        "current MongoDB data, after asking to delete "
        "what PostgreSQL holds (or pass --wipe-postgres). `deepfellow server uninstall` doesn't remove that volume "
        "(`prune` does); remove it with `docker volume rm` once its data is no longer needed."
    )
    start_server(directory)


@app.command()
def rollback(
    directory: Path = directory_option(exists=True),
    discard_postgres_writes: bool = typer.Option(
        False,
        "--discard-postgres-writes",
        help="Don't ask: roll back even though anything written to PostgreSQL since the migration is lost.",
    ),
) -> None:
    """Switch DeepFellow Server back from PostgreSQL to the MongoDB and the version it was migrated from."""
    check_server_directory(directory)
    assert_docker()
    rollback_database(directory, discard_postgres_writes=discard_postgres_writes)
