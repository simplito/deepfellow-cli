# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Server database check typer command: whether a MongoDB install is ready to move to PostgreSQL."""

from dataclasses import dataclass
from pathlib import Path

import typer

from deepfellow.common.defaults import DB_BACKEND_MONGO, DF_SERVER_SNAPSHOT_DIRECTORY
from deepfellow.common.disk import format_size
from deepfellow.common.docker import get_docker_network
from deepfellow.common.echo import echo
from deepfellow.common.install import assert_docker
from deepfellow.server.database.migrate import (
    UNMAPPABLE_ADVICE,
    not_enough_space_message,
    snapshot_space,
)
from deepfellow.server.utils.mongo_migration import is_legacy_mongo_install
from deepfellow.server.utils.options import directory_option
from deepfellow.server.utils.postgres_migration import (
    EXIT_REFUSED,
    ImageSupport,
    MigrationError,
    MigrationStepError,
    disposable_postgres,
    get_db_backend,
    image_support,
    rehearse_migration,
)
from deepfellow.server.utils.validation import check_server_directory

app = typer.Typer()

STEPS = 3


@dataclass(frozen=True)
class CheckResult:
    """One line of the summary: what was checked, whether it passed, and the details."""

    name: str
    ok: bool
    detail: str


def _check_install(directory: Path) -> CheckResult:
    """Whether the install's MongoDB account and server image allow the migration. Changes nothing."""
    name = "Install and server image"
    if is_legacy_mongo_install(directory):
        return CheckResult(
            name,
            ok=False,
            detail="MongoDB still uses its root account; run `deepfellow server update` first, which switches it.",
        )
    try:
        support = image_support(directory)
    except MigrationError as exc:
        return CheckResult(name, ok=False, detail=str(exc))
    if support is ImageSupport.NONE:
        return CheckResult(
            name,
            ok=False,
            detail="the installed server image can't migrate to PostgreSQL; run `deepfellow server update` first.",
        )
    return CheckResult(name, ok=True, detail="the installed server image can migrate to PostgreSQL")


def _check_space(directory: Path, snapshot_dir: Path) -> CheckResult:
    """Whether the snapshot fits, by the rule `server update` and `server database migrate` apply. Changes nothing."""
    name = "Free disk space for the snapshot"
    try:
        space = snapshot_space(directory, snapshot_dir)
    except MigrationError as exc:
        return CheckResult(name, ok=False, detail=str(exc))
    detail = (
        f"MongoDB data {format_size(space.data_size)}; {format_size(space.free)} free in {snapshot_dir.as_posix()}, "
        f"the snapshot and its check need {format_size(space.needed)}"
    )
    if space.missing:
        return CheckResult(name, ok=False, detail=f"{detail}. {not_enough_space_message(snapshot_dir, space.missing)}")
    return CheckResult(name, ok=True, detail=detail)


def _check_dry_run(directory: Path, skip_unmappable: bool, image_ok: bool) -> CheckResult:
    """Run the migration's dry run against a temporary PostgreSQL. Changes nothing of the install.

    The dry run needs a PostgreSQL to build its temporary schema in, which an install on MongoDB
    doesn't have yet; a temporary, unpublished one is started on the install's network and removed
    afterwards with its data. An external PostgreSQL to migrate to isn't checked here: `server database
    migrate` checks it before stopping the server.
    """
    name = "Dry run (in a temporary PostgreSQL)"
    if not image_ok:
        return CheckResult(name, ok=False, detail="not run: it needs an install and server image that can migrate")
    try:
        with disposable_postgres(get_docker_network(directory)) as postgres_env:
            rehearse_migration(directory, skip_unmappable, postgres_env=postgres_env)
    except MigrationStepError as exc:
        detail = str(exc)
        if exc.returncode == EXIT_REFUSED and not skip_unmappable:
            detail += f" {UNMAPPABLE_ADVICE}"
        return CheckResult(name, ok=False, detail=detail)
    except MigrationError as exc:
        return CheckResult(name, ok=False, detail=str(exc))
    return CheckResult(name, ok=True, detail="the data maps to PostgreSQL and the copy verified")


def check_database(directory: Path, snapshot_dir: Path, skip_unmappable: bool = False) -> list[CheckResult]:
    """Check whether a MongoDB install is ready to move to PostgreSQL, printing a summary. Changes nothing.

    Runs every check, also after a failed one, so the summary lists every problem at once. A local
    MongoDB that isn't running is started, since the checks read it.

    Args:
        directory: The server install directory.
        snapshot_dir: Where the migration would take the snapshot.
        skip_unmappable: Pass `--skip-unmappable` to the dry run.

    Returns:
        The results, in order; empty when the install isn't on MongoDB.
    """
    backend = get_db_backend(directory)
    if backend != DB_BACKEND_MONGO:
        echo.info(f"DeepFellow Server already uses {backend}; there is nothing to migrate.")
        return []

    echo.info("Checking whether DeepFellow Server's data can move from MongoDB to PostgreSQL. Nothing is changed.")
    echo.info(f"[1/{STEPS}] Install and server image")
    install = _check_install(directory)
    echo.info(f"[2/{STEPS}] Free disk space for the snapshot")
    space = _check_space(directory, snapshot_dir)
    echo.info(f"[3/{STEPS}] Dry run of the migration, in a temporary PostgreSQL")
    dry_run = _check_dry_run(directory, skip_unmappable, install.ok)
    results = [install, space, dry_run]

    echo.info("Summary:\n" + "\n".join(f"  {'OK' if r.ok else 'PROBLEM':<7} {r.name}: {r.detail}" for r in results))
    problems = sum(not result.ok for result in results)
    if problems:
        echo.error(f"Not ready to migrate: {problems} problem{'s' if problems > 1 else ''} found (see above).")
    else:
        echo.success("Ready to migrate: run `deepfellow server database migrate`.")
    return results


@app.command()
def check(
    directory: Path = directory_option(exists=True),
    snapshot_dir: Path = typer.Option(
        DF_SERVER_SNAPSHOT_DIRECTORY, help="Directory the migration would take the MongoDB snapshot in."
    ),
    skip_unmappable: bool = typer.Option(
        False,
        "--skip-unmappable",
        help="Pass the dry run even if some documents can't be mapped to PostgreSQL (as the migration would).",
    ),
) -> None:
    """Check whether DeepFellow Server's data is ready to move from MongoDB to PostgreSQL. Changes nothing.

    Checks the install and its server image, the free disk space for the snapshot, and runs the
    migration's dry run in a temporary PostgreSQL. Exits non-zero when it finds a problem.
    """
    check_server_directory(directory)
    assert_docker()
    results = check_database(directory, snapshot_dir.expanduser().absolute(), skip_unmappable)
    if any(not result.ok for result in results):
        raise typer.Exit(1)
