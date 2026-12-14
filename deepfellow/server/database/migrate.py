# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""The migration of a MongoDB install to PostgreSQL, run by `server update` (through the 0.43 waypoint)."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import typer

from deepfellow.common.config import save_env_file
from deepfellow.common.defaults import (
    DB_BACKEND_MONGO,
    DB_BACKEND_POSTGRES,
    DF_POSTGRES_DB,
    DF_POSTGRES_PORT,
    DF_POSTGRES_URL,
    DF_SERVER_SNAPSHOT_DIRECTORY,
    DOCKER_COMPOSE_CONFIG_FILENAME,
)
from deepfellow.common.disk import format_size, free_space
from deepfellow.common.docker import load_compose_file
from deepfellow.common.echo import echo
from deepfellow.common.exceptions import DockerNetworkError, reraise_if_debug
from deepfellow.common.registry import version_label
from deepfellow.common.state import state
from deepfellow.common.system import interrupt_on_termination, run
from deepfellow.server.utils.docker import start_server
from deepfellow.server.utils.postgres_migration import (
    EXIT_REFUSED,
    EXTERNAL_POSTGRES_SETUP,
    MONGO_ROLLBACK_ENV,
    MigrationError,
    MigrationStepError,
    add_postgres,
    check_external_postgres,
    discard_snapshot,
    forget_image_pin,
    installed_postgres_target,
    local_database_services,
    mark_postgres_written,
    mongo_data_size,
    mongo_rollback_image,
    postgres_may_hold_data,
    pre_migration_image,
    prepare_source,
    previous_postgres_is_external,
    record_image_pin,
    rehearse_migration,
    remove_postgres,
    remove_service_container,
    resolve_postgres_target,
    run_cutover,
    snapshot_report,
    start_services,
    stop_server_services,
    switch_to_postgres_only,
    take_snapshot,
)

DRIFT_ADVICE = (
    "If the cutover refused because MongoDB changed since the snapshot, something still wrote to it - make sure "
    "nothing else uses this MongoDB and run `deepfellow server update` again (or pass --allow-drift to accept "
    "those changes being left out)."
)
UNMAPPABLE_ADVICE = (
    "If the dry run found documents or collections it can't map to PostgreSQL (the UNMAPPABLE and UNMAPPED lines "
    "above), fix them in MongoDB and run `deepfellow server update` again, or pass --skip-unmappable to leave them out."
)
# Only given without --wipe-postgres, so when no earlier migration of this install wrote to this PostgreSQL
# database (`postgres_may_hold_data()` turns --wipe-postgres on): the rows are someone else's data.
NOT_EMPTY_ADVICE = (
    "If the cutover refused because PostgreSQL already holds rows, they aren't from a migration of this install - "
    "migrate to an empty database (e.g. another --postgres-database-name). --wipe-postgres would delete those rows; "
    "use it only if they are no longer needed."
)
# The snapshot and its check in a temporary MongoDB each take about the size of the data.
SNAPSHOT_SPACE_FACTOR = 2


@dataclass
class MigrationOptions:
    """How to migrate: the migration options of `server update`."""

    allow_drift: bool = False
    skip_unmappable: bool = False
    snapshot_dir: Path = DF_SERVER_SNAPSHOT_DIRECTORY
    postgres_url: str = DF_POSTGRES_URL
    postgres_port: int = DF_POSTGRES_PORT
    postgres_database_name: str = DF_POSTGRES_DB
    postgres_username: str = ""
    postgres_password: str = ""
    # Whether to add a local PostgreSQL (False: an external one); `None` follows the URL and the earlier attempt.
    local_postgres: bool | None = None
    wipe_postgres: bool = False
    # The operator agreed to the wipe at the prompt, for the database an earlier cutover wrote to (not --wipe-postgres):
    # if PostgreSQL turns out to be another database (an external one's prompt), nothing is wiped.
    wipe_asked: bool = False


@dataclass(frozen=True)
class SnapshotSpace:
    """The MongoDB data size, and the free disk space where the snapshot goes, in bytes."""

    data_size: int
    free: int

    @property
    def needed(self) -> int:
        """What the snapshot and its check need."""
        return SNAPSHOT_SPACE_FACTOR * self.data_size

    @property
    def missing(self) -> int:
        """What the free space lacks, 0 when the snapshot fits."""
        return max(self.needed - self.free, 0)


def snapshot_space(directory: Path, snapshot_dir: Path) -> SnapshotSpace:
    """Find out the MongoDB data size and the free disk space in `snapshot_dir`. Changes nothing.

    Raises:
        MigrationError: If the MongoDB data size can't be found out.
    """
    return SnapshotSpace(data_size=mongo_data_size(directory), free=free_space(snapshot_dir))


def not_enough_space_message(snapshot_dir: Path, missing: int) -> str:
    """Return the refusal of a snapshot that doesn't fit, `missing` bytes short."""
    return (
        f"Not enough free disk space in {snapshot_dir.as_posix()} for the MongoDB snapshot: {missing} bytes "
        f"({format_size(missing)}) missing. Free some space, or choose another --snapshot-dir, then try again."
    )


def preflight(directory: Path, snapshot_dir: Path, previous_image: str = "", update_path: Sequence[str] = ()) -> None:
    """Print what the migration needs and does; refuse it when the snapshot doesn't fit. Changes nothing.

    Args:
        directory: The server install directory, on MongoDB.
        snapshot_dir: Where the snapshot is taken.
        previous_image: The image the install runs now, when the migration also moves it to a new one.
        update_path: The images an update goes through, from the one the install runs on MongoDB to the
            target, when it takes more than one step; printed first.

    Raises:
        MigrationError: If the MongoDB data size can't be found out, or the free space is below
            what the snapshot and its check need (`SNAPSHOT_SPACE_FACTOR` times the data).
    """
    space = snapshot_space(directory, snapshot_dir)
    rollback_image = mongo_rollback_image(previous_image)
    if not previous_image:
        kept = "The MongoDB data is kept"
    elif rollback_image == previous_image:
        kept = f"The previous version ({previous_image}) and the MongoDB data are kept"
    else:
        kept = (
            f"The previous version ({previous_image}) misreads the MongoDB data once the migration prepares it, "
            f"so {rollback_image}, the last version that runs on MongoDB, and the MongoDB data are kept"
        )
    # Shown before the long migration: a hard stop (power loss, kill -9) skips taking back the new image pin.
    recovery = (
        "\n  If the migration is cut off before it can undo its steps (power loss, kill -9), DeepFellow Server "
        "won't start until `deepfellow server update` runs again; to go back without migrating instead, set "
        f"DF_SERVER_IMAGE={rollback_image} in {(directory / '.env').as_posix()} while it has DF_DB_BACKEND=mongo."
        if previous_image
        else ""
    )
    path = f"Update path: {' → '.join(version_label(image) for image in update_path)}\n" if update_path else ""
    echo.info(
        f"{path}Moving DeepFellow Server's data from MongoDB to PostgreSQL:\n"
        f"  MongoDB data: {format_size(space.data_size)}\n"
        f"  Free disk space in {snapshot_dir.as_posix()}: {format_size(space.free)} "
        f"(the snapshot and its check need {format_size(space.needed)})\n"
        "  DeepFellow Server and Nightshift are stopped for the whole migration.\n"
        f"  {kept} for a rollback (`deepfellow server database rollback`).{recovery}"
    )
    if space.missing:
        raise MigrationError(not_enough_space_message(snapshot_dir, space.missing))


def confirm_wipe_postgres(
    directory: Path,
    wipe_postgres: bool,
    postgres_url: str = DF_POSTGRES_URL,
    postgres_database_name: str = DF_POSTGRES_DB,
    local: bool | None = None,
) -> bool:
    """Ask before a migration that would delete what PostgreSQL holds from an earlier attempt.

    Only asked when an earlier cutover wrote to this PostgreSQL database (rolled back, or failed partway):
    the cutover refuses a PostgreSQL that holds rows, and those rows may be the only copy of writes
    made to PostgreSQL before a rollback, so the global --yes doesn't answer it. The rows of another
    database are someone else's data, so they are never offered for deletion.

    Returns:
        Whether the cutover may delete what PostgreSQL holds.

    Raises:
        typer.Exit: If the operator declines (exit code 1 when non-interactive, so scripts see it; 0 when a
            person declined).
    """
    if wipe_postgres or not postgres_may_hold_data(
        directory, *resolve_postgres_target(directory, postgres_url, postgres_database_name, local)
    ):
        return wipe_postgres
    echo.warning(
        "PostgreSQL may still hold data from an earlier migration. "
        "The migration deletes it before copying MongoDB again - including anything written to PostgreSQL "
        "before a rollback."
    )
    if echo.confirm("Delete the data PostgreSQL holds and migrate again?", default=False, ignore_yes=True):
        return True
    echo.info("Migration cancelled; nothing was changed. Pass --wipe-postgres to migrate unattended.")
    raise typer.Exit(1 if state.non_interactive else 0)


def choose_postgres(directory: Path, postgres_url: str) -> bool:
    """Ask whether to migrate to a local PostgreSQL or an external one, unless `postgres_url` names it. Changes nothing.

    Offers the kind the earlier attempt used, local without one. The global --yes doesn't answer:
    a non-interactive run gets that offer.

    Returns:
        Whether to add a local PostgreSQL.
    """
    if postgres_url != DF_POSTGRES_URL:
        local = False
    else:
        local = echo.confirm(
            "Add a local PostgreSQL for DeepFellow Server? (No: use an existing external one)",
            default=not previous_postgres_is_external(directory),
            ignore_yes=True,
        )
    if not local:
        echo.info(EXTERNAL_POSTGRES_SETUP)
    return local


def _report_failed_step(exc: BaseException, options: MigrationOptions) -> None:
    """Print why a migration step failed and, for a refused dry run or cutover, the likely ways forward."""
    if isinstance(exc, MigrationError | OSError | DockerNetworkError):
        echo.error(str(exc))
    if not isinstance(exc, MigrationStepError) or exc.returncode != EXIT_REFUSED:
        return
    advices = {
        "dry run": ((UNMAPPABLE_ADVICE, not options.skip_unmappable),),
        "cutover": ((DRIFT_ADVICE, not options.allow_drift), (NOT_EMPTY_ADVICE, not options.wipe_postgres)),
    }
    for advice, applies in advices.get(exc.step, ()):
        if applies:
            echo.info(advice)


class _Migration:
    """The steps of one migration, and taking back what they did when one fails."""

    def __init__(
        self,
        directory: Path,
        options: MigrationOptions,
        *,
        new_image: str,
        pull: bool,
        finish: Callable[[Path], None],
        server_stopped: bool = False,
    ) -> None:
        self.directory = directory
        self.options = options
        self.new_image = new_image
        self.pull = pull
        self.finish = finish
        self.previous_image = pre_migration_image(directory)
        self.image_pinned = False
        self.added_local_postgres = False
        self.server_stopped = server_stopped
        self.source_prepared = False
        self.cutover_started = False
        self.archive: Path | None = None
        self.target: tuple[str, str] | None = None

    @property
    def report(self) -> Path | None:
        """The report of the dry run and the cutover, next to the snapshot, once there is one."""
        return snapshot_report(self.archive) if self.archive is not None else None

    def steps(self) -> list[tuple[str, Callable[[], None]]]:
        """Return the steps a failure takes back, in order, with their titles."""
        steps: list[tuple[str, Callable[[], None]]] = []
        if self.new_image:
            steps.append((f"Pulling and pinning the new image {self.new_image}", self._pin_new_image))
        steps += [
            ("Adding PostgreSQL", self._add_postgres),
            ("Stopping DeepFellow Server and Nightshift", self._stop_server),
            ("Starting the databases", self._start_databases),
        ]
        steps.append(("Applying the pending MongoDB migrations (prepare-source)", self._prepare_source))
        steps += [
            ("Taking a MongoDB snapshot and checking it", self._take_snapshot),
            ("Rehearsing the migration (dry run)", self._rehearse),
            ("Copying the data to PostgreSQL (cutover)", self._cutover),
            ("Switching the install to PostgreSQL only", self._switch),
        ]
        return steps

    def _pin_new_image(self) -> None:
        # Kept until the previous image is pinned again or recorded for a rollback, so a hard stop doesn't lose it.
        record_image_pin(self.directory, self.previous_image, self.new_image)
        self.image_pinned = True  # Set first: a failed write may still have changed `.env`.
        save_env_file(self.directory / ".env", {"DF_SERVER_IMAGE": self.new_image}, quiet=True)
        if self.pull:
            installed = load_compose_file(self.directory / DOCKER_COMPOSE_CONFIG_FILENAME).get("services", {})
            services = [name for name in ("server", "nightshift") if name in installed]
            run(["docker", "compose", "pull", *services], cwd=self.directory, raises=MigrationError)

    def _add_postgres(self) -> None:
        options = self.options
        add_postgres(
            self.directory,
            options.postgres_url,
            options.postgres_port,
            options.postgres_database_name,
            options.postgres_username,
            options.postgres_password,
            options.local_postgres,
        )
        self.added_local_postgres = DB_BACKEND_POSTGRES in local_database_services(self.directory)
        if not self.added_local_postgres:
            check_external_postgres(self.directory)
        self.target = installed_postgres_target(self.directory)
        if options.wipe_asked and not postgres_may_hold_data(self.directory, *self.target):
            # The external PostgreSQL's prompt was given another database than the one agreed to wipe.
            self.options = replace(options, wipe_postgres=False, wipe_asked=False)

    def _stop_server(self) -> None:
        self.server_stopped = True  # Set first: a failed stop may still have stopped some of the services.
        stop_server_services(self.directory)

    def _start_databases(self) -> None:
        start_services(self.directory, local_database_services(self.directory))

    def _prepare_source(self) -> None:
        self.source_prepared = True  # Set first: a failed run may have applied some of the migrations.
        prepare_source(self.directory)

    def _take_snapshot(self) -> None:
        self.archive = take_snapshot(self.directory, self.options.snapshot_dir)

    def _rehearse(self) -> None:
        rehearse_migration(self.directory, self.options.skip_unmappable, self.report)

    def _cutover(self) -> None:
        archive = self._snapshot()
        self.cutover_started = True
        mark_postgres_written(self.directory, *(self.target or installed_postgres_target(self.directory)))
        options = self.options
        run_cutover(
            self.directory, archive, options.allow_drift, options.skip_unmappable, options.wipe_postgres, self.report
        )

    def _switch(self) -> None:
        # While `mongo` is still a service of the install, so Compose knows it.
        if DB_BACKEND_MONGO in local_database_services(self.directory):
            remove_service_container(self.directory, DB_BACKEND_MONGO)
        switch_to_postgres_only(self.directory, mongo_rollback_image(self.previous_image), self._snapshot())

    def _snapshot(self) -> Path:
        if self.archive is None:
            raise MigrationError("No MongoDB snapshot was taken.")
        return self.archive

    def run(self) -> None:
        """Run every step, then `finish`; on a failure take back what the steps did and exit.

        Raises:
            typer.Exit: If a step fails, or is interrupted (130).
            typer.BadParameter: If a PostgreSQL option is refused while adding it.
        """
        steps = self.steps()
        total = len(steps) + 1
        try:
            with interrupt_on_termination():
                for number, (title, action) in enumerate(steps, start=1):
                    echo.info(f"[{number}/{total}] {title}")
                    action()
                archive = self._snapshot()
        except (MigrationError, OSError, DockerNetworkError, KeyboardInterrupt, typer.Exit, typer.BadParameter) as exc:
            self._take_back(exc)
            if isinstance(exc, typer.Exit | typer.BadParameter):
                raise
            if isinstance(exc, KeyboardInterrupt):
                raise typer.Exit(130) from exc
            reraise_if_debug(exc)
        except Exception as exc:
            # Unexpected, but the install must not be left on the new image and both databases: shown as it is.
            self._take_back(exc)
            raise

        rollback = " and to the previous version" if self.new_image else ""
        echo.success("DeepFellow Server's data is now in PostgreSQL.")
        echo.info(
            f"MongoDB snapshot: {archive.as_posix()} (kept, also after `deepfellow server uninstall`).\n"
            f"Report of the dry run and the cutover: {snapshot_report(archive).as_posix()}\n"
            f"The MongoDB data volume and its settings ({MONGO_ROLLBACK_ENV}) are kept: "
            f"`deepfellow server database rollback` goes back to MongoDB{rollback}. Once that is no longer needed, "
            "`deepfellow server database cleanup` removes them."
        )
        echo.info(f"[{total}/{total}] Starting DeepFellow Server" + (" on the new image" if self.new_image else ""))
        self.finish(self.directory)

    def _take_back(self, exc: BaseException) -> None:
        """Put the install back on MongoDB after a failed step, and start it again (see `_restore_mongo_install()`)."""
        _report_failed_step(exc, self.options)
        report = self.report
        if self.archive is not None:
            discard_snapshot(self.archive)
        restored = self._restore_mongo_install()
        if report is not None and report.is_file():
            self._keep_or_discard_report(report)
        if not restored:
            return
        if self.source_prepared:
            echo.warning(
                "DeepFellow Server still uses MongoDB. Nothing on MongoDB was changed except the pending MongoDB "
                "migrations `prepare-source` applied."
            )
        else:
            echo.warning("DeepFellow Server still uses MongoDB; its data is unchanged.")
        if self.server_stopped:
            try:
                start_server(self.directory)
            except (DockerNetworkError, typer.Exit) as start_exc:
                echo.error("Unable to start DeepFellow Server - start it with `deepfellow server start`.")
                echo.debug(str(start_exc))

    def _keep_or_discard_report(self, report: Path) -> None:
        """Delete the report of a failed attempt with its snapshot, unless it holds cutover output worth reading."""
        if not self.cutover_started:
            try:
                report.unlink()
            except OSError as exc:
                echo.warning(f"Unable to delete {report.as_posix()} from the failed migration - delete it by hand.")
                echo.debug(str(exc))
            return
        snapshot_dir = self.options.snapshot_dir
        option = "" if snapshot_dir == DF_SERVER_SNAPSHOT_DIRECTORY else f" --snapshot-dir {snapshot_dir.as_posix()}"
        echo.info(
            f"Report of the dry run and the cutover: {report.as_posix()} - "
            f"`deepfellow server database cleanup{option}` removes it once it is no longer needed."
        )

    def _restore_mongo_install(self) -> bool:
        """Take back PostgreSQL and the new image pin, leaving the install on MongoDB.

        It runs its previous image again, or `mongo_rollback_image()` of it once `prepare-source` ran.

        If the install files can't be restored, the operator is told how to finish by hand and the
        server is left stopped: its `compose.yaml` and `.env` may not agree on a backend.

        Returns:
            Whether the install files were restored.
        """
        if self.added_local_postgres:
            remove_service_container(self.directory, DB_BACKEND_POSTGRES)
        previous_image = mongo_rollback_image(self.previous_image) if self.source_prepared else self.previous_image
        try:
            if self.image_pinned:
                save_env_file(self.directory / ".env", {"DF_SERVER_IMAGE": previous_image}, quiet=True)
                forget_image_pin(self.directory)
            remove_postgres(self.directory)
        except OSError as exc:
            echo.error(f"The install couldn't be switched back to MongoDB only: {exc}")
            image = f"set DF_SERVER_IMAGE={previous_image} and " if self.image_pinned else ""
            echo.info(
                "MongoDB's data is unchanged. Fix the cause, then remove the `postgres` service and the DF_POSTGRES_* "
                f"variables from {(self.directory / 'compose.yaml').as_posix()}, {image}set DF_DB_BACKEND=mongo in "
                f"{(self.directory / '.env').as_posix()} and start DeepFellow Server with `deepfellow server start`."
            )
            return False
        return True


def run_migration(
    directory: Path,
    options: MigrationOptions,
    *,
    new_image: str = "",
    pull: bool = True,
    finish: Callable[[Path], None] | None = None,
    server_stopped: bool = False,
) -> None:
    """Move a MongoDB install to PostgreSQL, step by step: prepare-source, snapshot, dry run, cutover, PostgreSQL only.

    Each step is printed as `[n/N] ...`. Stops at the first failed step with the install back on
    MongoDB and started again: on its previous image, or on 0.42 once `prepare-source` changed the
    data of an older one (see `mongo_rollback_image()`). The backend is switched only
    after the cutover succeeded. Asks nothing: the caller already checked and confirmed.

    Args:
        directory: The server install directory.
        options: How to migrate.
        new_image: Pin this image first (`server update`); a failure pins the previous one again (0.42 for an
            older one once `prepare-source` ran).
        pull: Pull `new_image` for the install's services after pinning it (not for a local image).
        finish: Starts the install once it is on PostgreSQL; `start_server()` by default.
        server_stopped: Whether the caller stopped the running server already, so a failure before the migration
            stops it starts it again too.

    Raises:
        typer.Exit: If a step fails or is interrupted.
        typer.BadParameter: If a PostgreSQL option is refused.
    """
    _Migration(
        directory,
        options,
        new_image=new_image,
        pull=pull,
        finish=finish or start_server,
        server_stopped=server_stopped,
    ).run()
