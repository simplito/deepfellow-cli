# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Server database migrate typer command, and the migration steps `server update` runs too."""

import shutil
import signal
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import FrameType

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
from deepfellow.common.docker import load_compose_file
from deepfellow.common.echo import echo
from deepfellow.common.exceptions import DockerNetworkError, reraise_if_debug
from deepfellow.common.install import assert_docker
from deepfellow.common.state import state
from deepfellow.common.system import run
from deepfellow.server.utils.docker import start_server
from deepfellow.server.utils.mongo_migration import is_legacy_mongo_install
from deepfellow.server.utils.options import directory_option
from deepfellow.server.utils.postgres_migration import (
    EXIT_REFUSED,
    EXTERNAL_POSTGRES_SETUP,
    MONGO_ROLLBACK_ENV,
    MigrationError,
    MigrationStepError,
    add_postgres,
    assert_image_supports_migration,
    check_external_postgres,
    discard_snapshot,
    forget_image_pin,
    get_db_backend,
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
from deepfellow.server.utils.validation import check_server_directory

app = typer.Typer()

DRIFT_ADVICE = (
    "If the cutover refused because MongoDB changed since the snapshot, something still wrote to it - make sure "
    "nothing else uses this MongoDB and run the migration again (or pass --allow-drift to accept those changes "
    "being left out)."
)
UNMAPPABLE_ADVICE = (
    "If the dry run found documents or collections it can't map to PostgreSQL (the UNMAPPABLE and UNMAPPED lines "
    "above), fix them in MongoDB and run the migration again, or pass --skip-unmappable to leave them out."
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
_SIZE_UNITS = ("B", "KiB", "MiB", "GiB", "TiB")


@dataclass
class MigrationOptions:
    """How to migrate: the options of `server database migrate`, some of which `server update` passes too."""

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


def format_size(size: int) -> str:
    """Return `size` bytes in a human-readable unit, e.g. `1.5 GiB`."""
    value = float(size)
    index = 0
    while value >= 1024 and index < len(_SIZE_UNITS) - 1:
        value /= 1024
        index += 1
    return f"{size} B" if index == 0 else f"{value:.1f} {_SIZE_UNITS[index]}"


def _free_space(directory: Path) -> int:
    """Return the free disk space where `directory` is, or would be created, in bytes."""
    existing = directory
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    return shutil.disk_usage(existing).free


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
    return SnapshotSpace(data_size=mongo_data_size(directory), free=_free_space(snapshot_dir))


def not_enough_space_message(snapshot_dir: Path, missing: int) -> str:
    """Return the refusal of a snapshot that doesn't fit, `missing` bytes short."""
    return (
        f"Not enough free disk space in {snapshot_dir.as_posix()} for the MongoDB snapshot: {missing} bytes "
        f"({format_size(missing)}) missing. Free some space, or choose another --snapshot-dir, then try again."
    )


def preflight(directory: Path, snapshot_dir: Path, previous_image: str = "") -> None:
    """Print what the migration needs and does; refuse it when the snapshot doesn't fit. Changes nothing.

    Args:
        directory: The server install directory, on MongoDB.
        snapshot_dir: Where the snapshot is taken.
        previous_image: The image the install runs now, when the migration also moves it to a new one.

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
    echo.info(
        "Moving DeepFellow Server's data from MongoDB to PostgreSQL:\n"
        f"  MongoDB data: {format_size(space.data_size)}\n"
        f"  Free disk space in {snapshot_dir.as_posix()}: {format_size(space.free)} "
        f"(the snapshot and its check need {format_size(space.needed)})\n"
        "  DeepFellow Server and Nightshift are stopped for the whole migration.\n"
        f"  {kept} for a rollback (`deepfellow server database rollback`).{recovery}"
    )
    if space.missing:
        raise MigrationError(not_enough_space_message(snapshot_dir, space.missing))


def _check_can_migrate(directory: Path) -> bool:
    """Refuse an install that isn't on MongoDB or whose image can't run the migration. Changes nothing.

    Returns:
        Whether the image needs `prepare-source` before the snapshot.

    Raises:
        MigrationError: With the reason.
    """
    backend = get_db_backend(directory)
    if backend != DB_BACKEND_MONGO:
        raise MigrationError(f"DeepFellow Server already uses {backend}; there is nothing to migrate.")
    if is_legacy_mongo_install(directory):
        raise MigrationError(
            "MongoDB still uses its root account for DeepFellow Server. Run `deepfellow server update` first, "
            "which switches it, then try again."
        )
    return assert_image_supports_migration(directory)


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


class _Migration:
    """The steps of one migration, and taking back what they did when one fails."""

    def __init__(
        self,
        directory: Path,
        options: MigrationOptions,
        *,
        prepare: bool,
        new_image: str,
        pull: bool,
        finish: Callable[[Path], None],
    ) -> None:
        self.directory = directory
        self.options = options
        self.prepare = prepare
        self.new_image = new_image
        self.pull = pull
        self.finish = finish
        self.previous_image = pre_migration_image(directory)
        self.image_pinned = False
        self.added_local_postgres = False
        self.server_stopped = False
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
        if self.prepare:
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
            with _interrupt_on_termination():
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
        """Put the install back on MongoDB (and its previous image) after a failed step, and start it again."""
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
        """Take back PostgreSQL and the new image pin, leaving the install on MongoDB as it was.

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
    prepare: bool,
    new_image: str = "",
    pull: bool = True,
    finish: Callable[[Path], None] | None = None,
) -> None:
    """Move a MongoDB install to PostgreSQL, step by step: snapshot, dry run, cutover, then PostgreSQL only.

    Each step is printed as `[n/N] ...`. Stops at the first failed step with the install back on
    MongoDB (and its previous image), as it was, and started again. The backend is switched only
    after the cutover succeeded. Asks nothing: the caller already checked and confirmed.

    Args:
        directory: The server install directory.
        options: How to migrate.
        prepare: Run `prepare-source` before the snapshot (a PostgreSQL-only image).
        new_image: Pin this image first (`server update`); a failure pins the previous one again.
        pull: Pull `new_image` for the install's services after pinning it (not for a local image).
        finish: Starts the install once it is on PostgreSQL; `start_server()` by default.

    Raises:
        typer.Exit: If a step fails or is interrupted.
        typer.BadParameter: If a PostgreSQL option is refused.
    """
    _Migration(directory, options, prepare=prepare, new_image=new_image, pull=pull, finish=finish or start_server).run()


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
) -> None:
    """Move a MongoDB install to PostgreSQL on its installed image (`server database migrate`).

    Checks the install and its image, prints the pre-flight summary and asks, then runs the steps
    (see `run_migration()`).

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

    Raises:
        typer.Exit: If the install can't be migrated, the operator declines, or a step fails.
    """
    try:
        prepare = _check_can_migrate(directory)
        preflight(directory, snapshot_dir)
    except MigrationError as exc:
        echo.error(str(exc))
        reraise_if_debug(exc)

    _confirm_migration()
    local_postgres = choose_postgres(directory, postgres_url)
    wipe_asked = not wipe_postgres
    wipe_postgres = confirm_wipe_postgres(
        directory, wipe_postgres, postgres_url, postgres_database_name, local_postgres
    )
    options = MigrationOptions(
        allow_drift=allow_drift,
        skip_unmappable=skip_unmappable,
        snapshot_dir=snapshot_dir,
        postgres_url=postgres_url,
        postgres_port=postgres_port,
        postgres_database_name=postgres_database_name,
        postgres_username=postgres_username,
        postgres_password=postgres_password,
        local_postgres=local_postgres,
        wipe_postgres=wipe_postgres,
        wipe_asked=wipe_asked and wipe_postgres,
    )
    run_migration(directory, options, prepare=prepare)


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
        DF_POSTGRES_URL,
        help="host:port of an external PostgreSQL to migrate to. Default: asks whether to add a local one.",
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
    """Move DeepFellow Server's data from MongoDB to PostgreSQL, or retry a move `server update` started."""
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
