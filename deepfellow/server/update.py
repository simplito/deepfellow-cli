# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Start infra typer command."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated

import typer

from deepfellow.common.config import read_env_file_to_dict
from deepfellow.common.defaults import (
    DB_BACKEND_POSTGRES,
    DF_POSTGRES_DB,
    DF_POSTGRES_PORT,
    DF_POSTGRES_URL,
    DF_SERVER_IMAGE_HUB,
    DF_SERVER_SNAPSHOT_DIRECTORY,
    DOCKER_COMPOSE_CONFIG_FILENAME,
    MIN_SERVER_FOR_BUNDLED_SERVICES,
)
from deepfellow.common.docker import (
    DockerError,
    get_running_service_image,
    load_compose_file,
    refresh_ca_trust_bundle,
    save_compose_file,
)
from deepfellow.common.echo import echo
from deepfellow.common.env import env_set
from deepfellow.common.exceptions import reraise_if_debug
from deepfellow.common.install import assert_docker
from deepfellow.common.registry import (
    assert_cli_compatible,
    assert_not_downgrade,
    compare_versions,
    get_newest_image_tag,
    parse_image,
    parse_version,
    require_local_image_tag,
    warn_version_check_skipped,
)
from deepfellow.common.state import state
from deepfellow.common.system import run
from deepfellow.server.database.migrate import (
    MigrationOptions,
    choose_postgres,
    confirm_wipe_postgres,
    preflight,
    run_migration,
    snapshot_space,
)
from deepfellow.server.utils.configure import NightshiftConfig
from deepfellow.server.utils.docker import (
    has_nightshift_service,
    reconcile_nightshift_running_state,
    refuse_while_service_upgrade_unfinished,
    service_running_or_exit,
    start_server,
    stop_server,
)
from deepfellow.server.utils.mongo_migration import is_legacy_mongo_install, migrate_mongo_to_app_user
from deepfellow.server.utils.nightshift_migration import (
    add_nightshift_to_install,
    resolve_nightshift_addition,
    warn_nightshift_declined,
)
from deepfellow.server.utils.options import directory_option
from deepfellow.server.utils.port_migration import migrate_port_bindings
from deepfellow.server.utils.postgres_migration import (
    ImageSupport,
    MigrationError,
    add_postgres_tls_envs,
    get_db_backend,
    image_support,
    pre_migration_image,
    record_legacy_db_backend,
)
from deepfellow.server.utils.service_upgrade import (
    BUNDLED_SERVICES,
    ServiceUpgradeError,
    UpgradePlan,
    check_space,
    describe_upgrade,
    image_present,
    plan_service_upgrade,
    unfinished_upgrade,
    upgrade_services,
)
from deepfellow.server.utils.validation import check_server_directory

app = typer.Typer()

OPTIONAL_MIGRATION_NOTICE = (
    "DeepFellow Server on MongoDB is deprecated. From 0.43 it runs on PostgreSQL only, and `deepfellow server update` "
    "moves the data then. This version can move it now, right after the update (optional); "
    "`deepfellow server database check` tells whether the data is ready."
)
# Exit code of a run stopped by Ctrl-C or a termination signal, as a shell reports it.
INTERRUPTED_EXIT_CODE = 130


@dataclass(frozen=True)
class ServiceUpgradeDecision:
    """Whether `server update` upgrades the bundled services.

    Attributes:
        plan: The upgrade to run, `None` when there is none.
        skipped: Whether an upgrade was left out (skipped, declined, or the server too old for it), for the messages.
    """

    plan: UpgradePlan | None = None
    skipped: bool = False


def _resolve_image(
    image: str | None, tag: str | None, current: str = "", local_image: bool = False, skip_version_check: bool = False
) -> str:
    """Return the final image reference to use for update, exiting if this CLI can't install it.

    A locally built image is taken as it is: it needs neither the registry nor the checks, only an explicit tag.
    Without an image or tag the newest release this CLI supports is used.
    """
    if tag:
        image = f"{DF_SERVER_IMAGE_HUB}:{tag}"
    if local_image:
        return require_local_image_tag(image, "Server", image_hint="`--image <name>:<tag>` or `--tag <tag>`")
    if skip_version_check:
        warn_version_check_skipped()
    if image is None:
        newest = get_newest_image_tag(DF_SERVER_IMAGE_HUB)
        if not skip_version_check:
            assert_not_downgrade("Server", current, newest)
        if newest != current:
            echo.info(f"Newest image: {newest}")
        return newest
    if not skip_version_check:
        assert_cli_compatible("Server", image)
    return image


def _report_if_up_to_date(
    directory: Path, image: str, current: str, had_nightshift: bool, services_skipped: bool = False
) -> bool:
    """Return whether the server already runs `image` and has nothing else to update, telling the user so.

    Trusts the running container, not `.env` alone: `.env` may point at an image that failed to pull
    or was pulled but never started (restart declined). A legacy MongoDB install still needs the full
    update for its migration, even on the newest image. `services_skipped` says the bundled services
    could have been upgraded but weren't.
    """
    up_to_date = (
        current == image
        and not is_legacy_mongo_install(directory)
        and get_running_service_image("server", directory) == image
    )
    if up_to_date:
        services = "; bundled services not upgraded" if services_skipped else ""
        echo.success(f"DeepFellow Server is already up to date ({image.rsplit(':', 1)[-1]}{services}).")
        if not had_nightshift:
            warn_nightshift_declined()
    return up_to_date


def _pull_and_pin_image(directory: Path, image: str, current: str, local_image: bool) -> None:
    """Pull `image` and point `.env` at it.

    Pulls before touching `.env`, so a failed pull leaves `.env` pointing at the image that still runs.
    """
    if not local_image:
        run(["docker", "pull", image], cwd=directory)

    if current != image:
        env_set(directory / ".env", "SERVER_IMAGE", image, quiet=False, docker_note=False)


def _sync_pull_policy(directory: Path, local_image: bool) -> None:
    """Set (`--local-image`) or remove `pull_policy: never` on `server` and, as it runs the same image, `nightshift`."""
    compose_file = directory / DOCKER_COMPOSE_CONFIG_FILENAME
    compose = load_compose_file(compose_file=compose_file)
    update_compose = False
    for name in ("server", "nightshift"):
        service = compose["services"].get(name)
        if service is None:
            continue
        if local_image and "pull_policy" not in service:
            service["pull_policy"] = "never"
            update_compose = True
        elif not local_image and "pull_policy" in service:
            del service["pull_policy"]
            update_compose = True

    if update_compose:
        save_compose_file(compose, compose_file)


def _warn_migrations_pending_restart(
    *, mongo_migrated: bool, ports_restricted: bool, postgres_tls_pending: bool = False
) -> None:
    """Warn about every migration `update` applied that only takes effect once the server restarts."""
    if mongo_migrated:
        echo.warning(
            "DeepFellow Server keeps using MongoDB's root account until it is restarted (`deepfellow server restart`)."
        )
    if ports_restricted:
        echo.warning(
            "MongoDB and other internal services stay published on all network interfaces until the "
            "server is restarted (`deepfellow server restart`)."
        )
    if postgres_tls_pending:
        echo.warning(
            "DeepFellow Server uses the PostgreSQL TLS settings (DF_POSTGRES_SSLMODE, DF_POSTGRES_SSLROOTCERT) "
            "only once it is restarted (`deepfellow server restart`)."
        )


def _migration_support(directory: Path, image: str, local_image: bool) -> ImageSupport | None:
    """Return what updating a MongoDB install to `image` means for its data; `None` for an install on PostgreSQL.

    `REQUIRED` (a PostgreSQL-only image) moves the data as part of the update, `OPTIONAL` offers to,
    `NONE` leaves it on MongoDB. The image is pulled to check it; the install itself isn't changed.
    """
    if get_db_backend(directory) == DB_BACKEND_POSTGRES:
        return None
    if not local_image:
        run(["docker", "pull", image], cwd=directory)
    try:
        return image_support(directory, image)
    except MigrationError as exc:
        echo.error(str(exc))
        reraise_if_debug(exc)


def _confirm_migration(
    directory: Path, current: str, migrate_database: bool, options: MigrationOptions
) -> MigrationOptions:
    """Print the migration's pre-flight summary, ask to go ahead and which PostgreSQL to use. Changes nothing.

    The global --yes doesn't answer: a non-interactive run goes ahead only with --migrate-database.

    Returns:
        `options` with the PostgreSQL chosen (local or external) and whether the cutover may delete
        what PostgreSQL holds from an earlier migration.

    Raises:
        typer.Exit: If the snapshot doesn't fit, the operator declines (0), or a non-interactive run
            lacks --migrate-database (1).
    """
    try:
        preflight(directory, options.snapshot_dir, previous_image=current)
    except MigrationError as exc:
        echo.error(f"{exc} Nothing was changed.")
        reraise_if_debug(exc)
    if not migrate_database:
        if state.non_interactive:
            echo.error(
                "This update moves DeepFellow Server's data to PostgreSQL; pass --migrate-database to do it "
                "unattended. Nothing was changed."
            )
            raise typer.Exit(1)
        if not echo.confirm("Update and move the data to PostgreSQL now?", default=False, ignore_yes=True):
            echo.info("Update cancelled; nothing was changed.")
            raise typer.Exit(0)
    return _choose_postgres_target(directory, options)


def _offer_migration(directory: Path, migrate_database: bool, options: MigrationOptions) -> MigrationOptions | None:
    """On an update to an image that can move the data but still runs on MongoDB, offer the move. Changes nothing.

    Says that MongoDB is deprecated, then asks (default No). The global --yes doesn't answer: a
    non-interactive run moves the data only with --migrate-database, and otherwise just updates.
    When the move is wanted, prints the pre-flight summary and asks which PostgreSQL to use.

    Returns:
        `options` with the PostgreSQL chosen, or `None` to update without moving the data.

    Raises:
        typer.Exit: If the snapshot doesn't fit, or a non-interactive run may not delete what PostgreSQL
            holds from an earlier migration (no --wipe-postgres).
    """
    echo.warning(OPTIONAL_MIGRATION_NOTICE)
    if not migrate_database:
        if state.non_interactive:
            echo.info(
                "Updating without moving the data: pass --migrate-database to move it as part of the update, or run "
                "`deepfellow server database migrate` later."
            )
            return None
        if not echo.confirm("Move the data to PostgreSQL now, right after the update?", default=False, ignore_yes=True):
            echo.info("The data stays in MongoDB. Move it later with `deepfellow server database migrate`.")
            return None
    try:
        preflight(directory, options.snapshot_dir)
    except MigrationError as exc:
        echo.error(f"{exc} Nothing was changed.")
        reraise_if_debug(exc)
    try:
        return _choose_postgres_target(directory, options)
    except typer.Exit as exc:
        # A person declined deleting what PostgreSQL holds: the update itself can still go ahead.
        if exc.exit_code != 0:
            raise
        echo.info("Updating without moving the data.")
        return None


def _choose_postgres_target(directory: Path, options: MigrationOptions) -> MigrationOptions:
    """Ask which PostgreSQL to move the data to, and about deleting what it holds from an earlier migration.

    Returns:
        `options` with the PostgreSQL chosen (local or external) and whether the cutover may delete
        what PostgreSQL holds from an earlier migration.

    Raises:
        typer.Exit: If the operator declines deleting what PostgreSQL holds.
    """
    local_postgres = choose_postgres(directory, options.postgres_url)
    wipe_postgres = confirm_wipe_postgres(
        directory, options.wipe_postgres, options.postgres_url, options.postgres_database_name, local_postgres
    )
    return replace(
        options,
        local_postgres=local_postgres,
        wipe_postgres=wipe_postgres,
        wipe_asked=wipe_postgres and not options.wipe_postgres,
    )


def _update_with_migration(
    directory: Path,
    image: str,
    local_image: bool,
    nightshift_config: NightshiftConfig | None,
    options: MigrationOptions,
    *,
    services_changed: bool = False,
    server_was_running: bool = False,
) -> None:
    """Update a MongoDB install to a PostgreSQL-only image, moving its data (see `run_migration()`).

    Nightshift, when being added, is added only once the install is on PostgreSQL. Upgraded bundled services left
    the server stopped: a failed move of the data starts it again only if it ran before.

    Raises:
        typer.Exit: If MongoDB's root account can't be switched first, or the migration fails.
    """
    # The migration keeps the MongoDB settings for a rollback; those of a local MongoDB need its own account.
    if is_legacy_mongo_install(directory) and not migrate_mongo_to_app_user(directory):
        server = (
            "DeepFellow Server, stopped for the upgrade of the bundled services, keeps its previous version on "
            "MongoDB; `deepfellow server start` starts it"
            if services_changed
            else "DeepFellow Server still runs its previous version on MongoDB"
        )
        echo.error(
            "The update stopped before moving the data: MongoDB still uses its root account for DeepFellow Server. "
            f"{server}; fix the cause and run `deepfellow server update` again."
        )
        raise typer.Exit(1)

    def finish(directory: Path) -> None:
        if nightshift_config is not None:
            add_nightshift_to_install(directory, nightshift_config)
        start_server(directory)
        reconcile_nightshift_running_state(directory)

    run_migration(
        directory,
        options,
        prepare=True,
        new_image=image,
        pull=not local_image,
        finish=finish,
        server_stopped=services_changed and server_was_running,
    )
    echo.success("DeepFellow Server updated.")


def _start_with_nightshift(directory: Path) -> None:
    start_server(directory)
    reconcile_nightshift_running_state(directory)


def _migrate_after_update(directory: Path, options: MigrationOptions) -> None:
    """Move the data of a MongoDB install that now runs an image which can migrate but doesn't require it.

    Runs on the installed image (no `prepare-source`: the server applied the MongoDB migrations at its
    start). A failed step puts the install back on MongoDB, on the updated image (see `run_migration()`).

    Raises:
        typer.Exit: If MongoDB still uses its root account, or the migration fails.
    """
    if is_legacy_mongo_install(directory):
        echo.error(
            "The data wasn't moved: MongoDB still uses its root account for DeepFellow Server. DeepFellow Server "
            "runs the new version on MongoDB; fix the cause and run `deepfellow server update` again."
        )
        raise typer.Exit(1)
    run_migration(directory, options, prepare=False, finish=_start_with_nightshift)


def _runs_bundled_services(image: str) -> bool:
    """Whether a server image works with the bundled services' versions; an unparseable tag is taken as it does.

    Older servers' Qdrant and Milvus clients don't speak to the newer services.
    """
    version = parse_image(image).version
    if version is None:
        return True
    return compare_versions(version, parse_version(MIN_SERVER_FOR_BUNDLED_SERVICES) or ()) != -1


def _service_upgrade_server_too_old(image: str, local_image: bool, previous_image: str) -> str | None:
    """Return why the bundled services keep their versions because of a server version, `None` when they needn't.

    Checks the server the update installs and, when a migration to PostgreSQL may take the update back, the server
    from before it. A locally built image is taken as new enough.
    """
    supported = f"they need DeepFellow Server {MIN_SERVER_FOR_BUNDLED_SERVICES} or newer"
    if not local_image and not _runs_bundled_services(image):
        return f"The bundled services keep their versions: {supported}, and this update installs {image}."
    if previous_image and not _runs_bundled_services(previous_image):
        return (
            f"The bundled services keep their versions: {supported}, and a failed move of the data would take the "
            f"server back to {previous_image}. The next `deepfellow server update` upgrades them."
        )
    return None


def _describe_service_upgrade(plan: UpgradePlan, snapshot_dir: Path) -> None:
    """Print what the upgrade of the bundled services changes, and what it means for the install."""
    echo.info(
        describe_upgrade(plan, "The bundled services can be upgraded to the versions this CLI bundles:", snapshot_dir)
    )


def _resolve_service_upgrade(
    directory: Path,
    image: str,
    *,
    local_image: bool,
    skip_service_upgrade: bool,
    include_mongo: bool,
    previous_image: str,
    snapshot_dir: Path,
    migration_follows: bool,
) -> ServiceUpgradeDecision:
    """Decide whether to upgrade the bundled services: plan it, check the backup fits and ask. Changes nothing.

    `--yes` answers the question; a non-interactive run without it skips the upgrade. An unfinished upgrade can't be
    skipped: the install can't start until it is finished.

    Args:
        directory: The server install directory.
        image: The server image the update installs.
        local_image: Whether that image is built locally.
        skip_service_upgrade: Keep the bundled services as they are.
        include_mongo: Whether to upgrade MongoDB; not when its data moves to PostgreSQL.
        previous_image: The server a failed move to PostgreSQL takes the update back to, empty without one.
        snapshot_dir: The snapshot directory, under which the backups go.
        migration_follows: Whether a move to PostgreSQL follows, whose MongoDB snapshot goes to the same directory.

    Returns:
        The upgrade to run, if any, and whether one was left out.

    Raises:
        typer.Exit: If the plan or the space check refuse it, or an unfinished upgrade isn't continued.
    """
    record = unfinished_upgrade(directory)
    if skip_service_upgrade:
        if record is not None:
            refuse_while_service_upgrade_unfinished(
                directory, "--skip-service-upgrade can't skip an unfinished upgrade."
            )
        return ServiceUpgradeDecision(skipped=True)
    # An unfinished upgrade is continued whatever the server: its services may already be half-upgraded.
    too_old = None if record is not None else _service_upgrade_server_too_old(image, local_image, previous_image)
    if too_old is not None:
        echo.info(too_old)
        return ServiceUpgradeDecision(skipped=True)
    try:
        plan = plan_service_upgrade(directory, BUNDLED_SERVICES, include_mongo=include_mongo)
    except ServiceUpgradeError as exc:
        echo.error(str(exc))
        reraise_if_debug(exc)
    for warning in plan.warnings:
        echo.warning(warning)
    if not plan.changes:
        return ServiceUpgradeDecision()
    _describe_service_upgrade(plan, snapshot_dir)
    if not _accept_service_upgrade(directory, plan, snapshot_dir, migration_follows):
        return ServiceUpgradeDecision(skipped=True)
    return ServiceUpgradeDecision(plan=plan)


def _accept_service_upgrade(directory: Path, plan: UpgradePlan, snapshot_dir: Path, migration_follows: bool) -> bool:
    """Return whether to run the upgrade: asked once its backup is known to fit; non-interactive, only with --yes.

    Raises:
        typer.Exit: If the backup doesn't fit, or an unfinished upgrade isn't continued.
    """
    if state.non_interactive and not state.yes:
        if plan.record is not None:
            refuse_while_service_upgrade_unfinished(
                directory, "A non-interactive update continues an unfinished upgrade only with --yes."
            )
        echo.warning(
            "The bundled services keep their versions: a non-interactive update upgrades them only with --yes."
        )
        return False
    _check_service_backup_space(directory, plan, snapshot_dir, migration_follows)
    if echo.confirm("Upgrade these services now (backed up first)?", default=True):
        return True
    if plan.record is not None:
        refuse_while_service_upgrade_unfinished(directory, "The update can't go on without finishing the upgrade.")
    echo.info("The bundled services keep their versions; `deepfellow server update` offers their upgrade again.")
    return False


def _check_service_backup_space(
    directory: Path, plan: UpgradePlan, snapshot_dir: Path, migration_follows: bool
) -> None:
    """Exit when the backup of the bundled services doesn't fit in the snapshot directory, or their data has no room.

    The backups go under the snapshot directory, so a MongoDB snapshot taken after them needs room there too.

    Raises:
        typer.Exit: If there isn't enough free space, or the MongoDB data can't be measured.
    """
    # Also without a backup left to take: an unfinished upgrade's data still has to have room to be migrated.
    if not plan.groups:
        return
    try:
        extra_bytes = snapshot_space(directory, snapshot_dir).needed if migration_follows and plan.needs_backup else 0
        check_space(plan, snapshot_dir, extra_bytes)
    except (ServiceUpgradeError, MigrationError) as exc:
        echo.error(str(exc))
        reraise_if_debug(exc)


def _pull_server_images(
    directory: Path, image: str, local_image: bool, nightshift_config: NightshiftConfig | None
) -> None:
    """Pull the server image (Nightshift runs it too) and a local RabbitMQ being added, unless they are here.

    Done before the bundled services are upgraded, which stops the server, so a registry problem shows while it runs.

    Raises:
        typer.Exit: If an image can't be pulled.
    """
    images = [] if local_image else [image]
    if nightshift_config is not None:
        images += [str(service["image"]) for service in nightshift_config.docker_compose.values() if "image" in service]
    for name in images:
        if image_present(name):
            continue
        try:
            run(["docker", "pull", name], cwd=directory, raises=DockerError)
        except DockerError as exc:
            # Docker's own error is already on the terminal: the pull shows its progress, so its output isn't captured.
            echo.error(
                f"Unable to pull {name}. Nothing was upgraded; fix the cause and run `deepfellow server update` again."
            )
            reraise_if_debug(exc)


def _upgrade_bundled_services(directory: Path, plan: UpgradePlan, snapshot_dir: Path) -> bool:
    """Upgrade the bundled services as planned, leaving running what ran; whether anything changed.

    Raises:
        typer.Exit: If the upgrade is refused or stops (130 when interrupted); the error says how to go on.
    """
    try:
        return upgrade_services(directory, plan, snapshot_dir, leave_running=True)
    except ServiceUpgradeError as exc:
        echo.error(str(exc))
        if exc.interrupted:
            raise typer.Exit(INTERRUPTED_EXIT_CODE) from exc
        reraise_if_debug(exc)


def _run_service_upgrade(
    directory: Path,
    plan: UpgradePlan | None,
    image: str,
    local_image: bool,
    nightshift_config: NightshiftConfig | None,
    snapshot_dir: Path,
) -> tuple[bool, bool]:
    """Run the upgrade of the bundled services, if there is one, once the images the update needs are pulled.

    Returns:
        Whether the services changed, and whether the server was running before the upgrade stopped it.

    Raises:
        typer.Exit: If an image can't be pulled, or the upgrade is refused or stops.
    """
    if plan is None:
        return False, False
    # An unfinished upgrade being continued stopped the server already; its record says whether it ran before
    server_was_running = plan.server_was_running or service_running_or_exit("server", directory)
    _pull_server_images(directory, image, local_image, nightshift_config)
    return _upgrade_bundled_services(directory, plan, snapshot_dir), server_was_running


def _restart_choice(migration_follows: bool, services_changed: bool, server_was_running: bool) -> bool | None:
    """Return whether the update restarts the server, `None` to ask.

    A move of the data that follows needs the server restarted on the new image first: its start applies the MongoDB
    migrations. Upgraded services left the server stopped: it is started again, without asking, only if it ran.
    """
    if migration_follows or (services_changed and server_was_running):
        return True
    return False if services_changed else None


@contextmanager
def _report_server_stopped(services_changed: bool) -> Iterator[None]:
    """Say how to start the server when the update fails after the bundled services were upgraded, which stopped it."""
    try:
        yield
    except BaseException:  # also Ctrl-C: the server is down either way
        if services_changed:
            echo.warning(
                "The bundled services were upgraded, but DeepFellow Server is stopped; `deepfellow server start` "
                "starts it once the cause is fixed."
            )
        raise


def _update_image(
    directory: Path,
    image: str,
    current: str,
    local_image: bool,
    nightshift_config: NightshiftConfig | None,
    had_nightshift: bool,
    ports_restricted: bool,
    restart: bool | None = None,
    *,
    postgres_tls_pending: bool = False,
) -> None:
    """Pull and pin `image`, add Nightshift if asked to, and restart the server on it (`None`: ask first)."""
    _pull_and_pin_image(directory, image, current, local_image)

    if nightshift_config is not None:
        add_nightshift_to_install(directory, nightshift_config)

    # nightshift reuses the exact same image (DF_SERVER_IMAGE) - pull it too, so a subsequent
    # restart (below) picks up the new version for the worker as well, not just the server. An
    # install without Nightshift has no such service (compose fails on an unknown one), so it
    # only gets the server pulled. A local RabbitMQ added just now is pulled too, so a registry
    # problem shows up here, before the running server is stopped for the restart.
    has_nightshift = had_nightshift or nightshift_config is not None
    services = ["server"]
    if has_nightshift:
        services.append("nightshift")
    if nightshift_config is not None and nightshift_config.docker_compose:
        services.append("rabbitmq")
    run(["docker", "compose", "pull", *services], cwd=directory)
    # Installs from before the least-privilege MongoDB account still connect as MongoDB's root.
    # The root account is kept, so the running server works until the restart below switches it.
    mongo_migrated = is_legacy_mongo_install(directory) and migrate_mongo_to_app_user(directory)
    echo.success("DeepFellow Server updated.")
    if restart if restart is not None else echo.confirm("Do you want to restart the server?", default=True):
        stop_server(directory)
        start_server(directory)
        # start_server()'s blanket `up` already recreates nightshift with the pulled image if it
        # should be up - this makes that schedule compliance an explicit, tested step rather than
        # an incidental side effect, matching `server restart`.
        reconcile_nightshift_running_state(directory)
    else:
        if nightshift_config is not None:
            added = "Nightshift and the local RabbitMQ were" if nightshift_config.docker_compose else "Nightshift was"
            echo.warning(f"{added} added but won't run until `deepfellow server start`.")
        _warn_migrations_pending_restart(
            mongo_migrated=mongo_migrated,
            ports_restricted=ports_restricted,
            postgres_tls_pending=postgres_tls_pending,
        )

    if not has_nightshift:
        warn_nightshift_declined()


def update_server(
    directory: Path,
    *,
    image: str | None = None,
    local_image: bool = False,
    tag: str | None = None,
    skip_version_check: bool = False,
    nightshift: bool | None = None,
    rabbitmq_url: str | None = None,
    rabbitmq_username: str = "",
    rabbitmq_password: str = "",
    migrate_database: bool = False,
    wipe_postgres: bool = False,
    allow_drift: bool = False,
    skip_unmappable: bool = False,
    snapshot_dir: Path = DF_SERVER_SNAPSHOT_DIRECTORY,
    postgres_url: str = DF_POSTGRES_URL,
    postgres_port: int = DF_POSTGRES_PORT,
    postgres_database_name: str = DF_POSTGRES_DB,
    postgres_username: str = "",
    postgres_password: str = "",
    skip_service_upgrade: bool = False,
) -> None:
    """Update DeepFellow Server; on an install still on MongoDB, move its data to PostgreSQL too or offer to.

    A PostgreSQL-only version (0.43 on) requires the move; a version that can move the data but
    still runs on MongoDB (0.42) offers it, after the update. The bundled services are offered an
    upgrade to the versions this CLI bundles, run before the server image changes.

    Plain defaults, so other commands (e.g. `deepfellow update`) can call it without Typer's.

    Args:
        directory: The server install directory.
        image: Server image with a version tag; the newest compatible release when `None`.
        local_image: Use a locally built image (needs a tag).
        tag: Server image tag, instead of `image`.
        skip_version_check: Skip the CLI/Server compatibility and downgrade checks.
        nightshift: Add (True) or skip (False) Nightshift on an install without it; `None` asks.
        rabbitmq_url: An existing RabbitMQ for Nightshift.
        rabbitmq_username: RabbitMQ username for Nightshift.
        rabbitmq_password: RabbitMQ password for Nightshift.
        migrate_database: Move the data to PostgreSQL without asking (needed when non-interactive; for a
            version that still runs on MongoDB, the only way to move it in a non-interactive run).
        wipe_postgres: Let that move delete what PostgreSQL holds from an earlier one.
        allow_drift: Let that move's cutover leave out what changed in MongoDB since the snapshot.
        skip_unmappable: Let that move leave out what can't be mapped to PostgreSQL.
        snapshot_dir: Directory for the MongoDB snapshot and the backups of the bundled services.
        postgres_url: `host:port` of an external PostgreSQL to move the data to; the default asks.
        postgres_port: Host port to publish a local PostgreSQL on.
        postgres_database_name: PostgreSQL database name, of the local or the external one.
        postgres_username: PostgreSQL username; generated for a local one when empty.
        postgres_password: PostgreSQL password; generated for a local one when empty.
        skip_service_upgrade: Keep the bundled services on their versions.

    Raises:
        typer.BadParameter: If both `image` and `tag` are given.
        typer.Exit: If the update is refused, declined or fails.
    """
    check_server_directory(directory)
    assert_docker()
    # Validate mutual exclusive image and tag
    if tag and image is not None:
        raise typer.BadParameter("Only one if the `--tag` or `--image` options can be provided.")

    # Resolved and validated before the first question or write, so a refused image leaves the install untouched.
    snapshot_dir = snapshot_dir.expanduser().absolute()
    values = read_env_file_to_dict(directory / ".env")
    track_registry = image is None and not tag
    current = str(values["df_server_image"])
    image = _resolve_image(image, tag, current, local_image, skip_version_check)
    support = _migration_support(directory, image, local_image)
    migrating = support is ImageSupport.REQUIRED
    migration_options = MigrationOptions(
        allow_drift=allow_drift,
        skip_unmappable=skip_unmappable,
        snapshot_dir=snapshot_dir,
        postgres_url=postgres_url,
        postgres_port=postgres_port,
        postgres_database_name=postgres_database_name,
        postgres_username=postgres_username,
        postgres_password=postgres_password,
        wipe_postgres=wipe_postgres,
    )
    previous_image = ""
    if migrating:
        # After a migration cut off with its new image pinned, the image from before it.
        previous_image = pre_migration_image(directory)
        migration_options = _confirm_migration(directory, previous_image, migrate_database, migration_options)
    # Asked before anything is written, too; the move itself runs after the update, on the updated image.
    optional_migration = (
        _offer_migration(directory, migrate_database, migration_options) if support is ImageSupport.OPTIONAL else None
    )

    # Every question about adding Nightshift/RabbitMQ is asked here, before anything is written or
    # pulled, so declining or aborting leaves the install as it was.
    had_nightshift = has_nightshift_service(directory)
    nightshift_config = resolve_nightshift_addition(
        directory, nightshift, rabbitmq_url, rabbitmq_username, rabbitmq_password
    )
    services = _resolve_service_upgrade(
        directory,
        image,
        local_image=local_image,
        skip_service_upgrade=skip_service_upgrade,
        # MongoDB's data moving to PostgreSQL stays on the version it was taken from.
        include_mongo=support is not None and not migrating and optional_migration is None,
        previous_image=previous_image,
        snapshot_dir=snapshot_dir,
        migration_follows=migrating or optional_migration is not None,
    )

    _sync_pull_policy(directory, local_image)
    ports_restricted = migrate_port_bindings(directory)
    record_legacy_db_backend(directory)
    postgres_tls_pending = add_postgres_tls_envs(directory)
    # Also when the image is up to date: the bundle's public CAs come from this CLI, and the CA may have changed
    server_service = load_compose_file(directory / DOCKER_COMPOSE_CONFIG_FILENAME)["services"].get("server", {})
    refresh_ca_trust_bundle(directory, server_service)

    services_changed, server_was_running = _run_service_upgrade(
        directory, services.plan, image, local_image, nightshift_config, snapshot_dir
    )

    if migrating:
        _update_with_migration(
            directory,
            image,
            local_image,
            nightshift_config,
            migration_options,
            services_changed=services_changed,
            server_was_running=server_was_running,
        )
        if not had_nightshift and nightshift_config is None:
            warn_nightshift_declined()
        return

    up_to_date = (
        track_registry
        and not local_image
        and nightshift_config is None
        and not ports_restricted
        and not postgres_tls_pending
        and not services_changed
        # A planned upgrade that changed nothing couldn't pull its images, and said so.
        and _report_if_up_to_date(
            directory, image, current, had_nightshift, services.skipped or services.plan is not None
        )
    )
    if not up_to_date:
        with _report_server_stopped(services_changed):
            _update_image(
                directory,
                image,
                current,
                local_image,
                nightshift_config,
                had_nightshift,
                ports_restricted,
                _restart_choice(optional_migration is not None, services_changed, server_was_running),
                postgres_tls_pending=postgres_tls_pending,
            )
    if optional_migration is not None:
        _migrate_after_update(directory, optional_migration)


@app.command()
def update(
    directory: Path = directory_option(exists=True),
    image: str | None = typer.Option(
        None,
        envvar="DF_SERVER_IMAGE",
        help="DeepFellow Server docker image with a version tag. Default: the newest release compatible with this CLI.",
    ),
    local_image: bool = typer.Option(
        False, help="Use locally build DeepFellow Server docker image. Requires --tag or an explicit tag in --image."
    ),
    tag: str | None = typer.Option(None, help="Deepfellow Server docker image tag (e.g. 0.15.0)"),
    skip_version_check: Annotated[
        bool,
        typer.Option(
            "--skip-version-check",
            help="Skip the CLI/Server version compatibility and downgrade checks (for development).",
        ),
    ] = False,
    nightshift: bool | None = typer.Option(
        None,
        "--nightshift/--no-nightshift",
        help=(
            "On an install without the Nightshift worker: add it with RabbitMQ (the one in .env, otherwise a "
            "local one), or skip it, without asking."
        ),
    ),
    rabbitmq_url: str | None = typer.Option(
        None, help="host:port of an existing RabbitMQ to use when adding Nightshift (implies --nightshift)."
    ),
    rabbitmq_username: str = typer.Option(
        "", help="RabbitMQ username used when adding Nightshift (implies --nightshift)."
    ),
    rabbitmq_password: str = typer.Option(
        "", help="RabbitMQ password used when adding Nightshift (implies --nightshift)."
    ),
    migrate_database: bool = typer.Option(
        False,
        "--migrate-database",
        help=(
            "Don't ask: on an install still on MongoDB, move the data to PostgreSQL as part of the update - "
            "required by versions that run on PostgreSQL only, optional before (--yes doesn't answer it; "
            "non-interactive, the data is moved only with this flag)."
        ),
    ),
    wipe_postgres: bool = typer.Option(
        False,
        "--wipe-postgres",
        help="Don't ask: let that move delete what PostgreSQL holds from an earlier one (e.g. one rolled back).",
    ),
    allow_drift: bool = typer.Option(
        False,
        "--allow-drift",
        help=(
            "On an install still on MongoDB: migrate even if MongoDB changed since the snapshot "
            "(those changes are left out)."
        ),
    ),
    skip_unmappable: bool = typer.Option(
        False,
        "--skip-unmappable",
        help=(
            "On an install still on MongoDB: migrate even if some documents can't be mapped to PostgreSQL "
            "(they're skipped)."
        ),
    ),
    snapshot_dir: Path = typer.Option(
        DF_SERVER_SNAPSHOT_DIRECTORY,
        help=(
            "Directory for the MongoDB snapshot, kept after the migration, and for the backups of the bundled "
            "services (in service-backups/, kept after their upgrade)."
        ),
    ),
    postgres_url: str = typer.Option(
        DF_POSTGRES_URL,
        help=(
            "On an install still on MongoDB: host:port of an external PostgreSQL to move the data to. "
            "Default: asks whether to add a local one."
        ),
    ),
    postgres_port: int = typer.Option(DF_POSTGRES_PORT, help="Host port to publish a local PostgreSQL on."),
    postgres_database_name: str = typer.Option(DF_POSTGRES_DB, help="The name of the PostgreSQL database to use"),
    postgres_username: str = typer.Option("", help="Username for PostgreSQL authentication"),
    postgres_password: str = typer.Option("", help="Password for PostgreSQL authentication"),
    skip_service_upgrade: bool = typer.Option(
        False,
        "--skip-service-upgrade",
        help=(
            "Keep the bundled services (Qdrant, Milvus, MongoDB, FalkorDB, RabbitMQ) on their versions. Without it, "
            "they're offered an upgrade to the versions this CLI bundles, backed up first (--yes accepts it; "
            "non-interactive, they're upgraded only with --yes). An unfinished upgrade can't be skipped."
        ),
    ),
) -> None:
    """Update DeepFellow Server, and offer to upgrade the bundled services."""
    update_server(
        directory,
        image=image,
        local_image=local_image,
        tag=tag,
        skip_version_check=skip_version_check,
        nightshift=nightshift,
        rabbitmq_url=rabbitmq_url,
        rabbitmq_username=rabbitmq_username,
        rabbitmq_password=rabbitmq_password,
        migrate_database=migrate_database,
        wipe_postgres=wipe_postgres,
        allow_drift=allow_drift,
        skip_unmappable=skip_unmappable,
        snapshot_dir=snapshot_dir,
        postgres_url=postgres_url,
        postgres_port=postgres_port,
        postgres_database_name=postgres_database_name,
        postgres_username=postgres_username,
        postgres_password=postgres_password,
        skip_service_upgrade=skip_service_upgrade,
    )
