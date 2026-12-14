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
    image_tag,
    parse_image,
    parse_version,
    require_local_image_tag,
    version_label,
    warn_version_check_skipped,
)
from deepfellow.common.state import state
from deepfellow.common.system import run
from deepfellow.common.version import parse_major_minor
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
from deepfellow.server.utils.nightshift_migration import (
    add_nightshift_to_install,
    resolve_nightshift_addition,
    warn_nightshift_declined,
)
from deepfellow.server.utils.options import directory_option
from deepfellow.server.utils.port_migration import migrate_port_bindings
from deepfellow.server.utils.postgres_migration import (
    MIGRATION_WAYPOINT_TAG,
    MIGRATION_WAYPOINT_VERSION,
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


def _image_version(image: str) -> tuple[int, int] | None:
    """Return `(major, minor)` of `image`'s tag, or `None` when it can't be told (no version tag, a digest)."""
    # Docker pulls by digest and ignores a tag next to it, so the tag says nothing about what runs.
    tag = None if "@" in image else image_tag(image)
    return parse_major_minor(tag) if tag else None


def _waypoint_label() -> str:
    return ".".join(str(part) for part in MIGRATION_WAYPOINT_VERSION)


def _image_hub(image: str) -> str:
    """Return `image` without its tag and digest, e.g. `mirror.example.com/df/deepfellow-server`."""
    name = image.split("@", 1)[0]
    tag = image_tag(name)
    return name.removesuffix(f":{tag}") if tag else name


def _migration_waypoint(directory: Path, image: str, local_image: bool) -> str | None:
    """Return the image an install on MongoDB goes through to reach `image`; `None` when it goes straight there.

    A release newer than the waypoint (0.43) has no tools to move the data from MongoDB, so the install
    moves it on the waypoint release (`MIGRATION_WAYPOINT_TAG`) first, taken from the hub of `image`
    (a mirror serves it too).
    An `image` whose version can't be told goes straight there: the image check decides
    (see `_refuse_unknown_image_without_migration()`). Changes nothing.

    Raises:
        typer.Exit: If `image` is a local build newer than the waypoint.
    """
    if get_db_backend(directory) == DB_BACKEND_POSTGRES:
        return None
    version = _image_version(image)
    if version is None or version <= MIGRATION_WAYPOINT_VERSION:
        return None
    if local_image:
        waypoint = _waypoint_label()
        echo.error(
            f"DeepFellow Server still runs on MongoDB, and only a {waypoint} release can move its data to PostgreSQL. "
            f"Run `deepfellow server update` without `--local-image` first: it goes through {waypoint} and moves "
            "the data. Then use the local image. Nothing was changed."
        )
        raise typer.Exit(1)
    return f"{_image_hub(image)}:{MIGRATION_WAYPOINT_TAG}"


def _refuse_unknown_image_without_migration(image: str, support: ImageSupport | None) -> None:
    """Exit when an install on MongoDB would go to an image of unknown version that can't move its data.

    Such an image may run on PostgreSQL only (newer than the waypoint): updating to it would leave the data
    behind. `support` is `None` for an install on PostgreSQL.

    Raises:
        typer.Exit: If `image` has no version to compare and its check reports no migration.
    """
    if support is ImageSupport.NONE and _image_version(image) is None:
        waypoint = _waypoint_label()
        echo.error(
            f"Can't tell the version of {image}, and it can't move DeepFellow Server's data from MongoDB, so it may "
            f"run on PostgreSQL only. Use an image with a version tag: one newer than {waypoint} is reached "
            f"through {waypoint}, which moves the data. Nothing was changed."
        )
        raise typer.Exit(1)


def _waypoint_support(directory: Path, waypoint: str, image: str) -> ImageSupport:
    """Pull the waypoint and the target, and check that the waypoint moves the data. Changes nothing.

    The target is pulled here too, so a registry problem shows up before the data moves.

    Raises:
        typer.Exit: If a pull fails, or the waypoint image can't move the data as part of the update.
    """
    try:
        run(["docker", "pull", waypoint], cwd=directory, raises=DockerError)
    except DockerError as exc:
        # Docker's own error is already on the terminal: the pull shows its progress, so its output isn't captured.
        echo.error(
            f"Unable to pull {waypoint}: DeepFellow Server's data moves from MongoDB to PostgreSQL on it, so its "
            f"registry (or mirror) must have the {MIGRATION_WAYPOINT_TAG} tag. Nothing was changed."
        )
        reraise_if_debug(exc)
    run(["docker", "pull", image], cwd=directory)
    if _migration_support(directory, waypoint, local_image=False) is not ImageSupport.REQUIRED:
        echo.error(
            f"{waypoint} can't move DeepFellow Server's data from MongoDB to PostgreSQL, so the update can't go "
            "through it. Nothing was changed."
        )
        raise typer.Exit(1)
    return ImageSupport.REQUIRED


def _update_from_waypoint(directory: Path, waypoint: str, image: str) -> None:
    """Update an install that has just moved its data on the waypoint to `image`, restarting it without asking.

    Nightshift was already added, if asked to, by the migration's last step; a restart leaves no migration
    pending, so no warning about one is needed either.

    Raises:
        typer.Exit: If the update fails (the original error under --debug; a Ctrl-C is re-raised as it is),
            after saying how to finish it: the data is on PostgreSQL, and a new `server update` does only the rest.
    """
    try:
        _update_image(
            directory,
            image,
            waypoint,
            local_image=False,
            nightshift_config=None,
            had_nightshift=has_nightshift_service(directory),
            ports_restricted=False,
            restart=True,
        )
    except typer.Exit as exc:
        if exc.exit_code == 0:
            raise
        _report_unfinished_update(waypoint, image)
        reraise_if_debug(exc)
    except KeyboardInterrupt:
        _report_unfinished_update(waypoint, image)
        raise
    # The data has moved: whatever went wrong, the operator needs to know how to finish.
    except Exception as exc:
        _report_unfinished_update(waypoint, image)
        reraise_if_debug(exc)


def _report_unfinished_update(waypoint: str, image: str) -> None:
    # `--tag` names an image of the default hub; one from elsewhere (a mirror) is named whole.
    tag = image_tag(image)
    target = f"--tag {tag}" if tag and _image_hub(image) == DF_SERVER_IMAGE_HUB else f"--image {image}"
    echo.error(
        f"The data is on PostgreSQL now, but the update from {version_label(waypoint)} to {version_label(image)} "
        "didn't finish, and DeepFellow Server may be stopped. Fix the cause and run "
        f"`deepfellow server update {target}` again: it does only the remaining update."
    )


def _report_if_up_to_date(
    directory: Path, image: str, current: str, had_nightshift: bool, services_skipped: bool = False
) -> bool:
    """Return whether the server already runs `image` and has nothing else to update, telling the user so.

    Trusts the running container, not `.env` alone: `.env` may point at an image that failed to pull
    or was pulled but never started (restart declined). `services_skipped` says the bundled services
    could have been upgraded but weren't.
    """
    up_to_date = current == image and get_running_service_image("server", directory) == image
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


def _warn_migrations_pending_restart(*, ports_restricted: bool, postgres_tls_pending: bool = False) -> None:
    """Warn about every migration `update` applied that only takes effect once the server restarts."""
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

    `REQUIRED` (a PostgreSQL-only image) moves the data as part of the update; any other value leaves
    it on MongoDB. The image is pulled to check it; the install itself isn't changed.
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
    directory: Path,
    current: str,
    migrate_database: bool,
    options: MigrationOptions,
    update_path: tuple[str, ...] = (),
) -> MigrationOptions:
    """Print the migration's pre-flight summary, ask to go ahead and which PostgreSQL to use. Changes nothing.

    The global --yes doesn't answer: a non-interactive run goes ahead only with --migrate-database.
    An `update_path` of more than one step (through the waypoint) is shown first, and asked about once.

    Returns:
        `options` with the PostgreSQL chosen (local or external) and whether the cutover may delete
        what PostgreSQL holds from an earlier migration.

    Raises:
        typer.Exit: If the snapshot doesn't fit, the operator declines (0), or a non-interactive run
            lacks --migrate-database (1).
    """
    try:
        preflight(directory, options.snapshot_dir, previous_image=current, update_path=update_path)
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
        question = (
            f"Update through {version_label(update_path[1])} and move the data to PostgreSQL now?"
            if update_path
            else "Update and move the data to PostgreSQL now?"
        )
        if not echo.confirm(question, default=False, ignore_yes=True):
            echo.info("Update cancelled; nothing was changed.")
            raise typer.Exit(0)
    return _choose_postgres_target(directory, options)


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
    final: bool = True,
    *,
    services_changed: bool = False,
    server_was_running: bool = False,
) -> None:
    """Update a MongoDB install to a PostgreSQL-only image, moving its data (see `run_migration()`).

    Nightshift, when being added, is added only once the install is on PostgreSQL. `final` is false
    when the image is the waypoint and another update follows. Upgraded bundled services left the
    server stopped: a failed move of the data starts it again only if it ran before.

    Raises:
        typer.Exit: If the migration fails.
    """

    def finish(directory: Path) -> None:
        if nightshift_config is not None:
            add_nightshift_to_install(directory, nightshift_config)
        start_server(directory)
        reconcile_nightshift_running_state(directory)

    run_migration(
        directory,
        options,
        new_image=image,
        pull=not local_image,
        finish=finish,
        server_stopped=services_changed and server_was_running,
    )
    if final:
        echo.success("DeepFellow Server updated.")
    else:
        echo.success(f"DeepFellow Server's data moved to PostgreSQL on {version_label(image)}.")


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


def _restart_choice(services_changed: bool, server_was_running: bool) -> bool | None:
    """Return whether the update restarts the server, `None` to ask.

    Upgraded services left the server stopped: it is started again, without asking, only if it ran.
    """
    if not services_changed:
        return None
    return server_was_running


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
    """Update DeepFellow Server; on an install still on MongoDB, move its data to PostgreSQL too.

    A PostgreSQL-only version (0.43 on) requires the move; a version that still runs on MongoDB is
    updated to without it. A version newer than 0.43 has no tools to move it, so the install goes
    through the newest 0.43 release first: it moves the data there, then updates to that version.
    The bundled services are offered an upgrade to the versions this CLI bundles, run before the
    server image changes.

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
        migrate_database: Move the data to PostgreSQL without asking (needed when non-interactive).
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
    waypoint = _migration_waypoint(directory, image, local_image)
    support = (
        _waypoint_support(directory, waypoint, image)
        if waypoint is not None
        else _migration_support(directory, image, local_image)
    )
    _refuse_unknown_image_without_migration(image, support)
    migrating = support is ImageSupport.REQUIRED
    if migrate_database and support is not None and not migrating:
        echo.warning(
            f"{version_label(image)} still runs on MongoDB, so this update doesn't move the data and "
            "--migrate-database is ignored. An update to 0.43 or newer moves it."
        )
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
        update_path = (previous_image, waypoint, image) if waypoint is not None else ()
        migration_options = _confirm_migration(
            directory, previous_image, migrate_database, migration_options, update_path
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
        include_mongo=support is not None and not migrating,
        previous_image=previous_image,
        snapshot_dir=snapshot_dir,
        migration_follows=migrating,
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

    if migrating and waypoint is not None:
        _update_with_migration(
            directory,
            waypoint,
            False,
            nightshift_config,
            migration_options,
            final=False,
            services_changed=services_changed,
            server_was_running=server_was_running,
        )
        # `_update_image()` warns about a declined Nightshift, so unlike the single-step update below, not here.
        _update_from_waypoint(directory, waypoint, image)
        return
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
                _restart_choice(services_changed, server_was_running),
                postgres_tls_pending=postgres_tls_pending,
            )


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
            "Don't ask before moving the data of an install still on MongoDB to PostgreSQL as part of the update "
            "(a version newer than 0.43 is reached through 0.43). --yes doesn't answer that question: a "
            "non-interactive update that moves the data needs this flag."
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
