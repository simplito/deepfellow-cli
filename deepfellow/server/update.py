# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Start infra typer command."""

from dataclasses import replace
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
)
from deepfellow.common.docker import (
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
    get_newest_image_tag,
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
)
from deepfellow.server.utils.configure import NightshiftConfig
from deepfellow.server.utils.docker import (
    has_nightshift_service,
    reconcile_nightshift_running_state,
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
from deepfellow.server.utils.validation import check_server_directory

app = typer.Typer()

OPTIONAL_MIGRATION_NOTICE = (
    "DeepFellow Server on MongoDB is deprecated. From 0.43 it runs on PostgreSQL only, and `deepfellow server update` "
    "moves the data then. This version can move it now, right after the update (optional); "
    "`deepfellow server database check` tells whether the data is ready."
)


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


def _report_if_up_to_date(directory: Path, image: str, current: str, had_nightshift: bool) -> bool:
    """Return whether the server already runs `image` and has nothing else to update, telling the user so.

    Trusts the running container, not `.env` alone: `.env` may point at an image that failed to pull
    or was pulled but never started (restart declined). A legacy MongoDB install still needs the full
    update for its migration, even on the newest image.
    """
    up_to_date = (
        current == image
        and not is_legacy_mongo_install(directory)
        and get_running_service_image("server", directory) == image
    )
    if up_to_date:
        echo.success(f"DeepFellow Server is already up to date ({image.rsplit(':', 1)[-1]}).")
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
) -> None:
    """Update a MongoDB install to a PostgreSQL-only image, moving its data (see `run_migration()`).

    Nightshift, when being added, is added only once the install is on PostgreSQL.

    Raises:
        typer.Exit: If MongoDB's root account can't be switched first, or the migration fails.
    """
    # The migration keeps the MongoDB settings for a rollback; those of a local MongoDB need its own account.
    if is_legacy_mongo_install(directory) and not migrate_mongo_to_app_user(directory):
        echo.error(
            "The update stopped before moving the data: MongoDB still uses its root account for DeepFellow Server. "
            "DeepFellow Server still runs its previous version on MongoDB; fix the cause and run "
            "`deepfellow server update` again."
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
) -> None:
    """Update DeepFellow Server; on an install still on MongoDB, move its data to PostgreSQL too or offer to.

    A PostgreSQL-only version (0.43 on) requires the move; a version that can move the data but
    still runs on MongoDB (0.42) offers it, after the update.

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
        snapshot_dir: Directory for the MongoDB snapshot.
        postgres_url: `host:port` of an external PostgreSQL to move the data to; the default asks.
        postgres_port: Host port to publish a local PostgreSQL on.
        postgres_database_name: PostgreSQL database name, of the local or the external one.
        postgres_username: PostgreSQL username; generated for a local one when empty.
        postgres_password: PostgreSQL password; generated for a local one when empty.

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

    _sync_pull_policy(directory, local_image)
    ports_restricted = migrate_port_bindings(directory)
    record_legacy_db_backend(directory)
    postgres_tls_pending = add_postgres_tls_envs(directory)
    # Also when the image is up to date: the bundle's public CAs come from this CLI, and the CA may have changed
    server_service = load_compose_file(directory / DOCKER_COMPOSE_CONFIG_FILENAME)["services"].get("server", {})
    refresh_ca_trust_bundle(directory, server_service)

    if migrating:
        _update_with_migration(directory, image, local_image, nightshift_config, migration_options)
        if not had_nightshift and nightshift_config is None:
            warn_nightshift_declined()
        return

    up_to_date = (
        track_registry
        and not local_image
        and nightshift_config is None
        and not ports_restricted
        and not postgres_tls_pending
        and _report_if_up_to_date(directory, image, current, had_nightshift)
    )
    if not up_to_date:
        # The move needs the server restarted on the new image first: its start applies the MongoDB migrations.
        restart = True if optional_migration is not None else None
        _update_image(
            directory,
            image,
            current,
            local_image,
            nightshift_config,
            had_nightshift,
            ports_restricted,
            restart,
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
        DF_SERVER_SNAPSHOT_DIRECTORY, help="Directory for the MongoDB snapshot, kept after the migration."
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
) -> None:
    """Update DeepFellow Server."""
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
    )
