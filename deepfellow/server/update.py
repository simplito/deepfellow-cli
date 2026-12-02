# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Start infra typer command."""

from pathlib import Path
from typing import Annotated

import typer

from deepfellow.common.config import read_env_file_to_dict
from deepfellow.common.defaults import DB_BACKEND_MONGO, DF_SERVER_IMAGE_HUB, DOCKER_COMPOSE_CONFIG_FILENAME
from deepfellow.common.docker import (
    get_running_service_image,
    load_compose_file,
    refresh_ca_trust_bundle,
    save_compose_file,
)
from deepfellow.common.echo import echo
from deepfellow.common.env import env_set
from deepfellow.common.install import assert_docker
from deepfellow.common.registry import (
    assert_cli_compatible,
    assert_not_downgrade,
    get_newest_image_tag,
    require_local_image_tag,
    warn_version_check_skipped,
)
from deepfellow.common.system import run
from deepfellow.server.database.migrate import migrate_database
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
from deepfellow.server.utils.postgres_migration import get_db_backend, record_legacy_db_backend
from deepfellow.server.utils.validation import check_server_directory

app = typer.Typer()

MIGRATE_HINT = (
    "DeepFellow Server can now run on PostgreSQL; MongoDB is deprecated and from 0.43 `deepfellow server update` "
    "moves the data. Move this install's data from MongoDB now with `deepfellow server database migrate` (optional)."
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


def _warn_migrations_pending_restart(*, mongo_migrated: bool, ports_restricted: bool) -> None:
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


def _offer_postgres_migration(directory: Path, server_restarted: bool = True) -> None:
    """On an install still on MongoDB, point at the PostgreSQL migration and, interactively, offer to run it.

    `update` itself never changes the database backend. The migration is offered only when the
    server runs the current image: its startup migrates the MongoDB data, which the cutover requires.

    Args:
        directory: The server install directory.
        server_restarted: Whether the server runs the current image (restarted, or already up to date).
    """
    if get_db_backend(directory) != DB_BACKEND_MONGO:
        return
    echo.info(MIGRATE_HINT)
    if not server_restarted:
        echo.info("Restart DeepFellow Server on the new image (`deepfellow server restart`) before migrating.")
        return
    if echo.confirm("Migrate DeepFellow Server to PostgreSQL now?", default=False, ignore_yes=True):
        migrate_database(directory, confirmed=True)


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
) -> None:
    """Update DeepFellow Server."""
    check_server_directory(directory)
    assert_docker()
    # Validate mutual exclusive image and tag
    if tag and image is not None:
        raise typer.BadParameter("Only one if the `--tag` or `--image` options can be provided.")

    # Resolved and validated before the first question or write, so a refused image leaves the install untouched.
    values = read_env_file_to_dict(directory / ".env")
    track_registry = image is None and not tag
    current = str(values["df_server_image"])
    image = _resolve_image(image, tag, current, local_image, skip_version_check)

    # Every question about adding Nightshift/RabbitMQ is asked here, before anything is written or
    # pulled, so declining or aborting leaves the install as it was.
    had_nightshift = has_nightshift_service(directory)
    nightshift_config = resolve_nightshift_addition(
        directory, nightshift, rabbitmq_url, rabbitmq_username, rabbitmq_password
    )

    _sync_pull_policy(directory, local_image)
    ports_restricted = migrate_port_bindings(directory)
    record_legacy_db_backend(directory)
    # Also when the image is up to date: the bundle's public CAs come from this CLI, and the CA may have changed
    server_service = load_compose_file(directory / DOCKER_COMPOSE_CONFIG_FILENAME)["services"].get("server", {})
    refresh_ca_trust_bundle(directory, server_service)

    if (
        track_registry
        and not local_image
        and nightshift_config is None
        and not ports_restricted
        and _report_if_up_to_date(directory, image, current, had_nightshift)
    ):
        _offer_postgres_migration(directory)
        return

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
    restarted = echo.confirm("Do you want to restart the server?", default=True)
    if restarted:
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
        _warn_migrations_pending_restart(mongo_migrated=mongo_migrated, ports_restricted=ports_restricted)

    if not has_nightshift:
        warn_nightshift_declined()

    _offer_postgres_migration(directory, server_restarted=restarted)
