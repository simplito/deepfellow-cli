# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Prune server command."""

from pathlib import Path

import typer

from deepfellow.common.docker import DockerError, remove_volume, resolve_compose_volume_name, volume_exists
from deepfellow.common.echo import echo
from deepfellow.common.install import assert_docker
from deepfellow.common.system import rmtree, run
from deepfellow.server.utils.options import directory_option, get_default_server_directory, set_default_server_directory
from deepfellow.server.utils.postgres_migration import kept_database_volumes
from deepfellow.server.utils.systemd import remove_nightshift_timers
from deepfellow.server.utils.validation import check_server_directory

app = typer.Typer()


def _remove_kept_database_volumes(directory: Path) -> None:
    """Remove the data volumes a database migration or rollback left behind.

    `docker compose down -v` doesn't, since they are no longer service volumes of the install, and
    their only credentials (`<backend>-rollback.env`) go with the install directory. A failure only warns.
    """
    for backend in kept_database_volumes(directory):
        volume_name = resolve_compose_volume_name(directory, backend)
        if volume_name is None or not volume_exists(volume_name):
            continue
        echo.info(f"Removing the {backend} data volume '{volume_name}' kept from a database migration.")
        try:
            remove_volume(volume_name)
        except DockerError as exc:
            echo.warning(
                f"Unable to remove the {backend} data volume '{volume_name}' - remove it with "
                f"`docker volume rm {volume_name}`: {exc}"
            )


@app.command()
def prune(
    directory: Path = directory_option("DeepFellow Server directory."),
) -> None:
    """Remove all DeepFellow Server containers, volumes, and files."""
    echo.info("Pruning DeepFellow Server.")
    check_server_directory(directory)
    assert_docker()

    echo.info("Removing DeepFellow Server containers and volumes.")
    run(["docker", "compose", "down", "-v"], directory, quiet=True)
    _remove_kept_database_volumes(directory)

    echo.info("Removing Nightshift systemd timers, if any.")
    remove_nightshift_timers(directory)

    echo.info("Removing DeepFellow Server files.")
    rmtree(directory)

    old_default_server_dir = get_default_server_directory()

    if old_default_server_dir.resolve() == directory.resolve():
        set_default_server_directory("", True)

    echo.success("DeepFellow Server pruned.")
