# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Uninstall server typer command."""

from pathlib import Path

import typer

from deepfellow.common.config import read_env_file_to_dict, save_env_file
from deepfellow.common.defaults import DB_BACKEND_MONGO, DB_BACKEND_POSTGRES, DF_SERVER_SNAPSHOT_DIRECTORY
from deepfellow.common.docker import resolve_compose_volume_name
from deepfellow.common.echo import echo
from deepfellow.common.install import assert_docker
from deepfellow.common.state import state
from deepfellow.common.system import rmtree, run
from deepfellow.server.utils.configure import kept_volume_credentials_file
from deepfellow.server.utils.options import directory_option, get_default_server_directory, set_default_server_directory
from deepfellow.server.utils.postgres_migration import (
    MONGO_ROLLBACK_ENV,
    POSTGRES_ROLLBACK_ENV,
    kept_database_volumes,
)
from deepfellow.server.utils.service_upgrade import RESTORE_FILE, unfinished_upgrade
from deepfellow.server.utils.systemd import remove_nightshift_timers
from deepfellow.server.utils.validation import check_server_directory

app = typer.Typer()


def _clear_stored_server_url(server_url: str | None) -> None:
    """Remove the CLI's default Server URL if it points at the uninstalled server.

    `server install` stores the local server's URL in the CLI config; left behind, it would make
    Server API commands call a server that no longer exists. Removed rather than emptied, so the
    next `server install` or URL prompt stores a fresh one without asking.

    Args:
        server_url: `DF_SERVER_URL` of the uninstalled server, as read from its `.env`.
    """
    if not server_url or state.cli_config.get("df_server_url") != server_url:
        return
    try:
        save_env_file(state.cli_config_file, {}, docker_note=False, quiet=True, remove=("DF_SERVER_URL",))
    except OSError as exc:
        echo.warning(
            f"Server removed, but could not clear DF_SERVER_URL from {state.cli_config_file}: {exc}. Edit it manually."
        )
        return
    state.cli_config.pop("df_server_url", None)


def _keep_database_volume_credentials(directory: Path, keep_dir: Path = DF_SERVER_SNAPSHOT_DIRECTORY) -> None:
    """Save the credentials of a local backend's data volume a migration or rollback left behind.

    That volume is no longer a service volume of the install, so uninstalling never removes it,
    while its credentials (in `<backend>-rollback.env`) would go with the install directory. They
    are copied (`0600`) to `keep_dir`, by default the snapshot directory, which uninstalling keeps.
    """
    rollback_envs = {DB_BACKEND_MONGO: MONGO_ROLLBACK_ENV, DB_BACKEND_POSTGRES: POSTGRES_ROLLBACK_ENV}
    # An external database has no volume left behind; its credentials stay with the install.
    for backend in kept_database_volumes(directory):
        rollback_file = directory / rollback_envs[backend]
        volume_name = resolve_compose_volume_name(directory, backend) or backend
        kept_file = kept_volume_credentials_file(volume_name, keep_dir)
        try:
            keep_dir.mkdir(parents=True, exist_ok=True)
            kept_file.unlink(missing_ok=True)
            kept_file.touch(mode=0o600)
            kept_file.write_bytes(rollback_file.read_bytes())
        except OSError as exc:
            echo.warning(f"Unable to keep the credentials of the {backend} data volume '{volume_name}': {exc}")
            continue
        echo.warning(
            f"The {backend} data volume '{volume_name}' kept from a database migration is not removed; its "
            f"credentials are saved in {kept_file.as_posix()}. Remove both with `docker volume rm {volume_name}` "
            "and by deleting that file once the data is no longer needed."
        )


def _warn_unfinished_service_upgrade(directory: Path) -> None:
    """Warn that the record of an unfinished upgrade of the bundled services goes with the install directory.

    The record is what keeps the install from starting on their half-upgraded volumes, which uninstalling keeps.
    """
    record = unfinished_upgrade(directory)
    if record is None:
        return
    backup = record.get("backup_directory")
    echo.warning(
        "The upgrade of the bundled services of this install is unfinished: their Docker volumes, which uninstalling "
        "keeps, may hold half-upgraded data, and an install in this directory again refuses to start on them."
        + (
            f" The data from before the upgrade is kept in {backup}; {RESTORE_FILE} there says how to bring it back."
            if backup
            else ""
        )
    )


@app.command()
def uninstall(
    directory: Path = directory_option("DeepFellow Server directory."),
) -> None:
    """Uninstall DeepFellow Server."""
    echo.info("Uninstalling DeepFellow Server.")
    check_server_directory(directory)
    assert_docker()
    _warn_unfinished_service_upgrade(directory)

    echo.info("Turning off DeepFellow Server.")
    run(["docker", "compose", "rm", "-s", "-f"], directory, quiet=True)

    echo.info("Removing Nightshift systemd timers, if any.")
    remove_nightshift_timers(directory)

    server_url = read_env_file_to_dict(directory / ".env").get("df_server_url")

    _keep_database_volume_credentials(directory)

    echo.info("Removing DeepFellow Server files.")
    rmtree(directory)

    _clear_stored_server_url(server_url if isinstance(server_url, str) else None)

    old_default_server_dir = get_default_server_directory()

    if old_default_server_dir.resolve() == directory.resolve():
        set_default_server_directory("", True)

    echo.success("DeepFellow Server uninstalled.")
