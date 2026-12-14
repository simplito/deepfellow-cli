# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Top-level update command for all DeepFellow components."""

import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any

import typer

from deepfellow.cli.update import update as update_cli
from deepfellow.common.defaults import (
    DF_INFRA_DIRECTORY,
    DF_POSTGRES_DB,
    DF_POSTGRES_PORT,
    DF_POSTGRES_URL,
    DF_SERVER_SNAPSHOT_DIRECTORY,
    DOCKER_COMPOSE_CONFIG_FILENAME,
)
from deepfellow.common.docker import load_compose_file
from deepfellow.common.echo import echo
from deepfellow.common.exceptions import InstallError, translate_to_install_error
from deepfellow.common.state import state
from deepfellow.common.system import run
from deepfellow.infra.update import update as update_infra
from deepfellow.server.update import update_server
from deepfellow.server.utils.options import get_default_server_directory

app = typer.Typer()


class UpdateStepsError(Exception):
    """Raised when the infra/server steps run in a new process fail or the process can't be started."""


def _uses_local_image(directory: Path, service: str) -> bool:
    """Return whether `service` in `directory`'s compose file is pinned to a local image.

    A `pull_policy: never` on the service means the user deliberately installed it with
    `--local-image`, pointing it at an image only they built. `update`'s own `local_image=False`
    would otherwise strip that pin and overwrite it with the registry image.
    """
    compose = load_compose_file(directory / DOCKER_COMPOSE_CONFIG_FILENAME)
    return compose.get("services", {}).get(service, {}).get("pull_policy") == "never"


def _run_step(step: Callable[[], None]) -> bool:
    """Run one update step, swallowing the InstallError it raises on failure.

    The underlying command has already reported the specific error via echo before raising;
    `translate_to_install_error` catches it (and any other typer/Docker/OSError failure, even
    in `--debug` mode) so a single failing component (e.g. Docker not running for Infra) can't
    abort the rest of `update`. Returns whether the step succeeded.
    """
    try:
        translate_to_install_error(step)()
    except InstallError as exc:
        echo.error(str(exc))
        return False
    return True


@dataclass(frozen=True)
class ServerMigrationOptions:
    """The `server update` options for moving a server still on MongoDB to PostgreSQL, and for its bundled services."""

    migrate_database: bool = False
    wipe_postgres: bool = False
    allow_drift: bool = False
    skip_unmappable: bool = False
    snapshot_dir: Path = DF_SERVER_SNAPSHOT_DIRECTORY
    postgres_url: str = DF_POSTGRES_URL
    postgres_port: int = DF_POSTGRES_PORT
    postgres_database_name: str = DF_POSTGRES_DB
    postgres_username: str = ""
    postgres_password: str = ""
    skip_service_upgrade: bool = False

    def flags(self) -> list[str]:
        """Return them as options of `deepfellow update`, for a new process; the PostgreSQL ones only when given."""
        flags = ["--migrate-database"] if self.migrate_database else []
        flags += ["--wipe-postgres"] if self.wipe_postgres else []
        flags += ["--allow-drift"] if self.allow_drift else []
        flags += ["--skip-unmappable"] if self.skip_unmappable else []
        flags += ["--skip-service-upgrade"] if self.skip_service_upgrade else []
        flags += ["--snapshot-dir", self.snapshot_dir.as_posix()]
        for option, value, default in (
            ("--postgres-url", self.postgres_url, DF_POSTGRES_URL),
            ("--postgres-port", str(self.postgres_port), str(DF_POSTGRES_PORT)),
            ("--postgres-database-name", self.postgres_database_name, DF_POSTGRES_DB),
            ("--postgres-username", self.postgres_username, ""),
            ("--postgres-password", self.postgres_password, ""),
        ):
            if value != default:
                flags += [option, value]
        return flags

    def server_update_kwargs(self) -> dict[str, Any]:
        """Return them as keyword arguments of `update_server()`."""
        return asdict(self)


def _update_components(migration: ServerMigrationOptions | None = None) -> bool:
    """Update Infra and Server in this process; return whether every attempted step succeeded."""
    migration = migration or ServerMigrationOptions()
    ok = True
    if DF_INFRA_DIRECTORY.is_dir():
        if _uses_local_image(DF_INFRA_DIRECTORY, "infra"):
            echo.info("DeepFellow Infra uses a locally built image, skipping.")
        else:
            ok = _run_step(
                lambda: update_infra(
                    directory=DF_INFRA_DIRECTORY,
                    image=None,
                    local_image=False,
                    tag=None,
                    skip_version_check=False,
                )
            )
    else:
        echo.info("DeepFellow Infra not installed, skipping.")

    # This command has no Nightshift options, so when unattended (non-interactive without `--yes`)
    # it skips adding Nightshift to a server install without it - `server update` then warns.
    nightshift = False if state.non_interactive and not state.yes else None
    server_directory = get_default_server_directory()
    if server_directory.is_dir():
        if _uses_local_image(server_directory, "server"):
            echo.info("DeepFellow Server uses a locally built image, skipping.")
        else:
            ok = (
                _run_step(
                    lambda: update_server(server_directory, nightshift=nightshift, **migration.server_update_kwargs())
                )
                and ok
            )
    else:
        echo.info("DeepFellow Server not installed, skipping.")

    return ok


def _global_flags() -> list[str]:
    """Return this invocation's global options, to be placed before the subcommand of a new `deepfellow` process."""
    flags = []
    if state.debug:
        flags.append("--debug")
    if state.yes:
        flags.append("--yes")
    if state.non_interactive:
        flags.append("--non-interactive")
    flags.extend(["--config", str(state.cli_config_file), "--secrets", str(state.cli_secrets_file)])
    return flags


def _update_components_in_new_process(executable: str, migration: ServerMigrationOptions) -> bool:
    """Run `deepfellow update --skip-cli` as a new process; return whether every step succeeded.

    The process inherits the terminal (nothing is captured), so its prompts and errors show as usual.
    When it can't be started at all, the steps run in this process instead, with the previous CLI version.
    """
    try:
        run([executable, *_global_flags(), "update", "--skip-cli", *migration.flags()], raises=UpdateStepsError)
    except UpdateStepsError as exc:
        # `run()` chains the original failure: an OSError means the process never started.
        if isinstance(exc.__cause__, OSError):
            echo.warning(
                f"Couldn't run the updated CLI ({executable}: {exc}) - "
                "updating Infra and Server with the previous CLI version."
            )
            return _update_components(migration)
        echo.error(
            f"Updating Infra and Server with the updated CLI ({executable}) failed, see the output above. "
            "Retry with `deepfellow update --skip-cli`."
        )
        return False
    return True


@app.command()
def update(
    skip_cli: Annotated[
        bool, typer.Option("--skip-cli", hidden=True, help="Skip the CLI update and only update Infra and Server.")
    ] = False,
    migrate_database: Annotated[
        bool,
        typer.Option(
            "--migrate-database",
            help=(
                "Don't ask before moving the data of a Server still on MongoDB to PostgreSQL as part of the update "
                "(a version newer than 0.43 is reached through 0.43). --yes doesn't answer that question: a "
                "non-interactive update that moves the data needs this flag."
            ),
        ),
    ] = False,
    wipe_postgres: Annotated[
        bool,
        typer.Option(
            "--wipe-postgres",
            help="Don't ask: let that move delete what PostgreSQL holds from an earlier one (e.g. one rolled back).",
        ),
    ] = False,
    allow_drift: Annotated[
        bool,
        typer.Option(
            "--allow-drift",
            help=(
                "On a Server still on MongoDB: migrate even if MongoDB changed since the snapshot "
                "(those changes are left out)."
            ),
        ),
    ] = False,
    skip_unmappable: Annotated[
        bool,
        typer.Option(
            "--skip-unmappable",
            help=(
                "On a Server still on MongoDB: migrate even if some documents can't be mapped to PostgreSQL "
                "(they're skipped)."
            ),
        ),
    ] = False,
    snapshot_dir: Annotated[
        Path,
        typer.Option(
            help=(
                "Directory for the Server's MongoDB snapshot, kept after the migration, and for the backups of its "
                "bundled services (in service-backups/, kept after their upgrade)."
            )
        ),
    ] = DF_SERVER_SNAPSHOT_DIRECTORY,
    postgres_url: Annotated[
        str,
        typer.Option(
            help=(
                "On a Server still on MongoDB: host:port of an external PostgreSQL to move the data to. "
                "Default: asks whether to add a local one."
            )
        ),
    ] = DF_POSTGRES_URL,
    postgres_port: Annotated[
        int, typer.Option(help="Host port to publish the Server's local PostgreSQL on.")
    ] = DF_POSTGRES_PORT,
    postgres_database_name: Annotated[
        str, typer.Option(help="The name of the Server's PostgreSQL database to use")
    ] = DF_POSTGRES_DB,
    postgres_username: Annotated[str, typer.Option(help="Username for the Server's PostgreSQL")] = "",
    postgres_password: Annotated[str, typer.Option(help="Password for the Server's PostgreSQL")] = "",
    skip_service_upgrade: Annotated[
        bool,
        typer.Option(
            "--skip-service-upgrade",
            help=(
                "Keep the Server's bundled services (Qdrant, Milvus, MongoDB, FalkorDB, RabbitMQ) on their versions. "
                "Without it, they're offered an upgrade to the versions this CLI bundles, backed up first (--yes "
                "accepts it; non-interactive, they're upgraded only with --yes). An unfinished upgrade can't be "
                "skipped."
            ),
        ),
    ] = False,
) -> None:
    """Update DeepFellow CLI, Infra, and Server.

    The CLI is always updated. Infra and Server are updated only if installed locally
    (their directory exists); a missing component is skipped rather than treated as an
    error. A component pinned to a locally built image (`pull_policy: never`, set by its
    own `--local-image` install/update) is also skipped, rather than overwritten with the
    registry image. If any attempted step fails, `update` exits with a non-zero status
    after still attempting the remaining steps. A Server still on MongoDB is moved to
    PostgreSQL as `deepfellow server update` does it, with the same options, and its bundled
    services are offered their upgrade as there.
    """
    migration = ServerMigrationOptions(
        migrate_database=migrate_database,
        wipe_postgres=wipe_postgres,
        allow_drift=allow_drift,
        skip_unmappable=skip_unmappable,
        snapshot_dir=snapshot_dir.expanduser().absolute(),
        postgres_url=postgres_url,
        postgres_port=postgres_port,
        postgres_database_name=postgres_database_name,
        postgres_username=postgres_username,
        postgres_password=postgres_password,
        skip_service_upgrade=skip_service_upgrade,
    )
    # Modules imported by this process stay at the version from before the CLI updated itself,
    # so after a successful CLI update the Infra and Server steps run in a new `deepfellow`
    # process (`update --skip-cli`) with the updated code. They run in this process when the CLI
    # update failed or the `deepfellow` executable can't be found or started.
    if skip_cli:
        if not _update_components(migration):
            raise typer.Exit(1)
        return

    cli_ok = _run_step(update_cli)
    executable = shutil.which("deepfellow") if cli_ok else None
    if executable is not None:
        echo.debug(f"Running the Infra and Server update with the updated CLI: {executable}")
        ok = _update_components_in_new_process(executable, migration)
    else:
        if cli_ok:
            echo.warning(
                "The updated `deepfellow` isn't on PATH - updating Infra and Server with the previous CLI version."
            )
        ok = _update_components(migration) and cli_ok

    if not ok:
        raise typer.Exit(1)
