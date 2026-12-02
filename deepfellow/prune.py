# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Top-level prune command for a full DeepFellow teardown."""

from pathlib import Path

import typer

from deepfellow.cli.uninstall import _build_uninstall_command, _down_docker_compose
from deepfellow.cli.utils.command_resolver import resolve_cli_command
from deepfellow.common.defaults import (
    DF_DEEPFELLOW_DIRECTORY,
    DF_INFRA_DIRECTORY,
    DF_TI_DIRECTORY,
    DF_WORKSPACE_DIRECTORY,
)
from deepfellow.common.echo import echo
from deepfellow.common.system import rmtree, run
from deepfellow.server.utils.options import get_default_server_directory
from deepfellow.workspace.utils.install import read_existing_env
from deepfellow.workspace.utils.webhook import remove_webhook

app = typer.Typer()


def _prune_service(name: str, directory: Path) -> None:
    """Tear down one service: docker compose down -v then remove its directory.

    Tolerates a missing installation by skipping the step instead of aborting.

    Args:
        name: Human-readable service name, e.g. "Server" or "Infra".
        directory: Service installation directory to remove.
    """
    if not directory.exists():
        echo.info(f"DeepFellow {name} not installed, skipping.")
        return

    echo.info(f"Pruning DeepFellow {name}...")
    _down_docker_compose(directory)
    rmtree(directory)
    echo.success(f"DeepFellow {name} removed.")


def _prune_workspace(directory: Path) -> None:
    """Tear Workspace down like any other service, then remove its Server webhook.

    The webhook is removed only after the stack is stopped, so a failed teardown does not leave Workspace running
    without Server notifications. Must run before Server is pruned: removing the webhook endpoint needs a running
    Server.

    Args:
        directory: Workspace installation directory.
    """
    env = read_existing_env(directory) if directory.is_dir() else None
    _prune_service("Workspace", directory)
    if env is not None:
        remove_webhook(env)


@app.command()
def prune() -> None:
    """Remove everything: DeepFellow Workspace, Server, Threat Intelligence, Infra, the CLI, and ~/.deepfellow/.

    Resolves the uninstall command and configured server directory up front, before
    the steps that wipe the config holding them. Package removal runs last because it
    deletes the running script.
    """
    cmd = resolve_cli_command("DF_UNINSTALL_COMMAND", _build_uninstall_command)

    if not echo.confirm("This will permanently remove all DeepFellow data and uninstall the CLI. Are you sure?"):
        raise typer.Exit(0)

    server_directory = get_default_server_directory()

    # Users of a service go before it: Workspace uses Server, Server uses TI, and TI uses Infra.
    _prune_workspace(DF_WORKSPACE_DIRECTORY)
    _prune_service("Server", server_directory)
    _prune_service("Threat Intelligence", DF_TI_DIRECTORY)
    _prune_service("Infra", DF_INFRA_DIRECTORY)

    if DF_DEEPFELLOW_DIRECTORY.exists():
        echo.info("Removing remaining DeepFellow files...")
        rmtree(DF_DEEPFELLOW_DIRECTORY)
        echo.success("DeepFellow files removed.")

    if not cmd:
        echo.warning("Unable to detect package manager. Uninstall manually: pip uninstall deepfellow-cli")
        return

    echo.info("Uninstalling DeepFellow CLI...")
    run(cmd)
    echo.success("DeepFellow CLI uninstalled.")
