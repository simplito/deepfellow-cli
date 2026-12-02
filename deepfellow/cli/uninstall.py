# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Uninstall cli typer command."""

from pathlib import Path

import typer

from deepfellow.cli.utils.command_resolver import PACKAGE_NAME, resolve_cli_command
from deepfellow.common.defaults import (
    DF_DEEPFELLOW_DIRECTORY,
    DF_INFRA_DIRECTORY,
    DF_SERVER_DIRECTORY,
    DF_TI_DIRECTORY,
    DF_WORKSPACE_DIRECTORY,
)
from deepfellow.common.echo import echo
from deepfellow.common.state import state
from deepfellow.common.system import is_command_available, rmtree, run
from deepfellow.workspace.utils.install import read_existing_env
from deepfellow.workspace.utils.webhook import remove_webhook

app = typer.Typer()


def _build_uninstall_command() -> list[str] | None:
    """Build the uninstall command based on the detected installer."""
    if is_command_available("uv"):
        uv_tools = run(["uv", "tool", "list"], capture_output=True)
        if uv_tools and PACKAGE_NAME in uv_tools:
            return ["uv", "tool", "uninstall", PACKAGE_NAME]

    if is_command_available("pipx"):
        pipx_list = run(["pipx", "list"], capture_output=True)
        if pipx_list and PACKAGE_NAME in pipx_list:
            return ["pipx", "uninstall", PACKAGE_NAME]

    if is_command_available("pip3"):
        return ["pip3", "uninstall", PACKAGE_NAME, "-y"]

    if is_command_available("pip"):
        return ["pip", "uninstall", PACKAGE_NAME, "-y"]

    return None


def _down_docker_compose(directory: Path) -> None:
    """Run docker compose down -v in the given directory, skipping if Docker is unavailable."""
    if not is_command_available("docker"):
        echo.warning("Docker not available, skipping container cleanup.")
        return

    try:
        run(["docker", "compose", "down", "-v"], directory, quiet=True)
    except typer.Exit:
        echo.warning(f"Failed to remove containers in {directory.as_posix()}. They may still be running.")


def _resolve_prune(prune: bool) -> bool:
    """Determine whether pruning should proceed, prompting the user if needed.

    Returns True when the caller should prune data, False otherwise.
    Raises typer.Exit(0) when the user declines the safety confirmation.
    """
    do_prune = prune
    if not do_prune and not state.yes:
        # Opting in to data removal needs an explicit answer or --prune; --yes must not imply it,
        # and must not stall a scripted run on this question either, so it skips it (no pruning).
        do_prune = echo.confirm(
            "Also remove all DeepFellow data (threat intelligence, workspace, infra and server containers, volumes, "
            "and files)?",
            ignore_yes=True,
        )
    if do_prune and not echo.confirm("All DeepFellow data will be permanently deleted. Are you sure?"):
        raise typer.Exit(0)
    return do_prune


@app.command()
def uninstall(
    prune: bool = typer.Option(
        False,
        "--prune",
        help="Also remove all DeepFellow data (threat intelligence, workspace, infra and server containers, volumes, "
        "and files).",
    ),
) -> None:
    """Uninstall DeepFellow CLI."""
    cmd = resolve_cli_command("DF_UNINSTALL_COMMAND", _build_uninstall_command)
    if not cmd:
        echo.error("Unable to detect package manager. Uninstall manually: pip uninstall deepfellow-cli")
        raise typer.Exit(1)

    do_prune = _resolve_prune(prune)

    if not echo.confirm("This will uninstall the DeepFellow CLI. Are you sure?"):
        raise typer.Exit(0)

    if do_prune:
        if DF_INFRA_DIRECTORY.exists():
            echo.info("Pruning DeepFellow Infra...")
            _down_docker_compose(DF_INFRA_DIRECTORY)
            echo.success("DeepFellow Infra containers removed.")

        if DF_WORKSPACE_DIRECTORY.exists():
            # Before Server: removing the webhook endpoint needs a running Server.
            echo.info("Pruning DeepFellow Workspace...")
            env = read_existing_env(DF_WORKSPACE_DIRECTORY)
            _down_docker_compose(DF_WORKSPACE_DIRECTORY)
            remove_webhook(env)
            echo.success("DeepFellow Workspace containers removed.")

        if DF_SERVER_DIRECTORY.exists():
            echo.info("Pruning DeepFellow Server...")
            _down_docker_compose(DF_SERVER_DIRECTORY)
            echo.success("DeepFellow Server containers removed.")

        if DF_TI_DIRECTORY.exists():
            echo.info("Pruning DeepFellow Threat Intelligence...")
            _down_docker_compose(DF_TI_DIRECTORY)
            echo.success("DeepFellow Threat Intelligence containers removed.")

        if DF_DEEPFELLOW_DIRECTORY.exists():
            echo.info("Removing DeepFellow files...")
            rmtree(DF_DEEPFELLOW_DIRECTORY)
            echo.success("DeepFellow files removed.")

    echo.info("Uninstalling DeepFellow CLI...")
    run(cmd)
    echo.success("DeepFellow CLI uninstalled.")
