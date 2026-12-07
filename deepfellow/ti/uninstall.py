# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Uninstall ti typer command."""

from pathlib import Path

import typer

from deepfellow.common.defaults import DOCKER_COMPOSE_CONFIG_FILENAME
from deepfellow.common.echo import echo
from deepfellow.common.install import assert_docker
from deepfellow.common.system import run
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.utils.server import warn_server_blocks_without_ti

app = typer.Typer()


@app.command()
def uninstall(directory: Path = directory_option("DeepFellow Threat Intelligence directory.")) -> None:
    """Remove the DeepFellow Threat Intelligence container; its plugins, workflows, compose.yaml and .env are kept."""
    if not (directory / DOCKER_COMPOSE_CONFIG_FILENAME).is_file():
        echo.info(
            f"DeepFellow Threat Intelligence is already uninstalled (no {DOCKER_COMPOSE_CONFIG_FILENAME} in "
            f"{directory})."
        )
        return

    assert_docker()
    echo.info("Turning off DeepFellow Threat Intelligence.")
    run(["docker", "compose", "down", "--remove-orphans"], directory, quiet=True)
    echo.success(
        "DeepFellow Threat Intelligence uninstalled. Kept: its plugins and workflows (Docker volumes), "
        f"{directory / '.env'} and {directory / DOCKER_COMPOSE_CONFIG_FILENAME}."
    )
    warn_server_blocks_without_ti("Turn the guards off with 'ti disconnect'.")
