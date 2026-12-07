# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Prune ti typer command."""

from pathlib import Path

import typer

from deepfellow.common.defaults import DOCKER_COMPOSE_CONFIG_FILENAME
from deepfellow.common.echo import echo
from deepfellow.common.install import assert_docker
from deepfellow.common.system import rmtree, run
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.utils.server import warn_server_blocks_without_ti

app = typer.Typer()


@app.command()
def prune(directory: Path = directory_option("DeepFellow Threat Intelligence directory.")) -> None:
    """Remove DeepFellow Threat Intelligence: container, plugin and workflow volumes, and files with API keys."""
    if not directory.is_dir():
        echo.info(f"DeepFellow Threat Intelligence is already pruned (no {directory}).")
        return

    if (directory / DOCKER_COMPOSE_CONFIG_FILENAME).is_file():
        assert_docker()
        echo.info("Removing DeepFellow Threat Intelligence container and volumes.")
        run(["docker", "compose", "down", "-v", "--remove-orphans"], directory, quiet=True)

    echo.info("Removing DeepFellow Threat Intelligence files.")
    rmtree(directory)
    echo.success("DeepFellow Threat Intelligence pruned.")
    warn_server_blocks_without_ti(
        "Turn the guards off with 'ti disconnect', or run 'ti connect' again after you reinstall TI, since the "
        "reinstall makes a new TI_API_KEY."
    )
