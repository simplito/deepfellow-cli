# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Ti status typer command."""

from pathlib import Path

import typer

from deepfellow.common.defaults import TI_APP_SERVICE
from deepfellow.common.docker import print_docker_status
from deepfellow.common.echo import echo
from deepfellow.common.install import assert_docker
from deepfellow.ti.utils.docker import ti_running
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.utils.validation import check_ti_directory

app = typer.Typer()


@app.command()
def status(directory: Path = directory_option("DeepFellow Threat Intelligence directory.")) -> None:
    """Show DeepFellow Threat Intelligence status."""
    check_ti_directory(directory)
    assert_docker()
    echo.debug("Showing DeepFellow Threat Intelligence status")
    running = ti_running(directory)
    if running is None:
        echo.error(
            "Could not check whether DeepFellow Threat Intelligence is running; "
            f"run 'docker compose ps' in {directory} to see why."
        )
        raise typer.Exit(1)
    if not running:
        echo.info("DeepFellow Threat Intelligence is not running. Start it with 'ti start'.")
        return
    print_docker_status(directory, TI_APP_SERVICE)
