# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Restart ti typer command."""

from pathlib import Path

import typer

from deepfellow.common.echo import echo
from deepfellow.common.install import assert_docker
from deepfellow.ti.utils.docker import start_ti, stop_ti, ti_url
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.utils.validation import check_ti_directory

app = typer.Typer()


@app.command()
def restart(directory: Path = directory_option("DeepFellow Threat Intelligence directory.")) -> None:
    """Restart DeepFellow Threat Intelligence."""
    check_ti_directory(directory)
    assert_docker()
    echo.info("Restarting DeepFellow Threat Intelligence.")
    stop_ti(directory)
    start_ti(directory)
    echo.info(f"DeepFellow Threat Intelligence restarted on {ti_url(directory)}")
