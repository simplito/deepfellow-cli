# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Stop ti typer command."""

from pathlib import Path

import typer

from deepfellow.common.echo import echo
from deepfellow.common.install import assert_docker
from deepfellow.ti.utils.docker import stop_ti
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.utils.server import warn_server_blocks_without_ti
from deepfellow.ti.utils.validation import check_ti_directory

app = typer.Typer()


@app.command()
def stop(directory: Path = directory_option("DeepFellow Threat Intelligence directory.")) -> None:
    """Stop DeepFellow Threat Intelligence; its container, plugins and workflows are kept."""
    check_ti_directory(directory)
    assert_docker()
    echo.debug("Stopping DeepFellow Threat Intelligence")
    stop_ti(directory)
    echo.success("DeepFellow Threat Intelligence is stopped.")
    warn_server_blocks_without_ti("Start TI again with 'ti start', or turn the guards off with 'ti disconnect'.")
