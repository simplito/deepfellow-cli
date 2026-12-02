# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Start ti typer command."""

from pathlib import Path

import typer

from deepfellow.common.echo import echo
from deepfellow.common.install import assert_docker
from deepfellow.ti.utils.docker import start_ti, ti_url
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.utils.validation import check_ti_directory

app = typer.Typer()


@app.command()
def start(directory: Path = directory_option("DeepFellow Threat Intelligence directory.")) -> None:
    """Start DeepFellow Threat Intelligence."""
    check_ti_directory(directory)
    assert_docker()
    start_ti(directory)
    echo.info(f"DeepFellow Threat Intelligence started on {ti_url(directory)}")
