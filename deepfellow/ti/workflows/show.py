# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""ti workflows show command."""

from pathlib import Path

import typer

from deepfellow.common.echo import echo
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.workflows.utils import ADMIN_API_KEY, ti_request, workflow_path

app = typer.Typer()


@app.command()
def show(
    name: str = typer.Argument(..., help="Name of an uploaded workflow."),
    directory: Path = directory_option(),
) -> None:
    """Display the definition of an uploaded workflow."""
    source = ti_request(directory, "GET", workflow_path(name, "/source"), ADMIN_API_KEY).json()["source"]

    echo.file.write(source if source.endswith("\n") else f"{source}\n")
