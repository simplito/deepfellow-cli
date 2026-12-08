# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""ti workflows update command."""

from pathlib import Path

import typer

from deepfellow.common.echo import echo
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.workflows.utils import (
    ADMIN_API_KEY,
    UPLOAD_TIMEOUT_SECONDS,
    describe_workflow,
    ti_request,
    workflow_path,
)

app = typer.Typer()


@app.command()
def update(
    name: str = typer.Argument(..., help="Name of the workflow; the definition must declare the same name."),
    file: Path = typer.Argument(
        ..., exists=True, dir_okay=False, readable=True, help="YAML or JSON file with the workflow definition."
    ),
    directory: Path = directory_option(),
) -> None:
    """Replace an uploaded workflow, or create it when the name is free."""
    response = ti_request(
        directory,
        "PUT",
        workflow_path(name),
        ADMIN_API_KEY,
        content=file.read_bytes(),
        timeout=UPLOAD_TIMEOUT_SECONDS,
    )

    echo.success(f"Workflow {describe_workflow(response.json())} saved.")
