# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""ti workflows remove command."""

from pathlib import Path

import typer
from rich.markup import escape

from deepfellow.common.echo import echo
from deepfellow.common.state import state
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.workflows.utils import ADMIN_API_KEY, ti_request, workflow_path

app = typer.Typer()


@app.command()
def remove(
    name: str = typer.Argument(..., help="Name of an uploaded workflow."),
    force: bool = typer.Option(False, "--force", help="Remove without asking."),
    directory: Path = directory_option(),
) -> None:
    """Remove an uploaded workflow; a built-in workflow of the same name runs again."""
    if not force:
        ti_request(directory, "GET", workflow_path(name, "/source"), ADMIN_API_KEY)
        if not echo.confirm(f"Remove workflow '{escape(name)}'?", default=False, ignore_yes=True):
            echo.info("Nothing was removed. Pass --force to remove without asking.")
            raise typer.Exit(1 if state.non_interactive else 0)

    ti_request(directory, "DELETE", workflow_path(name), ADMIN_API_KEY)

    echo.success(
        f"Workflow '{escape(name)}' removed. If it replaced a built-in workflow of the same name, that one runs again."
    )
