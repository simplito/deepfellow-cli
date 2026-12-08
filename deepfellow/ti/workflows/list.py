# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""ti workflows list command."""

from pathlib import Path
from typing import Any

import typer
from rich.markup import escape

from deepfellow.common.echo import echo
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.workflows.utils import API_KEY, ti_request

app = typer.Typer()


def _format_workflow(workflow: dict[str, Any]) -> str:
    """Format a single workflow entry as readable ``key: value`` lines."""
    return escape("\n".join(f"{key}: {workflow.get(key)}" for key in ("name", "version", "steps")))


@app.command()
def list(directory: Path = directory_option()) -> None:
    """Display the workflows DeepFellow Threat Intelligence runs, built-in and uploaded."""
    workflows = ti_request(directory, "GET", "", API_KEY).json()["workflows"]

    if not workflows:
        echo.info("No workflows.")
        return

    echo.info("\n\n".join(_format_workflow(workflow) for workflow in workflows))
