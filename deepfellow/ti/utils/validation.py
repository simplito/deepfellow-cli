# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Validation for ti commands."""

from pathlib import Path

import typer

from deepfellow.common.defaults import DOCKER_COMPOSE_CONFIG_FILENAME
from deepfellow.common.echo import Echo, echo


def check_ti_directory(directory: Path, console: Echo | None = None) -> None:
    """Exit when `directory` does not hold a DeepFellow Threat Intelligence installation.

    Args:
        directory: TI install directory.
        console: Console to print the error to; `echo` when not given.

    Raises:
        typer.Exit: When the directory or its compose file is missing.
    """
    if not (directory / DOCKER_COMPOSE_CONFIG_FILENAME).is_file():
        (console or echo).error(
            f"No DeepFellow Threat Intelligence installation found in {directory}. Run 'ti install' first."
        )
        raise typer.Exit(1)
