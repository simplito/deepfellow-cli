# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Options for ti."""

from pathlib import Path
from typing import Any

import typer

from deepfellow.common.defaults import DF_TI_DIRECTORY


def directory_option(
    help: str = "Directory of the DeepFellow Threat Intelligence installation.", **kwargs: Any
) -> Path:
    """typer.Option wrapper for the directory option in ti commands.

    The directory is not validated here: commands call `check_ti_directory`, which explains how to install TI.

    Args:
        help: Help message to display in --help.
        **kwargs: Passed to typer.Option.

    Returns:
        The directory option.
    """
    return typer.Option(
        DF_TI_DIRECTORY,
        "--directory",
        "--dir",
        envvar="DF_TI_DIRECTORY",
        help=help,
        **kwargs,
    )
