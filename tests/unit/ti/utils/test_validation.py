# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.ti.utils.validation import check_ti_directory


@mock.patch("deepfellow.ti.utils.validation.echo")
def test_check_ti_directory_without_compose_file_exits(mock_echo: Mock, tmp_path: Path) -> None:
    with pytest.raises(typer.Exit):
        check_ti_directory(tmp_path)

    assert mock_echo.error.call_args == mock.call(
        f"No DeepFellow Threat Intelligence installation found in {tmp_path}. Run 'ti install' first."
    )


def test_check_ti_directory_missing_directory_exits(tmp_path: Path) -> None:
    with pytest.raises(typer.Exit):
        check_ti_directory(tmp_path / "missing")


def test_check_ti_directory_with_compose_file_passes(tmp_path: Path) -> None:
    (tmp_path / "compose.yaml").write_text("services: {}")

    check_ti_directory(tmp_path)
