# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.ti.status import status


@mock.patch("deepfellow.ti.status.print_docker_status")
@mock.patch("deepfellow.ti.status.ti_running", return_value=True)
@mock.patch("deepfellow.ti.status.assert_docker")
def test_status_running_prints_docker_status(
    mock_assert_docker: Mock, mock_running: Mock, mock_print: Mock, tmp_path: Path
) -> None:
    (tmp_path / "compose.yaml").write_text("services: {}")

    status(directory=tmp_path)

    assert mock_running.call_args == mock.call(tmp_path)
    assert mock_print.call_args == mock.call(tmp_path, "ti")


@mock.patch("deepfellow.ti.status.echo")
@mock.patch("deepfellow.ti.status.print_docker_status")
@mock.patch("deepfellow.ti.status.ti_running", return_value=False)
@mock.patch("deepfellow.ti.status.assert_docker")
def test_status_not_running_tells_how_to_start(
    mock_assert_docker: Mock, mock_running: Mock, mock_print: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    (tmp_path / "compose.yaml").write_text("services: {}")

    status(directory=tmp_path)

    assert mock_print.call_count == 0
    assert mock_echo.info.call_args == mock.call(
        "DeepFellow Threat Intelligence is not running. Start it with 'ti start'."
    )


@mock.patch("deepfellow.ti.status.echo")
@mock.patch("deepfellow.ti.status.print_docker_status")
@mock.patch("deepfellow.ti.status.ti_running", return_value=None)
@mock.patch("deepfellow.ti.status.assert_docker")
def test_status_unknown_state_exits_with_error(
    mock_assert_docker: Mock, mock_running: Mock, mock_print: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    (tmp_path / "compose.yaml").write_text("services: {}")

    with pytest.raises(typer.Exit):
        status(directory=tmp_path)

    assert mock_print.call_count == 0
    assert mock_echo.error.call_args == mock.call(
        "Could not check whether DeepFellow Threat Intelligence is running; "
        f"run 'docker compose ps' in {tmp_path} to see why."
    )
