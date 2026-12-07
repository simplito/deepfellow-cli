# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.ti.stop import stop


@mock.patch("deepfellow.ti.stop.warn_server_blocks_without_ti")
@mock.patch("deepfellow.ti.stop.echo")
@mock.patch("deepfellow.ti.stop.stop_ti")
@mock.patch("deepfellow.ti.stop.assert_docker")
def test_stop_stops_ti_and_warns_server_blocks(
    mock_assert_docker: Mock, mock_stop: Mock, mock_echo: Mock, mock_warn: Mock, tmp_path: Path
) -> None:
    (tmp_path / "compose.yaml").write_text("services: {}")

    stop(directory=tmp_path)

    assert mock_stop.call_args == mock.call(tmp_path)
    assert mock_echo.success.call_args == mock.call("DeepFellow Threat Intelligence is stopped.")
    assert mock_warn.call_args == mock.call(
        "Start TI again with 'ti start', or turn the guards off with 'ti disconnect'."
    )


@mock.patch("deepfellow.ti.stop.warn_server_blocks_without_ti")
@mock.patch("deepfellow.ti.stop.stop_ti")
@mock.patch("deepfellow.ti.stop.assert_docker")
def test_stop_without_installation_exits(
    mock_assert_docker: Mock, mock_stop: Mock, mock_warn: Mock, tmp_path: Path
) -> None:
    with pytest.raises(typer.Exit):
        stop(directory=tmp_path)

    assert mock_stop.call_count == 0
    assert mock_warn.call_count == 0
