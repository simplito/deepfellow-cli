# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.ti.restart import restart


@mock.patch("deepfellow.ti.restart.ti_url", return_value="http://localhost:8421")
@mock.patch("deepfellow.ti.restart.echo")
@mock.patch("deepfellow.ti.restart.start_ti")
@mock.patch("deepfellow.ti.restart.stop_ti")
@mock.patch("deepfellow.ti.restart.assert_docker")
def test_restart_stops_then_starts_ti(
    mock_assert_docker: Mock, mock_stop: Mock, mock_start: Mock, mock_echo: Mock, mock_url: Mock, tmp_path: Path
) -> None:
    (tmp_path / "compose.yaml").write_text("services: {}")
    calls = Mock()
    calls.attach_mock(mock_stop, "stop")
    calls.attach_mock(mock_start, "start")

    restart(directory=tmp_path)

    assert calls.mock_calls == [mock.call.stop(tmp_path), mock.call.start(tmp_path)]
    assert mock_echo.info.call_args == mock.call("DeepFellow Threat Intelligence restarted on http://localhost:8421")


@mock.patch("deepfellow.ti.restart.start_ti")
@mock.patch("deepfellow.ti.restart.stop_ti")
@mock.patch("deepfellow.ti.restart.assert_docker")
def test_restart_without_installation_exits(
    mock_assert_docker: Mock, mock_stop: Mock, mock_start: Mock, tmp_path: Path
) -> None:
    with pytest.raises(typer.Exit):
        restart(directory=tmp_path)

    assert mock_stop.call_count == 0
    assert mock_start.call_count == 0
