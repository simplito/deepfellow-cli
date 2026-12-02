# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.ti.start import start


@mock.patch("deepfellow.ti.start.ti_url", return_value="http://localhost:8421")
@mock.patch("deepfellow.ti.start.echo")
@mock.patch("deepfellow.ti.start.start_ti")
@mock.patch("deepfellow.ti.start.assert_docker")
def test_start_starts_ti(
    mock_assert_docker: Mock, mock_start: Mock, mock_echo: Mock, mock_url: Mock, tmp_path: Path
) -> None:
    (tmp_path / "compose.yaml").write_text("services: {}")

    start(directory=tmp_path)

    assert mock_assert_docker.call_count == 1
    assert mock_start.call_args == mock.call(tmp_path)
    assert mock_echo.info.call_args == mock.call("DeepFellow Threat Intelligence started on http://localhost:8421")


@mock.patch("deepfellow.ti.start.start_ti")
@mock.patch("deepfellow.ti.start.assert_docker")
def test_start_without_installation_exits(mock_assert_docker: Mock, mock_start: Mock, tmp_path: Path) -> None:
    with pytest.raises(typer.Exit):
        start(directory=tmp_path)

    assert mock_start.call_count == 0
