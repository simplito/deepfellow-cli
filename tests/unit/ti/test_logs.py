# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

from deepfellow.ti.logs import logs


@mock.patch("deepfellow.ti.logs.echo")
@mock.patch("deepfellow.ti.logs.run")
@mock.patch("deepfellow.ti.logs.assert_docker")
def test_logs_shows_tail_of_ti_logs(mock_assert_docker: Mock, mock_run: Mock, mock_echo: Mock, tmp_path: Path) -> None:
    (tmp_path / "compose.yaml").write_text("services: {}")

    logs(directory=tmp_path, follow=False, tail=20)

    assert mock_run.call_args == mock.call(["docker", "compose", "logs", "ti", "--tail", "20"], cwd=tmp_path)


@mock.patch("deepfellow.ti.logs.echo")
@mock.patch("deepfellow.ti.logs.run")
@mock.patch("deepfellow.ti.logs.assert_docker")
def test_logs_follow_without_tail(mock_assert_docker: Mock, mock_run: Mock, mock_echo: Mock, tmp_path: Path) -> None:
    (tmp_path / "compose.yaml").write_text("services: {}")

    logs(directory=tmp_path, follow=True, tail=None)

    assert mock_run.call_args == mock.call(["docker", "compose", "logs", "ti", "-f"], cwd=tmp_path)
