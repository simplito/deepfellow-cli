# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

from deepfellow.ti.uninstall import uninstall


@mock.patch("deepfellow.ti.uninstall.warn_server_blocks_without_ti")
@mock.patch("deepfellow.ti.uninstall.echo")
@mock.patch("deepfellow.ti.uninstall.run")
@mock.patch("deepfellow.ti.uninstall.assert_docker")
def test_uninstall_removes_container_and_keeps_volumes_and_files(
    mock_assert_docker: Mock, mock_run: Mock, mock_echo: Mock, mock_warn: Mock, ti_dir: Path
) -> None:
    uninstall(directory=ti_dir)

    assert mock_run.call_args == mock.call(["docker", "compose", "down", "--remove-orphans"], ti_dir, quiet=True)
    assert (ti_dir / ".env").is_file()
    assert (ti_dir / "compose.yaml").is_file()
    assert "plugins and workflows" in mock_echo.success.call_args.args[0]
    assert mock_warn.call_args == mock.call("Turn the guards off with 'ti disconnect'.")


@mock.patch("deepfellow.ti.uninstall.warn_server_blocks_without_ti")
@mock.patch("deepfellow.ti.uninstall.echo")
@mock.patch("deepfellow.ti.uninstall.run")
@mock.patch("deepfellow.ti.uninstall.assert_docker")
def test_uninstall_without_compose_file_does_nothing(
    mock_assert_docker: Mock, mock_run: Mock, mock_echo: Mock, mock_warn: Mock, tmp_path: Path
) -> None:
    uninstall(directory=tmp_path)

    assert mock_run.call_count == 0
    assert mock_assert_docker.call_count == 0
    assert mock_warn.call_count == 0
