# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

from deepfellow.ti.prune import prune


@mock.patch("deepfellow.ti.prune.warn_server_blocks_without_ti")
@mock.patch("deepfellow.ti.prune.echo")
@mock.patch("deepfellow.ti.prune.run")
@mock.patch("deepfellow.ti.prune.assert_docker")
def test_prune_removes_container_volumes_and_files(
    mock_assert_docker: Mock, mock_run: Mock, mock_echo: Mock, mock_warn: Mock, ti_dir: Path
) -> None:
    prune(directory=ti_dir)

    assert mock_run.call_args == mock.call(["docker", "compose", "down", "-v", "--remove-orphans"], ti_dir, quiet=True)
    assert not ti_dir.exists()
    assert mock_echo.success.call_args == mock.call("DeepFellow Threat Intelligence pruned.")
    assert mock_warn.call_args == mock.call(
        "Turn the guards off with 'ti disconnect', or run 'ti connect' again after you reinstall TI, since the "
        "reinstall makes a new TI_API_KEY."
    )


@mock.patch("deepfellow.ti.prune.echo")
@mock.patch("deepfellow.ti.prune.run")
@mock.patch("deepfellow.ti.prune.assert_docker")
def test_prune_without_compose_file_only_removes_files(
    mock_assert_docker: Mock, mock_run: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    directory = tmp_path / "ti"
    directory.mkdir()
    (directory / ".env").write_text('TI_API_KEY="key"\n')

    prune(directory=directory)

    assert mock_run.call_count == 0
    assert not directory.exists()


@mock.patch("deepfellow.ti.prune.warn_server_blocks_without_ti")
@mock.patch("deepfellow.ti.prune.echo")
@mock.patch("deepfellow.ti.prune.run")
def test_prune_missing_directory_does_nothing(mock_run: Mock, mock_echo: Mock, mock_warn: Mock, tmp_path: Path) -> None:
    prune(directory=tmp_path / "missing")

    assert mock_run.call_count == 0
    assert mock_warn.call_count == 0
    assert mock_echo.info.call_args == mock.call(
        f"DeepFellow Threat Intelligence is already pruned (no {tmp_path / 'missing'})."
    )
