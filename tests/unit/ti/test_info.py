# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.ti.info import info
from deepfellow.ti.utils.install import write_stack


@mock.patch("deepfellow.ti.info.ti_running", return_value=True)
@mock.patch("deepfellow.ti.info.echo")
def test_info_shows_summary_with_hidden_keys(mock_echo: Mock, mock_running: Mock, ti_dir: Path) -> None:
    info(directory=ti_dir, secret=False)

    summary = mock_echo.info.call_args.args[0]
    assert "[yellow]0.1.0[/yellow]" in summary
    assert "http://localhost:8421" in summary
    assert "http://ti:8000" in summary
    assert "http://infra:8086" in summary
    assert "ti-api-key" not in summary
    assert "ti-admin-api-key" not in summary
    assert "infra-api-key" not in summary


@mock.patch("deepfellow.ti.info.ti_running", return_value=True)
@mock.patch("deepfellow.ti.info.echo")
def test_info_secret_shows_keys(mock_echo: Mock, mock_running: Mock, ti_dir: Path) -> None:
    info(directory=ti_dir, secret=True)

    summary = mock_echo.info.call_args.args[0]
    assert "ti-api-key" in summary
    assert "ti-admin-api-key" in summary
    assert "infra-api-key" in summary


def test_info_without_installation_exits(tmp_path: Path) -> None:
    with pytest.raises(typer.Exit):
        info(directory=tmp_path, secret=False)


@mock.patch("deepfellow.ti.info.ti_running", return_value=None)
@mock.patch("deepfellow.ti.info.echo")
def test_info_unset_infra_key_and_unknown_state(mock_echo: Mock, mock_running: Mock, tmp_path: Path) -> None:
    write_stack(tmp_path, {"TI_API_KEY": "ti-api-key", "DF_TI_DOCKER_NETWORK": "net"})

    info(directory=tmp_path, secret=True)

    summary = mock_echo.info.call_args.args[0]
    assert "DeepFellow Infra API key[/]: [dim]not set[/dim]" in summary
    assert "Running[/]: [yellow]unknown[/yellow]" in summary
    assert "Version[/]: [yellow]unknown[/yellow]" in summary
