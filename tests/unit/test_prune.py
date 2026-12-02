# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from collections.abc import Iterator
from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.common.state import state
from deepfellow.prune import _prune_service, _prune_workspace, prune

_UV_UNINSTALL_CMD = ["uv", "tool", "uninstall", "deepfellow-cli"]


@pytest.fixture(autouse=True)
def ti_directory(tmp_path: Path) -> Iterator[Path]:
    """Point prune at a missing TI directory, so no test touches the real ~/.deepfellow/ti."""
    directory = tmp_path / "ti"
    with mock.patch("deepfellow.prune.DF_TI_DIRECTORY", directory):
        yield directory


@mock.patch("deepfellow.prune.rmtree")
@mock.patch("deepfellow.prune._down_docker_compose")
@mock.patch("deepfellow.prune.echo")
def test_prune_service_tears_down_when_directory_exists(mock_echo: Mock, mock_down: Mock, mock_rmtree: Mock) -> None:
    directory = Mock()
    directory.exists.return_value = True

    _prune_service("Server", directory)

    assert mock_down.call_count == 1
    assert mock_down.call_args == mock.call(directory)
    assert mock_rmtree.call_count == 1
    assert mock_rmtree.call_args == mock.call(directory)
    assert mock_echo.success.call_count == 1


@mock.patch("deepfellow.prune.rmtree")
@mock.patch("deepfellow.prune._down_docker_compose")
@mock.patch("deepfellow.prune.echo")
def test_prune_service_skips_when_directory_missing(mock_echo: Mock, mock_down: Mock, mock_rmtree: Mock) -> None:
    directory = Mock()
    directory.exists.return_value = False

    _prune_service("Infra", directory)

    assert mock_down.call_count == 0
    assert mock_rmtree.call_count == 0


@mock.patch("deepfellow.prune._prune_workspace")
@mock.patch("deepfellow.prune.DF_DEEPFELLOW_DIRECTORY")
@mock.patch("deepfellow.prune.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.prune.get_default_server_directory")
@mock.patch("deepfellow.prune.rmtree")
@mock.patch("deepfellow.prune._down_docker_compose")
@mock.patch("deepfellow.prune.echo")
@mock.patch("deepfellow.prune.run", return_value="ok")
@mock.patch("deepfellow.prune.resolve_cli_command", return_value=_UV_UNINSTALL_CMD)
def test_prune_tears_down_everything_with_yes_flag(
    mock_resolve: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_down: Mock,
    mock_rmtree: Mock,
    mock_server_dir: Mock,
    mock_infra_dir: Mock,
    mock_deepfellow_dir: Mock,
    mock_prune_workspace: Mock,
) -> None:
    server_dir = mock_server_dir.return_value
    server_dir.exists.return_value = True
    mock_infra_dir.exists.return_value = True
    mock_deepfellow_dir.exists.return_value = True
    state.yes = True

    prune()

    assert mock_prune_workspace.call_count == 1
    assert mock_down.call_count == 2
    assert mock_rmtree.call_count == 3
    assert mock_run.call_count == 1
    assert mock_run.call_args == mock.call(_UV_UNINSTALL_CMD)
    assert mock_echo.success.call_count == 4

    state.reset()


@mock.patch("deepfellow.prune.echo")
@mock.patch("deepfellow.prune.resolve_cli_command", return_value=_UV_UNINSTALL_CMD)
def test_prune_exits_when_user_declines_confirmation(mock_resolve: Mock, mock_echo: Mock) -> None:
    mock_echo.confirm.return_value = False
    state.yes = False

    with pytest.raises(typer.Exit) as exc_info:
        prune()

    assert exc_info.value.exit_code == 0

    state.reset()


@mock.patch("deepfellow.prune._prune_workspace")
@mock.patch("deepfellow.prune.DF_DEEPFELLOW_DIRECTORY")
@mock.patch("deepfellow.prune.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.prune.get_default_server_directory")
@mock.patch("deepfellow.prune.rmtree")
@mock.patch("deepfellow.prune._down_docker_compose")
@mock.patch("deepfellow.prune.echo")
@mock.patch("deepfellow.prune.run", return_value="ok")
@mock.patch("deepfellow.prune.resolve_cli_command", return_value=_UV_UNINSTALL_CMD)
def test_prune_skips_missing_installations(
    mock_resolve: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_down: Mock,
    mock_rmtree: Mock,
    mock_server_dir: Mock,
    mock_infra_dir: Mock,
    mock_deepfellow_dir: Mock,
    mock_prune_workspace: Mock,
) -> None:
    mock_server_dir.return_value.exists.return_value = False
    mock_infra_dir.exists.return_value = False
    mock_deepfellow_dir.exists.return_value = False
    state.yes = True

    prune()

    assert mock_down.call_count == 0
    assert mock_rmtree.call_count == 0
    assert mock_run.call_count == 1

    state.reset()


@mock.patch("deepfellow.prune._prune_workspace")
@mock.patch("deepfellow.prune.DF_DEEPFELLOW_DIRECTORY")
@mock.patch("deepfellow.prune.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.prune.get_default_server_directory")
@mock.patch("deepfellow.prune.rmtree")
@mock.patch("deepfellow.prune._down_docker_compose")
@mock.patch("deepfellow.prune.echo")
@mock.patch("deepfellow.prune.run")
@mock.patch("deepfellow.prune.resolve_cli_command", return_value=None)
def test_prune_warns_and_skips_package_removal_when_no_package_manager(
    mock_resolve: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_down: Mock,
    mock_rmtree: Mock,
    mock_server_dir: Mock,
    mock_infra_dir: Mock,
    mock_deepfellow_dir: Mock,
    mock_prune_workspace: Mock,
) -> None:
    mock_server_dir.return_value.exists.return_value = False
    mock_infra_dir.exists.return_value = False
    mock_deepfellow_dir.exists.return_value = True
    state.yes = True

    prune()

    assert mock_rmtree.call_count == 1
    assert mock_run.call_count == 0
    assert mock_echo.warning.call_count == 1

    state.reset()


@mock.patch("deepfellow.prune._prune_service")
@mock.patch("deepfellow.prune.remove_webhook")
@mock.patch("deepfellow.prune.read_existing_env", return_value={"PUBLIC_URL": "https://ws.example.com"})
def test_prune_workspace_removes_webhook_after_tearing_down(
    mock_read_env: Mock, mock_remove_webhook: Mock, mock_prune_service: Mock
) -> None:
    directory = Mock()
    directory.is_dir.return_value = True
    calls = Mock()
    calls.attach_mock(mock_remove_webhook, "remove_webhook")
    calls.attach_mock(mock_prune_service, "prune_service")

    _prune_workspace(directory)

    assert mock_remove_webhook.call_args == mock.call({"PUBLIC_URL": "https://ws.example.com"})
    assert calls.mock_calls == [
        mock.call.prune_service("Workspace", directory),
        mock.call.remove_webhook({"PUBLIC_URL": "https://ws.example.com"}),
    ]


@mock.patch("deepfellow.prune._prune_service")
@mock.patch("deepfellow.prune.remove_webhook")
def test_prune_workspace_skips_webhook_when_directory_missing(
    mock_remove_webhook: Mock, mock_prune_service: Mock
) -> None:
    directory = Mock()
    directory.is_dir.return_value = False

    _prune_workspace(directory)

    assert mock_remove_webhook.call_count == 0
    assert mock_prune_service.call_args == mock.call("Workspace", directory)


@mock.patch("deepfellow.prune._prune_service", side_effect=typer.Exit(1))
@mock.patch("deepfellow.prune.remove_webhook")
@mock.patch("deepfellow.prune.read_existing_env", return_value={"PUBLIC_URL": "https://ws.example.com"})
def test_prune_workspace_keeps_webhook_when_teardown_fails(
    mock_read_env: Mock, mock_remove_webhook: Mock, mock_prune_service: Mock
) -> None:
    directory = Mock()
    directory.is_dir.return_value = True

    with pytest.raises(typer.Exit):
        _prune_workspace(directory)

    assert mock_remove_webhook.call_count == 0


@mock.patch("deepfellow.prune._prune_workspace")
@mock.patch("deepfellow.prune._prune_service")
@mock.patch("deepfellow.prune.DF_DEEPFELLOW_DIRECTORY")
@mock.patch("deepfellow.prune.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.prune.get_default_server_directory")
@mock.patch("deepfellow.prune.echo")
@mock.patch("deepfellow.prune.run", return_value="ok")
@mock.patch("deepfellow.prune.resolve_cli_command", return_value=_UV_UNINSTALL_CMD)
def test_prune_tears_down_users_of_a_service_before_it(
    mock_resolve: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_server_dir: Mock,
    mock_infra_dir: Mock,
    mock_deepfellow_dir: Mock,
    mock_prune_service: Mock,
    mock_prune_workspace: Mock,
    ti_directory: Path,
) -> None:
    mock_deepfellow_dir.exists.return_value = False
    calls = Mock()
    calls.attach_mock(mock_prune_service, "prune_service")
    calls.attach_mock(mock_prune_workspace, "prune_workspace")
    state.yes = True

    prune()

    assert calls.mock_calls == [
        mock.call.prune_workspace(mock.ANY),
        mock.call.prune_service("Server", mock_server_dir.return_value),
        mock.call.prune_service("Threat Intelligence", ti_directory),
        mock.call.prune_service("Infra", mock_infra_dir),
    ]

    state.reset()
