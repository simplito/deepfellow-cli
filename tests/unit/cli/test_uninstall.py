# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.cli.uninstall import (
    _build_uninstall_command,
    _down_docker_compose,
    _resolve_prune,
    uninstall,
)
from deepfellow.common.state import state

_UV_UNINSTALL_CMD = ["uv", "tool", "uninstall", "deepfellow-cli"]


@pytest.fixture(autouse=True)
def deepfellow_directories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point uninstall at tmp_path so no test can prune the real ~/.deepfellow."""
    monkeypatch.setattr("deepfellow.cli.uninstall.DF_DEEPFELLOW_DIRECTORY", tmp_path / ".deepfellow")
    monkeypatch.setattr("deepfellow.cli.uninstall.DF_INFRA_DIRECTORY", tmp_path / ".deepfellow" / "infra")
    monkeypatch.setattr("deepfellow.cli.uninstall.DF_SERVER_DIRECTORY", tmp_path / ".deepfellow" / "server")
    monkeypatch.setattr("deepfellow.cli.uninstall.DF_WORKSPACE_DIRECTORY", tmp_path / ".deepfellow" / "workspace")
    monkeypatch.setattr("deepfellow.cli.uninstall.DF_TI_DIRECTORY", tmp_path / ".deepfellow" / "ti")


@mock.patch("deepfellow.cli.uninstall.run", return_value="deepfellow-cli 0.4.0")
@mock.patch("deepfellow.cli.uninstall.is_command_available", return_value=True)
def test_build_uninstall_command_uses_uv_tool_when_package_listed(mock_is_available: Mock, mock_run: Mock) -> None:
    cmd = _build_uninstall_command()

    assert cmd == ["uv", "tool", "uninstall", "deepfellow-cli"]


@mock.patch("deepfellow.cli.uninstall.run")
@mock.patch("deepfellow.cli.uninstall.is_command_available", side_effect=[True, True])
def test_build_uninstall_command_uses_pipx_when_package_listed(mock_is_available: Mock, mock_run: Mock) -> None:
    mock_run.side_effect = [
        "",  # uv tool list — package not found
        "   deepfellow-cli 0.4.0",  # pipx list — package found
    ]

    cmd = _build_uninstall_command()

    assert cmd == ["pipx", "uninstall", "deepfellow-cli"]


@mock.patch("deepfellow.cli.uninstall.run")
@mock.patch("deepfellow.cli.uninstall.is_command_available", side_effect=[True, True, True])
def test_build_uninstall_command_falls_back_to_pip3_when_uv_and_pipx_list_empty(
    mock_is_available: Mock, mock_run: Mock
) -> None:
    mock_run.side_effect = [
        "",  # uv tool list — package not found
        "",  # pipx list — package not found
    ]

    cmd = _build_uninstall_command()

    assert cmd == ["pip3", "uninstall", "deepfellow-cli", "-y"]


@mock.patch("deepfellow.cli.uninstall.run")
@mock.patch("deepfellow.cli.uninstall.is_command_available", side_effect=[True, True, False, True])
def test_build_uninstall_command_falls_back_to_pip_when_pip3_unavailable(
    mock_is_available: Mock, mock_run: Mock
) -> None:
    mock_run.side_effect = [
        "",  # uv tool list — package not found
        "",  # pipx list — package not found
    ]

    cmd = _build_uninstall_command()

    assert cmd == ["pip", "uninstall", "deepfellow-cli", "-y"]


@mock.patch("deepfellow.cli.uninstall.run", return_value="")
@mock.patch("deepfellow.cli.uninstall.is_command_available", return_value=False)
def test_build_uninstall_command_returns_none_when_no_package_manager(mock_is_available: Mock, mock_run: Mock) -> None:
    cmd = _build_uninstall_command()

    assert cmd is None


@mock.patch("deepfellow.cli.uninstall.echo")
@mock.patch("deepfellow.cli.uninstall.run", return_value="ok")
@mock.patch("deepfellow.cli.uninstall.resolve_cli_command")
def test_uninstall_resolves_command_with_uninstall_config_key(
    mock_resolve: Mock, mock_run: Mock, mock_echo: Mock
) -> None:
    mock_resolve.return_value = _UV_UNINSTALL_CMD
    mock_echo.confirm.side_effect = [False, True]  # decline data removal, accept CLI uninstall

    uninstall(prune=False)

    assert mock_resolve.call_count == 1
    assert mock_resolve.call_args == mock.call("DF_UNINSTALL_COMMAND", _build_uninstall_command)


@mock.patch("deepfellow.cli.uninstall.echo")
@mock.patch("deepfellow.cli.uninstall.resolve_cli_command", return_value=None)
def test_uninstall_exits_with_error_when_no_package_manager(mock_resolve: Mock, mock_echo: Mock) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        uninstall(prune=False)

    assert exc_info.value.exit_code == 1
    assert mock_echo.error.call_count == 1


@mock.patch("deepfellow.cli.uninstall.echo")
@mock.patch("deepfellow.cli.uninstall.run", return_value="ok")
@mock.patch("deepfellow.cli.uninstall.resolve_cli_command", return_value=_UV_UNINSTALL_CMD)
def test_uninstall_runs_detected_command(mock_resolve: Mock, mock_run: Mock, mock_echo: Mock) -> None:
    mock_echo.confirm.side_effect = [False, True]  # decline data removal, accept CLI uninstall

    uninstall(prune=False)

    assert mock_run.call_count == 1
    assert mock_run.call_args == (
        (["uv", "tool", "uninstall", "deepfellow-cli"],),
        {},
    )
    assert mock_echo.success.call_count == 1


@mock.patch("deepfellow.cli.uninstall.echo")
@mock.patch("deepfellow.cli.uninstall.run", side_effect=typer.Exit(1))
@mock.patch("deepfellow.cli.uninstall.resolve_cli_command", return_value=_UV_UNINSTALL_CMD)
def test_uninstall_exits_when_run_fails(mock_resolve: Mock, mock_run: Mock, mock_echo: Mock) -> None:
    mock_echo.confirm.side_effect = [False, True]  # decline data removal, accept CLI uninstall

    with pytest.raises(typer.Exit) as exc_info:
        uninstall(prune=False)

    assert exc_info.value.exit_code == 1
    assert mock_echo.success.call_count == 0


@mock.patch("deepfellow.cli.uninstall.DF_DEEPFELLOW_DIRECTORY")
@mock.patch("deepfellow.cli.uninstall.DF_SERVER_DIRECTORY")
@mock.patch("deepfellow.cli.uninstall.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.cli.uninstall.rmtree")
@mock.patch("deepfellow.cli.uninstall._down_docker_compose")
@mock.patch("deepfellow.cli.uninstall.echo")
@mock.patch("deepfellow.cli.uninstall.run", return_value="ok")
@mock.patch("deepfellow.cli.uninstall.resolve_cli_command", return_value=_UV_UNINSTALL_CMD)
def test_uninstall_prune_removes_data_when_prune_flag_set(
    mock_resolve: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_down: Mock,
    mock_rmtree: Mock,
    mock_infra_dir: Mock,
    mock_server_dir: Mock,
    mock_deepfellow_dir: Mock,
) -> None:
    mock_infra_dir.exists.return_value = True
    mock_server_dir.exists.return_value = True
    mock_deepfellow_dir.exists.return_value = True

    uninstall(prune=True)

    assert mock_down.call_count == 2
    assert mock_rmtree.call_count == 1
    assert mock_rmtree.call_args == mock.call(mock_deepfellow_dir)


@mock.patch("deepfellow.cli.uninstall.remove_webhook")
@mock.patch("deepfellow.cli.uninstall.read_existing_env", return_value={"PUBLIC_URL": "https://ws.example.com"})
@mock.patch("deepfellow.cli.uninstall.DF_DEEPFELLOW_DIRECTORY")
@mock.patch("deepfellow.cli.uninstall.DF_WORKSPACE_DIRECTORY")
@mock.patch("deepfellow.cli.uninstall.DF_SERVER_DIRECTORY")
@mock.patch("deepfellow.cli.uninstall.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.cli.uninstall.rmtree")
@mock.patch("deepfellow.cli.uninstall._down_docker_compose")
@mock.patch("deepfellow.cli.uninstall.echo")
@mock.patch("deepfellow.cli.uninstall.run", return_value="ok")
@mock.patch("deepfellow.cli.uninstall.resolve_cli_command", return_value=_UV_UNINSTALL_CMD)
def test_uninstall_prune_stops_workspace_before_server_and_removes_webhook_after_stop(
    mock_resolve: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_down: Mock,
    mock_rmtree: Mock,
    mock_infra_dir: Mock,
    mock_server_dir: Mock,
    mock_workspace_dir: Mock,
    mock_deepfellow_dir: Mock,
    mock_read_env: Mock,
    mock_remove_webhook: Mock,
) -> None:
    mock_infra_dir.exists.return_value = True
    mock_server_dir.exists.return_value = True
    mock_workspace_dir.exists.return_value = True
    mock_deepfellow_dir.exists.return_value = True
    calls = Mock()
    calls.attach_mock(mock_down, "down")
    calls.attach_mock(mock_remove_webhook, "remove_webhook")

    uninstall(prune=True)

    assert calls.mock_calls == [
        mock.call.down(mock_infra_dir),
        mock.call.down(mock_workspace_dir),
        mock.call.remove_webhook({"PUBLIC_URL": "https://ws.example.com"}),
        mock.call.down(mock_server_dir),
    ]


@mock.patch("deepfellow.cli.uninstall.DF_DEEPFELLOW_DIRECTORY")
@mock.patch("deepfellow.cli.uninstall.DF_SERVER_DIRECTORY")
@mock.patch("deepfellow.cli.uninstall.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.cli.uninstall.rmtree")
@mock.patch("deepfellow.cli.uninstall._down_docker_compose")
@mock.patch("deepfellow.cli.uninstall.echo")
@mock.patch("deepfellow.cli.uninstall.run", return_value="ok")
@mock.patch("deepfellow.cli.uninstall.resolve_cli_command", return_value=_UV_UNINSTALL_CMD)
def test_uninstall_prune_skips_missing_directories(
    mock_resolve: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_down: Mock,
    mock_rmtree: Mock,
    mock_infra_dir: Mock,
    mock_server_dir: Mock,
    mock_deepfellow_dir: Mock,
) -> None:
    mock_infra_dir.exists.return_value = False
    mock_server_dir.exists.return_value = False
    mock_deepfellow_dir.exists.return_value = False

    uninstall(prune=True)

    assert mock_down.call_count == 0
    assert mock_rmtree.call_count == 0


@mock.patch("deepfellow.cli.uninstall.echo")
@mock.patch("deepfellow.cli.uninstall.resolve_cli_command", return_value=_UV_UNINSTALL_CMD)
def test_uninstall_exits_when_user_declines_confirmation(mock_resolve: Mock, mock_echo: Mock) -> None:
    mock_echo.confirm.return_value = False

    with pytest.raises(typer.Exit) as exc_info:
        uninstall(prune=False)

    assert exc_info.value.exit_code == 0


@mock.patch("deepfellow.cli.uninstall.run", return_value="ok")
@mock.patch("deepfellow.cli.uninstall.is_command_available", return_value=True)
def test_down_docker_compose_runs_compose_down_when_docker_available(
    mock_is_available: Mock, mock_run: Mock, tmp_path: Path
) -> None:
    _down_docker_compose(tmp_path)

    assert mock_run.call_count == 1
    assert mock_run.call_args == mock.call(["docker", "compose", "down", "-v"], tmp_path, quiet=True)


@mock.patch("deepfellow.cli.uninstall.run")
@mock.patch("deepfellow.cli.uninstall.is_command_available", return_value=False)
@mock.patch("deepfellow.cli.uninstall.echo")
def test_down_docker_compose_warns_and_skips_when_docker_unavailable(
    mock_echo: Mock, mock_is_available: Mock, mock_run: Mock, tmp_path: Path
) -> None:
    _down_docker_compose(tmp_path)

    assert mock_run.call_count == 0
    assert mock_echo.warning.call_count == 1


@mock.patch("deepfellow.cli.uninstall.run", side_effect=typer.Exit(1))
@mock.patch("deepfellow.cli.uninstall.is_command_available", return_value=True)
@mock.patch("deepfellow.cli.uninstall.echo")
def test_down_docker_compose_warns_when_compose_down_fails(
    mock_echo: Mock, mock_is_available: Mock, mock_run: Mock, tmp_path: Path
) -> None:
    _down_docker_compose(tmp_path)

    assert mock_echo.warning.call_count == 1


@mock.patch("deepfellow.cli.uninstall.echo")
def test_resolve_prune_exits_when_user_declines_safety_confirmation(mock_echo: Mock) -> None:
    mock_echo.confirm.side_effect = [True, False]  # accept first, decline safety check

    with pytest.raises(typer.Exit) as exc_info:
        _resolve_prune(prune=False)

    assert exc_info.value.exit_code == 0
    assert mock_echo.confirm.call_count == 2


@mock.patch("deepfellow.cli.uninstall.echo")
def test_resolve_prune_returns_true_when_user_confirms_both_prompts(mock_echo: Mock) -> None:
    mock_echo.confirm.side_effect = [True, True]  # accept first, accept safety check

    result = _resolve_prune(prune=False)

    assert result is True
    assert mock_echo.confirm.call_count == 2


@mock.patch("deepfellow.cli.uninstall.echo")
def test_resolve_prune_first_prompt_asks_ignoring_yes_flag(mock_echo: Mock) -> None:
    mock_echo.confirm.return_value = False

    result = _resolve_prune(prune=False)

    assert result is False
    assert mock_echo.confirm.call_count == 1
    assert mock_echo.confirm.call_args.kwargs == {"ignore_yes": True}


@mock.patch("deepfellow.cli.uninstall.echo")
def test_resolve_prune_yes_flag_skips_question_and_keeps_data(mock_echo: Mock) -> None:
    state.yes = True

    result = _resolve_prune(prune=False)

    assert result is False
    assert mock_echo.confirm.call_count == 0

    state.reset()


@mock.patch("deepfellow.cli.uninstall.echo")
def test_resolve_prune_yes_flag_with_prune_confirms_automatically(mock_echo: Mock) -> None:
    state.yes = True
    mock_echo.confirm.return_value = True

    result = _resolve_prune(prune=True)

    assert result is True
    assert mock_echo.confirm.call_args == mock.call("All DeepFellow data will be permanently deleted. Are you sure?")

    state.reset()


@mock.patch("deepfellow.cli.uninstall.rmtree")
@mock.patch("deepfellow.cli.uninstall._down_docker_compose")
@mock.patch("deepfellow.cli.uninstall.echo")
@mock.patch("deepfellow.cli.uninstall.run", return_value="ok")
@mock.patch("deepfellow.cli.uninstall.resolve_cli_command", return_value=_UV_UNINSTALL_CMD)
def test_uninstall_keeps_data_when_user_declines_prune(
    mock_resolve: Mock, mock_run: Mock, mock_echo: Mock, mock_down: Mock, mock_rmtree: Mock
) -> None:
    mock_echo.confirm.side_effect = [False, True]  # decline data removal, accept CLI uninstall

    uninstall(prune=False)

    assert mock_run.call_count == 1
    assert mock_down.call_count == 0
    assert mock_rmtree.call_count == 0


@mock.patch("deepfellow.cli.uninstall.DF_TI_DIRECTORY")
@mock.patch("deepfellow.cli.uninstall.DF_SERVER_DIRECTORY")
@mock.patch("deepfellow.cli.uninstall.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.cli.uninstall.rmtree")
@mock.patch("deepfellow.cli.uninstall._down_docker_compose")
@mock.patch("deepfellow.cli.uninstall.echo")
@mock.patch("deepfellow.cli.uninstall.run", return_value="ok")
@mock.patch("deepfellow.cli.uninstall.resolve_cli_command", return_value=_UV_UNINSTALL_CMD)
def test_uninstall_prune_removes_threat_intelligence_containers_after_server(
    mock_resolve: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_down: Mock,
    mock_rmtree: Mock,
    mock_infra_dir: Mock,
    mock_server_dir: Mock,
    mock_ti_dir: Mock,
) -> None:
    mock_ti_dir.exists.return_value = True
    mock_server_dir.exists.return_value = True
    mock_infra_dir.exists.return_value = True

    uninstall(prune=True)

    assert mock_down.call_args_list == [
        mock.call(mock_infra_dir),
        mock.call(mock_server_dir),
        mock.call(mock_ti_dir),
    ]
    assert mock.call("DeepFellow Threat Intelligence containers removed.") in mock_echo.success.call_args_list
