# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.common.docker import DockerError
from deepfellow.common.exceptions import DockerNetworkError
from deepfellow.ti.utils.docker import offer_restart, server_on_ti_network, start_ti, stop_ti, ti_running, ti_url

UP = ["docker", "compose", "up", "-d", "--wait", "--remove-orphans"]


@mock.patch("deepfellow.ti.utils.docker.echo")
@mock.patch("deepfellow.ti.utils.docker.ensure_network")
@mock.patch("deepfellow.ti.utils.docker.run")
def test_start_ti_ensures_network_from_env_before_up(
    mock_run: Mock, mock_network: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text('TI_API_KEY="k"\nDF_TI_DOCKER_NETWORK="my-net"\n')
    calls = Mock()
    calls.attach_mock(mock_network, "network")
    calls.attach_mock(mock_run, "run")

    start_ti(tmp_path)

    assert calls.mock_calls == [mock.call.network("my-net"), mock.call.run(UP, cwd=tmp_path, raises=DockerError)]


@mock.patch("deepfellow.ti.utils.docker.echo")
@mock.patch("deepfellow.ti.utils.docker.ensure_network")
@mock.patch("deepfellow.ti.utils.docker.run")
def test_start_ti_without_network_in_env_uses_default_network(
    mock_run: Mock, mock_network: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text('TI_API_KEY="k"\n')

    start_ti(tmp_path)

    assert mock_network.call_args == mock.call("deepfellow-infra-net")


@mock.patch("deepfellow.ti.utils.docker.echo")
@mock.patch("deepfellow.ti.utils.docker.ensure_network", side_effect=DockerNetworkError("boom"))
@mock.patch("deepfellow.ti.utils.docker.run")
def test_start_ti_network_failure_exits(mock_run: Mock, mock_network: Mock, mock_echo: Mock, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text('TI_API_KEY="k"\n')

    with pytest.raises(typer.Exit):
        start_ti(tmp_path)

    assert mock_run.call_count == 0
    assert mock_echo.error.call_args == mock.call(
        "Could not prepare the Docker network 'deepfellow-infra-net': boom. DeepFellow Threat Intelligence may not be "
        "running; run 'ti start' once the cause is fixed."
    )


@mock.patch("deepfellow.ti.utils.docker.echo")
@mock.patch("deepfellow.ti.utils.docker.ensure_network")
@mock.patch("deepfellow.ti.utils.docker.run", side_effect=DockerError("up failed"))
def test_start_ti_compose_failure_exits(mock_run: Mock, mock_network: Mock, mock_echo: Mock, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text('TI_API_KEY="k"\n')

    with pytest.raises(typer.Exit):
        start_ti(tmp_path)

    assert mock_echo.error.call_args == mock.call(
        "Starting DeepFellow Threat Intelligence failed; see the Docker output above. DeepFellow Threat Intelligence "
        "may not be running; run 'ti start' once the cause is fixed."
    )


@pytest.mark.parametrize("content", ['DF_TI_PORT="8421"\n', 'TI_API_KEY=""\nDF_TI_PORT="8421"\n'])
@mock.patch("deepfellow.ti.utils.docker.echo")
@mock.patch("deepfellow.ti.utils.docker.ensure_network")
@mock.patch("deepfellow.ti.utils.docker.run")
def test_start_ti_without_api_key_exits_before_docker(
    mock_run: Mock, mock_network: Mock, mock_echo: Mock, content: str, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text(content)

    with pytest.raises(typer.Exit):
        start_ti(tmp_path)

    assert mock_network.call_count == 0
    assert mock_run.call_count == 0
    assert mock_echo.error.call_args == mock.call(
        f"TI_API_KEY is missing or empty in {tmp_path / '.env'}; run 'ti env set TI_API_KEY \"\"' to generate one."
    )


@mock.patch("deepfellow.ti.utils.install.echo")
@mock.patch("deepfellow.ti.utils.docker.ensure_network")
@mock.patch("deepfellow.ti.utils.docker.run")
def test_start_ti_unreadable_env_exits_before_docker(
    mock_run: Mock, mock_network: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_bytes(b'TI_API_KEY="\xff"\n')

    with pytest.raises(typer.Exit):
        start_ti(tmp_path)

    assert mock_network.call_count == 0
    assert mock_run.call_count == 0
    assert mock_echo.error.call_args.args[0].startswith("Cannot read")


@mock.patch("deepfellow.ti.utils.docker.run")
def test_stop_ti_stops_compose(mock_run: Mock, tmp_path: Path) -> None:
    stop_ti(tmp_path)

    assert mock_run.call_args == mock.call(["docker", "compose", "stop"], cwd=tmp_path)


def test_ti_url_uses_port_and_bind_address_from_env(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text('DF_TI_PORT="9000"\nDF_TI_BIND_ADDRESS="127.0.0.1"\n')

    assert ti_url(tmp_path) == "http://127.0.0.1:9000"


def test_ti_url_without_env_uses_default_port(tmp_path: Path) -> None:
    assert ti_url(tmp_path) == "http://localhost:8421"


@pytest.mark.parametrize(
    ("containers", "expected"), [("ti server infra \n", True), ("ti infra \n", False), ("", False)]
)
@mock.patch("deepfellow.ti.utils.docker.run")
def test_server_on_ti_network_looks_for_server_container_on_network_from_env(
    mock_run: Mock, containers: str, expected: bool, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text('DF_TI_DOCKER_NETWORK="my-net"\n')
    mock_run.return_value = containers

    result = server_on_ti_network(tmp_path)

    assert result is expected
    assert mock_run.call_args == mock.call(
        ["docker", "network", "inspect", "my-net", "--format", "{{range .Containers}}{{.Name}} {{end}}"],
        capture_output=True,
        raises=DockerError,
    )


@mock.patch("deepfellow.ti.utils.docker.run", side_effect=DockerError("no network"))
def test_server_on_ti_network_without_network_returns_false(mock_run: Mock, tmp_path: Path) -> None:
    result = server_on_ti_network(tmp_path)

    assert result is False
    assert mock_run.call_args.args[0][3] == "deepfellow-infra-net"


@mock.patch("deepfellow.ti.utils.docker.is_service_running_or_raise", side_effect=DockerError("no docker"))
def test_ti_running_returns_none_when_docker_cannot_tell(mock_running: Mock, tmp_path: Path) -> None:
    assert ti_running(tmp_path) is None


@mock.patch("deepfellow.ti.utils.docker.is_service_running_or_raise", return_value=True)
def test_ti_running_asks_about_ti_service(mock_running: Mock, tmp_path: Path) -> None:
    assert ti_running(tmp_path) is True
    assert mock_running.call_args == mock.call("ti", tmp_path)


@mock.patch("deepfellow.ti.utils.docker.start_ti")
@mock.patch("deepfellow.ti.utils.docker.stop_ti")
@mock.patch("deepfellow.ti.utils.docker.echo")
@mock.patch("deepfellow.ti.utils.docker.ti_running", return_value=True)
def test_offer_restart_confirmed_restarts(
    mock_running: Mock, mock_echo: Mock, mock_stop: Mock, mock_start: Mock, tmp_path: Path
) -> None:
    mock_echo.confirm.return_value = True

    offer_restart(tmp_path, "change")

    assert mock_echo.confirm.call_args == mock.call(
        "Restart DeepFellow Threat Intelligence now to apply the change?", default=True
    )
    assert mock_stop.call_args == mock.call(tmp_path)
    assert mock_start.call_args == mock.call(tmp_path)


@mock.patch("deepfellow.ti.utils.docker.start_ti")
@mock.patch("deepfellow.ti.utils.docker.stop_ti")
@mock.patch("deepfellow.ti.utils.docker.echo")
@mock.patch("deepfellow.ti.utils.docker.ti_running", return_value=True)
def test_offer_restart_no_restart_only_tells_how(
    mock_running: Mock, mock_echo: Mock, mock_stop: Mock, mock_start: Mock, tmp_path: Path
) -> None:
    offer_restart(tmp_path, "update", no_restart=True)

    assert mock_echo.confirm.call_count == 0
    assert mock_stop.call_count == 0
    assert mock_echo.info.call_args == mock.call("Run 'ti restart' to apply the update.")


@mock.patch("deepfellow.ti.utils.docker.start_ti")
@mock.patch("deepfellow.ti.utils.docker.echo")
@mock.patch("deepfellow.ti.utils.docker.ti_running", return_value=False)
def test_offer_restart_stopped_ti_is_left_stopped(
    mock_running: Mock, mock_echo: Mock, mock_start: Mock, tmp_path: Path
) -> None:
    offer_restart(tmp_path, "change")

    assert mock_start.call_count == 0
    assert mock_echo.info.call_args == mock.call(
        "DeepFellow Threat Intelligence is not running; the change applies on the next 'ti start'."
    )


@mock.patch("deepfellow.ti.utils.docker.start_ti")
@mock.patch("deepfellow.ti.utils.docker.echo")
@mock.patch("deepfellow.ti.utils.docker.ti_running", return_value=None)
def test_offer_restart_unknown_state_warns(
    mock_running: Mock, mock_echo: Mock, mock_start: Mock, tmp_path: Path
) -> None:
    offer_restart(tmp_path, "change")

    assert mock_start.call_count == 0
    assert mock_echo.warning.call_count == 1
