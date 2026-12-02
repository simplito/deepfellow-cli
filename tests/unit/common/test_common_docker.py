# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import socket
from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer
import yaml

from deepfellow.common.defaults import DOCKER_COMPOSE_CONFIG_FILENAME
from deepfellow.common.docker import (
    DockerError,
    _find_socket,
    _is_rootful_socket,
    add_network_to_service,
    bind_port_mappings,
    ca_trust_volume,
    copy_ssl_files_from_paths,
    copy_ssl_files_from_service,
    create_network,
    docker_ps,
    docker_stats,
    enable_uvicorn_ssl,
    ensure_network,
    get_container_id,
    get_docker_network,
    get_running_service_image,
    get_socket,
    has_unbound_port_mappings,
    is_all_interfaces,
    is_docker_compose_installed,
    is_docker_group_available,
    is_docker_installed,
    is_service_running,
    is_service_running_or_raise,
    is_user_allowed_to_use_docker,
    is_user_in_docker_group,
    list_networks,
    load_compose_file,
    load_install_compose_file,
    local_host,
    local_url,
    parse_docker_compose_ps,
    parse_docker_compose_usage,
    print_docker_status,
    refresh_ca_trust_bundle,
    remove_volume,
    resolve_compose_volume_name,
    save_compose_file,
    self_signed_cert_name_args,
    service_health,
    to_https,
    volume_exists,
    volume_exists_or_raise,
    write_ca_trust_bundle,
)
from deepfellow.common.exceptions import DockerNetworkError, DockerSocketNotFoundError
from deepfellow.common.tls import CAError


@pytest.fixture
def temp_env_file(tmp_path: Path) -> Path:
    return tmp_path / ".env"


@pytest.fixture
def temp_compose_file(tmp_path: Path) -> Path:
    return tmp_path / DOCKER_COMPOSE_CONFIG_FILENAME


@pytest.fixture
def sample_env_vars() -> dict[str, str | int]:
    return {
        "DF_TEST_PORT": 9000,
        "DF_TEST_KEY": "test_secret",
        "DF_TEST_IMAGE": "test:latest",
    }


@pytest.fixture
def existing_env_content() -> str:
    return """# Existing env file
DF_EXISTING_VAR=existing_value
DF_SHARED_VAR=old_value
"""


@pytest.mark.parametrize("error", [DockerError(1, "docker"), FileNotFoundError()])
@mock.patch("deepfellow.common.docker.run")
def test_is_docker_installed_error(mock_run: Mock, error: Exception) -> None:
    mock_run.side_effect = error

    assert not is_docker_installed()  # Should also be False, not True


@pytest.mark.parametrize("error", [DockerError(1, "docker compose"), FileNotFoundError()])
@mock.patch("deepfellow.common.docker.run")
def test_is_docker_compose_installed_error(mock_run: Mock, error: Exception) -> None:
    mock_run.side_effect = error

    assert not is_docker_compose_installed()


@mock.patch("deepfellow.common.docker.run")
def test_is_docker_compose_installed_returns_true_on_success(mock_run: Mock) -> None:
    mock_run.return_value = "Docker Compose version v2.29.0"

    result = is_docker_compose_installed()

    assert result is True


@mock.patch("deepfellow.common.docker.echo")
def test_save_compose_file_writes_yaml_content(mock_echo: mock.Mock, temp_compose_file: Path) -> None:
    expected = {"web": {"image": "nginx", "ports": ["80:80"]}}

    save_compose_file(expected, temp_compose_file)

    assert temp_compose_file.exists()
    content = temp_compose_file.read_text()
    parsed = yaml.safe_load(content)
    assert parsed == expected

    assert mock_echo.info.call_count == 1
    assert mock_echo.info.call_args == mock.call(
        f"Saved Docker Compose configuration to {temp_compose_file.as_posix()}"
    )


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.write_file_atomically")
def test_save_compose_file_uses_default_path(mock_write: mock.Mock, mock_echo: mock.Mock) -> None:
    expected = {}

    save_compose_file(expected)

    assert mock_write.call_count == 1
    assert mock_write.call_args.args[0] == Path(DOCKER_COMPOSE_CONFIG_FILENAME)
    yaml_content = mock_write.call_args.args[1]
    assert yaml.safe_load(yaml_content) == expected

    assert mock_echo.info.call_count == 1
    assert DOCKER_COMPOSE_CONFIG_FILENAME in mock_echo.info.call_args[0][0]


def test_load_compose_file_returns_empty_services_when_not_exists() -> None:
    non_existent_file = Path("nonexistent-compose.yaml")

    result = load_compose_file(non_existent_file)

    assert result == {"services": {}}


def test_load_compose_file_parses_yaml_correctly(temp_compose_file: Path) -> None:
    compose_content = {
        "version": "3.8",
        "services": {"web": {"image": "nginx", "ports": ["80:80"]}},
    }
    temp_compose_file.write_text(yaml.dump(compose_content))

    result = load_compose_file(temp_compose_file)

    assert result == compose_content


@mock.patch.object(Path, "read_text")
@mock.patch.object(Path, "exists", return_value=True)
def test_load_compose_file_uses_default_path(mock_exists: mock.Mock, mock_read_text: mock.Mock) -> None:
    expected_content = {"services": {"test": {"image": "test"}}}
    mock_read_text.return_value = yaml.dump(expected_content)

    result = load_compose_file()

    assert result == expected_content


def test_save_compose_file_with_volumes(temp_compose_file: Path):
    compose = {"volumes": {"test_volume_1": None, "test_volume_2": None}}

    save_compose_file(compose, temp_compose_file)

    content = temp_compose_file.read_text()
    assert (
        content
        == """volumes:
  test_volume_1:
  test_volume_2:
"""
    )


def test_parse_docker_compose_ps():
    # Test with sample docker compose ps output
    sample_output = (
        "NAME            IMAGE                                                 COMMAND                  "
        "SERVICE   CREATED       STATUS          PORTS\n"
        'infra-infra-1   hub.simplito.com/deepfellow/deepfellow-infra:0.15.0   "./.venv/bin/uvicorn…"   infra     '
        "2 weeks ago   Up 14 minutes   0.0.0.0:8086->8086/tcp, [::]:8086->8086/tcp"
    )

    result = parse_docker_compose_ps(sample_output)

    assert result["NAME"] == "infra-infra-1"
    assert result["IMAGE"] == "hub.simplito.com/deepfellow/deepfellow-infra:0.15.0"
    assert result["CREATED"] == "2 weeks ago"
    assert result["STATUS"] == "Up 14 minutes"
    assert result["PORTS"] == "0.0.0.0:8086->8086/tcp, [::]:8086->8086/tcp"


def test_parse_docker_compose_ps_empty():
    # Test with empty output
    result = parse_docker_compose_ps("")
    assert result == {}


def test_parse_docker_compose_ps_single_line():
    # Test with only header
    result = parse_docker_compose_ps("NAME            IMAGE")
    assert result == {}


def test_parse_docker_compose_usage():
    # Test with sample docker stats output
    sample_output = (
        "CONTAINER ID   NAME            CPU %     MEM USAGE / LIMIT     MEM %     NET I/O           BLOCK I/O    PIDS\n"
        "9c06fdf7cb59   infra-infra-1   0.21%     53.67MiB / 11.72GiB   0.45%     20.1kB / 5.48kB   353MB / 0B   2"
    )

    result = parse_docker_compose_usage(sample_output)

    assert result["CONTAINER ID"] == "9c06fdf7cb59"
    assert result["NAME"] == "infra-infra-1"
    assert result["CPU %"] == "0.21%"
    assert result["MEM USAGE"] == "53.67MiB"
    assert result["MEM LIMIT"] == "11.72GiB"
    assert result["MEM %"] == "0.45%"
    assert result["NET I/O"] == "20.1kB / 5.48kB"
    assert result["BLOCK I/O"] == "353MB / 0B"
    assert result["PIDS"] == "2"


def test_parse_docker_compose_usage_empty():
    # Test with empty output
    result = parse_docker_compose_usage("")
    assert result == {}


def test_parse_docker_compose_usage_single_line():
    # Test with only header
    sample_output = "CONTAINER ID   NAME            CPU %     MEM USAGE / LIMIT"
    result = parse_docker_compose_usage(sample_output)
    assert result == {}


def test_parse_docker_compose_usage_different_values():
    # Test with different container data
    sample_output = (
        "CONTAINER ID   NAME          CPU %     MEM USAGE / LIMIT    MEM %     NET I/O         BLOCK I/O      PIDS\n"
        "abc123def456   my-app-1      1.50%     128.5MiB / 2GiB      6.27%     1.2MB / 856kB   1.5GB / 10MB   5"
    )

    result = parse_docker_compose_usage(sample_output)

    assert result["CONTAINER ID"] == "abc123def456"
    assert result["NAME"] == "my-app-1"
    assert result["CPU %"] == "1.50%"
    assert result["MEM USAGE"] == "128.5MiB"
    assert result["MEM LIMIT"] == "2GiB"
    assert result["MEM %"] == "6.27%"
    assert result["NET I/O"] == "1.2MB / 856kB"
    assert result["BLOCK I/O"] == "1.5GB / 10MB"
    assert result["PIDS"] == "5"


def test_parse_docker_compose_usage_skips_mem_usage_when_not_split_by_slash() -> None:
    sample_output = "MEM USAGE / LIMIT   PIDS\nno-slash-value-xxx  5"

    result = parse_docker_compose_usage(sample_output)

    assert result == {"PIDS": "5"}


def test_parse_docker_compose_usage_no_trailing_column_found() -> None:
    sample_output = "CONTAINER ID   NAME   CPU %\nabc123def456  app-1  1.2%"

    result = parse_docker_compose_usage(sample_output)

    assert set(result) == {"CONTAINER ID", "NAME", "CPU %"}


@mock.patch("deepfellow.common.docker.run")
def test_is_docker_installed_returns_true_on_success(mock_run: Mock) -> None:
    mock_run.return_value = "Docker version 27.0.0"

    result = is_docker_installed()

    assert result is True


@mock.patch("deepfellow.common.docker.run")
def test_is_user_allowed_to_use_docker_returns_true_on_success(mock_run: Mock) -> None:
    mock_run.return_value = "CONTAINER ID"

    result = is_user_allowed_to_use_docker()

    assert result is True


@mock.patch("deepfellow.common.docker.run")
def test_is_user_allowed_to_use_docker_returns_false_on_docker_error(mock_run: Mock) -> None:
    mock_run.side_effect = DockerError(1, "docker")

    result = is_user_allowed_to_use_docker()

    assert result is False


@pytest.mark.parametrize(
    ("groups_output", "expected"),
    [
        ("user docker sudo", True),
        ("user sudo", False),
        (None, False),
    ],
)
@mock.patch("deepfellow.common.docker.run")
def test_is_user_in_docker_group(mock_run: Mock, groups_output: str | None, expected: bool) -> None:
    mock_run.return_value = groups_output

    result = is_user_in_docker_group()

    assert result is expected


@mock.patch.object(Path, "exists", return_value=False)
def test_is_docker_group_available_returns_false_when_file_missing(mock_exists: Mock) -> None:
    result = is_docker_group_available()

    assert result is False


@mock.patch.object(Path, "read_text", return_value="docker:x:999:someuser\nother:x:1:\n")
@mock.patch.object(Path, "exists", return_value=True)
def test_is_docker_group_available_returns_true_when_group_present(mock_exists: Mock, mock_read_text: Mock) -> None:
    result = is_docker_group_available()

    assert result is True


@mock.patch.object(Path, "read_text", return_value="other:x:1:\n")
@mock.patch.object(Path, "exists", return_value=True)
def test_is_docker_group_available_returns_false_when_group_absent(mock_exists: Mock, mock_read_text: Mock) -> None:
    result = is_docker_group_available()

    assert result is False


@mock.patch.object(Path, "stat", autospec=True)
def test_is_rootful_socket_returns_true_when_owned_by_root(mock_stat: Mock) -> None:
    mock_stat.return_value = Mock(st_uid=0)

    result = _is_rootful_socket("/run/docker.sock")

    assert result is True
    assert mock_stat.call_args == mock.call(Path("/run/docker.sock"))


@mock.patch.object(Path, "stat", autospec=True)
def test_is_rootful_socket_returns_false_when_owned_by_user(mock_stat: Mock) -> None:
    mock_stat.return_value = Mock(st_uid=1000)

    result = _is_rootful_socket("/run/user/1000/docker.sock")

    assert result is False


@mock.patch.object(Path, "stat", autospec=True, side_effect=FileNotFoundError)
def test_is_rootful_socket_returns_false_when_stat_fails(mock_stat: Mock) -> None:
    result = _is_rootful_socket("/nonexistent/docker.sock")

    assert result is False


def test_find_socket_returns_docker_host_when_unix_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCKER_HOST", "unix:///var/run/docker.sock")

    result = _find_socket()

    assert result == "/var/run/docker.sock"


@mock.patch("deepfellow.common.docker.run")
def test_find_socket_returns_host_from_docker_context_inspect(mock_run: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    mock_run.return_value = "unix:///run/docker.sock\n"

    result = _find_socket()

    assert result == "/run/docker.sock"


@mock.patch.object(Path, "is_socket", autospec=True)
@mock.patch("deepfellow.common.docker.run")
def test_find_socket_ignores_non_unix_docker_context_host(
    mock_run: Mock, mock_is_socket: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    mock_run.return_value = "tcp://1.2.3.4:2375"
    mock_is_socket.return_value = True

    result = _find_socket()

    assert result == "/run/user/1000/docker.sock"


@mock.patch.object(Path, "is_socket", autospec=True)
@mock.patch("deepfellow.common.docker.run")
def test_find_socket_returns_xdg_runtime_rootless_socket(
    mock_run: Mock, mock_is_socket: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    mock_run.return_value = None
    mock_is_socket.return_value = True

    result = _find_socket()

    assert result == "/run/user/1000/docker.sock"


@mock.patch("deepfellow.common.docker.os.getuid", return_value=1000)
@mock.patch.object(Path, "is_socket", autospec=True)
@mock.patch("deepfellow.common.docker.run")
def test_find_socket_falls_back_to_uid_path_when_xdg_socket_missing(
    mock_run: Mock, mock_is_socket: Mock, mock_getuid: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/2000")
    mock_run.return_value = None
    mock_is_socket.side_effect = lambda self: str(self) == "/run/user/1000/docker.sock"

    result = _find_socket()

    assert result == "/run/user/1000/docker.sock"


@mock.patch("deepfellow.common.docker.os.getuid", return_value=1000)
@mock.patch.object(Path, "is_socket", autospec=True)
@mock.patch("deepfellow.common.docker.run")
def test_find_socket_returns_uid_rootless_socket_when_no_xdg_runtime_dir(
    mock_run: Mock, mock_is_socket: Mock, mock_getuid: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    mock_run.return_value = None
    mock_is_socket.return_value = True

    result = _find_socket()

    assert result == "/run/user/1000/docker.sock"


@mock.patch("deepfellow.common.docker.os.getuid", return_value=1000)
@mock.patch.object(Path, "is_socket", autospec=True)
@mock.patch("deepfellow.common.docker.run")
def test_find_socket_returns_rootful_socket_when_no_rootless_socket(
    mock_run: Mock, mock_is_socket: Mock, mock_getuid: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    mock_run.return_value = None
    mock_is_socket.side_effect = lambda self: str(self) == "/run/docker.sock"

    result = _find_socket()

    assert result == "/run/docker.sock"


@mock.patch("deepfellow.common.docker.run")
def test_find_socket_detects_real_unix_socket(mock_run: Mock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    mock_run.return_value = None
    socket_path = tmp_path / "docker.sock"
    unix_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    unix_socket.bind(str(socket_path))

    try:
        result = _find_socket()
    finally:
        unix_socket.close()

    assert result == str(socket_path)


@mock.patch("deepfellow.common.docker.os.getuid", return_value=1000)
@mock.patch.object(Path, "is_socket", autospec=True, return_value=False)
@mock.patch("deepfellow.common.docker.run")
def test_find_socket_raises_docker_socket_not_found_error(
    mock_run: Mock, mock_is_socket: Mock, mock_getuid: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    mock_run.return_value = None

    with pytest.raises(DockerSocketNotFoundError) as exc_info:
        _find_socket()

    assert str(exc_info.value) == (
        "Could not find the Docker socket. Checked DOCKER_HOST, "
        "`docker context inspect` and /run/user/1000/docker.sock, /run/docker.sock. "
        "Set DOCKER_HOST=unix:///path/to/docker.sock to point at it."
    )


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker._is_rootful_socket", return_value=False)
@mock.patch("deepfellow.common.docker._find_socket", return_value="/run/user/1000/docker.sock")
def test_get_socket_returns_rootless_socket_without_warning(
    mock_find_socket: Mock, mock_is_rootful_socket: Mock, mock_echo: Mock
) -> None:
    result = get_socket()

    assert result == "/run/user/1000/docker.sock"
    assert mock_is_rootful_socket.call_args == mock.call("/run/user/1000/docker.sock")
    assert mock_echo.warning.call_count == 0
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker._is_rootful_socket", return_value=True)
@mock.patch("deepfellow.common.docker._find_socket", return_value="/run/docker.sock")
def test_get_socket_returns_rootful_socket_when_allow_rootful(
    mock_find_socket: Mock, mock_is_rootful_socket: Mock, mock_echo: Mock
) -> None:
    result = get_socket(allow_rootful=True)

    assert result == "/run/docker.sock"
    assert mock_echo.warning.call_count == 1
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker._is_rootful_socket", return_value=True)
@mock.patch("deepfellow.common.docker._find_socket", return_value="/run/docker.sock")
def test_get_socket_returns_rootful_socket_when_user_confirms(
    mock_find_socket: Mock, mock_is_rootful_socket: Mock, mock_echo: Mock
) -> None:
    mock_echo.confirm.return_value = True

    result = get_socket(allow_rootful=False)

    assert result == "/run/docker.sock"
    assert mock_echo.warning.call_count == 1
    assert mock_echo.confirm.call_args == mock.call("Do you want to continue?", default=False, ignore_yes=True)


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker._is_rootful_socket", return_value=True)
@mock.patch("deepfellow.common.docker._find_socket", return_value="/run/docker.sock")
def test_get_socket_raises_exit_when_rootful_declined(
    mock_find_socket: Mock, mock_is_rootful_socket: Mock, mock_echo: Mock
) -> None:
    mock_echo.confirm.return_value = False

    with pytest.raises(typer.Exit):
        get_socket(allow_rootful=False)

    assert mock_echo.warning.call_count == 1
    assert mock_echo.error.call_args == mock.call(
        "Aborted: rootful Docker not allowed. Re-run with --allow-rootful to continue anyway."
    )


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker._is_rootful_socket", return_value=True)
def test_get_socket_warns_when_docker_host_points_to_rootful_socket(
    mock_is_rootful_socket: Mock, mock_echo: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCKER_HOST", "unix:///var/run/docker.sock")

    result = get_socket(allow_rootful=True)

    assert result == "/var/run/docker.sock"
    assert mock_is_rootful_socket.call_args == mock.call("/var/run/docker.sock")
    assert mock_echo.warning.call_count == 1


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker._is_rootful_socket", return_value=True)
@mock.patch("deepfellow.common.docker.run")
def test_get_socket_warns_when_docker_context_points_to_rootful_socket(
    mock_run: Mock, mock_is_rootful_socket: Mock, mock_echo: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    mock_run.return_value = "unix:///var/run/docker.sock\n"
    mock_echo.confirm.return_value = False

    with pytest.raises(typer.Exit):
        get_socket(allow_rootful=False)

    assert mock_is_rootful_socket.call_args == mock.call("/var/run/docker.sock")
    assert mock_echo.warning.call_count == 1


@mock.patch("deepfellow.common.docker._is_rootful_socket")
@mock.patch("deepfellow.common.docker._find_socket", side_effect=DockerSocketNotFoundError)
def test_get_socket_raises_docker_socket_not_found_error(mock_find_socket: Mock, mock_is_rootful_socket: Mock) -> None:
    with pytest.raises(DockerSocketNotFoundError):
        get_socket()

    assert mock_is_rootful_socket.call_count == 0


@mock.patch("deepfellow.common.docker.run")
def test_list_networks_raises_when_result_none(mock_run: Mock) -> None:
    mock_run.return_value = None

    with pytest.raises(DockerNetworkError):
        list_networks()


@mock.patch("deepfellow.common.docker.run")
def test_list_networks_filters_empty_lines(mock_run: Mock) -> None:
    mock_run.return_value = "bridge\nhost\n\ndeepfellow-infra-net\n"

    result = list_networks()

    assert result == ["bridge", "host", "deepfellow-infra-net"]


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
def test_create_network_calls_run_and_logs_debug(mock_run: Mock, mock_echo: Mock) -> None:
    create_network("deepfellow-net")

    assert mock_run.call_count == 1
    assert mock_run.call_args == mock.call(
        ["docker", "network", "create", "--driver", "bridge", "deepfellow-net"], raises=DockerError, quiet=True
    )
    assert mock_echo.debug.call_count == 1


@mock.patch("deepfellow.common.docker.run")
def test_create_network_raises_docker_network_error_on_failure(mock_run: Mock) -> None:
    mock_run.side_effect = DockerError(1, "docker")

    with pytest.raises(DockerNetworkError):
        create_network("deepfellow-net")


@mock.patch("deepfellow.common.docker.create_network")
@mock.patch("deepfellow.common.docker.list_networks")
def test_ensure_network_creates_network_when_missing(mock_list_networks: Mock, mock_create_network: Mock) -> None:
    mock_list_networks.return_value = []

    ensure_network("deepfellow-net")

    assert mock_create_network.call_count == 1
    assert mock_create_network.call_args == mock.call("deepfellow-net", "bridge")


@mock.patch("deepfellow.common.docker.create_network")
@mock.patch("deepfellow.common.docker.list_networks")
def test_ensure_network_skips_creation_when_present(mock_list_networks: Mock, mock_create_network: Mock) -> None:
    mock_list_networks.return_value = ["deepfellow-net"]

    ensure_network("deepfellow-net")

    assert mock_create_network.call_count == 0


def test_add_network_to_service_creates_networks_list_when_missing() -> None:
    service: dict = {}

    add_network_to_service(service, "deepfellow-net")

    assert service == {"networks": ["deepfellow-net"]}


def test_add_network_to_service_skips_duplicate() -> None:
    service: dict = {"networks": ["deepfellow-net"]}

    add_network_to_service(service, "deepfellow-net")

    assert service == {"networks": ["deepfellow-net"]}


def test_add_network_to_service_appends_when_other_networks_present() -> None:
    service: dict = {"networks": ["other-net"]}

    add_network_to_service(service, "deepfellow-net")

    assert service == {"networks": ["other-net", "deepfellow-net"]}


def test_ca_trust_volume_mounts_trust_dir_read_only() -> None:
    result = ca_trust_volume(Path("/x/infra"))

    assert result == "/x/infra/trust:/trust:ro"


def test_ca_trust_volume_makes_relative_directory_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    result = ca_trust_volume(Path("myinfra"))

    assert result == f"{tmp_path.resolve() / 'myinfra' / 'trust'}:/trust:ro"


@mock.patch("deepfellow.common.docker.write_ca_bundle")
def test_write_ca_trust_bundle_writes_bundle_to_trust_dir(mock_write_ca_bundle: mock.MagicMock) -> None:
    write_ca_trust_bundle(Path("/x/infra"))

    assert mock_write_ca_bundle.call_count == 1
    assert mock_write_ca_bundle.call_args == mock.call(Path("/x/infra/trust"))


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.write_ca_bundle")
def test_write_ca_trust_bundle_shows_error_and_exits_on_ca_error(
    mock_write_ca_bundle: mock.MagicMock, mock_echo: mock.MagicMock
) -> None:
    mock_write_ca_bundle.side_effect = CAError("The CA certificate is malformed.")

    with pytest.raises(typer.Exit):
        write_ca_trust_bundle(Path("/x/infra"))

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call("The CA certificate is malformed.")


@mock.patch("deepfellow.common.docker.write_ca_bundle")
def test_refresh_ca_trust_bundle_writes_when_trust_mounted(mock_write_ca_bundle: mock.MagicMock) -> None:
    service = {"volumes": ["/x/infra/storage:/storage", "/x/infra/trust:/trust:ro"]}

    refresh_ca_trust_bundle(Path("/x/infra"), service)

    assert mock_write_ca_bundle.call_count == 1
    assert mock_write_ca_bundle.call_args == mock.call(Path("/x/infra/trust"))


@pytest.mark.parametrize(
    "service",
    [
        {},
        {"volumes": ["/x/infra/storage:/storage"]},
        {"volumes": ["/x/infra/ssl:/ssl"]},
    ],
)
@mock.patch("deepfellow.common.docker.write_ca_bundle")
def test_refresh_ca_trust_bundle_skips_when_not_mounted(
    mock_write_ca_bundle: mock.MagicMock, service: dict[str, list[str]], tmp_path: Path
) -> None:
    refresh_ca_trust_bundle(tmp_path, service)

    assert mock_write_ca_bundle.call_count == 0
    assert not (tmp_path / "trust").exists()


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.write_ca_bundle")
def test_refresh_ca_trust_bundle_warns_and_keeps_existing_bundle_on_ca_error(
    mock_write_ca_bundle: mock.MagicMock, mock_echo: mock.MagicMock, tmp_path: Path
) -> None:
    (tmp_path / "trust").mkdir()
    (tmp_path / "trust" / "ca-bundle.pem").write_bytes(b"old bundle")
    mock_write_ca_bundle.side_effect = CAError("The CA certificate is malformed.")

    refresh_ca_trust_bundle(tmp_path, {"volumes": [f"{tmp_path}/trust:/trust:ro"]})

    assert mock_echo.warning.call_count == 1
    assert mock_echo.warning.call_args == mock.call(
        "Couldn't refresh the CA trust bundle, keeping the previous one: The CA certificate is malformed."
    )
    assert mock_echo.error.call_count == 0


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.write_ca_bundle")
def test_refresh_ca_trust_bundle_warns_that_https_fails_when_no_bundle_to_keep(
    mock_write_ca_bundle: mock.MagicMock, mock_echo: mock.MagicMock, tmp_path: Path
) -> None:
    mock_write_ca_bundle.side_effect = CAError("The CA certificate is malformed.")

    refresh_ca_trust_bundle(tmp_path, {"volumes": [f"{tmp_path}/trust:/trust:ro"]})

    assert mock_echo.warning.call_count == 1
    message = mock_echo.warning.call_args.args[0]
    assert message.startswith(f"Couldn't write the CA trust bundle {tmp_path / 'trust' / 'ca-bundle.pem'}: ")
    assert "The CA certificate is malformed." in message
    assert "can't make HTTPS connections" in message
    assert "keeping the previous one" not in message


@pytest.mark.parametrize(
    ("bind_address", "expected"),
    [
        ("", "localhost"),
        ("0.0.0.0", "localhost"),
        ("[::]", "localhost"),
        ("127.0.0.1", "127.0.0.1"),
        ("10.0.0.5", "10.0.0.5"),
        ("[::1]", "[::1]"),
    ],
)
def test_local_host_returns_host_reaching_bind_address(bind_address: str, expected: str) -> None:
    result = local_host(bind_address)

    assert result == expected


@pytest.mark.parametrize(
    ("bind_address", "expected"),
    [
        ("", True),
        ("0.0.0.0", True),
        ("[::]", True),
        ("127.0.0.1", False),
        ("10.0.0.5", False),
        ("[::1]", False),
    ],
)
def test_is_all_interfaces_detects_unspecified_address(bind_address: str, expected: bool) -> None:
    result = is_all_interfaces(bind_address)

    assert result is expected


@pytest.mark.parametrize(
    ("port", "bind_address", "expected"),
    [
        ("8000", None, "http://localhost:8000"),
        (8000, "", "http://localhost:8000"),
        ("8000", "127.0.0.1", "http://127.0.0.1:8000"),
        ("8000", "[::1]", "http://[::1]:8000"),
    ],
)
def test_local_url_builds_url_for_bind_address(port: str | int, bind_address: str | None, expected: str) -> None:
    result = local_url(port, bind_address)

    assert result == expected


@mock.patch("deepfellow.common.docker.run")
def test_is_service_running_returns_true_when_running(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.return_value = "NAME            IMAGE\ninfra-infra-1   some-image"

    result = is_service_running("infra", tmp_path)

    assert result is True
    assert mock_run.call_args == mock.call(
        ["docker", "compose", "ps", "infra", "--status", "running"],
        cwd=tmp_path,
        raises=DockerError,
        capture_output=True,
    )


@mock.patch("deepfellow.common.docker.run")
def test_is_service_running_returns_false_when_not_running(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.return_value = "NAME            IMAGE"

    result = is_service_running("infra", tmp_path)

    assert result is False


@mock.patch("deepfellow.common.docker.run")
def test_is_service_running_returns_false_on_docker_error(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.side_effect = DockerError(1, "docker")

    result = is_service_running("infra", tmp_path)

    assert result is False


@mock.patch("deepfellow.common.docker.run")
def test_is_service_running_or_raise_returns_true_when_running(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.return_value = "NAME            IMAGE\ninfra-infra-1   some-image"

    result = is_service_running_or_raise("infra", tmp_path)

    assert result is True
    assert mock_run.call_args == mock.call(
        ["docker", "compose", "ps", "infra", "--status", "running"],
        cwd=tmp_path,
        raises=DockerError,
        capture_output=True,
    )


@mock.patch("deepfellow.common.docker.run")
def test_is_service_running_or_raise_returns_false_when_not_running(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.return_value = "NAME            IMAGE"

    result = is_service_running_or_raise("infra", tmp_path)

    assert result is False


@mock.patch("deepfellow.common.docker.run")
def test_is_service_running_or_raise_raises_on_docker_error(mock_run: Mock, tmp_path: Path) -> None:
    """Unlike `is_service_running()`, a `docker compose ps` failure must propagate, not read as 'not running'."""
    mock_run.side_effect = DockerError(1, "docker")

    with pytest.raises(DockerError):
        is_service_running_or_raise("infra", tmp_path)


def test_get_docker_network_returns_subnet_value(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("DF_INFRA_DOCKER_SUBNET=172.20.0.0/16\n")

    result = get_docker_network(tmp_path)

    assert result == "172.20.0.0/16"


def test_get_docker_network_returns_empty_string_when_missing(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("DF_OTHER_VAR=value\n")

    result = get_docker_network(tmp_path)

    assert result == ""


@mock.patch("deepfellow.common.docker.run")
def test_volume_exists_returns_true_on_success(mock_run: Mock) -> None:
    result = volume_exists("server_mongo")

    assert result is True
    assert mock_run.call_count == 1
    assert mock_run.call_args == mock.call(
        ["docker", "volume", "inspect", "server_mongo"], capture_output=True, raises=DockerError
    )


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
def test_volume_exists_returns_false_on_docker_error(mock_run: Mock, mock_echo: Mock) -> None:
    error = DockerError("No such volume: server_mongo")
    mock_run.side_effect = error

    result = volume_exists("server_mongo")

    assert result is False
    assert mock_echo.debug.call_count == 1
    assert mock_echo.debug.call_args == mock.call(error)
    assert mock_echo.error.call_count == 0


@mock.patch("deepfellow.common.docker.run")
def test_volume_exists_or_raise_returns_true_on_success(mock_run: Mock) -> None:
    result = volume_exists_or_raise("server_mongo")

    assert result is True
    assert mock_run.call_count == 1
    assert mock_run.call_args == mock.call(
        ["docker", "volume", "inspect", "server_mongo"], capture_output=True, raises=DockerError
    )


@mock.patch("deepfellow.common.docker.run")
def test_volume_exists_or_raise_returns_false_on_confirmed_absence(mock_run: Mock) -> None:
    mock_run.side_effect = DockerError("No such volume: server_mongo")

    result = volume_exists_or_raise("server_mongo")

    assert result is False


@mock.patch("deepfellow.common.docker.run")
def test_volume_exists_or_raise_reraises_on_unrelated_failure(mock_run: Mock) -> None:
    error = DockerError("Cannot connect to the Docker daemon")
    mock_run.side_effect = error

    with pytest.raises(DockerError) as exc_info:
        volume_exists_or_raise("server_mongo")

    assert exc_info.value is error


@mock.patch("deepfellow.common.docker.run")
def test_remove_volume_calls_docker_volume_rm(mock_run: Mock) -> None:
    remove_volume("server_mongo")

    assert mock_run.call_count == 1
    assert mock_run.call_args == mock.call(
        ["docker", "volume", "rm", "server_mongo"], capture_output=True, raises=DockerError
    )


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
def test_remove_volume_raises_docker_error_on_failure(mock_run: Mock, mock_echo: Mock) -> None:
    error = DockerError("volume in use")
    mock_run.side_effect = error

    with pytest.raises(DockerError) as exc_info:
        remove_volume("server_mongo")

    assert exc_info.value is error
    assert mock_echo.debug.call_count == 1
    assert mock_echo.debug.call_args == mock.call(error)


@mock.patch("deepfellow.common.docker.run")
def test_resolve_compose_volume_name_returns_resolved_name(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.return_value = '{"volumes": {"mongo": {"name": "server_mongo"}}}'

    result = resolve_compose_volume_name(tmp_path, "mongo")

    assert result == "server_mongo"
    assert mock_run.call_count == 1
    call_args = mock_run.call_args
    assert call_args.args == (["docker", "compose", "-f", "-", "config", "--format", "json"],)
    assert call_args.kwargs["cwd"] == tmp_path
    assert call_args.kwargs["capture_output"] is True
    assert call_args.kwargs["raises"] is DockerError

    # Assert the two invariants that actually matter (rather than the exact serialized YAML,
    # which is an implementation detail): the volume key is declared, and some service mounts
    # it - Compose drops a volume from its resolved output entirely if no service references it
    # (see commit 8203fd1), so the second invariant is what the synthetic compose file exists to
    # guarantee.
    synthetic_compose = yaml.safe_load(call_args.kwargs["input"])
    assert "mongo" in synthetic_compose.get("volumes", {})
    assert any(
        any(mount.startswith("mongo:") for mount in service.get("volumes", []))
        for service in synthetic_compose.get("services", {}).values()
    )


@mock.patch("deepfellow.common.docker.run")
def test_resolve_compose_volume_name_returns_none_when_key_absent(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.return_value = '{"volumes": {"other": {"name": "server_other"}}}'

    result = resolve_compose_volume_name(tmp_path, "mongo")

    assert result is None


@mock.patch("deepfellow.common.docker.run")
def test_resolve_compose_volume_name_returns_none_on_empty_result(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.return_value = ""

    result = resolve_compose_volume_name(tmp_path, "mongo")

    assert result is None


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
def test_resolve_compose_volume_name_returns_none_on_docker_error(
    mock_run: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    error = DockerError("docker: command not found")
    mock_run.side_effect = error

    result = resolve_compose_volume_name(tmp_path, "mongo")

    assert result is None
    assert mock_echo.debug.call_count == 1
    assert mock_echo.debug.call_args == mock.call(error)
    assert mock_echo.error.call_count == 0


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
def test_resolve_compose_volume_name_returns_none_on_malformed_json(
    mock_run: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    mock_run.return_value = "not valid json"

    result = resolve_compose_volume_name(tmp_path, "mongo")

    assert result is None
    assert mock_echo.debug.call_count == 1
    assert mock_echo.error.call_count == 0


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
def test_resolve_compose_volume_name_returns_none_when_volumes_key_is_null(
    mock_run: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    mock_run.return_value = '{"volumes": null}'

    result = resolve_compose_volume_name(tmp_path, "mongo")

    assert result is None
    assert mock_echo.debug.call_count == 0
    assert mock_echo.error.call_count == 0


@mock.patch("deepfellow.common.docker.run")
def test_docker_ps_returns_parsed_containers_on_success(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.return_value = (
        "NAME            IMAGE                                                 COMMAND                  "
        "SERVICE   CREATED       STATUS          PORTS\n"
        'infra-infra-1   hub.simplito.com/deepfellow/deepfellow-infra:0.15.0   "./.venv/bin/uvicorn…"   infra     '
        "2 weeks ago   Up 14 minutes   0.0.0.0:8086->8086/tcp, [::]:8086->8086/tcp"
    )

    result = docker_ps(tmp_path, "infra")

    assert result is not None
    assert result["NAME"] == "infra-infra-1"
    assert result["STATUS"] == "Up 14 minutes"


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
def test_docker_ps_returns_none_when_run_raises(mock_run: Mock, mock_echo: Mock, tmp_path: Path) -> None:
    mock_run.side_effect = Exception("boom")

    result = docker_ps(tmp_path, "infra")

    assert result is None
    assert mock_echo.error.call_args == mock.call("Failed to get docker status from infra")


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
def test_docker_ps_returns_none_when_no_containers(mock_run: Mock, mock_echo: Mock, tmp_path: Path) -> None:
    mock_run.return_value = "NAME            IMAGE"

    result = docker_ps(tmp_path, "infra")

    assert result is None
    assert mock_echo.info.call_args == mock.call("No infra container is currently running.")


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
def test_docker_ps_raises_exit_when_parsing_fails(mock_run: Mock, mock_echo: Mock, tmp_path: Path) -> None:
    mock_run.return_value = "\ndata"

    with pytest.raises(typer.Exit):
        docker_ps(tmp_path, "infra")

    assert mock_echo.error.call_args == mock.call("Error parsing docker ps")


@mock.patch("deepfellow.common.docker.run")
def test_get_container_id_returns_result_on_success(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.return_value = "abc123\n"

    result = get_container_id(tmp_path, "infra")

    assert result == "abc123\n"
    assert mock_run.call_args == mock.call(
        ["docker", "compose", "ps", "infra", "-q"], cwd=tmp_path, capture_output=True
    )


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
def test_get_container_id_raises_exit_on_failure(mock_run: Mock, mock_echo: Mock, tmp_path: Path) -> None:
    mock_run.side_effect = Exception("boom")

    with pytest.raises(typer.Exit):
        get_container_id(tmp_path, "infra")

    assert mock_echo.error.call_args == mock.call("Failed to check container ID for infra")


@mock.patch("deepfellow.common.docker.run")
@mock.patch("deepfellow.common.docker.get_container_id")
def test_docker_stats_returns_parsed_stats_on_success(
    mock_get_container_id: Mock, mock_run: Mock, tmp_path: Path
) -> None:
    mock_get_container_id.return_value = "9c06fdf7cb59"
    mock_run.return_value = (
        "CONTAINER ID   NAME            CPU %     MEM USAGE / LIMIT     MEM %     NET I/O           BLOCK I/O    PIDS\n"
        "9c06fdf7cb59   infra-infra-1   0.21%     53.67MiB / 11.72GiB   0.45%     20.1kB / 5.48kB   353MB / 0B   2"
    )

    result = docker_stats(tmp_path, "infra")

    assert result is not None
    assert result["NAME"] == "infra-infra-1"
    assert result["MEM USAGE"] == "53.67MiB"


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
@mock.patch("deepfellow.common.docker.get_container_id")
def test_docker_stats_returns_none_when_run_raises(
    mock_get_container_id: Mock, mock_run: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    mock_get_container_id.return_value = "9c06fdf7cb59"
    mock_run.side_effect = Exception("boom")

    result = docker_stats(tmp_path, "infra")

    assert result is None
    assert mock_echo.error.call_args == mock.call("Failed to get docker stats for infra")


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
@mock.patch("deepfellow.common.docker.get_container_id")
def test_docker_stats_returns_none_when_no_containers(
    mock_get_container_id: Mock, mock_run: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    mock_get_container_id.return_value = "9c06fdf7cb59"
    mock_run.return_value = "CONTAINER ID   NAME"

    result = docker_stats(tmp_path, "infra")

    assert result is None
    assert mock_echo.info.call_args == mock.call("No infra container is currently running.")


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
@mock.patch("deepfellow.common.docker.get_container_id")
def test_docker_stats_raises_exit_when_parsing_fails(
    mock_get_container_id: Mock, mock_run: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    mock_get_container_id.return_value = "9c06fdf7cb59"
    mock_run.return_value = "\ndata"

    with pytest.raises(typer.Exit):
        docker_stats(tmp_path, "infra")

    assert mock_echo.error.call_args == mock.call("Error parsing docker response")


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.docker_stats")
@mock.patch("deepfellow.common.docker.docker_ps")
def test_print_docker_status_logs_error_when_no_data(
    mock_docker_ps: Mock, mock_docker_stats: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    mock_docker_ps.return_value = None
    mock_docker_stats.return_value = None

    print_docker_status(tmp_path, "infra")

    assert mock_echo.error.call_args == mock.call("Failed to get data from docker.")
    assert mock_echo.info.call_count == 0


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.docker_stats")
@mock.patch("deepfellow.common.docker.docker_ps")
def test_print_docker_status_prints_combined_info(
    mock_docker_ps: Mock, mock_docker_stats: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    mock_docker_ps.return_value = {
        "IMAGE": "nginx",
        "CREATED": "2 weeks ago",
        "STATUS": "Up 14 minutes",
        "PORTS": "80:80",
    }
    mock_docker_stats.return_value = {
        "CPU %": "1%",
        "MEM USAGE": "10MiB",
        "MEM LIMIT": "1GiB",
        "NET I/O": "1kB / 1kB",
        "BLOCK I/O": "2kB / 2kB",
    }

    print_docker_status(tmp_path, "infra")

    assert mock_echo.info.call_count == 1
    assert mock_echo.info.call_args == mock.call(
        "image: nginx"
        "\ncreated: 2 weeks ago"
        "\nstatus: Up 14 minutes"
        "\nports: 80:80"
        "\nCPU: 1%"
        "\nUsed memory: 10MiB"
        "\nMemory limit: 1GiB"
        "\nNET I/O: 1kB / 1kB"
        "\nDisk I/O: 2kB / 2kB"
    )


@pytest.mark.parametrize(
    ("ports", "expected"),
    [
        (["${DF_MONGO_PORT}:27017"], True),
        (["127.0.0.1:6333:6333", "6334:6334"], True),
        (["127.0.0.1:6333:6333"], False),
        (["${DF_INTERNAL_BIND_ADDRESS-127.0.0.1}:${DF_MONGO_PORT}:27017"], False),
        ([{"target": 27017, "published": 27017}], False),
        ([133342], False),
        ([], False),
    ],
)
def test_has_unbound_port_mappings_detects_mapping_without_host_address(ports: list, expected: bool) -> None:
    result = has_unbound_port_mappings({"ports": ports})

    assert result is expected


def test_has_unbound_port_mappings_returns_false_without_ports() -> None:
    result = has_unbound_port_mappings({"expose": ["27017"]})

    assert result is False


def test_bind_port_mappings_prefixes_only_unbound_mappings() -> None:
    long_syntax = {"target": 8080, "published": 8080}
    service: dict = {"ports": ["6333:6333", "127.0.0.1:6334:6334", long_syntax, 133342]}

    result = bind_port_mappings(service, "${BIND-127.0.0.1}")

    assert result is True
    assert service["ports"] == ["${BIND-127.0.0.1}:6333:6333", "127.0.0.1:6334:6334", long_syntax, 133342]


def test_bind_port_mappings_leaves_service_untouched_when_nothing_to_bind() -> None:
    service: dict = {"expose": ["27017"]}

    result = bind_port_mappings(service, "${BIND-127.0.0.1}")

    assert result is False
    assert service == {"expose": ["27017"]}


@mock.patch("deepfellow.common.docker.run")
def test_get_running_service_image_returns_image_when_running(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.return_value = "hub.simplito.com/deepfellow/deepfellow-server:v1.2.3\n"

    result = get_running_service_image("server", tmp_path)

    assert result == "hub.simplito.com/deepfellow/deepfellow-server:v1.2.3"
    assert mock_run.call_args == mock.call(
        ["docker", "compose", "ps", "server", "--status", "running", "--format", "{{.Image}}"],
        cwd=tmp_path,
        raises=DockerError,
        capture_output=True,
    )


@mock.patch("deepfellow.common.docker.run")
def test_get_running_service_image_returns_none_when_not_running(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.return_value = ""

    result = get_running_service_image("server", tmp_path)

    assert result is None


@mock.patch("deepfellow.common.docker.run")
def test_get_running_service_image_returns_none_on_docker_error(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.side_effect = DockerError("docker")

    result = get_running_service_image("server", tmp_path)

    assert result is None


@mock.patch("deepfellow.common.echo.Confirm.ask", return_value=False)
@mock.patch("deepfellow.common.echo.state", mock.Mock(yes=True, non_interactive=False))
@mock.patch("deepfellow.common.docker._is_rootful_socket", return_value=True)
@mock.patch("deepfellow.common.docker._find_socket", return_value="/run/docker.sock")
def test_get_socket_raises_exit_when_rootful_and_yes_flag_does_not_confirm(
    mock_find_socket: Mock, mock_is_rootful_socket: Mock, mock_ask: Mock
) -> None:
    with pytest.raises(typer.Exit):
        get_socket(allow_rootful=False)

    assert mock_ask.call_count == 1


@mock.patch("deepfellow.common.docker.run")
def test_service_health_returns_status_from_compose_ps(mock_run: mock.MagicMock, tmp_path: Path) -> None:
    mock_run.return_value = "unhealthy\n"

    result = service_health(tmp_path, "nightshift")

    assert result == "unhealthy"
    assert mock_run.call_count == 1
    assert mock_run.call_args == mock.call(
        ["docker", "compose", "ps", "nightshift", "--format", "{{.Health}}"],
        cwd=tmp_path,
        capture_output=True,
        raises=DockerError,
    )


@mock.patch("deepfellow.common.docker.echo")
@mock.patch("deepfellow.common.docker.run")
def test_service_health_returns_none_when_compose_ps_fails(
    mock_run: mock.MagicMock,
    mock_echo: mock.MagicMock,
    tmp_path: Path,
) -> None:
    ps_error = DockerError("docker: command not found")
    mock_run.side_effect = ps_error

    result = service_health(tmp_path, "nightshift")

    assert result is None
    assert mock_echo.debug.call_count == 1
    assert mock_echo.debug.call_args == mock.call(ps_error)


def test_enable_uvicorn_ssl_adds_ssl_envs_after_existing_ones() -> None:
    service = {"environment": ["DF_NAME=infra"]}

    enable_uvicorn_ssl(service)

    assert service["environment"] == [
        "DF_NAME=infra",
        "UVICORN_SSL_KEYFILE=/ssl/key.pem",
        "UVICORN_SSL_CERTFILE=/ssl/cert.pem",
    ]


def test_enable_uvicorn_ssl_replaces_existing_ssl_envs_without_duplicates() -> None:
    service = {"environment": ["UVICORN_SSL_KEYFILE=/old/key.pem", "DF_NAME=infra", "UVICORN_SSL_CERTFILE=/old.pem"]}

    enable_uvicorn_ssl(service)

    assert service["environment"] == [
        "DF_NAME=infra",
        "UVICORN_SSL_KEYFILE=/ssl/key.pem",
        "UVICORN_SSL_CERTFILE=/ssl/cert.pem",
    ]


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://infra:8086", "https://infra:8086"),
        ("https://infra:8086", "https://infra:8086"),
        ("http://example.com/http://path", "https://example.com/http://path"),
        ("ws://infra:8086", "ws://infra:8086"),
    ],
)
def test_to_https_switches_only_http_scheme(url: str, expected: str) -> None:
    result = to_https(url)

    assert result == expected


@pytest.mark.parametrize(
    ("url", "expected_cn", "expected_alt_names"),
    [
        (
            "https://df.example.com:8086",
            "df.example.com",
            "DNS:infra,DNS:localhost,IP:127.0.0.1,IP:::1,DNS:df.example.com",
        ),
        ("https://10.0.0.5:8086", "10.0.0.5", "DNS:infra,DNS:localhost,IP:127.0.0.1,IP:::1,IP:10.0.0.5"),
        ("https://[::1]:8086", "::1", "DNS:infra,DNS:localhost,IP:127.0.0.1,IP:::1"),
        ("https://infra:8086", "infra", "DNS:infra,DNS:localhost,IP:127.0.0.1,IP:::1"),
        ("https://localhost:8086", "localhost", "DNS:infra,DNS:localhost,IP:127.0.0.1,IP:::1"),
    ],
)
def test_self_signed_cert_name_args_covers_url_host_and_local_names(
    url: str, expected_cn: str, expected_alt_names: str
) -> None:
    result = self_signed_cert_name_args(url, "infra")

    assert result == ["-subj", f"/CN={expected_cn}", "-addext", f"subjectAltName={expected_alt_names}"]


def test_self_signed_cert_name_args_falls_back_to_localhost_without_host() -> None:
    result = self_signed_cert_name_args("not-a-url", "server")

    assert result == [
        "-subj",
        "/CN=localhost",
        "-addext",
        "subjectAltName=DNS:server,DNS:localhost,IP:127.0.0.1,IP:::1",
    ]


@mock.patch("deepfellow.common.docker.run")
def test_copy_ssl_files_from_service_reads_files_with_exec(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.side_effect = ["KEY\n", "CERT\n"]

    copy_ssl_files_from_service("infra", tmp_path, cwd=tmp_path)

    assert mock_run.call_args_list == [
        mock.call(
            ["docker", "compose", "exec", "-T", "infra", "cat", "/ssl/key.pem"], cwd=tmp_path, capture_output=True
        ),
        mock.call(
            ["docker", "compose", "exec", "-T", "infra", "cat", "/ssl/cert.pem"], cwd=tmp_path, capture_output=True
        ),
    ]
    assert (tmp_path / "key.pem").read_text() == "KEY\n"
    assert (tmp_path / "cert.pem").read_text() == "CERT\n"


@mock.patch("deepfellow.common.docker.run", side_effect=["KEY\n", "CERT\n"])
def test_copy_ssl_files_from_service_writes_key_owner_only(mock_run: Mock, tmp_path: Path) -> None:
    copy_ssl_files_from_service("server", tmp_path, cwd=tmp_path)

    assert (tmp_path / "key.pem").stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "cert.pem").stat().st_mode & 0o777 == 0o644


@mock.patch("deepfellow.common.docker.run", side_effect=["NEW KEY\n", "NEW CERT\n"])
def test_copy_ssl_files_from_service_overwrites_existing_key_and_restricts_its_mode(
    mock_run: Mock, tmp_path: Path
) -> None:
    key_file = tmp_path / "key.pem"
    key_file.write_text("OLD KEY WITH A LONGER BODY\n")
    key_file.chmod(0o644)

    copy_ssl_files_from_service("server", tmp_path, cwd=tmp_path)

    assert key_file.read_text() == "NEW KEY\n"
    assert key_file.stat().st_mode & 0o777 == 0o600


@mock.patch("deepfellow.common.docker.echo")
def test_load_install_compose_file_returns_compose_with_service(mock_echo: Mock, tmp_path: Path) -> None:
    (tmp_path / DOCKER_COMPOSE_CONFIG_FILENAME).write_text("services:\n  infra:\n    image: infra\n")

    result = load_install_compose_file(tmp_path, "infra", "Infra")

    assert result == {"services": {"infra": {"image": "infra"}}}
    assert mock_echo.error.call_count == 0


@mock.patch("deepfellow.common.docker.echo")
def test_load_install_compose_file_exits_when_file_missing(mock_echo: Mock, tmp_path: Path) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        load_install_compose_file(tmp_path, "infra", "Infra")

    assert exc_info.value.exit_code == 1
    assert mock_echo.error.call_args == mock.call(
        f"No DeepFellow Infra installation in {tmp_path}: compose.yaml is missing or incomplete"
    )
    assert mock_echo.info.call_args == mock.call("Call `deepfellow infra install`")


@mock.patch("deepfellow.common.docker.echo")
def test_load_install_compose_file_exits_when_service_missing(mock_echo: Mock, tmp_path: Path) -> None:
    (tmp_path / DOCKER_COMPOSE_CONFIG_FILENAME).write_text("services:\n  mongo:\n    image: mongo\n")

    with pytest.raises(typer.Exit):
        load_install_compose_file(tmp_path, "server", "Server")

    assert mock_echo.error.call_count == 1


@mock.patch("deepfellow.common.docker.echo")
def test_load_install_compose_file_exits_when_file_has_no_services(mock_echo: Mock, tmp_path: Path) -> None:
    (tmp_path / DOCKER_COMPOSE_CONFIG_FILENAME).write_text("services:\n")

    with pytest.raises(typer.Exit):
        load_install_compose_file(tmp_path, "server", "Server")

    assert mock_echo.error.call_count == 1


def test_copy_ssl_files_from_paths_writes_key_owner_only_whatever_the_source_mode(tmp_path: Path) -> None:
    source_key, source_cert, ssl_dir = tmp_path / "my-key.pem", tmp_path / "my-cert.pem", tmp_path / "ssl"
    source_key.write_text("KEY\n")
    source_key.chmod(0o644)
    source_cert.write_text("CERT\n")
    ssl_dir.mkdir()

    copy_ssl_files_from_paths(source_key, source_cert, ssl_dir)

    assert (ssl_dir / "key.pem").read_text() == "KEY\n"
    assert (ssl_dir / "key.pem").stat().st_mode & 0o777 == 0o600
    assert (ssl_dir / "cert.pem").read_text() == "CERT\n"
    assert (ssl_dir / "cert.pem").stat().st_mode & 0o777 == 0o644


def test_copy_ssl_files_from_paths_writes_nothing_when_a_source_is_missing(tmp_path: Path) -> None:
    source_key, ssl_dir = tmp_path / "my-key.pem", tmp_path / "ssl"
    source_key.write_text("KEY\n")
    ssl_dir.mkdir()

    with pytest.raises(FileNotFoundError) as exc_info:
        copy_ssl_files_from_paths(source_key, tmp_path / "missing.pem", ssl_dir)

    assert exc_info.value.filename == str(tmp_path / "missing.pem")
    assert list(ssl_dir.iterdir()) == []
