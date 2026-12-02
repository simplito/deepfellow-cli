# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.common.exceptions import InstallError
from deepfellow.common.state import state
from deepfellow.ti.install import _local_infra_defaults, install


@pytest.fixture
def non_interactive() -> Iterator[None]:
    state.non_interactive = True
    yield
    state.reset()


@pytest.fixture(autouse=True)
def infra_dir(tmp_path: Path) -> Iterator[Path]:
    """Point the local Infra lookup at tmp_path, so no test reads the real ~/.deepfellow/infra."""
    directory = tmp_path / "infra"
    with mock.patch("deepfellow.ti.install.DF_INFRA_DIRECTORY", directory):
        yield directory


def _call(directory: Path, **overrides: Any) -> None:
    kwargs: dict[str, Any] = {
        "directory": directory,
        "image": None,
        "local_image": None,
        "port": None,
        "bind_address": None,
        "docker_network": None,
        "infra_url": None,
        "infra_api_key": None,
        "nemo_endpoint": None,
        "force_install": False,
    } | overrides
    install(**kwargs)


def _write_infra_env(infra_dir: Path, content: str) -> None:
    infra_dir.mkdir()
    (infra_dir / ".env").write_text(content)


@mock.patch("deepfellow.ti.install.ti_url", return_value="http://localhost:8421")
@mock.patch("deepfellow.ti.install.install_util")
@mock.patch("deepfellow.ti.install.assert_docker")
def test_install_fresh_non_interactive_uses_defaults_and_local_infra(
    mock_assert_docker: Mock, mock_install: Mock, mock_url: Mock, tmp_path: Path, infra_dir: Path, non_interactive: None
) -> None:
    _write_infra_env(infra_dir, 'DF_INFRA_URL="https://infra:8086"\nDF_INFRA_API_KEY="infra-key"\n')
    directory = tmp_path / "ti"

    _call(directory)

    assert mock_install.call_args == mock.call(
        directory=directory,
        image="hub.simplito.com/deepfellow/deepfellow-ti:v0.1.0",
        port=8421,
        bind_address="",
        docker_network="deepfellow-infra-net",
        existing={},
        passed={"DF_INFRA_URL": "https://infra:8086", "DF_INFRA_API_KEY": "infra-key", "NEMO_ENDPOINT": ""},
        force_install=False,
        overwrite=None,
        reset=(),
        local_image=False,
    )


@mock.patch("deepfellow.ti.install.ti_url", return_value="http://localhost:8421")
@mock.patch("deepfellow.ti.install.install_util")
@mock.patch("deepfellow.ti.install.assert_docker")
def test_install_without_local_infra_leaves_infra_connection_unset(
    mock_assert_docker: Mock, mock_install: Mock, mock_url: Mock, tmp_path: Path, non_interactive: None
) -> None:
    _call(tmp_path / "ti")

    assert mock_install.call_args.kwargs["passed"] == {"DF_INFRA_URL": "", "DF_INFRA_API_KEY": "", "NEMO_ENDPOINT": ""}


@mock.patch("deepfellow.ti.install.ti_url", return_value="http://localhost:9000")
@mock.patch("deepfellow.ti.install.install_util")
@mock.patch("deepfellow.ti.install.assert_docker")
def test_install_given_values_win_over_local_infra(
    mock_assert_docker: Mock, mock_install: Mock, mock_url: Mock, tmp_path: Path, infra_dir: Path, non_interactive: None
) -> None:
    _write_infra_env(infra_dir, 'DF_INFRA_URL="http://infra:8086"\nDF_INFRA_API_KEY="infra-key"\n')

    _call(
        tmp_path / "ti",
        port=9000,
        infra_url="http://other:8086",
        infra_api_key="other-key",
        nemo_endpoint="http://nemo:8000",
    )

    assert mock_install.call_args.kwargs["port"] == 9000
    assert mock_install.call_args.kwargs["passed"] == {
        "DF_INFRA_URL": "http://other:8086",
        "DF_INFRA_API_KEY": "other-key",
        "NEMO_ENDPOINT": "http://nemo:8000",
    }


@mock.patch("deepfellow.ti.install.ti_url", return_value="http://localhost:8421")
@mock.patch("deepfellow.ti.install.install_util")
@mock.patch("deepfellow.ti.install.echo")
@mock.patch("deepfellow.ti.install.assert_docker")
def test_install_interactive_asks_for_port_infra_and_nemo(
    mock_assert_docker: Mock, mock_echo: Mock, mock_install: Mock, mock_url: Mock, tmp_path: Path, infra_dir: Path
) -> None:
    _write_infra_env(infra_dir, 'DF_INFRA_URL="http://infra:8086"\nDF_INFRA_API_KEY="infra-key"\n')
    mock_echo.prompt_until_valid.side_effect = [9000, "http://infra:8086", "infra-key", ""]

    _call(tmp_path / "ti")

    prompts = mock_echo.prompt_until_valid.call_args_list
    assert prompts[0].args[0] == "Port to serve DeepFellow Threat Intelligence from"
    assert prompts[0].kwargs["default"] == 8421
    assert prompts[1].kwargs["default"] == "http://infra:8086"
    assert prompts[2].kwargs["default"] == "infra-key"
    assert prompts[2].kwargs["password"] is True
    assert prompts[3].kwargs["default"] == ""
    assert mock_install.call_args.kwargs["port"] == 9000
    assert mock_install.call_args.kwargs["passed"] == {
        "DF_INFRA_URL": "http://infra:8086",
        "DF_INFRA_API_KEY": "infra-key",
        "NEMO_ENDPOINT": "",
    }


@mock.patch("deepfellow.ti.install.ti_url", return_value="http://localhost:8421")
@mock.patch("deepfellow.ti.install.install_util")
@mock.patch("deepfellow.ti.install.confirm_overwrite", return_value=True)
@mock.patch("deepfellow.ti.install.echo")
@mock.patch("deepfellow.ti.install.assert_docker")
def test_install_reinstall_asks_whether_to_keep_each_api_key(
    mock_assert_docker: Mock,
    mock_echo: Mock,
    mock_confirm_overwrite: Mock,
    mock_install: Mock,
    mock_url: Mock,
    ti_dir: Path,
) -> None:
    mock_echo.prompt_until_valid.side_effect = [8421, "http://infra:8086", "infra-key", ""]
    mock_echo.confirm.side_effect = [False, True]

    _call(ti_dir)

    assert mock_echo.confirm.call_args_list == [
        mock.call("Keep the existing TI_API_KEY from .env?", default=True),
        mock.call("Keep the existing TI_ADMIN_API_KEY from .env?", default=True),
    ]
    assert mock_install.call_args.kwargs["reset"] == ("TI_API_KEY",)
    assert mock_install.call_args.kwargs["overwrite"] is True
    assert mock_echo.warning.call_args == mock.call(
        "A new TI_API_KEY will be generated; clients using the old key need the new one."
    )


@mock.patch("deepfellow.ti.install.ti_url", return_value="http://localhost:8421")
@mock.patch("deepfellow.ti.install.install_util")
@mock.patch("deepfellow.ti.install.confirm_overwrite", return_value=True)
@mock.patch("deepfellow.ti.install.echo")
@mock.patch("deepfellow.ti.install.assert_docker")
def test_install_reinstall_warns_once_when_both_api_keys_are_renewed(
    mock_assert_docker: Mock,
    mock_echo: Mock,
    mock_confirm_overwrite: Mock,
    mock_install: Mock,
    mock_url: Mock,
    ti_dir: Path,
) -> None:
    mock_echo.prompt_until_valid.side_effect = [8421, "http://infra:8086", "infra-key", ""]
    mock_echo.confirm.side_effect = [False, False]

    _call(ti_dir)

    assert mock_install.call_args.kwargs["reset"] == ("TI_API_KEY", "TI_ADMIN_API_KEY")
    assert mock_echo.warning.call_args_list == [
        mock.call(
            "New TI_API_KEY and TI_ADMIN_API_KEY will be generated; clients using the old keys need the new ones."
        )
    ]


@mock.patch("deepfellow.ti.install.ti_url", return_value="http://localhost:8421")
@mock.patch("deepfellow.ti.install.install_util")
@mock.patch("deepfellow.ti.install.assert_docker")
def test_install_reinstall_non_interactive_keeps_api_keys_and_values(
    mock_assert_docker: Mock, mock_install: Mock, mock_url: Mock, ti_dir: Path, non_interactive: None
) -> None:
    _call(ti_dir, force_install=True)

    assert mock_install.call_args.kwargs["reset"] == ()
    assert mock_install.call_args.kwargs["passed"] == {
        "DF_INFRA_URL": "http://infra:8086",
        "DF_INFRA_API_KEY": "infra-api-key",
        "NEMO_ENDPOINT": "",
    }
    assert mock_install.call_args.kwargs["docker_network"] == "net"


@mock.patch("deepfellow.ti.install.install_util")
@mock.patch("deepfellow.ti.install.confirm_overwrite", return_value=False)
@mock.patch("deepfellow.ti.install.assert_docker")
def test_install_over_existing_directory_declined_exits_before_asking(
    mock_assert_docker: Mock, mock_confirm_overwrite: Mock, mock_install: Mock, ti_dir: Path
) -> None:
    with pytest.raises(typer.Exit):
        _call(ti_dir)

    assert mock_install.call_count == 0


@mock.patch("deepfellow.ti.install.install_util", side_effect=InstallError("Starting failed"))
@mock.patch("deepfellow.ti.install.echo")
@mock.patch("deepfellow.ti.install.assert_docker")
def test_install_failure_shows_error_and_exits(
    mock_assert_docker: Mock, mock_echo: Mock, mock_install: Mock, tmp_path: Path
) -> None:
    mock_echo.prompt_until_valid.side_effect = [8421, "", "", ""]

    with pytest.raises(typer.Exit):
        _call(tmp_path / "ti")

    assert mock_echo.error.call_args == mock.call("Starting failed")
    assert mock_echo.success.call_count == 0


@mock.patch("deepfellow.ti.install.ti_url", return_value="http://localhost:8421")
@mock.patch("deepfellow.ti.install.install_util")
@mock.patch("deepfellow.ti.install.echo")
@mock.patch("deepfellow.ti.install.assert_docker")
def test_install_success_tells_where_the_api_keys_are(
    mock_assert_docker: Mock, mock_echo: Mock, mock_install: Mock, mock_url: Mock, tmp_path: Path
) -> None:
    mock_echo.prompt_until_valid.side_effect = [8421, "", "", ""]
    directory = tmp_path / "ti"

    _call(directory)

    assert mock_echo.success.call_args == mock.call(
        "DeepFellow Threat Intelligence installed. It is available at http://localhost:8421."
    )
    assert str(directory / ".env") in mock_echo.info.call_args.args[0]


def test_local_infra_defaults_without_infra_url_uses_infra_service_address(infra_dir: Path) -> None:
    _write_infra_env(infra_dir, 'DF_INFRA_API_KEY="infra-key"\n')

    assert _local_infra_defaults() == {"DF_INFRA_URL": "http://infra:8086", "DF_INFRA_API_KEY": "infra-key"}


def test_local_infra_defaults_without_local_infra_is_empty() -> None:
    assert _local_infra_defaults() == {}


def test_local_infra_defaults_without_api_key_suggests_only_url(infra_dir: Path) -> None:
    _write_infra_env(infra_dir, 'DF_INFRA_URL="http://infra:8086"\n')

    assert _local_infra_defaults() == {"DF_INFRA_URL": "http://infra:8086"}
