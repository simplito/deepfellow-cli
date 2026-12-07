# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.common.state import state
from deepfellow.ti.disconnect import disconnect

SERVER = "http://server"
PLUGINS_SETUP: dict[str, str | list[str]] = {
    "ti_url": "http://ti:8000",
    "ti_input_workflow_name": "in",
    "ti_output_workflow_name": "out",
    "df_abuse_model": "m",
}


@mock.patch("deepfellow.ti.disconnect.echo")
@mock.patch("deepfellow.ti.disconnect.put_ti_config")
@mock.patch("deepfellow.ti.disconnect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.disconnect.get_plugins_setup", return_value=PLUGINS_SETUP)
@mock.patch("deepfellow.ti.disconnect.get_token", return_value="token")
@mock.patch("deepfellow.ti.disconnect.get_server_url", return_value=SERVER)
def test_disconnect_confirmed_disables_plugins_then_removes_ti_settings(
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_disable: Mock,
    mock_put: Mock,
    mock_echo: Mock,
) -> None:
    mock_echo.confirm.return_value = True
    calls = Mock()
    calls.attach_mock(mock_disable, "disable")
    calls.attach_mock(mock_put, "put")

    disconnect(server=None)

    assert mock_token.call_args == mock.call(state.cli_secrets_file, SERVER)
    assert mock_echo.confirm.call_args == mock.call(
        "Are you sure you want to disconnect DeepFellow Server from DeepFellow Threat Intelligence at http://ti:8000?",
        default=False,
    )
    assert calls.mock_calls == [
        mock.call.disable(SERVER, "token", enabled=False),
        mock.call.put(SERVER, "token", {"df_abuse_model": "m"}, ""),
    ]
    assert mock_echo.success.call_args == mock.call(
        "DeepFellow Server is disconnected from DeepFellow Threat Intelligence at http://ti:8000."
    )


@mock.patch("deepfellow.ti.disconnect.echo")
@mock.patch("deepfellow.ti.disconnect.put_ti_config")
@mock.patch("deepfellow.ti.disconnect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.disconnect.get_plugins_setup", return_value={"ti_input_workflow_name": "in"})
@mock.patch("deepfellow.ti.disconnect.get_token", return_value="token")
@mock.patch("deepfellow.ti.disconnect.get_server_url", return_value=SERVER)
def test_disconnect_without_ti_url_leaves_address_out_of_messages(
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_disable: Mock,
    mock_put: Mock,
    mock_echo: Mock,
) -> None:
    mock_echo.confirm.return_value = True

    disconnect(server=None)

    assert mock_echo.confirm.call_args == mock.call(
        "Are you sure you want to disconnect DeepFellow Server from DeepFellow Threat Intelligence?", default=False
    )
    assert mock_put.call_args == mock.call(SERVER, "token", {}, "")
    assert mock_echo.success.call_args == mock.call(
        "DeepFellow Server is disconnected from DeepFellow Threat Intelligence."
    )


@mock.patch("deepfellow.ti.disconnect.echo")
@mock.patch("deepfellow.ti.disconnect.put_ti_config")
@mock.patch("deepfellow.ti.disconnect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.disconnect.get_plugins_setup", return_value={"df_abuse_model": "m"})
@mock.patch("deepfellow.ti.disconnect.get_token", return_value="token")
@mock.patch("deepfellow.ti.disconnect.get_server_url", return_value=SERVER)
def test_disconnect_without_ti_settings_tells_already_disconnected(
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_disable: Mock,
    mock_put: Mock,
    mock_echo: Mock,
) -> None:
    disconnect(server=None)

    assert mock_echo.confirm.call_count == 0
    assert mock_disable.call_count == 0
    assert mock_put.call_count == 0
    assert mock_echo.info.call_args == mock.call(
        "DeepFellow Server is already disconnected from DeepFellow Threat Intelligence."
    )


@mock.patch("deepfellow.ti.disconnect.echo")
@mock.patch("deepfellow.ti.disconnect.put_ti_config")
@mock.patch("deepfellow.ti.disconnect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.disconnect.get_plugins_setup", return_value=PLUGINS_SETUP)
@mock.patch("deepfellow.ti.disconnect.get_token", return_value="token")
@mock.patch("deepfellow.ti.disconnect.get_server_url", return_value=SERVER)
def test_disconnect_declined_makes_no_changes(
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_disable: Mock,
    mock_put: Mock,
    mock_echo: Mock,
) -> None:
    mock_echo.confirm.return_value = False

    disconnect(server=None)

    assert mock_disable.call_count == 0
    assert mock_put.call_count == 0
    assert mock_echo.info.call_args == mock.call("Operation ends with no changes.")


@mock.patch("deepfellow.ti.disconnect.echo")
@mock.patch("deepfellow.ti.disconnect.put_ti_config", side_effect=typer.Exit(1))
@mock.patch("deepfellow.ti.disconnect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.disconnect.get_plugins_setup", return_value=PLUGINS_SETUP)
@mock.patch("deepfellow.ti.disconnect.get_token", return_value="token")
@mock.patch("deepfellow.ti.disconnect.get_server_url", return_value=SERVER)
def test_disconnect_config_failure_tells_guards_are_off(
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_disable: Mock,
    mock_put: Mock,
    mock_echo: Mock,
) -> None:
    mock_echo.confirm.return_value = True

    with pytest.raises(typer.Exit):
        disconnect(server=None)

    assert mock_disable.call_count == 1
    assert mock_echo.info.call_args == mock.call(
        "The TI guards are off, but the Server config still holds the TI settings; run 'ti disconnect' again "
        "once the cause is fixed."
    )
    assert mock_echo.success.call_count == 0
