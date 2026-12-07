# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from unittest import mock
from unittest.mock import Mock

import httpx
import pytest
import typer

from deepfellow.ti.utils.server import (
    get_plugins_setup,
    has_ti_setup,
    list_ti_workflows,
    merge_ti_setup,
    put_ti_config,
    set_ti_plugins_enabled,
    strip_ti_setup,
    warn_server_blocks_without_ti,
)

SERVER = "http://server"
TI_SETUP: dict[str, str | list[str]] = {
    "ti_url": "http://ti:8000",
    "ti_input_workflow_name": "in",
    "ti_output_workflow_name": "out",
}


def _status_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", f"{SERVER}/plugins")
    return httpx.HTTPStatusError("boom", request=request, response=httpx.Response(status, request=request))


def test_merge_ti_setup_sets_ti_keys_and_keeps_others() -> None:
    plugins_setup: dict[str, str | list[str]] = {"ti_url": "http://old", "df_abuse_model": "m"}

    result = merge_ti_setup(plugins_setup, "http://ti:8000", "in", "out")

    assert result == {"df_abuse_model": "m", **TI_SETUP}
    assert plugins_setup == {"ti_url": "http://old", "df_abuse_model": "m"}


def test_strip_ti_setup_removes_only_ti_keys() -> None:
    plugins_setup: dict[str, str | list[str]] = {**TI_SETUP, "ti_fail_open": "true", "df_abuse_model": "m"}

    result = strip_ti_setup(plugins_setup)

    assert result == {"ti_fail_open": "true", "df_abuse_model": "m"}


@pytest.mark.parametrize(
    ("plugins_setup", "expected"),
    [
        ({}, False),
        ({"ti_fail_open": "true"}, False),
        ({"ti_url": "http://ti:8000"}, True),
        ({"ti_output_workflow_name": "out"}, True),
    ],
)
def test_has_ti_setup_tells_whether_a_ti_key_is_set(plugins_setup: dict[str, str | list[str]], expected: bool) -> None:
    result = has_ti_setup(plugins_setup)

    assert result is expected


@mock.patch("deepfellow.ti.utils.server.rest")
def test_list_ti_workflows_returns_sorted_names(mock_rest: Mock) -> None:
    mock_rest.get.return_value = {"workflows": [{"name": "b", "steps": []}, {"name": "a", "steps": []}]}

    result = list_ti_workflows("http://127.0.0.1:8421", "key")

    assert result == ["a", "b"]
    assert mock_rest.get.call_args == mock.call(
        "http://127.0.0.1:8421/workflows", "key", item_name="TI workflows", reraise=True
    )


@mock.patch("deepfellow.ti.utils.server.rest")
def test_list_ti_workflows_without_workflows_returns_empty_list(mock_rest: Mock) -> None:
    mock_rest.get.return_value = {}

    result = list_ti_workflows("http://127.0.0.1:8421", "key")

    assert result == []


@mock.patch("deepfellow.ti.utils.server.echo")
@mock.patch("deepfellow.ti.utils.server.rest")
def test_list_ti_workflows_http_error_exits(mock_rest: Mock, mock_echo: Mock) -> None:
    mock_rest.get.side_effect = httpx.ConnectError("refused")

    with pytest.raises(typer.Exit):
        list_ti_workflows("http://127.0.0.1:8421", "key")

    assert mock_echo.error.call_args == mock.call(
        "Could not list the workflows of DeepFellow Threat Intelligence at http://127.0.0.1:8421: refused"
    )


@mock.patch("deepfellow.ti.utils.server.rest")
def test_get_plugins_setup_returns_plugins_setup(mock_rest: Mock) -> None:
    mock_rest.get.return_value = {"plugins_setup": TI_SETUP, "ti_api_key": "••••••••"}

    result = get_plugins_setup(SERVER, "token")

    assert result == TI_SETUP
    assert mock_rest.get.call_args == mock.call(f"{SERVER}/admin/config", "token", item_name="Server config")


@pytest.mark.parametrize("config", [{}, {"plugins_setup": None}])
@mock.patch("deepfellow.ti.utils.server.rest")
def test_get_plugins_setup_without_plugins_setup_returns_empty_dict(mock_rest: Mock, config: dict[str, None]) -> None:
    mock_rest.get.return_value = config

    result = get_plugins_setup(SERVER, "token")

    assert result == {}


@mock.patch("deepfellow.ti.utils.server.rest")
def test_put_ti_config_sends_plugins_setup_and_api_key(mock_rest: Mock) -> None:
    put_ti_config(SERVER, "token", TI_SETUP, "ti-key")

    assert mock_rest.make_request.call_args == mock.call(
        "PUT",
        f"{SERVER}/admin/config",
        "token",
        data={"plugins_setup": TI_SETUP, "ti_api_key": "ti-key"},
        err_msg="Unable to update the Server config.",
    )


@pytest.mark.parametrize(
    ("enabled", "action", "plugins"),
    [
        (True, "enable", ("df_ti_input_guard", "df_ti_output_guard")),
        (False, "disable", ("df_ti_input_guard", "df_ti_output_guard", "df_ti_file_guard")),
    ],
)
@mock.patch("deepfellow.ti.utils.server.rest")
def test_set_ti_plugins_enabled_enables_input_output_guards_and_disables_all_guards(
    mock_rest: Mock, enabled: bool, action: str, plugins: tuple[str, ...]
) -> None:
    set_ti_plugins_enabled(SERVER, "token", enabled)

    assert mock_rest.make_request.call_args_list == [
        mock.call(
            "POST",
            f"{SERVER}/plugins/{plugin}/{action}",
            "token",
            err_msg=f"Unable to {action} the {plugin} plugin.",
            reraise=True,
        )
        for plugin in plugins
    ]


@mock.patch("deepfellow.ti.utils.server.echo")
@mock.patch("deepfellow.ti.utils.server.rest")
def test_set_ti_plugins_enabled_disable_skips_missing_plugin(mock_rest: Mock, mock_echo: Mock) -> None:
    mock_rest.make_request.side_effect = [{}, {}, _status_error(404)]

    set_ti_plugins_enabled(SERVER, "token", False)

    assert mock_rest.make_request.call_count == 3
    assert mock_echo.error.call_count == 0


@mock.patch("deepfellow.ti.utils.server.echo")
@mock.patch("deepfellow.ti.utils.server.rest")
def test_set_ti_plugins_enabled_enable_missing_plugin_exits(mock_rest: Mock, mock_echo: Mock) -> None:
    mock_rest.make_request.side_effect = _status_error(404)

    with pytest.raises(typer.Exit):
        set_ti_plugins_enabled(SERVER, "token", True)

    assert mock_rest.make_request.call_count == 1
    assert mock_echo.error.call_args == mock.call(
        "The Server has no df_ti_input_guard plugin; update DeepFellow Server to a version that has it."
    )


@mock.patch("deepfellow.ti.utils.server.echo")
@mock.patch("deepfellow.ti.utils.server.rest")
def test_set_ti_plugins_enabled_status_error_exits(mock_rest: Mock, mock_echo: Mock) -> None:
    mock_rest.make_request.side_effect = _status_error(500)

    with pytest.raises(typer.Exit):
        set_ti_plugins_enabled(SERVER, "token", False)

    assert mock_echo.error.call_args == mock.call("Unable to disable the df_ti_input_guard plugin: boom")


@mock.patch("deepfellow.ti.utils.server.echo")
@mock.patch("deepfellow.ti.utils.server.rest")
def test_set_ti_plugins_enabled_transport_error_exits(mock_rest: Mock, mock_echo: Mock) -> None:
    mock_rest.make_request.side_effect = httpx.ConnectError("refused")

    with pytest.raises(typer.Exit):
        set_ti_plugins_enabled(SERVER, "token", True)

    assert mock_echo.error.call_args == mock.call("Unable to enable the df_ti_input_guard plugin: refused")


@mock.patch("deepfellow.ti.utils.server.echo")
def test_warn_server_blocks_without_ti_adds_next_step(mock_echo: Mock) -> None:
    warn_server_blocks_without_ti("Run 'ti start'.")

    assert mock_echo.warning.call_args == mock.call(
        "If DeepFellow Server is connected to DeepFellow Threat Intelligence, it blocks the requests the TI guards "
        "check while TI is down, unless ti_fail_open is \"true\". Run 'ti start'."
    )
