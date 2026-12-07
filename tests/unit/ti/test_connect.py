# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import httpx
import pytest
import typer

from deepfellow.common.state import state
from deepfellow.ti.connect import connect
from deepfellow.ti.utils.install import write_stack

SERVER = "http://server"
WORKFLOWS = ["guard-in", "guard-out", "other"]


@mock.patch("deepfellow.ti.connect.server_on_ti_network", return_value=True)
@mock.patch("deepfellow.ti.connect.echo")
@mock.patch("deepfellow.ti.connect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.connect.put_ti_config")
@mock.patch("deepfellow.ti.connect.get_plugins_setup", return_value={"df_abuse_model": "m"})
@mock.patch("deepfellow.ti.connect.get_token", return_value="token")
@mock.patch("deepfellow.ti.connect.get_server_url", return_value=SERVER)
@mock.patch("deepfellow.ti.connect.list_ti_workflows", return_value=WORKFLOWS)
@mock.patch("deepfellow.ti.connect.ti_running", return_value=True)
@mock.patch("deepfellow.ti.connect.assert_docker")
def test_connect_with_workflow_options_saves_config_and_enables_plugins(
    mock_assert_docker: Mock,
    mock_running: Mock,
    mock_workflows: Mock,
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_put: Mock,
    mock_enable: Mock,
    mock_echo: Mock,
    mock_on_network: Mock,
    ti_dir: Path,
) -> None:
    mock_echo.choice.side_effect = lambda message, choices, default, from_args: from_args

    connect(directory=ti_dir, server=None, target_url=None, input_workflow="guard-in", output_workflow="guard-out")

    assert mock_workflows.call_args == mock.call("http://localhost:8421", "ti-api-key")
    assert mock_token.call_args == mock.call(state.cli_secrets_file, SERVER)
    assert mock_put.call_args == mock.call(
        SERVER,
        "token",
        {
            "df_abuse_model": "m",
            "ti_url": "http://ti:8000",
            "ti_input_workflow_name": "guard-in",
            "ti_output_workflow_name": "guard-out",
        },
        "ti-api-key",
    )
    assert mock_on_network.call_args == mock.call(ti_dir)
    assert mock_enable.call_args == mock.call(SERVER, "token", enabled=True)
    assert mock_echo.warning.call_count == 2
    assert mock_echo.warning.call_args_list[0] == mock.call(
        "The workflows may need models in DeepFellow Infra. See the models the example workflows need at "
        "https://docs.deepfellow.ai/docs/installation/install-ti#install-the-guard-models and check that they are "
        "installed with 'infra model list'."
    )
    assert mock_echo.warning.call_args == mock.call(
        "While DeepFellow Threat Intelligence is down, DeepFellow Server blocks the requests the TI guards check. "
        "Run 'ti disconnect' before you stop or uninstall TI, or set ti_fail_open to \"true\" in the Server's "
        "plugins_setup to let them through unchecked."
    )
    assert mock_echo.success.call_args == mock.call(
        "DeepFellow Server is connected to DeepFellow Threat Intelligence at http://ti:8000 "
        "(input workflow: guard-in, output workflow: guard-out)."
    )


@mock.patch("deepfellow.ti.connect.server_on_ti_network", return_value=True)
@mock.patch("deepfellow.ti.connect.echo")
@mock.patch("deepfellow.ti.connect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.connect.put_ti_config")
@mock.patch("deepfellow.ti.connect.get_plugins_setup", return_value={"ti_fail_open": "True"})
@mock.patch("deepfellow.ti.connect.get_token", return_value="token")
@mock.patch("deepfellow.ti.connect.get_server_url", return_value=SERVER)
@mock.patch("deepfellow.ti.connect.list_ti_workflows", return_value=WORKFLOWS)
@mock.patch("deepfellow.ti.connect.ti_running", return_value=True)
@mock.patch("deepfellow.ti.connect.assert_docker")
def test_connect_with_fail_open_warns_requests_pass_unchecked(
    mock_assert_docker: Mock,
    mock_running: Mock,
    mock_workflows: Mock,
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_put: Mock,
    mock_enable: Mock,
    mock_echo: Mock,
    mock_on_network: Mock,
    ti_dir: Path,
) -> None:
    mock_echo.choice.side_effect = ["guard-in", "guard-out"]

    connect(directory=ti_dir, server=None, target_url=None, input_workflow=None, output_workflow=None)

    assert mock_put.call_args.args[2]["ti_fail_open"] == "True"
    assert mock_echo.warning.call_args == mock.call(
        "While DeepFellow Threat Intelligence is down, DeepFellow Server lets the requests through unchecked "
        '(ti_fail_open is "true").'
    )


@mock.patch("deepfellow.ti.connect.server_on_ti_network", return_value=True)
@mock.patch("deepfellow.ti.connect.echo")
@mock.patch("deepfellow.ti.connect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.connect.put_ti_config")
@mock.patch("deepfellow.ti.connect.get_plugins_setup", return_value={})
@mock.patch("deepfellow.ti.connect.get_token", return_value="token")
@mock.patch("deepfellow.ti.connect.get_server_url", return_value=SERVER)
@mock.patch("deepfellow.ti.connect.list_ti_workflows", return_value=WORKFLOWS)
@mock.patch("deepfellow.ti.connect.ti_running", return_value=True)
@mock.patch("deepfellow.ti.connect.assert_docker")
def test_connect_with_ti_url_option_sends_it_to_server(
    mock_assert_docker: Mock,
    mock_running: Mock,
    mock_workflows: Mock,
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_put: Mock,
    mock_enable: Mock,
    mock_echo: Mock,
    mock_on_network: Mock,
    ti_dir: Path,
) -> None:
    mock_echo.choice.side_effect = ["guard-in", "guard-out"]

    connect(
        directory=ti_dir,
        server=None,
        target_url="https://ti.example.com",
        input_workflow=None,
        output_workflow=None,
    )

    assert mock_on_network.call_count == 0
    assert mock_put.call_args.args[2]["ti_url"] == "https://ti.example.com"
    assert mock_echo.success.call_args == mock.call(
        "DeepFellow Server is connected to DeepFellow Threat Intelligence at https://ti.example.com "
        "(input workflow: guard-in, output workflow: guard-out)."
    )


@mock.patch("deepfellow.ti.connect.server_on_ti_network", return_value=False)
@mock.patch("deepfellow.ti.connect.echo")
@mock.patch("deepfellow.ti.connect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.connect.put_ti_config")
@mock.patch("deepfellow.ti.connect.get_plugins_setup", return_value={})
@mock.patch("deepfellow.ti.connect.get_token", return_value="token")
@mock.patch("deepfellow.ti.connect.get_server_url", return_value=SERVER)
@mock.patch("deepfellow.ti.connect.list_ti_workflows", return_value=WORKFLOWS)
@mock.patch("deepfellow.ti.connect.ti_running", return_value=True)
@mock.patch("deepfellow.ti.connect.assert_docker")
def test_connect_server_off_ti_network_warns_and_saves_network_url(
    mock_assert_docker: Mock,
    mock_running: Mock,
    mock_workflows: Mock,
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_put: Mock,
    mock_enable: Mock,
    mock_echo: Mock,
    mock_on_network: Mock,
    ti_dir: Path,
) -> None:
    mock_echo.choice.side_effect = ["guard-in", "guard-out"]

    connect(directory=ti_dir, server=None, target_url=None, input_workflow=None, output_workflow=None)

    assert mock_echo.warning.call_args_list[0] == mock.call(
        "No DeepFellow Server container is on the Docker network of DeepFellow Threat Intelligence, so the Server "
        "may not reach TI at http://ti:8000 and the TI guards may then block every request; pass the address the "
        "Server reaches TI at with --ti-url."
    )
    assert mock_put.call_args.args[2]["ti_url"] == "http://ti:8000"
    assert mock_enable.call_count == 1


@mock.patch("deepfellow.ti.connect.server_on_ti_network", return_value=True)
@mock.patch("deepfellow.ti.connect.echo")
@mock.patch("deepfellow.ti.connect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.connect.put_ti_config")
@mock.patch(
    "deepfellow.ti.connect.get_plugins_setup",
    return_value={"ti_input_workflow_name": "guard-in", "ti_output_workflow_name": "removed"},
)
@mock.patch("deepfellow.ti.connect.get_token", return_value="token")
@mock.patch("deepfellow.ti.connect.get_server_url", return_value=SERVER)
@mock.patch("deepfellow.ti.connect.list_ti_workflows", return_value=WORKFLOWS)
@mock.patch("deepfellow.ti.connect.ti_running", return_value=True)
@mock.patch("deepfellow.ti.connect.assert_docker")
def test_connect_without_workflow_options_offers_current_workflow_as_default(
    mock_assert_docker: Mock,
    mock_running: Mock,
    mock_workflows: Mock,
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_put: Mock,
    mock_enable: Mock,
    mock_echo: Mock,
    mock_on_network: Mock,
    ti_dir: Path,
) -> None:
    mock_echo.choice.side_effect = ["guard-in", "guard-out"]

    connect(directory=ti_dir, server=None, target_url=None, input_workflow=None, output_workflow=None)

    assert mock_echo.choice.call_args_list == [
        mock.call("Choose the input workflow", WORKFLOWS, default="guard-in", from_args=None),
        mock.call("Choose the output workflow", WORKFLOWS, default=None, from_args=None),
    ]
    assert mock_put.call_args.args[2]["ti_output_workflow_name"] == "guard-out"


@mock.patch("deepfellow.ti.connect.is_interactive", return_value=False)
@mock.patch("deepfellow.ti.connect.server_on_ti_network", return_value=True)
@mock.patch("deepfellow.ti.connect.echo")
@mock.patch("deepfellow.ti.connect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.connect.put_ti_config")
@mock.patch("deepfellow.ti.connect.get_plugins_setup", return_value={})
@mock.patch("deepfellow.ti.connect.get_token", return_value="token")
@mock.patch("deepfellow.ti.connect.get_server_url", return_value=SERVER)
@mock.patch("deepfellow.ti.connect.list_ti_workflows", return_value=WORKFLOWS)
@mock.patch("deepfellow.ti.connect.ti_running", return_value=True)
@mock.patch("deepfellow.ti.connect.assert_docker")
def test_connect_non_interactive_without_workflows_exits_naming_both_options(
    mock_assert_docker: Mock,
    mock_running: Mock,
    mock_workflows: Mock,
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_put: Mock,
    mock_enable: Mock,
    mock_echo: Mock,
    mock_on_network: Mock,
    mock_interactive: Mock,
    ti_dir: Path,
) -> None:
    with pytest.raises(typer.Exit):
        connect(directory=ti_dir, server=None, target_url=None, input_workflow=None, output_workflow=None)

    assert mock_echo.error.call_args == mock.call(
        "ti connect is missing --input-workflow and --output-workflow; --non-interactive has no prompt to fall "
        "back on. Available workflows: guard-in, guard-out, other"
    )
    assert mock_echo.choice.call_count == 0
    assert mock_put.call_count == 0
    assert mock_enable.call_count == 0


@mock.patch("deepfellow.ti.connect.is_interactive", return_value=False)
@mock.patch("deepfellow.ti.connect.server_on_ti_network", return_value=True)
@mock.patch("deepfellow.ti.connect.echo")
@mock.patch("deepfellow.ti.connect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.connect.put_ti_config")
@mock.patch(
    "deepfellow.ti.connect.get_plugins_setup",
    return_value={"ti_input_workflow_name": "guard-in", "ti_output_workflow_name": "removed"},
)
@mock.patch("deepfellow.ti.connect.get_token", return_value="token")
@mock.patch("deepfellow.ti.connect.get_server_url", return_value=SERVER)
@mock.patch("deepfellow.ti.connect.list_ti_workflows", return_value=WORKFLOWS)
@mock.patch("deepfellow.ti.connect.ti_running", return_value=True)
@mock.patch("deepfellow.ti.connect.assert_docker")
def test_connect_non_interactive_with_unserved_current_workflow_exits_naming_its_option(
    mock_assert_docker: Mock,
    mock_running: Mock,
    mock_workflows: Mock,
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_put: Mock,
    mock_enable: Mock,
    mock_echo: Mock,
    mock_on_network: Mock,
    mock_interactive: Mock,
    ti_dir: Path,
) -> None:
    with pytest.raises(typer.Exit):
        connect(directory=ti_dir, server=None, target_url=None, input_workflow=None, output_workflow=None)

    assert mock_echo.error.call_args == mock.call(
        "ti connect is missing --output-workflow; --non-interactive has no prompt to fall back on. "
        "Available workflows: guard-in, guard-out, other"
    )
    assert mock_put.call_count == 0


@mock.patch("deepfellow.ti.connect.is_interactive", return_value=False)
@mock.patch("deepfellow.ti.connect.server_on_ti_network", return_value=True)
@mock.patch("deepfellow.ti.connect.echo")
@mock.patch("deepfellow.ti.connect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.connect.put_ti_config")
@mock.patch(
    "deepfellow.ti.connect.get_plugins_setup",
    return_value={"ti_input_workflow_name": "guard-in", "ti_output_workflow_name": "guard-out"},
)
@mock.patch("deepfellow.ti.connect.get_token", return_value="token")
@mock.patch("deepfellow.ti.connect.get_server_url", return_value=SERVER)
@mock.patch("deepfellow.ti.connect.list_ti_workflows", return_value=WORKFLOWS)
@mock.patch("deepfellow.ti.connect.ti_running", return_value=True)
@mock.patch("deepfellow.ti.connect.assert_docker")
def test_connect_non_interactive_with_current_workflows_keeps_them(
    mock_assert_docker: Mock,
    mock_running: Mock,
    mock_workflows: Mock,
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_put: Mock,
    mock_enable: Mock,
    mock_echo: Mock,
    mock_on_network: Mock,
    mock_interactive: Mock,
    ti_dir: Path,
) -> None:
    mock_echo.choice.side_effect = lambda message, choices, default, from_args: default

    connect(directory=ti_dir, server=None, target_url=None, input_workflow=None, output_workflow=None)

    assert mock_echo.error.call_count == 0
    assert mock_echo.choice.call_args_list == [
        mock.call("Choose the input workflow", WORKFLOWS, default="guard-in", from_args=None),
        mock.call("Choose the output workflow", WORKFLOWS, default="guard-out", from_args=None),
    ]
    assert mock_put.call_args.args[2]["ti_input_workflow_name"] == "guard-in"
    assert mock_put.call_args.args[2]["ti_output_workflow_name"] == "guard-out"
    assert mock_enable.call_args == mock.call(SERVER, "token", enabled=True)


@mock.patch("deepfellow.ti.connect.server_on_ti_network", return_value=True)
@mock.patch("deepfellow.ti.connect.echo")
@mock.patch("deepfellow.ti.connect.put_ti_config")
@mock.patch("deepfellow.ti.connect.get_plugins_setup", return_value={})
@mock.patch("deepfellow.ti.connect.get_token", return_value="token")
@mock.patch("deepfellow.ti.connect.get_server_url", return_value=SERVER)
@mock.patch("deepfellow.ti.connect.list_ti_workflows", return_value=WORKFLOWS)
@mock.patch("deepfellow.ti.connect.ti_running", return_value=True)
@mock.patch("deepfellow.ti.connect.assert_docker")
def test_connect_unknown_workflow_option_exits(
    mock_assert_docker: Mock,
    mock_running: Mock,
    mock_workflows: Mock,
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_put: Mock,
    mock_echo: Mock,
    mock_on_network: Mock,
    ti_dir: Path,
) -> None:
    with pytest.raises(typer.Exit):
        connect(directory=ti_dir, server=None, target_url=None, input_workflow="missing", output_workflow="guard-out")

    assert mock_put.call_count == 0
    assert mock_echo.error.call_args == mock.call(
        "DeepFellow Threat Intelligence has no workflow 'missing'. Available workflows: guard-in, guard-out, other"
    )


@pytest.mark.parametrize("running", [False, None])
@mock.patch("deepfellow.ti.connect.echo")
@mock.patch("deepfellow.ti.connect.list_ti_workflows")
@mock.patch("deepfellow.ti.connect.ti_running")
@mock.patch("deepfellow.ti.connect.assert_docker")
def test_connect_ti_not_running_exits(
    mock_assert_docker: Mock,
    mock_running: Mock,
    mock_workflows: Mock,
    mock_echo: Mock,
    running: bool | None,
    ti_dir: Path,
) -> None:
    mock_running.return_value = running

    with pytest.raises(typer.Exit):
        connect(directory=ti_dir, server=None, target_url=None, input_workflow=None, output_workflow=None)

    assert mock_workflows.call_count == 0
    assert mock_echo.error.call_args == mock.call(
        "DeepFellow Threat Intelligence is not running. Start it with 'ti start'."
    )


@mock.patch("deepfellow.ti.connect.echo")
@mock.patch("deepfellow.ti.connect.list_ti_workflows")
@mock.patch("deepfellow.ti.connect.ti_running", return_value=True)
@mock.patch("deepfellow.ti.connect.assert_docker")
def test_connect_without_api_key_exits(
    mock_assert_docker: Mock, mock_running: Mock, mock_workflows: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    write_stack(tmp_path, {"DF_TI_DOCKER_NETWORK": "net"})

    with pytest.raises(typer.Exit):
        connect(directory=tmp_path, server=None, target_url=None, input_workflow=None, output_workflow=None)

    assert mock_workflows.call_count == 0
    assert mock_echo.error.call_args == mock.call(
        f"TI_API_KEY is missing or empty in {tmp_path / '.env'}; run 'ti env set TI_API_KEY \"\"' to generate one."
    )


@mock.patch("deepfellow.ti.connect.echo")
@mock.patch("deepfellow.ti.connect.get_server_url")
@mock.patch("deepfellow.ti.connect.list_ti_workflows", return_value=[])
@mock.patch("deepfellow.ti.connect.ti_running", return_value=True)
@mock.patch("deepfellow.ti.connect.assert_docker")
def test_connect_without_workflows_exits(
    mock_assert_docker: Mock,
    mock_running: Mock,
    mock_workflows: Mock,
    mock_server_url: Mock,
    mock_echo: Mock,
    ti_dir: Path,
) -> None:
    with pytest.raises(typer.Exit):
        connect(directory=ti_dir, server=None, target_url=None, input_workflow=None, output_workflow=None)

    assert mock_server_url.call_count == 0
    assert mock_echo.error.call_args == mock.call("DeepFellow Threat Intelligence serves no workflows.")


@pytest.mark.parametrize("error", [typer.Exit(1), httpx.ConnectError("refused")])
@mock.patch("deepfellow.ti.connect.server_on_ti_network", return_value=True)
@mock.patch("deepfellow.ti.connect.echo")
@mock.patch("deepfellow.ti.connect.set_ti_plugins_enabled")
@mock.patch("deepfellow.ti.connect.put_ti_config")
@mock.patch("deepfellow.ti.connect.get_plugins_setup", return_value={})
@mock.patch("deepfellow.ti.connect.get_token", return_value="token")
@mock.patch("deepfellow.ti.connect.get_server_url", return_value=SERVER)
@mock.patch("deepfellow.ti.connect.list_ti_workflows", return_value=WORKFLOWS)
@mock.patch("deepfellow.ti.connect.ti_running", return_value=True)
@mock.patch("deepfellow.ti.connect.assert_docker")
def test_connect_enable_failure_tells_config_is_saved(
    mock_assert_docker: Mock,
    mock_running: Mock,
    mock_workflows: Mock,
    mock_server_url: Mock,
    mock_token: Mock,
    mock_setup: Mock,
    mock_put: Mock,
    mock_enable: Mock,
    mock_echo: Mock,
    mock_on_network: Mock,
    error: Exception,
    ti_dir: Path,
) -> None:
    mock_echo.choice.side_effect = ["guard-in", "guard-out"]
    mock_enable.side_effect = error

    with pytest.raises(type(error)):
        connect(directory=ti_dir, server=None, target_url=None, input_workflow=None, output_workflow=None)

    assert mock_put.call_count == 1
    assert mock_echo.info.call_args == mock.call(
        "The Server config is saved, but the TI guards may be off; run 'ti connect' again once the cause is fixed."
    )
    assert mock_echo.success.call_count == 0
