# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from unittest import mock
from unittest.mock import Mock

import pytest
import typer
from typer.testing import CliRunner

from deepfellow.common.state import state
from deepfellow.server.config_command.set import app, set_

SERVER = "http://localhost:8000"
CURRENT_CONFIG = {"graph": {"embedding_model": "old-model", "embedding_dim": 1024, "enabled": True}}
GRAPH_QUESTION = "Change the Knowledge Graph's embedding anyway?"

runner = CliRunner()


@mock.patch("deepfellow.server.config_command.set.echo")
@mock.patch("deepfellow.server.config_command.set.make_request")
@mock.patch("deepfellow.server.config_command.set.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.config_command.set.get_server_url", return_value=SERVER)
def test_set_sends_parsed_updates_to_admin_endpoint(
    mock_server_url: Mock,
    mock_get_token: Mock,
    mock_make_request: Mock,
    mock_echo: Mock,
) -> None:
    mock_make_request.return_value = {"otel_tracing_enabled": True}

    set_(updates=["otel_tracing_enabled=true"], server=None)

    assert mock_make_request.call_count == 1
    assert mock_make_request.call_args == mock.call(
        "PUT",
        f"{SERVER}/admin/config",
        "dfuser_abc",
        data={"otel_tracing_enabled": True},
        err_msg="Unable to update server config.",
    )
    assert mock_echo.success.call_count == 1
    assert mock_echo.info.call_count == 1


@mock.patch("deepfellow.server.config_command.set.echo")
@mock.patch("deepfellow.server.config_command.set.http_get")
@mock.patch("deepfellow.server.config_command.set.make_request")
@mock.patch("deepfellow.server.config_command.set.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.config_command.set.get_server_url", return_value=SERVER)
def test_set_without_secret_flag_does_not_reveal(
    mock_server_url: Mock,
    mock_get_token: Mock,
    mock_make_request: Mock,
    mock_http_get: Mock,
    mock_echo: Mock,
) -> None:
    mock_make_request.return_value = {"smtp": {"password": "••••••••"}}

    set_(updates=["smtp_password=foo"], server=None, secret=False)

    assert mock_make_request.call_count == 1
    assert mock_http_get.call_count == 0
    assert mock_echo.info.call_args == mock.call("smtp.password: ••••••••")


@mock.patch("deepfellow.server.config_command.set.echo")
@mock.patch("deepfellow.server.config_command.set.http_get")
@mock.patch("deepfellow.server.config_command.set.make_request")
@mock.patch("deepfellow.server.config_command.set.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.config_command.set.get_server_url", return_value=SERVER)
def test_set_with_secret_flag_reveals_masked_paths(
    mock_server_url: Mock,
    mock_get_token: Mock,
    mock_make_request: Mock,
    mock_http_get: Mock,
    mock_echo: Mock,
) -> None:
    mock_make_request.return_value = {"smtp": {"password": "••••••••"}, "name": "my-server"}
    mock_http_get.return_value = {"path": "smtp.password", "value": "the-real-secret"}

    set_(updates=["smtp_password=foo"], server=None, secret=True)

    assert mock_http_get.call_count == 1
    assert mock_http_get.call_args == mock.call(
        f"{SERVER}/admin/config/reveal/smtp.password", "dfuser_abc", item_name="secret value for smtp.password"
    )
    assert mock_echo.info.call_args == mock.call("smtp.password: the-real-secret\nname: my-server")


def test_set_cli_rejects_old_server_option():
    result = runner.invoke(app, ["otel_tracing_enabled=true", "--server", SERVER])

    assert result.exit_code == 2
    assert "no such option: --server" in result.output.lower()


@mock.patch("deepfellow.server.config_command.set.make_request")
@mock.patch("deepfellow.server.config_command.set.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.config_command.set.get_server_url", return_value=SERVER)
def test_set_cli_accepts_url_option(mock_server_url: Mock, mock_get_token: Mock, mock_make_request: Mock):
    mock_make_request.return_value = {"otel_tracing_enabled": True}

    result = runner.invoke(app, ["otel_tracing_enabled=true", "--url", SERVER])

    assert result.exit_code == 0
    assert mock_server_url.call_args == mock.call(SERVER)


@pytest.mark.parametrize(
    ("updates", "expected_change", "expected_body"),
    [
        (["graph__embedding_model=new-model"], "model from old-model to new-model.", None),
        (["graph__embedding_dim=768"], "size from 1024 to 768.", None),
        (
            ['graph={"embedding_model": "new-model", "embedding_dim": 768}'],
            "model from old-model to new-model and size from 1024 to 768.",
            {"graph": {"embedding_model": "new-model", "embedding_dim": 768}},
        ),
    ],
    ids=["double-underscore-model", "double-underscore-size", "graph-object"],
)
@mock.patch("deepfellow.server.config_command.set.echo")
@mock.patch("deepfellow.server.config_command.set.http_get", return_value=CURRENT_CONFIG)
@mock.patch("deepfellow.server.config_command.set.make_request", return_value={})
@mock.patch("deepfellow.server.config_command.set.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.config_command.set.get_server_url", return_value=SERVER)
def test_set_warns_and_asks_when_graph_embedding_changes(
    mock_server_url: Mock,
    mock_get_token: Mock,
    mock_make_request: Mock,
    mock_http_get: Mock,
    mock_echo: Mock,
    updates: list[str],
    expected_change: str,
    expected_body: dict[str, object] | None,
) -> None:
    mock_echo.confirm.return_value = True

    set_(updates=updates, server=None, secret=False, allow_graph_embedding_change=None)

    assert mock_http_get.call_count == 1
    assert mock_http_get.call_args == mock.call(f"{SERVER}/admin/config", "dfuser_abc", item_name="Server config")
    assert mock_echo.warning.call_count == 1
    assert f"embedding {expected_change}" in mock_echo.warning.call_args.args[0]
    assert "stops working" in mock_echo.warning.call_args.args[0]
    assert mock_echo.confirm.call_count == 1
    assert mock_echo.confirm.call_args == mock.call(GRAPH_QUESTION, from_args=None, default=False, ignore_yes=True)
    assert mock_make_request.call_count == 1
    if expected_body is not None:
        assert mock_make_request.call_args.kwargs["data"] == expected_body


@mock.patch("deepfellow.server.config_command.set.echo")
@mock.patch("deepfellow.server.config_command.set.http_get", return_value=CURRENT_CONFIG)
@mock.patch("deepfellow.server.config_command.set.make_request", return_value={})
@mock.patch("deepfellow.server.config_command.set.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.config_command.set.get_server_url", return_value=SERVER)
def test_set_sends_no_update_and_exits_when_graph_embedding_change_is_declined(
    mock_server_url: Mock,
    mock_get_token: Mock,
    mock_make_request: Mock,
    mock_http_get: Mock,
    mock_echo: Mock,
) -> None:
    mock_echo.confirm.return_value = False

    with pytest.raises(typer.Exit) as exc_info:
        set_(
            updates=["otel_tracing_enabled=true", "graph__embedding_model=new-model"],
            server=None,
            secret=False,
            allow_graph_embedding_change=None,
        )

    assert exc_info.value.exit_code == 1
    assert mock_make_request.call_count == 0
    assert mock_echo.error.call_count == 1
    assert "No update was sent" in mock_echo.error.call_args.args[0]
    assert "--allow-graph-embedding-change" in mock_echo.error.call_args.args[0]
    assert mock_echo.success.call_count == 0


@mock.patch("deepfellow.common.echo.Confirm.ask")
@mock.patch("deepfellow.server.config_command.set.http_get", return_value=CURRENT_CONFIG)
@mock.patch("deepfellow.server.config_command.set.make_request", return_value={})
@mock.patch("deepfellow.server.config_command.set.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.config_command.set.get_server_url", return_value=SERVER)
def test_set_with_yes_still_asks_before_a_graph_embedding_change(
    mock_server_url: Mock, mock_get_token: Mock, mock_make_request: Mock, mock_http_get: Mock, mock_ask: Mock
) -> None:
    state.yes = True
    mock_ask.return_value = False

    with pytest.raises(typer.Exit) as exc_info:
        set_(updates=["graph__embedding_model=new-model"], server=None, secret=False, allow_graph_embedding_change=None)

    assert exc_info.value.exit_code == 1
    assert mock_ask.call_count == 1
    assert mock_make_request.call_count == 0


@mock.patch("deepfellow.common.echo.Confirm.ask")
@mock.patch("deepfellow.server.config_command.set.http_get", return_value=CURRENT_CONFIG)
@mock.patch("deepfellow.server.config_command.set.make_request", return_value={})
@mock.patch("deepfellow.server.config_command.set.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.config_command.set.get_server_url", return_value=SERVER)
def test_set_with_yes_in_non_interactive_mode_sends_no_update_on_graph_embedding_change(
    mock_server_url: Mock, mock_get_token: Mock, mock_make_request: Mock, mock_http_get: Mock, mock_ask: Mock
) -> None:
    state.yes = True
    state.non_interactive = True

    with pytest.raises(typer.Exit) as exc_info:
        set_(updates=["graph__embedding_model=new-model"], server=None, secret=False, allow_graph_embedding_change=None)

    assert exc_info.value.exit_code == 1
    assert mock_ask.call_count == 0
    assert mock_make_request.call_count == 0


@mock.patch("deepfellow.common.echo.Confirm.ask")
@mock.patch("deepfellow.server.config_command.set.http_get", return_value=CURRENT_CONFIG)
@mock.patch("deepfellow.server.config_command.set.make_request", return_value={})
@mock.patch("deepfellow.server.config_command.set.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.config_command.set.get_server_url", return_value=SERVER)
def test_set_with_allow_graph_embedding_change_changes_it_without_asking(
    mock_server_url: Mock, mock_get_token: Mock, mock_make_request: Mock, mock_http_get: Mock, mock_ask: Mock
) -> None:
    state.non_interactive = True

    set_(updates=["graph__embedding_model=new-model"], server=None, secret=False, allow_graph_embedding_change=True)

    assert mock_ask.call_count == 0
    assert mock_make_request.call_count == 1
    assert mock_make_request.call_args.kwargs["data"] == {"graph__embedding_model": "new-model"}


@mock.patch("deepfellow.common.echo.Confirm.ask")
@mock.patch("deepfellow.server.config_command.set.http_get", return_value=CURRENT_CONFIG)
@mock.patch("deepfellow.server.config_command.set.make_request", return_value={})
@mock.patch("deepfellow.server.config_command.set.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.config_command.set.get_server_url", return_value=SERVER)
def test_set_with_no_allow_graph_embedding_change_sends_no_update_without_asking(
    mock_server_url: Mock, mock_get_token: Mock, mock_make_request: Mock, mock_http_get: Mock, mock_ask: Mock
) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        set_(updates=["graph__embedding_dim=768"], server=None, secret=False, allow_graph_embedding_change=False)

    assert exc_info.value.exit_code == 1
    assert mock_ask.call_count == 0
    assert mock_make_request.call_count == 0


@mock.patch("deepfellow.common.echo.Confirm.ask")
@mock.patch("deepfellow.server.config_command.set.http_get", return_value=CURRENT_CONFIG)
@mock.patch("deepfellow.server.config_command.set.make_request", return_value={})
@mock.patch("deepfellow.server.config_command.set.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.config_command.set.get_server_url", return_value=SERVER)
def test_set_non_interactive_without_yes_sends_no_update_on_graph_embedding_change(
    mock_server_url: Mock, mock_get_token: Mock, mock_make_request: Mock, mock_http_get: Mock, mock_ask: Mock
) -> None:
    state.non_interactive = True

    with pytest.raises(typer.Exit) as exc_info:
        set_(updates=["graph__embedding_dim=768"], server=None, secret=False, allow_graph_embedding_change=None)

    assert exc_info.value.exit_code == 1
    assert mock_ask.call_count == 0
    assert mock_make_request.call_count == 0


@pytest.mark.parametrize(
    "updates",
    [
        ["graph__embedding_model=old-model"],
        ["graph__embedding_dim=1024"],
        ['graph__embedding_dim="1024"'],
        ['graph={"embedding_model": "new-model"}', "graph__embedding_model=old-model"],
    ],
    ids=["same-model", "same-size", "same-size-as-string", "later-key-wins"],
)
@mock.patch("deepfellow.server.config_command.set.echo")
@mock.patch("deepfellow.server.config_command.set.http_get", return_value=CURRENT_CONFIG)
@mock.patch("deepfellow.server.config_command.set.make_request", return_value={})
@mock.patch("deepfellow.server.config_command.set.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.config_command.set.get_server_url", return_value=SERVER)
def test_set_asks_nothing_when_graph_embedding_stays_the_same(
    mock_server_url: Mock,
    mock_get_token: Mock,
    mock_make_request: Mock,
    mock_http_get: Mock,
    mock_echo: Mock,
    updates: list[str],
) -> None:
    set_(updates=updates, server=None, secret=False, allow_graph_embedding_change=None)

    assert mock_http_get.call_count == 1
    assert mock_echo.warning.call_count == 0
    assert mock_echo.confirm.call_count == 0
    assert mock_make_request.call_count == 1


@pytest.mark.parametrize(
    "updates",
    [
        ["graph.embedding_model=new-model"],
        ["graph=5"],
        ['graph={"host": "other-falkordb"}', "graph__enabled=false", "embedding_model=new-model"],
    ],
    ids=["dotted-form-the-server-refuses", "graph-is-not-an-object", "other-graph-fields"],
)
@mock.patch("deepfellow.server.config_command.set.echo")
@mock.patch("deepfellow.server.config_command.set.http_get", return_value=CURRENT_CONFIG)
@mock.patch("deepfellow.server.config_command.set.make_request", return_value={})
@mock.patch("deepfellow.server.config_command.set.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.config_command.set.get_server_url", return_value=SERVER)
def test_set_does_not_read_config_when_updates_skip_graph_embedding(
    mock_server_url: Mock,
    mock_get_token: Mock,
    mock_make_request: Mock,
    mock_http_get: Mock,
    mock_echo: Mock,
    updates: list[str],
) -> None:
    set_(updates=updates, server=None, secret=False, allow_graph_embedding_change=None)

    assert mock_http_get.call_count == 0
    assert mock_echo.confirm.call_count == 0
    assert mock_make_request.call_count == 1
