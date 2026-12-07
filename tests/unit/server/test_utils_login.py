# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock

import httpx
import pytest
import typer

from deepfellow.common.config import read_env_file
from deepfellow.common.state import state
from deepfellow.common.validation import validate_truthy
from deepfellow.server.utils.login import get_token, get_token_from_login, register_token, try_refresh_token

SERVER = "http://localhost:8000"

LOGIN_RESPONSE = {
    "access_token": "dfuser_abc",
    "refresh_token": "dfuserrefresh_xyz",
    "access_expires_at": 9999999999,
    "refresh_expires_at": 9999999999,
}

REFRESH_RESPONSE = {
    "access_token": "dfuser_new",
    "refresh_token": "dfuserrefresh_new",
    "access_expires_at": 9999999999,
    "refresh_expires_at": 9999999999,
}


@mock.patch("deepfellow.server.utils.login.save_env_file")
@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={})
@mock.patch("deepfellow.server.utils.login.httpx.post")
@mock.patch("deepfellow.server.utils.login.echo.prompt_until_valid", side_effect=["user@example.com", "password123"])
def test_get_token_from_login_writes_token_key(
    mock_prompt: mock.Mock,
    mock_post: mock.Mock,
    mock_read: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = LOGIN_RESPONSE
    mock_post.return_value = mock_response

    token = get_token_from_login(secrets_file, SERVER)

    assert token == "dfuser_abc"
    saved_secrets = mock_save.call_args[0][1]
    assert saved_secrets["DF_USER_TOKEN"] == "dfuser_abc"
    assert saved_secrets["DF_USER_REFRESH_TOKEN"] == "dfuserrefresh_xyz"


@mock.patch("deepfellow.server.utils.login.save_env_file")
@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={})
@mock.patch("deepfellow.server.utils.login.httpx.post")
@mock.patch("deepfellow.server.utils.login.echo.prompt_until_valid", side_effect=["user@example.com", "password123"])
def test_get_token_from_login_no_refresh_token_in_response(
    mock_prompt: mock.Mock,
    mock_post: mock.Mock,
    mock_read: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"access_token": "dfuser_abc", "token_type": "bearer", "expires_at": 9999999999}
    mock_post.return_value = mock_response

    token = get_token_from_login(secrets_file, SERVER)

    assert token == "dfuser_abc"
    saved_secrets = mock_save.call_args[0][1]
    assert saved_secrets["DF_USER_TOKEN"] == "dfuser_abc"
    assert "DF_USER_REFRESH_TOKEN" not in saved_secrets


@mock.patch("deepfellow.server.utils.login.save_env_file")
@mock.patch("deepfellow.server.utils.login.httpx.post")
def test_get_token_from_login_401_raises_exit_without_saving(
    mock_post: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 401
    mock_post.return_value = mock_response

    with pytest.raises(typer.Exit):
        get_token_from_login(secrets_file, SERVER, email="user@example.com", password="password123")

    assert mock_save.call_count == 0


@mock.patch("deepfellow.server.utils.login.save_env_file")
@mock.patch("deepfellow.server.utils.login.httpx.post")
def test_get_token_from_login_http_error_raises_exit_without_saving(
    mock_post: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_post.side_effect = httpx.ConnectError("TEST")

    with pytest.raises(typer.Exit):
        get_token_from_login(secrets_file, SERVER, email="user@example.com", password="password123")

    assert mock_save.call_count == 0


@mock.patch("deepfellow.server.utils.login.save_env_file")
@mock.patch("deepfellow.server.utils.login.httpx.post")
def test_get_token_from_login_unknown_status_raises_exit_without_saving(
    mock_post: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 202
    mock_post.return_value = mock_response

    with pytest.raises(typer.Exit):
        get_token_from_login(secrets_file, SERVER, email="user@example.com", password="password123")

    assert mock_save.call_count == 0


@mock.patch("deepfellow.server.utils.login.save_env_file")
@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={"DF_USER_REFRESH_TOKEN": "dfuserrefresh_xyz"})
@mock.patch("deepfellow.server.utils.login.httpx.post")
def test_try_refresh_token_success_returns_new_token_and_saves(
    mock_post: mock.Mock,
    mock_read: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = REFRESH_RESPONSE
    mock_post.return_value = mock_response

    result = try_refresh_token(secrets_file, SERVER)

    assert result == "dfuser_new"
    assert mock_save.call_count == 1
    saved_secrets = mock_save.call_args[0][1]
    assert saved_secrets["DF_USER_TOKEN"] == "dfuser_new"
    assert saved_secrets["DF_USER_REFRESH_TOKEN"] == "dfuserrefresh_new"


@mock.patch("deepfellow.server.utils.login.save_env_file")
@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={"DF_USER_REFRESH_TOKEN": "dfuserrefresh_xyz"})
@mock.patch("deepfellow.server.utils.login.httpx.post")
def test_try_refresh_token_uses_refresh_token_as_bearer(
    mock_post: mock.Mock,
    mock_read: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = REFRESH_RESPONSE
    mock_post.return_value = mock_response

    try_refresh_token(secrets_file, SERVER)

    call_kwargs = mock_post.call_args[1]
    assert call_kwargs["headers"]["Authorization"] == "Bearer dfuserrefresh_xyz"
    assert "json" not in call_kwargs


@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={"DF_USER_REFRESH_TOKEN": "dfuserrefresh_xyz"})
@mock.patch("deepfellow.server.utils.login.httpx.post")
def test_try_refresh_token_401_returns_none(
    mock_post: mock.Mock,
    mock_read: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 401
    mock_post.return_value = mock_response

    result = try_refresh_token(secrets_file, SERVER)

    assert result is None


@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={})
def test_try_refresh_token_no_stored_refresh_token_returns_none(
    mock_read: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()

    result = try_refresh_token(secrets_file, SERVER)

    assert result is None


@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={"DF_USER_REFRESH_TOKEN": "dfuserrefresh_xyz"})
@mock.patch("deepfellow.server.utils.login.httpx.post")
def test_try_refresh_token_http_error_returns_none(
    mock_post: mock.Mock,
    mock_read: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_post.side_effect = httpx.ConnectError("TEST")

    result = try_refresh_token(secrets_file, SERVER)

    assert result is None


@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={"DF_USER_TOKEN": "dfuser_valid"})
@mock.patch("deepfellow.server.utils.login.httpx.get")
def test_get_token_valid_token_returns_without_refresh(
    mock_get: mock.Mock,
    mock_read: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 200
    mock_get.return_value = mock_response

    result = get_token(secrets_file, SERVER)

    assert result == "dfuser_valid"


@mock.patch("deepfellow.server.utils.login.get_token_from_login", return_value="dfuser_fresh")
@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={})
@mock.patch("deepfellow.server.utils.login.is_interactive", return_value=True)
def test_get_token_no_token_in_secrets_falls_back_to_login(
    mock_interactive: mock.Mock,
    mock_read: mock.Mock,
    mock_login: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()

    result = get_token(secrets_file, SERVER)

    assert result == "dfuser_fresh"
    assert mock_login.call_count == 1


@mock.patch("deepfellow.server.utils.login.echo")
@mock.patch("deepfellow.server.utils.login.get_token_from_login")
@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={})
@mock.patch("deepfellow.server.utils.login.is_interactive", return_value=False)
def test_get_token_no_token_non_interactive_exits_without_login(
    mock_interactive: mock.Mock,
    mock_read: mock.Mock,
    mock_login: mock.Mock,
    mock_echo: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()

    with pytest.raises(typer.Exit):
        get_token(secrets_file, SERVER)

    assert mock_login.call_count == 0
    assert mock_echo.error.call_args == mock.call(
        f"You are not logged in to DeepFellow Server at {SERVER}. Log in first with "
        f"'deepfellow server login --url {SERVER}'; without a prompt, pass --email and --password, or --token."
    )


@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={"DF_USER_TOKEN": "dfuser_valid"})
@mock.patch("deepfellow.server.utils.login.httpx.get")
def test_get_token_http_error_raises_exit(
    mock_get: mock.Mock,
    mock_read: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_get.side_effect = httpx.ConnectError("TEST")

    with pytest.raises(typer.Exit):
        get_token(secrets_file, SERVER)


@mock.patch("deepfellow.server.utils.login.try_refresh_token", return_value="dfuser_new")
@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={"DF_USER_TOKEN": "dfuser_expired"})
@mock.patch("deepfellow.server.utils.login.httpx.get")
def test_get_token_401_refresh_succeeds(
    mock_get: mock.Mock,
    mock_read: mock.Mock,
    mock_refresh: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 401
    mock_get.return_value = mock_response

    result = get_token(secrets_file, SERVER)

    assert result == "dfuser_new"
    assert mock_refresh.call_count == 1


@mock.patch("deepfellow.server.utils.login.get_token_from_login", return_value="dfuser_fresh")
@mock.patch("deepfellow.server.utils.login.try_refresh_token", return_value=None)
@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={"DF_USER_TOKEN": "dfuser_expired"})
@mock.patch("deepfellow.server.utils.login.httpx.get")
@mock.patch("deepfellow.server.utils.login.is_interactive", return_value=True)
def test_get_token_401_refresh_401_falls_back_to_login(
    mock_interactive: mock.Mock,
    mock_get: mock.Mock,
    mock_read: mock.Mock,
    mock_refresh: mock.Mock,
    mock_login: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 401
    mock_get.return_value = mock_response

    result = get_token(secrets_file, SERVER)

    assert result == "dfuser_fresh"
    assert mock_refresh.call_count == 1
    assert mock_login.call_count == 1


@mock.patch("deepfellow.server.utils.login.get_token_from_login")
@mock.patch("deepfellow.server.utils.login.try_refresh_token", return_value=None)
@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={"DF_USER_TOKEN": "dfuser_expired"})
@mock.patch("deepfellow.server.utils.login.httpx.get")
@mock.patch("deepfellow.server.utils.login.is_interactive", return_value=False)
def test_get_token_refresh_fails_non_interactive_exits_without_login(
    mock_interactive: mock.Mock,
    mock_get: mock.Mock,
    mock_read: mock.Mock,
    mock_refresh: mock.Mock,
    mock_login: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 401
    mock_get.return_value = mock_response

    with pytest.raises(typer.Exit):
        get_token(secrets_file, SERVER)

    assert mock_refresh.call_count == 1
    assert mock_login.call_count == 0


@mock.patch("deepfellow.server.utils.login.save_env_file")
@mock.patch("deepfellow.server.utils.login.httpx.get")
def test_register_token_valid_token_is_saved(
    mock_get: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 200
    mock_get.return_value = mock_response

    register_token(secrets_file, SERVER, "dfuser_valid")

    assert mock_save.call_count == 1
    saved_secrets = mock_save.call_args[0][1]
    assert saved_secrets["DF_USER_TOKEN"] == "dfuser_valid"


@mock.patch("deepfellow.server.utils.login.httpx.get")
def test_register_token_drops_stale_refresh_token(
    mock_get: mock.Mock,
    tmp_path: Path,
):
    # Uses the real save_env_file/read_env_file (not mocked) since save_env_file re-reads and
    # merges the file on disk — a mock would hide a bug where the stale key survives the merge.
    secrets_file = tmp_path / "secrets"
    secrets_file.write_text("DF_USER_TOKEN=old_token\nDF_USER_REFRESH_TOKEN=stale-refresh\n")
    mock_response = mock.Mock()
    mock_response.status_code = 200
    mock_get.return_value = mock_response

    register_token(secrets_file, SERVER, "dfuser_valid")

    saved_secrets = read_env_file(secrets_file)
    assert saved_secrets["DF_USER_TOKEN"] == "dfuser_valid"
    assert "DF_USER_REFRESH_TOKEN" not in saved_secrets


@mock.patch("deepfellow.server.utils.login.save_env_file")
@mock.patch("deepfellow.server.utils.login.httpx.get")
def test_register_token_rejected_token_raises_exit_without_saving(
    mock_get: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 401
    mock_get.return_value = mock_response

    with pytest.raises(typer.Exit):
        register_token(secrets_file, SERVER, "dfuser_bad")

    assert mock_save.call_count == 0


@mock.patch("deepfellow.server.utils.login.save_env_file")
@mock.patch("deepfellow.server.utils.login.httpx.get")
def test_register_token_connection_error_raises_exit_without_saving(
    mock_get: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
):
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_get.side_effect = httpx.ConnectError("TEST")

    with pytest.raises(typer.Exit):
        register_token(secrets_file, SERVER, "dfuser_valid")

    assert mock_save.call_count == 0


@mock.patch("deepfellow.server.logout.save_env_file")
@mock.patch("deepfellow.server.logout.read_env_file")
@mock.patch("deepfellow.server.logout.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.logout.httpx.post")
@mock.patch("deepfellow.server.logout.get_server_url", return_value=SERVER)
def test_logout_successful_clears_token_key(
    mock_server_url: mock.Mock,
    mock_post: mock.Mock,
    mock_get_token: mock.Mock,
    mock_read: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
):
    from deepfellow.server.logout import logout

    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    state.cli_secrets_file = secrets_file
    mock_read.return_value = {
        "DF_USER_TOKEN": "dfuser_abc",
        "DF_USER_REFRESH_TOKEN": "dfuserrefresh_xyz",
        "OTHER_KEY": "kept",
    }
    mock_response = mock.Mock()
    mock_response.status_code = 200
    mock_post.return_value = mock_response

    logout()

    saved_secrets = mock_save.call_args[0][1]
    assert "DF_USER_TOKEN" not in saved_secrets
    assert "DF_USER_REFRESH_TOKEN" not in saved_secrets
    assert saved_secrets.get("OTHER_KEY") == "kept"


@mock.patch("deepfellow.server.logout.save_env_file")
@mock.patch("deepfellow.server.logout.read_env_file")
@mock.patch("deepfellow.server.logout.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.logout.httpx.post")
@mock.patch("deepfellow.server.logout.get_server_url", return_value=SERVER)
def test_logout_uses_bearer_auth_no_body(
    mock_server_url: mock.Mock,
    mock_post: mock.Mock,
    mock_get_token: mock.Mock,
    mock_read: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
):
    from deepfellow.server.logout import logout

    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    state.cli_secrets_file = secrets_file
    mock_read.return_value = {"DF_USER_TOKEN": "dfuser_abc"}
    mock_response = mock.Mock()
    mock_response.status_code = 200
    mock_post.return_value = mock_response

    logout()

    call_kwargs = mock_post.call_args[1]
    assert call_kwargs["headers"]["Authorization"] == "Bearer dfuser_abc"
    assert "json" not in call_kwargs


@mock.patch("deepfellow.server.logout.save_env_file")
@mock.patch("deepfellow.server.logout.read_env_file")
@mock.patch("deepfellow.server.logout.get_token", return_value="dfuser_abc")
@mock.patch("deepfellow.server.logout.httpx.post")
@mock.patch("deepfellow.server.logout.get_server_url", return_value=SERVER)
def test_logout_clears_locally_even_when_server_call_fails(
    mock_server_url: mock.Mock,
    mock_post: mock.Mock,
    mock_get_token: mock.Mock,
    mock_read: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
):
    from deepfellow.server.logout import logout

    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    state.cli_secrets_file = secrets_file
    mock_read.return_value = {"DF_USER_TOKEN": "dfuser_abc"}
    mock_post.side_effect = httpx.ConnectError("connection refused")

    logout()

    assert mock_save.call_count == 1
    saved_secrets = mock_save.call_args[0][1]
    assert "DF_USER_TOKEN" not in saved_secrets


@mock.patch("deepfellow.server.utils.login.save_env_file")
@mock.patch("deepfellow.server.utils.login.read_env_file", return_value={})
@mock.patch("deepfellow.server.utils.login.httpx.post")
@mock.patch("deepfellow.server.utils.login.echo.prompt_until_valid", side_effect=["admin@firma.local", "Abc123/xyz"])
def test_get_token_from_login_prompts_password_with_non_empty_check_only(
    mock_prompt: mock.Mock,
    mock_post: mock.Mock,
    mock_read: mock.Mock,
    mock_save: mock.Mock,
    tmp_path: Path,
) -> None:
    secrets_file = tmp_path / "secrets"
    secrets_file.touch()
    mock_response = mock.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = LOGIN_RESPONSE
    mock_post.return_value = mock_response

    get_token_from_login(secrets_file, SERVER)

    assert mock_prompt.call_args_list[1] == mock.call("Provide your password", validate_truthy, password=True)
    assert mock_post.call_args.kwargs["json"] == {"email": "admin@firma.local", "password": "Abc123/xyz"}
    assert validate_truthy("Abc123/xyz") == "Abc123/xyz"
    with pytest.raises(typer.BadParameter):
        validate_truthy("")
