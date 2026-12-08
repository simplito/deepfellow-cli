# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import httpx
import pytest
import typer

from deepfellow.ti.utils.install import write_stack
from deepfellow.ti.workflows.utils import (
    ADMIN_API_KEY,
    API_KEY,
    describe_workflow,
    error_message,
    ti_request,
    workflow_path,
)

MODULE = "deepfellow.ti.workflows.utils"


@pytest.mark.parametrize(
    ("name", "suffix", "expected"),
    [
        ("my-guard", "", "/my-guard"),
        ("my-guard", "/source", "/my-guard/source"),
        ("a/b c", "", "/a%2Fb%20c"),
    ],
)
def test_workflow_path_quotes_name_as_one_segment(name: str, suffix: str, expected: str) -> None:
    result = workflow_path(name, suffix)

    assert result == expected


def test_describe_workflow_escapes_markup() -> None:
    result = describe_workflow({"name": "my-guard", "version": "[beta]", "steps": 2})

    assert result == "'my-guard' (version \\[beta], 2 steps)"


def test_describe_workflow_one_step_is_singular() -> None:
    result = describe_workflow({"name": "my-guard", "version": "1.0", "steps": 1})

    assert result == "'my-guard' (version 1.0, 1 step)"


def test_error_message_shows_message_and_details() -> None:
    response = httpx.Response(
        422,
        json={
            "code": "preload_failed",
            "message": "Initializing the preloaded step(s) of 'x' failed",
            "details": {"steps": ["a", "b"], "file": "x.yaml"},
        },
    )

    result = error_message(response)

    assert result == "Initializing the preloaded step(s) of 'x' failed\n  steps: a, b\n  file: x.yaml"


def test_error_message_without_details_shows_message() -> None:
    response = httpx.Response(404, json={"code": "no_stored_definition", "message": "No stored definition"})

    result = error_message(response)

    assert result == "No stored definition"


def test_error_message_escapes_markup() -> None:
    response = httpx.Response(422, json={"code": "unprocessable_content", "message": "Unknown block [bold]"})

    result = error_message(response)

    assert result == "Unknown block \\[bold]"


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx.Response(502, text="Bad gateway"), "HTTP 502: Bad gateway"),
        (httpx.Response(503), "HTTP 503: Service Unavailable"),
        (httpx.Response(500, json=["unexpected"]), 'HTTP 500: ["unexpected"]'),
        (httpx.Response(500, json={"code": "internal_error"}), 'HTTP 500: {"code":"internal_error"}'),
    ],
)
def test_error_message_without_ti_message_shows_status_and_body(response: httpx.Response, expected: str) -> None:
    result = error_message(response)

    assert result == f"DeepFellow Threat Intelligence answered {expected}"


@pytest.mark.parametrize(("key_name", "token"), [(API_KEY, "ti-api-key"), (ADMIN_API_KEY, "ti-admin-api-key")])
@mock.patch(f"{MODULE}.httpx.request")
def test_ti_request_authenticates_with_chosen_key(mock_request: Mock, key_name: str, token: str, ti_dir: Path) -> None:
    mock_request.return_value = httpx.Response(200, json={"workflows": []})

    result = ti_request(ti_dir, "GET", "", key_name)

    assert result is mock_request.return_value
    assert mock_request.call_count == 1
    assert mock_request.call_args == mock.call(
        "GET",
        "http://localhost:8421/workflows",
        headers={"Authorization": f"Bearer {token}"},
        content=None,
        timeout=10.0,
    )


@mock.patch(f"{MODULE}.httpx.request")
def test_ti_request_sends_content_with_timeout(mock_request: Mock, ti_dir: Path) -> None:
    mock_request.return_value = httpx.Response(200, json={"name": "x", "version": "1", "steps": 1})

    ti_request(ti_dir, "PUT", "/x", ADMIN_API_KEY, content=b"name: x\n", timeout=90.0)

    assert mock_request.call_args == mock.call(
        "PUT",
        "http://localhost:8421/workflows/x",
        headers={"Authorization": "Bearer ti-admin-api-key"},
        content=b"name: x\n",
        timeout=90.0,
    )


@mock.patch(f"{MODULE}.httpx.request")
@mock.patch(f"{MODULE}.echo_err")
def test_ti_request_without_key_exits_before_request(
    mock_echo: Mock, mock_request: Mock, tmp_path: Path, installed_env: dict[str, str]
) -> None:
    installed_env[ADMIN_API_KEY] = ""
    write_stack(tmp_path, installed_env)

    with pytest.raises(typer.Exit) as exc_info:
        ti_request(tmp_path, "DELETE", "/x", ADMIN_API_KEY)

    assert exc_info.value.exit_code == 1
    assert mock_request.call_count == 0
    assert mock_echo.error.call_args == mock.call(
        f"TI_ADMIN_API_KEY is missing or empty in {tmp_path / '.env'}; "
        "run 'ti env set TI_ADMIN_API_KEY \"\"' to generate one."
    )


@mock.patch(f"{MODULE}.httpx.request")
@mock.patch(f"{MODULE}.echo_err")
def test_ti_request_without_installation_exits_before_request(
    mock_echo: Mock, mock_request: Mock, tmp_path: Path
) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        ti_request(tmp_path / "missing", "GET", "", API_KEY)

    assert exc_info.value.exit_code == 1
    assert mock_request.call_count == 0
    assert mock_echo.error.call_args == mock.call(
        f"No DeepFellow Threat Intelligence installation found in {tmp_path / 'missing'}. Run 'ti install' first."
    )


@mock.patch(f"{MODULE}.httpx.request")
@mock.patch(f"{MODULE}.echo_err")
def test_ti_request_without_settings_exits_before_request(mock_echo: Mock, mock_request: Mock, tmp_path: Path) -> None:
    (tmp_path / "compose.yaml").write_text("services: {}")

    with pytest.raises(typer.Exit) as exc_info:
        ti_request(tmp_path, "GET", "", API_KEY)

    assert exc_info.value.exit_code == 1
    assert mock_request.call_count == 0
    assert mock_echo.error.call_args == mock.call(f"No settings in {tmp_path / '.env'}. Run 'ti install' first.")


@mock.patch(f"{MODULE}.httpx.request", side_effect=httpx.ReadTimeout("timed out"))
@mock.patch(f"{MODULE}.echo_err")
def test_ti_request_timeout_exits(mock_echo: Mock, mock_request: Mock, ti_dir: Path) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        ti_request(ti_dir, "POST", "", ADMIN_API_KEY, timeout=90.0)

    assert exc_info.value.exit_code == 1
    assert mock_echo.error.call_args == mock.call(
        "DeepFellow Threat Intelligence did not answer within 90s (POST http://localhost:8421/workflows)."
    )


@mock.patch(f"{MODULE}.httpx.request", side_effect=httpx.ConnectError("[connect] Connection refused"))
@mock.patch(f"{MODULE}.echo_err")
def test_ti_request_unreachable_exits(mock_echo: Mock, mock_request: Mock, ti_dir: Path) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        ti_request(ti_dir, "GET", "", API_KEY)

    assert exc_info.value.exit_code == 1
    assert mock_echo.error.call_args == mock.call(
        "Cannot reach DeepFellow Threat Intelligence at http://localhost:8421: "
        "\\[connect] Connection refused. Check 'ti status'."
    )


@mock.patch(f"{MODULE}.httpx.request")
@mock.patch(f"{MODULE}.echo_err")
def test_ti_request_error_response_shows_ti_message(mock_echo: Mock, mock_request: Mock, ti_dir: Path) -> None:
    mock_request.return_value = httpx.Response(
        409, json={"code": "workflow_exists", "message": "Workflow 'x' already exists"}
    )

    with pytest.raises(typer.Exit) as exc_info:
        ti_request(ti_dir, "POST", "", ADMIN_API_KEY)

    assert exc_info.value.exit_code == 1
    assert mock_echo.error.call_args == mock.call("Workflow 'x' already exists")
