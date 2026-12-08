# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.common.state import state
from deepfellow.ti.workflows.remove import remove

MODULE = "deepfellow.ti.workflows.remove"


@mock.patch(f"{MODULE}.ti_request")
@mock.patch(f"{MODULE}.echo")
def test_remove_confirmed_checks_then_deletes_workflow(mock_echo: Mock, mock_ti_request: Mock, directory: Path) -> None:
    mock_echo.confirm.return_value = True

    remove(name="my-guard", force=False, directory=directory)

    assert mock_echo.confirm.call_args == mock.call("Remove workflow 'my-guard'?", default=False, ignore_yes=True)
    assert mock_ti_request.call_args_list == [
        mock.call(directory, "GET", "/my-guard/source", "TI_ADMIN_API_KEY"),
        mock.call(directory, "DELETE", "/my-guard", "TI_ADMIN_API_KEY"),
    ]
    assert mock_echo.success.call_args == mock.call(
        "Workflow 'my-guard' removed. If it replaced a built-in workflow of the same name, that one runs again."
    )


@mock.patch(f"{MODULE}.ti_request", side_effect=typer.Exit(1))
@mock.patch(f"{MODULE}.echo")
def test_remove_without_stored_workflow_exits_before_question(
    mock_echo: Mock, mock_ti_request: Mock, directory: Path
) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        remove(name="example-echo", force=False, directory=directory)

    assert exc_info.value.exit_code == 1
    assert mock_ti_request.call_count == 1
    assert mock_ti_request.call_args == mock.call(directory, "GET", "/example-echo/source", "TI_ADMIN_API_KEY")
    assert mock_echo.confirm.call_count == 0


@pytest.mark.parametrize(("non_interactive", "exit_code"), [(False, 0), (True, 1)])
@mock.patch(f"{MODULE}.ti_request")
@mock.patch(f"{MODULE}.echo")
def test_remove_declined_removes_nothing(
    mock_echo: Mock, mock_ti_request: Mock, non_interactive: bool, exit_code: int, directory: Path
) -> None:
    mock_echo.confirm.return_value = False
    state.non_interactive = non_interactive

    with pytest.raises(typer.Exit) as exc_info:
        remove(name="my-guard", force=False, directory=directory)

    assert exc_info.value.exit_code == exit_code
    assert mock_ti_request.call_count == 1
    assert mock_ti_request.call_args == mock.call(directory, "GET", "/my-guard/source", "TI_ADMIN_API_KEY")
    assert mock_echo.info.call_args == mock.call("Nothing was removed. Pass --force to remove without asking.")


@mock.patch(f"{MODULE}.ti_request")
@mock.patch(f"{MODULE}.echo")
def test_remove_force_deletes_without_check_or_question(
    mock_echo: Mock, mock_ti_request: Mock, directory: Path
) -> None:
    remove(name="my-guard", force=True, directory=directory)

    assert mock_echo.confirm.call_count == 0
    assert mock_ti_request.call_count == 1
    assert mock_ti_request.call_args == mock.call(directory, "DELETE", "/my-guard", "TI_ADMIN_API_KEY")
