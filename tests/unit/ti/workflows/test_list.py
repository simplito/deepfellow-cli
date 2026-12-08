# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import httpx

from deepfellow.ti.workflows.list import list as list_workflows

MODULE = "deepfellow.ti.workflows.list"


@mock.patch(f"{MODULE}.ti_request")
@mock.patch(f"{MODULE}.echo")
def test_list_shows_each_workflow(mock_echo: Mock, mock_ti_request: Mock, directory: Path) -> None:
    mock_ti_request.return_value = httpx.Response(
        200,
        json={
            "workflows": [
                {"name": "jailbreak-guard", "version": "1.0", "steps": 2},
                {"name": "my-guard", "version": "[beta]", "steps": 1},
            ]
        },
    )

    list_workflows(directory=directory)

    assert mock_ti_request.call_args == mock.call(directory, "GET", "", "TI_API_KEY")
    assert mock_echo.info.call_args == mock.call(
        "name: jailbreak-guard\nversion: 1.0\nsteps: 2\n\nname: my-guard\nversion: \\[beta]\nsteps: 1"
    )


@mock.patch(f"{MODULE}.ti_request")
@mock.patch(f"{MODULE}.echo")
def test_list_without_workflows_says_so(mock_echo: Mock, mock_ti_request: Mock, directory: Path) -> None:
    mock_ti_request.return_value = httpx.Response(200, json={"workflows": []})

    list_workflows(directory=directory)

    assert mock_echo.info.call_args == mock.call("No workflows.")
