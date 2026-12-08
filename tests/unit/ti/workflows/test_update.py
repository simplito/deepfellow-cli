# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import httpx

from deepfellow.ti.workflows.update import update

MODULE = "deepfellow.ti.workflows.update"


@mock.patch(f"{MODULE}.ti_request")
@mock.patch(f"{MODULE}.echo")
def test_update_puts_file_under_name(mock_echo: Mock, mock_ti_request: Mock, directory: Path, tmp_path: Path) -> None:
    file = tmp_path / "my-guard.yaml"
    file.write_text("name: my-guard\n")
    mock_ti_request.return_value = httpx.Response(200, json={"name": "my-guard", "version": "2", "steps": 3})

    update(name="my-guard", file=file, directory=directory)

    assert mock_ti_request.call_count == 1
    assert mock_ti_request.call_args == mock.call(
        directory, "PUT", "/my-guard", "TI_ADMIN_API_KEY", content=b"name: my-guard\n", timeout=90.0
    )
    assert mock_echo.success.call_args == mock.call("Workflow 'my-guard' (version 2, 3 steps) saved.")
