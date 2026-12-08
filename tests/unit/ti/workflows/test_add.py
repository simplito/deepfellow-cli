# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import httpx

from deepfellow.ti.workflows.add import add

MODULE = "deepfellow.ti.workflows.add"


@mock.patch(f"{MODULE}.ti_request")
@mock.patch(f"{MODULE}.echo")
def test_add_uploads_file(mock_echo: Mock, mock_ti_request: Mock, directory: Path, tmp_path: Path) -> None:
    file = tmp_path / "my-guard.yaml"
    file.write_text("name: my-guard\n")
    mock_ti_request.return_value = httpx.Response(201, json={"name": "my-guard", "version": "1.0", "steps": 2})

    add(file=file, directory=directory)

    assert mock_ti_request.call_count == 1
    assert mock_ti_request.call_args == mock.call(
        directory, "POST", "", "TI_ADMIN_API_KEY", content=b"name: my-guard\n", timeout=90.0
    )
    assert mock_echo.success.call_args == mock.call("Workflow 'my-guard' (version 1.0, 2 steps) added.")
