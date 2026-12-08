# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import httpx

from deepfellow.ti.workflows.show import show

MODULE = "deepfellow.ti.workflows.show"


@mock.patch(f"{MODULE}.ti_request")
@mock.patch(f"{MODULE}.echo")
def test_show_prints_source_verbatim(mock_echo: Mock, mock_ti_request: Mock, directory: Path) -> None:
    mock_ti_request.return_value = httpx.Response(
        200, json={"name": "my-guard", "source": "name: my-guard\nnote: ':smile: [bold]x[/bold]'\n"}
    )

    show(name="my-guard", directory=directory)

    assert mock_ti_request.call_args == mock.call(directory, "GET", "/my-guard/source", "TI_ADMIN_API_KEY")
    assert mock_echo.file.write.call_args == mock.call("name: my-guard\nnote: ':smile: [bold]x[/bold]'\n")
