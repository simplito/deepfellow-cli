# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""ti disconnect command."""

import typer

from deepfellow.common.echo import echo
from deepfellow.common.rest import get_server_url
from deepfellow.common.state import state
from deepfellow.common.validation import validate_server
from deepfellow.server.utils.login import get_token
from deepfellow.ti.utils.server import (
    TI_URL_KEY,
    get_plugins_setup,
    has_ti_setup,
    put_ti_config,
    set_ti_plugins_enabled,
    strip_ti_setup,
)

app = typer.Typer()


@app.command()
def disconnect(
    server: str | None = typer.Option(None, "--url", callback=validate_server, help="DeepFellow Server address"),
) -> None:
    """Turn off the TI guards and remove the TI settings from DeepFellow Server."""
    server_url = get_server_url(server)
    token = get_token(state.cli_secrets_file, server_url)
    plugins_setup = get_plugins_setup(server_url, token)

    if not has_ti_setup(plugins_setup):
        echo.info("DeepFellow Server is already disconnected from DeepFellow Threat Intelligence.")
        return

    target = plugins_setup.get(TI_URL_KEY)
    where = f" at {target}" if isinstance(target, str) and target else ""
    if not echo.confirm(
        f"Are you sure you want to disconnect DeepFellow Server from DeepFellow Threat Intelligence{where}?",
        default=False,
    ):
        echo.info("Operation ends with no changes.")
        return

    set_ti_plugins_enabled(server_url, token, enabled=False)
    try:
        put_ti_config(server_url, token, strip_ti_setup(plugins_setup), "")
    except typer.Exit:
        echo.info(
            "The TI guards are off, but the Server config still holds the TI settings; run 'ti disconnect' again "
            "once the cause is fixed."
        )
        raise

    echo.success(f"DeepFellow Server is disconnected from DeepFellow Threat Intelligence{where}.")
