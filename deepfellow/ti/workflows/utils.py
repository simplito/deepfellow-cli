# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""HTTP helpers for ti workflows commands."""

from json import JSONDecodeError
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import typer
from rich.markup import escape

from deepfellow.common.echo import echo_err
from deepfellow.common.exceptions import reraise_if_debug
from deepfellow.ti.utils.docker import ti_url
from deepfellow.ti.utils.install import read_installed_env
from deepfellow.ti.utils.validation import check_ti_directory

API_KEY = "TI_API_KEY"
ADMIN_API_KEY = "TI_ADMIN_API_KEY"

REQUEST_TIMEOUT_SECONDS = 10.0
UPLOAD_TIMEOUT_SECONDS = 90.0


def workflow_path(name: str, suffix: str = "") -> str:
    """Build the path of one workflow under `/workflows`.

    Args:
        name: Workflow name.
        suffix: Path after the name, e.g. `/source`.

    Returns:
        The path, with the name quoted as a single path segment.
    """
    return f"/{quote(name, safe='')}{suffix}"


def describe_workflow(summary: dict[str, Any]) -> str:
    """Describe a workflow summary returned by TI in one phrase.

    Args:
        summary: TI workflow summary with `name`, `version` and `steps`.

    Returns:
        The description, escaped for rich markup.
    """
    steps = f"{summary['steps']} step" if summary["steps"] == 1 else f"{summary['steps']} steps"
    return escape(f"'{summary['name']}' (version {summary['version']}, {steps})")


def error_message(response: httpx.Response) -> str:
    """Describe a failed TI response: its `message` and each of its `details`.

    Args:
        response: TI response with an error status.

    Returns:
        The description, escaped for rich markup.
    """
    try:
        body = response.json()
    except JSONDecodeError:
        body = None
    if not isinstance(body, dict) or not body.get("message"):
        text = response.text.strip() or response.reason_phrase
        return escape(f"DeepFellow Threat Intelligence answered HTTP {response.status_code}: {text}")

    lines = [str(body["message"])]
    details = body.get("details")
    if isinstance(details, dict):
        for key, value in details.items():
            shown = ", ".join(map(str, value)) if isinstance(value, list) else value
            lines.append(f"  {key}: {shown}")
    return escape("\n".join(lines))


def ti_request(
    directory: Path,
    method: str,
    path: str,
    key_name: str,
    *,
    content: bytes | None = None,
    timeout: float = REQUEST_TIMEOUT_SECONDS,
) -> httpx.Response:
    """Send a request to the workflows API of the TI installed in `directory`.

    Args:
        directory: TI install directory.
        method: HTTP method.
        path: Path under `/workflows`, empty or starting with `/` (see `workflow_path`).
        key_name: The .env key holding the API key to authenticate with (`API_KEY` or `ADMIN_API_KEY`).
        content: Request body.
        timeout: Seconds to wait for the response.

    Returns:
        The successful response.

    Raises:
        typer.Exit: When TI is not installed, the API key is missing, TI cannot be reached or it answers an error.
    """
    check_ti_directory(directory, console=echo_err)
    key = read_installed_env(directory, console=echo_err).get(key_name)
    if not key:
        echo_err.error(
            f"{key_name} is missing or empty in {directory / '.env'}; run 'ti env set {key_name} \"\"' to generate one."
        )
        raise typer.Exit(1)

    base_url = ti_url(directory)
    url = f"{base_url}/workflows{path}"
    echo_err.debug(f"{method} {url}")
    try:
        response = httpx.request(
            method, url, headers={"Authorization": f"Bearer {key}"}, content=content, timeout=timeout
        )
    except httpx.TimeoutException as exc:
        echo_err.error(f"DeepFellow Threat Intelligence did not answer within {timeout:g}s ({method} {url}).")
        reraise_if_debug(exc)
    except httpx.TransportError as exc:
        echo_err.error(
            f"Cannot reach DeepFellow Threat Intelligence at {base_url}: {escape(str(exc))}. Check 'ti status'."
        )
        reraise_if_debug(exc)

    if response.is_error:
        echo_err.error(error_message(response))
        raise typer.Exit(1)
    return response
