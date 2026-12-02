# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""ti info command."""

from collections.abc import Mapping
from pathlib import Path

import typer
from rich.markup import escape

from deepfellow.common.defaults import DF_TI_CONTAINER_PORT, TI_APP_SERVICE
from deepfellow.common.echo import echo
from deepfellow.common.registry import image_tag
from deepfellow.ti.utils.docker import ti_running, ti_url
from deepfellow.ti.utils.install import IMAGE_KEY, read_installed_env
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.utils.validation import check_ti_directory

app = typer.Typer()

_HIDDEN = "[dim]*****[/dim]"


def _line(label: str, value: str) -> str:
    """Render one summary line; `value` is markup, so callers escape plain text."""
    return f"[cyan bold]{escape(label)}[/]: {value}"


def _plain(value: str | None) -> str:
    """Render a plain value, or `not set` when there is none."""
    return f"[yellow]{escape(value)}[/yellow]" if value else "[dim]not set[/dim]"


def _secret(value: str | None, show: bool) -> str:
    """Render a secret value, hidden unless `show`."""
    if not value:
        return "[dim]not set[/dim]"
    return _plain(value) if show else _HIDDEN


def _running(directory: Path) -> str:
    """Tell whether the TI container is running, or `unknown` when Docker cannot be asked."""
    running = ti_running(directory)
    return "unknown" if running is None else "yes" if running else "no"


def _summary(directory: Path, env: Mapping[str, str], secret: bool) -> list[str]:
    """Build the summary lines; the API keys are shown only with `secret`."""
    image = env.get(IMAGE_KEY, "")
    tag = image_tag(image) if image else None
    return [
        "Information about DeepFellow Threat Intelligence:",
        _line("Version", _plain(tag.removeprefix("v") if tag else "unknown")),
        _line("Image", _plain(image)),
        _line("Directory", _plain(str(directory))),
        _line("Running", _plain(_running(directory))),
        _line("Local address", _plain(ti_url(directory))),
        _line("Address on the infra network", _plain(f"http://{TI_APP_SERVICE}:{DF_TI_CONTAINER_PORT}")),
        _line("API key", _secret(env.get("TI_API_KEY"), secret)),
        _line("Admin API key", _secret(env.get("TI_ADMIN_API_KEY"), secret)),
        _line("DeepFellow Infra URL", _plain(env.get("DF_INFRA_URL"))),
        _line("DeepFellow Infra API key", _secret(env.get("DF_INFRA_API_KEY"), secret)),
        _line("NeMo Guardrails URL", _plain(env.get("NEMO_ENDPOINT"))),
    ]


@app.command()
def info(
    directory: Path = directory_option(),
    secret: bool = typer.Option(False, "--secret", help="Display sensitive values."),
) -> None:
    """Display a summary of the DeepFellow Threat Intelligence installation."""
    check_ti_directory(directory)
    env = read_installed_env(directory)

    echo.info("\n".join(_summary(directory, env, secret)))
