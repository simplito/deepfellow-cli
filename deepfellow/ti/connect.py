# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""ti connect command."""

from collections.abc import Mapping
from pathlib import Path

import httpx
import typer

from deepfellow.common.echo import echo, is_interactive
from deepfellow.common.install import assert_docker
from deepfellow.common.rest import get_server_url
from deepfellow.common.state import state
from deepfellow.common.validation import validate_server, validate_url
from deepfellow.server.utils.login import get_token
from deepfellow.ti.utils.docker import server_on_ti_network, ti_network_url, ti_running, ti_url
from deepfellow.ti.utils.install import read_installed_env
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.utils.server import (
    TI_FAIL_OPEN_KEY,
    TI_INPUT_WORKFLOW_KEY,
    TI_OUTPUT_WORKFLOW_KEY,
    get_plugins_setup,
    list_ti_workflows,
    merge_ti_setup,
    put_ti_config,
    set_ti_plugins_enabled,
)
from deepfellow.ti.utils.validation import check_ti_directory

app = typer.Typer()


def _current_workflow(plugins_setup: Mapping[str, str | list[str]], key: str, workflows: list[str]) -> str | None:
    """Return the workflow the Server already uses for a guard, when TI still serves it."""
    current = plugins_setup.get(key)
    return current if isinstance(current, str) and current in workflows else None


def _pick_workflow(
    kind: str, from_args: str | None, workflows: list[str], plugins_setup: Mapping[str, str | list[str]], key: str
) -> str:
    """Pick the workflow a guard runs: the one given as an option, or one the user chooses.

    The workflow the Server already uses is the default, when TI still serves it.

    Raises:
        typer.Exit: When the given workflow is not served by TI, or none is given in non-interactive mode.
    """
    if from_args is not None and from_args not in workflows:
        echo.error(
            f"DeepFellow Threat Intelligence has no workflow '{from_args}'. Available workflows: {', '.join(workflows)}"
        )
        raise typer.Exit(1)
    default = _current_workflow(plugins_setup, key, workflows)
    return echo.choice(f"Choose the {kind} workflow", workflows, default=default, from_args=from_args)


@app.command()
def connect(
    directory: Path = directory_option(),
    server: str | None = typer.Option(None, "--url", callback=validate_server, help="DeepFellow Server address"),
    target_url: str | None = typer.Option(
        None,
        "--ti-url",
        callback=validate_url,
        help="Address DeepFellow Server reaches TI at. Defaults to the TI address on the shared Docker network.",
    ),
    input_workflow: str | None = typer.Option(None, "--input-workflow", help="Workflow that checks user messages."),
    output_workflow: str | None = typer.Option(None, "--output-workflow", help="Workflow that checks model answers."),
) -> None:
    """Connect DeepFellow Server to DeepFellow Threat Intelligence and turn on the TI guards."""
    check_ti_directory(directory)
    assert_docker()
    if not ti_running(directory):
        echo.error("DeepFellow Threat Intelligence is not running. Start it with 'ti start'.")
        raise typer.Exit(1)

    api_key = read_installed_env(directory).get("TI_API_KEY")
    if not api_key:
        echo.error(
            f"TI_API_KEY is missing or empty in {directory / '.env'}; run 'ti env set TI_API_KEY \"\"' to generate one."
        )
        raise typer.Exit(1)

    workflows = list_ti_workflows(ti_url(directory), api_key)
    if not workflows:
        echo.error("DeepFellow Threat Intelligence serves no workflows.")
        raise typer.Exit(1)

    if target_url is None:
        target_url = ti_network_url()
        if not server_on_ti_network(directory):
            echo.warning(
                "No DeepFellow Server container is on the Docker network of DeepFellow Threat Intelligence, so the "
                f"Server may not reach TI at {target_url} and the TI guards may then block every request; pass the "
                "address the Server reaches TI at with --ti-url."
            )

    server_url = get_server_url(server)
    token = get_token(state.cli_secrets_file, server_url)
    plugins_setup = get_plugins_setup(server_url, token)

    if not is_interactive():
        missing = [
            option
            for option, given, key in (
                ("--input-workflow", input_workflow, TI_INPUT_WORKFLOW_KEY),
                ("--output-workflow", output_workflow, TI_OUTPUT_WORKFLOW_KEY),
            )
            if given is None and _current_workflow(plugins_setup, key, workflows) is None
        ]
        if missing:
            echo.error(
                f"ti connect is missing {' and '.join(missing)}; --non-interactive has no prompt to fall back on. "
                f"Available workflows: {', '.join(workflows)}"
            )
            raise typer.Exit(1)

    input_name = _pick_workflow("input", input_workflow, workflows, plugins_setup, TI_INPUT_WORKFLOW_KEY)
    output_name = _pick_workflow("output", output_workflow, workflows, plugins_setup, TI_OUTPUT_WORKFLOW_KEY)

    put_ti_config(server_url, token, merge_ti_setup(plugins_setup, target_url, input_name, output_name), api_key)
    try:
        set_ti_plugins_enabled(server_url, token, enabled=True)
    except (typer.Exit, httpx.HTTPError):
        echo.info(
            "The Server config is saved, but the TI guards may be off; run 'ti connect' again once the cause is fixed."
        )
        raise

    echo.warning(
        "The workflows may need models in DeepFellow Infra. See the models the example workflows need at "
        "https://docs.deepfellow.ai/docs/installation/install-ti#install-the-guard-models and check that they are "
        "installed with 'infra model list'."
    )
    echo.success(
        f"DeepFellow Server is connected to DeepFellow Threat Intelligence at {target_url} "
        f"(input workflow: {input_name}, output workflow: {output_name})."
    )
    if str(plugins_setup.get(TI_FAIL_OPEN_KEY, "")).lower() == "true":
        echo.warning(
            "While DeepFellow Threat Intelligence is down, DeepFellow Server lets the requests through unchecked "
            '(ti_fail_open is "true").'
        )
    else:
        echo.warning(
            "While DeepFellow Threat Intelligence is down, DeepFellow Server blocks the requests the TI guards "
            "check. Run 'ti disconnect' before you stop or uninstall TI, or set ti_fail_open to \"true\" in the "
            "Server's plugins_setup to let them through unchecked."
        )
