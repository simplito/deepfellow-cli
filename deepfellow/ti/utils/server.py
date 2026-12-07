# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Helpers for connecting DeepFellow Server to TI."""

from collections.abc import Mapping

import httpx

from deepfellow.common import rest
from deepfellow.common.defaults import TI_FILE_GUARD_PLUGIN, TI_INPUT_GUARD_PLUGIN, TI_OUTPUT_GUARD_PLUGIN
from deepfellow.common.echo import echo
from deepfellow.common.exceptions import reraise_if_debug

# Keys of the Server's `plugins_setup` the TI guard plugins read.
TI_URL_KEY = "ti_url"
TI_INPUT_WORKFLOW_KEY = "ti_input_workflow_name"
TI_OUTPUT_WORKFLOW_KEY = "ti_output_workflow_name"
TI_SETUP_KEYS = (TI_URL_KEY, TI_INPUT_WORKFLOW_KEY, TI_OUTPUT_WORKFLOW_KEY)
TI_PLUGINS = (TI_INPUT_GUARD_PLUGIN, TI_OUTPUT_GUARD_PLUGIN)
# Every TI guard plugin, including the file guard, reads the TI settings.
TI_GUARD_PLUGINS = (*TI_PLUGINS, TI_FILE_GUARD_PLUGIN)
# Fail-open switch of the TI input and output guards; the Server reads only "true" as on.
TI_FAIL_OPEN_KEY = "ti_fail_open"

PluginsSetup = dict[str, str | list[str]]


def merge_ti_setup(
    plugins_setup: Mapping[str, str | list[str]], ti_url: str, input_workflow: str, output_workflow: str
) -> PluginsSetup:
    """Return `plugins_setup` with the TI keys set, keeping every other key.

    Args:
        plugins_setup: The Server's current `plugins_setup`.
        ti_url: URL the Server reaches TI at.
        input_workflow: Workflow the input guard runs.
        output_workflow: Workflow the output guard runs.

    Returns:
        A new `plugins_setup`.
    """
    return {
        **plugins_setup,
        TI_URL_KEY: ti_url,
        TI_INPUT_WORKFLOW_KEY: input_workflow,
        TI_OUTPUT_WORKFLOW_KEY: output_workflow,
    }


def strip_ti_setup(plugins_setup: Mapping[str, str | list[str]]) -> PluginsSetup:
    """Return `plugins_setup` without the TI keys, keeping every other key.

    Args:
        plugins_setup: The Server's current `plugins_setup`.

    Returns:
        A new `plugins_setup`.
    """
    return {key: value for key, value in plugins_setup.items() if key not in TI_SETUP_KEYS}


def has_ti_setup(plugins_setup: Mapping[str, str | list[str]]) -> bool:
    """Tell whether `plugins_setup` holds any TI key.

    Args:
        plugins_setup: The Server's current `plugins_setup`.

    Returns:
        Whether a TI key is set.
    """
    return any(key in plugins_setup for key in TI_SETUP_KEYS)


def list_ti_workflows(url: str, api_key: str) -> list[str]:
    """List the names of the workflows TI serves.

    Args:
        url: URL the CLI reaches TI at.
        api_key: TI_API_KEY of the TI install.

    Returns:
        The workflow names, sorted.

    Raises:
        typer.Exit: When TI cannot be asked.
    """
    try:
        data = rest.get(f"{url}/workflows", api_key, item_name="TI workflows", reraise=True)
    except httpx.HTTPError as exc:
        echo.error(f"Could not list the workflows of DeepFellow Threat Intelligence at {url}: {exc}")
        reraise_if_debug(exc)
    return sorted(workflow["name"] for workflow in data.get("workflows", []))


def get_plugins_setup(server_url: str, token: str) -> PluginsSetup:
    """Read the Server's `plugins_setup`.

    Args:
        server_url: DeepFellow Server address.
        token: Bearer token of a Server admin.

    Returns:
        The current `plugins_setup`; empty when the Server has none.
    """
    config = rest.get(f"{server_url}/admin/config", token, item_name="Server config")
    return dict(config.get("plugins_setup") or {})


def put_ti_config(server_url: str, token: str, plugins_setup: Mapping[str, str | list[str]], api_key: str) -> None:
    """Save the TI settings in the Server's dynamic config.

    `plugins_setup` is replaced as a whole, so it must already hold the keys to keep.

    Args:
        server_url: DeepFellow Server address.
        token: Bearer token of a Server admin.
        plugins_setup: The full `plugins_setup` to save.
        api_key: TI_API_KEY the Server sends to TI; empty to clear it.
    """
    rest.make_request(
        "PUT",
        f"{server_url}/admin/config",
        token,
        data={"plugins_setup": dict(plugins_setup), "ti_api_key": api_key},
        err_msg="Unable to update the Server config.",
    )


def set_ti_plugins_enabled(server_url: str, token: str, enabled: bool) -> None:
    """Enable the TI input and output guards on the Server, or disable every TI guard.

    Disabling covers the file guard too, so no guard is left on without the TI settings. A plugin the Server does
    not have fails enabling, but is skipped when disabling, since it is off anyway.

    Args:
        server_url: DeepFellow Server address.
        token: Bearer token of a Server admin.
        enabled: Whether to enable the plugins.

    Raises:
        typer.Exit: When the Server rejects a change.
    """
    action = "enable" if enabled else "disable"
    for plugin in TI_PLUGINS if enabled else TI_GUARD_PLUGINS:
        try:
            rest.make_request(
                "POST",
                f"{server_url}/plugins/{plugin}/{action}",
                token,
                err_msg=f"Unable to {action} the {plugin} plugin.",
                reraise=True,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == httpx.codes.NOT_FOUND:
                if not enabled:
                    echo.debug(f"The Server has no {plugin} plugin; nothing to disable.")
                    continue
                echo.error(f"The Server has no {plugin} plugin; update DeepFellow Server to a version that has it.")
            else:
                echo.error(f"Unable to {action} the {plugin} plugin: {exc}")
            reraise_if_debug(exc)
        except httpx.HTTPError as exc:
            echo.error(f"Unable to {action} the {plugin} plugin: {exc}")
            reraise_if_debug(exc)


def warn_server_blocks_without_ti(next_step: str) -> None:
    """Warn that a DeepFellow Server connected to TI blocks the requests the TI guards check while TI is down.

    Args:
        next_step: What the user can do about it.
    """
    echo.warning(
        "If DeepFellow Server is connected to DeepFellow Threat Intelligence, it blocks the requests the TI guards "
        f'check while TI is down, unless ti_fail_open is "true". {next_step}'
    )
