# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Install ti typer command."""

from collections.abc import Callable, Mapping
from pathlib import Path

import typer

from deepfellow.common.defaults import (
    DF_INFRA_DIRECTORY,
    DF_INFRA_DOCKER_NETWORK,
    DF_INFRA_URL,
    DF_TI_IMAGE,
    DF_TI_PORT,
)
from deepfellow.common.echo import echo
from deepfellow.common.env import env_get
from deepfellow.common.exceptions import InstallError, reraise_if_debug
from deepfellow.common.install import assert_docker
from deepfellow.common.validation import validate_bind_address, validate_port, validate_url
from deepfellow.ti.utils.docker import ti_url
from deepfellow.ti.utils.install import (
    API_KEY_KEYS,
    confirm_overwrite,
    read_existing_env,
    resolve_local_image,
    resolve_stack_settings,
)
from deepfellow.ti.utils.install import install as install_util
from deepfellow.ti.utils.options import directory_option

app = typer.Typer()


def _optional(validation: Callable[[str | None], str | None]) -> Callable[[str], str]:
    """Wrap a validator so that an empty answer (the setting left unset) passes."""

    def validate(value: str) -> str:
        value = value.strip()
        return (validation(value) or "") if value else ""

    return validate


def _local_infra_defaults() -> dict[str, str]:
    """Read the address and API key of DeepFellow Infra installed on this host, the ones Server uses by default.

    Returns:
        `DF_INFRA_URL` and `DF_INFRA_API_KEY`, or an empty dict when Infra is not installed here.
    """
    env_file = DF_INFRA_DIRECTORY / ".env"
    if not env_file.is_file():
        return {}
    defaults = {"DF_INFRA_URL": env_get(env_file, "DF_INFRA_URL", should_raise=False) or DF_INFRA_URL}
    if api_key := env_get(env_file, "DF_INFRA_API_KEY", should_raise=False):
        defaults["DF_INFRA_API_KEY"] = api_key
    return defaults


def _collect_optional_values(passed: dict[str, str | None], existing: Mapping[str, str]) -> None:
    """Ask for the optional connections not given as flags; an empty answer leaves one unset.

    A previous installation's value is suggested first, then the local Infra's address and API key.

    Args:
        passed: Values given explicitly, keyed by .env name; updated in place with answers.
        existing: Values kept from a previous installation.
    """
    local_infra = _local_infra_defaults()
    if local_infra and not existing:
        echo.info("DeepFellow Infra is installed on this host; its address and API key are suggested.")
    questions = (
        ("DF_INFRA_URL", "DeepFellow Infra URL, as the TI container reaches it (optional)", validate_url, False),
        ("DF_INFRA_API_KEY", "DeepFellow Infra API key (optional)", None, True),
        ("NEMO_ENDPOINT", "NeMo Guardrails server URL (optional)", validate_url, False),
    )
    for key, label, validation, password in questions:
        default = existing.get(key) or local_infra.get(key) or ""
        passed[key] = echo.prompt_until_valid(
            label,
            _optional(validation or (lambda value: value)),
            from_args=passed[key],
            default=default,
            password=password,
        )


def _api_keys_to_renew(existing: Mapping[str, str]) -> tuple[str, ...]:
    """Ask whether to keep each API key of a previous installation; `--yes` and non-interactive mode keep them.

    Args:
        existing: Values kept from a previous installation.

    Returns:
        The keys to generate anew.
    """
    renewed = tuple(
        key
        for key in API_KEY_KEYS
        if existing.get(key) and not echo.confirm(f"Keep the existing {key} from .env?", default=True)
    )
    if len(renewed) == 1:
        echo.warning(f"A new {renewed[0]} will be generated; clients using the old key need the new one.")
    elif renewed:
        echo.warning(f"New {' and '.join(renewed)} will be generated; clients using the old keys need the new ones.")
    return renewed


@app.command()
def install(
    directory: Path = directory_option(),
    image: str | None = typer.Option(
        None,
        envvar="DF_TI_IMAGE",
        help=f"DeepFellow Threat Intelligence image. Default: {DF_TI_IMAGE}; a reinstall keeps the previous value "
        "unless this is given.",
    ),
    local_image: bool | None = typer.Option(
        None,
        "--local-image/--no-local-image",
        help="Use a locally built DeepFellow Threat Intelligence docker image (never pulled). A reinstall keeps the "
        "previous choice unless this is given.",
    ),
    port: int | None = typer.Option(
        None,
        envvar="DF_TI_PORT",
        min=1,
        max=65535,
        help=f"Port to serve Threat Intelligence from; asked for when not given. Default: {DF_TI_PORT}; a reinstall "
        "keeps the previous value.",
    ),
    bind_address: str | None = typer.Option(
        None,
        envvar="DF_TI_BIND_ADDRESS",
        callback=validate_bind_address,
        help="Host address to publish the Threat Intelligence port on, e.g. 127.0.0.1. Default: all interfaces; a "
        "reinstall keeps the previous value unless this is given.",
    ),
    docker_network: str | None = typer.Option(
        None,
        envvar="DF_TI_DOCKER_NETWORK",
        help="The Docker network shared with DeepFellow Infra and Server. "
        f"Default: {DF_INFRA_DOCKER_NETWORK}; a reinstall keeps the previous value unless this is given.",
    ),
    infra_url: str | None = typer.Option(
        None,
        envvar="DF_TI_DF_INFRA_URL",
        callback=validate_url,
        help="DeepFellow Infra URL, as the TI container reaches it (e.g. http://infra:8086 on the infra network), "
        "for the guard models. Default: the local Infra's, when it is installed on this host.",
    ),
    infra_api_key: str | None = typer.Option(
        None,
        envvar="DF_TI_DF_INFRA_API_KEY",
        help="DeepFellow Infra API key. Default: the local Infra's, when it is installed on this host.",
    ),
    nemo_endpoint: str | None = typer.Option(
        None,
        envvar="DF_TI_NEMO_ENDPOINT",
        callback=validate_url,
        help="URL of a NeMo Guardrails server for the nemo-guardrail steps of the workflows.",
    ),
    force_install: bool = typer.Option(
        False, help="Skip the question about overwriting an existing directory (e.g. one kept by uninstall)."
    ),
) -> None:
    """Install DeepFellow Threat Intelligence with docker."""
    passed: dict[str, str | None] = {
        "DF_INFRA_URL": infra_url,
        "DF_INFRA_API_KEY": infra_api_key,
        "NEMO_ENDPOINT": nemo_endpoint,
    }
    try:
        assert_docker()
        existing = read_existing_env(directory)
        resolved_image, resolved_port, resolved_bind_address, resolved_network = resolve_stack_settings(
            existing, image, port, bind_address, docker_network
        )
        overwrite = None
        if directory.is_dir() and not force_install:
            # Ask before the value prompts, so a refusal does not waste the answers.
            overwrite = confirm_overwrite(directory)
            if not overwrite:
                raise typer.Exit(1)
        resolved_port = echo.prompt_until_valid(
            "Port to serve DeepFellow Threat Intelligence from", validate_port, from_args=port, default=resolved_port
        )
        _collect_optional_values(passed, existing)
        reset = _api_keys_to_renew(existing)
        install_util(
            directory=directory,
            image=resolved_image,
            port=resolved_port,
            bind_address=resolved_bind_address,
            docker_network=resolved_network,
            existing=existing,
            passed=passed,
            force_install=force_install,
            overwrite=overwrite,
            reset=reset,
            local_image=resolve_local_image(existing, local_image),
        )
    except (InstallError, OSError, ValueError) as exc:
        echo.error(str(exc))
        reraise_if_debug(exc)
    echo.success(f"DeepFellow Threat Intelligence installed. It is available at {ti_url(directory)}.")
    echo.info(
        f"Its API keys TI_API_KEY and TI_ADMIN_API_KEY are in {directory / '.env'}; "
        "show them with 'ti env info --secret'."
    )
