# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""ti env set command."""

import re
from collections.abc import Callable, Mapping
from pathlib import Path

import typer

from deepfellow.common.echo import echo
from deepfellow.common.exceptions import InstallError, reraise_if_debug
from deepfellow.common.validation import validate_bind_address, validate_port, validate_url
from deepfellow.ti.env_command.info import ENV_METADATA
from deepfellow.ti.utils.docker import offer_restart
from deepfellow.ti.utils.install import (
    API_KEY_KEYS,
    BIND_ADDRESS_KEY,
    DOCKER_NETWORK_KEY,
    IMAGE_KEY,
    LOCAL_IMAGE_KEY,
    PORT_KEY,
    build_env,
    read_installed_env,
    write_stack,
)
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.utils.validation import check_ti_directory

app = typer.Typer()

# The names `read_env_file` accepts back, after upper-casing.
_KEY_NAME = re.compile(r"[A-Z_][A-Z0-9_]*")
# TI rejects NOTSET.
_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

# Changing one of these takes more than a new value in .env.
_PROTECTED_KEYS = {
    IMAGE_KEY: "use 'ti update' (with --tag or --image for a chosen version), which pulls the image before changing "
    "anything.",
    LOCAL_IMAGE_KEY: "use 'ti update --local-image' or 'ti update --no-local-image', which checks or pulls the "
    "image before changing anything.",
    "CONTEXTAL_URL": "Contextal is not supported by the CLI yet.",
    "CONTEXTAL_TOKEN": "Contextal is not supported by the CLI yet.",
    "SSL_CERT_FILE": "the CLI points it at the CA trust bundle in compose.yaml, which overrides a value in .env.",
    "PLUGINS_DIR": "the plugins volume is mounted at /plugins, the TI default.",
    "WORKFLOWS_DIR": "the workflows volume is mounted at /workflows, the TI default.",
}

# Stack settings an empty value would silently reset to the CLI's default, so they always need a value.
_NOT_REMOVABLE_KEYS = (PORT_KEY, DOCKER_NETWORK_KEY)


def _validate_port(value: str) -> str:
    """Validate a port kept in .env and return it as text."""
    return str(validate_port(value))


def _validate_flag(value: str) -> str:
    """Validate a boolean setting TI reads as `true` or `false` and return it in lower case."""
    if value.lower() not in ("true", "false"):
        raise typer.BadParameter("Expected true or false.")
    return value.lower()


def _validate_positive_int(value: str) -> str:
    """Validate a size limit TI reads as a positive integer."""
    if not value.isdigit() or int(value) < 1:
        raise typer.BadParameter("Expected a positive integer.")
    return value


def _validate_log_level(value: str) -> str:
    """Validate a log level TI accepts and return it in upper case."""
    if value.upper() not in _LOG_LEVELS:
        raise typer.BadParameter(f"Expected one of {', '.join(_LOG_LEVELS)}.")
    return value.upper()


_VALIDATORS: dict[str, Callable[[str], str | None]] = {
    PORT_KEY: _validate_port,
    BIND_ADDRESS_KEY: validate_bind_address,
    "DF_INFRA_URL": validate_url,
    "NEMO_ENDPOINT": validate_url,
    "OTEL_EXPORTER_OTLP_ENDPOINT": validate_url,
    "LOG_LEVEL": _validate_log_level,
    "TI_MAX_INPUT_CHARS": _validate_positive_int,
    "TI_MAX_WORKFLOW_BYTES": _validate_positive_int,
    "TI_OTEL_LOGGING_ENABLED": _validate_flag,
    "TI_OTEL_TRACING_ENABLED": _validate_flag,
}


def _validated_value(key: str, value: str) -> str:
    """Check that `key` may be set and return `value` in the form to store.

    Args:
        key: The .env key.
        value: The value given; an empty one skips the key's validator and is handled by the caller.

    Returns:
        The value to store (e.g. an IPv6 bind address in brackets).

    Raises:
        InstallError: When the key name is invalid, the key is protected or the value is invalid.
    """
    if not _KEY_NAME.fullmatch(key):
        raise InstallError(
            f"{key!r} is not a valid setting name: use letters, digits and underscores, not starting with a digit."
        )
    if reason := _PROTECTED_KEYS.get(key):
        raise InstallError(f"{key} cannot be changed with 'ti env set': {reason}")
    if "\n" in value or "\r" in value:
        raise InstallError(f"{key} must not contain a line break.")
    if not value and key in _NOT_REMOVABLE_KEYS:
        raise InstallError(f"{key} cannot be removed; give a value.")
    validator = _VALIDATORS.get(key)
    if not value or validator is None:
        return value
    try:
        return validator(value) or ""
    except typer.BadParameter as exc:
        raise InstallError(f"Invalid {key}: {exc.message}") from exc


def _new_env(existing: Mapping[str, str], key: str, value: str) -> dict[str, str]:
    """Build the .env content with `key` set to `value`, generating an API key that was cleared.

    An empty value removes the key, except for the bind address, where empty means all interfaces.

    Args:
        existing: The current .env.
        key: The .env key.
        value: The validated value.

    Returns:
        The new .env content.
    """
    changed = {**existing, key: value}
    if not value and key != BIND_ADDRESS_KEY:
        # TI refuses a blank value for its numbers and flags, so a cleared one is left out and TI uses its default.
        del changed[key]
    return build_env(changed, {key: value})


@app.command()
def set(
    directory: Path = directory_option(),
    env_name: str = typer.Argument(..., help="Name of the setting, as in .env.", callback=lambda x: x.upper()),
    env_value: str = typer.Argument(
        "",
        help="Value of the setting. Empty removes an optional setting from .env (TI's default or off); an empty "
        "TI_API_KEY or TI_ADMIN_API_KEY gets a new generated one, and an empty DF_TI_BIND_ADDRESS means all "
        "interfaces.",
    ),
    no_restart: bool = typer.Option(
        False, "--no-restart", help="Skip restarting Threat Intelligence after the change."
    ),
) -> None:
    """Set one setting in the Threat Intelligence .env file and rebuild compose.yaml from it."""
    check_ti_directory(directory)
    existing = read_installed_env(directory)
    try:
        value = _validated_value(env_name, env_value)
        env = _new_env(existing, env_name, value)
        removed = env_name not in env
        if env_name not in ENV_METADATA and not removed:
            echo.warning(
                f"{env_name} is not a known DeepFellow Threat Intelligence setting; it is written to .env and passed "
                "to TI as given."
            )
        write_stack(directory, env, reset=(env_name,) if removed else ())
    except InstallError as exc:
        echo.error(str(exc))
        reraise_if_debug(exc)

    if removed:
        echo.success(f"{env_name} removed from {directory / '.env'}.")
    else:
        echo.success(f"{env_name} set in {directory / '.env'}.")
    if env_name in API_KEY_KEYS and not value:
        echo.info(f"A new {env_name} was generated; give it to its clients (see 'ti env info --secret').")
    offer_restart(directory, "change", no_restart)
