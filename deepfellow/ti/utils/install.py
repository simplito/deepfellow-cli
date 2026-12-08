# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Threat Intelligence install logic."""

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import typer

from deepfellow.common.config import read_env_file, save_env_file
from deepfellow.common.defaults import (
    DF_INFRA_DOCKER_NETWORK,
    DF_TI_CONTAINER_PORT,
    DF_TI_IMAGE,
    DF_TI_PORT,
    DOCKER_COMPOSE_CONFIG_FILENAME,
    SSL_CERT_FILE_ENV,
    TI_APP_SERVICE,
    TI_PLUGINS_VOLUME,
    TI_WORKFLOWS_VOLUME,
)
from deepfellow.common.docker import ca_trust_volume, ensure_network, save_compose_file, write_ca_trust_bundle
from deepfellow.common.echo import Echo, echo, is_interactive
from deepfellow.common.exceptions import DockerNetworkError, InstallError, reraise_if_debug
from deepfellow.common.generate import generate_password
from deepfellow.common.install import ensure_directory
from deepfellow.common.system import run
from deepfellow.common.validation import validate_bind_address, validate_port

API_KEY_LENGTH = 48
# Generated on every install, never fixed: TI_API_KEY runs the guards, TI_ADMIN_API_KEY replaces workflows.
API_KEY_KEYS = ("TI_API_KEY", "TI_ADMIN_API_KEY")

# Stack settings kept in .env, so a reinstall without flags restores them (they are not app settings).
IMAGE_KEY = "DF_TI_IMAGE"
PORT_KEY = "DF_TI_PORT"
BIND_ADDRESS_KEY = "DF_TI_BIND_ADDRESS"
DOCKER_NETWORK_KEY = "DF_TI_DOCKER_NETWORK"
# Set to "true" while the app runs a locally built image, which must never be pulled.
LOCAL_IMAGE_KEY = "DF_TI_LOCAL_IMAGE"
# What a failed start tells to do once the cause is fixed.
RETRY_HINT = "run 'ti install --force-install' again (API keys are kept)"


def resolve_stack_settings(
    existing: Mapping[str, str],
    image: str | None,
    port: int | None,
    bind_address: str | None,
    docker_network: str | None,
) -> tuple[str, int, str, str]:
    """Pick the image, port, bind address and Docker network: given value, else the previous install's, else default.

    Args:
        existing: The .env of a previous install (empty on a fresh install).
        image: Image given explicitly, or `None`.
        port: Port given explicitly, or `None`.
        bind_address: Bind address given explicitly (empty means all interfaces), or `None`.
        docker_network: Docker network given explicitly, or `None`.

    Returns:
        The image, port, bind address and Docker network to install with.

    Raises:
        InstallError: When a value kept in the existing .env is invalid.
    """
    stored_port = existing.get(PORT_KEY)
    if port is None and stored_port:
        try:
            port = validate_port(stored_port)
        except typer.BadParameter:
            raise InstallError(f"Existing .env has an invalid {PORT_KEY} value ({stored_port!r}); fix it.") from None
    if bind_address is None:
        stored_bind = existing.get(BIND_ADDRESS_KEY, "")
        try:
            bind_address = validate_bind_address(stored_bind) or ""
        except typer.BadParameter:
            raise InstallError(
                f"Existing .env has an invalid {BIND_ADDRESS_KEY} value ({stored_bind!r}); fix it."
            ) from None
    return (
        image or existing.get(IMAGE_KEY) or DF_TI_IMAGE,
        port or DF_TI_PORT,
        bind_address,
        docker_network or existing.get(DOCKER_NETWORK_KEY) or DF_INFRA_DOCKER_NETWORK,
    )


def resolve_local_image(existing: Mapping[str, str], local_image: bool | None) -> bool:
    """Tell whether the app uses a locally built image: the given choice, else the previous install's.

    Args:
        existing: The .env of a previous install (empty on a fresh install).
        local_image: Choice given explicitly, or `None`.

    Returns:
        True when the image must not be pulled.
    """
    if local_image is not None:
        return local_image
    return existing.get(LOCAL_IMAGE_KEY, "").lower() == "true"


def apply_local_image(env: dict[str, str], local_image: bool) -> tuple[str, ...]:
    """Record the local-image choice in `env`.

    Args:
        env: The .env content, changed in place.
        local_image: Whether the app uses a locally built image.

    Returns:
        The keys to drop from a previous `.env` (the marker, when the image is not local).
    """
    if local_image:
        env[LOCAL_IMAGE_KEY] = "true"
        return ()
    env.pop(LOCAL_IMAGE_KEY, None)
    return (LOCAL_IMAGE_KEY,)


def read_existing_env(directory: Path) -> dict[str, str]:
    """Read the .env of a previous install.

    Args:
        directory: Install directory.

    Returns:
        The parsed .env, or an empty dict when there is none.
    """
    env_file = directory / ".env"
    if not env_file.is_file():
        return {}
    return {key: value.replace("$$", "$") for key, value in read_env_file(env_file).items()}


def read_installed_env(directory: Path, console: Echo | None = None) -> dict[str, str]:
    """Read the .env of an existing installation, exiting when there is none or it cannot be read.

    Args:
        directory: Install directory.
        console: Console to print the error to; `echo` when not given.

    Returns:
        The parsed .env.

    Raises:
        typer.Exit: When the .env is missing, empty or unreadable.
    """
    console = console or echo
    env_file = directory / ".env"
    try:
        env = read_existing_env(directory)
    except (OSError, UnicodeDecodeError) as exc:
        console.error(f"Cannot read {env_file}: {exc}")
        reraise_if_debug(exc)
    if not env:
        console.error(f"No settings in {env_file}. Run 'ti install' first.")
        raise typer.Exit(1)
    return env


def build_env(
    existing: Mapping[str, str], passed: Mapping[str, str | None], reset: Iterable[str] = ()
) -> dict[str, str]:
    """Build the app's .env content.

    The API keys are taken from `existing` and generated only when there is none (or they are in `reset`), so
    clients keep working after a reinstall. A value in `passed` replaces the existing one; a `None` or empty one
    keeps it.

    Args:
        existing: The .env of a previous install (empty on a fresh install).
        passed: Values given explicitly, keyed by .env name.
        reset: Keys to drop from the result, even when a previous install had them (applied before `passed`).

    Returns:
        The .env content.

    Raises:
        InstallError: When a passed value contains a line break.
    """
    dropped = set(reset)
    env = {key: value for key, value in existing.items() if key not in dropped}
    for key in API_KEY_KEYS:
        env[key] = env.get(key) or generate_password(API_KEY_LENGTH)
    for key, value in passed.items():
        if not value:
            continue
        if "\n" in value or "\r" in value:
            raise InstallError(f"{key} must not contain a line break.")
        env[key] = value
    return env


def build_compose(
    directory: Path,
    image: str,
    port: int,
    bind_address: str,
    docker_network: str,
    local_image: bool = False,
) -> dict[str, Any]:
    """Build the TI stack: one container on the infra network, with the CA trust bundle and named volumes.

    The container gets every key of `.env` through `env_file`, so TI sees what `ti env info` shows: a variable
    exported in the shell does not override it, and a missing TI_API_KEY does not stop compose commands such as
    `down` (TI itself then refuses to start). A setting left out of `.env` takes TI's own default. Only
    SSL_CERT_FILE is set here, and it wins over `.env`.
    Plugins and workflows added through the API live in named volumes, so `ti update` does not drop them. The
    example workflows are in the image, outside `/workflows`, so the volume does not hide them.

    Args:
        directory: Install directory, holding the CA trust bundle.
        image: App image.
        port: Host port the app is published on.
        bind_address: Host address to publish on; empty means all interfaces.
        docker_network: Existing external network shared with DeepFellow Infra and Server.
        local_image: The app image is built locally, so it is never pulled.

    Returns:
        The compose dict.
    """
    app: dict[str, Any] = {
        "container_name": TI_APP_SERVICE,
        "image": image,
        "restart": "unless-stopped",
        "env_file": ["./.env"],
        "environment": [SSL_CERT_FILE_ENV],
        "ports": [f"{bind_address}:{port}:{DF_TI_CONTAINER_PORT}"],
        "networks": [docker_network],
        "volumes": [
            f"{TI_PLUGINS_VOLUME}:/plugins",
            f"{TI_WORKFLOWS_VOLUME}:/workflows",
            ca_trust_volume(directory),
        ],
        # The same check as the HEALTHCHECK of the image, more often, so `up --wait` returns soon after the start.
        "healthcheck": {
            "test": [
                "CMD",
                "python",
                "-c",
                f"import urllib.request; urllib.request.urlopen('http://127.0.0.1:{DF_TI_CONTAINER_PORT}/health', "
                "timeout=4)",
            ],
            "interval": "5s",
            "timeout": "5s",
            "retries": 12,
            "start_period": "60s",
        },
    }
    if local_image:
        app["pull_policy"] = "never"
    return {
        "services": {TI_APP_SERVICE: app},
        "volumes": {TI_PLUGINS_VOLUME: None, TI_WORKFLOWS_VOLUME: None},
        "networks": {docker_network: {"external": True}},
    }


def build_stack_compose(directory: Path, env: Mapping[str, str]) -> dict[str, Any]:
    """Build the compose dict from the settings kept in `.env`.

    Args:
        directory: Install directory.
        env: The .env content, with the stack settings (image, port, bind address, Docker network).

    Returns:
        The compose dict.

    Raises:
        InstallError: When a stack setting in `env` is invalid.
    """
    image, port, bind_address, docker_network = resolve_stack_settings(env, None, None, None, None)
    return build_compose(
        directory, image, port, bind_address, docker_network, local_image=resolve_local_image(env, None)
    )


def write_stack(directory: Path, env: Mapping[str, str], reset: Iterable[str] = ()) -> None:
    """Write `.env` and the compose.yaml built from it.

    Args:
        directory: Install directory.
        env: The .env content.
        reset: Keys to drop from an existing `.env`; one that `env` gives a new value (e.g. a renewed API key) is
            written instead.

    Raises:
        InstallError: When a stack setting in `env` is invalid or a file cannot be written.
    """
    compose = build_stack_compose(directory, env)
    # Compose interpolates `$` in `env_file` values, so a literal `$` has to be written as `$$`.
    compose_env = {key: value.replace("$", "$$") for key, value in env.items()}
    remove = [key for key in reset if key not in env]
    try:
        save_env_file(directory / ".env", compose_env, docker_note=False, quiet=True, remove=remove, always_quote=True)
        save_compose_file(compose, directory / DOCKER_COMPOSE_CONFIG_FILENAME)
    except OSError as exc:
        raise InstallError(f"Could not write the configuration in {directory}: {exc}") from exc


def confirm_overwrite(directory: Path) -> bool:
    """Ask whether to reinstall over an existing directory.

    Args:
        directory: Install directory.

    Returns:
        The answer.
    """
    echo.warning(f"Directory {directory} already exists (e.g. kept by 'ti uninstall').")
    if not is_interactive():
        echo.info("Non-interactive mode is ON. Pass --force-install to reinstall over it.")
    return echo.confirm(
        "Reinstall over the existing installation (API keys are kept unless you renew them)?", ignore_yes=True
    )


def install(
    directory: Path,
    image: str,
    port: int,
    bind_address: str,
    docker_network: str,
    existing: Mapping[str, str],
    passed: Mapping[str, str | None],
    force_install: bool,
    overwrite: bool | None = None,
    reset: Iterable[str] = (),
    local_image: bool = False,
) -> dict[str, str]:
    """Write the stack to `directory` and start it.

    Args:
        directory: Install directory.
        image: App image.
        port: Host port the app is published on.
        bind_address: Host address to publish on; empty means all interfaces.
        docker_network: Existing external network shared with DeepFellow Infra and Server.
        existing: The .env of a previous install in `directory` (empty on a fresh install).
        passed: Values given explicitly, keyed by .env name.
        force_install: Skip the overwrite question for an existing directory.
        overwrite: Answer to the overwrite question when already asked (see `confirm_overwrite`); `None` asks here.
        reset: .env keys of a previous install to forget (e.g. API keys to generate anew).
        local_image: The app image is built locally, so it is never pulled.

    Returns:
        The .env content that was written.

    Raises:
        InstallError: When a value is invalid, or the stack fails to start.
        typer.Exit: When the user declines to overwrite an existing directory, or the CA trust bundle cannot be
            written.
    """
    resets = tuple(reset)
    env = build_env(existing, passed, resets)
    resets += apply_local_image(env, local_image)
    env |= {
        IMAGE_KEY: image,
        PORT_KEY: str(port),
        BIND_ADDRESS_KEY: bind_address,
        DOCKER_NETWORK_KEY: docker_network,
    }

    if overwrite is None and directory.is_dir() and not force_install:
        overwrite = confirm_overwrite(directory)
    ensure_directory(directory, force_install=force_install, overwrite=overwrite)
    write_ca_trust_bundle(directory)
    write_stack(directory, env, resets)

    try:
        ensure_network(docker_network)
        echo.info("Starting DeepFellow Threat Intelligence.")
        run(["docker", "compose", "up", "-d", "--wait", "--remove-orphans"], cwd=directory, raises=InstallError)
    except (DockerNetworkError, InstallError) as exc:
        detail = str(exc) if str(exc) not in ("", "None") else "see the Docker output above"
        raise InstallError(
            f"Starting DeepFellow Threat Intelligence failed: {detail}. The configuration stays in {directory}; "
            f"fix the cause and {RETRY_HINT}, or run 'ti uninstall' to remove the container."
        ) from exc
    return env
