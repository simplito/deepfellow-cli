# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Docker helpers for ti commands."""

from pathlib import Path

import typer

from deepfellow.common.defaults import (
    DF_INFRA_DOCKER_NETWORK,
    DF_TI_CONTAINER_PORT,
    DF_TI_PORT,
    SERVER_CONTAINER_NAME,
    TI_APP_SERVICE,
)
from deepfellow.common.docker import DockerError, ensure_network, is_service_running_or_raise, local_url
from deepfellow.common.echo import echo
from deepfellow.common.exceptions import DockerNetworkError, reraise_if_debug
from deepfellow.common.system import run
from deepfellow.ti.utils.install import (
    BIND_ADDRESS_KEY,
    DOCKER_NETWORK_KEY,
    PORT_KEY,
    read_existing_env,
    read_installed_env,
)

# What a failed start tells to do; after a stop (restart) TI may now be down.
_START_HINT = "DeepFellow Threat Intelligence may not be running; run 'ti start' once the cause is fixed."


def start_ti(directory: Path) -> None:
    """Start the TI stack and wait until it is healthy.

    The Docker network shared with DeepFellow Infra is created when missing, since compose declares it external.

    Args:
        directory: TI install directory.

    Raises:
        typer.Exit: When the .env cannot be read or has no TI_API_KEY, the network cannot be created or the stack
            fails to start.
    """
    env = read_installed_env(directory)
    if not env.get("TI_API_KEY"):
        # Compose does not refuse to start without it, and with a blank one TI starts but rejects every request.
        echo.error(
            f"TI_API_KEY is missing or empty in {directory / '.env'}; run 'ti env set TI_API_KEY \"\"' to generate one."
        )
        raise typer.Exit(1)
    network = env.get(DOCKER_NETWORK_KEY) or DF_INFRA_DOCKER_NETWORK
    echo.info("Starting DeepFellow Threat Intelligence.")
    try:
        ensure_network(network)
        run(["docker", "compose", "up", "-d", "--wait", "--remove-orphans"], cwd=directory, raises=DockerError)
    except DockerNetworkError as exc:
        echo.error(f"Could not prepare the Docker network '{network}': {exc}. {_START_HINT}")
        reraise_if_debug(exc)
    except DockerError as exc:
        echo.error(f"Starting DeepFellow Threat Intelligence failed; see the Docker output above. {_START_HINT}")
        reraise_if_debug(exc)


def ti_url(directory: Path) -> str:
    """URL the CLI reaches TI at.

    Args:
        directory: TI install directory.

    Returns:
        The URL built from the port and bind address kept in the TI .env.
    """
    env = read_existing_env(directory)
    return local_url(env.get(PORT_KEY) or DF_TI_PORT, env.get(BIND_ADDRESS_KEY))


def ti_network_url() -> str:
    """URL other containers on the infra network reach TI at.

    Returns:
        The URL built from the TI service name and its container port.
    """
    return f"http://{TI_APP_SERVICE}:{DF_TI_CONTAINER_PORT}"


def server_on_ti_network(directory: Path) -> bool:
    """Tell whether the DeepFellow Server container is on the Docker network of TI.

    Args:
        directory: TI install directory.

    Returns:
        Whether it is on the network; `False` when Docker cannot be asked.
    """
    network = read_existing_env(directory).get(DOCKER_NETWORK_KEY) or DF_INFRA_DOCKER_NETWORK
    try:
        containers = run(
            ["docker", "network", "inspect", network, "--format", "{{range .Containers}}{{.Name}} {{end}}"],
            capture_output=True,
            raises=DockerError,
        )
    except DockerError:
        return False
    return SERVER_CONTAINER_NAME in (containers or "").split()


def stop_ti(directory: Path) -> None:
    """Stop the TI container, keeping it and its volumes.

    Args:
        directory: TI install directory.
    """
    run(["docker", "compose", "stop"], cwd=directory)


def ti_running(directory: Path) -> bool | None:
    """Tell whether the TI container is running.

    Args:
        directory: TI install directory.

    Returns:
        Whether it runs, or `None` when Docker cannot be asked.
    """
    try:
        return is_service_running_or_raise(TI_APP_SERVICE, directory)
    except DockerError:
        return None


def offer_restart(directory: Path, change: str, no_restart: bool = False) -> None:
    """Restart a running TI when the user agrees, so a change of its configuration applies.

    A stopped TI is left stopped, since the change applies on its next start.

    Args:
        directory: TI install directory.
        change: What is applied, for the messages (e.g. "change", "update").
        no_restart: Do not restart; only tell how to apply the change.
    """
    running = ti_running(directory)
    if running is None:
        echo.warning(
            f"Could not check whether DeepFellow Threat Intelligence is running; run 'ti restart' to apply the "
            f"{change}."
        )
        return
    if not running:
        echo.info(f"DeepFellow Threat Intelligence is not running; the {change} applies on the next 'ti start'.")
        return
    if no_restart or not echo.confirm(
        f"Restart DeepFellow Threat Intelligence now to apply the {change}?", default=True
    ):
        echo.info(f"Run 'ti restart' to apply the {change}.")
        return
    stop_ti(directory)
    start_ti(directory)
    echo.info(f"DeepFellow Threat Intelligence restarted on {ti_url(directory)}")
