# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Update ti typer command."""

from pathlib import Path

import typer

from deepfellow.common.defaults import DF_TI_IMAGE, DF_TI_IMAGE_HUB, TI_APP_SERVICE
from deepfellow.common.docker import DockerError, get_running_service_image, refresh_ca_trust_bundle
from deepfellow.common.echo import echo
from deepfellow.common.exceptions import InstallError, reraise_if_debug
from deepfellow.common.install import assert_docker
from deepfellow.common.registry import image_tag, split_release_tag
from deepfellow.common.system import run
from deepfellow.ti.utils.docker import offer_restart, ti_running
from deepfellow.ti.utils.install import (
    IMAGE_KEY,
    apply_local_image,
    build_stack_compose,
    read_installed_env,
    resolve_local_image,
    write_stack,
)
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.utils.validation import check_ti_directory

app = typer.Typer()


def _version(image: str) -> str:
    """Return the version shown to the user: the image tag without a leading `v`, or the whole reference."""
    tag = image_tag(image)
    return tag.removeprefix("v") if tag else image


def _image_version(image: str) -> tuple[int, ...] | None:
    """Return the `X.Y.Z` version in the tag of an image reference, or `None` when the tag is not a version."""
    tag = image_tag(image)
    parsed = split_release_tag(tag) if tag else None
    return parsed[0] if parsed else None


def _assert_not_downgrade(current: str, target: str) -> None:
    """Exit when the installed TI is newer than the image pinned in this CLI.

    Args:
        current: The installed image.
        target: The image pinned in the CLI.

    Raises:
        typer.Exit: When `target` has an older version than `current`.
    """
    installed, pinned = _image_version(current), _image_version(target)
    if installed is None or pinned is None or pinned >= installed:
        return
    echo.error(
        f"Installed DeepFellow Threat Intelligence {_version(current)} is newer than this CLI supports "
        f"({_version(target)}). Run 'deepfellow cli update' to update the CLI, or pass --tag or --image to choose "
        "the version on purpose."
    )
    raise typer.Exit(1)


def _pull_image(image: str, local_image: bool) -> None:
    """Pull the new image (a locally built one is only checked), so a failure leaves the installation untouched.

    Args:
        image: The image to update to.
        local_image: The image is built locally and never pulled.

    Raises:
        typer.Exit: When the image cannot be pulled, or a local one does not exist.
    """
    if local_image:
        try:
            run(["docker", "image", "inspect", image], raises=DockerError, capture_output=True)
        except DockerError as exc:
            echo.error(f"Local image {image} not found; nothing was changed.")
            reraise_if_debug(exc)
        return
    try:
        run(["docker", "pull", image], raises=DockerError)
    except DockerError as exc:
        echo.error(f"Could not pull {image}; nothing was changed.")
        reraise_if_debug(exc)


@app.command()
def update(
    directory: Path = directory_option(),
    image: str | None = typer.Option(
        None, envvar="DF_TI_IMAGE", help=f"DeepFellow Threat Intelligence image. Default: {DF_TI_IMAGE}."
    ),
    tag: str | None = typer.Option(
        None, help=f"DeepFellow Threat Intelligence image tag (e.g. v0.1.0) on {DF_TI_IMAGE_HUB}."
    ),
    local_image: bool | None = typer.Option(
        None,
        "--local-image/--no-local-image",
        help="Use a locally built DeepFellow Threat Intelligence docker image (never pulled, must exist). Without "
        "--image the installed one is kept; the previous choice is kept unless this is given. Cannot be used with "
        "--tag; --tag alone switches back to the registry.",
    ),
) -> None:
    """Update DeepFellow Threat Intelligence; its API keys, settings, plugins and workflows are kept."""
    if image and tag:
        raise typer.BadParameter("Only one of --image and --tag can be given.")
    if tag and local_image:
        raise typer.BadParameter("--tag is an image in the registry, so it cannot be used with --local-image.")
    check_ti_directory(directory)
    assert_docker()
    existing = read_installed_env(directory)

    current = existing.get(IMAGE_KEY, "")
    # --tag names an image in the registry, so it also ends a local-image install.
    use_local_image = False if tag and local_image is None else resolve_local_image(existing, local_image)
    if use_local_image and not image and not tag and current:
        # A locally built image is not in the registry, so there is nothing newer to switch to.
        target = current
    else:
        target = image or (f"{DF_TI_IMAGE_HUB}:{tag}" if tag else DF_TI_IMAGE)
    if not image and not tag and not use_local_image:
        _assert_not_downgrade(current, target)
    if current == target and use_local_image == resolve_local_image(existing, None):
        running_image = get_running_service_image(TI_APP_SERVICE, directory)
        # A stopped TI is created from the image in compose.yaml on its next start.
        if running_image == target or (running_image is None and ti_running(directory) is False):
            echo.success(f"DeepFellow Threat Intelligence is already up to date ({_version(target)}).")
            return

    env = {**existing, IMAGE_KEY: target}
    reset = apply_local_image(env, use_local_image)
    try:
        compose = build_stack_compose(directory, env)
    except InstallError as exc:
        echo.error(str(exc))
        reraise_if_debug(exc)
    _pull_image(target, use_local_image)
    try:
        write_stack(directory, env, reset)
    except InstallError as exc:
        echo.error(str(exc))
        reraise_if_debug(exc)
    refresh_ca_trust_bundle(directory, compose["services"][TI_APP_SERVICE])
    echo.success(f"DeepFellow Threat Intelligence updated to {_version(target)}.")
    offer_restart(directory, "update")
