# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.common.docker import DockerError, load_compose_file
from deepfellow.common.exceptions import InstallError
from deepfellow.ti.update import update
from deepfellow.ti.utils.install import read_existing_env

PINNED = "hub.simplito.com/deepfellow/deepfellow-ti:v0.1.0"
OLD = "hub.simplito.com/deepfellow/deepfellow-ti:v0.0.9"
NEWER = "hub.simplito.com/deepfellow/deepfellow-ti:v0.2.0"


def _set_image(ti_dir: Path, image: str) -> None:
    content = (ti_dir / ".env").read_text().replace(PINNED, image)
    (ti_dir / ".env").write_text(content)


@mock.patch("deepfellow.ti.update.offer_restart")
@mock.patch("deepfellow.ti.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.ti.update.get_running_service_image", return_value=OLD)
@mock.patch("deepfellow.ti.update.echo")
@mock.patch("deepfellow.ti.update.run")
@mock.patch("deepfellow.ti.update.assert_docker")
def test_update_pulls_pinned_image_writes_stack_and_offers_restart(
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_running_image: Mock,
    mock_refresh: Mock,
    mock_offer_restart: Mock,
    ti_dir: Path,
) -> None:
    _set_image(ti_dir, OLD)

    update(directory=ti_dir, image=None, tag=None, local_image=None)

    assert mock_run.call_args == mock.call(["docker", "pull", PINNED], raises=DockerError)
    env = read_existing_env(ti_dir)
    assert env["DF_TI_IMAGE"] == PINNED
    assert env["TI_API_KEY"] == "ti-api-key"
    assert load_compose_file(ti_dir / "compose.yaml")["services"]["ti"]["image"] == PINNED
    assert mock_refresh.call_args.args[0] == ti_dir
    assert mock_echo.success.call_args == mock.call("DeepFellow Threat Intelligence updated to 0.1.0.")
    assert mock_offer_restart.call_args == mock.call(ti_dir, "update")


@mock.patch("deepfellow.ti.update.offer_restart")
@mock.patch("deepfellow.ti.update.get_running_service_image", return_value=PINNED)
@mock.patch("deepfellow.ti.update.echo")
@mock.patch("deepfellow.ti.update.run")
@mock.patch("deepfellow.ti.update.assert_docker")
def test_update_already_up_to_date_changes_nothing(
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_running_image: Mock,
    mock_offer_restart: Mock,
    ti_dir: Path,
) -> None:
    update(directory=ti_dir, image=None, tag=None, local_image=None)

    assert mock_run.call_count == 0
    assert mock_offer_restart.call_count == 0
    assert mock_echo.success.call_args == mock.call("DeepFellow Threat Intelligence is already up to date (0.1.0).")


@mock.patch("deepfellow.ti.update.offer_restart")
@mock.patch("deepfellow.ti.update.ti_running", return_value=False)
@mock.patch("deepfellow.ti.update.get_running_service_image", return_value=None)
@mock.patch("deepfellow.ti.update.echo")
@mock.patch("deepfellow.ti.update.run")
@mock.patch("deepfellow.ti.update.assert_docker")
def test_update_stopped_ti_already_on_target_changes_nothing(
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_running_image: Mock,
    mock_running: Mock,
    mock_offer_restart: Mock,
    ti_dir: Path,
) -> None:
    update(directory=ti_dir, image=None, tag=None, local_image=None)

    assert mock_run.call_count == 0
    assert mock_offer_restart.call_count == 0
    assert mock_echo.success.call_args == mock.call("DeepFellow Threat Intelligence is already up to date (0.1.0).")


@mock.patch("deepfellow.ti.update.offer_restart")
@mock.patch("deepfellow.ti.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.ti.update.ti_running", return_value=None)
@mock.patch("deepfellow.ti.update.get_running_service_image", return_value=None)
@mock.patch("deepfellow.ti.update.echo")
@mock.patch("deepfellow.ti.update.run")
@mock.patch("deepfellow.ti.update.assert_docker")
def test_update_unknown_state_on_target_pulls_again(
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_running_image: Mock,
    mock_running: Mock,
    mock_refresh: Mock,
    mock_offer_restart: Mock,
    ti_dir: Path,
) -> None:
    update(directory=ti_dir, image=None, tag=None, local_image=None)

    assert mock_run.call_args == mock.call(["docker", "pull", PINNED], raises=DockerError)
    assert mock_offer_restart.call_args == mock.call(ti_dir, "update")


@mock.patch("deepfellow.ti.update.offer_restart")
@mock.patch("deepfellow.ti.update.echo")
@mock.patch("deepfellow.ti.update.run")
@mock.patch("deepfellow.ti.update.assert_docker")
def test_update_refuses_downgrade_of_newer_install(
    mock_assert_docker: Mock, mock_run: Mock, mock_echo: Mock, mock_offer_restart: Mock, ti_dir: Path
) -> None:
    _set_image(ti_dir, NEWER)

    with pytest.raises(typer.Exit):
        update(directory=ti_dir, image=None, tag=None, local_image=None)

    assert mock_run.call_count == 0
    assert "newer than this CLI supports" in mock_echo.error.call_args.args[0]


@mock.patch("deepfellow.ti.update.offer_restart")
@mock.patch("deepfellow.ti.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.ti.update.get_running_service_image", return_value=NEWER)
@mock.patch("deepfellow.ti.update.echo")
@mock.patch("deepfellow.ti.update.run")
@mock.patch("deepfellow.ti.update.assert_docker")
def test_update_tag_chooses_version_on_purpose(
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_running_image: Mock,
    mock_refresh: Mock,
    mock_offer_restart: Mock,
    ti_dir: Path,
) -> None:
    _set_image(ti_dir, NEWER)

    update(directory=ti_dir, image=None, tag="v0.0.9", local_image=None)

    assert mock_run.call_args == mock.call(["docker", "pull", OLD], raises=DockerError)
    assert read_existing_env(ti_dir)["DF_TI_IMAGE"] == OLD


@mock.patch("deepfellow.ti.update.offer_restart")
@mock.patch("deepfellow.ti.update.get_running_service_image", return_value=OLD)
@mock.patch("deepfellow.ti.update.echo")
@mock.patch("deepfellow.ti.update.run", side_effect=DockerError("pull failed"))
@mock.patch("deepfellow.ti.update.assert_docker")
def test_update_pull_failure_leaves_installation_untouched(
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_running_image: Mock,
    mock_offer_restart: Mock,
    ti_dir: Path,
) -> None:
    _set_image(ti_dir, OLD)
    before = (ti_dir / ".env").read_text()

    with pytest.raises(typer.Exit):
        update(directory=ti_dir, image=None, tag=None, local_image=None)

    assert (ti_dir / ".env").read_text() == before
    assert mock_echo.error.call_args == mock.call(f"Could not pull {PINNED}; nothing was changed.")


@mock.patch("deepfellow.ti.update.offer_restart")
@mock.patch("deepfellow.ti.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.ti.update.get_running_service_image", return_value=OLD)
@mock.patch("deepfellow.ti.update.echo")
@mock.patch("deepfellow.ti.update.run")
@mock.patch("deepfellow.ti.update.assert_docker")
def test_update_local_image_is_inspected_not_pulled(
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_running_image: Mock,
    mock_refresh: Mock,
    mock_offer_restart: Mock,
    ti_dir: Path,
) -> None:
    update(directory=ti_dir, image="deepfellow-ti:dev", tag=None, local_image=True)

    assert mock_run.call_args == mock.call(
        ["docker", "image", "inspect", "deepfellow-ti:dev"], raises=DockerError, capture_output=True
    )
    assert load_compose_file(ti_dir / "compose.yaml")["services"]["ti"]["pull_policy"] == "never"


def test_update_tag_with_local_image_is_rejected(ti_dir: Path) -> None:
    with pytest.raises(typer.BadParameter):
        update(directory=ti_dir, image=None, tag="v0.1.0", local_image=True)


@mock.patch("deepfellow.ti.update.offer_restart")
@mock.patch("deepfellow.ti.update.get_running_service_image", return_value=OLD)
@mock.patch("deepfellow.ti.update.echo")
@mock.patch("deepfellow.ti.update.run", side_effect=DockerError("no such image"))
@mock.patch("deepfellow.ti.update.assert_docker")
def test_update_missing_local_image_changes_nothing(
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_running_image: Mock,
    mock_offer_restart: Mock,
    ti_dir: Path,
) -> None:
    before = (ti_dir / ".env").read_text()

    with pytest.raises(typer.Exit):
        update(directory=ti_dir, image="deepfellow-ti:dev", tag=None, local_image=True)

    assert (ti_dir / ".env").read_text() == before
    assert mock_echo.error.call_args == mock.call("Local image deepfellow-ti:dev not found; nothing was changed.")


@mock.patch("deepfellow.ti.update.offer_restart")
@mock.patch("deepfellow.ti.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.ti.update.get_running_service_image", return_value="other")
@mock.patch("deepfellow.ti.update.echo")
@mock.patch("deepfellow.ti.update.run")
@mock.patch("deepfellow.ti.update.assert_docker")
def test_update_local_image_without_image_keeps_installed_one(
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_running_image: Mock,
    mock_refresh: Mock,
    mock_offer_restart: Mock,
    ti_dir: Path,
) -> None:
    update(directory=ti_dir, image=None, tag=None, local_image=True)

    assert mock_run.call_args == mock.call(
        ["docker", "image", "inspect", PINNED], raises=DockerError, capture_output=True
    )
    assert read_existing_env(ti_dir)["DF_TI_IMAGE"] == PINNED


@mock.patch("deepfellow.ti.update.get_running_service_image", return_value=OLD)
@mock.patch("deepfellow.ti.update.echo")
@mock.patch("deepfellow.ti.update.run")
@mock.patch("deepfellow.ti.update.assert_docker")
def test_update_invalid_stack_setting_exits_before_pulling(
    mock_assert_docker: Mock, mock_run: Mock, mock_echo: Mock, mock_running_image: Mock, ti_dir: Path
) -> None:
    content = (ti_dir / ".env").read_text().replace('DF_TI_PORT="8421"', 'DF_TI_PORT="abc"')
    (ti_dir / ".env").write_text(content)

    with pytest.raises(typer.Exit):
        update(directory=ti_dir, image=None, tag="v0.1.0", local_image=None)

    assert mock_run.call_count == 0
    assert "DF_TI_PORT" in mock_echo.error.call_args.args[0]


@mock.patch("deepfellow.ti.update.write_stack", side_effect=InstallError("Could not write"))
@mock.patch("deepfellow.ti.update.get_running_service_image", return_value=OLD)
@mock.patch("deepfellow.ti.update.echo")
@mock.patch("deepfellow.ti.update.run")
@mock.patch("deepfellow.ti.update.assert_docker")
def test_update_write_failure_exits(
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_running_image: Mock,
    mock_write: Mock,
    ti_dir: Path,
) -> None:
    _set_image(ti_dir, OLD)

    with pytest.raises(typer.Exit):
        update(directory=ti_dir, image=None, tag=None, local_image=None)

    assert mock_echo.error.call_args == mock.call("Could not write")
