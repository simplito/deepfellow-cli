# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.common.config import read_env_file, save_env_file
from deepfellow.common.defaults import (
    DF_POSTGRES_DB,
    DF_POSTGRES_PORT,
    DF_POSTGRES_URL,
    DF_SERVER_IMAGE_HUB,
    DOCKER_COMPOSE_CONFIG_FILENAME,
    DOCKER_COMPOSE_RABBITMQ,
)
from deepfellow.common.docker import DockerError, save_compose_file
from deepfellow.common.state import state
from deepfellow.server.database.migrate import MigrationOptions
from deepfellow.server.update import (
    INTERRUPTED_EXIT_CODE,
    ServiceUpgradeDecision,
    _confirm_migration,
    _describe_service_upgrade,
    _image_hub,
    _migration_support,
    _migration_waypoint,
    _pull_and_pin_image,
    _pull_server_images,
    _refuse_unknown_image_without_migration,
    _report_if_up_to_date,
    _report_server_stopped,
    _resolve_image,
    _resolve_service_upgrade,
    _restart_choice,
    _run_service_upgrade,
    _runs_bundled_services,
    _service_upgrade_server_too_old,
    _update_from_waypoint,
    _update_image,
    _update_with_migration,
    _waypoint_support,
    update,
    update_server,
)
from deepfellow.server.utils.configure import NightshiftConfig
from deepfellow.server.utils.postgres_migration import (
    ImageSupport,
    MigrationError,
    add_postgres,
    assert_rollback_possible,
    mongo_rollback_image,
    switch_to_postgres_only,
)
from deepfellow.server.utils.service_upgrade import (
    Action,
    GroupPlan,
    ServicePlan,
    ServiceUpgradeError,
    UpgradePlan,
)

DF_SERVER_IMAGE = f"{DF_SERVER_IMAGE_HUB}:1.2.3"
SNAPSHOT_DIR = Path("/fake/snapshots")
QDRANT_UPGRADE = UpgradePlan(
    services=(
        ServicePlan(
            "qdrant",
            Action.UPGRADE,
            "qdrant/qdrant:v1.15",
            "qdrant/qdrant:v1.19.2@sha256:final",
            steps=("qdrant/qdrant:v1.16.3@sha256:step", "qdrant/qdrant:v1.19.2@sha256:final"),
        ),
    ),
    groups=(GroupPlan("qdrant", ("qdrant",), {"qdrant_data": "server_qdrant_data"}),),
)
RABBITMQ_REPIN = UpgradePlan(
    services=(
        ServicePlan("rabbitmq", Action.REPIN, "rabbitmq:4.3.6-management", "rabbitmq:4.3.6-management@sha256:digest"),
    )
)
UNFINISHED_UPGRADE = UpgradePlan(services=QDRANT_UPGRADE.services, groups=QDRANT_UPGRADE.groups, record={"groups": {}})
SERVICE_UPGRADE_KWARGS: dict[str, Any] = {
    "local_image": False,
    "skip_service_upgrade": False,
    "include_mongo": True,
    "previous_image": "",
    "snapshot_dir": SNAPSHOT_DIR,
    "migration_follows": False,
}

pytestmark = pytest.mark.usefixtures(
    "_unversioned_cli", "install_on_postgres", "record_legacy_db_backend", "add_postgres_tls_envs", "no_service_upgrade"
)


@pytest.fixture
def no_service_upgrade(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Every update test finds the bundled services up to date and no unfinished upgrade, unless it says otherwise."""
    mocked = Mock(return_value=UpgradePlan())
    monkeypatch.setattr("deepfellow.server.update.plan_service_upgrade", mocked)
    monkeypatch.setattr("deepfellow.server.update.unfinished_upgrade", Mock(return_value=None))
    return mocked


@pytest.fixture
def install_on_postgres(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Every update test runs on a PostgreSQL install, so the migration offer stays out of the way unless asked."""
    mocked = Mock(return_value="postgres")
    monkeypatch.setattr("deepfellow.server.update.get_db_backend", mocked)
    return mocked


@pytest.fixture
def record_legacy_db_backend(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Keep update tests from rewriting the install files to record the legacy backend."""
    mocked = Mock(return_value=False)
    monkeypatch.setattr("deepfellow.server.update.record_legacy_db_backend", mocked)
    return mocked


@pytest.fixture
def add_postgres_tls_envs(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Keep update tests from rewriting the install files to pass the PostgreSQL TLS settings."""
    mocked = Mock(return_value=False)
    monkeypatch.setattr("deepfellow.server.update.add_postgres_tls_envs", mocked)
    return mocked


@pytest.fixture
def server_values() -> dict:
    return {"df_server_image": "some-image"}


@pytest.fixture
def compose_data() -> dict:
    return {"services": {"server": {}}}


@pytest.fixture
def compose_data_with_pull_policy() -> dict:
    return {"services": {"server": {"pull_policy": "always"}}}


@pytest.fixture
def nightshift_config() -> NightshiftConfig:
    return NightshiftConfig(
        envs={"DF_NIGHTSHIFT_MODE": "always", "DF_RABBITMQ_URL": "mq.example:5672"}, docker_compose={}
    )


@pytest.fixture
def default_update_kwargs(directory: Path) -> dict:
    return {
        "directory": directory,
        "image": None,
        "local_image": False,
        "tag": None,
        "nightshift": None,
        "rabbitmq_url": None,
        "rabbitmq_username": "",
        "rabbitmq_password": "",
        "migrate_database": False,
        "wipe_postgres": False,
        "snapshot_dir": SNAPSHOT_DIR,
        "postgres_url": DF_POSTGRES_URL,
        "postgres_port": DF_POSTGRES_PORT,
        "postgres_database_name": DF_POSTGRES_DB,
        "postgres_username": "",
        "postgres_password": "",
        "skip_service_upgrade": False,
    }


@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_calls_check_server_directory(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False

    update(**default_update_kwargs)

    assert mock_check.call_count == 1
    assert mock_check.call_args == ((default_update_kwargs["directory"],), {})
    assert mock_assert_docker.call_count == 1


@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_pulls_both_server_and_nightshift_images(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift: Mock,
    mock_resolve_nightshift_addition: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    """nightshift reuses the exact same image (DF_SERVER_IMAGE) as the server - pull it too, so a
    subsequent restart picks up the new version for the worker as well, not just the server."""
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False

    update(**default_update_kwargs)

    assert mock_run.call_args == mock.call(
        ["docker", "compose", "pull", "server", "nightshift"], cwd=default_update_kwargs["directory"]
    )


@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=False)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_pulls_only_the_server_and_warns_when_nightshift_declined(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False

    update(**default_update_kwargs)

    assert mock_run.call_args == mock.call(
        ["docker", "compose", "pull", "server"], cwd=default_update_kwargs["directory"]
    )
    assert mock_add_nightshift_to_install.call_count == 0
    assert mock_warn_nightshift_declined.call_count == 1
    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_raises_when_tag_and_custom_image_provided(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_reconcile: Mock,
    directory: Path,
) -> None:
    with pytest.raises(typer.BadParameter):
        update(directory=directory, image="custom-image", local_image=False, tag="0.15.0")

    assert mock_assert_docker.call_count == 1


@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_local_image_and_no_pull_policy(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False

    update(**{**default_update_kwargs, "image": "local-image:dev", "local_image": True})

    assert compose_data["services"]["server"]["pull_policy"] == "never"
    assert mock_save.call_count == 1
    assert mock_save.call_args == (
        (compose_data, default_update_kwargs["directory"] / DOCKER_COMPOSE_CONFIG_FILENAME),
        {},
    )
    assert mock_assert_docker.call_count == 1


@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_local_image_and_pull_policy(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    server_values: dict,
    compose_data_with_pull_policy: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data_with_pull_policy
    mock_echo.confirm.return_value = False

    update(**{**default_update_kwargs, "image": "local-image:dev", "local_image": True})

    assert compose_data_with_pull_policy["services"]["server"]["pull_policy"] == "always"
    assert mock_save.call_count == 0
    assert mock_assert_docker.call_count == 1


@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_no_local_image_and_pull_policy(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    server_values: dict,
    compose_data_with_pull_policy: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data_with_pull_policy
    mock_echo.confirm.return_value = False

    update(**default_update_kwargs)

    assert "pull_policy" not in compose_data_with_pull_policy["services"]["server"]
    assert mock_save.call_count == 1
    assert mock_save.call_args == (
        (compose_data_with_pull_policy, default_update_kwargs["directory"] / DOCKER_COMPOSE_CONFIG_FILENAME),
        {},
    )
    assert mock_assert_docker.call_count == 1


@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_no_image_no_pull_policy(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False

    update(**default_update_kwargs)

    assert mock_save.call_count == 0
    assert mock_assert_docker.call_count == 1


@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_with_tag(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False

    update(**{**default_update_kwargs, "tag": "0.15.0"})

    assert mock_env_set.call_count == 1
    assert mock_env_set.call_args == (
        (mock.ANY, "SERVER_IMAGE", f"{DF_SERVER_IMAGE_HUB}:0.15.0"),
        {"quiet": False, "docker_note": False},
    )
    assert mock_assert_docker.call_count == 1


@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_calls_env_set_when_env_image_differs_from_provided(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_newest: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False
    mock_newest.return_value = DF_SERVER_IMAGE

    update(**default_update_kwargs)

    assert mock_env_set.call_count == 1
    assert mock_env_set.call_args == (
        (mock.ANY, "SERVER_IMAGE", DF_SERVER_IMAGE),
        {"quiet": False, "docker_note": False},
    )
    assert mock_assert_docker.call_count == 1


@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_with_custom_image_and_no_tag_uses_image_as_is(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_newest: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False

    update(**{**default_update_kwargs, "image": "custom-image"})

    assert mock_newest.call_count == 0
    assert mock_env_set.call_count == 1
    assert mock_env_set.call_args == (
        (mock.ANY, "SERVER_IMAGE", "custom-image"),
        {"quiet": False, "docker_note": False},
    )
    assert mock_assert_docker.call_count == 1


@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_does_not_call_env_set_when_image_unchanged(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_newest: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = {"df_server_image": DF_SERVER_IMAGE}
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False
    mock_newest.return_value = DF_SERVER_IMAGE

    update(**default_update_kwargs)

    assert mock_env_set.call_count == 0
    assert mock_assert_docker.call_count == 1


@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_restarts_when_confirmed(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = True

    update(**default_update_kwargs)

    assert mock_stop.call_count == 1
    assert mock_stop.call_args == ((default_update_kwargs["directory"],), {})
    assert mock_start.call_count == 1
    assert mock_start.call_args == ((default_update_kwargs["directory"],), {})
    # nightshift shares the exact same image as the server - reconciled explicitly here too,
    # rather than relying only on start_server()'s own recreate-on-image-change behavior.
    assert mock_reconcile.call_args == ((default_update_kwargs["directory"],), {})
    assert mock_assert_docker.call_count == 1


@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_does_not_restart_when_not_confirmed(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False

    update(**default_update_kwargs)

    assert mock_stop.call_count == 0
    assert mock_start.call_count == 0
    assert mock_reconcile.call_count == 0
    assert mock_assert_docker.call_count == 1


@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_resolves_nightshift_before_any_write(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    default_update_kwargs: dict,
) -> None:
    mock_has_nightshift_service.return_value = False
    mock_resolve_nightshift_addition.side_effect = typer.Exit(1)

    with pytest.raises(typer.Exit):
        update(**{**default_update_kwargs, "tag": "0.15.0"})

    assert mock_load.call_count == 0
    assert mock_save.call_count == 0
    assert mock_env_set.call_count == 0
    assert mock_run.call_count == 0
    assert mock_add_nightshift_to_install.call_count == 0


@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_passes_nightshift_options_to_resolve(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None

    update(
        **{
            **default_update_kwargs,
            "tag": "0.15.0",
            "nightshift": True,
            "rabbitmq_url": "mq.example:5672",
            "rabbitmq_username": "df",
            "rabbitmq_password": "secret",
        }
    )

    assert mock_resolve_nightshift_addition.call_count == 1
    assert mock_resolve_nightshift_addition.call_args == mock.call(
        default_update_kwargs["directory"], True, "mq.example:5672", "df", "secret"
    )


@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_adds_nightshift_before_pulling_both_images(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    server_values: dict,
    compose_data: dict,
    nightshift_config: NightshiftConfig,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = True
    mock_has_nightshift_service.return_value = False
    mock_resolve_nightshift_addition.return_value = nightshift_config
    _mock_manager = Mock()
    _mock_manager.attach_mock(mock_add_nightshift_to_install, "add_nightshift_to_install")
    _mock_manager.attach_mock(mock_run, "run")

    update(**{**default_update_kwargs, "tag": "0.15.0"})

    directory = default_update_kwargs["directory"]
    assert _mock_manager.mock_calls == [
        mock.call.run(["docker", "pull", f"{DF_SERVER_IMAGE_HUB}:0.15.0"], cwd=directory),
        mock.call.add_nightshift_to_install(directory, nightshift_config),
        mock.call.run(["docker", "compose", "pull", "server", "nightshift"], cwd=directory),
    ]
    assert mock_warn_nightshift_declined.call_count == 0


@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=False)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_pulls_local_rabbitmq_before_stopping_server(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = True
    mock_resolve_nightshift_addition.return_value = NightshiftConfig(
        envs={"DF_NIGHTSHIFT_MODE": "always"}, docker_compose=DOCKER_COMPOSE_RABBITMQ
    )
    _mock_manager = Mock()
    _mock_manager.attach_mock(mock_run, "run")
    _mock_manager.attach_mock(mock_stop, "stop_server")

    update(**{**default_update_kwargs, "tag": "0.15.0"})

    directory = default_update_kwargs["directory"]
    assert _mock_manager.mock_calls[:3] == [
        mock.call.run(["docker", "pull", f"{DF_SERVER_IMAGE_HUB}:0.15.0"], cwd=directory),
        mock.call.run(["docker", "compose", "pull", "server", "nightshift", "rabbitmq"], cwd=directory),
        mock.call.stop_server(directory),
    ]


@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_warns_when_added_nightshift_not_restarted(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    server_values: dict,
    compose_data: dict,
    nightshift_config: NightshiftConfig,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False
    mock_has_nightshift_service.return_value = False
    mock_resolve_nightshift_addition.return_value = nightshift_config

    update(**{**default_update_kwargs, "tag": "0.15.0"})

    assert mock_stop.call_count == 0
    assert mock_echo.warning.call_count == 1
    assert "deepfellow server start" in mock_echo.warning.call_args.args[0]


@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_no_warning_when_restart_declined_without_changes(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None

    update(**{**default_update_kwargs, "tag": "0.15.0"})

    assert mock_echo.warning.call_count == 0
    assert mock_warn_nightshift_declined.call_count == 0


@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_local_image_sets_nightshift_pull_policy(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    server_values: dict,
    default_update_kwargs: dict,
) -> None:
    compose = {"services": {"server": {}, "nightshift": {}, "rabbitmq": {}}}
    mock_read.return_value = server_values
    mock_load.return_value = compose
    mock_echo.confirm.return_value = False
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None

    update(**{**default_update_kwargs, "tag": "0.15.0", "local_image": True})

    assert compose["services"]["server"]["pull_policy"] == "never"
    assert compose["services"]["nightshift"]["pull_policy"] == "never"
    assert "pull_policy" not in compose["services"]["rabbitmq"]
    assert mock_save.call_count == 1


@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_skips_pull_when_already_up_to_date(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    mock_newest: Mock,
    mock_running_image: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_newest.return_value = newest
    mock_running_image.return_value = newest

    update(**default_update_kwargs)

    assert mock_running_image.call_args == mock.call("server", default_update_kwargs["directory"])
    assert mock_run.call_count == 0
    assert mock_env_set.call_count == 0
    assert mock_echo.confirm.call_count == 0
    assert mock_echo.success.call_args == mock.call("DeepFellow Server is already up to date (v1.2.4).")
    assert mock_warn_nightshift_declined.call_count == 0


@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_already_up_to_date_records_backend(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    mock_newest: Mock,
    mock_running_image: Mock,
    record_legacy_db_backend: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_newest.return_value = newest
    mock_running_image.return_value = newest

    update(**default_update_kwargs)

    directory = default_update_kwargs["directory"]
    assert mock_run.call_count == 0
    assert record_legacy_db_backend.call_count == 1
    assert record_legacy_db_backend.call_args == mock.call(directory)


@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_with_same_tag_as_current_still_pulls(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    mock_newest: Mock,
    mock_running_image: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    current = f"{DF_SERVER_IMAGE_HUB}:0.15.0"
    mock_read.return_value = {"df_server_image": current}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_running_image.return_value = current

    update(**{**default_update_kwargs, "tag": "0.15.0"})

    assert mock_newest.call_count == 0
    assert mock.call(["docker", "pull", current], cwd=default_update_kwargs["directory"]) in mock_run.call_args_list


@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_skip_warns_when_install_has_no_nightshift(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    mock_newest: Mock,
    mock_running_image: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_has_nightshift_service.return_value = False
    mock_newest.return_value = newest
    mock_running_image.return_value = newest

    update(**default_update_kwargs)

    assert mock_run.call_count == 0
    assert mock_warn_nightshift_declined.call_count == 1


@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_pulls_before_writing_env_when_newer_version_available(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    mock_newest: Mock,
    mock_running_image: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": f"{DF_SERVER_IMAGE_HUB}:v1.2.3"}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_echo.confirm.return_value = False
    mock_newest.return_value = newest
    _mock_manager = Mock()
    _mock_manager.attach_mock(mock_run, "run")
    _mock_manager.attach_mock(mock_env_set, "env_set")

    update(**default_update_kwargs)

    directory = default_update_kwargs["directory"]
    assert _mock_manager.mock_calls[:2] == [
        mock.call.run(["docker", "pull", newest], cwd=directory),
        mock.call.env_set(directory / ".env", "SERVER_IMAGE", newest, quiet=False, docker_note=False),
    ]


@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_does_not_write_env_when_pull_fails(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    mock_newest: Mock,
    mock_running_image: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": f"{DF_SERVER_IMAGE_HUB}:v1.2.3"}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_newest.return_value = newest
    mock_run.side_effect = typer.Exit(1)

    with pytest.raises(typer.Exit):
        update(**default_update_kwargs)

    assert mock_env_set.call_count == 0
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_offers_restart_when_env_current_but_container_runs_old_image(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    mock_newest: Mock,
    mock_running_image: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_echo.confirm.return_value = True
    mock_newest.return_value = newest
    mock_running_image.return_value = f"{DF_SERVER_IMAGE_HUB}:v1.2.3"

    update(**default_update_kwargs)

    assert mock_run.call_args_list[0] == mock.call(["docker", "pull", newest], cwd=default_update_kwargs["directory"])
    assert mock_env_set.call_count == 0
    assert mock_echo.confirm.call_count == 1
    assert mock_stop.call_count == 1
    assert mock_start.call_count == 1


@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_offers_restart_when_env_current_but_container_not_running(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    mock_newest: Mock,
    mock_running_image: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_echo.confirm.return_value = False
    mock_newest.return_value = newest
    mock_running_image.return_value = None

    update(**default_update_kwargs)

    assert mock_run.call_count == 2
    assert mock_echo.confirm.call_count == 1


@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_does_not_skip_when_adding_nightshift(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    mock_newest: Mock,
    mock_running_image: Mock,
    compose_data: dict,
    nightshift_config: NightshiftConfig,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_echo.confirm.return_value = False
    mock_has_nightshift_service.return_value = False
    mock_resolve_nightshift_addition.return_value = nightshift_config
    mock_newest.return_value = newest
    mock_running_image.return_value = newest

    update(**default_update_kwargs)

    assert mock_add_nightshift_to_install.call_args == mock.call(default_update_kwargs["directory"], nightshift_config)
    assert mock_echo.confirm.call_count == 1


@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_local_image_does_not_pull_image_directly(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_add_nightshift_to_install: Mock,
    mock_warn_nightshift_declined: Mock,
    mock_newest: Mock,
    mock_running_image: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = {"df_server_image": "local-image"}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_echo.confirm.return_value = False

    update(**{**default_update_kwargs, "image": "local-image:dev", "local_image": True})

    assert mock_newest.call_count == 0
    assert mock_running_image.call_count == 0
    assert mock_run.call_args_list == [
        mock.call(["docker", "compose", "pull", "server", "nightshift"], cwd=default_update_kwargs["directory"])
    ]


@pytest.mark.parametrize(
    ("ports_restricted", "expected_warnings"),
    [
        (True, 1),
        (False, 0),
    ],
)
@mock.patch("deepfellow.server.update.migrate_port_bindings")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_warns_port_restriction_needs_restart_when_restart_declined(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    mock_migrate_port_bindings: Mock,
    ports_restricted: bool,
    expected_warnings: int,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False
    mock_migrate_port_bindings.return_value = ports_restricted

    update(**{**default_update_kwargs, "tag": "0.15.0"})

    assert mock_migrate_port_bindings.call_count == 1
    assert mock_migrate_port_bindings.call_args == mock.call(default_update_kwargs["directory"])
    assert mock_stop.call_count == 0
    assert mock_echo.warning.call_count == expected_warnings
    if expected_warnings:
        assert "all network interfaces" in mock_echo.warning.call_args.args[0]


@mock.patch("deepfellow.server.update.migrate_port_bindings")
@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_does_not_skip_when_ports_restricted(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    mock_newest: Mock,
    mock_running_image: Mock,
    mock_migrate_port_bindings: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False
    mock_newest.return_value = newest
    mock_running_image.return_value = newest
    mock_migrate_port_bindings.return_value = True

    update(**default_update_kwargs)

    assert mock_echo.confirm.call_count == 1
    assert mock_echo.warning.call_count == 1
    assert "all network interfaces" in mock_echo.warning.call_args.args[0]


@pytest.mark.parametrize(
    ("postgres_tls_pending", "expected_warnings"),
    [
        (True, 1),
        (False, 0),
    ],
)
@mock.patch("deepfellow.server.update.migrate_port_bindings", return_value=False)
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_warns_only_when_postgres_tls_pending(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    mock_migrate_port_bindings: Mock,
    add_postgres_tls_envs: Mock,
    postgres_tls_pending: bool,
    expected_warnings: int,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False
    add_postgres_tls_envs.return_value = postgres_tls_pending

    update(**{**default_update_kwargs, "tag": "0.15.0"})

    assert add_postgres_tls_envs.call_count == 1
    assert add_postgres_tls_envs.call_args == mock.call(default_update_kwargs["directory"])
    assert mock_stop.call_count == 0
    assert mock_echo.warning.call_count == expected_warnings
    if expected_warnings:
        assert "PostgreSQL TLS settings" in mock_echo.warning.call_args.args[0]


@mock.patch("deepfellow.server.update.migrate_port_bindings", return_value=False)
@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_does_not_skip_when_postgres_tls_pending(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_save: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop: Mock,
    mock_start: Mock,
    mock_reconcile: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    mock_newest: Mock,
    mock_running_image: Mock,
    mock_migrate_port_bindings: Mock,
    add_postgres_tls_envs: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = True
    mock_newest.return_value = newest
    mock_running_image.return_value = newest
    add_postgres_tls_envs.return_value = True

    update(**default_update_kwargs)

    assert mock_echo.confirm.call_count == 1
    assert mock_stop.call_count == 1
    assert mock_start.call_count == 1


@mock.patch("deepfellow.common.version.cli_version", return_value="1.2.0")
def test_resolve_image_exits_when_tag_is_newer_than_cli(mock_cli_version: Mock) -> None:
    with pytest.raises(typer.Exit):
        _resolve_image("custom-image", "2.0.0")


@mock.patch("deepfellow.common.version.cli_version", return_value="1.2.0")
def test_resolve_image_returns_hub_image_when_tag_fits_cli(mock_cli_version: Mock) -> None:
    result: str = _resolve_image("custom-image", "1.2.9")

    assert result == f"{DF_SERVER_IMAGE_HUB}:1.2.9"


@mock.patch("deepfellow.server.update.get_newest_image_tag")
def test_resolve_image_exits_when_installed_is_newer_than_newest_compatible(mock_get_newest_image_tag: Mock) -> None:
    mock_get_newest_image_tag.return_value = f"{DF_SERVER_IMAGE_HUB}:1.2.0"

    with pytest.raises(typer.Exit):
        _resolve_image(None, None, f"{DF_SERVER_IMAGE_HUB}:1.3.0")


@mock.patch("deepfellow.server.update.get_newest_image_tag")
def test_resolve_image_allows_explicit_older_tag_as_downgrade(mock_get_newest_image_tag: Mock) -> None:
    result: str = _resolve_image(None, "1.1.0", f"{DF_SERVER_IMAGE_HUB}:1.3.0")

    assert result == f"{DF_SERVER_IMAGE_HUB}:1.1.0"
    assert mock_get_newest_image_tag.call_count == 0


@mock.patch("deepfellow.common.version.cli_version", return_value="1.2.0")
def test_resolve_image_skips_compat_check_when_skip_version_check(mock_cli_version: Mock) -> None:
    result: str = _resolve_image("custom-image", "2.0.0", skip_version_check=True)

    assert result == f"{DF_SERVER_IMAGE_HUB}:2.0.0"


@mock.patch("deepfellow.server.update.get_newest_image_tag")
def test_resolve_image_skips_downgrade_check_when_skip_version_check(mock_get_newest_image_tag: Mock) -> None:
    mock_get_newest_image_tag.return_value = f"{DF_SERVER_IMAGE_HUB}:1.2.0"

    result: str = _resolve_image(None, None, f"{DF_SERVER_IMAGE_HUB}:1.3.0", skip_version_check=True)

    assert result == f"{DF_SERVER_IMAGE_HUB}:1.2.0"


@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
def test_resolve_image_uses_local_image_without_registry_or_checks(
    mock_get_newest_image_tag: Mock, mock_echo: Mock
) -> None:
    result: str = _resolve_image(DF_SERVER_IMAGE, None, f"{DF_SERVER_IMAGE_HUB}:1.3.0", local_image=True)

    assert result == DF_SERVER_IMAGE
    assert mock_get_newest_image_tag.call_count == 0
    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.update.get_newest_image_tag")
def test_resolve_image_uses_hub_tag_for_local_image_with_tag(mock_get_newest_image_tag: Mock) -> None:
    result: str = _resolve_image(None, "dev-build", local_image=True)

    assert result == f"{DF_SERVER_IMAGE_HUB}:dev-build"
    assert mock_get_newest_image_tag.call_count == 0


@pytest.mark.parametrize(
    "image", [pytest.param("custom/image:dev", id="non-version-tag"), pytest.param("custom/image", id="no-tag")]
)
@mock.patch("deepfellow.common.registry.echo")
@mock.patch("deepfellow.common.version.cli_version", return_value="1.2.0")
def test_resolve_image_exits_when_custom_image_version_cannot_be_checked(
    mock_cli_version: Mock, mock_echo: Mock, image: str
) -> None:
    with pytest.raises(typer.Exit):
        _resolve_image(image, None)

    assert "--skip-version-check" in mock_echo.error.call_args.args[0]


@mock.patch("deepfellow.common.registry.echo")
@mock.patch("deepfellow.common.version.cli_version", return_value="1.2.0")
def test_resolve_image_warns_when_version_check_is_skipped(mock_cli_version: Mock, mock_echo: Mock) -> None:
    _resolve_image("custom/image:dev", None, skip_version_check=True)

    assert mock_echo.warning.call_count == 1
    assert "--skip-version-check" in mock_echo.warning.call_args.args[0]


@mock.patch("deepfellow.common.version.cli_version", return_value="0.38.0")
@mock.patch("deepfellow.common.registry.echo")
@mock.patch("deepfellow.server.update.migrate_port_bindings")
@mock.patch("deepfellow.server.update._sync_pull_policy")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_refuses_incompatible_tag_before_asking_or_changing_anything(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_sync_pull_policy: Mock,
    mock_migrate_port_bindings: Mock,
    mock_registry_echo: Mock,
    mock_cli_version: Mock,
    server_values: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values

    with pytest.raises(typer.Exit):
        update(**{**default_update_kwargs, "tag": "0.39.0"})

    assert mock_resolve_nightshift_addition.call_count == 0
    assert mock_sync_pull_policy.call_count == 0
    assert mock_migrate_port_bindings.call_count == 0


@mock.patch("deepfellow.server.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.server.update.migrate_port_bindings", return_value=False)
@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_refreshes_ca_bundle_when_already_up_to_date(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_read_env_file_to_dict: Mock,
    mock_echo: Mock,
    mock_load_compose_file: Mock,
    mock_save_compose_file: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_get_newest_image_tag: Mock,
    mock_get_running_service_image: Mock,
    mock_migrate_port_bindings: Mock,
    mock_refresh_ca_trust_bundle: Mock,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    server_service = {"volumes": ["/fake/dir/trust:/trust:ro"]}
    mock_read_env_file_to_dict.return_value = {"df_server_image": newest}
    mock_load_compose_file.return_value = {"services": {"server": server_service}}
    mock_get_newest_image_tag.return_value = newest
    mock_get_running_service_image.return_value = newest

    update(**default_update_kwargs)

    assert mock_echo.success.call_args == mock.call("DeepFellow Server is already up to date (v1.2.4).")
    assert mock_refresh_ca_trust_bundle.call_count == 1
    assert mock_refresh_ca_trust_bundle.call_args == mock.call(default_update_kwargs["directory"], server_service)


@mock.patch("deepfellow.common.docker.write_ca_bundle")
@mock.patch("deepfellow.server.update.migrate_port_bindings", return_value=False)
@mock.patch("deepfellow.server.update.get_running_service_image")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.save_compose_file")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_does_not_add_trust_to_legacy_install(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_read_env_file_to_dict: Mock,
    mock_echo: Mock,
    mock_load_compose_file: Mock,
    mock_save_compose_file: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_get_newest_image_tag: Mock,
    mock_get_running_service_image: Mock,
    mock_migrate_port_bindings: Mock,
    mock_write_ca_bundle: Mock,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read_env_file_to_dict.return_value = {"df_server_image": newest}
    mock_load_compose_file.return_value = {
        "services": {"server": {"environment": ["DF_LOG_LEVEL=${DF_LOG_LEVEL}"], "volumes": []}}
    }
    mock_get_newest_image_tag.return_value = newest
    mock_get_running_service_image.return_value = newest

    update(**default_update_kwargs)

    assert mock_write_ca_bundle.call_count == 0
    assert mock_save_compose_file.call_count == 0


@mock.patch("deepfellow.server.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.server.update.migrate_port_bindings", return_value=False)
@mock.patch("deepfellow.server.update.get_newest_image_tag")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_refreshes_ca_bundle_when_pulling_newer_image(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_read_env_file_to_dict: Mock,
    mock_echo: Mock,
    mock_load_compose_file: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_has_nightshift_service: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_get_newest_image_tag: Mock,
    mock_migrate_port_bindings: Mock,
    mock_refresh_ca_trust_bundle: Mock,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    directory = default_update_kwargs["directory"]
    server_service = {"volumes": [f"{directory}/trust:/trust:ro"]}
    mock_read_env_file_to_dict.return_value = {"df_server_image": f"{DF_SERVER_IMAGE_HUB}:v1.2.3"}
    mock_load_compose_file.return_value = {"services": {"server": server_service}}
    mock_get_newest_image_tag.return_value = newest
    mock_echo.confirm.return_value = False

    update(**default_update_kwargs)

    assert mock_refresh_ca_trust_bundle.call_count == 1
    assert mock_refresh_ca_trust_bundle.call_args == mock.call(directory, server_service)
    assert mock.call(["docker", "pull", newest], cwd=directory) in mock_run.call_args_list


@pytest.mark.parametrize("image", [None, DF_SERVER_IMAGE_HUB])
@mock.patch("deepfellow.common.registry.echo")
@mock.patch("deepfellow.server.update.get_newest_image_tag")
def test_resolve_image_exits_for_local_image_without_tag(
    mock_get_newest_image_tag: Mock, mock_echo: Mock, image: str | None
) -> None:
    with pytest.raises(typer.Exit):
        _resolve_image(image, None, f"{DF_SERVER_IMAGE_HUB}:1.3.0", local_image=True)

    message = mock_echo.error.call_args.args[0]
    assert mock_get_newest_image_tag.call_count == 0
    assert message.startswith("Server: `--local-image` needs an explicit image tag")
    assert "`--image <name>:<tag>` or `--tag <tag>`" in message


@mock.patch("deepfellow.server.update.get_newest_image_tag")
def test_resolve_image_pins_newest_release_when_installed_image_is_latest(mock_get_newest_image_tag: Mock) -> None:
    mock_get_newest_image_tag.return_value = f"{DF_SERVER_IMAGE_HUB}:1.2.0"

    result: str = _resolve_image(None, None, f"{DF_SERVER_IMAGE_HUB}:latest")

    assert result == f"{DF_SERVER_IMAGE_HUB}:1.2.0"


@mock.patch("deepfellow.server.update.image_support")
@mock.patch("deepfellow.server.update.run")
def test_migration_support_is_none_on_postgres_install(
    mock_run: Mock, mock_image_support: Mock, directory: Path
) -> None:
    result = _migration_support(directory, DF_SERVER_IMAGE, local_image=False)

    assert result is None
    assert mock_run.call_count == 0
    assert mock_image_support.call_count == 0


@pytest.mark.parametrize("support", [ImageSupport.REQUIRED, ImageSupport.OPTIONAL, ImageSupport.NONE])
@mock.patch("deepfellow.server.update.image_support")
@mock.patch("deepfellow.server.update.run")
def test_migration_support_pulls_and_checks_image_of_mongo_install(
    mock_run: Mock,
    mock_image_support: Mock,
    support: ImageSupport,
    install_on_postgres: Mock,
    directory: Path,
) -> None:
    install_on_postgres.return_value = "mongo"
    mock_image_support.return_value = support

    result = _migration_support(directory, DF_SERVER_IMAGE, local_image=False)

    assert result is support
    assert mock_run.call_args == mock.call(["docker", "pull", DF_SERVER_IMAGE], cwd=directory)
    assert mock_image_support.call_args == mock.call(directory, DF_SERVER_IMAGE)


@mock.patch("deepfellow.server.update.image_support", return_value=ImageSupport.REQUIRED)
@mock.patch("deepfellow.server.update.run")
def test_migration_support_does_not_pull_local_image(
    mock_run: Mock, mock_image_support: Mock, install_on_postgres: Mock, directory: Path
) -> None:
    install_on_postgres.return_value = "mongo"

    result = _migration_support(directory, "deepfellow-server:dev", local_image=True)

    assert result is ImageSupport.REQUIRED
    assert mock_run.call_count == 0


@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.image_support", side_effect=MigrationError("image check failed"))
@mock.patch("deepfellow.server.update.run")
def test_migration_support_exits_when_image_cannot_be_checked(
    mock_run: Mock, mock_image_support: Mock, mock_echo: Mock, install_on_postgres: Mock, directory: Path
) -> None:
    install_on_postgres.return_value = "mongo"

    with pytest.raises(typer.Exit):
        _migration_support(directory, DF_SERVER_IMAGE, local_image=False)

    assert mock_echo.error.call_args == mock.call("image check failed")


@mock.patch("deepfellow.server.update.confirm_wipe_postgres")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.preflight", side_effect=MigrationError("Not enough free disk space: 10 bytes"))
def test_confirm_migration_refuses_when_snapshot_does_not_fit(
    mock_preflight: Mock, mock_echo: Mock, mock_confirm_wipe_postgres: Mock, directory: Path
) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        _confirm_migration(directory, "old-image", True, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

    assert exc_info.value.exit_code == 1
    assert mock_echo.error.call_args == mock.call("Not enough free disk space: 10 bytes Nothing was changed.")
    assert mock_preflight.call_args == mock.call(directory, SNAPSHOT_DIR, previous_image="old-image", update_path=())
    assert mock_echo.confirm.call_count == 0
    assert mock_confirm_wipe_postgres.call_count == 0


@mock.patch("deepfellow.server.update.confirm_wipe_postgres")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.preflight")
def test_confirm_migration_non_interactive_without_flag_exits_1_even_with_yes(
    mock_preflight: Mock, mock_echo: Mock, mock_confirm_wipe_postgres: Mock, directory: Path
) -> None:
    state.non_interactive, state.yes = True, True

    with pytest.raises(typer.Exit) as exc_info:
        _confirm_migration(directory, "old-image", False, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

    assert exc_info.value.exit_code == 1
    assert "--migrate-database" in mock_echo.error.call_args.args[0]
    assert mock_echo.confirm.call_count == 0
    assert mock_confirm_wipe_postgres.call_count == 0


@mock.patch("deepfellow.server.update.confirm_wipe_postgres")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.preflight")
def test_confirm_migration_declined_exits_0(
    mock_preflight: Mock, mock_echo: Mock, mock_confirm_wipe_postgres: Mock, directory: Path
) -> None:
    mock_echo.confirm.return_value = False

    with pytest.raises(typer.Exit) as exc_info:
        _confirm_migration(directory, "old-image", False, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

    assert exc_info.value.exit_code == 0
    assert mock_echo.confirm.call_args == mock.call(
        "Update and move the data to PostgreSQL now?", default=False, ignore_yes=True
    )
    assert mock_confirm_wipe_postgres.call_count == 0


@mock.patch("deepfellow.server.update.confirm_wipe_postgres", return_value=True)
@mock.patch("deepfellow.server.update.choose_postgres", return_value=False)
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.preflight")
def test_confirm_migration_accepted_asks_which_postgres_and_about_earlier_postgres_data(
    mock_preflight: Mock,
    mock_echo: Mock,
    mock_choose_postgres: Mock,
    mock_confirm_wipe_postgres: Mock,
    directory: Path,
) -> None:
    mock_echo.confirm.return_value = True
    options = MigrationOptions(snapshot_dir=SNAPSHOT_DIR, postgres_url="pg.example:5432")

    result = _confirm_migration(directory, "old-image", False, options)

    assert result == MigrationOptions(
        snapshot_dir=SNAPSHOT_DIR,
        postgres_url="pg.example:5432",
        local_postgres=False,
        wipe_postgres=True,
        wipe_asked=True,
    )
    assert mock_choose_postgres.call_args == mock.call(directory, "pg.example:5432")
    assert mock_confirm_wipe_postgres.call_args == mock.call(directory, False, "pg.example:5432", DF_POSTGRES_DB, False)


@mock.patch("deepfellow.server.update.confirm_wipe_postgres", return_value=False)
@mock.patch("deepfellow.server.update.choose_postgres", return_value=True)
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.preflight")
def test_confirm_migration_flag_answers_the_question(
    mock_preflight: Mock,
    mock_echo: Mock,
    mock_choose_postgres: Mock,
    mock_confirm_wipe_postgres: Mock,
    directory: Path,
) -> None:
    state.non_interactive = True

    result = _confirm_migration(directory, "old-image", True, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

    assert result == MigrationOptions(snapshot_dir=SNAPSHOT_DIR, local_postgres=True, wipe_postgres=False)
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.run_migration")
@mock.patch("deepfellow.server.update.echo")
def test_update_with_migration_runs_the_steps_on_the_new_image_and_adds_nightshift_at_the_end(
    mock_echo: Mock,
    mock_run_migration: Mock,
    mock_add_nightshift: Mock,
    mock_start_server: Mock,
    mock_reconcile: Mock,
    nightshift_config: NightshiftConfig,
    directory: Path,
) -> None:
    options = MigrationOptions(snapshot_dir=SNAPSHOT_DIR, local_postgres=False, wipe_postgres=True)

    _update_with_migration(directory, DF_SERVER_IMAGE, False, nightshift_config, options)

    assert mock_run_migration.call_args.args == (directory, options)
    kwargs = mock_run_migration.call_args.kwargs
    assert (kwargs["new_image"], kwargs["pull"]) == (DF_SERVER_IMAGE, True)
    assert mock_add_nightshift.call_count == 0
    kwargs["finish"](directory)
    assert mock_add_nightshift.call_args == mock.call(directory, nightshift_config)
    assert mock_start_server.call_args == mock.call(directory)
    assert mock_reconcile.call_args == mock.call(directory)
    assert mock_echo.success.call_args == mock.call("DeepFellow Server updated.")


@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.add_nightshift_to_install")
@mock.patch("deepfellow.server.update.run_migration")
@mock.patch("deepfellow.server.update.echo")
def test_update_with_migration_pulls_no_local_image_and_adds_nightshift_only_when_asked(
    mock_echo: Mock,
    mock_run_migration: Mock,
    mock_add_nightshift: Mock,
    mock_start_server: Mock,
    mock_reconcile: Mock,
    directory: Path,
) -> None:
    _update_with_migration(directory, "deepfellow-server:dev", True, None, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

    assert mock_run_migration.call_args.kwargs["pull"] is False
    mock_run_migration.call_args.kwargs["finish"](directory)
    assert mock_add_nightshift.call_count == 0
    assert mock_start_server.call_count == 1


@mock.patch("deepfellow.common.system.subprocess.run")
@mock.patch("deepfellow.server.update.run_migration")
@mock.patch("deepfellow.server.update.echo")
def test_update_with_migration_moves_data_of_mongo_with_root_account_without_switching_accounts(
    mock_echo: Mock, mock_run_migration: Mock, mock_subprocess_run: Mock, tmp_path: Path
) -> None:
    # Arrange: a local MongoDB from before cli#283, whose root account is the server's.
    directory = tmp_path
    compose = {
        "services": {
            "mongo": {
                "image": "mongo:8",
                "environment": [
                    "MONGO_INITDB_ROOT_USERNAME=${DF_MONGO_USER}",
                    "MONGO_INITDB_ROOT_PASSWORD=${DF_MONGO_PASSWORD}",
                ],
            },
            "server": {"image": "${DF_SERVER_IMAGE}"},
        }
    }
    save_compose_file(compose, directory / DOCKER_COMPOSE_CONFIG_FILENAME, quiet=True)
    save_env_file(directory / ".env", {"DF_MONGO_USER": "root", "DF_MONGO_PASSWORD": "secret"}, quiet=True)
    compose_before = (directory / DOCKER_COMPOSE_CONFIG_FILENAME).read_text()

    # Act
    _update_with_migration(directory, DF_SERVER_IMAGE, False, None, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

    # Assert
    assert mock_run_migration.call_count == 1
    assert mock_subprocess_run.call_count == 0
    assert (directory / DOCKER_COMPOSE_CONFIG_FILENAME).read_text() == compose_before
    assert read_env_file(directory / ".env") == {"DF_MONGO_USER": "root", "DF_MONGO_PASSWORD": "secret"}


@pytest.mark.parametrize("had_nightshift", [True, False])
@mock.patch("deepfellow.server.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.server.update.migrate_port_bindings", return_value=False)
@mock.patch("deepfellow.server.update._update_with_migration")
@mock.patch("deepfellow.server.update._confirm_migration")
@mock.patch("deepfellow.server.update.pre_migration_image", return_value="pre-migration-image")
@mock.patch("deepfellow.server.update._migration_support", return_value=ImageSupport.REQUIRED)
@mock.patch("deepfellow.server.update.has_nightshift_service")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_of_mongo_install_to_postgres_only_image_migrates(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_echo: Mock,
    mock_load: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_warn_nightshift_declined: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    mock_migration_support: Mock,
    mock_pre_migration_image: Mock,
    mock_confirm_migration: Mock,
    mock_update_with_migration: Mock,
    mock_migrate_port_bindings: Mock,
    mock_refresh_ca_trust_bundle: Mock,
    had_nightshift: bool,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = had_nightshift
    confirmed = MigrationOptions(snapshot_dir=SNAPSHOT_DIR, local_postgres=False, wipe_postgres=True)
    mock_confirm_migration.return_value = confirmed

    update(
        **{
            **default_update_kwargs,
            "tag": "2.0.0",
            "migrate_database": True,
            "allow_drift": True,
            "skip_unmappable": True,
            "snapshot_dir": Path("~/snapshots"),
            "postgres_url": "pg.example:5432",
            "postgres_database_name": "pg-db",
            "postgres_username": "pg-user",
            "postgres_password": "pg-password",
        }
    )

    image = f"{DF_SERVER_IMAGE_HUB}:2.0.0"
    directory = default_update_kwargs["directory"]
    asked = MigrationOptions(
        allow_drift=True,
        skip_unmappable=True,
        snapshot_dir=Path.home() / "snapshots",
        postgres_url="pg.example:5432",
        postgres_database_name="pg-db",
        postgres_username="pg-user",
        postgres_password="pg-password",
    )
    assert mock_migration_support.call_args == mock.call(directory, image, False)
    assert mock_pre_migration_image.call_args == mock.call(directory)
    assert mock_confirm_migration.call_args == mock.call(directory, "pre-migration-image", True, asked, ())
    assert mock_update_with_migration.call_args == mock.call(
        directory, image, False, None, confirmed, services_changed=False, server_was_running=False
    )
    assert mock_env_set.call_count == 0
    assert mock_run.call_count == 0
    assert mock_warn_nightshift_declined.call_count == (0 if had_nightshift else 1)
    warnings = [call.args[0] for call in mock_echo.warning.call_args_list]
    assert not any("--migrate-database is ignored" in warning for warning in warnings)


@mock.patch("deepfellow.server.update.migrate_port_bindings")
@mock.patch("deepfellow.server.update.resolve_nightshift_addition")
@mock.patch("deepfellow.server.update._confirm_migration", side_effect=typer.Exit(0))
@mock.patch("deepfellow.server.update.pre_migration_image", return_value="some-image")
@mock.patch("deepfellow.server.update._migration_support", return_value=ImageSupport.REQUIRED)
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_declined_migration_changes_nothing(
    mock_check: Mock,
    mock_assert_docker: Mock,
    mock_read: Mock,
    mock_migration_support: Mock,
    mock_pre_migration_image: Mock,
    mock_confirm_migration: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_migrate_port_bindings: Mock,
    record_legacy_db_backend: Mock,
    server_values: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values

    with pytest.raises(typer.Exit):
        update(**{**default_update_kwargs, "tag": "2.0.0"})

    assert mock_resolve_nightshift_addition.call_count == 0
    assert mock_migrate_port_bindings.call_count == 0
    assert record_legacy_db_backend.call_count == 0


@mock.patch("deepfellow.common.disk.shutil.disk_usage", return_value=Mock(free=100))
@mock.patch("deepfellow.server.database.migrate.mongo_data_size", return_value=1000)
@mock.patch("deepfellow.server.database.migrate.echo")
@mock.patch("deepfellow.server.update.confirm_wipe_postgres")
@mock.patch("deepfellow.server.update.echo")
def test_confirm_migration_not_enough_space_error_names_the_given_snapshot_dir(
    mock_echo: Mock,
    mock_confirm_wipe_postgres: Mock,
    mock_migrate_echo: Mock,
    mock_data_size: Mock,
    mock_disk_usage: Mock,
    directory: Path,
    tmp_path: Path,
) -> None:
    snapshot_dir = tmp_path / "big-disk"

    with pytest.raises(typer.Exit):
        _confirm_migration(directory, "old-image", True, MigrationOptions(snapshot_dir=snapshot_dir))

    error = mock_echo.error.call_args.args[0]
    assert f"Not enough free disk space in {snapshot_dir.as_posix()}" in error
    assert "1900 bytes" in error
    assert "choose another --snapshot-dir" in error
    assert mock_confirm_wipe_postgres.call_count == 0


@mock.patch("deepfellow.server.update.update_server")
def test_update_command_delegates_every_option_to_update_server(mock_update_server: Mock, directory: Path) -> None:
    update(
        directory=directory,
        image=None,
        local_image=True,
        tag="2.0.0",
        skip_version_check=True,
        nightshift=False,
        rabbitmq_url="mq:5672",
        rabbitmq_username="mq-user",
        rabbitmq_password="mq-pass",
        migrate_database=True,
        wipe_postgres=True,
        allow_drift=True,
        skip_unmappable=True,
        snapshot_dir=SNAPSHOT_DIR,
        postgres_url="pg.example:5432",
        postgres_port=5433,
        postgres_database_name="pg-db",
        postgres_username="pg-user",
        postgres_password="pg-password",
        skip_service_upgrade=True,
    )

    assert mock_update_server.call_args == mock.call(
        directory,
        image=None,
        local_image=True,
        tag="2.0.0",
        skip_version_check=True,
        nightshift=False,
        rabbitmq_url="mq:5672",
        rabbitmq_username="mq-user",
        rabbitmq_password="mq-pass",
        migrate_database=True,
        wipe_postgres=True,
        allow_drift=True,
        skip_unmappable=True,
        snapshot_dir=SNAPSHOT_DIR,
        postgres_url="pg.example:5432",
        postgres_port=5433,
        postgres_database_name="pg-db",
        postgres_username="pg-user",
        postgres_password="pg-password",
        skip_service_upgrade=True,
    )


@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.echo")
def test_update_image_restarts_without_asking_when_told_to(
    mock_echo: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_stop_server: Mock,
    mock_start_server: Mock,
    mock_reconcile_nightshift_running_state: Mock,
    mock_warn_nightshift_declined: Mock,
    directory: Path,
):
    _update_image(directory, DF_SERVER_IMAGE, "old-image", False, None, True, False, restart=True)

    assert mock_echo.confirm.call_count == 0
    assert mock_stop_server.call_args == mock.call(directory)
    assert mock_start_server.call_args == mock.call(directory)


@pytest.mark.parametrize("migrate_database", [False, True])
@pytest.mark.parametrize("support", [ImageSupport.NONE, ImageSupport.OPTIONAL, None])
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.server.update.migrate_port_bindings", return_value=False)
@mock.patch("deepfellow.server.update._update_image")
@mock.patch("deepfellow.server.update._update_with_migration")
@mock.patch("deepfellow.server.update._confirm_migration")
@mock.patch("deepfellow.server.update.pre_migration_image", return_value="pre-migration-image")
@mock.patch("deepfellow.server.update._migration_support")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update._resolve_image", return_value=DF_SERVER_IMAGE)
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_to_image_that_does_not_move_the_data_warns_only_mongo_install_about_ignored_flag(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_read_env_file_to_dict: Mock,
    mock_load_compose_file: Mock,
    mock_resolve_image: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    mock_migration_support: Mock,
    mock_pre_migration_image: Mock,
    mock_confirm_migration: Mock,
    mock_update_with_migration: Mock,
    mock_update_image: Mock,
    mock_migrate_port_bindings: Mock,
    mock_refresh_ca_trust_bundle: Mock,
    mock_echo: Mock,
    support: ImageSupport | None,
    migrate_database: bool,
    server_values: dict[str, str],
    compose_data: dict[str, dict[str, dict[str, str]]],
    default_update_kwargs: dict[str, Any],
):
    mock_read_env_file_to_dict.return_value = server_values
    mock_load_compose_file.return_value = compose_data
    mock_migration_support.return_value = support

    update(**{**default_update_kwargs, "tag": "1.2.3", "migrate_database": migrate_database})

    warnings = [call.args[0] for call in mock_echo.warning.call_args_list]
    # `None`: the install already runs on PostgreSQL, so there is nothing to move and no warning.
    expected_warning = migrate_database and support is not None
    assert any("--migrate-database is ignored" in warning for warning in warnings) is expected_warning

    assert mock_confirm_migration.call_count == 0
    assert mock_update_with_migration.call_count == 0
    assert mock_update_image.call_count == 1
    # `None`: asks before restarting.
    assert mock_update_image.call_args.args[7] is None


# --- going through the migration waypoint (0.43) ---

WAYPOINT_IMAGE = f"{DF_SERVER_IMAGE_HUB}:v0.43.0"
TARGET_IMAGE = f"{DF_SERVER_IMAGE_HUB}:v0.44.0"
MONGO_IMAGE_041 = f"{DF_SERVER_IMAGE_HUB}:v0.41.0"


def test_migration_waypoint_is_fixed_043_tag_for_mongo_install_and_newer_target(
    install_on_postgres: Mock, directory: Path
) -> None:
    # Arrange
    install_on_postgres.return_value = "mongo"

    # Act
    result = _migration_waypoint(directory, TARGET_IMAGE, local_image=False)

    # Assert
    assert result == WAYPOINT_IMAGE
    assert install_on_postgres.call_args == mock.call(directory)


def test_migration_waypoint_comes_from_mirror_of_target(install_on_postgres: Mock, directory: Path) -> None:
    # Arrange
    install_on_postgres.return_value = "mongo"

    # Act
    result = _migration_waypoint(directory, "mirror.example.com:5000/df/deepfellow-server:v0.44.0", local_image=False)

    # Assert
    assert result == "mirror.example.com:5000/df/deepfellow-server:v0.43.0"


@pytest.mark.parametrize(
    ("image", "expected"),
    [
        (f"{DF_SERVER_IMAGE_HUB}:v0.44.0", DF_SERVER_IMAGE_HUB),
        ("mirror.example.com:5000/df/deepfellow-server:v0.44.0", "mirror.example.com:5000/df/deepfellow-server"),
        ("mirror.example.com:5000/df/deepfellow-server", "mirror.example.com:5000/df/deepfellow-server"),
        (f"{DF_SERVER_IMAGE_HUB}:v0.44.0@sha256:abc", DF_SERVER_IMAGE_HUB),
    ],
)
def test_image_hub_strips_tag_and_digest(image: str, expected: str) -> None:
    # Act
    result = _image_hub(image)

    # Assert
    assert result == expected


def test_migration_waypoint_is_none_on_postgres_install(directory: Path) -> None:
    # Act
    result = _migration_waypoint(directory, TARGET_IMAGE, local_image=False)

    # Assert
    assert result is None


@pytest.mark.parametrize(
    "image",
    [
        pytest.param(f"{DF_SERVER_IMAGE_HUB}:v0.43.1", id="waypoint-itself"),
        pytest.param(f"{DF_SERVER_IMAGE_HUB}:v0.42.0", id="older"),
        pytest.param(f"{DF_SERVER_IMAGE_HUB}:latest", id="no-version"),
        pytest.param(f"{DF_SERVER_IMAGE_HUB}:v0.44.0@sha256:abc", id="digest"),
    ],
)
def test_migration_waypoint_is_none_for_target_not_known_newer_than_043(
    install_on_postgres: Mock, directory: Path, image: str
) -> None:
    # Arrange
    install_on_postgres.return_value = "mongo"

    # Act
    result = _migration_waypoint(directory, image, local_image=False)

    # Assert
    assert result is None


@pytest.mark.parametrize("image", ["deepfellow-server:v0.44.0", "deepfellow-server:v1.0.0"])
@mock.patch("deepfellow.server.update.echo")
def test_migration_waypoint_refuses_local_image_newer_than_043_on_mongo_install(
    mock_echo: Mock, install_on_postgres: Mock, directory: Path, image: str
) -> None:
    # Arrange
    install_on_postgres.return_value = "mongo"

    # Act
    with pytest.raises(typer.Exit) as exc_info:
        _migration_waypoint(directory, image, local_image=True)

    # Assert
    assert exc_info.value.exit_code == 1
    message = mock_echo.error.call_args.args[0]
    assert "without `--local-image` first" in message
    assert "Nothing was changed." in message


@pytest.mark.parametrize("image", ["deepfellow-server:v0.43.0", "deepfellow-server:v0.42.1", "deepfellow-server:dev"])
def test_migration_waypoint_leaves_local_image_up_to_043_or_unknown_to_image_check(
    install_on_postgres: Mock, directory: Path, image: str
) -> None:
    # Arrange
    install_on_postgres.return_value = "mongo"

    # Act
    result = _migration_waypoint(directory, image, local_image=True)

    # Assert
    assert result is None


@mock.patch("deepfellow.server.update._migration_support", return_value=ImageSupport.REQUIRED)
@mock.patch("deepfellow.server.update.run")
def test_waypoint_support_pulls_target_and_checks_waypoint(
    mock_run: Mock, mock_migration_support: Mock, directory: Path
) -> None:
    # Act
    result = _waypoint_support(directory, WAYPOINT_IMAGE, TARGET_IMAGE)

    # Assert
    assert result is ImageSupport.REQUIRED
    assert mock_run.call_args_list == [
        mock.call(["docker", "pull", WAYPOINT_IMAGE], cwd=directory, raises=DockerError),
        mock.call(["docker", "pull", TARGET_IMAGE], cwd=directory),
    ]
    assert mock_migration_support.call_args == mock.call(directory, WAYPOINT_IMAGE, local_image=False)


@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update._migration_support")
@mock.patch("deepfellow.server.update.run", side_effect=DockerError("manifest unknown"))
def test_waypoint_support_exits_when_waypoint_cannot_be_pulled(
    mock_run: Mock, mock_migration_support: Mock, mock_echo: Mock, directory: Path
) -> None:
    # Act
    with pytest.raises(typer.Exit) as exc_info:
        _waypoint_support(directory, WAYPOINT_IMAGE, TARGET_IMAGE)

    # Assert
    assert exc_info.value.exit_code == 1
    assert mock_run.call_count == 1
    assert mock_migration_support.call_count == 0
    message = mock_echo.error.call_args.args[0]
    assert f"Unable to pull {WAYPOINT_IMAGE}" in message
    assert "must have the v0.43.0 tag" in message
    assert "Nothing was changed." in message


@pytest.mark.parametrize("support", [ImageSupport.OPTIONAL, ImageSupport.NONE])
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update._migration_support")
@mock.patch("deepfellow.server.update.run")
def test_waypoint_support_exits_when_waypoint_cannot_move_the_data(
    mock_run: Mock, mock_migration_support: Mock, mock_echo: Mock, directory: Path, support: ImageSupport
) -> None:
    # Arrange
    mock_migration_support.return_value = support

    # Act
    with pytest.raises(typer.Exit) as exc_info:
        _waypoint_support(directory, WAYPOINT_IMAGE, TARGET_IMAGE)

    # Assert
    assert exc_info.value.exit_code == 1
    assert "Nothing was changed." in mock_echo.error.call_args.args[0]


@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update._update_image")
def test_update_from_waypoint_updates_to_target_restarting_without_asking(
    mock_update_image: Mock, mock_has_nightshift: Mock, directory: Path
) -> None:
    # Act
    _update_from_waypoint(directory, WAYPOINT_IMAGE, TARGET_IMAGE)

    # Assert
    assert mock_update_image.call_args == mock.call(
        directory,
        TARGET_IMAGE,
        WAYPOINT_IMAGE,
        local_image=False,
        nightshift_config=None,
        had_nightshift=True,
        ports_restricted=False,
        restart=True,
    )


UNFINISHED_MESSAGE = (
    "The data is on PostgreSQL now, but the update from 0.43.0 to 0.44.0 didn't finish, and DeepFellow Server may be "
    "stopped. Fix the cause and run `deepfellow server update --tag v0.44.0` again: it does only the remaining update."
)


@pytest.mark.parametrize(
    "failure",
    [
        typer.Exit(1),
        DockerError("no space left"),
        OSError("disk full"),
        subprocess.CalledProcessError(1, ["docker", "pull"]),
        KeyError("services"),
    ],
)
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=False)
@mock.patch("deepfellow.server.update._update_image")
def test_update_from_waypoint_failure_says_to_run_update_again(
    mock_update_image: Mock, mock_has_nightshift: Mock, mock_echo: Mock, directory: Path, failure: Exception
) -> None:
    # Arrange
    mock_update_image.side_effect = failure

    # Act
    with pytest.raises(typer.Exit) as exc_info:
        _update_from_waypoint(directory, WAYPOINT_IMAGE, TARGET_IMAGE)

    # Assert
    assert exc_info.value.exit_code == 1
    assert mock_echo.error.call_args_list == [mock.call(UNFINISHED_MESSAGE)]


@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=False)
@mock.patch("deepfellow.server.update._update_image", side_effect=typer.Exit(1))
def test_update_from_waypoint_failure_names_mirror_image_whole(
    mock_update_image: Mock, mock_has_nightshift: Mock, mock_echo: Mock, directory: Path
) -> None:
    # Arrange
    mirror_image = "mirror.example.com/df/deepfellow-server:v0.44.0"

    # Act
    with pytest.raises(typer.Exit):
        _update_from_waypoint(directory, WAYPOINT_IMAGE, mirror_image)

    # Assert
    assert f"`deepfellow server update --image {mirror_image}` again" in mock_echo.error.call_args.args[0]


@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=False)
@mock.patch("deepfellow.server.update._update_image", side_effect=DockerError("no space left"))
def test_update_from_waypoint_failure_in_debug_reraises_original_error(
    mock_update_image: Mock, mock_has_nightshift: Mock, mock_echo: Mock, directory: Path
) -> None:
    # Arrange
    state.debug = True

    # Act
    with pytest.raises(DockerError):
        _update_from_waypoint(directory, WAYPOINT_IMAGE, TARGET_IMAGE)

    # Assert
    assert mock_echo.error.call_args_list == [mock.call(UNFINISHED_MESSAGE)]


@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=False)
@mock.patch("deepfellow.server.update._update_image", side_effect=KeyboardInterrupt)
def test_update_from_waypoint_interrupted_says_how_to_finish_and_reraises(
    mock_update_image: Mock, mock_has_nightshift: Mock, mock_echo: Mock, directory: Path
) -> None:
    # Act
    with pytest.raises(KeyboardInterrupt):
        _update_from_waypoint(directory, WAYPOINT_IMAGE, TARGET_IMAGE)

    # Assert
    assert mock_echo.error.call_args_list == [mock.call(UNFINISHED_MESSAGE)]


@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=False)
@mock.patch("deepfellow.server.update._update_image", side_effect=typer.Exit(0))
def test_update_from_waypoint_passes_successful_exit_through(
    mock_update_image: Mock, mock_has_nightshift: Mock, mock_echo: Mock, directory: Path
) -> None:
    # Act
    with pytest.raises(typer.Exit) as exc_info:
        _update_from_waypoint(directory, WAYPOINT_IMAGE, TARGET_IMAGE)

    # Assert
    assert exc_info.value.exit_code == 0
    assert mock_echo.error.call_count == 0


@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=False)
@mock.patch("deepfellow.server.update.run")
def test_update_from_waypoint_failed_pull_keeps_waypoint_pinned(
    mock_run: Mock, mock_has_nightshift: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    # Arrange
    directory = tmp_path
    save_env_file(directory / ".env", {"DF_SERVER_IMAGE": WAYPOINT_IMAGE}, quiet=True)
    mock_run.side_effect = typer.Exit(1)

    # Act
    with pytest.raises(typer.Exit):
        _update_from_waypoint(directory, WAYPOINT_IMAGE, TARGET_IMAGE)

    # Assert
    assert mock_run.call_args_list == [mock.call(["docker", "pull", TARGET_IMAGE], cwd=directory)]
    assert read_env_file(directory / ".env")["DF_SERVER_IMAGE"] == WAYPOINT_IMAGE
    assert mock_echo.error.call_args_list == [mock.call(UNFINISHED_MESSAGE)]


@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=False)
@mock.patch("deepfellow.server.update.run")
def test_update_from_waypoint_pins_target_restarts_and_warns_about_declined_nightshift_once(
    mock_run: Mock,
    mock_has_nightshift: Mock,
    mock_echo: Mock,
    mock_stop_server: Mock,
    mock_start_server: Mock,
    mock_reconcile: Mock,
    mock_warn_nightshift_declined: Mock,
    tmp_path: Path,
) -> None:
    # Arrange
    directory = tmp_path
    save_env_file(directory / ".env", {"DF_SERVER_IMAGE": WAYPOINT_IMAGE}, quiet=True)

    # Act
    _update_from_waypoint(directory, WAYPOINT_IMAGE, TARGET_IMAGE)

    # Assert
    assert read_env_file(directory / ".env")["DF_SERVER_IMAGE"] == TARGET_IMAGE
    assert mock_run.call_args_list == [
        mock.call(["docker", "pull", TARGET_IMAGE], cwd=directory),
        mock.call(["docker", "compose", "pull", "server"], cwd=directory),
    ]
    assert mock_echo.confirm.call_count == 0
    assert mock_stop_server.call_count == 1
    assert mock_start_server.call_count == 1
    assert mock_warn_nightshift_declined.call_count == 1


@pytest.mark.parametrize("image", [f"{DF_SERVER_IMAGE_HUB}:latest", f"{DF_SERVER_IMAGE_HUB}:v0.44.0@sha256:abc"])
@mock.patch("deepfellow.server.update.echo")
def test_refuse_unknown_image_without_migration_exits_for_image_of_unknown_version(mock_echo: Mock, image: str) -> None:
    # Act
    with pytest.raises(typer.Exit) as exc_info:
        _refuse_unknown_image_without_migration(image, ImageSupport.NONE)

    # Assert
    assert exc_info.value.exit_code == 1
    message = mock_echo.error.call_args.args[0]
    assert f"Can't tell the version of {image}" in message
    assert "Nothing was changed." in message


@pytest.mark.parametrize(
    ("image", "support"),
    [
        pytest.param(f"{DF_SERVER_IMAGE_HUB}:v0.41.0", ImageSupport.NONE, id="versioned"),
        pytest.param(f"{DF_SERVER_IMAGE_HUB}:latest", ImageSupport.REQUIRED, id="can-migrate"),
        pytest.param(f"{DF_SERVER_IMAGE_HUB}:latest", ImageSupport.OPTIONAL, id="still-on-mongo"),
        pytest.param(f"{DF_SERVER_IMAGE_HUB}:latest", None, id="postgres-install"),
    ],
)
@mock.patch("deepfellow.server.update.echo")
def test_refuse_unknown_image_without_migration_lets_other_images_through(
    mock_echo: Mock, image: str, support: ImageSupport | None
) -> None:
    # Act
    _refuse_unknown_image_without_migration(image, support)

    # Assert
    assert mock_echo.error.call_count == 0


@mock.patch("deepfellow.server.update.confirm_wipe_postgres", return_value=False)
@mock.patch("deepfellow.server.update.choose_postgres", return_value=True)
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.preflight")
def test_confirm_migration_with_update_path_shows_path_and_asks_once(
    mock_preflight: Mock,
    mock_echo: Mock,
    mock_choose_postgres: Mock,
    mock_confirm_wipe_postgres: Mock,
    directory: Path,
) -> None:
    # Arrange
    mock_echo.confirm.return_value = True
    update_path = (MONGO_IMAGE_041, WAYPOINT_IMAGE, TARGET_IMAGE)

    # Act
    _confirm_migration(directory, MONGO_IMAGE_041, False, MigrationOptions(snapshot_dir=SNAPSHOT_DIR), update_path)

    # Assert
    assert mock_preflight.call_args == mock.call(
        directory, SNAPSHOT_DIR, previous_image=MONGO_IMAGE_041, update_path=update_path
    )
    assert mock_echo.confirm.call_args_list == [
        mock.call("Update through 0.43.0 and move the data to PostgreSQL now?", default=False, ignore_yes=True)
    ]


@mock.patch("deepfellow.server.update.confirm_wipe_postgres")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.preflight")
def test_confirm_migration_with_update_path_non_interactive_without_flag_exits_1(
    mock_preflight: Mock, mock_echo: Mock, mock_confirm_wipe_postgres: Mock, directory: Path
) -> None:
    # Arrange
    state.non_interactive, state.yes = True, True
    update_path = (MONGO_IMAGE_041, WAYPOINT_IMAGE, TARGET_IMAGE)

    # Act
    with pytest.raises(typer.Exit) as exc_info:
        _confirm_migration(directory, MONGO_IMAGE_041, False, MigrationOptions(snapshot_dir=SNAPSHOT_DIR), update_path)

    # Assert
    assert exc_info.value.exit_code == 1
    assert "--migrate-database" in mock_echo.error.call_args.args[0]
    assert mock_echo.confirm.call_count == 0


@pytest.fixture
def waypoint_update_steps(monkeypatch: pytest.MonkeyPatch, install_on_postgres: Mock) -> Mock:
    """An install on MongoDB updated by CLI 0.44: every step of `update_server()` mocked, recorded in order."""
    install_on_postgres.return_value = "mongo"
    steps = Mock(unsafe=True)
    steps.migration_support.return_value = ImageSupport.REQUIRED
    steps.confirm_migration.side_effect = lambda directory, current, migrate, options, update_path=(): options
    steps.resolve_nightshift_addition.return_value = None
    steps.has_nightshift_service.return_value = True
    steps.migrate_port_bindings.return_value = False
    steps.load_compose_file.return_value = {"services": {"server": {}}}
    steps.get_newest_image_tag.return_value = TARGET_IMAGE
    steps.pre_migration_image.return_value = MONGO_IMAGE_041
    steps.resolve_service_upgrade.return_value = ServiceUpgradeDecision()
    steps.run_service_upgrade.return_value = (False, False)
    for name in (
        "check_server_directory",
        "assert_docker",
        "run",
        "_migration_support",
        "_confirm_migration",
        "_update_with_migration",
        "_update_from_waypoint",
        "_update_image",
        "resolve_nightshift_addition",
        "has_nightshift_service",
        "migrate_port_bindings",
        "load_compose_file",
        "refresh_ca_trust_bundle",
        "get_newest_image_tag",
        "pre_migration_image",
        "warn_nightshift_declined",
        "_resolve_service_upgrade",
        "_run_service_upgrade",
    ):
        monkeypatch.setattr(f"deepfellow.server.update.{name}", getattr(steps, name.lstrip("_")))
    monkeypatch.setattr("deepfellow.common.version.cli_version", lambda: "0.44.0")
    return steps


@mock.patch("deepfellow.server.update.read_env_file_to_dict", return_value={"df_server_image": MONGO_IMAGE_041})
def test_update_server_through_043_upgrades_bundled_services_before_moving_the_data(
    mock_read: Mock, waypoint_update_steps: Mock, directory: Path
) -> None:
    # Arrange
    steps = waypoint_update_steps
    steps.run_service_upgrade.return_value = (True, True)

    # Act
    update_server(directory, migrate_database=True, snapshot_dir=SNAPSHOT_DIR)

    # Assert
    assert steps.resolve_service_upgrade.call_args.kwargs["include_mongo"] is False
    assert steps.resolve_service_upgrade.call_args.kwargs["previous_image"] == MONGO_IMAGE_041
    assert steps.resolve_service_upgrade.call_args.kwargs["migration_follows"] is True
    ordered = [
        name
        for name, _, _ in steps.mock_calls
        if name in ("run_service_upgrade", "update_with_migration", "update_from_waypoint")
    ]
    assert ordered == ["run_service_upgrade", "update_with_migration", "update_from_waypoint"]
    assert steps.update_with_migration.call_args.kwargs["services_changed"] is True
    assert steps.update_with_migration.call_args.kwargs["server_was_running"] is True


@mock.patch("deepfellow.server.update.read_env_file_to_dict", return_value={"df_server_image": MONGO_IMAGE_041})
def test_update_server_of_mongo_install_goes_through_043_then_to_target(
    mock_read: Mock, waypoint_update_steps: Mock, directory: Path
) -> None:
    # Arrange
    steps = waypoint_update_steps

    # Act
    update_server(directory, migrate_database=True, snapshot_dir=SNAPSHOT_DIR)

    # Assert
    options = MigrationOptions(snapshot_dir=SNAPSHOT_DIR)
    assert steps.run.call_args_list == [
        mock.call(["docker", "pull", WAYPOINT_IMAGE], cwd=directory, raises=DockerError),
        mock.call(["docker", "pull", TARGET_IMAGE], cwd=directory),
    ]
    assert steps.migration_support.call_args == mock.call(directory, WAYPOINT_IMAGE, local_image=False)
    assert steps.confirm_migration.call_args == mock.call(
        directory, MONGO_IMAGE_041, True, options, (MONGO_IMAGE_041, WAYPOINT_IMAGE, TARGET_IMAGE)
    )
    ordered = [name for name, _, _ in steps.mock_calls if name in ("update_with_migration", "update_from_waypoint")]
    assert ordered == ["update_with_migration", "update_from_waypoint"]
    assert steps.update_with_migration.call_args == mock.call(
        directory,
        WAYPOINT_IMAGE,
        False,
        None,
        options,
        final=False,
        services_changed=False,
        server_was_running=False,
    )
    assert steps.update_from_waypoint.call_args == mock.call(directory, WAYPOINT_IMAGE, TARGET_IMAGE)
    assert steps.update_image.call_count == 0
    assert steps.warn_nightshift_declined.call_count == 0


@pytest.mark.parametrize(
    ("tag", "image"),
    [("v0.44.1", None), (None, f"{DF_SERVER_IMAGE_HUB}:v0.44.1")],
    ids=["tag", "image"],
)
@mock.patch("deepfellow.server.update.read_env_file_to_dict", return_value={"df_server_image": MONGO_IMAGE_041})
def test_update_server_with_explicit_newer_image_goes_through_043(
    mock_read: Mock, waypoint_update_steps: Mock, directory: Path, tag: str | None, image: str | None
) -> None:
    # Arrange
    steps = waypoint_update_steps
    target = f"{DF_SERVER_IMAGE_HUB}:v0.44.1"

    # Act
    update_server(directory, image=image, tag=tag, migrate_database=True, snapshot_dir=SNAPSHOT_DIR)

    # Assert
    assert steps.get_newest_image_tag.call_count == 0
    assert steps.update_with_migration.call_args.args[1] == WAYPOINT_IMAGE
    assert steps.update_from_waypoint.call_args == mock.call(directory, WAYPOINT_IMAGE, target)


@mock.patch(
    "deepfellow.server.update.read_env_file_to_dict", return_value={"df_server_image": f"{DF_SERVER_IMAGE_HUB}:v0.42.0"}
)
def test_update_server_of_install_rolled_back_to_mongo_goes_through_043_again(
    mock_read: Mock, waypoint_update_steps: Mock, directory: Path
) -> None:
    # Arrange
    steps = waypoint_update_steps
    rolled_back_image = f"{DF_SERVER_IMAGE_HUB}:v0.42.0"
    steps.pre_migration_image.return_value = rolled_back_image

    # Act
    update_server(directory, migrate_database=True, snapshot_dir=SNAPSHOT_DIR)

    # Assert
    assert steps.confirm_migration.call_args.args[4] == (rolled_back_image, WAYPOINT_IMAGE, TARGET_IMAGE)
    assert steps.update_from_waypoint.call_args == mock.call(directory, WAYPOINT_IMAGE, TARGET_IMAGE)


@mock.patch("deepfellow.server.update.read_env_file_to_dict", return_value={"df_server_image": WAYPOINT_IMAGE})
def test_update_server_after_migration_cut_off_on_043_starts_path_at_image_from_before(
    mock_read: Mock, waypoint_update_steps: Mock, directory: Path
) -> None:
    # Arrange
    steps = waypoint_update_steps

    # Act
    update_server(directory, migrate_database=True, snapshot_dir=SNAPSHOT_DIR)

    # Assert
    assert steps.confirm_migration.call_args.args[1] == MONGO_IMAGE_041
    assert steps.confirm_migration.call_args.args[4] == (MONGO_IMAGE_041, WAYPOINT_IMAGE, TARGET_IMAGE)
    assert steps.update_from_waypoint.call_count == 1


@mock.patch("deepfellow.server.update.read_env_file_to_dict", return_value={"df_server_image": MONGO_IMAGE_041})
def test_update_server_failed_migration_on_043_skips_update_to_target(
    mock_read: Mock, waypoint_update_steps: Mock, directory: Path
) -> None:
    # Arrange
    steps = waypoint_update_steps
    steps.update_with_migration.side_effect = typer.Exit(1)

    # Act
    with pytest.raises(typer.Exit) as exc_info:
        update_server(directory, migrate_database=True, snapshot_dir=SNAPSHOT_DIR)

    # Assert
    assert exc_info.value.exit_code == 1
    assert steps.update_from_waypoint.call_count == 0


@mock.patch("deepfellow.server.update.read_env_file_to_dict", return_value={"df_server_image": MONGO_IMAGE_041})
def test_update_server_declined_on_waypoint_path_changes_nothing(
    mock_read: Mock, waypoint_update_steps: Mock, directory: Path
) -> None:
    # Arrange
    steps = waypoint_update_steps
    steps.confirm_migration.side_effect = typer.Exit(0)

    # Act
    with pytest.raises(typer.Exit) as exc_info:
        update_server(directory, snapshot_dir=SNAPSHOT_DIR)

    # Assert
    assert exc_info.value.exit_code == 0
    assert steps.update_with_migration.call_count == 0
    assert steps.update_from_waypoint.call_count == 0
    assert steps.migrate_port_bindings.call_count == 0


@mock.patch("deepfellow.server.update.read_env_file_to_dict", return_value={"df_server_image": WAYPOINT_IMAGE})
def test_update_server_rerun_on_postgres_after_failed_step_2_only_updates_to_target(
    mock_read: Mock, waypoint_update_steps: Mock, install_on_postgres: Mock, directory: Path
) -> None:
    # Arrange
    steps = waypoint_update_steps
    install_on_postgres.return_value = "postgres"
    steps.migration_support.return_value = None  # what `_migration_support()` returns on PostgreSQL

    # Act
    update_server(directory, snapshot_dir=SNAPSHOT_DIR)

    # Assert
    waypoint_pull = mock.call(["docker", "pull", WAYPOINT_IMAGE], cwd=directory, raises=DockerError)
    assert waypoint_pull not in steps.run.call_args_list
    assert steps.confirm_migration.call_count == 0
    assert steps.update_with_migration.call_count == 0
    assert steps.update_from_waypoint.call_count == 0
    assert steps.update_image.call_args.args[:3] == (directory, TARGET_IMAGE, WAYPOINT_IMAGE)


@mock.patch("deepfellow.server.update.read_env_file_to_dict", return_value={"df_server_image": MONGO_IMAGE_041})
def test_update_server_to_043_with_cli_043_migrates_without_waypoint(
    mock_read: Mock, waypoint_update_steps: Mock, monkeypatch: pytest.MonkeyPatch, directory: Path
) -> None:
    # Arrange
    steps = waypoint_update_steps
    monkeypatch.setattr("deepfellow.common.version.cli_version", lambda: "0.43.0")
    steps.get_newest_image_tag.return_value = WAYPOINT_IMAGE

    # Act
    update_server(directory, migrate_database=True, snapshot_dir=SNAPSHOT_DIR)

    # Assert
    waypoint_pull = mock.call(["docker", "pull", WAYPOINT_IMAGE], cwd=directory, raises=DockerError)
    assert waypoint_pull not in steps.run.call_args_list
    assert steps.confirm_migration.call_args.args[4] == ()
    assert steps.update_with_migration.call_args == mock.call(
        directory,
        WAYPOINT_IMAGE,
        False,
        None,
        MigrationOptions(snapshot_dir=SNAPSHOT_DIR),
        services_changed=False,
        server_was_running=False,
    )
    assert steps.update_from_waypoint.call_count == 0


@mock.patch("deepfellow.server.update.read_env_file_to_dict", return_value={"df_server_image": MONGO_IMAGE_041})
def test_update_server_adds_nightshift_in_migration_step_only(
    mock_read: Mock, waypoint_update_steps: Mock, nightshift_config: NightshiftConfig, directory: Path
) -> None:
    # Arrange
    steps = waypoint_update_steps
    steps.has_nightshift_service.return_value = False
    steps.resolve_nightshift_addition.return_value = nightshift_config

    # Act
    update_server(directory, nightshift=True, migrate_database=True, snapshot_dir=SNAPSHOT_DIR)

    # Assert
    assert steps.update_with_migration.call_args.args[3] == nightshift_config
    assert steps.update_from_waypoint.call_args == mock.call(directory, WAYPOINT_IMAGE, TARGET_IMAGE)
    assert steps.warn_nightshift_declined.call_count == 0


def _waypoint_not_in_registry(command: list[str], **kwargs: Any) -> None:
    if command == ["docker", "pull", WAYPOINT_IMAGE]:
        raise DockerError("manifest unknown")


@pytest.mark.parametrize(
    ("run", "support"),
    [
        pytest.param(_waypoint_not_in_registry, ImageSupport.REQUIRED, id="no-0.43-release"),
        pytest.param(None, ImageSupport.OPTIONAL, id="waypoint-still-on-mongo"),
        pytest.param(None, ImageSupport.NONE, id="waypoint-without-tools"),
    ],
)
@mock.patch("deepfellow.server.update.read_env_file_to_dict", return_value={"df_server_image": MONGO_IMAGE_041})
def test_update_server_refused_waypoint_changes_nothing(
    mock_read: Mock,
    waypoint_update_steps: Mock,
    record_legacy_db_backend: Mock,
    directory: Path,
    run: Any,
    support: ImageSupport,
) -> None:
    # Arrange
    steps = waypoint_update_steps
    steps.run.side_effect = run
    steps.migration_support.return_value = support

    # Act
    with pytest.raises(typer.Exit) as exc_info:
        update_server(directory, migrate_database=True, snapshot_dir=SNAPSHOT_DIR)

    # Assert
    assert exc_info.value.exit_code == 1
    assert steps.confirm_migration.call_count == 0
    assert steps.migrate_port_bindings.call_count == 0
    assert record_legacy_db_backend.call_count == 0
    assert steps.update_with_migration.call_count == 0
    assert steps.update_from_waypoint.call_count == 0


@mock.patch("deepfellow.server.update.read_env_file_to_dict", return_value={"df_server_image": MONGO_IMAGE_041})
def test_update_server_to_unknown_version_image_without_migration_on_mongo_changes_nothing(
    mock_read: Mock, waypoint_update_steps: Mock, record_legacy_db_backend: Mock, directory: Path
) -> None:
    # Arrange
    steps = waypoint_update_steps
    steps.migration_support.return_value = ImageSupport.NONE
    image = f"{DF_SERVER_IMAGE_HUB}:latest"

    # Act
    with pytest.raises(typer.Exit) as exc_info:
        update_server(directory, image=image, skip_version_check=True, snapshot_dir=SNAPSHOT_DIR)

    # Assert
    assert exc_info.value.exit_code == 1
    waypoint_pull = mock.call(["docker", "pull", WAYPOINT_IMAGE], cwd=directory, raises=DockerError)
    assert waypoint_pull not in steps.run.call_args_list
    assert steps.migration_support.call_args == mock.call(directory, image, False)
    assert steps.migrate_port_bindings.call_count == 0
    assert record_legacy_db_backend.call_count == 0
    assert steps.update_image.call_count == 0


@mock.patch(
    "deepfellow.server.update.read_env_file_to_dict", return_value={"df_server_image": "deepfellow-server:v0.41.0"}
)
def test_update_server_local_image_newer_than_043_on_mongo_changes_nothing(
    mock_read: Mock, waypoint_update_steps: Mock, record_legacy_db_backend: Mock, directory: Path
) -> None:
    # Arrange
    steps = waypoint_update_steps

    # Act
    with pytest.raises(typer.Exit) as exc_info:
        update_server(directory, image="deepfellow-server:v0.44.0", local_image=True, snapshot_dir=SNAPSHOT_DIR)

    # Assert
    assert exc_info.value.exit_code == 1
    assert steps.run.call_count == 0
    assert steps.migration_support.call_count == 0
    assert steps.migrate_port_bindings.call_count == 0
    assert record_legacy_db_backend.call_count == 0


@pytest.mark.parametrize(
    ("image_before_migration", "rollback_image"),
    [
        pytest.param(MONGO_IMAGE_041, f"{DF_SERVER_IMAGE_HUB}:v0.42.0", id="from-0.41"),
        pytest.param(f"{DF_SERVER_IMAGE_HUB}:v0.42.0", f"{DF_SERVER_IMAGE_HUB}:v0.42.0", id="from-0.42"),
    ],
)
@mock.patch("deepfellow.server.utils.postgres_migration.assert_mongo_volume_kept")
@mock.patch("deepfellow.server.utils.postgres_migration.configure_postgres")
@mock.patch("deepfellow.server.update.run")
def test_rollback_after_update_through_043_pins_mongo_image_of_migration(
    mock_run: Mock,
    mock_configure_postgres: Mock,
    mock_volume_kept: Mock,
    mongo_install: Path,
    image_before_migration: str,
    rollback_image: str,
) -> None:
    # Arrange
    mock_configure_postgres.return_value = {"DF_POSTGRES_URL": "postgres:5432", "DF_POSTGRES_DB": "deepfellow"}
    save_env_file(mongo_install / ".env", {"DF_SERVER_IMAGE": WAYPOINT_IMAGE}, quiet=True)
    add_postgres(mongo_install)
    switch_to_postgres_only(mongo_install, mongo_rollback_image(image_before_migration))

    # Act
    _pull_and_pin_image(mongo_install, TARGET_IMAGE, WAYPOINT_IMAGE, local_image=False)

    # Assert
    assert read_env_file(mongo_install / ".env")["DF_SERVER_IMAGE"] == TARGET_IMAGE
    assert assert_rollback_possible(mongo_install) == rollback_image


@mock.patch("deepfellow.server.update.run_migration")
@mock.patch("deepfellow.server.update.echo")
def test_update_with_migration_on_waypoint_says_data_moved_instead_of_updated(
    mock_echo: Mock, mock_run_migration: Mock, directory: Path
) -> None:
    # Act
    _update_with_migration(
        directory, WAYPOINT_IMAGE, False, None, MigrationOptions(snapshot_dir=SNAPSHOT_DIR), final=False
    )

    # Assert
    assert mock_run_migration.call_args.kwargs["new_image"] == WAYPOINT_IMAGE
    assert mock_echo.success.call_args_list == [mock.call("DeepFellow Server's data moved to PostgreSQL on 0.43.0.")]


@pytest.mark.parametrize(
    ("image", "expected"),
    [
        (f"{DF_SERVER_IMAGE_HUB}:0.36.0", False),
        (f"{DF_SERVER_IMAGE_HUB}:0.36", False),
        (f"{DF_SERVER_IMAGE_HUB}:0.37.0", True),
        (f"{DF_SERVER_IMAGE_HUB}:v0.37", True),
        (f"{DF_SERVER_IMAGE_HUB}:1.0.0", True),
        (f"{DF_SERVER_IMAGE_HUB}:latest", True),
        ("deepfellow-server-dev", True),
    ],
)
def test_runs_bundled_services_compares_with_the_minimum_server(image: str, expected: bool):
    result = _runs_bundled_services(image)

    assert result is expected


def test_service_upgrade_server_too_old_names_the_target_server():
    image = f"{DF_SERVER_IMAGE_HUB}:0.36.0"

    result = _service_upgrade_server_too_old(image, False, "")

    assert result == (
        "The bundled services keep their versions: they need DeepFellow Server 0.37.0 or newer, and this update "
        f"installs {image}."
    )


def test_service_upgrade_server_too_old_names_the_server_a_failed_migration_takes_back():
    previous = f"{DF_SERVER_IMAGE_HUB}:0.36.0"

    result = _service_upgrade_server_too_old(f"{DF_SERVER_IMAGE_HUB}:0.43.0", False, previous)

    assert result is not None
    assert f"a failed move of the data would take the server back to {previous}" in result
    assert "The next `deepfellow server update` upgrades them." in result


@pytest.mark.parametrize(
    ("image", "local_image", "previous"),
    [
        (f"{DF_SERVER_IMAGE_HUB}:0.36.0", True, ""),
        (f"{DF_SERVER_IMAGE_HUB}:0.43.0", False, ""),
        (f"{DF_SERVER_IMAGE_HUB}:0.43.0", False, f"{DF_SERVER_IMAGE_HUB}:0.42.0"),
    ],
)
def test_service_upgrade_server_too_old_returns_none_for_new_enough_servers(
    image: str, local_image: bool, previous: str
):
    result = _service_upgrade_server_too_old(image, local_image, previous)

    assert result is None


@mock.patch("deepfellow.server.update.plan_service_upgrade")
@mock.patch("deepfellow.server.update.unfinished_upgrade", return_value=None)
def test_resolve_service_upgrade_skipped_by_the_flag_plans_nothing(
    mock_unfinished: Mock, mock_plan: Mock, directory: Path
):
    result = _resolve_service_upgrade(
        directory, DF_SERVER_IMAGE, **{**SERVICE_UPGRADE_KWARGS, "skip_service_upgrade": True}
    )

    assert result == ServiceUpgradeDecision(skipped=True)
    assert mock_plan.call_count == 0


@mock.patch("deepfellow.server.update.refuse_while_service_upgrade_unfinished", side_effect=typer.Exit(1))
@mock.patch("deepfellow.server.update.plan_service_upgrade")
@mock.patch("deepfellow.server.update.unfinished_upgrade", return_value={"groups": {}})
def test_resolve_service_upgrade_refuses_to_skip_an_unfinished_upgrade(
    mock_unfinished: Mock, mock_plan: Mock, mock_refuse: Mock, directory: Path
):
    with pytest.raises(typer.Exit) as exc_info:
        _resolve_service_upgrade(directory, DF_SERVER_IMAGE, **{**SERVICE_UPGRADE_KWARGS, "skip_service_upgrade": True})

    assert exc_info.value.exit_code == 1
    assert mock_refuse.call_args == mock.call(directory, "--skip-service-upgrade can't skip an unfinished upgrade.")
    assert mock_plan.call_count == 0


@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.plan_service_upgrade")
def test_resolve_service_upgrade_keeps_the_services_for_a_server_too_old_for_them(
    mock_plan: Mock, mock_echo: Mock, directory: Path
):
    result = _resolve_service_upgrade(directory, f"{DF_SERVER_IMAGE_HUB}:0.36.0", **SERVICE_UPGRADE_KWARGS)

    assert result == ServiceUpgradeDecision(skipped=True)
    assert "they need DeepFellow Server 0.37.0 or newer" in mock_echo.info.call_args.args[0]
    assert mock_plan.call_count == 0


@mock.patch("deepfellow.server.update.check_space")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.plan_service_upgrade", return_value=UNFINISHED_UPGRADE)
@mock.patch("deepfellow.server.update.unfinished_upgrade", return_value={"groups": {}})
def test_resolve_service_upgrade_continues_an_unfinished_upgrade_whatever_the_server(
    mock_unfinished: Mock, mock_plan: Mock, mock_echo: Mock, mock_check_space: Mock, directory: Path
):
    mock_echo.confirm.return_value = True

    result = _resolve_service_upgrade(directory, f"{DF_SERVER_IMAGE_HUB}:0.36.0", **SERVICE_UPGRADE_KWARGS)

    assert result == ServiceUpgradeDecision(plan=UNFINISHED_UPGRADE)
    assert mock_plan.call_count == 1


@pytest.mark.parametrize("include_mongo", [True, False])
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.plan_service_upgrade")
def test_resolve_service_upgrade_without_changes_only_prints_the_warnings(
    mock_plan: Mock, mock_echo: Mock, include_mongo: bool, directory: Path
):
    mock_plan.return_value = UpgradePlan(warnings=("qdrant is custom",))

    result = _resolve_service_upgrade(
        directory, DF_SERVER_IMAGE, **{**SERVICE_UPGRADE_KWARGS, "include_mongo": include_mongo}
    )

    assert result == ServiceUpgradeDecision()
    assert mock_plan.call_args.args[0] == directory
    assert mock_plan.call_args.kwargs == {"include_mongo": include_mongo}
    assert set(mock_plan.call_args.args[1]) == {
        "qdrant",
        "etcd",
        "seaweedfs",
        "milvus",
        "mongo",
        "falkordb",
        "rabbitmq",
    }
    assert mock_echo.warning.call_args_list == [mock.call("qdrant is custom")]
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.plan_service_upgrade", side_effect=ServiceUpgradeError("Unknown volume."))
def test_resolve_service_upgrade_exits_when_the_plan_is_refused(mock_plan: Mock, mock_echo: Mock, directory: Path):
    with pytest.raises(typer.Exit) as exc_info:
        _resolve_service_upgrade(directory, DF_SERVER_IMAGE, **SERVICE_UPGRADE_KWARGS)

    assert exc_info.value.exit_code == 1
    assert mock_echo.error.call_args == mock.call("Unknown volume.")


@mock.patch("deepfellow.server.update.check_space")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.plan_service_upgrade", return_value=QDRANT_UPGRADE)
def test_resolve_service_upgrade_accepted_checks_the_space_and_returns_the_plan(
    mock_plan: Mock, mock_echo: Mock, mock_check_space: Mock, directory: Path
):
    mock_echo.confirm.return_value = True

    result = _resolve_service_upgrade(directory, DF_SERVER_IMAGE, **SERVICE_UPGRADE_KWARGS)

    assert result == ServiceUpgradeDecision(plan=QDRANT_UPGRADE)
    assert mock_check_space.call_args == mock.call(QDRANT_UPGRADE, SNAPSHOT_DIR, 0)
    assert mock_echo.confirm.call_args == mock.call("Upgrade these services now (backed up first)?", default=True)


@mock.patch("deepfellow.server.update.check_space")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.plan_service_upgrade", return_value=QDRANT_UPGRADE)
def test_resolve_service_upgrade_asks_even_non_interactive_with_yes(
    mock_plan: Mock, mock_echo: Mock, mock_check_space: Mock, directory: Path
):
    state.non_interactive, state.yes = True, True
    mock_echo.confirm.return_value = True

    result = _resolve_service_upgrade(directory, DF_SERVER_IMAGE, **SERVICE_UPGRADE_KWARGS)

    assert result == ServiceUpgradeDecision(plan=QDRANT_UPGRADE)
    assert mock_echo.confirm.call_count == 1
    assert mock_echo.confirm.call_args.kwargs == {"default": True}


@mock.patch("deepfellow.server.update.check_space")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.plan_service_upgrade", return_value=QDRANT_UPGRADE)
def test_resolve_service_upgrade_non_interactive_without_yes_keeps_the_services(
    mock_plan: Mock, mock_echo: Mock, mock_check_space: Mock, directory: Path
):
    state.non_interactive = True

    result = _resolve_service_upgrade(directory, DF_SERVER_IMAGE, **SERVICE_UPGRADE_KWARGS)

    assert result == ServiceUpgradeDecision(skipped=True)
    assert mock_echo.warning.call_args == mock.call(
        "The bundled services keep their versions: a non-interactive update upgrades them only with --yes."
    )
    assert mock_echo.confirm.call_count == 0
    assert mock_check_space.call_count == 0


@mock.patch("deepfellow.server.update.refuse_while_service_upgrade_unfinished", side_effect=typer.Exit(1))
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.plan_service_upgrade", return_value=UNFINISHED_UPGRADE)
@mock.patch("deepfellow.server.update.unfinished_upgrade", return_value={"groups": {}})
def test_resolve_service_upgrade_non_interactive_without_yes_exits_on_an_unfinished_upgrade(
    mock_unfinished: Mock, mock_plan: Mock, mock_echo: Mock, mock_refuse: Mock, directory: Path
):
    state.non_interactive = True

    with pytest.raises(typer.Exit) as exc_info:
        _resolve_service_upgrade(directory, DF_SERVER_IMAGE, **SERVICE_UPGRADE_KWARGS)

    assert exc_info.value.exit_code == 1
    assert mock_refuse.call_args == mock.call(
        directory, "A non-interactive update continues an unfinished upgrade only with --yes."
    )


@mock.patch("deepfellow.server.update.check_space")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.plan_service_upgrade", return_value=QDRANT_UPGRADE)
def test_resolve_service_upgrade_declined_keeps_the_services(
    mock_plan: Mock, mock_echo: Mock, mock_check_space: Mock, directory: Path
):
    mock_echo.confirm.return_value = False

    result = _resolve_service_upgrade(directory, DF_SERVER_IMAGE, **SERVICE_UPGRADE_KWARGS)

    assert result == ServiceUpgradeDecision(skipped=True)
    assert mock_echo.info.call_args == mock.call(
        "The bundled services keep their versions; `deepfellow server update` offers their upgrade again."
    )


@mock.patch("deepfellow.server.update.refuse_while_service_upgrade_unfinished", side_effect=typer.Exit(1))
@mock.patch("deepfellow.server.update.check_space")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.plan_service_upgrade", return_value=UNFINISHED_UPGRADE)
@mock.patch("deepfellow.server.update.unfinished_upgrade", return_value={"groups": {}})
def test_resolve_service_upgrade_declined_exits_on_an_unfinished_upgrade(
    mock_unfinished: Mock,
    mock_plan: Mock,
    mock_echo: Mock,
    mock_check_space: Mock,
    mock_refuse: Mock,
    directory: Path,
):
    mock_echo.confirm.return_value = False

    with pytest.raises(typer.Exit) as exc_info:
        _resolve_service_upgrade(directory, DF_SERVER_IMAGE, **SERVICE_UPGRADE_KWARGS)

    assert exc_info.value.exit_code == 1
    assert mock_refuse.call_args == mock.call(directory, "The update can't go on without finishing the upgrade.")


@mock.patch("deepfellow.server.update.snapshot_space")
@mock.patch("deepfellow.server.update.check_space")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.plan_service_upgrade", return_value=QDRANT_UPGRADE)
def test_resolve_service_upgrade_leaves_room_for_the_mongo_snapshot_of_a_migration_that_follows(
    mock_plan: Mock, mock_echo: Mock, mock_check_space: Mock, mock_snapshot_space: Mock, directory: Path
):
    mock_echo.confirm.return_value = True
    mock_snapshot_space.return_value.needed = 300

    _resolve_service_upgrade(directory, DF_SERVER_IMAGE, **{**SERVICE_UPGRADE_KWARGS, "migration_follows": True})

    assert mock_snapshot_space.call_args == mock.call(directory, SNAPSHOT_DIR)
    assert mock_check_space.call_args == mock.call(QDRANT_UPGRADE, SNAPSHOT_DIR, 300)


@pytest.mark.parametrize(
    "error", [ServiceUpgradeError("Not enough free disk space."), MigrationError("Not enough free disk space.")]
)
@mock.patch("deepfellow.server.update.snapshot_space")
@mock.patch("deepfellow.server.update.check_space")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.plan_service_upgrade", return_value=QDRANT_UPGRADE)
def test_resolve_service_upgrade_exits_when_the_space_check_fails(
    mock_plan: Mock,
    mock_echo: Mock,
    mock_check_space: Mock,
    mock_snapshot_space: Mock,
    error: Exception,
    directory: Path,
):
    mock_check_space.side_effect = error

    with pytest.raises(typer.Exit) as exc_info:
        _resolve_service_upgrade(directory, DF_SERVER_IMAGE, **SERVICE_UPGRADE_KWARGS)

    assert exc_info.value.exit_code == 1
    assert mock_echo.error.call_args == mock.call("Not enough free disk space.")
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.server.update.check_space")
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.plan_service_upgrade", return_value=RABBITMQ_REPIN)
def test_resolve_service_upgrade_of_a_repin_only_checks_no_space(
    mock_plan: Mock, mock_echo: Mock, mock_check_space: Mock, directory: Path
):
    mock_echo.confirm.return_value = True

    result = _resolve_service_upgrade(directory, DF_SERVER_IMAGE, **SERVICE_UPGRADE_KWARGS)

    assert result == ServiceUpgradeDecision(plan=RABBITMQ_REPIN)
    assert mock_check_space.call_count == 0


@mock.patch("deepfellow.server.update.echo")
def test_describe_service_upgrade_tells_about_the_backup_and_the_stopped_server(mock_echo: Mock):
    _describe_service_upgrade(QDRANT_UPGRADE, SNAPSHOT_DIR)

    assert mock_echo.info.call_args == mock.call(
        "The bundled services can be upgraded to the versions this CLI bundles:\n"
        f"  {QDRANT_UPGRADE.describe()[0]}\n"
        f"  Their data is backed up first, into {(SNAPSHOT_DIR / 'service-backups').as_posix()} (kept), and checked "
        "after each step.\n"
        "  DeepFellow Server is stopped while they are upgraded."
    )


@mock.patch("deepfellow.server.update.echo")
def test_describe_service_upgrade_of_a_repin_mentions_no_backup(mock_echo: Mock):
    _describe_service_upgrade(RABBITMQ_REPIN, SNAPSHOT_DIR)

    assert mock_echo.info.call_args == mock.call(
        "The bundled services can be upgraded to the versions this CLI bundles:\n"
        "  rabbitmq: 4.3.6-management, re-pinned by digest (no data change)"
    )


@mock.patch("deepfellow.server.update.echo")
def test_describe_service_upgrade_tells_that_an_unfinished_upgrade_continues(mock_echo: Mock):
    plan = UpgradePlan(services=QDRANT_UPGRADE.services, groups=QDRANT_UPGRADE.groups, record={"groups": {}})

    _describe_service_upgrade(plan, SNAPSHOT_DIR)

    assert (
        "An earlier upgrade of them is unfinished; it continues where it stopped." in mock_echo.info.call_args.args[0]
    )


@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.image_present")
def test_pull_server_images_pulls_the_missing_server_and_rabbitmq_images(
    mock_image_present: Mock, mock_run: Mock, directory: Path
):
    mock_image_present.side_effect = [False, True]
    config = NightshiftConfig(envs={}, docker_compose=DOCKER_COMPOSE_RABBITMQ)

    _pull_server_images(directory, DF_SERVER_IMAGE, False, config)

    assert mock_image_present.call_args_list == [
        mock.call(DF_SERVER_IMAGE),
        mock.call(DOCKER_COMPOSE_RABBITMQ["rabbitmq"]["image"]),
    ]
    assert mock_run.call_args_list == [
        mock.call(["docker", "pull", DF_SERVER_IMAGE], cwd=directory, raises=DockerError)
    ]


@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.image_present")
def test_pull_server_images_pulls_no_local_image(mock_image_present: Mock, mock_run: Mock, directory: Path):
    _pull_server_images(directory, DF_SERVER_IMAGE, True, None)

    assert mock_image_present.call_count == 0
    assert mock_run.call_count == 0


@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.run", side_effect=DockerError("no such host"))
@mock.patch("deepfellow.server.update.image_present", return_value=False)
def test_pull_server_images_exits_when_a_pull_fails(
    mock_image_present: Mock, mock_run: Mock, mock_echo: Mock, directory: Path
):
    with pytest.raises(typer.Exit) as exc_info:
        _pull_server_images(directory, DF_SERVER_IMAGE, False, None)

    assert exc_info.value.exit_code == 1
    assert mock_echo.error.call_args == mock.call(
        f"Unable to pull {DF_SERVER_IMAGE}. Nothing was upgraded; fix the cause and run `deepfellow server update` "
        "again."
    )


def test_run_service_upgrade_without_a_plan_does_nothing(directory: Path):
    result = _run_service_upgrade(directory, None, DF_SERVER_IMAGE, False, None, SNAPSHOT_DIR)

    assert result == (False, False)


@mock.patch("deepfellow.server.update.upgrade_services", return_value=True)
@mock.patch("deepfellow.server.update._pull_server_images")
@mock.patch("deepfellow.server.update.service_running_or_exit", return_value=True)
def test_run_service_upgrade_pulls_the_server_images_before_the_upgrade(
    mock_running: Mock, mock_pull: Mock, mock_upgrade: Mock, directory: Path, nightshift_config: NightshiftConfig
):
    manager = Mock()
    manager.attach_mock(mock_running, "running")
    manager.attach_mock(mock_pull, "pull")
    manager.attach_mock(mock_upgrade, "upgrade")

    result = _run_service_upgrade(directory, QDRANT_UPGRADE, DF_SERVER_IMAGE, False, nightshift_config, SNAPSHOT_DIR)

    assert result == (True, True)
    assert manager.mock_calls == [
        mock.call.running("server", directory),
        mock.call.pull(directory, DF_SERVER_IMAGE, False, nightshift_config),
        mock.call.upgrade(directory, QDRANT_UPGRADE, SNAPSHOT_DIR, leave_running=True),
    ]


@mock.patch("deepfellow.server.update.upgrade_services", return_value=True)
@mock.patch("deepfellow.server.update._pull_server_images")
@mock.patch("deepfellow.server.update.service_running_or_exit", return_value=False)
def test_run_service_upgrade_reports_the_server_ran_before_the_upgrade_it_continues_stopped_it(
    mock_running: Mock, mock_pull: Mock, mock_upgrade: Mock, directory: Path
):
    plan = replace(QDRANT_UPGRADE, record={"groups": {}, "server_running": ["server"]})

    result = _run_service_upgrade(directory, plan, DF_SERVER_IMAGE, False, None, SNAPSHOT_DIR)

    assert result == (True, True)
    assert mock_running.call_count == 0


@pytest.mark.parametrize(("interrupted", "exit_code"), [(False, 1), (True, INTERRUPTED_EXIT_CODE)])
@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update.upgrade_services")
@mock.patch("deepfellow.server.update._pull_server_images")
@mock.patch("deepfellow.server.update.service_running_or_exit", return_value=True)
def test_run_service_upgrade_exits_with_the_error_when_the_upgrade_stops(
    mock_running: Mock,
    mock_pull: Mock,
    mock_upgrade: Mock,
    mock_echo: Mock,
    interrupted: bool,
    exit_code: int,
    directory: Path,
):
    mock_upgrade.side_effect = ServiceUpgradeError("Upgrading qdrant stopped.", "restore", interrupted=interrupted)

    with pytest.raises(typer.Exit) as exc_info:
        _run_service_upgrade(directory, QDRANT_UPGRADE, DF_SERVER_IMAGE, False, None, SNAPSHOT_DIR)

    assert exc_info.value.exit_code == exit_code
    assert mock_echo.error.call_args == mock.call("Upgrading qdrant stopped.")


@pytest.mark.parametrize(
    ("services_changed", "server_was_running", "expected"),
    [
        (False, False, None),
        (False, True, None),
        (True, True, True),
        (True, False, False),
    ],
)
def test_restart_choice_restarts_without_asking_only_a_server_that_ran(
    services_changed: bool, server_was_running: bool, expected: bool | None
):
    result = _restart_choice(services_changed, server_was_running)

    assert result is expected


@pytest.mark.parametrize(("services_changed", "warnings"), [(True, 1), (False, 0)])
@mock.patch("deepfellow.server.update.echo")
def test_report_server_stopped_tells_how_to_start_the_server_after_upgraded_services(
    mock_echo: Mock, services_changed: bool, warnings: int
):
    with pytest.raises(typer.Exit), _report_server_stopped(services_changed):
        raise typer.Exit(1)

    assert mock_echo.warning.call_count == warnings
    if warnings:
        assert "`deepfellow server start`" in mock_echo.warning.call_args.args[0]


@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.get_running_service_image", return_value=DF_SERVER_IMAGE)
@mock.patch("deepfellow.server.update.echo")
def test_report_if_up_to_date_says_the_bundled_services_were_not_upgraded(
    mock_echo: Mock, mock_running_image: Mock, mock_warn: Mock, directory: Path
):
    result = _report_if_up_to_date(directory, DF_SERVER_IMAGE, DF_SERVER_IMAGE, True, services_skipped=True)

    assert result is True
    assert mock_echo.success.call_args == mock.call(
        "DeepFellow Server is already up to date (1.2.3; bundled services not upgraded)."
    )


@pytest.mark.parametrize(
    ("support", "include_mongo", "previous_image", "migration_follows"),
    [
        (None, False, "", False),
        (ImageSupport.NONE, True, "", False),
        (ImageSupport.OPTIONAL, True, "", False),
        (ImageSupport.REQUIRED, False, "pre-migration-image", True),
    ],
)
@mock.patch("deepfellow.server.update._update_image")
@mock.patch("deepfellow.server.update._update_with_migration")
@mock.patch("deepfellow.server.update._run_service_upgrade", return_value=(False, False))
@mock.patch("deepfellow.server.update._resolve_service_upgrade", return_value=ServiceUpgradeDecision())
@mock.patch("deepfellow.server.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.server.update.migrate_port_bindings", return_value=False)
@mock.patch("deepfellow.server.update._confirm_migration")
@mock.patch("deepfellow.server.update.pre_migration_image", return_value="pre-migration-image")
@mock.patch("deepfellow.server.update._migration_support")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update._resolve_image", return_value=DF_SERVER_IMAGE)
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_leaves_mongo_out_of_the_service_upgrade_when_its_data_moves(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_read_env_file_to_dict: Mock,
    mock_load_compose_file: Mock,
    mock_resolve_image: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    mock_migration_support: Mock,
    mock_pre_migration_image: Mock,
    mock_confirm_migration: Mock,
    mock_migrate_port_bindings: Mock,
    mock_refresh_ca_trust_bundle: Mock,
    mock_resolve_service_upgrade: Mock,
    mock_run_service_upgrade: Mock,
    mock_update_with_migration: Mock,
    mock_update_image: Mock,
    support: ImageSupport | None,
    include_mongo: bool,
    previous_image: str,
    migration_follows: bool,
    server_values: dict[str, str],
    compose_data: dict[str, dict[str, dict[str, str]]],
    default_update_kwargs: dict[str, Any],
):
    mock_read_env_file_to_dict.return_value = server_values
    mock_load_compose_file.return_value = compose_data
    mock_migration_support.return_value = support

    update(**{**default_update_kwargs, "skip_service_upgrade": True})

    assert mock_resolve_service_upgrade.call_args == mock.call(
        default_update_kwargs["directory"],
        DF_SERVER_IMAGE,
        local_image=False,
        skip_service_upgrade=True,
        include_mongo=include_mongo,
        previous_image=previous_image,
        snapshot_dir=SNAPSHOT_DIR,
        migration_follows=migration_follows,
    )


@mock.patch("deepfellow.server.update._update_with_migration")
@mock.patch("deepfellow.server.update._run_service_upgrade", return_value=(True, True))
@mock.patch("deepfellow.server.update._resolve_service_upgrade")
@mock.patch("deepfellow.server.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.server.update.migrate_port_bindings", return_value=False)
@mock.patch("deepfellow.server.update._confirm_migration")
@mock.patch("deepfellow.server.update.pre_migration_image", return_value="pre-migration-image")
@mock.patch("deepfellow.server.update._migration_support", return_value=ImageSupport.REQUIRED)
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update._resolve_image", return_value=DF_SERVER_IMAGE)
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_upgrades_the_services_after_the_ca_bundle_and_before_the_migration(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_read_env_file_to_dict: Mock,
    mock_load_compose_file: Mock,
    mock_resolve_image: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    mock_migration_support: Mock,
    mock_pre_migration_image: Mock,
    mock_confirm_migration: Mock,
    mock_migrate_port_bindings: Mock,
    mock_refresh_ca_trust_bundle: Mock,
    mock_resolve_service_upgrade: Mock,
    mock_run_service_upgrade: Mock,
    mock_update_with_migration: Mock,
    nightshift_config: NightshiftConfig,
    server_values: dict[str, str],
    compose_data: dict[str, dict[str, dict[str, str]]],
    default_update_kwargs: dict[str, Any],
):
    mock_read_env_file_to_dict.return_value = server_values
    mock_load_compose_file.return_value = compose_data
    mock_resolve_nightshift_addition.return_value = nightshift_config
    mock_resolve_service_upgrade.return_value = ServiceUpgradeDecision(plan=QDRANT_UPGRADE)
    manager = Mock()
    manager.attach_mock(mock_resolve_nightshift_addition, "nightshift")
    manager.attach_mock(mock_resolve_service_upgrade, "resolve")
    manager.attach_mock(mock_refresh_ca_trust_bundle, "ca")
    manager.attach_mock(mock_run_service_upgrade, "upgrade")
    manager.attach_mock(mock_update_with_migration, "migrate")

    update(**default_update_kwargs)

    directory = default_update_kwargs["directory"]
    assert [call[0] for call in manager.mock_calls] == ["nightshift", "resolve", "ca", "upgrade", "migrate"]
    assert mock_run_service_upgrade.call_args == mock.call(
        directory, QDRANT_UPGRADE, DF_SERVER_IMAGE, False, nightshift_config, SNAPSHOT_DIR
    )


@pytest.mark.parametrize(
    ("decision", "outcome", "up_to_date_calls", "skipped", "restart"),
    [
        (ServiceUpgradeDecision(plan=QDRANT_UPGRADE), (True, True), 0, False, True),
        (ServiceUpgradeDecision(plan=QDRANT_UPGRADE), (True, False), 0, False, False),
        (ServiceUpgradeDecision(plan=QDRANT_UPGRADE), (False, True), 1, True, None),
        (ServiceUpgradeDecision(skipped=True), (False, False), 1, True, None),
        (ServiceUpgradeDecision(), (False, False), 1, False, None),
    ],
)
@mock.patch("deepfellow.server.update._update_image")
@mock.patch("deepfellow.server.update._report_if_up_to_date", return_value=False)
@mock.patch("deepfellow.server.update._run_service_upgrade")
@mock.patch("deepfellow.server.update._resolve_service_upgrade")
@mock.patch("deepfellow.server.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.server.update.migrate_port_bindings", return_value=False)
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update._resolve_image", return_value=DF_SERVER_IMAGE)
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_restarts_after_upgraded_services_only_a_server_that_ran(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_read_env_file_to_dict: Mock,
    mock_load_compose_file: Mock,
    mock_resolve_image: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    mock_migrate_port_bindings: Mock,
    mock_refresh_ca_trust_bundle: Mock,
    mock_resolve_service_upgrade: Mock,
    mock_run_service_upgrade: Mock,
    mock_report_if_up_to_date: Mock,
    mock_update_image: Mock,
    decision: ServiceUpgradeDecision,
    outcome: tuple[bool, bool],
    up_to_date_calls: int,
    skipped: bool,
    restart: bool | None,
    server_values: dict[str, str],
    compose_data: dict[str, dict[str, dict[str, str]]],
    default_update_kwargs: dict[str, Any],
):
    mock_read_env_file_to_dict.return_value = server_values
    mock_load_compose_file.return_value = compose_data
    mock_resolve_service_upgrade.return_value = decision
    mock_run_service_upgrade.return_value = outcome

    update(**default_update_kwargs)

    directory = default_update_kwargs["directory"]
    assert mock_report_if_up_to_date.call_count == up_to_date_calls
    if up_to_date_calls:
        assert mock_report_if_up_to_date.call_args == mock.call(directory, DF_SERVER_IMAGE, "some-image", True, skipped)
    assert mock_update_image.call_count == 1
    assert mock_update_image.call_args.args[-1] is restart


@mock.patch("deepfellow.server.update.echo")
@mock.patch("deepfellow.server.update._update_image", side_effect=typer.Exit(1))
@mock.patch("deepfellow.server.update._run_service_upgrade", return_value=(True, True))
@mock.patch("deepfellow.server.update._resolve_service_upgrade")
@mock.patch("deepfellow.server.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.server.update.migrate_port_bindings", return_value=False)
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update._resolve_image", return_value=DF_SERVER_IMAGE)
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_failing_after_upgraded_services_says_the_server_is_stopped(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_read_env_file_to_dict: Mock,
    mock_load_compose_file: Mock,
    mock_resolve_image: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    mock_migrate_port_bindings: Mock,
    mock_refresh_ca_trust_bundle: Mock,
    mock_resolve_service_upgrade: Mock,
    mock_run_service_upgrade: Mock,
    mock_update_image: Mock,
    mock_echo: Mock,
    server_values: dict[str, str],
    compose_data: dict[str, dict[str, dict[str, str]]],
    default_update_kwargs: dict[str, Any],
):
    mock_read_env_file_to_dict.return_value = server_values
    mock_load_compose_file.return_value = compose_data
    mock_resolve_service_upgrade.return_value = ServiceUpgradeDecision(plan=QDRANT_UPGRADE)

    with pytest.raises(typer.Exit):
        update(**default_update_kwargs)

    assert mock_echo.warning.call_args == mock.call(
        "The bundled services were upgraded, but DeepFellow Server is stopped; `deepfellow server start` starts it "
        "once the cause is fixed."
    )


@mock.patch("deepfellow.server.update.snapshot_space")
@mock.patch("deepfellow.server.update.check_space")
@mock.patch("deepfellow.server.update.echo")
@mock.patch(
    "deepfellow.server.update.plan_service_upgrade",
    return_value=replace(UNFINISHED_UPGRADE, record={"groups": {"qdrant": {"backup_done": True}}}),
)
def test_resolve_service_upgrade_checks_the_room_to_migrate_of_an_upgrade_already_backed_up(
    mock_plan: Mock, mock_echo: Mock, mock_check_space: Mock, mock_snapshot_space: Mock, directory: Path
):
    mock_echo.confirm.return_value = True

    _resolve_service_upgrade(directory, DF_SERVER_IMAGE, **{**SERVICE_UPGRADE_KWARGS, "migration_follows": True})

    assert mock_check_space.call_args == mock.call(mock_plan.return_value, SNAPSHOT_DIR, 0)
    assert mock_snapshot_space.call_count == 0


@pytest.mark.parametrize(
    ("services_changed", "server_was_running", "server_stopped"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
@mock.patch("deepfellow.server.update.run_migration")
@mock.patch("deepfellow.server.update.echo")
def test_update_with_migration_lets_a_failed_migration_start_the_server_the_service_upgrade_stopped(
    mock_echo: Mock,
    mock_run_migration: Mock,
    services_changed: bool,
    server_was_running: bool,
    server_stopped: bool,
    directory: Path,
) -> None:
    _update_with_migration(
        directory,
        DF_SERVER_IMAGE,
        False,
        None,
        MigrationOptions(snapshot_dir=SNAPSHOT_DIR),
        services_changed=services_changed,
        server_was_running=server_was_running,
    )

    assert mock_run_migration.call_args.kwargs["server_stopped"] is server_stopped
