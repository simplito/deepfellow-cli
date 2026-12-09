# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from typing import Any
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.common.defaults import (
    DF_POSTGRES_DB,
    DF_POSTGRES_PORT,
    DF_POSTGRES_URL,
    DF_SERVER_IMAGE_HUB,
    DOCKER_COMPOSE_CONFIG_FILENAME,
    DOCKER_COMPOSE_RABBITMQ,
)
from deepfellow.common.state import state
from deepfellow.server.database.migrate import MigrationOptions
from deepfellow.server.update import (
    _confirm_migration,
    _migrate_after_update,
    _migration_support,
    _offer_migration,
    _resolve_image,
    _start_with_nightshift,
    _update_image,
    _update_with_migration,
    update,
)
from deepfellow.server.utils.configure import NightshiftConfig
from deepfellow.server.utils.postgres_migration import ImageSupport, MigrationError

DF_SERVER_IMAGE = f"{DF_SERVER_IMAGE_HUB}:1.2.3"
SNAPSHOT_DIR = Path("/fake/snapshots")

pytestmark = pytest.mark.usefixtures(
    "_unversioned_cli", "install_on_postgres", "record_legacy_db_backend", "add_postgres_tls_envs"
)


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


@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user", return_value=True)
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=True)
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
def test_update_migrates_legacy_mongo_install_before_restart(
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo_to_app_user: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    _mock_manager = Mock()
    _mock_manager.attach_mock(mock_migrate_mongo_to_app_user, "migrate_mongo_to_app_user")
    _mock_manager.attach_mock(mock_stop, "stop_server")
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = True

    update(**{**default_update_kwargs, "tag": "0.15.0"})

    assert mock_is_legacy_mongo_install.call_args == mock.call(default_update_kwargs["directory"])
    assert mock_migrate_mongo_to_app_user.call_count == 1
    assert mock_migrate_mongo_to_app_user.call_args == mock.call(default_update_kwargs["directory"])
    assert [name for name, _, _ in _mock_manager.mock_calls] == ["migrate_mongo_to_app_user", "stop_server"]
    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=False)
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
def test_update_skips_mongo_migration_for_non_legacy_install(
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo_to_app_user: Mock,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False

    update(**{**default_update_kwargs, "tag": "0.15.0"})

    assert mock_is_legacy_mongo_install.call_count == 1
    assert mock_migrate_mongo_to_app_user.call_count == 0
    assert mock_echo.warning.call_count == 0


@pytest.mark.parametrize(
    ("migrated", "expected_warnings"),
    [
        (True, 1),
        (False, 0),
    ],
)
@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=True)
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
def test_update_warns_mongo_account_switch_needs_restart_when_restart_declined(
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo_to_app_user: Mock,
    migrated: bool,
    expected_warnings: int,
    server_values: dict,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = server_values
    mock_load.return_value = compose_data
    mock_echo.confirm.return_value = False
    mock_migrate_mongo_to_app_user.return_value = migrated

    update(**{**default_update_kwargs, "tag": "0.15.0"})

    assert mock_stop.call_count == 0
    assert mock_echo.warning.call_count == expected_warnings
    if expected_warnings:
        assert "deepfellow server restart" in mock_echo.warning.call_args.args[0]


@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install")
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_is_legacy_mongo_install.return_value = False
    mock_newest.return_value = newest
    mock_running_image.return_value = newest

    update(**default_update_kwargs)

    assert mock_running_image.call_args == mock.call("server", default_update_kwargs["directory"])
    assert mock_run.call_count == 0
    assert mock_env_set.call_count == 0
    assert mock_echo.confirm.call_count == 0
    assert mock_echo.success.call_args == mock.call("DeepFellow Server is already up to date (v1.2.4).")
    assert mock_warn_nightshift_declined.call_count == 0


@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install")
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo: Mock,
    record_legacy_db_backend: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_is_legacy_mongo_install.return_value = False
    mock_newest.return_value = newest
    mock_running_image.return_value = newest

    update(**default_update_kwargs)

    directory = default_update_kwargs["directory"]
    assert mock_run.call_count == 0
    assert record_legacy_db_backend.call_count == 1
    assert record_legacy_db_backend.call_args == mock.call(directory)


@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install")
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    current = f"{DF_SERVER_IMAGE_HUB}:0.15.0"
    mock_read.return_value = {"df_server_image": current}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_is_legacy_mongo_install.return_value = False
    mock_running_image.return_value = current

    update(**{**default_update_kwargs, "tag": "0.15.0"})

    assert mock_newest.call_count == 0
    assert mock.call(["docker", "pull", current], cwd=default_update_kwargs["directory"]) in mock_run.call_args_list


@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install")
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_is_legacy_mongo_install.return_value = False
    mock_has_nightshift_service.return_value = False
    mock_newest.return_value = newest
    mock_running_image.return_value = newest

    update(**default_update_kwargs)

    assert mock_run.call_count == 0
    assert mock_warn_nightshift_declined.call_count == 1


@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install")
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": f"{DF_SERVER_IMAGE_HUB}:v1.2.3"}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_is_legacy_mongo_install.return_value = False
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


@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install")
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": f"{DF_SERVER_IMAGE_HUB}:v1.2.3"}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_is_legacy_mongo_install.return_value = False
    mock_newest.return_value = newest
    mock_run.side_effect = typer.Exit(1)

    with pytest.raises(typer.Exit):
        update(**default_update_kwargs)

    assert mock_env_set.call_count == 0
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install")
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_is_legacy_mongo_install.return_value = False
    mock_echo.confirm.return_value = True
    mock_newest.return_value = newest
    mock_running_image.return_value = f"{DF_SERVER_IMAGE_HUB}:v1.2.3"

    update(**default_update_kwargs)

    assert mock_run.call_args_list[0] == mock.call(["docker", "pull", newest], cwd=default_update_kwargs["directory"])
    assert mock_env_set.call_count == 0
    assert mock_echo.confirm.call_count == 1
    assert mock_stop.call_count == 1
    assert mock_start.call_count == 1


@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install")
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_is_legacy_mongo_install.return_value = False
    mock_echo.confirm.return_value = False
    mock_newest.return_value = newest
    mock_running_image.return_value = None

    update(**default_update_kwargs)

    assert mock_run.call_count == 2
    assert mock_echo.confirm.call_count == 1


@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install")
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo: Mock,
    compose_data: dict,
    nightshift_config: NightshiftConfig,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_is_legacy_mongo_install.return_value = False
    mock_echo.confirm.return_value = False
    mock_has_nightshift_service.return_value = False
    mock_resolve_nightshift_addition.return_value = nightshift_config
    mock_newest.return_value = newest
    mock_running_image.return_value = newest

    update(**default_update_kwargs)

    assert mock_add_nightshift_to_install.call_args == mock.call(default_update_kwargs["directory"], nightshift_config)
    assert mock_echo.confirm.call_count == 1


@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install")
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
def test_update_does_not_skip_legacy_mongo_install(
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    newest = f"{DF_SERVER_IMAGE_HUB}:v1.2.4"
    mock_read.return_value = {"df_server_image": newest}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_is_legacy_mongo_install.return_value = False
    mock_echo.confirm.return_value = False
    mock_is_legacy_mongo_install.return_value = True
    mock_migrate_mongo.return_value = True
    mock_newest.return_value = newest
    mock_running_image.return_value = newest

    update(**default_update_kwargs)

    assert mock_migrate_mongo.call_args == mock.call(default_update_kwargs["directory"])
    assert mock_echo.confirm.call_count == 1


@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install")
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
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo: Mock,
    compose_data: dict,
    default_update_kwargs: dict,
) -> None:
    mock_read.return_value = {"df_server_image": "local-image"}
    mock_load.return_value = compose_data
    mock_has_nightshift_service.return_value = True
    mock_resolve_nightshift_addition.return_value = None
    mock_is_legacy_mongo_install.return_value = False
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
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=False)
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
    mock_is_legacy_mongo_install: Mock,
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
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=False)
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
    mock_is_legacy_mongo_install: Mock,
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
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=False)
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
    mock_is_legacy_mongo_install: Mock,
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
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=False)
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
    mock_is_legacy_mongo_install: Mock,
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
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=False)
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
    mock_is_legacy_mongo_install: Mock,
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
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=False)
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
    mock_is_legacy_mongo_install: Mock,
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
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=False)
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
    mock_is_legacy_mongo_install: Mock,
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
    assert mock_preflight.call_args == mock.call(directory, SNAPSHOT_DIR, previous_image="old-image")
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
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=False)
@mock.patch("deepfellow.server.update.echo")
def test_update_with_migration_runs_the_steps_on_the_new_image_and_adds_nightshift_at_the_end(
    mock_echo: Mock,
    mock_is_legacy_mongo_install: Mock,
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
    assert (kwargs["prepare"], kwargs["new_image"], kwargs["pull"]) == (True, DF_SERVER_IMAGE, True)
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
@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user", return_value=True)
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=True)
@mock.patch("deepfellow.server.update.echo")
def test_update_with_migration_switches_legacy_mongo_account_first_and_pulls_no_local_image(
    mock_echo: Mock,
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo_to_app_user: Mock,
    mock_run_migration: Mock,
    mock_add_nightshift: Mock,
    mock_start_server: Mock,
    mock_reconcile: Mock,
    directory: Path,
) -> None:
    _update_with_migration(directory, "deepfellow-server:dev", True, None, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

    assert mock_migrate_mongo_to_app_user.call_args == mock.call(directory)
    assert mock_run_migration.call_args.kwargs["pull"] is False
    mock_run_migration.call_args.kwargs["finish"](directory)
    assert mock_add_nightshift.call_count == 0
    assert mock_start_server.call_count == 1


@mock.patch("deepfellow.server.update.run_migration")
@mock.patch("deepfellow.server.update.migrate_mongo_to_app_user", return_value=False)
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=True)
@mock.patch("deepfellow.server.update.echo")
def test_update_with_migration_stops_when_legacy_mongo_account_cannot_be_switched(
    mock_echo: Mock,
    mock_is_legacy_mongo_install: Mock,
    mock_migrate_mongo_to_app_user: Mock,
    mock_run_migration: Mock,
    directory: Path,
) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        _update_with_migration(directory, DF_SERVER_IMAGE, False, None, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

    assert exc_info.value.exit_code == 1
    assert "root account" in mock_echo.error.call_args.args[0]
    assert mock_run_migration.call_count == 0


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
    assert mock_confirm_migration.call_args == mock.call(directory, "pre-migration-image", True, asked)
    assert mock_update_with_migration.call_args == mock.call(directory, image, False, None, confirmed)
    assert mock_env_set.call_count == 0
    assert mock_run.call_count == 0
    assert mock_warn_nightshift_declined.call_count == (0 if had_nightshift else 1)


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


@mock.patch("deepfellow.server.database.migrate.shutil.disk_usage", return_value=Mock(free=100))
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
    )


@mock.patch("deepfellow.server.update.preflight")
@mock.patch("deepfellow.server.update.echo")
def test_offer_migration_declined_keeps_mongo_after_saying_it_is_deprecated(
    mock_echo: Mock, mock_preflight: Mock, directory: Path
):
    mock_echo.confirm.return_value = False

    result = _offer_migration(directory, False, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

    notice = mock_echo.warning.call_args.args[0]
    assert result is None
    assert "deprecated" in notice
    assert "From 0.43" in notice
    assert "`deepfellow server database check`" in notice
    assert mock_echo.confirm.call_count == 1
    assert mock_echo.confirm.call_args.kwargs == {"default": False, "ignore_yes": True}
    assert "`deepfellow server database migrate`" in mock_echo.info.call_args.args[0]
    assert mock_preflight.call_count == 0


@mock.patch("deepfellow.server.update.preflight")
def test_offer_migration_non_interactive_without_flag_only_updates_even_with_yes(mock_preflight: Mock, directory: Path):
    state.non_interactive, state.yes = True, True

    result = _offer_migration(directory, False, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

    assert result is None
    assert mock_preflight.call_count == 0


@mock.patch("deepfellow.server.update.echo")
def test_offer_migration_non_interactive_without_flag_points_to_the_flag(mock_echo: Mock, directory: Path):
    state.non_interactive = True

    _offer_migration(directory, False, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

    assert mock_echo.confirm.call_count == 0
    assert "--migrate-database" in mock_echo.info.call_args.args[0]


@pytest.mark.parametrize(("migrate_database", "confirmed"), [(True, False), (False, True)])
@mock.patch("deepfellow.server.update.confirm_wipe_postgres", return_value=False)
@mock.patch("deepfellow.server.update.choose_postgres", return_value=True)
@mock.patch("deepfellow.server.update.preflight")
@mock.patch("deepfellow.server.update.echo")
def test_offer_migration_accepted_checks_space_and_chooses_postgres(
    mock_echo: Mock,
    mock_preflight: Mock,
    mock_choose_postgres: Mock,
    mock_confirm_wipe_postgres: Mock,
    migrate_database: bool,
    confirmed: bool,
    directory: Path,
):
    mock_echo.confirm.return_value = confirmed
    options = MigrationOptions(snapshot_dir=SNAPSHOT_DIR)

    result = _offer_migration(directory, migrate_database, options)

    assert result == MigrationOptions(snapshot_dir=SNAPSHOT_DIR, local_postgres=True)
    assert mock_preflight.call_args == mock.call(directory, SNAPSHOT_DIR)
    assert mock_choose_postgres.call_args == mock.call(directory, DF_POSTGRES_URL)
    assert mock_echo.confirm.call_count == (0 if migrate_database else 1)


@mock.patch("deepfellow.server.update.choose_postgres")
@mock.patch("deepfellow.server.update.preflight", side_effect=MigrationError("Not enough free disk space: 10 bytes"))
@mock.patch("deepfellow.server.update.echo")
def test_offer_migration_exits_when_snapshot_does_not_fit(
    mock_echo: Mock, mock_preflight: Mock, mock_choose_postgres: Mock, directory: Path
):
    with pytest.raises(typer.Exit) as exc_info:
        _offer_migration(directory, True, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

    assert exc_info.value.exit_code == 1
    assert mock_echo.error.call_args == mock.call("Not enough free disk space: 10 bytes Nothing was changed.")
    assert mock_choose_postgres.call_count == 0


@pytest.mark.parametrize(("exit_code", "expected"), [(0, None), (1, typer.Exit)])
@mock.patch("deepfellow.server.update.confirm_wipe_postgres")
@mock.patch("deepfellow.server.update.choose_postgres", return_value=True)
@mock.patch("deepfellow.server.update.preflight")
@mock.patch("deepfellow.server.update.echo")
def test_offer_migration_declined_wipe_updates_without_moving_the_data(
    mock_echo: Mock,
    mock_preflight: Mock,
    mock_choose_postgres: Mock,
    mock_confirm_wipe_postgres: Mock,
    exit_code: int,
    expected: type[typer.Exit] | None,
    directory: Path,
):
    mock_confirm_wipe_postgres.side_effect = typer.Exit(exit_code)

    if expected is None:
        result = _offer_migration(directory, True, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

        assert result is None
    else:
        with pytest.raises(expected):
            _offer_migration(directory, True, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))


@mock.patch("deepfellow.server.update.run_migration")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=False)
def test_migrate_after_update_moves_the_data_on_the_installed_image_without_prepare(
    mock_is_legacy_mongo_install: Mock, mock_run_migration: Mock, directory: Path
):
    options = MigrationOptions(snapshot_dir=SNAPSHOT_DIR, local_postgres=True)

    _migrate_after_update(directory, options)

    assert mock_run_migration.call_count == 1
    assert mock_run_migration.call_args == mock.call(directory, options, prepare=False, finish=_start_with_nightshift)


@mock.patch("deepfellow.server.update.run_migration")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=True)
@mock.patch("deepfellow.server.update.echo")
def test_migrate_after_update_stops_when_mongo_still_uses_its_root_account(
    mock_echo: Mock, mock_is_legacy_mongo_install: Mock, mock_run_migration: Mock, directory: Path
):
    with pytest.raises(typer.Exit) as exc_info:
        _migrate_after_update(directory, MigrationOptions(snapshot_dir=SNAPSHOT_DIR))

    assert exc_info.value.exit_code == 1
    assert "root account" in mock_echo.error.call_args.args[0]
    assert mock_run_migration.call_count == 0


@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
def test_start_with_nightshift_starts_server_and_reconciles_nightshift(
    mock_start_server: Mock, mock_reconcile_nightshift_running_state: Mock, directory: Path
):
    _start_with_nightshift(directory)

    assert mock_start_server.call_args == mock.call(directory)
    assert mock_reconcile_nightshift_running_state.call_args == mock.call(directory)


@mock.patch("deepfellow.server.update.warn_nightshift_declined")
@mock.patch("deepfellow.server.update.reconcile_nightshift_running_state")
@mock.patch("deepfellow.server.update.start_server")
@mock.patch("deepfellow.server.update.stop_server")
@mock.patch("deepfellow.server.update.is_legacy_mongo_install", return_value=False)
@mock.patch("deepfellow.server.update.run")
@mock.patch("deepfellow.server.update.env_set")
@mock.patch("deepfellow.server.update.echo")
def test_update_image_restarts_without_asking_when_told_to(
    mock_echo: Mock,
    mock_env_set: Mock,
    mock_run: Mock,
    mock_is_legacy_mongo_install: Mock,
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


@pytest.mark.parametrize(
    ("offered", "up_to_date", "update_calls", "restart", "migrate_calls"),
    [
        (MigrationOptions(snapshot_dir=SNAPSHOT_DIR, local_postgres=True), False, 1, True, 1),
        (MigrationOptions(snapshot_dir=SNAPSHOT_DIR, local_postgres=True), True, 0, None, 1),
        (None, False, 1, None, 0),
        (None, True, 0, None, 0),
    ],
)
@mock.patch("deepfellow.server.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.server.update.migrate_port_bindings", return_value=False)
@mock.patch("deepfellow.server.update._migrate_after_update")
@mock.patch("deepfellow.server.update._update_image")
@mock.patch("deepfellow.server.update._report_if_up_to_date")
@mock.patch("deepfellow.server.update._update_with_migration")
@mock.patch("deepfellow.server.update._confirm_migration")
@mock.patch("deepfellow.server.update._offer_migration")
@mock.patch("deepfellow.server.update._migration_support", return_value=ImageSupport.OPTIONAL)
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update._resolve_image", return_value=DF_SERVER_IMAGE)
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_of_mongo_install_to_image_with_optional_migration_offers_it_after_the_update(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_read_env_file_to_dict: Mock,
    mock_load_compose_file: Mock,
    mock_resolve_image: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    mock_migration_support: Mock,
    mock_offer_migration: Mock,
    mock_confirm_migration: Mock,
    mock_update_with_migration: Mock,
    mock_report_if_up_to_date: Mock,
    mock_update_image: Mock,
    mock_migrate_after_update: Mock,
    mock_migrate_port_bindings: Mock,
    mock_refresh_ca_trust_bundle: Mock,
    offered: MigrationOptions | None,
    up_to_date: bool,
    update_calls: int,
    restart: bool | None,
    migrate_calls: int,
    server_values: dict[str, str],
    compose_data: dict[str, dict[str, dict[str, str]]],
    default_update_kwargs: dict[str, Any],
):
    mock_read_env_file_to_dict.return_value = server_values
    mock_load_compose_file.return_value = compose_data
    mock_offer_migration.return_value = offered
    mock_report_if_up_to_date.return_value = up_to_date

    update(**{**default_update_kwargs, "migrate_database": True})

    directory = default_update_kwargs["directory"]
    assert mock_offer_migration.call_count == 1
    assert mock_offer_migration.call_args.args[:2] == (directory, True)
    assert mock_confirm_migration.call_count == 0
    assert mock_update_with_migration.call_count == 0
    assert mock_update_image.call_count == update_calls
    if update_calls:
        assert mock_update_image.call_args.args[-1] is restart
    assert mock_migrate_after_update.call_count == migrate_calls
    if migrate_calls:
        assert mock_migrate_after_update.call_args == mock.call(directory, offered)


@pytest.mark.parametrize("support", [ImageSupport.NONE, ImageSupport.REQUIRED])
@mock.patch("deepfellow.server.update.refresh_ca_trust_bundle")
@mock.patch("deepfellow.server.update.migrate_port_bindings", return_value=False)
@mock.patch("deepfellow.server.update._update_image")
@mock.patch("deepfellow.server.update._update_with_migration")
@mock.patch("deepfellow.server.update._confirm_migration")
@mock.patch("deepfellow.server.update.pre_migration_image", return_value="pre-migration-image")
@mock.patch("deepfellow.server.update._offer_migration")
@mock.patch("deepfellow.server.update._migration_support")
@mock.patch("deepfellow.server.update.has_nightshift_service", return_value=True)
@mock.patch("deepfellow.server.update.resolve_nightshift_addition", return_value=None)
@mock.patch("deepfellow.server.update._resolve_image", return_value=DF_SERVER_IMAGE)
@mock.patch("deepfellow.server.update.load_compose_file")
@mock.patch("deepfellow.server.update.read_env_file_to_dict")
@mock.patch("deepfellow.server.update.assert_docker")
@mock.patch("deepfellow.server.update.check_server_directory")
def test_update_offers_the_migration_only_for_an_image_where_it_is_optional(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_read_env_file_to_dict: Mock,
    mock_load_compose_file: Mock,
    mock_resolve_image: Mock,
    mock_resolve_nightshift_addition: Mock,
    mock_has_nightshift_service: Mock,
    mock_migration_support: Mock,
    mock_offer_migration: Mock,
    mock_pre_migration_image: Mock,
    mock_confirm_migration: Mock,
    mock_update_with_migration: Mock,
    mock_update_image: Mock,
    mock_migrate_port_bindings: Mock,
    mock_refresh_ca_trust_bundle: Mock,
    support: ImageSupport,
    server_values: dict[str, str],
    compose_data: dict[str, dict[str, dict[str, str]]],
    default_update_kwargs: dict[str, Any],
):
    mock_read_env_file_to_dict.return_value = server_values
    mock_load_compose_file.return_value = compose_data
    mock_migration_support.return_value = support

    update(**{**default_update_kwargs, "tag": "1.2.3"})

    assert mock_offer_migration.call_count == 0
    assert mock_confirm_migration.call_count == (1 if support is ImageSupport.REQUIRED else 0)
