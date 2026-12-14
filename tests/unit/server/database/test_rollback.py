# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for `deepfellow server database rollback`."""

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.common.config import read_env_file, save_env_file
from deepfellow.common.docker import DockerError, load_compose_file, save_compose_file
from deepfellow.server.database.rollback import rollback, rollback_database
from deepfellow.server.utils.postgres_migration import (
    MONGO_ROLLBACK_ENV,
    MONGO_ROLLBACK_SERVICE,
    POSTGRES_ROLLBACK_ENV,
    MigrationError,
    assert_mongo_volume_kept,
    switch_to_mongo_only,
)

# As in this directory's conftest.py.
PREVIOUS_IMAGE = "hub.simplito.com/deepfellow/deepfellow-server:1.0.0"
LOCAL_POSTGRES_ENV = {
    "DF_POSTGRES_URL": "postgres:5432",
    "DF_POSTGRES_USER": "pg-user",
    "DF_POSTGRES_PASSWORD": "pg-password",
    "DF_POSTGRES_DB": "deepfellow",
    "DF_POSTGRES_PORT": "5432",
}


@mock.patch("deepfellow.server.database.rollback.assert_rollback_possible", return_value=PREVIOUS_IMAGE)
@mock.patch("deepfellow.server.database.rollback.start_server")
@mock.patch("deepfellow.server.database.rollback.remove_service_container")
@mock.patch("deepfellow.server.database.rollback.stop_server_services")
@mock.patch("deepfellow.server.database.rollback.echo")
def test_rollback_database_leaves_no_postgres_service_or_variables(
    mock_echo: Mock,
    mock_stop: Mock,
    mock_remove_container: Mock,
    mock_start_server: Mock,
    mock_volume_kept: Mock,
    migrated_install: Path,
) -> None:
    mock_echo.confirm.return_value = True

    rollback_database(migrated_install)

    compose = load_compose_file(migrated_install / "compose.yaml")
    assert "postgres" not in compose["services"]
    assert "mongo" in compose["services"]
    env = read_env_file(migrated_install / ".env")
    assert env["DF_DB_BACKEND"] == "mongo"
    assert env["DF_MONGO_PASSWORD"] == "app-password"
    assert env["DF_SERVER_IMAGE"] == PREVIOUS_IMAGE
    assert "DF_MONGO_SNAPSHOT" not in env
    assert not [key for key in env if key.startswith("DF_POSTGRES_")]
    assert (migrated_install / POSTGRES_ROLLBACK_ENV).is_file()
    assert "NOT carried back" in mock_echo.warning.call_args.args[0]
    assert mock_echo.confirm.call_args.kwargs == {"default": False, "ignore_yes": True}
    assert mock_stop.call_args == mock.call(migrated_install)
    assert mock_remove_container.call_args == mock.call(migrated_install, "postgres")
    assert mock_start_server.call_args == mock.call(migrated_install)


@mock.patch("deepfellow.server.database.rollback.assert_rollback_possible", return_value=PREVIOUS_IMAGE)
@mock.patch("deepfellow.server.database.rollback.stop_server_services")
@mock.patch("deepfellow.server.database.rollback.echo")
def test_rollback_database_declined_changes_nothing(
    mock_echo: Mock, mock_stop: Mock, mock_volume_kept: Mock, migrated_install: Path
) -> None:
    mock_echo.confirm.return_value = False
    compose_before = (migrated_install / "compose.yaml").read_text()

    with pytest.raises(typer.Exit) as exc_info:
        rollback_database(migrated_install)

    assert exc_info.value.exit_code == 1
    assert mock_echo.confirm.call_count == 1
    assert "Pass --discard-postgres-writes" in mock_echo.info.call_args.args[0]
    assert (migrated_install / "compose.yaml").read_text() == compose_before
    assert mock_stop.call_count == 0


@mock.patch("deepfellow.server.database.rollback.stop_server_services")
@mock.patch("deepfellow.server.database.rollback.echo")
def test_rollback_database_refused_without_mongo_rollback_file(
    mock_echo: Mock, mock_stop: Mock, migrated_install: Path
) -> None:
    (migrated_install / MONGO_ROLLBACK_ENV).unlink()

    with pytest.raises(typer.Exit) as exc_info:
        rollback_database(migrated_install)

    assert exc_info.value.exit_code == 1
    assert MONGO_ROLLBACK_ENV in mock_echo.error.call_args.args[0]
    assert mock_echo.confirm.call_count == 0
    assert mock_stop.call_count == 0


@mock.patch("deepfellow.server.database.rollback.stop_server_services")
@mock.patch("deepfellow.server.database.rollback.echo")
def test_rollback_database_refused_on_mongo_install(mock_echo: Mock, mock_stop: Mock, mongo_install: Path) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        rollback_database(mongo_install)

    assert exc_info.value.exit_code == 1
    assert "uses mongo" in mock_echo.error.call_args.args[0]
    assert mock_stop.call_count == 0


@mock.patch("deepfellow.server.database.rollback.assert_rollback_possible", return_value=PREVIOUS_IMAGE)
@mock.patch("deepfellow.server.database.rollback.start_server")
@mock.patch("deepfellow.server.database.rollback.remove_service_container")
@mock.patch("deepfellow.server.database.rollback.stop_server_services")
@mock.patch("deepfellow.server.database.rollback.echo")
def test_rollback_database_from_external_postgres_removes_no_container(
    mock_echo: Mock,
    mock_stop: Mock,
    mock_remove_container: Mock,
    mock_start_server: Mock,
    mock_volume_kept: Mock,
    migrated_install: Path,
) -> None:
    compose = load_compose_file(migrated_install / "compose.yaml")
    del compose["services"]["postgres"]
    save_compose_file(compose, migrated_install / "compose.yaml", quiet=True)
    mock_echo.confirm.return_value = True

    rollback_database(migrated_install)

    assert mock_remove_container.call_count == 0
    assert read_env_file(migrated_install / ".env")["DF_DB_BACKEND"] == "mongo"


@mock.patch("deepfellow.server.database.rollback.assert_rollback_possible", return_value=PREVIOUS_IMAGE)
@mock.patch("deepfellow.server.database.rollback.start_server")
@mock.patch("deepfellow.server.database.rollback.stop_server_services")
@mock.patch("deepfellow.server.database.rollback.echo")
def test_rollback_database_exits_when_server_does_not_stop(
    mock_echo: Mock, mock_stop: Mock, mock_start_server: Mock, mock_volume_kept: Mock, migrated_install: Path
) -> None:
    mock_echo.confirm.return_value = True
    mock_stop.side_effect = MigrationError("Unable to stop DeepFellow Server.")

    with pytest.raises(typer.Exit):
        rollback_database(migrated_install)

    assert mock_echo.error.call_args == mock.call(
        "Unable to stop DeepFellow Server. Nothing was changed: DeepFellow Server still uses PostgreSQL, "
        "and may still be running."
    )
    assert "is stopped" not in " ".join(str(call.args[0]) for call in mock_echo.info.call_args_list)
    assert read_env_file(migrated_install / ".env")["DF_DB_BACKEND"] == "postgres"
    assert mock_start_server.call_count == 0


@mock.patch("deepfellow.server.database.rollback.assert_rollback_possible", return_value=PREVIOUS_IMAGE)
@mock.patch("deepfellow.server.database.rollback.start_server")
@mock.patch("deepfellow.server.database.rollback.switch_to_mongo_only")
@mock.patch("deepfellow.server.database.rollback.remove_service_container")
@mock.patch("deepfellow.server.database.rollback.stop_server_services")
@mock.patch("deepfellow.server.database.rollback.echo")
def test_rollback_database_reports_file_error_while_switching(
    mock_echo: Mock,
    mock_stop: Mock,
    mock_remove_container: Mock,
    mock_switch: Mock,
    mock_start_server: Mock,
    mock_volume_kept: Mock,
    migrated_install: Path,
) -> None:
    mock_echo.confirm.return_value = True
    mock_switch.side_effect = OSError("No space left on device")

    with pytest.raises(typer.Exit):
        rollback_database(migrated_install)

    assert mock_echo.error.call_args == mock.call(
        "The install couldn't be switched back to MongoDB: No space left on device"
    )
    assert MONGO_ROLLBACK_ENV in mock_echo.info.call_args.args[0]
    assert mock_start_server.call_count == 0


@mock.patch("deepfellow.server.database.rollback.assert_rollback_possible", return_value=PREVIOUS_IMAGE)
@mock.patch("deepfellow.server.database.rollback.start_server")
@mock.patch("deepfellow.server.database.rollback.remove_service_container")
@mock.patch("deepfellow.server.database.rollback.stop_server_services")
@mock.patch("deepfellow.server.database.rollback.echo")
def test_rollback_database_discard_flag_skips_confirmation(
    mock_echo: Mock,
    mock_stop: Mock,
    mock_remove_container: Mock,
    mock_start_server: Mock,
    mock_volume_kept: Mock,
    migrated_install: Path,
) -> None:
    rollback_database(migrated_install, discard_postgres_writes=True)

    assert mock_echo.confirm.call_count == 0
    assert read_env_file(migrated_install / ".env")["DF_DB_BACKEND"] == "mongo"
    assert mock_start_server.call_args == mock.call(migrated_install)


@pytest.mark.parametrize("discard", [True, False])
@mock.patch("deepfellow.server.database.rollback.rollback_database")
@mock.patch("deepfellow.server.database.rollback.assert_docker")
@mock.patch("deepfellow.server.database.rollback.check_server_directory")
def test_rollback_command_delegates_discard_flag(
    mock_check: Mock, mock_assert_docker: Mock, mock_rollback_database: Mock, discard: bool, tmp_path: Path
) -> None:
    rollback(directory=tmp_path, discard_postgres_writes=discard)

    assert mock_check.call_args == mock.call(tmp_path)
    assert mock_assert_docker.call_count == 1
    assert mock_rollback_database.call_args == mock.call(tmp_path, discard_postgres_writes=discard)


@mock.patch("deepfellow.server.utils.postgres_migration.volume_exists_or_raise", return_value=False)
@mock.patch("deepfellow.server.utils.postgres_migration.resolve_compose_volume_name", return_value="install_mongo")
@mock.patch("deepfellow.server.database.rollback.start_server")
@mock.patch("deepfellow.server.database.rollback.stop_server_services")
@mock.patch("deepfellow.server.database.rollback.echo")
def test_rollback_database_refused_when_mongo_volume_was_removed(
    mock_echo: Mock,
    mock_stop: Mock,
    mock_start_server: Mock,
    mock_resolve_volume: Mock,
    mock_volume_exists: Mock,
    migrated_install: Path,
) -> None:
    compose_before = (migrated_install / "compose.yaml").read_text()
    env_before = (migrated_install / ".env").read_text()

    with pytest.raises(typer.Exit) as exc_info:
        rollback_database(migrated_install, discard_postgres_writes=True)

    assert exc_info.value.exit_code == 1
    assert mock_volume_exists.call_args == mock.call("install_mongo")
    assert "'install_mongo' no longer exists" in mock_echo.error.call_args.args[0]
    assert mock_echo.confirm.call_count == 0
    assert mock_stop.call_count == 0
    assert mock_start_server.call_count == 0
    assert (migrated_install / "compose.yaml").read_text() == compose_before
    assert (migrated_install / ".env").read_text() == env_before
    assert (migrated_install / MONGO_ROLLBACK_ENV).is_file()


@mock.patch("deepfellow.server.utils.postgres_migration.volume_exists_or_raise", side_effect=DockerError("daemon down"))
@mock.patch("deepfellow.server.utils.postgres_migration.resolve_compose_volume_name", return_value="install_mongo")
@mock.patch("deepfellow.server.database.rollback.stop_server_services")
@mock.patch("deepfellow.server.database.rollback.echo")
def test_rollback_database_refused_when_mongo_volume_check_fails(
    mock_echo: Mock,
    mock_stop: Mock,
    mock_resolve_volume: Mock,
    mock_volume_exists: Mock,
    migrated_install: Path,
) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        rollback_database(migrated_install, discard_postgres_writes=True)

    assert exc_info.value.exit_code == 1
    assert mock_echo.error.call_args == mock.call(
        "Unable to check the MongoDB data volume 'install_mongo': daemon down"
    )
    assert mock_stop.call_count == 0


@mock.patch("deepfellow.server.utils.postgres_migration.volume_exists_or_raise")
@mock.patch("deepfellow.server.utils.postgres_migration.resolve_compose_volume_name")
def test_assert_mongo_volume_kept_skips_external_mongo(
    mock_resolve_volume: Mock, mock_volume_exists: Mock, migrated_install: Path
) -> None:
    # A migration from an external MongoDB keeps no `mongo` service.
    (migrated_install / MONGO_ROLLBACK_ENV).write_text("DF_MONGO_URL=mongo.example:27017\n")
    (migrated_install / MONGO_ROLLBACK_SERVICE).unlink()

    assert_mongo_volume_kept(migrated_install)

    assert mock_resolve_volume.call_count == 0
    assert mock_volume_exists.call_count == 0


@mock.patch("deepfellow.server.utils.postgres_migration.volume_exists_or_raise", return_value=True)
@mock.patch("deepfellow.server.utils.postgres_migration.resolve_compose_volume_name", return_value="install_mongo")
def test_assert_mongo_volume_kept_passes_when_volume_exists(
    mock_resolve_volume: Mock, mock_volume_exists: Mock, migrated_install: Path
) -> None:
    assert_mongo_volume_kept(migrated_install)

    assert mock_resolve_volume.call_args == mock.call(migrated_install, "mongo")
    assert mock_volume_exists.call_args == mock.call("install_mongo")


# The rollback file is "kept aside" (no-op), compose.yaml is rewritten, then writing .env fails.
@mock.patch("deepfellow.server.utils.postgres_migration.save_env_file", side_effect=[None, OSError("disk full")])
def test_switch_to_mongo_only_failure_restores_install_files(mock_save_env: Mock, migrated_install: Path) -> None:
    names = ["compose.yaml", ".env", MONGO_ROLLBACK_ENV]
    before = {name: (migrated_install / name).read_text() for name in names}

    with pytest.raises(OSError, match="disk full"):
        switch_to_mongo_only(migrated_install)

    assert mock_save_env.call_count == 2
    assert {name: (migrated_install / name).read_text() for name in names} == before
    assert not (migrated_install / POSTGRES_ROLLBACK_ENV).exists()
    assert not (migrated_install / "init-mongo.sh").exists()


@mock.patch("deepfellow.server.utils.postgres_migration.assert_mongo_volume_kept")
@mock.patch("deepfellow.server.database.rollback.stop_server_services")
@mock.patch("deepfellow.server.database.rollback.echo")
def test_rollback_database_refused_without_previous_image_changes_nothing(
    mock_echo: Mock, mock_stop: Mock, mock_volume_kept: Mock, migrated_install: Path
) -> None:
    save_env_file(migrated_install / MONGO_ROLLBACK_ENV, {"DF_SERVER_IMAGE": ""}, quiet=True)

    with pytest.raises(typer.Exit):
        rollback_database(migrated_install, discard_postgres_writes=True)

    assert "DF_SERVER_IMAGE" in mock_echo.error.call_args.args[0]
    assert mock_stop.call_count == 0
    assert read_env_file(migrated_install / ".env")["DF_DB_BACKEND"] == "postgres"


@mock.patch("deepfellow.server.database.rollback.stop_server_services")
@mock.patch("deepfellow.server.database.rollback.refuse_while_service_upgrade_unfinished", side_effect=typer.Exit(1))
def test_rollback_database_refused_while_a_service_upgrade_is_unfinished(
    mock_refuse: Mock, mock_stop: Mock, migrated_install: Path
) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        rollback_database(migrated_install)

    assert exc_info.value.exit_code == 1
    assert mock_refuse.call_args == mock.call(
        migrated_install, "The install can't go back to MongoDB. Nothing was changed."
    )
    assert mock_stop.call_count == 0
    assert read_env_file(migrated_install / ".env")["DF_DB_BACKEND"] == "postgres"
