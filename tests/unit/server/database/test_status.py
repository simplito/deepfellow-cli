# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for `deepfellow server database status`."""

import os
import time
from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest

from deepfellow.common.config import save_env_file
from deepfellow.server.database.status import format_age, print_database_status, status
from deepfellow.server.utils.postgres_migration import MONGO_ROLLBACK_ENV, MigrationError

MODULE = "deepfellow.server.database.status"
PREVIOUS_IMAGE = "hub.simplito.com/deepfellow/deepfellow-server:1.0.0"


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(30, "less than a minute"), (60, "1 minute"), (7200, "2 hours"), (3 * 86400 + 5, "3 days")],
)
def test_format_age(seconds: float, expected: str) -> None:
    assert format_age(seconds) == expected


@mock.patch(f"{MODULE}.volume_size", return_value=1536)
@mock.patch(f"{MODULE}.resolve_compose_volume_name", return_value="install_mongo")
@mock.patch(f"{MODULE}.assert_rollback_possible", return_value=PREVIOUS_IMAGE)
@mock.patch(f"{MODULE}.echo")
def test_print_database_status_of_migrated_install(
    mock_echo: Mock,
    mock_assert_rollback_possible: Mock,
    mock_resolve_volume_name: Mock,
    mock_volume_size: Mock,
    migrated_install: Path,
    tmp_path: Path,
) -> None:
    archive = tmp_path / "snapshots" / "mongo.archive"
    archive.parent.mkdir()
    archive.write_bytes(b"x" * 2048)
    two_days_ago = time.time() - 2 * 86400 - 60
    os.utime(archive, (two_days_ago, two_days_ago))

    print_database_status(migrated_install)

    assert mock_echo.info.call_args.args[0] == (
        "Database: postgres\n"
        "Server image: 2.0.0 (hub.simplito.com/deepfellow/deepfellow-server:2.0.0)\n"
        f"Rollback to MongoDB: possible, to MongoDB and {PREVIOUS_IMAGE}\n"
        f"MongoDB snapshot: {archive.as_posix()} (2 days old, 2.0 KiB)\n"
        "Kept data volumes:\n"
        "  install_mongo (mongo): 1.5 KiB"
    )
    assert mock_volume_size.call_args == mock.call(
        "install_mongo", "hub.simplito.com/deepfellow/deepfellow-server:2.0.0"
    )


@mock.patch(f"{MODULE}.volume_size", return_value=None)
@mock.patch(f"{MODULE}.resolve_compose_volume_name", return_value=None)
@mock.patch(f"{MODULE}.assert_rollback_possible", side_effect=MigrationError("The MongoDB data volume is gone."))
@mock.patch(f"{MODULE}.echo")
def test_print_database_status_explains_why_rollback_is_not_possible(
    mock_echo: Mock,
    mock_assert_rollback_possible: Mock,
    mock_resolve_volume_name: Mock,
    mock_volume_size: Mock,
    migrated_install: Path,
) -> None:
    print_database_status(migrated_install)

    lines = mock_echo.info.call_args.args[0].splitlines()
    assert lines[2] == "Rollback to MongoDB: not possible: The MongoDB data volume is gone."
    assert lines[3].endswith("mongo.archive (missing)")
    assert lines[5] == "  mongo (mongo): size unknown"


@mock.patch(f"{MODULE}.volume_size")
@mock.patch(f"{MODULE}.echo")
def test_print_database_status_of_mongo_install(mock_echo: Mock, mock_volume_size: Mock, mongo_install: Path) -> None:
    print_database_status(mongo_install)

    assert mock_echo.info.call_args.args[0] == (
        "Database: mongo\n"
        "Server image: unknown (unknown)\n"
        "Rollback to MongoDB: not possible: the install is on MongoDB\n"
        "MongoDB snapshot: none recorded\n"
        "Kept data volumes: none"
    )
    assert mock_volume_size.call_count == 0


@mock.patch(f"{MODULE}.volume_size")
@mock.patch(f"{MODULE}.resolve_compose_volume_name", return_value="install_mongo")
@mock.patch(f"{MODULE}.echo")
def test_print_database_status_of_postgres_install_without_kept_mongo(
    mock_echo: Mock, mock_resolve_volume_name: Mock, mock_volume_size: Mock, migrated_install: Path
) -> None:
    (migrated_install / MONGO_ROLLBACK_ENV).unlink()
    save_env_file(migrated_install / ".env", {"DF_SERVER_IMAGE": ""}, quiet=True)

    print_database_status(migrated_install)

    lines = mock_echo.info.call_args.args[0].splitlines()
    assert lines[1] == "Server image: unknown (unknown)"
    assert lines[2] == f"Rollback to MongoDB: not possible: no MongoDB kept from a migration ({MONGO_ROLLBACK_ENV})"
    assert lines[3] == "MongoDB snapshot: none recorded"
    assert mock_volume_size.call_count == 0


@mock.patch(f"{MODULE}.volume_size", return_value=None)
@mock.patch(f"{MODULE}.resolve_compose_volume_name", return_value="install_mongo")
@mock.patch(f"{MODULE}.assert_rollback_possible", return_value=PREVIOUS_IMAGE)
@mock.patch(f"{MODULE}.echo")
def test_print_database_status_measures_no_volume_without_an_image(
    mock_echo: Mock,
    mock_assert_rollback_possible: Mock,
    mock_resolve_volume_name: Mock,
    mock_volume_size: Mock,
    migrated_install: Path,
) -> None:
    save_env_file(migrated_install / ".env", {"DF_SERVER_IMAGE": ""}, quiet=True)

    print_database_status(migrated_install)

    assert mock_echo.info.call_args.args[0].endswith("  install_mongo (mongo): size unknown")
    assert mock_volume_size.call_count == 0


@mock.patch(f"{MODULE}.print_database_status")
@mock.patch(f"{MODULE}.assert_docker")
@mock.patch(f"{MODULE}.check_server_directory")
def test_status_command_prints_the_status(
    mock_check: Mock, mock_assert_docker: Mock, mock_print_status: Mock, tmp_path: Path
) -> None:
    status(directory=tmp_path)

    assert mock_check.call_args == mock.call(tmp_path)
    assert mock_assert_docker.call_count == 1
    assert mock_print_status.call_args == mock.call(tmp_path)
