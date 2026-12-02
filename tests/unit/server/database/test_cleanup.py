# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for `deepfellow server database cleanup`."""

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.common.defaults import MONGO_ROLLBACK_SERVICE
from deepfellow.common.docker import DockerError
from deepfellow.common.state import state
from deepfellow.server.database.cleanup import cleanup, cleanup_database
from deepfellow.server.utils.postgres_migration import MONGO_ROLLBACK_ENV

MODULE = "deepfellow.server.database.cleanup"


@pytest.fixture(autouse=True)
def default_snapshot_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the default snapshot directory, searched for reports of failed migrations, inside the test."""
    directory = tmp_path / "default-snapshots"
    monkeypatch.setattr(f"{MODULE}.DF_SERVER_SNAPSHOT_DIRECTORY", directory)
    return directory


def failed_report(directory: Path, name: str = "mongo-failed.archive") -> Path:
    """Write the report of a failed migration (its snapshot discarded) into `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    report = directory / f"{name}.report.txt"
    report.write_text("cutover refused")
    return report


@pytest.fixture
def snapshot_files(tmp_path: Path) -> list[Path]:
    """The snapshot `migrated_install` records, with its marker and report."""
    directory = tmp_path / "snapshots"
    directory.mkdir()
    files = [directory / name for name in ("mongo.archive", "mongo.archive.verified.json", "mongo.archive.report.txt")]
    for path in files:
        path.write_text("data")
    return files


@mock.patch(f"{MODULE}.remove_volume")
@mock.patch(f"{MODULE}.volume_exists_or_raise", return_value=True)
@mock.patch(f"{MODULE}.resolve_compose_volume_name", return_value="install_mongo")
@mock.patch(f"{MODULE}.echo")
def test_cleanup_database_removes_volume_snapshot_and_rollback_files(
    mock_echo: Mock,
    mock_resolve_volume_name: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    migrated_install: Path,
    snapshot_files: list[Path],
) -> None:
    mock_echo.confirm.return_value = True

    cleanup_database(migrated_install)

    assert mock_remove_volume.call_args == mock.call("install_mongo")
    assert not any(path.exists() for path in snapshot_files)
    assert not (migrated_install / MONGO_ROLLBACK_ENV).exists()
    assert not (migrated_install / MONGO_ROLLBACK_SERVICE).exists()
    warning = mock_echo.warning.call_args.args[0]
    assert "the MongoDB data volume 'install_mongo'" in warning
    assert snapshot_files[2].as_posix() in warning
    assert "no longer possible" in warning
    assert mock_echo.confirm.call_args == mock.call("Remove them?", default=False, ignore_yes=True)
    assert "no longer possible" in mock_echo.success.call_args.args[0]


@pytest.mark.parametrize(("non_interactive", "exit_code"), [(False, 0), (True, 1)])
@mock.patch(f"{MODULE}.remove_volume")
@mock.patch(f"{MODULE}.volume_exists_or_raise", return_value=True)
@mock.patch(f"{MODULE}.resolve_compose_volume_name", return_value="install_mongo")
@mock.patch(f"{MODULE}.echo")
def test_cleanup_database_declined_removes_nothing(
    mock_echo: Mock,
    mock_resolve_volume_name: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    non_interactive: bool,
    exit_code: int,
    migrated_install: Path,
    snapshot_files: list[Path],
) -> None:
    mock_echo.confirm.return_value = False
    state.non_interactive = non_interactive

    with pytest.raises(typer.Exit) as exc_info:
        cleanup_database(migrated_install)

    assert exc_info.value.exit_code == exit_code
    assert mock_remove_volume.call_count == 0
    assert all(path.exists() for path in snapshot_files)
    assert (migrated_install / MONGO_ROLLBACK_ENV).exists()


@mock.patch(f"{MODULE}.remove_volume")
@mock.patch(f"{MODULE}.volume_exists_or_raise", return_value=False)
@mock.patch(f"{MODULE}.resolve_compose_volume_name", return_value="install_mongo")
@mock.patch(f"{MODULE}.echo")
def test_cleanup_database_force_skips_question_and_missing_files(
    mock_echo: Mock,
    mock_resolve_volume_name: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    migrated_install: Path,
) -> None:
    cleanup_database(migrated_install, force=True)

    assert mock_echo.confirm.call_count == 0
    assert mock_remove_volume.call_count == 0
    assert "data volume" not in mock_echo.warning.call_args.args[0]
    assert not (migrated_install / MONGO_ROLLBACK_ENV).exists()


@mock.patch(f"{MODULE}.remove_volume")
@mock.patch(f"{MODULE}.kept_database_volumes", return_value=[])
@mock.patch(f"{MODULE}.recorded_snapshot", return_value=None)
@mock.patch(f"{MODULE}.echo")
def test_cleanup_database_of_external_mongo_without_snapshot_removes_rollback_files_only(
    mock_echo: Mock,
    mock_recorded_snapshot: Mock,
    mock_kept_volumes: Mock,
    mock_remove_volume: Mock,
    migrated_install: Path,
) -> None:
    cleanup_database(migrated_install, force=True)

    assert mock_remove_volume.call_count == 0
    assert not (migrated_install / MONGO_ROLLBACK_ENV).exists()


@mock.patch(f"{MODULE}.remove_volume", side_effect=DockerError("volume in use"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", return_value=True)
@mock.patch(f"{MODULE}.resolve_compose_volume_name", return_value="install_mongo")
@mock.patch(f"{MODULE}.echo")
def test_cleanup_database_keeps_files_when_volume_cannot_be_removed(
    mock_echo: Mock,
    mock_resolve_volume_name: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    migrated_install: Path,
    snapshot_files: list[Path],
) -> None:
    with pytest.raises(typer.Exit):
        cleanup_database(migrated_install, force=True)

    assert "nothing was removed" in mock_echo.error.call_args.args[0]
    assert all(path.exists() for path in snapshot_files)
    assert (migrated_install / MONGO_ROLLBACK_ENV).exists()


@pytest.mark.parametrize(("volume_name", "exists"), [(None, None), ("install_mongo", DockerError("daemon down"))])
@mock.patch(f"{MODULE}.remove_volume")
@mock.patch(f"{MODULE}.volume_exists_or_raise")
@mock.patch(f"{MODULE}.resolve_compose_volume_name")
@mock.patch(f"{MODULE}.echo")
def test_cleanup_database_refuses_when_volume_cannot_be_checked(
    mock_echo: Mock,
    mock_resolve_volume_name: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    volume_name: str | None,
    exists: Exception | None,
    migrated_install: Path,
) -> None:
    mock_resolve_volume_name.return_value = volume_name
    mock_volume_exists.side_effect = exists

    with pytest.raises(typer.Exit):
        cleanup_database(migrated_install, force=True)

    assert "Unable to check the MongoDB data volume" in mock_echo.error.call_args.args[0]
    assert mock_remove_volume.call_count == 0
    assert (migrated_install / MONGO_ROLLBACK_ENV).exists()


@mock.patch.object(Path, "unlink", autospec=True, side_effect=PermissionError("owned by root"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", return_value=False)
@mock.patch(f"{MODULE}.resolve_compose_volume_name", return_value="install_mongo")
@mock.patch(f"{MODULE}.echo")
def test_cleanup_database_only_warns_about_a_file_it_cannot_remove(
    mock_echo: Mock,
    mock_resolve_volume_name: Mock,
    mock_volume_exists: Mock,
    mock_unlink: Mock,
    migrated_install: Path,
    snapshot_files: list[Path],
) -> None:
    cleanup_database(migrated_install, force=True)

    assert "remove it by hand" in mock_echo.warning.call_args.args[0]
    assert mock_echo.success.call_count == 1


@mock.patch(f"{MODULE}.echo")
def test_cleanup_database_refused_while_on_mongo(mock_echo: Mock, mongo_install: Path) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        cleanup_database(mongo_install, force=True)

    assert exc_info.value.exit_code == 1
    assert "still uses MongoDB" in mock_echo.error.call_args.args[0]


@mock.patch(f"{MODULE}.echo")
def test_cleanup_database_has_nothing_to_do_without_kept_mongo(mock_echo: Mock, migrated_install: Path) -> None:
    (migrated_install / MONGO_ROLLBACK_ENV).unlink()

    cleanup_database(migrated_install)

    assert "Nothing to clean up" in mock_echo.info.call_args.args[0]
    assert mock_echo.confirm.call_count == 0


@pytest.mark.parametrize("force", [True, False])
@mock.patch(f"{MODULE}.cleanup_database")
@mock.patch(f"{MODULE}.assert_docker")
@mock.patch(f"{MODULE}.check_server_directory")
def test_cleanup_command_delegates_force_flag(
    mock_check: Mock, mock_assert_docker: Mock, mock_cleanup_database: Mock, force: bool, tmp_path: Path
) -> None:
    cleanup(directory=tmp_path, force=force, snapshot_dir=Path("~/snapshots"))

    assert mock_check.call_args == mock.call(tmp_path)
    assert mock_assert_docker.call_count == 1
    assert mock_cleanup_database.call_args == mock.call(tmp_path, force=force, snapshot_dir=Path.home() / "snapshots")


@mock.patch(f"{MODULE}.remove_volume")
@mock.patch(f"{MODULE}.volume_exists_or_raise", return_value=True)
@mock.patch(f"{MODULE}.resolve_compose_volume_name", return_value="install_mongo")
@mock.patch(f"{MODULE}.echo")
def test_cleanup_database_also_removes_reports_of_failed_migrations(
    mock_echo: Mock,
    mock_resolve_volume_name: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    migrated_install: Path,
    snapshot_files: list[Path],
    default_snapshot_dir: Path,
) -> None:
    next_to_snapshot = failed_report(snapshot_files[0].parent)
    in_default_dir = failed_report(default_snapshot_dir)

    cleanup_database(migrated_install, force=True)

    assert not next_to_snapshot.exists()
    assert not in_default_dir.exists()
    warning = mock_echo.warning.call_args.args[0]
    assert warning.startswith(
        "This removes what the migration kept for a rollback and the reports of failed migrations:"
    )
    assert in_default_dir.as_posix() in warning


@pytest.mark.parametrize("given_dir", [True, False])
@mock.patch(f"{MODULE}.remove_volume")
@mock.patch(f"{MODULE}.echo")
def test_cleanup_database_on_mongo_removes_only_reports_of_failed_migrations(
    mock_echo: Mock,
    mock_remove_volume: Mock,
    given_dir: bool,
    mongo_install: Path,
    default_snapshot_dir: Path,
    tmp_path: Path,
) -> None:
    snapshot_dir = tmp_path / "other-snapshots" if given_dir else default_snapshot_dir
    report = failed_report(snapshot_dir)
    mock_echo.confirm.return_value = True

    cleanup_database(mongo_install, snapshot_dir=snapshot_dir if given_dir else None)

    assert not report.exists()
    assert mock_remove_volume.call_count == 0
    assert mock_echo.warning.call_args.args[0] == (
        f"This removes the reports of failed migrations:\n  {report.as_posix()}"
    )
    assert mock_echo.success.call_args == mock.call("Removed.")
    assert mock_echo.error.call_count == 0


@mock.patch(f"{MODULE}.echo")
def test_cleanup_database_on_postgres_without_kept_mongo_removes_failed_reports(
    mock_echo: Mock, migrated_install: Path, default_snapshot_dir: Path
) -> None:
    (migrated_install / MONGO_ROLLBACK_ENV).unlink()
    report = failed_report(default_snapshot_dir)

    cleanup_database(migrated_install, force=True)

    assert not report.exists()
    assert mock_echo.success.call_args == mock.call("Removed.")
