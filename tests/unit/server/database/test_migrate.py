# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for `deepfellow server database migrate`."""

from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock, Mock

import pytest
import typer

from deepfellow.common.config import read_env_file, save_env_file
from deepfellow.common.defaults import DF_POSTGRES_DB, DF_POSTGRES_URL, MIGRATION_IMAGE_PIN_ENV
from deepfellow.common.docker import load_compose_file, save_compose_file
from deepfellow.common.exceptions import DockerNetworkError
from deepfellow.common.state import state
from deepfellow.server.database.migrate import (
    DRIFT_ADVICE,
    NOT_EMPTY_ADVICE,
    UNMAPPABLE_ADVICE,
    MigrationOptions,
    SnapshotSpace,
    _Migration,
    choose_postgres,
    migrate,
    migrate_database,
    preflight,
    run_migration,
    snapshot_space,
)
from deepfellow.server.utils.postgres_migration import (
    EXIT_REFUSED,
    EXTERNAL_POSTGRES_SETUP,
    MONGO_ROLLBACK_ENV,
    POSTGRES_ROLLBACK_ENV,
    POSTGRES_WRITTEN_MARKER,
    MigrationError,
    MigrationStepError,
    mark_postgres_written,
)

LOCAL_POSTGRES_ENV = {
    "DF_POSTGRES_URL": "postgres:5432",
    "DF_POSTGRES_USER": "pg-user",
    "DF_POSTGRES_PASSWORD": "pg-password",
    "DF_POSTGRES_DB": "deepfellow",
    "DF_POSTGRES_PORT": "5432",
}

MODULE = "deepfellow.server.database.migrate"
_REAL_UNLINK = Path.unlink


def _unlink_refusing_reports(path: Path, missing_ok: bool = False) -> None:
    """`Path.unlink`, except that a migration report can't be deleted."""
    if path.name.endswith(".report.txt"):
        raise PermissionError("owned by root")
    _REAL_UNLINK(path, missing_ok=missing_ok)


@pytest.fixture
def docker_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    """Mock every step that runs Docker; the install files are rewritten for real."""
    archive = tmp_path / "snapshots" / "mongo-20260101T000000Z.archive"
    mocks: dict[str, Mock] = {
        "configure_postgres": MagicMock(return_value=LOCAL_POSTGRES_ENV),
        "is_legacy_mongo_install": MagicMock(return_value=False),
        "assert_image_supports_migration": MagicMock(return_value=True),
        "mongo_data_size": MagicMock(return_value=1024),
        "prepare_source": MagicMock(),
        "stop_server_services": MagicMock(),
        "start_services": MagicMock(),
        "take_snapshot": MagicMock(return_value=archive),
        "rehearse_migration": MagicMock(),
        "run_cutover": MagicMock(),
        "remove_service_container": MagicMock(),
        "start_server": MagicMock(),
        "echo": MagicMock(),
    }
    for name, mocked in mocks.items():
        module = "deepfellow.server.utils.postgres_migration" if name == "configure_postgres" else MODULE
        monkeypatch.setattr(f"{module}.{name}", mocked)
    mocks["echo"].confirm.return_value = True
    return mocks


def test_migrate_database_success_leaves_no_mongo_service_or_variables(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    compose = load_compose_file(mongo_install / "compose.yaml")
    assert "mongo" not in compose["services"]
    assert "postgres" in compose["services"]
    env = read_env_file(mongo_install / ".env")
    assert env["DF_DB_BACKEND"] == "postgres"
    assert not [key for key in env if key.startswith("DF_MONGO_")]
    assert (mongo_install / MONGO_ROLLBACK_ENV).is_file()
    assert docker_steps["start_services"].call_args == mock.call(mongo_install, ["mongo", "postgres"])
    assert docker_steps["remove_service_container"].call_args == mock.call(mongo_install, "mongo")
    assert docker_steps["start_server"].call_args == mock.call(mongo_install)
    archive = docker_steps["take_snapshot"].return_value
    report = archive.with_name(f"{archive.name}.report.txt")
    assert docker_steps["prepare_source"].call_args == mock.call(mongo_install)
    assert docker_steps["rehearse_migration"].call_args == mock.call(mongo_install, False, report)
    assert docker_steps["run_cutover"].call_args == mock.call(mongo_install, archive, False, False, False, report)
    kept = read_env_file(mongo_install / MONGO_ROLLBACK_ENV)
    assert kept["DF_MONGO_SNAPSHOT"] == archive.as_posix()
    infos = [call.args[0] for call in docker_steps["echo"].info.call_args_list]
    assert infos[1] == "[1/9] Adding PostgreSQL"
    assert infos[-1] == "[9/9] Starting DeepFellow Server"
    summary = infos[-2]
    assert "mongo-20260101T000000Z.archive" in summary
    assert report.as_posix() in summary
    assert "deepfellow server database rollback" in summary
    assert "deepfellow server database cleanup" in summary


def test_migrate_database_passes_cutover_options(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    migrate_database(mongo_install, allow_drift=True, skip_unmappable=True, snapshot_dir=tmp_path / "snapshots")

    assert docker_steps["rehearse_migration"].call_args.args[:2] == (mongo_install, True)
    assert docker_steps["run_cutover"].call_args.args[2:5] == (True, True, False)


def test_migrate_database_refuses_install_already_on_postgres(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    env_file = mongo_install / ".env"
    env_file.write_text(env_file.read_text() + "DF_DB_BACKEND=postgres\n")
    compose_before = (mongo_install / "compose.yaml").read_text()

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install)

    assert "already uses postgres" in docker_steps["echo"].error.call_args.args[0]
    assert (mongo_install / "compose.yaml").read_text() == compose_before
    assert docker_steps["stop_server_services"].call_count == 0


def test_migrate_database_refuses_old_image_and_changes_nothing(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["assert_image_supports_migration"].side_effect = MigrationError("run `deepfellow server update`")
    compose_before = (mongo_install / "compose.yaml").read_text()
    env_before = (mongo_install / ".env").read_text()

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install)

    assert docker_steps["echo"].error.call_args == mock.call("run `deepfellow server update`")
    assert (mongo_install / "compose.yaml").read_text() == compose_before
    assert (mongo_install / ".env").read_text() == env_before
    assert docker_steps["echo"].confirm.call_count == 0


def test_migrate_database_declined_changes_nothing(docker_steps: dict[str, Mock], mongo_install: Path) -> None:
    docker_steps["echo"].confirm.return_value = False
    compose_before = (mongo_install / "compose.yaml").read_text()

    with pytest.raises(typer.Exit) as exc_info:
        migrate_database(mongo_install)

    assert exc_info.value.exit_code == 0
    assert (mongo_install / "compose.yaml").read_text() == compose_before
    assert docker_steps["stop_server_services"].call_count == 0
    assert docker_steps["echo"].confirm.call_args.kwargs == {"default": False}


def test_migrate_database_non_interactive_without_yes_exits_nonzero(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["echo"].confirm.return_value = False
    state.non_interactive = True
    try:
        with pytest.raises(typer.Exit) as exc_info:
            migrate_database(mongo_install)
    finally:
        state.non_interactive = False

    assert exc_info.value.exit_code == 1
    assert docker_steps["stop_server_services"].call_count == 0


@pytest.mark.parametrize("error", [OSError("read-only"), DockerNetworkError("no network")])
def test_migrate_database_restores_install_on_unexpected_step_error(
    docker_steps: dict[str, Mock], mongo_install: Path, error: Exception
) -> None:
    docker_steps["take_snapshot"].side_effect = error

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install)

    assert "postgres" not in load_compose_file(mongo_install / "compose.yaml")["services"]
    assert read_env_file(mongo_install / ".env")["DF_DB_BACKEND"] == "mongo"


@pytest.mark.parametrize(
    ("failing_step", "error"),
    [
        ("take_snapshot", MigrationStepError("snapshot check", 1)),
        ("rehearse_migration", MigrationStepError("dry run", 1)),
        ("run_cutover", MigrationStepError("cutover", 1)),
        ("start_services", MigrationError("Unable to start mongo, postgres.")),
    ],
)
def test_migrate_database_failed_step_restores_mongo_only_install(
    docker_steps: dict[str, Mock], mongo_install: Path, failing_step: str, error: MigrationError
) -> None:
    docker_steps[failing_step].side_effect = error
    compose_before = load_compose_file(mongo_install / "compose.yaml")

    with pytest.raises(typer.Exit) as exc_info:
        migrate_database(mongo_install)

    assert exc_info.value.exit_code == 1
    compose = load_compose_file(mongo_install / "compose.yaml")
    assert set(compose["services"]) == set(compose_before["services"])
    assert compose["services"]["server"]["depends_on"] == compose_before["services"]["server"]["depends_on"]
    env = read_env_file(mongo_install / ".env")
    assert env["DF_DB_BACKEND"] == "mongo"
    assert env["DF_MONGO_PASSWORD"] == "app-password"
    assert not [key for key in env if key.startswith("DF_POSTGRES_")]
    assert not (mongo_install / MONGO_ROLLBACK_ENV).exists()
    assert docker_steps["remove_service_container"].call_args == mock.call(mongo_install, "postgres")
    assert docker_steps["echo"].error.call_args == mock.call(str(error))
    # The operator was offered to start the server again, and accepted.
    assert docker_steps["start_server"].call_args == mock.call(mongo_install)


@mock.patch(f"{MODULE}.remove_postgres", side_effect=OSError("No space left on device"))
def test_migrate_database_failed_restore_explains_recovery_and_leaves_server_stopped(
    mock_remove_postgres: Mock, docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["rehearse_migration"].side_effect = MigrationStepError("dry run", 1)

    with pytest.raises(typer.Exit) as exc_info:
        migrate_database(mongo_install)

    assert exc_info.value.exit_code == 1
    assert docker_steps["echo"].error.call_args == mock.call(
        "The install couldn't be switched back to MongoDB only: No space left on device"
    )
    assert "DF_DB_BACKEND=mongo" in docker_steps["echo"].info.call_args.args[0]
    assert docker_steps["start_server"].call_count == 0


def test_migrate_database_refused_cutover_gives_drift_and_not_empty_advice(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["run_cutover"].side_effect = MigrationStepError("cutover", 1)

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install)

    assert mock.call(DRIFT_ADVICE) in docker_steps["echo"].info.call_args_list
    assert mock.call(NOT_EMPTY_ADVICE) in docker_steps["echo"].info.call_args_list


def test_migrate_database_refused_cutover_with_allow_drift_gives_only_not_empty_advice(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["run_cutover"].side_effect = MigrationStepError("cutover", 1)

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install, allow_drift=True)

    assert mock.call(DRIFT_ADVICE) not in docker_steps["echo"].info.call_args_list
    assert mock.call(NOT_EMPTY_ADVICE) in docker_steps["echo"].info.call_args_list


def test_migrate_database_refused_dry_run_gives_skip_unmappable_advice(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["rehearse_migration"].side_effect = MigrationStepError("dry run", 1)

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install)

    assert mock.call(UNMAPPABLE_ADVICE) in docker_steps["echo"].info.call_args_list
    assert mock.call(DRIFT_ADVICE) not in docker_steps["echo"].info.call_args_list


def test_migrate_database_refused_dry_run_with_skip_unmappable_gives_no_advice(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["rehearse_migration"].side_effect = MigrationStepError("dry run", 1)

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install, skip_unmappable=True)

    assert mock.call(UNMAPPABLE_ADVICE) not in docker_steps["echo"].info.call_args_list


def test_migrate_database_cutover_that_could_not_run_gives_no_refusal_advice(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["run_cutover"].side_effect = MigrationStepError("cutover", 2)

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install)

    assert mock.call(DRIFT_ADVICE) not in docker_steps["echo"].info.call_args_list
    assert mock.call(NOT_EMPTY_ADVICE) not in docker_steps["echo"].info.call_args_list


def test_migrate_database_after_rollback_asks_to_wipe_postgres_and_passes_it_to_cutover(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    (mongo_install / POSTGRES_ROLLBACK_ENV).write_text("DF_POSTGRES_USER=pg-user\n")
    mark_postgres_written(mongo_install, DF_POSTGRES_URL, DF_POSTGRES_DB)

    migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    wipe_question = docker_steps["echo"].confirm.call_args_list[2]
    assert wipe_question == mock.call(
        "Delete the data PostgreSQL holds and migrate again?", default=False, ignore_yes=True
    )
    assert docker_steps["run_cutover"].call_args.args[4] is True


def test_migrate_database_after_rollback_declined_wipe_changes_nothing(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    (mongo_install / POSTGRES_ROLLBACK_ENV).write_text("DF_POSTGRES_USER=pg-user\n")
    mark_postgres_written(mongo_install, DF_POSTGRES_URL, DF_POSTGRES_DB)
    docker_steps["echo"].confirm.side_effect = [True, True, False]
    compose_before = load_compose_file(mongo_install / "compose.yaml")

    with pytest.raises(typer.Exit) as exc_info:
        migrate_database(mongo_install)

    # A person declined: not an error (e.g. for `server update`, which offers the migration after updating).
    assert exc_info.value.exit_code == 0
    assert load_compose_file(mongo_install / "compose.yaml") == compose_before
    assert docker_steps["stop_server_services"].call_count == 0
    assert docker_steps["run_cutover"].call_count == 0


def test_migrate_database_after_rollback_non_interactive_without_wipe_flag_exits_nonzero(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    (mongo_install / POSTGRES_ROLLBACK_ENV).write_text("DF_POSTGRES_USER=pg-user\n")
    mark_postgres_written(mongo_install, DF_POSTGRES_URL, DF_POSTGRES_DB)
    docker_steps["echo"].confirm.side_effect = [True, True, False]
    state.non_interactive = True

    with pytest.raises(typer.Exit) as exc_info:
        migrate_database(mongo_install)

    assert exc_info.value.exit_code == 1
    assert docker_steps["run_cutover"].call_count == 0


@mock.patch(f"{MODULE}.check_external_postgres")
def test_migrate_database_marker_of_another_database_doesnt_ask_to_wipe(
    mock_check_external_postgres: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    (mongo_install / POSTGRES_ROLLBACK_ENV).write_text("DF_POSTGRES_USER=pg-user\n")
    mark_postgres_written(mongo_install, DF_POSTGRES_URL, DF_POSTGRES_DB)
    docker_steps["configure_postgres"].return_value = {
        **LOCAL_POSTGRES_ENV,
        "DF_POSTGRES_URL": "db.corp:5432",
        "DF_POSTGRES_DB": "shared",
    }

    migrate_database(
        mongo_install,
        snapshot_dir=tmp_path / "snapshots",
        postgres_url="db.corp:5432",
        postgres_database_name="shared",
    )

    assert docker_steps["echo"].confirm.call_count == 1
    assert docker_steps["run_cutover"].call_args.args[4] is False


def test_migrate_database_refused_cutover_on_another_database_gives_not_empty_advice(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    (mongo_install / POSTGRES_ROLLBACK_ENV).write_text("DF_POSTGRES_USER=pg-user\n")
    mark_postgres_written(mongo_install, DF_POSTGRES_URL, DF_POSTGRES_DB)
    docker_steps["configure_postgres"].return_value = {**LOCAL_POSTGRES_ENV, "DF_POSTGRES_DB": "other"}
    docker_steps["run_cutover"].side_effect = MigrationStepError("cutover", EXIT_REFUSED)

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots", postgres_database_name="other")

    assert mock.call(NOT_EMPTY_ADVICE) in docker_steps["echo"].info.call_args_list


@mock.patch(f"{MODULE}.check_external_postgres")
def test_migrate_database_wipe_agreed_isnt_applied_to_another_database_given_at_prompt(
    mock_check_external_postgres: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    (mongo_install / POSTGRES_ROLLBACK_ENV).write_text("DF_POSTGRES_URL=db.corp:5432\nDF_POSTGRES_DB=shared\n")
    mark_postgres_written(mongo_install, "db.corp:5432", "shared")
    docker_steps["configure_postgres"].return_value = {
        **LOCAL_POSTGRES_ENV,
        "DF_POSTGRES_URL": "db.corp:5432",
        "DF_POSTGRES_DB": "typed-at-prompt",
    }
    # Migrate now, not a local PostgreSQL (the external one again), and delete what it holds.
    docker_steps["echo"].confirm.side_effect = [True, False, True]

    migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    questions = [call.args[0] for call in docker_steps["echo"].confirm.call_args_list]
    assert "Delete the data PostgreSQL holds and migrate again?" in questions
    assert docker_steps["run_cutover"].call_args.args[4] is False


def test_migrate_database_cutover_marks_the_database_it_writes_to(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    docker_steps["configure_postgres"].return_value = {**LOCAL_POSTGRES_ENV, "DF_POSTGRES_DB": "other"}
    docker_steps["run_cutover"].side_effect = MigrationStepError("cutover", 2)

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots", postgres_database_name="other")

    marker = read_env_file(mongo_install / POSTGRES_WRITTEN_MARKER)
    assert marker == {"DF_POSTGRES_URL": DF_POSTGRES_URL, "DF_POSTGRES_DB": "other"}


def test_migrate_database_wipe_flag_skips_wipe_question(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    (mongo_install / POSTGRES_ROLLBACK_ENV).write_text("DF_POSTGRES_USER=pg-user\n")
    mark_postgres_written(mongo_install, DF_POSTGRES_URL, DF_POSTGRES_DB)

    migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots", wipe_postgres=True)

    # The migration and the local PostgreSQL only.
    assert docker_steps["echo"].confirm.call_count == 2
    assert docker_steps["run_cutover"].call_args.args[4] is True


@mock.patch(f"{MODULE}.switch_to_postgres_only")
def test_migrate_database_failed_switch_after_cutover_restores_mongo_install(
    mock_switch: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    mock_switch.side_effect = OSError("read-only file system")

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    assert "read-only file system" in docker_steps["echo"].error.call_args.args[0]
    assert read_env_file(mongo_install / ".env")["DF_DB_BACKEND"] == "mongo"
    assert "postgres" not in load_compose_file(mongo_install / "compose.yaml")["services"]
    assert (mongo_install / POSTGRES_WRITTEN_MARKER).is_file()
    assert docker_steps["start_server"].call_count == 1


@mock.patch(f"{MODULE}.switch_to_postgres_only", side_effect=KeyboardInterrupt)
def test_migrate_database_interrupted_switch_after_cutover_exits_130(
    mock_switch: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    assert exc_info.value.exit_code == 130
    assert read_env_file(mongo_install / ".env")["DF_DB_BACKEND"] == "mongo"
    assert docker_steps["start_server"].call_count == 1


def test_migrate_database_refuses_legacy_mongo_install(docker_steps: dict[str, Mock], mongo_install: Path) -> None:
    docker_steps["is_legacy_mongo_install"].return_value = True

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install)

    assert "deepfellow server update" in docker_steps["echo"].error.call_args.args[0]
    assert docker_steps["assert_image_supports_migration"].call_count == 0


def test_migrate_database_stale_postgres_volume_declined_keeps_mongo_install(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["configure_postgres"].side_effect = typer.Exit(1)
    docker_steps["echo"].confirm.side_effect = [True, True, False]
    services_before = set(load_compose_file(mongo_install / "compose.yaml")["services"])

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install)

    assert set(load_compose_file(mongo_install / "compose.yaml")["services"]) == services_before
    assert read_env_file(mongo_install / ".env")["DF_DB_BACKEND"] == "mongo"
    assert docker_steps["remove_service_container"].call_count == 0
    assert docker_steps["start_server"].call_count == 0


def test_migrate_database_reports_server_that_does_not_start_again(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["take_snapshot"].side_effect = MigrationStepError("snapshot", 2)
    docker_steps["start_server"].side_effect = typer.Exit(1)

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install)

    assert "deepfellow server start" in docker_steps["echo"].error.call_args.args[0]


def test_migrate_database_interrupted_restores_mongo_install(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["rehearse_migration"].side_effect = KeyboardInterrupt
    docker_steps["run_cutover"].side_effect = AssertionError("must not run")

    with pytest.raises(typer.Exit) as exc_info:
        migrate_database(mongo_install, allow_drift=True)

    assert exc_info.value.exit_code == 130
    assert read_env_file(mongo_install / ".env")["DF_DB_BACKEND"] == "mongo"
    assert "postgres" not in load_compose_file(mongo_install / "compose.yaml")["services"]


def test_migrate_database_with_external_mongo_removes_no_container(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    compose = load_compose_file(mongo_install / "compose.yaml")
    del compose["services"]["mongo"]
    save_compose_file(compose, mongo_install / "compose.yaml", quiet=True)

    migrate_database(mongo_install)

    assert docker_steps["remove_service_container"].call_count == 0
    assert docker_steps["start_services"].call_args == mock.call(mongo_install, ["postgres"])


@mock.patch(f"{MODULE}.migrate_database")
@mock.patch(f"{MODULE}.assert_docker")
@mock.patch(f"{MODULE}.check_server_directory")
def test_migrate_command_passes_options(
    mock_check: Mock, mock_assert_docker: Mock, mock_migrate_database: Mock, tmp_path: Path
) -> None:
    migrate(
        directory=tmp_path,
        allow_drift=True,
        skip_unmappable=False,
        snapshot_dir=Path("snapshots"),
        postgres_url="pg.example:5432",
        postgres_port=5433,
        postgres_database_name="pg-db",
        postgres_username="pg-user",
        postgres_password="pg-password",
        wipe_postgres=True,
    )

    assert mock_check.call_args == mock.call(tmp_path)
    assert mock_migrate_database.call_args == mock.call(
        tmp_path,
        allow_drift=True,
        skip_unmappable=False,
        snapshot_dir=Path("snapshots").absolute(),
        postgres_url="pg.example:5432",
        postgres_port=5433,
        postgres_database_name="pg-db",
        postgres_username="pg-user",
        postgres_password="pg-password",
        wipe_postgres=True,
    )


@mock.patch(f"{MODULE}.migrate_database")
@mock.patch(f"{MODULE}.assert_docker")
@mock.patch(f"{MODULE}.check_server_directory")
def test_migrate_command_delegates_defaults(
    mock_check: Mock, mock_assert_docker: Mock, mock_migrate_database: Mock, tmp_path: Path
) -> None:
    migrate(
        directory=tmp_path,
        allow_drift=False,
        skip_unmappable=False,
        snapshot_dir=Path("snapshots"),
        postgres_url="",
        postgres_port=5432,
        postgres_database_name="deepfellow",
        postgres_username="",
        postgres_password="",
        wipe_postgres=False,
    )

    assert mock_assert_docker.call_count == 1
    assert mock_migrate_database.call_count == 1
    assert mock_migrate_database.call_args == mock.call(
        tmp_path,
        allow_drift=False,
        skip_unmappable=False,
        snapshot_dir=Path("snapshots").absolute(),
        postgres_url="",
        postgres_port=5432,
        postgres_database_name="deepfellow",
        postgres_username="",
        postgres_password="",
        wipe_postgres=False,
    )


def test_migrate_database_failed_dry_run_doesnt_ask_to_wipe_on_retry(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    docker_steps["rehearse_migration"].side_effect = MigrationStepError("dry run", 1)
    with pytest.raises(typer.Exit):
        migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")
    docker_steps["rehearse_migration"].side_effect = None
    docker_steps["echo"].confirm.reset_mock()

    migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    questions = [call.args[0] for call in docker_steps["echo"].confirm.call_args_list]
    assert "Delete the data PostgreSQL holds and migrate again?" not in questions
    assert docker_steps["run_cutover"].call_args.args[4] is False


def test_migrate_database_failed_cutover_marks_postgres_written(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    docker_steps["run_cutover"].side_effect = MigrationStepError("cutover", 2)

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    assert (mongo_install / POSTGRES_WRITTEN_MARKER).is_file()


def test_migrate_database_failure_before_stopping_doesnt_offer_to_start_server(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["configure_postgres"].side_effect = typer.BadParameter("placeholder password")

    with pytest.raises(typer.BadParameter):
        migrate_database(mongo_install)

    questions = [call.args[0] for call in docker_steps["echo"].confirm.call_args_list]
    assert "Start DeepFellow Server again?" not in questions
    assert docker_steps["stop_server_services"].call_count == 0
    assert docker_steps["start_server"].call_count == 0


@mock.patch(f"{MODULE}.discard_snapshot")
def test_migrate_database_failure_after_snapshot_discards_it(
    mock_discard_snapshot: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    docker_steps["rehearse_migration"].side_effect = MigrationStepError("dry run", 1)

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    assert mock_discard_snapshot.call_count == 1
    assert mock_discard_snapshot.call_args == mock.call(docker_steps["take_snapshot"].return_value)


@mock.patch(f"{MODULE}.discard_snapshot")
def test_migrate_database_success_keeps_snapshot(
    mock_discard_snapshot: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    assert mock_discard_snapshot.call_count == 0


@mock.patch("deepfellow.common.disk.shutil.disk_usage")
@mock.patch(f"{MODULE}.mongo_data_size", return_value=1000)
@mock.patch(f"{MODULE}.echo")
def test_preflight_refuses_with_the_bytes_missing(
    mock_echo: Mock, mock_data_size: Mock, mock_disk_usage: Mock, tmp_path: Path
) -> None:
    mock_disk_usage.return_value = Mock(free=1500)

    with pytest.raises(MigrationError, match="500 bytes"):
        preflight(tmp_path, tmp_path / "missing" / "snapshots", previous_image="deepfellow-server:1.0.0")

    assert mock_disk_usage.call_args == mock.call(tmp_path)
    summary = mock_echo.info.call_args.args[0]
    assert "MongoDB data: 1000 B" in summary
    assert "need 2.0 KiB" in summary
    assert "stopped for the whole migration" in summary
    assert "The previous version (deepfellow-server:1.0.0) and the MongoDB data are kept" in summary


@mock.patch("deepfellow.common.disk.shutil.disk_usage", return_value=Mock(free=2000))
@mock.patch(f"{MODULE}.mongo_data_size", return_value=1000)
@mock.patch(f"{MODULE}.echo")
def test_preflight_with_previous_image_says_how_to_recover_from_a_hard_stop(
    mock_echo: Mock, mock_data_size: Mock, mock_disk_usage: Mock, tmp_path: Path
) -> None:
    preflight(tmp_path, tmp_path, previous_image="deepfellow-server:1.0.0")

    summary = mock_echo.info.call_args.args[0]
    assert "power loss, kill -9" in summary
    assert "`deepfellow server update` runs again" in summary
    assert f"DF_SERVER_IMAGE=deepfellow-server:1.0.0 in {(tmp_path / '.env').as_posix()}" in summary


@mock.patch("deepfellow.common.disk.shutil.disk_usage", return_value=Mock(free=2000))
@mock.patch(f"{MODULE}.mongo_data_size", return_value=1000)
@mock.patch(f"{MODULE}.echo")
def test_preflight_with_previous_image_older_than_0_42_keeps_0_42_for_rollback(
    mock_echo: Mock, mock_data_size: Mock, mock_disk_usage: Mock, tmp_path: Path
) -> None:
    preflight(tmp_path, tmp_path, previous_image="deepfellow-server:v0.40.0")

    summary = mock_echo.info.call_args.args[0]
    assert "The previous version (deepfellow-server:v0.40.0) misreads the MongoDB data" in summary
    assert "so deepfellow-server:v0.42.0, the last version that runs on MongoDB, and the MongoDB data" in summary
    assert f"DF_SERVER_IMAGE=deepfellow-server:v0.42.0 in {(tmp_path / '.env').as_posix()}" in summary


@mock.patch("deepfellow.common.disk.shutil.disk_usage", return_value=Mock(free=2000))
@mock.patch(f"{MODULE}.mongo_data_size", return_value=1000)
@mock.patch(f"{MODULE}.echo")
def test_preflight_without_previous_image_gives_no_recovery_advice(
    mock_echo: Mock, mock_data_size: Mock, mock_disk_usage: Mock, tmp_path: Path
) -> None:
    preflight(tmp_path, tmp_path)

    summary = mock_echo.info.call_args.args[0]
    assert "power loss" not in summary
    assert "DF_SERVER_IMAGE=" not in summary


@mock.patch("deepfellow.common.disk.shutil.disk_usage")
@mock.patch(f"{MODULE}.mongo_data_size", return_value=1000)
@mock.patch(f"{MODULE}.echo")
def test_preflight_passes_with_twice_the_data_free(
    mock_echo: Mock, mock_data_size: Mock, mock_disk_usage: Mock, tmp_path: Path
) -> None:
    mock_disk_usage.return_value = Mock(free=2000)

    preflight(tmp_path, tmp_path)

    assert "The MongoDB data is kept for a rollback" in mock_echo.info.call_args.args[0]


def test_migrate_database_refused_by_preflight_changes_nothing(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["mongo_data_size"].side_effect = MigrationError("Unable to find out the size of the MongoDB data.")

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install)

    assert docker_steps["echo"].error.call_args.args[0] == "Unable to find out the size of the MongoDB data."
    assert docker_steps["echo"].confirm.call_count == 0
    assert docker_steps["stop_server_services"].call_count == 0


def test_migrate_database_on_image_without_prepare_source_skips_it(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    docker_steps["assert_image_supports_migration"].return_value = False

    migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    assert docker_steps["prepare_source"].call_count == 0
    infos = [call.args[0] for call in docker_steps["echo"].info.call_args_list]
    assert "[8/8] Starting DeepFellow Server" in infos


def test_migrate_database_failure_after_prepare_source_says_what_changed_in_mongo(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    docker_steps["take_snapshot"].side_effect = MigrationStepError("snapshot", 2)

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    assert "except the pending MongoDB migrations" in docker_steps["echo"].warning.call_args.args[0]


def test_migrate_database_failed_cutover_keeps_and_prints_its_report(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    def failing_cutover(*args: object) -> None:
        report = args[5]
        assert isinstance(report, Path)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("cutover refused\n")
        raise MigrationStepError("cutover", 1)

    docker_steps["run_cutover"].side_effect = failing_cutover
    archive = docker_steps["take_snapshot"].return_value
    report = archive.with_name(f"{archive.name}.report.txt")

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    assert report.read_text() == "cutover refused\n"
    info = docker_steps["echo"].info.call_args_list[-1].args[0]
    assert f"Report of the dry run and the cutover: {report.as_posix()}" in info
    assert f"`deepfellow server database cleanup --snapshot-dir {(tmp_path / 'snapshots').as_posix()}`" in info


@mock.patch(f"{MODULE}.run")
def test_run_migration_pins_and_pulls_the_new_image_first(
    mock_run: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    save_env_file(mongo_install / ".env", {"DF_SERVER_IMAGE": "deepfellow-server:1.0.0"}, quiet=True)
    finish = Mock()

    run_migration(
        mongo_install,
        MigrationOptions(snapshot_dir=tmp_path / "snapshots"),
        prepare=True,
        new_image="deepfellow-server:2.0.0",
        finish=finish,
    )

    assert read_env_file(mongo_install / ".env")["DF_SERVER_IMAGE"] == "deepfellow-server:2.0.0"
    assert mock_run.call_args == mock.call(
        ["docker", "compose", "pull", "server", "nightshift"], cwd=mongo_install, raises=MigrationError
    )
    assert read_env_file(mongo_install / MONGO_ROLLBACK_ENV)["DF_SERVER_IMAGE"] == "deepfellow-server:1.0.0"
    assert finish.call_args == mock.call(mongo_install)
    infos = [call.args[0] for call in docker_steps["echo"].info.call_args_list]
    assert infos[0] == "[1/10] Pulling and pinning the new image deepfellow-server:2.0.0"
    assert infos[-1] == "[10/10] Starting DeepFellow Server on the new image"
    assert "and to the previous version" in infos[-2]
    assert docker_steps["start_server"].call_count == 0


@mock.patch(f"{MODULE}.run")
def test_run_migration_failure_pins_the_previous_image_again_and_starts_it(
    mock_run: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    save_env_file(mongo_install / ".env", {"DF_SERVER_IMAGE": "deepfellow-server:1.0.0"}, quiet=True)
    docker_steps["run_cutover"].side_effect = MigrationStepError("cutover", 2)
    finish = Mock()

    with pytest.raises(typer.Exit):
        run_migration(
            mongo_install,
            MigrationOptions(snapshot_dir=tmp_path / "snapshots"),
            prepare=True,
            new_image="deepfellow-server:2.0.0",
            pull=False,
            finish=finish,
        )

    env = read_env_file(mongo_install / ".env")
    assert env["DF_SERVER_IMAGE"] == "deepfellow-server:1.0.0"
    assert env["DF_DB_BACKEND"] == "mongo"
    assert mock_run.call_count == 0
    assert finish.call_count == 0
    assert docker_steps["start_server"].call_args == mock.call(mongo_install)


@mock.patch(f"{MODULE}.remove_postgres", side_effect=OSError("No space left on device"))
@mock.patch(f"{MODULE}.run")
def test_run_migration_failed_restore_tells_to_pin_the_previous_image(
    mock_run: Mock, mock_remove_postgres: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    save_env_file(mongo_install / ".env", {"DF_SERVER_IMAGE": "deepfellow-server:1.0.0"}, quiet=True)
    docker_steps["rehearse_migration"].side_effect = MigrationStepError("dry run", 1)

    with pytest.raises(typer.Exit):
        run_migration(
            mongo_install,
            MigrationOptions(snapshot_dir=tmp_path / "snapshots"),
            prepare=True,
            new_image="deepfellow-server:2.0.0",
        )

    assert "DF_SERVER_IMAGE=deepfellow-server:1.0.0" in docker_steps["echo"].info.call_args.args[0]
    assert docker_steps["start_server"].call_count == 0


def test_run_migration_from_a_release_older_than_0_42_records_0_42_for_rollback(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    save_env_file(mongo_install / ".env", {"DF_SERVER_IMAGE": "deepfellow-server:v0.40.0"}, quiet=True)

    run_migration(
        mongo_install,
        MigrationOptions(snapshot_dir=tmp_path / "snapshots"),
        prepare=True,
        new_image="deepfellow-server:v0.43.0",
        pull=False,
        finish=Mock(),
    )

    assert read_env_file(mongo_install / MONGO_ROLLBACK_ENV)["DF_SERVER_IMAGE"] == "deepfellow-server:v0.42.0"


def test_run_migration_failure_after_prepare_source_pins_0_42_instead_of_an_older_release(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    save_env_file(mongo_install / ".env", {"DF_SERVER_IMAGE": "deepfellow-server:v0.40.0"}, quiet=True)
    docker_steps["run_cutover"].side_effect = MigrationStepError("cutover", 2)

    with pytest.raises(typer.Exit):
        run_migration(
            mongo_install,
            MigrationOptions(snapshot_dir=tmp_path / "snapshots"),
            prepare=True,
            new_image="deepfellow-server:v0.43.0",
            pull=False,
            finish=Mock(),
        )

    env = read_env_file(mongo_install / ".env")
    assert env["DF_SERVER_IMAGE"] == "deepfellow-server:v0.42.0"
    assert env["DF_DB_BACKEND"] == "mongo"


@mock.patch(f"{MODULE}.run", side_effect=MigrationError("pull failed"))
def test_run_migration_failure_before_prepare_source_pins_the_older_release_again(
    mock_run: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    save_env_file(mongo_install / ".env", {"DF_SERVER_IMAGE": "deepfellow-server:v0.40.0"}, quiet=True)

    with pytest.raises(typer.Exit):
        run_migration(
            mongo_install,
            MigrationOptions(snapshot_dir=tmp_path / "snapshots"),
            prepare=True,
            new_image="deepfellow-server:v0.43.0",
            pull=True,
            finish=Mock(),
        )

    assert read_env_file(mongo_install / ".env")["DF_SERVER_IMAGE"] == "deepfellow-server:v0.40.0"


def test_run_migration_failed_finish_leaves_install_on_postgres(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    save_env_file(mongo_install / ".env", {"DF_SERVER_IMAGE": "deepfellow-server:1.0.0"}, quiet=True)
    finish = Mock(side_effect=typer.Exit(1))

    with pytest.raises(typer.Exit):
        run_migration(
            mongo_install,
            MigrationOptions(snapshot_dir=tmp_path / "snapshots"),
            prepare=True,
            new_image="deepfellow-server:2.0.0",
            pull=False,
            finish=finish,
        )

    env = read_env_file(mongo_install / ".env")
    assert env["DF_DB_BACKEND"] == "postgres"
    assert env["DF_SERVER_IMAGE"] == "deepfellow-server:2.0.0"
    assert (mongo_install / MONGO_ROLLBACK_ENV).is_file()
    assert "postgres" in load_compose_file(mongo_install / "compose.yaml")["services"]
    assert finish.call_count == 1
    assert docker_steps["remove_service_container"].call_args_list == [mock.call(mongo_install, "mongo")]
    assert docker_steps["start_server"].call_count == 0


@mock.patch(f"{MODULE}.run", side_effect=MigrationError("pull failed"))
def test_run_migration_failed_pull_pins_the_previous_image_again(
    mock_run: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    save_env_file(mongo_install / ".env", {"DF_SERVER_IMAGE": "deepfellow-server:1.0.0"}, quiet=True)
    finish = Mock()

    with pytest.raises(typer.Exit) as exc_info:
        run_migration(
            mongo_install,
            MigrationOptions(snapshot_dir=tmp_path / "snapshots"),
            prepare=True,
            new_image="deepfellow-server:2.0.0",
            pull=True,
            finish=finish,
        )

    assert exc_info.value.exit_code == 1
    env = read_env_file(mongo_install / ".env")
    assert env["DF_SERVER_IMAGE"] == "deepfellow-server:1.0.0"
    assert env["DF_DB_BACKEND"] == "mongo"
    assert "postgres" not in load_compose_file(mongo_install / "compose.yaml")["services"]
    assert not (mongo_install / MIGRATION_IMAGE_PIN_ENV).exists()
    assert mock_run.call_count == 1
    assert docker_steps["stop_server_services"].call_count == 0
    assert docker_steps["start_server"].call_count == 0
    assert finish.call_count == 0


def test_run_migration_after_a_hard_stop_keeps_the_image_from_before_it_for_rollback(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    save_env_file(mongo_install / ".env", {"DF_SERVER_IMAGE": "deepfellow-server:1.0.0"}, quiet=True)
    options = MigrationOptions(snapshot_dir=tmp_path / "snapshots")
    # A stop nothing can take back (power loss, kill -9), right after the new image is pinned.
    docker_steps["stop_server_services"].side_effect = SystemExit(137)
    with pytest.raises(SystemExit):
        run_migration(mongo_install, options, prepare=True, new_image="deepfellow-server:2.0.0", pull=False)
    docker_steps["stop_server_services"].side_effect = None

    run_migration(mongo_install, options, prepare=True, new_image="deepfellow-server:2.0.0", pull=False)

    assert read_env_file(mongo_install / MONGO_ROLLBACK_ENV)["DF_SERVER_IMAGE"] == "deepfellow-server:1.0.0"
    assert read_env_file(mongo_install / ".env")["DF_SERVER_IMAGE"] == "deepfellow-server:2.0.0"
    assert not (mongo_install / MIGRATION_IMAGE_PIN_ENV).exists()


def test_run_migration_unexpected_error_takes_back_and_propagates(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    save_env_file(mongo_install / ".env", {"DF_SERVER_IMAGE": "deepfellow-server:1.0.0"}, quiet=True)
    docker_steps["rehearse_migration"].side_effect = KeyError("services")

    with pytest.raises(KeyError):
        run_migration(
            mongo_install,
            MigrationOptions(snapshot_dir=tmp_path / "snapshots"),
            prepare=True,
            new_image="deepfellow-server:2.0.0",
            pull=False,
        )

    env = read_env_file(mongo_install / ".env")
    assert env["DF_SERVER_IMAGE"] == "deepfellow-server:1.0.0"
    assert env["DF_DB_BACKEND"] == "mongo"
    assert "postgres" not in load_compose_file(mongo_install / "compose.yaml")["services"]
    assert docker_steps["start_server"].call_args == mock.call(mongo_install)


def test_migration_without_snapshot_has_none_to_switch_to(docker_steps: dict[str, Mock], mongo_install: Path) -> None:
    migration = _Migration(mongo_install, MigrationOptions(), prepare=False, new_image="", pull=False, finish=Mock())

    with pytest.raises(MigrationError, match="No MongoDB snapshot"):
        migration._snapshot()


def _write_report_then_fail(step: str, position: int) -> object:
    """A step mock that writes some output to the report it is given, then fails."""

    def side_effect(*args: object) -> None:
        report = args[position]
        assert isinstance(report, Path)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(f"{step} output\n")
        raise MigrationStepError(step, 1)

    return side_effect


def test_migrate_database_failed_dry_run_deletes_its_report_with_the_snapshot(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    docker_steps["rehearse_migration"].side_effect = _write_report_then_fail("dry run", 2)
    archive = docker_steps["take_snapshot"].return_value
    report = archive.with_name(f"{archive.name}.report.txt")

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    assert not report.exists()
    infos = [call.args[0] for call in docker_steps["echo"].info.call_args_list]
    assert not [info for info in infos if "Report of the dry run" in info]


@mock.patch.object(Path, "unlink", autospec=True, side_effect=_unlink_refusing_reports)
def test_migrate_database_warns_about_report_it_cannot_delete(
    mock_unlink: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    docker_steps["rehearse_migration"].side_effect = _write_report_then_fail("dry run", 2)

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    warnings = [call.args[0] for call in docker_steps["echo"].warning.call_args_list]
    assert any("report.txt from the failed migration - delete it by hand" in warning for warning in warnings)


def test_migrate_database_failed_cutover_in_default_snapshot_dir_names_plain_cleanup(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    docker_steps["run_cutover"].side_effect = _write_report_then_fail("cutover", 5)

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install)

    assert "`deepfellow server database cleanup` removes it" in docker_steps["echo"].info.call_args_list[-1].args[0]


@mock.patch(f"{MODULE}.echo")
def test_choose_postgres_external_url_asks_nothing_and_says_what_to_set_up(
    mock_echo: Mock, mongo_install: Path
) -> None:
    result = choose_postgres(mongo_install, "db.example:5432")

    assert result is False
    assert mock_echo.confirm.call_count == 0
    assert mock_echo.info.call_args == mock.call(EXTERNAL_POSTGRES_SETUP)


@pytest.mark.parametrize(("answer", "setup_shown"), [(True, False), (False, True)])
@mock.patch(f"{MODULE}.echo")
def test_choose_postgres_asks_offering_local_postgres(
    mock_echo: Mock, answer: bool, setup_shown: bool, mongo_install: Path
) -> None:
    mock_echo.confirm.return_value = answer

    result = choose_postgres(mongo_install, DF_POSTGRES_URL)

    assert result is answer
    assert mock_echo.confirm.call_args == mock.call(
        "Add a local PostgreSQL for DeepFellow Server? (No: use an existing external one)",
        default=True,
        ignore_yes=True,
    )
    assert (mock.call(EXTERNAL_POSTGRES_SETUP) in mock_echo.info.call_args_list) is setup_shown


@mock.patch(f"{MODULE}.echo")
def test_choose_postgres_offers_external_postgres_of_earlier_attempt(mock_echo: Mock, mongo_install: Path) -> None:
    save_env_file(
        mongo_install / POSTGRES_ROLLBACK_ENV, {"DF_POSTGRES_URL": "db.example:5432"}, docker_note=False, quiet=True
    )

    choose_postgres(mongo_install, DF_POSTGRES_URL)

    assert mock_echo.confirm.call_args.kwargs["default"] is False


@mock.patch(f"{MODULE}.check_external_postgres")
def test_migrate_database_to_external_postgres_checks_it_and_adds_no_local_one(
    mock_check_external_postgres: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    docker_steps["echo"].confirm.side_effect = [True, False]

    migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    assert mock_check_external_postgres.call_args == mock.call(mongo_install)
    assert docker_steps["configure_postgres"].call_args.args[1] is True
    assert "postgres" not in load_compose_file(mongo_install / "compose.yaml")["services"]
    assert docker_steps["start_services"].call_args == mock.call(mongo_install, ["mongo"])


@mock.patch(f"{MODULE}.check_external_postgres", side_effect=MigrationError("Unable to connect to the PostgreSQL"))
def test_migrate_database_unreachable_external_postgres_stops_before_the_server(
    mock_check_external_postgres: Mock, docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    with pytest.raises(typer.Exit):
        migrate_database(mongo_install, postgres_url="db.example:5432")

    assert docker_steps["echo"].error.call_args == mock.call("Unable to connect to the PostgreSQL")
    assert docker_steps["stop_server_services"].call_count == 0
    env = read_env_file(mongo_install / ".env")
    assert env["DF_DB_BACKEND"] == "mongo"
    assert not [key for key in env if key.startswith("DF_POSTGRES_")]


@mock.patch(f"{MODULE}.check_external_postgres")
def test_migrate_database_to_local_postgres_checks_no_external_one(
    mock_check_external_postgres: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    assert mock_check_external_postgres.call_count == 0


@pytest.mark.parametrize(("data_size", "free", "needed", "missing"), [(100, 500, 200, 0), (100, 150, 200, 50)])
def test_snapshot_space_needs_twice_the_data(data_size: int, free: int, needed: int, missing: int):
    space = SnapshotSpace(data_size=data_size, free=free)

    assert space.needed == needed
    assert space.missing == missing


@mock.patch("deepfellow.common.disk.shutil.disk_usage", return_value=Mock(free=500))
@mock.patch("deepfellow.server.database.migrate.mongo_data_size", return_value=100)
def test_snapshot_space_measures_data_and_free_space_where_the_snapshot_goes(
    mock_mongo_data_size: Mock, mock_disk_usage: Mock, tmp_path: Path
):
    result = snapshot_space(tmp_path, tmp_path / "not-yet" / "snapshots")

    assert result == SnapshotSpace(data_size=100, free=500)
    assert mock_mongo_data_size.call_args == mock.call(tmp_path)
    assert mock_disk_usage.call_args == mock.call(tmp_path)


@mock.patch(f"{MODULE}._check_can_migrate")
@mock.patch(f"{MODULE}.refuse_while_service_upgrade_unfinished", side_effect=typer.Exit(1))
def test_migrate_database_refused_while_a_service_upgrade_is_unfinished(
    mock_refuse: Mock, mock_check: Mock, mongo_install: Path, tmp_path: Path
) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots")

    assert exc_info.value.exit_code == 1
    assert mock_refuse.call_args == mock.call(
        mongo_install, "The data can't be moved to PostgreSQL. Nothing was changed."
    )
    assert mock_check.call_count == 0


@mock.patch(f"{MODULE}.run", side_effect=MigrationError("pull failed"))
def test_run_migration_failure_starts_the_server_its_caller_stopped(
    mock_run: Mock, docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    save_env_file(mongo_install / ".env", {"DF_SERVER_IMAGE": "deepfellow-server:1.0.0"}, quiet=True)

    with pytest.raises(typer.Exit):
        run_migration(
            mongo_install,
            MigrationOptions(snapshot_dir=tmp_path / "snapshots"),
            prepare=True,
            new_image="deepfellow-server:2.0.0",
            server_stopped=True,
        )

    assert docker_steps["stop_server_services"].call_count == 0
    assert docker_steps["start_server"].call_args == mock.call(mongo_install)
