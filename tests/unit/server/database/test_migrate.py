# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for `deepfellow server database migrate`."""

import os
import signal
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock, Mock

import pytest
import typer

from deepfellow.common.config import read_env_file
from deepfellow.common.defaults import DF_POSTGRES_DB, DF_POSTGRES_URL
from deepfellow.common.docker import load_compose_file, save_compose_file
from deepfellow.common.exceptions import DockerNetworkError
from deepfellow.common.state import state
from deepfellow.server.database.migrate import (
    DRIFT_ADVICE,
    NOT_EMPTY_ADVICE,
    _interrupt_on_termination,
    migrate,
    migrate_database,
)
from deepfellow.server.utils.postgres_migration import (
    EXIT_REFUSED,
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


@pytest.fixture
def docker_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    """Mock every step that runs Docker; the install files are rewritten for real."""
    archive = tmp_path / "snapshots" / "mongo-20260101T000000Z.archive"
    mocks: dict[str, Mock] = {
        "configure_postgres": MagicMock(return_value=LOCAL_POSTGRES_ENV),
        "is_legacy_mongo_install": MagicMock(return_value=False),
        "assert_image_supports_migration": MagicMock(),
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
    assert docker_steps["run_cutover"].call_args == mock.call(
        mongo_install, docker_steps["take_snapshot"].return_value, False, False, False
    )
    summary = docker_steps["echo"].info.call_args.args[0]
    assert "mongo-20260101T000000Z.archive" in summary
    assert "deepfellow server database rollback" in summary


def test_migrate_database_passes_cutover_options(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    migrate_database(mongo_install, allow_drift=True, skip_unmappable=True, snapshot_dir=tmp_path / "snapshots")

    assert docker_steps["rehearse_migration"].call_args == mock.call(mongo_install, True)
    assert docker_steps["run_cutover"].call_args.args[2:] == (True, True, False)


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

    wipe_question = docker_steps["echo"].confirm.call_args_list[1]
    assert wipe_question == mock.call(
        "Delete the data PostgreSQL holds and migrate again?", default=False, ignore_yes=True
    )
    assert docker_steps["run_cutover"].call_args.args[4] is True


def test_migrate_database_after_rollback_declined_wipe_changes_nothing(
    docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    (mongo_install / POSTGRES_ROLLBACK_ENV).write_text("DF_POSTGRES_USER=pg-user\n")
    mark_postgres_written(mongo_install, DF_POSTGRES_URL, DF_POSTGRES_DB)
    docker_steps["echo"].confirm.side_effect = [True, False]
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
    docker_steps["echo"].confirm.return_value = False
    state.non_interactive = True

    with pytest.raises(typer.Exit) as exc_info:
        migrate_database(mongo_install, confirmed=True)

    assert exc_info.value.exit_code == 1
    assert docker_steps["run_cutover"].call_count == 0


def test_migrate_database_marker_of_another_database_doesnt_ask_to_wipe(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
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


def test_migrate_database_wipe_agreed_isnt_applied_to_another_database_given_at_prompt(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    (mongo_install / POSTGRES_ROLLBACK_ENV).write_text("DF_POSTGRES_URL=db.corp:5432\nDF_POSTGRES_DB=shared\n")
    mark_postgres_written(mongo_install, "db.corp:5432", "shared")
    docker_steps["configure_postgres"].return_value = {
        **LOCAL_POSTGRES_ENV,
        "DF_POSTGRES_URL": "db.corp:5432",
        "DF_POSTGRES_DB": "typed-at-prompt",
    }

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

    assert docker_steps["echo"].confirm.call_count == 1
    assert docker_steps["run_cutover"].call_args.args[4] is True


def test_migrate_database_confirmed_skips_migration_question(
    docker_steps: dict[str, Mock], mongo_install: Path, tmp_path: Path
) -> None:
    migrate_database(mongo_install, snapshot_dir=tmp_path / "snapshots", confirmed=True)

    assert docker_steps["echo"].confirm.call_count == 0
    assert docker_steps["run_cutover"].call_count == 1


@mock.patch(f"{MODULE}.switch_to_postgres_only")
def test_migrate_database_failed_switch_after_cutover_explains_recovery(
    mock_switch: Mock, docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    mock_switch.side_effect = OSError("read-only file system")

    with pytest.raises(typer.Exit):
        migrate_database(mongo_install)

    assert "read-only file system" in docker_steps["echo"].error.call_args.args[0]
    assert "DF_DB_BACKEND=postgres" in docker_steps["echo"].info.call_args.args[0]
    assert docker_steps["start_server"].call_count == 0


@mock.patch(f"{MODULE}.switch_to_postgres_only", side_effect=KeyboardInterrupt)
def test_migrate_database_interrupted_switch_after_cutover_exits_130(
    mock_switch: Mock, docker_steps: dict[str, Mock], mongo_install: Path
) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        migrate_database(mongo_install)

    assert exc_info.value.exit_code == 130
    assert "(interrupted)" in docker_steps["echo"].error.call_args.args[0]
    assert docker_steps["start_server"].call_count == 0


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
    docker_steps["echo"].confirm.side_effect = [True, False]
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


def test_interrupt_on_termination_turns_sigterm_into_keyboard_interrupt_and_restores_handler() -> None:
    handler_before = signal.getsignal(signal.SIGTERM)

    with pytest.raises(KeyboardInterrupt), _interrupt_on_termination():
        os.kill(os.getpid(), signal.SIGTERM)

    assert signal.getsignal(signal.SIGTERM) == handler_before
