# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for moving a server install between MongoDB and PostgreSQL."""

import os
import subprocess
from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest

from deepfellow.common.config import read_env_file, save_env_file
from deepfellow.common.docker import load_compose_file, save_compose_file
from deepfellow.common.exceptions import DockerNetworkError
from deepfellow.server.utils.postgres_migration import (
    MONGO_ROLLBACK_ENV,
    MONGO_ROLLBACK_SERVICE,
    POSTGRES_ROLLBACK_ENV,
    POSTGRES_WRITTEN_MARKER,
    SERVER_PYTHON,
    MigrationError,
    MigrationStepError,
    _wait_for_mongo,
    add_postgres,
    assert_image_supports_migration,
    assert_mongo_volume_kept,
    discard_snapshot,
    disposable_mongo,
    get_db_backend,
    installed_postgres_target,
    kept_database_volumes,
    mark_postgres_written,
    postgres_may_hold_data,
    record_legacy_db_backend,
    rehearse_migration,
    remove_postgres,
    remove_service_container,
    resolve_postgres_target,
    run_cutover,
    run_server_script,
    start_services,
    stop_server_services,
    switch_to_mongo_only,
    switch_to_postgres_only,
    take_snapshot,
)

LOCAL_POSTGRES_ENV = {
    "DF_POSTGRES_URL": "postgres:5432",
    "DF_POSTGRES_USER": "pg-user",
    "DF_POSTGRES_PASSWORD": "pg-password",
    "DF_POSTGRES_DB": "deepfellow",
    "DF_POSTGRES_PORT": "5432",
}
MOCK_RUN = mock.patch("deepfellow.server.utils.postgres_migration.run")
MOCK_CONFIGURE_POSTGRES = mock.patch(
    "deepfellow.server.utils.postgres_migration.configure_postgres", return_value=LOCAL_POSTGRES_ENV
)


def step_failure(returncode: int) -> MigrationError:
    """The error `run(..., raises=MigrationError)` raises for a command that exited with `returncode`."""
    error = MigrationError("stderr")
    error.__cause__ = subprocess.CalledProcessError(returncode, ["docker"])
    return error


def database_envs(directory: Path, service: str) -> list[str]:
    environment = load_compose_file(directory / "compose.yaml")["services"][service]["environment"]
    return [env for env in environment if env.startswith(("DF_DB_BACKEND", "DF_MONGO_", "DF_POSTGRES_"))]


@mock.patch("deepfellow.server.utils.postgres_migration.generate_password", return_value="AbCd1234")
@MOCK_RUN
def test_run_server_script_runs_one_off_server_container_with_mount_and_env(
    mock_run: Mock, mock_generate_password: Mock, tmp_path: Path
) -> None:
    snapshot_dir = tmp_path / "snapshots"

    run_server_script(tmp_path, "snapshot", ["python", "-V"], snapshot_dir, env={"SECRET_URI": "mongodb://u:p@h"})

    assert mock_run.call_count == 1
    command = mock_run.call_args.args[0]
    assert command == [
        "docker",
        "compose",
        "run",
        "--rm",
        "--no-deps",
        "-T",
        "--name",
        "df-snapshot-abcd1234",
        "-v",
        f"{snapshot_dir.as_posix()}:/snapshots",
        "-e",
        "SECRET_URI",
        "server",
        "python",
        "-V",
    ]
    assert "mongodb://u:p@h" not in " ".join(command)
    assert mock_run.call_args.kwargs["extra_env"] == {"SECRET_URI": "mongodb://u:p@h"}


@mock.patch("deepfellow.server.utils.postgres_migration.generate_password", return_value="AbCd1234")
@MOCK_RUN
def test_run_server_script_interrupted_removes_its_container(
    mock_run: Mock, mock_generate_password: Mock, tmp_path: Path
) -> None:
    mock_run.side_effect = [KeyboardInterrupt, None]

    with pytest.raises(KeyboardInterrupt):
        run_server_script(tmp_path, "cutover", ["python", "-V"])

    assert mock_run.call_count == 2
    assert mock_run.call_args == mock.call(
        ["docker", "rm", "-f", "df-cutover-abcd1234"], raises=MigrationError, quiet=True
    )


@mock.patch("deepfellow.server.utils.postgres_migration.echo")
@mock.patch("deepfellow.server.utils.postgres_migration.generate_password", return_value="AbCd1234")
@MOCK_RUN
def test_run_server_script_interrupted_reports_container_it_cannot_remove(
    mock_run: Mock, mock_generate_password: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    mock_run.side_effect = [KeyboardInterrupt, MigrationError("daemon gone")]

    with pytest.raises(KeyboardInterrupt):
        run_server_script(tmp_path, "cutover", ["python", "-V"])

    assert "docker rm -f df-cutover-abcd1234" in mock_echo.warning.call_args.args[0]


@pytest.mark.parametrize(("returncode", "reason"), [(1, "refused"), (2, "could not run"), (137, "exit code 137")])
@MOCK_RUN
def test_run_server_script_maps_exit_code_to_step_error(
    mock_run: Mock, returncode: int, reason: str, tmp_path: Path
) -> None:
    mock_run.side_effect = step_failure(returncode)

    with pytest.raises(MigrationStepError, match=reason) as exc_info:
        run_server_script(tmp_path, "cutover", ["python"])

    assert exc_info.value.step == "cutover"
    assert exc_info.value.returncode == returncode


@mock.patch("deepfellow.server.utils.postgres_migration.ensure_network")
@MOCK_RUN
def test_assert_image_supports_migration_asks_for_update_when_scripts_are_missing(
    mock_run: Mock, mock_ensure_network: Mock, mongo_install: Path
) -> None:
    mock_run.side_effect = step_failure(3)

    with pytest.raises(MigrationError, match="deepfellow server update"):
        assert_image_supports_migration(mongo_install)

    assert mock_ensure_network.call_count == 1
    assert mock_run.call_args.args[0][-3:-1] == [SERVER_PYTHON, "-c"]


@mock.patch("deepfellow.server.utils.postgres_migration.ensure_network")
@MOCK_RUN
def test_assert_image_supports_migration_reports_docker_failure_as_failed_check(
    mock_run: Mock, mock_ensure_network: Mock, mongo_install: Path
) -> None:
    mock_run.side_effect = step_failure(1)

    with pytest.raises(MigrationError, match="Unable to check the installed DeepFellow Server image"):
        assert_image_supports_migration(mongo_install)


@mock.patch("deepfellow.server.utils.postgres_migration.ensure_network")
@MOCK_RUN
def test_assert_image_supports_migration_wraps_network_error(
    mock_run: Mock, mock_ensure_network: Mock, mongo_install: Path
) -> None:
    mock_ensure_network.side_effect = DockerNetworkError("no docker")

    with pytest.raises(MigrationError, match="Docker network"):
        assert_image_supports_migration(mongo_install)

    assert mock_run.call_count == 0


@mock.patch("deepfellow.server.utils.postgres_migration._wait_for_mongo")
@MOCK_RUN
def test_disposable_mongo_is_removed_when_the_check_fails(mock_run: Mock, mock_wait: Mock) -> None:
    uris: list[str] = []

    def failing_check() -> None:
        with disposable_mongo("test-net") as uri:
            uris.append(uri)
            raise MigrationError("check failed")

    with pytest.raises(MigrationError):
        failing_check()

    password = uris[0].split(":")[2].split("@")[0]

    start_command = mock_run.call_args_list[0].args[0]
    name = start_command[start_command.index("--name") + 1]
    assert name.startswith("df-snapshot-check-")
    assert start_command[start_command.index("--network") + 1] == "test-net"
    assert "-p" not in start_command
    assert password not in " ".join(start_command)
    assert mock_run.call_args_list[0].kwargs["extra_env"]["MONGO_INITDB_ROOT_PASSWORD"] == password
    assert mock_run.call_args_list[-1].args[0] == ["docker", "rm", "-f", "-v", name]


@mock.patch("deepfellow.server.utils.postgres_migration.disposable_mongo")
@mock.patch("deepfellow.server.utils.postgres_migration.run_server_script")
@mock.patch("deepfellow.server.utils.postgres_migration.echo")
def test_take_snapshot_dumps_and_verifies_into_owner_only_directory(
    mock_echo: Mock, mock_run_script: Mock, mock_disposable_mongo: Mock, mongo_install: Path, tmp_path: Path
) -> None:
    snapshot_dir = tmp_path / "db-snapshots"
    mock_disposable_mongo.return_value.__enter__.return_value = "mongodb://check:pw@df-snapshot-check-x:27017"

    def write_files(directory: Path, step: str, command: list[str], *args: object, **kwargs: object) -> None:
        archive_name = Path(next(arg for arg in command if arg.startswith("/snapshots/"))).name
        (snapshot_dir / archive_name).touch()
        if step == "snapshot check":
            (snapshot_dir / f"{archive_name}.verified.json").touch()

    mock_run_script.side_effect = write_files

    archive = take_snapshot(mongo_install, snapshot_dir)

    assert archive.parent == snapshot_dir
    assert archive.name.startswith("mongo-")
    assert archive.name.endswith(".archive")
    assert snapshot_dir.stat().st_mode & 0o777 == 0o700
    assert [call.args[1] for call in mock_run_script.call_args_list] == ["snapshot", "snapshot check"]
    verify_call = mock_run_script.call_args_list[1]
    assert "--restore-db" in verify_call.args[2]
    assert "deepfellow_test" in verify_call.args[2]
    assert verify_call.kwargs["env"] == {"DF_SNAPSHOT_RESTORE_URI": "mongodb://check:pw@df-snapshot-check-x:27017"}
    assert mock_disposable_mongo.call_args == mock.call("deepfellow-test-net")


@mock.patch("deepfellow.server.utils.postgres_migration.os.access", return_value=False)
@mock.patch("deepfellow.server.utils.postgres_migration.disposable_mongo")
@mock.patch("deepfellow.server.utils.postgres_migration.run_server_script")
@mock.patch("deepfellow.server.utils.postgres_migration.echo")
def test_take_snapshot_hands_root_owned_files_to_host_user(
    mock_echo: Mock,
    mock_run_script: Mock,
    mock_disposable_mongo: Mock,
    mock_access: Mock,
    mongo_install: Path,
    tmp_path: Path,
) -> None:
    snapshot_dir = tmp_path / "db-snapshots"

    def write_files(directory: Path, step: str, command: list[str], *args: object, **kwargs: object) -> None:
        if step == "snapshot":
            archive_name = Path(command[-1]).name
            (snapshot_dir / archive_name).touch()
            (snapshot_dir / f"{archive_name}.verified.json").touch()

    mock_run_script.side_effect = write_files

    archive = take_snapshot(mongo_install, snapshot_dir)

    chown_call = mock_run_script.call_args_list[-1]
    assert chown_call.args[1] == "snapshot ownership change"
    assert chown_call.args[2] == [
        "chown",
        f"{os.getuid()}:{os.getgid()}",
        f"/snapshots/{archive.name}",
        f"/snapshots/{archive.name}.verified.json",
    ]
    assert chown_call.args[3] == snapshot_dir


@mock.patch("deepfellow.server.utils.postgres_migration.os.access", return_value=False)
@mock.patch("deepfellow.server.utils.postgres_migration.disposable_mongo")
@mock.patch("deepfellow.server.utils.postgres_migration.run_server_script")
@mock.patch("deepfellow.server.utils.postgres_migration.echo")
def test_take_snapshot_only_warns_when_ownership_change_fails(
    mock_echo: Mock,
    mock_run_script: Mock,
    mock_disposable_mongo: Mock,
    mock_access: Mock,
    mongo_install: Path,
    tmp_path: Path,
) -> None:
    snapshot_dir = tmp_path / "db-snapshots"

    def write_files(directory: Path, step: str, command: list[str], *args: object, **kwargs: object) -> None:
        if step == "snapshot ownership change":
            raise MigrationStepError(step, 1)
        if step == "snapshot":
            archive_name = Path(command[-1]).name
            (snapshot_dir / archive_name).touch()
            (snapshot_dir / f"{archive_name}.verified.json").touch()

    mock_run_script.side_effect = write_files

    archive = take_snapshot(mongo_install, snapshot_dir)

    assert archive.exists()
    assert "sudo chown" in mock_echo.warning.call_args.args[0]


@mock.patch("deepfellow.server.utils.postgres_migration.disposable_mongo")
@mock.patch("deepfellow.server.utils.postgres_migration.run_server_script")
@mock.patch("deepfellow.server.utils.postgres_migration.echo")
def test_take_snapshot_fails_without_verification_marker(
    mock_echo: Mock, mock_run_script: Mock, mock_disposable_mongo: Mock, mongo_install: Path, tmp_path: Path
) -> None:
    with pytest.raises(MigrationError, match="verification marker"):
        take_snapshot(mongo_install, tmp_path / "db-snapshots")


@mock.patch("deepfellow.server.utils.postgres_migration.run_server_script")
@mock.patch("deepfellow.server.utils.postgres_migration.echo")
def test_rehearse_and_cutover_pass_options_through(mock_echo: Mock, mock_run_script: Mock, tmp_path: Path) -> None:
    archive = tmp_path / "mongo-1.archive"

    rehearse_migration(tmp_path, skip_unmappable=True)
    run_cutover(tmp_path, archive, allow_drift=True, skip_unmappable=True, wipe_target=True)

    dry_run, cutover = (call.args[2] for call in mock_run_script.call_args_list)
    assert dry_run[-3:] == ["migrate", "--dry-run", "--skip-unmappable"]
    assert cutover[-5:] == [
        "server.scripts.cutover",
        "/snapshots/mongo-1.archive",
        "--allow-drift",
        "--skip-unmappable",
        "--wipe-target",
    ]
    assert mock_run_script.call_args_list[1].args[3] == tmp_path


@MOCK_CONFIGURE_POSTGRES
def test_add_postgres_adds_postgres_next_to_mongo_keeping_backend(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    add_postgres(mongo_install)

    compose = load_compose_file(mongo_install / "compose.yaml")
    assert {"mongo", "postgres"} <= set(compose["services"])
    assert compose["services"]["postgres"]["networks"] == ["deepfellow-test-net"]
    assert compose["services"]["server"]["depends_on"]["postgres"] == {"condition": "service_healthy"}
    assert "DF_POSTGRES_URL=${DF_POSTGRES_URL}" in database_envs(mongo_install, "nightshift")
    assert "DF_MONGO_URL=${DF_MONGO_URL}" in database_envs(mongo_install, "server")
    env = read_env_file(mongo_install / ".env")
    assert env["DF_DB_BACKEND"] == "mongo"
    assert env["DF_POSTGRES_PASSWORD"] == "pg-password"
    assert env["DF_MONGO_PASSWORD"] == "app-password"


@MOCK_CONFIGURE_POSTGRES
def test_add_postgres_reuses_credentials_kept_by_rollback(mock_configure_postgres: Mock, mongo_install: Path) -> None:
    (mongo_install / POSTGRES_ROLLBACK_ENV).write_text("DF_POSTGRES_USER=kept\nDF_POSTGRES_PASSWORD=kept-password\n")

    add_postgres(mongo_install)

    original_env = mock_configure_postgres.call_args.args[6]
    assert original_env["df_postgres_password"] == "kept-password"


@MOCK_CONFIGURE_POSTGRES
def test_remove_postgres_restores_mongo_only_install(mock_configure_postgres: Mock, mongo_install: Path) -> None:
    compose_before = load_compose_file(mongo_install / "compose.yaml")

    add_postgres(mongo_install)
    remove_postgres(mongo_install)

    compose = load_compose_file(mongo_install / "compose.yaml")
    assert "postgres" not in compose["services"]
    assert "postgres" not in compose["volumes"]
    assert compose["services"]["mongo"] == compose_before["services"]["mongo"]
    assert compose["services"]["server"]["depends_on"] == compose_before["services"]["server"]["depends_on"]
    assert not [env for env in database_envs(mongo_install, "server") if env.startswith("DF_POSTGRES_")]
    env = read_env_file(mongo_install / ".env")
    assert not [key for key in env if key.startswith("DF_POSTGRES_")]
    assert env["DF_DB_BACKEND"] == "mongo"


@MOCK_CONFIGURE_POSTGRES
def test_remove_postgres_keeps_mongo_envs_added_by_hand(mock_configure_postgres: Mock, mongo_install: Path) -> None:
    compose = load_compose_file(mongo_install / "compose.yaml")
    for service in ("server", "nightshift"):
        compose["services"][service]["environment"].append("DF_MONGO_TLS=true")
    save_compose_file(compose, mongo_install / "compose.yaml", quiet=True)
    server_envs_before = database_envs(mongo_install, "server")
    nightshift_envs_before = database_envs(mongo_install, "nightshift")

    add_postgres(mongo_install)
    remove_postgres(mongo_install)

    assert set(database_envs(mongo_install, "server")) == {*server_envs_before, "DF_DB_BACKEND=${DF_DB_BACKEND}"}
    assert set(database_envs(mongo_install, "nightshift")) == {
        *nightshift_envs_before,
        "DF_DB_BACKEND=${DF_DB_BACKEND}",
    }


@MOCK_CONFIGURE_POSTGRES
def test_remove_postgres_keeps_credentials_aside_for_a_retry(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    add_postgres(mongo_install)

    remove_postgres(mongo_install)

    kept = read_env_file(mongo_install / POSTGRES_ROLLBACK_ENV)
    assert kept["DF_POSTGRES_PASSWORD"] == "pg-password"
    assert kept["DF_POSTGRES_USER"] == "pg-user"


def test_remove_postgres_without_postgres_values_keeps_older_rollback_file(mongo_install: Path) -> None:
    save_env_file(mongo_install / POSTGRES_ROLLBACK_ENV, {"DF_POSTGRES_PASSWORD": "older"}, quiet=True)

    remove_postgres(mongo_install)

    assert read_env_file(mongo_install / POSTGRES_ROLLBACK_ENV)["DF_POSTGRES_PASSWORD"] == "older"


@MOCK_CONFIGURE_POSTGRES
def test_switch_to_postgres_only_leaves_nothing_of_mongo_in_the_install(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    add_postgres(mongo_install)

    switch_to_postgres_only(mongo_install)

    compose = load_compose_file(mongo_install / "compose.yaml")
    assert "mongo" not in compose["services"]
    assert "mongo" not in compose["volumes"]
    for service in ("server", "nightshift"):
        assert "mongo" not in compose["services"][service]["depends_on"]
        assert not [env for env in database_envs(mongo_install, service) if env.startswith("DF_MONGO_")]
        assert "DF_DB_BACKEND=${DF_DB_BACKEND}" in database_envs(mongo_install, service)
    env = read_env_file(mongo_install / ".env")
    assert env["DF_DB_BACKEND"] == "postgres"
    assert not [key for key in env if key.startswith("DF_MONGO_")]
    assert not (mongo_install / "init-mongo.sh").exists()
    rollback_file = mongo_install / MONGO_ROLLBACK_ENV
    assert read_env_file(rollback_file)["DF_MONGO_PASSWORD"] == "app-password"
    assert read_env_file(rollback_file)["DF_MONGO_INITDB_ROOT_PASSWORD"] == "root-password"
    assert rollback_file.stat().st_mode & 0o777 == 0o600
    assert get_db_backend(mongo_install) == "postgres"


@MOCK_CONFIGURE_POSTGRES
def test_switch_to_mongo_only_leaves_nothing_of_postgres_in_the_install(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    add_postgres(mongo_install)
    switch_to_postgres_only(mongo_install)

    switch_to_mongo_only(mongo_install)

    compose = load_compose_file(mongo_install / "compose.yaml")
    assert "postgres" not in compose["services"]
    assert "postgres" not in compose["volumes"]
    assert "mongo" in compose["volumes"]
    assert compose["services"]["mongo"]["networks"] == ["deepfellow-test-net"]
    assert compose["services"]["server"]["depends_on"]["mongo"] == {"condition": "service_healthy"}
    assert not [env for env in database_envs(mongo_install, "server") if env.startswith("DF_POSTGRES_")]
    env = read_env_file(mongo_install / ".env")
    assert env["DF_DB_BACKEND"] == "mongo"
    assert env["DF_MONGO_PASSWORD"] == "app-password"
    assert not [key for key in env if key.startswith("DF_POSTGRES_")]
    assert (mongo_install / "init-mongo.sh").exists()
    assert not (mongo_install / MONGO_ROLLBACK_ENV).exists()
    assert read_env_file(mongo_install / POSTGRES_ROLLBACK_ENV)["DF_POSTGRES_PASSWORD"] == "pg-password"


def test_switch_to_mongo_only_refuses_without_rollback_file(mongo_install: Path) -> None:
    compose_before = (mongo_install / "compose.yaml").read_text()

    with pytest.raises(MigrationError, match=MONGO_ROLLBACK_ENV):
        switch_to_mongo_only(mongo_install)

    assert (mongo_install / "compose.yaml").read_text() == compose_before


def test_get_db_backend_defaults_to_mongo_for_install_from_before_the_choice(mongo_install: Path) -> None:
    assert get_db_backend(mongo_install) == "mongo"


def make_external_mongo_install(directory: Path) -> None:
    """Turn the `mongo_install` fixture into an install on an external MongoDB, without Nightshift."""
    compose = load_compose_file(directory / "compose.yaml")
    del compose["services"]["mongo"]
    del compose["services"]["nightshift"]
    del compose["volumes"]["mongo"]
    del compose["services"]["server"]["depends_on"]
    save_compose_file(compose, directory / "compose.yaml", quiet=True)
    save_env_file(
        directory / ".env",
        {"DF_MONGO_URL": "db.example:27017"},
        quiet=True,
        remove=("DF_MONGO_INITDB_ROOT_USERNAME", "DF_MONGO_INITDB_ROOT_PASSWORD", "DF_MONGO_PORT"),
    )


@MOCK_RUN
def test_run_server_script_reports_docker_failure_without_exit_code(mock_run: Mock, tmp_path: Path) -> None:
    mock_run.side_effect = MigrationError("docker: command not found")

    with pytest.raises(MigrationError, match="Unable to run the dry run") as exc_info:
        run_server_script(tmp_path, "dry run", ["python"])

    assert not isinstance(exc_info.value, MigrationStepError)


@MOCK_RUN
def test_start_services_does_nothing_without_services(mock_run: Mock, tmp_path: Path) -> None:
    start_services(tmp_path, [])

    assert mock_run.call_count == 0


@mock.patch("deepfellow.server.utils.postgres_migration.ensure_network")
@MOCK_RUN
def test_start_services_waits_for_healthy_services(
    mock_run: Mock, mock_ensure_network: Mock, mongo_install: Path
) -> None:
    start_services(mongo_install, ["mongo", "postgres"])

    assert mock_ensure_network.call_args == mock.call("deepfellow-test-net")
    assert mock_run.call_args.args[0] == ["docker", "compose", "up", "-d", "--wait", "mongo", "postgres"]


@mock.patch("deepfellow.server.utils.postgres_migration.ensure_network")
@MOCK_RUN
def test_start_services_raises_readable_error_on_failure(
    mock_run: Mock, mock_ensure_network: Mock, mongo_install: Path
) -> None:
    mock_run.side_effect = MigrationError("container mongo is unhealthy")

    with pytest.raises(MigrationError, match=r"^Unable to start mongo\.$"):
        start_services(mongo_install, ["mongo"])


@mock.patch("deepfellow.server.utils.postgres_migration.ensure_network")
@MOCK_RUN
def test_start_services_wraps_network_error(mock_run: Mock, mock_ensure_network: Mock, mongo_install: Path) -> None:
    mock_ensure_network.side_effect = DockerNetworkError("no network")

    with pytest.raises(MigrationError, match="Unable to prepare the Docker network"):
        start_services(mongo_install, ["mongo"])

    assert mock_run.call_count == 0


def test_take_snapshot_wraps_unusable_snapshot_directory(mongo_install: Path, tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")

    with pytest.raises(MigrationError, match="Unable to use the snapshot directory"):
        take_snapshot(mongo_install, blocker / "snapshots")


@MOCK_RUN
def test_stop_server_services_stops_only_installed_services(mock_run: Mock, mongo_install: Path) -> None:
    make_external_mongo_install(mongo_install)

    stop_server_services(mongo_install)

    assert mock_run.call_args.args[0] == ["docker", "compose", "stop", "server"]


@mock.patch("deepfellow.server.utils.postgres_migration.echo")
@MOCK_RUN
def test_remove_service_container_keeps_volume_and_only_warns_on_failure(
    mock_run: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    mock_run.side_effect = MigrationError("no such service")

    remove_service_container(tmp_path, "postgres")

    assert mock_run.call_args.args[0] == ["docker", "compose", "rm", "-s", "-f", "postgres"]
    assert mock_echo.warning.call_count == 1


@mock.patch("deepfellow.server.utils.postgres_migration._wait_for_mongo")
@mock.patch("deepfellow.server.utils.postgres_migration.echo")
@MOCK_RUN
def test_disposable_mongo_start_failure_still_removes_container(
    mock_run: Mock, mock_echo: Mock, mock_wait: Mock
) -> None:
    mock_run.side_effect = [MigrationError("pull access denied"), MigrationError("no such container")]

    def start() -> None:
        with disposable_mongo("test-net"):
            pass

    with pytest.raises(MigrationError, match="temporary MongoDB"):
        start()

    assert mock_run.call_args.args[0][:4] == ["docker", "rm", "-f", "-v"]
    assert mock_wait.call_count == 0
    assert mock_echo.warning.call_count == 1


@mock.patch("deepfellow.server.utils.postgres_migration.time")
@MOCK_RUN
def test_wait_for_mongo_retries_until_it_answers(mock_run: Mock, mock_time: Mock) -> None:
    mock_time.monotonic.return_value = 0
    mock_run.side_effect = [MigrationError("not yet"), "1"]

    _wait_for_mongo("df-snapshot-check-x")

    assert mock_run.call_count == 2
    assert mock_time.sleep.call_count == 1
    assert mock_run.call_args.args[0][5:7] == ["--host", "df-snapshot-check-x"]


@mock.patch("deepfellow.server.utils.postgres_migration.time")
@MOCK_RUN
def test_wait_for_mongo_gives_up_after_timeout(mock_run: Mock, mock_time: Mock) -> None:
    mock_time.monotonic.side_effect = [0, 1, 10_000]
    mock_run.side_effect = MigrationError("not yet")

    with pytest.raises(MigrationError, match="did not start in time"):
        _wait_for_mongo("df-snapshot-check-x")


@mock.patch("deepfellow.server.utils.postgres_migration.run_server_script")
@mock.patch("deepfellow.server.utils.postgres_migration.echo")
def test_rehearse_and_cutover_without_options(mock_echo: Mock, mock_run_script: Mock, tmp_path: Path) -> None:
    rehearse_migration(tmp_path, skip_unmappable=False)
    run_cutover(tmp_path, tmp_path / "mongo-1.archive", allow_drift=False, skip_unmappable=False)

    dry_run, cutover = (call.args[2] for call in mock_run_script.call_args_list)
    assert dry_run[-2:] == ["migrate", "--dry-run"]
    assert cutover[-2:] == ["server.scripts.cutover", "/snapshots/mongo-1.archive"]


@mock.patch("deepfellow.server.utils.postgres_migration.configure_postgres")
def test_external_postgres_and_mongo_round_trip_adds_no_database_service(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    make_external_mongo_install(mongo_install)
    mock_configure_postgres.return_value = {**LOCAL_POSTGRES_ENV, "DF_POSTGRES_URL": "pg.example:5432"}

    add_postgres(mongo_install, postgres_url="pg.example:5432")
    switch_to_postgres_only(mongo_install)
    switch_to_mongo_only(mongo_install)

    assert mock_configure_postgres.call_args.args[1] is True
    compose = load_compose_file(mongo_install / "compose.yaml")
    assert set(compose["services"]) == {"server"}
    assert "depends_on" not in compose["services"]["server"]
    assert read_env_file(mongo_install / ".env")["DF_MONGO_URL"] == "db.example:27017"
    assert not (mongo_install / "init-mongo.sh").exists()


@MOCK_CONFIGURE_POSTGRES
def test_remove_postgres_drops_empty_depends_on(mock_configure_postgres: Mock, mongo_install: Path) -> None:
    make_external_mongo_install(mongo_install)

    add_postgres(mongo_install)
    remove_postgres(mongo_install)

    assert "depends_on" not in load_compose_file(mongo_install / "compose.yaml")["services"]["server"]


@MOCK_CONFIGURE_POSTGRES
def test_add_postgres_reuses_external_postgres_kept_by_rollback(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    save_env_file(
        mongo_install / POSTGRES_ROLLBACK_ENV,
        {"DF_POSTGRES_URL": "db.example:5432", "DF_POSTGRES_DB": "df", "DF_POSTGRES_USER": "ext"},
        docker_note=False,
        quiet=True,
    )

    add_postgres(mongo_install)

    args = mock_configure_postgres.call_args.args
    assert args[1] is True
    assert args[4:6] == ("db.example:5432", "df")
    assert "postgres" not in load_compose_file(mongo_install / "compose.yaml")["services"]


@MOCK_CONFIGURE_POSTGRES
def test_add_postgres_reuses_settings_left_in_env_by_killed_migration(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    save_env_file(mongo_install / ".env", {**LOCAL_POSTGRES_ENV, "DF_POSTGRES_PASSWORD": "left"}, quiet=True)

    add_postgres(mongo_install)

    args = mock_configure_postgres.call_args.args
    assert args[1] is False
    assert args[6]["df_postgres_password"] == "left"


@MOCK_CONFIGURE_POSTGRES
def test_switch_to_mongo_only_marks_postgres_written_and_switch_to_postgres_clears_it(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    add_postgres(mongo_install)
    target = installed_postgres_target(mongo_install)
    mark_postgres_written(mongo_install, *target)

    switch_to_postgres_only(mongo_install)
    held_after_migration = postgres_may_hold_data(mongo_install, *target)
    switch_to_mongo_only(mongo_install)

    assert held_after_migration is False
    assert postgres_may_hold_data(mongo_install, *target) is True


@pytest.mark.parametrize(
    ("postgres_url", "postgres_database_name", "expected"),
    [
        ("postgres:5432", "deepfellow", True),
        ("db.corp:5432", "deepfellow", False),
        ("postgres:5432", "shared", False),
    ],
)
def test_postgres_may_hold_data_only_for_the_database_written(
    postgres_url: str, postgres_database_name: str, expected: bool, tmp_path: Path
) -> None:
    mark_postgres_written(tmp_path, "postgres:5432", "deepfellow")

    held = postgres_may_hold_data(tmp_path, postgres_url, postgres_database_name)

    assert held is expected


def test_postgres_may_hold_data_empty_marker_matches_no_database(tmp_path: Path) -> None:
    (tmp_path / POSTGRES_WRITTEN_MARKER).touch()

    held = postgres_may_hold_data(tmp_path, "postgres:5432", "deepfellow")

    assert held is False


@pytest.mark.parametrize(
    ("rollback_env", "postgres_url", "postgres_database_name", "expected"),
    [
        ("", "postgres:5432", "deepfellow", ("postgres:5432", "deepfellow")),
        ("DF_POSTGRES_DB=kept\n", "postgres:5432", "deepfellow", ("postgres:5432", "kept")),
        ("DF_POSTGRES_DB=kept\n", "postgres:5432", "given", ("postgres:5432", "given")),
        (
            "DF_POSTGRES_URL=db.corp:5432\nDF_POSTGRES_DB=shared\n",
            "postgres:5432",
            "deepfellow",
            ("db.corp:5432", "shared"),
        ),
        (
            "DF_POSTGRES_URL=db.corp:5432\nDF_POSTGRES_DB=shared\n",
            "other:5432",
            "deepfellow",
            ("other:5432", "deepfellow"),
        ),
    ],
)
def test_resolve_postgres_target_follows_add_postgres_reuse_rules(
    rollback_env: str,
    postgres_url: str,
    postgres_database_name: str,
    expected: tuple[str, str],
    mongo_install: Path,
) -> None:
    (mongo_install / POSTGRES_ROLLBACK_ENV).write_text(rollback_env)

    target = resolve_postgres_target(mongo_install, postgres_url, postgres_database_name)

    assert target == expected


def test_switch_to_mongo_only_marks_the_database_it_leaves(mongo_install: Path) -> None:
    switch_to_postgres_only(mongo_install)
    env_file = mongo_install / ".env"
    save_env_file(env_file, {"DF_POSTGRES_URL": "db.corp:5432", "DF_POSTGRES_DB": "shared"}, quiet=True)

    switch_to_mongo_only(mongo_install)

    marker = read_env_file(mongo_install / POSTGRES_WRITTEN_MARKER)
    assert marker == {"DF_POSTGRES_URL": "db.corp:5432", "DF_POSTGRES_DB": "shared"}


@mock.patch("deepfellow.server.utils.postgres_migration.disposable_mongo")
@mock.patch("deepfellow.server.utils.postgres_migration.run_server_script")
@mock.patch("deepfellow.server.utils.postgres_migration.echo")
def test_take_snapshot_deletes_archive_when_check_fails(
    mock_echo: Mock, mock_run_script: Mock, mock_disposable_mongo: Mock, mongo_install: Path, tmp_path: Path
) -> None:
    snapshot_dir = tmp_path / "db-snapshots"

    def dump_then_fail_check(directory: Path, step: str, command: list[str], *args: object, **kwargs: object) -> None:
        if step == "snapshot check":
            raise MigrationStepError(step, 1)
        (snapshot_dir / Path(command[-1]).name).touch()

    mock_run_script.side_effect = dump_then_fail_check

    with pytest.raises(MigrationStepError):
        take_snapshot(mongo_install, snapshot_dir)

    assert list(snapshot_dir.iterdir()) == []


@mock.patch("deepfellow.server.utils.postgres_migration.disposable_mongo")
@mock.patch("deepfellow.server.utils.postgres_migration.run_server_script")
@mock.patch("deepfellow.server.utils.postgres_migration.echo")
def test_take_snapshot_deletes_archive_without_verification_marker(
    mock_echo: Mock, mock_run_script: Mock, mock_disposable_mongo: Mock, mongo_install: Path, tmp_path: Path
) -> None:
    snapshot_dir = tmp_path / "db-snapshots"

    def dump_only(directory: Path, step: str, command: list[str], *args: object, **kwargs: object) -> None:
        if step == "snapshot":
            (snapshot_dir / Path(command[-1]).name).touch()

    mock_run_script.side_effect = dump_only

    with pytest.raises(MigrationError, match="verification marker"):
        take_snapshot(mongo_install, snapshot_dir)

    assert list(snapshot_dir.iterdir()) == []


def test_record_legacy_db_backend_writes_mongo_and_passes_it_to_the_server(mongo_install: Path) -> None:
    changed = record_legacy_db_backend(mongo_install)

    assert changed is True
    assert read_env_file(mongo_install / ".env")["DF_DB_BACKEND"] == "mongo"
    for service in ("server", "nightshift"):
        assert database_envs(mongo_install, service).count("DF_DB_BACKEND=${DF_DB_BACKEND}") == 1
    assert record_legacy_db_backend(mongo_install) is False


def test_record_legacy_db_backend_keeps_a_recorded_backend(mongo_install: Path) -> None:
    save_env_file(mongo_install / ".env", {"DF_DB_BACKEND": "postgres"}, quiet=True)
    compose_before = (mongo_install / "compose.yaml").read_text()

    changed = record_legacy_db_backend(mongo_install)

    assert changed is False
    assert read_env_file(mongo_install / ".env")["DF_DB_BACKEND"] == "postgres"
    assert (mongo_install / "compose.yaml").read_text() == compose_before


def test_record_legacy_db_backend_skips_missing_nightshift(mongo_install: Path) -> None:
    compose = load_compose_file(mongo_install / "compose.yaml")
    del compose["services"]["nightshift"]
    save_compose_file(compose, mongo_install / "compose.yaml", quiet=True)

    changed = record_legacy_db_backend(mongo_install)

    assert changed is True
    assert "nightshift" not in load_compose_file(mongo_install / "compose.yaml")["services"]
    assert "DF_DB_BACKEND=${DF_DB_BACKEND}" in database_envs(mongo_install, "server")


@mock.patch("deepfellow.server.utils.postgres_migration.Path.unlink", side_effect=PermissionError("denied"))
@mock.patch("deepfellow.server.utils.postgres_migration.echo")
def test_discard_snapshot_only_warns_when_files_cant_be_deleted(
    mock_echo: Mock, mock_unlink: Mock, tmp_path: Path
) -> None:
    archive = tmp_path / "mongo-1.archive"

    discard_snapshot(archive)

    assert mock_echo.warning.call_count == 2
    assert archive.as_posix() in mock_echo.warning.call_args_list[0].args[0]


# The rollback file is "kept aside" (no-op), compose.yaml is rewritten, then writing .env fails.
@mock.patch("deepfellow.server.utils.postgres_migration.save_env_file", side_effect=[None, OSError("disk full")])
def test_switch_to_postgres_only_failure_restores_install_files(mock_save_env: Mock, mongo_install: Path) -> None:
    (mongo_install / POSTGRES_WRITTEN_MARKER).touch()
    names = ["compose.yaml", ".env", "init-mongo.sh"]
    before = {name: (mongo_install / name).read_text() for name in names}

    with pytest.raises(OSError, match="disk full"):
        switch_to_postgres_only(mongo_install)

    assert mock_save_env.call_count == 2
    assert {name: (mongo_install / name).read_text() for name in names} == before
    assert not (mongo_install / MONGO_ROLLBACK_ENV).exists()
    assert (mongo_install / POSTGRES_WRITTEN_MARKER).is_file()


@MOCK_CONFIGURE_POSTGRES
def test_add_postgres_database_name_alone_keeps_local_postgres(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    add_postgres(mongo_install, postgres_database_name="other")

    args = mock_configure_postgres.call_args.args
    assert args[1] is False
    assert args[4:6] == ("postgres:5432", "other")
    assert "postgres" in load_compose_file(mongo_install / "compose.yaml")["services"]


def test_kept_database_volumes_lists_local_backends_only(mongo_install: Path) -> None:
    save_env_file(
        mongo_install / MONGO_ROLLBACK_ENV, {"DF_MONGO_INITDB_ROOT_USERNAME": "root"}, docker_note=False, quiet=True
    )
    save_env_file(
        mongo_install / POSTGRES_ROLLBACK_ENV, {"DF_POSTGRES_URL": "pg.example:5432"}, docker_note=False, quiet=True
    )

    assert kept_database_volumes(mongo_install) == ["mongo"]


def test_kept_database_volumes_lists_local_postgres(mongo_install: Path) -> None:
    save_env_file(
        mongo_install / POSTGRES_ROLLBACK_ENV, {"DF_POSTGRES_URL": "postgres:5432"}, docker_note=False, quiet=True
    )

    assert kept_database_volumes(mongo_install) == ["postgres"]


EXTERNAL_POSTGRES_ENV = {
    "DF_POSTGRES_URL": "db.example:5432",
    "DF_POSTGRES_USER": "ext-user",
    "DF_POSTGRES_PASSWORD": "ext-password",
    "DF_POSTGRES_DB": "df",
}


@MOCK_CONFIGURE_POSTGRES
def test_add_postgres_external_url_does_not_offer_local_credentials(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    save_env_file(mongo_install / POSTGRES_ROLLBACK_ENV, LOCAL_POSTGRES_ENV, docker_note=False, quiet=True)

    add_postgres(mongo_install, postgres_url="db.example:5432")

    args = mock_configure_postgres.call_args.args
    assert args[1] is True
    assert args[6] == {}


@MOCK_CONFIGURE_POSTGRES
def test_add_postgres_same_external_url_reuses_its_credentials(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    save_env_file(mongo_install / POSTGRES_ROLLBACK_ENV, EXTERNAL_POSTGRES_ENV, docker_note=False, quiet=True)

    add_postgres(mongo_install, postgres_url="db.example:5432")

    assert mock_configure_postgres.call_args.args[6]["df_postgres_user"] == "ext-user"


@MOCK_CONFIGURE_POSTGRES
def test_add_postgres_external_kept_by_rollback_keeps_given_database_name(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    save_env_file(mongo_install / POSTGRES_ROLLBACK_ENV, EXTERNAL_POSTGRES_ENV, docker_note=False, quiet=True)

    add_postgres(mongo_install, postgres_database_name="given")

    assert mock_configure_postgres.call_args.args[4:6] == ("db.example:5432", "given")


@mock.patch("deepfellow.server.utils.postgres_migration.echo")
def test_remove_postgres_after_external_attempt_keeps_local_postgres_settings(
    mock_echo: Mock, mongo_install: Path
) -> None:
    save_env_file(mongo_install / POSTGRES_ROLLBACK_ENV, LOCAL_POSTGRES_ENV, docker_note=False, quiet=True)
    save_env_file(mongo_install / ".env", EXTERNAL_POSTGRES_ENV, quiet=True)

    remove_postgres(mongo_install)

    assert read_env_file(mongo_install / POSTGRES_ROLLBACK_ENV)["DF_POSTGRES_URL"] == "postgres:5432"
    assert kept_database_volumes(mongo_install) == ["postgres"]
    assert "db.example:5432" in mock_echo.warning.call_args.args[0]


@mock.patch("deepfellow.server.utils.postgres_migration.configure_postgres", return_value=EXTERNAL_POSTGRES_ENV)
def test_switch_to_postgres_only_to_external_keeps_local_postgres_settings(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    add_postgres(mongo_install, postgres_url="db.example:5432")
    save_env_file(mongo_install / POSTGRES_ROLLBACK_ENV, LOCAL_POSTGRES_ENV, docker_note=False, quiet=True)

    switch_to_postgres_only(mongo_install)

    assert read_env_file(mongo_install / POSTGRES_ROLLBACK_ENV)["DF_POSTGRES_URL"] == "postgres:5432"


@MOCK_CONFIGURE_POSTGRES
def test_switch_to_mongo_only_restores_mongo_service_kept_by_migration(
    mock_configure_postgres: Mock, mongo_install: Path
) -> None:
    add_postgres(mongo_install)
    compose = load_compose_file(mongo_install / "compose.yaml")
    compose["services"]["mongo"]["image"] = "mongo:7.0.14"
    save_compose_file(compose, mongo_install / "compose.yaml", quiet=True)

    switch_to_postgres_only(mongo_install)
    kept_after_migration = (mongo_install / MONGO_ROLLBACK_SERVICE).is_file()
    switch_to_mongo_only(mongo_install)

    assert kept_after_migration is True
    assert load_compose_file(mongo_install / "compose.yaml")["services"]["mongo"]["image"] == "mongo:7.0.14"
    assert not (mongo_install / MONGO_ROLLBACK_SERVICE).exists()


@mock.patch("deepfellow.server.utils.postgres_migration.resolve_compose_volume_name", return_value=None)
def test_assert_mongo_volume_kept_fails_when_volume_name_is_unknown(
    mock_resolve_volume: Mock, mongo_install: Path
) -> None:
    save_env_file(
        mongo_install / MONGO_ROLLBACK_ENV, {"DF_MONGO_INITDB_ROOT_USERNAME": "root"}, docker_note=False, quiet=True
    )

    with pytest.raises(MigrationError, match="is Docker running"):
        assert_mongo_volume_kept(mongo_install)


@mock.patch("deepfellow.server.utils.postgres_migration.echo")
@mock.patch("deepfellow.server.utils.postgres_migration.write_file_atomically", side_effect=OSError("disk full"))
def test_switch_to_postgres_only_only_warns_about_files_it_cannot_restore(
    mock_write: Mock, mock_echo: Mock, mongo_install: Path
) -> None:
    with pytest.raises(OSError, match="disk full"):
        switch_to_postgres_only(mongo_install)

    assert mock_write.call_count > 1
    assert "Unable to restore" in mock_echo.warning.call_args.args[0]
