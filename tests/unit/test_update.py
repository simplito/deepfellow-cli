# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import inspect
from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer
from typer.models import OptionInfo
from typer.testing import CliRunner

from deepfellow.common.defaults import DF_POSTGRES_DB, DF_POSTGRES_PORT, DF_POSTGRES_URL, DF_SERVER_SNAPSHOT_DIRECTORY
from deepfellow.common.exceptions import DockerNetworkError
from deepfellow.common.state import state
from deepfellow.main import app
from deepfellow.server.update import update_server
from deepfellow.update import (
    ServerMigrationOptions,
    UpdateStepsError,
    _run_step,
    _update_components,
    _uses_local_image,
    update,
)

DEFAULT_SNAPSHOT_DIR = DF_SERVER_SNAPSHOT_DIRECTORY.expanduser().absolute()


def test_run_step_returns_true_when_step_succeeds() -> None:
    step = Mock()

    result = _run_step(step)

    assert result is True
    assert step.call_count == 1


def test_run_step_returns_false_when_step_raises_typer_exit() -> None:
    step = Mock(side_effect=typer.Exit(1))

    result = _run_step(step)

    assert result is False


@mock.patch.object(state, "debug", True)
def test_run_step_returns_false_when_step_raises_in_debug_mode() -> None:
    step = Mock(side_effect=DockerNetworkError("network gone"))

    result = _run_step(step)

    assert result is False


@mock.patch("deepfellow.update.load_compose_file")
def test_uses_local_image_returns_true_when_pull_policy_never(mock_load_compose_file: Mock) -> None:
    mock_load_compose_file.return_value = {"services": {"infra": {"pull_policy": "never"}}}

    result = _uses_local_image(Path("/some/dir"), "infra")

    assert result is True


@mock.patch("deepfellow.update.load_compose_file")
def test_uses_local_image_returns_false_when_pull_policy_absent(mock_load_compose_file: Mock) -> None:
    mock_load_compose_file.return_value = {"services": {"infra": {}}}

    result = _uses_local_image(Path("/some/dir"), "infra")

    assert result is False


@mock.patch("deepfellow.update.run")
@mock.patch("deepfellow.update.shutil.which", return_value="/usr/bin/deepfellow")
@mock.patch("deepfellow.update.update_server")
@mock.patch("deepfellow.update.update_infra")
@mock.patch("deepfellow.update.update_cli")
def test_update_reexecs_remaining_steps_after_cli_update(
    mock_update_cli: Mock,
    mock_update_infra: Mock,
    mock_update_server: Mock,
    mock_which: Mock,
    mock_run: Mock,
) -> None:
    update(skip_cli=False)

    assert mock_update_cli.call_count == 1
    assert mock_which.call_args == mock.call("deepfellow")
    assert mock_run.call_count == 1
    assert mock_run.call_args == mock.call(
        [
            "/usr/bin/deepfellow",
            "--config",
            str(state.cli_config_file),
            "--secrets",
            str(state.cli_secrets_file),
            "update",
            "--skip-cli",
            "--snapshot-dir",
            DEFAULT_SNAPSHOT_DIR.as_posix(),
        ],
        raises=UpdateStepsError,
    )
    assert mock_update_infra.call_count == 0
    assert mock_update_server.call_count == 0


@pytest.mark.parametrize(
    ("attribute", "flag"),
    [
        ("debug", "--debug"),
        ("yes", "--yes"),
        ("non_interactive", "--non-interactive"),
    ],
)
@mock.patch("deepfellow.update.run")
@mock.patch("deepfellow.update.shutil.which", return_value="/usr/bin/deepfellow")
@mock.patch("deepfellow.update.update_cli")
def test_update_forwards_global_flags_to_new_process(
    mock_update_cli: Mock,
    mock_which: Mock,
    mock_run: Mock,
    attribute: str,
    flag: str,
) -> None:
    setattr(state, attribute, True)

    update(skip_cli=False)

    command = mock_run.call_args.args[0]
    assert flag in command
    assert command.index(flag) < command.index("update")
    assert {"--debug", "--yes", "--non-interactive"} & set(command) == {flag}


@mock.patch("deepfellow.update.run")
@mock.patch("deepfellow.update.shutil.which", return_value="/usr/bin/deepfellow")
@mock.patch("deepfellow.update.update_cli")
def test_update_forwards_config_and_secrets_paths_to_new_process(
    mock_update_cli: Mock,
    mock_which: Mock,
    mock_run: Mock,
    tmp_path: Path,
) -> None:
    state.cli_config_file = tmp_path / "custom-config"
    state.cli_secrets_file = tmp_path / "custom-secrets"

    update(skip_cli=False)

    command = mock_run.call_args.args[0]
    assert command[1:5] == ["--config", str(tmp_path / "custom-config"), "--secrets", str(tmp_path / "custom-secrets")]


@mock.patch("deepfellow.update.run")
@mock.patch("deepfellow.update.shutil.which")
@mock.patch("deepfellow.update.load_compose_file")
@mock.patch("deepfellow.update.get_default_server_directory")
@mock.patch("deepfellow.update.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.update.update_server")
@mock.patch("deepfellow.update.update_infra")
@mock.patch("deepfellow.update.update_cli")
def test_update_skip_cli_runs_steps_in_process(
    mock_update_cli: Mock,
    mock_update_infra: Mock,
    mock_update_server: Mock,
    mock_infra_dir: Mock,
    mock_get_server_dir: Mock,
    mock_load_compose_file: Mock,
    mock_which: Mock,
    mock_run: Mock,
) -> None:
    mock_infra_dir.is_dir.return_value = True
    server_dir = mock_get_server_dir.return_value
    server_dir.is_dir.return_value = True
    mock_load_compose_file.return_value = {"services": {}}

    update(skip_cli=True)

    assert mock_update_cli.call_count == 0
    assert mock_which.call_count == 0
    assert mock_run.call_count == 0
    assert mock_update_infra.call_count == 1
    assert mock_update_infra.call_args == mock.call(
        directory=mock_infra_dir, image=None, local_image=False, tag=None, skip_version_check=False
    )
    assert mock_update_server.call_count == 1
    assert mock_update_server.call_args == mock.call(
        server_dir,
        nightshift=None,
        migrate_database=False,
        wipe_postgres=False,
        allow_drift=False,
        skip_unmappable=False,
        snapshot_dir=DEFAULT_SNAPSHOT_DIR,
        postgres_url=DF_POSTGRES_URL,
        postgres_port=DF_POSTGRES_PORT,
        postgres_database_name=DF_POSTGRES_DB,
        postgres_username="",
        postgres_password="",
        skip_service_upgrade=False,
    )


@mock.patch("deepfellow.update.get_default_server_directory")
@mock.patch("deepfellow.common.registry.list_image_tags", return_value=["0.38.1", "0.38.0"])
@mock.patch("deepfellow.common.version.cli_version", return_value="0.38.0")
@mock.patch("deepfellow.common.registry.echo")
@mock.patch("deepfellow.infra.update.run")
@mock.patch("deepfellow.infra.update.assert_docker")
@mock.patch("deepfellow.infra.update.check_infra_directory")
def test_update_components_refuses_to_downgrade_installed_infra(
    mock_check_infra_directory: Mock,
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_echo: Mock,
    mock_cli_version: Mock,
    mock_list_image_tags: Mock,
    mock_get_server_dir: Mock,
    tmp_path: Path,
) -> None:
    # The real `update_infra` runs here, so that the options `_update_components` leaves out are the real defaults.
    infra_dir = tmp_path / "infra"
    infra_dir.mkdir()
    (infra_dir / ".env").write_text("DF_INFRA_IMAGE=hub.example.com/df/infra:0.39.0\n")
    compose_file = infra_dir / "compose.yaml"
    compose_file.write_text("services:\n  infra:\n    image: ${DF_INFRA_IMAGE}\n")
    mock_get_server_dir.return_value = tmp_path / "no-server"

    with mock.patch("deepfellow.update.DF_INFRA_DIRECTORY", infra_dir):
        result = _update_components()

    assert result is False
    assert mock_run.call_count == 0
    assert "newer than" in mock_echo.error.call_args.args[0]
    assert (infra_dir / ".env").read_text() == "DF_INFRA_IMAGE=hub.example.com/df/infra:0.39.0\n"
    assert compose_file.read_text() == "services:\n  infra:\n    image: ${DF_INFRA_IMAGE}\n"


@pytest.mark.parametrize(
    ("non_interactive", "yes", "expected_nightshift"),
    [(True, False, False), (True, True, None), (False, False, None), (False, True, None)],
)
@mock.patch("deepfellow.update.load_compose_file", return_value={"services": {}})
@mock.patch("deepfellow.update.get_default_server_directory")
@mock.patch("deepfellow.update.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.update.update_server")
@mock.patch("deepfellow.update.update_infra")
def test_update_skip_cli_skips_nightshift_only_when_unattended(
    mock_update_infra: Mock,
    mock_update_server: Mock,
    mock_infra_dir: Mock,
    mock_get_server_dir: Mock,
    mock_load_compose_file: Mock,
    non_interactive: bool,
    yes: bool,
    expected_nightshift: bool | None,
) -> None:
    mock_infra_dir.is_dir.return_value = False
    mock_get_server_dir.return_value.is_dir.return_value = True
    state.non_interactive = non_interactive
    state.yes = yes

    update(skip_cli=True)

    assert mock_update_server.call_count == 1
    assert mock_update_server.call_args.kwargs["nightshift"] is expected_nightshift


@mock.patch("deepfellow.update.run")
@mock.patch("deepfellow.update.shutil.which")
@mock.patch("deepfellow.update.load_compose_file")
@mock.patch("deepfellow.update.get_default_server_directory")
@mock.patch("deepfellow.update.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.update.update_server")
@mock.patch("deepfellow.update.update_infra")
@mock.patch("deepfellow.update.update_cli", side_effect=typer.Exit(1))
def test_update_falls_back_to_in_process_when_cli_update_fails(
    mock_update_cli: Mock,
    mock_update_infra: Mock,
    mock_update_server: Mock,
    mock_infra_dir: Mock,
    mock_get_server_dir: Mock,
    mock_load_compose_file: Mock,
    mock_which: Mock,
    mock_run: Mock,
) -> None:
    mock_infra_dir.is_dir.return_value = True
    mock_get_server_dir.return_value.is_dir.return_value = True
    mock_load_compose_file.return_value = {"services": {}}

    with pytest.raises(typer.Exit) as exc_info:
        update(skip_cli=False)

    assert exc_info.value.exit_code == 1
    assert mock_which.call_count == 0
    assert mock_run.call_count == 0
    assert mock_update_infra.call_count == 1
    assert mock_update_server.call_count == 1


@mock.patch("deepfellow.update.echo")
@mock.patch("deepfellow.update.run")
@mock.patch("deepfellow.update.shutil.which", return_value=None)
@mock.patch("deepfellow.update.load_compose_file")
@mock.patch("deepfellow.update.get_default_server_directory")
@mock.patch("deepfellow.update.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.update.update_server")
@mock.patch("deepfellow.update.update_infra")
@mock.patch("deepfellow.update.update_cli")
def test_update_falls_back_to_in_process_when_executable_not_found(
    mock_update_cli: Mock,
    mock_update_infra: Mock,
    mock_update_server: Mock,
    mock_infra_dir: Mock,
    mock_get_server_dir: Mock,
    mock_load_compose_file: Mock,
    mock_which: Mock,
    mock_run: Mock,
    mock_echo: Mock,
) -> None:
    mock_infra_dir.is_dir.return_value = True
    mock_get_server_dir.return_value.is_dir.return_value = True
    mock_load_compose_file.return_value = {"services": {}}

    update(skip_cli=False)

    assert mock_update_cli.call_count == 1
    assert mock_run.call_count == 0
    assert mock_update_infra.call_count == 1
    assert mock_update_server.call_count == 1
    assert mock_echo.warning.call_count == 1
    assert "isn't on PATH" in mock_echo.warning.call_args.args[0]


def test_update_skip_cli_hidden_from_help() -> None:
    result = CliRunner().invoke(app, ["update", "--help"])

    assert result.exit_code == 0
    assert "--skip-cli" not in result.output


def _start_failure() -> UpdateStepsError:
    """Build the error `run()` raises when the process can't be started (the OSError is chained)."""
    exc = UpdateStepsError("[Errno 13] Permission denied")
    exc.__cause__ = PermissionError(13, "Permission denied")
    return exc


@mock.patch("deepfellow.update.echo")
@mock.patch("deepfellow.update.update_server")
@mock.patch("deepfellow.update.update_infra")
@mock.patch("deepfellow.update.run", side_effect=UpdateStepsError(None))
@mock.patch("deepfellow.update.shutil.which", return_value="/usr/bin/deepfellow")
@mock.patch("deepfellow.update.update_cli")
def test_update_exits_1_when_new_process_fails(
    mock_update_cli: Mock,
    mock_which: Mock,
    mock_run: Mock,
    mock_update_infra: Mock,
    mock_update_server: Mock,
    mock_echo: Mock,
) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        update(skip_cli=False)

    assert exc_info.value.exit_code == 1
    assert mock_run.call_count == 1
    assert mock_update_infra.call_count == 0
    assert mock_update_server.call_count == 0
    assert mock_echo.error.call_count == 1
    message = mock_echo.error.call_args.args[0]
    assert "/usr/bin/deepfellow" in message
    assert "`deepfellow update --skip-cli`" in message


@mock.patch("deepfellow.update.echo")
@mock.patch("deepfellow.update.load_compose_file", return_value={"services": {}})
@mock.patch("deepfellow.update.get_default_server_directory")
@mock.patch("deepfellow.update.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.update.update_server")
@mock.patch("deepfellow.update.update_infra")
@mock.patch("deepfellow.update.run", side_effect=_start_failure())
@mock.patch("deepfellow.update.shutil.which", return_value="/usr/bin/deepfellow")
@mock.patch("deepfellow.update.update_cli")
def test_update_falls_back_to_in_process_when_new_process_cant_start(
    mock_update_cli: Mock,
    mock_which: Mock,
    mock_run: Mock,
    mock_update_infra: Mock,
    mock_update_server: Mock,
    mock_infra_dir: Mock,
    mock_get_server_dir: Mock,
    mock_load_compose_file: Mock,
    mock_echo: Mock,
) -> None:
    mock_infra_dir.is_dir.return_value = True
    mock_get_server_dir.return_value.is_dir.return_value = True

    update(skip_cli=False, migrate_database=True)

    assert mock_run.call_count == 1
    assert mock_update_infra.call_count == 1
    assert mock_update_server.call_count == 1
    assert mock_update_server.call_args.kwargs["migrate_database"] is True
    assert mock_echo.error.call_count == 0
    assert mock_echo.warning.call_count == 1
    message = mock_echo.warning.call_args.args[0]
    assert "/usr/bin/deepfellow" in message
    assert "Permission denied" in message


@mock.patch("deepfellow.update.echo")
@mock.patch("deepfellow.update.load_compose_file", return_value={"services": {}})
@mock.patch("deepfellow.update.get_default_server_directory")
@mock.patch("deepfellow.update.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.update.update_server")
@mock.patch("deepfellow.update.update_infra", side_effect=typer.Exit(1))
@mock.patch("deepfellow.update.run", side_effect=_start_failure())
@mock.patch("deepfellow.update.shutil.which", return_value="/usr/bin/deepfellow")
@mock.patch("deepfellow.update.update_cli")
def test_update_exits_1_when_in_process_fallback_step_fails(
    mock_update_cli: Mock,
    mock_which: Mock,
    mock_run: Mock,
    mock_update_infra: Mock,
    mock_update_server: Mock,
    mock_infra_dir: Mock,
    mock_get_server_dir: Mock,
    mock_load_compose_file: Mock,
    mock_echo: Mock,
) -> None:
    mock_infra_dir.is_dir.return_value = True
    mock_get_server_dir.return_value.is_dir.return_value = True

    with pytest.raises(typer.Exit) as exc_info:
        update(skip_cli=False)

    assert exc_info.value.exit_code == 1
    assert mock_update_server.call_count == 1


@mock.patch("deepfellow.update.echo")
@mock.patch("deepfellow.update.get_default_server_directory")
@mock.patch("deepfellow.update.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.update.update_server")
@mock.patch("deepfellow.update.update_infra")
def test_update_skips_missing_infra_and_server(
    mock_update_infra: Mock,
    mock_update_server: Mock,
    mock_infra_dir: Mock,
    mock_get_server_dir: Mock,
    mock_echo: Mock,
) -> None:
    mock_infra_dir.is_dir.return_value = False
    mock_get_server_dir.return_value.is_dir.return_value = False

    update(skip_cli=True)

    assert mock_update_infra.call_count == 0
    assert mock_update_server.call_count == 0
    assert mock_echo.info.call_count == 2


@mock.patch("deepfellow.update.echo")
@mock.patch("deepfellow.update.load_compose_file")
@mock.patch("deepfellow.update.get_default_server_directory")
@mock.patch("deepfellow.update.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.update.update_server")
@mock.patch("deepfellow.update.update_infra")
def test_update_skips_infra_and_server_pinned_to_local_image(
    mock_update_infra: Mock,
    mock_update_server: Mock,
    mock_infra_dir: Mock,
    mock_get_server_dir: Mock,
    mock_load_compose_file: Mock,
    mock_echo: Mock,
) -> None:
    mock_infra_dir.is_dir.return_value = True
    mock_get_server_dir.return_value.is_dir.return_value = True
    mock_load_compose_file.return_value = {
        "services": {"infra": {"pull_policy": "never"}, "server": {"pull_policy": "never"}}
    }

    update(skip_cli=True)

    assert mock_update_infra.call_count == 0
    assert mock_update_server.call_count == 0
    assert mock_echo.info.call_count == 2


@mock.patch("deepfellow.update.load_compose_file")
@mock.patch("deepfellow.update.get_default_server_directory")
@mock.patch("deepfellow.update.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.update.update_server")
@mock.patch("deepfellow.update.update_infra", side_effect=typer.Exit(1))
def test_update_skip_cli_exits_1_when_a_step_fails(
    mock_update_infra: Mock,
    mock_update_server: Mock,
    mock_infra_dir: Mock,
    mock_get_server_dir: Mock,
    mock_load_compose_file: Mock,
) -> None:
    mock_infra_dir.is_dir.return_value = True
    mock_get_server_dir.return_value.is_dir.return_value = True
    mock_load_compose_file.return_value = {"services": {}}

    with pytest.raises(typer.Exit) as exc_info:
        update(skip_cli=True)

    assert exc_info.value.exit_code == 1
    assert mock_update_server.call_count == 1


@mock.patch("deepfellow.update.run")
@mock.patch("deepfellow.update.shutil.which", return_value="/usr/bin/deepfellow")
@mock.patch("deepfellow.update.update_cli")
def test_update_forwards_server_migration_options_to_new_process(
    mock_update_cli: Mock, mock_which: Mock, mock_run: Mock
) -> None:
    update(
        skip_cli=False,
        migrate_database=True,
        wipe_postgres=True,
        allow_drift=True,
        skip_unmappable=True,
        snapshot_dir=Path("~/snapshots"),
        postgres_url="db.example:5432",
        postgres_port=5433,
        postgres_database_name="pg-db",
        postgres_username="pg-user",
        postgres_password="pg-password",
        skip_service_upgrade=True,
    )

    command = mock_run.call_args.args[0]
    assert command[command.index("update") :] == [
        "update",
        "--skip-cli",
        "--migrate-database",
        "--wipe-postgres",
        "--allow-drift",
        "--skip-unmappable",
        "--skip-service-upgrade",
        "--snapshot-dir",
        (Path.home() / "snapshots").as_posix(),
        "--postgres-url",
        "db.example:5432",
        "--postgres-port",
        "5433",
        "--postgres-database-name",
        "pg-db",
        "--postgres-username",
        "pg-user",
        "--postgres-password",
        "pg-password",
    ]


@mock.patch("deepfellow.update.load_compose_file", return_value={"services": {}})
@mock.patch("deepfellow.update.get_default_server_directory")
@mock.patch("deepfellow.update.DF_INFRA_DIRECTORY")
@mock.patch("deepfellow.update.update_server")
@mock.patch("deepfellow.update.update_infra")
def test_update_skip_cli_passes_server_migration_options_to_server_update(
    mock_update_infra: Mock,
    mock_update_server: Mock,
    mock_infra_dir: Mock,
    mock_get_server_dir: Mock,
    mock_load_compose_file: Mock,
    tmp_path: Path,
) -> None:
    mock_infra_dir.is_dir.return_value = False
    mock_get_server_dir.return_value.is_dir.return_value = True

    update(
        skip_cli=True,
        migrate_database=True,
        wipe_postgres=True,
        skip_unmappable=True,
        snapshot_dir=tmp_path / "snapshots",
        postgres_url="db.example:5432",
        postgres_username="pg-user",
        skip_service_upgrade=True,
    )

    assert mock_update_server.call_args.kwargs == {
        "nightshift": None,
        "migrate_database": True,
        "wipe_postgres": True,
        "allow_drift": False,
        "skip_unmappable": True,
        "snapshot_dir": tmp_path / "snapshots",
        "postgres_url": "db.example:5432",
        "postgres_port": DF_POSTGRES_PORT,
        "postgres_database_name": DF_POSTGRES_DB,
        "postgres_username": "pg-user",
        "postgres_password": "",
        "skip_service_upgrade": True,
    }


def test_server_migration_options_default_flags_name_only_the_snapshot_dir() -> None:
    assert ServerMigrationOptions().flags() == ["--snapshot-dir", DF_SERVER_SNAPSHOT_DIRECTORY.as_posix()]


def test_update_server_has_no_typer_defaults_for_other_commands_to_inherit() -> None:
    defaults = [parameter.default for parameter in inspect.signature(update_server).parameters.values()]

    assert not [default for default in defaults if isinstance(default, OptionInfo)]


def test_update_help_shows_server_migration_options() -> None:
    result = CliRunner().invoke(app, ["update", "--help"])

    for option in ("--migrate-database", "--wipe-postgres", "--snapshot-dir", "--skip-service-upgrade"):
        assert option in result.output
