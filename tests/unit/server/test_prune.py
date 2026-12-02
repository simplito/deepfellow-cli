# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

from deepfellow.common.docker import DockerError
from deepfellow.server.prune import prune

_DOWN_COMMAND = ["docker", "compose", "down", "-v"]


@mock.patch("deepfellow.server.prune.echo")
@mock.patch("deepfellow.server.prune.set_default_server_directory")
@mock.patch("deepfellow.server.prune.get_default_server_directory")
@mock.patch("deepfellow.server.prune.rmtree")
@mock.patch("deepfellow.server.prune.run")
@mock.patch("deepfellow.server.prune.assert_docker")
@mock.patch("deepfellow.server.prune.check_server_directory")
def test_prune_checks_server_directory(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_rmtree: Mock,
    mock_get_default_server_directory: Mock,
    mock_set_default_server_directory: Mock,
    mock_echo: Mock,
    directory: Path,
) -> None:
    mock_get_default_server_directory.return_value = Path("/other/dir")

    prune(directory=directory)

    assert mock_check_server_directory.call_count == 1
    assert mock_check_server_directory.call_args == mock.call(directory)
    assert mock_assert_docker.call_count == 1
    assert mock_assert_docker.call_args == mock.call()


@mock.patch("deepfellow.server.prune.echo")
@mock.patch("deepfellow.server.prune.set_default_server_directory")
@mock.patch("deepfellow.server.prune.get_default_server_directory")
@mock.patch("deepfellow.server.prune.rmtree")
@mock.patch("deepfellow.server.prune.run")
@mock.patch("deepfellow.server.prune.assert_docker")
@mock.patch("deepfellow.server.prune.check_server_directory")
def test_prune_tears_down_stack_before_removing_files(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_rmtree: Mock,
    mock_get_default_server_directory: Mock,
    mock_set_default_server_directory: Mock,
    mock_echo: Mock,
    directory: Path,
) -> None:
    mock_get_default_server_directory.return_value = Path("/other/dir")
    _mock_manager = Mock()
    _mock_manager.attach_mock(mock_run, "run")
    _mock_manager.attach_mock(mock_rmtree, "rmtree")

    prune(directory=directory)

    assert mock_run.call_count == 1
    assert mock_run.call_args == mock.call(_DOWN_COMMAND, directory, quiet=True)
    assert mock_rmtree.call_count == 1
    assert mock_rmtree.call_args == mock.call(directory)
    assert _mock_manager.mock_calls == [
        mock.call.run(_DOWN_COMMAND, directory, quiet=True),
        mock.call.rmtree(directory),
    ]


@mock.patch("deepfellow.server.prune.echo")
@mock.patch("deepfellow.server.prune.set_default_server_directory")
@mock.patch("deepfellow.server.prune.get_default_server_directory")
@mock.patch("deepfellow.server.prune.rmtree")
@mock.patch("deepfellow.server.prune.run")
@mock.patch("deepfellow.server.prune.assert_docker")
@mock.patch("deepfellow.server.prune.check_server_directory")
def test_prune_resets_default_server_directory_when_matching(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_rmtree: Mock,
    mock_get_default_server_directory: Mock,
    mock_set_default_server_directory: Mock,
    mock_echo: Mock,
    directory: Path,
) -> None:
    mock_get_default_server_directory.return_value = directory

    prune(directory=directory)

    assert mock_set_default_server_directory.call_count == 1
    assert mock_set_default_server_directory.call_args == mock.call("", True)


@mock.patch("deepfellow.server.prune.echo")
@mock.patch("deepfellow.server.prune.set_default_server_directory")
@mock.patch("deepfellow.server.prune.get_default_server_directory")
@mock.patch("deepfellow.server.prune.rmtree")
@mock.patch("deepfellow.server.prune.run")
@mock.patch("deepfellow.server.prune.assert_docker")
@mock.patch("deepfellow.server.prune.check_server_directory")
def test_prune_keeps_default_server_directory_when_not_matching(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_rmtree: Mock,
    mock_get_default_server_directory: Mock,
    mock_set_default_server_directory: Mock,
    mock_echo: Mock,
    directory: Path,
) -> None:
    mock_get_default_server_directory.return_value = Path("/other/dir")

    prune(directory=directory)

    assert mock_set_default_server_directory.call_count == 0


@mock.patch("deepfellow.server.prune.echo")
@mock.patch("deepfellow.server.prune.set_default_server_directory")
@mock.patch("deepfellow.server.prune.get_default_server_directory")
@mock.patch("deepfellow.server.prune.rmtree")
@mock.patch("deepfellow.server.prune.run")
@mock.patch("deepfellow.server.prune.assert_docker")
@mock.patch("deepfellow.server.prune.check_server_directory")
def test_prune_reports_progress_in_order(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_rmtree: Mock,
    mock_get_default_server_directory: Mock,
    mock_set_default_server_directory: Mock,
    mock_echo: Mock,
    directory: Path,
) -> None:
    mock_get_default_server_directory.return_value = Path("/other/dir")

    prune(directory=directory)

    assert mock_echo.info.call_args_list == [
        mock.call("Pruning DeepFellow Server."),
        mock.call("Removing DeepFellow Server containers and volumes."),
        mock.call("Removing Nightshift systemd timers, if any."),
        mock.call("Removing DeepFellow Server files."),
    ]
    assert mock_echo.success.call_count == 1
    assert mock_echo.success.call_args == mock.call("DeepFellow Server pruned.")


@mock.patch("deepfellow.server.prune.echo")
@mock.patch("deepfellow.server.prune.set_default_server_directory")
@mock.patch("deepfellow.server.prune.get_default_server_directory")
@mock.patch("deepfellow.server.prune.remove_nightshift_timers")
@mock.patch("deepfellow.server.prune.rmtree")
@mock.patch("deepfellow.server.prune.run")
@mock.patch("deepfellow.server.prune.assert_docker")
@mock.patch("deepfellow.server.prune.check_server_directory")
def test_prune_removes_nightshift_systemd_timers_before_removing_files(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_rmtree: Mock,
    mock_remove_nightshift_timers: Mock,
    mock_get_default_server_directory: Mock,
    mock_set_default_server_directory: Mock,
    mock_echo: Mock,
    directory: Path,
) -> None:
    mock_get_default_server_directory.return_value = Path("/other/dir")
    _mock_manager = Mock()
    _mock_manager.attach_mock(mock_remove_nightshift_timers, "remove_nightshift_timers")
    _mock_manager.attach_mock(mock_rmtree, "rmtree")

    prune(directory=directory)

    assert mock_remove_nightshift_timers.call_count == 1
    assert mock_remove_nightshift_timers.call_args == mock.call(directory)
    assert _mock_manager.mock_calls == [
        mock.call.remove_nightshift_timers(directory),
        mock.call.rmtree(directory),
    ]


@mock.patch("deepfellow.server.prune.remove_volume")
@mock.patch("deepfellow.server.prune.volume_exists", return_value=True)
@mock.patch("deepfellow.server.prune.resolve_compose_volume_name", return_value="server_mongo")
@mock.patch("deepfellow.server.prune.echo")
@mock.patch("deepfellow.server.prune.set_default_server_directory")
@mock.patch("deepfellow.server.prune.get_default_server_directory")
@mock.patch("deepfellow.server.prune.rmtree")
@mock.patch("deepfellow.server.prune.run")
@mock.patch("deepfellow.server.prune.assert_docker")
@mock.patch("deepfellow.server.prune.check_server_directory")
def test_prune_removes_mongo_volume_kept_by_migration(
    mock_check_server_tmp_path: Mock,
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_rmtree: Mock,
    mock_get_default_server_tmp_path: Mock,
    mock_set_default_server_tmp_path: Mock,
    mock_echo: Mock,
    mock_resolve_volume: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    tmp_path: Path,
) -> None:
    (tmp_path / "mongo-rollback.env").write_text("DF_MONGO_INITDB_ROOT_USERNAME=root\n")
    mock_get_default_server_tmp_path.return_value = Path("/other/dir")
    _mock_manager = Mock()
    _mock_manager.attach_mock(mock_run, "run")
    _mock_manager.attach_mock(mock_remove_volume, "remove_volume")
    _mock_manager.attach_mock(mock_rmtree, "rmtree")

    prune(directory=tmp_path)

    assert mock_resolve_volume.call_args == mock.call(tmp_path, "mongo")
    assert mock_remove_volume.call_count == 1
    assert _mock_manager.mock_calls == [
        mock.call.run(_DOWN_COMMAND, tmp_path, quiet=True),
        mock.call.remove_volume("server_mongo"),
        mock.call.rmtree(tmp_path),
    ]


@mock.patch("deepfellow.server.prune.remove_volume", side_effect=DockerError("in use"))
@mock.patch("deepfellow.server.prune.volume_exists", return_value=True)
@mock.patch("deepfellow.server.prune.resolve_compose_volume_name", return_value="server_postgres")
@mock.patch("deepfellow.server.prune.echo")
@mock.patch("deepfellow.server.prune.set_default_server_directory")
@mock.patch("deepfellow.server.prune.get_default_server_directory")
@mock.patch("deepfellow.server.prune.rmtree")
@mock.patch("deepfellow.server.prune.run")
@mock.patch("deepfellow.server.prune.assert_docker")
@mock.patch("deepfellow.server.prune.check_server_directory")
def test_prune_warns_and_continues_when_kept_volume_removal_fails(
    mock_check_server_tmp_path: Mock,
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_rmtree: Mock,
    mock_get_default_server_tmp_path: Mock,
    mock_set_default_server_tmp_path: Mock,
    mock_echo: Mock,
    mock_resolve_volume: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    tmp_path: Path,
) -> None:
    (tmp_path / "postgres-rollback.env").write_text("DF_POSTGRES_URL=postgres:5432\n")
    mock_get_default_server_tmp_path.return_value = Path("/other/dir")

    prune(directory=tmp_path)

    assert "docker volume rm server_postgres" in mock_echo.warning.call_args.args[0]
    assert mock_rmtree.call_args == mock.call(tmp_path)


@mock.patch("deepfellow.server.prune.remove_volume")
@mock.patch("deepfellow.server.prune.resolve_compose_volume_name")
@mock.patch("deepfellow.server.prune.echo")
@mock.patch("deepfellow.server.prune.set_default_server_directory")
@mock.patch("deepfellow.server.prune.get_default_server_directory")
@mock.patch("deepfellow.server.prune.rmtree")
@mock.patch("deepfellow.server.prune.run")
@mock.patch("deepfellow.server.prune.assert_docker")
@mock.patch("deepfellow.server.prune.check_server_directory")
def test_prune_removes_no_volume_without_rollback_files(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_rmtree: Mock,
    mock_get_default_server_directory: Mock,
    mock_set_default_server_directory: Mock,
    mock_echo: Mock,
    mock_resolve_volume: Mock,
    mock_remove_volume: Mock,
    directory: Path,
) -> None:
    mock_get_default_server_directory.return_value = Path("/other/dir")

    prune(directory=directory)

    assert mock_resolve_volume.call_count == 0
    assert mock_remove_volume.call_count == 0


@mock.patch("deepfellow.server.prune.remove_volume")
@mock.patch("deepfellow.server.prune.volume_exists", return_value=False)
@mock.patch("deepfellow.server.prune.resolve_compose_volume_name", return_value="server_mongo")
@mock.patch("deepfellow.server.prune.echo")
@mock.patch("deepfellow.server.prune.set_default_server_directory")
@mock.patch("deepfellow.server.prune.get_default_server_directory")
@mock.patch("deepfellow.server.prune.rmtree")
@mock.patch("deepfellow.server.prune.run")
@mock.patch("deepfellow.server.prune.assert_docker")
@mock.patch("deepfellow.server.prune.check_server_directory")
def test_prune_skips_kept_volume_that_no_longer_exists(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_run: Mock,
    mock_rmtree: Mock,
    mock_get_default_server_directory: Mock,
    mock_set_default_server_directory: Mock,
    mock_echo: Mock,
    mock_resolve_volume: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    tmp_path: Path,
) -> None:
    (tmp_path / "mongo-rollback.env").write_text("DF_MONGO_INITDB_ROOT_USERNAME=root\n")
    mock_get_default_server_directory.return_value = Path("/other/dir")

    prune(directory=tmp_path)

    assert mock_volume_exists.call_args == mock.call("server_mongo")
    assert mock_remove_volume.call_count == 0
    assert mock_rmtree.call_args == mock.call(tmp_path)
