# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for common/system.py."""

import os
import signal
import subprocess
import sys
from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.common.state import state
from deepfellow.common.system import (
    SudoRemoveError,
    check_service_directory,
    interrupt_on_termination,
    is_command_available,
    rmtree,
    run,
    run_teed,
)

_REAL_POPEN_KILL = subprocess.Popen.kill


class _CustomError(Exception):
    """Custom exception used to exercise the `raises=` kwarg."""


@mock.patch("deepfellow.common.system.subprocess.run")
def test_run_returns_stdout_on_success(mock_subprocess_run: Mock, directory: Path) -> None:
    mock_subprocess_run.return_value = subprocess.CompletedProcess(args=[], returncode=0, stdout="output")

    result = run(["echo", "hi"], cwd=directory)

    assert result == "output"


@mock.patch("deepfellow.common.system.subprocess.run")
def test_run_extra_env_is_merged_into_subprocess_env(mock_subprocess_run: Mock, directory: Path) -> None:
    mock_subprocess_run.return_value = subprocess.CompletedProcess(args=[], returncode=0, stdout="")

    run(["echo", "hi"], cwd=directory, extra_env={"DF_TEST_SECRET": "hunter2"})

    env = mock_subprocess_run.call_args.kwargs["env"]
    assert env["DF_TEST_SECRET"] == "hunter2"
    assert "PATH" in env


@mock.patch("deepfellow.common.system.echo")
@mock.patch("deepfellow.common.system.subprocess.run")
def test_run_extra_env_values_are_not_logged_on_failure(
    mock_subprocess_run: Mock, mock_echo: Mock, directory: Path
) -> None:
    mock_subprocess_run.side_effect = subprocess.CalledProcessError(1, ["docker"], stderr="boom")

    with pytest.raises(_CustomError):
        run(
            ["docker", "-e", "DF_TEST_SECRET"],
            cwd=directory,
            raises=_CustomError,
            extra_env={"DF_TEST_SECRET": "hunter2"},
        )

    assert "hunter2" not in str(mock_echo.debug.call_args)


@mock.patch("deepfellow.common.system.echo")
@mock.patch("deepfellow.common.system.subprocess.run")
def test_run_called_process_error_raises_custom_exception(
    mock_subprocess_run: Mock, mock_echo: Mock, directory: Path
) -> None:
    mock_subprocess_run.side_effect = subprocess.CalledProcessError(1, ["cmd"], stderr="boom")

    with pytest.raises(_CustomError, match="boom"):
        run(["cmd"], cwd=directory, raises=_CustomError)

    assert mock_echo.error.call_count == 0


@mock.patch("deepfellow.common.system.echo")
@mock.patch("deepfellow.common.system.subprocess.run")
def test_run_called_process_error_without_raises_echoes_stderr_and_exits(
    mock_subprocess_run: Mock, mock_echo: Mock, directory: Path
) -> None:
    mock_subprocess_run.side_effect = subprocess.CalledProcessError(1, ["cmd"], stderr="something failed")

    with pytest.raises(typer.Exit):
        run(["cmd"], cwd=directory)

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call("something failed")


@mock.patch("deepfellow.common.system.echo")
@mock.patch("deepfellow.common.system.subprocess.run")
def test_run_called_process_error_in_debug_mode_reraises(
    mock_subprocess_run: Mock, mock_echo: Mock, directory: Path
) -> None:
    exc = subprocess.CalledProcessError(1, ["cmd"], stderr="something failed")
    mock_subprocess_run.side_effect = exc
    state.debug = True

    with pytest.raises(subprocess.CalledProcessError):
        run(["cmd"], cwd=directory)


@mock.patch("deepfellow.common.system.echo")
@mock.patch("deepfellow.common.system.subprocess.run")
def test_run_os_error_raises_custom_exception(mock_subprocess_run: Mock, mock_echo: Mock, directory: Path) -> None:
    mock_subprocess_run.side_effect = FileNotFoundError(2, "No such file or directory")

    with pytest.raises(_CustomError):
        run(["docker", "compose", "pull"], cwd=directory, raises=_CustomError)

    assert mock_echo.error.call_count == 0


@mock.patch("deepfellow.common.system.echo")
@mock.patch("deepfellow.common.system.subprocess.run")
def test_run_os_error_without_raises_echoes_error_and_exits(
    mock_subprocess_run: Mock, mock_echo: Mock, directory: Path
) -> None:
    mock_subprocess_run.side_effect = FileNotFoundError(2, "No such file or directory")

    with pytest.raises(typer.Exit):
        run(["docker", "compose", "pull"], cwd=directory)

    assert mock_echo.error.call_count == 1


@mock.patch("deepfellow.common.system.echo")
@mock.patch("deepfellow.common.system.subprocess.run")
def test_run_os_error_in_debug_mode_reraises(mock_subprocess_run: Mock, mock_echo: Mock, directory: Path) -> None:
    exc = PermissionError(13, "Permission denied")
    mock_subprocess_run.side_effect = exc
    state.debug = True

    with pytest.raises(PermissionError):
        run(["docker", "compose", "pull"], cwd=directory)


def test_run_quiet_and_capture_output_raises_system_error(directory: Path) -> None:
    with pytest.raises(SystemError, match="ERROR: If quiet then not capture_output"):
        run(["cmd"], cwd=directory, quiet=True, capture_output=True)


@mock.patch("deepfellow.common.system.subprocess.run")
def test_run_quiet_sets_devnull_stdout_and_pipe_stderr(mock_subprocess_run: Mock, directory: Path) -> None:
    mock_subprocess_run.return_value = subprocess.CompletedProcess(args=[], returncode=0, stdout=None)

    run(["cmd"], cwd=directory, quiet=True)

    assert mock_subprocess_run.call_count == 1
    assert mock_subprocess_run.call_args.kwargs["stdout"] == subprocess.DEVNULL
    assert mock_subprocess_run.call_args.kwargs["stderr"] == subprocess.PIPE


@mock.patch("deepfellow.common.system.echo")
@mock.patch("deepfellow.common.system.subprocess.run")
def test_run_called_process_error_with_empty_stderr_skips_echo_error(
    mock_subprocess_run: Mock, mock_echo: Mock, directory: Path
) -> None:
    mock_subprocess_run.side_effect = subprocess.CalledProcessError(1, ["cmd"], stderr="")

    with pytest.raises(typer.Exit):
        run(["cmd"], cwd=directory)

    assert mock_echo.error.call_count == 0


@mock.patch("deepfellow.common.system.echo")
@mock.patch("deepfellow.common.system.subprocess.run")
def test_run_called_process_error_with_only_warning_lines_skips_echo_error(
    mock_subprocess_run: Mock, mock_echo: Mock, directory: Path
) -> None:
    mock_subprocess_run.side_effect = subprocess.CalledProcessError(
        1, ["cmd"], stderr="level=warning: careful\nlevel=info: fyi"
    )

    with pytest.raises(typer.Exit):
        run(["cmd"], cwd=directory)

    assert mock_echo.error.call_count == 0


@mock.patch("deepfellow.common.system.shutil.which")
def test_is_command_available_returns_true_when_found(mock_which: Mock) -> None:
    mock_which.return_value = "/usr/bin/docker"

    result = is_command_available("docker")

    assert result is True
    assert mock_which.call_args == mock.call("docker")


@mock.patch("deepfellow.common.system.shutil.which")
def test_is_command_available_returns_false_when_not_found(mock_which: Mock) -> None:
    mock_which.return_value = None

    result = is_command_available("nonexistent")

    assert result is False


def test_check_service_directory_does_nothing_when_directory_exists(tmp_path: Path) -> None:
    check_service_directory(tmp_path, "infra")


@mock.patch("deepfellow.common.system.echo")
def test_check_service_directory_raises_exit_when_directory_missing(mock_echo: Mock, tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    with pytest.raises(typer.Exit):
        check_service_directory(missing, "infra")

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call("Create Deepfellow infra first.")


@mock.patch("deepfellow.common.system.echo")
def test_check_service_directory_uses_custom_missing_message_when_given(mock_echo: Mock, tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    with pytest.raises(typer.Exit):
        check_service_directory(missing, "infra", missing_message="custom message")

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call("custom message")


@mock.patch("deepfellow.common.system.shutil.rmtree")
def test_rmtree_success(mock_shutil_rmtree: Mock, directory: Path) -> None:
    rmtree(directory)

    assert mock_shutil_rmtree.call_count == 1
    assert mock_shutil_rmtree.call_args == mock.call(directory)


@mock.patch("deepfellow.common.system.run")
@mock.patch("deepfellow.common.system.echo")
@mock.patch("deepfellow.common.system.shutil.rmtree")
def test_rmtree_permission_error_user_confirms_sudo_succeeds(
    mock_shutil_rmtree: Mock,
    mock_echo: Mock,
    mock_run: Mock,
    directory: Path,
) -> None:
    mock_shutil_rmtree.side_effect = PermissionError
    mock_echo.confirm.return_value = True
    mock_run.return_value = ""

    rmtree(directory)

    assert mock_echo.confirm.call_count == 1
    assert mock_run.call_count == 1
    assert mock_run.call_args == mock.call(
        ["sudo", "-n", "rm", "-rf", directory.as_posix()], raises=SudoRemoveError, quiet=True
    )


@mock.patch("deepfellow.common.system.run")
@mock.patch("deepfellow.common.system.echo")
@mock.patch("deepfellow.common.system.shutil.rmtree")
def test_rmtree_permission_error_sudo_fails_raises_exit(
    mock_shutil_rmtree: Mock,
    mock_echo: Mock,
    mock_run: Mock,
    directory: Path,
) -> None:
    mock_shutil_rmtree.side_effect = PermissionError
    mock_echo.confirm.return_value = True
    mock_run.side_effect = SudoRemoveError("sudo: interactive authentication is required")

    with pytest.raises(typer.Exit):
        rmtree(directory)

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call(
        f"sudo rm -rf failed. Remove manually: sudo rm -rf {directory.as_posix()}"
    )


@mock.patch("deepfellow.common.system.echo")
@mock.patch("deepfellow.common.system.subprocess.run")
@mock.patch("deepfellow.common.system.shutil.rmtree")
def test_rmtree_sudo_interactive_auth_required_raises_exit_with_remediation(
    mock_shutil_rmtree: Mock,
    mock_subprocess_run: Mock,
    mock_echo: Mock,
    directory: Path,
) -> None:
    """Regression test: exercises the real `run()`, not a mock of it.

    Mocking `run()` directly (as the other rmtree tests do) hid a real bug where `rmtree()`
    checked `run(...) is None` to detect failure - a contract `run()` never actually honors, since
    it always raises on failure. That left the remediation message unreachable whenever `sudo -n`
    failed for real (e.g. "sudo: interactive authentication is required").
    """
    mock_shutil_rmtree.side_effect = PermissionError
    mock_echo.confirm.return_value = True
    mock_subprocess_run.side_effect = subprocess.CalledProcessError(
        1, ["sudo", "-n", "rm", "-rf"], stderr="sudo: interactive authentication is required\n"
    )

    with pytest.raises(typer.Exit):
        rmtree(directory)

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call(
        f"sudo rm -rf failed. Remove manually: sudo rm -rf {directory.as_posix()}"
    )


@mock.patch("deepfellow.common.system.run")
@mock.patch("deepfellow.common.system.echo")
@mock.patch("deepfellow.common.system.shutil.rmtree")
def test_rmtree_permission_error_user_declines_sudo_raises_exit(
    mock_shutil_rmtree: Mock,
    mock_echo: Mock,
    mock_run: Mock,
    directory: Path,
) -> None:
    mock_shutil_rmtree.side_effect = PermissionError
    mock_echo.confirm.return_value = False

    with pytest.raises(typer.Exit):
        rmtree(directory)

    assert mock_run.call_count == 0
    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call(f"Remove manually: sudo rm -rf {directory.as_posix()}")


def test_run_teed_shows_and_appends_output_owner_only_and_returns_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_file = tmp_path / "report.txt"
    log_file.write_text("earlier\n")
    log_file.chmod(0o644)
    code = "import os, sys; print('out', flush=True); print(os.environ['DF_TEST'], file=sys.stderr); sys.exit(3)"

    result = run_teed([sys.executable, "-c", code], log_file, cwd=tmp_path, extra_env={"DF_TEST": "err"})

    assert result == 3
    assert log_file.read_text() == "earlier\nout\nerr\n"
    assert log_file.stat().st_mode & 0o777 == 0o600
    assert capsys.readouterr().out == "out\nerr\n"


def test_run_teed_gives_the_command_no_stdin(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log_file = tmp_path / "report.txt"
    code = "import sys; print(repr(sys.stdin.read()))"
    read_end, write_end = os.pipe()
    os.write(write_end, b"answer meant for a prompt\n")
    os.close(write_end)
    saved_stdin = os.dup(0)
    os.dup2(read_end, 0)
    try:
        result = run_teed([sys.executable, "-c", code], log_file)
    finally:
        os.dup2(saved_stdin, 0)
        os.close(saved_stdin)

    left_for_the_cli = os.read(read_end, 100)
    os.close(read_end)
    assert result == 0
    assert log_file.read_text() == "''\n"
    assert capsys.readouterr().out == "''\n"
    assert left_for_the_cli == b"answer meant for a prompt\n"


def test_run_teed_creates_log_file_owner_only(tmp_path: Path) -> None:
    log_file = tmp_path / "report.txt"

    result = run_teed([sys.executable, "-c", "pass"], log_file)

    assert result == 0
    assert log_file.read_text() == ""
    assert log_file.stat().st_mode & 0o777 == 0o600


@mock.patch("deepfellow.common.system.subprocess.Popen.kill", autospec=True, side_effect=_REAL_POPEN_KILL)
@mock.patch("deepfellow.common.system.sys.stdout")
def test_run_teed_kills_the_command_when_interrupted(mock_stdout: Mock, mock_kill: Mock, tmp_path: Path) -> None:
    mock_stdout.write.side_effect = KeyboardInterrupt
    code = "import time; print('started', flush=True); time.sleep(30)"

    with pytest.raises(KeyboardInterrupt):
        run_teed([sys.executable, "-c", code], tmp_path / "report.txt")

    assert mock_kill.call_count == 1
    process = mock_kill.call_args.args[0]
    assert process.wait(timeout=5) == -signal.SIGKILL


def test_run_teed_raises_when_the_command_does_not_start(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_teed([str(tmp_path / "missing")], tmp_path / "report.txt")


def test_interrupt_on_termination_turns_sigterm_into_keyboard_interrupt_and_restores_handler() -> None:
    handler_before = signal.getsignal(signal.SIGTERM)

    with pytest.raises(KeyboardInterrupt), interrupt_on_termination():
        os.kill(os.getpid(), signal.SIGTERM)

    assert signal.getsignal(signal.SIGTERM) == handler_before


def test_interrupt_on_termination_turns_sighup_into_keyboard_interrupt_and_restores_handler() -> None:
    handler_before = signal.getsignal(signal.SIGHUP)

    with pytest.raises(KeyboardInterrupt), interrupt_on_termination():
        os.kill(os.getpid(), signal.SIGHUP)

    assert signal.getsignal(signal.SIGHUP) == handler_before
