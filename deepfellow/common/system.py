# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""System utils."""

import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any

import typer

from deepfellow.common.echo import echo
from deepfellow.common.exceptions import reraise_if_debug


def run(
    command: str | list[str],
    cwd: Path | str | None = None,
    raises: type[Exception] | None = None,
    quiet: bool = False,
    shell: bool = False,
    check: bool = True,
    extra_env: Mapping[str, str] | None = None,
    **kwargs: Any,
) -> str | None:
    """Run subbrocess command.

    Calls `subprocess.run` with a preset arguments.

    Raising exception logic:
    - A failure is either `subprocess.CalledProcessError` (command ran, exited non-zero) or an
      `OSError` (command never started - missing executable, invalid `cwd`, permission denied).
      Both are handled the same way.
    - If a custom exception is provided in `raises`, it is raised for either failure mode.
    - Otherwise, `--debug` reraises the original exception; without `--debug`, `run` exits with
      code 1 after printing (for `CalledProcessError`) the filtered stderr, or (for `OSError`)
      the error itself.
    - `run` only returns `None` on success when the caller didn't capture output (no
      `capture_output=True` / `stdout=...`) - a failure never produces a `None` return, it always
      raises. Do not use `run(...) is None` to detect failure; use `raises=` and catch it instead.

    Sample usage:
    ```
    try:
        run(["some", "command"], raises=SomeError)
    except SomeError:
        echo.error("some error")
    ```

    Args:
        command: command to run
        cwd: directory to run from
        raises: exception to be raised if failed
        quiet: mute stdout and stderr
        shell: should subrocess run as shell command
        check: should subprocess raise an issue if failed
        extra_env: additional environment variables for the subprocess only; unlike values placed
            in `command`, they appear neither in the process list nor in the debug log
        kwargs: pass additional kwargs to subrocess.run

    Returns:
        Process's `stdout`, or `None` if the caller didn't capture it.

    Raises:
        - Custom exception, if it is provided in the `raises` kwarg
        - subprocess.CalledProcessError or OSError if in debug mode
    """
    cmd = command
    clean_env = os.environ.copy()
    clean_env.pop("VIRTUAL_ENV", None)
    clean_env.update(extra_env or {})

    if quiet and kwargs.get("capture_output"):
        raise SystemError("ERROR: If quiet then not capture_output")

    if quiet:
        kwargs["stdout"] = subprocess.DEVNULL
        kwargs["stderr"] = subprocess.PIPE

    try:
        process = subprocess.run(
            cmd,
            cwd=cwd,
            shell=shell,
            check=check,
            text=True,
            env=clean_env,
            **kwargs,
        )
    except subprocess.CalledProcessError as exc_info:
        echo.debug(f"Failed to run command {command} {cwd=}")
        if raises is not None:
            raise raises(exc_info.stderr) from exc_info

        if exc_info.stderr:
            error_lines = [
                line
                for line in exc_info.stderr.splitlines()
                if "level=warning" not in line and "level=info" not in line
            ]
            if error_lines:
                echo.error("\n".join(error_lines).strip())
        reraise_if_debug(exc_info)
    except OSError as exc_info:
        echo.debug(f"Failed to start command {command} {cwd=}: {exc_info}")
        if raises is not None:
            raise raises(str(exc_info)) from exc_info

        echo.error(str(exc_info))
        reraise_if_debug(exc_info)
    else:
        return process.stdout


def run_teed(
    command: list[str], log_file: Path, cwd: Path | None = None, extra_env: Mapping[str, str] | None = None
) -> int:
    """Run `command`, showing its output and appending it to `log_file` (created owner-only, `0600`).

    stdout and stderr are merged, line by line, as they come. Unlike `run()`, a non-zero exit is
    returned, not raised. If interrupted, the command is killed before the exception propagates.
    The command gets no stdin, so it can't take input meant for the CLI's own prompts.

    Args:
        command: Command to run.
        log_file: File the output is appended to.
        cwd: Directory to run from.
        extra_env: Additional environment variables for the subprocess only (see `run()`).

    Returns:
        The command's exit code.

    Raises:
        OSError: If the command can't be started or `log_file` can't be written.
    """
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env.update(extra_env or {})
    fd = os.open(log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    log_file.chmod(0o600)
    with (
        os.fdopen(fd, "a", encoding="utf-8") as log,
        subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as process,
    ):
        try:
            for line in process.stdout or ():
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
        except BaseException:
            process.kill()
            raise
        return process.wait()


class SudoRemoveError(Exception):
    """Raised when ``sudo -n rm -rf`` fails to remove a directory tree."""


def rmtree(path: Path) -> None:
    """Remove a directory tree, falling back to ``sudo rm -rf`` on PermissionError.

    Docker containers create root-owned files the CLI user cannot remove.
    On failure, prompts the user to retry with sudo (auto-confirmed with --yes).
    """
    try:
        shutil.rmtree(path)
    except PermissionError:
        pass
    else:
        return

    echo.warning(f"Cannot remove {path.as_posix()}: permission denied (Docker-owned files).")
    if echo.confirm("Retry with sudo?", default=True):
        try:
            run(["sudo", "-n", "rm", "-rf", path.as_posix()], raises=SudoRemoveError, quiet=True)
        except SudoRemoveError:
            echo.error(f"sudo rm -rf failed. Remove manually: sudo rm -rf {path.as_posix()}")
            raise typer.Exit(1) from None
    else:
        echo.error(f"Remove manually: sudo rm -rf {path.as_posix()}")
        raise typer.Exit(1)


def is_command_available(command: str) -> bool:
    """Check if command is accessible in the system."""
    return shutil.which(command) is not None


def check_service_directory(directory: Path, service_name: str, missing_message: str | None = None) -> None:
    """Check if service directory exist."""
    if not directory.is_dir():
        echo.error(missing_message or f"Create Deepfellow {service_name} first.")
        raise typer.Exit(1)


@contextmanager
def interrupt_on_termination() -> Iterator[None]:
    """Turn SIGTERM and SIGHUP (e.g. a closed SSH session) into `KeyboardInterrupt` while the block runs.

    So a long operation stopped that way takes back what it added, like one stopped with Ctrl-C.
    """

    def interrupt(signum: int, frame: FrameType | None) -> None:  # noqa: ARG001
        raise KeyboardInterrupt

    signums = [signal.SIGTERM] + ([signal.SIGHUP] if hasattr(signal, "SIGHUP") else [])
    previous = {signum: signal.signal(signum, interrupt) for signum in signums}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
