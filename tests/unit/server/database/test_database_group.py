# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for the `deepfellow server database` command group."""

import re

import pytest
from typer.testing import CliRunner

from deepfellow.main import app

runner = CliRunner()


def test_server_database_help_lists_only_status_rollback_and_cleanup() -> None:
    # Act
    result = runner.invoke(app, ["server", "database", "--help"])

    # Assert
    assert result.exit_code == 0
    commands = re.findall(r"^│ (\w+)\s", result.output, flags=re.MULTILINE)
    assert sorted(commands) == ["cleanup", "rollback", "status"]


@pytest.mark.parametrize("command", ["migrate", "check"])
def test_server_database_removed_command_is_unknown(command: str) -> None:
    # Act
    result = runner.invoke(app, ["server", "database", command])

    # Assert
    assert result.exit_code == 2
    assert "No such command" in result.output
