# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path

import pytest
from typer.testing import CliRunner

from deepfellow.main import app

runner = CliRunner()


@pytest.mark.parametrize(
    "command",
    [
        ["start"],
        ["stop"],
        ["restart"],
        ["status"],
        ["logs"],
        ["update"],
        ["info"],
        ["connect"],
        ["env", "info"],
        ["env", "set", "LOG_LEVEL", "INFO"],
        ["workflows", "list"],
        ["workflows", "show", "my-guard"],
        ["workflows", "remove", "my-guard", "--force"],
    ],
)
def test_ti_command_without_installation_explains_how_to_install(command: list[str], tmp_path: Path) -> None:
    result = runner.invoke(app, ["ti", *command, "--directory", str(tmp_path / "missing")])

    assert result.exit_code == 1
    assert "Run 'ti install' first." in " ".join(result.output.split())


def test_ti_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["ti", "--help"])

    assert result.exit_code == 0
    for name in (
        "install",
        "uninstall",
        "prune",
        "start",
        "stop",
        "restart",
        "status",
        "logs",
        "update",
        "info",
        "connect",
        "disconnect",
        "env",
        "workflows",
    ):
        assert name in result.output


def test_ti_env_help_lists_info_and_set() -> None:
    result = runner.invoke(app, ["ti", "env", "--help"])

    assert result.exit_code == 0
    assert "info" in result.output
    assert "set" in result.output


def test_ti_update_rejects_image_and_tag_together() -> None:
    result = runner.invoke(app, ["ti", "update", "--image", "img:1", "--tag", "v1.0.0"])

    assert result.exit_code == 2


def test_ti_connect_rejects_invalid_ti_url() -> None:
    result = runner.invoke(app, ["ti", "connect", "--ti-url", "not-a-url"])

    assert result.exit_code == 2


def test_ti_install_rejects_port_out_of_range() -> None:
    result = runner.invoke(app, ["ti", "install", "--port", "0"])

    assert result.exit_code == 2


def test_ti_install_rejects_invalid_infra_url() -> None:
    result = runner.invoke(app, ["ti", "install", "--infra-url", "not-a-url"])

    assert result.exit_code == 2


def test_main_help_lists_ti_group() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "ti " in result.output


def test_ti_workflows_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["ti", "workflows", "--help"])

    assert result.exit_code == 0
    for name in ("list", "show", "add", "update", "remove"):
        assert name in result.output
