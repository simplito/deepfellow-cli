# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer
from typer.testing import CliRunner

from deepfellow.common.docker import load_compose_file
from deepfellow.main import app
from deepfellow.ti.env_command.set import set as env_set
from deepfellow.ti.utils.install import read_existing_env

runner = CliRunner()


def _set(directory: Path, name: str, value: str = "", no_restart: bool = False) -> None:
    env_set(directory=directory, env_name=name, env_value=value, no_restart=no_restart)


@mock.patch("deepfellow.ti.env_command.set.offer_restart")
@mock.patch("deepfellow.ti.env_command.set.echo")
def test_env_set_writes_key_in_upper_case_without_df_prefix(
    mock_echo: Mock, mock_offer_restart: Mock, ti_dir: Path
) -> None:
    result = runner.invoke(app, ["ti", "env", "set", "--directory", str(ti_dir), "nemo_endpoint", "http://nemo:8000"])

    assert result.exit_code == 0
    env = read_existing_env(ti_dir)
    assert env["NEMO_ENDPOINT"] == "http://nemo:8000"
    assert "DF_NEMO_ENDPOINT" not in env


@mock.patch("deepfellow.ti.env_command.set.offer_restart")
@mock.patch("deepfellow.ti.env_command.set.echo")
def test_env_set_keeps_other_values_and_offers_restart(mock_echo: Mock, mock_offer_restart: Mock, ti_dir: Path) -> None:
    before = read_existing_env(ti_dir)

    _set(ti_dir, "LOG_LEVEL", "debug", no_restart=True)

    after = read_existing_env(ti_dir)
    assert after["LOG_LEVEL"] == "DEBUG"
    assert {key: value for key, value in after.items() if key != "LOG_LEVEL"} == before
    assert mock_offer_restart.call_args == mock.call(ti_dir, "change", True)


@mock.patch("deepfellow.ti.env_command.set.offer_restart")
@mock.patch("deepfellow.ti.env_command.set.echo")
def test_env_set_port_rebuilds_compose(mock_echo: Mock, mock_offer_restart: Mock, ti_dir: Path) -> None:
    _set(ti_dir, "DF_TI_PORT", "9000")

    assert load_compose_file(ti_dir / "compose.yaml")["services"]["ti"]["ports"] == [":9000:8000"]


@mock.patch("deepfellow.ti.env_command.set.offer_restart")
@mock.patch("deepfellow.ti.env_command.set.echo")
def test_env_set_empty_api_key_generates_new_one(mock_echo: Mock, mock_offer_restart: Mock, ti_dir: Path) -> None:
    _set(ti_dir, "TI_API_KEY")

    env = read_existing_env(ti_dir)
    assert env["TI_API_KEY"] != "ti-api-key"
    assert len(env["TI_API_KEY"]) == 48
    assert "A new TI_API_KEY was generated" in mock_echo.info.call_args.args[0]


@mock.patch("deepfellow.ti.env_command.set.offer_restart")
@mock.patch("deepfellow.ti.env_command.set.echo")
def test_env_set_empty_value_removes_optional_setting(mock_echo: Mock, mock_offer_restart: Mock, ti_dir: Path) -> None:
    _set(ti_dir, "DF_INFRA_URL")

    assert "DF_INFRA_URL" not in read_existing_env(ti_dir)
    assert mock_echo.success.call_args == mock.call(f"DF_INFRA_URL removed from {ti_dir / '.env'}.")


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("DF_TI_IMAGE", "img:2", "ti update"),
        ("DF_TI_LOCAL_IMAGE", "true", "ti update --local-image"),
        ("DF_TI_LOCAL_IMAGE", "", "ti update --local-image"),
        ("CONTEXTAL_URL", "http://contextal", "Contextal is not supported"),
        ("CONTEXTAL_TOKEN", "token", "Contextal is not supported"),
        ("SSL_CERT_FILE", "/etc/ssl/cert.pem", "CA trust bundle"),
        ("PLUGINS_DIR", "/elsewhere", "mounted at /plugins"),
        ("WORKFLOWS_DIR", "/elsewhere", "mounted at /workflows"),
        ("DF_TI_PORT", "", "cannot be removed"),
        ("DF_TI_PORT", "70000", "Invalid DF_TI_PORT"),
        ("DF_INFRA_URL", "not-a-url", "Invalid DF_INFRA_URL"),
        ("LOG_LEVEL", "NOTSET", "Invalid LOG_LEVEL"),
        ("TI_MAX_INPUT_CHARS", "-1", "Invalid TI_MAX_INPUT_CHARS"),
        ("TI_OTEL_TRACING_ENABLED", "yes", "Invalid TI_OTEL_TRACING_ENABLED"),
        ("1BAD", "x", "not a valid setting name"),
    ],
)
@mock.patch("deepfellow.ti.env_command.set.offer_restart")
@mock.patch("deepfellow.ti.env_command.set.echo")
def test_env_set_rejects_invalid_change_and_writes_nothing(
    mock_echo: Mock, mock_offer_restart: Mock, ti_dir: Path, key: str, value: str, message: str
) -> None:
    before = (ti_dir / ".env").read_text()

    with pytest.raises(typer.Exit):
        _set(ti_dir, key, value)

    assert message in mock_echo.error.call_args.args[0]
    assert (ti_dir / ".env").read_text() == before
    assert mock_offer_restart.call_count == 0


@mock.patch("deepfellow.ti.env_command.set.offer_restart")
@mock.patch("deepfellow.ti.env_command.set.echo")
def test_env_set_unknown_key_warns_that_it_is_passed_as_given(
    mock_echo: Mock, mock_offer_restart: Mock, ti_dir: Path
) -> None:
    _set(ti_dir, "SOMETHING_ELSE", "x")

    assert read_existing_env(ti_dir)["SOMETHING_ELSE"] == "x"
    assert mock_echo.warning.call_args == mock.call(
        "SOMETHING_ELSE is not a known DeepFellow Threat Intelligence setting; it is written to .env and passed to TI "
        "as given."
    )


@mock.patch("deepfellow.ti.env_command.set.offer_restart")
@mock.patch("deepfellow.ti.env_command.set.echo")
def test_env_set_accepts_positive_size_limit(mock_echo: Mock, mock_offer_restart: Mock, ti_dir: Path) -> None:
    _set(ti_dir, "TI_MAX_INPUT_CHARS", "128000")

    assert read_existing_env(ti_dir)["TI_MAX_INPUT_CHARS"] == "128000"


@mock.patch("deepfellow.ti.env_command.set.offer_restart")
@mock.patch("deepfellow.ti.env_command.set.echo")
def test_env_set_stores_flag_in_lower_case(mock_echo: Mock, mock_offer_restart: Mock, ti_dir: Path) -> None:
    _set(ti_dir, "TI_OTEL_TRACING_ENABLED", "TRUE")

    assert read_existing_env(ti_dir)["TI_OTEL_TRACING_ENABLED"] == "true"


@mock.patch("deepfellow.ti.env_command.set.offer_restart")
@mock.patch("deepfellow.ti.env_command.set.echo")
def test_env_set_rejects_value_with_line_break(mock_echo: Mock, mock_offer_restart: Mock, ti_dir: Path) -> None:
    with pytest.raises(typer.Exit):
        _set(ti_dir, "NEMO_ENDPOINT", "http://nemo\nX=1")

    assert mock_echo.error.call_args == mock.call("NEMO_ENDPOINT must not contain a line break.")
