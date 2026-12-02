# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.ti.env_command.info import ENV_METADATA, info
from deepfellow.ti.utils.install import (
    BIND_ADDRESS_KEY,
    DOCKER_NETWORK_KEY,
    IMAGE_KEY,
    LOCAL_IMAGE_KEY,
    PORT_KEY,
)

# The compose.yaml of the TI repository, minus CONTEXTAL_URL, CONTEXTAL_TOKEN and TI_MAX_FILE_BYTES.
TI_REPO_ENV_NAMES = {
    "TI_API_KEY",
    "TI_ADMIN_API_KEY",
    "NEMO_ENDPOINT",
    "DF_INFRA_URL",
    "DF_INFRA_API_KEY",
    "LOG_LEVEL",
    "TI_MAX_INPUT_CHARS",
    "TI_MAX_WORKFLOW_BYTES",
    "TI_METRICS_API_KEY",
    "TI_OTEL_LOGGING_ENABLED",
    "TI_OTEL_TRACING_ENABLED",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
}


def _printed(mock_echo: Mock) -> str:
    return str(mock_echo.info.call_args.args[0])


@mock.patch("deepfellow.common.env.echo")
def test_env_info_exits_without_installation(mock_echo: Mock, tmp_path: Path) -> None:
    with pytest.raises(typer.Exit):
        info(directory=tmp_path / "missing", secret=False, doc=False)

    assert mock_echo.info.call_count == 0


@mock.patch("deepfellow.common.env.echo")
def test_env_info_hides_api_keys_by_default(mock_echo: Mock, ti_dir: Path) -> None:
    info(directory=ti_dir, secret=False, doc=False)

    printed = _printed(mock_echo)
    assert "ti-api-key" not in printed
    assert "ti-admin-api-key" not in printed
    assert "infra-api-key" not in printed
    assert "TI_API_KEY[/]: [dim]*****[/dim]" in printed


@mock.patch("deepfellow.common.env.echo")
def test_env_info_shows_api_keys_with_secret_flag(mock_echo: Mock, ti_dir: Path) -> None:
    info(directory=ti_dir, secret=True, doc=False)

    assert "ti-api-key" in _printed(mock_echo)


def test_env_metadata_knows_every_ti_repo_variable_but_not_contextal_or_file_limit() -> None:
    assert ENV_METADATA.keys() >= TI_REPO_ENV_NAMES
    assert "CONTEXTAL_URL" not in ENV_METADATA
    assert "CONTEXTAL_TOKEN" not in ENV_METADATA
    assert "TI_MAX_FILE_BYTES" not in ENV_METADATA


def test_env_metadata_knows_every_stack_setting() -> None:
    stack_keys = {IMAGE_KEY, LOCAL_IMAGE_KEY, PORT_KEY, BIND_ADDRESS_KEY, DOCKER_NETWORK_KEY}

    assert stack_keys <= ENV_METADATA.keys()


@pytest.mark.parametrize("key", ["TI_API_KEY", "TI_ADMIN_API_KEY", "TI_METRICS_API_KEY", "DF_INFRA_API_KEY"])
def test_env_metadata_marks_keys_as_sensitive(key: str) -> None:
    assert ENV_METADATA[key].sensitive is True
