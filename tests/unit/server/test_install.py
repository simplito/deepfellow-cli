# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for the server install command."""

import inspect
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock
from unittest.mock import Mock

import pytest
import typer
from click.core import ParameterSource
from typer.models import OptionInfo
from typer.testing import CliRunner

from deepfellow.common.config import EnvDict, read_env_file, read_env_file_to_dict, save_env_file
from deepfellow.common.defaults import (
    DEFAULT_NIGHTSHIFT_MODE,
    DEFAULT_VECTOR_DATABASE,
    DEFAULT_VECTOR_DATABASE_TYPE,
    DF_FALKORDB_URL,
    DF_INFRA_DIRECTORY,
    DF_INFRA_DOCKER_NETWORK,
    DF_POSTGRES_DB,
    DF_POSTGRES_PORT,
    DF_POSTGRES_URL,
    DF_RABBITMQ_URL,
    DF_SERVER_DIRECTORY,
    DF_SERVER_IMAGE_HUB,
    DF_SERVER_PORT,
    DF_SERVER_SNAPSHOT_DIRECTORY,
    DOCKER_COMPOSE_CONFIG_FILENAME,
    DOCKER_COMPOSE_FALKORDB,
    DOCKER_COMPOSE_MILVUS,
    DOCKER_COMPOSE_NIGHTSHIFT,
    DOCKER_COMPOSE_QDRANT,
    DOCKER_COMPOSE_RABBITMQ,
    DOCKER_COMPOSE_SERVER_RABBITMQ_ENVS,
    FALKORDB_IMAGE,
    MILVUS_DATABASE_URL,
    MONGO_ENV_KEYS,
    QDRANT_IMAGE,
    RABBITMQ_IMAGE,
    SSL_CERT_FILE_ENV,
    VectorDBTypeChoice,
)
from deepfellow.common.docker import DockerError
from deepfellow.common.docker import save_compose_file as write_compose_file
from deepfellow.common.exceptions import DockerNetworkError, InstallError
from deepfellow.common.state import state
from deepfellow.server.install import app
from deepfellow.server.install import install as install_command
from deepfellow.server.utils.configure import (
    DatabaseConfig,
    FalkorDBConfig,
    NightshiftConfig,
    OtelConfig,
    configure_infra,
    configure_vector_db,
)
from deepfellow.server.utils.install import (
    _MERGEABLE_FIELDS,
    ALL_INTERFACES_WARNING,
    DatabaseOptions,
    InstallConfig,
    InstallContext,
    _carry_over_milvus_mq_type,
    _get_nested_env_value,
    _is_json_object,
    _keep_installed_images,
    _merge_template_config,
    _resolve_bind_address,
    _resolve_port,
    _upgrade_existing_services,
    _use_bundled_images,
    apply,
    build_nightshift_service,
    expose_ports_to_host,
    install,
    local_bundled_services,
    mergeable_field_names,
    refuse_mongo_reinstall,
    resolve,
    resolve_database,
    resolve_service_upgrade,
)
from deepfellow.server.utils.install import inspect as inspect_util
from deepfellow.server.utils.minio_migration import MIGRATION_SKIPPED_LABEL, MIGRATION_SKIPPED_LABEL_CONFIRMED
from deepfellow.server.utils.service_upgrade import Action, GroupPlan, ServicePlan, ServiceUpgradeError, UpgradePlan
from deepfellow.server.utils.templates import BUILTIN_TEMPLATES, VALID_CONFIG_KEYS

DF_SERVER_IMAGE = f"{DF_SERVER_IMAGE_HUB}:1.2.3"

pytestmark = pytest.mark.usefixtures("_unversioned_cli", "no_service_upgrade")

runner = CliRunner()

MOCK_ECHO = mock.patch("deepfellow.server.utils.install.echo")
MOCK_ASSERT_DOCKER = mock.patch("deepfellow.server.utils.install.assert_docker")
MOCK_ENSURE_DIRECTORY = mock.patch("deepfellow.server.utils.install.ensure_directory")
MOCK_ENSURE_NETWORK = mock.patch("deepfellow.server.utils.install.ensure_network")
MOCK_CONFIGURE_POSTGRES = mock.patch("deepfellow.server.utils.install.configure_postgres")
MOCK_CONFIGURE_INFRA = mock.patch("deepfellow.server.utils.install.configure_infra")
MOCK_CONFIGURE_VECTOR_DB = mock.patch("deepfellow.server.utils.install.configure_vector_db")
MOCK_CONFIGURE_OTEL = mock.patch("deepfellow.server.utils.install.configure_otel")
MOCK_RUN = mock.patch("deepfellow.server.utils.install.run")
MOCK_SAVE_COMPOSE_FILE = mock.patch("deepfellow.server.utils.install.save_compose_file")
MOCK_SAVE_ENV_FILE = mock.patch("deepfellow.server.utils.install.save_env_file")
MOCK_GET_NEWEST_IMAGE_TAG = mock.patch("deepfellow.common.registry.get_newest_image_tag")


@pytest.fixture
def no_service_upgrade(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Every install test finds the bundled services up to date, no unfinished upgrade and no volume left behind."""
    mocked = Mock(return_value=UpgradePlan())
    monkeypatch.setattr("deepfellow.server.utils.install.plan_service_upgrade", mocked)
    monkeypatch.setattr("deepfellow.server.utils.install.unfinished_upgrade", Mock(return_value=None))
    monkeypatch.setattr("deepfellow.server.utils.install.added_service_volumes", Mock(return_value={}))
    return mocked


@pytest.fixture(autouse=True)
def _registry_newest_image_tag() -> Iterator[None]:
    """Answer the registry lookup of the default image, so that no test asks the real registry."""
    with mock.patch("deepfellow.common.registry.get_newest_image_tag", side_effect=lambda hub: f"{hub}:latest"):
        yield


MOCK_ENV_GET = mock.patch("deepfellow.server.utils.install.env_get")
MOCK_CONFIGURE_ECHO = mock.patch("deepfellow.server.utils.configure.echo")
MOCK_RESOLVE_TEMPLATE = mock.patch("deepfellow.server.utils.install.resolve_template")
MOCK_START_SERVER = mock.patch("deepfellow.server.utils.install.start_server")
MOCK_DISPATCH_POST_START_ACTION = mock.patch("deepfellow.server.utils.install.dispatch_post_start_action")
MOCK_RESOLVE_ADMIN_CREDS = mock.patch("deepfellow.server.utils.install.resolve_admin_creds")
MOCK_APPLY_ADMIN = mock.patch("deepfellow.server.utils.install.apply_admin")
MOCK_RESOLVE_COMPOSE_VOLUME_NAME = mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name")
MOCK_VOLUME_EXISTS = mock.patch("deepfellow.server.utils.configure.volume_exists")
MOCK_REMOVE_VOLUME = mock.patch("deepfellow.server.utils.configure.remove_volume")


@pytest.fixture(autouse=True)
def _default_configure_nightshift_echo():
    """Default `configure_nightshift()`'s own prompts to non-crashing answers for every test.

    Unlike FalkorDB (gated behind `should_use_falkordb()`, short-circuited by the default
    `falkordb_active=False` before any echo call), `configure_nightshift()` always prompts for a
    mode and, for a default RabbitMQ URL, whether to manage it locally - there's no active/inactive
    check to skip either. A MagicMock's calls don't consult real interactivity state at all, so
    this is scoped precisely to `deepfellow.server.utils.configure.echo` and has no effect on
    `deepfellow.server.utils.install.echo` (mocked separately by MOCK_ECHO) or on the admin-credential
    interactive-prompt tests, unlike a blanket `state.non_interactive = True` would. Tests exercising
    `configure_nightshift()`'s own prompting behavior use `MOCK_CONFIGURE_ECHO` directly instead,
    which nests inside this one for the test's duration.
    """
    patcher = mock.patch("deepfellow.server.utils.configure.echo")
    mock_configure_echo = patcher.start()
    mock_configure_echo.choice.return_value = DEFAULT_NIGHTSHIFT_MODE
    mock_configure_echo.confirm.return_value = True
    mock_configure_echo.prompt_until_valid.side_effect = lambda *args, **kwargs: kwargs.get("default", "")
    yield mock_configure_echo
    patcher.stop()


def dummy_ctx() -> Mock:
    """A `typer.Context` stand-in for direct (non-Click) calls to `install_command()`.

    `get_parameter_source()` defaults to DEFAULT for every field, i.e. "nothing was explicitly
    passed" - matching a bare Python call, which has no real Click parsing behind it.
    """
    ctx = mock.MagicMock(spec=typer.Context)
    ctx.get_parameter_source.return_value = ParameterSource.DEFAULT
    return ctx


def install_kwargs(directory: Path) -> dict[str, Any]:
    """Build explicit arguments for calling install() directly, bypassing typer defaults."""
    return {
        "directory": directory,
        "port": 8000,
        "bind_address": None,
        "image": "deepfellow-server:test",
        "local_image": False,
        "otel_url": None,
        "otel_local": False,
        "otel_collector_http_url": None,
        "infra_url": "http://infra:8080",
        "infra_api_key": "api-key",
        "docker_network": "deepfellow-network",
        "postgres_url": "custom-postgres:5432",
        "postgres_port": DF_POSTGRES_PORT,
        "postgres_database_name": DF_POSTGRES_DB,
        "postgres_username": "",
        "postgres_password": "",
        "vectordb_active": False,
        "vectordb_type": VectorDBTypeChoice.qdrant,
        "vectordb_url": "",
        "vectordb_database_name": "",
        "vectordb_username": "",
        "vectordb_password": "",
        "embedding_model": "",
        "embedding_size": "",
        "embedding_sparse": False,
        "falkordb_active": False,
        "falkordb_url": DF_FALKORDB_URL,
        "falkordb_username": "",
        "falkordb_password": "",
        "nightshift_mode": DEFAULT_NIGHTSHIFT_MODE,
        "nightshift_start": "",
        "nightshift_stop": "",
        "rabbitmq_url": DF_RABBITMQ_URL,
        "rabbitmq_username": "",
        "rabbitmq_password": "",
        "force_install": True,
        "dev": False,
        "template": None,
        "admin_name": None,
        "admin_email": None,
        "admin_password": None,
        "skip_service_upgrade": False,
    }


def configure_install_mocks(
    mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
) -> None:
    """Set return values required by the install() happy path."""
    mock_echo.prompt.return_value = "deepfellow-network"
    mock_configure_postgres.return_value = {}
    mock_configure_infra.return_value = {"DF_INFRA__URL": "http://infra:8080", "DF_INFRA__API_KEY": "api-key"}
    mock_configure_vector_db.return_value = (False, {"DF_VECTOR_DATABASE__PROVIDER__ACTIVE": "0"})
    mock_configure_otel.return_value = mock.Mock(envs={}, docker_compose=None, collector_config=None)


@MOCK_ENSURE_DIRECTORY
@MOCK_CONFIGURE_OTEL
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_otel_local_and_otel_url_are_mutually_exclusive(
    mock_echo, mock_assert_docker, mock_configure_otel, mock_ensure_directory
):
    with pytest.raises(InstallError):
        install(otel_local=True, otel_url="http://existing-otel:4317")

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call("--otel-local and --otel-url are mutually exclusive; pass only one.")
    assert mock_assert_docker.call_count == 0
    assert mock_configure_otel.call_count == 0
    assert mock_ensure_directory.call_count == 0


@MOCK_ENSURE_DIRECTORY
@MOCK_CONFIGURE_OTEL
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_otel_local_and_otel_collector_http_url_are_mutually_exclusive(
    mock_echo, mock_assert_docker, mock_configure_otel, mock_ensure_directory
):
    with pytest.raises(InstallError):
        install(otel_local=True, otel_collector_http_url="http://otel.example.com:4318")

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call(
        "--otel-local and --otel-collector-http-url are mutually exclusive; "
        "the local collector always uses its own OTLP/HTTP url."
    )
    assert mock_assert_docker.call_count == 0
    assert mock_configure_otel.call_count == 0
    assert mock_ensure_directory.call_count == 0


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_writes_log_level_and_plugins_setup_defaults(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )

    install(**install_kwargs(tmp_path))

    env_vars = read_env_file(tmp_path / ".env")
    assert env_vars["DF_LOG_LEVEL"] == "INFO"
    assert env_vars["DF_PLUGINS_SETUP"] == "{}"


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_writes_given_bind_address_to_env(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )

    install(**{**install_kwargs(tmp_path), "bind_address": "::1"})

    env_vars = read_env_file(tmp_path / ".env")
    assert env_vars["DF_SERVER_BIND_ADDRESS"] == "[::1]"
    assert env_vars["DF_SERVER_URL"] == "http://[::1]:8000"


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_saves_server_url_to_cli_config_when_missing(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )

    install(**install_kwargs(tmp_path))

    assert read_env_file(state.cli_config_file)["DF_SERVER_URL"] == "http://localhost:8000"
    assert state.cli_config["df_server_url"] == "http://localhost:8000"


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_saves_bind_address_server_url_to_cli_config(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )

    install(**{**install_kwargs(tmp_path), "bind_address": "127.0.0.1"})

    assert read_env_file(state.cli_config_file)["DF_SERVER_URL"] == "http://127.0.0.1:8000"


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_keeps_existing_server_url_in_cli_config(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    save_env_file(state.cli_config_file, {"DF_SERVER_URL": "http://remote:9000"})
    state.cli_config = {"df_server_url": "http://remote:9000"}

    install(**install_kwargs(tmp_path))

    assert read_env_file(state.cli_config_file)["DF_SERVER_URL"] == "http://remote:9000"
    assert state.cli_config["df_server_url"] == "http://remote:9000"


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_updates_own_server_url_in_cli_config_on_reinstall_with_new_port(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    install(**install_kwargs(tmp_path))

    install(**{**install_kwargs(tmp_path), "port": 9000, "explicitly_provided": {"port"}})

    assert read_env_file(state.cli_config_file)["DF_SERVER_URL"] == "http://localhost:9000"
    assert state.cli_config["df_server_url"] == "http://localhost:9000"


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_keeps_existing_server_url_in_cli_config_on_reinstall_with_new_port(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    install(**install_kwargs(tmp_path))
    save_env_file(state.cli_config_file, {"DF_SERVER_URL": "http://remote:9000"})
    state.cli_config = {"df_server_url": "http://remote:9000"}

    install(**{**install_kwargs(tmp_path), "port": 9100, "explicitly_provided": {"port"}})

    assert read_env_file(state.cli_config_file)["DF_SERVER_URL"] == "http://remote:9000"
    assert state.cli_config["df_server_url"] == "http://remote:9000"


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_warns_when_published_on_all_interfaces(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )

    install(**install_kwargs(tmp_path))

    assert mock.call(ALL_INTERFACES_WARNING) in mock_echo.warning.call_args_list


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_does_not_warn_when_bound_to_one_address(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )

    install(**{**install_kwargs(tmp_path), "bind_address": "127.0.0.1"})

    assert mock.call(ALL_INTERFACES_WARNING) not in mock_echo.warning.call_args_list


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_preserves_existing_log_level_and_plugins_setup(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    (tmp_path / ".env").write_text('DF_LOG_LEVEL=DEBUG\nDF_PLUGINS_SETUP={"df_anonymize_models": ["model-a"]}\n')

    install(**install_kwargs(tmp_path))

    env_vars = read_env_file(tmp_path / ".env")
    assert env_vars["DF_LOG_LEVEL"] == "DEBUG"
    assert json.loads(env_vars["DF_PLUGINS_SETUP"]) == {"df_anonymize_models": ["model-a"]}


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_compose_environment_forwards_log_level_and_plugins_setup(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )

    install(**install_kwargs(tmp_path))

    assert mock_save_compose_file.call_count == 1
    compose_content = mock_save_compose_file.call_args[0][0]
    environment = compose_content["services"]["server"]["environment"]
    assert "DF_LOG_LEVEL=${DF_LOG_LEVEL}" in environment
    assert "DF_PLUGINS_SETUP=${DF_PLUGINS_SETUP}" in environment


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@mock.patch("deepfellow.server.utils.install.DF_SERVER_STORAGE_DIRECTORY")
@MOCK_ECHO
def test_install_translates_storage_directory_oserror_to_install_error(
    mock_echo,
    mock_storage_directory,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    tmp_path,
):
    """A permission error while creating the storage bind-mount directory must surface as a
    clean InstallError (echo.error + reraise_if_debug -> typer.Exit -> InstallError), not an
    unhandled OSError propagating out of install()."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_storage_directory.mkdir.side_effect = OSError("Permission denied")

    with pytest.raises(InstallError):
        install(**install_kwargs(tmp_path))

    assert mock_echo.error.call_count == 1
    assert mock_save_compose_file.call_count == 0


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_rejects_invalid_plugins_setup(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    (tmp_path / ".env").write_text("DF_PLUGINS_SETUP=not-json\n")

    with pytest.raises(InstallError):
        install(**install_kwargs(tmp_path))

    assert mock_echo.error.call_count == 1
    assert mock_save_compose_file.call_count == 0


@MOCK_ENV_GET
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_explicit_infra_api_key_skips_local_infra_env_lookup(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_env_get,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )

    install(**{**install_kwargs(tmp_path), "infra_api_key": "explicit-key"})

    assert mock_env_get.call_count == 0
    infra_call = mock_configure_infra.call_args
    assert infra_call[0][0] == "explicit-key"


@MOCK_ENV_GET
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_falls_back_to_local_infra_env_when_infra_api_key_not_provided(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_env_get,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_env_get.return_value = "infra-env-key"

    install(**{**install_kwargs(tmp_path), "infra_api_key": None})

    assert mock_env_get.call_count == 1
    assert mock_env_get.call_args == mock.call(DF_INFRA_DIRECTORY / ".env", "DF_INFRA_API_KEY", should_raise=False)
    infra_call = mock_configure_infra.call_args
    assert infra_call[0][0] == "infra-env-key"


@MOCK_ENV_GET
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_empty_string_infra_api_key_falls_back_to_local_infra_env(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_env_get,
    tmp_path,
):
    """An explicit but empty --infra-api-key is treated as "not provided", not as an explicit
    override, so the local-infra .env lookup still runs."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_env_get.return_value = "infra-env-key"

    install(**{**install_kwargs(tmp_path), "infra_api_key": ""})

    assert mock_env_get.call_count == 1
    infra_call = mock_configure_infra.call_args
    assert infra_call[0][0] == "infra-env-key"


@MOCK_ENV_GET
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_infra_api_key_stays_none_when_local_infra_env_lacks_key(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_env_get,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_env_get.return_value = None

    install(**{**install_kwargs(tmp_path), "infra_api_key": None})

    assert mock_env_get.call_count == 1
    infra_call = mock_configure_infra.call_args
    assert infra_call[0][0] is None


@MOCK_RESOLVE_TEMPLATE
@MOCK_ENV_GET
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_template_infra_api_key_wins_over_local_infra_env_fallback(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_env_get,
    mock_resolve_template,
    tmp_path,
):
    """A local `infra install`'s own DF_INFRA_API_KEY must not outrank a template's infra_api_key -
    the fallback lookup has to happen after the template merge decides the value, not before, or a
    discovered local key gets baked into the merge's "explicit CLI flag" slot and blocks the
    template's value the same way an actual --infra-api-key flag would, silently and without the
    warning every other blocked field gets."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_resolve_template.return_value = {
        "config": {"infra_api_key": "templated-api-key"},
        "post_start_actions": [],
    }
    mock_env_get.return_value = "infra-env-key"

    install(**{**install_kwargs(tmp_path), "infra_api_key": None, "template": "suite", "bind_address": "127.0.0.1"})

    assert mock_env_get.call_count == 0
    infra_call = mock_configure_infra.call_args
    assert infra_call[0][0] == "templated-api-key"
    assert infra_call[1]["force_provided_api_key"] is True
    assert mock_echo.warning.call_count == 0


@MOCK_RESOLVE_TEMPLATE
@MOCK_ENV_GET
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_local_infra_env_fallback_still_applies_when_template_omits_infra_api_key(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_env_get,
    mock_resolve_template,
    tmp_path,
):
    """The built-in "suite" template deliberately omits infra_api_key (see
    deepfellow.server.utils.templates.BUILTIN_TEMPLATES) - the local-infra-env fallback must still
    apply in that case, since nothing else supplied a value."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_resolve_template.return_value = {"config": {"port": 9999}, "post_start_actions": []}
    mock_env_get.return_value = "infra-env-key"

    install(**{**install_kwargs(tmp_path), "infra_api_key": None, "template": "suite"})

    assert mock_env_get.call_count == 1
    infra_call = mock_configure_infra.call_args
    assert infra_call[0][0] == "infra-env-key"


@MOCK_ENV_GET
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_prior_env_infra_api_key_blocks_local_infra_env_fallback(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_env_get,
    tmp_path,
):
    """Regression test: a server previously pointed at its own DeepFellow Infra (its own .env has
    DF_INFRA__API_KEY set) must not have that key silently replaced by a local `infra install`'s
    key just because --infra-api-key wasn't re-passed and no --template was involved. The local
    fallback must not even be consulted; configure_infra()'s own `default=` is what restores the
    prior key."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    (tmp_path / ".env").write_text("DF_INFRA__API_KEY=prior-remote-key\n")
    mock_env_get.return_value = "infra-env-key"

    install(**{**install_kwargs(tmp_path), "infra_api_key": None})

    assert mock_env_get.call_count == 0
    infra_call = mock_configure_infra.call_args
    assert infra_call[0][0] is None


@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_returns_context_with_defaults_when_no_env_file(
    mock_echo: Mock, mock_assert_docker: Mock, mock_ensure_directory: Mock, tmp_path: Path
) -> None:
    context = inspect_util(directory=tmp_path, image="deepfellow-server:test", local_image=False, force_install=False)

    assert mock_assert_docker.call_count == 1
    assert context.directory == tmp_path
    assert context.image == "deepfellow-server:test"
    assert context.original_env_content == {}
    assert context.log_level == "INFO"
    assert context.plugins_setup == "{}"


@mock.patch("deepfellow.server.utils.install.config_json_exists", return_value=True)
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_warns_when_storage_already_holds_another_installs_config(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_directory: Mock,
    mock_config_json_exists: Mock,
    tmp_path: Path,
) -> None:
    """No .env at this --directory yet, but the storage already holds another install's config.json
    - warn, since server has no --storage option to relocate storage per install the way infra
    does, so every install shares the one fixed path."""
    inspect_util(directory=tmp_path, image="deepfellow-server:test", local_image=False, force_install=False)

    assert mock_echo.warning.call_count == 1
    assert "shared globally" in mock_echo.warning.call_args[0][0]


@mock.patch("deepfellow.server.utils.install.config_json_exists", return_value=False)
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_does_not_warn_when_storage_has_no_config_json(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_directory: Mock,
    mock_config_json_exists: Mock,
    tmp_path: Path,
) -> None:
    inspect_util(directory=tmp_path, image="deepfellow-server:test", local_image=False, force_install=False)

    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.utils.install.config_json_exists", return_value=True)
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_does_not_warn_about_shared_storage_on_a_reinstall(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_directory: Mock,
    mock_config_json_exists: Mock,
    tmp_path: Path,
) -> None:
    """A re-install (prior .env present) owns that storage's config.json, so the shared-storage
    warning must stay silent - it's for a brand-new --directory only. Guards the if/elif split:
    a plain `if` here would make every routine re-install warn spuriously."""
    (tmp_path / ".env").touch()

    inspect_util(directory=tmp_path, image="deepfellow-server:test", local_image=False, force_install=False)

    assert mock_echo.warning.call_count == 0


@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_preserves_existing_log_level_and_plugins_setup(
    mock_echo: Mock, mock_assert_docker: Mock, mock_ensure_directory: Mock, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text('DF_LOG_LEVEL=DEBUG\nDF_PLUGINS_SETUP={"df_anonymize_models": ["model-a"]}\n')

    context = inspect_util(directory=tmp_path, image="deepfellow-server:test", local_image=False, force_install=False)

    assert context.log_level == "DEBUG"
    assert json.loads(context.plugins_setup) == {"df_anonymize_models": ["model-a"]}


@mock.patch("deepfellow.server.utils.install.read_config_json_settings")
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_normalizes_plugins_setup_from_config_json_back_to_a_string(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_directory: Mock,
    mock_read_config_json_settings: Mock,
    tmp_path: Path,
) -> None:
    """Regression test for DFCLI-79, end to end through inspect(): unlike every other field,
    plugins_setup is kept in .env as one raw JSON-string blob rather than decomposed into
    DF_X__Y__Z keys, but config.json (the Server's own native settings store) has it as a real JSON
    object. merge_config_json_into_env() (see its own unit tests in test_common_config.py) converts
    it back to a string during the merge itself - this test just confirms inspect()'s own
    isinstance(str) check right after (and everything downstream expecting a string) sees the
    result it always has, instead of failing on a type mismatch despite valid content."""
    (tmp_path / ".env").write_text("DF_PLUGINS_SETUP={}\n")
    mock_read_config_json_settings.return_value = {"plugins_setup": {"df_anonymize_models": ["model-a"]}}

    context = inspect_util(directory=tmp_path, image="deepfellow-server:test", local_image=False, force_install=False)

    assert isinstance(context.plugins_setup, str)
    assert json.loads(context.plugins_setup) == {"df_anonymize_models": ["model-a"]}


@mock.patch("deepfellow.server.utils.install.read_config_json_settings")
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_keeps_config_json_settings_of_a_reinstall_in_context(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_directory: Mock,
    mock_read_config_json_settings: Mock,
    tmp_path: Path,
) -> None:
    (tmp_path / ".env").write_text("DF_LOG_LEVEL=INFO\n")
    mock_read_config_json_settings.return_value = {"graph": {"embedding_model": "server-model"}}

    context = inspect_util(directory=tmp_path, image="deepfellow-server:test", local_image=False, force_install=False)

    assert context.config_json_settings == {"graph": {"embedding_model": "server-model"}}


@mock.patch("deepfellow.server.utils.install.read_config_json_settings")
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_leaves_config_json_settings_empty_for_a_first_install(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_directory: Mock,
    mock_read_config_json_settings: Mock,
    tmp_path: Path,
) -> None:
    mock_read_config_json_settings.return_value = {"graph": {"embedding_model": "another-installs-model"}}

    context = inspect_util(directory=tmp_path, image="deepfellow-server:test", local_image=False, force_install=False)

    assert context.config_json_settings == {}
    assert mock_read_config_json_settings.call_count == 0


@pytest.mark.parametrize(
    ("env_line", "expected_error"),
    [
        ("DF_LOG_LEVEL=NOT_A_LEVEL", "Invalid DF_LOG_LEVEL"),
        ("DF_PLUGINS_SETUP=not-json", "Invalid DF_PLUGINS_SETUP"),
        ('DF_PLUGINS_SETUP=["a", "b"]', "Invalid DF_PLUGINS_SETUP"),
    ],
    ids=["invalid_log_level", "malformed_json_plugins_setup", "json_array_plugins_setup"],
)
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_rejects_invalid_env_value(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_directory: Mock,
    tmp_path: Path,
    env_line: str,
    expected_error: str,
) -> None:
    (tmp_path / ".env").write_text(f"{env_line}\n")

    with pytest.raises(typer.Exit):
        inspect_util(directory=tmp_path, image="deepfellow-server:test", local_image=False, force_install=False)

    assert mock_echo.error.call_count == 1
    assert expected_error in mock_echo.error.call_args[0][0]


@MOCK_RESOLVE_TEMPLATE
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_rejects_non_interactive_template_missing_admin_fields(
    mock_echo: Mock, mock_assert_docker: Mock, mock_ensure_directory: Mock, mock_resolve_template: Mock, tmp_path: Path
) -> None:
    state.non_interactive = True
    mock_resolve_template.return_value = {
        "config": {},
        "post_start_actions": [
            {"function": "server.create_admin", "kwargs": {"directory": tmp_path, "name": None, "email": "a@b.c"}}
        ],
    }

    with pytest.raises(InstallError, match="missing name"):
        inspect_util(
            directory=tmp_path,
            image="deepfellow-server:test",
            local_image=False,
            force_install=False,
            template="suite",
        )

    assert mock_assert_docker.call_count == 0
    assert mock_ensure_directory.call_count == 0


@MOCK_RESOLVE_TEMPLATE
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_rejects_bad_template_before_any_side_effects(
    mock_echo: Mock, mock_assert_docker: Mock, mock_ensure_directory: Mock, mock_resolve_template: Mock, tmp_path: Path
) -> None:
    mock_resolve_template.side_effect = InstallError("Template 'bogus' not found.")

    with pytest.raises(InstallError, match=re.escape("Template 'bogus' not found.")):
        inspect_util(
            directory=tmp_path,
            image="deepfellow-server:test",
            local_image=False,
            force_install=False,
            template="bogus",
        )

    assert mock_assert_docker.call_count == 0
    assert mock_ensure_directory.call_count == 0


@MOCK_RESOLVE_TEMPLATE
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_allows_non_interactive_template_with_all_admin_fields(
    mock_echo: Mock, mock_assert_docker: Mock, mock_ensure_directory: Mock, mock_resolve_template: Mock, tmp_path: Path
) -> None:
    state.non_interactive = True
    mock_resolve_template.return_value = {
        "config": {},
        "post_start_actions": [
            {"function": "other.action", "kwargs": {}},
            {
                "function": "server.create_admin",
                "kwargs": {"directory": tmp_path, "name": "a", "email": "a@b.c", "password": "pw"},
            },
        ],
    }

    inspect_util(
        directory=tmp_path, image="deepfellow-server:test", local_image=False, force_install=False, template="suite"
    )

    assert mock_assert_docker.call_count == 1


@MOCK_RESOLVE_TEMPLATE
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_allows_interactive_template_missing_admin_fields(
    mock_echo: Mock, mock_assert_docker: Mock, mock_ensure_directory: Mock, mock_resolve_template: Mock, tmp_path: Path
) -> None:
    state.non_interactive = False
    mock_resolve_template.return_value = {
        "config": {},
        "post_start_actions": [
            {"function": "server.create_admin", "kwargs": {"directory": tmp_path, "name": None, "email": None}}
        ],
    }

    inspect_util(
        directory=tmp_path, image="deepfellow-server:test", local_image=False, force_install=False, template="suite"
    )

    assert mock_assert_docker.call_count == 1


@MOCK_GET_NEWEST_IMAGE_TAG
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_resolves_newest_image_tag_for_default_image(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_directory: Mock,
    mock_get_newest_image_tag: Mock,
    tmp_path: Path,
) -> None:
    mock_get_newest_image_tag.return_value = "v1.2.3"

    context = inspect_util(directory=tmp_path, image=None, local_image=False, force_install=False)

    assert context.image == "v1.2.3"
    assert mock_get_newest_image_tag.call_count == 1


@pytest.mark.parametrize(
    ("image", "local_image"),
    [
        pytest.param(DF_SERVER_IMAGE, True, id="local_image"),
        pytest.param("custom/image:tag", False, id="custom_image"),
    ],
)
@MOCK_GET_NEWEST_IMAGE_TAG
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_skips_newest_image_tag_lookup(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_directory: Mock,
    mock_get_newest_image_tag: Mock,
    image: str,
    local_image: bool,
    tmp_path: Path,
) -> None:
    context = inspect_util(directory=tmp_path, image=image, local_image=local_image, force_install=False)

    assert context.image == image
    assert mock_get_newest_image_tag.call_count == 0


@mock.patch("deepfellow.common.install.echo")
@MOCK_ASSERT_DOCKER
def test_inspect_prompts_once_for_existing_directory_when_overwrite_not_resolved(
    mock_assert_docker: Mock, mock_common_echo: Mock, tmp_path: Path
) -> None:
    mock_common_echo.confirm.return_value = True

    inspect_util(directory=tmp_path, image="deepfellow-server:test", local_image=False, force_install=False)

    assert mock_common_echo.confirm.call_count == 1


@mock.patch("deepfellow.common.install.echo")
@MOCK_ASSERT_DOCKER
def test_inspect_does_not_prompt_when_overwrite_pre_resolved(
    mock_assert_docker: Mock, mock_common_echo: Mock, tmp_path: Path
) -> None:
    inspect_util(
        directory=tmp_path, image="deepfellow-server:test", local_image=False, force_install=False, overwrite=True
    )

    assert mock_common_echo.confirm.call_count == 0


@pytest.mark.parametrize(
    ("env", "path", "expected"),
    [
        ({"df_infra": {"url": "http://infra:8086"}}, ("df_infra", "url"), "http://infra:8086"),
        ({"df_server_port": 9001}, ("df_server_port",), 9001),
        ({"df_infra": {}}, ("df_infra", "api_key"), None),
        ({}, ("df_vector_database", "provider", "url"), None),
        # A path segment can land on a plain value instead of a nested dict (e.g. a stale/malformed
        # .env value) - this must report "not found" rather than raise AttributeError.
        ({"df_infra": "not-a-dict"}, ("df_infra", "url"), None),
    ],
    ids=["multi_segment", "single_segment", "missing_leaf", "missing_intermediate", "non_dict_on_path"],
)
def test_get_nested_env_value_returns_value_or_none(env: EnvDict, path: tuple[str, ...], expected: Any) -> None:
    result = _get_nested_env_value(env, path)

    assert result == expected


def test_mergeable_fields_keys_are_unique():
    keys = [key for key, _path in _MERGEABLE_FIELDS]

    assert len(keys) == len(set(keys))


def test_mergeable_fields_cover_every_valid_template_config_key():
    mergeable_fields_keys = {key for key, _path in _MERGEABLE_FIELDS}

    assert mergeable_fields_keys == VALID_CONFIG_KEYS


def test_merge_template_config_applies_template_value_when_cli_arg_is_not_explicit():
    merged, from_template, blocked_by_prior_env = _merge_template_config(
        template_config={"port": 9001},
        original_env_content={},
        values={"port": DF_SERVER_PORT},
        explicitly_provided=set(),
    )

    assert merged == {"port": 9001}
    assert from_template == {"port"}
    assert blocked_by_prior_env == set()


def test_merge_template_config_explicit_cli_arg_wins_over_template_value():
    """Passing "port" in explicitly_provided must win even when the CLI value equals the
    template's - the old `merged[key] != own_default` heuristic couldn't tell an explicit flag
    that happens to equal its own default from one that was never passed at all; explicitly_provided
    is computed by the Typer command from ctx.get_parameter_source(), so it isn't fooled by that."""
    merged, from_template, blocked_by_prior_env = _merge_template_config(
        template_config={"port": 9001},
        original_env_content={},
        values={"port": DF_SERVER_PORT},
        explicitly_provided={"port"},
    )

    assert merged == {"port": DF_SERVER_PORT}
    assert from_template == set()
    assert blocked_by_prior_env == set()


def test_merge_template_config_preserves_prior_env_value_over_template_value():
    """A nested _MERGEABLE_FIELDS path (e.g. vectordb_url) found in a prior install's .env must
    block the template value, even though the CLI arg is not explicitly provided - and the prior
    value itself must land in `merged`, not just block the template, so a downstream prompt marked
    force_provided=True (because the key is in blocked_by_prior_env) returns the real prior value
    instead of silently falling back to the CLI's own hardcoded default."""
    merged, from_template, blocked_by_prior_env = _merge_template_config(
        template_config={"vectordb_url": "http://template-vectordb:19530"},
        original_env_content={"df_vector_database": {"provider": {"url": "http://prior-vectordb:19530"}}},
        values={"vectordb_url": DEFAULT_VECTOR_DATABASE["provider"]["url"]},
        explicitly_provided=set(),
    )

    assert merged == {"vectordb_url": "http://prior-vectordb:19530"}
    assert from_template == set()
    assert blocked_by_prior_env == {"vectordb_url"}


def test_merge_template_config_leaves_port_unrestored_when_blocked_by_prior_value():
    """Unlike every other field, `port` must not be restored here even when blocked - it's already
    been resolved to a real int by `_resolve_port()` before this function is ever called, and
    restoring the prior .env's raw (string) value here would silently reintroduce the exact int
    conversion `_resolve_port()` already did, with no error handling for a malformed value."""
    merged, from_template, blocked_by_prior_env = _merge_template_config(
        template_config={"port": 9001},
        original_env_content={"df_server_port": "9000"},
        values={"port": 9000},
        explicitly_provided=set(),
    )

    assert merged == {"port": 9000}
    assert from_template == set()
    assert blocked_by_prior_env == {"port"}


def test_merge_template_config_restores_prior_vectordb_type_as_raw_string():
    """vectordb_type is stored in .env as a plain string, not a VectorDBTypeChoice - restoring it
    here (like every other non-port field) intentionally leaves the raw string in `merged`;
    converting it back to the enum is `resolve()`'s job, not this generic, type-agnostic merge."""
    merged, from_template, blocked_by_prior_env = _merge_template_config(
        template_config={"vectordb_type": VectorDBTypeChoice.milvus},
        original_env_content={"df_vector_database": {"provider": {"type": "qdrant"}}},
        values={"vectordb_type": VectorDBTypeChoice(DEFAULT_VECTOR_DATABASE_TYPE)},
        explicitly_provided=set(),
    )

    assert merged == {"vectordb_type": "qdrant"}
    assert from_template == set()
    assert blocked_by_prior_env == {"vectordb_type"}


def test_merge_template_config_skips_field_absent_from_template_config():
    merged, from_template, blocked_by_prior_env = _merge_template_config(
        template_config={},
        original_env_content={},
        values={"port": DF_SERVER_PORT},
        explicitly_provided=set(),
    )

    assert merged == {"port": DF_SERVER_PORT}
    assert from_template == set()
    assert blocked_by_prior_env == set()


def test_merge_template_config_resolves_each_field_independently():
    merged, from_template, blocked_by_prior_env = _merge_template_config(
        template_config={"port": 9001, "docker_network": "template-network"},
        original_env_content={},
        values={"port": 9999, "docker_network": DF_INFRA_DOCKER_NETWORK},
        explicitly_provided={"port"},
    )

    assert merged == {"port": 9999, "docker_network": "template-network"}
    assert from_template == {"docker_network"}
    assert blocked_by_prior_env == set()


@pytest.mark.parametrize(
    ("port", "prior_env", "explicit", "expected"),
    [
        (DF_SERVER_PORT, {"df_server_port": 9000}, set(), 9000),
        (9999, {"df_server_port": "not-a-number"}, {"port"}, 9999),
        (DF_SERVER_PORT, {}, set(), DF_SERVER_PORT),
    ],
    ids=["restores_prior_env_value", "explicit_cli_value_wins", "cli_value_without_prior_env"],
)
def test_resolve_port_returns_expected_port(port: int, prior_env: EnvDict, explicit: set[str], expected: int) -> None:
    result = _resolve_port(port, prior_env, explicit)

    assert result == expected


def test_resolve_port_raises_on_invalid_prior_port():
    with pytest.raises(InstallError):
        _resolve_port(DF_SERVER_PORT, {"df_server_port": "not-a-number"}, set())


@pytest.mark.parametrize(
    ("bind_address", "prior_env", "expected"),
    [
        ("127.0.0.1", {"df_server_bind_address": "10.0.0.5"}, "127.0.0.1"),
        ("::1", {}, "[::1]"),
        ("", {"df_server_bind_address": "10.0.0.5"}, ""),
        (None, {"df_server_bind_address": "10.0.0.5"}, "10.0.0.5"),
        (None, {"df_server_bind_address": "::1"}, "[::1]"),
        (None, {"df_server_bind_address": ""}, ""),
        (None, {}, ""),
    ],
)
def test_resolve_bind_address_prefers_given_then_prior_then_all_interfaces(
    bind_address: str | None, prior_env: EnvDict, expected: str
) -> None:
    result = _resolve_bind_address(bind_address, prior_env)

    assert result == expected


def test_resolve_bind_address_raises_on_invalid_prior_value() -> None:
    with pytest.raises(InstallError, match="DF_SERVER_BIND_ADDRESS"):
        _resolve_bind_address(None, {"df_server_bind_address": "not-an-ip"})


def test_resolve_bind_address_raises_on_invalid_given_value() -> None:
    with pytest.raises(typer.BadParameter):
        _resolve_bind_address("not-an-ip", {})


def test_merge_template_config_explicit_enum_flag_wins_over_template_vectordb_type():
    """An explicit --vectordb-type flag must still win over the template, even when its value
    equals the template's own vectordb_type value."""
    merged, from_template, blocked_by_prior_env = _merge_template_config(
        template_config={"vectordb_type": VectorDBTypeChoice.qdrant},
        original_env_content={},
        values={"vectordb_type": VectorDBTypeChoice.qdrant},
        explicitly_provided={"vectordb_type"},
    )

    assert merged == {"vectordb_type": VectorDBTypeChoice.qdrant}
    assert from_template == set()
    assert blocked_by_prior_env == set()


def test_merge_template_config_applies_template_enum_vectordb_type_when_cli_arg_not_explicit():
    merged, from_template, blocked_by_prior_env = _merge_template_config(
        template_config={"vectordb_type": VectorDBTypeChoice.milvus},
        original_env_content={},
        values={"vectordb_type": VectorDBTypeChoice(DEFAULT_VECTOR_DATABASE_TYPE)},
        explicitly_provided=set(),
    )

    assert merged == {"vectordb_type": VectorDBTypeChoice.milvus}
    assert from_template == {"vectordb_type"}
    assert blocked_by_prior_env == set()


def test_merge_template_config_explicit_infra_api_key_wins_over_template_value():
    """An explicit --infra-api-key flag must still win over the template."""
    merged, from_template, blocked_by_prior_env = _merge_template_config(
        template_config={"infra_api_key": "template-key"},
        original_env_content={},
        values={"infra_api_key": "explicit-key"},
        explicitly_provided={"infra_api_key"},
    )

    assert merged == {"infra_api_key": "explicit-key"}
    assert from_template == set()
    assert blocked_by_prior_env == set()


def test_merge_template_config_applies_template_infra_api_key_when_not_explicit():
    merged, from_template, blocked_by_prior_env = _merge_template_config(
        template_config={"infra_api_key": "template-key"},
        original_env_content={},
        values={"infra_api_key": None},
        explicitly_provided=set(),
    )

    assert merged == {"infra_api_key": "template-key"}
    assert from_template == {"infra_api_key"}
    assert blocked_by_prior_env == set()


@MOCK_CONFIGURE_ECHO
def test_mergeable_fields_paths_reach_real_env_values_for_qdrant(mock_configure_echo: Mock, tmp_path: Path) -> None:
    """Regression test: every _MERGEABLE_FIELDS path must resolve against a real .env produced by
    the actual configure_infra()/configure_vector_db() + save_env_file() - not a hand-guessed shape.
    The infra branch's identical mechanism once had a field pointing at a key that was never
    actually written (infra_name -> "df_infra_name" instead of the real "df_name")."""
    mock_configure_echo.prompt.side_effect = lambda *args, **kwargs: kwargs.get("default") or "placeholder"
    mock_configure_echo.prompt_until_valid.side_effect = lambda *args, **kwargs: kwargs.get("default") or "placeholder"
    mock_configure_echo.choice.return_value = "qdrant"

    infra_env = configure_infra("real-api-key", "http://infra:8086", None)
    _, vectordb_envs = configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "qdrant",
        "http://custom-qdrant:6333",
        "custom-db",
        "",
        "",
        "custom-model",
        "custom-size",
        False,
        "qdrant",
    )
    env_file = tmp_path / ".env"
    save_env_file(
        env_file,
        {
            "DF_SERVER_PORT": 9001,
            "DF_INFRA_DOCKER_SUBNET": "custom-network",
            **infra_env,
            **vectordb_envs,
            "DF_DB_BACKEND": "postgres",
            "DF_POSTGRES_URL": "db.example:5432",
            "DF_POSTGRES_DB": "custom-pg-db",
        },
    )
    original_env_content = read_env_file_to_dict(env_file)

    expected = {
        "port": 9001,
        "docker_network": "custom-network",
        "infra_url": "http://infra:8086",
        "infra_api_key": "placeholder",
        "vectordb_url": "http://custom-qdrant:6333",
        "vectordb_database_name": None,  # qdrant's provider dict has no "db" field at all
        "embedding_model": "custom-model",
        "embedding_size": "custom-size",
        "vectordb_type": "qdrant",
        "db_backend": "postgres",
        "postgres_url": "db.example:5432",
        "postgres_database_name": "custom-pg-db",
    }
    for key, path in _MERGEABLE_FIELDS:
        assert _get_nested_env_value(original_env_content, path) == expected[key]


@MOCK_CONFIGURE_ECHO
def test_mergeable_fields_paths_reach_real_env_values_for_milvus(mock_configure_echo: Mock, tmp_path: Path) -> None:
    """Same regression test as the qdrant one above, for the milvus-only fields (vectordb_database_name
    is only ever written when the provider is milvus)."""
    mock_configure_echo.prompt.side_effect = lambda *args, **kwargs: kwargs.get("default") or "placeholder"
    mock_configure_echo.prompt_until_valid.side_effect = lambda *args, **kwargs: kwargs.get("default") or "placeholder"
    mock_configure_echo.choice.return_value = "milvus"

    infra_env = configure_infra("real-api-key", "http://infra:8086", None)
    _, vectordb_envs = configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "milvus",
        "http://custom-milvus:19530",
        "custom-db",
        "",
        "",
        "custom-model",
        "custom-size",
        False,
        "milvus",
    )
    env_file = tmp_path / ".env"
    save_env_file(
        env_file,
        {
            "DF_SERVER_PORT": 9001,
            "DF_INFRA_DOCKER_SUBNET": "custom-network",
            **infra_env,
            **vectordb_envs,
            "DF_DB_BACKEND": "postgres",
            "DF_POSTGRES_URL": "db.example:5432",
            "DF_POSTGRES_DB": "custom-pg-db",
        },
    )
    original_env_content = read_env_file_to_dict(env_file)

    expected = {
        "port": 9001,
        "docker_network": "custom-network",
        "infra_url": "http://infra:8086",
        "infra_api_key": "placeholder",
        "vectordb_url": "http://custom-milvus:19530",
        "vectordb_database_name": "custom-db",
        "embedding_model": "custom-model",
        "embedding_size": "custom-size",
        "vectordb_type": "milvus",
        "db_backend": "postgres",
        "postgres_url": "db.example:5432",
        "postgres_database_name": "custom-pg-db",
    }
    for key, path in _MERGEABLE_FIELDS:
        assert _get_nested_env_value(original_env_content, path) == expected[key]


@pytest.mark.parametrize(
    ("value", "expected"),
    [('{"a": 1}', True), ("[1, 2, 3]", False), ("not-json", False)],
    ids=["valid_object", "non_object_json", "malformed_json"],
)
def test_is_json_object_detects_json_objects(value: str, expected: bool) -> None:
    assert _is_json_object(value) is expected


def test_is_json_object_rejects_deeply_nested_json_without_crashing():
    deeply_nested = "[" * 100_000 + "]" * 100_000

    assert _is_json_object(deeply_nested) is False


def test_expose_ports_to_host_adds_ports_from_expose_when_missing() -> None:
    services: dict[str, Any] = {"otel-collector": {"expose": [4317, 4318]}}

    expose_ports_to_host(services)

    assert services["otel-collector"]["ports"] == [
        "${DF_INTERNAL_BIND_ADDRESS-127.0.0.1}:4317:4317",
        "${DF_INTERNAL_BIND_ADDRESS-127.0.0.1}:4318:4318",
    ]


def test_expose_ports_to_host_leaves_existing_ports_unchanged_when_both_present() -> None:
    services: dict[str, Any] = {"otel-collector": {"expose": [4317], "ports": ["4318:4318"]}}

    expose_ports_to_host(services)

    assert services["otel-collector"]["ports"] == ["4318:4318"]


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_rejects_invalid_log_level(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    (tmp_path / ".env").write_text("DF_LOG_LEVEL=verbose-9\n")

    with pytest.raises(InstallError):
        install(**install_kwargs(tmp_path))

    assert mock_echo.error.call_count == 1
    assert mock_save_compose_file.call_count == 0


@mock.patch("deepfellow.server.install.set_default_server_directory")
@mock.patch("deepfellow.server.install.install_util")
def test_install_command_delegates_to_install_util(mock_install_util, mock_set_default_server_directory, tmp_path):
    kwargs = install_kwargs(tmp_path)

    install_command(ctx=dummy_ctx(), **kwargs)

    assert mock_install_util.call_count == 1
    assert mock_install_util.call_args == mock.call(**kwargs, skip_version_check=False, explicitly_provided=set())
    assert set(mock_install_util.call_args[1]) == set(inspect.signature(install).parameters)


@mock.patch("deepfellow.server.install.set_default_server_directory")
@mock.patch("deepfellow.server.install.install_util")
def test_install_command_computes_explicitly_provided_from_parameter_source(
    mock_install_util, mock_set_default_server_directory, tmp_path
):
    """explicitly_provided must reflect ctx.get_parameter_source(), not merely be an empty set -
    COMMANDLINE and ENVIRONMENT both count as explicit, DEFAULT doesn't."""
    ctx = dummy_ctx()
    ctx.get_parameter_source.side_effect = lambda name: {
        "port": ParameterSource.COMMANDLINE,
        "infra_url": ParameterSource.ENVIRONMENT,
    }.get(name, ParameterSource.DEFAULT)

    install_command(ctx=ctx, **install_kwargs(tmp_path))

    assert mock_install_util.call_args[1]["explicitly_provided"] == {"port", "infra_url"}


@mock.patch("deepfellow.server.install.set_default_server_directory")
@mock.patch("deepfellow.server.install.install_util")
def test_install_command_reads_admin_credentials_from_env_vars(
    mock_install_util, mock_set_default_server_directory, tmp_path
):
    """--admin-name/--admin-email/--admin-password must be settable via DF_SERVER_ADMIN_* env vars,
    so scripted/non-interactive installs don't have to pass the password as a CLI argument (which
    would leak it into shell history and process listings)."""

    result = runner.invoke(
        app,
        ["--directory", str(tmp_path), "--force-install"],
        env={
            "DF_SERVER_ADMIN_NAME": "Admin User",
            "DF_SERVER_ADMIN_EMAIL": "admin@example.com",
            "DF_SERVER_ADMIN_PASSWORD": "Password1!",
        },
    )

    assert result.exit_code == 0, result.output
    assert mock_install_util.call_args[1]["admin_name"] == "Admin User"
    assert mock_install_util.call_args[1]["admin_email"] == "admin@example.com"
    assert mock_install_util.call_args[1]["admin_password"] == "Password1!"


@mock.patch("deepfellow.server.install.install_util")
def test_install_command_translates_install_error_to_exit(mock_install_util, tmp_path):
    mock_install_util.side_effect = InstallError("boom")

    with pytest.raises(typer.Exit) as exc_info:
        install_command(ctx=dummy_ctx(), **install_kwargs(tmp_path))

    assert exc_info.value.exit_code == 1


@mock.patch("deepfellow.server.install.set_default_server_directory")
@mock.patch("deepfellow.server.install.install_util")
def test_install_command_sets_default_server_directory_after_success(
    mock_install_util, mock_set_default_server_directory, tmp_path
):
    """Remembering the installed directory as the CLI default is a Typer-command-only side
    effect now - core install() no longer touches state.cli_config_file itself (point 4)."""
    install_command(ctx=dummy_ctx(), **install_kwargs(tmp_path))

    assert mock_set_default_server_directory.call_count == 1
    assert mock_set_default_server_directory.call_args == mock.call(tmp_path, force=False)


@mock.patch("deepfellow.server.install.set_default_server_directory")
@mock.patch("deepfellow.server.install.install_util")
def test_install_command_skips_default_directory_when_install_fails(
    mock_install_util, mock_set_default_server_directory, tmp_path
):
    mock_install_util.side_effect = InstallError("boom")

    with pytest.raises(typer.Exit):
        install_command(ctx=dummy_ctx(), **install_kwargs(tmp_path))

    assert mock_set_default_server_directory.call_count == 0


@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_util_translates_bad_parameter_to_install_error(mock_echo, mock_assert_docker, tmp_path):
    """A caller outside Click (e.g. a future in-process suite install) sees a message-carrying
    InstallError instead of an unhandled, message-less typer.BadParameter."""
    mock_echo.prompt.side_effect = typer.BadParameter("Invalid docker network name")

    with pytest.raises(InstallError, match="Invalid docker network name"):
        install(**install_kwargs(tmp_path))


def test_install_command_signature_matches_install_util():
    """The command's own CLI-facing params must exactly match the util function's, in the same
    order - `ctx` (Typer-only, used for explicitness detection) and `explicitly_provided`
    (util-only, computed by the command from `ctx`) are the sole, deliberate exceptions."""
    command_params = list(inspect.signature(install_command).parameters)
    util_params = list(inspect.signature(install).parameters)

    assert command_params[0] == "ctx"
    assert util_params[-1] == "explicitly_provided"
    assert command_params[1:] == util_params[:-1]


def test_mergeable_field_names_are_real_command_parameters():
    """Every `mergeable_field_names()` key must name an actual parameter of the Typer command -
    `ctx.get_parameter_source(key)` silently returns None for an unknown name, which the command
    then treats as "not explicitly provided", so a key/parameter-name drift (e.g. a future rename)
    would silently reinstate the exact precedence bug this module exists to fix, with no error and
    no other test catching it."""
    assert mergeable_field_names() <= set(inspect.signature(install_command).parameters)


@MOCK_GET_NEWEST_IMAGE_TAG
@MOCK_SAVE_ENV_FILE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_defaults_resolve_to_real_values_when_arguments_omitted(
    mock_echo,
    mock_assert_docker,
    mock_ensure_directory,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_save_env_file,
    mock_get_newest_image_tag,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_get_newest_image_tag.return_value = "deepfellow/server:1.2.3"

    install(directory=tmp_path)

    env_values = mock_save_env_file.call_args[0][1]
    assert env_values["DF_SERVER_PORT"] == DF_SERVER_PORT
    assert env_values["DF_SERVER_IMAGE"] == "deepfellow/server:1.2.3"
    assert not any(isinstance(value, OptionInfo) for value in env_values.values())
    postgres_args = mock_configure_postgres.call_args[0]
    assert postgres_args[4] == DF_POSTGRES_URL
    assert postgres_args[5] == DF_POSTGRES_DB
    assert postgres_args[7] == DF_POSTGRES_PORT
    assert not any(isinstance(value, OptionInfo) for value in postgres_args)
    vectordb_args = mock_configure_vector_db.call_args[0]
    assert vectordb_args[2] == int(bool(DEFAULT_VECTOR_DATABASE["provider"]["active"]))
    assert vectordb_args[3] == DEFAULT_VECTOR_DATABASE_TYPE
    assert not any(isinstance(value, OptionInfo) for value in vectordb_args)


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_reads_prior_vectordb_type_as_default_for_reconfigure_prompt(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    tmp_path,
):
    """A prior install's vector DB type lives in original_env_content as a nested
    df_vector_database.provider.type entry (env_to_dict nests on "__"), not under a flat
    "df_vector_database__provider__type" key - resolve() must read it back via the nested path
    so a reconfigure's interactive prompt defaults to the type actually configured, instead of
    silently falling back to the CLI/template value every time."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    (tmp_path / ".env").write_text("DF_VECTOR_DATABASE__PROVIDER__TYPE=milvus\n")

    install(**install_kwargs(tmp_path))

    assert mock_configure_vector_db.call_args[0][11] == "milvus"


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_falls_back_to_default_vectordb_type_when_prior_env_value_is_flat(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    tmp_path,
):
    """A hand-edited flat DF_VECTOR_DATABASE value (rather than the nested __PROVIDER__TYPE shape
    env_to_dict produces) must read back as "not found" and fall back to the CLI/template default,
    not raise AttributeError from treating a plain string as a nested dict."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    (tmp_path / ".env").write_text("DF_VECTOR_DATABASE=not-a-dict\n")

    install(**install_kwargs(tmp_path))

    assert mock_configure_vector_db.call_args[0][11] == DEFAULT_VECTOR_DATABASE_TYPE


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_accepts_builtin_suite_template_config_without_crashing(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    tmp_path,
):
    """Regression test for BUILTIN_TEMPLATES["suite"]["config"]["vectordb_type"] once being a
    plain string: install() calls vectordb_type.value, so splatting that config in must not crash."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )

    install(directory=tmp_path, force_install=True, **BUILTIN_TEMPLATES["suite"]["config"])

    assert mock_configure_vector_db.call_count == 1
    assert mock_configure_vector_db.call_args[0][3] == "milvus"


def test_install_directory_defaults_to_df_server_directory():
    """Core install() no longer resolves a directory=None default against global state (that
    read/mutated state.cli_config_file even for an in-process caller main() never populated).
    It now takes a fixed, real default - mirroring how infra's core install() already worked -
    and the state-dependent resolution lives only in the Typer option's own callback."""
    assert inspect.signature(install).parameters["directory"].default == DF_SERVER_DIRECTORY


@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ECHO
def test_resolve_keeps_previous_metrics_when_confirmed(
    mock_echo: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_echo.confirm.return_value = True
    context = InstallContext(
        resolved_template=None,
        directory=tmp_path,
        image="deepfellow/server:1.2.3",
        original_env_content={"df_metrics_username": "orig-user", "df_metrics_password": "orig-pass"},
        log_level="INFO",
        plugins_setup="{}",
    )
    kwargs = install_kwargs(tmp_path)
    del kwargs["directory"]
    del kwargs["force_install"]
    del kwargs["template"]
    del kwargs["admin_name"]
    del kwargs["admin_email"]
    del kwargs["admin_password"]
    del kwargs["image"]

    config = resolve(context, **kwargs)

    assert config.metrics_username == "orig-user"
    assert config.metrics_password == "orig-pass"


@mock.patch("deepfellow.server.utils.install.generate_password")
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ECHO
def test_resolve_regenerates_metrics_when_not_confirmed(
    mock_echo: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_generate_password: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_echo.confirm.return_value = False
    mock_generate_password.side_effect = ["new-user", "new-pass"]
    context = InstallContext(
        resolved_template=None,
        directory=tmp_path,
        image="deepfellow/server:1.2.3",
        original_env_content={"df_metrics_username": "orig-user", "df_metrics_password": "orig-pass"},
        log_level="INFO",
        plugins_setup="{}",
    )
    kwargs = install_kwargs(tmp_path)
    del kwargs["directory"]
    del kwargs["force_install"]
    del kwargs["template"]
    del kwargs["admin_name"]
    del kwargs["admin_email"]
    del kwargs["admin_password"]
    del kwargs["image"]

    config = resolve(context, **kwargs)

    assert config.metrics_username == "new-user"
    assert config.metrics_password == "new-pass"
    assert mock_generate_password.call_count == 2
    assert mock_generate_password.call_args_list == [mock.call(8), mock.call(12)]


@pytest.fixture
def install_config(tmp_path: Path) -> InstallConfig:
    return InstallConfig(
        directory=tmp_path,
        port=DF_SERVER_PORT,
        image=DF_SERVER_IMAGE,
        docker_network=DF_INFRA_DOCKER_NETWORK,
        log_level="INFO",
        plugins_setup="{}",
        metrics_username="metrics-user",
        metrics_password="metrics-pass",
        database=DatabaseConfig(
            envs={
                "DF_DB_BACKEND": "postgres",
                "DF_POSTGRES_URL": DF_POSTGRES_URL,
                "DF_POSTGRES_USER": "pg-user",
                "DF_POSTGRES_PASSWORD": "pg-password",
                "DF_POSTGRES_DB": DF_POSTGRES_DB,
                "DF_POSTGRES_PORT": "5432",
            },
            local=True,
        ),
        infra_env={"DF_INFRA__URL": "http://infra:8080", "DF_INFRA__API_KEY": "infra-api-key"},
        vectordb_envs={"DF_VECTOR_DATABASE__PROVIDER__ACTIVE": "0"},
        is_vectordb_active=False,
        is_custom_vector_db_server=False,
        vectordb_type="",
        otel=OtelConfig(envs={}, docker_compose={}),
        falkordb=FalkorDBConfig(envs={}, docker_compose={}),
        nightshift=NightshiftConfig(
            envs={
                "DF_NIGHTSHIFT_MODE": "always",
                "DF_RABBITMQ_URL": "rabbitmq:5672",
                "DF_RABBITMQ_USER": "rabbitmq-user",
                "DF_RABBITMQ_PASSWORD": "rabbitmq-pass",
            },
            docker_compose=DOCKER_COMPOSE_RABBITMQ,
        ),
        local_image=False,
        dev=False,
    )


# apply() is purely programmatic (network, .env, compose, pull) - no prompts, so none of these
# tests mock echo.prompt/echo.confirm.


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_calls_ensure_network_with_configured_docker_network(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    apply(install_config)

    assert mock_ensure_network.call_count == 1
    assert mock_ensure_network.call_args == mock.call(install_config.docker_network)


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_writes_expected_env_values(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    apply(install_config)

    assert mock_save_env.call_count == 1
    env_file, env_values = mock_save_env.call_args[0]
    assert env_file == install_config.directory / ".env"
    assert env_values["DF_SERVER_PORT"] == install_config.port
    assert env_values["DF_SERVER_BIND_ADDRESS"] == ""
    assert env_values["DF_SERVER_URL"] == f"http://localhost:{install_config.port}"
    assert env_values["DF_SERVER_IMAGE"] == install_config.image
    assert env_values["DF_INFRA_DOCKER_SUBNET"] == install_config.docker_network
    assert env_values["DF_METRICS_USERNAME"] == install_config.metrics_username
    assert env_values["DF_METRICS_PASSWORD"] == install_config.metrics_password
    assert env_values["DF_LOG_LEVEL"] == install_config.log_level
    assert env_values["DF_PLUGINS_SETUP"] == install_config.plugins_setup
    assert env_values["DF_POSTGRES_USER"] == install_config.database.envs["DF_POSTGRES_USER"]
    assert env_values["DF_INFRA__URL"] == install_config.infra_env["DF_INFRA__URL"]
    assert env_values["DF_VECTOR_DATABASE__PROVIDER__ACTIVE"] == "0"


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_points_server_url_at_bind_address(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.bind_address = "10.0.0.5"

    apply(install_config)

    env_values = mock_save_env.call_args[0][1]
    assert env_values["DF_SERVER_BIND_ADDRESS"] == "10.0.0.5"
    assert env_values["DF_SERVER_URL"] == f"http://10.0.0.5:{install_config.port}"


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_creates_default_qdrant_service_when_vectordb_active_and_not_custom(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "qdrant"

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "qdrant" in compose_dict["services"]
    assert "qdrant_data" in compose_dict["volumes"]
    assert compose_dict["services"]["server"]["depends_on"]["qdrant"] == {"condition": "service_started"}


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_creates_default_milvus_service_when_vectordb_active_and_not_custom(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "milvus"

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "milvus" in compose_dict["services"]
    assert "etcd" in compose_dict["services"]
    assert "seaweedfs" in compose_dict["services"]
    assert "seaweedfs" in compose_dict["volumes"]
    assert "minio" not in compose_dict["services"]
    assert compose_dict["services"]["server"]["depends_on"]["milvus"] == {"condition": "service_healthy"}
    assert compose_dict["services"]["milvus"]["depends_on"]["seaweedfs"] == {"condition": "service_healthy"}
    assert (install_config.directory / "seaweedfs_s3_config.json").exists()


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_does_not_write_seaweedfs_s3_config_when_custom_vector_db(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = True
    install_config.vectordb_type = "milvus"

    apply(install_config)

    assert not (install_config.directory / "seaweedfs_s3_config.json").exists()


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_exits_when_seaweedfs_s3_config_write_fails(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "milvus"
    s3_config_path = install_config.directory / "seaweedfs_s3_config.json"

    def fake_write_text(self: Path, *args: Any, **kwargs: Any) -> int:
        if self == s3_config_path:
            raise OSError("Permission denied")
        return len(args[0]) if args else 0

    with mock.patch.object(Path, "write_text", autospec=True, side_effect=fake_write_text), pytest.raises(typer.Exit):
        apply(install_config)

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call(f"Unable to write {s3_config_path.as_posix()}: Permission denied.")
    assert mock_save_compose.call_count == 0


_OLD_MINIO_SERVICE = {
    "container_name": "minio",
    "image": "minio/minio:RELEASE.2024-12-18T13-15-44Z",
    "environment": ["MINIO_ACCESS_KEY=minioadmin", "MINIO_SECRET_KEY=minioadmin"],
    "expose": ["9001", "9000"],
    "volumes": ["minio:/minio_data"],
    "command": 'minio server /minio_data --console-address ":9001"',
}


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service", return_value=_OLD_MINIO_SERVICE)
def test_apply_keeps_existing_minio_service_when_resolve_chose_to_keep(
    mock_find_legacy: Mock,
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """apply() only acts on resolve()'s keep/migrate decision - it never prompts itself."""
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "milvus"
    install_config.legacy_minio_service = _OLD_MINIO_SERVICE
    install_config.keep_legacy_minio = True
    install_config.legacy_minio_keep_confirmed = True

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    minio_service = compose_dict["services"]["minio"]
    assert minio_service["image"] == _OLD_MINIO_SERVICE["image"]
    assert minio_service["pull_policy"] == "never"
    # `resolve()` captured this as a deliberate, confirmed decision - both labels are written (see
    # `MIGRATION_SKIPPED_LABEL_CONFIRMED`).
    assert minio_service["labels"] == [MIGRATION_SKIPPED_LABEL, MIGRATION_SKIPPED_LABEL_CONFIRMED]
    assert "seaweedfs" not in compose_dict["services"]
    assert "seaweedfs" not in compose_dict["volumes"]
    assert "minio" in compose_dict["volumes"]
    assert compose_dict["services"]["milvus"]["depends_on"]["minio"] == {"condition": "service_healthy"}
    assert "seaweedfs" not in compose_dict["services"]["milvus"]["depends_on"]
    assert "MINIO_ADDRESS=minio:9000" in compose_dict["services"]["milvus"]["environment"]
    assert not (install_config.directory / "seaweedfs_s3_config.json").exists()


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service", return_value=None)
def test_apply_keeps_fresh_seaweedfs_default_when_legacy_minio_already_migrated_on_disk(
    mock_find_legacy: Mock,
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """A stale `keep_legacy_minio=True` from a replayed config must not resurrect an old MinIO
    service once compose.yaml on disk shows it's already been migrated (or hand-edited) away."""
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "milvus"
    install_config.legacy_minio_service = _OLD_MINIO_SERVICE
    install_config.keep_legacy_minio = True

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    seaweedfs_service = compose_dict["services"]["seaweedfs"]
    assert seaweedfs_service["image"] == DOCKER_COMPOSE_MILVUS["seaweedfs"]["image"]
    assert "pull_policy" not in seaweedfs_service
    assert "minio" not in compose_dict["services"]
    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
@mock.patch("deepfellow.server.utils.install.ensure_no_orphaned_migration_volume")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service", return_value=_OLD_MINIO_SERVICE)
def test_apply_exits_when_keeping_minio_but_a_migration_temp_volume_was_left_orphaned(
    mock_find_legacy: Mock,
    mock_ensure_no_orphaned: Mock,
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """Keeping MinIO must not silently point it at a volume a failed migration attempt already wiped."""
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "milvus"
    install_config.legacy_minio_service = _OLD_MINIO_SERVICE
    install_config.keep_legacy_minio = True
    mock_ensure_no_orphaned.side_effect = DockerError("temp volume left behind")

    with pytest.raises(typer.Exit):
        apply(install_config)

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call(
        "Unable to keep the existing MinIO container: temp volume left behind"
    )
    assert mock_save_compose.call_count == 0


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
@mock.patch("deepfellow.server.utils.install.migrate_minio_data_to_seaweedfs")
@mock.patch("deepfellow.server.utils.install.ensure_legacy_minio_not_running")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service", return_value=_OLD_MINIO_SERVICE)
def test_apply_migrates_existing_minio_data_when_resolve_chose_to_migrate(
    mock_find_legacy: Mock,
    mock_ensure_not_running: Mock,
    mock_migrate: Mock,
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "milvus"
    install_config.legacy_minio_service = _OLD_MINIO_SERVICE
    install_config.keep_legacy_minio = False

    apply(install_config)

    assert mock_ensure_not_running.call_count == 1
    assert mock_ensure_not_running.call_args == mock.call(install_config.directory, _OLD_MINIO_SERVICE, force=True)
    assert mock_migrate.call_count == 1
    assert mock_migrate.call_args == mock.call(
        install_config.directory, install_config.docker_network, _OLD_MINIO_SERVICE
    )
    compose_dict = mock_save_compose.call_args[0][0]
    assert compose_dict["services"]["seaweedfs"]["image"] == DOCKER_COMPOSE_MILVUS["seaweedfs"]["image"]
    assert (install_config.directory / "seaweedfs_s3_config.json").exists()


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
@mock.patch("deepfellow.server.utils.install.migrate_minio_data_to_seaweedfs")
@mock.patch("deepfellow.server.utils.install.ensure_legacy_minio_not_running")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service", return_value=_OLD_MINIO_SERVICE)
def test_apply_exits_when_minio_migration_fails(
    mock_find_legacy: Mock,
    mock_ensure_not_running: Mock,
    mock_migrate: Mock,
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "milvus"
    install_config.legacy_minio_service = _OLD_MINIO_SERVICE
    install_config.keep_legacy_minio = False
    mock_migrate.side_effect = DockerError("rclone copy failed")

    with pytest.raises(typer.Exit):
        apply(install_config)

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call("Failed to migrate MinIO data to SeaweedFS: rclone copy failed")
    assert mock_save_compose.call_count == 0


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
@mock.patch("deepfellow.server.utils.install.migrate_minio_data_to_seaweedfs")
@mock.patch("deepfellow.server.utils.install.ensure_legacy_minio_not_running")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service", return_value=_OLD_MINIO_SERVICE)
def test_apply_exits_when_legacy_minio_started_running_again_before_the_migration_copy(
    mock_find_legacy: Mock,
    mock_ensure_not_running: Mock,
    mock_migrate: Mock,
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """`resolve()` checks this once, but `apply()` can run independently later (e.g. on a `--resume`
    replay) while the old MinIO container has since been started again - the destructive volume copy
    must not proceed against a volume something is actively writing to."""
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "milvus"
    install_config.legacy_minio_service = _OLD_MINIO_SERVICE
    install_config.keep_legacy_minio = False
    mock_ensure_not_running.side_effect = DockerError("MinIO container is running")

    with pytest.raises(typer.Exit):
        apply(install_config)

    assert mock_migrate.call_count == 0
    # `force=True`: a stale `MIGRATION_SKIPPED_LABEL` left over from an earlier, non-carried-forward
    # "keep" decision must never let this skip the running check now that migration is certain.
    assert mock_ensure_not_running.call_args == mock.call(install_config.directory, _OLD_MINIO_SERVICE, force=True)
    assert mock_echo.error.call_args == mock.call(
        "Failed to migrate MinIO data to SeaweedFS: MinIO container is running"
    )
    assert mock_save_compose.call_count == 0


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
@mock.patch("deepfellow.server.utils.install.migrate_minio_data_to_seaweedfs")
@mock.patch("deepfellow.server.utils.minio_migration.is_service_running_or_raise", return_value=True)
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service")
def test_apply_blocks_migration_on_a_running_container_even_with_a_stale_skip_label(
    mock_find_legacy: Mock,
    mock_is_running: Mock,
    mock_migrate: Mock,
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """Exercises the real `ensure_legacy_minio_not_running()` (not mocked out) to prove `force=True`
    actually defeats its `MIGRATION_SKIPPED_LABEL` shortcut - a base-label-only container (kept via a
    prior `--non-interactive` default, never confirmed) can legitimately end up migrated this run,
    and must not silently skip the running check just because that stale label is still there."""
    stale_labeled_service = {**_OLD_MINIO_SERVICE, "labels": [MIGRATION_SKIPPED_LABEL]}
    mock_find_legacy.return_value = stale_labeled_service
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "milvus"
    install_config.legacy_minio_service = stale_labeled_service
    install_config.keep_legacy_minio = False

    with pytest.raises(typer.Exit):
        apply(install_config)

    assert mock_is_running.call_count == 1
    assert mock_migrate.call_count == 0
    assert mock_save_compose.call_count == 0


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service", return_value=_OLD_MINIO_SERVICE)
def test_apply_does_not_persist_confirmed_label_when_kept_via_non_interactive_default(
    mock_find_legacy: Mock,
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """A `--non-interactive` install falling back to keeping MinIO must not permanently disable the
    migration prompt for every later *interactive* install too - only `MIGRATION_SKIPPED_LABEL` (the
    "still running is expected" signal) is written, not `MIGRATION_SKIPPED_LABEL_CONFIRMED`."""
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "milvus"
    install_config.legacy_minio_service = _OLD_MINIO_SERVICE
    install_config.keep_legacy_minio = True
    state.non_interactive = True
    try:
        apply(install_config)
    finally:
        state.non_interactive = False

    compose_dict = mock_save_compose.call_args[0][0]
    labels = compose_dict["services"]["minio"]["labels"]
    assert labels == [MIGRATION_SKIPPED_LABEL]
    assert MIGRATION_SKIPPED_LABEL_CONFIRMED not in labels


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service")
def test_apply_keeps_confirmed_label_non_interactively_when_already_confirmed(
    mock_find_legacy: Mock,
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """An already-confirmed decision from a previous run must not be un-confirmed just because this
    particular replay happens to run non-interactively (e.g. a `--resume`)."""
    already_confirmed_service = {
        **_OLD_MINIO_SERVICE,
        "labels": [MIGRATION_SKIPPED_LABEL, MIGRATION_SKIPPED_LABEL_CONFIRMED],
    }
    mock_find_legacy.return_value = already_confirmed_service
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "milvus"
    install_config.legacy_minio_service = already_confirmed_service
    install_config.keep_legacy_minio = True
    state.non_interactive = True
    try:
        apply(install_config)
    finally:
        state.non_interactive = False

    compose_dict = mock_save_compose.call_args[0][0]
    labels = compose_dict["services"]["minio"]["labels"]
    assert labels == [MIGRATION_SKIPPED_LABEL, MIGRATION_SKIPPED_LABEL_CONFIRMED]


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service", return_value=_OLD_MINIO_SERVICE)
def test_apply_persists_confirmed_label_from_resume_config_even_when_apply_itself_runs_non_interactively(
    mock_find_legacy: Mock,
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """`apply()` can run in a separate process invocation on a persisted, replayed config (e.g.
    `suite install --resume --non-interactive`) after the *original* keep decision was made
    interactively in an earlier `resolve()`. `state.non_interactive` at apply()-time no longer
    reflects that - the confirmation must come from `config.legacy_minio_keep_confirmed`, captured
    when the decision was actually made, or a genuine interactive "keep" would be silently
    downgraded to the non-sticky default just because the resume happened to run non-interactively.
    """
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "milvus"
    install_config.legacy_minio_service = _OLD_MINIO_SERVICE
    install_config.keep_legacy_minio = True
    install_config.legacy_minio_keep_confirmed = True
    state.non_interactive = True
    try:
        apply(install_config)
    finally:
        state.non_interactive = False

    compose_dict = mock_save_compose.call_args[0][0]
    labels = compose_dict["services"]["minio"]["labels"]
    assert labels == [MIGRATION_SKIPPED_LABEL, MIGRATION_SKIPPED_LABEL_CONFIRMED]


@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@mock.patch("deepfellow.server.utils.install.should_keep_existing_minio")
@mock.patch("deepfellow.server.utils.install.ensure_legacy_minio_not_running")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service")
@MOCK_ECHO
def test_resolve_asks_keep_or_migrate_decision_when_legacy_minio_found(
    mock_echo: Mock,
    mock_find_legacy: Mock,
    mock_ensure_not_running: Mock,
    mock_should_keep: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    tmp_path: Path,
) -> None:
    """The keep/migrate decision (and any prompt it needs) is made in resolve(), not apply() -
    apply() is documented, and relied upon, as prompt-free."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_configure_vector_db.return_value = (
        False,
        {"DF_VECTOR_DATABASE__PROVIDER__ACTIVE": "1", "DF_VECTOR_DATABASE__PROVIDER__TYPE": "milvus"},
    )
    mock_find_legacy.return_value = _OLD_MINIO_SERVICE
    mock_should_keep.return_value = True
    context = InstallContext(
        resolved_template=None,
        directory=tmp_path,
        image="deepfellow/server:1.2.3",
        original_env_content={},
        log_level="INFO",
        plugins_setup="{}",
    )
    kwargs = install_kwargs(tmp_path)
    del kwargs["directory"]
    del kwargs["force_install"]
    del kwargs["template"]
    del kwargs["admin_name"]
    del kwargs["admin_email"]
    del kwargs["admin_password"]
    del kwargs["image"]

    config = resolve(context, **kwargs)

    assert mock_ensure_not_running.call_count == 1
    assert mock_ensure_not_running.call_args == mock.call(tmp_path, _OLD_MINIO_SERVICE)
    assert mock_should_keep.call_count == 1
    assert config.legacy_minio_service == _OLD_MINIO_SERVICE
    assert config.keep_legacy_minio is True
    # Not run with `--non-interactive` and no pre-existing `_CONFIRMED` label - this is a genuine,
    # deliberate decision (an interactive confirm) and must be captured as confirmed.
    assert config.legacy_minio_keep_confirmed is True


@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@mock.patch("deepfellow.server.utils.install.should_keep_existing_minio")
@mock.patch("deepfellow.server.utils.install.ensure_legacy_minio_not_running")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service")
@MOCK_ECHO
def test_resolve_leaves_migration_unconfirmed_when_migrate_is_chosen(
    mock_echo: Mock,
    mock_find_legacy: Mock,
    mock_ensure_not_running: Mock,
    mock_should_keep: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    tmp_path: Path,
) -> None:
    """`legacy_minio_keep_confirmed` only ever means anything for a "keep" decision - choosing to
    migrate instead must leave it `False`."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_configure_vector_db.return_value = (
        False,
        {"DF_VECTOR_DATABASE__PROVIDER__ACTIVE": "1", "DF_VECTOR_DATABASE__PROVIDER__TYPE": "milvus"},
    )
    mock_find_legacy.return_value = _OLD_MINIO_SERVICE
    mock_should_keep.return_value = False
    context = InstallContext(
        resolved_template=None,
        directory=tmp_path,
        image="deepfellow/server:1.2.3",
        original_env_content={},
        log_level="INFO",
        plugins_setup="{}",
    )
    kwargs = install_kwargs(tmp_path)
    del kwargs["directory"]
    del kwargs["force_install"]
    del kwargs["template"]
    del kwargs["admin_name"]
    del kwargs["admin_email"]
    del kwargs["admin_password"]
    del kwargs["image"]

    config = resolve(context, **kwargs)

    assert config.keep_legacy_minio is False
    assert config.legacy_minio_keep_confirmed is False


@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@mock.patch("deepfellow.server.utils.install.should_keep_existing_minio")
@mock.patch("deepfellow.server.utils.install.ensure_legacy_minio_not_running")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service")
@MOCK_ECHO
def test_resolve_does_not_mark_the_non_interactive_default_keep_decision_as_confirmed(
    mock_echo: Mock,
    mock_find_legacy: Mock,
    mock_ensure_not_running: Mock,
    mock_should_keep: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    tmp_path: Path,
) -> None:
    """A `--non-interactive` install that falls back to keeping MinIO made no real choice - it must
    not be captured as a confirmed decision, or `apply()` would persist a permanent skip-prompt
    label from an unattended default nobody actually chose."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_configure_vector_db.return_value = (
        False,
        {"DF_VECTOR_DATABASE__PROVIDER__ACTIVE": "1", "DF_VECTOR_DATABASE__PROVIDER__TYPE": "milvus"},
    )
    mock_find_legacy.return_value = _OLD_MINIO_SERVICE
    mock_should_keep.return_value = True
    context = InstallContext(
        resolved_template=None,
        directory=tmp_path,
        image="deepfellow/server:1.2.3",
        original_env_content={},
        log_level="INFO",
        plugins_setup="{}",
    )
    kwargs = install_kwargs(tmp_path)
    del kwargs["directory"]
    del kwargs["force_install"]
    del kwargs["template"]
    del kwargs["admin_name"]
    del kwargs["admin_email"]
    del kwargs["admin_password"]
    del kwargs["image"]

    state.non_interactive = True
    try:
        config = resolve(context, **kwargs)
    finally:
        state.non_interactive = False

    assert config.keep_legacy_minio is True
    assert config.legacy_minio_keep_confirmed is False


@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@mock.patch("deepfellow.server.utils.install.ensure_legacy_minio_not_running")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service")
@MOCK_ECHO
def test_resolve_skips_legacy_minio_check_when_no_legacy_service_found(
    mock_echo: Mock,
    mock_find_legacy: Mock,
    mock_ensure_not_running: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    tmp_path: Path,
) -> None:
    """A fresh SeaweedFS install (or a first-ever milvus install) has nothing to resolve."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_configure_vector_db.return_value = (
        False,
        {"DF_VECTOR_DATABASE__PROVIDER__ACTIVE": "1", "DF_VECTOR_DATABASE__PROVIDER__TYPE": "milvus"},
    )
    mock_find_legacy.return_value = None
    context = InstallContext(
        resolved_template=None,
        directory=tmp_path,
        image="deepfellow/server:1.2.3",
        original_env_content={},
        log_level="INFO",
        plugins_setup="{}",
    )
    kwargs = install_kwargs(tmp_path)
    del kwargs["directory"]
    del kwargs["force_install"]
    del kwargs["template"]
    del kwargs["admin_name"]
    del kwargs["admin_email"]
    del kwargs["admin_password"]
    del kwargs["image"]

    config = resolve(context, **kwargs)

    assert mock_ensure_not_running.call_count == 0
    assert config.legacy_minio_service is None
    assert config.keep_legacy_minio is False


@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@mock.patch("deepfellow.server.utils.install.ensure_legacy_minio_not_running")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service")
@MOCK_ECHO
def test_resolve_exits_when_legacy_minio_is_still_running(
    mock_echo: Mock,
    mock_find_legacy: Mock,
    mock_ensure_not_running: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_configure_vector_db.return_value = (
        False,
        {"DF_VECTOR_DATABASE__PROVIDER__ACTIVE": "1", "DF_VECTOR_DATABASE__PROVIDER__TYPE": "milvus"},
    )
    mock_find_legacy.return_value = _OLD_MINIO_SERVICE
    mock_ensure_not_running.side_effect = DockerError("MinIO container is running")
    context = InstallContext(
        resolved_template=None,
        directory=tmp_path,
        image="deepfellow/server:1.2.3",
        original_env_content={},
        log_level="INFO",
        plugins_setup="{}",
    )
    kwargs = install_kwargs(tmp_path)
    del kwargs["directory"]
    del kwargs["force_install"]
    del kwargs["template"]
    del kwargs["admin_name"]
    del kwargs["admin_email"]
    del kwargs["admin_password"]
    del kwargs["image"]

    with pytest.raises(typer.Exit):
        resolve(context, **kwargs)

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call(
        "Unable to resolve the existing MinIO install: MinIO container is running"
    )


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_does_not_add_vectordb_compose_service_when_custom(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = True
    install_config.vectordb_type = "qdrant"

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "qdrant" not in compose_dict["services"]
    assert "milvus" not in compose_dict["services"]


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_filters_vectordb_envs_from_compose_environment_when_inactive(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    environment = compose_dict["services"]["server"]["environment"]
    assert all(not env.startswith("DF_VECTOR_DATABASE__") or "ACTIVE" in env for env in environment)


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_adds_default_postgres_service_when_not_custom(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.database.local = True

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "postgres" in compose_dict["services"]
    assert "postgres" in compose_dict["volumes"]
    assert compose_dict["services"]["server"]["depends_on"]["postgres"] == {"condition": "service_healthy"}


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_publishes_server_port_on_server_bind_address(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert compose_dict["services"]["server"]["ports"] == ["${DF_SERVER_BIND_ADDRESS-}:${DF_SERVER_PORT}:8000"]


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_does_not_add_postgres_service_when_custom(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.database.local = False

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "postgres" not in compose_dict["services"]
    assert "DF_POSTGRES_URL=${DF_POSTGRES_URL}" in compose_dict["services"]["server"]["environment"]


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_omits_depends_on_when_every_backing_service_is_external_or_inactive(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """Every other apply() test has at least one locally-managed service contributing to
    depends_on (PostgreSQL by default in the fixture, or Nightshift's local RabbitMQ) - this covers the
    `if depends_on:` false branch, where an external PostgreSQL, inactive VectorDB/FalkorDB/OTel, and an
    external RabbitMQ together leave nothing for the server to depend on."""
    install_config.database.local = False
    install_config.nightshift = NightshiftConfig(
        envs={"DF_NIGHTSHIFT_MODE": "always", "DF_RABBITMQ_URL": "external:5672"},
        docker_compose={},
    )

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "depends_on" not in compose_dict["services"]["server"]


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_forwards_infra_env_keys_into_compose_environment(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    environment = compose_dict["services"]["server"]["environment"]
    assert "DF_INFRA__URL=${DF_INFRA__URL}" in environment
    assert "DF_INFRA__API_KEY=${DF_INFRA__API_KEY}" in environment


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_adds_otel_service_when_docker_compose_present(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.otel = OtelConfig(envs={}, docker_compose={"otel-collector": {"container_name": "otel-collector"}})

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "otel-collector" in compose_dict["services"]


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_writes_otel_collector_config_when_present(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """otel-collector-config.yaml is written here, by apply() itself - not by resolve()'s
    configure_otel() - so a self-healing repair (which reapplies a config already resolved
    earlier, without calling resolve() again) still recreates this bind-mount source too."""
    collector_config = {"service": {"pipelines": {}}}
    install_config.otel = OtelConfig(envs={}, docker_compose={"otel-collector": {}}, collector_config=collector_config)

    apply(install_config)

    assert mock_save_compose.call_count == 2
    otel_call = mock_save_compose.call_args_list[0]
    assert otel_call == mock.call(
        collector_config,
        install_config.directory / "otel-collector-config.yaml",
        quiet=True,
        file_info="Open Telemetry collector configuration",
    )


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_does_not_write_otel_collector_config_when_remote(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.otel = OtelConfig(
        envs={"DF_OTEL_EXPORTER_OTLP_ENDPOINT": "http://remote:4317", "DF_OTEL_TRACING_ENABLED": "true"},
        docker_compose={},
        collector_config=None,
    )

    apply(install_config)

    assert not (install_config.directory / "otel-collector-config.yaml").exists()
    assert mock_save_compose.call_count == 1


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_appends_otel_tracing_envs_when_enabled(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.otel = OtelConfig(
        envs={"DF_OTEL_TRACING_ENABLED": "true", "DF_OTEL_EXPORTER_OTLP_ENDPOINT": "http://otel:4317"},
        docker_compose={},
    )

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    environment = compose_dict["services"]["server"]["environment"]
    assert "DF_OTEL_EXPORTER_OTLP_ENDPOINT=${DF_OTEL_EXPORTER_OTLP_ENDPOINT}" in environment
    assert "DF_OTEL_TRACING_ENABLED=${DF_OTEL_TRACING_ENABLED}" in environment
    # nightshift.py itself calls otel_setup.reconfigure() - it needs these same envs to actually
    # emit traces, not just the server.
    nightshift_environment = compose_dict["services"]["nightshift"]["environment"]
    assert "DF_OTEL_EXPORTER_OTLP_ENDPOINT=${DF_OTEL_EXPORTER_OTLP_ENDPOINT}" in nightshift_environment
    assert "DF_OTEL_TRACING_ENABLED=${DF_OTEL_TRACING_ENABLED}" in nightshift_environment


@pytest.mark.parametrize(
    "otel_envs",
    [
        {"DF_OTEL_TRACING_ENABLED": "true"},
        {"DF_OTEL_EXPORTER_OTLP_ENDPOINT": "http://otel:4317"},
        {"DF_OTEL_TRACING_ENABLED": "false", "DF_OTEL_EXPORTER_OTLP_ENDPOINT": "http://otel:4317"},
    ],
    ids=("tracing_enabled_only", "endpoint_only", "tracing_explicitly_false"),
)
@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_does_not_append_otel_tracing_envs_when_only_one_var_present(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    otel_envs: dict[str, str],
    install_config: InstallConfig,
) -> None:
    install_config.otel = OtelConfig(envs=otel_envs, docker_compose={})

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    environment = compose_dict["services"]["server"]["environment"]
    assert "DF_OTEL_EXPORTER_OTLP_ENDPOINT=${DF_OTEL_EXPORTER_OTLP_ENDPOINT}" not in environment
    assert "DF_OTEL_TRACING_ENABLED=${DF_OTEL_TRACING_ENABLED}" not in environment
    nightshift_environment = compose_dict["services"]["nightshift"]["environment"]
    assert "DF_OTEL_EXPORTER_OTLP_ENDPOINT=${DF_OTEL_EXPORTER_OTLP_ENDPOINT}" not in nightshift_environment
    assert "DF_OTEL_TRACING_ENABLED=${DF_OTEL_TRACING_ENABLED}" not in nightshift_environment


@pytest.mark.parametrize(
    "tracing_envs",
    [
        {"DF_OTEL_TRACING_ENABLED": "true", "DF_OTEL_EXPORTER_OTLP_ENDPOINT": "http://otel:4317"},
        {},
    ],
    ids=("tracing_enabled", "tracing_not_configured"),
)
@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_appends_otel_http_endpoint_env_regardless_of_tracing(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    tracing_envs: dict[str, str],
    install_config: InstallConfig,
) -> None:
    install_config.otel = OtelConfig(
        envs={**tracing_envs, "DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT": "http://otel:4318"}, docker_compose={}
    )

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    environment = compose_dict["services"]["server"]["environment"]
    assert "DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT=${DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT}" in environment


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_does_not_append_otel_http_endpoint_env_when_not_configured(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.otel = OtelConfig(
        envs={"DF_OTEL_TRACING_ENABLED": "true", "DF_OTEL_EXPORTER_OTLP_ENDPOINT": "http://otel:4317"},
        docker_compose={},
    )

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    environment = compose_dict["services"]["server"]["environment"]
    assert not any(env.startswith("DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT=") for env in environment)


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_adds_default_falkordb_service_when_docker_compose_present(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.falkordb = FalkorDBConfig(
        envs={
            "DF_GRAPH__ENABLED": "true",
            "DF_GRAPH__HOST": "falkordb",
            "DF_GRAPH__PORT": "6379",
            "DF_GRAPH__USERNAME": "",
            "DF_GRAPH__PASSWORD": "falkordb-pass",
        },
        docker_compose=DOCKER_COMPOSE_FALKORDB,
    )

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "falkordb" in compose_dict["services"]
    assert "falkordb_data" in compose_dict["volumes"]
    assert compose_dict["services"]["server"]["depends_on"]["falkordb"] == {"condition": "service_healthy"}
    environment = compose_dict["services"]["server"]["environment"]
    assert "DF_GRAPH__ENABLED=${DF_GRAPH__ENABLED}" in environment
    assert "DF_GRAPH__HOST=${DF_GRAPH__HOST}" in environment
    assert "DF_GRAPH__PORT=${DF_GRAPH__PORT}" in environment
    assert "DF_GRAPH__USERNAME=${DF_GRAPH__USERNAME}" in environment
    assert "DF_GRAPH__PASSWORD=${DF_GRAPH__PASSWORD}" in environment
    assert "DF_GRAPH__LLM_MODEL=${DF_GRAPH__LLM_MODEL}" in environment
    assert "DF_GRAPH__ONTOLOGY_DISCOVERY_LLM_MODEL=${DF_GRAPH__ONTOLOGY_DISCOVERY_LLM_MODEL}" in environment
    assert "DF_GRAPH__EMBEDDING_MODEL=${DF_GRAPH__EMBEDDING_MODEL}" in environment
    assert "DF_GRAPH__EMBEDDING_DIM=${DF_GRAPH__EMBEDDING_DIM}" in environment


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_does_not_add_falkordb_service_when_custom(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.falkordb = FalkorDBConfig(
        envs={
            "DF_GRAPH__ENABLED": "true",
            "DF_GRAPH__HOST": "custom-falkordb",
            "DF_GRAPH__PORT": "6379",
            "DF_GRAPH__USERNAME": "custom-user",
            "DF_GRAPH__PASSWORD": "custom-pass",
        },
        docker_compose={},
    )

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "falkordb" not in compose_dict["services"]
    assert "falkordb_data" not in compose_dict["volumes"]
    environment = compose_dict["services"]["server"]["environment"]
    assert "DF_GRAPH__ENABLED=${DF_GRAPH__ENABLED}" in environment


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_adds_default_rabbitmq_and_nightshift_service(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """The `install_config` fixture already configures Nightshift with a local RabbitMQ."""
    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "rabbitmq" in compose_dict["services"]
    assert "nightshift" in compose_dict["services"]
    assert "rabbitmq_data" in compose_dict["volumes"]
    # RabbitMQ stores its data under rabbit@<hostname>, and Docker's default hostname is the random
    # container ID - without a fixed one, a recreated container starts with an empty node directory
    # and every durable queue (i.e. everything waiting for the next shift) is gone.
    assert compose_dict["services"]["rabbitmq"]["hostname"] == "rabbitmq"
    assert compose_dict["services"]["server"]["depends_on"]["rabbitmq"] == {"condition": "service_healthy"}
    # nightshift's own boot sequence needs PostgreSQL just as much as the server does (the `install_config`
    # fixture has a locally-managed PostgreSQL, so it's present in the shared `depends_on` dict too).
    assert compose_dict["services"]["nightshift"]["depends_on"] == {
        "rabbitmq": {"condition": "service_healthy"},
        "postgres": {"condition": "service_healthy"},
    }
    for env in DOCKER_COMPOSE_SERVER_RABBITMQ_ENVS:
        assert env in compose_dict["services"]["server"]["environment"]
        assert env in compose_dict["services"]["nightshift"]["environment"]


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_gives_nightshift_the_same_qdrant_dependency_as_the_server(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """nightshift calls init_vectordb() itself (same code as the server) - without this dependency,
    it can boot before Qdrant exists and crash-loop until `restart: unless-stopped` happens to
    retry it after Qdrant catches up, instead of Compose ordering it correctly up front."""
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "qdrant"

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert compose_dict["services"]["server"]["depends_on"]["qdrant"] == {"condition": "service_started"}
    assert compose_dict["services"]["nightshift"]["depends_on"]["qdrant"] == {"condition": "service_started"}


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_puts_nightshift_on_the_server_network(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """Without the server's network, Nightshift can't resolve postgres/rabbitmq and keeps restarting."""
    apply(install_config)

    services = mock_save_compose.call_args[0][0]["services"]
    assert services["server"]["networks"] == [install_config.docker_network]
    assert services["nightshift"]["networks"] == [install_config.docker_network]


SERVER_SERVICE: dict[str, Any] = {
    "image": "${DF_SERVER_IMAGE}",
    "environment": ["DF_MONGO_URL=${DF_MONGO_URL}", "DF_LOG_LEVEL=${DF_LOG_LEVEL}"],
    "volumes": ["/srv/storage:/app/storage", "/srv/plugins:/app/plugins"],
    "networks": ["deepfellow-infra-net"],
    "depends_on": {
        "mongo": {"condition": "service_healthy"},
        "rabbitmq": {"condition": "service_healthy"},
        "otel-collector": {"condition": "service_started"},
    },
}


def test_build_nightshift_service_uses_server_environment_then_metrics_host() -> None:
    nightshift = build_nightshift_service(SERVER_SERVICE)

    assert nightshift["environment"] == [
        "DF_MONGO_URL=${DF_MONGO_URL}",
        "DF_LOG_LEVEL=${DF_LOG_LEVEL}",
        "DF_NIGHTSHIFT_METRICS_HOST=0.0.0.0",
    ]
    assert nightshift["image"] == "${DF_SERVER_IMAGE}"
    assert nightshift["command"] == DOCKER_COMPOSE_NIGHTSHIFT["nightshift"]["command"]


def test_build_nightshift_service_mounts_only_storage() -> None:
    nightshift = build_nightshift_service(SERVER_SERVICE)

    assert nightshift["volumes"] == ["/srv/storage:/app/storage"]


def test_build_nightshift_service_copies_trust_volume_but_not_ssl() -> None:
    server = {
        **SERVER_SERVICE,
        "volumes": ["/srv/storage:/app/storage", "/srv/plugins:/app/plugins", "/srv/ssl:/ssl", "/srv/trust:/trust:ro"],
    }

    nightshift = build_nightshift_service(server)

    assert nightshift["volumes"] == ["/srv/storage:/app/storage", "/srv/trust:/trust:ro"]


def test_build_nightshift_service_copies_server_networks() -> None:
    server = {**SERVER_SERVICE, "networks": ["deepfellow-infra-net"]}

    nightshift = build_nightshift_service(server)
    server["networks"].append("other-net")

    assert nightshift["networks"] == ["deepfellow-infra-net"]


def test_build_nightshift_service_without_server_networks_has_none() -> None:
    server = {key: value for key, value in SERVER_SERVICE.items() if key != "networks"}

    nightshift = build_nightshift_service(server)

    assert "networks" not in nightshift


def test_build_nightshift_service_depends_only_on_backing_services() -> None:
    nightshift = build_nightshift_service(SERVER_SERVICE)

    assert nightshift["depends_on"] == {
        "mongo": {"condition": "service_healthy"},
        "rabbitmq": {"condition": "service_healthy"},
    }


def test_build_nightshift_service_without_backing_services_has_no_depends_on() -> None:
    server = {**SERVER_SERVICE, "depends_on": {"otel-collector": {"condition": "service_started"}}}

    nightshift = build_nightshift_service(server)

    assert "depends_on" not in nightshift


@pytest.mark.parametrize("pull_policy", ["never", None])
def test_build_nightshift_service_copies_pull_policy(pull_policy: str | None) -> None:
    server = {**SERVER_SERVICE, **({"pull_policy": pull_policy} if pull_policy else {})}

    nightshift = build_nightshift_service(server)

    assert nightshift.get("pull_policy") == pull_policy


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_omits_nightshift_qdrant_dependency_when_vectordb_is_external(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """An external vector DB has no local "qdrant"/"milvus" service in this compose.yaml at all -
    depending on an undefined service fails validation, exactly like the server's own dependency
    is also absent in that case."""
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = True
    install_config.vectordb_type = "qdrant"

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "qdrant" not in compose_dict["services"]["server"].get("depends_on", {})
    assert "qdrant" not in compose_dict["services"]["nightshift"].get("depends_on", {})


@mock.patch("deepfellow.server.utils.install.reconcile_nightshift_schedule")
@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_reconciles_nightshift_schedule_for_always_mode(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    mock_reconcile: Mock,
    install_config: InstallConfig,
) -> None:
    apply(install_config)

    assert mock_reconcile.call_count == 1
    assert mock_reconcile.call_args == mock.call(install_config.directory, "always", "", "")


@mock.patch("deepfellow.server.utils.install.reconcile_nightshift_schedule")
@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_reconciles_nightshift_schedule_for_shift_mode(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    mock_reconcile: Mock,
    install_config: InstallConfig,
) -> None:
    """Choosing shift mode at install time must actually create working timers here in apply() -
    not only via a later, separate `server nightshift mode shift`."""
    install_config.nightshift = NightshiftConfig(
        envs={
            "DF_NIGHTSHIFT_MODE": "shift",
            "DF_NIGHTSHIFT_START": "22:00",
            "DF_NIGHTSHIFT_STOP": "06:00",
            "DF_RABBITMQ_URL": "rabbitmq:5672",
            "DF_RABBITMQ_USER": "user",
            "DF_RABBITMQ_PASSWORD": "pass",
        },
        docker_compose=DOCKER_COMPOSE_RABBITMQ,
    )

    apply(install_config)

    assert mock_reconcile.call_count == 1
    assert mock_reconcile.call_args == mock.call(install_config.directory, "shift", "22:00", "06:00")


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_skips_local_rabbitmq_but_still_adds_nightshift_worker_when_external(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """Nightshift is mandatory infrastructure - even with an external RabbitMQ (no local container
    to add), the worker service itself is still always provisioned."""
    install_config.nightshift = NightshiftConfig(
        envs={
            "DF_NIGHTSHIFT_MODE": "always",
            "DF_RABBITMQ_URL": "external-rabbitmq:5672",
            "DF_RABBITMQ_USER": "custom-user",
            "DF_RABBITMQ_PASSWORD": "custom-pass",
        },
        docker_compose={},
    )

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "rabbitmq" not in compose_dict["services"]
    assert "rabbitmq_data" not in compose_dict["volumes"]
    assert "nightshift" in compose_dict["services"]
    # An external RabbitMQ has no "rabbitmq" service in this compose.yaml at all - depending on it
    # would reference an undefined service and fail `docker compose` validation outright. PostgreSQL is
    # still locally managed by the `install_config` fixture though, so that dependency remains.
    assert compose_dict["services"]["nightshift"]["depends_on"] == {"postgres": {"condition": "service_healthy"}}
    assert "rabbitmq" not in compose_dict["services"]["server"].get("depends_on", {})


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_mounts_storage_and_ca_trust_but_not_plugins_in_nightshift(
    mock_echo: Mock,
    mock_save_env_file: Mock,
    mock_ensure_network: Mock,
    mock_add_network_to_service: Mock,
    mock_save_compose_file: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
    server_storage_directory: Path,
) -> None:
    apply(install_config)

    assert mock_save_compose_file.call_count == 1
    services = mock_save_compose_file.call_args[0][0]["services"]
    trust_volume = f"{install_config.directory / 'trust'}:/trust:ro"
    assert services["nightshift"]["volumes"] == [f"{server_storage_directory}:/app/storage", trust_volume]
    assert services["server"]["volumes"] == [
        f"{server_storage_directory}:/app/storage",
        f"{install_config.directory / 'plugins'}:/app/plugins",
        trust_volume,
    ]
    assert SSL_CERT_FILE_ENV in services["server"]["environment"]
    assert SSL_CERT_FILE_ENV in services["nightshift"]["environment"]


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_writes_ca_bundle_before_anything_else(
    mock_echo: Mock,
    mock_save_env_file: Mock,
    mock_ensure_network: Mock,
    mock_save_compose_file: Mock,
    mock_run: Mock,
    mock_write_ca_trust_bundle: Mock,
    install_config: InstallConfig,
) -> None:
    apply(install_config)

    assert mock_write_ca_trust_bundle.call_count == 1
    assert mock_write_ca_trust_bundle.call_args == mock.call(install_config.directory)


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_exits_before_writing_files_when_ca_bundle_fails(
    mock_echo: Mock,
    mock_save_env_file: Mock,
    mock_ensure_network: Mock,
    mock_save_compose_file: Mock,
    mock_run: Mock,
    mock_write_ca_trust_bundle: Mock,
    install_config: InstallConfig,
) -> None:
    mock_write_ca_trust_bundle.side_effect = typer.Exit(1)

    with pytest.raises(typer.Exit):
        apply(install_config)

    assert mock_ensure_network.call_count == 0
    assert mock_save_env_file.call_count == 0
    assert mock_save_compose_file.call_count == 0
    assert mock_run.call_count == 0


@pytest.mark.parametrize(
    ("is_vectordb_active", "vectordb_type", "falkordb_enabled", "otel_enabled"),
    [
        (False, "", False, False),
        (True, "qdrant", False, False),
        (True, "milvus", True, True),
    ],
)
@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_nightshift_environment_covers_server_environment(
    mock_echo: Mock,
    mock_save_env_file: Mock,
    mock_ensure_network: Mock,
    mock_add_network_to_service: Mock,
    mock_save_compose_file: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
    is_vectordb_active: bool,
    vectordb_type: str,
    falkordb_enabled: bool,
    otel_enabled: bool,
) -> None:
    install_config.is_vectordb_active = is_vectordb_active
    install_config.vectordb_type = vectordb_type
    if falkordb_enabled:
        install_config.falkordb = FalkorDBConfig(envs={"DF_GRAPH__ENABLED": "true"}, docker_compose={})
    if otel_enabled:
        install_config.otel = OtelConfig(
            envs={"DF_OTEL_TRACING_ENABLED": "true", "DF_OTEL_EXPORTER_OTLP_ENDPOINT": "http://otel:4317"},
            docker_compose={},
        )

    apply(install_config)

    assert mock_save_compose_file.call_count == 1
    services = mock_save_compose_file.call_args[0][0]["services"]
    server_environment = services["server"]["environment"]
    nightshift_environment = services["nightshift"]["environment"]
    assert nightshift_environment == [*server_environment, "DF_NIGHTSHIFT_METRICS_HOST=0.0.0.0"]
    assert "DF_PLUGINS_SETUP=${DF_PLUGINS_SETUP}" in nightshift_environment
    assert "DF_METRICS_USERNAME=${DF_METRICS_USERNAME}" in nightshift_environment
    assert "DF_METRICS_PASSWORD=${DF_METRICS_PASSWORD}" in nightshift_environment


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_omits_nightshift_enabled_from_compose_environment(
    mock_echo: Mock,
    mock_save_env_file: Mock,
    mock_ensure_network: Mock,
    mock_add_network_to_service: Mock,
    mock_save_compose_file: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    apply(install_config)

    assert mock_save_compose_file.call_count == 1
    services = mock_save_compose_file.call_args[0][0]["services"]
    environment = [*services["server"]["environment"], *services["nightshift"]["environment"]]
    assert all("DF_NIGHTSHIFT_ENABLED" not in env for env in environment)


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_nightshift_has_healthcheck_stop_grace_period_and_init(
    mock_echo: Mock,
    mock_save_env_file: Mock,
    mock_ensure_network: Mock,
    mock_add_network_to_service: Mock,
    mock_save_compose_file: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    apply(install_config)

    assert mock_save_compose_file.call_count == 1
    nightshift = mock_save_compose_file.call_args[0][0]["services"]["nightshift"]
    assert nightshift["healthcheck"] == {
        "test": ["CMD", "./.venv/bin/python", "-m", "server.workers.healthcheck"],
        "interval": "30s",
        "timeout": "10s",
        "retries": 3,
        "start_period": "60s",
        "start_interval": "5s",
    }
    assert nightshift["stop_grace_period"] == "330s"
    assert nightshift["init"] is True


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_nightshift_command_uses_the_images_own_venv_python(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """The server image keeps every dependency (including pydantic) in a venv at /app/.venv, not
    on the system Python - its own CMD runs "./.venv/bin/uvicorn", not bare "uvicorn". The worker
    command must use that same venv's interpreter for the same reason, or it crash-loops with
    ModuleNotFoundError - see server/utils/users.py's create_admin invocation for the same
    "./.venv/bin/python -m ..." pattern already established elsewhere in this codebase."""
    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert compose_dict["services"]["nightshift"]["command"] == [
        "./.venv/bin/python",
        "-m",
        "server.workers.nightshift",
    ]


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_nightshift_inherits_vectordb_and_falkordb_envs_when_active(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.is_vectordb_active = True
    install_config.vectordb_type = "qdrant"
    install_config.vectordb_envs = {"DF_VECTOR_DATABASE__PROVIDER__ACTIVE": "1"}
    install_config.falkordb = FalkorDBConfig(
        envs={"DF_GRAPH__ENABLED": "true", "DF_GRAPH__HOST": "falkordb", "DF_GRAPH__PORT": "6379"},
        docker_compose=DOCKER_COMPOSE_FALKORDB,
    )

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    nightshift_environment = compose_dict["services"]["nightshift"]["environment"]
    assert "DF_VECTOR_DATABASE__PROVIDER__TYPE=${DF_VECTOR_DATABASE__PROVIDER__TYPE}" in nightshift_environment
    assert "DF_GRAPH__ENABLED=${DF_GRAPH__ENABLED}" in nightshift_environment


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_sets_pull_policy_never_when_local_image(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.local_image = True

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert compose_dict["services"]["server"]["pull_policy"] == "never"
    assert compose_dict["services"]["nightshift"]["pull_policy"] == "never"


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_does_not_set_pull_policy_when_not_local_image(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.local_image = False

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "pull_policy" not in compose_dict["services"]["server"]


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_creates_plugins_directory_and_mounts_volume(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
    server_storage_directory: Path,
) -> None:
    apply(install_config)

    plugins_directory = install_config.directory / "plugins"
    assert plugins_directory.is_dir()
    compose_dict = mock_save_compose.call_args[0][0]
    volumes = compose_dict["services"]["server"]["volumes"]
    assert f"{server_storage_directory}:/app/storage" in volumes
    assert f"{plugins_directory.as_posix()}:/app/plugins" in volumes


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_exits_when_plugins_directory_mkdir_fails(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    plugins_directory = install_config.directory / "plugins"
    original_mkdir = Path.mkdir

    def fake_mkdir(self: Path, *args: Any, **kwargs: Any) -> None:
        if self == plugins_directory:
            raise OSError("Permission denied")
        original_mkdir(self, *args, **kwargs)

    with mock.patch.object(Path, "mkdir", autospec=True, side_effect=fake_mkdir), pytest.raises(typer.Exit):
        apply(install_config)

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call(
        f"Unable to create {plugins_directory.as_posix()}: Permission denied."
    )
    assert mock_save_compose.call_count == 0


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_dev_mode_exposes_ports_and_warns(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "qdrant"
    install_config.dev = True

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert compose_dict["services"]["qdrant"]["ports"] == [
        "${DF_INTERNAL_BIND_ADDRESS-127.0.0.1}:6333:6333",
        "${DF_INTERNAL_BIND_ADDRESS-127.0.0.1}:6334:6334",
        "${DF_INTERNAL_BIND_ADDRESS-127.0.0.1}:6335:6335",
    ]
    assert mock_echo.warning.call_count == 1


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_dev_mode_publishes_every_internal_port_on_internal_bind_address(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "milvus"
    install_config.falkordb = FalkorDBConfig(envs={}, docker_compose=DOCKER_COMPOSE_FALKORDB)
    install_config.dev = True

    apply(install_config)

    services = mock_save_compose.call_args[0][0]["services"]
    internal_ports = {
        name: service["ports"] for name, service in services.items() if name != "server" and "ports" in service
    }
    assert set(internal_ports) == {"etcd", "seaweedfs", "milvus", "postgres", "falkordb", "rabbitmq"}
    for ports in internal_ports.values():
        assert all(port.startswith("${DF_INTERNAL_BIND_ADDRESS-127.0.0.1}:") for port in ports)


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_dev_mode_false_does_not_expose_ports_or_warn(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.is_vectordb_active = True
    install_config.is_custom_vector_db_server = False
    install_config.vectordb_type = "qdrant"
    install_config.dev = False

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert "ports" not in compose_dict["services"]["qdrant"]
    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_calls_save_compose_file_with_expected_path_and_network(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    apply(install_config)

    assert mock_save_compose.call_count == 1
    compose_dict, compose_file = mock_save_compose.call_args[0]
    assert compose_file == install_config.directory / DOCKER_COMPOSE_CONFIG_FILENAME
    assert compose_dict["networks"] == {install_config.docker_network: {"external": True}}


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_pulls_docker_image(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    apply(install_config)

    assert mock_run.call_count == 1
    assert mock_run.call_args == mock.call(["docker", "compose", "pull"], install_config.directory, raises=DockerError)


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_raises_exit_when_docker_compose_pull_fails(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    mock_run.side_effect = DockerError("pull access denied")

    with pytest.raises(typer.Exit):
        apply(install_config)

    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call(
        "Failed to pull docker image(s): pull access denied\nCheck registry access, credentials, and disk space."
    )
    assert mock_echo.success.call_count == 0


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_prints_success_message_without_prompts(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    apply(install_config)

    assert mock_echo.success.call_count == 1
    assert mock_echo.success.call_args == mock.call(
        "DeepFellow Server Installed.\n"
        "To start the docker image - `deepfellow server start`.\n"
        "For info about installation - `deepfellow server info`."
    )
    assert mock_echo.prompt.call_count == 0
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_prints_auto_start_hint_when_will_auto_start(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """A template with post_start_actions passes will_auto_start=True so the success message
    doesn't tell the user to run `server start` when install() is about to do that itself."""
    apply(install_config, will_auto_start=True)

    assert mock_echo.success.call_args == mock.call(
        "DeepFellow Server Installed.\n"
        "Starting it now to run the template's post-start actions.\n"
        "For info about installation - `deepfellow server info`."
    )


@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_resolves_template_when_given(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_resolve_template,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_resolve_template.return_value = {"config": {}, "post_start_actions": []}

    install(directory=tmp_path, template="suite", force_install=True)

    assert mock_resolve_template.call_count == 1
    assert mock_resolve_template.call_args == mock.call("suite")


@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_merges_template_config_when_cli_args_are_still_default(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_resolve_template,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    template_config = {
        "port": 9999,
        "docker_network": "templated-net",
        "infra_url": "http://templated-infra:9999",
        "infra_api_key": "templated-api-key",
        "vectordb_url": "http://templated-vdb:9999",
        "vectordb_database_name": "templated-db",
        "embedding_model": "templated-model",
        "embedding_size": "9999",
        "vectordb_type": VectorDBTypeChoice.milvus,
    }
    mock_resolve_template.return_value = {"config": template_config, "post_start_actions": []}

    install(directory=tmp_path, template="suite", force_install=True, bind_address="127.0.0.1")

    network_prompt_kwargs = mock_echo.prompt.call_args_list[0][1]
    assert network_prompt_kwargs["from_args"] == "templated-net"
    assert network_prompt_kwargs["force_provided"] is True

    infra_call = mock_configure_infra.call_args
    assert infra_call[0][0] == "templated-api-key"
    assert infra_call[0][1] == "http://templated-infra:9999"
    assert infra_call[1]["force_provided_url"] is True
    assert infra_call[1]["force_provided_api_key"] is True

    vectordb_call = mock_configure_vector_db.call_args
    assert vectordb_call[0][3] == "milvus"
    assert vectordb_call[0][4] == "http://templated-vdb:9999"
    assert vectordb_call[0][5] == "templated-db"
    assert vectordb_call[0][8] == "templated-model"
    assert vectordb_call[0][9] == "9999"
    assert vectordb_call[1]["force_provided_type"] is True
    assert vectordb_call[1]["force_provided_url"] is True
    assert vectordb_call[1]["force_provided_database_name"] is True
    assert vectordb_call[1]["force_provided_model"] is True
    assert vectordb_call[1]["force_provided_size"] is True

    env_vars = read_env_file(tmp_path / ".env")
    assert env_vars["DF_SERVER_PORT"] == "9999"

    assert mock_echo.warning.call_count == 0


@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_explicit_cli_arg_wins_over_template_config(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_resolve_template,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    template_config = {"docker_network": "templated-net", "infra_url": "http://templated-infra:9999"}
    mock_resolve_template.return_value = {"config": template_config, "post_start_actions": []}

    install(
        directory=tmp_path,
        template="suite",
        force_install=True,
        docker_network="explicit-net",
        infra_url="http://explicit:1234",
        explicitly_provided={"docker_network", "infra_url"},
    )

    network_prompt_kwargs = mock_echo.prompt.call_args_list[0][1]
    assert network_prompt_kwargs["from_args"] == "explicit-net"
    assert network_prompt_kwargs["force_provided"] is False

    infra_call = mock_configure_infra.call_args
    assert infra_call[0][1] == "http://explicit:1234"
    assert infra_call[1]["force_provided_url"] is False


@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_preserves_prior_env_value_over_template_config(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_resolve_template,
    tmp_path,
):
    # Regression test: a template must not silently discard a value a prior install already
    # configured in .env, even when the CLI arg for that field is still at its own default.
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    (tmp_path / ".env").write_text("DF_INFRA_DOCKER_SUBNET=existing-net\nDF_INFRA__URL=http://existing-infra:8086\n")
    template_config = {"docker_network": "templated-net", "infra_url": "http://templated-infra:9999"}
    mock_resolve_template.return_value = {"config": template_config, "post_start_actions": []}

    install(directory=tmp_path, template="suite", force_install=True)

    network_prompt_kwargs = mock_echo.prompt.call_args_list[0][1]
    assert network_prompt_kwargs["from_args"] == "existing-net"
    assert network_prompt_kwargs["force_provided"] is True
    assert network_prompt_kwargs["default"] == "existing-net"

    infra_call = mock_configure_infra.call_args
    assert infra_call[0][1] == "http://existing-infra:8086"
    assert infra_call[1]["force_provided_url"] is True

    warning_messages = [call.args[0] for call in mock_echo.warning.call_args_list]
    assert "Template's 'docker_network' config value is ignored because a prior install already configured it." in (
        warning_messages
    )
    assert "Template's 'infra_url' config value is ignored because a prior install already configured it." in (
        warning_messages
    )


@mock.patch("deepfellow.server.utils.install.read_config_json_settings")
@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_preserves_prior_config_json_value_over_template_config(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_resolve_template,
    mock_read_config_json_settings,
    tmp_path,
):
    """Regression test for DFCLI-55: a template must not silently discard a value that only exists
    in config.json - e.g. a field that migrated away from .env after the service's first start, so
    .env alone would see it as "unset" - and the real config.json value, not a hardcoded default,
    must be what's actually used downstream."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    (tmp_path / ".env").touch()  # config.json is only consulted once a prior .env is confirmed
    mock_read_config_json_settings.return_value = {
        "infra_docker_subnet": "config-json-net",
        "infra": {"url": "http://config-json-infra:8086"},
    }
    template_config = {"docker_network": "templated-net", "infra_url": "http://templated-infra:9999"}
    mock_resolve_template.return_value = {"config": template_config, "post_start_actions": []}

    install(directory=tmp_path, template="suite", force_install=True)

    network_prompt_kwargs = mock_echo.prompt.call_args_list[0][1]
    assert network_prompt_kwargs["from_args"] == "config-json-net"
    assert network_prompt_kwargs["force_provided"] is True
    assert network_prompt_kwargs["default"] == "config-json-net"

    infra_call = mock_configure_infra.call_args
    assert infra_call[0][1] == "http://config-json-infra:8086"
    assert infra_call[1]["force_provided_url"] is True
    assert infra_call[0][2]["df_infra"]["url"] == "http://config-json-infra:8086"

    warning_messages = [call.args[0] for call in mock_echo.warning.call_args_list]
    assert "Template's 'docker_network' config value is ignored because a prior install already configured it." in (
        warning_messages
    )
    assert "Template's 'infra_url' config value is ignored because a prior install already configured it." in (
        warning_messages
    )


@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_preserves_prior_env_vectordb_type_over_template_config(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_resolve_template,
    tmp_path,
):
    """A prior install's vectordb_type is restored from .env as a plain string (see
    _merge_template_config()) - resolve() must convert it back to a VectorDBTypeChoice before using
    its `.value`, not just before checking `key in already_resolved`."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    (tmp_path / ".env").write_text("DF_VECTOR_DATABASE__PROVIDER__TYPE=qdrant\n")
    template_config = {"vectordb_type": VectorDBTypeChoice.milvus}
    mock_resolve_template.return_value = {"config": template_config, "post_start_actions": []}

    install(directory=tmp_path, template="suite", force_install=True)

    vectordb_call = mock_configure_vector_db.call_args
    assert vectordb_call[0][3] == "qdrant"
    assert vectordb_call[1]["force_provided_type"] is True

    warning_messages = [call.args[0] for call in mock_echo.warning.call_args_list]
    assert "Template's 'vectordb_type' config value is ignored because a prior install already configured it." in (
        warning_messages
    )


@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_restores_prior_port_when_no_template_given(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    (tmp_path / ".env").write_text("DF_SERVER_PORT=9500\n")

    install(**install_kwargs(tmp_path))

    env_vars = read_env_file(tmp_path / ".env")
    assert env_vars["DF_SERVER_PORT"] == "9500"


@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_restores_prior_port_when_template_omits_port(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_resolve_template,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    (tmp_path / ".env").write_text("DF_SERVER_PORT=9500\n")
    mock_resolve_template.return_value = {"config": {"docker_network": "templated-net"}, "post_start_actions": []}

    install(directory=tmp_path, template="suite", force_install=True)

    env_vars = read_env_file(tmp_path / ".env")
    assert env_vars["DF_SERVER_PORT"] == "9500"


@MOCK_APPLY_ADMIN
@MOCK_DISPATCH_POST_START_ACTION
@MOCK_START_SERVER
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_end_to_end_with_real_builtin_suite_template(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_start_server,
    mock_dispatch_post_start_action,
    mock_apply_admin,
    tmp_path,
):
    """Every other template test mocks resolve_template() with a synthetic config, so the real
    BUILTIN_TEMPLATES["suite"] the CLI actually ships is never exercised through the full
    precedence chain (merge -> resolve -> apply -> post-start dispatch). This drives it unmocked,
    only stubbing the external Docker/HTTP/prompt boundaries."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )

    install(
        directory=tmp_path,
        template="suite",
        force_install=True,
        admin_name="Admin User",
        admin_email="admin@example.com",
        admin_password="Password1!",
    )

    vectordb_call = mock_configure_vector_db.call_args
    assert vectordb_call[0][3] == "milvus"
    assert vectordb_call[0][4] == MILVUS_DATABASE_URL
    assert vectordb_call[1]["force_provided_type"] is True
    assert vectordb_call[1]["force_provided_url"] is True

    assert mock_start_server.call_count == 1
    assert mock_start_server.call_args == mock.call(tmp_path)
    # A server.create_admin action is split into resolve_admin_creds() (no prompting here: every
    # credential came from a CLI flag) and apply_admin(), so it never reaches the generic dispatch.
    assert mock_dispatch_post_start_action.call_count == 0
    assert mock_apply_admin.call_args_list == [
        mock.call(directory=tmp_path, name="Admin User", email="admin@example.com", password="Password1!")
    ]


@MOCK_APPLY_ADMIN
@MOCK_RESOLVE_ADMIN_CREDS
@MOCK_DISPATCH_POST_START_ACTION
@MOCK_START_SERVER
@MOCK_RESOLVE_TEMPLATE
@MOCK_ENV_GET
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_dispatches_post_start_actions_overriding_directory(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_env_get,
    mock_resolve_template,
    mock_start_server,
    mock_dispatch_post_start_action,
    mock_resolve_admin_creds,
    mock_apply_admin,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_env_get.return_value = None
    mock_resolve_admin_creds.return_value = ("resolved", "resolved@example.com", "Resolved12345!")
    actions = [
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": None, "email": None, "password": None},
        },
        {
            "function": "server.create_admin",
            "kwargs": {"directory": Path("/some/other/dir"), "name": "a", "email": "b", "password": "c"},
        },
    ]
    mock_resolve_template.return_value = {"config": {}, "post_start_actions": actions}

    install(directory=tmp_path, template="suite", force_install=True, bind_address="127.0.0.1")

    assert mock_start_server.call_count == 1
    assert mock_start_server.call_args == mock.call(tmp_path)
    assert mock_dispatch_post_start_action.call_count == 0
    assert mock_apply_admin.call_count == 2
    assert actions[0]["kwargs"]["directory"] == tmp_path
    assert actions[1]["kwargs"]["directory"] == tmp_path
    assert mock_echo.warning.call_count == 1
    warning_message = mock_echo.warning.call_args_list[0].args[0]
    assert "Post-start action 2/2 ('server.create_admin') set its own 'directory'" in warning_message


@MOCK_APPLY_ADMIN
@MOCK_RESOLVE_ADMIN_CREDS
@MOCK_DISPATCH_POST_START_ACTION
@MOCK_START_SERVER
@MOCK_RESOLVE_TEMPLATE
@MOCK_ENV_GET
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_resolves_every_admin_credential_before_creating_any_admin_account(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    mock_env_get: Mock,
    mock_resolve_template: Mock,
    mock_start_server: Mock,
    mock_dispatch_post_start_action: Mock,
    mock_resolve_admin_creds: Mock,
    mock_apply_admin: Mock,
    tmp_path: Path,
) -> None:
    """DFCLI-92: the post-start-actions loop asks first and applies second. Unlike infra's
    service-spec field prompts, nothing here depends on the already-started server, so every
    action's credential prompting must precede every account creation."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_env_get.return_value = None
    actions = [
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": None, "email": None, "password": None},
        },
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": None, "email": None, "password": None},
        },
    ]
    mock_resolve_template.return_value = {"config": {}, "post_start_actions": actions}
    calls: list[str] = []

    def record_ask(*_args: Any, **_kwargs: Any) -> tuple[str, str, str]:
        calls.append("ask")
        return ("resolved", "resolved@example.com", "Resolved12345!")

    def record_apply(*_args: Any, **_kwargs: Any) -> bool:
        calls.append("apply")
        return True

    mock_resolve_admin_creds.side_effect = record_ask
    mock_apply_admin.side_effect = record_apply

    install(directory=tmp_path, template="suite", force_install=True)

    assert calls == ["ask", "ask", "apply", "apply"]
    assert mock_dispatch_post_start_action.call_count == 0


@MOCK_APPLY_ADMIN
@MOCK_DISPATCH_POST_START_ACTION
@MOCK_START_SERVER
@MOCK_RESOLVE_TEMPLATE
@MOCK_ENV_GET
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_injects_cli_admin_flags_into_create_admin_action(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_env_get,
    mock_resolve_template,
    mock_start_server,
    mock_dispatch_post_start_action,
    mock_apply_admin,
    tmp_path,
):
    """--admin-name/--admin-email/--admin-password must land in the dispatched action's kwargs,
    not just satisfy the --non-interactive validation check."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_env_get.return_value = None
    actions = [
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": None, "email": None, "password": None},
        }
    ]
    mock_resolve_template.return_value = {"config": {}, "post_start_actions": actions}

    install(
        directory=tmp_path,
        template="suite",
        force_install=True,
        admin_name="szymon",
        admin_email="szymon@szymon.pl",
        admin_password="Admin12345!",
    )

    assert actions[0]["kwargs"]["name"] == "szymon"
    assert actions[0]["kwargs"]["email"] == "szymon@szymon.pl"
    assert actions[0]["kwargs"]["password"] == "Admin12345!"
    assert mock_apply_admin.call_args_list == [
        mock.call(directory=tmp_path, name="szymon", email="szymon@szymon.pl", password="Admin12345!")
    ]


@MOCK_DISPATCH_POST_START_ACTION
@MOCK_START_SERVER
@MOCK_RESOLVE_TEMPLATE
@MOCK_ENV_GET
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_does_not_inject_admin_flags_into_non_create_admin_actions(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_env_get,
    mock_resolve_template,
    mock_start_server,
    mock_dispatch_post_start_action,
    tmp_path,
):
    """A non-'server.create_admin' post-start action's kwargs must be untouched by admin flags."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_env_get.return_value = None
    actions = [{"function": "server.other_action", "kwargs": {"directory": tmp_path}}]
    mock_resolve_template.return_value = {"config": {}, "post_start_actions": actions}

    install(
        directory=tmp_path,
        template="suite",
        force_install=True,
        admin_name="szymon",
        admin_email="szymon@szymon.pl",
        admin_password="Admin12345!",
    )

    assert "name" not in actions[0]["kwargs"]
    assert "email" not in actions[0]["kwargs"]
    assert "password" not in actions[0]["kwargs"]


@MOCK_DISPATCH_POST_START_ACTION
@MOCK_START_SERVER
@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_start_server_docker_network_error_raises_install_error(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_resolve_template,
    mock_start_server,
    mock_dispatch_post_start_action,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    actions = [
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": None, "email": None, "password": None},
        }
    ]
    mock_resolve_template.return_value = {"config": {}, "post_start_actions": actions}
    mock_start_server.side_effect = DockerNetworkError("network down")

    with pytest.raises(InstallError):
        install(directory=tmp_path, template="suite", force_install=True)

    error_messages = [call.args[0] for call in mock_echo.error.call_args_list]
    assert any("Failed to start server for template post start actions: network down" in msg for msg in error_messages)
    assert mock_dispatch_post_start_action.call_count == 0


@MOCK_DISPATCH_POST_START_ACTION
@MOCK_START_SERVER
@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_start_server_typer_exit_raises_install_error(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_resolve_template,
    mock_start_server,
    mock_dispatch_post_start_action,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    actions = [
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": None, "email": None, "password": None},
        }
    ]
    mock_resolve_template.return_value = {"config": {}, "post_start_actions": actions}
    mock_start_server.side_effect = typer.Exit(1)

    with pytest.raises(InstallError):
        install(directory=tmp_path, template="suite", force_install=True)

    error_messages = [call.args[0] for call in mock_echo.error.call_args_list]
    assert any("see console output above for details." in msg for msg in error_messages)
    assert mock_dispatch_post_start_action.call_count == 0


@MOCK_APPLY_ADMIN
@MOCK_RESOLVE_ADMIN_CREDS
@MOCK_DISPATCH_POST_START_ACTION
@MOCK_START_SERVER
@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_post_start_action_failure_raises_install_error(
    mock_echo,
    mock_assert_docker,
    mock_ensure_network,
    mock_configure_postgres,
    mock_configure_infra,
    mock_configure_vector_db,
    mock_configure_otel,
    mock_run,
    mock_save_compose_file,
    mock_resolve_template,
    mock_start_server,
    mock_dispatch_post_start_action,
    mock_resolve_admin_creds,
    mock_apply_admin,
    tmp_path,
):
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_resolve_admin_creds.return_value = ("resolved", "resolved@example.com", "Resolved12345!")
    actions = [
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": None, "email": None, "password": None},
        }
    ]
    mock_resolve_template.return_value = {"config": {}, "post_start_actions": actions}
    mock_apply_admin.side_effect = InstallError("bad kwargs")

    with pytest.raises(InstallError):
        install(directory=tmp_path, template="suite", force_install=True)

    error_messages = [call.args[0] for call in mock_echo.error.call_args_list]
    assert (
        "Post-start action 1/1 ('server.create_admin') failed: bad kwargs\n"
        "Server is already installed and running; 0 of 1 action(s) completed before this failure."
    ) in error_messages


@MOCK_APPLY_ADMIN
@MOCK_RESOLVE_ADMIN_CREDS
@MOCK_DISPATCH_POST_START_ACTION
@MOCK_START_SERVER
@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_post_start_action_build_phase_failure_raises_install_error(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    mock_resolve_template: Mock,
    mock_start_server: Mock,
    mock_dispatch_post_start_action: Mock,
    mock_resolve_admin_creds: Mock,
    mock_apply_admin: Mock,
    tmp_path: Path,
) -> None:
    """A build phase failing has its own message: nothing has been applied yet, so reporting a
    count of completed actions (as the apply pass does) would be misleading."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    actions = [
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": None, "email": None, "password": None},
        }
    ]
    mock_resolve_template.return_value = {"config": {}, "post_start_actions": actions}
    mock_resolve_admin_creds.side_effect = typer.Exit(1)

    with pytest.raises(InstallError):
        install(directory=tmp_path, template="suite", force_install=True)

    error_messages = [call.args[0] for call in mock_echo.error.call_args_list]
    assert (
        "Post-start action 1/1 ('server.create_admin') could not be prepared: "
        "Installation failed; see console output above for details.\n"
        "Server is already installed and running; no post-start action has run yet."
    ) in error_messages
    assert mock_apply_admin.call_count == 0


@MOCK_APPLY_ADMIN
@MOCK_RESOLVE_ADMIN_CREDS
@MOCK_DISPATCH_POST_START_ACTION
@MOCK_START_SERVER
@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_post_start_action_build_phase_failure_outside_translated_set_still_raises_install_error(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    mock_resolve_template: Mock,
    mock_start_server: Mock,
    mock_dispatch_post_start_action: Mock,
    mock_resolve_admin_creds: Mock,
    mock_apply_admin: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    actions = [
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": None, "email": None, "password": None},
        }
    ]
    mock_resolve_template.return_value = {"config": {}, "post_start_actions": actions}
    mock_resolve_admin_creds.side_effect = ValueError("unexpected failure")

    with pytest.raises(InstallError):
        install(directory=tmp_path, template="suite", force_install=True)

    error_messages = [call.args[0] for call in mock_echo.error.call_args_list]
    assert (
        "Post-start action 1/1 ('server.create_admin') could not be prepared due to an unexpected "
        "failure: unexpected failure\n"
        "Server is already installed and running; no post-start action has run yet."
    ) in error_messages
    assert mock_apply_admin.call_count == 0


@MOCK_APPLY_ADMIN
@MOCK_RESOLVE_ADMIN_CREDS
@MOCK_DISPATCH_POST_START_ACTION
@MOCK_START_SERVER
@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_post_start_action_failure_outside_translated_set_still_raises_install_error(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    mock_resolve_template: Mock,
    mock_start_server: Mock,
    mock_dispatch_post_start_action: Mock,
    mock_resolve_admin_creds: Mock,
    mock_apply_admin: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_resolve_admin_creds.return_value = ("resolved", "resolved@example.com", "Resolved12345!")
    actions = [
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": None, "email": None, "password": None},
        }
    ]
    mock_resolve_template.return_value = {"config": {}, "post_start_actions": actions}
    mock_apply_admin.side_effect = ValueError("unexpected failure")

    with pytest.raises(InstallError):
        install(directory=tmp_path, template="suite", force_install=True)

    error_messages = [call.args[0] for call in mock_echo.error.call_args_list]
    assert (
        "Post-start action 1/1 ('server.create_admin') failed unexpectedly: unexpected failure\n"
        "Server is already installed and running; 0 of 1 action(s) completed before this failure."
    ) in error_messages


@MOCK_APPLY_ADMIN
@MOCK_RESOLVE_ADMIN_CREDS
@MOCK_DISPATCH_POST_START_ACTION
@MOCK_START_SERVER
@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_stops_dispatching_post_start_actions_after_first_failure(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    mock_resolve_template: Mock,
    mock_start_server: Mock,
    mock_dispatch_post_start_action: Mock,
    mock_resolve_admin_creds: Mock,
    mock_apply_admin: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_resolve_admin_creds.return_value = ("resolved", "resolved@example.com", "Resolved12345!")
    actions = [
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": None, "email": None, "password": None},
        },
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": "a", "email": "b", "password": "c"},
        },
    ]
    mock_resolve_template.return_value = {"config": {}, "post_start_actions": actions}
    mock_apply_admin.side_effect = [InstallError("bad kwargs"), None]

    with pytest.raises(InstallError):
        install(directory=tmp_path, template="suite", force_install=True)

    # Both actions were asked about up front, but the apply pass stops at the first failure.
    assert mock_resolve_admin_creds.call_count == 2
    assert mock_apply_admin.call_count == 1
    error_messages = [call.args[0] for call in mock_echo.error.call_args_list]
    assert (
        "Post-start action 1/2 ('server.create_admin') failed: bad kwargs\n"
        "Server is already installed and running; 0 of 2 action(s) completed before this failure."
    ) in error_messages


@MOCK_APPLY_ADMIN
@MOCK_RESOLVE_ADMIN_CREDS
@MOCK_DISPATCH_POST_START_ACTION
@MOCK_START_SERVER
@MOCK_RESOLVE_TEMPLATE
@MOCK_SAVE_COMPOSE_FILE
@MOCK_RUN
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ENSURE_NETWORK
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_runs_no_apply_phase_when_a_later_actions_ask_phase_fails(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_network: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_run: Mock,
    mock_save_compose_file: Mock,
    mock_resolve_template: Mock,
    mock_start_server: Mock,
    mock_dispatch_post_start_action: Mock,
    mock_resolve_admin_creds: Mock,
    mock_apply_admin: Mock,
    tmp_path: Path,
) -> None:
    """DFCLI-92's core guarantee: the ask phase for every action runs to completion before the
    apply phase for any action starts. If the first action's ask phase already fired
    successfully, a failure asking the *second* action must still prevent the *first* action's
    apply phase from running - its side effects (creating an admin account) haven't been promised
    to the user yet. A regression back to interleaved per-action ask-then-apply would let the
    first action's apply phase slip through here."""
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    actions = [
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": "a", "email": "b", "password": "c"},
        },
        {
            "function": "server.create_admin",
            "kwargs": {"directory": tmp_path, "name": None, "email": None, "password": None},
        },
    ]
    mock_resolve_template.return_value = {"config": {}, "post_start_actions": actions}
    mock_resolve_admin_creds.side_effect = [("a", "b", "c"), typer.Exit(1)]

    with pytest.raises(InstallError):
        install(directory=tmp_path, template="suite", force_install=True)

    error_messages = [call.args[0] for call in mock_echo.error.call_args_list]
    assert (
        "Post-start action 2/2 ('server.create_admin') could not be prepared: "
        "Installation failed; see console output above for details.\n"
        "Server is already installed and running; no post-start action has run yet."
    ) in error_messages
    assert mock_apply_admin.call_count == 0


def test_install_help_lists_every_builtin_template_name() -> None:
    """--template's help text is built from sorted(BUILTIN_TEMPLATES) as a plain f-string, not
    regenerated by typer at call time - a future rename/add/remove of a built-in template would
    silently desync the displayed help from the real set with nothing failing."""
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    for name in BUILTIN_TEMPLATES:
        assert name in result.output


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_gives_nightshift_a_falkordb_dependency_when_falkordb_is_local(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    """nightshift gets the FalkorDB envs and calls init_graph_service() at boot, so it needs the
    same dependency the server has."""
    install_config.falkordb = FalkorDBConfig(
        envs={"DF_GRAPH__ENABLED": "true", "DF_GRAPH__HOST": "falkordb", "DF_GRAPH__PASSWORD": "falkordb-pass"},
        docker_compose=DOCKER_COMPOSE_FALKORDB,
    )

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    assert compose_dict["services"]["nightshift"]["depends_on"]["falkordb"] == {"condition": "service_healthy"}


@mock.patch("deepfellow.server.utils.install.reconcile_nightshift_schedule")
@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_reconciles_nightshift_schedule_only_after_compose_file_is_saved(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    mock_reconcile: Mock,
    install_config: InstallConfig,
) -> None:
    """A timer created before compose.yaml is written would point at a missing or stale file if
    anything between the two steps failed."""
    manager = Mock()
    manager.attach_mock(mock_save_compose, "save_compose")
    manager.attach_mock(mock_reconcile, "reconcile")

    apply(install_config)

    assert [call[0] for call in manager.mock_calls] == ["save_compose", "reconcile"]


@mock.patch("deepfellow.server.install.set_default_server_directory")
@mock.patch("deepfellow.server.install.install_util")
def test_install_command_counts_nightshift_mode_as_explicitly_provided(
    mock_install_util, mock_set_default_server_directory, tmp_path
):
    """`--nightshift-mode always` equals the flag's own default, so only the parameter source can
    tell it apart from "not passed" - without it a stored `shift` wins on reinstall."""
    ctx = dummy_ctx()
    ctx.get_parameter_source.side_effect = lambda name: {"nightshift_mode": ParameterSource.COMMANDLINE}.get(
        name, ParameterSource.DEFAULT
    )

    install_command(ctx=ctx, **install_kwargs(tmp_path))

    assert mock_install_util.call_args[1]["explicitly_provided"] == {"nightshift_mode"}


def test_install_cli_rejects_an_invalid_nightshift_mode(tmp_path):
    """A plain `str` option let a typo (or `Shift`) reach .env and be silently treated as `always`."""
    result = runner.invoke(app, ["--directory", str(tmp_path), "--force-install", "--nightshift-mode", "Shift"])

    assert result.exit_code == 2
    assert "--nightshift-mode" in result.output


@pytest.mark.parametrize(
    ("explicitly_provided", "expected"), [({"nightshift_mode"}, True), (set(), False)], ids=["explicit", "default"]
)
@mock.patch("deepfellow.server.utils.install.configure_nightshift")
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ECHO
def test_resolve_forces_nightshift_mode_only_when_explicitly_provided(
    mock_echo: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_configure_nightshift: Mock,
    explicitly_provided: set[str],
    expected: bool,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_configure_nightshift.return_value = NightshiftConfig(envs={}, docker_compose={})
    context = InstallContext(
        resolved_template=None,
        directory=tmp_path,
        image="deepfellow/server:1.2.3",
        original_env_content={},
        log_level="INFO",
        plugins_setup="{}",
    )
    kwargs = install_kwargs(tmp_path)
    for key in ("directory", "force_install", "template", "admin_name", "admin_email", "admin_password"):
        del kwargs[key]
    del kwargs["image"]

    resolve(context, **kwargs, explicitly_provided=explicitly_provided)

    assert mock_configure_nightshift.call_args.kwargs["force_provided_mode"] is expected


@pytest.mark.parametrize(
    "image",
    [
        pytest.param("custom/image:1.3.0", id="newer-minor"),
        pytest.param("custom/image:2.0.0", id="newer-major"),
        pytest.param("custom/image:dev", id="non-version-tag"),
        pytest.param("custom/image", id="no-tag"),
        pytest.param("custom/image@sha256:abc", id="digest-only"),
    ],
)
@mock.patch("deepfellow.common.registry.echo")
@mock.patch("deepfellow.common.version.cli_version", return_value="1.2.0")
@MOCK_GET_NEWEST_IMAGE_TAG
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_exits_before_changing_anything_when_custom_image_not_known_to_work(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_directory: Mock,
    mock_get_newest_image_tag: Mock,
    mock_cli_version: Mock,
    mock_registry_echo: Mock,
    image: str,
    tmp_path: Path,
) -> None:
    with pytest.raises(typer.Exit):
        inspect_util(directory=tmp_path, image=image, local_image=False, force_install=False)

    assert mock_ensure_directory.call_count == 0


@pytest.mark.parametrize(
    ("image", "local_image"),
    [
        pytest.param("custom/image:1.2.9", False, id="same-minor"),
        pytest.param("custom/image:2.0.0", True, id="local-image-skips-check"),
    ],
)
@mock.patch("deepfellow.common.version.cli_version", return_value="1.2.0")
@MOCK_GET_NEWEST_IMAGE_TAG
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_accepts_custom_image_known_to_work(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_directory: Mock,
    mock_get_newest_image_tag: Mock,
    mock_cli_version: Mock,
    image: str,
    local_image: bool,
    tmp_path: Path,
) -> None:
    context = inspect_util(directory=tmp_path, image=image, local_image=local_image, force_install=False)

    assert context.image == image
    assert mock_ensure_directory.call_count == 1


@mock.patch("deepfellow.common.registry.echo")
@mock.patch("deepfellow.common.version.cli_version", return_value="1.2.0")
@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_inspect_warns_instead_of_checking_image_when_skip_version_check(
    mock_echo: Mock,
    mock_assert_docker: Mock,
    mock_ensure_directory: Mock,
    mock_cli_version: Mock,
    mock_registry_echo: Mock,
    tmp_path: Path,
) -> None:
    inspect_util(
        directory=tmp_path,
        image="custom/image:2.0.0",
        local_image=False,
        force_install=False,
        skip_version_check=True,
    )

    assert mock_registry_echo.warning.call_count == 1
    assert "--skip-version-check" in mock_registry_echo.warning.call_args.args[0]
    assert mock_registry_echo.error.call_count == 0
    assert mock_ensure_directory.call_count == 1


@mock.patch("deepfellow.server.install.set_default_server_directory")
@mock.patch("deepfellow.server.install.install_util")
def test_install_command_forwards_skip_version_check(mock_install_util, mock_set_default_server_directory, tmp_path):
    install_command(ctx=dummy_ctx(), **{**install_kwargs(tmp_path), "skip_version_check": True})

    assert mock_install_util.call_args.kwargs["skip_version_check"] is True


@pytest.mark.parametrize(
    ("vectordb_envs", "expected_model", "expected_size"),
    [
        (
            {
                "DF_VECTOR_DATABASE__PROVIDER__ACTIVE": "1",
                "DF_VECTOR_DATABASE__EMBEDDING__MODEL": "vdb-embed",
                "DF_VECTOR_DATABASE__EMBEDDING__SIZE": "768",
            },
            "vdb-embed",
            "768",
        ),
        (
            {"DF_VECTOR_DATABASE__PROVIDER__ACTIVE": "0"},
            DEFAULT_VECTOR_DATABASE["embedding"]["model"],
            DEFAULT_VECTOR_DATABASE["embedding"]["size"],
        ),
    ],
    ids=["vector-db-embedding", "no-vector-db-default-embedding"],
)
@mock.patch("deepfellow.server.utils.install.configure_falkordb")
@mock.patch("deepfellow.server.utils.install.configure_nightshift")
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ECHO
def test_resolve_passes_vector_db_embedding_to_knowledge_graph(
    mock_echo: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_configure_nightshift: Mock,
    mock_configure_falkordb: Mock,
    vectordb_envs: dict[str, str],
    expected_model: str,
    expected_size: str,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_configure_vector_db.return_value = (False, vectordb_envs)
    mock_configure_nightshift.return_value = NightshiftConfig(envs={}, docker_compose={})
    mock_configure_falkordb.return_value = FalkorDBConfig(envs={"DF_GRAPH__ENABLED": "false"}, docker_compose={})
    context = InstallContext(
        resolved_template=None,
        directory=tmp_path,
        image="deepfellow/server:1.2.3",
        original_env_content={},
        log_level="INFO",
        plugins_setup="{}",
    )
    kwargs = install_kwargs(tmp_path)
    for key in ("directory", "force_install", "template", "admin_name", "admin_email", "admin_password"):
        del kwargs[key]
    del kwargs["image"]

    resolve(context, **kwargs)

    assert mock_configure_falkordb.call_count == 1
    assert mock_configure_falkordb.call_args.args[4:6] == (expected_model, expected_size)


@pytest.mark.parametrize(
    ("config_json_settings", "expected_server_graph"),
    [
        (
            {"graph": {"embedding_model": "server-model", "embedding_dim": 768}},
            {"embedding_model": "server-model", "embedding_dim": 768},
        ),
        ({}, None),
        ({"graph": "not-an-object"}, None),
    ],
    ids=["graph-section", "no-config-json", "graph-is-not-an-object"],
)
@mock.patch("deepfellow.server.utils.install.configure_falkordb")
@mock.patch("deepfellow.server.utils.install.configure_nightshift")
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ECHO
def test_resolve_passes_server_graph_settings_to_knowledge_graph(
    mock_echo: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_configure_nightshift: Mock,
    mock_configure_falkordb: Mock,
    config_json_settings: dict[str, Any],
    expected_server_graph: dict[str, Any] | None,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    mock_configure_vector_db.return_value = (False, {"DF_VECTOR_DATABASE__PROVIDER__ACTIVE": "0"})
    mock_configure_nightshift.return_value = NightshiftConfig(envs={}, docker_compose={})
    mock_configure_falkordb.return_value = FalkorDBConfig(envs={"DF_GRAPH__ENABLED": "false"}, docker_compose={})
    context = InstallContext(
        resolved_template=None,
        directory=tmp_path,
        image="deepfellow/server:1.2.3",
        original_env_content={},
        log_level="INFO",
        plugins_setup="{}",
        config_json_settings=config_json_settings,
    )
    kwargs = install_kwargs(tmp_path)
    for key in ("directory", "force_install", "template", "admin_name", "admin_email", "admin_password"):
        del kwargs[key]
    del kwargs["image"]

    resolve(context, **kwargs)

    assert mock_configure_falkordb.call_count == 1
    assert mock_configure_falkordb.call_args.args[6:] == ({}, expected_server_graph)


POSTGRES_ENVS = {
    "DF_POSTGRES_URL": DF_POSTGRES_URL,
    "DF_POSTGRES_USER": "pg-user",
    "DF_POSTGRES_PASSWORD": "pg-password",
    "DF_POSTGRES_DB": DF_POSTGRES_DB,
    "DF_POSTGRES_PORT": "5432",
}


@MOCK_CONFIGURE_POSTGRES
@MOCK_ECHO
def test_resolve_database_new_install_defaults_to_local_postgres(
    mock_echo: Mock, mock_configure_postgres: Mock, tmp_path: Path
) -> None:
    mock_echo.confirm.side_effect = lambda *args, **kwargs: kwargs["default"]
    mock_configure_postgres.return_value = POSTGRES_ENVS

    database = resolve_database(tmp_path, DatabaseOptions(), {})

    assert database.envs == {"DF_DB_BACKEND": "postgres", **POSTGRES_ENVS}
    assert database.local is True
    assert mock_configure_postgres.call_args.args[1] is False
    assert mock_echo.choice.call_count == 0


@MOCK_CONFIGURE_POSTGRES
@MOCK_ECHO
def test_resolve_database_postgres_database_name_alone_keeps_local_postgres(
    mock_echo: Mock, mock_configure_postgres: Mock, tmp_path: Path
) -> None:
    mock_echo.confirm.return_value = True
    mock_configure_postgres.return_value = {**POSTGRES_ENVS, "DF_POSTGRES_DB": "other"}

    database = resolve_database(tmp_path, DatabaseOptions(postgres_database_name="other"), {})

    assert database.envs["DF_DB_BACKEND"] == "postgres"
    assert database.local is True
    assert mock_configure_postgres.call_args.args[1] is False
    assert mock_configure_postgres.call_args.args[5] == "other"
    assert mock_echo.choice.call_count == 0


@MOCK_CONFIGURE_POSTGRES
@MOCK_ECHO
def test_resolve_database_external_postgres_adds_no_local_service(
    mock_echo: Mock, mock_configure_postgres: Mock, tmp_path: Path
) -> None:
    mock_configure_postgres.return_value = {**POSTGRES_ENVS, "DF_POSTGRES_URL": "db.example:5432"}

    database = resolve_database(
        tmp_path,
        DatabaseOptions(postgres_url="db.example:5432", postgres_username="u", postgres_password="p"),
        {},
    )

    assert database.envs["DF_DB_BACKEND"] == "postgres"
    assert database.local is False
    assert mock_configure_postgres.call_args.args[1] is True
    assert mock_echo.choice.call_count == 0
    assert mock_echo.confirm.call_count == 0


@MOCK_CONFIGURE_POSTGRES
@MOCK_ECHO
def test_resolve_database_reinstall_keeps_postgres_credentials(
    mock_echo: Mock, mock_configure_postgres: Mock, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text("DF_DB_BACKEND=postgres\n")
    mock_echo.confirm.return_value = True
    mock_configure_postgres.return_value = POSTGRES_ENVS
    original_env: dict[str, Any] = {
        "df_db_backend": "postgres",
        "df_postgres_user": "pg-user",
        "df_postgres_password": "pg-password",
    }

    database = resolve_database(tmp_path, DatabaseOptions(), original_env)

    assert database.envs["DF_DB_BACKEND"] == "postgres"
    assert mock_configure_postgres.call_args.args[6] == original_env


@MOCK_CONFIGURE_POSTGRES
@MOCK_ECHO
def test_resolve_database_keeps_external_postgres_of_reinstall_as_default(
    mock_echo: Mock, mock_configure_postgres: Mock, tmp_path: Path
) -> None:
    mock_echo.confirm.side_effect = lambda *args, **kwargs: kwargs["default"]
    mock_configure_postgres.return_value = POSTGRES_ENVS

    database = resolve_database(tmp_path, DatabaseOptions(), {"df_postgres_url": "db.example:5432"})

    assert database.local is False
    assert mock_configure_postgres.call_args.args[1] is True


def test_refuse_mongo_reinstall_allows_new_install(tmp_path: Path) -> None:
    refuse_mongo_reinstall(tmp_path)


def test_refuse_mongo_reinstall_allows_install_without_any_database_settings(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("DF_LOG_LEVEL=INFO\n")

    refuse_mongo_reinstall(tmp_path)


def test_refuse_mongo_reinstall_allows_postgres_install(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("DF_DB_BACKEND=postgres\n")

    refuse_mongo_reinstall(tmp_path)


@pytest.mark.parametrize("env", ["DF_MONGO_USER=app-user\n", "DF_DB_BACKEND=mongo\n"])
def test_refuse_mongo_reinstall_refuses_install_on_mongo(env: str, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(env)

    with pytest.raises(InstallError, match=r"data is in MongoDB.*`deepfellow server update`.*moves the data"):
        refuse_mongo_reinstall(tmp_path)


@MOCK_ENSURE_DIRECTORY
@MOCK_ASSERT_DOCKER
@MOCK_ECHO
def test_install_refuses_mongo_reinstall_before_changing_anything(
    mock_echo: Mock, mock_assert_docker: Mock, mock_ensure_directory: Mock, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("DF_MONGO_USER=app-user\n")
    kwargs = install_kwargs(tmp_path)

    with pytest.raises(InstallError, match="data is in MongoDB"):
        install(**kwargs)

    assert mock_assert_docker.call_count == 0
    assert mock_ensure_directory.call_count == 0
    assert env_file.read_text() == "DF_MONGO_USER=app-user\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == [".env"]


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_postgres_install_has_no_mongo_at_all(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.database = DatabaseConfig(envs={"DF_DB_BACKEND": "postgres", **POSTGRES_ENVS}, local=True)

    apply(install_config)

    compose_dict = mock_save_compose.call_args[0][0]
    services = compose_dict["services"]
    assert "mongo" not in services
    assert "mongo" not in compose_dict["volumes"]
    assert "postgres" in compose_dict["volumes"]
    assert services["postgres"]["ports"] == ["${DF_INTERNAL_BIND_ADDRESS-127.0.0.1}:${DF_POSTGRES_PORT}:5432"]
    for name in ("server", "nightshift"):
        assert services[name]["depends_on"]["postgres"] == {"condition": "service_healthy"}
        assert "mongo" not in services[name]["depends_on"]
        assert "DF_DB_BACKEND=${DF_DB_BACKEND}" in services[name]["environment"]
        assert not [env for env in services[name]["environment"] if env.startswith("DF_MONGO_")]
    assert not (install_config.directory / "init-mongo.sh").exists()
    env_values = mock_save_env.call_args_list[0].args[1]
    assert env_values["DF_DB_BACKEND"] == "postgres"
    assert mock_save_env.call_args_list[0].kwargs["remove"] == MONGO_ENV_KEYS


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_external_postgres_adds_no_database_service(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.database = DatabaseConfig(envs={"DF_DB_BACKEND": "postgres", **POSTGRES_ENVS}, local=False)

    apply(install_config)

    services = mock_save_compose.call_args[0][0]["services"]
    assert "postgres" not in services
    assert "mongo" not in services


# --- bundled service upgrade on a reinstall ---

_QDRANT_OLD_IMAGE = "qdrant/qdrant:v1.15"
_QDRANT_UPGRADE_PLAN = UpgradePlan(
    services=(
        ServicePlan(
            "qdrant",
            Action.UPGRADE,
            _QDRANT_OLD_IMAGE,
            QDRANT_IMAGE,
            steps=("qdrant/qdrant:v1.16.3", QDRANT_IMAGE),
            original_image=_QDRANT_OLD_IMAGE,
        ),
    ),
    groups=(GroupPlan("qdrant", ("qdrant",), {"qdrant_data": "server_qdrant_data"}),),
)
_UNFINISHED_QDRANT_RECORD = {
    "backup_directory": "/backups/server-1",
    "groups": {"qdrant": {"images": {"qdrant": _QDRANT_OLD_IMAGE}, "upgrading": ["qdrant"], "done": False}},
}


def _with_local_qdrant(config: InstallConfig) -> InstallConfig:
    """Make `config` run a local Qdrant."""
    config.is_vectordb_active = True
    config.is_custom_vector_db_server = False
    config.vectordb_type = "qdrant"
    return config


def _write_old_compose(directory: Path, services: dict[str, Any]) -> None:
    """Write the compose.yaml a previous install left in `directory`."""
    write_compose_file({"services": services}, directory / DOCKER_COMPOSE_CONFIG_FILENAME, quiet=True)


@pytest.mark.parametrize(
    ("vectordb", "falkordb", "rabbitmq", "expected"),
    [
        (None, False, False, frozenset()),
        ("qdrant", False, False, frozenset({"qdrant"})),
        ("milvus", False, False, frozenset({"etcd", "seaweedfs", "milvus"})),
        ("custom", False, False, frozenset()),
        (None, True, True, frozenset({"falkordb", "rabbitmq"})),
    ],
)
def test_local_bundled_services_returns_the_services_the_install_runs(
    vectordb: str | None, falkordb: bool, rabbitmq: bool, expected: frozenset[str], install_config: InstallConfig
) -> None:
    install_config.is_vectordb_active = vectordb is not None
    install_config.is_custom_vector_db_server = vectordb == "custom"
    install_config.vectordb_type = "milvus" if vectordb == "milvus" else "qdrant"
    install_config.falkordb = FalkorDBConfig(envs={}, docker_compose=DOCKER_COMPOSE_FALKORDB if falkordb else {})
    install_config.nightshift = NightshiftConfig(envs={}, docker_compose=DOCKER_COMPOSE_RABBITMQ if rabbitmq else {})

    result = local_bundled_services(install_config)

    assert result == expected


@mock.patch("deepfellow.server.utils.install.check_space")
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade", return_value=_QDRANT_UPGRADE_PLAN)
@mock.patch("deepfellow.server.utils.install.echo")
def test_resolve_service_upgrade_describes_the_plan_and_checks_its_backup_fits(
    mock_echo: Mock, mock_plan: Mock, mock_check_space: Mock, install_config: InstallConfig
) -> None:
    _with_local_qdrant(install_config)

    resolve_service_upgrade(install_config)

    assert mock_plan.call_args == mock.call(
        install_config.directory, frozenset({"qdrant", "rabbitmq"}), include_mongo=False
    )
    assert mock_check_space.call_count == 1
    assert mock_check_space.call_args == mock.call(
        _QDRANT_UPGRADE_PLAN, DF_SERVER_SNAPSHOT_DIRECTORY, snapshot_dir_option=False
    )
    message = mock_echo.info.call_args.args[0]
    assert "upgraded before the new compose.yaml is written" in message
    assert "qdrant: v1.15 -> v1.19.2 (through v1.16.3)" in message
    assert f"{DF_SERVER_SNAPSHOT_DIRECTORY.as_posix()}/service-backups" in message
    assert "DeepFellow Server is stopped while they are upgraded." in message
    assert "unfinished" not in message


@mock.patch("deepfellow.server.utils.install.check_space")
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade")
@mock.patch("deepfellow.server.utils.install.echo")
def test_resolve_service_upgrade_says_an_unfinished_upgrade_continues_and_a_repin_needs_no_backup(
    mock_echo: Mock, mock_plan: Mock, mock_check_space: Mock, install_config: InstallConfig
) -> None:
    mock_plan.return_value = UpgradePlan(
        services=(ServicePlan("rabbitmq", Action.REPIN, "rabbitmq:4.3.6-management", RABBITMQ_IMAGE),),
        record={"groups": {}},
    )

    resolve_service_upgrade(install_config)

    message = mock_echo.info.call_args.args[0]
    assert "rabbitmq: 4.3.6-management, re-pinned by digest (no data change)" in message
    assert "An earlier upgrade of them is unfinished; it continues where it stopped." in message
    assert "backed up" not in message
    assert "stopped while" not in message


@mock.patch("deepfellow.server.utils.install.check_space")
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade")
@mock.patch("deepfellow.server.utils.install.echo")
def test_resolve_service_upgrade_warns_about_kept_services_without_describing_an_upgrade(
    mock_echo: Mock, mock_plan: Mock, mock_check_space: Mock, install_config: InstallConfig
) -> None:
    mock_plan.return_value = UpgradePlan(
        services=(ServicePlan("rabbitmq", Action.CUSTOM, "rabbitmq:4.3.6", "rabbitmq:4.3.6", note="custom; kept."),),
        warnings=("custom; kept.",),
    )

    resolve_service_upgrade(install_config)

    assert mock_echo.warning.call_args_list == [mock.call("custom; kept.")]
    assert mock_echo.info.call_count == 0
    assert mock_check_space.call_count == 0


@mock.patch("deepfellow.server.utils.install.check_space")
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade")
def test_resolve_service_upgrade_skipped_plans_nothing(
    mock_plan: Mock, mock_check_space: Mock, install_config: InstallConfig
) -> None:
    install_config.upgrade_bundled_services = False

    resolve_service_upgrade(install_config)

    assert mock_plan.call_count == 0
    assert mock_check_space.call_count == 0


@mock.patch("deepfellow.server.utils.install.unfinished_upgrade_notice", return_value="See RESTORE.txt.")
@mock.patch("deepfellow.server.utils.install.unfinished_upgrade", return_value=_UNFINISHED_QDRANT_RECORD)
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade")
def test_resolve_service_upgrade_refuses_to_skip_an_unfinished_upgrade(
    mock_plan: Mock, mock_unfinished: Mock, mock_notice: Mock, install_config: InstallConfig
) -> None:
    _with_local_qdrant(install_config).upgrade_bundled_services = False

    with pytest.raises(InstallError) as exc_info:
        resolve_service_upgrade(install_config)

    assert str(exc_info.value) == (
        "--skip-service-upgrade can't skip an unfinished upgrade of the bundled services. See RESTORE.txt."
    )
    assert mock_plan.call_count == 0


@mock.patch("deepfellow.server.utils.install.unfinished_upgrade_notice", return_value="See RESTORE.txt.")
@mock.patch("deepfellow.server.utils.install.unfinished_upgrade", return_value=_UNFINISHED_QDRANT_RECORD)
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade")
def test_resolve_service_upgrade_refuses_to_drop_a_service_whose_upgrade_is_unfinished(
    mock_plan: Mock, mock_unfinished: Mock, mock_notice: Mock, install_config: InstallConfig
) -> None:
    install_config.is_vectordb_active = False

    with pytest.raises(InstallError) as exc_info:
        resolve_service_upgrade(install_config)

    assert str(exc_info.value) == (
        "This reinstall drops qdrant, whose upgrade is unfinished; finish or undo the upgrade first. See RESTORE.txt."
    )
    assert mock_plan.call_count == 0


@mock.patch("deepfellow.server.utils.install.check_space")
@mock.patch("deepfellow.server.utils.install.unfinished_upgrade", return_value=_UNFINISHED_QDRANT_RECORD)
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade", return_value=_QDRANT_UPGRADE_PLAN)
@mock.patch("deepfellow.server.utils.install.echo")
def test_resolve_service_upgrade_continues_an_unfinished_upgrade_of_a_service_it_keeps(
    mock_echo: Mock, mock_plan: Mock, mock_unfinished: Mock, mock_check_space: Mock, install_config: InstallConfig
) -> None:
    _with_local_qdrant(install_config)

    resolve_service_upgrade(install_config)

    assert mock_plan.call_count == 1
    assert mock_check_space.call_count == 1


@mock.patch("deepfellow.server.utils.install.added_service_volumes", return_value={"qdrant": "server_qdrant_data"})
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade")
def test_resolve_service_upgrade_refuses_a_service_added_back_onto_an_existing_volume(
    mock_plan: Mock, mock_added: Mock, install_config: InstallConfig
) -> None:
    _with_local_qdrant(install_config).upgrade_bundled_services = False
    _write_old_compose(install_config.directory, {"milvus": {"image": "milvusdb/milvus:v2.6.0"}})

    with pytest.raises(InstallError) as exc_info:
        resolve_service_upgrade(install_config)

    assert str(exc_info.value) == (
        "This reinstall adds qdrant, whose Docker volume already exists (server_qdrant_data) although compose.yaml "
        "doesn't run it, so the version of its data is unknown and the bundled version may not load it. Remove the "
        "volume if its data isn't needed (`docker volume rm server_qdrant_data`), or reinstall keeping the current "
        "choice of services. Nothing was changed."
    )
    assert mock_added.call_args == mock.call(
        install_config.directory,
        {"qdrant": DOCKER_COMPOSE_QDRANT["qdrant"], "rabbitmq": DOCKER_COMPOSE_RABBITMQ["rabbitmq"]},
    )
    assert mock_plan.call_count == 0


@mock.patch("deepfellow.server.utils.install.added_service_volumes", return_value={"qdrant": "server_qdrant_data"})
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade")
def test_resolve_service_upgrade_refuses_a_first_install_onto_the_volume_of_an_uninstalled_one(
    mock_plan: Mock, mock_added: Mock, install_config: InstallConfig
) -> None:
    _with_local_qdrant(install_config)

    with pytest.raises(InstallError) as exc_info:
        resolve_service_upgrade(install_config)

    assert str(exc_info.value) == (
        "The Docker volume of qdrant already exists (server_qdrant_data), left by an earlier install in this "
        "directory (`server uninstall` keeps the volumes), so the version of its data is unknown and the bundled "
        "version may not load it. Remove the volume if its data isn't needed (`docker volume rm server_qdrant_data`), "
        "or install into another directory, which gets new volumes. Nothing was changed."
    )
    assert mock_plan.call_count == 0


@mock.patch("deepfellow.server.utils.install.added_service_volumes", side_effect=ServiceUpgradeError("no volume name"))
def test_resolve_service_upgrade_translates_a_volume_check_failure(
    mock_added: Mock, install_config: InstallConfig
) -> None:
    with pytest.raises(InstallError) as exc_info:
        resolve_service_upgrade(install_config)

    assert str(exc_info.value) == "no volume name"


@mock.patch("deepfellow.server.utils.install.check_space", side_effect=ServiceUpgradeError("Not enough space."))
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade", return_value=_QDRANT_UPGRADE_PLAN)
@mock.patch("deepfellow.server.utils.install.echo")
def test_resolve_service_upgrade_refuses_when_the_backup_does_not_fit(
    mock_echo: Mock, mock_plan: Mock, mock_check_space: Mock, install_config: InstallConfig
) -> None:
    with pytest.raises(InstallError) as exc_info:
        resolve_service_upgrade(_with_local_qdrant(install_config))

    assert str(exc_info.value) == "Not enough space."


@mock.patch("deepfellow.server.utils.install.resolve_service_upgrade")
@MOCK_CONFIGURE_OTEL
@MOCK_CONFIGURE_VECTOR_DB
@MOCK_CONFIGURE_INFRA
@MOCK_CONFIGURE_POSTGRES
@MOCK_ECHO
def test_resolve_keeps_bundled_service_images_with_skip_service_upgrade(
    mock_echo: Mock,
    mock_configure_postgres: Mock,
    mock_configure_infra: Mock,
    mock_configure_vector_db: Mock,
    mock_configure_otel: Mock,
    mock_resolve_service_upgrade: Mock,
    tmp_path: Path,
) -> None:
    configure_install_mocks(
        mock_echo, mock_configure_postgres, mock_configure_infra, mock_configure_vector_db, mock_configure_otel
    )
    context = InstallContext(None, tmp_path, DF_SERVER_IMAGE, {}, "INFO", "{}")
    kwargs = install_kwargs(tmp_path)
    for key in ("directory", "force_install", "template", "admin_name", "admin_email", "admin_password", "image"):
        del kwargs[key]
    kwargs["skip_service_upgrade"] = True

    config = resolve(context, **kwargs)

    assert config.upgrade_bundled_services is False
    assert mock_resolve_service_upgrade.call_count == 1
    assert mock_resolve_service_upgrade.call_args == mock.call(config)


@mock.patch("deepfellow.server.utils.install.apply")
@mock.patch("deepfellow.server.utils.install.resolve")
@mock.patch("deepfellow.server.utils.install.inspect")
def test_install_passes_skip_service_upgrade_to_resolve(
    mock_inspect: Mock, mock_resolve: Mock, mock_apply: Mock, tmp_path: Path
) -> None:
    mock_inspect.return_value.resolved_template = None
    kwargs = install_kwargs(tmp_path)
    kwargs["skip_service_upgrade"] = True

    install(**kwargs)

    assert mock_resolve.call_args.kwargs["skip_service_upgrade"] is True


@mock.patch("deepfellow.server.install.set_default_server_directory")
@mock.patch("deepfellow.server.install.install_util")
def test_install_command_passes_skip_service_upgrade_flag(
    mock_install_util: Mock, mock_set_default_server_directory: Mock, tmp_path: Path
) -> None:
    result = runner.invoke(app, ["--directory", str(tmp_path), "--skip-service-upgrade"])

    assert result.exit_code == 0, result.output
    assert mock_install_util.call_args.kwargs["skip_service_upgrade"] is True


@mock.patch("deepfellow.server.utils.install.upgrade_services")
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade")
def test_upgrade_existing_services_skipped_returns_none(
    mock_plan: Mock, mock_upgrade: Mock, install_config: InstallConfig
) -> None:
    install_config.upgrade_bundled_services = False

    result = _upgrade_existing_services(install_config)

    assert result is None
    assert mock_plan.call_count == 0
    assert mock_upgrade.call_count == 0


@mock.patch("deepfellow.server.utils.install.unfinished_upgrade_notice", return_value="See RESTORE.txt.")
@mock.patch("deepfellow.server.utils.install.unfinished_upgrade", return_value=_UNFINISHED_QDRANT_RECORD)
@mock.patch("deepfellow.server.utils.install.upgrade_services")
def test_upgrade_existing_services_refuses_to_skip_an_unfinished_upgrade(
    mock_upgrade: Mock, mock_unfinished: Mock, mock_notice: Mock, install_config: InstallConfig
) -> None:
    """A replayed config can't skip an upgrade that stopped after it was resolved."""
    install_config.upgrade_bundled_services = False

    with pytest.raises(InstallError) as exc_info:
        _upgrade_existing_services(install_config)

    assert "can't skip an unfinished upgrade" in str(exc_info.value)
    assert mock_upgrade.call_count == 0


@mock.patch("deepfellow.server.utils.install.check_space")
@mock.patch("deepfellow.server.utils.install.upgrade_services")
def test_upgrade_existing_services_without_changes_runs_nothing(
    mock_upgrade: Mock, mock_check_space: Mock, install_config: InstallConfig, no_service_upgrade: Mock
) -> None:
    result = _upgrade_existing_services(install_config)

    assert result == UpgradePlan()
    assert mock_check_space.call_count == 0
    assert mock_upgrade.call_count == 0


@mock.patch("deepfellow.server.utils.install.check_space")
@mock.patch("deepfellow.server.utils.install.upgrade_services", return_value=True)
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade", return_value=_QDRANT_UPGRADE_PLAN)
def test_upgrade_existing_services_plans_again_and_leaves_the_services_stopped(
    mock_plan: Mock, mock_upgrade: Mock, mock_check_space: Mock, install_config: InstallConfig
) -> None:
    _with_local_qdrant(install_config)

    result = _upgrade_existing_services(install_config)

    assert result == _QDRANT_UPGRADE_PLAN
    assert mock_plan.call_args == mock.call(
        install_config.directory, frozenset({"qdrant", "rabbitmq"}), include_mongo=False
    )
    assert mock_check_space.call_args == mock.call(
        _QDRANT_UPGRADE_PLAN, DF_SERVER_SNAPSHOT_DIRECTORY, snapshot_dir_option=False
    )
    assert mock_upgrade.call_count == 1
    assert mock_upgrade.call_args == mock.call(
        install_config.directory, _QDRANT_UPGRADE_PLAN, DF_SERVER_SNAPSHOT_DIRECTORY, leave_running=False
    )


@mock.patch("deepfellow.server.utils.install.check_space")
@mock.patch("deepfellow.server.utils.install.upgrade_services", return_value=False)
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade", return_value=_QDRANT_UPGRADE_PLAN)
def test_upgrade_existing_services_refuses_when_the_images_could_not_be_pulled(
    mock_plan: Mock, mock_upgrade: Mock, mock_check_space: Mock, install_config: InstallConfig
) -> None:
    """The new compose.yaml would otherwise start the bundled images straight on the old data."""
    with pytest.raises(InstallError) as exc_info:
        _upgrade_existing_services(install_config)

    assert str(exc_info.value) == (
        "The images of the bundled services couldn't be pulled, so they can't be upgraded. Nothing was changed; fix "
        "the cause and reinstall again, or pass --skip-service-upgrade to keep the images they run."
    )


@mock.patch("deepfellow.server.utils.install.check_space")
@mock.patch("deepfellow.server.utils.install.upgrade_services", return_value=False)
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade")
def test_upgrade_existing_services_leaves_a_repin_whose_image_could_not_be_pulled_to_the_reinstall(
    mock_plan: Mock, mock_upgrade: Mock, mock_check_space: Mock, install_config: InstallConfig
) -> None:
    """No data is upgraded, so the reinstall may write the bundled image and pull it itself."""
    plan = UpgradePlan(services=(ServicePlan("rabbitmq", Action.REPIN, "rabbitmq:4.3.6-management", RABBITMQ_IMAGE),))
    mock_plan.return_value = plan

    result = _upgrade_existing_services(install_config)

    assert result == plan
    assert mock_upgrade.call_count == 1


@mock.patch("deepfellow.server.utils.install.check_space")
@mock.patch("deepfellow.server.utils.install.upgrade_services", side_effect=ServiceUpgradeError("Upgrading stopped."))
@mock.patch("deepfellow.server.utils.install.plan_service_upgrade", return_value=_QDRANT_UPGRADE_PLAN)
def test_upgrade_existing_services_translates_an_upgrade_failure(
    mock_plan: Mock, mock_upgrade: Mock, mock_check_space: Mock, install_config: InstallConfig
) -> None:
    with pytest.raises(InstallError) as exc_info:
        _upgrade_existing_services(install_config)

    assert str(exc_info.value) == "Upgrading stopped."
    assert isinstance(exc_info.value.__cause__, ServiceUpgradeError)


def test_use_bundled_images_replaces_a_stale_stored_image() -> None:
    services = {
        "falkordb": {"image": "falkordb/falkordb:v4.22.2@sha256:old"},
        "rabbitmq": {"image": "rabbitmq:4.3.6-management"},
        "server": {"image": "${DF_SERVER_IMAGE}"},
    }

    _use_bundled_images(services)

    assert services == {
        "falkordb": {"image": FALKORDB_IMAGE},
        "rabbitmq": {"image": RABBITMQ_IMAGE},
        "server": {"image": "${DF_SERVER_IMAGE}"},
    }


@mock.patch("deepfellow.server.utils.install.echo")
def test_keep_installed_images_skipped_keeps_every_installed_image(mock_echo: Mock) -> None:
    services = {"qdrant": {"image": QDRANT_IMAGE}, "rabbitmq": {"image": RABBITMQ_IMAGE}, "falkordb": {"image": "x"}}
    old_services = {"qdrant": {"image": _QDRANT_OLD_IMAGE}, "rabbitmq": {"image": RABBITMQ_IMAGE}, "server": {}}

    _keep_installed_images(services, old_services, None)

    assert services == {
        "qdrant": {"image": _QDRANT_OLD_IMAGE},
        "rabbitmq": {"image": RABBITMQ_IMAGE},
        "falkordb": {"image": "x"},
    }
    assert mock_echo.warning.call_args_list == [
        mock.call(
            f"Kept qdrant on {_QDRANT_OLD_IMAGE} (--skip-service-upgrade); `deepfellow server update` offers its "
            "upgrade."
        )
    ]


def test_keep_installed_images_writes_the_image_the_plan_keeps() -> None:
    pinned = "falkordb/falkordb:v4.30.0@sha256:abc"
    services = {"falkordb": {"image": FALKORDB_IMAGE}, "rabbitmq": {"image": RABBITMQ_IMAGE}, "qdrant": {"image": "q"}}
    plan = UpgradePlan(
        services=(
            ServicePlan("falkordb", Action.KEEP_NEWER, "falkordb/falkordb:v4.30.0", pinned),
            ServicePlan("rabbitmq", Action.CUSTOM, "rabbitmq:4.3.6", "rabbitmq:4.3.6"),
            ServicePlan("qdrant", Action.UPGRADE, _QDRANT_OLD_IMAGE, QDRANT_IMAGE),
            ServicePlan("etcd", Action.UNSUPPORTED, "quay.io/coreos/etcd:v3.4", "quay.io/coreos/etcd:v3.4"),
        )
    )

    _keep_installed_images(services, {}, plan)

    assert services == {
        "falkordb": {"image": pinned},
        "rabbitmq": {"image": "rabbitmq:4.3.6"},
        "qdrant": {"image": "q"},
    }


@pytest.mark.parametrize(
    "old_environment",
    [["MQ_TYPE=rocksmq", "OTHER=1"], {"MQ_TYPE": "rocksmq"}],
)
def test_carry_over_milvus_mq_type_keeps_the_installed_queue(old_environment: Any) -> None:
    services = {"milvus": {"environment": ["ETCD_ENDPOINTS=etcd:2379", "MQ_TYPE=woodpecker"]}}

    _carry_over_milvus_mq_type(services, {"milvus": {"environment": old_environment}})

    assert services["milvus"]["environment"] == ["ETCD_ENDPOINTS=etcd:2379", "MQ_TYPE=rocksmq"]


@mock.patch("deepfellow.server.utils.install.echo")
def test_carry_over_milvus_mq_type_sets_none_when_the_installed_milvus_set_none(mock_echo: Mock) -> None:
    services = {"milvus": {"environment": ["ETCD_ENDPOINTS=etcd:2379", "MQ_TYPE=woodpecker"]}}

    _carry_over_milvus_mq_type(services, {"milvus": {"image": "milvusdb/milvus:v2.6.2"}})

    assert services["milvus"]["environment"] == ["ETCD_ENDPOINTS=etcd:2379"]
    assert mock_echo.warning.call_count == 1


def test_carry_over_milvus_mq_type_without_an_installed_milvus_keeps_the_default() -> None:
    services = {"milvus": {"environment": ["MQ_TYPE=woodpecker"]}}

    _carry_over_milvus_mq_type(services, {"qdrant": {"image": _QDRANT_OLD_IMAGE}})

    assert services["milvus"]["environment"] == ["MQ_TYPE=woodpecker"]


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.migrate_minio_data_to_seaweedfs")
@mock.patch("deepfellow.server.utils.install.ensure_legacy_minio_not_running")
@mock.patch("deepfellow.server.utils.install.find_legacy_minio_service", return_value=_OLD_MINIO_SERVICE)
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install._upgrade_existing_services", return_value=None)
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_upgrades_the_services_before_env_compose_and_the_minio_migration(
    mock_echo: Mock,
    mock_ensure_network: Mock,
    mock_upgrade: Mock,
    mock_save_env: Mock,
    mock_find_legacy: Mock,
    mock_ensure_not_running: Mock,
    mock_migrate: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.is_vectordb_active = True
    install_config.vectordb_type = "milvus"
    manager = Mock()
    for name, mocked in (
        ("ensure_network", mock_ensure_network),
        ("upgrade", mock_upgrade),
        ("save_env", mock_save_env),
        ("migrate", mock_migrate),
        ("save_compose", mock_save_compose),
    ):
        manager.attach_mock(mocked, name)

    apply(install_config)

    called = [name for name, *_ in manager.mock_calls if name in ("ensure_network", "upgrade", "save_env", "migrate")]
    assert called == ["ensure_network", "upgrade", "save_env", "migrate"]
    assert [name for name, *_ in manager.mock_calls][-1] == "save_compose"
    assert mock_upgrade.call_args == mock.call(install_config)


@mock.patch("deepfellow.server.utils.install.run")
@mock.patch("deepfellow.server.utils.install.save_compose_file")
@mock.patch("deepfellow.server.utils.install.add_network_to_service")
@mock.patch("deepfellow.server.utils.install.ensure_network")
@mock.patch("deepfellow.server.utils.install.save_env_file")
@mock.patch("deepfellow.server.utils.install.echo")
def test_apply_skipped_upgrade_keeps_the_installed_images_and_milvus_queue(
    mock_echo: Mock,
    mock_save_env: Mock,
    mock_ensure_network: Mock,
    mock_add_network: Mock,
    mock_save_compose: Mock,
    mock_run: Mock,
    install_config: InstallConfig,
) -> None:
    install_config.is_vectordb_active = True
    install_config.vectordb_type = "milvus"
    install_config.upgrade_bundled_services = False
    install_config.falkordb = FalkorDBConfig(
        envs={}, docker_compose={"falkordb": {**DOCKER_COMPOSE_FALKORDB["falkordb"], "image": "stale"}}
    )
    _write_old_compose(
        install_config.directory,
        {
            "milvus": {"image": "milvusdb/milvus:v2.6.2", "environment": ["MQ_TYPE=rocksmq"]},
            "etcd": {"image": "quay.io/coreos/etcd:v3.5.18"},
            "rabbitmq": {"image": "rabbitmq:4.3.6-management"},
        },
    )

    apply(install_config)

    services = mock_save_compose.call_args[0][0]["services"]
    assert services["milvus"]["image"] == "milvusdb/milvus:v2.6.2"
    assert "MQ_TYPE=rocksmq" in services["milvus"]["environment"]
    assert services["etcd"]["image"] == "quay.io/coreos/etcd:v3.5.18"
    assert services["seaweedfs"]["image"] == DOCKER_COMPOSE_MILVUS["seaweedfs"]["image"]
    assert services["rabbitmq"]["image"] == "rabbitmq:4.3.6-management"
    assert services["falkordb"]["image"] == FALKORDB_IMAGE
