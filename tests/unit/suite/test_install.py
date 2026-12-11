# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for the suite install command."""

from unittest import mock
from unittest.mock import Mock

import pytest
import typer
from click.core import ParameterSource
from typer.testing import CliRunner

from deepfellow.common.defaults import (
    DEFAULT_NIGHTSHIFT_MODE,
    DF_FALKORDB_URL,
    DF_INFRA_DIRECTORY,
    DF_INFRA_DOCKER_NETWORK,
    DF_INFRA_IMAGE_HUB,
    DF_INFRA_PORT,
    DF_INFRA_STORAGE_DIR,
    DF_POSTGRES_PORT,
    DF_RABBITMQ_URL,
    DF_SERVER_DIRECTORY,
    DF_SERVER_IMAGE_HUB,
    DF_SERVER_PORT,
    DF_WORKSPACE_DIRECTORY,
    DF_WORKSPACE_IMAGE,
    DF_WORKSPACE_SMALL_MODEL,
)
from deepfellow.common.exceptions import InstallError
from deepfellow.infra.utils.install import mergeable_field_names as infra_mergeable_field_names
from deepfellow.server.utils.install import mergeable_field_names as server_mergeable_field_names
from deepfellow.suite.install import app
from deepfellow.suite.install import install as install_command

DF_INFRA_IMAGE = f"{DF_INFRA_IMAGE_HUB}:1.2.3"
DF_SERVER_IMAGE = f"{DF_SERVER_IMAGE_HUB}:1.2.3"

runner = CliRunner()

_WORKSPACE_ENVVARS = (
    "DF_WORKSPACE_DIRECTORY",
    "DF_WORKSPACE_PORT",
    "DF_WORKSPACE_PUBLIC_URL",
    "DF_WORKSPACE_BIND_ADDRESS",
    "DF_WORKSPACE_IMAGE",
    "DF_WORKSPACE_SMALL_MODEL",
    "DF_WORKSPACE_MONGO_DB_URL",
    "DF_WORKSPACE_MONGO_DB_NAME",
    "DF_WORKSPACE_REDIS_URL",
    "DF_WORKSPACE_SMTP_HOST",
    "DF_WORKSPACE_SMTP_PORT",
    "DF_WORKSPACE_SMTP_SECURE",
    "DF_WORKSPACE_SMTP_USERNAME",
    "DF_WORKSPACE_SMTP_PASSWORD",
    "DF_WORKSPACE_EMAIL_FROM_ADDRESS",
    "DF_WORKSPACE_EMAIL_FROM_NAME",
    "DF_WORKSPACE_TRUSTED_ORIGINS",
    "DF_WORKSPACE_MCP_AUTH_TOKEN",
)
_ADMIN_ARGS = ["--admin-name", "Admin", "--admin-email", "admin@example.com", "--admin-password", "Sup3r$ecret!"]


def dummy_ctx() -> Mock:
    """A `typer.Context` stand-in for direct (non-Click) calls to `install_command()`.

    `get_parameter_source()` defaults to DEFAULT for every field, i.e. "nothing was explicitly
    passed" - matching a bare Python call, which has no real Click parsing behind it.
    """
    ctx = mock.MagicMock(spec=typer.Context)
    ctx.get_parameter_source.return_value = ParameterSource.DEFAULT
    return ctx


@pytest.fixture
def default_install_kwargs() -> dict:
    return {
        "admin_name": "Admin",
        "admin_email": "admin@example.com",
        "admin_password": "Sup3r$ecret!",
        "force_install": False,
        "resume": False,
        "template": "suite",
        "infra_port": DF_INFRA_PORT,
        "infra_bind_address": None,
        "infra_image": None,
        "infra_local_image": False,
        "infra_directory": DF_INFRA_DIRECTORY,
        "infra_docker_config": None,
        "infra_storage": DF_INFRA_STORAGE_DIR,
        "server_port": DF_SERVER_PORT,
        "server_bind_address": None,
        "server_image": None,
        "server_local_image": False,
        "skip_version_check": False,
        "server_directory": DF_SERVER_DIRECTORY.resolve(),
        "docker_network": DF_INFRA_DOCKER_NETWORK,
        "postgres_port": DF_POSTGRES_PORT,
        "postgres_username": "",
        "postgres_password": "",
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
        "otel_local": False,
        "skip_service_upgrade": False,
        "allow_rootful": False,
        "workspace_directory": DF_WORKSPACE_DIRECTORY,
        "workspace_port": None,
        "workspace_public_url": None,
        "workspace_bind_address": None,
        "workspace_image": DF_WORKSPACE_IMAGE,
        "workspace_local_image": False,
        "workspace_small_model": DF_WORKSPACE_SMALL_MODEL,
        "workspace_mongodb_url": None,
        "workspace_mongodb_database_name": None,
        "workspace_redis_url": None,
        "workspace_smtp_host": None,
        "workspace_smtp_port": None,
        "workspace_smtp_secure": None,
        "workspace_smtp_username": None,
        "workspace_smtp_password": None,
        "workspace_email_from_address": None,
        "workspace_email_from_name": None,
        "workspace_trusted_proxy": None,
        "workspace_trusted_origins": None,
        "workspace_mcp_auth_token": None,
        "workspace_admin_name": None,
        "workspace_admin_email": None,
        "workspace_admin_password": None,
    }


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_delegates_to_install_util(
    mock_install_util: Mock,
    default_install_kwargs: dict,
) -> None:
    install_command(ctx=dummy_ctx(), **default_install_kwargs)

    assert mock_install_util.call_count == 1
    assert mock_install_util.call_args == mock.call(**default_install_kwargs, explicitly_provided=set())


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_forwards_resume_flag(
    mock_install_util: Mock,
    default_install_kwargs: dict,
) -> None:
    install_command(ctx=dummy_ctx(), **{**default_install_kwargs, "resume": True})

    assert mock_install_util.call_args.kwargs["resume"] is True


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_computes_explicitly_provided_from_parameter_source(
    mock_install_util: Mock,
    default_install_kwargs: dict,
) -> None:
    """explicitly_provided must reflect ctx.get_parameter_source(), not merely be an empty set -
    COMMANDLINE and ENVIRONMENT both count as explicit, DEFAULT doesn't - and only fields that are
    actual suite install config flags (not e.g. admin_name, which has its own separate handling)
    are tracked at all."""
    ctx = dummy_ctx()
    ctx.get_parameter_source.side_effect = lambda name: {
        "infra_port": ParameterSource.COMMANDLINE,
        "docker_network": ParameterSource.ENVIRONMENT,
        "admin_name": ParameterSource.COMMANDLINE,
    }.get(name, ParameterSource.DEFAULT)

    install_command(ctx=ctx, **default_install_kwargs)

    assert mock_install_util.call_args.kwargs["explicitly_provided"] == {"infra_port", "docker_network"}


def test_explicitly_provided_fields_stay_within_infra_and_server_mergeable_fields() -> None:
    """ "port" and "docker_network" - the two infra's/server's own `_MERGEABLE_FIELDS` keys that
    install_util() maps "infra_port"/"server_port"/"docker_network" onto for template-merge
    precedence - must keep existing on the infra/server side, independent of how many other
    suite-level flags _EXPLICITLY_PROVIDED_FIELDS also tracks for the config-ignored-warning use.
    This pins the assumption so upstream drift (e.g. a rename) fails a test instead of failing
    silently at runtime."""
    assert {"port", "docker_network"} <= infra_mergeable_field_names()
    assert {"port", "docker_network"} <= server_mergeable_field_names()


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_reads_admin_credentials_from_env_vars(
    mock_install_util: Mock,
) -> None:
    """--admin-name/--admin-email/--admin-password must be settable via DF_SERVER_ADMIN_* env vars,
    same as server install, so scripted/non-interactive suite installs don't have to pass the
    password as a CLI argument."""

    result = runner.invoke(
        app,
        [],
        env={
            "DF_SERVER_ADMIN_NAME": "Admin User",
            "DF_SERVER_ADMIN_EMAIL": "admin@example.com",
            "DF_SERVER_ADMIN_PASSWORD": "Password1!",
        },
    )

    assert result.exit_code == 0, result.output
    assert mock_install_util.call_args.kwargs["admin_name"] == "Admin User"
    assert mock_install_util.call_args.kwargs["admin_email"] == "admin@example.com"
    assert mock_install_util.call_args.kwargs["admin_password"] == "Password1!"
    assert mock_install_util.call_args.kwargs["force_install"] is False
    assert mock_install_util.call_args.kwargs["resume"] is False


_ENVVAR_BOUND_OPTIONS = (
    "DF_SERVER_ADMIN_NAME",
    "DF_SERVER_ADMIN_EMAIL",
    "DF_SERVER_ADMIN_PASSWORD",
    "DF_INFRA_PORT",
    "DF_INFRA_IMAGE",
    "DF_INFRA_DIRECTORY",
    "DF_INFRA_DOCKER_CONFIG",
    "DF_INFRA_STORAGE_DIR",
    "DF_SERVER_PORT",
    "DF_SERVER_IMAGE",
    "DF_SERVER_DIRECTORY",
    "DF_INFRA_DOCKER_NETWORK",
)


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_real_cli_defaults_match_expected_values(
    mock_install_util: Mock,
    default_install_kwargs: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The only test that runs the ~19 new options through real Click parsing rather than calling
    install_command() directly with a mocked ctx - so a wrong typer.Option() default/callback (e.g.
    a directory option that doesn't resolve to an absolute path the way server's own does) shows up
    here even though it's invisible to every other test in this file."""

    for env_var in _ENVVAR_BOUND_OPTIONS:
        monkeypatch.delenv(env_var, raising=False)

    result = runner.invoke(
        app,
        [
            "--admin-name",
            "Admin",
            "--admin-email",
            "admin@example.com",
            "--admin-password",
            "Sup3r$ecret!",
        ],
    )

    assert result.exit_code == 0, result.output
    assert mock_install_util.call_args == mock.call(**default_install_kwargs, explicitly_provided=set())


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_passes_allow_rootful_flag(
    mock_install_util: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_var in _ENVVAR_BOUND_OPTIONS:
        monkeypatch.delenv(env_var, raising=False)

    result = runner.invoke(
        app,
        [
            "--admin-name",
            "Admin",
            "--admin-email",
            "admin@example.com",
            "--admin-password",
            "Sup3r$ecret!",
            "--allow-rootful",
        ],
    )

    assert result.exit_code == 0, result.output
    assert mock_install_util.call_count == 1
    assert mock_install_util.call_args.kwargs["allow_rootful"] is True


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_passes_skip_service_upgrade_flag(
    mock_install_util: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_var in _ENVVAR_BOUND_OPTIONS:
        monkeypatch.delenv(env_var, raising=False)

    result = runner.invoke(
        app,
        [
            "--admin-name",
            "Admin",
            "--admin-email",
            "admin@example.com",
            "--admin-password",
            "Sup3r$ecret!",
            "--skip-service-upgrade",
        ],
    )

    assert result.exit_code == 0, result.output
    assert mock_install_util.call_args.kwargs["skip_service_upgrade"] is True
    # Tracked, so a --resume past the server configuration warns that it was ignored.
    assert "skip_service_upgrade" in mock_install_util.call_args.kwargs["explicitly_provided"]


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_translates_install_error_to_exit(
    mock_install_util: Mock,
    default_install_kwargs: dict,
) -> None:
    mock_install_util.side_effect = InstallError("boom")

    with pytest.raises(typer.Exit) as exc_info:
        install_command(ctx=dummy_ctx(), **default_install_kwargs)

    assert exc_info.value.exit_code == 1


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_forwards_force_install_flag(
    mock_install_util: Mock,
    default_install_kwargs: dict,
) -> None:
    install_command(ctx=dummy_ctx(), **{**default_install_kwargs, "force_install": True})

    assert mock_install_util.call_args.kwargs["force_install"] is True


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_forwards_template_option(
    mock_install_util: Mock,
    default_install_kwargs: dict,
) -> None:
    install_command(ctx=dummy_ctx(), **{**default_install_kwargs, "template": "custom"})

    assert mock_install_util.call_args.kwargs["template"] == "custom"


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_forwards_infra_and_server_options(
    mock_install_util: Mock,
    default_install_kwargs: dict,
) -> None:
    install_command(
        ctx=dummy_ctx(),
        **{
            **default_install_kwargs,
            "infra_port": 9000,
            "infra_image": "myrepo/infra:dev",
            "infra_local_image": True,
            "server_port": 9001,
            "server_image": "myrepo/server:dev",
            "server_local_image": True,
            "docker_network": "my-custom-net",
        },
    )

    call_kwargs = mock_install_util.call_args.kwargs
    assert call_kwargs["infra_port"] == 9000
    assert call_kwargs["infra_image"] == "myrepo/infra:dev"
    assert call_kwargs["infra_local_image"] is True
    assert call_kwargs["server_port"] == 9001
    assert call_kwargs["server_image"] == "myrepo/server:dev"
    assert call_kwargs["server_local_image"] is True
    assert call_kwargs["docker_network"] == "my-custom-net"


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_forwards_bind_addresses(
    mock_install_util: Mock,
    default_install_kwargs: dict,
) -> None:
    install_command(
        ctx=dummy_ctx(),
        **{**default_install_kwargs, "infra_bind_address": "127.0.0.1", "server_bind_address": "[::1]"},
    )

    call_kwargs = mock_install_util.call_args.kwargs
    assert call_kwargs["infra_bind_address"] == "127.0.0.1"
    assert call_kwargs["server_bind_address"] == "[::1]"


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_forwards_falkordb_and_otel_options(
    mock_install_util: Mock,
    default_install_kwargs: dict,
) -> None:
    install_command(
        ctx=dummy_ctx(),
        **{
            **default_install_kwargs,
            "falkordb_active": True,
            "falkordb_url": "my-falkordb:6379",
            "falkordb_username": "graphuser",
            "falkordb_password": "graphpass",
            "otel_local": True,
        },
    )

    call_kwargs = mock_install_util.call_args.kwargs
    assert call_kwargs["falkordb_active"] is True
    assert call_kwargs["falkordb_url"] == "my-falkordb:6379"
    assert call_kwargs["falkordb_username"] == "graphuser"
    assert call_kwargs["falkordb_password"] == "graphpass"
    assert call_kwargs["otel_local"] is True


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_forwards_skip_version_check(mock_install_util: Mock, default_install_kwargs: dict) -> None:
    install_command(ctx=dummy_ctx(), **{**default_install_kwargs, "skip_version_check": True})

    assert mock_install_util.call_args.kwargs["skip_version_check"] is True


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_validates_and_normalizes_workspace_options_through_click(
    mock_install_util: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    for env_var in (*_ENVVAR_BOUND_OPTIONS, *_WORKSPACE_ENVVARS):
        monkeypatch.delenv(env_var, raising=False)

    result = runner.invoke(
        app,
        [
            *_ADMIN_ARGS,
            "--workspace-public-url",
            "https://workspace.example.com/",
            "--workspace-mongodb-url",
            "mongodb://db:27017/?replicaSet=rs0",
            "--workspace-redis-url",
            "redis://cache:6379/0",
            "--workspace-email-from-address",
            "noreply@example.com",
            "--workspace-trusted-origins",
            "https://a.example.com/, https://b.example.com",
            "--workspace-mcp-auth-token",
            "  0123456789abcdef  ",
        ],
    )

    assert result.exit_code == 0, result.output
    kwargs = mock_install_util.call_args.kwargs
    assert kwargs["workspace_public_url"] == "https://workspace.example.com"
    assert kwargs["workspace_mongodb_url"] == "mongodb://db:27017/?replicaSet=rs0"
    assert kwargs["workspace_redis_url"] == "redis://cache:6379/0"
    assert kwargs["workspace_email_from_address"] == "noreply@example.com"
    assert kwargs["workspace_trusted_origins"] == "https://a.example.com,https://b.example.com"
    assert kwargs["workspace_mcp_auth_token"] == "0123456789abcdef"
    assert {
        "workspace_public_url",
        "workspace_mongodb_url",
        "workspace_redis_url",
        "workspace_trusted_origins",
    } <= kwargs["explicitly_provided"]


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--workspace-public-url", "workspace.example.com"),
        ("--workspace-public-url", "https://workspace.example.com/path"),
        ("--workspace-mongodb-url", "not-a-mongo-url"),
        ("--workspace-redis-url", "http://cache:6379"),
        ("--workspace-email-from-address", "not-an-email"),
        ("--workspace-trusted-origins", "ftp://a.example.com"),
        ("--workspace-mcp-auth-token", "short"),
        ("--workspace-bind-address", "not an address"),
        ("--workspace-port", "70000"),
    ],
)
@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_rejects_invalid_workspace_option_before_installing(
    mock_install_util: Mock, option: str, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for env_var in (*_ENVVAR_BOUND_OPTIONS, *_WORKSPACE_ENVVARS):
        monkeypatch.delenv(env_var, raising=False)

    result = runner.invoke(app, [*_ADMIN_ARGS, option, value])

    assert result.exit_code == 2
    assert mock_install_util.call_count == 0


@mock.patch("deepfellow.suite.install.install_util")
def test_install_command_forwards_postgres_options(
    mock_install_util: Mock,
    default_install_kwargs: dict,
) -> None:
    install_command(
        ctx=dummy_ctx(),
        **{
            **default_install_kwargs,
            "postgres_port": 5433,
            "postgres_username": "pg",
            "postgres_password": "pg-secret",
        },
    )

    kwargs = mock_install_util.call_args.kwargs
    assert (kwargs["postgres_port"], kwargs["postgres_username"], kwargs["postgres_password"]) == (
        5433,
        "pg",
        "pg-secret",
    )


def test_install_command_has_no_database_choice_or_mongodb_options() -> None:
    result = runner.invoke(app, ["--help"])

    assert "--db-backend" not in result.output
    assert "--mongodb-" not in result.output
