# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Install server typer command."""

from pathlib import Path
from typing import Annotated

import typer

from deepfellow.common.defaults import (
    DEFAULT_NIGHTSHIFT_MODE,
    DEFAULT_VECTOR_DATABASE,
    DEFAULT_VECTOR_DATABASE_TYPE,
    DF_FALKORDB_URL,
    DF_INFRA_DOCKER_NETWORK,
    DF_INFRA_URL,
    DF_POSTGRES_DB,
    DF_POSTGRES_PORT,
    DF_POSTGRES_URL,
    DF_RABBITMQ_URL,
    DF_SERVER_PORT,
    MILVUS_DATABASE,
    NightshiftModeChoice,
    VectorDBTypeChoice,
)
from deepfellow.common.echo import echo
from deepfellow.common.exceptions import InstallError, reraise_if_debug
from deepfellow.common.validation import validate_bind_address, validate_email, validate_password, validate_url
from deepfellow.server.utils.install import install as install_util
from deepfellow.server.utils.install import mergeable_field_names
from deepfellow.server.utils.options import directory_option, set_default_server_directory
from deepfellow.server.utils.templates import BUILTIN_TEMPLATES

app = typer.Typer()


_TEMPLATE_HELP = (
    "Built-in template name or path to a YAML template file.\n\n"
    f"Built-in templates: ({', '.join(sorted(BUILTIN_TEMPLATES))})"
)

# get_parameter_source() returns typer's own vendored ParameterSource enum (typer._click.core),
# not click.core's public one, so comparing by name is what actually works across typer versions
# without reaching into that private module.
_EXPLICIT_PARAMETER_SOURCE_NAMES = frozenset({"COMMANDLINE", "ENVIRONMENT"})


@app.command()
def install(
    ctx: typer.Context,
    directory: Path = directory_option(
        help=(
            "Target directory for the DeepFellow Server installation. Note: server storage "
            "(config.json, uploads) is shared globally across all installs on this machine and is "
            "not isolated per --directory."
        )
    ),
    port: int = typer.Option(
        DF_SERVER_PORT, envvar="DF_SERVER_PORT", help="Port to use to serve the DeepFellow Server from."
    ),
    bind_address: str | None = typer.Option(
        None,
        envvar="DF_SERVER_BIND_ADDRESS",
        callback=validate_bind_address,
        help='Host address to publish the Server port on, e.g. 127.0.0.1. Default: all interfaces ("").',
    ),
    image: str | None = typer.Option(
        None,
        envvar="DF_SERVER_IMAGE",
        help="DeepFellow Server docker image with a version tag. Default: the newest release compatible with this CLI.",
    ),
    local_image: bool = typer.Option(
        False, help="Use locally build DeepFellow Server docker image. Requires an explicit tag in --image."
    ),
    skip_version_check: Annotated[
        bool,
        typer.Option(
            "--skip-version-check",
            help="Install an image not verified against the CLI version (for development).",
        ),
    ] = False,
    otel_url: str | None = typer.Option(
        None,
        envvar="DF_OTEL_EXPORTER_OTLP_ENDPOINT",
        help="Open Telemetry url (DF_OTEL_EXPORTER_OTLP_ENDPOINT).",
        callback=validate_url,
    ),
    otel_local: bool = typer.Option(
        False,
        "--otel-local",
        help="Install a local debug-only OpenTelemetry collector (mutually exclusive with --otel-url).",
    ),
    otel_collector_http_url: str | None = typer.Option(
        None,
        envvar="DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT",
        help=(
            "OTLP/HTTP url of the external OpenTelemetry collector (DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT). "
            "The server forwards telemetry of other applications there. Not used with --otel-local."
        ),
        callback=validate_url,
    ),
    infra_url: str = typer.Option(
        DF_INFRA_URL, help="Deepfellow Infra url. Can be docker service url inside network or outside."
    ),
    infra_api_key: str = typer.Option(None, help="Deepfellow Infra api key"),
    docker_network: str = typer.Option(
        DF_INFRA_DOCKER_NETWORK, help="The Docker network name for container communication"
    ),
    postgres_url: str = typer.Option(
        DF_POSTGRES_URL, help="host:port of an external PostgreSQL. Default: a local one is installed."
    ),
    postgres_port: int = typer.Option(DF_POSTGRES_PORT, help="Host port to publish the local PostgreSQL on."),
    postgres_database_name: str = typer.Option(DF_POSTGRES_DB, help="The name of the PostgreSQL database to use"),
    postgres_username: str = typer.Option("", help="Username for PostgreSQL authentication"),
    postgres_password: str = typer.Option("", help="Password for PostgreSQL authentication"),
    vectordb_active: bool = typer.Option(
        bool(DEFAULT_VECTOR_DATABASE["provider"]["active"]), help="Enable to use a vector database instance"
    ),
    vectordb_type: VectorDBTypeChoice = typer.Option(DEFAULT_VECTOR_DATABASE_TYPE, help="Type of Vector DB"),
    vectordb_url: str = typer.Option(
        DEFAULT_VECTOR_DATABASE["provider"]["url"], help="The connection URL for the remote Vector DB provider"
    ),
    vectordb_database_name: str = typer.Option(
        MILVUS_DATABASE["provider"]["db"], help="The collection or database name in the Vector DB"
    ),
    vectordb_username: str = typer.Option("", help="Username for Vector DB authentication"),
    vectordb_password: str = typer.Option("", help="Password for Vector DB authentication"),
    embedding_model: str = typer.Option(
        DEFAULT_VECTOR_DATABASE["embedding"]["model"], help="The model name used for generating vector embeddings"
    ),
    embedding_size: str = typer.Option(
        DEFAULT_VECTOR_DATABASE["embedding"]["size"], help="The dimensionality/size of the embedding vectors"
    ),
    embedding_sparse: bool = typer.Option(
        False, "--embedding-sparse", help="Use sparse embeddings (deepfellow-bge-m3, size 1024)."
    ),
    falkordb_active: bool = typer.Option(False, help="Enable the Knowledge Graph (FalkorDB) instance."),
    falkordb_url: str = typer.Option(DF_FALKORDB_URL, help="The host:port for the FalkorDB instance"),
    falkordb_username: str = typer.Option("", help="Username for FalkorDB authentication"),
    falkordb_password: str = typer.Option("", help="Password for FalkorDB authentication"),
    nightshift_mode: NightshiftModeChoice = typer.Option(
        DEFAULT_NIGHTSHIFT_MODE, help="Nightshift worker operating mode."
    ),
    nightshift_start: str = typer.Option(
        "", help="Hour Nightshift worker should start (HH:MM, host timezone). Only used with shift mode."
    ),
    nightshift_stop: str = typer.Option(
        "", help="Hour Nightshift worker should stop (HH:MM, host timezone). Only used with shift mode."
    ),
    rabbitmq_url: str = typer.Option(DF_RABBITMQ_URL, help="The host:port for the RabbitMQ instance"),
    rabbitmq_username: str = typer.Option("", help="Username for RabbitMQ authentication"),
    rabbitmq_password: str = typer.Option("", help="Password for RabbitMQ authentication"),
    force_install: bool = typer.Option(False, help="Force a reinstall over an already-existing server directory."),
    dev: bool = typer.Option(False, "--dev", help="Publish internal service ports on 127.0.0.1 for development."),
    template: str | None = typer.Option(None, help=_TEMPLATE_HELP),
    admin_name: str | None = typer.Option(
        None, "--admin-name", envvar="DF_SERVER_ADMIN_NAME", help="Admin user's name."
    ),
    admin_email: str | None = typer.Option(
        None,
        "--admin-email",
        envvar="DF_SERVER_ADMIN_EMAIL",
        callback=validate_email,
        help="Admin user's email.",
    ),
    admin_password: str | None = typer.Option(
        None,
        "--admin-password",
        envvar="DF_SERVER_ADMIN_PASSWORD",
        callback=validate_password,
        help="Admin user's password.",
    ),
    skip_service_upgrade: bool = typer.Option(
        False,
        "--skip-service-upgrade",
        help=(
            "On a reinstall: keep the images the bundled services (Qdrant, Milvus, FalkorDB, RabbitMQ) run now. "
            "Without it, those that hold data are upgraded to the versions this CLI bundles, backed up first, before "
            "compose.yaml is rewritten. An unfinished upgrade can't be skipped."
        ),
    ),
) -> None:
    """Install DeepFellow Server with docker."""
    # merged[key] != own_default can't tell an explicitly-passed flag from an unpassed one when the
    # two happen to be equal (e.g. an explicit `--port 8000` where 8000 is also port's own default) -
    # ctx.get_parameter_source() is the only way to know for sure, so it's computed here, once, from
    # the live Click invocation, and handed to install_util() instead of being re-derived from values.
    explicitly_provided = {
        key
        for key in mergeable_field_names() | {"nightshift_mode"}
        if (source := ctx.get_parameter_source(key)) is not None and source.name in _EXPLICIT_PARAMETER_SOURCE_NAMES
    }
    try:
        install_util(
            directory=directory,
            port=port,
            image=image,
            local_image=local_image,
            skip_version_check=skip_version_check,
            otel_url=otel_url,
            otel_local=otel_local,
            otel_collector_http_url=otel_collector_http_url,
            infra_url=infra_url,
            infra_api_key=infra_api_key,
            docker_network=docker_network,
            vectordb_active=vectordb_active,
            vectordb_type=vectordb_type,
            vectordb_url=vectordb_url,
            vectordb_database_name=vectordb_database_name,
            vectordb_username=vectordb_username,
            vectordb_password=vectordb_password,
            embedding_model=embedding_model,
            embedding_size=embedding_size,
            embedding_sparse=embedding_sparse,
            falkordb_active=falkordb_active,
            falkordb_url=falkordb_url,
            falkordb_username=falkordb_username,
            falkordb_password=falkordb_password,
            nightshift_mode=NightshiftModeChoice(nightshift_mode).value,
            nightshift_start=nightshift_start,
            nightshift_stop=nightshift_stop,
            rabbitmq_url=rabbitmq_url,
            rabbitmq_username=rabbitmq_username,
            rabbitmq_password=rabbitmq_password,
            force_install=force_install,
            dev=dev,
            template=template,
            explicitly_provided=explicitly_provided,
            admin_name=admin_name,
            admin_email=admin_email,
            admin_password=admin_password,
            bind_address=bind_address,
            postgres_url=postgres_url,
            postgres_port=postgres_port,
            postgres_database_name=postgres_database_name,
            postgres_username=postgres_username,
            postgres_password=postgres_password,
            skip_service_upgrade=skip_service_upgrade,
        )
        set_default_server_directory(directory, force=False)
    except (InstallError, OSError) as exc:
        echo.error(str(exc))
        reraise_if_debug(exc)
