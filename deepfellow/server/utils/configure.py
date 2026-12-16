# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Configure methods."""

import json
import shlex
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer

from deepfellow.common.config import dict_to_env
from deepfellow.common.defaults import (
    ALLOWED_VECTOR_DB_TYPES,
    DEFAULT_NIGHTSHIFT_MODE,
    DEFAULT_OTEL_HTTP_URL,
    DEFAULT_OTEL_URL,
    DEFAULT_VECTOR_DATABASE,
    DEFAULT_VECTOR_DATABASE_TYPE,
    DF_FALKORDB_PORT,
    DF_FALKORDB_URL,
    DF_GRAPH_EMBEDDING_DIM,
    DF_GRAPH_EMBEDDING_MODEL,
    DF_GRAPH_LLM_MODEL,
    DF_GRAPH_ONTOLOGY_DISCOVERY_LLM_MODEL,
    DF_INFRA_URL,
    DF_POSTGRES_DB,
    DF_POSTGRES_PORT,
    DF_POSTGRES_URL,
    DF_RABBITMQ_PORT,
    DF_RABBITMQ_URL,
    DF_SERVER_SNAPSHOT_DIRECTORY,
    DOCKER_COMPOSE_FALKORDB,
    DOCKER_COMPOSE_OTEL_COLLECTOR,
    DOCKER_COMPOSE_RABBITMQ,
    MILVUS_DATABASE,
    OTEL_COLLECTOR_CONFIG,
    OTEL_COLLECTOR_CONFIG_DEBUG_ONLY,
    POSTGRES_PLACEHOLDER_PASSWORDS,
    POSTGRES_ROLLBACK_ENV,
    POSTGRES_WRITTEN_MARKER,
    QDRANT_DATABASE,
    SPARSE_EMBEDDING_MODEL,
    SPARSE_EMBEDDING_SIZE,
    VECTOR_DATABASES,
    NightshiftModeChoice,
)
from deepfellow.common.docker import (
    DockerError,
    load_compose_file,
    remove_volume,
    resolve_compose_volume_name,
    volume_exists,
)
from deepfellow.common.echo import echo
from deepfellow.common.exceptions import reraise_if_debug
from deepfellow.common.generate import generate_password
from deepfellow.common.validation import (
    validate_connection_string,
    validate_distinct_hours,
    validate_hhmm,
    validate_rabbitmq_credential,
    validate_truthy,
    validate_url,
    validate_username,
)
from deepfellow.server.utils.systemd import assert_systemd_available, ensure_linger_enabled, is_systemd_available


def should_use_vector_db(
    vectordb_active: int,
) -> bool:
    """Check if server should configure vector database."""
    # If from the CLI args we've got disable vector DB and this choice is not the default one,
    # we just display the warning and set the vector DB as inactive.
    default_vectordb_active = DEFAULT_VECTOR_DATABASE["provider"]["active"]
    if not vectordb_active and vectordb_active != default_vectordb_active:
        echo.warning("You've chosen to not use vector database.")
        return False

    # If we are in interactive mode, user will answer the question if the vector DB is wanted.
    # In non-interactive mode the default answer will be taken (default_vectordb_active)
    if not echo.confirm(
        "Do you want to use a vector database with DeepFellow?", default=bool(default_vectordb_active), ignore_yes=True
    ):
        echo.warning("You've chosen to not use vector database.")
        return False

    return True


def is_custom_vectordb(
    vectordb_type: str,
    vectordb_url: str,
    vectordb_database_name: str,
) -> bool:
    """Check if user wants to connect an existing vector database instead of a local one.

    By default DeepFellow installs a local vector database. The user has to explicitly
    opt in to connecting an existing/external instance.
    """
    any_milvus_arg_provided = (
        vectordb_url != MILVUS_DATABASE["provider"]["url"]
        or vectordb_database_name != MILVUS_DATABASE["provider"]["db"]
    )

    if (vectordb_type == "qdrant" and (vectordb_url != QDRANT_DATABASE["provider"]["url"])) or (
        vectordb_type == "milvus" and any_milvus_arg_provided
    ):
        return True

    return not echo.confirm("Install a local vector database for DeepFellow Server?", default=True, ignore_yes=True)


def configure_milvus_specific_fields(
    original_provider: dict[str, str],
    vectordb_database_name: str,
    vectordb_username: str | None,
    vectordb_password: str | None,
    *,
    force_provided_database_name: bool = False,
) -> dict[str, str]:
    """Configure fields specific for milvus.

    An explicitly-provided ``vectordb_username``/``vectordb_password`` must win over a stale
    value already present in ``original_provider`` (loaded from an existing ``.env`` on
    reconfigure). ``echo.prompt_until_valid`` detects "explicitly provided on the CLI" by
    comparing ``from_args`` against ``original_default``, so ``from_args`` must stay the raw,
    unmutated CLI value - generating a fallback into the same variable before this comparison
    (as a previous version did) makes it always differ from ``original_default`` and defeats
    the detection, so the ``.env`` value would never be used even when nothing was passed on
    the CLI.

    Args:
        original_provider: The prior install's vector DB provider settings, if any.
        vectordb_database_name: Requested Milvus database name.
        vectordb_username: Requested Milvus username.
        vectordb_password: Requested Milvus password.
        force_provided_database_name: Treat vectordb_database_name as explicitly provided even
            if it equals its own original_default - needed when it was merged in from a
            --template config value equal to that default. See
            deepfellow.common.echo.get_return_value. Username/password have no --template config
            key of their own, so they need no equivalent flag.
    """
    default_username = original_provider.get("user") or generate_password(8)
    default_password = original_provider.get("password") or generate_password(12)

    return {
        "db": echo.prompt_until_valid(
            "Provide Milvus provider database name",
            validate_truthy,
            from_args=vectordb_database_name,
            original_default=MILVUS_DATABASE["provider"]["db"],
            default=original_provider.get("db", vectordb_database_name),
            force_provided=force_provided_database_name,
        ),
        "user": echo.prompt_until_valid(
            "Provide Milvus provider user",
            validate_truthy,
            from_args=vectordb_username,
            original_default="",
            default=default_username,
        ),
        "password": echo.prompt_until_valid(
            "Provide Milvus provider password",
            validate_truthy,
            from_args=vectordb_password,
            original_default="",
            default=default_password,
            password=True,
        ),
    }


def _choose_embedding_type(
    original_env: dict[str, Any],
    embedding_model: str,
    embedding_sparse: bool,
) -> str:
    """Ask user to choose embedding type, or return 'sparse' when flag is set."""
    if embedding_sparse:
        return "sparse"
    original_embedding = original_env.get("df_vector_database", {}).get("embedding", {})
    existing_model = original_embedding.get("model", embedding_model)
    default_type = "sparse" if existing_model == SPARSE_EMBEDDING_MODEL else "dense"
    return echo.choice("Choose embedding type", choices=["dense", "sparse"], default=default_type)


def _build_embedding_config(
    embedding_type: str,
    infra_url: str,
    original_env: dict[str, Any],
    embedding_model: str,
    embedding_size: str,
    *,
    force_provided_model: bool = False,
    force_provided_size: bool = False,
) -> dict[str, str | int]:
    """Build embedding config dict, prompting for model/size when dense.

    Args:
        embedding_type: "dense" or "sparse", as chosen by _choose_embedding_type.
        infra_url: DeepFellow Infra URL, used as the embedding endpoint.
        original_env: The prior install's .env content, if any.
        embedding_model: Requested embedding model (dense only).
        embedding_size: Requested embedding size (dense only).
        force_provided_model: Treat embedding_model as explicitly provided even if it equals its
            own original_default - needed when it was merged in from a --template config value
            equal to that default. See deepfellow.common.echo.get_return_value.
        force_provided_size: Same as force_provided_model, for embedding_size.
    """
    if embedding_type == "sparse":
        echo.info(f"Using {SPARSE_EMBEDDING_MODEL} for sparse embeddings")
        return {
            "active": 1,
            "endpoint": infra_url,
            "model": SPARSE_EMBEDDING_MODEL,
            "size": SPARSE_EMBEDDING_SIZE,
        }
    original_embedding = original_env.get("df_vector_database", {}).get("embedding", {})
    existing_model = original_embedding.get("model", embedding_model)
    return {
        "active": 1,
        "endpoint": infra_url,
        "model": echo.prompt(
            "Provide the model for embedding",
            from_args=embedding_model,
            original_default=DEFAULT_VECTOR_DATABASE["embedding"]["model"],
            default=existing_model,
            force_provided=force_provided_model,
        ),
        "size": echo.prompt(
            "Provide the embedding size",
            from_args=embedding_size,
            original_default=DEFAULT_VECTOR_DATABASE["embedding"]["size"],
            default=original_embedding.get("size", embedding_size),
            force_provided=force_provided_size,
        ),
    }


def configure_embedding(
    infra_url: str,
    original_env: dict[str, Any],
    embedding_model: str,
    embedding_size: str,
    embedding_sparse: bool = False,
    *,
    force_provided_model: bool = False,
    force_provided_size: bool = False,
) -> dict[str, str | int]:
    """Configure embedding fields."""
    embedding_type = _choose_embedding_type(original_env, embedding_model, embedding_sparse)
    return _build_embedding_config(
        embedding_type,
        infra_url,
        original_env,
        embedding_model,
        embedding_size,
        force_provided_model=force_provided_model,
        force_provided_size=force_provided_size,
    )


def configure_vector_db(
    infra_url: str,
    original_env_content: dict[str, Any],
    vectordb_active: int,
    vectordb_type: str,
    vectordb_url: str,
    vectordb_database_name: str,
    vectordb_username: str,
    vectordb_password: str,
    embedding_model: str,
    embedding_size: str,
    embedding_sparse: bool,
    default_vectordb_type: str,
    *,
    force_provided_type: bool = False,
    force_provided_url: bool = False,
    force_provided_database_name: bool = False,
    force_provided_model: bool = False,
    force_provided_size: bool = False,
) -> tuple[bool, dict[str, str]]:
    """Collect info about vector db.

    Args:
        infra_url: DeepFellow Infra URL, used as the embedding endpoint.
        original_env_content: The prior install's .env content, if any.
        vectordb_active: Whether a vector database should be configured.
        vectordb_type: Requested vector database type.
        vectordb_url: Requested vector database connection URL.
        vectordb_database_name: Requested vector database database/collection name.
        vectordb_username: Requested vector database username.
        vectordb_password: Requested vector database password.
        embedding_model: Requested embedding model.
        embedding_size: Requested embedding size.
        embedding_sparse: Whether to use sparse embeddings.
        default_vectordb_type: The type to show as the choice prompt's default (usually the prior
            install's type, falling back to vectordb_type's own CLI value).
        force_provided_type: Treat vectordb_type as explicitly provided even if it equals its own
            original_default - needed when it was merged in from a --template config value equal
            to that default. See deepfellow.common.echo.get_return_value.
        force_provided_url: Same as force_provided_type, for vectordb_url.
        force_provided_database_name: Same as force_provided_type, for vectordb_database_name.
        force_provided_model: Same as force_provided_type, for embedding_model.
        force_provided_size: Same as force_provided_type, for embedding_size. vectordb_username/
            vectordb_password have no --template config key of their own, so they need no
            equivalent flag.
    """
    if not should_use_vector_db(vectordb_active):
        return False, dict_to_env(
            {"provider": {"active": 0}, "embedding": {"active": 0}}, parent_key="DF_VECTOR_DATABASE"
        )

    original_env = original_env_content or {}

    # Ask embedding type before VDB type selection; model/size asked later (after VDB URL/credentials)
    embedding_type = _choose_embedding_type(original_env, embedding_model, embedding_sparse)

    # vectordb_type might be provided by the user or be default (VECTOR_DATABASE["provider"]["type"])
    # Ask user to choose type only if default value is provided.
    vectordb_type = echo.choice(
        "Choose the type of the vector database",
        from_args=vectordb_type,
        original_default=DEFAULT_VECTOR_DATABASE_TYPE,
        choices=ALLOWED_VECTOR_DB_TYPES,
        default=default_vectordb_type,
        force_provided=force_provided_type,
    )

    # Change default url if user changed the type of vector db
    if vectordb_type != DEFAULT_VECTOR_DATABASE_TYPE and vectordb_url == DEFAULT_VECTOR_DATABASE["provider"]["url"]:
        vectordb_url = VECTOR_DATABASES[vectordb_type]["provider"]["url"]

    # We do not ask detailed questions if we need to serve our version of vector DB
    if not is_custom_vectordb(
        vectordb_type,
        vectordb_url,
        vectordb_database_name,
    ):
        echo.info(f"DeepFellow will manage a {vectordb_type.capitalize()} instance.")
        if vectordb_type == "qdrant":
            echo.warning(
                "Qdrant keeps its index in RAM and can stop responding once the data grows past ~5 GB. "
                "It is not suited for large data volumes - choose Milvus (--vectordb-type milvus) for those."
            )
        vector_database = deepcopy(VECTOR_DATABASES[vectordb_type])
        vector_database["embedding"] = _build_embedding_config(
            embedding_type,
            infra_url,
            original_env,
            embedding_model,
            embedding_size,
            force_provided_model=force_provided_model,
            force_provided_size=force_provided_size,
        )
        # generate random login and password if not provided
        if not vectordb_username:
            vector_database["provider"]["user"] = vectordb_username = str(
                original_env.get("df_vector_database", {}).get("provider", {}).get("user") or generate_password(8)
            )
        if not vectordb_password:
            vector_database["provider"]["password"] = vectordb_password = original_env.get(
                "df_vector_database", {}
            ).get("provider", {}).get("password") or generate_password(12)

        return False, dict_to_env(vector_database, parent_key="DF_VECTOR_DATABASE")

    # Ask user the detailed questions, handling if setting is provided via args is solved in prompt
    original_provider = original_env.get("df_vector_database", {}).get("provider", {})

    provider = {
        "active": 1,
        "type": vectordb_type,
        "url": echo.prompt_until_valid(
            f"Provide {vectordb_type.capitalize()} instance URL",
            validate_url,
            default=original_provider.get("url", vectordb_url),
            from_args=vectordb_url,
            original_default=VECTOR_DATABASES[vectordb_type]["provider"]["url"],
            force_provided=force_provided_url,
        ),
    }

    if vectordb_type == "milvus":
        provider |= configure_milvus_specific_fields(
            original_provider,
            vectordb_database_name,
            vectordb_username,
            vectordb_password,
            force_provided_database_name=force_provided_database_name,
        )

    # Ask model/size after URL and credentials
    embedding = _build_embedding_config(
        embedding_type,
        infra_url,
        original_env,
        embedding_model,
        embedding_size,
        force_provided_model=force_provided_model,
        force_provided_size=force_provided_size,
    )

    return True, dict_to_env({"provider": provider, "embedding": embedding}, parent_key="DF_VECTOR_DATABASE")


def configure_infra(
    infra_api_key: str | None,
    infra_url: str,
    original_env: dict[str, Any] | None = None,
    *,
    force_provided_url: bool = False,
    force_provided_api_key: bool = False,
) -> dict[str, Any]:
    """Configure single infra.

    Args:
        infra_api_key: Requested DeepFellow Infra API key.
        infra_url: Requested DeepFellow Infra URL.
        original_env: The prior install's .env content, if any.
        force_provided_url: Treat infra_url as explicitly provided even if it equals its own
            original_default - needed when infra_url was merged in from a --template config
            value equal to that default, which would otherwise be indistinguishable from
            "nothing was provided" and prompt anyway. See deepfellow.common.echo.get_return_value.
        force_provided_api_key: Same as force_provided_url, for infra_api_key.

    Raises:
        typer.BadParameter: If the resolved URL fails ``validate_url``, or the resolved API key
            is empty (in non-interactive mode; interactively, ``echo.prompt_until_valid`` retries
            instead).
    """
    infra = {}
    original_env = original_env or {}

    infra["DF_INFRA__URL"] = echo.prompt_until_valid(
        "Provide DeepFellow Infra URL",
        validate_url,
        error_message="Invalid DeepFellow Infra URL. Please try again.",
        from_args=infra_url,
        original_default=DF_INFRA_URL,
        default=(original_env or {}).get("df_infra", {}).get("url", infra_url),
        force_provided=force_provided_url,
    )

    infra["DF_INFRA__API_KEY"] = echo.prompt_until_valid(
        "Provide Deepfellow Infra API KEY",
        validation=validate_truthy,
        from_args=infra_api_key,
        original_default=None,
        default=original_env.get("df_infra", {}).get("api_key") or "",
        password=True,
        force_provided=force_provided_api_key,
    )
    return infra


@dataclass
class DatabaseConfig:
    """The install's PostgreSQL, as resolved by `server install`."""

    envs: dict[str, str]
    """`DF_DB_BACKEND=postgres` and the `DF_POSTGRES_*` envs."""
    local: bool
    """Whether PostgreSQL runs as the local `postgres` service of the install."""


def kept_volume_credentials_file(volume_name: str, keep_dir: Path | None = None) -> Path:
    """Return where `server uninstall` keeps the credentials of a data volume a migration or rollback left behind.

    Args:
        volume_name: The Docker volume's name.
        keep_dir: Directory of the kept credentials; by default the snapshot directory, which uninstalling keeps.
    """
    return (keep_dir or DF_SERVER_SNAPSHOT_DIRECTORY) / f"{volume_name}.env"


def _postgres_volume_kept_by_rollback(directory: Path, volume_name: str) -> bool:
    """Whether the `postgres` volume may hold writes a rollback left behind, rather than a plain earlier install.

    Seen in the install directory (the rollback's `postgres-written` marker or kept settings), or, once
    `server uninstall` deleted it, in the volume's credentials it saved (`kept_volume_credentials_file()`).
    """
    return (
        (directory / POSTGRES_WRITTEN_MARKER).is_file()
        or (directory / POSTGRES_ROLLBACK_ENV).is_file()
        or kept_volume_credentials_file(volume_name).is_file()
    )


def _resolve_postgres_volume_conflict(directory: Path) -> None:
    """Let the user choose how to handle a stale PostgreSQL volume before generating new credentials.

    The postgres image applies POSTGRES_USER/POSTGRES_PASSWORD only when it initializes an empty data
    directory - a `postgres` volume left by an earlier install (`server uninstall` keeps volumes) would
    reject the newly generated credentials. --yes removes it - unless it was kept by a rollback: it may
    then hold the only copy of what was written to PostgreSQL before it, so --yes doesn't answer and an
    unattended run aborts.
    """
    volume_name = resolve_compose_volume_name(directory, "postgres")
    if volume_name is None or not volume_exists(volume_name):
        return

    kept_by_rollback = _postgres_volume_kept_by_rollback(directory, volume_name)
    echo.warning(
        f"A PostgreSQL data volume ('{volume_name}') from a previous install already exists, but no "
        "matching credentials were found in .env. Generating new credentials without removing "
        "this volume is guaranteed to cause a PostgreSQL authentication failure at startup."
    )
    if kept_by_rollback:
        echo.warning(
            f"'{volume_name}' was kept after a rollback to MongoDB and may hold the only copy of what was written "
            f"to PostgreSQL before it (its credentials: {kept_volume_credentials_file(volume_name).as_posix()})."
        )
    if not echo.confirm(
        f"Remove the existing volume '{volume_name}' now so new credentials will work?",
        default=False,
        ignore_yes=kept_by_rollback,
    ):
        echo.error(f"Aborted. Restore the original .env, or remove '{volume_name}' yourself, then try again.")
        raise typer.Exit(1)

    try:
        remove_volume(volume_name)
    except DockerError as exc:
        echo.error(f"Failed to remove stale PostgreSQL volume '{volume_name}': {exc}")
        reraise_if_debug(exc)


def _refuse_credentials_change(
    directory: Path,
    existing_user: str,
    existing_password: str,
    user: str,
    password: str,
    existing_db: str = "",
    db: str = "",
) -> None:
    """Refuse new credentials or database name for a local PostgreSQL whose volume was initialized with others.

    The postgres image applies POSTGRES_USER/POSTGRES_PASSWORD/POSTGRES_DB only to an empty data
    directory, so new credentials would fail to authenticate and a new database wouldn't exist - and
    once written, they'd replace the only record of what the volume holds (e.g. in `postgres-rollback.env`).

    Raises:
        typer.BadParameter: If the volume exists and `user`, `password` or `db` differs from the existing one.
    """
    changed = (
        (password and password != existing_password)
        or (user and existing_user and user != existing_user)
        or (db and existing_db and db != existing_db)
    )
    if not changed:
        return
    volume_name = resolve_compose_volume_name(directory, "postgres")
    if volume_name is None or not volume_exists(volume_name):
        return
    raise typer.BadParameter(
        f"The PostgreSQL data volume '{volume_name}' was created with other settings than the given "
        "--postgres-username/--postgres-password/--postgres-database-name. Omit them to reuse the existing ones, "
        f"or remove the volume (`docker volume rm {volume_name}`) if its data is no longer needed."
    )


def _validate_postgres_password(value: str) -> str:
    """Reject a password DeepFellow Server refuses to start with.

    Raises:
        typer.BadParameter: If `value` is empty or a known placeholder.
    """
    if value in POSTGRES_PLACEHOLDER_PASSWORDS:
        raise typer.BadParameter("PostgreSQL password is empty or a placeholder DeepFellow Server refuses.")
    return value


def configure_postgres(
    directory: Path,
    custom: bool,
    postgres_user: str,
    postgres_password: str,
    postgres_url: str = DF_POSTGRES_URL,
    postgres_db: str = DF_POSTGRES_DB,
    original_env: dict[str, Any] | None = None,
    postgres_port: int = DF_POSTGRES_PORT,
) -> dict[str, str]:
    """Collect the `DF_POSTGRES_*` settings of a local or an external PostgreSQL.

    A local PostgreSQL keeps the credentials of a previous install and generates the missing ones
    (never a placeholder password); before generating a password it checks for a stale `postgres`
    volume that would reject it. An external one prompts for whatever wasn't given.

    Args:
        directory: The server install directory.
        custom: Whether an external PostgreSQL is used instead of a local `postgres` service.
        postgres_user: Requested username, empty to reuse, generate or prompt for one.
        postgres_password: Requested password, empty to reuse, generate or prompt for one.
        postgres_url: Requested `host:port`.
        postgres_db: Requested database name.
        original_env: The prior install's `.env` content, if any.
        postgres_port: Host port to publish a local PostgreSQL on.

    Returns:
        The `DF_POSTGRES_*` envs.

    Raises:
        typer.BadParameter: If a given password is a placeholder the server refuses, or the given
            credentials differ from those an existing local `postgres` volume was created with.
        typer.Exit: If a stale `postgres` volume is found and the operator doesn't remove it.
    """
    original_env = original_env or {}
    if postgres_password:
        _validate_postgres_password(postgres_password)

    if custom:
        return {
            "DF_POSTGRES_URL": echo.prompt_until_valid(
                "Provide host:port for PostgreSQL e.g. 192.168.1.5:5432",
                validate_connection_string,
                from_args=postgres_url,
                original_default=DF_POSTGRES_URL,
                default=original_env.get("df_postgres_url"),
            ),
            "DF_POSTGRES_USER": echo.prompt_until_valid(
                "Provide username for PostgreSQL",
                validate_truthy,
                from_args=postgres_user,
                original_default="",
                default=original_env.get("df_postgres_user"),
            ),
            "DF_POSTGRES_PASSWORD": echo.prompt_until_valid(
                "Provide password for PostgreSQL",
                _validate_postgres_password,
                from_args=postgres_password,
                original_default="",
                default=original_env.get("df_postgres_password"),
                password=True,
            ),
            "DF_POSTGRES_DB": echo.prompt_until_valid(
                "Provide database name for PostgreSQL",
                validate_truthy,
                from_args=postgres_db,
                original_default=DF_POSTGRES_DB,
                default=original_env.get("df_postgres_db"),
            ),
        }

    existing_password = str(original_env.get("df_postgres_password") or "")
    if existing_password in POSTGRES_PLACEHOLDER_PASSWORDS:
        existing_password = ""
    existing_user = str(original_env.get("df_postgres_user") or "")
    existing_db = str(original_env.get("df_postgres_db") or "")
    # The default stands for "not given": a database name kept from before wins over it.
    requested_db = postgres_db if postgres_db != DF_POSTGRES_DB else ""
    if not existing_password:
        # Also with a given password: a volume of unknown credentials rejects it just the same.
        _resolve_postgres_volume_conflict(directory)
    else:
        _refuse_credentials_change(
            directory, existing_user, existing_password, postgres_user, postgres_password, existing_db, requested_db
        )

    echo.info("A default PostgreSQL setup is created.")
    return {
        "DF_POSTGRES_URL": DF_POSTGRES_URL,
        # Lowercase: an unquoted role name in psql is folded to lowercase.
        "DF_POSTGRES_USER": postgres_user or existing_user or f"df{generate_password(8).lower()}",
        "DF_POSTGRES_PASSWORD": postgres_password or existing_password or generate_password(24),
        "DF_POSTGRES_DB": requested_db or existing_db or DF_POSTGRES_DB,
        "DF_POSTGRES_PORT": str(postgres_port),
    }


@dataclass
class OtelConfig:
    envs: dict[str, Any]
    docker_compose: dict[str, Any]
    collector_config: dict[str, Any] | None = None
    """The actual `otel-collector-config.yaml` content to write, if a local collector was chosen -
    `None` otherwise (a remote `otel_url` needs no local config file). Written by `apply()`, not
    here, so resolving config has no filesystem side effect a self-healing repair (which skips a
    config already resolved earlier) could otherwise silently lose."""


def ask_otel_collector_http_url(original_env: dict[str, Any]) -> str | None:
    """Ask for the OTLP/HTTP URL of an external Open Telemetry collector.

    The DeepFellow Server forwards telemetry of other applications (e.g. DeepFellow Workspace) there.
    The question is optional: declining it leaves the server on its default `http://otel-collector:4318`, which
    only exists with a local collector, so its `/otel/*` proxy returns 502.

    Args:
        original_env: The prior install's .env content, if any.

    Returns:
        The OTLP/HTTP URL, or `None` if the user declined.
    """
    previous = original_env.get("df_otel_exporter_otlp_http_endpoint")
    # The local collector's URL is no default for an external one.
    previous = str(previous) if previous and previous != DEFAULT_OTEL_HTTP_URL else None
    if not echo.confirm(
        "Do you want DeepFellow Server to forward telemetry of other applications (e.g. DeepFellow Workspace) "
        "to your Open Telemetry server over OTLP/HTTP?",
        default=previous is not None,
        ignore_yes=True,
    ):
        return None
    return str(
        echo.prompt_until_valid(
            "Provide the OTLP/HTTP url of your Open Telemetry server", validation=validate_url, default=previous
        )
    )


def _otel_collector_http_envs(
    local_collector: bool, otel_collector_http_url: str | None, original_env: dict[str, Any]
) -> dict[str, str]:
    """Resolve `DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT`: the local collector's own url, or the external one's if any."""
    if local_collector:
        if otel_collector_http_url:
            echo.warning("--otel-collector-http-url is ignored: the local collector is used.")
        return {"DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT": DEFAULT_OTEL_HTTP_URL}
    if otel_collector_http_url := otel_collector_http_url or ask_otel_collector_http_url(original_env):
        return {"DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT": otel_collector_http_url}
    return {}


def configure_otel(
    directory: Path,
    otel_url: str | None,
    original_env: dict[str, Any] | None,
    otel_local: bool = False,
    otel_collector_http_url: str | None = None,
) -> OtelConfig:
    """Configure Open Telemetry.

    When ``otel_local`` is set, configure a local debug-only collector without any prompts: add
    the otel-collector service to compose and resolve the debug-only collector config (written by
    `apply()`, not here). The resolved config matches the interactive "run locally" + "no
    Elasticsearch" path, but the prompts are skipped. Mutual exclusion with ``otel_url`` is
    enforced by the caller (``install()``); when ``otel_local`` is set, ``otel_url`` is ignored.

    ``DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT`` tells the server where to forward telemetry of other
    applications. A local collector always gets its own OTLP/HTTP URL. An external one gets
    ``otel_collector_http_url`` or, if not given, the answer to an optional question.

    Raises:
        typer.BadParameter: If ``otel_url`` or ``otel_collector_http_url`` is given directly (not via
            the interactive prompt, which validates it itself) and is not a valid URL.
    """
    original_env = original_env or {}
    docker_compose = {}
    envs = {}
    collector_config: dict[str, Any] | None = None

    if otel_url:
        validate_url(otel_url)
    if otel_collector_http_url:
        validate_url(otel_collector_http_url)

    config_file: Path = directory / "otel-collector-config.yaml"

    if otel_local:
        return OtelConfig(
            envs={
                "DF_OTEL_EXPORTER_OTLP_ENDPOINT": DEFAULT_OTEL_URL,
                "DF_OTEL_TRACING_ENABLED": "true",
                **_otel_collector_http_envs(True, otel_collector_http_url, original_env),
            },
            docker_compose=DOCKER_COMPOSE_OTEL_COLLECTOR,
            collector_config=deepcopy(OTEL_COLLECTOR_CONFIG_DEBUG_ONLY),
        )

    existing_otel_config: dict[str, Any] = load_compose_file(config_file)
    prev_endpoint: str = existing_otel_config.get("exporters", {}).get("elasticsearch", {}).get("endpoint")
    prev_username: str = (
        existing_otel_config.get("extensions", {}).get("basicauth", {}).get("client_auth", {}).get("username")
    )
    prev_password: str = (
        existing_otel_config.get("extensions", {}).get("basicauth", {}).get("client_auth", {}).get("password")
    )

    if not otel_url:
        echo.info("DeepFellow Server might use an Open Telemetry.")
        if echo.confirm("Do you have an Open Telemetry server ready?", ignore_yes=True):
            otel_url = echo.prompt_until_valid(
                "Provide OTL url",
                default=original_env.get("df_otel_exporter_otlp_endpoint", DEFAULT_OTEL_URL),
                validation=validate_url,
            )
        elif echo.confirm(
            "Do you want to run Open Telemetry from this machine?",
            default=config_file.exists(),
            ignore_yes=True,
        ):
            docker_compose = DOCKER_COMPOSE_OTEL_COLLECTOR
            otel_url = DEFAULT_OTEL_URL
            echo.info("Let's configure Open Telemetry")
            if echo.confirm("Do you want to export to Elasticsearch?", default=False, ignore_yes=True):
                otel_config: dict[str, Any] = deepcopy(OTEL_COLLECTOR_CONFIG)
                otel_config["exporters"]["elasticsearch"]["endpoint"] = echo.prompt_until_valid(
                    "Provide your Elasticsearch endpoint", validation=validate_url, default=prev_endpoint
                )
                otel_config["extensions"]["basicauth"]["client_auth"]["username"] = echo.prompt_until_valid(
                    "Provide username", validation=validate_username, default=prev_username
                )
                otel_config["extensions"]["basicauth"]["client_auth"]["password"] = echo.prompt_until_valid(
                    "Provide password", validation=validate_truthy, password=True, default=prev_password
                )
            else:
                otel_config = deepcopy(OTEL_COLLECTOR_CONFIG_DEBUG_ONLY)
            collector_config = otel_config

    if otel_url:
        envs = {
            "DF_OTEL_EXPORTER_OTLP_ENDPOINT": otel_url,
            "DF_OTEL_TRACING_ENABLED": "true",
            **_otel_collector_http_envs(bool(docker_compose), otel_collector_http_url, original_env),
        }
    elif otel_collector_http_url:
        echo.warning("--otel-collector-http-url is ignored: Open Telemetry is not configured.")

    return OtelConfig(
        envs=envs,
        docker_compose=docker_compose,
        collector_config=collector_config,
    )


@dataclass
class FalkorDBConfig:
    envs: dict[str, Any]
    docker_compose: dict[str, Any]


def should_use_falkordb(falkordb_active: bool) -> bool:
    """Check if server should configure the Knowledge Graph's FalkorDB instance."""
    if not falkordb_active:
        return False
    return echo.confirm(
        "Do you want to enable the Knowledge Graph (FalkorDB) feature?", default=falkordb_active, ignore_yes=True
    )


def is_custom_falkordb(falkordb_url: str) -> bool:
    """Check if user wants to connect an existing FalkorDB instance instead of a local one."""
    if falkordb_url != DF_FALKORDB_URL:
        return True
    return not echo.confirm("Install a local FalkorDB for DeepFellow Server?", default=True, ignore_yes=True)


def _split_falkordb_host_port(value: str) -> tuple[str, str]:
    """Split a validated host[:port] connection string into (host, port)."""
    host, _, port = value.partition(":")
    return host, port or str(DF_FALKORDB_PORT)


def _configure_graph_embedding(
    original_graph: dict[str, Any], embedding_model: str | int, embedding_size: str | int
) -> tuple[str, str]:
    """Pick the Knowledge Graph's embedding model and its size.

    The graph embeds over Infra's OpenAI /v1/embeddings route, so it reuses the vector DB's embedding
    model only when that one is dense. The sparse model is a `custom` Infra model the route doesn't
    serve, so a dense model is asked for instead (defaulting to a prior install's dense graph model,
    then to the CLI default).

    Args:
        original_graph: The prior install's `DF_GRAPH__*` .env content, if any.
        embedding_model: The vector DB's embedding model.
        embedding_size: The vector DB's embedding vector size.

    Returns:
        The graph's embedding model and its size.
    """
    if str(embedding_model) != SPARSE_EMBEDDING_MODEL:
        return str(embedding_model), str(embedding_size)

    echo.warning(
        f"The Knowledge Graph can't embed with {SPARSE_EMBEDDING_MODEL} (sparse embeddings) - it needs a dense "
        "embedding model served by DeepFellow Infra. Make sure the model you provide is installed on Infra."
    )
    prior_model = original_graph.get("embedding_model")
    reuse_prior = bool(prior_model) and str(prior_model) != SPARSE_EMBEDDING_MODEL
    model = echo.prompt(
        "Provide the dense embedding model for the Knowledge Graph",
        default=str(prior_model if reuse_prior else DF_GRAPH_EMBEDDING_MODEL),
    )
    size = echo.prompt(
        "Provide the embedding size of the Knowledge Graph's embedding model",
        default=str(original_graph.get("embedding_dim") if reuse_prior else DF_GRAPH_EMBEDDING_DIM),
    )
    return str(model), str(size)


def _keep_server_graph_embedding(
    server_graph: dict[str, Any], embedding_model: str, embedding_size: str
) -> tuple[str, str]:
    """Keep the Knowledge Graph's embedding model and size that the server's config.json holds.

    The server reads `DF_GRAPH__*` from `.env` on its first start only. Afterwards it ignores them, and a
    graph accepts only the embedding model and size that built it. So `.env` keeps the server's values,
    and a different request only gets a note.

    Args:
        server_graph: The `graph` section of the server's config.json, empty when it holds none.
        embedding_model: The requested embedding model of the Knowledge Graph.
        embedding_size: The requested embedding size of the Knowledge Graph.

    Returns:
        The embedding model and size for `.env`.
    """
    kept_model = str(server_graph.get("embedding_model") or embedding_model)
    kept_size = str(server_graph.get("embedding_dim") or embedding_size)
    if (kept_model, kept_size) != (embedding_model, embedding_size):
        echo.warning(
            "The server keeps the Knowledge Graph's embedding model and size in config.json and ignores these "
            f"values from .env, so it keeps using {kept_model} (size {kept_size}), not {embedding_model} "
            f"(size {embedding_size}). `deepfellow server config set` changes them, after a warning."
        )
    return kept_model, kept_size


def configure_graph_models(
    original_env: dict[str, Any],
    embedding_model: str | int,
    embedding_size: str | int,
    server_graph: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Collect the models the Knowledge Graph uses.

    The LLMs are asked for (defaulting to a prior install's values, then to the CLI defaults). The
    embedding model and its size are taken from the vector DB configuration when it's dense; when
    it's sparse, which the graph can't use, a dense embedding model is asked for instead. When the
    server's config.json already holds them, those are kept, and a different request only gets a note.

    Args:
        original_env: The prior install's .env content, if any.
        embedding_model: The vector DB's embedding model.
        embedding_size: The vector DB's embedding vector size.
        server_graph: The `graph` section of the server's config.json, if any.

    Returns:
        The `DF_GRAPH__*` model envs.
    """
    original_graph = original_env.get("df_graph")
    original_graph = original_graph if isinstance(original_graph, dict) else {}
    llm_model = echo.prompt(
        "Provide the LLM model for Knowledge Graph ingestion",
        default=str(original_graph.get("llm_model") or DF_GRAPH_LLM_MODEL),
    )
    ontology_discovery_llm_model = echo.prompt(
        "Provide the LLM model for Knowledge Graph ontology discovery",
        default=str(original_graph.get("ontology_discovery_llm_model") or DF_GRAPH_ONTOLOGY_DISCOVERY_LLM_MODEL),
    )
    graph_embedding_model, graph_embedding_size = _configure_graph_embedding(
        original_graph, embedding_model, embedding_size
    )
    graph_embedding_model, graph_embedding_size = _keep_server_graph_embedding(
        server_graph or {}, graph_embedding_model, graph_embedding_size
    )
    return {
        "DF_GRAPH__LLM_MODEL": llm_model,
        "DF_GRAPH__ONTOLOGY_DISCOVERY_LLM_MODEL": ontology_discovery_llm_model,
        "DF_GRAPH__EMBEDDING_MODEL": graph_embedding_model,
        "DF_GRAPH__EMBEDDING_DIM": graph_embedding_size,
    }


def configure_falkordb(
    falkordb_active: bool,
    falkordb_url: str,
    falkordb_username: str,
    falkordb_password: str,
    embedding_model: str | int,
    embedding_size: str | int,
    original_env: dict[str, Any] | None = None,
    server_graph: dict[str, Any] | None = None,
) -> FalkorDBConfig:
    """Collect info about the Knowledge Graph's FalkorDB instance and the models it uses.

    Args:
        falkordb_active: Whether the Knowledge Graph's FalkorDB instance should be configured.
        falkordb_url: Requested FalkorDB connection host:port.
        falkordb_username: Requested FalkorDB username.
        falkordb_password: Requested FalkorDB password.
        embedding_model: The vector DB's embedding model, reused by the Knowledge Graph unless it's sparse.
        embedding_size: The vector DB's embedding vector size, reused along with embedding_model.
        original_env: The prior install's .env content, if any.
        server_graph: The `graph` section of the server's config.json, if any.

    Returns:
        FalkorDBConfig: The `DF_GRAPH__*` envs and, for a local FalkorDB, its compose service.
    """
    original_env = original_env or {}
    original_graph = original_env.get("df_graph")
    original_graph = original_graph if isinstance(original_graph, dict) else {}

    if not should_use_falkordb(falkordb_active):
        return FalkorDBConfig(envs={"DF_GRAPH__ENABLED": "false"}, docker_compose={})

    if not is_custom_falkordb(falkordb_url):
        falkordb_password = falkordb_password or str(original_graph.get("password") or generate_password(12))
        host, port = _split_falkordb_host_port(DF_FALKORDB_URL)
        echo.info("A default FalkorDB setup is created.")
        return FalkorDBConfig(
            envs={
                "DF_GRAPH__ENABLED": "true",
                "DF_GRAPH__HOST": host,
                "DF_GRAPH__PORT": port,
                "DF_GRAPH__USERNAME": "",
                "DF_GRAPH__PASSWORD": falkordb_password,
                **configure_graph_models(original_env, embedding_model, embedding_size, server_graph),
            },
            docker_compose=DOCKER_COMPOSE_FALKORDB,
        )

    stored_host = original_graph.get("host")
    stored_port = original_graph.get("port", DF_FALKORDB_PORT)
    stored_default = f"{stored_host}:{stored_port}" if stored_host else falkordb_url
    falkordb_url = echo.prompt_until_valid(
        "Provide host:port for FalkorDB e.g. 192.168.1.5:6379",
        validate_connection_string,
        from_args=falkordb_url,
        original_default=DF_FALKORDB_URL,
        default=stored_default,
    )
    host, port = _split_falkordb_host_port(falkordb_url)

    return FalkorDBConfig(
        envs={
            "DF_GRAPH__ENABLED": "true",
            "DF_GRAPH__HOST": host,
            "DF_GRAPH__PORT": port,
            "DF_GRAPH__USERNAME": falkordb_username or str(original_graph.get("username") or ""),
            "DF_GRAPH__PASSWORD": echo.prompt_until_valid(
                "Provide FalkorDB password",
                validate_truthy,
                from_args=falkordb_password,
                original_default="",
                default=str(original_graph.get("password") or ""),
                password=True,
            ),
            **configure_graph_models(original_env, embedding_model, embedding_size, server_graph),
        },
        docker_compose={},
    )


@dataclass
class NightshiftConfig:
    envs: dict[str, Any]
    docker_compose: dict[str, Any]


def is_custom_rabbitmq(rabbitmq_url: str) -> bool:
    """Check if user wants to connect an existing RabbitMQ instance instead of a local one."""
    if rabbitmq_url != DF_RABBITMQ_URL:
        return True
    return not echo.confirm("Install a local RabbitMQ for DeepFellow Server?", default=True, ignore_yes=True)


def _split_rabbitmq_host_port(value: str) -> tuple[str, str]:
    """Split a validated host[:port] connection string into (host, port)."""
    host, _, port = value.partition(":")
    return host, port or str(DF_RABBITMQ_PORT)


def local_rabbitmq_envs(
    rabbitmq_username: str, rabbitmq_password: str, original_env: dict[str, Any] | None = None
) -> NightshiftConfig:
    """Build the `.env` values and compose service for a local RabbitMQ.

    Credentials not given are reused from `original_env`, or generated - never `guest/guest`.

    Args:
        rabbitmq_username: Requested username, empty to reuse or generate one.
        rabbitmq_password: Requested password, empty to reuse or generate one.
        original_env: The install's current `.env` content.

    Returns:
        The `DF_RABBITMQ_*` envs and the local `rabbitmq` compose service.
    """
    original_env = original_env or {}
    if rabbitmq_username:
        validate_rabbitmq_credential(rabbitmq_username)
    if rabbitmq_password:
        validate_rabbitmq_credential(rabbitmq_password)
    rabbitmq_password = rabbitmq_password or str(original_env.get("df_rabbitmq_password") or generate_password(12))
    host, port = _split_rabbitmq_host_port(DF_RABBITMQ_URL)
    echo.info("A default RabbitMQ setup is created.")
    envs = {
        "DF_RABBITMQ_URL": f"{host}:{port}",
        "DF_RABBITMQ_USER": rabbitmq_username or str(original_env.get("df_rabbitmq_user") or generate_password(8)),
        "DF_RABBITMQ_PASSWORD": rabbitmq_password,
    }
    _warn_if_rabbitmq_section_differs(original_env, envs)
    return NightshiftConfig(envs=envs, docker_compose=DOCKER_COMPOSE_RABBITMQ)


def _rabbitmq_defaults(original_env: dict[str, Any]) -> tuple[str, str, str]:
    """Return the prompt defaults (host:port, username, password) for an existing RabbitMQ.

    Once the server has started, it keeps the broker settings in the `rabbitmq` section of
    config.json (changed via `server config set`) and reads `DF_RABBITMQ_*` from `.env` only on its
    first start, so that section wins over a possibly outdated `.env` when it exists.
    """
    section = original_env.get("df_rabbitmq")
    if not isinstance(section, dict):
        return (
            str(original_env.get("df_rabbitmq_url", "")),
            str(original_env.get("df_rabbitmq_user", "")),
            str(original_env.get("df_rabbitmq_password", "")),
        )
    host = str(section.get("host") or "")
    url = f"{host}:{section.get('port') or DF_RABBITMQ_PORT}" if host else ""
    return url, str(section.get("username") or ""), str(section.get("password") or "")


def _warn_if_rabbitmq_section_differs(original_env: dict[str, Any], envs: dict[str, Any]) -> None:
    """Warn when the entered RabbitMQ values differ from the server's dynamic `rabbitmq` config.

    The server ignores `DF_RABBITMQ_*` in `.env` once the `rabbitmq` section exists, so such a change
    needs `server config set` to take effect.
    """
    section = original_env.get("df_rabbitmq")
    if not isinstance(section, dict):
        return
    host, port = _split_rabbitmq_host_port(str(envs["DF_RABBITMQ_URL"]))
    entered = {
        "host": host,
        "port": int(port),
        "username": envs["DF_RABBITMQ_USER"],
        "password": envs["DF_RABBITMQ_PASSWORD"],
    }
    current = {"port": DF_RABBITMQ_PORT} | section
    changed = {key: value for key, value in entered.items() if current.get(key) != value}
    if not changed:
        return
    if "password" in changed:
        changed["password"] = "<password>"
    argument = shlex.quote(f"rabbitmq={json.dumps(changed)}")
    echo.warning(
        "The server keeps the RabbitMQ connection in config.json and ignores these values from .env, "
        f"so they will not change the connection it uses. Apply them with `deepfellow server config set {argument}` "
        "(replace <password> with the actual password)."
    )


def external_rabbitmq_envs(
    rabbitmq_url: str, rabbitmq_username: str, rabbitmq_password: str, original_env: dict[str, Any] | None = None
) -> NightshiftConfig:
    """Build the `.env` values for an existing RabbitMQ, prompting for whatever wasn't given.

    Args:
        rabbitmq_url: Requested host:port.
        rabbitmq_username: Requested username, empty to prompt for it.
        rabbitmq_password: Requested password, empty to prompt for it.
        original_env: The install's current `.env` content, used for the prompts' defaults.

    Returns:
        The `DF_RABBITMQ_*` envs, without any compose service.
    """
    original_env = original_env or {}
    default_url, default_username, default_password = _rabbitmq_defaults(original_env)
    rabbitmq_url = echo.prompt_until_valid(
        "Provide host:port for RabbitMQ e.g. 192.168.1.5:5672",
        validate_connection_string,
        from_args=rabbitmq_url,
        original_default=DF_RABBITMQ_URL,
        default=default_url or rabbitmq_url,
    )
    envs = {
        "DF_RABBITMQ_URL": rabbitmq_url,
        "DF_RABBITMQ_USER": echo.prompt_until_valid(
            "Provide RabbitMQ username",
            validate_rabbitmq_credential,
            from_args=rabbitmq_username,
            original_default="",
            default=default_username,
        ),
        "DF_RABBITMQ_PASSWORD": echo.prompt_until_valid(
            "Provide RabbitMQ password",
            validate_rabbitmq_credential,
            from_args=rabbitmq_password,
            original_default="",
            default=default_password,
            password=True,
        ),
    }
    _warn_if_rabbitmq_section_differs(original_env, envs)
    return NightshiftConfig(envs=envs, docker_compose={})


def configure_nightshift(
    nightshift_mode: str,
    nightshift_start: str,
    nightshift_stop: str,
    rabbitmq_url: str,
    rabbitmq_username: str,
    rabbitmq_password: str,
    original_env: dict[str, Any] | None = None,
    *,
    force_provided_mode: bool = False,
) -> NightshiftConfig:
    """Collect info about the Nightshift worker's schedule and its RabbitMQ queue.

    Unlike FalkorDB/VectorDB, Nightshift is mandatory infrastructure - there is no
    active/inactive choice, only the operating mode (always vs a scheduled shift) and, for a
    local RabbitMQ, whether to reuse an existing one.
    """
    original_env = original_env or {}

    # `shift` is left out of the interactive choices entirely on a host that could never support
    # it (no systemd) - no point offering a mode that's guaranteed to fail. An explicit
    # --nightshift-mode shift flag still reaches assert_systemd_available()'s hard rejection below
    # regardless of what's offered here, since echo.choice() returns an explicitly-provided
    # from_args value without consulting `choices` at all.
    available_modes = [NightshiftModeChoice.always.value]
    if is_systemd_available():
        available_modes.append(NightshiftModeChoice.shift.value)

    default_mode = original_env.get("df_nightshift_mode", nightshift_mode) or DEFAULT_NIGHTSHIFT_MODE
    if default_mode not in available_modes:
        # A prior install had `shift` stored (systemd was available then), but this run's host/
        # moment no longer has systemd - questionary.select() raises if `default` isn't one of
        # `choices`, so fall back to the one mode that's always available instead of crashing.
        default_mode = DEFAULT_NIGHTSHIFT_MODE

    mode = echo.choice(
        "Choose Nightshift worker operating mode",
        choices=available_modes,
        from_args=nightshift_mode,
        original_default=DEFAULT_NIGHTSHIFT_MODE,
        default=default_mode,
        force_provided=force_provided_mode,
    )

    envs: dict[str, Any] = {"DF_NIGHTSHIFT_MODE": mode}

    if mode == NightshiftModeChoice.shift.value:
        # Fail here, at resolve()-time, rather than later inside apply() - apply() is documented
        # as prompt-free and side-effect-safe to retry, so validation belongs before it, not after
        # it has already pulled images/written files. See deepfellow.server.utils.systemd.
        assert_systemd_available()
        # Same reasoning for enabling linger: it can prompt ("Retry with sudo?") and exit on
        # failure, which apply() must never do. Idempotent - a no-op if already enabled, so
        # apply()'s own later reconcile_nightshift_schedule() call just finds it already done.
        ensure_linger_enabled()
        echo.warning(
            "In shift mode, tasks queued outside the worker's active hours wait in RabbitMQ "
            "until its next scheduled start - they are not processed by the server in the meantime."
        )
        envs["DF_NIGHTSHIFT_START"] = echo.prompt_until_valid(
            "Provide the hour Nightshift worker should start (HH:MM, host timezone)",
            validate_hhmm,
            from_args=nightshift_start,
            # "" (not "22:00") - matches the CLI flag's own blank default, so get_return_value()
            # correctly sees an unprovided --nightshift-start as "nothing given" (from_args ==
            # original_default) rather than as an explicitly-provided empty string, which would
            # otherwise run validate_hhmm("") before ever prompting and print a spurious
            # "Invalid time" message ahead of the real, interactive prompt.
            original_default="",
            default=original_env.get("df_nightshift_start") or nightshift_start or "22:00",
        )
        envs["DF_NIGHTSHIFT_STOP"] = echo.prompt_until_valid(
            "Provide the hour Nightshift worker should stop (HH:MM, host timezone)",
            validate_hhmm,
            from_args=nightshift_stop,
            original_default="",
            default=original_env.get("df_nightshift_stop") or nightshift_stop or "06:00",
        )
        validate_distinct_hours(envs["DF_NIGHTSHIFT_START"], envs["DF_NIGHTSHIFT_STOP"])

    if is_custom_rabbitmq(rabbitmq_url):
        rabbitmq = external_rabbitmq_envs(rabbitmq_url, rabbitmq_username, rabbitmq_password, original_env)
    else:
        rabbitmq = local_rabbitmq_envs(rabbitmq_username, rabbitmq_password, original_env)
    return NightshiftConfig(envs=envs | rabbitmq.envs, docker_compose=rabbitmq.docker_compose)
