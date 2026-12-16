# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Install server core logic."""

import json
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import typer

from deepfellow.common.config import (
    EnvDict,
    merge_config_json_into_env,
    read_config_json_settings,
    read_env_file_to_dict,
    save_env_file,
)
from deepfellow.common.defaults import (
    CA_TRUST_CONTAINER_DIR,
    DB_BACKEND_POSTGRES,
    DEFAULT_NIGHTSHIFT_MODE,
    DEFAULT_VECTOR_DATABASE,
    DEFAULT_VECTOR_DATABASE_TYPE,
    DF_FALKORDB_URL,
    DF_INFRA_DIRECTORY,
    DF_INFRA_DOCKER_NETWORK,
    DF_INFRA_URL,
    DF_POSTGRES_DB,
    DF_POSTGRES_PORT,
    DF_POSTGRES_URL,
    DF_RABBITMQ_URL,
    DF_SERVER_BIND_ADDRESS,
    DF_SERVER_DIRECTORY,
    DF_SERVER_IMAGE_HUB,
    DF_SERVER_PORT,
    DF_SERVER_SNAPSHOT_DIRECTORY,
    DF_SERVER_STORAGE_DIRECTORY,
    DOCKER_COMPOSE_CONFIG_FILENAME,
    DOCKER_COMPOSE_FALKORDB,
    DOCKER_COMPOSE_MILVUS,
    DOCKER_COMPOSE_NIGHTSHIFT,
    DOCKER_COMPOSE_POSTGRES,
    DOCKER_COMPOSE_QDRANT,
    DOCKER_COMPOSE_RABBITMQ,
    DOCKER_COMPOSE_SERVER,
    DOCKER_COMPOSE_SERVER_BASE_ENVS,
    DOCKER_COMPOSE_SERVER_FALKORDB_ENVS,
    DOCKER_COMPOSE_SERVER_POSTGRES_ENVS,
    DOCKER_COMPOSE_SERVER_RABBITMQ_ENVS,
    DOCKER_COMPOSE_SERVER_VECTOR_DB_ENVS,
    DOCKER_COMPOSE_SERVER_VECTOR_DB_MILVUS_ENVS,
    INTERNAL_BIND_ADDRESS,
    MILVUS_DATABASE,
    MONGO_ENV_KEYS,
    SEAWEEDFS_S3_CONFIG,
    VectorDBTypeChoice,
)
from deepfellow.common.docker import (
    DockerError,
    add_network_to_service,
    ca_trust_volume,
    ensure_network,
    is_all_interfaces,
    load_compose_file,
    local_url,
    save_compose_file,
    write_ca_trust_bundle,
)
from deepfellow.common.echo import echo
from deepfellow.common.env import env_get, env_set
from deepfellow.common.exceptions import DockerNetworkError, InstallError, reraise_if_debug, translate_to_install_error
from deepfellow.common.generate import generate_password
from deepfellow.common.install import (
    assert_docker,
    ensure_directory,
    resolve_admin_creds,
    resolve_admin_kwargs,
    validate_non_interactive_admin_values,
)
from deepfellow.common.registry import resolve_install_image
from deepfellow.common.state import state
from deepfellow.common.system import run
from deepfellow.common.templates import InstallTemplate, PostStartAction
from deepfellow.common.validation import validate_bind_address
from deepfellow.server.utils.configure import (
    DatabaseConfig,
    FalkorDBConfig,
    NightshiftConfig,
    OtelConfig,
    configure_falkordb,
    configure_infra,
    configure_nightshift,
    configure_otel,
    configure_postgres,
    configure_vector_db,
)
from deepfellow.server.utils.docker import start_server
from deepfellow.server.utils.minio_migration import (
    MIGRATION_SKIPPED_LABEL,
    MIGRATION_SKIPPED_LABEL_CONFIRMED,
    clear_migration_marker,
    ensure_legacy_minio_not_running,
    ensure_no_orphaned_migration_volume,
    find_legacy_minio_service,
    migrate_minio_data_to_seaweedfs,
    should_keep_existing_minio,
)
from deepfellow.server.utils.service_upgrade import (
    BUNDLED_SERVICES,
    Action,
    ServiceUpgradeError,
    UpgradePlan,
    added_service_volumes,
    check_space,
    describe_upgrade,
    plan_service_upgrade,
    resumed_services,
    unfinished_upgrade,
    unfinished_upgrade_notice,
    upgrade_services,
)
from deepfellow.server.utils.storage import config_json_exists
from deepfellow.server.utils.systemd import reconcile_nightshift_schedule
from deepfellow.server.utils.templates import dispatch_post_start_action, resolve_template
from deepfellow.server.utils.users import apply_admin

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
# Upgrade actions that keep a service's image; a reinstall writes the image the plan decided for it.
_KEPT_ACTIONS = (Action.KEEP_NEWER, Action.UNSUPPORTED, Action.CUSTOM)

ALL_INTERFACES_WARNING = (
    "DeepFellow Server port is published on all network interfaces, and Docker bypasses host firewalls "
    "such as ufw. Set a bind address (e.g. 127.0.0.1) to restrict it."
)

# (template config key, path of keys to a prior install's value in original_env_content). Server's
# .env is read back as a *nested* dict (env_to_dict splits keys on "__"), unlike infra's flat one -
# most of these fields live 2-3 levels deep, e.g. vectordb_url is at
# original_env_content["df_vector_database"]["provider"]["url"], not a flat
# "df_vector_database_provider_url" key. Only port and docker_network are written as plain
# single-underscore keys and stay flat.
_MERGEABLE_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("port", ("df_server_port",)),
    ("docker_network", ("df_infra_docker_subnet",)),
    ("infra_url", ("df_infra", "url")),
    ("infra_api_key", ("df_infra", "api_key")),
    ("vectordb_url", ("df_vector_database", "provider", "url")),
    ("vectordb_database_name", ("df_vector_database", "provider", "db")),
    ("embedding_model", ("df_vector_database", "embedding", "model")),
    ("embedding_size", ("df_vector_database", "embedding", "size")),
    ("vectordb_type", ("df_vector_database", "provider", "type")),
    ("postgres_url", ("df_postgres_url",)),
    ("postgres_database_name", ("df_postgres_db",)),
)


def _is_json_object(value: str) -> bool:
    """Check whether a string parses as a JSON object.

    Args:
        value: The string to parse.

    Returns:
        True if the value is valid JSON with an object at the top level.
    """
    try:
        return isinstance(json.loads(value), dict)
    except (ValueError, TypeError, RecursionError):
        return False


def expose_ports_to_host(services: dict[str, Any]) -> None:
    """Publish the 'expose' ports of services without 'ports' on the host's internal bind address."""
    for service in services.values():
        if "expose" in service and "ports" not in service:
            service["ports"] = [f"{INTERNAL_BIND_ADDRESS}:{port}:{port}" for port in service["expose"]]


@dataclass
class InstallContext:
    """Read-only values gathered from the environment before any prompting."""

    resolved_template: InstallTemplate | None
    directory: Path
    image: str
    original_env_content: EnvDict
    log_level: str
    plugins_setup: str
    config_json_settings: dict[str, Any] = field(default_factory=dict)


def _validate_non_interactive_post_start_actions(
    resolved_template: InstallTemplate,
    admin_name: str | None,
    admin_email: str | None,
    admin_password: str | None,
) -> None:
    """Fail fast if --non-interactive can't run a template's post-start actions without prompting.

    server.create_admin prompts for whichever of name/email/password is falsy; under
    --non-interactive there's no prompt to fall back on and it would raise typer.Exit(1) after the
    server is already installed and started. Catching that here, before inspect()'s Docker/filesystem
    side effects, gives a clear error instead of a failure partway through a successful install.

    Args:
        resolved_template: The resolved template whose post_start_actions to check.
        admin_name: CLI-provided admin name override, if any.
        admin_email: CLI-provided admin email override, if any.
        admin_password: CLI-provided admin password override, if any.

    Raises:
        InstallError: If --non-interactive is set and a server.create_admin action is missing
            name, email, or password.
    """
    for action in resolved_template["post_start_actions"]:
        if action["function"] != "server.create_admin":
            continue
        effective = resolve_admin_kwargs(action["kwargs"], admin_name, admin_email, admin_password)
        validate_non_interactive_admin_values(effective, "Template's 'server.create_admin' post-start action")


def inspect(
    directory: Path,
    image: str | None,
    local_image: bool,
    force_install: bool,
    template: str | None = None,
    admin_name: str | None = None,
    admin_email: str | None = None,
    admin_password: str | None = None,
    overwrite: bool | None = None,
    skip_version_check: bool = False,
    checked_image: str | None = None,
) -> InstallContext:
    """Resolve --template, then do a Docker check, directory creation, and existing .env read-back.

    Resolves and validates `template` (via resolve_template()), if given, before touching Docker or
    the filesystem, so a bad template - or one that --non-interactive can't complete - fails fast
    without side effects. No network/compose writes. Prompts only if the target directory already
    exists, `force_install` is not set, and `overwrite` was not already resolved by the caller - see
    `overwrite`.

    Args:
        directory: Directory to install into.
        image: DeepFellow Server docker image; the newest compatible release when `None`.
        local_image: Whether a locally built docker image is used.
        force_install: Skips the overwrite check/prompt entirely when set.
        template: Optional built-in template name or path to a template YAML file.
        admin_name: CLI-provided admin name override, if any (used for the non-interactive
            post-start-action check).
        admin_email: CLI-provided admin email override, if any (used for the non-interactive
            post-start-action check).
        admin_password: CLI-provided admin password override, if any (used for the non-interactive
            post-start-action check).
        overwrite: Pre-answered directory-overwrite decision, passed straight through to
            `ensure_directory()`. Leave `None` to preserve today's inline prompt.
        skip_version_check: Install an image whose version can't be checked against the CLI, or isn't compatible.
        checked_image: Image reference the caller already validated with `resolve_install_image()`; when given,
            the image isn't checked (or looked up in the registry) again.

    Returns:
        InstallContext: Read-only values needed by :func:`resolve`.

    Raises:
        InstallError: If `template` is not a known built-in name or a valid, readable YAML file
            matching the expected schema (see resolve_template()); or if --non-interactive is set
            and a resolved post-start action would need to prompt (see
            _validate_non_interactive_post_start_actions()).
    """
    resolved_template = None
    if template is not None:
        resolved_template = resolve_template(template)
        _validate_non_interactive_post_start_actions(resolved_template, admin_name, admin_email, admin_password)

    # Before anything is asked or created: a reinstall can't leave the install's MongoDB data behind.
    refuse_mongo_reinstall(directory)
    assert_docker()
    # Before anything is asked or created, so a refused image leaves nothing behind.
    resolved_image = checked_image or resolve_install_image(
        "Server", DF_SERVER_IMAGE_HUB, image, local_image, skip_version_check
    )
    ensure_directory(
        directory,
        error_message="Unable to create DeepFellow Server directory.",
        force_install=force_install,
        overwrite=overwrite,
    )

    env_file = directory / ".env"
    original_env_content: EnvDict = read_env_file_to_dict(env_file)
    config_json_settings: dict[str, Any] = {}
    if env_file.is_file():
        # Only read config.json once a prior .env is confirmed for this directory - otherwise a
        # fresh install (no .env yet) would silently inherit config.json values left behind by any
        # other server install that ever used the same global DF_SERVER_STORAGE_DIRECTORY.
        config_json_settings = read_config_json_settings(DF_SERVER_STORAGE_DIRECTORY / "config.json")
        original_env_content = merge_config_json_into_env(original_env_content, config_json_settings)
    elif config_json_exists():
        # A first install at this --directory, but the storage already holds another install's
        # config.json - server has no --storage option to relocate storage per install (unlike
        # infra's --storage/DF_INFRA_STORAGE_DIR), so this install will share (and can clobber)
        # that other install's config.json and uploads.
        echo.warning(
            f"DeepFellow Server storage ({DF_SERVER_STORAGE_DIRECTORY}) already holds a config.json from "
            "a previous install elsewhere on this machine. Storage is shared globally and is not "
            "isolated per --directory - this install will read and write that same data."
        )

    log_level = str(original_env_content.get("df_log_level", "INFO")).upper()
    if log_level not in LOG_LEVELS:
        echo.error(f"Invalid DF_LOG_LEVEL in {env_file.as_posix()}: expected one of {', '.join(LOG_LEVELS)}.")
        raise typer.Exit(1)

    plugins_setup = original_env_content.get("df_plugins_setup", "{}")
    if not isinstance(plugins_setup, str) or not _is_json_object(plugins_setup):
        echo.error(f"Invalid DF_PLUGINS_SETUP in {env_file.as_posix()}: expected a single-line JSON object.")
        raise typer.Exit(1)

    return InstallContext(
        resolved_template,
        directory,
        resolved_image,
        original_env_content,
        log_level,
        plugins_setup,
        config_json_settings,
    )


def mergeable_field_names() -> frozenset[str]:
    """Names of the `_MERGEABLE_FIELDS` keys.

    Lets the Typer command compute which of them were genuinely passed on the command line (via
    `ctx.get_parameter_source()`), rather than merely having a same-named parameter that happens to
    hold its own default value.
    """
    return frozenset(key for key, _ in _MERGEABLE_FIELDS)


def _get_nested_env_value(original_env_content: EnvDict, path: tuple[str, ...]) -> Any:
    """Walk a _MERGEABLE_FIELDS path into a nested EnvDict, returning None if any segment is missing.

    Args:
        original_env_content: The prior install's .env content, as read back by read_env_file_to_dict
            and merged with config.json's settings by merge_config_json_into_env() (nested on "__"
            boundaries).
        path: The key path to walk, e.g. ("df_vector_database", "provider", "url").

    Returns:
        The value at that path, or None if any segment along the way is absent or not a dict (e.g.
        vectordb_database_name's path is only ever populated for a milvus install - a prior qdrant
        install has no "db" key to find, which correctly reads back as None here, not an error).
    """
    node: Any = original_env_content
    for segment in path:
        if not isinstance(node, dict):
            return None
        node = node.get(segment)
    return node


def _resolve_port(port: int, original_env_content: EnvDict, explicitly_provided: Collection[str]) -> int:
    """Restore a prior install's port unless explicitly overridden - regardless of --template.

    port has no prompt of its own to restore a prior value via a `default=` the way the other
    _MERGEABLE_FIELDS do, so this must run unconditionally, not just when a template happens to
    also set `port` (unlike _merge_template_config's per-key loop, gated on template_config).

    Raises:
        InstallError: If a prior install's .env has a non-numeric DF_SERVER_PORT value.
    """
    if "port" in explicitly_provided:
        return port
    prior_value = _get_nested_env_value(original_env_content, ("df_server_port",))
    if prior_value is None:
        return port
    try:
        return int(str(prior_value))
    except ValueError:
        raise InstallError(
            f"Existing .env has an invalid DF_SERVER_PORT value ({prior_value!r}); fix or remove it before retrying."
        ) from None


def _resolve_bind_address(bind_address: str | None, original_env_content: EnvDict) -> str:
    """Restore a prior install's bind address unless one was given (`None` means not given).

    Raises:
        typer.BadParameter: If the given bind address is invalid.
        InstallError: If a prior install's .env has an invalid DF_SERVER_BIND_ADDRESS value.
    """
    if bind_address is not None:
        return validate_bind_address(bind_address) or ""
    prior_value = _get_nested_env_value(original_env_content, ("df_server_bind_address",))
    if prior_value is None:
        return DF_SERVER_BIND_ADDRESS
    try:
        return validate_bind_address(str(prior_value)) or ""
    except typer.BadParameter:
        raise InstallError(
            f"Existing .env has an invalid DF_SERVER_BIND_ADDRESS value ({prior_value!r}); "
            "fix or remove it before retrying."
        ) from None


def _merge_template_config(
    template_config: dict[str, Any],
    original_env_content: EnvDict,
    values: dict[str, Any],
    explicitly_provided: Collection[str],
) -> tuple[dict[str, Any], set[str], set[str]]:
    """Fill in CLI-level install values from a template's config, without overriding what should win.

    Precedence, highest to lowest: an explicit CLI flag (its key is in `explicitly_provided`) always
    wins; a value already configured by a prior install (found in that install's `.env`, merged with
    any `config.json` values by `merge_config_json_into_env()` before `original_env_content` reaches
    here) is preserved next - a template must not silently discard existing configuration; only then
    does the template's config value apply; the CLI option's hardcoded default is the fallback.

    Args:
        template_config: The resolved template's "config" mapping (empty if no template was given).
        original_env_content: The prior install's .env content, merged with config.json (empty if
            neither existed).
        values: CLI-resolved values for the fields in `_MERGEABLE_FIELDS`, keyed by their template
            config key, e.g. {"port": port, "docker_network": docker_network, ...}. `port` must
            already be resolved via `_resolve_port()` before calling this - unlike the other
            fields, this loop never touches `values["port"]`: it only *blocks* the template from
            overriding the value already resolved into it, so a stray raw (unconverted-to-int)
            `.env` string never lands there. Every other field, once blocked by a prior value, has
            that prior value restored into `merged` directly (mirroring the template branch just
            below) - restoring it here, once, is simpler than relying on each field's own
            downstream prompt to notice a prior value was already found and skip re-asking for it.
        explicitly_provided: The subset of `_MERGEABLE_FIELDS` keys whose CLI option was actually
            passed on the command line or via its envvar for this invocation - computed by the
            Typer command from `ctx.get_parameter_source()`, not by comparing `values` against each
            field's own default (which can't tell an explicitly-passed flag from an unpassed one
            when the two happen to be equal).

    Returns:
        The merged values (same keys as `values`; every non-port field already holds its final
        resolved value once its key is in either of the two returned sets - a raw string for a
        field restored from `.env`/`config.json`, e.g. `vectordb_type` needs converting back to a
        `VectorDBTypeChoice` by the caller). The subset of `values`' keys that came from the
        template. And the subset of `template_config`'s keys that were ignored because a prior
        install already set that field, so `resolve()` can warn about each one instead of
        discarding it silently. `resolve()` passes force_provided=True (docker_network's own
        prompt) or the matching force_provided_* kwarg (configure_infra()/configure_vector_db(),
        for the other seven prompted fields) whenever a key is in *either* set, so a value already
        resolved - whether from the template or from a prior install - isn't re-asked for even
        when it equals that field's own default.
    """
    merged = dict(values)
    from_template: set[str] = set()
    blocked_by_prior_value: set[str] = set()

    for key, path in _MERGEABLE_FIELDS:
        if key not in template_config:
            continue
        if key in explicitly_provided:
            continue  # an explicit CLI flag already wins

        prior_value = _get_nested_env_value(original_env_content, path)
        if prior_value is not None:
            blocked_by_prior_value.add(key)
            if key != "port":
                merged[key] = prior_value
            continue  # a prior install's value must not be silently discarded

        merged[key] = template_config[key]
        from_template.add(key)

    return merged, from_template, blocked_by_prior_value


@dataclass
class InstallConfig:
    """Final, fully-resolved installation values, ready to be persisted."""

    directory: Path
    port: int
    image: str
    docker_network: str
    log_level: str
    plugins_setup: str
    metrics_username: str
    metrics_password: str
    database: DatabaseConfig
    infra_env: dict[str, Any]
    vectordb_envs: dict[str, str]
    is_vectordb_active: bool
    is_custom_vector_db_server: bool
    vectordb_type: str
    otel: OtelConfig
    falkordb: FalkorDBConfig
    nightshift: NightshiftConfig
    local_image: bool
    dev: bool
    legacy_minio_service: dict[str, Any] | None = None
    keep_legacy_minio: bool = False
    # Whether keeping MinIO (above) was a genuine, deliberate decision - captured here, at the point
    # `resolve()` actually made it, rather than re-derived from `state.non_interactive` later in
    # `apply()`. `apply()` can run in a separate process invocation on a persisted, replayed config
    # (e.g. `suite install --resume`) where `state.non_interactive` no longer reflects how *this*
    # decision was originally made - re-deriving it there would silently downgrade a real interactive
    # "keep" decision to the non-sticky default just because the resume happened to run
    # non-interactively. See `MIGRATION_SKIPPED_LABEL_CONFIRMED`.
    legacy_minio_keep_confirmed: bool = False
    # Defaulted so a suite install state file persisted before this field existed still loads.
    bind_address: str = DF_SERVER_BIND_ADDRESS
    # Whether apply() upgrades the bundled services that already hold data before it rebuilds compose.yaml; False
    # (--skip-service-upgrade) keeps the images they run. Defaulted, like bind_address, for older suite state files.
    upgrade_bundled_services: bool = True


def _resolve_legacy_minio_decision(
    directory: Path, is_vectordb_active: bool, vectordb_type_str: str, is_custom_vector_db_server: bool
) -> tuple[dict[str, Any] | None, bool, bool]:
    """Ask (if relevant) whether to keep or migrate a pre-existing legacy MinIO install.

    Returns `(legacy_minio_service, keep_legacy_minio, legacy_minio_keep_confirmed)` - see
    `InstallConfig`'s matching fields for what each means. Aborts (`typer.Exit`, via `DockerError`)
    on any Docker failure encountered while resolving the decision.
    """
    if not (is_vectordb_active and vectordb_type_str == "milvus" and not is_custom_vector_db_server):
        return None, False, False

    try:
        legacy_minio_service = find_legacy_minio_service(directory)
        keep_legacy_minio = False
        legacy_minio_keep_confirmed = False
        if legacy_minio_service is not None:
            ensure_legacy_minio_not_running(directory, legacy_minio_service)
            keep_legacy_minio = should_keep_existing_minio(directory, legacy_minio_service)
            if keep_legacy_minio:
                # Captured here, at the moment the decision is actually made, rather than
                # re-derived later in apply() from `state.non_interactive` - see
                # `InstallConfig.legacy_minio_keep_confirmed`.
                was_already_confirmed = MIGRATION_SKIPPED_LABEL_CONFIRMED in (legacy_minio_service.get("labels") or [])
                legacy_minio_keep_confirmed = was_already_confirmed or not state.non_interactive
    except DockerError as exc:
        echo.error(f"Unable to resolve the existing MinIO install: {exc}")
        reraise_if_debug(exc)
    else:
        return legacy_minio_service, keep_legacy_minio, legacy_minio_keep_confirmed


@dataclass
class DatabaseOptions:
    """The `server install` PostgreSQL options, as given on the command line (defaults when not given)."""

    postgres_url: str = DF_POSTGRES_URL
    postgres_port: int = DF_POSTGRES_PORT
    postgres_database_name: str = DF_POSTGRES_DB
    postgres_username: str = ""
    postgres_password: str = ""

    @property
    def external_postgres_given(self) -> bool:
        """Whether the options point at an external PostgreSQL rather than a local one.

        Only the URL does: a local PostgreSQL takes another database name just as well.
        """
        return self.postgres_url != DF_POSTGRES_URL


def refuse_mongo_reinstall(directory: Path) -> None:
    """Refuse to reinstall over an install whose data is still in MongoDB. Changes nothing.

    New installs are on PostgreSQL; a reinstall would leave that data behind. An install without
    `DF_DB_BACKEND` but with `DF_MONGO_*` settings is from before PostgreSQL, so on MongoDB.
    `server update` moves its data to PostgreSQL.

    Raises:
        InstallError: If `directory` holds an install that isn't on PostgreSQL.
    """
    env = read_env_file_to_dict(directory / ".env")
    backend = env.get("df_db_backend")
    if backend == DB_BACKEND_POSTGRES or (not backend and not any(key.startswith("df_mongo_") for key in env)):
        return
    raise InstallError(
        f"This install's data is in MongoDB ({directory.as_posix()}); reinstalling would leave it behind. "
        "Update it with `deepfellow server update` instead, which moves the data to PostgreSQL."
    )


def resolve_database(directory: Path, options: DatabaseOptions, original_env_content: EnvDict) -> DatabaseConfig:
    """Configure the install's PostgreSQL, a local one or an external one.

    Args:
        directory: The server install directory.
        options: The PostgreSQL options given to `server install`.
        original_env_content: The prior install's `.env`/config.json content.

    Returns:
        The PostgreSQL envs (with `DF_DB_BACKEND=postgres`) and whether it runs as a local service.
    """
    echo.info("DeepFellow Server uses PostgreSQL.")
    if options.external_postgres_given:
        custom = True
    else:
        previous_url = original_env_content.get("df_postgres_url")
        custom = not echo.confirm(
            "Install a local PostgreSQL for DeepFellow Server?",
            default=previous_url in (None, DF_POSTGRES_URL),
            ignore_yes=True,
        )
    postgres_env = configure_postgres(
        directory,
        custom,
        options.postgres_username,
        options.postgres_password,
        options.postgres_url,
        options.postgres_database_name,
        original_env_content,
        options.postgres_port,
    )
    return DatabaseConfig(envs={"DF_DB_BACKEND": DB_BACKEND_POSTGRES, **postgres_env}, local=not custom)


# The compose definitions of the bundled services a reinstall can add, for the volumes they would start on.
_BUNDLED_DEFINITIONS: dict[str, Any] = {
    **DOCKER_COMPOSE_QDRANT,
    **DOCKER_COMPOSE_MILVUS,
    **DOCKER_COMPOSE_FALKORDB,
    **DOCKER_COMPOSE_RABBITMQ,
}


def local_bundled_services(config: InstallConfig) -> frozenset[str]:
    """Return the bundled services the install runs itself, as `config` decides.

    Never MongoDB: a reinstall is on PostgreSQL. A legacy MinIO isn't one either: it is upgraded, or kept, with Milvus.
    """
    services: set[str] = set()
    if config.is_vectordb_active and not config.is_custom_vector_db_server:
        services.update({"qdrant"} if config.vectordb_type == "qdrant" else {"etcd", "seaweedfs", "milvus"})
    if config.falkordb.docker_compose:
        services.add("falkordb")
    if config.nightshift.docker_compose:
        services.add("rabbitmq")
    return frozenset(services)


def resolve_service_upgrade(config: InstallConfig) -> None:
    """Decide what a reinstall does with the bundled services that already hold data, and say it. Changes nothing.

    There is no question: a reinstall upgrades them (backed up first), unless `--skip-service-upgrade` keeps their
    images. `apply()` plans again from the files, as a replayed config may be stale.

    Raises:
        InstallError: If an unfinished upgrade would be skipped or left behind, a bundled service being added would
            start on a volume of unknown version, or the upgrade can't be planned or its backup doesn't fit.
    """
    directory = config.directory
    local = local_bundled_services(config)
    if unfinished_upgrade(directory) is not None:
        _refuse_leaving_unfinished_upgrade(config, local)
    try:
        added = added_service_volumes(directory, {name: _BUNDLED_DEFINITIONS[name] for name in local})
    except ServiceUpgradeError as exc:
        raise InstallError(str(exc)) from exc
    if added:
        raise _added_volumes_error(directory, added)
    if not config.upgrade_bundled_services:
        return
    try:
        plan = plan_service_upgrade(directory, local, include_mongo=False)
        for warning in plan.warnings:
            echo.warning(warning)
        if plan.changes:
            _describe_service_upgrade(plan)
            check_space(plan, DF_SERVER_SNAPSHOT_DIRECTORY, snapshot_dir_option=False)
    except ServiceUpgradeError as exc:
        raise InstallError(str(exc)) from exc


def _added_volumes_error(directory: Path, added: dict[str, str]) -> InstallError:
    """Return the error of bundled services being added onto existing Docker volumes, whose version is unknown."""
    names = ", ".join(sorted(added))
    volumes = " ".join(added[name] for name in sorted(added))
    remove = f"Remove the volume if its data isn't needed (`docker volume rm {volumes}`)"
    if load_compose_file(directory / DOCKER_COMPOSE_CONFIG_FILENAME).get("services"):
        return InstallError(
            f"This reinstall adds {names}, whose Docker volume already exists ({volumes}) although compose.yaml "
            f"doesn't run it, so the version of its data is unknown and the bundled version may not load it. {remove}, "
            "or reinstall keeping the current choice of services. Nothing was changed."
        )
    return InstallError(
        f"The Docker volume of {names} already exists ({volumes}), left by an earlier install in this directory "
        "(`server uninstall` keeps the volumes), so the version of its data is unknown and the bundled version may "
        f"not load it. {remove}, or install into another directory, which gets new volumes. Nothing was changed."
    )


def _refuse_leaving_unfinished_upgrade(config: InstallConfig, local: Collection[str]) -> None:
    """Refuse a reinstall that would skip an unfinished upgrade, or drop a service it hasn't finished.

    Raises:
        InstallError: If it would; the message says how to continue or undo the upgrade.
    """
    if not config.upgrade_bundled_services:
        raise _skipped_unfinished_upgrade(config.directory)
    notice = unfinished_upgrade_notice(config.directory) or ""
    dropped = sorted(set(resumed_services(unfinished_upgrade(config.directory))) - set(local))
    if dropped:
        raise InstallError(
            f"This reinstall drops {', '.join(dropped)}, whose upgrade is unfinished; finish or undo the upgrade "
            f"first. {notice}"
        )


def _skipped_unfinished_upgrade(directory: Path) -> InstallError:
    """Return the error of `--skip-service-upgrade` given while an upgrade of the bundled services is unfinished."""
    notice = unfinished_upgrade_notice(directory) or ""
    return InstallError(f"--skip-service-upgrade can't skip an unfinished upgrade of the bundled services. {notice}")


def _describe_service_upgrade(plan: UpgradePlan) -> None:
    """Print what the reinstall does with the bundled services before it writes the new compose.yaml."""
    header = "These bundled services are upgraded before the new compose.yaml is written:"
    echo.info(describe_upgrade(plan, header, DF_SERVER_SNAPSHOT_DIRECTORY))


def resolve(
    context: InstallContext,
    *,
    port: int,
    otel_url: str | None,
    otel_local: bool,
    otel_collector_http_url: str | None = None,
    infra_url: str,
    infra_api_key: str | None,
    docker_network: str,
    vectordb_active: bool,
    vectordb_type: VectorDBTypeChoice,
    vectordb_url: str,
    vectordb_database_name: str,
    vectordb_username: str,
    vectordb_password: str,
    embedding_model: str,
    embedding_size: str,
    embedding_sparse: bool,
    falkordb_active: bool,
    falkordb_url: str,
    falkordb_username: str,
    falkordb_password: str,
    nightshift_mode: str,
    nightshift_start: str,
    nightshift_stop: str,
    rabbitmq_url: str,
    rabbitmq_username: str,
    rabbitmq_password: str,
    local_image: bool,
    dev: bool,
    bind_address: str | None = None,
    explicitly_provided: Collection[str] = frozenset(),
    postgres_url: str = DF_POSTGRES_URL,
    postgres_port: int = DF_POSTGRES_PORT,
    postgres_database_name: str = DF_POSTGRES_DB,
    postgres_username: str = "",
    postgres_password: str = "",
    skip_service_upgrade: bool = False,
) -> InstallConfig:
    """Prompt the user for / apply CLI overrides to the remaining install values.

    Before prompting, restores a prior install's `port` via `_resolve_port()` (which has no prompt
    of its own to do this via a `default=`, unlike the other fields), then merges
    `context.resolved_template`'s config into the fields listed in `_MERGEABLE_FIELDS` via
    `_merge_template_config()`: an explicit CLI flag always wins, a value already configured by a
    prior install (found in `context.original_env_content`) is preserved next, and only then does
    the template's config value apply. See `_resolve_port()` and `_merge_template_config()`.

    Args:
        context: Read-only values gathered by :func:`inspect`, including any resolved --template.
        port: Published port to serve the DeepFellow Server from.
        otel_url: Existing Open Telemetry collector URL, if any.
        otel_local: Whether to install a local debug-only Open Telemetry collector.
        otel_collector_http_url: OTLP/HTTP URL of the external Open Telemetry collector, if any.
        infra_url: DeepFellow Infra URL to connect to.
        infra_api_key: DeepFellow Infra API key. If not given, falls back to the `DF_INFRA_API_KEY`
            recorded in a local `infra install`'s own `.env` (`DF_INFRA_DIRECTORY / ".env"`), same as
            `suite install` does; stays `None` if that's not found either. That fallback is applied
            after the template merge below, not before, so a discovered local key doesn't outrank
            a template's own `infra_api_key` - it's a last resort, below even the template. It is
            also skipped entirely when a prior server install's `.env` already has its own
            `DF_INFRA__API_KEY`, so the local fallback never overwrites an already-configured
            server's infra connection.
        docker_network: Requested docker network name.
        vectordb_active: Whether a vector database should be configured.
        vectordb_type: Requested vector database type.
        vectordb_url: Requested vector database connection URL.
        vectordb_database_name: Requested vector database database/collection name.
        vectordb_username: Requested vector database username.
        vectordb_password: Requested vector database password.
        embedding_model: Requested embedding model.
        embedding_size: Requested embedding size.
        embedding_sparse: Whether to use sparse embeddings.
        falkordb_active: Whether the Knowledge Graph's FalkorDB instance should be configured.
        falkordb_url: Requested FalkorDB connection host:port.
        falkordb_username: Requested FalkorDB username.
        falkordb_password: Requested FalkorDB password.
        nightshift_mode: Requested Nightshift worker operating mode ("always" or "shift").
            Nightshift/RabbitMQ are mandatory infrastructure - unlike FalkorDB, there is no
            active/inactive choice, only this mode.
        nightshift_start: Requested Nightshift worker start hour (HH:MM, host timezone),
            only used when nightshift_mode is "shift".
        nightshift_stop: Requested Nightshift worker stop hour (HH:MM, host timezone),
            only used when nightshift_mode is "shift".
        rabbitmq_url: Requested RabbitMQ connection host:port.
        rabbitmq_username: Requested RabbitMQ username.
        rabbitmq_password: Requested RabbitMQ password.
        local_image: Whether a locally built docker image is used.
        dev: Whether to expose internal service ports to the host.
        bind_address: Host address to publish the Server port on; `None` restores a prior install's
            value via `_resolve_bind_address()`, falling back to all interfaces.
        explicitly_provided: The subset of `_MERGEABLE_FIELDS` keys actually passed on the command
            line or via envvar for this invocation - see `_merge_template_config()`. Defaults to
            empty for callers outside a Typer invocation (e.g. tests), which means every field is
            treated as not explicit.
        postgres_url: Requested PostgreSQL `host:port`; anything but the default means an external one.
        postgres_port: Host port to publish a locally managed PostgreSQL on.
        postgres_database_name: Requested PostgreSQL database name.
        postgres_username: Requested PostgreSQL username.
        postgres_password: Requested PostgreSQL password.
        skip_service_upgrade: On a reinstall, keep the images the bundled services run instead of upgrading them.

    Returns:
        InstallConfig: The fully-resolved installation configuration.

    Raises:
        InstallError: If the bundled services can't be upgraded, or kept, as asked; see `resolve_service_upgrade()`.
    """
    directory = context.directory
    original_env_content = context.original_env_content
    template_config = context.resolved_template["config"] if context.resolved_template else {}
    port = _resolve_port(port, original_env_content, explicitly_provided)
    bind_address = _resolve_bind_address(bind_address, original_env_content)
    if is_all_interfaces(bind_address):
        echo.warning(ALL_INTERFACES_WARNING)

    merged, from_template, blocked_by_prior_value = _merge_template_config(
        template_config,
        original_env_content,
        {
            "port": port,
            "docker_network": docker_network,
            "infra_url": infra_url,
            "infra_api_key": infra_api_key,
            "vectordb_url": vectordb_url,
            "vectordb_database_name": vectordb_database_name,
            "embedding_model": embedding_model,
            "embedding_size": embedding_size,
            "vectordb_type": vectordb_type,
            "postgres_url": postgres_url,
            "postgres_database_name": postgres_database_name,
        },
        explicitly_provided,
    )
    for key in blocked_by_prior_value:
        echo.warning(f"Template's '{key}' config value is ignored because a prior install already configured it.")
    # A value already resolved - whether supplied by the template or restored from a prior
    # install - must not be re-asked for downstream; see _merge_template_config()'s Returns.
    already_resolved = from_template | blocked_by_prior_value
    port = merged["port"]
    docker_network = merged["docker_network"]
    infra_url = merged["infra_url"]
    infra_api_key = merged["infra_api_key"]
    vectordb_url = merged["vectordb_url"]
    vectordb_database_name = merged["vectordb_database_name"]
    embedding_model = merged["embedding_model"]
    embedding_size = merged["embedding_size"]
    vectordb_type = merged["vectordb_type"]
    # A prior install's value restored here only repeats what resolve_database() keeps anyway.
    postgres_url = merged["postgres_url"]
    postgres_database_name = merged["postgres_database_name"]
    # A prior-value restoration lands here as the raw .env/config.json string (see
    # _merge_template_config()'s Returns); a template-supplied or CLI-default value is already a
    # VectorDBTypeChoice, so this is a no-op in every other case.
    if not isinstance(vectordb_type, VectorDBTypeChoice):
        vectordb_type = VectorDBTypeChoice(vectordb_type)

    # Falls back to a local `infra install`'s own DF_INFRA_API_KEY only after the CLI flag/prior
    # server .env/template have all had a chance to supply one - done here, not before the merge
    # above, so a discovered local key isn't baked into values["infra_api_key"] and mistaken for
    # an explicit --infra-api-key flag there, which would silently (and without the warning every
    # other blocked field gets) block a template's own infra_api_key from ever applying. By this
    # point infra_api_key already holds a prior .env's value if the template declares an
    # infra_api_key key at all (see _merge_template_config()); the second condition below only
    # matters for a template that doesn't declare one, where nothing restores it here.
    if not infra_api_key and not _get_nested_env_value(original_env_content, ("df_infra", "api_key")):
        infra_api_key = env_get(DF_INFRA_DIRECTORY / ".env", "DF_INFRA_API_KEY", should_raise=False)
        if infra_api_key:
            echo.warning("No DeepFellow Infra API key provided; using the key from a local `infra install`'s .env.")

    echo.info("DeepFellow Server is communicating with DeepFellow Infra.")
    infra_env = configure_infra(
        infra_api_key,
        infra_url,
        original_env_content,
        force_provided_url="infra_url" in already_resolved,
        force_provided_api_key="infra_api_key" in already_resolved,
    )

    echo.info("DeepFellow Server might use a vector DB. If not provided some features will not work.")

    # Configure vector database
    is_custom_vector_db_server, vectordb_envs = configure_vector_db(
        infra_env["DF_INFRA__URL"],
        original_env_content,
        int(vectordb_active),
        vectordb_type.value,
        vectordb_url,
        vectordb_database_name,
        vectordb_username,
        vectordb_password,
        embedding_model,
        embedding_size,
        embedding_sparse,
        str(
            _get_nested_env_value(original_env_content, ("df_vector_database", "provider", "type"))
            or vectordb_type.value
        ),
        force_provided_type="vectordb_type" in already_resolved,
        force_provided_url="vectordb_url" in already_resolved,
        force_provided_database_name="vectordb_database_name" in already_resolved,
        force_provided_model="embedding_model" in already_resolved,
        force_provided_size="embedding_size" in already_resolved,
    )
    is_vectordb_active = vectordb_envs.get("DF_VECTOR_DATABASE__PROVIDER__ACTIVE") == "1"
    vectordb_type_str = vectordb_envs.get("DF_VECTOR_DATABASE__PROVIDER__TYPE", "")

    # A pre-existing install from before the MinIO -> SeaweedFS switch: SeaweedFS can't read
    # MinIO's on-disk format, so its data has to be migrated (or the old container kept) instead
    # of silently swapping the service and losing access to it. Resolved here rather than in
    # apply() - apply() is documented, and relied upon, as prompt-free ("config already resolved")
    # - so the keep-or-migrate decision is asked here and only acted on by apply(). Checked
    # immediately after the vector DB decision above - the earliest point at which it's even known
    # whether a legacy MinIO container is relevant - and before every other, unrelated install
    # prompt (docker network, PostgreSQL, metrics, OpenTelemetry, FalkorDB), so a user who needs to
    # stop the container first isn't made to answer those first.
    legacy_minio_service, keep_legacy_minio, legacy_minio_keep_confirmed = _resolve_legacy_minio_decision(
        directory, is_vectordb_active, vectordb_type_str, is_custom_vector_db_server
    )

    # Find out which docker network to use
    docker_network = echo.prompt(
        "Provide a docker network name",
        from_args=docker_network,
        original_default=DF_INFRA_DOCKER_NETWORK,
        default=original_env_content.get("df_infra_docker_subnet", docker_network),
        force_provided="docker_network" in already_resolved,
    )

    database = resolve_database(
        directory,
        DatabaseOptions(
            postgres_url=postgres_url,
            postgres_port=postgres_port,
            postgres_database_name=postgres_database_name,
            postgres_username=postgres_username,
            postgres_password=postgres_password,
        ),
        original_env_content,
    )

    original_metrics_username = original_env_content.get("df_metrics_username")
    original_metrics_password = original_env_content.get("df_metrics_password")

    if (
        original_metrics_username is not None
        and original_metrics_password is not None
        and echo.confirm("Would you like to keep the previously configured metrics credentials?", default=True)
    ):
        metrics_username = str(original_metrics_username)
        metrics_password = str(original_metrics_password)
    else:
        metrics_username = generate_password(8)
        metrics_password = generate_password(12)

    otel = configure_otel(directory, otel_url, original_env_content, otel_local, otel_collector_http_url)

    # The Knowledge Graph embeds with the vector DB's embedding model (a dense one is asked for instead if it's
    # sparse); without a vector DB, the CLI's default one. The server's config.json, which it reads instead of
    # `.env` after its first start, wins over both.
    server_graph = context.config_json_settings.get("graph")
    falkordb = configure_falkordb(
        falkordb_active,
        falkordb_url,
        falkordb_username,
        falkordb_password,
        str(vectordb_envs.get("DF_VECTOR_DATABASE__EMBEDDING__MODEL", DEFAULT_VECTOR_DATABASE["embedding"]["model"])),
        str(vectordb_envs.get("DF_VECTOR_DATABASE__EMBEDDING__SIZE", DEFAULT_VECTOR_DATABASE["embedding"]["size"])),
        original_env_content,
        server_graph if isinstance(server_graph, dict) else None,
    )

    nightshift = configure_nightshift(
        nightshift_mode,
        nightshift_start,
        nightshift_stop,
        rabbitmq_url,
        rabbitmq_username,
        rabbitmq_password,
        original_env_content,
        force_provided_mode="nightshift_mode" in explicitly_provided,
    )

    config = InstallConfig(
        directory=directory,
        port=port,
        image=context.image,
        docker_network=docker_network,
        log_level=context.log_level,
        plugins_setup=context.plugins_setup,
        metrics_username=metrics_username,
        metrics_password=metrics_password,
        database=database,
        infra_env=infra_env,
        vectordb_envs=vectordb_envs,
        is_vectordb_active=is_vectordb_active,
        is_custom_vector_db_server=is_custom_vector_db_server,
        vectordb_type=vectordb_type_str,
        otel=otel,
        falkordb=falkordb,
        nightshift=nightshift,
        local_image=local_image,
        dev=dev,
        legacy_minio_service=legacy_minio_service,
        keep_legacy_minio=keep_legacy_minio,
        legacy_minio_keep_confirmed=legacy_minio_keep_confirmed,
        bind_address=bind_address,
        upgrade_bundled_services=not skip_service_upgrade,
    )
    # Last: which bundled services stay local is known only once every service is decided.
    resolve_service_upgrade(config)
    return config


# Backing services Nightshift needs before it starts, exactly like the server: its own boot
# sequence (init_vectordb()/init_db()/init_graph_service()) is the server's, and it consumes from
# RabbitMQ. Without the dependency it crashes if it comes up first, then self-heals via `restart`.
# An external service has no entry in the server's `depends_on`, so it gets none here either.
NIGHTSHIFT_BACKING_SERVICES = ("rabbitmq", "qdrant", "milvus", "mongo", "postgres", "falkordb")


def build_nightshift_service(server_service: dict[str, Any]) -> dict[str, Any]:
    """Build the `nightshift` compose service from the finished `server` service.

    Nightshift runs the server image with the server's environment (plus its metrics host) so the
    two can't drift apart - both create config.json from their env on first boot. It mounts only
    the server's storage (files to process, the doc-chunker cache, config.json) and CA trust bundle,
    never plugins or the server's TLS key in `/ssl`.

    Args:
        server_service: The `server` service as it is (or will be) written to compose.yaml.

    Returns:
        The `nightshift` service definition.
    """
    nightshift: dict[str, Any] = deepcopy(DOCKER_COMPOSE_NIGHTSHIFT["nightshift"])
    nightshift["environment"] = [*server_service.get("environment", []), *nightshift["environment"]]
    nightshift["volumes"] = [
        volume
        for volume in server_service.get("volumes", [])
        if volume.endswith((":/app/storage", f":{CA_TRUST_CONTAINER_DIR}:ro"))
    ]
    if "networks" in server_service:
        nightshift["networks"] = deepcopy(server_service["networks"])
    depends_on = {
        name: deepcopy(condition)
        for name, condition in server_service.get("depends_on", {}).items()
        if name in NIGHTSHIFT_BACKING_SERVICES
    }
    if depends_on:
        nightshift["depends_on"] = depends_on
    if "pull_policy" in server_service:
        nightshift["pull_policy"] = server_service["pull_policy"]
    return nightshift


def _store_default_server_url(server_url: str, previous_url: str | None) -> None:
    """Store `server_url` as the CLI's default Server URL unless another server's URL is set.

    Commands calling the Server API (organization, project, ...) read the URL from the CLI config,
    so without it a fresh install would make them prompt for it, or abort under --non-interactive.
    A stored URL equal to this install's previous one is updated, so a reinstall on another port or
    bind address doesn't leave it pointing at a dead server. Any other stored URL (e.g. a remote
    server picked by `server login`) is never overwritten.

    Args:
        server_url: URL of the just-installed local server, as written to its `.env`.
        previous_url: `DF_SERVER_URL` from this install's `.env` before it was rewritten, if any.
    """
    stored_url = state.cli_config.get("df_server_url")
    if stored_url and stored_url != previous_url:
        return
    env_set(state.cli_config_file, "DF_SERVER_URL", server_url, should_raise=False, docker_note=False)
    state.cli_config["df_server_url"] = server_url


@contextmanager
def _reraise_os_error(action: str, path: Path) -> Iterator[None]:
    """Report an `OSError` raised while acting on `path` (re-raised in debug mode, otherwise exits).

    Args:
        action: Verb for the error message, e.g. "write" or "create".
        path: The file or directory being acted on.
    """
    try:
        yield
    except OSError as exc:
        echo.error(f"Unable to {action} {path.as_posix()}: {exc}.")
        reraise_if_debug(exc)


def _keep_legacy_minio(
    config: InstallConfig, services: dict[str, Any], volumes: dict[str, None], old_minio_service: dict[str, Any]
) -> None:
    """Swap the fresh SeaweedFS default back out for the legacy MinIO container being kept.

    Mutates `services` and `volumes` in place.
    """
    # Re-checked: a failed migration may have wiped the real volume and left the only copy in a temp volume.
    try:
        ensure_no_orphaned_migration_volume(config.directory)
    except DockerError as exc:
        echo.error(f"Unable to keep the existing MinIO container: {exc}")
        reraise_if_debug(exc)
    # Milvus must point at the kept container, which is still named "minio".
    del services["seaweedfs"]
    del volumes["seaweedfs"]
    volumes["minio"] = None
    milvus_depends_on = services["milvus"]["depends_on"]
    milvus_depends_on["minio"] = milvus_depends_on.pop("seaweedfs")
    services["milvus"]["environment"] = [
        "MINIO_ADDRESS=minio:9000" if env.startswith("MINIO_ADDRESS=") else env
        for env in services["milvus"]["environment"]
    ]
    services["minio"] = deepcopy(old_minio_service)
    services["minio"]["pull_policy"] = "never"
    # The label lets a later reinstall skip the "container is running" check; the CONFIRMED one also silences the
    # prompt, so it is set only for a deliberate choice, never for the --non-interactive default.
    was_already_confirmed = MIGRATION_SKIPPED_LABEL_CONFIRMED in (old_minio_service.get("labels") or [])
    # From `config`, not `state`: a replayed config (`suite install --resume`) may run with other flags.
    is_confirmed_decision = was_already_confirmed or config.legacy_minio_keep_confirmed
    labels = [MIGRATION_SKIPPED_LABEL]
    if is_confirmed_decision:
        labels.append(MIGRATION_SKIPPED_LABEL_CONFIRMED)
    services["minio"]["labels"] = labels
    if is_confirmed_decision:
        echo.warning(
            "Keeping the existing MinIO container. This choice is remembered - "
            "future installs won't re-offer the migration prompt while this image "
            f"stays cached locally. To migrate later, remove the "
            f"'{MIGRATION_SKIPPED_LABEL_CONFIRMED}' label from the 'minio' service "
            "in compose.yaml and run install again."
        )
    else:
        echo.warning(
            "Keeping the existing MinIO container for this install only - re-run "
            "interactively, or with `--yes`, to migrate its data to SeaweedFS."
        )


def _add_milvus_services(
    config: InstallConfig, services: dict[str, Any], volumes: dict[str, None], depends_on: dict[str, Any]
) -> None:
    """Add the default Milvus stack to the compose services, handling a pre-existing legacy MinIO install.

    Mutates `services`, `volumes` and `depends_on` in place. May migrate the legacy MinIO data to SeaweedFS.
    """
    services.update(deepcopy(DOCKER_COMPOSE_MILVUS))
    volumes.update({"milvus": None, "etcd": None, "seaweedfs": None})
    depends_on.update({"milvus": {"condition": "service_healthy"}})

    # resolve() already asked keep-or-migrate for a legacy MinIO; apply() must stay prompt-free and only acts on it.
    # Re-read from disk, not from `config.legacy_minio_service`: a replayed config may be stale, and writing it back
    # would put the legacy image over a compose.yaml that was migrated or edited since.
    old_minio_service = find_legacy_minio_service(config.directory)
    if old_minio_service is None:
        if config.legacy_minio_service is not None:
            echo.debug(
                "Legacy MinIO service no longer present in compose.yaml (already "
                "migrated or manually edited) - skipping the keep/migrate replay."
            )
    elif config.keep_legacy_minio:
        _keep_legacy_minio(config, services, volumes, old_minio_service)
    else:
        try:
            # `force=True`: migration is certain, so a stale MIGRATION_SKIPPED_LABEL must not skip the running check.
            ensure_legacy_minio_not_running(config.directory, old_minio_service, force=True)
            migrate_minio_data_to_seaweedfs(config.directory, config.docker_network, old_minio_service)
        except DockerError as exc:
            echo.error(f"Failed to migrate MinIO data to SeaweedFS: {exc}")
            reraise_if_debug(exc)

    # Written here, not in resolve(), so a self-healing repair (which skips resolve()) recreates it too.
    # Skipped when the legacy MinIO is kept, because "seaweedfs" is then removed from `services`.
    if "seaweedfs" in services and services["seaweedfs"]["image"].startswith("chrislusf/seaweedfs"):
        seaweedfs_s3_config_path = config.directory / "seaweedfs_s3_config.json"
        with _reraise_os_error("write", seaweedfs_s3_config_path):
            seaweedfs_s3_config_path.write_text(SEAWEEDFS_S3_CONFIG)


def _upgrade_existing_services(config: InstallConfig) -> UpgradePlan | None:
    """Upgrade the bundled services that already hold data, as `resolve()` decided; their plan, `None` if skipped.

    Planned again from the files rather than taken from `resolve()`: a replayed config (`suite install --resume`)
    may be stale, a finished upgrade plans nothing, and an unfinished one continues. Every service it touches is
    left stopped, and so is DeepFellow Server: a reinstall starts nothing.

    Raises:
        InstallError: If the upgrade is refused, stops, or its images can't be pulled; or an unfinished upgrade would
            be skipped.
    """
    if not config.upgrade_bundled_services:
        if unfinished_upgrade(config.directory) is not None:
            raise _skipped_unfinished_upgrade(config.directory)
        return None
    try:
        plan = plan_service_upgrade(config.directory, local_bundled_services(config), include_mongo=False)
        if not plan.changes:
            return plan
        check_space(plan, DF_SERVER_SNAPSHOT_DIRECTORY, snapshot_dir_option=False)
        changed = upgrade_services(config.directory, plan, DF_SERVER_SNAPSHOT_DIRECTORY, leave_running=False)
    except ServiceUpgradeError as exc:
        raise InstallError(str(exc)) from exc
    if not changed and plan.groups:
        # The new compose.yaml would put the bundled images straight on the old data. Without data to upgrade (only
        # re-pinned or empty services) the reinstall pulls the images itself.
        raise InstallError(
            "The images of the bundled services couldn't be pulled, so they can't be upgraded. Nothing was changed; "
            "fix the cause and reinstall again, or pass --skip-service-upgrade to keep the images they run."
        )
    return plan


def _use_bundled_images(services: dict[str, Any]) -> None:
    """Give the bundled services the images this CLI bundles, whatever a stored config (suite state) says."""
    for name, bundled in BUNDLED_SERVICES.items():
        if name in services:
            services[name]["image"] = bundled.path[-1]


def _keep_installed_images(services: dict[str, Any], old_services: dict[str, Any], plan: UpgradePlan | None) -> None:
    """Put back the images of the bundled services the reinstall doesn't upgrade.

    Skipped (`plan` is `None`): every bundled service keeps the image it runs. Otherwise those the plan keeps (newer,
    custom, or a version or data mount the upgrade can't handle) get the image it decided, e.g. pinned to its digest.
    """
    if plan is None:
        for name in BUNDLED_SERVICES:
            if name not in services or name not in old_services or not old_services[name].get("image"):
                continue
            image = str(old_services[name]["image"])
            if image != services[name]["image"]:
                services[name]["image"] = image
                echo.warning(
                    f"Kept {name} on {image} (--skip-service-upgrade); `deepfellow server update` offers its upgrade."
                )
        return
    for service in plan.services:
        if service.service in services and service.action in _KEPT_ACTIONS:
            services[service.service]["image"] = service.final_image


def _carry_over_milvus_mq_type(services: dict[str, Any], old_services: dict[str, Any]) -> None:
    """Keep the message queue Milvus used: it can't switch it on existing data."""
    if "milvus" not in services or "milvus" not in old_services:
        return
    old_environment = old_services["milvus"].get("environment") or []
    if isinstance(old_environment, dict):
        old_environment = [f"{key}={value}" for key, value in old_environment.items()]
    old_entry = next((str(entry) for entry in old_environment if str(entry).startswith("MQ_TYPE=")), None)
    environment = services["milvus"]["environment"]
    if old_entry is None:
        services["milvus"]["environment"] = [entry for entry in environment if not entry.startswith("MQ_TYPE=")]
        echo.warning("The milvus service set no MQ_TYPE, so it still sets none: Milvus keeps its default queue.")
        return
    services["milvus"]["environment"] = [old_entry if entry.startswith("MQ_TYPE=") else entry for entry in environment]


def _add_database(
    config: InstallConfig,
    shared_envs: list[str],
    services: dict[str, Any],
    volumes: dict[str, None],
    depends_on: dict[str, Any],
) -> None:
    """Add the install's PostgreSQL: its envs and, when local, its service and volume.

    Mutates the arguments in place.
    """
    shared_envs.extend(DOCKER_COMPOSE_SERVER_POSTGRES_ENVS)
    if config.database.local:
        services.update(deepcopy(DOCKER_COMPOSE_POSTGRES))
        volumes["postgres"] = None
        depends_on["postgres"] = {"condition": "service_healthy"}


def apply(config: InstallConfig, will_auto_start: bool = False) -> None:  # noqa: C901
    """Create the docker network, write the .env/compose files, and pull the image.

    Purely programmatic: no prompts, so it does not leave a half-configured
    installation behind if an earlier phase (:func:`resolve`) was interrupted. On a reinstall, the bundled
    services that hold data are first upgraded on the old files (see `_upgrade_existing_services()`).

    Args:
        config: The fully-resolved installation configuration.
        will_auto_start: Whether the caller is about to start server itself right after (a
            template with post_start_actions) - changes the success message so it doesn't tell
            the user to run `server start` when that's about to happen automatically.
    """
    # First, so an unusable CA stops the install before anything else is written
    write_ca_trust_bundle(config.directory)

    # Create the network if needed
    ensure_network(config.docker_network)

    # Before .env and compose.yaml are rewritten, which the upgrade still runs the old services with, and before the
    # MinIO data is moved into SeaweedFS, which the upgrade backs up with Milvus.
    upgrade_plan = _upgrade_existing_services(config)
    old_services: dict[str, Any] = (
        load_compose_file(config.directory / DOCKER_COMPOSE_CONFIG_FILENAME).get("services") or {}
    )

    server_url = local_url(config.port, config.bind_address)
    previous_url = read_env_file_to_dict(config.directory / ".env").get("df_server_url")
    save_env_file(
        config.directory / ".env",
        {
            "DF_SERVER_PORT": config.port,
            "DF_SERVER_BIND_ADDRESS": config.bind_address,
            "DF_SERVER_URL": server_url,
            "DF_SERVER_IMAGE": config.image,
            "DF_INFRA_DOCKER_SUBNET": config.docker_network,
            "DF_METRICS_USERNAME": config.metrics_username,
            "DF_METRICS_PASSWORD": config.metrics_password,
            "DF_LOG_LEVEL": config.log_level,
            "DF_PLUGINS_SETUP": config.plugins_setup,
            **config.database.envs,
            **config.infra_env,
            **config.vectordb_envs,
            **config.otel.envs,
            **config.falkordb.envs,
            **config.nightshift.envs,
        },
        # PostgreSQL only: no MongoDB variables reach the server.
        remove=MONGO_ENV_KEYS,
    )
    # Right after `.env`, not at the end: a failed install already left the new URL in `.env`,
    # so a retry could no longer recognise the stored URL as this install's previous one.
    _store_default_server_url(server_url, previous_url if isinstance(previous_url, str) else None)

    volumes: dict[str, None] = {}
    services: dict[str, Any] = {}
    depends_on: dict[str, Any] = {}
    compose_server = deepcopy(DOCKER_COMPOSE_SERVER)
    # Built once and given to both `server` and `nightshift` - see DOCKER_COMPOSE_SERVER_BASE_ENVS.
    shared_envs = list(DOCKER_COMPOSE_SERVER_BASE_ENVS)

    if config.is_vectordb_active:
        shared_envs.extend(DOCKER_COMPOSE_SERVER_VECTOR_DB_ENVS)
        if config.vectordb_type == "milvus":
            shared_envs.extend(DOCKER_COMPOSE_SERVER_VECTOR_DB_MILVUS_ENVS)

        # Add vector database docker compose definitions if user did not provide custom fields
        if not config.is_custom_vector_db_server:
            if config.vectordb_type == "qdrant":
                services.update(deepcopy(DOCKER_COMPOSE_QDRANT))
                volumes.update({"qdrant_data": None})
                depends_on.update({"qdrant": {"condition": "service_started"}})
            else:
                _add_milvus_services(config, services, volumes, depends_on)

            echo.info(f"A default {config.vectordb_type.capitalize()} setup is created.")

    _add_database(config, shared_envs, services, volumes, depends_on)

    for api_endpoint_key in config.infra_env:
        shared_envs.append(api_endpoint_key + "=${" + api_endpoint_key + "}")

    if config.otel.docker_compose:
        services.update(deepcopy(config.otel.docker_compose))
        depends_on["otel-collector"] = {"condition": "service_started"}

    if config.otel.collector_config is not None:
        # Written here, not by resolve(), so a self-healing repair (which reuses a config already
        # resolved earlier) recreates this bind-mount source too.
        otel_config_file = config.directory / "otel-collector-config.yaml"
        save_compose_file(
            config.otel.collector_config,
            otel_config_file,
            quiet=True,
            file_info="Open Telemetry collector configuration",
        )
        echo.warning(
            f"Open Telemetry configuration stored in file:\n{otel_config_file}\n"
            "Please review its content before starting the DeepFellow Server."
        )

    if config.falkordb.docker_compose:
        services.update(deepcopy(config.falkordb.docker_compose))
        volumes["falkordb_data"] = None
        depends_on["falkordb"] = {"condition": "service_healthy"}

    if config.falkordb.envs.get("DF_GRAPH__ENABLED") == "true":
        shared_envs.extend(DOCKER_COMPOSE_SERVER_FALKORDB_ENVS)

    # Nightshift/RabbitMQ are mandatory infrastructure - unlike the other optional backing services
    # above, the worker service itself is always added, not gated behind an active/inactive check.
    if config.nightshift.docker_compose:
        services.update(deepcopy(config.nightshift.docker_compose))
        volumes["rabbitmq_data"] = None
        depends_on["rabbitmq"] = {"condition": "service_healthy"}

    shared_envs.extend(DOCKER_COMPOSE_SERVER_RABBITMQ_ENVS)

    if config.otel.envs.get("DF_OTEL_TRACING_ENABLED") == "true" and config.otel.envs.get(
        "DF_OTEL_EXPORTER_OTLP_ENDPOINT"
    ):
        shared_envs.append("DF_OTEL_EXPORTER_OTLP_ENDPOINT=${DF_OTEL_EXPORTER_OTLP_ENDPOINT}")
        shared_envs.append("DF_OTEL_TRACING_ENABLED=${DF_OTEL_TRACING_ENABLED}")

    # Independent of tracing: the server forwards telemetry of other applications here.
    if config.otel.envs.get("DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT"):
        shared_envs.append("DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT=${DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT}")

    if not config.is_vectordb_active:
        shared_envs = [env for env in shared_envs if not env.startswith("DF_VECTOR_DATABASE__") or "ACTIVE" in env]

    compose_server["server"]["environment"] = shared_envs

    if depends_on:
        compose_server["server"]["depends_on"] = depends_on

    if config.local_image:
        compose_server["server"]["pull_policy"] = "never"

    services.update(compose_server)

    for _, service in services.items():
        add_network_to_service(service, config.docker_network)

    # Create directories for plugins and storage so Docker never has to auto-create these
    # bind-mount sources itself (which it would do as root, breaking later writes as this user).
    plugins_directory = config.directory / "plugins"
    with _reraise_os_error("create", plugins_directory):
        plugins_directory.mkdir(exist_ok=True)
    with _reraise_os_error("create", DF_SERVER_STORAGE_DIRECTORY):
        DF_SERVER_STORAGE_DIRECTORY.mkdir(parents=True, exist_ok=True)

    storage_volume = f"{DF_SERVER_STORAGE_DIRECTORY}:/app/storage"
    services["server"]["volumes"] = [
        storage_volume,
        f"{plugins_directory.as_posix()}:/app/plugins",
        ca_trust_volume(config.directory),
    ]
    # Built last, from the finished server service (env, storage mount, network, depends_on,
    # pull_policy) - the same builder `server update` uses to add Nightshift to an older install.
    services["nightshift"] = build_nightshift_service(services["server"])

    if config.dev:
        expose_ports_to_host(services)
        echo.warning("Dev mode: internal service ports are exposed to the host. Do not use in production.")

    _use_bundled_images(services)
    _keep_installed_images(services, old_services, upgrade_plan)
    _carry_over_milvus_mq_type(services, old_services)

    save_compose_file(
        {"services": services, "volumes": volumes, "networks": {config.docker_network: {"external": True}}},
        config.directory / DOCKER_COMPOSE_CONFIG_FILENAME,
    )
    # compose.yaml itself now reflects the migration (or never named a legacy MinIO service to
    # begin with), so the marker that covered the gap between a successful migration and this
    # write is no longer needed - see `migrate_minio_data_to_seaweedfs()`.
    clear_migration_marker(config.directory)

    # Reconciles the systemd timers to match the resolved mode/schedule - so choosing `shift` at
    # install time actually creates working timers here, not only via a later `server nightshift
    # mode`. Runs after compose.yaml is written, so a timer never points at a missing or stale one.
    # Safe to call unconditionally (idempotent, and a no-op when mode is `always`) - see
    # deepfellow.server.utils.systemd.reconcile_nightshift_schedule.
    reconcile_nightshift_schedule(
        config.directory,
        config.nightshift.envs.get("DF_NIGHTSHIFT_MODE", DEFAULT_NIGHTSHIFT_MODE),
        config.nightshift.envs.get("DF_NIGHTSHIFT_START", ""),
        config.nightshift.envs.get("DF_NIGHTSHIFT_STOP", ""),
    )

    try:
        run(["docker", "compose", "pull"], config.directory, raises=DockerError)
    except DockerError as exc:
        echo.error(f"Failed to pull docker image(s): {exc}\nCheck registry access, credentials, and disk space.")
        reraise_if_debug(exc)
    start_hint = (
        "Starting it now to run the template's post-start actions."
        if will_auto_start
        else "To start the docker image - `deepfellow server start`."
    )
    echo.success(f"DeepFellow Server Installed.\n{start_hint}\nFor info about installation - `deepfellow server info`.")


@translate_to_install_error
def _prepare_post_start_action(action: PostStartAction) -> Callable[[], Any]:
    """Run a post-start action's ask/build phase, returning its apply phase as a callable.

    `server.create_admin`'s build phase only resolves admin credentials, prompting for whichever of
    name/email/password the action didn't supply - unlike infra's service-spec field prompts, it
    needs nothing from the already-started server, so it is hoisted here in full and only the
    account creation itself is left to the returned callable. Any other action is deferred whole to
    the returned callable and dispatched as one, exactly as before.

    Args:
        action: The post-start action to prepare, with its kwargs already finalized by the caller.

    Returns:
        A zero-argument callable performing `action`'s apply phase.

    Raises:
        InstallError: If the action's build phase fails (translated from typer.Exit and friends by
            the decorator).
    """
    if action["function"] == "server.create_admin":
        kwargs = dict(action["kwargs"])
        name, email, password = resolve_admin_creds(
            kwargs.pop("name", None), kwargs.pop("email", None), kwargs.pop("password", None)
        )
        apply_phase: Callable[[], Any] = partial(apply_admin, name=name, email=email, password=password, **kwargs)
    else:
        apply_phase = partial(dispatch_post_start_action, action)

    # The apply pass reports one InstallError per action; without this, a typer.Exit raised by a
    # worker called directly (rather than through dispatch_post_start_action, which translates it
    # itself) would escape to install()'s own @translate_to_install_error and lose that context.
    return translate_to_install_error(apply_phase)


def _run_post_start_actions(
    post_start_actions: list[PostStartAction],
    directory: Path,
    admin_name: str | None,
    admin_email: str | None,
    admin_password: str | None,
) -> None:
    """Run a template's post-start actions: every action's ask phase first, then every apply phase.

    Args:
        post_start_actions: The resolved template's post-start actions, run in list order. Their
            kwargs are finalized in place (see the `server.create_admin` handling below).
        directory: The directory actually installed to, forced onto every `server.create_admin`
            action in place of whatever the template guessed.
        admin_name: CLI-provided admin name override, if any.
        admin_email: CLI-provided admin email override, if any.
        admin_password: CLI-provided admin password override, if any.

    Raises:
        typer.Exit: If any action's build or apply phase fails. Under `--debug`, the originating
            exception is re-raised instead.
    """
    total = len(post_start_actions)

    # Ask-phase pass: this loop itself only finalizes each action's kwargs (no prompting) and then
    # hands it to _prepare_post_start_action(), which does the asking - so every action is asked
    # about before any of them is applied, and a failure partway through the apply pass below never
    # wastes an answer the user has yet to give. Nothing asked for here needs the already-started
    # server, unlike infra's service-spec field prompts, so this reaches full ask-before-apply.
    apply_phases: list[Callable[[], Any]] = []
    for index, action in enumerate(post_start_actions, start=1):
        # A server.create_admin action's "directory" kwarg must target the directory actually
        # installed to, not whatever a template guessed (the built-in "suite" template bakes
        # it to the default DF_SERVER_DIRECTORY, which is wrong whenever --directory overrides
        # it). Scoped to server.create_admin, like _coerce_directory() and
        # _validate_non_interactive_post_start_actions(), so a future action type without a
        # "directory" kwarg isn't silently handed one it never asked for.
        if action["function"] == "server.create_admin":
            template_directory = action["kwargs"].get("directory")
            if template_directory is not None and template_directory != directory:
                echo.warning(
                    f"Post-start action {index}/{total} ('{action['function']}') set its own "
                    f"'directory' ({template_directory}); overriding it with the actually-installed "
                    f"server's directory ({directory})."
                )
            action["kwargs"]["directory"] = directory
            action["kwargs"].update(resolve_admin_kwargs(action["kwargs"], admin_name, admin_email, admin_password))
        try:
            apply_phases.append(_prepare_post_start_action(action))
        except InstallError as exc:
            echo.error(
                f"Post-start action {index}/{total} ('{action['function']}') could not be prepared: {exc}\n"
                "Server is already installed and running; no post-start action has run yet."
            )
            reraise_if_debug(exc)
        except Exception as exc:
            # See the apply pass below for why a second, broader handler is needed.
            echo.error(
                f"Post-start action {index}/{total} ('{action['function']}') could not be prepared "
                f"due to an unexpected failure: {exc}\n"
                "Server is already installed and running; no post-start action has run yet."
            )
            reraise_if_debug(exc)

    # Apply-phase pass: no prompting left, only the actions' actual effects.
    for index, (action, apply_phase) in enumerate(zip(post_start_actions, apply_phases, strict=True), start=1):
        try:
            apply_phase()
        except InstallError as exc:
            echo.error(
                f"Post-start action {index}/{total} ('{action['function']}') failed: {exc}\n"
                f"Server is already installed and running; {index - 1} of {total} action(s) "
                "completed before this failure."
            )
            reraise_if_debug(exc)
        except Exception as exc:
            # An apply phase only translates typer.Exit/BadParameter/Docker/OSError failures
            # into InstallError (see deepfellow.common.exceptions.translate_to_install_error);
            # any other exception type propagates unmodified. Catch it here too, so a future
            # post-start action that raises outside that translated set still gets the same
            # operator-facing message instead of a bare traceback.
            echo.error(
                f"Post-start action {index}/{total} ('{action['function']}') failed unexpectedly: {exc}\n"
                f"Server is already installed and running; {index - 1} of {total} action(s) "
                "completed before this failure."
            )
            reraise_if_debug(exc)


@translate_to_install_error
def install(
    directory: Path = DF_SERVER_DIRECTORY,
    port: int = DF_SERVER_PORT,
    bind_address: str | None = None,
    image: str | None = None,
    local_image: bool = False,
    skip_version_check: bool = False,
    otel_url: str | None = None,
    otel_local: bool = False,
    otel_collector_http_url: str | None = None,
    infra_url: str = DF_INFRA_URL,
    infra_api_key: str | None = None,
    docker_network: str = DF_INFRA_DOCKER_NETWORK,
    postgres_url: str = DF_POSTGRES_URL,
    postgres_port: int = DF_POSTGRES_PORT,
    postgres_database_name: str = DF_POSTGRES_DB,
    postgres_username: str = "",
    postgres_password: str = "",
    vectordb_active: bool = bool(DEFAULT_VECTOR_DATABASE["provider"]["active"]),
    vectordb_type: VectorDBTypeChoice = VectorDBTypeChoice(DEFAULT_VECTOR_DATABASE_TYPE),
    vectordb_url: str = DEFAULT_VECTOR_DATABASE["provider"]["url"],
    vectordb_database_name: str = MILVUS_DATABASE["provider"]["db"],
    vectordb_username: str = "",
    vectordb_password: str = "",
    embedding_model: str = DEFAULT_VECTOR_DATABASE["embedding"]["model"],
    embedding_size: str = DEFAULT_VECTOR_DATABASE["embedding"]["size"],
    embedding_sparse: bool = False,
    falkordb_active: bool = False,
    falkordb_url: str = DF_FALKORDB_URL,
    falkordb_username: str = "",
    falkordb_password: str = "",
    nightshift_mode: str = DEFAULT_NIGHTSHIFT_MODE,
    nightshift_start: str = "",
    nightshift_stop: str = "",
    rabbitmq_url: str = DF_RABBITMQ_URL,
    rabbitmq_username: str = "",
    rabbitmq_password: str = "",
    force_install: bool = False,
    dev: bool = False,
    template: str | None = None,
    admin_name: str | None = None,
    admin_email: str | None = None,
    admin_password: str | None = None,
    skip_service_upgrade: bool = False,
    explicitly_provided: Collection[str] = frozenset(),
) -> None:
    """Install DeepFellow Server with docker."""
    if otel_local and otel_url:
        echo.error("--otel-local and --otel-url are mutually exclusive; pass only one.")
        raise typer.Exit(1)
    if otel_local and otel_collector_http_url:
        echo.error(
            "--otel-local and --otel-collector-http-url are mutually exclusive; "
            "the local collector always uses its own OTLP/HTTP url."
        )
        raise typer.Exit(1)

    echo.info("Installing DeepFellow Server.")

    context = inspect(
        directory=directory,
        image=image,
        local_image=local_image,
        force_install=force_install,
        template=template,
        admin_name=admin_name,
        admin_email=admin_email,
        admin_password=admin_password,
        skip_version_check=skip_version_check,
    )

    config = resolve(
        context,
        port=port,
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
        nightshift_mode=nightshift_mode,
        nightshift_start=nightshift_start,
        nightshift_stop=nightshift_stop,
        rabbitmq_url=rabbitmq_url,
        rabbitmq_username=rabbitmq_username,
        rabbitmq_password=rabbitmq_password,
        local_image=local_image,
        dev=dev,
        bind_address=bind_address,
        explicitly_provided=explicitly_provided,
        postgres_url=postgres_url,
        postgres_port=postgres_port,
        postgres_database_name=postgres_database_name,
        postgres_username=postgres_username,
        postgres_password=postgres_password,
        skip_service_upgrade=skip_service_upgrade,
    )

    post_start_actions = context.resolved_template["post_start_actions"] if context.resolved_template else []
    apply(config, will_auto_start=bool(post_start_actions))

    if post_start_actions:
        try:
            start_server(config.directory)
        except (DockerNetworkError, typer.Exit) as exc:
            reason = str(exc) if isinstance(exc, DockerNetworkError) else "see console output above for details."
            echo.error(f"Failed to start server for template post start actions: {reason}")
            reraise_if_debug(exc)

        _run_post_start_actions(post_start_actions, config.directory, admin_name, admin_email, admin_password)
