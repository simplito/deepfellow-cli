# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for configure_otel, configure_embedding, configure_infra and configure_milvus_specific_fields."""

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.common.config import env_to_dict
from deepfellow.common.defaults import (
    ALLOWED_VECTOR_DB_TYPES,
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
    DF_POSTGRES_URL,
    DF_RABBITMQ_PORT,
    DF_RABBITMQ_URL,
    DOCKER_COMPOSE_FALKORDB,
    DOCKER_COMPOSE_OTEL_COLLECTOR,
    DOCKER_COMPOSE_RABBITMQ,
    MILVUS_DATABASE,
    QDRANT_DATABASE,
    SPARSE_EMBEDDING_MODEL,
    SPARSE_EMBEDDING_SIZE,
)
from deepfellow.common.docker import DockerError
from deepfellow.common.state import state
from deepfellow.common.validation import (
    validate_connection_string,
    validate_rabbitmq_credential,
    validate_truthy,
    validate_url,
    validate_username,
)
from deepfellow.server.utils.configure import (
    _resolve_postgres_volume_conflict,
    ask_otel_collector_http_url,
    configure_embedding,
    configure_falkordb,
    configure_graph_models,
    configure_infra,
    configure_milvus_specific_fields,
    configure_nightshift,
    configure_otel,
    configure_postgres,
    configure_vector_db,
    external_rabbitmq_envs,
    is_custom_falkordb,
    is_custom_rabbitmq,
    is_custom_vectordb,
    local_rabbitmq_envs,
    should_use_falkordb,
    should_use_vector_db,
)


@pytest.fixture
def tmp_directory(tmp_path):
    return tmp_path


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_embedding_sparse_flag_skips_choice_and_prompts(mock_echo):
    result = configure_embedding("http://infra:8086", {}, "", "", embedding_sparse=True)

    assert result["model"] == SPARSE_EMBEDDING_MODEL
    assert result["size"] == SPARSE_EMBEDDING_SIZE
    assert result["active"] == 1
    assert result["endpoint"] == "http://infra:8086"
    assert mock_echo.choice.call_count == 0
    assert mock_echo.prompt.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_embedding_sparse_returns_fixed_model_and_size(mock_echo):
    mock_echo.choice.return_value = "sparse"

    result = configure_embedding("http://infra:8086", {}, "", "")

    assert result["model"] == SPARSE_EMBEDDING_MODEL
    assert result["size"] == SPARSE_EMBEDDING_SIZE
    assert result["active"] == 1
    assert result["endpoint"] == "http://infra:8086"
    assert mock_echo.prompt.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_embedding_dense_prompts_for_model_and_size(mock_echo):
    mock_echo.choice.return_value = "dense"
    mock_echo.prompt.side_effect = ["my-model", "512"]

    result = configure_embedding("http://infra:8086", {}, "", "")

    assert result["model"] == "my-model"
    assert result["size"] == "512"
    assert result["active"] == 1
    assert result["endpoint"] == "http://infra:8086"
    assert mock_echo.prompt.call_count == 2


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_embedding_reconfigure_sparse_defaults_to_sparse_type(mock_echo):
    mock_echo.choice.return_value = "sparse"
    original_env = {"df_vector_database": {"embedding": {"model": SPARSE_EMBEDDING_MODEL}}}

    configure_embedding("http://infra:8086", original_env, "", "")

    assert mock_echo.choice.call_count == 1
    assert mock_echo.choice.call_args == mock.call(
        "Choose embedding type",
        choices=["dense", "sparse"],
        default="sparse",
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_embedding_reconfigure_dense_defaults_to_dense_type(mock_echo):
    mock_echo.choice.return_value = "dense"
    mock_echo.prompt.side_effect = ["mxbai-embed-large", "1024"]
    original_env = {"df_vector_database": {"embedding": {"model": "mxbai-embed-large"}}}

    configure_embedding("http://infra:8086", original_env, "", "")

    assert mock_echo.choice.call_count == 1
    assert mock_echo.choice.call_args == mock.call(
        "Choose embedding type",
        choices=["dense", "sparse"],
        default="dense",
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_embedding_reconfigure_dense_prompts_default_from_existing_env(mock_echo):
    mock_echo.choice.return_value = "dense"
    mock_echo.prompt.side_effect = ["custom-model", "768"]
    original_env = {"df_vector_database": {"embedding": {"model": "custom-model", "size": "768"}}}

    configure_embedding("http://infra:8086", original_env, "", "")

    model_call, size_call = mock_echo.prompt.call_args_list
    assert model_call == mock.call(
        "Provide the model for embedding",
        from_args="",
        original_default=DEFAULT_VECTOR_DATABASE["embedding"]["model"],
        default="custom-model",
        force_provided=False,
    )
    assert size_call == mock.call(
        "Provide the embedding size",
        from_args="",
        original_default=DEFAULT_VECTOR_DATABASE["embedding"]["size"],
        default="768",
        force_provided=False,
    )


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_no_otel_chosen(mock_echo, mock_load, tmp_directory):
    mock_echo.confirm.return_value = False

    result = configure_otel(tmp_directory, None, None)

    assert result.envs == {}
    assert result.docker_compose == {}
    assert result.collector_config is None


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_external_server_provided(mock_echo, mock_load, tmp_directory):
    mock_echo.confirm.return_value = True
    mock_echo.prompt_until_valid.return_value = "http://otel.example.com:4317"

    result = configure_otel(tmp_directory, None, None)

    assert result.envs["DF_OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://otel.example.com:4317"
    assert result.envs["DF_OTEL_TRACING_ENABLED"] == "true"
    assert result.docker_compose == {}
    assert result.collector_config is None


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_local_run_debug_only(mock_echo, mock_load, tmp_directory):
    # First confirm: "Do you have an Open Telemetry server ready?" -> False
    # Second confirm: "Do you want to run Open Telemetry from this machine?" -> True
    # Third confirm: "Do you want to export to Elasticsearch?" -> False
    mock_echo.confirm.side_effect = [False, True, False]

    result = configure_otel(tmp_directory, None, None)

    assert result.envs["DF_OTEL_EXPORTER_OTLP_ENDPOINT"] == DEFAULT_OTEL_URL
    assert result.envs["DF_OTEL_TRACING_ENABLED"] == "true"
    assert result.docker_compose == DOCKER_COMPOSE_OTEL_COLLECTOR
    assert result.collector_config is not None
    assert "elasticsearch" not in result.collector_config.get("exporters", {})
    assert "basicauth" not in result.collector_config.get("extensions", {})
    for pipeline in result.collector_config["service"]["pipelines"].values():
        assert pipeline["exporters"] == ["debug"]


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_local_run_with_elasticsearch(mock_echo, mock_load, tmp_directory):
    # First confirm: "Do you have an Open Telemetry server ready?" -> False
    # Second confirm: "Do you want to run Open Telemetry from this machine?" -> True
    # Third confirm: "Do you want to export to Elasticsearch?" -> True
    mock_echo.confirm.side_effect = [False, True, True]
    mock_echo.prompt_until_valid.side_effect = [
        "https://elastic:9200",
        "user",
        "pass",
    ]

    result = configure_otel(tmp_directory, None, None)

    assert mock_echo.confirm.call_args_list[0] == mock.call(
        "Do you have an Open Telemetry server ready?", ignore_yes=True
    )
    assert mock_echo.confirm.call_args_list[1].kwargs["ignore_yes"] is True
    assert mock_echo.confirm.call_args_list[2] == mock.call(
        "Do you want to export to Elasticsearch?", default=False, ignore_yes=True
    )
    assert result.envs["DF_OTEL_EXPORTER_OTLP_ENDPOINT"] == DEFAULT_OTEL_URL
    assert result.envs["DF_OTEL_TRACING_ENABLED"] == "true"
    assert result.docker_compose == DOCKER_COMPOSE_OTEL_COLLECTOR
    assert result.collector_config is not None
    assert result.collector_config["exporters"]["elasticsearch"]["endpoint"] == "https://elastic:9200"
    assert mock_echo.prompt_until_valid.call_count == 3
    assert "traces_index" not in result.collector_config["exporters"]["elasticsearch"]
    assert "mapping" not in result.collector_config["exporters"]["elasticsearch"]
    assert result.collector_config["extensions"]["basicauth"]["client_auth"]["username"] == "user"
    assert result.collector_config["extensions"]["basicauth"]["client_auth"]["password"] == "pass"
    for pipeline in result.collector_config["service"]["pipelines"].values():
        assert "elasticsearch" in pipeline["exporters"]
        assert "debug" in pipeline["exporters"]


@mock.patch(
    "deepfellow.server.utils.configure.load_compose_file",
    return_value={
        "exporters": {
            "elasticsearch": {
                "endpoint": "https://old-elastic:9200",
                "traces_index": "old-traces",
                "mapping": {"mode": "none"},
            },
        },
        "extensions": {"basicauth": {"client_auth": {"username": "old-user", "password": "old-pass"}}},
    },
)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_local_run_with_elasticsearch_ignores_previous_traces_index(mock_echo, mock_load, tmp_directory):
    # Confirms: no external server -> run locally -> export to Elasticsearch
    mock_echo.confirm.side_effect = [False, True, True]
    mock_echo.prompt_until_valid.side_effect = lambda *args, **kwargs: kwargs["default"]

    result = configure_otel(tmp_directory, None, None)

    assert mock_echo.prompt_until_valid.call_count == 3
    assert mock_echo.prompt_until_valid.call_args_list[0] == mock.call(
        "Provide your Elasticsearch endpoint", validation=validate_url, default="https://old-elastic:9200"
    )
    assert mock_echo.prompt_until_valid.call_args_list[1] == mock.call(
        "Provide username", validation=validate_username, default="old-user"
    )
    assert mock_echo.prompt_until_valid.call_args_list[2] == mock.call(
        "Provide password", validation=validate_truthy, password=True, default="old-pass"
    )
    assert result.collector_config is not None
    assert result.collector_config["exporters"]["elasticsearch"] == {
        "endpoint": "https://old-elastic:9200",
        "auth": {"authenticator": "basicauth"},
    }
    assert result.collector_config["extensions"]["basicauth"]["client_auth"] == {
        "username": "old-user",
        "password": "old-pass",
    }


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_url_provided_skips_otel_server_prompts(mock_echo, mock_load, tmp_directory):
    # The only question left is the optional OTLP/HTTP one -> declined
    mock_echo.confirm.return_value = False

    result = configure_otel(tmp_directory, "http://existing-otel:4317", None)

    assert result.envs == {
        "DF_OTEL_EXPORTER_OTLP_ENDPOINT": "http://existing-otel:4317",
        "DF_OTEL_TRACING_ENABLED": "true",
    }
    assert mock_echo.confirm.call_count == 1
    assert mock_echo.prompt_until_valid.call_count == 0
    assert result.collector_config is None


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_external_server_asks_for_collector_http_url(mock_echo, mock_load, tmp_directory):
    # Confirms: external server ready -> forward telemetry of other applications
    mock_echo.confirm.side_effect = [True, True]
    mock_echo.prompt_until_valid.side_effect = ["http://otel.example.com:4317", "http://otel.example.com:4318"]

    result = configure_otel(tmp_directory, None, None)

    assert mock_echo.confirm.call_args_list[1] == mock.call(
        "Do you want DeepFellow Server to forward telemetry of other applications (e.g. DeepFellow Workspace) "
        "to your Open Telemetry server over OTLP/HTTP?",
        default=False,
        ignore_yes=True,
    )
    assert mock_echo.prompt_until_valid.call_args_list[1] == mock.call(
        "Provide the OTLP/HTTP url of your Open Telemetry server", validation=validate_url, default=None
    )
    assert result.envs["DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT"] == "http://otel.example.com:4318"
    assert result.docker_compose == {}


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_external_server_collector_http_url_declined(mock_echo, mock_load, tmp_directory):
    # Confirms: external server ready -> do not forward telemetry of other applications
    mock_echo.confirm.side_effect = [True, False]
    mock_echo.prompt_until_valid.return_value = "http://otel.example.com:4317"

    result = configure_otel(tmp_directory, None, None)

    assert "DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT" not in result.envs
    assert mock_echo.prompt_until_valid.call_count == 1


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_collector_http_url_provided_skips_prompt(mock_echo, mock_load, tmp_directory):
    result = configure_otel(
        tmp_directory, "http://otel.example.com:4317", None, otel_collector_http_url="https://otel.example.com:4318"
    )

    assert result.envs == {
        "DF_OTEL_EXPORTER_OTLP_ENDPOINT": "http://otel.example.com:4317",
        "DF_OTEL_TRACING_ENABLED": "true",
        "DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT": "https://otel.example.com:4318",
    }
    assert mock_echo.confirm.call_count == 0
    assert mock_echo.prompt_until_valid.call_count == 0


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_collector_http_url_provided_directly_is_validated(mock_echo, mock_load, tmp_directory):
    with pytest.raises(typer.BadParameter):
        configure_otel(tmp_directory, "http://otel.example.com:4317", None, otel_collector_http_url="not-a-url")


@pytest.mark.parametrize(
    ("previous", "expected_default"),
    [
        ("https://otel.example.com:4318", "https://otel.example.com:4318"),
        (DEFAULT_OTEL_HTTP_URL, None),
    ],
    ids=("previous_external_url", "previous_local_url"),
)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_ask_otel_collector_http_url_defaults_to_previous_external_url(mock_echo, previous, expected_default):
    mock_echo.confirm.return_value = True
    mock_echo.prompt_until_valid.return_value = "https://otel.example.com:4318"

    result = ask_otel_collector_http_url({"df_otel_exporter_otlp_http_endpoint": previous})

    assert result == "https://otel.example.com:4318"
    assert mock_echo.confirm.call_args.kwargs["default"] is (expected_default is not None)
    assert mock_echo.prompt_until_valid.call_args.kwargs["default"] == expected_default


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_local_run_sets_local_collector_http_url(mock_echo, mock_load, tmp_directory):
    # Confirms: no external server -> run locally -> no Elasticsearch
    mock_echo.confirm.side_effect = [False, True, False]

    result = configure_otel(tmp_directory, None, None, otel_collector_http_url="https://otel.example.com:4318")

    assert result.envs["DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT"] == DEFAULT_OTEL_HTTP_URL
    assert mock_echo.confirm.call_count == 3
    assert mock_echo.warning.call_args == mock.call(
        "--otel-collector-http-url is ignored: the local collector is used."
    )


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_no_otel_chosen_ignores_collector_http_url(mock_echo, mock_load, tmp_directory):
    mock_echo.confirm.return_value = False

    result = configure_otel(tmp_directory, None, None, otel_collector_http_url="https://otel.example.com:4318")

    assert result.envs == {}
    assert mock_echo.warning.call_args == mock.call(
        "--otel-collector-http-url is ignored: Open Telemetry is not configured."
    )


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_url_provided_directly_is_validated(mock_echo, mock_load, tmp_directory):
    """A caller passing otel_url directly (bypassing the interactive prompt, which validates
    itself) still gets the URL validated, instead of it being silently accepted unchecked."""
    with pytest.raises(typer.BadParameter):
        configure_otel(tmp_directory, "not-a-url", None)


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_local_run_debug_only_non_interactive_defaults(mock_echo, mock_load, tmp_directory):
    # In non-interactive mode, echo.confirm uses defaults: False, True (config_file doesn't exist), False
    mock_echo.confirm.side_effect = [False, True, False]

    result = configure_otel(tmp_directory, None, None)

    assert result.docker_compose == DOCKER_COMPOSE_OTEL_COLLECTOR
    assert result.collector_config is not None
    for pipeline in result.collector_config["service"]["pipelines"].values():
        assert pipeline["exporters"] == ["debug"]


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_local_flag_skips_prompts_debug_only(mock_echo, mock_load, tmp_directory):
    result = configure_otel(tmp_directory, None, None, otel_local=True)

    assert result.docker_compose == DOCKER_COMPOSE_OTEL_COLLECTOR
    assert result.envs["DF_OTEL_EXPORTER_OTLP_ENDPOINT"] == DEFAULT_OTEL_URL
    assert result.envs["DF_OTEL_TRACING_ENABLED"] == "true"
    assert result.envs["DF_OTEL_EXPORTER_OTLP_HTTP_ENDPOINT"] == DEFAULT_OTEL_HTTP_URL
    assert mock_echo.confirm.call_count == 0
    assert mock_echo.prompt_until_valid.call_count == 0
    assert mock_load.call_count == 0
    assert result.collector_config is not None
    assert "elasticsearch" not in result.collector_config.get("exporters", {})
    assert "basicauth" not in result.collector_config.get("extensions", {})
    for pipeline in result.collector_config["service"]["pipelines"].values():
        assert pipeline["exporters"] == ["debug"]


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_otel_flag_off_still_uses_prompt_flow(mock_echo, mock_load, tmp_directory):
    mock_echo.confirm.side_effect = [False, False]

    result = configure_otel(tmp_directory, None, None)

    assert mock_echo.confirm.call_count == 2
    assert result.docker_compose == {}
    assert result.collector_config is None


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_infra_returns_url_and_api_key(mock_echo):
    mock_echo.prompt_until_valid.side_effect = ["http://infra:8086", "secret-key"]

    result = configure_infra("secret-key", "http://infra:8086", None)

    assert result == {"DF_INFRA__URL": "http://infra:8086", "DF_INFRA__API_KEY": "secret-key"}


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_infra_force_provided_url_reaches_prompt_until_valid(mock_echo):
    """force_provided_url must reach echo.prompt_until_valid's own force_provided kwarg, so a
    --template config value equal to infra_url's own original_default (DF_INFRA_URL) is not
    mistaken for "nothing was provided" and re-prompted for."""
    mock_echo.prompt_until_valid.side_effect = [DF_INFRA_URL, "secret-key"]

    configure_infra("secret-key", DF_INFRA_URL, None, force_provided_url=True)

    assert mock_echo.prompt_until_valid.call_args_list[0] == mock.call(
        "Provide DeepFellow Infra URL",
        validate_url,
        error_message="Invalid DeepFellow Infra URL. Please try again.",
        from_args=DF_INFRA_URL,
        original_default=DF_INFRA_URL,
        default=DF_INFRA_URL,
        force_provided=True,
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_infra_force_provided_url_defaults_to_false(mock_echo):
    """Without an explicit force_provided_url, configure_infra must not force it - the flag's
    absence must not accidentally suppress the prompt for a value that was never provided."""
    mock_echo.prompt_until_valid.side_effect = [DF_INFRA_URL, "secret-key"]

    configure_infra("secret-key", DF_INFRA_URL, None)

    assert mock_echo.prompt_until_valid.call_args_list[0].kwargs["force_provided"] is False


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_infra_force_provided_api_key_reaches_prompt_until_valid(mock_echo):
    """force_provided_api_key must reach echo.prompt_until_valid's own force_provided kwarg - the
    built-in "suite" template deliberately omits infra_api_key (see
    deepfellow.server.utils.templates.BUILTIN_TEMPLATES), but a custom YAML template could still
    supply one equal to its own original_default (None), which needs the same handling."""
    mock_echo.prompt_until_valid.side_effect = [DF_INFRA_URL, "secret-key"]

    configure_infra("secret-key", DF_INFRA_URL, None, force_provided_api_key=True)

    assert mock_echo.prompt_until_valid.call_args_list[1] == mock.call(
        "Provide Deepfellow Infra API KEY",
        validation=validate_truthy,
        from_args="secret-key",
        original_default=None,
        default="",
        password=True,
        force_provided=True,
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_milvus_specific_fields_generates_credentials_when_missing(mock_echo):
    """Custom Milvus with no credentials provided must not raise KeyError, and must generate
    fresh user/password values rather than defaulting to something empty/missing."""
    mock_echo.prompt_until_valid.side_effect = ["deepfellow-db", "generated-user", "generated-password"]

    result = configure_milvus_specific_fields({}, "deepfellow", "", "")

    assert result == {"db": "deepfellow-db", "user": "generated-user", "password": "generated-password"}
    assert mock_echo.prompt_until_valid.call_count == 3
    generated_username = mock_echo.prompt_until_valid.call_args_list[1].kwargs["default"]
    generated_password = mock_echo.prompt_until_valid.call_args_list[2].kwargs["default"]
    assert len(generated_username) == 8
    assert len(generated_password) == 12
    assert mock_echo.prompt_until_valid.call_args_list[1] == mock.call(
        "Provide Milvus provider user",
        validate_truthy,
        from_args="",
        original_default="",
        default=generated_username,
    )
    assert mock_echo.prompt_until_valid.call_args_list[2] == mock.call(
        "Provide Milvus provider password",
        validate_truthy,
        from_args="",
        original_default="",
        default=generated_password,
        password=True,
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_milvus_specific_fields_explicit_username_not_overridden_by_env(mock_echo):
    """A --vectordb-username explicitly provided on the CLI must reach echo as a distinct
    from_args (differing from original_default), so it is not silently replaced by a stale
    user/password already present in the existing .env (original_provider)."""
    mock_echo.prompt_until_valid.side_effect = ["deepfellow-db", "explicit-user", "explicit-password"]
    original_provider = {"user": "stale-env-user", "password": "stale-env-password"}

    result = configure_milvus_specific_fields(original_provider, "deepfellow", "explicit-user", "explicit-password")

    assert result == {"db": "deepfellow-db", "user": "explicit-user", "password": "explicit-password"}
    assert mock_echo.prompt_until_valid.call_args_list[1] == mock.call(
        "Provide Milvus provider user",
        validate_truthy,
        from_args="explicit-user",
        original_default="",
        default="stale-env-user",
    )
    assert mock_echo.prompt_until_valid.call_args_list[2] == mock.call(
        "Provide Milvus provider password",
        validate_truthy,
        from_args="explicit-password",
        original_default="",
        default="stale-env-password",
        password=True,
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_milvus_specific_fields_force_provided_database_name_reaches_prompt(mock_echo: mock.MagicMock):
    mock_echo.prompt_until_valid.side_effect = ["deepfellow-db", "generated-user", "generated-password"]

    configure_milvus_specific_fields({}, "deepfellow", "", "", force_provided_database_name=True)

    assert mock_echo.prompt_until_valid.call_args_list[0] == mock.call(
        "Provide Milvus provider database name",
        validate_truthy,
        from_args="deepfellow",
        original_default=MILVUS_DATABASE["provider"]["db"],
        default="deepfellow",
        force_provided=True,
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_should_use_vector_db_false_when_disabled_and_not_default(mock_echo):
    default_active = DEFAULT_VECTOR_DATABASE["provider"]["active"]

    result = should_use_vector_db(0 if default_active else 1)

    assert result is False
    assert mock_echo.warning.call_count == 1
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_should_use_vector_db_false_when_user_declines(mock_echo):
    mock_echo.confirm.return_value = False
    default_active = DEFAULT_VECTOR_DATABASE["provider"]["active"]

    result = should_use_vector_db(default_active)

    assert result is False
    assert mock_echo.warning.call_count == 1


@mock.patch("deepfellow.server.utils.configure.echo")
def test_should_use_vector_db_true_when_user_confirms(mock_echo):
    mock_echo.confirm.return_value = True
    default_active = DEFAULT_VECTOR_DATABASE["provider"]["active"]

    result = should_use_vector_db(default_active)

    assert result is True
    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_is_custom_vectordb_true_when_qdrant_url_changed(mock_echo):
    result = is_custom_vectordb("qdrant", "http://custom-qdrant:6333", "")

    assert result is True
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_is_custom_vectordb_true_when_milvus_db_name_changed(mock_echo):
    result = is_custom_vectordb(
        "milvus",
        MILVUS_DATABASE["provider"]["url"],
        "custom-db-name",
    )

    assert result is True
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_is_custom_vectordb_false_when_defaults_and_local_confirmed(mock_echo):
    mock_echo.confirm.return_value = True

    result = is_custom_vectordb(
        "qdrant",
        QDRANT_DATABASE["provider"]["url"],
        "",
    )

    assert result is False
    assert mock_echo.confirm.call_args == mock.call(
        "Install a local vector database for DeepFellow Server?", default=True, ignore_yes=True
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_is_custom_vectordb_true_when_defaults_and_local_declined(mock_echo):
    mock_echo.confirm.return_value = False

    result = is_custom_vectordb(
        "milvus",
        MILVUS_DATABASE["provider"]["url"],
        MILVUS_DATABASE["provider"]["db"],
    )

    assert result is True


@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=False)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_returns_inactive_env_when_declined(mock_echo, mock_should_use_vector_db):
    active, env = configure_vector_db(
        "http://infra:8086",
        {},
        0,
        "qdrant",
        "http://qdrant:6333",
        "",
        "",
        "",
        "",
        "",
        False,
        "qdrant",
    )

    assert active is False
    assert env == {
        "DF_VECTOR_DATABASE__PROVIDER__ACTIVE": "0",
        "DF_VECTOR_DATABASE__EMBEDDING__ACTIVE": "0",
    }
    assert mock_should_use_vector_db.call_count == 1


@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_managed_qdrant_generates_credentials(mock_echo, mock_should_use_vector_db, mock_is_custom):
    mock_echo.choice.return_value = "qdrant"

    active, env = configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "qdrant",
        "http://qdrant:6333",
        "",
        "",
        "",
        "",
        "",
        True,
        "qdrant",
    )

    assert active is False
    assert env["DF_VECTOR_DATABASE__PROVIDER__TYPE"] == "qdrant"
    assert env["DF_VECTOR_DATABASE__PROVIDER__USER"]
    assert env["DF_VECTOR_DATABASE__PROVIDER__PASSWORD"]
    assert env["DF_VECTOR_DATABASE__EMBEDDING__MODEL"] == SPARSE_EMBEDDING_MODEL


@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_managed_qdrant_warns_about_large_data_volumes(
    mock_echo, mock_should_use_vector_db, mock_is_custom
):
    mock_echo.choice.return_value = "qdrant"
    mock_echo.prompt_until_valid.return_value = "http://qdrant:6333"

    configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "qdrant",
        "http://qdrant:6333",
        "",
        "",
        "",
        "",
        "",
        True,
        "qdrant",
    )

    assert mock_echo.warning.call_count == 1
    assert "not suited for large data volumes" in mock_echo.warning.call_args[0][0]


@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_custom_qdrant_does_not_warn_about_large_data_volumes(
    mock_echo, mock_should_use_vector_db, mock_is_custom
):
    mock_echo.choice.return_value = "qdrant"
    mock_echo.prompt_until_valid.return_value = "http://custom-qdrant:6333"

    configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "qdrant",
        "http://custom-qdrant:6333",
        "",
        "",
        "",
        "",
        "",
        True,
        "qdrant",
    )

    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_managed_milvus_does_not_warn_about_large_data_volumes(
    mock_echo, mock_should_use_vector_db, mock_is_custom
):
    mock_echo.choice.return_value = "milvus"
    mock_echo.prompt_until_valid.return_value = "http://milvus:19530"

    configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "milvus",
        "http://milvus:19530",
        "",
        "",
        "",
        "",
        "",
        True,
        "milvus",
    )

    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_custom_qdrant_prompts_for_url(mock_echo, mock_should_use_vector_db, mock_is_custom):
    mock_echo.choice.return_value = "qdrant"
    mock_echo.prompt_until_valid.return_value = "http://custom-qdrant:6333"

    active, env = configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "qdrant",
        "http://custom-qdrant:6333",
        "",
        "",
        "",
        "",
        "",
        True,
        "qdrant",
    )

    assert active is True
    assert env["DF_VECTOR_DATABASE__PROVIDER__URL"] == "http://custom-qdrant:6333"
    assert env["DF_VECTOR_DATABASE__PROVIDER__TYPE"] == "qdrant"


@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_force_provided_url_reaches_prompt_until_valid(
    mock_echo, mock_should_use_vector_db, mock_is_custom
):
    """force_provided_url must reach echo.prompt_until_valid's own force_provided kwarg for the
    vector database's own URL, so a --template config value equal to vectordb_url's own
    original_default is not mistaken for "nothing was provided" and re-prompted for."""
    mock_echo.choice.return_value = "qdrant"
    default_url = QDRANT_DATABASE["provider"]["url"]
    mock_echo.prompt_until_valid.return_value = default_url

    configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "qdrant",
        default_url,
        "",
        "",
        "",
        "",
        "",
        True,
        "qdrant",
        force_provided_url=True,
    )

    assert mock_echo.prompt_until_valid.call_args == mock.call(
        "Provide Qdrant instance URL",
        validate_url,
        default=default_url,
        from_args=default_url,
        original_default=default_url,
        force_provided=True,
    )


@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_force_provided_url_defaults_to_false(mock_echo, mock_should_use_vector_db, mock_is_custom):
    """Without an explicit force_provided_url, configure_vector_db must not force it - the flag's
    absence must not accidentally suppress the prompt for a value that was never provided."""
    mock_echo.choice.return_value = "qdrant"
    default_url = QDRANT_DATABASE["provider"]["url"]
    mock_echo.prompt_until_valid.return_value = default_url

    configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "qdrant",
        default_url,
        "",
        "",
        "",
        "",
        "",
        True,
        "qdrant",
    )

    assert mock_echo.prompt_until_valid.call_args.kwargs["force_provided"] is False


@mock.patch("deepfellow.server.utils.configure.configure_milvus_specific_fields")
@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_custom_milvus_merges_specific_fields(
    mock_echo, mock_should_use_vector_db, mock_is_custom, mock_configure_milvus_specific_fields
):
    mock_echo.choice.return_value = "milvus"
    mock_echo.prompt_until_valid.return_value = "http://milvus:19530"
    mock_configure_milvus_specific_fields.return_value = {
        "db": "deepfellow-db",
        "user": "milvus-user",
        "password": "milvus-password",
    }

    active, env = configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "milvus",
        "http://milvus:19530",
        "deepfellow",
        "",
        "",
        "",
        "",
        True,
        "milvus",
    )

    assert active is True
    assert env["DF_VECTOR_DATABASE__PROVIDER__DB"] == "deepfellow-db"
    assert env["DF_VECTOR_DATABASE__PROVIDER__USER"] == "milvus-user"
    assert env["DF_VECTOR_DATABASE__PROVIDER__PASSWORD"] == "milvus-password"
    assert mock_configure_milvus_specific_fields.call_count == 1


@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_managed_switches_default_url_on_type_change(
    mock_echo, mock_should_use_vector_db, mock_is_custom
):
    mock_echo.choice.return_value = "milvus"

    active, env = configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "qdrant",
        DEFAULT_VECTOR_DATABASE["provider"]["url"],
        "",
        "",
        "",
        "",
        "",
        True,
        "milvus",
    )

    assert active is False
    assert env["DF_VECTOR_DATABASE__PROVIDER__URL"] == MILVUS_DATABASE["provider"]["url"]
    assert mock_is_custom.call_args == mock.call("milvus", MILVUS_DATABASE["provider"]["url"], "")


@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_managed_generates_only_missing_password(
    mock_echo, mock_should_use_vector_db, mock_is_custom
):
    mock_echo.choice.return_value = "qdrant"

    active, env = configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "qdrant",
        "http://qdrant:6333",
        "",
        "given-user",
        "",
        "",
        "",
        True,
        "qdrant",
    )

    assert active is False
    assert "DF_VECTOR_DATABASE__PROVIDER__USER" not in env
    assert env["DF_VECTOR_DATABASE__PROVIDER__PASSWORD"]


@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_managed_generates_only_missing_username(
    mock_echo, mock_should_use_vector_db, mock_is_custom
):
    mock_echo.choice.return_value = "qdrant"

    active, env = configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "qdrant",
        "http://qdrant:6333",
        "",
        "",
        "given-password",
        "",
        "",
        True,
        "qdrant",
    )

    assert active is False
    assert env["DF_VECTOR_DATABASE__PROVIDER__USER"]
    assert "DF_VECTOR_DATABASE__PROVIDER__PASSWORD" not in env


@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_force_provided_type_reaches_choice_call(
    mock_echo: mock.MagicMock, mock_should_use_vector_db: mock.MagicMock, mock_is_custom: mock.MagicMock
):
    mock_echo.choice.side_effect = ["sparse", "qdrant"]

    configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "qdrant",
        "http://qdrant:6333",
        "",
        "",
        "",
        "",
        "",
        False,
        "qdrant",
        force_provided_type=True,
    )

    assert mock_echo.choice.call_args_list[1] == mock.call(
        "Choose the type of the vector database",
        from_args="qdrant",
        original_default=DEFAULT_VECTOR_DATABASE_TYPE,
        choices=ALLOWED_VECTOR_DB_TYPES,
        default="qdrant",
        force_provided=True,
    )


@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_managed_force_provided_embedding_reaches_prompt(
    mock_echo: mock.MagicMock, mock_should_use_vector_db: mock.MagicMock, mock_is_custom: mock.MagicMock
):
    mock_echo.choice.side_effect = ["dense", "qdrant"]
    mock_echo.prompt.side_effect = ["my-model", "512"]

    configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "qdrant",
        "http://qdrant:6333",
        "",
        "",
        "",
        "my-model",
        "512",
        False,
        "qdrant",
        force_provided_model=True,
        force_provided_size=True,
    )

    model_call, size_call = mock_echo.prompt.call_args_list
    assert model_call == mock.call(
        "Provide the model for embedding",
        from_args="my-model",
        original_default=DEFAULT_VECTOR_DATABASE["embedding"]["model"],
        default="my-model",
        force_provided=True,
    )
    assert size_call == mock.call(
        "Provide the embedding size",
        from_args="512",
        original_default=DEFAULT_VECTOR_DATABASE["embedding"]["size"],
        default="512",
        force_provided=True,
    )


@mock.patch("deepfellow.server.utils.configure.is_custom_vectordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.should_use_vector_db", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_vector_db_custom_force_provided_embedding_reaches_prompt(
    mock_echo: mock.MagicMock, mock_should_use_vector_db: mock.MagicMock, mock_is_custom: mock.MagicMock
):
    mock_echo.choice.side_effect = ["dense", "qdrant"]
    mock_echo.prompt_until_valid.return_value = "http://custom-qdrant:6333"
    mock_echo.prompt.side_effect = ["my-model", "512"]

    configure_vector_db(
        "http://infra:8086",
        {},
        1,
        "qdrant",
        "http://custom-qdrant:6333",
        "",
        "",
        "",
        "my-model",
        "512",
        False,
        "qdrant",
        force_provided_model=True,
        force_provided_size=True,
    )

    model_call, size_call = mock_echo.prompt.call_args_list
    assert model_call == mock.call(
        "Provide the model for embedding",
        from_args="my-model",
        original_default=DEFAULT_VECTOR_DATABASE["embedding"]["model"],
        default="my-model",
        force_provided=True,
    )
    assert size_call == mock.call(
        "Provide the embedding size",
        from_args="512",
        original_default=DEFAULT_VECTOR_DATABASE["embedding"]["size"],
        default="512",
        force_provided=True,
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_infra_url_uses_prompt_until_valid_with_validate_url(mock_echo):
    """Retrying on an invalid URL is echo.prompt_until_valid's own responsibility (see
    tests/unit/common/test_common_echo.py) - configure_infra only needs to wire validate_url and a
    custom error_message into it, not implement retry itself."""
    mock_echo.prompt_until_valid.side_effect = ["http://infra:8086", "secret-key"]

    configure_infra("secret-key", "not-a-url", None)

    assert mock_echo.prompt_until_valid.call_args_list[0] == mock.call(
        "Provide DeepFellow Infra URL",
        validate_url,
        error_message="Invalid DeepFellow Infra URL. Please try again.",
        from_args="not-a-url",
        original_default=DF_INFRA_URL,
        default="not-a-url",
        force_provided=False,
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_should_use_falkordb_false_when_not_active(mock_echo):
    result = should_use_falkordb(False)

    assert result is False
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_should_use_falkordb_false_when_user_declines(mock_echo):
    mock_echo.confirm.return_value = False

    result = should_use_falkordb(True)

    assert result is False
    assert mock_echo.confirm.call_args == mock.call(
        "Do you want to enable the Knowledge Graph (FalkorDB) feature?", default=True, ignore_yes=True
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_should_use_falkordb_true_when_user_confirms(mock_echo):
    mock_echo.confirm.return_value = True

    result = should_use_falkordb(True)

    assert result is True


@mock.patch("deepfellow.server.utils.configure.echo")
def test_is_custom_falkordb_true_when_url_changed(mock_echo):
    result = is_custom_falkordb("custom-falkordb:6379")

    assert result is True
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_is_custom_falkordb_false_when_default_and_local_confirmed(mock_echo):
    mock_echo.confirm.return_value = True

    result = is_custom_falkordb(DF_FALKORDB_URL)

    assert result is False
    assert mock_echo.confirm.call_args == mock.call(
        "Install a local FalkorDB for DeepFellow Server?", default=True, ignore_yes=True
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_is_custom_falkordb_true_when_default_and_local_declined(mock_echo):
    mock_echo.confirm.return_value = False

    result = is_custom_falkordb(DF_FALKORDB_URL)

    assert result is True


GRAPH_MODEL_ENVS = {
    "DF_GRAPH__LLM_MODEL": "graph-llm",
    "DF_GRAPH__ONTOLOGY_DISCOVERY_LLM_MODEL": "graph-discovery-llm",
    "DF_GRAPH__EMBEDDING_MODEL": "embed-model",
    "DF_GRAPH__EMBEDDING_DIM": "768",
}


@mock.patch("deepfellow.server.utils.configure.configure_graph_models")
@mock.patch("deepfellow.server.utils.configure.should_use_falkordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_falkordb_returns_disabled_env_when_declined(
    mock_echo, mock_should_use_falkordb, mock_configure_graph_models
):
    result = configure_falkordb(False, DF_FALKORDB_URL, "", "", "embed-model", "768")

    assert result.envs == {"DF_GRAPH__ENABLED": "false"}
    assert result.docker_compose == {}
    assert mock_should_use_falkordb.call_count == 1
    assert mock_configure_graph_models.call_count == 0


@mock.patch("deepfellow.server.utils.configure.configure_graph_models", return_value=GRAPH_MODEL_ENVS)
@mock.patch("deepfellow.server.utils.configure.generate_password")
@mock.patch("deepfellow.server.utils.configure.is_custom_falkordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.should_use_falkordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_falkordb_managed_generates_missing_password(
    mock_echo, mock_should_use_falkordb, mock_is_custom, mock_generate_password, mock_configure_graph_models
):
    mock_generate_password.return_value = "generated-password"

    result = configure_falkordb(True, DF_FALKORDB_URL, "", "", "embed-model", "768")

    assert result.envs == {
        "DF_GRAPH__ENABLED": "true",
        "DF_GRAPH__HOST": "falkordb",
        "DF_GRAPH__PORT": str(DF_FALKORDB_PORT),
        "DF_GRAPH__USERNAME": "",
        "DF_GRAPH__PASSWORD": "generated-password",
        **GRAPH_MODEL_ENVS,
    }
    assert result.docker_compose == DOCKER_COMPOSE_FALKORDB
    assert mock_echo.info.call_count == 1
    assert mock_configure_graph_models.call_args == mock.call({}, "embed-model", "768", None)


@mock.patch("deepfellow.server.utils.configure.configure_graph_models", return_value=GRAPH_MODEL_ENVS)
@mock.patch("deepfellow.server.utils.configure.generate_password")
@mock.patch("deepfellow.server.utils.configure.is_custom_falkordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.should_use_falkordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_falkordb_managed_preserves_existing_password_on_reconfigure(
    mock_echo, mock_should_use_falkordb, mock_is_custom, mock_generate_password, mock_configure_graph_models
):
    original_env = {"df_graph": {"password": "existing-password"}}

    result = configure_falkordb(True, DF_FALKORDB_URL, "", "", "embed-model", "768", original_env)

    assert result.envs["DF_GRAPH__PASSWORD"] == "existing-password"
    assert mock_generate_password.call_count == 0


@mock.patch("deepfellow.server.utils.configure.configure_graph_models", return_value=GRAPH_MODEL_ENVS)
@mock.patch("deepfellow.server.utils.configure.is_custom_falkordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.should_use_falkordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_falkordb_custom_prompts_for_host_port_and_password(
    mock_echo, mock_should_use_falkordb, mock_is_custom, mock_configure_graph_models
):
    mock_echo.prompt_until_valid.side_effect = [
        "custom-falkordb:6379",
        "custom-password",
    ]

    result = configure_falkordb(True, "custom-falkordb:6379", "custom-user", "custom-password", "embed-model", "768")

    assert result.envs == {
        "DF_GRAPH__ENABLED": "true",
        "DF_GRAPH__HOST": "custom-falkordb",
        "DF_GRAPH__PORT": "6379",
        "DF_GRAPH__USERNAME": "custom-user",
        "DF_GRAPH__PASSWORD": "custom-password",
        **GRAPH_MODEL_ENVS,
    }
    assert result.docker_compose == {}
    assert mock_echo.prompt_until_valid.call_count == 2
    assert mock_configure_graph_models.call_args == mock.call({}, "embed-model", "768", None)


@mock.patch("deepfellow.server.utils.configure.configure_graph_models", return_value=GRAPH_MODEL_ENVS)
@mock.patch("deepfellow.server.utils.configure.is_custom_falkordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.should_use_falkordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_falkordb_custom_reuses_stored_settings_on_reconfigure(
    mock_echo: mock.MagicMock,
    mock_should_use_falkordb: mock.MagicMock,
    mock_is_custom: mock.MagicMock,
    mock_configure_graph_models: mock.MagicMock,
):
    mock_echo.prompt_until_valid.side_effect = ["stored-falkordb:1234", "stored-password"]
    original_env = env_to_dict(
        {
            "DF_GRAPH__HOST": "stored-falkordb",
            "DF_GRAPH__PORT": "1234",
            "DF_GRAPH__USERNAME": "stored-user",
            "DF_GRAPH__PASSWORD": "stored-password",
        }
    )

    result = configure_falkordb(True, "custom-falkordb:6379", "", "", "embed-model", "768", original_env)

    assert result.envs["DF_GRAPH__USERNAME"] == "stored-user"
    assert mock_echo.prompt_until_valid.call_args_list == [
        mock.call(
            "Provide host:port for FalkorDB e.g. 192.168.1.5:6379",
            validate_connection_string,
            from_args="custom-falkordb:6379",
            original_default=DF_FALKORDB_URL,
            default="stored-falkordb:1234",
        ),
        mock.call(
            "Provide FalkorDB password",
            validate_truthy,
            from_args="",
            original_default="",
            default="stored-password",
            password=True,
        ),
    ]


@mock.patch("deepfellow.server.utils.configure.configure_graph_models", return_value=GRAPH_MODEL_ENVS)
@mock.patch("deepfellow.server.utils.configure.generate_password")
@mock.patch("deepfellow.server.utils.configure.is_custom_falkordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.should_use_falkordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_falkordb_managed_keeps_numeric_stored_password_from_env_file(
    mock_echo: mock.MagicMock,
    mock_should_use_falkordb: mock.MagicMock,
    mock_is_custom: mock.MagicMock,
    mock_generate_password: mock.MagicMock,
    mock_configure_graph_models: mock.MagicMock,
):
    original_env = env_to_dict({"DF_GRAPH__PASSWORD": "123456"})

    result = configure_falkordb(True, DF_FALKORDB_URL, "", "", "embed-model", "768", original_env)

    assert result.envs["DF_GRAPH__PASSWORD"] == "123456"
    assert mock_generate_password.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_graph_models_prompts_llms_with_cli_defaults_and_reuses_vector_db_embedding(mock_echo):
    mock_echo.prompt.side_effect = lambda message, default: default

    result = configure_graph_models({}, "embed-model", 768)

    assert result == {
        "DF_GRAPH__LLM_MODEL": DF_GRAPH_LLM_MODEL,
        "DF_GRAPH__ONTOLOGY_DISCOVERY_LLM_MODEL": DF_GRAPH_ONTOLOGY_DISCOVERY_LLM_MODEL,
        "DF_GRAPH__EMBEDDING_MODEL": "embed-model",
        "DF_GRAPH__EMBEDDING_DIM": "768",
    }
    assert mock_echo.prompt.call_count == 2
    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_graph_models_defaults_llms_to_prior_install_values(mock_echo):
    mock_echo.prompt.side_effect = lambda message, default: default
    original_env = {"df_graph": {"llm_model": "prior-llm", "ontology_discovery_llm_model": "prior-discovery-llm"}}

    result = configure_graph_models(original_env, "embed-model", "768")

    assert result["DF_GRAPH__LLM_MODEL"] == "prior-llm"
    assert result["DF_GRAPH__ONTOLOGY_DISCOVERY_LLM_MODEL"] == "prior-discovery-llm"


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_graph_models_uses_user_answers_for_llms(mock_echo):
    mock_echo.prompt.side_effect = ["user-llm", "user-discovery-llm"]

    result = configure_graph_models({}, "embed-model", "768")

    assert result["DF_GRAPH__LLM_MODEL"] == "user-llm"
    assert result["DF_GRAPH__ONTOLOGY_DISCOVERY_LLM_MODEL"] == "user-discovery-llm"


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_graph_models_uses_dense_default_embedding_when_vector_db_is_sparse(mock_echo):
    mock_echo.prompt.side_effect = lambda message, default: default

    result = configure_graph_models({}, SPARSE_EMBEDDING_MODEL, SPARSE_EMBEDDING_SIZE)

    assert result["DF_GRAPH__EMBEDDING_MODEL"] == DF_GRAPH_EMBEDDING_MODEL
    assert result["DF_GRAPH__EMBEDDING_DIM"] == str(DF_GRAPH_EMBEDDING_DIM)
    assert mock_echo.warning.call_count == 1
    assert mock_echo.prompt.call_count == 4


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_graph_models_sparse_defaults_embedding_to_prior_dense_graph_model(mock_echo):
    mock_echo.prompt.side_effect = lambda message, default: default
    original_env = {"df_graph": {"embedding_model": "prior-dense", "embedding_dim": 768}}

    result = configure_graph_models(original_env, SPARSE_EMBEDDING_MODEL, SPARSE_EMBEDDING_SIZE)

    assert result["DF_GRAPH__EMBEDDING_MODEL"] == "prior-dense"
    assert result["DF_GRAPH__EMBEDDING_DIM"] == "768"


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_graph_models_sparse_ignores_prior_sparse_graph_embedding(mock_echo):
    mock_echo.prompt.side_effect = lambda message, default: default
    original_env = {"df_graph": {"embedding_model": SPARSE_EMBEDDING_MODEL, "embedding_dim": 2048}}

    result = configure_graph_models(original_env, SPARSE_EMBEDDING_MODEL, SPARSE_EMBEDDING_SIZE)

    assert result["DF_GRAPH__EMBEDDING_MODEL"] == DF_GRAPH_EMBEDDING_MODEL
    assert result["DF_GRAPH__EMBEDDING_DIM"] == str(DF_GRAPH_EMBEDDING_DIM)


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_graph_models_sparse_uses_user_answers_for_embedding(mock_echo):
    mock_echo.prompt.side_effect = ["user-llm", "user-discovery-llm", "user-dense", "512"]

    result = configure_graph_models({}, SPARSE_EMBEDDING_MODEL, SPARSE_EMBEDDING_SIZE)

    assert result["DF_GRAPH__EMBEDDING_MODEL"] == "user-dense"
    assert result["DF_GRAPH__EMBEDDING_DIM"] == "512"


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_graph_models_keeps_server_embedding_and_notes_other_request(mock_echo: mock.MagicMock):
    mock_echo.prompt.side_effect = lambda message, default: default
    server_graph = {"embedding_model": "server-model", "embedding_dim": 1024}

    result = configure_graph_models({}, "new-model", "768", server_graph)

    assert result["DF_GRAPH__EMBEDDING_MODEL"] == "server-model"
    assert result["DF_GRAPH__EMBEDDING_DIM"] == "1024"
    assert mock_echo.warning.call_count == 1
    assert "keeps using server-model (size 1024), not new-model (size 768)" in mock_echo.warning.call_args.args[0]
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_graph_models_keeps_server_embedding_size_when_only_size_differs(mock_echo: mock.MagicMock):
    mock_echo.prompt.side_effect = lambda message, default: default
    server_graph = {"embedding_model": "embed-model", "embedding_dim": 1024}

    result = configure_graph_models({}, "embed-model", "768", server_graph)

    assert result["DF_GRAPH__EMBEDDING_MODEL"] == "embed-model"
    assert result["DF_GRAPH__EMBEDDING_DIM"] == "1024"
    assert mock_echo.warning.call_count == 1
    assert "keeps using embed-model (size 1024), not embed-model (size 768)" in mock_echo.warning.call_args.args[0]


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_graph_models_says_nothing_when_server_embedding_matches_request(mock_echo: mock.MagicMock):
    mock_echo.prompt.side_effect = lambda message, default: default
    server_graph = {"embedding_model": "embed-model", "embedding_dim": 768}

    result = configure_graph_models({}, "embed-model", "768", server_graph)

    assert result["DF_GRAPH__EMBEDDING_MODEL"] == "embed-model"
    assert result["DF_GRAPH__EMBEDDING_DIM"] == "768"
    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_graph_models_uses_request_for_embedding_field_server_graph_lacks(mock_echo: mock.MagicMock):
    mock_echo.prompt.side_effect = lambda message, default: default

    result = configure_graph_models({}, "new-model", "768", {"embedding_model": "server-model"})

    assert result["DF_GRAPH__EMBEDDING_MODEL"] == "server-model"
    assert result["DF_GRAPH__EMBEDDING_DIM"] == "768"


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_graph_models_uses_request_when_server_graph_is_empty(mock_echo: mock.MagicMock):
    mock_echo.prompt.side_effect = lambda message, default: default

    result = configure_graph_models({}, "new-model", "768", {})

    assert result["DF_GRAPH__EMBEDDING_MODEL"] == "new-model"
    assert result["DF_GRAPH__EMBEDDING_DIM"] == "768"
    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_graph_models_keeps_server_embedding_over_dense_answers_for_sparse_vector_db(
    mock_echo: mock.MagicMock,
):
    mock_echo.prompt.side_effect = ["llm", "discovery-llm", "other-dense", "512"]
    server_graph = {"embedding_model": "server-dense", "embedding_dim": 768}

    result = configure_graph_models({}, SPARSE_EMBEDDING_MODEL, SPARSE_EMBEDDING_SIZE, server_graph)

    assert result["DF_GRAPH__EMBEDDING_MODEL"] == "server-dense"
    assert result["DF_GRAPH__EMBEDDING_DIM"] == "768"
    assert mock_echo.warning.call_count == 2
    assert "keeps using server-dense (size 768), not other-dense (size 512)" in mock_echo.warning.call_args.args[0]


@mock.patch("deepfellow.server.utils.configure.configure_graph_models", return_value=GRAPH_MODEL_ENVS)
@mock.patch("deepfellow.server.utils.configure.generate_password", return_value="generated-password")
@mock.patch("deepfellow.server.utils.configure.is_custom_falkordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.should_use_falkordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_falkordb_managed_passes_server_graph_to_graph_models(
    mock_echo, mock_should_use_falkordb, mock_is_custom, mock_generate_password, mock_configure_graph_models
):
    server_graph = {"embedding_model": "server-model", "embedding_dim": 1024}

    configure_falkordb(True, DF_FALKORDB_URL, "", "", "embed-model", "768", None, server_graph)

    assert mock_configure_graph_models.call_args == mock.call({}, "embed-model", "768", server_graph)


@mock.patch("deepfellow.server.utils.configure.configure_graph_models", return_value=GRAPH_MODEL_ENVS)
@mock.patch("deepfellow.server.utils.configure.is_custom_falkordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.should_use_falkordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_falkordb_custom_passes_server_graph_to_graph_models(
    mock_echo, mock_should_use_falkordb, mock_is_custom, mock_configure_graph_models
):
    mock_echo.prompt_until_valid.side_effect = ["custom-falkordb:6379", "custom-password"]
    server_graph = {"embedding_model": "server-model", "embedding_dim": 1024}

    configure_falkordb(True, "custom-falkordb:6379", "", "", "embed-model", "768", None, server_graph)

    assert mock_configure_graph_models.call_args == mock.call({}, "embed-model", "768", server_graph)


@mock.patch("deepfellow.server.utils.configure.generate_password", return_value="generated-password")
@mock.patch("deepfellow.server.utils.configure.is_custom_falkordb", return_value=False)
@mock.patch("deepfellow.server.utils.configure.should_use_falkordb", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_falkordb_managed_uses_dense_graph_embedding_when_vector_db_is_sparse(
    mock_echo, mock_should_use_falkordb, mock_is_custom, mock_generate_password
):
    mock_echo.prompt.side_effect = lambda message, default: default

    result = configure_falkordb(True, DF_FALKORDB_URL, "", "", SPARSE_EMBEDDING_MODEL, SPARSE_EMBEDDING_SIZE)

    assert result.envs["DF_GRAPH__EMBEDDING_MODEL"] == DF_GRAPH_EMBEDDING_MODEL
    assert result.envs["DF_GRAPH__EMBEDDING_DIM"] == str(DF_GRAPH_EMBEDDING_DIM)


@mock.patch("deepfellow.server.utils.configure.echo")
def test_is_custom_rabbitmq_true_when_url_changed(mock_echo):
    result = is_custom_rabbitmq("custom-rabbitmq:5672")

    assert result is True
    assert mock_echo.confirm.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_is_custom_rabbitmq_false_when_default_and_local_confirmed(mock_echo):
    mock_echo.confirm.return_value = True

    result = is_custom_rabbitmq(DF_RABBITMQ_URL)

    assert result is False
    assert mock_echo.confirm.call_args == mock.call(
        "Install a local RabbitMQ for DeepFellow Server?", default=True, ignore_yes=True
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_is_custom_rabbitmq_true_when_default_and_local_declined(mock_echo):
    mock_echo.confirm.return_value = False

    result = is_custom_rabbitmq(DF_RABBITMQ_URL)

    assert result is True


@mock.patch("deepfellow.server.utils.configure.generate_password")
@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=False)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_nightshift_always_mode_generates_missing_rabbitmq_credentials(
    mock_echo, mock_is_custom, mock_generate_password
):
    mock_echo.choice.return_value = "always"
    mock_generate_password.side_effect = ["generated-password", "generated-user"]

    result = configure_nightshift("always", "", "", DF_RABBITMQ_URL, "", "")

    assert result.envs == {
        "DF_NIGHTSHIFT_MODE": "always",
        "DF_RABBITMQ_URL": f"rabbitmq:{DF_RABBITMQ_PORT}",
        "DF_RABBITMQ_USER": "generated-user",
        "DF_RABBITMQ_PASSWORD": "generated-password",
    }
    assert result.docker_compose == DOCKER_COMPOSE_RABBITMQ
    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.utils.configure.generate_password")
@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=False)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_nightshift_managed_preserves_existing_password_on_reconfigure(
    mock_echo, mock_is_custom, mock_generate_password
):
    mock_echo.choice.return_value = "always"
    original_env = {"df_rabbitmq_user": "existing-user", "df_rabbitmq_password": "existing-password"}

    result = configure_nightshift("always", "", "", DF_RABBITMQ_URL, "", "", original_env)

    assert result.envs["DF_RABBITMQ_USER"] == "existing-user"
    assert result.envs["DF_RABBITMQ_PASSWORD"] == "existing-password"
    assert mock_generate_password.call_count == 0


@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_nightshift_custom_rabbitmq_prompts_for_host_port_username_and_password(mock_echo, mock_is_custom):
    mock_echo.choice.return_value = "always"
    mock_echo.prompt_until_valid.side_effect = ["custom-rabbitmq:5672", "custom-user", "custom-password"]

    result = configure_nightshift("always", "", "", "custom-rabbitmq:5672", "custom-user", "custom-password")

    assert result.envs == {
        "DF_NIGHTSHIFT_MODE": "always",
        "DF_RABBITMQ_URL": "custom-rabbitmq:5672",
        "DF_RABBITMQ_USER": "custom-user",
        "DF_RABBITMQ_PASSWORD": "custom-password",
    }
    assert result.docker_compose == {}


@mock.patch("deepfellow.server.utils.configure.ensure_linger_enabled")
@mock.patch("deepfellow.server.utils.configure.assert_systemd_available")
@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=False)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_nightshift_shift_mode_prompts_for_hours_and_warns(
    mock_echo, mock_is_custom, mock_assert_systemd, mock_ensure_linger
):
    mock_echo.choice.return_value = "shift"
    mock_echo.prompt_until_valid.side_effect = ["22:00", "06:00"]

    result = configure_nightshift("shift", "", "", DF_RABBITMQ_URL, "user", "password")

    assert result.envs["DF_NIGHTSHIFT_MODE"] == "shift"
    assert result.envs["DF_NIGHTSHIFT_START"] == "22:00"
    assert result.envs["DF_NIGHTSHIFT_STOP"] == "06:00"
    assert mock_echo.warning.call_count == 1
    assert mock_assert_systemd.call_count == 1
    # Enabling linger belongs at resolve()-time too - it can prompt/exit, which apply() must
    # never do. See deepfellow.server.utils.systemd.ensure_linger_enabled.
    assert mock_ensure_linger.call_count == 1


@mock.patch("deepfellow.server.utils.configure.ensure_linger_enabled")
@mock.patch("deepfellow.server.utils.configure.assert_systemd_available")
@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=False)
def test_configure_nightshift_shift_mode_non_interactive_uses_default_hours_without_prompting(
    mock_is_custom, mock_assert_systemd, mock_ensure_linger
):
    """Regression test: `original_default` for the start/stop prompts must match the CLI flags'
    own blank ("") default, not the suggested hour ("22:00"/"06:00") - otherwise an unprovided
    --nightshift-start/--nightshift-stop looks like an explicitly-given empty string, which
    validate_truthy("") rejects. Interactively that's only a spurious error message before the
    real prompt still appears; non-interactively there's no retry loop, so it crashed the whole
    install with `typer.BadParameter: Value can't be empty.`. Deliberately does NOT mock `echo` -
    this exercises the real get_return_value()/prompt_until_valid() logic, which a fully-mocked
    echo would hide."""
    state.non_interactive = True

    result = configure_nightshift("shift", "", "", DF_RABBITMQ_URL, "user", "password")

    assert result.envs["DF_NIGHTSHIFT_START"] == "22:00"
    assert result.envs["DF_NIGHTSHIFT_STOP"] == "06:00"


@mock.patch("deepfellow.server.utils.configure.assert_systemd_available")
@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=False)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_nightshift_always_mode_does_not_check_systemd(mock_echo, mock_is_custom, mock_assert_systemd):
    mock_echo.choice.return_value = "always"

    configure_nightshift("always", "", "", DF_RABBITMQ_URL, "user", "password")

    assert mock_assert_systemd.call_count == 0


@mock.patch("deepfellow.server.utils.configure.is_systemd_available", return_value=True)
@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=False)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_nightshift_offers_shift_choice_when_systemd_available(
    mock_echo, mock_is_custom, mock_is_systemd_available
):
    mock_echo.choice.return_value = "always"

    configure_nightshift("always", "", "", DF_RABBITMQ_URL, "user", "password")

    assert mock_echo.choice.call_args.kwargs["choices"] == ["always", "shift"]


@mock.patch("deepfellow.server.utils.configure.is_systemd_available", return_value=False)
@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=False)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_nightshift_hides_shift_choice_when_systemd_unavailable(
    mock_echo, mock_is_custom, mock_is_systemd_available
):
    mock_echo.choice.return_value = "always"

    configure_nightshift("always", "", "", DF_RABBITMQ_URL, "user", "password")

    assert mock_echo.choice.call_args.kwargs["choices"] == ["always"]


@mock.patch("deepfellow.server.utils.configure.is_systemd_available", return_value=False)
@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=False)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_nightshift_clamps_default_when_stored_mode_unavailable(
    mock_echo, mock_is_custom, mock_is_systemd_available
):
    """A prior install had `shift` stored (systemd was available then); this run's host no longer
    has systemd, so `shift` is filtered out of `choices` - `default` must be clamped to something
    still in `choices`, or questionary.select() raises ValueError instead of prompting."""
    mock_echo.choice.return_value = "always"

    configure_nightshift("always", "", "", DF_RABBITMQ_URL, "user", "password", {"df_nightshift_mode": "shift"})

    assert mock_echo.choice.call_args.kwargs["choices"] == ["always"]
    assert mock_echo.choice.call_args.kwargs["default"] == "always"


@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=False)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_nightshift_always_mode_has_no_schedule_envs(mock_echo, mock_is_custom):
    mock_echo.choice.return_value = "always"

    result = configure_nightshift("always", "", "", DF_RABBITMQ_URL, "user", "password")

    assert "DF_NIGHTSHIFT_START" not in result.envs
    assert "DF_NIGHTSHIFT_STOP" not in result.envs


@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=True)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_nightshift_custom_rabbitmq_requires_username_and_password_to_be_uri_safe(mock_echo, mock_is_custom):
    """Unlike FalkorDB, RabbitMQ effectively requires a username, and both values are interpolated
    into an amqp:// URI as-is - so both go through the same non-empty, URI-safe validator."""
    mock_echo.choice.return_value = "always"
    mock_echo.prompt_until_valid.side_effect = ["custom-rabbitmq:5672", "custom-user", "custom-password"]

    configure_nightshift("always", "", "", "custom-rabbitmq:5672", "", "")

    username_call, password_call = mock_echo.prompt_until_valid.call_args_list[1:]
    assert username_call.args[0] == "Provide RabbitMQ username"
    assert username_call.args[1] is validate_rabbitmq_credential
    assert password_call.args[1] is validate_rabbitmq_credential


@pytest.mark.parametrize(("username", "password"), [("bad@user", ""), ("", "pass/word")])
@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=False)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_nightshift_local_rabbitmq_rejects_credentials_that_break_the_uri(
    mock_echo, mock_is_custom, username, password
):
    mock_echo.choice.return_value = "always"

    with pytest.raises(typer.BadParameter):
        configure_nightshift("always", "", "", DF_RABBITMQ_URL, username, password)


@mock.patch("deepfellow.server.utils.configure.ensure_linger_enabled")
@mock.patch("deepfellow.server.utils.configure.assert_systemd_available")
@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=False)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_nightshift_shift_mode_rejects_equal_start_and_stop(
    mock_echo, mock_is_custom, mock_assert_systemd, mock_ensure_linger
):
    """start == stop is never "within" the window, so the worker would always be stopped."""
    mock_echo.choice.return_value = "shift"
    mock_echo.prompt_until_valid.side_effect = ["22:00", "22:00"]

    with pytest.raises(typer.BadParameter):
        configure_nightshift("shift", "", "", DF_RABBITMQ_URL, "user", "password")


@pytest.mark.parametrize("force_provided_mode", [True, False])
@mock.patch("deepfellow.server.utils.configure.is_custom_rabbitmq", return_value=False)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_nightshift_passes_force_provided_mode_to_the_mode_choice(
    mock_echo, mock_is_custom, force_provided_mode
):
    """An explicit `--nightshift-mode always` equals the flag's own default, so without
    force_provided a stored `shift` would silently win on reinstall."""
    mock_echo.choice.return_value = "always"

    configure_nightshift("always", "", "", DF_RABBITMQ_URL, "user", "password", force_provided_mode=force_provided_mode)

    assert mock_echo.choice.call_args.kwargs["force_provided"] is force_provided_mode


@mock.patch("deepfellow.server.utils.configure.generate_password")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_local_rabbitmq_envs_generates_missing_credentials(
    mock_echo: mock.MagicMock, mock_generate_password: mock.MagicMock
):
    mock_generate_password.side_effect = ["generated-password", "generated-user"]

    result = local_rabbitmq_envs("", "")

    assert result.envs == {
        "DF_RABBITMQ_URL": f"rabbitmq:{DF_RABBITMQ_PORT}",
        "DF_RABBITMQ_USER": "generated-user",
        "DF_RABBITMQ_PASSWORD": "generated-password",
    }
    assert "guest" not in result.envs.values()
    assert result.docker_compose == DOCKER_COMPOSE_RABBITMQ


@mock.patch("deepfellow.server.utils.configure.generate_password")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_local_rabbitmq_envs_uses_given_credentials(mock_echo: mock.MagicMock, mock_generate_password: mock.MagicMock):
    result = local_rabbitmq_envs("df-user", "df-password")

    assert result.envs["DF_RABBITMQ_USER"] == "df-user"
    assert result.envs["DF_RABBITMQ_PASSWORD"] == "df-password"
    assert mock_generate_password.call_count == 0


@pytest.mark.parametrize(
    ("username", "password"),
    [
        ("bad user", "df-password"),
        ("df-user", "bad@password"),
    ],
)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_local_rabbitmq_envs_rejects_invalid_credentials(mock_echo: mock.MagicMock, username: str, password: str):
    with pytest.raises(typer.BadParameter):
        local_rabbitmq_envs(username, password)


@mock.patch("deepfellow.server.utils.configure.echo")
def test_external_rabbitmq_envs_prompts_for_missing_values(mock_echo: mock.MagicMock):
    mock_echo.prompt_until_valid.side_effect = ["mq.example:5672", "df-user", "df-password"]

    result = external_rabbitmq_envs("mq.example:5672", "", "", {"df_rabbitmq_user": "old-user"})

    assert result.envs == {
        "DF_RABBITMQ_URL": "mq.example:5672",
        "DF_RABBITMQ_USER": "df-user",
        "DF_RABBITMQ_PASSWORD": "df-password",
    }
    assert result.docker_compose == {}
    assert mock_echo.prompt_until_valid.call_count == 3
    assert mock_echo.prompt_until_valid.call_args_list[1] == mock.call(
        "Provide RabbitMQ username",
        validate_rabbitmq_credential,
        from_args="",
        original_default="",
        default="old-user",
    )


@mock.patch("deepfellow.server.utils.configure.echo")
def test_external_rabbitmq_envs_defaults_come_from_config_json_section_over_env(mock_echo: mock.MagicMock):
    mock_echo.prompt_until_valid.side_effect = ["mq.new:5673", "new-user", "new-password"]
    original_env = {
        "df_rabbitmq_url": "old.example:5672",
        "df_rabbitmq_user": "old-user",
        "df_rabbitmq_password": "old-password",
        "df_rabbitmq": {"host": "mq.new", "port": 5673, "username": "new-user", "password": "new-password"},
    }

    external_rabbitmq_envs("rabbitmq:5672", "", "", original_env)

    defaults = [call.kwargs["default"] for call in mock_echo.prompt_until_valid.call_args_list]
    assert defaults == ["mq.new:5673", "new-user", "new-password"]


@mock.patch.object(state, "non_interactive", True)
def test_external_rabbitmq_envs_fails_in_non_interactive_mode_without_username():
    with pytest.raises(typer.BadParameter):
        external_rabbitmq_envs("mq.example:5672", "", "")


@mock.patch("deepfellow.server.utils.configure.echo")
def test_external_rabbitmq_envs_warns_when_values_differ_from_config_json_section(mock_echo: mock.MagicMock):
    mock_echo.prompt_until_valid.side_effect = ["mq.new:5673", "same-user", "new-password"]
    original_env = {"df_rabbitmq": {"host": "mq.old", "port": 5672, "username": "same-user", "password": "old"}}

    external_rabbitmq_envs("rabbitmq:5672", "", "", original_env)

    assert mock_echo.warning.call_count == 1
    message = mock_echo.warning.call_args[0][0]
    assert "server config set" in message
    assert '"host": "mq.new"' in message
    assert '"password": "<password>"' in message
    assert "new-password" not in message
    assert "username" not in message


@mock.patch("deepfellow.server.utils.configure.echo")
def test_external_rabbitmq_envs_does_not_warn_when_values_match_config_json_section(mock_echo: mock.MagicMock):
    mock_echo.prompt_until_valid.side_effect = ["mq.example:5672", "user", "password"]
    original_env = {"df_rabbitmq": {"host": "mq.example", "port": 5672, "username": "user", "password": "password"}}

    external_rabbitmq_envs("rabbitmq:5672", "", "", original_env)

    assert mock_echo.warning.call_count == 0


@mock.patch("deepfellow.server.utils.configure.echo")
def test_local_rabbitmq_envs_warns_when_values_differ_from_config_json_section(mock_echo: mock.MagicMock):
    original_env = {"df_rabbitmq": {"host": "mq.old", "port": 5672, "username": "old-user", "password": "old"}}

    local_rabbitmq_envs("new-user", "new-password", original_env)

    assert mock_echo.warning.call_count == 1
    message = mock_echo.warning.call_args[0][0]
    assert "server config set" in message
    assert "new-password" not in message


@mock.patch("deepfellow.server.utils.configure.echo")
def test_external_rabbitmq_envs_warning_omits_password_when_it_is_unchanged(mock_echo: mock.MagicMock):
    mock_echo.prompt_until_valid.side_effect = ["mq.new:5672", "user", "password"]
    original_env = {"df_rabbitmq": {"host": "mq.old", "port": 5672, "username": "user", "password": "password"}}

    external_rabbitmq_envs("rabbitmq:5672", "", "", original_env)

    assert mock_echo.warning.call_count == 1
    assert '"host": "mq.new"' in mock_echo.warning.call_args[0][0]
    assert '"password"' not in mock_echo.warning.call_args[0][0]


@mock.patch("deepfellow.server.utils.configure.load_compose_file", return_value={})
@mock.patch("deepfellow.common.echo.Confirm.ask", return_value=False)
@mock.patch("deepfellow.common.echo.state", mock.Mock(yes=True, non_interactive=False))
def test_configure_otel_yes_flag_does_not_opt_in_to_opentelemetry(mock_ask, mock_load, tmp_directory):
    result = configure_otel(tmp_directory, None, None)

    assert mock_ask.call_count == 2
    assert result.envs == {}
    assert result.docker_compose == {}
    assert result.collector_config is None


@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value=None)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_postgres_local_generates_credentials(
    mock_echo: Mock, mock_resolve_volume: Mock, tmp_directory: Path
) -> None:
    result = configure_postgres(tmp_directory, False, "", "")

    assert result["DF_POSTGRES_URL"] == DF_POSTGRES_URL
    assert result["DF_POSTGRES_DB"] == DF_POSTGRES_DB
    assert result["DF_POSTGRES_PORT"] == "5432"
    assert result["DF_POSTGRES_USER"] == result["DF_POSTGRES_USER"].lower()
    assert len(result["DF_POSTGRES_PASSWORD"]) == 24
    assert mock_resolve_volume.call_args == mock.call(tmp_directory, "postgres")


@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value=None)
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_postgres_local_never_uses_placeholder_password(
    mock_echo: Mock, mock_resolve_volume: Mock, tmp_directory: Path
) -> None:
    original_env = {"df_postgres_user": "kept-user", "df_postgres_password": "change-me"}

    result = configure_postgres(tmp_directory, False, "", "", original_env=original_env)

    assert result["DF_POSTGRES_USER"] == "kept-user"
    assert result["DF_POSTGRES_PASSWORD"] not in ("", "change-me", "secret")
    assert mock_resolve_volume.call_count == 1


@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_postgres_local_keeps_existing_credentials(
    mock_echo: Mock, mock_resolve_volume: Mock, tmp_directory: Path
) -> None:
    original_env = {"df_postgres_user": "kept-user", "df_postgres_password": "kept-password", "df_postgres_db": "kept"}

    result = configure_postgres(tmp_directory, False, "", "", original_env=original_env, postgres_db="")

    assert result["DF_POSTGRES_USER"] == "kept-user"
    assert result["DF_POSTGRES_PASSWORD"] == "kept-password"
    assert result["DF_POSTGRES_DB"] == "kept"
    assert mock_resolve_volume.call_count == 0


@mock.patch("deepfellow.server.utils.configure.volume_exists", return_value=True)
@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value="server_postgres")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_postgres_local_refuses_other_password_for_existing_volume(
    mock_echo: Mock, mock_resolve_volume: Mock, mock_volume_exists: Mock, tmp_directory: Path
) -> None:
    original_env = {"df_postgres_user": "kept-user", "df_postgres_password": "kept-password"}

    with pytest.raises(typer.BadParameter, match="server_postgres"):
        configure_postgres(tmp_directory, False, "", "other-password", original_env=original_env)

    assert mock_volume_exists.call_args == mock.call("server_postgres")


@mock.patch("deepfellow.server.utils.configure.volume_exists", return_value=True)
@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value="server_postgres")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_postgres_local_refuses_other_user_for_existing_volume(
    mock_echo: Mock, mock_resolve_volume: Mock, mock_volume_exists: Mock, tmp_directory: Path
) -> None:
    original_env = {"df_postgres_user": "kept-user", "df_postgres_password": "kept-password"}

    with pytest.raises(typer.BadParameter, match="server_postgres"):
        configure_postgres(tmp_directory, False, "other-user", "", original_env=original_env)


@mock.patch("deepfellow.server.utils.configure.volume_exists", return_value=True)
@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value="server_postgres")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_postgres_local_accepts_same_password_for_existing_volume(
    mock_echo: Mock, mock_resolve_volume: Mock, mock_volume_exists: Mock, tmp_directory: Path
) -> None:
    original_env = {"df_postgres_user": "kept-user", "df_postgres_password": "kept-password"}

    result = configure_postgres(tmp_directory, False, "kept-user", "kept-password", original_env=original_env)

    assert result["DF_POSTGRES_PASSWORD"] == "kept-password"
    assert mock_resolve_volume.call_count == 0


@mock.patch("deepfellow.server.utils.configure.volume_exists", return_value=False)
@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value="server_postgres")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_postgres_local_accepts_other_password_without_volume(
    mock_echo: Mock, mock_resolve_volume: Mock, mock_volume_exists: Mock, tmp_directory: Path
) -> None:
    original_env = {"df_postgres_user": "kept-user", "df_postgres_password": "kept-password"}

    result = configure_postgres(tmp_directory, False, "", "other-password", original_env=original_env)

    assert result["DF_POSTGRES_PASSWORD"] == "other-password"
    assert mock_volume_exists.call_count == 1


@mock.patch("deepfellow.server.utils.configure._resolve_postgres_volume_conflict")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_postgres_local_checks_stale_volume_for_given_password_without_known_credentials(
    mock_echo: Mock, mock_resolve_conflict: Mock, tmp_directory: Path
) -> None:
    result = configure_postgres(tmp_directory, False, "", "given-password")

    assert mock_resolve_conflict.call_args == mock.call(tmp_directory)
    assert result["DF_POSTGRES_PASSWORD"] == "given-password"


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_postgres_rejects_placeholder_password(mock_echo: Mock, tmp_directory: Path) -> None:
    with pytest.raises(typer.BadParameter, match="placeholder"):
        configure_postgres(tmp_directory, False, "user", "change-me")


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_postgres_external_prompts_all_fields(mock_echo: Mock, tmp_directory: Path) -> None:
    mock_echo.prompt_until_valid.side_effect = ["db.example:5432", "pg-user", "pg-password", "pg-db"]

    result = configure_postgres(tmp_directory, True, "pg-user", "pg-password", "db.example:5432", "pg-db")

    assert result == {
        "DF_POSTGRES_URL": "db.example:5432",
        "DF_POSTGRES_USER": "pg-user",
        "DF_POSTGRES_PASSWORD": "pg-password",
        "DF_POSTGRES_DB": "pg-db",
    }
    assert mock_echo.prompt_until_valid.call_count == 4


@mock.patch("deepfellow.server.utils.configure.remove_volume")
@mock.patch("deepfellow.server.utils.configure.volume_exists", return_value=True)
@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value="server_postgres")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_resolve_postgres_volume_conflict_aborts_when_user_declines(
    mock_echo: Mock,
    mock_resolve_volume: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    tmp_directory: Path,
) -> None:
    mock_echo.confirm.return_value = False

    with pytest.raises(typer.Exit):
        _resolve_postgres_volume_conflict(tmp_directory)

    assert mock_remove_volume.call_count == 0


@mock.patch("deepfellow.server.utils.configure.remove_volume")
@mock.patch("deepfellow.server.utils.configure.volume_exists", return_value=True)
@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value="server_postgres")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_resolve_postgres_volume_conflict_removes_volume_when_user_confirms(
    mock_echo: Mock,
    mock_resolve_volume: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    tmp_directory: Path,
) -> None:
    mock_echo.confirm.return_value = True

    _resolve_postgres_volume_conflict(tmp_directory)

    assert mock_remove_volume.call_args == mock.call("server_postgres")
    # Like its MongoDB twin, --yes answers it for a volume a plain earlier install left (uninstall, install -y).
    assert mock_echo.confirm.call_args == mock.call(
        "Remove the existing volume 'server_postgres' now so new credentials will work?",
        default=False,
        ignore_yes=False,
    )


@pytest.mark.parametrize("kept_file", ["postgres-written", "postgres-rollback.env"])
@mock.patch("deepfellow.server.utils.configure.remove_volume")
@mock.patch("deepfellow.server.utils.configure.volume_exists", return_value=True)
@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value="server_postgres")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_resolve_postgres_volume_conflict_yes_does_not_answer_for_volume_kept_by_rollback(
    mock_echo: Mock,
    mock_resolve_volume: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    kept_file: str,
    tmp_directory: Path,
) -> None:
    (tmp_directory / kept_file).touch()
    mock_echo.confirm.return_value = False

    with pytest.raises(typer.Exit):
        _resolve_postgres_volume_conflict(tmp_directory)

    # The volume may hold the only copy of writes made before a rollback, so --yes doesn't answer.
    assert mock_echo.confirm.call_args.kwargs == {"default": False, "ignore_yes": True}
    assert mock_remove_volume.call_count == 0


@mock.patch("deepfellow.server.utils.configure.DF_SERVER_SNAPSHOT_DIRECTORY")
@mock.patch("deepfellow.server.utils.configure.remove_volume")
@mock.patch("deepfellow.server.utils.configure.volume_exists", return_value=True)
@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value="server_postgres")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_resolve_postgres_volume_conflict_yes_does_not_answer_for_volume_kept_after_uninstall(
    mock_echo: Mock,
    mock_resolve_volume: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    mock_snapshot_dir: Mock,
    tmp_directory: Path,
    tmp_path: Path,
) -> None:
    keep_dir = tmp_path / "db-snapshots"
    keep_dir.mkdir()
    (keep_dir / "server_postgres.env").write_text("DF_POSTGRES_USER=pg\n")
    mock_snapshot_dir.__truediv__.side_effect = keep_dir.__truediv__
    mock_echo.confirm.return_value = False

    with pytest.raises(typer.Exit):
        _resolve_postgres_volume_conflict(tmp_directory)

    assert mock_echo.confirm.call_args.kwargs == {"default": False, "ignore_yes": True}
    assert mock_remove_volume.call_count == 0


@mock.patch("deepfellow.server.utils.configure.remove_volume", side_effect=DockerError("volume in use"))
@mock.patch("deepfellow.server.utils.configure.volume_exists", return_value=True)
@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value="server_postgres")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_resolve_postgres_volume_conflict_exits_when_removal_fails(
    mock_echo: Mock,
    mock_resolve_volume: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    tmp_directory: Path,
) -> None:
    mock_echo.confirm.return_value = True

    with pytest.raises(typer.Exit) as exc_info:
        _resolve_postgres_volume_conflict(tmp_directory)

    assert exc_info.value.exit_code == 1
    assert isinstance(exc_info.value.__cause__, DockerError)
    assert mock_remove_volume.call_count == 1
    assert mock_remove_volume.call_args == mock.call("server_postgres")
    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call(
        "Failed to remove stale PostgreSQL volume 'server_postgres': volume in use"
    )


@mock.patch("deepfellow.server.utils.configure.remove_volume")
@mock.patch("deepfellow.server.utils.configure.volume_exists", return_value=True)
@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value="server_postgres")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_resolve_postgres_volume_conflict_reraises_original_error_in_debug_mode(
    mock_echo: Mock,
    mock_resolve_volume: Mock,
    mock_volume_exists: Mock,
    mock_remove_volume: Mock,
    tmp_directory: Path,
) -> None:
    state.debug = True
    mock_echo.confirm.return_value = True
    removal_error = DockerError("volume in use")
    mock_remove_volume.side_effect = removal_error

    with pytest.raises(DockerError) as exc_info:
        _resolve_postgres_volume_conflict(tmp_directory)

    assert exc_info.value is removal_error
    assert mock_echo.error.call_count == 1
    assert mock_echo.error.call_args == mock.call(
        "Failed to remove stale PostgreSQL volume 'server_postgres': volume in use"
    )


@mock.patch("deepfellow.server.utils.configure._resolve_postgres_volume_conflict")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_postgres_local_uses_given_database_name(
    mock_echo: Mock, mock_resolve_conflict: Mock, tmp_directory: Path
) -> None:
    result = configure_postgres(tmp_directory, False, "", "", postgres_db="other")

    assert result["DF_POSTGRES_URL"] == "postgres:5432"
    assert result["DF_POSTGRES_DB"] == "other"


@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_postgres_local_keeps_previous_database_name_when_none_given(
    mock_echo: Mock, tmp_directory: Path
) -> None:
    original_env = {"df_postgres_user": "u", "df_postgres_password": "kept-password", "df_postgres_db": "kept-db"}

    result = configure_postgres(tmp_directory, False, "", "", original_env=original_env)

    assert result["DF_POSTGRES_DB"] == "kept-db"


@mock.patch("deepfellow.server.utils.configure.volume_exists", return_value=True)
@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value="server_postgres")
@mock.patch("deepfellow.server.utils.configure.echo")
def test_configure_postgres_local_refuses_other_database_name_for_existing_volume(
    mock_echo: Mock, mock_resolve_volume: Mock, mock_volume_exists: Mock, tmp_directory: Path
) -> None:
    original_env = {"df_postgres_user": "u", "df_postgres_password": "kept-password", "df_postgres_db": "kept-db"}

    with pytest.raises(typer.BadParameter, match="--postgres-database-name"):
        configure_postgres(tmp_directory, False, "", "", postgres_db="other", original_env=original_env)


@mock.patch("deepfellow.server.utils.configure.remove_volume")
@mock.patch("deepfellow.server.utils.configure.volume_exists", return_value=True)
@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value="server_postgres")
def test_configure_postgres_reinstall_after_uninstall_with_yes_non_interactive_removes_stale_volume(
    mock_resolve_volume: Mock, mock_volume_exists: Mock, mock_remove_volume: Mock, tmp_directory: Path
) -> None:
    # `server uninstall` keeps the volume and deletes .env; `server install -y --non-interactive` must not exit 1.
    state.yes = True
    state.non_interactive = True

    result = configure_postgres(tmp_directory, False, "", "")

    assert mock_remove_volume.call_args == mock.call("server_postgres")
    assert result["DF_POSTGRES_PASSWORD"]


@mock.patch("deepfellow.server.utils.configure.remove_volume")
@mock.patch("deepfellow.server.utils.configure.volume_exists", return_value=True)
@mock.patch("deepfellow.server.utils.configure.resolve_compose_volume_name", return_value="server_postgres")
def test_configure_postgres_with_yes_non_interactive_keeps_volume_kept_by_rollback(
    mock_resolve_volume: Mock, mock_volume_exists: Mock, mock_remove_volume: Mock, tmp_directory: Path
) -> None:
    (tmp_directory / "postgres-written").touch()
    state.yes = True
    state.non_interactive = True

    with pytest.raises(typer.Exit) as exc_info:
        configure_postgres(tmp_directory, False, "", "")

    assert exc_info.value.exit_code == 1
    assert mock_remove_volume.call_count == 0
