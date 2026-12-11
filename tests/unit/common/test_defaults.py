# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import json
import re
from typing import Any

import pytest

from deepfellow.common.defaults import (
    DOCKER_COMPOSE_FALKORDB,
    DOCKER_COMPOSE_INFRA,
    DOCKER_COMPOSE_MILVUS,
    DOCKER_COMPOSE_MONGO_DB,
    DOCKER_COMPOSE_QDRANT,
    DOCKER_COMPOSE_RABBITMQ,
    DOCKER_COMPOSE_SERVER_BASE_ENVS,
    ETCD_UPGRADE_PATH,
    FALKORDB_UPGRADE_PATH,
    MILVUS_UPGRADE_PATH,
    MONGO_REPLICA_SET,
    MONGO_UPGRADE_PATH,
    OTEL_COLLECTOR_CONFIG,
    OTEL_COLLECTOR_CONFIG_DEBUG_ONLY,
    QDRANT_UPGRADE_PATH,
    RABBITMQ_UPGRADE_PATH,
    SEAWEEDFS_UPGRADE_PATH,
    SSL_CERT_FILE_ENV,
    VOLUME_HELPER_IMAGE,
    mongo_replica_set_service,
)


def test_mongo_replica_set_service_has_no_host_ports() -> None:
    service = mongo_replica_set_service("db", "vol", "root", "PW", "KEY")["db"]

    assert "ports" not in service


def test_mongo_replica_set_service_uses_name_for_container_volume_and_member_host() -> None:
    service = mongo_replica_set_service("my-db", "my-vol", "root", "PW", "KEY")["my-db"]

    assert service["container_name"] == "my-db"
    assert service["volumes"] == ["my-vol:/data/db"]
    assert 'host: "my-db:27017"' in service["healthcheck"]["test"][-1]


def test_mongo_replica_set_service_healthcheck_initiates_only_when_missing_and_requires_primary() -> None:
    service = mongo_replica_set_service("db", "vol", "root", "PW", "KEY")["db"]

    healthcheck = service["healthcheck"]
    assert healthcheck["test"][0] == "CMD-SHELL"
    script = healthcheck["test"][-1]
    assert "try { rs.status() } catch (e) { rs.initiate(" in script
    assert script.endswith("quit(db.hello().isWritablePrimary ? 0 : 1)'")
    assert '{_id: "rs0", members: [{_id: 0, host: "db:27017"}]}' in script
    assert healthcheck["retries"] == 20
    assert service["command"][:3] == ["mongod", "--replSet", MONGO_REPLICA_SET]


def test_mongo_replica_set_service_requires_authentication_with_keyfile() -> None:
    service = mongo_replica_set_service("db", "vol", "root", "PW", "KEY")["db"]

    assert "MONGO_INITDB_ROOT_USERNAME=root" in service["environment"]
    assert "MONGO_INITDB_ROOT_PASSWORD=${PW}" in service["environment"]
    assert "MONGO_KEY=${KEY}" in service["environment"]
    assert service["command"][-2:] == ["--keyFile", "/data/keyfile"]
    assert "--authenticationDatabase admin" in service["healthcheck"]["test"][-1]
    assert "ports" not in service


def test_mongo_replica_set_service_two_callers_differ_only_by_name_and_volume() -> None:
    first = mongo_replica_set_service("name-one", "vol-one", "root", "PW", "KEY")["name-one"]
    second = mongo_replica_set_service("name-two", "vol-two", "root", "PW", "KEY")["name-two"]

    assert first["container_name"] != second["container_name"]
    assert first["volumes"] != second["volumes"]
    normalised = json.dumps(second).replace("name-two", "name-one").replace("vol-two", "vol-one")
    assert normalised == json.dumps(first)


def test_ssl_cert_file_env_points_at_ca_bundle_in_trust_dir() -> None:
    assert SSL_CERT_FILE_ENV == "SSL_CERT_FILE=/trust/ca-bundle.pem"


def test_docker_compose_infra_environment_contains_ssl_cert_file() -> None:
    assert SSL_CERT_FILE_ENV in DOCKER_COMPOSE_INFRA["infra"].get("environment", [])


def test_docker_compose_server_base_envs_contains_ssl_cert_file() -> None:
    assert SSL_CERT_FILE_ENV in DOCKER_COMPOSE_SERVER_BASE_ENVS


OTEL_COLLECTOR_CONFIGS = pytest.mark.parametrize(
    "config", [OTEL_COLLECTOR_CONFIG, OTEL_COLLECTOR_CONFIG_DEBUG_ONLY], ids=("elasticsearch", "debug_only")
)


@OTEL_COLLECTOR_CONFIGS
def test_otel_collector_config_http_receiver_includes_metadata(config: dict[str, Any]) -> None:
    assert config["receivers"]["otlp"]["protocols"]["http"]["include_metadata"] is True


@OTEL_COLLECTOR_CONFIGS
def test_otel_collector_config_processors_only_copy_project_id(config: dict[str, Any]) -> None:
    assert "resource" not in config["processors"]
    assert config["processors"]["attributes/df-project"] == {
        "actions": [
            {"key": "df.project.id", "from_context": "metadata.x-df-project-id", "action": "insert"},
        ],
    }


@OTEL_COLLECTOR_CONFIGS
@pytest.mark.parametrize("pipeline", ["traces", "logs"])
def test_otel_collector_config_project_id_set_before_batch(config: dict[str, Any], pipeline: str) -> None:
    processors = config["service"]["pipelines"][pipeline]["processors"]

    assert processors.index("attributes/df-project") < processors.index("batch")


UPGRADE_PATHS = pytest.mark.parametrize(
    ("path", "service"),
    [
        (QDRANT_UPGRADE_PATH, DOCKER_COMPOSE_QDRANT["qdrant"]),
        (ETCD_UPGRADE_PATH, DOCKER_COMPOSE_MILVUS["etcd"]),
        (SEAWEEDFS_UPGRADE_PATH, DOCKER_COMPOSE_MILVUS["seaweedfs"]),
        (MILVUS_UPGRADE_PATH, DOCKER_COMPOSE_MILVUS["milvus"]),
        (MONGO_UPGRADE_PATH, DOCKER_COMPOSE_MONGO_DB["mongo"]),
        (FALKORDB_UPGRADE_PATH, DOCKER_COMPOSE_FALKORDB["falkordb"]),
        (RABBITMQ_UPGRADE_PATH, DOCKER_COMPOSE_RABBITMQ["rabbitmq"]),
    ],
)


@UPGRADE_PATHS
def test_upgrade_path_ends_with_bundled_image(path: tuple[str, ...], service: dict[str, Any]) -> None:
    assert path[-1] == service["image"]


@UPGRADE_PATHS
def test_upgrade_path_pins_every_step_by_digest(path: tuple[str, ...], service: dict[str, Any]) -> None:
    assert all(re.search(r":[^/@]+@sha256:[0-9a-f]{64}$", image) for image in path)


def test_qdrant_upgrade_path_goes_one_minor_version_at_a_time() -> None:
    minors = [int(re.search(r":v1\.(\d+)\.", image)[1]) for image in QDRANT_UPGRADE_PATH]  # type: ignore[index]

    assert minors == [16, 17, 18, 19]


def test_volume_helper_image_is_pinned_by_digest() -> None:
    assert re.fullmatch(r"debian:[^@]+@sha256:[0-9a-f]{64}", VOLUME_HELPER_IMAGE)
