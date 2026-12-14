# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Default config values."""

from enum import Enum
from pathlib import Path
from typing import Any, TypedDict

DF_DEEPFELLOW_DIRECTORY = Path.home() / ".deepfellow"

DF_CLI_CONFIG_PATH = DF_DEEPFELLOW_DIRECTORY / "config"  # env style config file
DF_CLI_SECRETS_PATH = DF_DEEPFELLOW_DIRECTORY / "secrets"  # env style secrets file

DF_SUITE_INSTALL_STATE_FILE = DF_DEEPFELLOW_DIRECTORY / "suite_install_state.json"

# The pyproject version on main is treated as the latest release; a non-X.Y.Z version is ignored.
DF_CLI_LATEST_PYPROJECT_URL = "https://raw.githubusercontent.com/simplito/deepfellow-cli/main/pyproject.toml"
DF_UPDATE_CHECK_INTERVAL_SECONDS = 24 * 60 * 60
DF_UPDATE_CHECK_TIMEOUT_SECONDS = 2.0
DF_NO_UPDATE_CHECK_ENV = "DF_NO_UPDATE_CHECK"

DF_INFRA_DIRECTORY = DF_DEEPFELLOW_DIRECTORY / "infra"
DF_INFRA_IMAGE_HUB = "hub.simplito.com/deepfellow/deepfellow-infra"
DF_INFRA_PORT = 8086
# Host address the Infra API port is published on; empty means all interfaces (IPv4 and IPv6).
DF_INFRA_BIND_ADDRESS = ""
INFRA_BIND_ADDRESS = f"${{DF_INFRA_BIND_ADDRESS-{DF_INFRA_BIND_ADDRESS}}}"
DF_INFRA_URL = f"http://infra:{DF_INFRA_PORT}"
DF_INFRA_DOCKER_NETWORK = "deepfellow-infra-net"
DF_INFRA_STORAGE_DIR = DF_INFRA_DIRECTORY / "storage"
DF_INFRA_NAME = "infra"
# How long `start_infra()` waits for Infra to finish pulling service images it needs at startup
# (it serves no /health until they are pulled, so `docker compose up --wait` gives up first).
INFRA_PULL_WAIT_TIMEOUT_SECONDS = 30 * 60

DF_SERVER_DIRECTORY = DF_DEEPFELLOW_DIRECTORY / "server"
DF_SERVER_IMAGE_HUB = "hub.simplito.com/deepfellow/deepfellow-server"
DF_SERVER_PORT = 8000
# Host address the Server API port is published on; empty means all interfaces (IPv4 and IPv6).
DF_SERVER_BIND_ADDRESS = ""
SERVER_BIND_ADDRESS = f"${{DF_SERVER_BIND_ADDRESS-{DF_SERVER_BIND_ADDRESS}}}"
# NOTE: uploaded files, used by vector stores
DF_SERVER_STORAGE_DIRECTORY = DF_DEEPFELLOW_DIRECTORY / DF_SERVER_DIRECTORY / "storage"

UVICORN_SSL_ENVS = {"UVICORN_SSL_KEYFILE": "/ssl/key.pem", "UVICORN_SSL_CERTFILE": "/ssl/cert.pem"}

# CA trust: a bundle of public CAs plus the internal CA chain, written to `<install dir>/trust/ca-bundle.pem` and
# mounted read-only at `/trust`. `SSL_CERT_FILE` points Python TLS clients at it: httpx and LiteLLM load only this
# file; aiohttp, websockets and urllib load it in place of the default CA file and still search the system CA
# directory. Clients with their own CA source (e.g. `requests`) ignore it.
CA_BUNDLE_FILENAME = "ca-bundle.pem"
CA_TRUST_DIRNAME = "trust"
CA_TRUST_CONTAINER_DIR = "/trust"
SSL_CERT_FILE_ENV = f"SSL_CERT_FILE={CA_TRUST_CONTAINER_DIR}/{CA_BUNDLE_FILENAME}"

DF_MONGO_DB = "deepfellow"

# Database backend of DeepFellow Server (`DF_DB_BACKEND`). An install has exactly one of them.
DB_BACKEND_MONGO = "mongo"
DB_BACKEND_POSTGRES = "postgres"
# New installs use PostgreSQL; an existing install without `DF_DB_BACKEND` is on MongoDB.
LEGACY_DB_BACKEND = DB_BACKEND_MONGO

DF_POSTGRES_URL = "postgres:5432"
DF_POSTGRES_PORT = 5432
DF_POSTGRES_DB = "deepfellow"
# `.env` keys of each backend; an install's `.env` holds only those of its `DF_DB_BACKEND`.
MONGO_ENV_KEYS = (
    "DF_MONGO_URL",
    "DF_MONGO_USER",
    "DF_MONGO_PASSWORD",
    "DF_MONGO_DB",
    "DF_MONGO_PORT",
    "DF_MONGO_INITDB_ROOT_USERNAME",
    "DF_MONGO_INITDB_ROOT_PASSWORD",
)
POSTGRES_ENV_KEYS = (
    "DF_POSTGRES_URL",
    "DF_POSTGRES_USER",
    "DF_POSTGRES_PASSWORD",
    "DF_POSTGRES_DB",
    "DF_POSTGRES_PORT",
)
# Not in POSTGRES_ENV_KEYS: they stay in `.env` through a rollback, so a retried migration uses them too.
POSTGRES_TLS_ENV_KEYS = ("DF_POSTGRES_SSLMODE", "DF_POSTGRES_SSLROOTCERT")
# Passwords DeepFellow Server refuses for PostgreSQL (see its `server/core/postgres.py`), plus its own default.
POSTGRES_PLACEHOLDER_PASSWORDS = frozenset({"", "change-me", "secret"})

# MongoDB snapshots taken by the migration of `server update`. Outside the install directory, which
# `server uninstall` deletes.
DF_SERVER_SNAPSHOT_DIRECTORY = DF_DEEPFELLOW_DIRECTORY / "db-snapshots"
# In the install directory: the `.env` values of the backend a migration or rollback left behind,
# whose Docker volume is kept but no longer a service volume of the install.
MONGO_ROLLBACK_ENV = "mongo-rollback.env"
POSTGRES_ROLLBACK_ENV = "postgres-rollback.env"
# In the install directory: the `mongo` service of `compose.yaml` as it was at the migration, for a rollback.
MONGO_ROLLBACK_SERVICE = "mongo-rollback.yaml"
# In the install directory: present while PostgreSQL may hold rows from a cutover that the install no longer uses.
POSTGRES_WRITTEN_MARKER = "postgres-written"
# In the install directory: the image a migration replaced and the one it pinned, while the migration may still need
# to pin the replaced one again - kept after a migration cut off before it could (power loss, kill -9).
MIGRATION_IMAGE_PIN_ENV = "migration-image-pin.env"
# Under the snapshot directory, so the backups of a bundled service upgrade outlive `server uninstall` as well.
SERVICE_BACKUPS_SUBDIRECTORY = "service-backups"
# In the install directory: the progress of a bundled service upgrade, present while one is unfinished.
SERVICE_UPGRADE_RECORD = "service-upgrade.json"
# In the install directory: held while a bundled service upgrade runs, so two can't run at once.
SERVICE_UPGRADE_LOCK = "service-upgrade.lock"
# The services of an install that run DeepFellow Server's image and write to its databases.
SERVER_SERVICES = ("server", "nightshift")

# Host address for ports of server-only services; `-` keeps an empty value (all interfaces).
DF_INTERNAL_BIND_ADDRESS = "127.0.0.1"
INTERNAL_BIND_ADDRESS = f"${{DF_INTERNAL_BIND_ADDRESS-{DF_INTERNAL_BIND_ADDRESS}}}"

DOCKER_COMPOSE_CONFIG_FILENAME = "compose.yaml"

# ================
# Vector databases
# ================


class VectorDBTypeChoice(str, Enum):
    milvus = "milvus"
    qdrant = "qdrant"


ALLOWED_VECTOR_DB_TYPES = [e.value for e in VectorDBTypeChoice]
QDRANT_DATABASE_URL = "http://qdrant:6333"
SPARSE_EMBEDDING_MODEL = "deepfellow-bge-m3"
SPARSE_EMBEDDING_SIZE = 1024
DOC_CHUNKER_STT_MODEL = "Systran/faster-whisper-large-v3"

DEFAULT_EMBEDDING = {
    "embedding": {"active": 1, "endpoint": "openai", "model": "mxbai-embed-large", "size": "1024"},
}
QDRANT_DATABASE: dict[str, Any] = {
    "provider": {
        "active": 1,
        "type": "qdrant",
        "url": QDRANT_DATABASE_URL,
    }
} | DEFAULT_EMBEDDING
MILVUS_DATABASE_URL = "http://milvus:19530"
MILVUS_DATABASE: dict[str, Any] = {
    "provider": {
        "active": 1,
        "type": "milvus",
        "url": MILVUS_DATABASE_URL,
        "db": "deepfellow",
    }
} | DEFAULT_EMBEDDING
# Define the default vector database.
DEFAULT_VECTOR_DATABASE_TYPE = "qdrant"
VECTOR_DATABASES = {"qdrant": QDRANT_DATABASE, "milvus": MILVUS_DATABASE}
DEFAULT_VECTOR_DATABASE = VECTOR_DATABASES[DEFAULT_VECTOR_DATABASE_TYPE]

# ==============
# Docker compose
# ==============


class _ServiceConfigOptional(TypedDict, total=False):
    """Optional fields of a Docker Compose service definition."""

    container_name: str
    depends_on: dict[str, Any]
    environment: list[str]
    pull_policy: str
    volumes: list[str]
    networks: list[str]


class ServiceConfig(_ServiceConfigOptional):
    """Shape of a single Docker Compose service definition."""

    image: str
    ports: list[str]
    restart: str
    healthcheck: dict[str, Any]


DOCKER_COMPOSE_INFRA: dict[str, ServiceConfig] = {
    DF_INFRA_NAME: {
        "image": "${DF_INFRA_IMAGE}",
        "ports": [f"{INFRA_BIND_ADDRESS}:${{DF_INFRA_PORT}}:8086"],
        "environment": [
            "DF_NAME=${DF_NAME}",
            "DF_INFRA_ADMIN_API_KEY=${DF_INFRA_ADMIN_API_KEY}",
            "DF_INFRA_API_KEY=${DF_INFRA_API_KEY}",
            "DF_INFRA_URL=${DF_INFRA_URL}",
            "DF_MESH_KEY=${DF_MESH_KEY}",
            "DF_CONNECT_TO_MESH_URL=${DF_CONNECT_TO_MESH_URL}",
            "DF_CONNECT_TO_MESH_KEY=${DF_CONNECT_TO_MESH_KEY}",
            "DF_DOCKER_SUBNET=${DF_INFRA_DOCKER_SUBNET}",
            "DF_COMPOSE_PREFIX=${DF_INFRA_COMPOSE_PREFIX}",
            "DF_HUGGING_FACE_TOKEN=${DF_HUGGING_FACE_TOKEN}",
            "DF_CIVITAI_TOKEN=${DF_CIVITAI_TOKEN}",
            "DF_STORAGE_DIR=${DF_INFRA_STORAGE_DIR}",
            "DF_METRICS_USERNAME=${DF_METRICS_USERNAME}",
            "DF_METRICS_PASSWORD=${DF_METRICS_PASSWORD}",
            "DOCKER_HOST=unix:///var/run/docker.sock",
            SSL_CERT_FILE_ENV,
        ],
        "restart": "unless-stopped",
        "healthcheck": {
            "test": ["CMD", "/app/scripts/healthcheck.py"],
            "interval": "30s",
            "timeout": "5s",
            "retries": 3,
            "start_period": "40s",
        },
        "volumes": [
            "${DF_INFRA_DOCKER_CONFIG}:/root/.docker/config.json:ro",
        ],
    },
}

# Environment shared by `server` and `nightshift`; apply() extends it with the envs of the active
# backing services and gives both services the same list. Both processes create config.json from
# their own environment on first boot, so any difference would let whichever starts first decide
# what an install's config.json contains.
DOCKER_COMPOSE_SERVER_BASE_ENVS = [
    # Not a guard for Nightshift's own metrics port (it isn't password-protected) - Nightshift only
    # needs these so the config.json it may create on first boot matches the server's.
    "DF_METRICS_USERNAME=${DF_METRICS_USERNAME}",
    "DF_METRICS_PASSWORD=${DF_METRICS_PASSWORD}",
    "DF_LOG_LEVEL=${DF_LOG_LEVEL}",
    "DF_PLUGINS_SETUP=${DF_PLUGINS_SETUP}",
    "DF_VECTOR_DATABASE__PROVIDER__ACTIVE=${DF_VECTOR_DATABASE__PROVIDER__ACTIVE}",
    SSL_CERT_FILE_ENV,
]

# Database envs given to `server` and `nightshift` - only the chosen backend's (see DF_DB_BACKEND).
DOCKER_COMPOSE_SERVER_MONGO_ENVS = [
    "DF_DB_BACKEND=${DF_DB_BACKEND}",
    "DF_MONGO_URL=${DF_MONGO_URL}",
    "DF_MONGO_USER=${DF_MONGO_USER}",
    "DF_MONGO_PASSWORD=${DF_MONGO_PASSWORD}",
    "DF_MONGO_DB=${DF_MONGO_DB}",
]
DOCKER_COMPOSE_SERVER_POSTGRES_ENVS = [
    "DF_DB_BACKEND=${DF_DB_BACKEND}",
    "DF_POSTGRES_URL=${DF_POSTGRES_URL}",
    "DF_POSTGRES_USER=${DF_POSTGRES_USER}",
    "DF_POSTGRES_PASSWORD=${DF_POSTGRES_PASSWORD}",
    "DF_POSTGRES_DB=${DF_POSTGRES_DB}",
    "DF_POSTGRES_SSLMODE=${DF_POSTGRES_SSLMODE:-}",
    "DF_POSTGRES_SSLROOTCERT=${DF_POSTGRES_SSLROOTCERT:-}",
]

SERVER_CONTAINER_NAME = "server"

# Its environment is built by apply() from DOCKER_COMPOSE_SERVER_BASE_ENVS.
DOCKER_COMPOSE_SERVER: dict[str, ServiceConfig] = {
    "server": {
        "container_name": SERVER_CONTAINER_NAME,
        "image": "${DF_SERVER_IMAGE}",
        "ports": [f"{SERVER_BIND_ADDRESS}:${{DF_SERVER_PORT}}:8000"],
        "restart": "unless-stopped",
        "healthcheck": {
            "test": ["CMD", "/app/scripts/healthcheck.py"],
            "interval": "30s",
            "timeout": "5s",
            "retries": 3,
            "start_period": "40s",
        },
    }
}

DOCKER_COMPOSE_SERVER_VECTOR_DB_ENVS = [
    "DF_VECTOR_DATABASE__PROVIDER__TYPE=${DF_VECTOR_DATABASE__PROVIDER__TYPE}",
    "DF_VECTOR_DATABASE__PROVIDER__URL=${DF_VECTOR_DATABASE__PROVIDER__URL}",
    "DF_VECTOR_DATABASE__EMBEDDING__ACTIVE=${DF_VECTOR_DATABASE__EMBEDDING__ACTIVE}",
    "DF_VECTOR_DATABASE__EMBEDDING__ENDPOINT=${DF_VECTOR_DATABASE__EMBEDDING__ENDPOINT}",
    "DF_VECTOR_DATABASE__EMBEDDING__MODEL=${DF_VECTOR_DATABASE__EMBEDDING__MODEL}",
    "DF_VECTOR_DATABASE__EMBEDDING__SIZE=${DF_VECTOR_DATABASE__EMBEDDING__SIZE}",
]

DOCKER_COMPOSE_SERVER_VECTOR_DB_MILVUS_ENVS = [
    "DF_VECTOR_DATABASE__PROVIDER__DB=${DF_VECTOR_DATABASE__PROVIDER__DB}",
    "DF_VECTOR_DATABASE__PROVIDER__USER=${DF_VECTOR_DATABASE__PROVIDER__USER}",
    "DF_VECTOR_DATABASE__PROVIDER__PASSWORD=${DF_VECTOR_DATABASE__PROVIDER__PASSWORD}",
]

QDRANT_IMAGE = "qdrant/qdrant:v1.19.2@sha256:b7b0444c4c351c970b98e90a6f89c2ee4287c65b44e52b4cb503fa5b2aa927ad"

DOCKER_COMPOSE_QDRANT = {
    "qdrant": {
        "container_name": "qdrant",
        "image": QDRANT_IMAGE,
        "restart": "always",
        "expose": [6333, 6334, 6335],
        "volumes": ["qdrant_data:/qdrant/storage"],
        "healthcheck": {
            "test": [
                "CMD",
                "bash",
                "-c",
                "exec 3<>/dev/tcp/127.0.0.1/6333 && "
                "echo -e 'GET /readyz HTTP/1.1\\r\\nHost: localhost\\r\\nConnection: close\\r\\n\\r\\n' >&3 && "
                "grep -q 'HTTP/1.1 200' <&3",
            ],
            "interval": "10s",
            "timeout": "5s",
            "retries": 5,
            "start_period": "5s",
        },
    }
}

ETCD_IMAGE = "quay.io/coreos/etcd:v3.5.34@sha256:2c029095680c13c2b36116cc3935e1b0cddc0f5af78004457fd863616d8d072b"
SEAWEEDFS_IMAGE = "chrislusf/seaweedfs:4.48@sha256:4e61d15fd35994cb1e43e1e553dff106794841fd9a99ade2fc8c8bfce4d7872d"
MILVUS_IMAGE = "milvusdb/milvus:v2.6.25@sha256:29f7668e64df1c6d5cdadbfbee99f38c72e4001054f149a298725acae57230ad"

DOCKER_COMPOSE_MILVUS = {
    "etcd": {
        "container_name": "etcd",
        "image": ETCD_IMAGE,
        "environment": [
            "ETCD_AUTO_COMPACTION_MODE=revision",
            "ETCD_AUTO_COMPACTION_RETENTION=1000",
            "ETCD_QUOTA_BACKEND_BYTES=4294967296",
            "ETCD_SNAPSHOT_COUNT=50000",
        ],
        "expose": ["2379"],
        "volumes": ["etcd:/etcd"],
        "command": (
            "etcd -advertise-client-urls=http://etcd:2379 -listen-client-urls http://0.0.0.0:2379 --data-dir /etcd"
        ),
        "healthcheck": {
            "test": ["CMD", "etcdctl", "endpoint", "health"],
            "interval": "60s",
            "start_period": "30s",
            "timeout": "30s",
            "retries": 3,
        },
    },
    "seaweedfs": {
        "container_name": "seaweedfs",
        # minio/minio has removed most historical release tags from Docker Hub, so we use
        # SeaweedFS's S3 gateway as an S3-compatible drop-in replacement for Milvus' object storage.
        "image": SEAWEEDFS_IMAGE,
        "volumes": [
            "seaweedfs:/data",
            "./seaweedfs_s3_config.json:/etc/seaweedfs/s3_config.json",
        ],
        "command": "server -dir=/data -s3 -s3.port=9000 -s3.config=/etc/seaweedfs/s3_config.json",
        "expose": ["9000", "9333"],
        "healthcheck": {
            # The master process (port 9333) answers within a second of startup - well before a
            # volume server has registered and the S3 gateway can actually serve writes, so
            # `depends_on: service_healthy` elsewhere would release too early. `/dir/assign` only
            # succeeds once a writable volume exists, which is a much closer proxy for "the S3
            # write path is actually usable" than master liveness alone. That alone isn't enough
            # though: verified live that `/dir/assign` succeeds ~1s after startup while the S3
            # listener on :9000 (what Milvus actually connects to) doesn't accept connections until
            # ~24s in - so also probe :9000 directly. With `SEAWEEDFS_S3_CONFIG` below (no
            # "Anonymous" identity), an unauthenticated GET on :9000 gets a 403, not a 2xx - and
            # this image's wget (BusyBox, not GNU) exits 1 for both a 403 and a refused connection,
            # so a bare exit-code check can't tell "not listening yet" from "listening but denied".
            # `-S` prints the response status line on stderr the moment a real HTTP response comes
            # back (even a 403) - verified live that only a connection refusal produces no such
            # line - so grep for it instead of trusting wget's exit code for this probe.
            "test": (
                "wget -q -O- http://127.0.0.1:9333/dir/assign | grep -q '\"fid\"' && "
                "(wget -q -T2 -S -O /dev/null http://127.0.0.1:9000/ 2>&1 | grep -q 'HTTP/1.1')"
            ),
            "interval": "10s",
            "start_period": "30s",
            "timeout": "10s",
            "retries": 6,
        },
    },
    "milvus": {
        "container_name": "milvus",
        "image": MILVUS_IMAGE,
        "command": "milvus run standalone",
        "security_opt": ["seccomp:unconfined"],
        "environment": [
            "ETCD_ENDPOINTS=etcd:2379",
            "MINIO_ADDRESS=seaweedfs:9000",
            "MQ_TYPE=woodpecker",
        ],
        "volumes": ["milvus:/var/lib/milvus"],
        "healthcheck": {
            "test": "curl -f http://localhost:9091/healthz",
            "interval": "60s",
            "start_period": "120s",
            "timeout": "30s",
            "retries": 3,
        },
        "expose": ["19530", "9091"],
        "depends_on": {
            "etcd": {"condition": "service_healthy"},
            "seaweedfs": {"condition": "service_healthy"},
        },
    },
}

# Milvus' own bundled config always authenticates against its object storage with these defaults,
# so every fresh (non-legacy) SeaweedFS install must keep matching identities here - Milvus' config
# is not customized per-install. `minio_migration.py` also relies on these two constants: the
# migration's own temporary destination container is loaded with this exact identity file, so the
# migration's rclone DST remote must authenticate with these credentials, not the old MinIO's real
# ones (which the SRC remote uses instead).
SEAWEEDFS_S3_ACCESS_KEY = "minioadmin"
SEAWEEDFS_S3_SECRET_KEY = "minioadmin"

SEAWEEDFS_S3_CONFIG = f"""
{{
  "identities": [
    {{
      "name": "{SEAWEEDFS_S3_ACCESS_KEY}",
      "credentials": [
        {{
          "accessKey": "{SEAWEEDFS_S3_ACCESS_KEY}",
          "secretKey": "{SEAWEEDFS_S3_SECRET_KEY}"
        }}
      ],
      "actions": ["Admin", "Read", "Write"]
    }}
  ]
}}
"""

MONGO_DB_INIT_SH = """
#!/bin/bash
mongosh -u "$MONGO_INITDB_ROOT_USERNAME" -p "$MONGO_INITDB_ROOT_PASSWORD" --authenticationDatabase admin <<EOF
db = db.getSiblingDB("admin");
db.createUser({
  user: "$DF_MONGO_USER",
  pwd: "$DF_MONGO_PASSWORD",
  roles: [{ role: "readWrite", db: "$DF_MONGO_DB" }],
});
EOF
"""

MONGO_IMAGE = "mongo:8.2.12@sha256:e0ce8c35124d4a9f9785532d1f268f39e9728ffa1cb38f46fa482436424c4bd3"

DOCKER_COMPOSE_MONGO_DB = {
    "mongo": {
        "container_name": "mongo",
        "image": MONGO_IMAGE,
        "restart": "always",
        "ports": [f"{INTERNAL_BIND_ADDRESS}:${{DF_MONGO_PORT}}:27017"],
        "volumes": [
            "mongo:/data/db",
            "./init-mongo.sh:/docker-entrypoint-initdb.d/init-mongo.sh:ro",
        ],
        "environment": [
            "MONGO_INITDB_ROOT_USERNAME=${DF_MONGO_INITDB_ROOT_USERNAME}",
            "MONGO_INITDB_ROOT_PASSWORD=${DF_MONGO_INITDB_ROOT_PASSWORD}",
            "DF_MONGO_USER=${DF_MONGO_USER}",
            "DF_MONGO_PASSWORD=${DF_MONGO_PASSWORD}",
            "DF_MONGO_DB=${DF_MONGO_DB}",
            "GLIBC_TUNABLES=glibc.cpu.hwcaps=-SHSTK",
        ],
        "healthcheck": {
            "test": "mongosh --eval 'db.runCommand(\"ping\")'",
            "interval": "10s",
            "timeout": "10s",
            "retries": 5,
            "start_period": "5s",
        },
    }
}

MONGO_REPLICA_SET = "rs0"

POSTGRES_IMAGE = "postgres:19.0@sha256:bb6e70add742cd868fb62cb3b2f67d1dd2bdd2b65a521e778420748753687c60"

DOCKER_COMPOSE_POSTGRES = {
    "postgres": {
        "container_name": "postgres",
        "image": POSTGRES_IMAGE,
        "restart": "always",
        "ports": [f"{INTERNAL_BIND_ADDRESS}:${{DF_POSTGRES_PORT}}:5432"],
        "volumes": ["postgres:/var/lib/postgresql"],
        "environment": [
            "POSTGRES_USER=${DF_POSTGRES_USER}",
            "POSTGRES_PASSWORD=${DF_POSTGRES_PASSWORD}",
            "POSTGRES_DB=${DF_POSTGRES_DB}",
        ],
        "healthcheck": {
            # `$$` is Compose's escape: the shell inside the container expands these. Over TCP, not the socket:
            # during its first start the image runs an init-only server on the socket alone.
            "test": ["CMD-SHELL", 'pg_isready -h 127.0.0.1 -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'],
            "interval": "10s",
            "timeout": "5s",
            "retries": 5,
            "start_period": "10s",
        },
    }
}


def mongo_replica_set_service(name: str, volume: str, user: str, password_var: str, key_var: str) -> dict[str, Any]:
    """Build a single-node, password-protected replica-set Mongo service that publishes no host port.

    A replica set with authentication needs a keyfile, so the service writes one from `key_var` at start and
    creates the root user on the first start. The healthcheck authenticates, initiates the replica set when it
    does not exist yet and passes only once the node is primary and accepts writes, so a dependent service
    started with `condition: service_healthy` can write at once.

    Args:
        name: Service name; also its container name and the replica-set member host.
        volume: Name of the compose volume holding the data.
        user: Name of the root user to create.
        password_var: Name of the compose variable (e.g. from `.env`) holding the root user's password.
        key_var: Name of the compose variable holding the replica-set keyfile content (6-1024 base64 characters).

    Returns:
        A one-key dict `{name: service}`, ready for `merge_services`.
    """
    initiate = f'{{_id: "{MONGO_REPLICA_SET}", members: [{{_id: 0, host: "{name}:27017"}}]}}'
    script = (
        f"try {{ rs.status() }} catch (e) {{ rs.initiate({initiate}) }}; quit(db.hello().isWritablePrimary ? 0 : 1)"
    )
    # `$$` is Compose's escape: the shell inside the container expands these from the container environment.
    healthcheck = (
        'mongosh --quiet -u "$$MONGO_INITDB_ROOT_USERNAME" -p "$$MONGO_INITDB_ROOT_PASSWORD" '
        f"--authenticationDatabase admin --eval '{script}'"
    )
    keyfile = "/data/keyfile"
    return {
        name: {
            "container_name": name,
            "image": MONGO_IMAGE,
            "restart": "always",
            # mongod refuses a keyfile that is readable by others or not owned by its own user.
            "entrypoint": [
                "bash",
                "-c",
                f'install -m 400 -o mongodb -g mongodb <(printf %s "$$MONGO_KEY") {keyfile}'
                ' && exec docker-entrypoint.sh "$$@"',
                "--",
            ],
            "command": ["mongod", "--replSet", MONGO_REPLICA_SET, "--bind_ip_all", "--keyFile", keyfile],
            "volumes": [f"{volume}:/data/db"],
            "environment": [
                f"MONGO_INITDB_ROOT_USERNAME={user}",
                f"MONGO_INITDB_ROOT_PASSWORD=${{{password_var}}}",
                f"MONGO_KEY=${{{key_var}}}",
                "GLIBC_TUNABLES=glibc.cpu.hwcaps=-SHSTK",
            ],
            "healthcheck": {
                "test": ["CMD-SHELL", healthcheck],
                "interval": "5s",
                "timeout": "10s",
                "retries": 20,
                "start_period": "10s",
            },
        }
    }


DF_WORKSPACE_DIRECTORY = DF_DEEPFELLOW_DIRECTORY / "workspace"
DF_WORKSPACE_IMAGE_HUB = "hub.simplito.com/deepfellow/deepfellow-workspace"
DF_WORKSPACE_IMAGE = f"{DF_WORKSPACE_IMAGE_HUB}:v0.7.1"
DF_WORKSPACE_PORT = 3000
DF_WORKSPACE_MONGO_DB = "workspace_db"
DF_WORKSPACE_SMALL_MODEL = "gemma4:e4b"
WORKSPACE_APP_SERVICE = "workspace"
WORKSPACE_MONGO_SERVICE = "workspace-mongo-db"
WORKSPACE_REDIS_SERVICE = "workspace-redis"
WORKSPACE_MONGO_VOLUME = "workspace-mongo-db"
WORKSPACE_REDIS_IMAGE = "redis:8.0@sha256:ae471bdc20de180beed36e347d170ec0bdf8faa327959ea1f24692f22b05b955"

DF_TI_DIRECTORY = DF_DEEPFELLOW_DIRECTORY / "ti"
DF_TI_IMAGE_HUB = "hub.simplito.com/deepfellow/deepfellow-ti"
# TI is versioned apart from the CLI, so its image is pinned here and a new TI version ships with a CLI release.
DF_TI_IMAGE = f"{DF_TI_IMAGE_HUB}:v0.1.0"
DF_TI_PORT = 8421
DF_TI_CONTAINER_PORT = 8000
# Also the host name other containers on the infra network reach TI at (e.g. http://ti:8000).
TI_APP_SERVICE = "ti"
# Compose prefixes volumes with the project (directory) name, e.g. ti_plugins.
TI_PLUGINS_VOLUME = "plugins"
TI_WORKFLOWS_VOLUME = "workflows"
TI_INPUT_GUARD_PLUGIN = "df_ti_input_guard"
TI_OUTPUT_GUARD_PLUGIN = "df_ti_output_guard"
TI_FILE_GUARD_PLUGIN = "df_ti_file_guard"

DF_FALKORDB_URL = "falkordb:6379"
DF_FALKORDB_PORT = 6379
# Knowledge Graph LLMs set at install - the model the suite template installs on infra.
DF_GRAPH_LLM_MODEL = DF_WORKSPACE_SMALL_MODEL
DF_GRAPH_ONTOLOGY_DISCOVERY_LLM_MODEL = DF_WORKSPACE_SMALL_MODEL
# Knowledge Graph embedding model when the vector DB's is sparse: the graph embeds over Infra's OpenAI
# /v1/embeddings route, which serves only dense models (SPARSE_EMBEDDING_MODEL is a `custom` Infra model).
DF_GRAPH_EMBEDDING_MODEL = DEFAULT_EMBEDDING["embedding"]["model"]
DF_GRAPH_EMBEDDING_DIM = DEFAULT_EMBEDDING["embedding"]["size"]

DOCKER_COMPOSE_SERVER_FALKORDB_ENVS = [
    "DF_GRAPH__ENABLED=${DF_GRAPH__ENABLED}",
    "DF_GRAPH__HOST=${DF_GRAPH__HOST}",
    "DF_GRAPH__PORT=${DF_GRAPH__PORT}",
    "DF_GRAPH__USERNAME=${DF_GRAPH__USERNAME}",
    "DF_GRAPH__PASSWORD=${DF_GRAPH__PASSWORD}",
    "DF_GRAPH__LLM_MODEL=${DF_GRAPH__LLM_MODEL}",
    "DF_GRAPH__ONTOLOGY_DISCOVERY_LLM_MODEL=${DF_GRAPH__ONTOLOGY_DISCOVERY_LLM_MODEL}",
    "DF_GRAPH__EMBEDDING_MODEL=${DF_GRAPH__EMBEDDING_MODEL}",
    "DF_GRAPH__EMBEDDING_DIM=${DF_GRAPH__EMBEDDING_DIM}",
]

# Not 4.22.2: it drops range-index entries for 0, 0.0 and false whenever it loads a graph from RDB.
FALKORDB_IMAGE = "falkordb/falkordb:v4.22.6@sha256:b5aa1d93245caaa5cf084b087b07718a681d8d47f87f99a4bf63838c0fdf06f4"

DOCKER_COMPOSE_FALKORDB = {
    "falkordb": {
        "container_name": "falkordb",
        "image": FALKORDB_IMAGE,
        "restart": "always",
        "expose": ["6379", "3000"],
        "volumes": ["falkordb_data:/var/lib/falkordb/data"],
        "environment": ["REDIS_ARGS=--requirepass ${DF_GRAPH__PASSWORD}"],
        "healthcheck": {
            "test": ["CMD", "redis-cli", "-a", "${DF_GRAPH__PASSWORD}", "ping"],
            "interval": "30s",
            "timeout": "10s",
            "retries": 5,
            "start_period": "30s",
        },
    }
}

DF_RABBITMQ_URL = "rabbitmq:5672"
DF_RABBITMQ_PORT = 5672
DF_RABBITMQ_MANAGEMENT_PORT = 15672


class NightshiftModeChoice(str, Enum):
    always = "always"
    shift = "shift"


DEFAULT_NIGHTSHIFT_MODE = NightshiftModeChoice.always.value

# What stops working when an install has no Nightshift worker/RabbitMQ - one entry per group of the
# server's Nightshift queues (vector_store_file_processing, knowledge_compression,
# vector_store_migration_file_reembedding, document_summarization, metadata_expansion,
# graph_document_ingestion, ontology_discovery, webhook_deliveries, finetune_prepare_data,
# finetune_pipeline_steps). Keep in sync when the server adds a queue.
NIGHTSHIFT_FEATURES: tuple[str, ...] = (
    "adding files to vector stores (indexing)",
    "knowledge compression and vector store migrations (re-embedding)",
    "document summarization and metadata expansion",
    "the knowledge graph (ingestion, ontology discovery)",
    "webhook delivery",
    "fine-tuning pipelines (data preparation, pipeline steps)",
)

DOCKER_COMPOSE_SERVER_RABBITMQ_ENVS = [
    # AppSettings.rabbitmq_url expects a full "amqp://user:pass@host:port/" URI
    "DF_RABBITMQ_URL=amqp://${DF_RABBITMQ_USER}:${DF_RABBITMQ_PASSWORD}@${DF_RABBITMQ_URL}/",
    "DF_RABBITMQ_USER=${DF_RABBITMQ_USER}",
    "DF_RABBITMQ_PASSWORD=${DF_RABBITMQ_PASSWORD}",
]

RABBITMQ_IMAGE = "rabbitmq:4.3.6-management@sha256:54cb013d76cd1fd6c0a0708f34062ad61c452bb6f016b434c6c33f1a765d2b58"

DOCKER_COMPOSE_RABBITMQ: dict[str, Any] = {
    "rabbitmq": {
        "container_name": "rabbitmq",
        "image": RABBITMQ_IMAGE,
        "hostname": "rabbitmq",
        "restart": "always",
        "expose": [str(DF_RABBITMQ_PORT), str(DF_RABBITMQ_MANAGEMENT_PORT)],
        "volumes": ["rabbitmq_data:/var/lib/rabbitmq"],
        "environment": [
            "RABBITMQ_DEFAULT_USER=${DF_RABBITMQ_USER}",
            "RABBITMQ_DEFAULT_PASS=${DF_RABBITMQ_PASSWORD}",
            "RABBITMQ_SERVER_ADDITIONAL_ERL_ARGS=-rabbit consumer_timeout 14400000",
        ],
        "healthcheck": {
            "test": ["CMD", "rabbitmq-diagnostics", "-q", "check_running"],
            "interval": "30s",
            "timeout": "10s",
            "retries": 5,
            "start_period": "30s",
        },
    }
}

# How an installed bundled service reaches the image this CLI bundles, in order; the last entry is that image.
# An install starts at the first entry newer than what it runs.
# Qdrant supports going only one minor version at a time, each step on the latest patch of its minor: 1.16.3
# migrates RocksDB to Gridstore (and fixes its flush corruption), and 1.17+ no longer loads RocksDB.
QDRANT_UPGRADE_PATH = (
    "qdrant/qdrant:v1.16.3@sha256:0425e3e03e7fd9b3dc95c4214546afe19de2eb2e28ca621441a56663ac6e1f46",
    "qdrant/qdrant:v1.17.1@sha256:94728574965d17c6485dd361aa3c0818b325b9016dac5ea6afec7b4b2700865f",
    "qdrant/qdrant:v1.18.3@sha256:0bd98fa7977f1e75694779359ca4e212822e5a71334e28421182f72f209d5286",
    QDRANT_IMAGE,
)
# Patch upgrades within 3.5.
ETCD_UPGRADE_PATH = (ETCD_IMAGE,)
# 3.97 -> 4.x keeps the data format; 4.x only chowns /data to uid 1000 at startup.
SEAWEEDFS_UPGRADE_PATH = (SEAWEEDFS_IMAGE,)
# Patch upgrades within 2.6.
MILVUS_UPGRADE_PATH = (MILVUS_IMAGE,)
# Patch upgrades within 8.2, followed by the feature compatibility version "8.2".
MONGO_UPGRADE_PATH = (MONGO_IMAGE,)
# 4.22 loads the RDB encodings 4.12 writes; there is no way back once it has saved.
FALKORDB_UPGRADE_PATH = (FALKORDB_IMAGE,)
# The same version as every earlier install, only pinned by digest now.
RABBITMQ_UPGRADE_PATH = (RABBITMQ_IMAGE,)

# Backs up, restores and chowns the volumes of stopped services. GNU tar, as BusyBox tar isn't known to handle
# files over 8 GiB (SeaweedFS volumes reach about 30 GB) or `--numeric-owner` on extract. Pinned, so it keeps
# working offline once pulled.
VOLUME_HELPER_IMAGE = "debian:13-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0"

# The first DeepFellow Server release shipped with the bundled service versions above. An older server's
# Qdrant and Milvus clients don't work with them (Qdrant 1.17 changed its gRPC format).
MIN_SERVER_FOR_BUNDLED_SERVICES = "0.37.0"

# NOTE: nightshift reuses the server image, running the worker module instead of the API. Its
# storage volume and the server's environment are added onto this base by apply() - see
# deepfellow/server/utils/install.py - since they depend on which backing services are active.
# The image's own CMD runs "./.venv/bin/uvicorn" (not bare "uvicorn") because every dependency -
# including pydantic - lives in a venv at /app/.venv, not on the system Python; the worker command
# must use that same venv's interpreter for the same reason, or it fails with ModuleNotFoundError.
DOCKER_COMPOSE_NIGHTSHIFT: dict[str, Any] = {
    "nightshift": {
        "container_name": "nightshift",
        "image": "${DF_SERVER_IMAGE}",
        "command": ["./.venv/bin/python", "-m", "server.workers.nightshift"],
        # Only what Nightshift needs on top of the server's environment: listen on all container
        # interfaces so Prometheus can scrape /metrics over the Docker network (no port is published).
        "environment": ["DF_NIGHTSHIFT_METRICS_HOST=0.0.0.0"],
        "restart": "unless-stopped",
        # Fails when the worker's /metrics stops answering, no queue consumer has started yet (e.g.
        # RabbitMQ unreachable), or any consumer has crashed while the others keep running.
        "healthcheck": {
            "test": ["CMD", "./.venv/bin/python", "-m", "server.workers.healthcheck"],
            "interval": "30s",
            "timeout": "10s",
            "retries": 3,
            "start_period": "60s",
            # Probe this often during start_period (Docker Engine >= 25), so `up --wait` doesn't
            # wait a full 30s interval for the first passing check.
            "start_interval": "5s",
        },
        # Docker waits this long after SIGTERM before killing the worker. Keep it above
        # DF_NIGHTSHIFT_RELOAD_DRAIN_TIMEOUT_SECONDS (300s by default), so in-flight jobs can finish
        # once Nightshift drains on shutdown.
        "stop_grace_period": "330s",
        # Run an init process as PID 1 that forwards SIGTERM to the worker. Python as PID 1 has no
        # SIGTERM handler, so the kernel ignores the signal and every stop would wait the full
        # stop_grace_period before Docker kills it.
        "init": True,
    }
}

DEFAULT_OTEL_URL = "http://otel-collector:4317"
# OTLP/HTTP endpoint of the local collector. The server forwards telemetry of other applications here.
DEFAULT_OTEL_HTTP_URL = "http://otel-collector:4318"

DOCKER_COMPOSE_OTEL_COLLECTOR = {
    "otel-collector": {
        "container_name": "otel-collector",
        "image": (
            "otel/opentelemetry-collector-contrib:0.163.2"
            "@sha256:7f22d2a6748110ffb6a59bc0df448bccbf501cdb667d610ede4c61d3863d5849"
        ),
        "volumes": ["./otel-collector-config.yaml:/etc/otelcol-contrib/config.yaml"],
        "expose": [
            "4317",  # OTLP gRPC receiver
            "4318",  # OTLP HTTP receiver
            "8889",  # Prometheus exporter metrics
            "13133",  # health_check extension
        ],
        # if we allow systems from outside docker network to send telemetry:
        # "ports": [
        #     "4317:4317",  # OTLP gRPC receiver
        #     "4318:4318",  # OTLP HTTP receiver
        # ],
        # "expose": [
        #     "8889",   # Prometheus exporter metrics
        #     "13133",  # health_check extension
        # ],
    }
}

# Tags telemetry forwarded by the DeepFellow Server's `/otel/*` proxy with the project that sent it. The server
# passes the project ID in the `X-DF-Project-Id` header; the OTLP HTTP receiver keeps it as client metadata
# (`include_metadata: true`) and this processor copies it into the `df.project.id` attribute. It must run before
# `batch`, which drops client metadata. Telemetry without the header (e.g. the server's own) is left untouched.
OTEL_COLLECTOR_PROJECT_ID_PROCESSOR_NAME = "attributes/df-project"
OTEL_COLLECTOR_PROJECT_ID_PROCESSOR = {
    "actions": [
        {"key": "df.project.id", "from_context": "metadata.x-df-project-id", "action": "insert"},
    ],
}

OTEL_COLLECTOR_CONFIG = {
    "receivers": {
        "otlp": {
            "protocols": {
                "grpc": {
                    "endpoint": "0.0.0.0:4317",
                },
                "http": {
                    "endpoint": "0.0.0.0:4318",
                    # Keeps request headers as client metadata - see OTEL_COLLECTOR_PROJECT_ID_PROCESSOR.
                    "include_metadata": True,
                },
            },
        },
    },
    "exporters": {
        "debug": {
            "verbosity": "detailed",
        },
        "elasticsearch": {
            "endpoint": "https://elastic:9200",
            "auth": {
                "authenticator": "basicauth",
            },
        },
    },
    "extensions": {
        "basicauth": {
            "client_auth": {
                "username": "username",
                "password": "password",
            },
        },
    },
    "processors": {
        "memory_limiter": {
            "check_interval": "1s",
            "limit_mib": 2000,
        },
        "batch": {
            "timeout": "5s",
            "send_batch_size": 512,
            "send_batch_max_size": 1024,
        },
        OTEL_COLLECTOR_PROJECT_ID_PROCESSOR_NAME: OTEL_COLLECTOR_PROJECT_ID_PROCESSOR,
    },
    "service": {
        "extensions": ["basicauth"],
        "pipelines": {
            "traces": {
                "receivers": ["otlp"],
                "processors": ["memory_limiter", OTEL_COLLECTOR_PROJECT_ID_PROCESSOR_NAME, "batch"],
                "exporters": ["debug", "elasticsearch"],
            },
            "metrics": {
                "receivers": ["otlp"],
                "processors": ["memory_limiter", "batch"],
                "exporters": ["debug", "elasticsearch"],
            },
            "logs": {
                "receivers": ["otlp"],
                "processors": ["memory_limiter", OTEL_COLLECTOR_PROJECT_ID_PROCESSOR_NAME, "batch"],
                "exporters": ["debug", "elasticsearch"],
            },
        },
    },
}

OTEL_COLLECTOR_CONFIG_DEBUG_ONLY = {
    "receivers": {
        "otlp": {
            "protocols": {
                "grpc": {
                    "endpoint": "0.0.0.0:4317",
                },
                "http": {
                    "endpoint": "0.0.0.0:4318",
                    # Keeps request headers as client metadata - see OTEL_COLLECTOR_PROJECT_ID_PROCESSOR.
                    "include_metadata": True,
                },
            },
        },
    },
    "exporters": {
        "debug": {
            "verbosity": "detailed",
        },
    },
    "processors": {
        "memory_limiter": {
            "check_interval": "1s",
            "limit_mib": 2000,
        },
        "batch": {
            "timeout": "5s",
            "send_batch_size": 512,
            "send_batch_max_size": 1024,
        },
        OTEL_COLLECTOR_PROJECT_ID_PROCESSOR_NAME: OTEL_COLLECTOR_PROJECT_ID_PROCESSOR,
    },
    "service": {
        "pipelines": {
            "traces": {
                "receivers": ["otlp"],
                "processors": ["memory_limiter", OTEL_COLLECTOR_PROJECT_ID_PROCESSOR_NAME, "batch"],
                "exporters": ["debug"],
            },
            "metrics": {
                "receivers": ["otlp"],
                "processors": ["memory_limiter", "batch"],
                "exporters": ["debug"],
            },
            "logs": {
                "receivers": ["otlp"],
                "processors": ["memory_limiter", OTEL_COLLECTOR_PROJECT_ID_PROCESSOR_NAME, "batch"],
                "exporters": ["debug"],
            },
        },
    },
}
