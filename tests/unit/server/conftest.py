# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import pytest

from deepfellow.common.config import save_env_file
from deepfellow.common.defaults import DOCKER_COMPOSE_MONGO_DB
from deepfellow.common.docker import save_compose_file


@pytest.fixture(autouse=True)
def server_storage_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    storage_directory = tmp_path / "server_storage"
    monkeypatch.setattr("deepfellow.server.utils.install.DF_SERVER_STORAGE_DIRECTORY", storage_directory)
    monkeypatch.setattr("deepfellow.server.utils.storage.DF_SERVER_STORAGE_DIRECTORY", storage_directory)
    return storage_directory


@pytest.fixture(autouse=True)
def no_real_config_json():
    """Isolate tests from whatever config.json happens to exist on the machine running them.

    DF_SERVER_STORAGE_DIRECTORY is a fixed absolute path, not scoped to a test's tmp_path, so an
    unmocked inspect() would read this machine's real ~/.deepfellow/server/storage/config.json (if
    installed) instead of an empty/synthetic one - both for the values it merges and for the
    shared-storage warning's existence check. Tests exercising either override this with their own
    mock.patch on the same target.
    """
    with (
        mock.patch("deepfellow.server.utils.install.read_config_json_settings", return_value={}),
        mock.patch("deepfellow.server.utils.install.config_json_exists", return_value=False),
    ):
        yield


@pytest.fixture(autouse=True)
def mock_write_ca_trust_bundle() -> Iterator[mock.MagicMock]:
    """Isolate install tests from the machine's real CA (`~/.deepfellow/ca`) and from writing a trust bundle.

    Tests that check the bundle is written request this fixture by name and assert on the mock.
    """
    with mock.patch("deepfellow.server.utils.install.write_ca_trust_bundle") as mock_write:
        yield mock_write


MONGO_INSTALL_ENV = {
    "DF_INFRA_DOCKER_SUBNET": "deepfellow-test-net",
    "DF_MONGO_URL": "mongo:27017",
    "DF_MONGO_USER": "app-user",
    "DF_MONGO_PASSWORD": "app-password",
    "DF_MONGO_DB": "deepfellow",
    "DF_MONGO_PORT": "27017",
    "DF_MONGO_INITDB_ROOT_USERNAME": "root-user",
    "DF_MONGO_INITDB_ROOT_PASSWORD": "root-password",
}


@pytest.fixture
def mongo_install(tmp_path: Path) -> Path:
    """A server install on a local MongoDB from before the backend choice (no `DF_DB_BACKEND`), as files only."""
    directory = tmp_path / "install"
    directory.mkdir()
    save_env_file(directory / ".env", MONGO_INSTALL_ENV, quiet=True)
    server_envs = [
        "DF_LOG_LEVEL=${DF_LOG_LEVEL}",
        "DF_MONGO_URL=${DF_MONGO_URL}",
        "DF_MONGO_USER=${DF_MONGO_USER}",
        "DF_MONGO_PASSWORD=${DF_MONGO_PASSWORD}",
        "DF_MONGO_DB=${DF_MONGO_DB}",
    ]
    server = {
        "image": "${DF_SERVER_IMAGE}",
        "environment": server_envs,
        "depends_on": {"mongo": {"condition": "service_healthy"}, "rabbitmq": {"condition": "service_healthy"}},
        "networks": ["deepfellow-test-net"],
    }
    compose = {
        "services": {
            **DOCKER_COMPOSE_MONGO_DB,
            "server": server,
            "nightshift": {**server, "environment": [*server_envs]},
        },
        "volumes": {"mongo": None, "rabbitmq_data": None},
        "networks": {"deepfellow-test-net": {"external": True}},
    }
    save_compose_file(compose, directory / "compose.yaml", quiet=True)
    (directory / "init-mongo.sh").write_text("#!/bin/bash\n")
    return directory
