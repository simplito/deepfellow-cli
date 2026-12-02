# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest

from deepfellow.common.config import save_env_file
from deepfellow.server.utils.postgres_migration import add_postgres, switch_to_postgres_only

PREVIOUS_IMAGE = "hub.simplito.com/deepfellow/deepfellow-server:1.0.0"
NEW_IMAGE = "hub.simplito.com/deepfellow/deepfellow-server:2.0.0"
LOCAL_POSTGRES_ENV = {
    "DF_POSTGRES_URL": "postgres:5432",
    "DF_POSTGRES_USER": "pg-user",
    "DF_POSTGRES_PASSWORD": "pg-password",
    "DF_POSTGRES_DB": "deepfellow",
    "DF_POSTGRES_PORT": "5432",
}


@pytest.fixture
@mock.patch("deepfellow.server.utils.postgres_migration.configure_postgres", return_value=LOCAL_POSTGRES_ENV)
def migrated_install(mock_configure_postgres: Mock, mongo_install: Path) -> Path:
    """An install moved from MongoDB and `PREVIOUS_IMAGE` to PostgreSQL and `NEW_IMAGE`, as files only.

    Its snapshot is recorded as `<tmp_path>/snapshots/mongo.archive`, which isn't created.
    """
    add_postgres(mongo_install)
    switch_to_postgres_only(mongo_install, PREVIOUS_IMAGE, mongo_install.parent / "snapshots" / "mongo.archive")
    save_env_file(mongo_install / ".env", {"DF_SERVER_IMAGE": NEW_IMAGE}, quiet=True)
    return mongo_install
