# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""`server update` of an install on MongoDB to the image in `DF_E2E_MIGRATION_TARGET_IMAGE`, with real Docker.

Every test starts from an install made by the CLI of 0.41 and updates it with this CLI, as a customer does. With a
PostgreSQL-only image (0.43 on) the update moves the data itself, after `prepare-source`; with one newer than 0.43
the update moves the data on the newest 0.43 release, then updates to the image. See `conftest.py` for what the
tests need.
"""

import os
import re

import pytest

from deepfellow.common.defaults import MONGO_ROLLBACK_ENV

from .conftest import (
    MONGO_SERVER_IMAGE_042,
    TARGET_IMAGE_ENV_NAME,
    MongoInstall,
    TargetImage,
    output,
)

# Skipped before any fixture runs, so a run of the other e2e tests doesn't start a sandbox for these.
pytestmark = pytest.mark.skipif(
    not os.environ.get(TARGET_IMAGE_ENV_NAME),
    reason=f"set {TARGET_IMAGE_ENV_NAME} to the Server image to update to, with a tag, to run this test",
)

CUTOVER_STEP = "Copying the data to PostgreSQL (cutover)"
PREPARE_SOURCE_STEP = "(prepare-source)"


def _update_arguments(install: MongoInstall, target: TargetImage) -> list[str]:
    arguments = [
        "server", "update",
        "--directory", str(install.directory),
        "--image", target.image,
        "--skip-version-check",
        "--migrate-database",
        "--snapshot-dir", str(install.snapshot_directory),
    ]  # fmt: skip
    if target.local_image:
        arguments.append("--local-image")
    return arguments


def _assert_on_postgres(install: MongoInstall, target: TargetImage) -> None:
    env = install.env()
    assert env["DF_DB_BACKEND"] == "postgres"
    assert env["DF_SERVER_IMAGE"] == target.image
    assert install.sandbox.container_image("server") == target.image
    assert "mongo" not in install.sandbox.container_names()
    assert (install.directory / MONGO_ROLLBACK_ENV).is_file()
    assert list(install.snapshot_directory.glob("mongo-*.archive"))


def _assert_on_mongo(install: MongoInstall, image: str) -> None:
    env = install.env()
    assert env["DF_DB_BACKEND"] == "mongo"
    assert env["DF_SERVER_IMAGE"] == image
    assert install.sandbox.container_image("server") == image
    assert "postgres" not in install.sandbox.container_names()
    assert not any(key.startswith("DF_POSTGRES_") for key in env)


def test_update_mongo_install_from_before_042_moves_data_to_postgres(
    mongo_install: MongoInstall, target: TargetImage
) -> None:
    # Arrange
    arguments = _update_arguments(mongo_install, target)

    # Act
    updated = mongo_install.cli.run(*arguments)

    # Assert
    _assert_on_postgres(mongo_install, target)
    assert PREPARE_SOURCE_STEP in updated.stdout, output(updated)
    assert mongo_install.organization_ids() == [mongo_install.organization_id]


def test_update_mongo_install_past_043_goes_through_043(mongo_install: MongoInstall, target: TargetImage) -> None:
    # Arrange
    if not target.through_waypoint:
        pytest.skip(f"{target.image} isn't newer than 0.43: the update goes straight to it")
    arguments = _update_arguments(mongo_install, target)

    # Act
    updated = mongo_install.cli.run(*arguments)

    # Assert
    _assert_on_postgres(mongo_install, target)
    target_version = target.image.rpartition(":")[2].removeprefix("v")
    assert re.search(rf"Update path: 0\.41\.0 → 0\.43\.\d+ → {re.escape(target_version)}", updated.stdout), output(
        updated
    )
    assert PREPARE_SOURCE_STEP in updated.stdout, output(updated)
    assert re.search(r"data moved to PostgreSQL on 0\.43\.\d+", updated.stdout), output(updated)
    assert mongo_install.organization_ids() == [mongo_install.organization_id]


def test_update_mongo_install_on_042_moves_data_to_postgres(mongo_install: MongoInstall, target: TargetImage) -> None:
    # Arrange: an image that still runs on MongoDB is updated to without moving the data.
    mongo_install.cli.run(
        "server", "update",
        "--directory", str(mongo_install.directory),
        "--image", MONGO_SERVER_IMAGE_042,
        "--skip-version-check",
    )  # fmt: skip
    _assert_on_mongo(mongo_install, MONGO_SERVER_IMAGE_042)

    # Act
    updated = mongo_install.cli.run(*_update_arguments(mongo_install, target))

    # Assert
    _assert_on_postgres(mongo_install, target)
    assert PREPARE_SOURCE_STEP in updated.stdout, output(updated)
    assert mongo_install.organization_ids() == [mongo_install.organization_id]


def test_update_interrupted_during_cutover_leaves_install_on_mongo(
    mongo_install: MongoInstall, target: TargetImage
) -> None:
    # Arrange
    arguments = _update_arguments(mongo_install, target)

    # Act
    interrupted = mongo_install.cli.run_interrupted(CUTOVER_STEP, *arguments)

    # Assert
    assert interrupted.returncode == 130, output(interrupted)
    assert "still uses MongoDB" in interrupted.stdout, output(interrupted)
    # `prepare-source` ran: 0.41 misreads the prepared data, so 0.42 is pinned instead.
    _assert_on_mongo(mongo_install, MONGO_SERVER_IMAGE_042)
    assert not list(mongo_install.snapshot_directory.glob("mongo-*.archive"))
    assert mongo_install.organization_ids() == [mongo_install.organization_id]


def test_database_rollback_after_update_returns_to_mongo_data_of_migration(
    mongo_install: MongoInstall, target: TargetImage
) -> None:
    # Arrange
    mongo_install.cli.run(*_update_arguments(mongo_install, target))
    written_to_postgres = mongo_install.create_organization("Created on PostgreSQL")
    assert set(mongo_install.organization_ids()) == {mongo_install.organization_id, written_to_postgres}

    # Act
    mongo_install.cli.run(
        "server", "database", "rollback", "--directory", str(mongo_install.directory), "--discard-postgres-writes"
    )

    # Assert
    # `prepare-source` ran: 0.41 misreads the prepared data, so 0.42 is pinned instead.
    _assert_on_mongo(mongo_install, MONGO_SERVER_IMAGE_042)
    assert mongo_install.organization_ids() == [mongo_install.organization_id]
