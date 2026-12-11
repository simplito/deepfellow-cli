# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""`server update` of an install on MongoDB to the image in `DF_E2E_MIGRATION_TARGET_IMAGE`, with real Docker.

Every test starts from an install made by the CLI of 0.41 and updates it with this CLI, as a customer does. With a
PostgreSQL-only image (0.43 on) the update moves the data itself, after `prepare-source`; with one that still runs on
MongoDB (0.42) the data is moved right after the update. See `conftest.py` for what the tests need.
"""

import os

import pytest

from deepfellow.common.defaults import MONGO_ROLLBACK_ENV

from .conftest import (
    MONGO_SERVER_IMAGE_042,
    OLD_SERVER_IMAGE,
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


def _image_before_migration(target: TargetImage, image_before_update: str) -> str:
    """The image the install runs on MongoDB once the migration is taken back or rolled back.

    A PostgreSQL-only image moves the data as part of the update, so the install goes back to the image it had before
    it; one that still runs on MongoDB moves it after the update, on the new image.
    """
    return image_before_update if target.postgres_only else target.image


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
    assert (PREPARE_SOURCE_STEP in updated.stdout) is target.postgres_only, output(updated)
    assert mongo_install.organization_ids() == [mongo_install.organization_id]


def test_update_mongo_install_on_042_moves_data_to_postgres(mongo_install: MongoInstall, target: TargetImage) -> None:
    # Arrange
    if not target.postgres_only:
        pytest.skip(f"{target.image} still runs on MongoDB: updating a 0.42 install to it doesn't move the data")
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
    _assert_on_mongo(mongo_install, _image_before_migration(target, OLD_SERVER_IMAGE))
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
    _assert_on_mongo(mongo_install, _image_before_migration(target, OLD_SERVER_IMAGE))
    assert mongo_install.organization_ids() == [mongo_install.organization_id]
