# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for `deepfellow server database check`."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.server.database.check import CheckResult, check, check_database
from deepfellow.server.database.migrate import SnapshotSpace
from deepfellow.server.utils.postgres_migration import ImageSupport, MigrationError, MigrationStepError

MODULE = "deepfellow.server.database.check"
SNAPSHOT_DIR = Path("/fake/snapshots")
GIB = 1024**3
POSTGRES_ENV = {"DF_POSTGRES_URL": "df-dry-run-postgres-x:5432", "DF_POSTGRES_PASSWORD": "pw"}


@contextmanager
def fake_disposable_postgres(network: str) -> Iterator[dict[str, str]]:
    yield POSTGRES_ENV


@pytest.fixture
def ready_install(mongo_install: Path) -> Iterator[dict[str, Mock]]:
    with (
        mock.patch(f"{MODULE}.is_legacy_mongo_install", return_value=False) as mock_is_legacy_mongo_install,
        mock.patch(f"{MODULE}.image_support", return_value=ImageSupport.OPTIONAL) as mock_image_support,
        mock.patch(
            f"{MODULE}.snapshot_space", return_value=SnapshotSpace(data_size=GIB, free=10 * GIB)
        ) as mock_snapshot_space,
        mock.patch(f"{MODULE}.get_docker_network", return_value="df-net") as mock_get_docker_network,
        mock.patch(f"{MODULE}.disposable_postgres", side_effect=fake_disposable_postgres) as mock_disposable_postgres,
        mock.patch(f"{MODULE}.rehearse_migration") as mock_rehearse_migration,
    ):
        yield {
            "is_legacy_mongo_install": mock_is_legacy_mongo_install,
            "image_support": mock_image_support,
            "snapshot_space": mock_snapshot_space,
            "get_docker_network": mock_get_docker_network,
            "disposable_postgres": mock_disposable_postgres,
            "rehearse_migration": mock_rehearse_migration,
        }


@mock.patch(f"{MODULE}.echo")
def test_check_database_reports_ready_install(mock_echo: Mock, ready_install: dict[str, Mock], mongo_install: Path):
    results = check_database(mongo_install, SNAPSHOT_DIR)

    assert [result.ok for result in results] == [True, True, True]
    assert mock_echo.info.call_args.args[0] == (
        "Summary:\n"
        "  OK      Install and server image: the installed server image can migrate to PostgreSQL\n"
        "  OK      Free disk space for the snapshot: MongoDB data 1.0 GiB; 10.0 GiB free in /fake/snapshots, "
        "the snapshot and its check need 2.0 GiB\n"
        "  OK      Dry run (in a temporary PostgreSQL): the data maps to PostgreSQL and the copy verified"
    )
    assert mock_echo.success.call_args == mock.call("Ready to migrate: run `deepfellow server database migrate`.")
    assert mock_echo.error.call_count == 0
    assert ready_install["snapshot_space"].call_args == mock.call(mongo_install, SNAPSHOT_DIR)
    assert ready_install["disposable_postgres"].call_args == mock.call("df-net")
    assert ready_install["rehearse_migration"].call_args == mock.call(mongo_install, False, postgres_env=POSTGRES_ENV)


@mock.patch(f"{MODULE}.echo")
def test_check_database_passes_skip_unmappable_to_the_dry_run(
    mock_echo: Mock, ready_install: dict[str, Mock], mongo_install: Path
):
    check_database(mongo_install, SNAPSHOT_DIR, skip_unmappable=True)

    assert ready_install["rehearse_migration"].call_args == mock.call(mongo_install, True, postgres_env=POSTGRES_ENV)


@mock.patch(f"{MODULE}.echo")
def test_check_database_reports_every_problem_at_once(
    mock_echo: Mock, ready_install: dict[str, Mock], mongo_install: Path
):
    ready_install["snapshot_space"].return_value = SnapshotSpace(data_size=GIB, free=GIB)
    ready_install["rehearse_migration"].side_effect = MigrationStepError("dry run", 1)

    results = check_database(mongo_install, SNAPSHOT_DIR)

    summary = mock_echo.info.call_args.args[0]
    assert [result.ok for result in results] == [True, False, False]
    assert "  PROBLEM Free disk space for the snapshot:" in summary
    assert "Not enough free disk space in /fake/snapshots" in summary
    assert "  PROBLEM Dry run (in a temporary PostgreSQL): The dry run refused or found problems" in summary
    assert "--skip-unmappable" in summary
    assert mock_echo.error.call_args == mock.call("Not ready to migrate: 2 problems found (see above).")
    assert mock_echo.success.call_count == 0


@mock.patch(f"{MODULE}.echo")
def test_check_database_skips_dry_run_for_an_image_that_cannot_migrate(
    mock_echo: Mock, ready_install: dict[str, Mock], mongo_install: Path
):
    ready_install["image_support"].return_value = ImageSupport.NONE

    results = check_database(mongo_install, SNAPSHOT_DIR)

    assert results[0] == CheckResult(
        "Install and server image",
        ok=False,
        detail="the installed server image can't migrate to PostgreSQL; run `deepfellow server update` first.",
    )
    assert results[2].ok is False
    assert results[2].detail.startswith("not run:")
    assert ready_install["disposable_postgres"].call_count == 0
    assert ready_install["rehearse_migration"].call_count == 0
    assert mock_echo.error.call_args == mock.call("Not ready to migrate: 2 problems found (see above).")


@mock.patch(f"{MODULE}.echo")
def test_check_database_reports_mongo_root_account(
    mock_echo: Mock, ready_install: dict[str, Mock], mongo_install: Path
):
    ready_install["is_legacy_mongo_install"].return_value = True

    results = check_database(mongo_install, SNAPSHOT_DIR)

    assert results[0].ok is False
    assert "root account" in results[0].detail
    assert ready_install["image_support"].call_count == 0
    assert ready_install["rehearse_migration"].call_count == 0


@mock.patch(f"{MODULE}.echo")
def test_check_database_reports_what_could_not_run(
    mock_echo: Mock, ready_install: dict[str, Mock], mongo_install: Path
):
    ready_install["snapshot_space"].side_effect = MigrationError("Unable to find out the size of the MongoDB data.")
    ready_install["disposable_postgres"].side_effect = MigrationError(
        "Unable to start a temporary PostgreSQL for the dry run: no space left"
    )

    results = check_database(mongo_install, SNAPSHOT_DIR)

    assert results[1] == CheckResult(
        "Free disk space for the snapshot", ok=False, detail="Unable to find out the size of the MongoDB data."
    )
    assert results[2].detail == "Unable to start a temporary PostgreSQL for the dry run: no space left"


@mock.patch(f"{MODULE}.echo")
def test_check_database_reports_image_check_failure(
    mock_echo: Mock, ready_install: dict[str, Mock], mongo_install: Path
):
    ready_install["image_support"].side_effect = MigrationError("Unable to check the DeepFellow Server image")

    results = check_database(mongo_install, SNAPSHOT_DIR)

    assert results[0].detail == "Unable to check the DeepFellow Server image"
    assert ready_install["rehearse_migration"].call_count == 0


@mock.patch(f"{MODULE}.echo")
def test_check_database_has_nothing_to_check_on_postgres(
    mock_echo: Mock, ready_install: dict[str, Mock], mongo_install: Path
):
    (mongo_install / ".env").write_text("DF_DB_BACKEND=postgres\n")

    results = check_database(mongo_install, SNAPSHOT_DIR)

    assert results == []
    assert mock_echo.info.call_args == mock.call(
        "DeepFellow Server already uses postgres; there is nothing to migrate."
    )
    assert ready_install["snapshot_space"].call_count == 0


@pytest.mark.parametrize(("ok", "exits"), [(True, False), (False, True)])
@mock.patch(f"{MODULE}.check_database")
@mock.patch(f"{MODULE}.assert_docker")
@mock.patch(f"{MODULE}.check_server_directory")
def test_check_exits_non_zero_on_problems(
    mock_check_server_directory: Mock,
    mock_assert_docker: Mock,
    mock_check_database: Mock,
    ok: bool,
    exits: bool,
    tmp_path: Path,
):
    mock_check_database.return_value = [CheckResult("Dry run", ok=ok, detail="")]

    if exits:
        with pytest.raises(typer.Exit) as exc_info:
            check(directory=tmp_path, snapshot_dir=Path("~/snapshots"), skip_unmappable=True)

        assert exc_info.value.exit_code == 1
    else:
        check(directory=tmp_path, snapshot_dir=Path("~/snapshots"), skip_unmappable=True)

    assert mock_check_database.call_args == mock.call(tmp_path, Path.home() / "snapshots", True)
    assert mock_assert_docker.call_count == 1


@pytest.mark.parametrize(("returncode", "skip_unmappable"), [(2, False), (1, True)])
@mock.patch(f"{MODULE}.echo")
def test_check_database_gives_unmappable_advice_only_for_a_refused_dry_run_without_skip(
    mock_echo: Mock, returncode: int, skip_unmappable: bool, ready_install: dict[str, Mock], mongo_install: Path
):
    ready_install["rehearse_migration"].side_effect = MigrationStepError("dry run", returncode)

    results = check_database(mongo_install, SNAPSHOT_DIR, skip_unmappable=skip_unmappable)

    assert results[2].ok is False
    assert "--skip-unmappable" not in results[2].detail
