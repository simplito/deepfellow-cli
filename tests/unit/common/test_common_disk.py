# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Tests for common/disk.py."""

from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest

from deepfellow.common.disk import format_size, free_space


@pytest.mark.parametrize(
    ("size", "expected"),
    [(0, "0 B"), (1023, "1023 B"), (1536, "1.5 KiB"), (5 * 1024**3, "5.0 GiB"), (3 * 1024**5, "3072.0 TiB")],
)
def test_format_size_picks_largest_unit_below_1024(size: int, expected: str) -> None:
    result = format_size(size)

    assert result == expected


@mock.patch("deepfellow.common.disk.shutil.disk_usage", return_value=Mock(free=1234))
def test_free_space_measures_existing_directory(mock_disk_usage: Mock, tmp_path: Path) -> None:
    result = free_space(tmp_path)

    assert result == 1234
    assert mock_disk_usage.call_args == mock.call(tmp_path)


@mock.patch("deepfellow.common.disk.shutil.disk_usage", return_value=Mock(free=1234))
def test_free_space_measures_nearest_existing_parent_of_missing_directory(
    mock_disk_usage: Mock, tmp_path: Path
) -> None:
    result = free_space(tmp_path / "missing" / "deeper")

    assert result == 1234
    assert mock_disk_usage.call_args == mock.call(tmp_path)


@mock.patch("deepfellow.common.disk.shutil.disk_usage", return_value=Mock(free=1234))
@mock.patch("deepfellow.common.disk.Path.exists", return_value=False)
def test_free_space_stops_at_filesystem_root(mock_exists: Mock, mock_disk_usage: Mock) -> None:
    result = free_space(Path("/missing/deeper"))

    assert result == 1234
    assert mock_disk_usage.call_args == mock.call(Path("/"))
