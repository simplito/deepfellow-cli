# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from pathlib import Path

import pytest

from deepfellow.ti.utils.install import write_stack

INSTALLED_ENV: dict[str, str] = {
    "TI_API_KEY": "ti-api-key",
    "TI_ADMIN_API_KEY": "ti-admin-api-key",
    "DF_INFRA_URL": "http://infra:8086",
    "DF_INFRA_API_KEY": "infra-api-key",
    "DF_TI_IMAGE": "hub.simplito.com/deepfellow/deepfellow-ti:v0.1.0",
    "DF_TI_PORT": "8421",
    "DF_TI_BIND_ADDRESS": "",
    "DF_TI_DOCKER_NETWORK": "net",
}


@pytest.fixture
def installed_env() -> dict[str, str]:
    return dict(INSTALLED_ENV)


@pytest.fixture
def ti_dir(tmp_path: Path, installed_env: dict[str, str]) -> Path:
    write_stack(tmp_path, installed_env)
    return tmp_path
