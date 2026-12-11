# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import fcntl
import json
from collections.abc import Callable, Collection
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import pytest
import yaml

from deepfellow.common.defaults import (
    DOCKER_COMPOSE_FALKORDB,
    DOCKER_COMPOSE_MILVUS,
    DOCKER_COMPOSE_QDRANT,
    DOCKER_COMPOSE_RABBITMQ,
    ETCD_IMAGE,
    FALKORDB_IMAGE,
    MILVUS_IMAGE,
    MONGO_IMAGE,
    QDRANT_IMAGE,
    QDRANT_UPGRADE_PATH,
    RABBITMQ_IMAGE,
    SEAWEEDFS_IMAGE,
    SERVICE_UPGRADE_RECORD,
    VOLUME_HELPER_IMAGE,
)
from deepfellow.common.docker import DockerError
from deepfellow.common.registry import image_tag, parse_image
from deepfellow.server.utils.postgres_migration import MigrationError
from deepfellow.server.utils.service_checks import DataSnapshot, ServiceCheckError
from deepfellow.server.utils.service_upgrade import (
    Action,
    BackupSpace,
    GroupPlan,
    ServicePlan,
    ServiceStepError,
    ServiceUpgradeError,
    UpgradePlan,
    _give_to_host_user,
    _readable_by_seaweedfs,
    _snapshot,
    _wait_until_healthy,
    added_service_volumes,
    check_space,
    plan_service_upgrade,
    restore_instructions,
    resumed_services,
    unfinished_upgrade,
    unfinished_upgrade_notice,
    upgrade_services,
)

MODULE = "deepfellow.server.utils.service_upgrade"
ALL_SERVICES = ("qdrant", "etcd", "seaweedfs", "milvus", "mongo", "falkordb", "rabbitmq")
MONGO_8_2_7 = "mongo:8.2.7@sha256:7abfba0d0000000000000000000000000000000000000000000000000000beef"
# The images of an install from 0.35 - 0.36.
OLD_IMAGES = {
    "qdrant": "qdrant/qdrant:v1.15",
    "etcd": "quay.io/coreos/etcd:v3.5.18",
    "seaweedfs": "chrislusf/seaweedfs:3.97",
    "milvus": "milvusdb/milvus:v2.6.2",
    "mongo": MONGO_8_2_7,
    "falkordb": "falkordb/falkordb:v4.12.4",
    "rabbitmq": "rabbitmq:4.3.6-management",
}
BUNDLED_IMAGES = {
    "qdrant": QDRANT_IMAGE,
    "etcd": ETCD_IMAGE,
    "seaweedfs": SEAWEEDFS_IMAGE,
    "milvus": MILVUS_IMAGE,
    "mongo": MONGO_IMAGE,
    "falkordb": FALKORDB_IMAGE,
    "rabbitmq": RABBITMQ_IMAGE,
}
MOUNTS = {
    "qdrant": "qdrant_data:/qdrant/storage",
    "etcd": "etcd:/etcd",
    "seaweedfs": "seaweedfs:/data",
    "minio": "minio:/minio_data",
    "milvus": "milvus:/var/lib/milvus",
    "mongo": "mongo:/data/db",
    "falkordb": "falkordb_data:/var/lib/falkordb/data",
    "rabbitmq": "rabbitmq_data:/var/lib/rabbitmq",
}
HELPER_RUN = ["docker", "run", "--rm", "--network", "none", "-v", "server_qdrant_data:/data:ro", VOLUME_HELPER_IMAGE]
LEGACY_MINIO_IMAGE = "minio/minio:RELEASE.2024-12-18T13-15-44Z"


def _write_compose(directory: Path, images: dict[str, str], **services: dict[str, Any]) -> None:
    compose_services: dict[str, Any] = {
        name: {"image": image, "volumes": [MOUNTS[name]]} for name, image in images.items()
    }
    compose_services.update(services)
    volumes = {MOUNTS[name].partition(":")[0]: None for name in images}
    compose = {"services": compose_services, "volumes": volumes}
    (directory / "compose.yaml").write_text(yaml.dump(compose, sort_keys=False))


def _volume_name(directory: Path, key: str) -> str:
    return f"server_{key}"


def _inspect(env: list[str] | None = None, repo_digests: list[str] | None = None) -> Callable[..., str]:
    """A `run` stand-in answering the image lookups of the plan: one container, its image and the image's details."""

    def respond(command: list[str], **kwargs: Any) -> str:
        if command[:3] == ["docker", "compose", "ps"]:
            return "c0ffee\n"
        if command[:2] == ["docker", "inspect"]:
            return "sha256:image\n"
        if command[:3] == ["docker", "image", "inspect"]:
            return json.dumps([{"Config": {"Env": env or []}, "RepoDigests": repo_digests or []}])
        raise AssertionError(command)

    return respond


def _plan(**kwargs: Any) -> ServicePlan:
    defaults: dict[str, Any] = {
        "service": "qdrant",
        "action": Action.UPGRADE,
        "current_image": OLD_IMAGES["qdrant"],
        "final_image": QDRANT_IMAGE,
        "steps": QDRANT_UPGRADE_PATH,
    }
    defaults.update(kwargs)
    return ServicePlan(**defaults)


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=True))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_takes_qdrant_1_15_through_every_minor(tmp_path: Path):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert result.services == (
        ServicePlan(
            "qdrant",
            Action.UPGRADE,
            OLD_IMAGES["qdrant"],
            QDRANT_IMAGE,
            steps=QDRANT_UPGRADE_PATH,
            original_image=OLD_IMAGES["qdrant"],
        ),
    )
    assert result.groups == (GroupPlan("qdrant", ("qdrant",), {"qdrant_data": "server_qdrant_data"}),)
    assert result.warnings == ()
    assert result.changes is True
    assert result.needs_backup is True


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=True))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_plans_every_service_of_an_install_from_0_36(tmp_path: Path):
    _write_compose(tmp_path, OLD_IMAGES)

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.service, plan.action, len(plan.steps)) for plan in result.services] == [
        ("qdrant", Action.UPGRADE, 4),
        ("etcd", Action.UPGRADE, 1),
        ("seaweedfs", Action.UPGRADE, 1),
        ("milvus", Action.UPGRADE, 1),
        ("mongo", Action.UPGRADE, 1),
        ("falkordb", Action.UPGRADE, 1),
        ("rabbitmq", Action.REPIN, 0),
    ]
    assert [plan.final_image for plan in result.services] == list(BUNDLED_IMAGES.values())
    assert [group.name for group in result.groups] == ["qdrant", "milvus", "mongo", "falkordb"]
    assert result.groups[1] == GroupPlan(
        "milvus",
        ("etcd", "seaweedfs", "milvus"),
        {"etcd": "server_etcd", "seaweedfs": "server_seaweedfs", "milvus": "server_milvus"},
    )


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.resolve_compose_volume_name")
def test_plan_service_upgrade_leaves_out_bundled_images(mock_resolve: mock.MagicMock, tmp_path: Path):
    _write_compose(tmp_path, BUNDLED_IMAGES)

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert result == UpgradePlan()
    assert result.changes is False
    assert mock_resolve.call_count == 0


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
def test_plan_service_upgrade_repins_rabbitmq_without_digest(tmp_path: Path):
    _write_compose(tmp_path, {"rabbitmq": "rabbitmq:4.3.6-management"})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.action, plan.final_image) for plan in result.services] == [(Action.REPIN, RABBITMQ_IMAGE)]
    assert result.groups == ()
    assert result.needs_backup is False
    assert result.describe() == [f"rabbitmq: {image_tag(RABBITMQ_IMAGE)}, re-pinned by digest (no data change)"]


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=True))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
@mock.patch(f"{MODULE}.run")
def test_plan_service_upgrade_upgrades_floating_mongo_8_running_8_2(mock_run: mock.MagicMock, tmp_path: Path):
    mock_run.side_effect = _inspect(env=["PATH=/usr/bin", "MONGO_VERSION=8.2.4"])
    _write_compose(tmp_path, {"mongo": "mongo:8"})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.action, plan.steps) for plan in result.services] == [(Action.UPGRADE, (MONGO_IMAGE,))]
    assert mock_run.call_args_list == [
        mock.call(
            ["docker", "compose", "ps", "-a", "-q", "mongo"],
            cwd=tmp_path,
            raises=ServiceStepError,
            capture_output=True,
        ),
        mock.call(
            ["docker", "inspect", "--format", "{{.Image}}", "c0ffee"], raises=ServiceStepError, capture_output=True
        ),
        mock.call(["docker", "image", "inspect", "sha256:image"], raises=ServiceStepError, capture_output=True),
    ]


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
@mock.patch(f"{MODULE}.run")
def test_plan_service_upgrade_keeps_floating_mongo_8_running_8_3_pinned(mock_run: mock.MagicMock, tmp_path: Path):
    mock_run.side_effect = _inspect(env=["MONGO_VERSION=8.3.1"], repo_digests=["mongo@sha256:83"])
    _write_compose(tmp_path, {"mongo": "mongo:8"})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.action, plan.final_image) for plan in result.services] == [
        (Action.KEEP_NEWER, "mongo:8.3.1@sha256:83")
    ]
    assert result.changes is True
    assert result.groups == ()
    assert result.warnings == (
        f"mongo 8.3.1 is newer than the bundled {image_tag(MONGO_IMAGE)} and is kept, pinned to the image it runs.",
    )
    assert result.describe() == ["mongo: 8, pinned to the digest it runs"]


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
@mock.patch(f"{MODULE}.run")
def test_plan_service_upgrade_keeps_floating_mongo_of_unknown_version(mock_run: mock.MagicMock, tmp_path: Path):
    mock_run.side_effect = ServiceStepError("no such object")
    _write_compose(tmp_path, {"mongo": "mongo:8"})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.action, plan.final_image) for plan in result.services] == [(Action.UNSUPPORTED, "mongo:8")]
    assert result.warnings == ("Unable to tell which mongo version mongo:8 is; kept.",)


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=True))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_keeps_mongo_8_0_unsupported(tmp_path: Path):
    _write_compose(tmp_path, {"mongo": "mongo:8.0.15"})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [plan.action for plan in result.services] == [Action.UNSUPPORTED]
    assert result.changes is False
    assert result.warnings == (
        "mongo runs mongo:8.0.15, older than 8.2, which the upgrade can't start from; upgrade it by hand.",
    )


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
def test_plan_service_upgrade_leaves_mongo_out_when_not_included(tmp_path: Path):
    _write_compose(tmp_path, {"mongo": MONGO_8_2_7})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=False)

    assert result == UpgradePlan()


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
def test_plan_service_upgrade_leaves_out_services_not_asked_for_or_not_in_compose(tmp_path: Path):
    _write_compose(tmp_path, {"falkordb": OLD_IMAGES["falkordb"]})

    result = plan_service_upgrade(tmp_path, ["qdrant"], include_mongo=True)

    assert result == UpgradePlan()


@pytest.mark.parametrize(
    ("service", "image"),
    [
        ("seaweedfs", "chrislusf/seaweedfs:3.97_large_disk"),
        ("rabbitmq", "rabbitmq:4.3.6"),
        ("qdrant", "registry.example.com/qdrant/qdrant:v1.15"),
    ],
)
@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
def test_plan_service_upgrade_keeps_another_image_custom(service: str, image: str, tmp_path: Path):
    _write_compose(tmp_path, {service: image})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.action, plan.final_image) for plan in result.services] == [(Action.CUSTOM, image)]
    assert result.changes is False
    assert result.warnings[0].startswith(f"compose.yaml runs {image} for {service}, not ")


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
def test_plan_service_upgrade_keeps_bind_mounted_data_unsupported(tmp_path: Path):
    _write_compose(tmp_path, {}, qdrant={"image": OLD_IMAGES["qdrant"], "volumes": ["./qdrant:/qdrant/storage"]})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [plan.action for plan in result.services] == [Action.UNSUPPORTED]
    assert result.warnings == (
        "Qdrant's data isn't in a named Docker volume, which the upgrade can't back up; qdrant is kept.",
    )


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=True))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_reads_long_volume_syntax(tmp_path: Path):
    mount = {"type": "volume", "source": "qdrant_data", "target": "/qdrant/storage/"}
    _write_compose(tmp_path, {}, qdrant={"image": OLD_IMAGES["qdrant"], "volumes": [mount]})
    compose = yaml.safe_load((tmp_path / "compose.yaml").read_text())
    compose["volumes"] = {"qdrant_data": {"name": "my_qdrant"}}
    (tmp_path / "compose.yaml").write_text(yaml.dump(compose))

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [plan.action for plan in result.services] == [Action.UPGRADE]
    assert result.groups == (GroupPlan("qdrant", ("qdrant",), {"qdrant_data": "my_qdrant"}),)


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=mock.MagicMock(return_value=None))
def test_plan_service_upgrade_refuses_when_the_volume_name_is_unknown(tmp_path: Path):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})

    with pytest.raises(ServiceUpgradeError) as exc_info:
        plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert str(exc_info.value) == (
        f"Unable to find out the Docker volume of qdrant (qdrant_data) with `docker compose config` in "
        f"{tmp_path.as_posix()}. Nothing was changed."
    )


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(side_effect=DockerError("daemon down")))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_refuses_when_the_volume_check_fails(tmp_path: Path):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})

    with pytest.raises(ServiceUpgradeError) as exc_info:
        plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert str(exc_info.value) == (
        "Unable to check the Docker volume server_qdrant_data: daemon down. Nothing was changed."
    )


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=False))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_writes_the_bundled_image_on_an_unsupported_version_without_a_volume(tmp_path: Path):
    _write_compose(tmp_path, {"mongo": "mongo:8.0.15"})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.action, plan.final_image) for plan in result.services] == [(Action.DIRECT, MONGO_IMAGE)]
    assert result.warnings == ()


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=False))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_writes_the_bundled_image_when_there_is_no_volume(tmp_path: Path):
    _write_compose(tmp_path, {"falkordb": OLD_IMAGES["falkordb"]})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.action, plan.final_image, plan.steps) for plan in result.services] == [
        (Action.DIRECT, FALKORDB_IMAGE, ())
    ]
    assert result.groups == ()
    assert result.describe() == ["falkordb: v4.12.4 -> v4.22.6 (it holds no data yet)"]


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
@mock.patch(f"{MODULE}.run")
def test_plan_service_upgrade_keeps_newer_qdrant_pinned(mock_run: mock.MagicMock, tmp_path: Path):
    mock_run.side_effect = _inspect(repo_digests=["docker.io/qdrant/qdrant@sha256:120"])
    _write_compose(tmp_path, {"qdrant": "qdrant/qdrant:v1.20.0"})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.action, plan.final_image) for plan in result.services] == [
        (Action.KEEP_NEWER, "qdrant/qdrant:v1.20.0@sha256:120")
    ]


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
@mock.patch(f"{MODULE}.run")
def test_plan_service_upgrade_keeps_newer_image_without_digest_as_it_is(mock_run: mock.MagicMock, tmp_path: Path):
    mock_run.side_effect = _inspect(repo_digests=[])
    _write_compose(tmp_path, {"qdrant": "qdrant/qdrant:v1.20.0"})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.action, plan.final_image) for plan in result.services] == [
        (Action.KEEP_NEWER, "qdrant/qdrant:v1.20.0")
    ]
    assert result.changes is False
    assert result.warnings == (
        f"qdrant 1.20.0 is newer than the bundled {image_tag(QDRANT_IMAGE)} and is kept; "
        "its image has no digest to pin it to.",
    )


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_keeps_newer_pinned_image_as_it_is(tmp_path: Path):
    image = "qdrant/qdrant:v1.20.0@sha256:120"
    _write_compose(tmp_path, {"qdrant": image})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.action, plan.final_image) for plan in result.services] == [(Action.KEEP_NEWER, image)]
    assert result.describe() == []


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_keeps_a_short_tag_of_the_bundled_minor(tmp_path: Path):
    _write_compose(tmp_path, {"qdrant": "qdrant/qdrant:v1.19"})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [plan.action for plan in result.services] == [Action.UNSUPPORTED]
    assert result.warnings == (
        f"Unable to tell whether qdrant/qdrant:v1.19 is older than {QDRANT_IMAGE}; qdrant is kept.",
    )


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_keeps_a_tag_without_version(tmp_path: Path):
    _write_compose(tmp_path, {"qdrant": "qdrant/qdrant:latest"})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [plan.action for plan in result.services] == [Action.UNSUPPORTED]
    assert result.warnings == ("Unable to tell which qdrant version qdrant/qdrant:latest is; kept.",)


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=True))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_keeps_the_milvus_group_with_an_unsupported_milvus(tmp_path: Path):
    images = {name: OLD_IMAGES[name] for name in ("etcd", "seaweedfs")} | {"milvus": "milvusdb/milvus:v2.5.10"}
    _write_compose(tmp_path, images)

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.service, plan.action) for plan in result.services] == [
        ("etcd", Action.UNSUPPORTED),
        ("seaweedfs", Action.UNSUPPORTED),
        ("milvus", Action.UNSUPPORTED),
    ]
    assert result.groups == ()
    assert result.changes is False
    assert result.warnings[:2] == (
        "etcd is kept, as milvus isn't upgraded.",
        "seaweedfs is kept, as milvus isn't upgraded.",
    )


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=True))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_stops_and_backs_up_legacy_minio_with_milvus(tmp_path: Path):
    images = {"etcd": OLD_IMAGES["etcd"], "minio": LEGACY_MINIO_IMAGE, "milvus": MILVUS_IMAGE}
    _write_compose(tmp_path, images)

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.service, plan.action) for plan in result.services] == [("etcd", Action.UPGRADE)]
    assert result.groups == (
        GroupPlan(
            "milvus",
            ("etcd", "minio", "milvus"),
            {"etcd": "server_etcd", "minio": "server_minio", "milvus": "server_milvus"},
        ),
    )


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=True))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_keeps_a_group_with_bind_mounted_data(tmp_path: Path):
    bind_mounted = {"image": MILVUS_IMAGE, "volumes": ["/srv/milvus:/var/lib/milvus"]}
    _write_compose(tmp_path, {"etcd": OLD_IMAGES["etcd"]}, milvus=bind_mounted)

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.service, plan.action) for plan in result.services] == [("etcd", Action.UNSUPPORTED)]
    assert result.groups == ()
    assert result.warnings == (
        "The data of the milvus group isn't in a named Docker volume, which the upgrade can't back up; etcd is kept.",
    )


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise")
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_backs_up_only_existing_group_volumes(mock_exists: mock.MagicMock, tmp_path: Path):
    mock_exists.side_effect = lambda volume: volume != "server_seaweedfs"
    _write_compose(tmp_path, {"etcd": OLD_IMAGES["etcd"], "seaweedfs": SEAWEEDFS_IMAGE, "milvus": MILVUS_IMAGE})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert result.groups[0].volumes == {"etcd": "server_etcd", "milvus": "server_milvus"}


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=True))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_always_includes_an_unfinished_upgrade(tmp_path: Path):
    _write_compose(tmp_path, {"qdrant": QDRANT_UPGRADE_PATH[1], "mongo": MONGO_IMAGE})
    record = {
        "backup_directory": "/backups/server-1",
        "groups": {
            "qdrant": {"images": {"qdrant": OLD_IMAGES["qdrant"]}, "upgrading": ["qdrant"], "backup_done": True},
            "mongo": {"images": {"mongo": MONGO_8_2_7}, "upgrading": ["mongo"], "backup_done": False},
        },
    }
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text(json.dumps(record))

    result = plan_service_upgrade(tmp_path, [], include_mongo=False)

    assert [(plan.service, plan.steps, plan.original_image) for plan in result.services] == [
        ("qdrant", QDRANT_UPGRADE_PATH[1:], OLD_IMAGES["qdrant"]),
        ("mongo", (MONGO_IMAGE,), MONGO_8_2_7),
    ]
    assert result.record == record
    assert result.backup_done("qdrant") is True
    assert result.needs_backup is True
    assert result.describe() == [
        "qdrant: v1.15 -> v1.19.2 (through v1.17.1, v1.18.3)",
        f"mongo: 8.2.7 -> {image_tag(MONGO_IMAGE)}",
    ]


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
def test_plan_service_upgrade_plans_done_groups_of_an_unfinished_upgrade_as_usual(tmp_path: Path):
    _write_compose(tmp_path, {"qdrant": QDRANT_IMAGE})
    record = {"groups": {"qdrant": {"images": {}, "upgrading": ["qdrant"], "backup_done": True, "done": True}}}
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text(json.dumps(record))

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert result.services == ()
    assert result.changes is True


@mock.patch(f"{MODULE}.service_health")
def test_plan_service_upgrade_warns_about_an_unhealthy_bundled_service(mock_health: mock.MagicMock, tmp_path: Path):
    mock_health.return_value = "unhealthy"
    _write_compose(tmp_path, {"qdrant": QDRANT_IMAGE})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert result.services == ()
    assert result.warnings == (
        "qdrant runs the bundled image but isn't healthy. If it was started directly on the data of an older "
        "version, restore that data from a backup or upgrade it by hand (see the DeepFellow docs on bundled "
        "service upgrades).",
    )
    assert mock_health.call_args == mock.call(tmp_path, "qdrant")


def test_upgrade_plan_describe_lists_every_change():
    plan = UpgradePlan(
        services=(
            _plan(),
            _plan(service="falkordb", current_image=OLD_IMAGES["falkordb"], final_image=FALKORDB_IMAGE, steps=()),
            _plan(service="etcd", current_image=OLD_IMAGES["etcd"], final_image=ETCD_IMAGE, steps=(ETCD_IMAGE,)),
            _plan(service="mongo", action=Action.UNSUPPORTED, current_image="mongo:7", final_image="mongo:7"),
        )
    )

    result = plan.describe()

    assert result == [
        "qdrant: v1.15 -> v1.19.2 (through v1.16.3, v1.17.1, v1.18.3)",
        "falkordb: v4.12.4 -> v4.22.6",
        "etcd: v3.5.18 -> v3.5.34",
    ]


def _space_plan(**record_groups: dict[str, Any]) -> UpgradePlan:
    return UpgradePlan(
        services=(_plan(),),
        groups=(
            GroupPlan("qdrant", ("qdrant",), {"qdrant_data": "server_qdrant_data"}),
            GroupPlan("milvus", ("etcd", "milvus"), {"etcd": "server_etcd", "milvus": "server_milvus"}),
        ),
        record={"groups": record_groups} if record_groups else None,
    )


def _helper(
    sizes: dict[str, str | Exception],
    df: str = "Filesystem 1024-blocks Used Available Capacity Mounted\nx 1 1 9000 1% /data\n",
) -> Callable[..., str]:
    def respond(command: list[str], **kwargs: Any) -> str:
        size = sizes[command[6].partition(":")[0]]
        if command[-3:] != ["du", "-sk", "/data"]:
            return df
        if isinstance(size, Exception):
            raise size
        return size

    return respond


@mock.patch(f"{MODULE}.free_space")
@mock.patch(f"{MODULE}.run")
def test_check_space_measures_volumes_in_the_helper_container(
    mock_run: mock.MagicMock, mock_free: mock.MagicMock, tmp_path: Path
):
    mock_run.side_effect = _helper(
        {"server_qdrant_data": "1000\t/data\n", "server_etcd": "10\t/data\n", "server_milvus": "90\t/data\n"}
    )
    mock_free.return_value = 2_000_000

    result = check_space(_space_plan(), tmp_path)

    assert result == BackupSpace(size=1100 * 1024, free=2_000_000)
    assert mock_run.call_args_list[0] == mock.call(
        [*HELPER_RUN, *["du", "-sk", "/data"]],
        raises=ServiceStepError,
        capture_output=True,
    )
    assert mock_run.call_args_list[-1] == mock.call(
        [*HELPER_RUN, *["df", "-Pk", "/data"]],
        raises=ServiceStepError,
        capture_output=True,
    )
    assert mock_free.call_args == mock.call(tmp_path)


@mock.patch(f"{MODULE}.free_space")
@mock.patch(f"{MODULE}.run")
def test_check_space_refuses_when_the_backup_doesnt_fit(
    mock_run: mock.MagicMock, mock_free: mock.MagicMock, tmp_path: Path
):
    mock_run.side_effect = _helper(
        {"server_qdrant_data": "1000\t/data\n", "server_etcd": "0\t/data\n", "server_milvus": "0\t/data\n"}
    )
    mock_free.return_value = 1000 * 1024

    with pytest.raises(ServiceUpgradeError) as exc_info:
        check_space(_space_plan(), tmp_path, extra_bytes=1024)

    assert str(exc_info.value) == (
        f"Not enough free disk space in {tmp_path.as_posix()} for the backup of the bundled services: 101.0 KiB "
        "missing. Free some space or choose another --snapshot-dir, or pass --skip-service-upgrade. "
        "Nothing was changed."
    )


@mock.patch(f"{MODULE}.free_space", new=mock.MagicMock(return_value=0))
@mock.patch(f"{MODULE}.run")
def test_check_space_without_snapshot_dir_option_does_not_suggest_it(mock_run: mock.MagicMock, tmp_path: Path):
    mock_run.side_effect = _helper(
        {"server_qdrant_data": "1\t/data\n", "server_etcd": "0\t/data\n", "server_milvus": "0\t/data\n"}
    )

    with pytest.raises(ServiceUpgradeError) as exc_info:
        check_space(_space_plan(), tmp_path, snapshot_dir_option=False)

    assert str(exc_info.value).endswith(
        "missing. Free some space, or pass --skip-service-upgrade. Nothing was changed."
    )


@mock.patch(f"{MODULE}.free_space", new=mock.MagicMock(return_value=10**12))
@mock.patch(f"{MODULE}.run")
def test_check_space_refuses_when_docker_volumes_have_no_room(mock_run: mock.MagicMock, tmp_path: Path):
    df = "Filesystem 1024-blocks Used Available Capacity Mounted\nx 1 1 500 99% /data\n"
    mock_run.side_effect = _helper(
        {"server_qdrant_data": "1000\t/data\n", "server_etcd": "0\t/data\n", "server_milvus": "0\t/data\n"}, df
    )

    with pytest.raises(ServiceUpgradeError) as exc_info:
        check_space(_space_plan(), tmp_path)

    assert str(exc_info.value) == (
        "Not enough free disk space for Docker's volumes: upgrading server_qdrant_data may rewrite its 1000.0 KiB, "
        "and 500.0 KiB is free. Free some space or pass --skip-service-upgrade. Nothing was changed."
    )


@mock.patch(f"{MODULE}.echo")
@mock.patch(f"{MODULE}.free_space", new=mock.MagicMock(return_value=10**12))
@mock.patch(f"{MODULE}.run")
def test_check_space_warns_when_docker_volumes_cant_be_measured(
    mock_run: mock.MagicMock, mock_echo: mock.MagicMock, tmp_path: Path
):
    mock_run.side_effect = _helper(
        {"server_qdrant_data": "1\t/data\n", "server_etcd": "0\t/data\n", "server_milvus": "0\t/data\n"}, ""
    )

    result = check_space(_space_plan(), tmp_path)

    assert result == BackupSpace(size=1024, free=10**12)
    assert mock_echo.warning.call_args == mock.call(
        "Unable to measure the free space of Docker's volumes; make sure the upgrade has room."
    )


@mock.patch(f"{MODULE}.echo")
@mock.patch(f"{MODULE}.free_space")
@mock.patch(f"{MODULE}.run")
def test_check_space_warns_and_passes_when_a_volume_cant_be_measured(
    mock_run: mock.MagicMock, mock_free: mock.MagicMock, mock_echo: mock.MagicMock, tmp_path: Path
):
    mock_run.side_effect = _helper(
        {"server_qdrant_data": ServiceStepError("no space"), "server_etcd": "0\t/data\n", "server_milvus": "x\n"}
    )

    result = check_space(_space_plan(), tmp_path)

    assert result is None
    assert mock_echo.warning.call_args == mock.call(
        "Unable to measure the Docker volumes server_qdrant_data, server_milvus; make sure the backup fits."
    )
    assert mock_free.call_count == 0


@mock.patch(f"{MODULE}.free_space", new=mock.MagicMock(return_value=10**12))
@mock.patch(f"{MODULE}.run")
def test_check_space_backs_up_only_groups_not_backed_up_yet_but_gives_each_room_to_migrate(
    mock_run: mock.MagicMock, tmp_path: Path
):
    sizes: dict[str, str | Exception] = {
        "server_qdrant_data": "100\t/data\n",
        "server_etcd": "1\t/data\n",
        "server_milvus": "1\t/data\n",
    }
    mock_run.side_effect = _helper(sizes)

    result = check_space(_space_plan(qdrant={"backup_done": True}), tmp_path)

    assert result == BackupSpace(size=2048, free=10**12)
    assert [call.args[0][6] for call in mock_run.call_args_list] == [
        "server_qdrant_data:/data:ro",
        "server_etcd:/data:ro",
        "server_milvus:/data:ro",
        "server_qdrant_data:/data:ro",
    ]


@mock.patch(f"{MODULE}.run")
def test_check_space_checks_the_room_to_migrate_when_every_backup_is_done(mock_run: mock.MagicMock, tmp_path: Path):
    mock_run.side_effect = _helper(
        {"server_qdrant_data": "20000\t/data\n", "server_etcd": "1\t/data\n", "server_milvus": "1\t/data\n"}
    )
    plan = _space_plan(qdrant={"backup_done": True}, milvus={"backup_done": True})

    with pytest.raises(ServiceUpgradeError) as exc_info:
        check_space(plan, tmp_path)

    assert str(exc_info.value).startswith(
        "Not enough free disk space for Docker's volumes: upgrading server_qdrant_data"
    )


@mock.patch(f"{MODULE}.free_space")
@mock.patch(f"{MODULE}.run")
def test_check_space_measures_the_backup_directory_of_an_unfinished_upgrade(
    mock_run: mock.MagicMock, mock_free: mock.MagicMock, tmp_path: Path
):
    mock_run.side_effect = _helper(
        {"server_qdrant_data": "1\t/data\n", "server_etcd": "1\t/data\n", "server_milvus": "1\t/data\n"}
    )
    mock_free.return_value = 0
    plan = replace(_space_plan(), record={"backup_directory": "/mnt/other/backup", "groups": {}})

    with pytest.raises(ServiceUpgradeError) as exc_info:
        check_space(plan, tmp_path)

    assert mock_free.call_args == mock.call(Path("/mnt/other/backup"))
    assert str(exc_info.value) == (
        "Not enough free disk space in /mnt/other/backup for the backup of the bundled services: 3.3 KiB missing. "
        "Free some space. Nothing was changed."
    )


@mock.patch(f"{MODULE}.run")
def test_check_space_measures_nothing_without_a_backup(mock_run: mock.MagicMock, tmp_path: Path):
    plan = UpgradePlan(services=(_plan(action=Action.REPIN, steps=()),))

    result = check_space(plan, tmp_path)

    assert result is None
    assert mock_run.call_count == 0


def test_unfinished_upgrade_returns_none_without_a_record(tmp_path: Path):
    result = unfinished_upgrade(tmp_path)

    assert result is None


def test_unfinished_upgrade_reads_the_record(tmp_path: Path):
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text('{"backup_directory": "/b", "groups": {}}')

    result = unfinished_upgrade(tmp_path)

    assert result == {"backup_directory": "/b", "groups": {}}


@pytest.mark.parametrize("content", ["{not json", "[]"])
def test_unfinished_upgrade_counts_an_unreadable_record(content: str, tmp_path: Path):
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text(content)

    result = unfinished_upgrade(tmp_path)

    assert result == {"groups": {}}


def test_unfinished_upgrade_notice_returns_none_without_a_record(tmp_path: Path):
    result = unfinished_upgrade_notice(tmp_path)

    assert result is None


def test_unfinished_upgrade_notice_points_at_the_restore_file(tmp_path: Path):
    backup = tmp_path / "backup"
    backup.mkdir()
    (backup / "RESTORE.txt").write_text("restore\n")
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text(json.dumps({"backup_directory": backup.as_posix(), "groups": {}}))

    result = unfinished_upgrade_notice(tmp_path)

    assert result == (
        f"The upgrade of the bundled services is unfinished ({(tmp_path / SERVICE_UPGRADE_RECORD).as_posix()}), so "
        "DeepFellow Server can't start: its services may be half-upgraded. Continue the upgrade with "
        f"`deepfellow server update` (or the reinstall), or undo it as {(backup / 'RESTORE.txt').as_posix()} says."
    )


@pytest.mark.parametrize("record", ['{"backup_directory": "/nonexistent-df160-backup", "groups": {}}', "{not json"])
def test_unfinished_upgrade_notice_includes_the_restore_commands_without_a_restore_file(record: str, tmp_path: Path):
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text(record)

    result = unfinished_upgrade_notice(tmp_path)

    assert result is not None
    assert result.endswith("or undo it.\n" + restore_instructions(tmp_path, {"groups": {}}))


@pytest.mark.parametrize("volumes", [["/qdrant/storage"], ["other:/srv"], []])
@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
def test_plan_service_upgrade_keeps_data_without_a_named_volume_unsupported(volumes: list[str], tmp_path: Path):
    _write_compose(tmp_path, {}, qdrant={"image": OLD_IMAGES["qdrant"], "volumes": volumes})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [plan.action for plan in result.services] == [Action.UNSUPPORTED]


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        (None, False),
        ({"groups": {}}, False),
        ({"groups": {}, "server_running": []}, False),
        ({"groups": {}, "server_running": ["nightshift"]}, False),
        ({"groups": {}, "server_running": ["server", "nightshift"]}, True),
    ],
)
def test_upgrade_plan_server_was_running_reads_the_record(record: dict[str, Any] | None, expected: bool):
    plan = UpgradePlan(record=record)

    result = plan.server_was_running

    assert result is expected


def test_upgrade_plan_upgrades_lists_the_services_taken_through_their_path():
    upgrade = _plan()
    plan = UpgradePlan(services=(upgrade, _plan(service="rabbitmq", action=Action.REPIN, steps=())))

    result = plan.upgrades

    assert result == (upgrade,)


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=True))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_plan_service_upgrade_keeps_the_rest_of_the_milvus_group_with_a_custom_milvus(tmp_path: Path):
    images = {"etcd": ETCD_IMAGE, "seaweedfs": OLD_IMAGES["seaweedfs"], "milvus": "example/milvus:v2.6.2"}
    _write_compose(tmp_path, images)

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [(plan.service, plan.action) for plan in result.services] == [
        ("seaweedfs", Action.UNSUPPORTED),
        ("milvus", Action.CUSTOM),
    ]


@mock.patch(f"{MODULE}.service_health", new=mock.MagicMock(return_value="healthy"))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
@mock.patch(f"{MODULE}.run")
def test_plan_service_upgrade_pins_a_newer_image_from_the_image_tag_when_the_container_has_none(
    mock_run: mock.MagicMock, tmp_path: Path
):
    details = [{"RepoDigests": ["example/qdrant@sha256:1", "qdrant/qdrant@sha256:120"]}]
    mock_run.side_effect = ["c0ffee\n", "sha256:image\n", "[]", json.dumps(details)]
    _write_compose(tmp_path, {"qdrant": "qdrant/qdrant:v1.20.0"})

    result = plan_service_upgrade(tmp_path, ALL_SERVICES, include_mongo=True)

    assert [plan.final_image for plan in result.services] == ["qdrant/qdrant:v1.20.0@sha256:120"]
    assert mock_run.call_args_list[-1] == mock.call(
        ["docker", "image", "inspect", "qdrant/qdrant:v1.20.0"], raises=ServiceStepError, capture_output=True
    )


# The engine

QDRANT_GROUP = GroupPlan("qdrant", ("qdrant",), {"qdrant_data": "server_qdrant_data"})
MILVUS_GROUP = GroupPlan(
    "milvus",
    ("etcd", "minio", "milvus"),
    {"etcd": "server_etcd", "minio": "server_minio", "milvus": "server_milvus"},
)
MONGO_GROUP = GroupPlan("mongo", ("mongo",), {"mongo": "server_mongo"})
COUNTS = {"docs": 500}


def _engine(test: Callable[..., None]) -> Callable[..., None]:
    """Patch the engine's Docker calls; the test gets the mocks of `run`, `is_service_running`,
    `stop_server_services`, `remove_service_container` and `_snapshot`, in that order."""
    for target in (
        "run",
        "is_service_running_or_raise",
        "stop_server_services",
        "remove_service_container",
        "_snapshot",
    ):
        test = mock.patch(f"{MODULE}.{target}")(test)
    test = mock.patch(f"{MODULE}.time", new=mock.MagicMock(monotonic=mock.MagicMock(return_value=0)))(test)
    test = mock.patch(f"{MODULE}.ensure_network", new=mock.MagicMock())(test)
    return mock.patch(f"{MODULE}.get_docker_network", new=mock.MagicMock(return_value="df-net"))(test)


class _World:
    """A stand-in for Docker: answers the engine's commands, and logs them with its other calls, in order."""

    def __init__(
        self,
        directory: Path,
        *,
        running: Collection[str] = (*ALL_SERVICES, "minio", "server", "nightshift"),
        missing: Collection[str] = (),
        failing: dict[str, BaseException] | None = None,
        states: dict[str, list[str]] | None = None,
        counts: list[dict[str, int]] | None = None,
        versions: dict[str, str] | None = None,
        inspect: dict[str, Any] | None = None,
    ) -> None:
        self.directory = directory
        self.running = set(running)
        self.missing = set(missing)
        self.failing = failing or {}
        self.states = states or {}
        self.counts = counts or []
        self.versions = versions or {}
        self.inspect = inspect or {}
        self.log: list[str] = []
        self.at_first_up: dict[str, Any] = {}

    def wire(
        self,
        mock_run: mock.MagicMock,
        mock_running: mock.MagicMock,
        mock_stop_server: mock.MagicMock,
        mock_remove: mock.MagicMock,
        mock_snapshot: mock.MagicMock,
    ) -> None:
        mock_run.side_effect = self.run
        mock_running.side_effect = lambda service, cwd: service in self.running
        mock_stop_server.side_effect = lambda directory: self.log.append("stop server")
        mock_remove.side_effect = lambda directory, service: self.log.append(f"remove {service}")
        mock_snapshot.side_effect = self.snapshot

    def run(self, command: list[str], **kwargs: Any) -> str:
        text = " ".join(command)
        self.log.append(text)
        for part, exc in self.failing.items():
            if part in text:
                raise exc
        if command[:3] == ["docker", "image", "inspect"]:
            if command[3] in self.missing:
                raise ServiceStepError("No such image")
            return json.dumps([self.inspect.get(command[3], {})])
        if command[-2:] == ["--format", "{{.State}} {{.Health}}"]:
            queue = self.states.get(command[-3], ["running healthy"])
            return (queue.pop(0) if len(queue) > 1 else queue[0]) + "\n"
        if "tar --numeric-owner --sparse -cf" in text:
            backup = Path(command[command.index(VOLUME_HELPER_IMAGE) - 1].removesuffix(":/backup"))
            key = text.partition("-cf /backup/")[2].partition(".tar")[0]
            (backup / f"{key}.tar").write_text("tar")
        if "up" in command and not self.at_first_up:
            self._remember_first_up()
        return ""

    def _remember_first_up(self) -> None:
        record = self.directory / SERVICE_UPGRADE_RECORD
        override = self.directory / "service-upgrade.override.yaml"
        self.at_first_up = {
            "record": json.loads(record.read_text()) if record.exists() else None,
            "record_mode": record.stat().st_mode & 0o777 if record.exists() else None,
            "override": yaml.safe_load(override.read_text()) if override.exists() else None,
        }

    def snapshot(self, directory: Path, group: GroupPlan, *, baseline: bool) -> DataSnapshot | None:
        self.log.append(f"snapshot {group.name}" + (" baseline" if baseline else ""))
        if group.name == "rabbitmq":
            return None
        image = _compose_image(directory, group.services[0])
        version = self.versions.get(group.name) or ".".join(str(part) for part in parse_image(image).version or ())
        counts = self.counts.pop(0) if self.counts else COUNTS
        return DataSnapshot(version=version, counts=counts, names=frozenset(counts), fcv=self.versions.get("fcv"))

    def entries(self, start: str) -> list[str]:
        return [entry for entry in self.log if entry.startswith(start)]

    def index(self, start: str) -> int:
        return next(index for index, entry in enumerate(self.log) if entry.startswith(start))


def _qdrant_plan(steps: tuple[str, ...] = QDRANT_UPGRADE_PATH, current: str = OLD_IMAGES["qdrant"]) -> UpgradePlan:
    plan = _plan(current_image=current, steps=steps, original_image=OLD_IMAGES["qdrant"])
    return UpgradePlan(services=(plan,), groups=(QDRANT_GROUP,))


def _compose_image(directory: Path, service: str) -> str:
    return str(yaml.safe_load((directory / "compose.yaml").read_text())["services"][service]["image"])


def _up(*services: str) -> str:
    command = ["docker", "compose", "-f", "compose.yaml", "-f", "service-upgrade.override.yaml", "up", "-d"]
    return " ".join([*command, "--no-deps", *services])


def _backup_dir(directory: Path) -> Path:
    return next((directory / "snapshots" / "service-backups").iterdir())


def _tar(volume: str, backup: Path, key: str) -> str:
    archive = f"/backup/{key}.tar"
    script = f"umask 077 && tar --numeric-owner --sparse -cf {archive} -C /data . && tar -tf {archive} > /dev/null"
    return (
        f"docker run --rm --network none -v {volume}:/data:ro -v {backup.as_posix()}:/backup {VOLUME_HELPER_IMAGE} "
        f"sh -c {script}"
    )


@_engine
def test_upgrade_services_does_nothing_without_changes(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    result = upgrade_services(tmp_path, UpgradePlan(), tmp_path, leave_running=True)

    assert result is False
    assert mock_run.call_count == 0
    assert not (tmp_path / "service-upgrade.lock").exists()


@_engine
def test_upgrade_services_takes_qdrant_through_every_step(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    result = upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert result is True
    backup = _backup_dir(tmp_path)
    assert backup.name.startswith(f"{tmp_path.name}-")
    assert backup.stat().st_mode & 0o777 == 0o700
    assert _compose_image(tmp_path, "qdrant") == QDRANT_IMAGE
    assert not (tmp_path / SERVICE_UPGRADE_RECORD).exists()
    assert not (tmp_path / "service-upgrade.override.yaml").exists()
    assert [entry for entry in world.log if not entry.startswith("docker image inspect")] == [
        "docker compose ps -a qdrant --format {{.State}} {{.Health}}",
        "stop server",
        "snapshot qdrant baseline",
        "docker compose stop -t 300 qdrant",
        _tar("server_qdrant_data", backup, "qdrant_data"),
        *[
            entry
            for _ in QDRANT_UPGRADE_PATH
            for entry in (
                _up("qdrant"),
                "docker compose ps -a qdrant --format {{.State}} {{.Health}}",
                "snapshot qdrant",
            )
        ],
    ]
    assert json.loads((backup / "images.json").read_text()) == {
        "qdrant": {"images": {"qdrant": OLD_IMAGES["qdrant"]}, "volumes": {"qdrant_data": "server_qdrant_data"}}
    }
    assert (backup / "RESTORE.txt").read_text().startswith("To go back to the versions from before the upgrade:")


@_engine
def test_upgrade_services_writes_the_record_privately_before_the_first_compose_change(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    record = world.at_first_up["record"]
    assert world.at_first_up["record_mode"] == 0o600
    assert record["backup_directory"] == _backup_dir(tmp_path).as_posix()
    assert record["groups"] == {
        "qdrant": {
            "images": {"qdrant": OLD_IMAGES["qdrant"]},
            "volumes": {"qdrant_data": "server_qdrant_data"},
            "upgrading": ["qdrant"],
            "running": ["qdrant"],
            "baseline": {"version": "1.15", "counts": COUNTS, "names": ["docs"], "fcv": None},
            "backup_done": True,
            "done": False,
        }
    }


@_engine
def test_upgrade_services_records_that_the_server_ran_so_a_continued_upgrade_starts_it_again(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]}, server={"image": "x"}, nightshift={"image": "x"})
    world = _World(tmp_path, running=("qdrant", "server"))
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert world.at_first_up["record"]["server_running"] == ["server"]


@_engine
def test_upgrade_services_keeps_the_server_state_of_the_upgrade_it_continues(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": QDRANT_UPGRADE_PATH[1]}, server={"image": "x"})
    record = {**_unfinished_record(tmp_path, backup_done=True), "server_running": ["server"]}
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text(json.dumps(record))
    # The stopped upgrade left the server stopped.
    world = _World(tmp_path, running=())
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plan = replace(_qdrant_plan(QDRANT_UPGRADE_PATH[1:], QDRANT_UPGRADE_PATH[1]), record=record)

    upgrade_services(tmp_path, plan, tmp_path / "snapshots", leave_running=True)

    assert world.at_first_up["record"]["server_running"] == ["server"]


@_engine
def test_upgrade_services_lets_each_step_take_its_whole_timeout_to_become_healthy(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    # Qdrant of 0.2.0 has no health check.
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    healthcheck = world.at_first_up["override"]["services"]["qdrant"]["healthcheck"]
    assert healthcheck == {
        **cast("dict[str, Any]", DOCKER_COMPOSE_QDRANT["qdrant"]["healthcheck"]),
        "start_period": "3600s",
    }


@_engine
def test_upgrade_services_keeps_the_health_check_of_compose_and_only_lengthens_its_start(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    qdrant = {"image": OLD_IMAGES["qdrant"], "volumes": [MOUNTS["qdrant"]], "healthcheck": {"test": "true"}}
    _write_compose(tmp_path, {}, qdrant=qdrant)
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert world.at_first_up["override"] == {"services": {"qdrant": {"healthcheck": {"start_period": "3600s"}}}}


@_engine
def test_upgrade_services_pulls_missing_images_before_stopping_anything(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path, missing={QDRANT_UPGRADE_PATH[1], VOLUME_HELPER_IMAGE})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert world.entries("docker pull") == [
        f"docker pull {QDRANT_UPGRADE_PATH[1]}",
        f"docker pull {VOLUME_HELPER_IMAGE}",
    ]
    assert world.log.index(f"docker pull {VOLUME_HELPER_IMAGE}") < world.index("stop server")
    assert world.entries("docker image inspect") == [
        f"docker image inspect {image}" for image in (*QDRANT_UPGRADE_PATH, VOLUME_HELPER_IMAGE)
    ]


@mock.patch(f"{MODULE}.echo")
@_engine
def test_upgrade_services_keeps_the_versions_when_a_pull_fails(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    mock_echo: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path, missing={QDRANT_IMAGE}, failing={"docker pull": ServiceStepError("offline\n")})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    result = upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert result is False
    assert mock_stop_server.call_count == 0
    assert _compose_image(tmp_path, "qdrant") == OLD_IMAGES["qdrant"]
    assert not (tmp_path / SERVICE_UPGRADE_RECORD).exists()
    assert mock_echo.warning.call_args == mock.call(
        f"Unable to pull {QDRANT_IMAGE}: offline. The bundled services keep their versions; "
        "`deepfellow server update` offers their upgrade again."
    )


@_engine
def test_upgrade_services_refuses_a_failed_pull_of_an_unfinished_upgrade(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": QDRANT_UPGRADE_PATH[1]})
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text('{"groups": {}}')
    world = _World(tmp_path, missing={QDRANT_IMAGE}, failing={"docker pull": ServiceStepError("offline")})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plan = replace(_qdrant_plan(QDRANT_UPGRADE_PATH[1:], QDRANT_UPGRADE_PATH[1]), record={"groups": {}})

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, plan, tmp_path / "snapshots", leave_running=True)

    assert str(exc_info.value).startswith(
        "Unable to upgrade the bundled services: offline.\nThe upgrade is still unfinished; run it again once the "
        "cause is fixed.\nTo go back"
    )
    assert mock_stop_server.call_count == 0


@_engine
def test_upgrade_services_refuses_an_unhealthy_service_and_changes_nothing(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path, states={"qdrant": ["running unhealthy"]})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert str(exc_info.value) == (
        f"Unable to upgrade the bundled services: qdrant is unhealthy; see `docker compose logs qdrant` in "
        f"{tmp_path.as_posix()}. Nothing was changed."
    )
    assert exc_info.value.restore == ""
    assert mock_stop_server.call_count == 0
    assert _compose_image(tmp_path, "qdrant") == OLD_IMAGES["qdrant"]


@_engine
def test_upgrade_services_stops_writers_before_reading_the_baseline(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert world.index("stop server") < world.index("snapshot qdrant baseline")
    assert mock_stop_server.call_args == mock.call(tmp_path)


@_engine
def test_upgrade_services_restarts_the_server_when_the_baseline_fails(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]}, server={"image": "x"}, nightshift={"image": "x"})
    world = _World(tmp_path, running={"server"})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    mock_snapshot.side_effect = ServiceCheckError("qdrant: GET /collections: refused")

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert str(exc_info.value) == (
        "Unable to upgrade the bundled services: qdrant: GET /collections: refused. Nothing was changed."
    )
    assert world.log[-2:] == ["docker compose stop -t 300 qdrant", "docker compose start server"]
    assert not (tmp_path / SERVICE_UPGRADE_RECORD).exists()


@mock.patch(f"{MODULE}.echo")
@_engine
def test_upgrade_services_warns_when_the_server_cant_be_started_again(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    mock_echo: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]}, server={"image": "x"}, nightshift={"image": "x"})
    world = _World(tmp_path, running={"server"}, failing={"compose start server": ServiceStepError("daemon gone\n")})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    mock_snapshot.side_effect = ServiceCheckError("refused")

    with pytest.raises(ServiceUpgradeError):
        upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert mock_echo.warning.call_args == mock.call("Unable to start server: daemon gone")
    assert world.log[-2:] == ["docker compose stop -t 300 qdrant", "docker compose start server"]


@mock.patch(f"{MODULE}.echo")
@_engine
def test_upgrade_services_warns_when_what_it_started_cant_be_taken_back(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    mock_echo: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path, running=(), failing={"compose stop -t 300 qdrant": ServiceStepError("daemon gone\n")})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    mock_snapshot.side_effect = ServiceCheckError("refused")

    with pytest.raises(ServiceUpgradeError):
        upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert mock_echo.warning.call_args == mock.call("Unable to stop qdrant: daemon gone")


@_engine
def test_upgrade_services_starts_a_stopped_group_for_its_baseline_and_stops_it_after(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path, running=())
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert world.index("docker compose up -d --no-deps qdrant") < world.index("snapshot qdrant baseline")
    assert world.log[-1] == "docker compose stop -t 300 qdrant"


@pytest.mark.parametrize(("leave_running", "stopped"), [(True, False), (False, True)])
@_engine
def test_upgrade_services_leaves_running_services_running_unless_asked_not_to(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    leave_running: bool,
    stopped: bool,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=leave_running)

    assert (world.log[-1] == "docker compose stop -t 300 qdrant") is stopped


@mock.patch(f"{MODULE}.echo")
@_engine
def test_upgrade_services_only_warns_when_it_cant_stop_the_upgraded_services(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    mock_echo: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    def run(command: list[str], **kwargs: Any) -> str:
        # The upgrade stops qdrant with the same command first; only the stop that leaves it fails.
        if (
            " ".join(command) == "docker compose stop -t 300 qdrant"
            and "docker compose stop -t 300 qdrant" in world.log
        ):
            world.log.append(" ".join(command))
            raise ServiceStepError("daemon gone")
        return world.run(command, **kwargs)

    mock_run.side_effect = run

    result = upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=False)

    assert result is True
    assert mock_echo.warning.call_args == mock.call("Unable to stop qdrant: daemon gone")
    assert mock_echo.success.call_args == mock.call(
        "Upgraded the bundled services:\n  qdrant: v1.15 -> v1.19.2 (through v1.16.3, v1.17.1, v1.18.3)"
    )
    assert mock_echo.info.call_args == mock.call(
        f"Data from before the upgrade: {_backup_dir(tmp_path).as_posix()} (kept, also after "
        "`deepfellow server uninstall`; remove it once DeepFellow Server works)."
    )


@_engine
def test_upgrade_services_backs_up_and_steps_the_whole_milvus_group_with_legacy_minio(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"etcd": OLD_IMAGES["etcd"], "minio": LEGACY_MINIO_IMAGE, "milvus": OLD_IMAGES["milvus"]})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plans = (
        _plan(service="etcd", current_image=OLD_IMAGES["etcd"], final_image=ETCD_IMAGE, steps=(ETCD_IMAGE,)),
        _plan(service="milvus", current_image=OLD_IMAGES["milvus"], final_image=MILVUS_IMAGE, steps=(MILVUS_IMAGE,)),
    )

    upgrade_services(
        tmp_path, UpgradePlan(services=plans, groups=(MILVUS_GROUP,)), tmp_path / "snapshots", leave_running=True
    )

    backup = _backup_dir(tmp_path)
    assert world.entries("docker run") == [
        _tar("server_etcd", backup, "etcd"),
        _tar("server_minio", backup, "minio"),
        _tar("server_milvus", backup, "milvus"),
    ]
    assert world.entries("docker compose stop -t 300") == ["docker compose stop -t 300 etcd minio milvus"]
    assert world.entries("docker compose -f") == [_up("etcd", "minio", "milvus")]
    assert world.at_first_up["override"] == {
        "services": {
            "etcd": {"healthcheck": {"start_period": "600s"}},
            "minio": {"healthcheck": {"start_period": "600s"}},
            "milvus": {"healthcheck": {"start_period": "1800s"}},
        }
    }
    assert (
        _compose_image(tmp_path, "etcd"),
        _compose_image(tmp_path, "minio"),
        _compose_image(tmp_path, "milvus"),
    ) == (
        ETCD_IMAGE,
        LEGACY_MINIO_IMAGE,
        MILVUS_IMAGE,
    )


@pytest.mark.parametrize(
    ("current", "chowned"), [("chrislusf/seaweedfs:3.97", True), ("chrislusf/seaweedfs:4.47", False)]
)
@_engine
def test_upgrade_services_hands_seaweedfs_data_to_its_user_only_when_crossing_to_4(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    current: str,
    chowned: bool,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"etcd": ETCD_IMAGE, "seaweedfs": current, "milvus": MILVUS_IMAGE})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plan = _plan(service="seaweedfs", current_image=current, final_image=SEAWEEDFS_IMAGE, steps=(SEAWEEDFS_IMAGE,))
    group = GroupPlan("milvus", ("etcd", "seaweedfs", "milvus"), {"seaweedfs": "server_seaweedfs"})

    upgrade_services(
        tmp_path, UpgradePlan(services=(plan,), groups=(group,)), tmp_path / "snapshots", leave_running=True
    )

    chown = f"docker run --rm --network none -v server_seaweedfs:/data {VOLUME_HELPER_IMAGE} chown -R 1000:1000 /data"
    assert world.entries(chown) == ([chown] if chowned else [])
    if chowned:
        assert world.index("docker run --rm --network none -v server_seaweedfs:/data:ro") < world.index(chown)
        assert world.index(chown) < world.index(_up("etcd", "seaweedfs", "milvus"))


@pytest.mark.parametrize(("readable", "fixed"), [(False, True), (True, False)])
@mock.patch(f"{MODULE}._readable_by_seaweedfs")
@_engine
def test_upgrade_services_lets_seaweedfs_read_its_s3_config_through_its_group(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    mock_readable: mock.MagicMock,
    readable: bool,
    fixed: bool,
    tmp_path: Path,
):
    mock_readable.return_value = readable
    _write_compose(tmp_path, {"seaweedfs": OLD_IMAGES["seaweedfs"]})
    config = tmp_path / "seaweedfs_s3_config.json"
    config.write_text("{}")
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plan = _plan(
        service="seaweedfs",
        current_image=OLD_IMAGES["seaweedfs"],
        final_image=SEAWEEDFS_IMAGE,
        steps=(SEAWEEDFS_IMAGE,),
    )
    group = GroupPlan("milvus", ("seaweedfs",), {"seaweedfs": "server_seaweedfs"})

    upgrade_services(
        tmp_path, UpgradePlan(services=(plan,), groups=(group,)), tmp_path / "snapshots", leave_running=True
    )

    fix = (
        f"docker run --rm --network none -v {config.as_posix()}:/config.json {VOLUME_HELPER_IMAGE} "
        "sh -c chgrp 1000 /config.json && chmod 0640 /config.json"
    )
    assert world.entries(fix) == ([fix] if fixed else [])
    assert mock_readable.call_args == mock.call(config)


@mock.patch(f"{MODULE}.set_mongo_fcv")
@_engine
def test_upgrade_services_sets_mongo_fcv_after_the_last_step_and_checks_again(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    mock_fcv: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"mongo": MONGO_8_2_7})
    world = _World(tmp_path, versions={"fcv": "8.2"})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    mock_fcv.side_effect = lambda directory, fcv: world.log.append(f"fcv {fcv}")
    plan = _plan(service="mongo", current_image=MONGO_8_2_7, final_image=MONGO_IMAGE, steps=(MONGO_IMAGE,))

    upgrade_services(
        tmp_path, UpgradePlan(services=(plan,), groups=(MONGO_GROUP,)), tmp_path / "snapshots", leave_running=True
    )

    assert world.log[world.index(_up("mongo")) :] == [
        _up("mongo"),
        "docker compose ps -a mongo --format {{.State}} {{.Health}}",
        "snapshot mongo",
        "fcv 8.2",
        "snapshot mongo",
    ]
    assert mock_fcv.call_args == mock.call(tmp_path, "8.2")
    assert _compose_image(tmp_path, "mongo") == MONGO_IMAGE


@mock.patch(f"{MODULE}.set_mongo_fcv", new=mock.MagicMock())
@_engine
def test_upgrade_services_fails_when_mongo_doesnt_take_the_fcv(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"mongo": MONGO_8_2_7})
    world = _World(tmp_path, versions={"fcv": "8.0"})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plan = _plan(service="mongo", current_image=MONGO_8_2_7, final_image=MONGO_IMAGE, steps=(MONGO_IMAGE,))

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(
            tmp_path, UpgradePlan(services=(plan,), groups=(MONGO_GROUP,)), tmp_path / "snapshots", leave_running=True
        )

    assert str(exc_info.value).startswith(
        f"Upgrading mongo stopped at {MONGO_IMAGE}: mongo: the feature compatibility version is 8.0, not 8.2.\n"
    )


@_engine
def test_upgrade_services_keeps_mongo_its_baseline_reports_newer_than_bundled(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"mongo": "mongo:8"})
    world = _World(
        tmp_path,
        running={"server"},
        versions={"mongo": "8.3.1"},
        inspect={"mongo:8": {"RepoDigests": ["mongo@sha256:83"]}},
    )
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plan = _plan(service="mongo", current_image="mongo:8", final_image=MONGO_IMAGE, steps=(MONGO_IMAGE,))

    result = upgrade_services(
        tmp_path, UpgradePlan(services=(plan,), groups=(MONGO_GROUP,)), tmp_path / "snapshots", leave_running=True
    )

    assert result is True
    assert _compose_image(tmp_path, "mongo") == "mongo:8.3.1@sha256:83"
    # Only the stop of what it started; no group was stopped for an upgrade.
    assert world.entries("docker compose stop") == ["docker compose stop -t 300 mongo"]
    assert not (tmp_path / SERVICE_UPGRADE_RECORD).exists()
    # Started only to read its version, so stopped again.
    assert world.log[-1] == "docker compose stop -t 300 mongo"


@_engine
def test_upgrade_services_refuses_mongo_its_baseline_reports_older_than_8_2(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"mongo": "mongo:8"})
    world = _World(tmp_path, versions={"mongo": "8.0.4"})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plan = _plan(service="mongo", current_image="mongo:8", final_image=MONGO_IMAGE, steps=(MONGO_IMAGE,))

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(
            tmp_path, UpgradePlan(services=(plan,), groups=(MONGO_GROUP,)), tmp_path / "snapshots", leave_running=True
        )

    assert str(exc_info.value) == (
        "MongoDB runs 8.0.4, which the upgrade can't start from; upgrade it to 8.2 by hand, or pass "
        "--skip-service-upgrade."
    )
    assert _compose_image(tmp_path, "mongo") == "mongo:8"


@_engine
def test_upgrade_services_removes_the_failing_group_and_keeps_the_record_with_restore_commands(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path, counts=[COUNTS, COUNTS, {"docs": 499}])
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    backup = _backup_dir(tmp_path)
    restore = restore_instructions(tmp_path, json.loads((tmp_path / SERVICE_UPGRADE_RECORD).read_text()))
    assert str(exc_info.value) == (
        f"Upgrading qdrant stopped at {QDRANT_UPGRADE_PATH[1]}: The data in qdrant isn't the same as before the "
        "upgrade: docs has 499, 500 before.\n"
        "DeepFellow Server is stopped, and can't start until the upgrade is finished or undone "
        f"({(tmp_path / SERVICE_UPGRADE_RECORD).as_posix()}).\n"
        f"The data from before the upgrade is in {backup.as_posix()}.\n"
        "To continue: fix the cause and run the update (or the reinstall) again; it continues where it stopped.\n"
        f"{restore}"
    )
    assert exc_info.value.restore == restore
    assert exc_info.value.interrupted is False
    # Stopped with the timeout first: `docker compose rm` would kill it after Docker's default 10 seconds.
    assert world.log[-2:] == ["docker compose stop -t 300 qdrant", "remove qdrant"]
    assert mock_remove.call_args == mock.call(tmp_path, "qdrant")
    assert _compose_image(tmp_path, "qdrant") == QDRANT_UPGRADE_PATH[1]
    assert (backup / "RESTORE.txt").read_text() == restore + "\n"


@mock.patch(f"{MODULE}.echo")
@_engine
def test_upgrade_services_removes_the_failing_group_even_when_it_cant_be_stopped(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    mock_echo: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path, failing={"compose stop -t 300 qdrant": ServiceStepError("daemon gone\n")})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert str(exc_info.value).startswith("Upgrading qdrant stopped: daemon gone.\n")
    assert mock_echo.warning.call_args == mock.call("Unable to stop qdrant: daemon gone")
    assert world.log[-2:] == ["docker compose stop -t 300 qdrant", "remove qdrant"]
    assert mock_remove.call_args == mock.call(tmp_path, "qdrant")


@mock.patch(f"{MODULE}.echo")
@_engine
def test_upgrade_services_removes_the_failing_group_when_its_stop_is_interrupted(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    mock_echo: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path, failing={"compose stop -t 300 qdrant": KeyboardInterrupt()})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert exc_info.value.interrupted is True
    assert mock_echo.warning.call_args == mock.call("Stopping qdrant was interrupted; removing their containers.")
    assert world.log[-2:] == ["docker compose stop -t 300 qdrant", "remove qdrant"]
    assert (tmp_path / SERVICE_UPGRADE_RECORD).exists()


@_engine
def test_upgrade_services_turns_an_interrupt_into_an_interrupted_error(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    names = frozenset(COUNTS)
    mock_snapshot.side_effect = [
        DataSnapshot("1.15.5", COUNTS, names),
        DataSnapshot("1.16.3", COUNTS, names),
        KeyboardInterrupt(),
    ]

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert exc_info.value.interrupted is True
    assert str(exc_info.value).startswith(
        f"Upgrading qdrant stopped at {QDRANT_UPGRADE_PATH[1]}: it was interrupted.\n"
    )
    assert (tmp_path / SERVICE_UPGRADE_RECORD).exists()


def _unfinished_record(directory: Path, *, backup_done: bool) -> dict[str, Any]:
    return {
        "version": 1,
        "started": "2026-12-09T10:15:00+00:00",
        "backup_directory": (directory / "earlier-backup").as_posix(),
        "groups": {
            "qdrant": {
                "images": {"qdrant": OLD_IMAGES["qdrant"]},
                "volumes": {"qdrant_data": "server_qdrant_data"},
                "upgrading": ["qdrant"],
                "running": ["qdrant"],
                "baseline": {"version": "1.15.5", "counts": COUNTS, "names": ["docs"], "fcv": None},
                "backup_done": backup_done,
                "done": False,
            }
        },
    }


@_engine
def test_upgrade_services_continues_an_unfinished_upgrade_from_its_record(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": QDRANT_UPGRADE_PATH[1]})
    record = _unfinished_record(tmp_path, backup_done=True)
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text(json.dumps(record))
    # Its container was removed when the upgrade stopped.
    world = _World(tmp_path, running=())
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plan = replace(_qdrant_plan(QDRANT_UPGRADE_PATH[1:], QDRANT_UPGRADE_PATH[1]), record=record)

    result = upgrade_services(tmp_path, plan, tmp_path / "snapshots", leave_running=True)

    assert result is True
    assert world.entries("snapshot") == ["snapshot qdrant"] * 3
    assert world.entries("docker run") == []
    assert world.entries("docker compose up") == []
    assert len(world.entries(_up("qdrant"))) == 3
    assert _compose_image(tmp_path, "qdrant") == QDRANT_IMAGE
    assert not (tmp_path / SERVICE_UPGRADE_RECORD).exists()
    # It ran before the upgrade, so it is left running.
    assert world.log[-1] == "snapshot qdrant"


@_engine
def test_upgrade_services_redoes_an_unfinished_backup_in_the_same_directory(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    record = _unfinished_record(tmp_path, backup_done=False)
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text(json.dumps(record))
    world = _World(tmp_path, running=())
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    upgrade_services(tmp_path, replace(_qdrant_plan(), record=record), tmp_path / "snapshots", leave_running=True)

    assert world.entries("docker run") == [_tar("server_qdrant_data", tmp_path / "earlier-backup", "qdrant_data")]
    assert not (tmp_path / "snapshots").exists()


@_engine
def test_upgrade_services_keeps_an_unfinished_upgrade_stopped_when_it_cant_continue(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": QDRANT_UPGRADE_PATH[1]}, server={"image": "x"})
    record = _unfinished_record(tmp_path, backup_done=True)
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text(json.dumps(record))
    world = _World(tmp_path, running={"server"})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    mock_stop_server.side_effect = MigrationError("Unable to stop DeepFellow Server.")
    plan = replace(_qdrant_plan(QDRANT_UPGRADE_PATH[1:], QDRANT_UPGRADE_PATH[1]), record=record)

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, plan, tmp_path / "snapshots", leave_running=True)

    assert str(exc_info.value) == (
        "Unable to upgrade the bundled services: Unable to stop DeepFellow Server.\n"
        "The upgrade is still unfinished; run it again once the cause is fixed.\n"
        f"{restore_instructions(tmp_path, record)}"
    )
    assert world.entries("docker compose start") == []
    assert (tmp_path / SERVICE_UPGRADE_RECORD).exists()


@_engine
def test_upgrade_services_refuses_an_interrupt_while_pulling_and_changes_nothing(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path, missing={QDRANT_IMAGE}, failing={"docker pull": KeyboardInterrupt()})
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert str(exc_info.value) == "Unable to upgrade the bundled services: it was interrupted. Nothing was changed."
    assert exc_info.value.interrupted is True


@_engine
def test_upgrade_services_writes_repinned_and_direct_images_without_stopping_anything(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"rabbitmq": "rabbitmq:4.3.6-management", "falkordb": OLD_IMAGES["falkordb"]})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plans = (
        _plan(
            service="falkordb",
            action=Action.DIRECT,
            current_image=OLD_IMAGES["falkordb"],
            final_image=FALKORDB_IMAGE,
            steps=(),
        ),
        _plan(
            service="rabbitmq",
            action=Action.REPIN,
            current_image="rabbitmq:4.3.6-management",
            final_image=RABBITMQ_IMAGE,
            steps=(),
        ),
    )

    result = upgrade_services(tmp_path, UpgradePlan(services=plans), tmp_path / "snapshots", leave_running=True)

    assert result is True
    assert (_compose_image(tmp_path, "falkordb"), _compose_image(tmp_path, "rabbitmq")) == (
        FALKORDB_IMAGE,
        RABBITMQ_IMAGE,
    )
    assert world.log == [f"docker image inspect {FALKORDB_IMAGE}", f"docker image inspect {RABBITMQ_IMAGE}"]
    assert mock_stop_server.call_count == 0


@_engine
def test_upgrade_services_finishes_an_unfinished_upgrade_with_nothing_left_to_do(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": QDRANT_IMAGE})
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text("{}")

    result = upgrade_services(tmp_path, UpgradePlan(record={}), tmp_path / "snapshots", leave_running=True)

    assert result is True
    assert not (tmp_path / SERVICE_UPGRADE_RECORD).exists()
    assert mock_run.call_count == 0


@_engine
def test_upgrade_services_refuses_while_another_upgrade_holds_the_lock(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    lock = (tmp_path / "service-upgrade.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    lock.close()
    assert str(exc_info.value) == (
        "Another upgrade of the bundled services of this install is running. Nothing was changed."
    )
    assert mock_run.call_count == 0


@_engine
def test_upgrade_services_refuses_when_the_lock_cant_be_created(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path / "missing", _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert str(exc_info.value).startswith("Unable to lock the service upgrade: ")
    assert mock_run.call_count == 0


def test_restore_instructions_lists_the_commands_for_every_backed_up_group(tmp_path: Path):
    record = _unfinished_record(tmp_path, backup_done=True)
    record["groups"]["milvus"] = {
        "images": {"etcd": OLD_IMAGES["etcd"], "milvus": OLD_IMAGES["milvus"]},
        "volumes": {"etcd": "server_etcd", "milvus": "server_milvus"},
        "backup_done": True,
    }
    record["groups"]["mongo"] = {"images": {"mongo": MONGO_8_2_7}, "volumes": {"mongo": "server_mongo"}}
    backup = (tmp_path / "earlier-backup").as_posix()
    extract = "'find /data -mindepth 1 -delete && tar --numeric-owner -xf /backup/{}.tar -C /data'"

    result = restore_instructions(tmp_path, record)

    assert result.splitlines() == [
        "To go back to the versions from before the upgrade:",
        f"  cd {tmp_path.as_posix()}",
        "  docker compose rm -s -f qdrant",
        f"  docker run --rm -v server_qdrant_data:/data -v {backup}:/backup:ro {VOLUME_HELPER_IMAGE} sh -c "
        + extract.format("qdrant_data"),
        "  docker compose rm -s -f etcd milvus",
        f"  docker run --rm -v server_etcd:/data -v {backup}:/backup:ro {VOLUME_HELPER_IMAGE} sh -c "
        + extract.format("etcd"),
        f"  docker run --rm -v server_milvus:/data -v {backup}:/backup:ro {VOLUME_HELPER_IMAGE} sh -c "
        + extract.format("milvus"),
        "  then set these images back in compose.yaml:",
        f"    services.qdrant.image: {OLD_IMAGES['qdrant']}",
        f"    services.etcd.image: {OLD_IMAGES['etcd']}",
        f"    services.milvus.image: {OLD_IMAGES['milvus']}",
        "  rm service-upgrade.json",
        "  deepfellow server start",
    ]


def test_restore_instructions_only_removes_the_record_when_nothing_was_backed_up(tmp_path: Path):
    record = _unfinished_record(tmp_path, backup_done=False)

    result = restore_instructions(tmp_path, record)

    assert result.splitlines() == [
        "To go back to the versions from before the upgrade:",
        f"  cd {tmp_path.as_posix()}",
        "  rm service-upgrade.json",
        "  deepfellow server start",
    ]


@pytest.mark.parametrize(
    ("states", "message"),
    [
        (["running starting", "exited "], "qdrant is exited; see `docker compose logs qdrant` in {}"),
        (["restarting "], "qdrant is restarting; see `docker compose logs qdrant` in {}"),
        (["running unhealthy"], "qdrant didn't become healthy within 60 s"),
        (["created "], "qdrant didn't become healthy within 60 s"),
    ],
)
@mock.patch(f"{MODULE}.time")
@mock.patch(f"{MODULE}.run")
def test_wait_until_healthy_fails_on_a_stopped_service_or_after_the_timeout(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, states: list[str], message: str, tmp_path: Path
):
    mock_run.side_effect = [f"{state}\n" for state in states] + ["running unhealthy\n"] * 5
    mock_time.monotonic.side_effect = [0, 30, 61, 61, 61]

    with pytest.raises(ServiceStepError) as exc_info:
        _wait_until_healthy(tmp_path, ["qdrant"], 60)

    assert str(exc_info.value) == message.format(tmp_path.as_posix())


@mock.patch(f"{MODULE}.time")
@mock.patch(f"{MODULE}.run")
def test_wait_until_healthy_waits_for_every_service(
    mock_run: mock.MagicMock, mock_time: mock.MagicMock, tmp_path: Path
):
    mock_run.side_effect = ["running starting\n", "running \n", "running healthy\n"]
    mock_time.monotonic.return_value = 0

    _wait_until_healthy(tmp_path, ["etcd", "minio"], 60)

    assert [call.args[0][4] for call in mock_run.call_args_list] == ["etcd", "minio", "etcd"]
    assert mock_time.sleep.call_args_list == [mock.call(5.0)]


@pytest.mark.parametrize(
    ("group", "baseline", "expected"),
    [
        (QDRANT_GROUP, True, "qdrant_snapshot"),
        (GroupPlan("milvus", ("etcd", "seaweedfs", "milvus"), {}), True, "milvus_snapshot"),
        (MONGO_GROUP, False, "mongo_snapshot"),
        (GroupPlan("falkordb", ("falkordb",), {}), False, "falkordb_snapshot"),
    ],
)
@mock.patch(f"{MODULE}.falkordb_save")
@mock.patch(f"{MODULE}.falkordb_snapshot")
@mock.patch(f"{MODULE}.mongo_snapshot")
@mock.patch(f"{MODULE}.milvus_snapshot")
@mock.patch(f"{MODULE}.qdrant_snapshot")
def test_snapshot_reads_each_group_with_its_check(
    mock_qdrant: mock.MagicMock,
    mock_milvus: mock.MagicMock,
    mock_mongo: mock.MagicMock,
    mock_falkordb: mock.MagicMock,
    mock_save: mock.MagicMock,
    group: GroupPlan,
    baseline: bool,
    expected: str,
    tmp_path: Path,
):
    mocks = {
        "qdrant_snapshot": (mock_qdrant, mock.call(tmp_path, timeout=3600)),
        "milvus_snapshot": (mock_milvus, mock.call(tmp_path, flush=True, timeout=1800)),
        "mongo_snapshot": (mock_mongo, mock.call(tmp_path)),
        "falkordb_snapshot": (mock_falkordb, mock.call(tmp_path, timeout=1800)),
    }

    result = _snapshot(tmp_path, group, baseline=baseline)

    check, call = mocks[expected]
    assert result is check.return_value
    assert check.call_args == call
    assert mock_save.call_count == 0


@mock.patch(f"{MODULE}.falkordb_save")
@mock.patch(f"{MODULE}.falkordb_snapshot")
def test_snapshot_saves_falkordb_before_its_baseline(
    mock_falkordb: mock.MagicMock, mock_save: mock.MagicMock, tmp_path: Path
):
    result = _snapshot(tmp_path, GroupPlan("falkordb", ("falkordb",), {}), baseline=True)

    assert result is mock_falkordb.return_value
    assert mock_save.call_args == mock.call(tmp_path)


@pytest.mark.parametrize("group", [GroupPlan("rabbitmq", ("rabbitmq",), {}), GroupPlan("milvus", ("etcd",), {})])
def test_snapshot_reads_nothing_of_a_group_without_a_check(group: GroupPlan, tmp_path: Path):
    result = _snapshot(tmp_path, group, baseline=True)

    assert result is None


@pytest.mark.parametrize(
    ("uid", "gid", "mode", "expected"),
    [
        (1000, 0, 0o600, True),
        (1000, 1000, 0o060, False),
        (1001, 1000, 0o640, True),
        (1001, 1000, 0o600, False),
        (1001, 1001, 0o604, True),
        (1001, 1001, 0o660, False),
    ],
)
@mock.patch(f"{MODULE}.Path.stat")
def test_readable_by_seaweedfs_follows_the_permission_classes(
    mock_stat: mock.MagicMock, uid: int, gid: int, mode: int, expected: bool, tmp_path: Path
):
    mock_stat.return_value = SimpleNamespace(st_uid=uid, st_gid=gid, st_mode=0o100000 | mode)

    result = _readable_by_seaweedfs(tmp_path / "seaweedfs_s3_config.json")

    assert result is expected


@mock.patch(f"{MODULE}.os.getgid", new=mock.MagicMock(return_value=1234))
@mock.patch(f"{MODULE}.os.getuid", new=mock.MagicMock(return_value=1234))
@mock.patch(f"{MODULE}.run")
def test_give_to_host_user_chowns_files_another_user_owns(mock_run: mock.MagicMock, tmp_path: Path):
    archive = tmp_path / "qdrant_data.tar"
    archive.write_text("tar")

    _give_to_host_user(tmp_path, [archive])

    assert mock_run.call_args == mock.call(
        [
            *[
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "-v",
                f"{tmp_path.as_posix()}:/backup",
                VOLUME_HELPER_IMAGE,
            ],
            *["chown", "1234:1234", "/backup/qdrant_data.tar"],
        ],
        raises=ServiceStepError,
        capture_output=True,
    )


@mock.patch(f"{MODULE}.echo")
@mock.patch(f"{MODULE}.os.getgid", new=mock.MagicMock(return_value=1234))
@mock.patch(f"{MODULE}.os.getuid", new=mock.MagicMock(return_value=1234))
@mock.patch(f"{MODULE}.run", new=mock.MagicMock(side_effect=ServiceStepError("denied")))
def test_give_to_host_user_only_warns_when_it_cant(mock_echo: mock.MagicMock, tmp_path: Path):
    archive = tmp_path / "qdrant_data.tar"
    archive.write_text("tar")

    _give_to_host_user(tmp_path, [archive])

    assert mock_echo.warning.call_args == mock.call(
        f"The backup in {tmp_path.as_posix()} is owned by root; run `sudo chown 1234:1234 {tmp_path.as_posix()}/*` "
        "to read it."
    )


@mock.patch(f"{MODULE}.run")
def test_give_to_host_user_leaves_the_host_user_s_files_alone(mock_run: mock.MagicMock, tmp_path: Path):
    archive = tmp_path / "qdrant_data.tar"
    archive.write_text("tar")

    _give_to_host_user(tmp_path, [archive])

    assert mock_run.call_count == 0


@_engine
def test_upgrade_services_upgrades_a_service_without_a_data_check(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"rabbitmq": "rabbitmq:4.3.5-management"})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plan = _plan(
        service="rabbitmq",
        current_image="rabbitmq:4.3.5-management",
        final_image=RABBITMQ_IMAGE,
        steps=(RABBITMQ_IMAGE,),
    )
    group = GroupPlan("rabbitmq", ("rabbitmq",), {"rabbitmq_data": "server_rabbitmq_data"})

    upgrade_services(
        tmp_path, UpgradePlan(services=(plan,), groups=(group,)), tmp_path / "snapshots", leave_running=True
    )

    assert world.entries("snapshot") == ["snapshot rabbitmq baseline"]
    assert _compose_image(tmp_path, "rabbitmq") == RABBITMQ_IMAGE


@_engine
def test_upgrade_services_skips_the_seaweedfs_chown_without_its_volume(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"seaweedfs": OLD_IMAGES["seaweedfs"]})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plan = _plan(
        service="seaweedfs",
        current_image=OLD_IMAGES["seaweedfs"],
        final_image=SEAWEEDFS_IMAGE,
        steps=(SEAWEEDFS_IMAGE,),
    )
    group = GroupPlan("milvus", ("seaweedfs",), {})

    upgrade_services(
        tmp_path, UpgradePlan(services=(plan,), groups=(group,)), tmp_path / "snapshots", leave_running=True
    )

    assert world.entries("docker run") == []


@mock.patch(f"{MODULE}.save_compose_file", new=mock.MagicMock(side_effect=OSError("disk full")))
@_engine
def test_upgrade_services_reports_a_failure_outside_any_group(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"rabbitmq": "rabbitmq:4.3.6-management"})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plan = _plan(
        service="rabbitmq", action=Action.REPIN, current_image="rabbitmq:4.3.6-management", final_image=RABBITMQ_IMAGE
    )

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, UpgradePlan(services=(plan,)), tmp_path / "snapshots", leave_running=True)

    assert str(exc_info.value).startswith("The upgrade of the bundled services stopped: disk full.\n")
    assert mock_remove.call_count == 0


@mock.patch(f"{MODULE}.os", new=mock.MagicMock(spec=[]))
@mock.patch(f"{MODULE}.run")
def test_give_to_host_user_does_nothing_without_posix_owners(mock_run: mock.MagicMock, tmp_path: Path):
    _give_to_host_user(tmp_path, [tmp_path / "qdrant_data.tar"])

    assert mock_run.call_count == 0


def test_resumed_services_returns_the_unfinished_groups_services_with_their_original_images():
    record = {
        "groups": {
            "qdrant": {"images": {"qdrant": OLD_IMAGES["qdrant"]}, "upgrading": ["qdrant"], "done": False},
            "falkordb": {"images": {"falkordb": OLD_IMAGES["falkordb"]}, "upgrading": ["falkordb"], "done": True},
        }
    }

    result = resumed_services(record)

    assert result == {"qdrant": OLD_IMAGES["qdrant"]}


@mock.patch(f"{MODULE}.volume_exists_or_raise")
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_added_service_volumes_finds_the_existing_volume_of_a_group_compose_doesnt_run(
    mock_exists: mock.MagicMock, tmp_path: Path
):
    _write_compose(tmp_path, {"milvus": OLD_IMAGES["milvus"]})
    mock_exists.side_effect = lambda volume: volume == "server_qdrant_data"

    result = added_service_volumes(tmp_path, {**DOCKER_COMPOSE_QDRANT, **DOCKER_COMPOSE_FALKORDB})

    assert result == {"qdrant": "server_qdrant_data"}
    assert mock_exists.call_args_list == [mock.call("server_qdrant_data"), mock.call("server_falkordb_data")]


@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=True))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_added_service_volumes_leaves_out_a_group_compose_runs_a_service_of(tmp_path: Path):
    """A legacy MinIO install gets SeaweedFS from the migration, not from an unknown volume."""
    _write_compose(tmp_path, {"minio": LEGACY_MINIO_IMAGE, "milvus": OLD_IMAGES["milvus"]})

    result = added_service_volumes(tmp_path, dict(DOCKER_COMPOSE_MILVUS))

    assert result == {}


@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(return_value=True))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_added_service_volumes_finds_the_volume_an_uninstalled_install_left_on_a_first_install(tmp_path: Path):
    result = added_service_volumes(tmp_path, dict(DOCKER_COMPOSE_QDRANT))

    assert result == {"qdrant": "server_qdrant_data"}


@mock.patch(f"{MODULE}.volume_exists_or_raise")
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_added_service_volumes_leaves_out_rabbitmq_whose_version_every_release_bundled(
    mock_exists: mock.MagicMock, tmp_path: Path
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})

    result = added_service_volumes(tmp_path, dict(DOCKER_COMPOSE_RABBITMQ))

    assert result == {}
    assert mock_exists.call_count == 0


@mock.patch(f"{MODULE}.volume_exists_or_raise")
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_added_service_volumes_ignores_a_bind_mount_and_services_that_arent_bundled(
    mock_exists: mock.MagicMock, tmp_path: Path
):
    _write_compose(tmp_path, {"milvus": OLD_IMAGES["milvus"]})
    services = {
        "qdrant": {"image": QDRANT_IMAGE, "volumes": ["./qdrant:/qdrant/storage"]},
        "postgres": {"image": "postgres", "volumes": ["postgres:/var/lib/postgresql"]},
    }

    result = added_service_volumes(tmp_path, services)

    assert result == {}
    assert mock_exists.call_count == 0


@mock.patch(f"{MODULE}.volume_exists_or_raise", new=mock.MagicMock(side_effect=DockerError("daemon down")))
@mock.patch(f"{MODULE}.resolve_compose_volume_name", new=_volume_name)
def test_added_service_volumes_refuses_when_docker_cant_tell(tmp_path: Path):
    _write_compose(tmp_path, {"milvus": OLD_IMAGES["milvus"]})

    with pytest.raises(ServiceUpgradeError) as exc_info:
        added_service_volumes(tmp_path, dict(DOCKER_COMPOSE_QDRANT))

    assert (
        str(exc_info.value) == "Unable to check the Docker volume server_qdrant_data: daemon down. Nothing was changed."
    )


@_engine
def test_upgrade_services_refuses_a_plan_whose_image_changed_since_it_was_made(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    # Another upgrade took Qdrant further while this one waited for an answer.
    _write_compose(tmp_path, {"qdrant": QDRANT_IMAGE})

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert str(exc_info.value) == (
        "The install changed since the upgrade of the bundled services was planned; run the command again. "
        "Nothing was changed."
    )
    assert mock_run.call_count == 0
    assert _compose_image(tmp_path, "qdrant") == QDRANT_IMAGE


@_engine
def test_upgrade_services_refuses_a_plan_made_before_another_upgrade_left_its_record(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    record = _unfinished_record(tmp_path, backup_done=True)
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text(json.dumps(record))

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert str(exc_info.value).startswith("The install changed since the upgrade of the bundled services was planned")
    assert mock_run.call_count == 0
    assert json.loads((tmp_path / SERVICE_UPGRADE_RECORD).read_text()) == record


@_engine
def test_upgrade_services_refuses_to_finish_an_unfinished_upgrade_without_one_of_its_groups(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": "qdrant/qdrant:latest"})
    record = _unfinished_record(tmp_path, backup_done=True)
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text(json.dumps(record))
    kept = _plan(
        action=Action.UNSUPPORTED,
        current_image="qdrant/qdrant:latest",
        final_image="qdrant/qdrant:latest",
        steps=(),
        note="Unable to tell which qdrant version qdrant/qdrant:latest is; kept.",
    )

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, UpgradePlan(services=(kept,), record=record), tmp_path, leave_running=True)

    restore = restore_instructions(tmp_path, record)
    assert str(exc_info.value) == (
        "The unfinished upgrade of qdrant can't be continued: Unable to tell which qdrant version qdrant/qdrant:latest "
        f"is; kept. Undo it, then run the command again.\n{restore}"
    )
    assert exc_info.value.restore == restore
    assert mock_run.call_count == 0
    assert (tmp_path / SERVICE_UPGRADE_RECORD).exists()


@_engine
def test_upgrade_services_refuses_when_it_cant_tell_what_runs_and_changes_nothing(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": OLD_IMAGES["qdrant"]})
    world = _World(tmp_path)
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    mock_running.side_effect = DockerError("Cannot connect to the Docker daemon")

    with pytest.raises(ServiceUpgradeError) as exc_info:
        upgrade_services(tmp_path, _qdrant_plan(), tmp_path / "snapshots", leave_running=True)

    assert str(exc_info.value) == (
        "Unable to upgrade the bundled services: Cannot connect to the Docker daemon. Nothing was changed."
    )
    assert mock_stop_server.call_count == 0
    assert not (tmp_path / SERVICE_UPGRADE_RECORD).exists()


@_engine
def test_upgrade_services_stops_what_it_started_when_a_continued_upgrade_is_refused(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(
        tmp_path, {"qdrant": QDRANT_UPGRADE_PATH[1], "falkordb": OLD_IMAGES["falkordb"]}, server={"image": "x"}
    )
    record = _unfinished_record(tmp_path, backup_done=True)
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text(json.dumps(record))
    world = _World(tmp_path, running=())
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    mock_snapshot.side_effect = ServiceCheckError("falkordb: refused")
    falkordb = _plan(service="falkordb", current_image=OLD_IMAGES["falkordb"], final_image=FALKORDB_IMAGE)
    falkordb = replace(falkordb, steps=(FALKORDB_IMAGE,))
    qdrant = _plan(current_image=QDRANT_UPGRADE_PATH[1], steps=QDRANT_UPGRADE_PATH[1:])
    falkordb_group = GroupPlan("falkordb", ("falkordb",), {"falkordb_data": "server_falkordb_data"})
    plan = UpgradePlan(services=(qdrant, falkordb), groups=(QDRANT_GROUP, falkordb_group), record=record)

    with pytest.raises(ServiceUpgradeError):
        upgrade_services(tmp_path, plan, tmp_path / "snapshots", leave_running=True)

    assert world.log[-1] == "docker compose stop -t 300 falkordb"
    assert world.entries("docker compose start") == []


@_engine
def test_upgrade_services_stops_the_services_an_earlier_run_finished_that_werent_running(
    mock_run: mock.MagicMock,
    mock_running: mock.MagicMock,
    mock_stop_server: mock.MagicMock,
    mock_remove: mock.MagicMock,
    mock_snapshot: mock.MagicMock,
    tmp_path: Path,
):
    _write_compose(tmp_path, {"qdrant": QDRANT_UPGRADE_PATH[1], "falkordb": FALKORDB_IMAGE})
    record = _unfinished_record(tmp_path, backup_done=True)
    record["groups"]["falkordb"] = {
        "images": {"falkordb": OLD_IMAGES["falkordb"]},
        "volumes": {"falkordb_data": "server_falkordb_data"},
        "upgrading": ["falkordb"],
        "running": [],
        "baseline": None,
        "backup_done": True,
        "done": True,
    }
    (tmp_path / SERVICE_UPGRADE_RECORD).write_text(json.dumps(record))
    world = _World(tmp_path, running=())
    world.wire(mock_run, mock_running, mock_stop_server, mock_remove, mock_snapshot)
    plan = replace(_qdrant_plan(QDRANT_UPGRADE_PATH[1:], QDRANT_UPGRADE_PATH[1]), record=record)

    upgrade_services(tmp_path, plan, tmp_path / "snapshots", leave_running=True)

    assert world.log[-1] == "docker compose stop -t 300 falkordb"
    assert not (tmp_path / SERVICE_UPGRADE_RECORD).exists()
