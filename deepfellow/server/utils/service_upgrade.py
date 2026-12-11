# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Upgrade of the bundled services (Qdrant, Milvus with etcd and SeaweedFS, MongoDB, FalkorDB, RabbitMQ).

An install keeps the service images it was installed with. This brings them to the images this CLI bundles,
through the intermediate versions where a direct jump isn't safe: the data is backed up first and checked after each
step. `plan_service_upgrade` decides what to do and changes nothing; `check_space` tells whether the backup fits;
`upgrade_services` does it. An upgrade that stops leaves a record, which keeps the install from starting until the
upgrade is continued or undone (`restore_instructions`).
"""

import fcntl
import json
import os
import shlex
import stat
import time
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, cast

import yaml

from deepfellow.common.defaults import (
    DOCKER_COMPOSE_CONFIG_FILENAME,
    DOCKER_COMPOSE_QDRANT,
    ETCD_UPGRADE_PATH,
    FALKORDB_UPGRADE_PATH,
    MILVUS_UPGRADE_PATH,
    MONGO_UPGRADE_PATH,
    QDRANT_UPGRADE_PATH,
    RABBITMQ_UPGRADE_PATH,
    SEAWEEDFS_UPGRADE_PATH,
    SERVER_SERVICES,
    SERVICE_BACKUPS_SUBDIRECTORY,
    SERVICE_UPGRADE_LOCK,
    SERVICE_UPGRADE_RECORD,
    VOLUME_HELPER_IMAGE,
)
from deepfellow.common.disk import format_size, free_space
from deepfellow.common.docker import (
    DockerError,
    ensure_network,
    get_docker_network,
    is_service_running_or_raise,
    load_compose_file,
    resolve_compose_volume_name,
    save_compose_file,
    service_health,
    volume_exists_or_raise,
)
from deepfellow.common.echo import echo
from deepfellow.common.files import write_private_file
from deepfellow.common.registry import ImageRef, compare_versions, image_tag, parse_image, parse_version
from deepfellow.common.system import interrupt_on_termination, run
from deepfellow.server.utils.postgres_migration import remove_service_container, stop_server_services
from deepfellow.server.utils.service_checks import (
    DataSnapshot,
    ServiceCheckError,
    compare,
    falkordb_save,
    falkordb_snapshot,
    milvus_snapshot,
    mongo_snapshot,
    qdrant_snapshot,
    set_mongo_fcv,
)

# The backup needs the size of the data and this much more, for the tar headers and what is written meanwhile.
BACKUP_SPACE_MARGIN = 0.1
_RECORD_VERSION = 1
# Seconds a service may take to stop; Docker's default 10 would kill MongoDB or Redis while they write their data.
_STOP_TIMEOUT = 300
_POLL_INTERVAL = 5.0
# Written next to compose.yaml only while a step starts its services.
_OVERRIDE_FILE = "service-upgrade.override.yaml"
_FAILED_STATES = ("exited", "dead", "restarting")
# SeaweedFS runs as this user since version 4.
_SEAWEEDFS_USER_SINCE = 4
_SEAWEEDFS_UID = 1000
_SEAWEEDFS_OWNER = "1000:1000"
_SEAWEEDFS_S3_CONFIG = "seaweedfs_s3_config.json"
# Written next to the backup: how to bring the data from before the upgrade back.
RESTORE_FILE = "RESTORE.txt"


class ServiceStepError(Exception):
    """Raised by one command of a service upgrade; `run(raises=...)` builds it from the command's stderr."""


class ServiceUpgradeError(Exception):
    """Raised when a service upgrade is refused or stops; the message says where, why and what to do next.

    Attributes:
        restore: The commands that bring the data from before the upgrade back; empty when nothing was changed.
        interrupted: Whether it stopped on Ctrl-C or a termination signal.
    """

    def __init__(self, message: str, restore: str = "", *, interrupted: bool = False) -> None:
        super().__init__(message)
        self.restore = restore
        self.interrupted = interrupted


class Action(Enum):
    """What the upgrade does with one bundled service."""

    # Older, with data: backed up, then taken through the steps of its upgrade path.
    UPGRADE = "upgrade"
    # Older, but its volume doesn't exist (never started): the bundled image is written, nothing to back up.
    DIRECT = "direct"
    # The bundled version without the bundled digest: the bundled image is written, the data isn't touched.
    REPIN = "repin"
    # Newer than the bundled version: kept, pinned to the digest it runs.
    KEEP_NEWER = "keep-newer"
    # A version or data mount the upgrade can't handle: kept as it is.
    UNSUPPORTED = "unsupported"
    # Another image than the bundled one (repository or variant): kept as it is.
    CUSTOM = "custom"


@dataclass(frozen=True)
class BundledService:
    """A bundled service, as the upgrade knows it.

    Attributes:
        name: The service in `compose.yaml`.
        group: The services upgraded together, e.g. `milvus` for etcd, SeaweedFS and Milvus.
        repository: The repository of the bundled image, as `parse_image` reads it.
        mount: Where the service keeps its data in its container.
        path: The images the upgrade goes through; the last one is the bundled image.
        oldest: The oldest version the path can start from.
        timeout: Seconds the service may take to start and to load its data after a step.
    """

    name: str
    group: str
    repository: str
    mount: str
    path: tuple[str, ...]
    oldest: tuple[int, ...]
    timeout: int


# In the order they are upgraded; each group is stopped, backed up and started together.
BUNDLED_SERVICES: dict[str, BundledService] = {
    service.name: service
    for service in (
        # The 1.16 step migrates the storage format at its first start.
        BundledService("qdrant", "qdrant", "qdrant/qdrant", "/qdrant/storage", QDRANT_UPGRADE_PATH, (1, 15), 3600),
        BundledService("etcd", "milvus", "quay.io/coreos/etcd", "/etcd", ETCD_UPGRADE_PATH, (3, 5), 600),
        BundledService("seaweedfs", "milvus", "chrislusf/seaweedfs", "/data", SEAWEEDFS_UPGRADE_PATH, (3, 97), 1800),
        BundledService("milvus", "milvus", "milvusdb/milvus", "/var/lib/milvus", MILVUS_UPGRADE_PATH, (2, 6), 1800),
        BundledService("mongo", "mongo", "mongo", "/data/db", MONGO_UPGRADE_PATH, (8, 2), 1800),
        # Loading the RDB is what takes long.
        BundledService(
            "falkordb", "falkordb", "falkordb/falkordb", "/var/lib/falkordb/data", FALKORDB_UPGRADE_PATH, (4, 12), 1800
        ),
        BundledService("rabbitmq", "rabbitmq", "rabbitmq", "/var/lib/rabbitmq", RABBITMQ_UPGRADE_PATH, (4, 3), 600),
    )
}
# Installs up to 0.33 store Milvus' objects in MinIO; it isn't upgraded, but it is stopped and backed up with Milvus.
LEGACY_MINIO = "minio"
LEGACY_MINIO_MOUNT = "/minio_data"
LEGACY_MINIO_TIMEOUT = 600
# Groups every release ran on the version this CLI bundles, so their data's version is known without their image.
_SAME_VERSION_IN_EVERY_RELEASE = ("rabbitmq",)
# The services of each group, in the order they are written in messages.
GROUPS: dict[str, tuple[str, ...]] = {
    "qdrant": ("qdrant",),
    "milvus": ("etcd", "seaweedfs", LEGACY_MINIO, "milvus"),
    "mongo": ("mongo",),
    "falkordb": ("falkordb",),
    "rabbitmq": ("rabbitmq",),
}


@dataclass(frozen=True)
class ServicePlan:
    """What the upgrade does with one bundled service.

    Attributes:
        service: The service in `compose.yaml`.
        action: What is done with it.
        current_image: The image in `compose.yaml` now.
        final_image: The image it ends with; the current one when it is kept as it is.
        steps: The images it goes through, the last one being `final_image`; only for `UPGRADE`.
        original_image: The image before the upgrade; differs from `current_image` when an unfinished upgrade continues.
        note: Why it is kept, for the warning.
    """

    service: str
    action: Action
    current_image: str
    final_image: str
    steps: tuple[str, ...] = ()
    original_image: str = ""
    note: str = ""

    @property
    def changes(self) -> bool:
        """Whether its image in `compose.yaml` changes."""
        return self.action in (Action.UPGRADE, Action.DIRECT, Action.REPIN) or self.final_image != self.current_image


@dataclass(frozen=True)
class GroupPlan:
    """A group of services upgraded together: stopped, backed up and started as one.

    Attributes:
        name: The group, e.g. `milvus`.
        services: Every service of the group in `compose.yaml`, including those that don't change.
        volumes: The group's Docker volumes by volume key, e.g. `{"qdrant_data": "server_qdrant_data"}`.
    """

    name: str
    services: tuple[str, ...]
    volumes: dict[str, str]


@dataclass(frozen=True)
class UpgradePlan:
    """What a bundled service upgrade does, as `plan_service_upgrade` decided it.

    Attributes:
        services: The services that change or are kept with a warning, in upgrade order.
        groups: The groups with a service to upgrade, in upgrade order.
        warnings: What the user should know about the services that are kept, or look broken.
        record: The record of an unfinished upgrade this one continues, `None` when there is none.
    """

    services: tuple[ServicePlan, ...] = ()
    groups: tuple[GroupPlan, ...] = ()
    warnings: tuple[str, ...] = ()
    record: dict[str, Any] | None = None

    @property
    def changes(self) -> bool:
        """Whether running it changes anything; always when it continues an unfinished upgrade."""
        return self.record is not None or any(plan.changes for plan in self.services)

    @property
    def upgrades(self) -> tuple[ServicePlan, ...]:
        """The services taken through their upgrade path."""
        return tuple(plan for plan in self.services if plan.action is Action.UPGRADE)

    @property
    def needs_backup(self) -> bool:
        """Whether a group still has to be backed up."""
        return any(not self.backup_done(group.name) for group in self.groups)

    @property
    def server_was_running(self) -> bool:
        """Whether DeepFellow Server ran before the unfinished upgrade this one continues stopped it."""
        return "server" in ((self.record or {}).get("server_running") or [])

    def backup_done(self, group: str) -> bool:
        """Whether the unfinished upgrade this one continues already backed up `group`."""
        return bool(((self.record or {}).get("groups") or {}).get(group, {}).get("backup_done"))

    def describe(self) -> list[str]:
        """Return one line per service that changes, e.g. `qdrant: v1.15 -> v1.19.2 (through v1.16.3, ...)`."""
        lines = []
        for plan in self.services:
            original = _tag_text(plan.original_image or plan.current_image)
            final = _tag_text(plan.final_image)
            if plan.action is Action.UPGRADE:
                through = ", ".join(_tag_text(step) for step in plan.steps[:-1])
                lines.append(f"{plan.service}: {original} -> {final}" + (f" (through {through})" if through else ""))
            elif plan.action is Action.DIRECT:
                lines.append(f"{plan.service}: {original} -> {final} (it holds no data yet)")
            elif plan.action is Action.REPIN:
                lines.append(f"{plan.service}: {final}, re-pinned by digest (no data change)")
            elif plan.changes:
                lines.append(f"{plan.service}: {original}, pinned to the digest it runs")
        return lines


def describe_upgrade(plan: UpgradePlan, header: str, backup_root: Path) -> str:
    """Return what an upgrade of the bundled services changes, and what it means for the install, to print first.

    Args:
        plan: The upgrade plan.
        header: The first line, saying when the services are upgraded.
        backup_root: The snapshot directory, under whose `service-backups` the backup goes.

    Returns:
        The lines, joined.
    """
    lines = [header, *(f"  {line}" for line in plan.describe())]
    if plan.record is not None:
        lines.append("  An earlier upgrade of them is unfinished; it continues where it stopped.")
    if plan.needs_backup:
        backups = (backup_root / SERVICE_BACKUPS_SUBDIRECTORY).as_posix()
        lines.append(f"  Their data is backed up first, into {backups} (kept), and checked after each step.")
    if plan.groups:
        lines.append("  DeepFellow Server is stopped while they are upgraded.")
    return "\n".join(lines)


@dataclass(frozen=True)
class BackupSpace:
    """The disk space a service upgrade's backup needs.

    Attributes:
        size: The size of the volumes to back up, in bytes.
        free: The free space where the backup goes, in bytes.
    """

    size: int
    free: int


def plan_service_upgrade(directory: Path, services: Collection[str], *, include_mongo: bool) -> UpgradePlan:
    """Decide what upgrading the bundled services of an install does. Changes nothing.

    A service that isn't in `compose.yaml` (external, or not used) is left out. The services of an unfinished
    upgrade are always included, as the install can't start before it is finished.

    Args:
        directory: The install directory, where `compose.yaml` is.
        services: The bundled services to consider, e.g. `BUNDLED_SERVICES`.
        include_mongo: Whether to consider MongoDB; not when its data is moving to PostgreSQL.

    Returns:
        The plan.

    Raises:
        ServiceUpgradeError: When a service's Docker volume can't be told, which must never be read as "no data".
    """
    compose = load_compose_file(directory / DOCKER_COMPOSE_CONFIG_FILENAME)
    compose_services = compose.get("services") or {}
    compose_volumes = compose.get("volumes") or {}
    record = unfinished_upgrade(directory)
    resumed = resumed_services(record)
    plans: dict[str, ServicePlan] = {}
    warnings = []
    for name, bundled in BUNDLED_SERVICES.items():
        wanted = name in services and (name != "mongo" or include_mongo)
        if not (wanted or name in resumed) or name not in compose_services:
            continue
        image = str(compose_services[name].get("image") or "")
        plan = _plan_service(directory, bundled, image, compose_services[name], compose_volumes, resumed.get(name))
        if plan is not None:
            plans[name] = plan
        elif service_health(directory, name) == "unhealthy":
            warnings.append(
                f"{name} runs the bundled image but isn't healthy. If it was started directly on the data of an older "
                "version, restore that data from a backup or upgrade it by hand (see the DeepFellow docs on bundled "
                "service upgrades)."
            )
    _keep_milvus_group_with_milvus(plans)

    groups = []
    for group, members in GROUPS.items():
        if any(plans.get(name) and plans[name].action is Action.UPGRADE for name in members):
            group_plan = _group_plan(directory, group, compose_services, compose_volumes)
            if group_plan is None:
                for name in members:
                    if name in plans and plans[name].action is Action.UPGRADE:
                        plans[name] = _kept(plans[name], Action.UNSUPPORTED, _bind_mount_note(name, group))
            else:
                groups.append(group_plan)

    warnings = [plan.note for plan in plans.values() if plan.note] + warnings
    return UpgradePlan(services=tuple(plans.values()), groups=tuple(groups), warnings=tuple(warnings), record=record)


def check_space(
    plan: UpgradePlan, backup_root: Path, extra_bytes: int = 0, *, snapshot_dir_option: bool = True
) -> BackupSpace | None:
    """Check that the backup of the services to upgrade fits, and that their data has room to be migrated.

    The volumes are measured with `du` in a throwaway container. The backup directory needs their size and a
    margin, plus `extra_bytes`; the filesystem of Docker's volumes needs room for the largest of them, which a
    migration or compaction may rewrite. When a size can't be found out, this is said and nothing is refused.

    Args:
        plan: The upgrade plan.
        backup_root: Where the backups go; those of an unfinished upgrade go where its record says.
        extra_bytes: Also needed in the backup directory, e.g. a MongoDB snapshot taken right after on the same disk.
        snapshot_dir_option: Whether the command takes `--snapshot-dir`, which the error then suggests.

    Returns:
        The space the backup needs and the free space, or `None` when nothing is backed up or it can't be measured.

    Raises:
        ServiceUpgradeError: When there isn't enough free space.
    """
    # Every group still to upgrade needs room for its migration, also one an unfinished upgrade already backed up.
    volumes = list(dict.fromkeys(volume for group in plan.groups for volume in group.volumes.values()))
    if not volumes:
        return None
    sizes = {volume: _volume_size(volume) for volume in volumes}
    if any(size is None for size in sizes.values()):
        unknown = ", ".join(volume for volume, size in sizes.items() if size is None)
        echo.warning(f"Unable to measure the Docker volumes {unknown}; make sure the backup fits.")
        return None
    measured = {volume: size for volume, size in sizes.items() if size is not None}
    to_back_up = [
        volume for group in plan.groups if not plan.backup_done(group.name) for volume in group.volumes.values()
    ]
    space = _check_backup_space(plan, backup_root, measured, to_back_up, extra_bytes, snapshot_dir_option)
    largest = max(measured, key=lambda volume: measured[volume])
    docker_free = _volume_free_space(largest)
    if docker_free is None:
        echo.warning("Unable to measure the free space of Docker's volumes; make sure the upgrade has room.")
    elif docker_free < measured[largest]:
        raise ServiceUpgradeError(
            f"Not enough free disk space for Docker's volumes: upgrading {largest} may rewrite its "
            f"{format_size(measured[largest])}, and {format_size(docker_free)} is free. Free some space or pass "
            "--skip-service-upgrade. Nothing was changed."
        )
    return space


def _check_backup_space(
    plan: UpgradePlan,
    backup_root: Path,
    measured: dict[str, int],
    volumes: list[str],
    extra_bytes: int,
    snapshot_dir_option: bool,
) -> BackupSpace | None:
    """Check that the backup of `volumes` fits where it goes; `None` when nothing is backed up.

    An unfinished upgrade backs up into the directory its record names, which may be on another disk than
    `backup_root`.

    Raises:
        ServiceUpgradeError: When there isn't enough free space.
    """
    if not volumes:
        return None
    recorded = (plan.record or {}).get("backup_directory")
    directory = Path(str(recorded)) if recorded else backup_root
    size = sum(measured[volume] for volume in volumes)
    free = free_space(directory)
    missing = int(size * (1 + BACKUP_SPACE_MARGIN)) + extra_bytes - free
    if missing > 0:
        # An unfinished upgrade can't be skipped, nor its backup moved.
        options = "" if recorded else ", or pass --skip-service-upgrade"
        if snapshot_dir_option and not recorded:
            options = " or choose another --snapshot-dir" + options
        raise ServiceUpgradeError(
            f"Not enough free disk space in {directory.as_posix()} for the backup of the bundled services: "
            f"{format_size(missing)} missing. Free some space{options}. Nothing was changed."
        )
    return BackupSpace(size=size, free=free)


def unfinished_upgrade(directory: Path) -> dict[str, Any] | None:
    """Return the record of an unfinished service upgrade of the install, `None` when there is none.

    An unreadable record still counts, with no groups: the install isn't known to be startable.
    """
    path = directory / SERVICE_UPGRADE_RECORD
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        echo.debug(f"Unable to read {path.as_posix()}: {exc}")
        return {"groups": {}}
    return record if isinstance(record, dict) else {"groups": {}}


def unfinished_upgrade_notice(directory: Path) -> str | None:
    """Return why the install can't start while a service upgrade is unfinished, `None` when none is.

    Points at the backup's restore file when there is one; otherwise the restore commands are part of the text.
    """
    record = unfinished_upgrade(directory)
    if record is None:
        return None
    backup = record.get("backup_directory")
    restore_file = Path(str(backup)) / RESTORE_FILE if backup else None
    if restore_file is not None and restore_file.is_file():
        undo = f"or undo it as {restore_file.as_posix()} says."
    else:
        undo = f"or undo it.\n{restore_instructions(directory, record)}"
    return (
        f"The upgrade of the bundled services is unfinished ({(directory / SERVICE_UPGRADE_RECORD).as_posix()}), so "
        "DeepFellow Server can't start: its services may be half-upgraded. Continue the upgrade with "
        f"`deepfellow server update` (or the reinstall), {undo}"
    )


def added_service_volumes(directory: Path, services: dict[str, Any]) -> dict[str, str]:
    """Return the existing Docker volumes that bundled services being added to an install would start on, by service.

    A group none of whose services is in `compose.yaml` is being added, e.g. Qdrant again after a switch to Milvus,
    or every group on a first install into the directory of an uninstalled one (`server uninstall` keeps the
    volumes). Its volumes may still hold data from an older version, which can't be told without its image, so the
    bundled image must not be started on them. RabbitMQ is left out: every release ran the version it bundles.

    Args:
        directory: The install directory, where `compose.yaml` is.
        services: The compose definitions of the services the install is going to run.

    Returns:
        The existing volumes of the bundled services being added, by service.

    Raises:
        ServiceUpgradeError: When a volume's name can't be told, or whether it exists.
    """
    compose_services = _compose_services(directory)
    found = {}
    for group, members in GROUPS.items():
        if group in _SAME_VERSION_IN_EVERY_RELEASE or any(name in compose_services for name in members):
            continue
        for name in members:
            if name not in services or name not in BUNDLED_SERVICES:
                continue
            key = _named_volume_source(services[name], BUNDLED_SERVICES[name].mount)
            if key is None:
                continue
            volume = _volume_name(directory, key, {}, name)
            if _volume_exists(volume):
                found[name] = volume
    return found


def upgrade_services(directory: Path, plan: UpgradePlan, backup_root: Path, *, leave_running: bool) -> bool:
    """Upgrade the bundled services as planned: back them up, take them through their steps and check their data.

    The images are pulled first, while everything still runs; when that fails, nothing is changed. DeepFellow Server
    and Nightshift are stopped before the data is read, and are left stopped: the caller starts them again. Each group
    of services is stopped, backed up as a whole and started on each step's image in turn, and its data must be the
    same after each step. An upgrade that stops leaves a record in the install directory, which the next run continues
    from and which keeps the install from starting meanwhile.

    Args:
        directory: The install directory, where `compose.yaml` is.
        plan: What to do, from `plan_service_upgrade`.
        backup_root: The snapshot directory; the backup goes into a new directory under its `service-backups`.
        leave_running: Whether the services that were running are left running; otherwise every upgraded service is
            stopped (a reinstall starts nothing).

    Returns:
        Whether anything changed; `False` when there was nothing to do or the images couldn't be pulled.

    Raises:
        ServiceUpgradeError: When the upgrade is refused (nothing was changed) or stops (with the restore commands).
    """
    if not plan.changes:
        return False
    with _upgrade_lock(directory), interrupt_on_termination():
        _refuse_stale_plan(directory, plan)
        _refuse_unplanned_resumed_groups(directory, plan)
        return _ServiceUpgrade(directory, plan, backup_root, leave_running=leave_running).run()


def _refuse_stale_plan(directory: Path, plan: UpgradePlan) -> None:
    """Refuse a plan the install no longer matches, e.g. as another upgrade ran while this one waited for an answer.

    Its steps would start an image older than the one the data was migrated to, and its record would replace the
    other upgrade's, which knows the original images and the only backup from before it.

    Raises:
        ServiceUpgradeError: When the record or the image of a planned service changed since the plan was made.
    """
    compose_services = _compose_services(directory)
    images_changed = any(
        str((compose_services.get(service.service) or {}).get("image") or "") != service.current_image
        for service in plan.services
    )
    if images_changed or unfinished_upgrade(directory) != plan.record:
        raise ServiceUpgradeError(
            "The install changed since the upgrade of the bundled services was planned; run the command again. "
            "Nothing was changed."
        )


def _refuse_unplanned_resumed_groups(directory: Path, plan: UpgradePlan) -> None:
    """Refuse to continue an unfinished upgrade without a group it hasn't finished, e.g. one now of unknown version.

    Finishing without it would remove the record, and with it what keeps the half-upgraded group from starting.

    Raises:
        ServiceUpgradeError: When a group the record hasn't finished isn't upgraded by this plan; with how to undo it.
    """
    record = plan.record or {}
    planned = {group.name for group in plan.groups}
    left = [
        name for name, group in (record.get("groups") or {}).items() if not group.get("done") and name not in planned
    ]
    if not left:
        return
    notes = [service.note for service in plan.services if service.note and service.service in resumed_services(record)]
    restore = restore_instructions(directory, record)
    raise ServiceUpgradeError(
        f"The unfinished upgrade of {', '.join(left)} can't be continued"
        + (f": {' '.join(notes)}" if notes else ", as its services aren't in compose.yaml any more.")
        + f" Undo it, then run the command again.\n{restore}",
        restore,
    )


def restore_instructions(directory: Path, record: dict[str, Any]) -> str:
    """Return the commands that bring back the services, and their data, from before an unfinished upgrade.

    Args:
        directory: The install directory, where `compose.yaml` is.
        record: The upgrade's record, see `unfinished_upgrade`.

    Returns:
        The commands, one per line, with what to change in `compose.yaml`.
    """
    groups = [group for group in (record.get("groups") or {}).values() if group.get("backup_done")]
    backup = shlex.quote(str(record.get("backup_directory") or ""))
    lines = ["To go back to the versions from before the upgrade:", f"  cd {shlex.quote(directory.as_posix())}"]
    for group in groups:
        lines.append(f"  docker compose rm -s -f {' '.join(group.get('images') or {})}")
        for key, volume in (group.get("volumes") or {}).items():
            extract = f"find /data -mindepth 1 -delete && tar --numeric-owner -xf /backup/{key}.tar -C /data"
            lines.append(
                f"  docker run --rm -v {volume}:/data -v {backup}:/backup:ro {VOLUME_HELPER_IMAGE} "
                f"sh -c {shlex.quote(extract)}"
            )
    if groups:
        lines.append(f"  then set these images back in {DOCKER_COMPOSE_CONFIG_FILENAME}:")
        lines += [
            f"    services.{service}.image: {image}"
            for group in groups
            for service, image in (group.get("images") or {}).items()
        ]
    lines += [f"  rm {SERVICE_UPGRADE_RECORD}", "  deepfellow server start"]
    return "\n".join(lines)


def resumed_services(record: dict[str, Any] | None) -> dict[str, str]:
    """Return the services an unfinished upgrade was taking through their path, with their original images."""
    resumed = {}
    for group in ((record or {}).get("groups") or {}).values():
        if not group.get("done"):
            for service in group.get("upgrading") or []:
                resumed[service] = (group.get("images") or {}).get(service, "")
    return resumed


def _plan_service(
    directory: Path,
    bundled: BundledService,
    image: str,
    service: dict[str, Any],
    compose_volumes: dict[str, Any],
    resumed_from: str | None,
) -> ServicePlan | None:
    """Decide what to do with one bundled service in `compose.yaml`; `None` when it is up to date."""
    current = parse_image(image)
    target = parse_image(bundled.path[-1])
    name = bundled.name
    plan = ServicePlan(name, Action.UPGRADE, image, bundled.path[-1], original_image=resumed_from or image)
    if current.repository != target.repository or current.suffix != target.suffix:
        return _kept(plan, Action.CUSTOM, f"compose.yaml runs {image} for {name}, not {target.repository}; kept.")
    if image == plan.final_image and resumed_from is None:
        return None
    volume_key = _data_volume_key(service, bundled.mount, compose_volumes)
    if volume_key is None:
        return _kept(plan, Action.UNSUPPORTED, _bind_mount_note(name, None))

    version = current.version
    if name == "mongo" and version is not None and len(version) < len(target.version or ()):
        # A floating `mongo:8` (0.2.0) runs whatever was pulled; its image tells which.
        version = _installed_mongo_version(directory, image)
    if version is None:
        return _kept(plan, Action.UNSUPPORTED, f"Unable to tell which {name} version {image} is; kept.")
    if resumed_from is not None:
        # The image in compose.yaml is the step it stopped at, which is taken again.
        return replace(
            plan, steps=tuple(step for step in bundled.path if compare_versions(_version_of(step), version) != -1)
        )
    return _plan_by_version(directory, bundled, plan, current, version, volume_key, compose_volumes)


def _plan_by_version(
    directory: Path,
    bundled: BundledService,
    plan: ServicePlan,
    current: ImageRef,
    version: tuple[int, ...],
    volume_key: str,
    compose_volumes: dict[str, Any],
) -> ServicePlan | None:
    """Decide what to do with a bundled service from the version it runs; `None` when it is up to date."""
    target = parse_image(plan.final_image)
    order = compare_versions(version, target.version or ())
    if order is None:
        note = f"Unable to tell whether {plan.current_image} is older than {plan.final_image}; {plan.service} is kept."
        return _kept(plan, Action.UNSUPPORTED, note)
    if order == 0:
        return replace(plan, action=Action.REPIN) if current.digest != target.digest else None
    if order > 0:
        return _keep_newer(directory, plan, current, version)
    # Without data, also a version the path can't start from gets the bundled image.
    if not _volume_exists(_volume_name(directory, volume_key, compose_volumes, plan.service)):
        return replace(plan, action=Action.DIRECT)
    if compare_versions(version, bundled.oldest) == -1:
        oldest = ".".join(str(part) for part in bundled.oldest)
        note = (
            f"{plan.service} runs {plan.current_image}, older than {oldest}, which the upgrade can't start from; "
            "upgrade it by hand."
        )
        return _kept(plan, Action.UNSUPPORTED, note)
    return replace(
        plan, steps=tuple(step for step in bundled.path if compare_versions(_version_of(step), version) == 1)
    )


def _kept(plan: ServicePlan, action: Action, note: str) -> ServicePlan:
    """Return `plan` turned into one that keeps the service's image, with the warning `note`."""
    return replace(plan, action=action, final_image=plan.current_image, steps=(), note=note)


def _bind_mount_note(service: str, group: str | None) -> str:
    """Return the warning for a service whose data (or whose group's data) isn't in a named Docker volume."""
    whose = f"the data of the {group} group" if group else f"{service}'s data"
    return f"{whose.capitalize()} isn't in a named Docker volume, which the upgrade can't back up; {service} is kept."


def _keep_milvus_group_with_milvus(plans: dict[str, ServicePlan]) -> None:
    """Keep etcd and SeaweedFS as they are when Milvus itself isn't upgraded: they aren't changed under it."""
    milvus = plans.get("milvus")
    if milvus is None or milvus.action not in (Action.UNSUPPORTED, Action.CUSTOM):
        return
    for name in ("etcd", "seaweedfs"):
        if name in plans and plans[name].action in (Action.UPGRADE, Action.DIRECT, Action.REPIN):
            plans[name] = _kept(plans[name], Action.UNSUPPORTED, f"{name} is kept, as milvus isn't upgraded.")


def _keep_newer(directory: Path, plan: ServicePlan, current: ImageRef, version: tuple[int, ...]) -> ServicePlan:
    """Return the plan of a service newer than the bundled one: kept, pinned to the digest it runs."""
    text = ".".join(str(part) for part in version)
    bundled = _tag_text(plan.final_image)
    kept = _kept(plan, Action.KEEP_NEWER, f"{plan.service} {text} is newer than the bundled {bundled} and is kept")
    if current.digest is not None:
        return replace(kept, note=f"{kept.note}.")
    details = _image_details(directory, plan.service, plan.current_image)
    digest = _repo_digest(details, current.repository)
    if digest is None:
        return replace(kept, note=f"{kept.note}; its image has no digest to pin it to.")
    # A floating tag (`mongo:8`) is pinned with the version it runs, so the line says what it is.
    tag = text if current.version != version else current.tag
    name = plan.current_image.removesuffix(f":{current.tag}") if current.tag else plan.current_image
    pinned = f"{name}:{tag}@{digest}" if tag else f"{name}@{digest}"
    return replace(kept, final_image=pinned, note=f"{kept.note}, pinned to the image it runs.")


def _group_plan(
    directory: Path, group: str, compose_services: dict[str, Any], compose_volumes: dict[str, Any]
) -> GroupPlan | None:
    """Return the services and volumes of a group to upgrade; `None` when one keeps its data outside a volume.

    Raises:
        ServiceUpgradeError: When a volume's name can't be told, or whether it exists.
    """
    services = tuple(name for name in GROUPS[group] if name in compose_services)
    volumes = {}
    for name in services:
        mount = LEGACY_MINIO_MOUNT if name == LEGACY_MINIO else BUNDLED_SERVICES[name].mount
        key = _data_volume_key(compose_services[name], mount, compose_volumes)
        if key is None:
            return None
        volume = _volume_name(directory, key, compose_volumes, name)
        # A volume that doesn't exist holds nothing to back up; `docker run -v` would create it.
        if _volume_exists(volume):
            volumes[key] = volume
    return GroupPlan(name=group, services=services, volumes=volumes)


def _data_volume_key(service: dict[str, Any], mount: str, compose_volumes: dict[str, Any]) -> str | None:
    """Return the key of the named volume mounted at `mount`, `None` for a bind mount or no mount."""
    for entry in service.get("volumes") or []:
        if isinstance(entry, dict):
            source, target, kind = entry.get("source"), entry.get("target"), entry.get("type", "volume")
        else:
            parts = str(entry).split(":")
            source, target, kind = (parts[0], parts[1], "volume") if len(parts) > 1 else (None, parts[0], "volume")
        if str(target).rstrip("/") != mount:
            continue
        if kind != "volume" or not source or source not in compose_volumes:
            return None
        return str(source)
    return None


def _named_volume_source(service: dict[str, Any], mount: str) -> str | None:
    """Return the named volume a compose definition mounts at `mount`; to Compose, a source that is a path isn't one."""
    named = {
        entry.split(":")[0]: None
        for entry in service.get("volumes") or []
        if isinstance(entry, str) and not entry.startswith(("/", ".", "~", "$"))
    }
    return _data_volume_key(service, mount, named)


def _volume_name(directory: Path, key: str, compose_volumes: dict[str, Any], service: str) -> str:
    """Return the Docker volume a compose volume key stands for.

    Raises:
        ServiceUpgradeError: When Compose can't tell it.
    """
    declared = compose_volumes.get(key)
    if isinstance(declared, dict) and declared.get("name"):
        return str(declared["name"])
    name = resolve_compose_volume_name(directory, key)
    if name is None:
        raise ServiceUpgradeError(
            f"Unable to find out the Docker volume of {service} ({key}) with `docker compose config` in "
            f"{directory.as_posix()}. Nothing was changed."
        )
    return name


def _volume_exists(volume: str) -> bool:
    """Return whether a Docker volume exists.

    Raises:
        ServiceUpgradeError: When Docker can't tell.
    """
    try:
        return volume_exists_or_raise(volume)
    except DockerError as exc:
        raise ServiceUpgradeError(f"Unable to check the Docker volume {volume}: {exc}. Nothing was changed.") from exc


def _installed_mongo_version(directory: Path, image: str) -> tuple[int, ...] | None:
    """Return the version of the MongoDB image the install runs (`MONGO_VERSION` in its environment)."""
    details = _image_details(directory, "mongo", image)
    env = ((details or {}).get("Config") or {}).get("Env") or []
    for entry in env:
        key, _, value = str(entry).partition("=")
        if key == "MONGO_VERSION":
            return parse_version(value)
    return None


def _image_details(directory: Path, service: str, image: str) -> dict[str, Any] | None:
    """Return `docker image inspect` of the image a service's container runs, else of `image`; `None` if neither."""
    candidates = []
    try:
        containers = run(
            ["docker", "compose", "ps", "-a", "-q", service],
            cwd=directory,
            raises=ServiceStepError,
            capture_output=True,
        )
        for container in (containers or "").split()[:1]:
            image_id = run(
                ["docker", "inspect", "--format", "{{.Image}}", container],
                raises=ServiceStepError,
                capture_output=True,
            )
            candidates.append((image_id or "").strip())
    except ServiceStepError as exc:
        echo.debug(f"Unable to find the container of {service}: {exc}")
    candidates.append(image)
    for candidate in filter(None, candidates):
        try:
            output = run(["docker", "image", "inspect", candidate], raises=ServiceStepError, capture_output=True)
            details = json.loads(output or "[]")
        except (ServiceStepError, ValueError) as exc:
            echo.debug(f"Unable to inspect the image {candidate}: {exc}")
            continue
        if isinstance(details, list) and details and isinstance(details[0], dict):
            return details[0]
    return None


def _repo_digest(details: dict[str, Any] | None, repository: str) -> str | None:
    """Return the registry digest of an inspected image in `repository`, `None` when it has none."""
    for entry in (details or {}).get("RepoDigests") or []:
        ref = parse_image(str(entry))
        if ref.repository == repository and ref.digest:
            return ref.digest
    return None


def _volume_size(volume: str) -> int | None:
    """Return the size of a Docker volume's content in bytes, `None` when it can't be measured."""
    output = _helper_output(volume, ["du", "-sk", "/data"])
    try:
        return int((output or "").split()[0]) * 1024
    except (IndexError, ValueError):
        return None


def _volume_free_space(volume: str) -> int | None:
    """Return the free space of the filesystem a Docker volume is on, in bytes; `None` when it can't be measured."""
    output = _helper_output(volume, ["df", "-Pk", "/data"])
    try:
        return int((output or "").splitlines()[1].split()[3]) * 1024
    except (IndexError, ValueError):
        return None


def _helper_output(volume: str, command: list[str]) -> str | None:
    """Run a read-only command on a Docker volume in the helper container; `None` when it fails."""
    try:
        return run(
            ["docker", "run", "--rm", "--network", "none", "-v", f"{volume}:/data:ro", VOLUME_HELPER_IMAGE, *command],
            raises=ServiceStepError,
            capture_output=True,
        )
    except ServiceStepError as exc:
        echo.debug(f"Unable to run {shlex.join(command)} on the Docker volume {volume}: {exc}")
        return None


def _version_of(image: str) -> tuple[int, ...]:
    """Return the version of one of the bundled images, which all have one."""
    return parse_image(image).version or ()


def _tag_text(image: str) -> str:
    """Return an image's tag for messages, or the image itself when it has none."""
    return image_tag(image) or image


@contextmanager
def _upgrade_lock(directory: Path) -> Iterator[None]:
    """Hold the install's service upgrade lock while the block runs, so two upgrades can't run at once.

    Raises:
        ServiceUpgradeError: When another upgrade holds it, or it can't be taken.
    """
    try:
        lock = (directory / SERVICE_UPGRADE_LOCK).open("a")
    except OSError as exc:
        raise ServiceUpgradeError(f"Unable to lock the service upgrade: {exc}. Nothing was changed.") from exc
    with lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ServiceUpgradeError(
                "Another upgrade of the bundled services of this install is running. Nothing was changed."
            ) from exc
        yield


class _ServiceUpgrade:
    """One run of `upgrade_services`, with what it has to know to finish or to take back what it did."""

    def __init__(self, directory: Path, plan: UpgradePlan, backup_root: Path, *, leave_running: bool) -> None:
        self.directory = directory
        self.leave_running = leave_running
        self.plans = {service.service: service for service in plan.services}
        self.groups = list(plan.groups)
        self.resumed = plan.record is not None
        self.record: dict[str, Any] = plan.record or {
            "version": _RECORD_VERSION,
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "groups": {},
        }
        self.record.setdefault("groups", {})
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        default_backup = (
            backup_root.expanduser().absolute() / SERVICE_BACKUPS_SUBDIRECTORY / f"{directory.name}-{timestamp}"
        )
        self.backup_dir = Path(self.record.get("backup_directory") or default_backup)
        self.baselines: dict[str, DataSnapshot | None] = {}
        self.was_running: set[str] = set()
        self.started: list[str] = []
        self.server_running: list[str] = []
        self.group: GroupPlan | None = None
        self.image: str | None = None

    def run(self) -> bool:
        """Run the upgrade; see `upgrade_services`."""
        try:
            if not self._pull_images():
                return False
        except KeyboardInterrupt as exc:
            raise self._refusal(exc) from exc
        if self.groups:
            try:
                self._prepare()
            except (Exception, KeyboardInterrupt) as exc:  # whatever it is, what ran is taken back
                self._take_back_preparation()
                raise self._refusal(exc) from exc
        try:
            if self.groups:
                self._write_record()
            for group in self.groups:
                self._upgrade_group(group)
            self.group = self.image = None
            self._write_final_images()
            (self.directory / SERVICE_UPGRADE_RECORD).unlink(missing_ok=True)
        except (Exception, KeyboardInterrupt) as exc:  # whatever it is, how to go back is told
            raise self._failure(exc) from exc
        self._leave_services()
        self._report()
        return True

    def _pull_images(self) -> bool:
        """Pull the images the upgrade needs that aren't here yet; whether they all are, once done.

        Raises:
            ServiceUpgradeError: When an unfinished upgrade can't continue without them.
        """
        images = [step for plan in self.plans.values() if plan.action is Action.UPGRADE for step in plan.steps]
        images += [
            plan.final_image for plan in self.plans.values() if plan.changes and plan.action is not Action.UPGRADE
        ]
        if self.groups:
            images.append(VOLUME_HELPER_IMAGE)
        for image in dict.fromkeys(images):
            if image_present(image):
                continue
            echo.info(f"Pulling {image}...")
            try:
                run(["docker", "pull", image], raises=ServiceStepError, capture_output=True)
            except ServiceStepError as exc:
                if self.resumed:
                    raise self._refusal(exc) from exc
                echo.warning(
                    f"Unable to pull {image}: {str(exc).strip()}. The bundled services keep their versions; "
                    "`deepfellow server update` offers their upgrade again."
                )
                return False
        return True

    def _prepare(self) -> None:
        """Make sure the groups to upgrade are healthy, stop DeepFellow Server, and read their data.

        Groups an unfinished upgrade already read are left as they are: their containers may be half-upgraded.
        """
        ensure_network(get_docker_network(self.directory))
        recorded = self.record["groups"]
        new_groups = [group for group in self.groups if group.name not in recorded]
        for group in new_groups:
            self.was_running.update(
                service for service in group.services if is_service_running_or_raise(service, self.directory)
            )
            stopped = [service for service in group.services if service not in self.was_running]
            if stopped:
                echo.info(f"Starting {', '.join(stopped)} to read their data...")
                self.started += stopped
                _compose(self.directory, "up", "-d", "--no-deps", *stopped)
            _wait_until_healthy(self.directory, group.services, _group_timeout(group), refuse_unhealthy=True)

        compose_services = _compose_services(self.directory)
        self.server_running = [
            service
            for service in SERVER_SERVICES
            if service in compose_services and is_service_running_or_raise(service, self.directory)
        ]
        echo.info("Stopping DeepFellow Server, so nothing writes to the services while they are upgraded...")
        stop_server_services(self.directory)

        for group in new_groups:
            echo.info(f"Reading the data of {group.name}...")
            self.baselines[group.name] = _snapshot(self.directory, group, baseline=True)
            if group.name == "mongo":
                self._replan_mongo(group)
        for group in self.groups:
            if group.name in recorded and recorded[group.name].get("baseline"):
                self.baselines[group.name] = DataSnapshot.from_dict(recorded[group.name]["baseline"])

    def _replan_mongo(self, group: GroupPlan) -> None:
        """Decide MongoDB's upgrade from the version it reports, as a floating tag only told what was pulled.

        Raises:
            ServiceUpgradeError: When it runs a version the upgrade can't start from.
        """
        baseline = self.baselines["mongo"]
        plan = self.plans["mongo"]
        version = (parse_version(baseline.version) if baseline else None) or ()
        bundled = _version_of(plan.final_image)[:2]
        if version[:2] == bundled:
            return
        if version[:2] < bundled:
            raise ServiceUpgradeError(
                f"MongoDB runs {baseline.version if baseline else 'an unknown version'}, which the upgrade can't "
                "start from; upgrade it to 8.2 by hand, or pass --skip-service-upgrade."
            )
        self.plans["mongo"] = _keep_newer(self.directory, plan, parse_image(plan.current_image), version)
        echo.warning(self.plans["mongo"].note)
        self.groups.remove(group)

    def _take_back_preparation(self) -> None:
        """Bring back what was running before a refused upgrade: stop what it started, and start DeepFellow Server.

        DeepFellow Server isn't started when an unfinished upgrade is continued: it can't run until that is finished.
        """
        server = [] if self.resumed else self.server_running
        if self.started:
            try:
                _stop(self.directory, *self.started)
            except ServiceStepError as exc:
                echo.warning(f"Unable to stop {', '.join(self.started)}: {str(exc).strip()}")
        if server:
            try:
                _compose(self.directory, "start", *server)
            except ServiceStepError as exc:
                echo.warning(f"Unable to start {', '.join(server)}: {str(exc).strip()}")

    def _write_record(self) -> None:
        """Write what the upgrade needs to continue or to be undone, before it changes anything."""
        self.record["backup_directory"] = self.backup_dir.as_posix()
        # Kept from the run that stopped it, so that a continued upgrade still knows what to start again
        self.record.setdefault("server_running", self.server_running)
        compose_services = _compose_services(self.directory)
        for group in self.groups:
            baseline = self.baselines.get(group.name)
            entry = self.record["groups"].setdefault(group.name, {})
            entry.setdefault("images", {name: str(compose_services[name].get("image")) for name in group.services})
            entry.setdefault("volumes", group.volumes)
            entry.setdefault("upgrading", [plan.service for plan in self._upgrades(group)])
            entry.setdefault("running", sorted(self.was_running & set(group.services)))
            entry.setdefault("baseline", baseline.to_dict() if baseline else None)
            entry.setdefault("backup_done", False)
            entry.setdefault("done", False)
        self._save_record()

    def _save_record(self) -> None:
        write_private_file(self.directory / SERVICE_UPGRADE_RECORD, json.dumps(self.record, indent=2) + "\n")

    def _upgrades(self, group: GroupPlan) -> list[ServicePlan]:
        """Return the plans of a group's services taken through their path."""
        return [
            self.plans[name]
            for name in group.services
            if name in self.plans and self.plans[name].action is Action.UPGRADE
        ]

    def _upgrade_group(self, group: GroupPlan) -> None:
        """Stop a group, back it up and take it through its steps."""
        self.group = group
        entry = self.record["groups"][group.name]
        echo.info(f"Upgrading {group.name}...")
        _stop(self.directory, *group.services)
        if not entry["backup_done"]:
            self._back_up(group)
            entry["backup_done"] = True
            self._save_record()
            self._write_backup_notes()
        self._prepare_seaweedfs(group)
        upgrades = self._upgrades(group)
        count = max((len(plan.steps) for plan in upgrades), default=0)
        for index in range(count):
            images = {plan.service: plan.steps[index] for plan in upgrades if index < len(plan.steps)}
            self._step(group, images, f"{index + 1}/{count}")
        if group.name == "mongo":
            self._finish_mongo(group)
        entry["done"] = True
        self._save_record()

    def _back_up(self, group: GroupPlan) -> None:
        """Back up every volume of a stopped group into a tar file, and check that it reads back."""
        self.backup_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.backup_dir.chmod(0o700)
        archives = []
        for key, volume in group.volumes.items():
            echo.info(f"Backing up {volume}...")
            archive = f"/backup/{key}.tar"
            # Sparse: Qdrant preallocates its WAL segments, which would otherwise be written out in full.
            script = (
                f"umask 077 && tar --numeric-owner --sparse -cf {archive} -C /data . && tar -tf {archive} > /dev/null"
            )
            command = ["docker", "run", "--rm", "--network", "none", "-v", f"{volume}:/data:ro"]
            command += ["-v", f"{self.backup_dir.as_posix()}:/backup", VOLUME_HELPER_IMAGE, "sh", "-c", script]
            run(command, raises=ServiceStepError, capture_output=True)
            archives.append(self.backup_dir / f"{key}.tar")
        _give_to_host_user(self.backup_dir, archives)

    def _write_backup_notes(self) -> None:
        """Write the original images and the restore commands next to the backup, so it is understood on its own."""
        images = {
            name: {"images": group.get("images"), "volumes": group.get("volumes")}
            for name, group in self.record["groups"].items()
            if group.get("backup_done")
        }
        write_private_file(self.backup_dir / "images.json", json.dumps(images, indent=2) + "\n")
        write_private_file(self.backup_dir / RESTORE_FILE, restore_instructions(self.directory, self.record) + "\n")

    def _prepare_seaweedfs(self, group: GroupPlan) -> None:
        """Hand SeaweedFS' data to the user SeaweedFS 4 runs as, while it is stopped.

        SeaweedFS 4 runs as uid 1000 and changes the owner of its whole volume at its first start when that isn't
        it, which can take longer than its health check allows. Its S3 credentials file must be readable to it too.
        """
        plan = self.plans.get("seaweedfs")
        if plan is None or plan.action is not Action.UPGRADE or "seaweedfs" not in group.services:
            return
        if _version_of(plan.current_image)[:1] >= (_SEAWEEDFS_USER_SINCE,):
            return
        key = _data_volume_key(
            _compose_services(self.directory)["seaweedfs"], BUNDLED_SERVICES["seaweedfs"].mount, group.volumes
        )
        if key is not None:
            echo.info("Handing SeaweedFS' data to the user SeaweedFS 4 runs as...")
            command = ["docker", "run", "--rm", "--network", "none", "-v", f"{group.volumes[key]}:/data"]
            run(
                [*command, VOLUME_HELPER_IMAGE, "chown", "-R", _SEAWEEDFS_OWNER, "/data"],
                raises=ServiceStepError,
                capture_output=True,
            )
        config = self.directory / _SEAWEEDFS_S3_CONFIG
        if config.exists() and not _readable_by_seaweedfs(config):
            # Its group, not everyone: it holds the S3 credentials.
            script = "chgrp 1000 /config.json && chmod 0640 /config.json"
            command = ["docker", "run", "--rm", "--network", "none", "-v", f"{config.as_posix()}:/config.json"]
            run([*command, VOLUME_HELPER_IMAGE, "sh", "-c", script], raises=ServiceStepError, capture_output=True)

    def _step(self, group: GroupPlan, images: dict[str, str], progress: str) -> None:
        """Start a group on the next images of its path, wait until it is healthy, and check its data."""
        self.image = ", ".join(images.values())
        echo.info(
            f"Starting {', '.join(f'{name} {_tag_text(image)}' for name, image in images.items())} ({progress})..."
        )
        compose_file = self.directory / DOCKER_COMPOSE_CONFIG_FILENAME
        compose = load_compose_file(compose_file)
        for name, image in images.items():
            compose["services"][name]["image"] = image
        save_compose_file(compose, compose_file, quiet=True)
        override = self.directory / _OVERRIDE_FILE
        write_private_file(override, yaml.dump(_long_start_override(compose, group), sort_keys=False))
        try:
            _compose(
                self.directory,
                "-f",
                DOCKER_COMPOSE_CONFIG_FILENAME,
                "-f",
                _OVERRIDE_FILE,
                "up",
                "-d",
                "--no-deps",
                *group.services,
            )
        finally:
            override.unlink(missing_ok=True)
        _wait_until_healthy(self.directory, group.services, _group_timeout(group))
        expected = _version_of(next(iter(images.values()))) if group.name != "milvus" else None
        self._check(group, expected)

    def _finish_mongo(self, group: GroupPlan) -> None:
        """Let MongoDB use the features of its version, which a patch upgrade doesn't, and check its data again.

        Raises:
            ServiceCheckError: When it doesn't take the feature compatibility version.
        """
        fcv = ".".join(str(part) for part in _version_of(self.plans["mongo"].final_image)[:2])
        echo.info(f"Setting MongoDB's feature compatibility version to {fcv}...")
        set_mongo_fcv(self.directory, fcv)
        after = self._check(group, None)
        if after is not None and after.fcv != fcv:
            raise ServiceCheckError(f"mongo: the feature compatibility version is {after.fcv}, not {fcv}.")

    def _check(self, group: GroupPlan, expected: tuple[int, ...] | None) -> DataSnapshot | None:
        """Check a group's data against what it held before the upgrade; return what it holds now."""
        baseline = self.baselines.get(group.name)
        after = _snapshot(self.directory, group, baseline=False) if baseline is not None else None
        if baseline is None or after is None:
            return None
        compare(group.name, baseline, after, expected)
        return after

    def _write_final_images(self) -> None:
        """Write the images of the services that are only re-pinned, have no data yet, or are kept newer."""
        final = {
            plan.service: plan.final_image
            for plan in self.plans.values()
            if plan.action is not Action.UPGRADE and plan.changes
        }
        if not final:
            return
        compose_file = self.directory / DOCKER_COMPOSE_CONFIG_FILENAME
        compose = load_compose_file(compose_file)
        for name, image in final.items():
            compose["services"][name]["image"] = image
        save_compose_file(compose, compose_file, quiet=True)

    def _leave_services(self) -> None:
        """Stop the upgraded services that weren't running before, or all of them when asked to. Failures warn."""
        recorded = list(self.record["groups"].values())
        running = set(self.was_running)
        for entry in recorded:
            running.update(entry.get("running") or [])
        compose_services = _compose_services(self.directory)
        # Also what was started only to read its data, e.g. a MongoDB found newer than bundled, and the groups an
        # earlier run of an unfinished upgrade finished, which it left running.
        earlier = [
            service for entry in recorded for service in entry.get("images") or {} if service in compose_services
        ]
        touched = dict.fromkeys(
            [*(service for group in self.groups for service in group.services), *self.started, *earlier]
        )
        stop = [service for service in touched if not self.leave_running or service not in running]
        if stop:
            try:
                _stop(self.directory, *stop)
            except ServiceStepError as exc:
                echo.warning(f"Unable to stop {', '.join(stop)}: {str(exc).strip()}")

    def _report(self) -> None:
        """Say what was upgraded, and where the data from before it is."""
        lines = UpgradePlan(services=tuple(self.plans.values())).describe()
        if lines:
            echo.success("Upgraded the bundled services:\n  " + "\n  ".join(lines))
        if any(group.get("backup_done") for group in self.record["groups"].values()):
            echo.info(
                f"Data from before the upgrade: {self.backup_dir.as_posix()} (kept, also after "
                "`deepfellow server uninstall`; remove it once DeepFellow Server works)."
            )

    def _refusal(self, exc: BaseException) -> ServiceUpgradeError:
        """Return the error of an upgrade that changed nothing (or nothing more than an unfinished one had)."""
        if isinstance(exc, ServiceUpgradeError):
            return exc
        message = f"Unable to upgrade the bundled services: {_reason(exc)}."
        if self.resumed:
            restore = restore_instructions(self.directory, self.record)
            message += f"\nThe upgrade is still unfinished; run it again once the cause is fixed.\n{restore}"
            return ServiceUpgradeError(message, restore, interrupted=isinstance(exc, KeyboardInterrupt))
        message += " Nothing was changed."
        return ServiceUpgradeError(message, interrupted=isinstance(exc, KeyboardInterrupt))

    def _failure(self, exc: BaseException) -> ServiceUpgradeError:
        """Remove the containers of the group being upgraded and return the error, with how to go back.

        The containers are removed so that `restart: always` doesn't start a half-upgraded service after a reboot;
        their volumes are kept. They are stopped first: `docker compose rm` would kill them after Docker's default
        10 seconds, maybe while they write their data.
        """
        where = "The upgrade of the bundled services"
        if self.group is not None:
            where = f"Upgrading {self.group.name}"
            services = ", ".join(self.group.services)
            try:
                _stop(self.directory, *self.group.services)
            except ServiceStepError as stop_error:
                echo.warning(f"Unable to stop {services}: {str(stop_error).strip()}")
            except KeyboardInterrupt:
                echo.warning(f"Stopping {services} was interrupted; removing their containers.")
            for service in self.group.services:
                remove_service_container(self.directory, service)
        at = f" at {self.image}" if self.image else ""
        restore = restore_instructions(self.directory, self.record)
        backed_up = any(group.get("backup_done") for group in self.record["groups"].values())
        message = (
            f"{where} stopped{at}: {_reason(exc)}.\n"
            f"DeepFellow Server is stopped, and can't start until the upgrade is finished or undone "
            f"({(self.directory / SERVICE_UPGRADE_RECORD).as_posix()}).\n"
            + (f"The data from before the upgrade is in {self.backup_dir.as_posix()}.\n" if backed_up else "")
            + "To continue: fix the cause and run the update (or the reinstall) again; it continues where it stopped.\n"
            + restore
        )
        return ServiceUpgradeError(message, restore, interrupted=isinstance(exc, KeyboardInterrupt))


def _compose(directory: Path, *args: str) -> None:
    """Run a `docker compose` command in the install directory.

    Raises:
        ServiceStepError: When it fails.
    """
    run(["docker", "compose", *args], cwd=directory, raises=ServiceStepError, capture_output=True)


def _stop(directory: Path, *services: str) -> None:
    """Stop services, giving them `_STOP_TIMEOUT` seconds to flush their data.

    Raises:
        ServiceStepError: When it fails.
    """
    _compose(directory, "stop", "-t", str(_STOP_TIMEOUT), *services)


def _compose_services(directory: Path) -> dict[str, Any]:
    """Return the services in the install's `compose.yaml`."""
    return load_compose_file(directory / DOCKER_COMPOSE_CONFIG_FILENAME).get("services") or {}


def image_present(image: str) -> bool:
    """Return whether an image is here already."""
    try:
        run(["docker", "image", "inspect", image], raises=ServiceStepError, capture_output=True)
    except ServiceStepError:
        return False
    return True


def _service_state(directory: Path, service: str) -> tuple[str, str]:
    """Return a service container's state (`running`, `exited`, ...) and health; empty when it has none."""
    output = run(
        ["docker", "compose", "ps", "-a", service, "--format", "{{.State}} {{.Health}}"],
        cwd=directory,
        raises=ServiceStepError,
        capture_output=True,
    )
    state, _, health = (output or "").strip().partition("\n")[0].partition(" ")
    return state, health.strip()


def _wait_until_healthy(
    directory: Path, services: Collection[str], timeout: float, *, refuse_unhealthy: bool = False
) -> None:
    """Wait until every service runs and is healthy (or has no health check).

    Args:
        directory: The install directory, where `compose.yaml` is.
        services: The services to wait for.
        timeout: Seconds to wait in total.
        refuse_unhealthy: Fail at once on an unhealthy service, rather than wait for it to recover.

    Raises:
        ServiceStepError: When a service stops or restarts, isn't healthy in time, or is unhealthy when refused.
    """
    deadline = time.monotonic() + timeout
    pending = list(services)
    while True:
        for service in list(pending):
            state, health = _service_state(directory, service)
            if state in _FAILED_STATES or (refuse_unhealthy and health == "unhealthy"):
                raise ServiceStepError(
                    f"{service} is {health if health == 'unhealthy' else state}; "
                    f"see `docker compose logs {service}` in {directory.as_posix()}"
                )
            if state == "running" and health in ("healthy", ""):
                pending.remove(service)
        if not pending:
            return
        if time.monotonic() >= deadline:
            raise ServiceStepError(f"{', '.join(pending)} didn't become healthy within {int(timeout)} s")
        time.sleep(_POLL_INTERVAL)


def _snapshot(directory: Path, group: GroupPlan, *, baseline: bool) -> DataSnapshot | None:
    """Read what a group holds; `None` for a group without a data check (RabbitMQ, only re-pinned).

    Raises:
        ServiceCheckError: When the data can't be read.
    """
    timeout = _group_timeout(group)
    if group.name == "qdrant":
        return qdrant_snapshot(directory, timeout=timeout)
    if group.name == "milvus" and "milvus" in group.services:
        # Flushed before the upgrade, so all of it is in object storage and nothing has to be replayed after.
        return milvus_snapshot(directory, flush=baseline, timeout=timeout)
    if group.name == "mongo":
        return mongo_snapshot(directory)
    if group.name == "falkordb":
        if baseline:
            falkordb_save(directory)
        return falkordb_snapshot(directory, timeout=timeout)
    return None


def _group_timeout(group: GroupPlan) -> int:
    """Return the seconds the slowest service of a group may take to start and load its data."""
    return max(_service_timeout(name) for name in group.services)


def _service_timeout(name: str) -> int:
    """Return the seconds a service of a group may take to start and load its data."""
    return BUNDLED_SERVICES[name].timeout if name in BUNDLED_SERVICES else LEGACY_MINIO_TIMEOUT


def _long_start_override(compose: dict[str, Any], group: GroupPlan) -> dict[str, Any]:
    """Return a compose override that lets each service of a group take its whole timeout to become healthy.

    The shipped health checks give up within minutes (Qdrant's in about a minute), while a step may migrate the
    data for much longer. Qdrant of 0.2.0 has no health check, so it gets the current one.
    """
    services: dict[str, Any] = {}
    for name in group.services:
        healthcheck: dict[str, Any] = {"start_period": f"{_service_timeout(name)}s"}
        if name == "qdrant" and not compose["services"][name].get("healthcheck"):
            healthcheck = {**cast("dict[str, Any]", DOCKER_COMPOSE_QDRANT["qdrant"]["healthcheck"]), **healthcheck}
        services[name] = {"healthcheck": healthcheck}
    return {"services": services}


def _readable_by_seaweedfs(path: Path) -> bool:
    """Return whether uid/gid 1000, which SeaweedFS 4 runs as, can read a file."""
    status = path.stat()
    if status.st_uid == _SEAWEEDFS_UID:
        return bool(status.st_mode & stat.S_IRUSR)
    if status.st_gid == _SEAWEEDFS_UID:
        return bool(status.st_mode & stat.S_IRGRP)
    return bool(status.st_mode & stat.S_IROTH)


def _give_to_host_user(directory: Path, files: Collection[Path]) -> None:
    """Make files a container wrote owned by the host user, as with rootful Docker they are root's.

    Rootless Docker already maps the container's root to the host user, so nothing runs then. A failure only warns:
    the files themselves are fine.
    """
    if not hasattr(os, "getuid"):
        return
    others = [path for path in files if path.stat().st_uid != os.getuid()]
    if not others:
        return
    owner = f"{os.getuid()}:{os.getgid()}"
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "-v",
        f"{directory.as_posix()}:/backup",
        VOLUME_HELPER_IMAGE,
    ]
    try:
        run(
            [*command, "chown", owner, *(f"/backup/{path.name}" for path in others)],
            raises=ServiceStepError,
            capture_output=True,
        )
    except ServiceStepError as exc:
        echo.warning(
            f"The backup in {directory.as_posix()} is owned by root; run `sudo chown {owner} "
            f"{directory.as_posix()}/*` to read it."
        )
        echo.debug(str(exc))


def _reason(exc: BaseException) -> str:
    """Return why an upgrade stopped, for its message."""
    if isinstance(exc, KeyboardInterrupt):
        return "it was interrupted"
    return str(exc).strip().rstrip(".") or type(exc).__name__
