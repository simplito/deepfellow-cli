# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import re
import stat
from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import typer

from deepfellow.common.defaults import DF_TI_IMAGE, DF_TI_PORT
from deepfellow.common.docker import load_compose_file
from deepfellow.common.exceptions import DockerNetworkError, InstallError
from deepfellow.ti.utils.install import (
    apply_local_image,
    build_compose,
    build_env,
    install,
    read_existing_env,
    read_installed_env,
    resolve_local_image,
    resolve_stack_settings,
    write_stack,
)


def _install(
    directory: Path,
    existing: dict[str, str] | None = None,
    passed: dict[str, str | None] | None = None,
    force: bool = False,
    reset: tuple[str, ...] = (),
) -> dict[str, str]:
    return install(directory, "img:1", 8421, "", "net", existing or {}, passed or {}, force, reset=reset)


def test_default_image_is_pinned_to_v0_1_0() -> None:
    assert DF_TI_IMAGE == "hub.simplito.com/deepfellow/deepfellow-ti:v0.1.0"


def test_default_port_is_8421() -> None:
    assert DF_TI_PORT == 8421


def test_build_compose_joins_infra_network_as_external(tmp_path: Path) -> None:
    compose = build_compose(tmp_path, "img:1", 8421, "", "deepfellow-infra-net")

    assert compose["services"]["ti"]["networks"] == ["deepfellow-infra-net"]
    assert compose["networks"] == {"deepfellow-infra-net": {"external": True}}


def test_build_compose_publishes_port_to_container_port_8000(tmp_path: Path) -> None:
    compose = build_compose(tmp_path, "img:1", 9000, "127.0.0.1", "net")

    assert compose["services"]["ti"]["ports"] == ["127.0.0.1:9000:8000"]


def test_build_compose_empty_bind_address_publishes_on_all_interfaces(tmp_path: Path) -> None:
    compose = build_compose(tmp_path, "img:1", 8421, "", "net")

    assert compose["services"]["ti"]["ports"] == [":8421:8000"]


def test_build_compose_mounts_ca_trust_bundle_and_sets_ssl_cert_file(tmp_path: Path) -> None:
    compose = build_compose(tmp_path, "img:1", 8421, "", "net")

    service = compose["services"]["ti"]
    assert f"{(tmp_path / 'trust').resolve().as_posix()}:/trust:ro" in service["volumes"]
    assert "SSL_CERT_FILE=/trust/ca-bundle.pem" in service["environment"]


def test_build_compose_keeps_plugins_and_workflows_in_named_volumes(tmp_path: Path) -> None:
    compose = build_compose(tmp_path, "img:1", 8421, "", "net")

    service = compose["services"]["ti"]
    assert "plugins:/plugins" in service["volumes"]
    assert "workflows:/workflows" in service["volumes"]
    assert compose["volumes"] == {"plugins": None, "workflows": None}


def test_build_compose_passes_env_file_and_sets_only_ssl_cert_file(tmp_path: Path) -> None:
    compose = build_compose(tmp_path, "img:1", 8421, "", "net")

    service = compose["services"]["ti"]
    assert service["env_file"] == ["./.env"]
    assert service["environment"] == ["SSL_CERT_FILE=/trust/ca-bundle.pem"]


def test_build_compose_healthcheck_checks_health_endpoint(tmp_path: Path) -> None:
    compose = build_compose(tmp_path, "img:1", 8421, "", "net")

    test = compose["services"]["ti"]["healthcheck"]["test"]
    assert test[:3] == ["CMD", "python", "-c"]
    assert "http://127.0.0.1:8000/health" in test[3]


def test_build_compose_local_image_never_pulls_the_image(tmp_path: Path) -> None:
    compose = build_compose(tmp_path, "img:1", 8421, "", "net", local_image=True)

    assert compose["services"]["ti"]["pull_policy"] == "never"


def test_build_compose_registry_image_has_no_pull_policy(tmp_path: Path) -> None:
    compose = build_compose(tmp_path, "img:1", 8421, "", "net")

    assert "pull_policy" not in compose["services"]["ti"]


def test_build_env_generates_both_api_keys() -> None:
    env = build_env({}, {})

    assert re.fullmatch(r"[A-Za-z0-9]{48}", env["TI_API_KEY"])
    assert re.fullmatch(r"[A-Za-z0-9]{48}", env["TI_ADMIN_API_KEY"])
    assert env["TI_API_KEY"] != env["TI_ADMIN_API_KEY"]


def test_build_env_generates_different_api_keys_on_every_install() -> None:
    first = build_env({}, {})

    second = build_env({}, {})

    assert first["TI_API_KEY"] != second["TI_API_KEY"]
    assert first["TI_ADMIN_API_KEY"] != second["TI_ADMIN_API_KEY"]


def test_build_env_keeps_existing_api_keys() -> None:
    env = build_env({"TI_API_KEY": "old-key", "TI_ADMIN_API_KEY": "old-admin"}, {})

    assert env["TI_API_KEY"] == "old-key"
    assert env["TI_ADMIN_API_KEY"] == "old-admin"


def test_build_env_reset_api_key_is_generated_anew() -> None:
    env = build_env({"TI_API_KEY": "old-key", "TI_ADMIN_API_KEY": "old-admin"}, {}, reset=("TI_API_KEY",))

    assert env["TI_API_KEY"] != "old-key"
    assert env["TI_ADMIN_API_KEY"] == "old-admin"


def test_build_env_passed_value_overrides_existing_and_none_keeps_it() -> None:
    existing = {"DF_INFRA_URL": "http://old:8086", "NEMO_ENDPOINT": "http://nemo:8000"}

    env = build_env(existing, {"DF_INFRA_URL": "http://infra:8086", "NEMO_ENDPOINT": None})

    assert env["DF_INFRA_URL"] == "http://infra:8086"
    assert env["NEMO_ENDPOINT"] == "http://nemo:8000"


@pytest.mark.parametrize("value", ["a\nb", "a\rb"])
def test_build_env_value_with_line_break_raises(value: str) -> None:
    with pytest.raises(InstallError, match="line break"):
        build_env({}, {"DF_INFRA_API_KEY": value})


@pytest.mark.parametrize(
    ("existing", "given", "expected"),
    [
        ({}, None, False),
        ({"DF_TI_LOCAL_IMAGE": "true"}, None, True),
        ({"DF_TI_LOCAL_IMAGE": "true"}, False, False),
        ({}, True, True),
    ],
)
def test_resolve_local_image_prefers_given_choice_then_previous_install(
    existing: dict[str, str], given: bool | None, expected: bool
) -> None:
    assert resolve_local_image(existing, given) is expected


def test_apply_local_image_sets_marker_when_local() -> None:
    env: dict[str, str] = {}

    reset = apply_local_image(env, True)

    assert env == {"DF_TI_LOCAL_IMAGE": "true"}
    assert reset == ()


def test_apply_local_image_drops_marker_when_not_local() -> None:
    env = {"DF_TI_LOCAL_IMAGE": "true"}

    reset = apply_local_image(env, False)

    assert env == {}
    assert reset == ("DF_TI_LOCAL_IMAGE",)


def test_resolve_stack_settings_uses_defaults_without_existing_or_given() -> None:
    result = resolve_stack_settings({}, None, None, None, None)

    assert result == (DF_TI_IMAGE, 8421, "", "deepfellow-infra-net")


def test_resolve_stack_settings_restores_values_from_existing_env() -> None:
    existing = {
        "DF_TI_IMAGE": "img:2",
        "DF_TI_PORT": "9000",
        "DF_TI_BIND_ADDRESS": "127.0.0.1",
        "DF_TI_DOCKER_NETWORK": "net",
    }

    result = resolve_stack_settings(existing, None, None, None, None)

    assert result == ("img:2", 9000, "127.0.0.1", "net")


def test_resolve_stack_settings_given_values_win() -> None:
    existing = {"DF_TI_IMAGE": "img:2", "DF_TI_PORT": "9000", "DF_TI_BIND_ADDRESS": "127.0.0.1"}

    result = resolve_stack_settings(existing, "img:3", 9001, "", "other")

    assert result == ("img:3", 9001, "", "other")


@pytest.mark.parametrize(
    "existing", [{"DF_TI_PORT": "abc"}, {"DF_TI_PORT": "70000"}, {"DF_TI_BIND_ADDRESS": "not-an-ip"}]
)
def test_resolve_stack_settings_invalid_stored_value_raises(existing: dict[str, str]) -> None:
    with pytest.raises(InstallError, match=r"Existing \.env"):
        resolve_stack_settings(existing, None, None, None, None)


def test_read_existing_env_without_file_returns_empty(tmp_path: Path) -> None:
    assert read_existing_env(tmp_path) == {}


def test_read_existing_env_unescapes_compose_dollars(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("DF_INFRA_API_KEY=Pa$$word\n")

    assert read_existing_env(tmp_path) == {"DF_INFRA_API_KEY": "Pa$word"}


@mock.patch("deepfellow.ti.utils.install.echo")
def test_read_installed_env_without_settings_exits(mock_echo: Mock, tmp_path: Path) -> None:
    with pytest.raises(typer.Exit):
        read_installed_env(tmp_path)

    assert mock_echo.error.call_args == mock.call(f"No settings in {tmp_path / '.env'}. Run 'ti install' first.")


def test_write_stack_escapes_dollar_in_env_for_compose(tmp_path: Path) -> None:
    write_stack(tmp_path, {"DF_INFRA_API_KEY": "Pa$word", "DF_TI_DOCKER_NETWORK": "net"})

    assert 'DF_INFRA_API_KEY="Pa$$word"' in (tmp_path / ".env").read_text()
    assert read_existing_env(tmp_path)["DF_INFRA_API_KEY"] == "Pa$word"


@mock.patch("deepfellow.ti.utils.install.write_ca_trust_bundle")
@mock.patch("deepfellow.ti.utils.install.run")
@mock.patch("deepfellow.ti.utils.install.ensure_network")
def test_install_writes_private_env_ca_bundle_and_compose_and_starts(
    mock_ensure_network: Mock, mock_run: Mock, mock_ca: Mock, tmp_path: Path
) -> None:
    directory = tmp_path / "ti"

    env = _install(directory, passed={"DF_INFRA_URL": "http://infra:8086"})

    assert stat.S_IMODE((directory / ".env").stat().st_mode) == 0o600
    assert read_existing_env(directory) == env
    assert env["DF_INFRA_URL"] == "http://infra:8086"
    assert env["DF_TI_IMAGE"] == "img:1"
    assert env["DF_TI_PORT"] == "8421"
    assert env["DF_TI_BIND_ADDRESS"] == ""
    assert env["DF_TI_DOCKER_NETWORK"] == "net"
    assert load_compose_file(directory / "compose.yaml")["services"]["ti"]["image"] == "img:1"
    assert mock_ca.call_args == mock.call(directory)
    assert mock_ensure_network.call_args == mock.call("net")
    assert mock_run.call_args == mock.call(
        ["docker", "compose", "up", "-d", "--wait", "--remove-orphans"], cwd=directory, raises=InstallError
    )


@mock.patch("deepfellow.ti.utils.install.write_ca_trust_bundle")
@mock.patch("deepfellow.ti.utils.install.run")
@mock.patch("deepfellow.ti.utils.install.ensure_network")
def test_install_reinstall_keeps_api_keys(
    mock_ensure_network: Mock, mock_run: Mock, mock_ca: Mock, tmp_path: Path
) -> None:
    directory = tmp_path / "ti"
    first = _install(directory)

    second = _install(directory, existing=read_existing_env(directory), force=True)

    assert second["TI_API_KEY"] == first["TI_API_KEY"]
    assert second["TI_ADMIN_API_KEY"] == first["TI_ADMIN_API_KEY"]


@mock.patch("deepfellow.ti.utils.install.write_ca_trust_bundle")
@mock.patch("deepfellow.ti.utils.install.run")
@mock.patch("deepfellow.ti.utils.install.ensure_network")
def test_install_reset_generates_new_api_key(
    mock_ensure_network: Mock, mock_run: Mock, mock_ca: Mock, tmp_path: Path
) -> None:
    directory = tmp_path / "ti"
    first = _install(directory)

    second = _install(directory, existing=read_existing_env(directory), force=True, reset=("TI_ADMIN_API_KEY",))

    assert second["TI_API_KEY"] == first["TI_API_KEY"]
    assert second["TI_ADMIN_API_KEY"] != first["TI_ADMIN_API_KEY"]
    assert read_existing_env(directory)["TI_ADMIN_API_KEY"] == second["TI_ADMIN_API_KEY"]


@mock.patch("deepfellow.ti.utils.install.write_ca_trust_bundle")
@mock.patch("deepfellow.ti.utils.install.run")
@mock.patch("deepfellow.ti.utils.install.ensure_network")
def test_install_local_image_writes_marker_and_pull_policy(
    mock_ensure_network: Mock, mock_run: Mock, mock_ca: Mock, tmp_path: Path
) -> None:
    directory = tmp_path / "ti"

    install(directory, "img:1", 8421, "", "net", {}, {}, False, local_image=True)

    assert read_existing_env(directory)["DF_TI_LOCAL_IMAGE"] == "true"
    assert load_compose_file(directory / "compose.yaml")["services"]["ti"]["pull_policy"] == "never"


@mock.patch("deepfellow.ti.utils.install.write_ca_trust_bundle")
@mock.patch("deepfellow.ti.utils.install.ensure_network", side_effect=DockerNetworkError("boom"))
def test_install_network_failure_raises_install_error(mock_ensure_network: Mock, mock_ca: Mock, tmp_path: Path) -> None:
    with pytest.raises(InstallError, match="boom"):
        _install(tmp_path / "ti")


@mock.patch("deepfellow.ti.utils.install.write_ca_trust_bundle")
@mock.patch("deepfellow.ti.utils.install.run", side_effect=InstallError(None))
@mock.patch("deepfellow.ti.utils.install.ensure_network")
def test_install_compose_up_failure_explains_recovery(
    mock_ensure_network: Mock, mock_run: Mock, mock_ca: Mock, tmp_path: Path
) -> None:
    directory = tmp_path / "ti"

    with pytest.raises(InstallError) as exc_info:
        _install(directory)

    message = str(exc_info.value)
    assert "None" not in message
    assert "see the Docker output above" in message
    assert "--force-install" in message
    assert str(directory) in message


@mock.patch("deepfellow.ti.utils.install.echo")
@mock.patch("deepfellow.ti.utils.install.is_interactive", return_value=False)
@mock.patch("deepfellow.ti.utils.install.run")
@mock.patch("deepfellow.ti.utils.install.ensure_network")
def test_install_over_existing_directory_declined_exits(
    mock_ensure_network: Mock, mock_run: Mock, mock_interactive: Mock, mock_echo: Mock, tmp_path: Path
) -> None:
    mock_echo.confirm.return_value = False

    with pytest.raises(typer.Exit):
        _install(tmp_path)

    assert "--force-install" in mock_echo.info.call_args.args[0]
    assert mock_echo.confirm.call_args.kwargs == {"ignore_yes": True}
    assert mock_run.call_count == 0


@mock.patch("deepfellow.ti.utils.install.read_existing_env", side_effect=OSError("denied"))
@mock.patch("deepfellow.ti.utils.install.echo")
def test_read_installed_env_unreadable_file_exits(mock_echo: Mock, mock_read: Mock, tmp_path: Path) -> None:
    with pytest.raises(typer.Exit):
        read_installed_env(tmp_path)

    assert mock_echo.error.call_args == mock.call(f"Cannot read {tmp_path / '.env'}: denied")


@mock.patch("deepfellow.ti.utils.install.save_env_file", side_effect=OSError("disk full"))
def test_write_stack_write_failure_raises_install_error(mock_save: Mock, tmp_path: Path) -> None:
    with pytest.raises(InstallError, match="disk full"):
        write_stack(tmp_path, {"DF_TI_DOCKER_NETWORK": "net"})


@mock.patch("deepfellow.ti.utils.install.write_ca_trust_bundle")
@mock.patch("deepfellow.ti.utils.install.echo")
@mock.patch("deepfellow.ti.utils.install.is_interactive", return_value=True)
@mock.patch("deepfellow.ti.utils.install.run")
@mock.patch("deepfellow.ti.utils.install.ensure_network")
def test_install_over_existing_directory_confirmed_proceeds(
    mock_ensure_network: Mock, mock_run: Mock, mock_interactive: Mock, mock_echo: Mock, mock_ca: Mock, tmp_path: Path
) -> None:
    mock_echo.confirm.return_value = True

    _install(tmp_path)

    assert mock_echo.info.call_count == 1
    assert mock_run.call_count == 1
