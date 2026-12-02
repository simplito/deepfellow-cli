# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""ti env info command."""

from pathlib import Path

import typer

from deepfellow.common.env import EnvMetadata, print_env_info
from deepfellow.ti.utils.install import read_installed_env
from deepfellow.ti.utils.options import directory_option
from deepfellow.ti.utils.validation import check_ti_directory

app = typer.Typer()

# The variables TI reads (those the compose.yaml of the TI repository passes) and the stack settings of the CLI.
# Left out are CONTEXTAL_URL and CONTEXTAL_TOKEN (Contextal is not supported by the CLI yet) and TI_MAX_FILE_BYTES
# (file checks are not documented yet); compose passes the whole .env, so they still reach TI when added by hand.
ENV_METADATA: dict[str, EnvMetadata] = {
    "TI_API_KEY": EnvMetadata(
        description="Bearer token required by every endpoint except /health. An empty value generates a new one.",
        sensitive=True,
    ),
    "TI_ADMIN_API_KEY": EnvMetadata(
        description="Bearer token required by POST, PUT and DELETE /workflows; it is not accepted anywhere else. "
        "An empty value generates a new one.",
        sensitive=True,
    ),
    "DF_INFRA_URL": EnvMetadata(
        description="DeepFellow Infra URL, as the TI container reaches it; the guard gateway the shipped workflows "
        "call. Empty: each workflow's own endpoint is used."
    ),
    "DF_INFRA_API_KEY": EnvMetadata(description="DeepFellow Infra API key.", sensitive=True),
    "NEMO_ENDPOINT": EnvMetadata(
        description="URL of a NeMo Guardrails server. Empty: each nemo-guardrail step uses its workflow's own endpoint."
    ),
    "LOG_LEVEL": EnvMetadata(
        description="Log level of TI and its plugins: DEBUG, INFO, WARNING, ERROR or CRITICAL. Default: INFO."
    ),
    "TI_MAX_INPUT_CHARS": EnvMetadata(
        description="Total characters one request may carry across the turn, history, context and document. "
        "Default: 64000."
    ),
    "TI_MAX_WORKFLOW_BYTES": EnvMetadata(
        description="Ceiling in bytes on one uploaded workflow definition. Default: 262144."
    ),
    "TI_METRICS_API_KEY": EnvMetadata(
        description="Optional bearer token for a metrics scraper; GET /metrics accepts it as well as TI_API_KEY.",
        sensitive=True,
    ),
    "TI_OTEL_LOGGING_ENABLED": EnvMetadata(
        description="true: also ship the logs to an OTLP collector. Default: false."
    ),
    "TI_OTEL_TRACING_ENABLED": EnvMetadata(
        description="true: export a trace per request to an OTLP collector. Default: false."
    ),
    "OTEL_EXPORTER_OTLP_ENDPOINT": EnvMetadata(
        description="OTLP/gRPC address of the collector. Default: http://localhost:4317."
    ),
    "DF_TI_IMAGE": EnvMetadata(
        description="DeepFellow Threat Intelligence image. Cannot be changed with `env set`; use `ti update`, "
        "which pulls the image first."
    ),
    "DF_TI_LOCAL_IMAGE": EnvMetadata(
        description="true: DF_TI_IMAGE is built locally, so it is never pulled and `ti update` without --image keeps "
        "it. Unset: the image comes from the registry. Cannot be changed with `env set`; use "
        "`ti update --local-image` or `ti update --no-local-image`."
    ),
    "DF_TI_PORT": EnvMetadata(description="Host port Threat Intelligence is published on."),
    "DF_TI_BIND_ADDRESS": EnvMetadata(
        description="Host address the Threat Intelligence port is published on, e.g. 127.0.0.1 or [::1] (IPv6 is "
        "stored in brackets). Empty: all interfaces."
    ),
    "DF_TI_DOCKER_NETWORK": EnvMetadata(description="Docker network shared with DeepFellow Infra and Server."),
}


@app.command()
def info(
    directory: Path = directory_option(),
    secret: bool = typer.Option(False, "--secret", help="Display sensitive values."),
    doc: bool = typer.Option(False, "--doc", help="Display environment variables documentation."),
) -> None:
    """Display the settings from the Threat Intelligence .env file."""
    check_ti_directory(directory)

    print_env_info(
        "Information about DeepFellow Threat Intelligence:",
        ENV_METADATA,
        read_installed_env(directory),
        show_secret=secret,
        doc=doc,
        show_prefix=True,
    )
