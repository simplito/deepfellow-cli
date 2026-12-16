# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""server config set command."""

from typing import Any

import typer

from deepfellow.common.config import format_config, parse_key_value_updates, reveal_masked_paths
from deepfellow.common.echo import echo
from deepfellow.common.rest import get as http_get
from deepfellow.common.rest import get_server_url, make_request
from deepfellow.common.state import state
from deepfellow.common.validation import validate_server
from deepfellow.server.utils.login import get_token

app = typer.Typer()

_GRAPH_EMBEDDING_FIELDS = (("embedding_model", "model"), ("embedding_dim", "size"))


def _requested_graph_embedding(body: dict[str, Any]) -> dict[str, Any]:
    """Pick the Knowledge Graph embedding fields out of an update body, as the server reads the body.

    The server accepts `graph__embedding_model=...` and `graph={"embedding_model": ...}`, and a later key
    wins over an earlier one. It refuses the dotted `graph.embedding_model` key, so that one is not picked.

    Args:
        body: The updates parsed from the command line.

    Returns:
        The requested `embedding_model` and `embedding_dim`, whichever of them the body sets.
    """
    requested: dict[str, Any] = {}
    for key, value in body.items():
        for field, _ in _GRAPH_EMBEDDING_FIELDS:
            if key == f"graph__{field}":
                requested[field] = value
            elif key == "graph" and isinstance(value, dict) and field in value:
                requested[field] = value[field]
    return requested


def _confirm_graph_embedding_change(
    server_url: str, token: str, body: dict[str, Any], allow_change: bool | None
) -> None:
    """Ask before an update changes the Knowledge Graph's embedding model or size.

    A graph accepts only the embedding model and size that built it, and DF Server cannot change them
    for a built graph, so such a change breaks each graph that the current model and size built.

    `--yes` does not answer this safety question. `--allow-graph-embedding-change` answers it.

    Args:
        server_url: DeepFellow Server address.
        token: Bearer token of the admin.
        body: The updates parsed from the command line.
        allow_change: The answer from `--allow-graph-embedding-change`, or `None` to ask.

    Raises:
        typer.Exit: If the change is not confirmed. No update is sent to the server then.
    """
    requested = _requested_graph_embedding(body)
    if not requested:
        return

    current_config = http_get(f"{server_url}/admin/config", token, item_name="Server config")
    current = current_config.get("graph", {})
    changes = [
        f"{label} from {current.get(field)} to {requested[field]}"
        for field, label in _GRAPH_EMBEDDING_FIELDS
        if field in requested and str(requested[field]) != str(current.get(field))
    ]
    if not changes:
        return

    echo.warning(
        f"This changes the Knowledge Graph's embedding {' and '.join(changes)}. "
        "A Knowledge Graph accepts only the embedding model and size that built it, "
        "and DeepFellow Server cannot change them for a built graph, "
        "so each graph that the current model and size built stops working."
    )
    if not echo.confirm(
        "Change the Knowledge Graph's embedding anyway?", from_args=allow_change, default=False, ignore_yes=True
    ):
        echo.error(
            "No update was sent: the server configuration is unchanged. "
            "Pass --allow-graph-embedding-change to change it without asking."
        )
        raise typer.Exit(1)


@app.command(name="set")
def set_(
    updates: list[str] = typer.Argument(..., help="Fields to update, e.g. otel_tracing_enabled=true"),
    server: str | None = typer.Option(None, "--url", callback=validate_server, help="DeepFellow Server address"),
    secret: bool = typer.Option(False, "--secret", help="Reveal secret field values instead of masking them."),
    allow_graph_embedding_change: bool | None = typer.Option(
        None,
        "--allow-graph-embedding-change/--no-allow-graph-embedding-change",
        help="Allow a change of the Knowledge Graph's embedding model or size without asking. "
        "If not given, asks interactively (default: don't allow).",
    ),
) -> None:
    """Update dynamic server configuration via PUT /admin/config. Applied without a restart."""
    secrets_file = state.cli_secrets_file
    server_url = get_server_url(server)
    token = get_token(secrets_file, server_url)

    body = parse_key_value_updates(updates)
    _confirm_graph_embedding_change(server_url, token, body, allow_graph_embedding_change)
    url = f"{server_url}/admin/config"
    result = make_request("PUT", url, token, data=body, err_msg="Unable to update server config.")
    echo.success("Server config updated.")

    if secret:
        reveal_masked_paths(
            result,
            lambda path: http_get(
                f"{server_url}/admin/config/reveal/{path}", token, item_name=f"secret value for {path}"
            )["value"],
        )

    echo.info(format_config(result))
