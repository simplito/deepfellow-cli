# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Collect server database commands: moving an install between MongoDB and PostgreSQL."""

import typer

from .migrate import app as migrate_app
from .rollback import app as rollback_app

app = typer.Typer(no_args_is_help=True)

app.add_typer(migrate_app)
app.add_typer(rollback_app)
