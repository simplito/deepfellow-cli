# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Collect server database commands: moving an install between MongoDB and PostgreSQL."""

import typer

from .check import app as check_app
from .cleanup import app as cleanup_app
from .migrate import app as migrate_app
from .rollback import app as rollback_app
from .status import app as status_app

app = typer.Typer(no_args_is_help=True)

app.add_typer(status_app)
app.add_typer(check_app)
app.add_typer(migrate_app)
app.add_typer(rollback_app)
app.add_typer(cleanup_app)
