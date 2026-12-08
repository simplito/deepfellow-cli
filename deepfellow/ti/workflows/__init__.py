# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Collect ti workflows commands."""

import typer

from .add import app as add_app
from .list import app as list_app
from .remove import app as remove_app
from .show import app as show_app
from .update import app as update_app

app = typer.Typer(no_args_is_help=True)

app.add_typer(list_app)
app.add_typer(show_app)
app.add_typer(add_app)
app.add_typer(update_app)
app.add_typer(remove_app)
