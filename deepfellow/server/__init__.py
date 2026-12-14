# SPDX-License-Identifier: LicenseRef-DeepFellow-Free
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import typer

from .config_command import app as config_app
from .create_admin import app as create_admin_app
from .database import app as database_app
from .env_command import app as env_app
from .info import app as info_app
from .install import app as install_app
from .login import app as login_app
from .logout import app as logout_app
from .logs import app as logs_app
from .nightshift import app as nightshift_app
from .opentelemetry import app as opentelemetry_app
from .organization import app as organization_app
from .password_reset import app as reset_password_app
from .project import app as project_app
from .prune import app as prune_app
from .restart import app as restart_app
from .ssl_on import app as ssl_on_app
from .start import app as start_app
from .status import app as status_app
from .stop import app as stop_app
from .tool import app as tool_app
from .toolbox import app as toolbox_app
from .uninstall import app as uninstall_app
from .update import app as update_app

app = typer.Typer(no_args_is_help=True)

app.add_typer(info_app)
app.add_typer(install_app)
app.add_typer(uninstall_app)
app.add_typer(config_app, name="config", help="Manage DeepFellow Server dynamic configuration (GET/PUT /admin/config).")
app.add_typer(create_admin_app)
app.add_typer(opentelemetry_app)
app.add_typer(reset_password_app)
app.add_typer(start_app)
app.add_typer(status_app)
app.add_typer(stop_app)
app.add_typer(restart_app)
app.add_typer(update_app)
app.add_typer(ssl_on_app)
app.add_typer(logs_app)
app.add_typer(env_app, name="env", help="Manage DeepFellow Server environment variables.")
app.add_typer(nightshift_app, name="nightshift", help="Manage the Nightshift background worker.")
app.add_typer(
    database_app,
    name="database",
    help="Show, roll back and clean up DeepFellow Server's move from MongoDB to PostgreSQL.",
)
app.add_typer(login_app)
app.add_typer(logout_app)
app.add_typer(organization_app, name="organization", help="Manage Organizations.")
app.add_typer(project_app, name="project", help="Manage Projects.")
app.add_typer(toolbox_app, name="toolbox", help="Manage Toolboxes.")
app.add_typer(tool_app, name="tool", help="Manage Tools within a Toolbox.")
app.add_typer(prune_app)
