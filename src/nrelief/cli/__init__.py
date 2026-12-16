"""Command-line interface: one module per command or command group; _utils.py holds helpers."""

import typer

from . import art, net
from .profile import profile
from .view import view

app = typer.Typer(
    help="NRelief: bake and view relief meshes (`net` and `profile` are deprecated).",
    no_args_is_help=True,
)

app.add_typer(art.app, name="art")
app.add_typer(net.app, name="net")
for command in (view, profile):
    app.command()(command)
