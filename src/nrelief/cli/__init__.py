"""Command-line interface: one module per command or command group; _utils.py holds helpers."""

import typer

from . import art, live, net
from .profile import profile
from .view import view

app = typer.Typer(
    help="NRelief: train a neural relief model, bake, view and profile meshes.",
    no_args_is_help=True,
)

app.add_typer(art.app, name="art")
app.add_typer(net.app, name="net")
app.add_typer(live.app, name="live")
for command in (view, profile):
    app.command()(command)
