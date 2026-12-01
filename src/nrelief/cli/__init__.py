"""Command-line interface: one module per command, each forwarding to its package's `run`."""

import typer

from .bake import bake
from .profile import profile
from .train import train
from .view import view

app = typer.Typer(
    help="NRelief: train a neural relief model, bake, view and profile meshes.",
    no_args_is_help=True,
)

for command in (train, view, profile, bake):
    app.command()(command)
