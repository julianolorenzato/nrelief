from pathlib import Path

import typer

from ..paths import BAKE_DIR


def bake(
    mesh_path: Path = typer.Argument(..., help="Mesh to bake (OBJ etc.)."),
    out_dir: Path = typer.Option(BAKE_DIR, help="Directory for the bake cache and PNG files."),
    res: int = typer.Option(1024, min=1, help="Texels per side."),
    max_hits: int = typer.Option(4, min=1, max=4),
):
    """Bake depth layers per axis; save the cache used by `view` and one PNG per axis and layer."""
    from ..bake import run

    run(mesh_path, out_dir, res, max_hits)
