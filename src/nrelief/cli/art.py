"""`nrelief art`: the baked relief artifacts (the .npz cache used by `view`, debug PNGs)."""

from pathlib import Path

import typer

from ._utils import remove_outputs

app = typer.Typer(
    help="Baked artifacts: bake a mesh into the cache used by `view`, or clear them.",
    no_args_is_help=True,
)

OUT_DIR = "out/bake"
# Debug PNGs written by `--png` into out_dir/DEBUG_DIR (see core/debug.py); their names don't
# include the mesh.
DEBUG_DIR = "debug"
DEBUG_PNGS = ("depth_axis*_hit*.png", "albedo_axis*_hit*.png", "normal_axis*_hit*.png")


@app.command()
def bake(
    mesh_path: Path = typer.Argument(..., help="Mesh to bake (OBJ etc.)."),
    out_dir: Path = typer.Option(
        OUT_DIR, help="Directory for the bake cache (debug PNGs go in its debug/ subfolder)."
    ),
    res: int = typer.Option(1024, min=1, help="Texels per side."),
    max_hits: int = typer.Option(4, min=1, max=4),
    png: bool = typer.Option(
        False, help="Debug: also save each axis and layer as a PNG in --out-dir/debug."
    ),
):
    """Bake depth layers per axis and save the .npz cache used by `view`."""
    from ..core.bake import bake as bake_layers  # aliased: this function is `bake`
    from ..core.cache import save_bake
    from ..core.mesh import Mesh

    layers = bake_layers(Mesh(mesh_path), resolution=res, max_hits=max_hits)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / f"{mesh_path.stem}.npz"  # `nrelief view` looks for this name
    save_bake(layers, cache)
    typer.echo(f"saved {cache}")

    if png:
        from ..core.debug import export_png

        debug_dir = out_dir / DEBUG_DIR
        saved = export_png(layers, debug_dir)
        typer.echo(f"saved {saved} debug images to {debug_dir}")


@app.command()
def clear(
    mesh_path: Path | None = typer.Argument(
        None, help="Only clear this mesh's .npz (default: every .npz and debug PNG)."
    ),
    out_dir: Path = typer.Option(OUT_DIR, help="Directory the bake wrote to."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask to confirm."),
):
    """Delete baked artifacts from --out-dir (lists them and asks first)."""
    if mesh_path is not None:
        files = [out_dir / f"{mesh_path.stem}.npz"]
    else:
        files = list(out_dir.glob("*.npz"))
        files += [f for pattern in DEBUG_PNGS for f in (out_dir / DEBUG_DIR).glob(pattern)]
    remove_outputs(files, out_dir, yes)
