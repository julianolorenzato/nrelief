"""Helpers shared by the CLI commands (not a command itself)."""

from pathlib import Path

import typer


def remove_outputs(files: list[Path], out_dir: Path, yes: bool) -> None:
    """List the existing `files`, ask for confirmation (unless `yes`) and delete them.

    Only these files are deleted, never a whole directory: afterwards, the directories that held
    them (e.g. out_dir/debug) and `out_dir` itself are removed only if they are left empty.
    """
    files = sorted(f for f in set(files) if f.is_file())
    if not files:
        typer.echo(f"nothing to clean in {out_dir}")
        return

    count = f"{len(files)} file{'s' if len(files) != 1 else ''}"
    typer.echo("\n".join(f"  {f}" for f in files))
    if not yes:
        typer.confirm(f"delete {count}?", abort=True)
    for f in files:
        f.unlink()
    typer.echo(f"deleted {count}")

    # Deepest first, so out_dir/debug goes before out_dir; never above out_dir.
    dirs = {f.parent for f in files if f.parent.is_relative_to(out_dir)} | {out_dir}
    for d in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
            typer.echo(f"removed empty {d}")
