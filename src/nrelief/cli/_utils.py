"""Helpers shared by the CLI commands (not a command itself)."""

import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import typer


def warn_deprecated(command: str) -> None:
    """Tell the user `command` is deprecated (it still runs)."""
    typer.secho(
        f"warning: `nrelief {command}` is deprecated: it still works but is no longer developed",
        fg=typer.colors.YELLOW, err=True,
    )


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


@contextmanager
def elapsed(label: str, every: float = 10.0) -> Iterator[None]:
    """Show a live timer while the block runs, for steps with no progress to report (e.g. shader
    compilation): on a terminal `label... 12s` updated in place, otherwise one line every `every`
    seconds. Prints the total when done."""
    start = time.perf_counter()
    done = threading.Event()
    tty = sys.stderr.isatty()

    def tick() -> None:
        while not done.wait(0.5 if tty else every):
            t = time.perf_counter() - start
            if tty:
                sys.stderr.write(f"\r{label}... {t:.0f}s")
            else:
                sys.stderr.write(f"{label}... {t:.0f}s\n")
            sys.stderr.flush()

    thread = threading.Thread(target=tick, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
        end = "\r" if tty else ""
        sys.stderr.write(f"{end}{label}: {time.perf_counter() - start:.1f}s\n")
        sys.stderr.flush()
