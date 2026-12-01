"""Interactive SlangPy window for the relief scene (`nrelief view`)."""

from pathlib import Path

from ..paths import bake_cache
from .setup import check_setup

__all__ = ["run"]


def run(obj_path: Path, model_dir: Path, bake_dir: Path) -> int:
    """Open the viewer if `train` and `bake` were run; return the process exit code."""
    ok, report = check_setup(obj_path, model_dir, bake_dir)
    print(report)
    if not ok:
        return 1

    # Heavy imports only once the setup check has passed.
    import slangpy as spy

    from ..gfx.bake import load_bake
    from .window import Viewer

    app = spy.App()
    _ = Viewer(app, obj_path=obj_path, relief_data=load_bake(bake_cache(bake_dir, obj_path)))
    app.run()
    return 0
