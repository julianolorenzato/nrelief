"""Interactive SlangPy window for the relief scene (`nrelief view`)."""

from pathlib import Path

import slangpy as spy

from .window import Viewer

__all__ = ["Viewer", "run"]


def run(obj_path: Path):
    app = spy.App()
    _ = Viewer(app, obj_path=obj_path)
    app.run()
