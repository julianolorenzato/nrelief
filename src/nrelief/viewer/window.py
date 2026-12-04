from dataclasses import dataclass
from pathlib import Path

import numpy as np
import slangpy as spy

from ..gfx.scene import COLOR_FORMAT, DEPTH_STENCIL_FORMAT, ReliefScene, RenderMode

TITLE = "Neural Relief Mapping"
INITIAL_WIDTH = 800
INITIAL_HEIGHT = 600


@dataclass
class DragState:
    """Mouse-drag state used to rotate the camera."""

    active: bool = False
    last_pos: tuple[float, float] = (0.0, 0.0)


class Viewer(spy.AppWindow):
    def __init__(
        self,
        app,
        obj_path: Path,
        relief_data: list[dict],
        net: tuple[np.ndarray, dict] | None = None,
    ):
        super().__init__(
            app,
            width=INITIAL_WIDTH,
            height=INITIAL_HEIGHT,
            title=TITLE,
            surface_format=COLOR_FORMAT,
        )

        self.rmode: RenderMode = RenderMode.STANDARD
        self.scene = ReliefScene(
            self.device, obj_path, color_format=COLOR_FORMAT, relief_data=relief_data, net=net
        )
        print(f"render mode: {self.rmode.name.lower()}  (R: next mode)")
        self.camera = self.scene.make_camera()
        self.drag = DragState()

        self.depth_stencil_tex = self.device.create_texture(
            format=DEPTH_STENCIL_FORMAT,
            width=INITIAL_WIDTH,
            height=INITIAL_HEIGHT,
            usage=spy.TextureUsage.depth_stencil,
        )

    def render(self, render_context: spy.AppWindow.RenderContext):
        self.scene.draw(
            render_context.command_encoder,
            render_context.surface_texture,
            self.depth_stencil_tex,
            self.rmode,
            self.camera,
        )

    def on_keyboard_event(self, event: spy.KeyboardEvent):
        if event.type == spy.KeyboardEventType.key_press and event.key == spy.KeyCode.r:
            modes = self.scene.available_modes()
            self.rmode = modes[(modes.index(self.rmode) + 1) % len(modes)]
            print(f"render mode: {self.rmode.name.lower()}")

    def on_mouse_event(self, event: spy.MouseEvent):
        if event.type == spy.MouseEventType.button_down and event.button == spy.MouseButton.left:
            self.drag.active = True
            self.drag.last_pos = (event.pos.x, event.pos.y)
        elif event.type == spy.MouseEventType.button_up and event.button == spy.MouseButton.left:
            self.drag.active = False
        elif event.type == spy.MouseEventType.move and self.drag.active:
            x, y = event.pos.x, event.pos.y
            self.camera.rotate(x - self.drag.last_pos[0], y - self.drag.last_pos[1])
            self.drag.last_pos = (x, y)
        elif event.type == spy.MouseEventType.scroll:
            self.camera.zoom(event.scroll.y)

    def on_resize(self, width, height):
        self.depth_stencil_tex = self.device.create_texture(
            format=DEPTH_STENCIL_FORMAT,
            width=width,
            height=height,
            usage=spy.TextureUsage.depth_stencil,
        )
