"""Window that renders the Slang relief network (shaders/neuralshading.slang: renderHit + shade
compute kernels) and optionally trains it live, so the shape forms while you watch.

Two devices: the window's graphics device draws; training (live/train.py) runs on a CUDA device
shared with PyTorch. After each frame's training steps the weights are copied across through the
CPU (a few KB to ~190 KB)."""

import time

import numpy as np
import slangpy as spy
from slangpy import math as sm

from ..gfx.camera import OrbitCamera
from .net import SHADER, create_device

TITLE = "Neural Relief (live)"
INITIAL_WIDTH = 800
INITIAL_HEIGHT = 600
SURFACE_FORMAT = spy.Format.bgra8_unorm_srgb
TRAIN_BUDGET_S = 0.015  # training time per frame, keeps the window responsive
LOG_EVERY_S = 1.0
VIEW_MODES = ("shaded", "normals", "depth")  # viewMode in neuralshading.slang


class LiveViewer(spy.AppWindow):
    def __init__(self, app: spy.App, weights: np.ndarray, box_min, box_max, trainer=None,
                 save_dir=None):
        super().__init__(
            app, width=INITIAL_WIDTH, height=INITIAL_HEIGHT, title=TITLE,
            surface_format=SURFACE_FORMAT,
        )
        self.trainer, self.save_dir = trainer, save_dir
        self.training = trainer is not None
        self.view_mode = 0

        self.hit_kernel, self.shade_kernel = (
            self.device.create_compute_kernel(self.device.load_program(SHADER, [entry]))
            for entry in ("renderHit", "shade")
        )
        self.weights = self.device.create_buffer(
            element_count=len(weights),
            struct_size=4,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.copy_destination,
            data=np.ascontiguousarray(weights, np.float32),
        )

        lo, hi = np.asarray(box_min, np.float32), np.asarray(box_max, np.float32)
        self.box_min, self.box_max = spy.float3(*lo.tolist()), spy.float3(*hi.tolist())
        self.camera = OrbitCamera(target=(lo + hi) / 2.0, radius=float(np.linalg.norm(hi - lo)) / 2.0)
        self.dragging, self.last_pos = False, (0.0, 0.0)

        self.hit_tex = self.out_tex = None
        self.last_log, self.log_steps = time.perf_counter(), 0
        self._print_help()

    # --- frame ---------------------------------------------------------------------------------
    def render(self, ctx: spy.AppWindow.RenderContext):
        if self.training:
            self._train_some()

        surface = ctx.surface_texture
        w, h = surface.width, surface.height
        self._ensure_textures(w, h)
        vars = {
            "netWeights": self.weights,
            "invViewProj": sm.inverse(self.camera.view_proj(w / h)),
            "camPos": self.camera.eye,
            "boxMin": self.box_min,
            "boxMax": self.box_max,
            "viewMode": self.view_mode,
            "hitTex": self.hit_tex,
            "outTex": self.out_tex,
        }
        enc = ctx.command_encoder
        self.hit_kernel.dispatch(thread_count=[w, h, 1], vars=vars, command_encoder=enc)
        self.shade_kernel.dispatch(thread_count=[w, h, 1], vars=vars, command_encoder=enc)
        enc.blit(surface, self.out_tex)

    def _train_some(self):
        start = time.perf_counter()
        steps = 0
        while time.perf_counter() - start < TRAIN_BUDGET_S:
            self.trainer.step()
            steps += 1
        self.weights.copy_from_numpy(self.trainer.net.weights())  # also waits for the steps
        self.log_steps += steps

        now = time.perf_counter()
        if now - self.last_log >= LOG_EVERY_S:
            rate = self.log_steps / (now - self.last_log)
            print(f"step {self.trainer.steps:6d}  loss {self.trainer.last_loss:.4f}  "
                  f"{rate:.1f} steps/s")
            self.last_log, self.log_steps = now, 0

    def _ensure_textures(self, w: int, h: int):
        if self.out_tex is not None and (self.out_tex.width, self.out_tex.height) == (w, h):
            return
        usage = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access
        self.hit_tex = self.device.create_texture(
            format=spy.Format.rgba32_float, width=w, height=h, usage=usage
        )
        self.out_tex = self.device.create_texture(
            format=spy.Format.rgba16_float, width=w, height=h, usage=usage
        )

    # --- input ---------------------------------------------------------------------------------
    def _print_help(self):
        keys = "drag: rotate, scroll: zoom, D: shaded/normals/depth"
        if self.trainer is not None:
            keys += ", Space: pause/resume training, S: save"
        print(keys)

    def on_keyboard_event(self, event: spy.KeyboardEvent):
        if event.type != spy.KeyboardEventType.key_press:
            return
        if event.key == spy.KeyCode.d:
            self.view_mode = (self.view_mode + 1) % len(VIEW_MODES)
            print(f"view: {VIEW_MODES[self.view_mode]}")
        elif event.key == spy.KeyCode.space and self.trainer is not None:
            self.training = not self.training
            self.last_log, self.log_steps = time.perf_counter(), 0
            print("training resumed" if self.training else "training paused")
        elif event.key == spy.KeyCode.s and self.trainer is not None and self.save_dir:
            metrics = self.trainer.evaluate()
            self.trainer.save(self.save_dir, metrics)
            print(f"saved {self.save_dir} (step {self.trainer.steps}, "
                  f"val hit acc {100 * metrics['hit_accuracy']:.2f}%)")

    def on_mouse_event(self, event: spy.MouseEvent):
        if event.type == spy.MouseEventType.button_down and event.button == spy.MouseButton.left:
            self.dragging, self.last_pos = True, (event.pos.x, event.pos.y)
        elif event.type == spy.MouseEventType.button_up and event.button == spy.MouseButton.left:
            self.dragging = False
        elif event.type == spy.MouseEventType.move and self.dragging:
            x, y = event.pos.x, event.pos.y
            self.camera.rotate(x - self.last_pos[0], y - self.last_pos[1])
            self.last_pos = (x, y)
        elif event.type == spy.MouseEventType.scroll:
            self.camera.zoom(event.scroll.y)


def run(config: dict, weights: np.ndarray, box_min, box_max, trainer=None, save_dir=None):
    """Open the window (blocks until it is closed)."""
    app = spy.App(device=create_device(config))
    LiveViewer(app, weights, box_min, box_max, trainer=trainer, save_dir=save_dir)
    app.run()
