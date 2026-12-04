from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import slangpy as spy
from slangpy import math as sm

from ..bake.core import bake
from ..gfx.camera import OrbitCamera
from ..gfx.mesh import Mesh
from ..infra import SHADER_PROGRAM_ENTRYPOINT, SHADERS_DIR

TITLE = "Neural Relief Mapping"
INITIAL_WIDTH = 800
INITIAL_HEIGHT = 600

DEPTH_STENCIL_FORMAT = spy.Format.d32_float_s8_uint
RELIEF_HITS = 4
RELIEF_LINEAR_STEPS = 256
RELIEF_RESOLUTION = 1024


class RenderMode(Enum):
    # Values must match `enum RenderMode` in shaders/definitions.slang.
    RELIEF = 0
    STANDARD = 1
    NEURAL = 2


@dataclass
class DragState:
    active: bool = False
    last_pos: tuple[float, float] = (0.0, 0.0)


def _box_vertices(lo, hi) -> np.ndarray:
    """36 vertices (12 triangles, CCW from outside) of box [lo, hi], layout pos(3) nrm(3) uv(2)."""
    c = np.array(
        [[hi[a] if (i >> a) & 1 else lo[a] for a in range(3)] for i in range(8)], dtype=np.float32
    )
    quads = [
        (0, 4, 6, 2), (1, 3, 7, 5),
        (0, 1, 5, 4), (2, 6, 7, 3),
        (0, 2, 3, 1), (4, 5, 7, 6),
    ]
    idx = [i for a, b, cc, d in quads for i in (a, b, cc, a, cc, d)]
    return np.ascontiguousarray(np.hstack([c[idx], np.zeros((36, 5), np.float32)]))


def _upload_relief_textures(
    device: spy.Device, relief_data: list[dict]
) -> tuple[spy.Texture, spy.Texture, spy.Texture]:
    depth0 = relief_data[0]["depth"]
    resolution = depth0.shape[0]
    if depth0.shape[2] != RELIEF_HITS:
        raise ValueError(
            f"bake has {depth0.shape[2]} hits per texel, the shader needs {RELIEF_HITS}: "
            f"re-bake with --max-hits {RELIEF_HITS}"
        )
    depth_maps = device.create_texture(
        type=spy.TextureType.texture_2d_array,
        format=spy.Format.rgba32_float,
        width=resolution, height=resolution,
        array_length=3,
        usage=spy.TextureUsage.shader_resource,
    )
    color_maps = device.create_texture(
        type=spy.TextureType.texture_2d_array,
        format=spy.Format.rgba8_unorm_srgb,
        width=resolution, height=resolution,
        array_length=3 * RELIEF_HITS,
        usage=spy.TextureUsage.shader_resource,
    )
    normal_maps = device.create_texture(
        type=spy.TextureType.texture_2d_array,
        format=spy.Format.rgba8_unorm,
        width=resolution, height=resolution,
        array_length=3 * RELIEF_HITS,
        usage=spy.TextureUsage.shader_resource,
    )
    for i in range(3):
        depth_maps.copy_from_numpy(relief_data[i]["depth"], layer=i)
        albedo = relief_data[i]["albedo"]
        if albedo is not None:
            for k in range(albedo.shape[2]):
                color_maps.copy_from_numpy(np.ascontiguousarray(albedo[:, :, k]), layer=i * RELIEF_HITS + k)
        normal = relief_data[i]["normal"]
        for k in range(normal.shape[2]):
            normal_maps.copy_from_numpy(np.ascontiguousarray(normal[:, :, k]), layer=i * RELIEF_HITS + k)
    return depth_maps, color_maps, normal_maps


class Viewer(spy.AppWindow):
    def __init__(
        self,
        app,
        obj_path: Path,
        relief_data: list[dict],
        net: tuple[np.ndarray, dict] | None = None,
    ):
        super().__init__(app, width=INITIAL_WIDTH, height=INITIAL_HEIGHT, title=TITLE)
        self._obj_path = obj_path
        self._relief_data = relief_data
        self._net = net
        self.rmode = RenderMode.STANDARD
        self.drag = DragState()
        self._ready = False

    def _init_scene(self, color_format: spy.Format) -> None:
        device = self.device
        # Without a network, a 1-float placeholder keeps netWeights bound (Neural unavailable).
        weights = self._net[0] if self._net is not None else np.zeros(1, np.float32)

        self._program = device.load_program(
            str(SHADERS_DIR / SHADER_PROGRAM_ENTRYPOINT), ["vertexMain", "fragmentMain"]
        )

        mesh = Mesh(self._obj_path)
        relief_data = self._relief_data or bake(mesh=mesh, max_hits=RELIEF_HITS, resolution=RELIEF_RESOLUTION)
        self._depth_maps, self._color_maps, self._normal_maps = _upload_relief_textures(device, relief_data)

        self._model_mat = spy.float4x4.identity()
        self._model_inv_mat = sm.inverse(self._model_mat)
        self._normal_mat = sm.transpose(self._model_inv_mat)

        self._vertex_count = len(mesh.verts)
        self._vbuf = device.create_buffer(usage=spy.BufferUsage.vertex_buffer, data=mesh.verts)

        lo, hi = mesh.pos.min(axis=0), mesh.pos.max(axis=0)
        self._box_min = spy.float3(*lo.tolist())
        self._box_max = spy.float3(*hi.tolist())

        if mesh.albedo is None:
            raise ValueError(f"{self._obj_path}: mesh has no albedo (color) texture")
        self._color_tex = device.create_texture(
            format=spy.Format.rgba8_unorm_srgb,
            width=mesh.albedo.shape[1], height=mesh.albedo.shape[0],
            usage=spy.TextureUsage.shader_resource,
            data=mesh.albedo,
        )
        self._sampler = device.create_sampler()

        self._has_net = self._net is not None
        self._net_weights = device.create_buffer(
            element_count=len(weights),
            struct_size=4,
            usage=spy.BufferUsage.shader_resource,
            data=np.ascontiguousarray(weights, dtype=np.float32),
        )

        STAT_COUNT = 9  # must match STAT_COUNT in shaders/relief.slang
        self._stats = device.create_buffer(
            element_count=STAT_COUNT,
            struct_size=4,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
            data=np.zeros(STAT_COUNT, dtype=np.uint32),
        )

        input_layout = device.create_input_layout(
            input_elements=[
                {"semantic_name": "POSITION", "semantic_index": 0, "format": spy.Format.rgb32_float, "offset": 0,  "buffer_slot_index": 0},
                {"semantic_name": "NORMAL",   "semantic_index": 0, "format": spy.Format.rgb32_float, "offset": 12, "buffer_slot_index": 0},
                {"semantic_name": "TEXCOORD", "semantic_index": 0, "format": spy.Format.rg32_float,  "offset": 24, "buffer_slot_index": 0},
            ],
            vertex_streams=[{"stride": 32, "slot_class": spy.InputSlotClass.per_vertex}],
        )

        box = _box_vertices(lo, hi)
        self._box_vertex_count = len(box)
        self._box_vbuf = device.create_buffer(usage=spy.BufferUsage.vertex_buffer, data=box)

        depth_stencil = {
            "format": DEPTH_STENCIL_FORMAT,
            "depth_test_enable": True,
            "depth_write_enable": True,
            "depth_func": spy.ComparisonFunc.less,
        }
        self._relief_pipeline = device.create_render_pipeline(
            program=self._program,
            input_layout=input_layout,
            targets=[{"format": color_format}],
            rasterizer={"cull_mode": spy.CullMode.front, "fill_mode": spy.FillMode.solid},
            depth_stencil=depth_stencil,
        )
        self._pipeline = device.create_render_pipeline(
            program=self._program,
            input_layout=input_layout,
            targets=[{"format": color_format}],
            rasterizer={"cull_mode": spy.CullMode.back, "fill_mode": spy.FillMode.solid},
            depth_stencil=depth_stencil,
        )

        self.camera = OrbitCamera(
            target=(lo + hi) / 2.0,
            radius=float(np.linalg.norm(hi - lo)) / 2.0,
        )
        self.depth_stencil_tex = device.create_texture(
            format=DEPTH_STENCIL_FORMAT,
            width=INITIAL_WIDTH, height=INITIAL_HEIGHT,
            usage=spy.TextureUsage.depth_stencil,
        )
        print(f"render mode: {self.rmode.name.lower()}  (R: next mode)")
        self._ready = True

    def _available_modes(self) -> list[RenderMode]:
        return [m for m in RenderMode if m != RenderMode.NEURAL or self._has_net]

    def render(self, render_context: spy.AppWindow.RenderContext):
        if not self._ready:
            self._init_scene(render_context.surface_texture.format)

        color_tex = render_context.surface_texture
        w, h = color_tex.width, color_tex.height

        match self.rmode:
            case RenderMode.STANDARD:
                pipeline, vbuf, count = self._pipeline, self._vbuf, self._vertex_count
            case RenderMode.RELIEF | RenderMode.NEURAL:
                pipeline, vbuf, count = self._relief_pipeline, self._box_vbuf, self._box_vertex_count

        render_pass = {
            "color_attachments": [{
                "load_op": spy.LoadOp.clear,
                "store_op": spy.StoreOp.store,
                "clear_value": [0.5, 0.5, 1.0, 1.0],
                "view": color_tex.create_view({}),
            }],
            "depth_stencil_attachment": {
                "depth_clear_value": 1.0,
                "depth_load_op": spy.LoadOp.clear,
                "view": self.depth_stencil_tex.create_view({}),
            },
        }
        with render_context.command_encoder.begin_render_pass(render_pass) as rp:
            cursor = spy.ShaderCursor(rp.bind_pipeline(pipeline))
            cursor.rmode = self.rmode.value
            cursor.model = self._model_mat
            cursor.view = self.camera.view()
            cursor.proj = self.camera.proj(w / h)
            cursor.normal = self._normal_mat
            cursor.colorTex = self._color_tex
            cursor.samp = self._sampler
            cursor.camPos = sm.mul(self._model_inv_mat, spy.float4(self.camera.eye, 1.0)).xyz
            cursor.boxMin = self._box_min
            cursor.boxMax = self._box_max
            cursor.linearSteps = RELIEF_LINEAR_STEPS
            cursor.depthMaps = self._depth_maps
            cursor.colorMaps = self._color_maps
            cursor.normalMaps = self._normal_maps
            cursor.profileStage = 99  # PROFILE_FULL: run the whole shader
            cursor.profileCounters = 0
            cursor.stats = self._stats
            cursor.netWeights = self._net_weights
            rp.set_render_state({
                "vertex_buffers": [{"buffer": vbuf}],
                "viewports": [spy.Viewport.from_size(w, h)],
                "scissor_rects": [spy.ScissorRect.from_size(w, h)],
            })
            rp.draw({"vertex_count": count})

    def on_keyboard_event(self, event: spy.KeyboardEvent):
        if self._ready and event.type == spy.KeyboardEventType.key_press and event.key == spy.KeyCode.r:
            modes = self._available_modes()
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
        if not self._ready:
            return
        self.depth_stencil_tex = self.device.create_texture(
            format=DEPTH_STENCIL_FORMAT,
            width=width, height=height,
            usage=spy.TextureUsage.depth_stencil,
        )
