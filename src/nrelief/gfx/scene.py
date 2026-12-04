from __future__ import annotations

from enum import Enum
from pathlib import Path

import numpy as np
import slangpy as spy
from slangpy import math as sm

from ..bake.core import bake
from .camera import OrbitCamera
from .mesh import Mesh

SHADERS_DIR = Path(__file__).parents[3] / "shaders"
SHADER_PROGRAM_ENTRYPOINT = "gfx.slang"
RELIEF_LINEAR_STEPS = 256
RELIEF_RESOLUTION = 1024
RELIEF_HITS = 4
COLOR_FORMAT = spy.Format.bgra8_unorm_srgb
DEPTH_STENCIL_FORMAT = spy.Format.d32_float_s8_uint
PROFILE_FULL = 99  # profileStage value that runs the whole relief shader
STAT_COUNT = 9  # must match STAT_COUNT in shaders/relief.slang


class RenderMode(Enum):
    # Values must match `enum RenderMode` in shaders/definitions.slang.
    RELIEF = 0
    STANDARD = 1
    NEURAL = 2


def box_vertices(lo, hi) -> np.ndarray:
    """36 vertices (12 triangles, counter-clockwise seen from outside) of the box [lo, hi],
    in the mesh vertex layout pos(3) nrm(3) uv(2); normal and uv are unused (zero)."""
    c = np.array(
        [[hi[a] if (i >> a) & 1 else lo[a] for a in range(3)] for i in range(8)], dtype=np.float32
    )
    quads = [
        (0, 4, 6, 2),
        (1, 3, 7, 5),  # -X, +X
        (0, 1, 5, 4),
        (2, 6, 7, 3),  # -Y, +Y
        (0, 2, 3, 1),
        (4, 5, 7, 6),
    ]  # -Z, +Z
    idx = [i for a, b, cc, d in quads for i in (a, b, cc, a, cc, d)]
    return np.ascontiguousarray(np.hstack([c[idx], np.zeros((36, 5), np.float32)]))


def create_relief_textures(
    device: spy.Device, relief_data: list[dict]
) -> tuple[spy.Texture, spy.Texture, spy.Texture]:
    """Upload a bake (bake.core.bake / load_bake) as the depth, color and normal texture arrays
    the relief shaders read (see shaders/relief.slang and gfx.slang)."""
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
        height=resolution,
        width=resolution,
        array_length=3,
        usage=spy.TextureUsage.shader_resource,
    )
    color_maps = device.create_texture(
        type=spy.TextureType.texture_2d_array,
        format=spy.Format.rgba8_unorm_srgb,
        height=resolution,
        width=resolution,
        array_length=3 * RELIEF_HITS,
        usage=spy.TextureUsage.shader_resource,
    )
    # Normais: dado linear, não sRGB.
    normal_maps = device.create_texture(
        type=spy.TextureType.texture_2d_array,
        format=spy.Format.rgba8_unorm,
        height=resolution,
        width=resolution,
        array_length=3 * RELIEF_HITS,
        usage=spy.TextureUsage.shader_resource,
    )

    for i in range(3):
        depth_maps.copy_from_numpy(relief_data[i]["depth"], layer=i)

        # Albedo (res, res, max_hits, 4): uma camada do array por (eixo, hit).
        albedo = relief_data[i]["albedo"]
        if albedo is not None:
            for k in range(albedo.shape[2]):
                color_maps.copy_from_numpy(
                    np.ascontiguousarray(albedo[:, :, k]), layer=i * RELIEF_HITS + k
                )

        normal = relief_data[i]["normal"]
        for k in range(normal.shape[2]):
            normal_maps.copy_from_numpy(
                np.ascontiguousarray(normal[:, :, k]), layer=i * RELIEF_HITS + k
            )
    return depth_maps, color_maps, normal_maps


def create_device(net_meta: dict | None = None, **kwargs) -> spy.Device:
    """A device whose shaders are compiled for the network described by `net_meta` (meta.json of
    network.gpu.load_gpu_weights): its sizes are compile-time defines of shaders/neural.slang.
    A ReliefScene with a network must be created on such a device."""
    from ..network.gpu import shader_defines

    defines = shader_defines(net_meta) if net_meta is not None else {}
    return spy.Device(compiler_options={"defines": defines}, **kwargs)


class ReliefScene:
    """Device-side state shared by the viewer and the profiler: mesh and box buffers, baked
    relief textures, pipelines, and the shader parameter binding."""

    def __init__(
        self,
        device: spy.Device,
        obj_path: Path,
        resolution: int = RELIEF_RESOLUTION,
        color_format: spy.Format = COLOR_FORMAT,
        relief_data: list[dict] | None = None,
        net: tuple[np.ndarray, dict] | None = None,
    ):
        """`relief_data`: a pre-computed bake (bake.core.load_bake); if None, bake `obj_path` now
        at `resolution`. `net`: (weights, meta) from network.gpu.load_gpu_weights, enabling
        RenderMode.NEURAL; without it that mode is unavailable. With a network, `device` must
        come from create_device(meta) so the shader is compiled for its sizes."""
        self.device = device
        program = device.load_program(
            str(SHADERS_DIR / SHADER_PROGRAM_ENTRYPOINT), ["vertexMain", "fragmentMain"]
        )

        mesh = Mesh(obj_path)
        if relief_data is None:
            relief_data = bake(mesh=mesh, max_hits=RELIEF_HITS, resolution=resolution)
        self.depth_maps, self.color_maps, self.normal_maps = create_relief_textures(
            device, relief_data
        )

        # Vertices stay in object space (the mesh's own coordinates); model places the object in
        # the world. Identity for now: object space == world space.
        self.model_mat = spy.float4x4.identity()
        self.model_inv_mat = sm.inverse(self.model_mat)
        self.normal_mat = sm.transpose(self.model_inv_mat)

        self.vertex_count = len(mesh.verts)
        self.vbuf = device.create_buffer(usage=spy.BufferUsage.vertex_buffer, data=mesh.verts)

        # Mesh bounding box in object space: the same box the bake normalizes into [0, 1]^3.
        self.lo, self.hi = mesh.pos.min(axis=0), mesh.pos.max(axis=0)
        self.box_min = spy.float3(*self.lo.tolist())
        self.box_max = spy.float3(*self.hi.tolist())

        if mesh.albedo is None:
            raise ValueError(f"{obj_path}: mesh has no albedo (color) texture")
        self.color_tex = device.create_texture(
            format=spy.Format.rgba8_unorm_srgb,  # color data -> sRGB
            width=mesh.albedo.shape[1],
            height=mesh.albedo.shape[0],
            usage=spy.TextureUsage.shader_resource,
            data=mesh.albedo,
        )
        self.sampler = device.create_sampler()  # linear filtering, wrap addressing

        # Neural relief network (shaders/neural.slang). Without one, a 1-float placeholder keeps
        # the buffer bound (NEURAL isn't in available_modes() then).
        self.has_net = net is not None
        weights, meta = net if net is not None else (np.zeros(1, np.float32), None)
        if meta is not None:
            from ..network.gpu import shader_defines

            defines = dict(device.desc.compiler_options.defines)
            if any(defines.get(k) != v for k, v in shader_defines(meta).items()):
                raise ValueError(
                    "device shaders are not compiled for this network: create the device with "
                    "gfx.scene.create_device(meta)"
                )
        self.net_weights = device.create_buffer(
            element_count=len(weights),
            struct_size=4,
            usage=spy.BufferUsage.shader_resource,
            data=np.ascontiguousarray(weights, dtype=np.float32),
        )

        # Profiling counters (see STAT_* in gfx.slang); only written when profileCounters != 0.
        self.stats = device.create_buffer(
            element_count=STAT_COUNT,
            struct_size=4,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
            data=np.zeros(STAT_COUNT, dtype=np.uint32),
        )

        input_layout = device.create_input_layout(
            input_elements=[
                {
                    "semantic_name": "POSITION",
                    "semantic_index": 0,
                    "format": spy.Format.rgb32_float,
                    "offset": 0,
                    "buffer_slot_index": 0,
                },
                {
                    "semantic_name": "NORMAL",
                    "semantic_index": 0,
                    "format": spy.Format.rgb32_float,
                    "offset": 12,
                    "buffer_slot_index": 0,
                },
                {
                    "semantic_name": "TEXCOORD",
                    "semantic_index": 0,
                    "format": spy.Format.rg32_float,
                    "offset": 24,
                    "buffer_slot_index": 0,
                },
            ],
            vertex_streams=[{"stride": 32, "slot_class": spy.InputSlotClass.per_vertex}],
        )

        # Relief: a bounding box da malha é a geometria proxy; o shader marcha o raio dentro dela.
        # Mesmo programa e layout de vértice da malha; muda só o culling.
        box = box_vertices(self.lo, self.hi)
        self.box_vertex_count = len(box)
        self.box_vbuf = device.create_buffer(usage=spy.BufferUsage.vertex_buffer, data=box)
        depth_stencil = {
            "format": DEPTH_STENCIL_FORMAT,
            "depth_test_enable": True,
            "depth_write_enable": True,
            "depth_func": spy.ComparisonFunc.less,
        }
        self.relief_pipeline = device.create_render_pipeline(
            program=program,
            input_layout=input_layout,
            targets=[{"format": color_format}],
            # Faces de trás: funciona também com a câmera dentro da caixa.
            rasterizer={"cull_mode": spy.CullMode.front, "fill_mode": spy.FillMode.solid},
            depth_stencil=depth_stencil,
        )
        self.pipeline = device.create_render_pipeline(
            program=program,
            input_layout=input_layout,
            targets=[{"format": color_format}],
            rasterizer={"cull_mode": spy.CullMode.back, "fill_mode": spy.FillMode.solid},
            depth_stencil=depth_stencil,
        )

    def available_modes(self) -> list[RenderMode]:
        return [m for m in RenderMode if m != RenderMode.NEURAL or self.has_net]

    def make_camera(self) -> OrbitCamera:
        """Camera orbiting the center of the mesh bounding box (world space)."""
        return OrbitCamera(
            target=(self.lo + self.hi) / 2.0,
            radius=float(np.linalg.norm(self.hi - self.lo)) / 2.0,
        )

    def draw_args(self, rmode: RenderMode) -> tuple[spy.RenderPipeline, spy.Buffer, int]:
        match rmode:
            case RenderMode.STANDARD:
                return self.pipeline, self.vbuf, self.vertex_count
            case RenderMode.RELIEF | RenderMode.NEURAL:
                return self.relief_pipeline, self.box_vbuf, self.box_vertex_count

    def render_pass_desc(
        self, color_tex: spy.Texture, depth_tex: spy.Texture
    ) -> spy.RenderPassDescDict:
        return {
            "color_attachments": [
                {
                    "load_op": spy.LoadOp.clear,
                    "store_op": spy.StoreOp.store,
                    "clear_value": [0.5, 0.5, 1.0, 1.0],
                    "view": color_tex.create_view({}),
                }
            ],
            "depth_stencil_attachment": {
                "depth_clear_value": 1.0,
                "depth_load_op": spy.LoadOp.clear,
                "view": depth_tex.create_view({}),
            },
        }

    def draw(
        self,
        encoder: spy.CommandEncoder,
        color_tex: spy.Texture,
        depth_tex: spy.Texture,
        rmode: RenderMode,
        camera: OrbitCamera,
        linear_steps: int = RELIEF_LINEAR_STEPS,
        profile_stage: int = PROFILE_FULL,
        profile_counters: bool = False,
    ) -> None:
        w, h = color_tex.width, color_tex.height
        pipeline, vbuf, count = self.draw_args(rmode)
        with encoder.begin_render_pass(self.render_pass_desc(color_tex, depth_tex)) as rp:
            cursor = spy.ShaderCursor(rp.bind_pipeline(pipeline))
            cursor.rmode = rmode.value
            cursor.model = self.model_mat
            cursor.view = camera.view()
            cursor.proj = camera.proj(w / h)
            cursor.normal = self.normal_mat
            cursor.colorTex = self.color_tex
            cursor.samp = self.sampler
            cursor.camPos = sm.mul(self.model_inv_mat, spy.float4(camera.eye, 1.0)).xyz
            cursor.boxMin = self.box_min
            cursor.boxMax = self.box_max
            cursor.linearSteps = linear_steps
            cursor.depthMaps = self.depth_maps
            cursor.colorMaps = self.color_maps
            cursor.normalMaps = self.normal_maps
            cursor.profileStage = profile_stage
            cursor.profileCounters = 1 if profile_counters else 0
            cursor.stats = self.stats
            cursor.netWeights = self.net_weights

            rp.set_render_state(
                {
                    "vertex_buffers": [{"buffer": vbuf}],
                    "viewports": [spy.Viewport.from_size(w, h)],
                    "scissor_rects": [spy.ScissorRect.from_size(w, h)],
                }
            )
            rp.draw({"vertex_count": count})
