"""Offscreen rendering for the benchmark: GPU timing of a draw, frame readback and work counters."""

import time

import numpy as np
import slangpy as spy

from ..gfx.camera import OrbitCamera
from ..gfx.scene import (
    COLOR_FORMAT,
    DEPTH_STENCIL_FORMAT,
    PROFILE_FULL,
    RELIEF_LINEAR_STEPS,
    STAT_COUNT,
    ReliefScene,
    RenderMode,
)

WARMUP_SECONDS = 0.5  # minimum untimed drawing before each measurement (see time_draw)


class Renderer:
    """Color and depth targets of one size, shared by every scene drawn on `device`."""

    def __init__(self, device: spy.Device, width: int, height: int):
        self.device = device
        self.color = device.create_texture(
            format=COLOR_FORMAT,
            width=width,
            height=height,
            usage=spy.TextureUsage.render_target | spy.TextureUsage.copy_source,
        )
        self.depth = device.create_texture(
            format=DEPTH_STENCIL_FORMAT,
            width=width,
            height=height,
            usage=spy.TextureUsage.depth_stencil,
        )

    def time_draw(
        self,
        scene: ReliefScene,
        camera: OrbitCamera,
        rmode: RenderMode,
        frames: int,
        warmup: int,
        steps: int = RELIEF_LINEAR_STEPS,
        stage: int = PROFILE_FULL,
    ) -> np.ndarray:
        """GPU time in ms of each of `frames` draws, after at least `warmup` untimed ones and
        WARMUP_SECONDS of untimed drawing. One submission per frame, so a slow mode never trips
        the GPU watchdog."""
        def draw(i: int | None) -> None:
            enc = self.device.create_command_encoder()
            if i is not None:
                enc.write_timestamp(pool, 2 * i)
            scene.draw(enc, self.color, self.depth, rmode, camera, steps, stage)
            if i is not None:
                enc.write_timestamp(pool, 2 * i + 1)
            self.device.submit_command_buffer(enc.finish())
            self.device.wait()

        pool = self.device.create_query_pool(spy.QueryType.timestamp, 2 * frames)
        # The GPU lowers its clocks while idle (e.g. during a shader compile) and takes a while to
        # raise them again: a fixed number of warm-up frames can be over before it does.
        start, done = time.perf_counter(), 0
        while done < warmup or time.perf_counter() - start < WARMUP_SECONDS:
            draw(None)
            done += 1
        for i in range(frames):
            draw(i)
        ts = np.asarray(pool.get_timestamp_results(0, 2 * frames), dtype=np.float64)
        return (ts[1::2] - ts[0::2]) * 1e3  # seconds -> ms

    def render(
        self,
        scene: ReliefScene,
        camera: OrbitCamera,
        rmode: RenderMode,
        steps: int = RELIEF_LINEAR_STEPS,
        counters: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One frame as (H, W, 3) uint8 RGB (sRGB-encoded, as displayed) and, with `counters`,
        the shader's work counters (STAT_* in shaders/relief.slang) for that frame."""
        enc = self.device.create_command_encoder()
        if counters:
            enc.clear_buffer(scene.stats)
        scene.draw(
            enc, self.color, self.depth, rmode, camera, steps, PROFILE_FULL,
            profile_counters=counters,
        )
        self.device.submit_command_buffer(enc.finish())
        self.device.wait()
        stats = scene.stats.to_numpy().view(np.uint32)[:STAT_COUNT].astype(np.int64)
        return self._read_color(), stats

    def background(self, scene: ReliefScene) -> np.ndarray:
        """The RGB value of a cleared, empty frame: pixels with it show no object."""
        enc = self.device.create_command_encoder()
        with enc.begin_render_pass(scene.render_pass_desc(self.color, self.depth)):
            pass
        self.device.submit_command_buffer(enc.finish())
        self.device.wait()
        return self._read_color()[0, 0].copy()

    def _read_color(self) -> np.ndarray:
        bgra = self.color.to_numpy()  # COLOR_FORMAT is BGRA
        return np.ascontiguousarray(bgra[..., [2, 1, 0]])
