"""Relief textures shared by the renderers and the dataset kernel (shaders/relief.slang)."""

import numpy as np
import slangpy as spy

RELIEF_HITS = 4  # hits per texel; must match HITS in shaders/relief.slang
PROFILE_FULL = 99  # profileStage value that runs the whole relief shader


def create_relief_textures(
    device: spy.Device, relief_data: list[dict]
) -> tuple[spy.Texture, spy.Texture, spy.Texture]:
    """Upload a bake (core.bake.bake / core.cache.load_bake) as the depth, color and normal texture arrays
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
