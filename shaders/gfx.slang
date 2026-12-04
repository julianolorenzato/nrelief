import definitions;
import relief;
import neural;

import slang.neural;

// Both modes draw geometry in object space (the mesh's own coordinates); `model` maps it to world.
//   Standard: the mesh itself.
//   Relief:   the mesh bounding box [boxMin, boxMax]; per fragment the view ray is marched through
//             it looking for the solid described by the baked depth layers (src/nrelief/bake/core.py).
//   Neural:   same box, but the hit along the ray comes from the network (neural.slang) instead of
//             the search; the rest (layer, texture lookups, shading) is the Relief one.
float4x4 model;
float4x4 view;
float4x4 proj;
float4x4 normal; // inverse transpose of model (only the upper 3x3 is used)
RenderMode rmode;

// Standard
Texture2D colorTex;
SamplerState samp;

// Relief (search globals and functions live in relief.slang).
//   colorMaps (layer = axis * HITS + hit): albedo of that hit.
//   normalMaps (same layers): smooth object-space normal of that hit, RGB = n * 0.5 + 0.5.
float3 camPos;   // camera position in object space
Texture2DArray<float4> colorMaps;
Texture2DArray<float4> normalMaps;

static const float DEPTH_TOLERANCE_TEXELS = 4.0;  // depth gap, in texel widths, still taken as the same surface
static const float3 LIGHT_DIR = normalize(float3(0.5, 1.0, 0.3)); // direction *towards* the light
static const float AMBIENT = 0.15;

[shader("vertex")]
VSOut vertexMain(VSIn in)
{
    VSOut out;
    out.clip = mul(proj, mul(view, mul(model, float4(in.pos, 1.0))));
    out.nrm = mul((float3x3)normal, in.nrm); // world-space normal
    out.uv = in.uv;
    out.objPos = in.pos;
    return out;
}

/// Albedo and object-space normal of `layer` (axis * HITS + hit) at `q`.
///
/// The four nearest texels are blended bilinearly, but only those whose stored hit lies at the
/// depth of `q`: next to a depth discontinuity (a fold, a silhouette) the neighbouring texel
/// belongs to a different surface, and blending it in leaves dark and bright lines along the
/// contour. If no texel qualifies, the nearest one is used as is.
void sampleHit(int layer, float3 q, out float3 albedo, out float3 nrm)
{
    int axis = layer / HITS;
    int hit = layer % HITS;
    uint w, h, layers;
    depthMaps.GetDimensions(w, h, layers);
    int2 size = int2(w, h);
    float2 st = float2(q[(axis + 1) % 3], q[(axis + 2) % 3]) * float2(size) - 0.5;
    int2 base = int2(floor(st));
    float2 f = st - float2(base);
    float tol = DEPTH_TOLERANCE_TEXELS / float(w);

    float3 c = float3(0.0);
    float3 n = float3(0.0);
    float total = 0.0;
    uint accepted = 0;
    for (int j = 0; j < 4; j++)
    {
        int2 o = int2(j & 1, j >> 1);
        int2 p = clamp(base + o, int2(0), size - 1);
        float wt = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
        float d = depthMaps.Load(int4(p, axis, 0))[hit];
        if (wt <= 0.0 || !(abs(d - q[axis]) <= tol)) // also rejects inf (no hit)
            continue;
        c += wt * colorMaps.Load(int4(p, layer, 0)).rgb;
        n += wt * (normalMaps.Load(int4(p, layer, 0)).rgb * 2.0 - 1.0);
        total += wt;
        accepted++;
    }
    count(STAT_SAMPLE_HITS, 1);
    count(STAT_SAMPLE_TEXELS, accepted);
    count(STAT_SAMPLE_FALLBACK, total > 0.0 ? 0 : 1);
    if (total > 0.0)
    {
        albedo = c / total;
        nrm = normalize(n);
    }
    else
    {
        int2 p = texelOf(axis, q);
        albedo = colorMaps.Load(int4(p, layer, 0)).rgb;
        nrm = normalize(normalMaps.Load(int4(p, layer, 0)).rgb * 2.0 - 1.0);
    }
}

/// Shade the relief hit at ray parameter `hitT` (object-space ray camPos + dir * t; box-space ray
/// q0 + dq * t): pick the layer, sample albedo and normal, Lambert + ambient, and the hit's depth.
/// `rasterDepth` is used by the profiling early-outs. Shared by the Relief and Neural modes.
PSOut shadeHit(float3 dir, float hitT, float3 q0, float3 dq, float rasterDepth)
{
    PSOut o;
    o.depth = rasterDepth;
    float3 q = saturate(q0 + dq * hitT);
    int layer = bestLayer(q);
    if (layer < 0)
    {
        count(STAT_LAYER_FAIL, 1);
        discard;
    }
    if (profileStage == 3)
    {
        o.color = float4(float(layer) / 12.0, 0.0, 0.0, 1.0);
        return o;
    }

    float3 albedo, nObj;
    sampleHit(layer, q, albedo, nObj);
    if (profileStage == 4)
    {
        o.color = float4(albedo + nObj, 1.0);
        return o;
    }

    // Same Lambert diffuse + ambient as Standard.
    float3 n = normalize(mul((float3x3)normal, nObj));
    float diffuse = max(dot(n, LIGHT_DIR), 0.0);

    float3 hitObj = camPos + dir * hitT;
    float4 clip = mul(proj, mul(view, mul(model, float4(hitObj, 1.0))));
    o.color = float4(albedo * (AMBIENT + diffuse), 1.0);
    o.depth = clip.z / clip.w; // clip-space z is already in [0, 1] (camera.perspective)
    return o;
}

[shader("fragment")]
PSOut fragmentMain(VSOut data)
{
    PSOut o;
    switch (rmode)
    {
    case RenderMode::Standard: {
        // Lambert diffuse + constant ambient.
        float3 n = normalize(data.nrm); // interpolation denormalizes it
        float diffuse = max(dot(n, LIGHT_DIR), 0.0);
        // OBJ uvs have V pointing up, but image row 0 is the top: flip V.
        float2 uv = float2(data.uv.x, 1.0 - data.uv.y);
        float3 albedo = colorTex.Sample(samp, uv).rgb;
        o.color = float4(albedo * (AMBIENT + diffuse), 1.0);
        o.depth = data.clip.z; // rasterized depth, unchanged
        return o;
    }

    case RenderMode::Relief: {
        // The box is drawn with its back faces, so this also works with the camera inside it.
        float3 dir = normalize(data.objPos - camPos);
        float2 tt = intersectBox(camPos, dir);
        float tStart = max(tt.x, 0.0);
        float tEnd = tt.y;
        count(STAT_FRAGMENTS, 1);
        if (tEnd < tStart)
        {
            count(STAT_BOX_MISS, 1);
            discard;
        }
        o.depth = data.clip.z; // used by the profiling early-outs below
        if (profileStage == 0)
        {
            o.color = float4(tStart, tEnd, 0.0, 1.0);
            return o;
        }

        // Same ray in box-normalized space: q(t) = q0 + dq * t, with the same t as in object space.
        float3 extent = max(boxMax - boxMin, float3(1e-9));
        float3 q0 = (camPos - boxMin) / extent;
        float3 dq = dir / extent;

        float hitT;
        if (!marchLinear(q0, dq, tStart, tEnd, hitT))
            discard;
        if (profileStage <= 2) // 1: linear search only, 2: + refine (handled in marchLinear)
        {
            o.color = float4(hitT, 0.0, 0.0, 1.0);
            return o;
        }

        return shadeHit(dir, hitT, q0, dq, data.clip.z);
    }

    case RenderMode::Neural: {
        float3 dir = normalize(data.objPos - camPos);
        float2 tt = intersectBox(camPos, dir);
        float tStart = max(tt.x, 0.0);
        float tEnd = tt.y;
        if (tEnd < tStart)
            discard;

        float3 extent = max(boxMax - boxMin, float3(1e-9));
        float3 q0 = (camPos - boxMin) / extent;
        float3 dq = dir / extent;

        // The network sees the ray as (entry point on the box, unit box-space direction), the
        // inputs of the dataset (src/nrelief/network/dataset.py).
        float2 net = netEval(saturate(q0 + dq * tStart), normalize(dq));
        if (net.x <= 0.0)
            discard;
        float hitT = tStart + net.y * (tEnd - tStart);
        return shadeHit(dir, hitT, q0, dq, data.clip.z);
    }

    default:
        o.color = float4(1.0, 1.0, 1.0, 1.0);
        o.depth = data.clip.z;
        return o;
    }
}
