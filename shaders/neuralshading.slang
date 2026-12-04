// Neural relief network: ray (box entry point, direction) -> (hit logit, t logit), written once
// and used both for training (src/nrelief/live/net.py, through SlangPy + PyTorch autograd) and for
// rendering (the renderHit / shade kernels below, src/nrelief/live/window.py).
//
// Weight layout (same as src/nrelief/network/gpu.py, so weights.bin files are interchangeable):
// for each layer, its weights *transposed* (IN x OUT, row-major: the OUT weights of one input are
// contiguous) then its OUT biases. Sizes are compile-time defines (live/net.py: shader_defines).
import slangpy;
import activation;

#ifndef NET_FREQS
#define NET_FREQS 4
#endif
#ifndef NET_HIDDEN
#define NET_HIDDEN 32
#endif
#ifndef NET_DEPTH
#define NET_DEPTH 2
#endif

static const int NET_RAY_DIMS = 6; // entry (3) + dir (3)
static const int NET_INPUTS = NET_RAY_DIMS * (1 + 2 * NET_FREQS);
static const int NET_OUTPUTS = 2;  // hit logit, t logit
static const float PI = 3.14159265358979;

// ---------------------------------------------------------------------------
// Where the weights come from
// ---------------------------------------------------------------------------
interface IWeights
{
    [Differentiable]
    float get(int i);
}

/// Training: a torch tensor (via SlangPy). Its gradient goes back into the tensor's .grad.
struct TensorWeights : IWeights
{
    DiffTensor<float, 1> t;

    [Differentiable]
    float get(int i) { return t.load({ i }); }
}

/// Rendering: a plain buffer, constant (no gradient).
struct BufferWeights : IWeights
{
    StructuredBuffer<float> buf;

    [Differentiable]
    float get(int i) { return no_diff(buf[i]); }
}

// ---------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------
struct LinearLayer<let IN : int, let OUT : int, ACT : IActivation>
{
    static const int ParamCount = IN * OUT + OUT;

    /// y = ACT(W x + b), the weights of this layer starting at w[offset].
    /// Loop shape matters for autodiff: outputs unrolled, inputs a real loop with a scalar
    /// accumulator. Fully unrolled is also correct but takes minutes to compile the backward pass;
    /// both loops as [MaxIters] gave NaN gradients (Slang 2026.x).
    [Differentiable]
    static float[OUT] forward<W : IWeights>(W w, no_diff int offset, float x[IN])
    {
        let bias = offset + IN * OUT;
        float[OUT] z;
        [ForceUnroll]
        for (int i = 0; i < OUT; i++)
        {
            var sum = w.get(bias + i);
            [MaxIters(IN)]
            for (int j = 0; j < IN; j++)
            {
                sum += x[j] * w.get(offset + j * OUT + i);
            }
            z[i] = ACT::eval(sum);
        }
        return z;
    }
}

struct MLP
{
    typealias Input = LinearLayer<NET_INPUTS, NET_HIDDEN, ReLU>;
    typealias Hidden = LinearLayer<NET_HIDDEN, NET_HIDDEN, ReLU>;
    typealias Output = LinearLayer<NET_HIDDEN, NET_OUTPUTS, Identity>;

    static const int ParamCount =
        Input::ParamCount + (NET_DEPTH - 1) * Hidden::ParamCount + Output::ParamCount;

    /// Frequency (NeRF-style) encoding, as in network/net.py `encode`:
    /// p = (2 * entry - 1, dir), then sin / cos(2^k pi p) for each frequency k.
    static float[NET_INPUTS] encode(float3 entry, float3 dir)
    {
        float p[NET_RAY_DIMS] = { 2.0 * entry.x - 1.0, 2.0 * entry.y - 1.0, 2.0 * entry.z - 1.0,
                                  dir.x, dir.y, dir.z };
        float x[NET_INPUTS] = {};
        [ForceUnroll]
        for (int d = 0; d < NET_RAY_DIMS; d++)
            x[d] = p[d];
#if NET_FREQS > 0
        [ForceUnroll]
        for (int k = 0; k < NET_FREQS; k++)
        {
            float s = float(1 << k) * PI;
            [ForceUnroll]
            for (int d = 0; d < NET_RAY_DIMS; d++)
            {
                x[NET_RAY_DIMS * (1 + 2 * k) + d] = sin(s * p[d]);
                x[NET_RAY_DIMS * (2 + 2 * k) + d] = cos(s * p[d]);
            }
        }
#endif
        return x;
    }

    /// Raw outputs (hit logit, t logit). The ray hits when the logit is > 0, at fraction
    /// sigmoid(t logit) of its in-box segment.
    [Differentiable]
    static float2 evaluate<W : IWeights>(W w, no_diff float3 entry, no_diff float3 dir)
    {
        var h = Input::forward(w, 0, no_diff(encode(entry, dir)));
        int offset = Input::ParamCount;
        [ForceUnroll]
        for (int l = 1; l < NET_DEPTH; l++)
        {
            h = Hidden::forward(w, offset, h);
            offset += Hidden::ParamCount;
        }
        let y = Output::forward(w, offset, h);
        return float2(y[0], y[1]);
    }
}

/// Training entry point, called from PyTorch through SlangPy (live/net.py).
[Differentiable]
float2 reliefNetTrain(DiffTensor<float, 1> weights, no_diff float3 entry, no_diff float3 dir)
{
    TensorWeights w = { weights };
    return MLP::evaluate(w, entry, dir);
}

/// Number of floats in the weight buffer (checked against Python's count).
int paramCount() { return MLP::ParamCount; }

// ---------------------------------------------------------------------------
// Rendering (compute): renderHit finds each pixel's hit, shade lights it.
// ---------------------------------------------------------------------------
StructuredBuffer<float> netWeights;
uniform float4x4 invViewProj; // clip -> object space
uniform float3 camPos;        // object space
uniform float3 boxMin;
uniform float3 boxMax;
uniform int viewMode;         // 0 shaded, 1 normals, 2 depth
RWTexture2D<float4> hitTex;   // xyz: hit point (object space), w: 1 hit / 0 miss
RWTexture2D<float4> outTex;   // final color

static const float3 BACKGROUND = float3(0.5, 0.5, 1.0);
static const float3 LIGHT_DIR = normalize(float3(0.5, 1.0, 0.3)); // towards the light
static const float AMBIENT = 0.15;

/// Ray / box slab test: (tNear, tFar) along origin + t * dir; a miss when tFar < tNear.
float2 intersectBox(float3 origin, float3 dir)
{
    float3 inv = 1.0 / dir;
    float3 t0 = (boxMin - origin) * inv;
    float3 t1 = (boxMax - origin) * inv;
    float3 tmin = min(t0, t1);
    float3 tmax = max(t0, t1);
    return float2(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void renderHit(uint3 tid : SV_DispatchThreadID)
{
    uint2 size;
    hitTex.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size))
        return;

    // Pixel -> point on the far plane -> view ray from the camera.
    float2 ndc = (float2(tid.xy) + 0.5) / float2(size) * float2(2.0, -2.0) + float2(-1.0, 1.0);
    float4 far = mul(invViewProj, float4(ndc, 1.0, 1.0));
    float3 dir = normalize(far.xyz / far.w - camPos);

    float4 result = float4(0.0);
    float2 tt = intersectBox(camPos, dir);
    float tStart = max(tt.x, 0.0);
    float tEnd = tt.y;
    if (tEnd >= tStart)
    {
        // The network sees the ray as (entry point on the box, unit box-space direction): the
        // inputs of the dataset (network/dataset.py).
        float3 extent = max(boxMax - boxMin, float3(1e-9));
        float3 q0 = (camPos - boxMin) / extent;
        float3 dq = dir / extent;
        BufferWeights w = { netWeights };
        float2 y = MLP::evaluate(w, saturate(q0 + dq * tStart), normalize(dq));
        if (y.x > 0.0)
        {
            float t = 1.0 / (1.0 + exp(-y.y));
            result = float4(camPos + dir * (tStart + t * (tEnd - tStart)), 1.0);
        }
    }
    hitTex[tid.xy] = result;
}

/// Difference towards the neighbor along `step` that lies on the same surface (closest to `p`),
/// for the screen-space normal. Zero if neither neighbor is a hit.
float3 neighborDelta(int2 pix, int2 step, uint2 size, float3 p)
{
    int2 a = clamp(pix + step, int2(0), int2(size) - 1);
    int2 b = clamp(pix - step, int2(0), int2(size) - 1);
    float4 ha = hitTex[a];
    float4 hb = hitTex[b];
    float3 da = ha.w > 0.0 ? ha.xyz - p : float3(1e30);
    float3 db = hb.w > 0.0 ? p - hb.xyz : float3(1e30);
    float3 d = dot(da, da) < dot(db, db) ? da : db;
    return d.x > 1e29 ? float3(0.0) : d;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shade(uint3 tid : SV_DispatchThreadID)
{
    uint2 size;
    outTex.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size))
        return;

    float4 hit = hitTex[tid.xy];
    if (hit.w == 0.0)
    {
        outTex[tid.xy] = float4(BACKGROUND, 1.0);
        return;
    }

    float3 p = hit.xyz;
    float3 toCam = normalize(camPos - p);
    float3 n = cross(neighborDelta(int2(tid.xy), int2(1, 0), size, p),
                     neighborDelta(int2(tid.xy), int2(0, 1), size, p));
    n = dot(n, n) > 0.0 ? normalize(n) : toCam;
    if (dot(n, toCam) < 0.0)
        n = -n;

    float3 color;
    switch (viewMode)
    {
    case 1:
        color = n * 0.5 + 0.5;
        break;
    case 2: {
        // Near (white) to far (black) across the box, as seen from the camera.
        float radius = 0.5 * length(boxMax - boxMin);
        float center = length(camPos - 0.5 * (boxMin + boxMax));
        float near = max(center - radius, 0.0);
        color = float3(1.0 - saturate((length(p - camPos) - near) / (2.0 * radius)));
        break;
    }
    default: {
        float diffuse = 0.6 * max(dot(n, LIGHT_DIR), 0.0) + 0.4 * max(dot(n, toCam), 0.0);
        color = float3(0.8) * (AMBIENT + (1.0 - AMBIENT) * diffuse);
        break;
    }
    }
    outTex[tid.xy] = float4(color, 1.0);
}
