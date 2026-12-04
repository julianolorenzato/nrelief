// Neural relief search: the MLP of src/nrelief/network/net.py evaluated per fragment.
// Encoding and weight layout must match `encode()` / `Net` there and network/gpu.py.
//
// netWeights: float32, for each Linear layer its weights *transposed* (in x out, row-major, so the
// OUT weights of one input are contiguous) then its bias.
// Layers: NET_INPUTS (6 + 12 * NET_FREQS) -> NET_HIDDEN (x NET_DEPTH, ReLU) -> 2 (hit logit, t logit).
//
// The sizes are compile-time defines (network/gpu.py: shader_defines, passed by
// gfx/scene.py: create_device). Each layer is computed in tiles of NET_TILE outputs, looping over
// its inputs with the tile's accumulators unrolled: they stay in registers, and the code stays
// small (unrolling the whole network took minutes to compile). The defaults below only make
// the module compile when no network is loaded (Neural mode is unavailable then).
#ifndef NET_FREQS
#define NET_FREQS 0
#endif
#ifndef NET_HIDDEN
#define NET_HIDDEN 16
#endif
#ifndef NET_DEPTH
#define NET_DEPTH 1
#endif

static const int NET_RAY_DIMS = 6;
static const int NET_INPUTS = NET_RAY_DIMS * (1 + 2 * NET_FREQS);
static const float NET_PI = 3.14159265358979;
static const int NET_TILE = 16; // must divide NET_HIDDEN (TILE in network/gpu.py)

StructuredBuffer<float> netWeights;

/// One Linear layer `IN -> OUT` whose (transposed) weights start at `off`; ReLU if `relu`.
/// Outputs are computed NET_TILE at a time: only NET_TILE accumulators are live, so they stay in
/// registers (all OUT of them at once don't fit the register file and spill to memory).
/// OUT must be a multiple of NET_TILE.
void netLayer<let IN : int, let OUT : int>(uint off, float x[IN], bool relu, out float y[OUT])
{
    uint bias = off + uint(IN * OUT);
    [loop]
    for (int j0 = 0; j0 < OUT; j0 += NET_TILE)
    {
        float acc[NET_TILE];
        [ForceUnroll]
        for (int t = 0; t < NET_TILE; t++)
            acc[t] = netWeights[bias + j0 + t];
        [loop]
        for (int i = 0; i < IN; i++)
        {
            float xi = x[i];
            uint row = off + uint(i * OUT + j0);
            [ForceUnroll]
            for (int t = 0; t < NET_TILE; t++)
                acc[t] += netWeights[row + t] * xi;
        }
        [ForceUnroll]
        for (int t = 0; t < NET_TILE; t++)
            y[j0 + t] = relu ? max(acc[t], 0.0) : acc[t];
    }
}

/// The 2-unit output layer `IN -> 2` (no activation), weights at `off`.
float2 netOutput<let IN : int>(uint off, float x[IN])
{
    uint bias = off + uint(IN * 2);
    float2 acc = float2(netWeights[bias], netWeights[bias + 1]);
    [loop]
    for (int i = 0; i < IN; i++)
        acc += float2(netWeights[off + 2 * i], netWeights[off + 2 * i + 1]) * x[i];
    return acc;
}

/// (hit logit, t) for the ray entering the unit box at `entry` with unit box-space direction
/// `dir`; the ray hits the solid when the logit is > 0, at fraction t of its in-box segment.
float2 netEval(float3 entry, float3 dir)
{
    // Encoding: p = (2 * entry - 1, dir), then sin / cos(2^k pi p) for each frequency k.
    float p[NET_RAY_DIMS] = { 2.0 * entry.x - 1.0, 2.0 * entry.y - 1.0, 2.0 * entry.z - 1.0,
                              dir.x, dir.y, dir.z };
    float x[NET_INPUTS];
    [ForceUnroll]
    for (int d = 0; d < NET_RAY_DIMS; d++)
        x[d] = p[d];
    [ForceUnroll]
    for (int k = 0; k < NET_FREQS; k++)
    {
        float s = float(1 << k) * NET_PI;
        [ForceUnroll]
        for (int d = 0; d < NET_RAY_DIMS; d++)
        {
            x[NET_RAY_DIMS * (1 + 2 * k) + d] = sin(s * p[d]);
            x[NET_RAY_DIMS * (2 + 2 * k) + d] = cos(s * p[d]);
        }
    }

    float h[NET_HIDDEN];
    netLayer<NET_INPUTS, NET_HIDDEN>(0, x, true, h);
    uint off = uint(NET_HIDDEN * NET_INPUTS + NET_HIDDEN);
    [ForceUnroll]
    for (int l = 1; l < NET_DEPTH; l++)
    {
        float g[NET_HIDDEN];
        netLayer<NET_HIDDEN, NET_HIDDEN>(off, h, true, g);
        h = g;
        off += uint(NET_HIDDEN * NET_HIDDEN + NET_HIDDEN);
    }

    float2 y = netOutput<NET_HIDDEN>(off, h);
    return float2(y.x, 1.0 / (1.0 + exp(-y.y)));
}
