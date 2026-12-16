// Neural relief network: ray (box entry point, direction) -> (hit logit, t logit).
//
// The only definition of the network. Its forward pass, MLP::evaluate, is used twice:
//   - training: netForward<size>, called from PyTorch through SlangPy (src/nrelief/network/train.py).
//     It is [Differentiable], so SlangPy's autodiff gives PyTorch the gradient of the weights.
//   - rendering: netEval, with the trained weights in the netWeights constant buffer (gfx.slang).
//
// Weight layout (weights.bin): for each layer, its weights transposed (in x out, row-major) then
// its bias. Layers: INPUTS (6 * (1 + 2 * FREQS)) -> HIDDEN (x DEPTH, ReLU) -> 2 (identity).
// The sizes a model can have are the typealiases below (Net32x2, ...); each has its own fragment
// entry point in gfx.slang, and src/nrelief/config.py NET_SIZES lists the same ones.
import slangpy;
import activation;

static const float NET_PI = 3.14159265358979;
static const int NET_RAY_DIMS = 6; // entry (3) + dir (3)
static const int NET_OUTPUTS = 2;  // hit logit, t logit

// ---------------------------------------------------------------------------
// Where the weights come from
// ---------------------------------------------------------------------------
interface IWeights
{
    [Differentiable]
    float get(int i);
}

/// Training: a torch tensor. load_uniform sums the gradient over the warp before the atomic add
/// (every ray reads the same weight at the same time). [PreferRecompute]: the backward pass reads
/// each weight again instead of keeping every weight it read in per-ray memory (~9x faster
/// training for 64x2).
struct TensorWeights : IWeights
{
    DiffTensor<float, 1> t;

    [Differentiable]
    [PreferRecompute]
    float get(int i) { return t.load_uniform(int1(i)); }
}

/// Rendering: the trained weights, in a constant buffer filled by gfx/scene.py and
/// viewer/window.py. 4096 float4 (64 KiB, the limit of one constant buffer) is
/// config.NET_CONSTANT_FLOATS; four weights per float4, since every array element takes 16 bytes.
struct NetWeights
{
    float4 w[4096];
}
ConstantBuffer<NetWeights> netWeights;

float netWeight(int i) { return netWeights.w[i >> 2][i & 3]; }

struct ConstantWeights : IWeights
{
    [Differentiable]
    float get(int i) { return no_diff netWeight(i); }
}

// ---------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------
struct LinearLayer<let IN : int, let OUT : int, ACT : IActivation>
{
    static const int ParamCount = IN * OUT + OUT;

    /// y = ACT(W x + b), the weights of this layer starting at w[offset].
    /// The loop over the inputs is a real loop and the OUT accumulators are unrolled, so they
    /// stay in registers and each x[j] is read once.
    [Differentiable]
    static float[OUT] forward<W : IWeights>(W w, no_diff int offset, float x[IN])
    {
        let bias = offset + IN * OUT;
        float[OUT] z;
        [ForceUnroll]
        for (int i = 0; i < OUT; i++)
            z[i] = w.get(bias + i);
        [MaxIters(IN)]
        for (int j = 0; j < IN; j++)
        {
            let xj = x[j];
            [ForceUnroll]
            for (int i = 0; i < OUT; i++)
                z[i] += xj * w.get(offset + j * OUT + i);
        }
        [ForceUnroll]
        for (int i = 0; i < OUT; i++)
            z[i] = ACT::eval(z[i]);
        return z;
    }
}

/// A network the fragment shader can evaluate (gfx.slang: shade<N>).
interface INet
{
    /// (hit logit, t) for the ray entering the unit box at `entry` with unit box-space direction
    /// `dir`; the ray hits the solid when the logit is > 0, at fraction t of its in-box segment.
    static float2 netEval(float3 entry, float3 dir);
}

/// No network loaded: Neural and Hybrid are unavailable then, and this keeps the shader small.
struct NoNet : INet
{
    static float2 netEval(float3 entry, float3 dir) { return float2(-1.0, 0.0); }
}

/// The network: FREQS frequencies of the encoding, DEPTH hidden layers of width HIDDEN.
struct MLP<let FREQS : int, let HIDDEN : int, let DEPTH : int> : INet
{
    static const int INPUTS = NET_RAY_DIMS * (1 + 2 * FREQS);

    typealias Input = LinearLayer<INPUTS, HIDDEN, ReLU>;
    typealias Hidden = LinearLayer<HIDDEN, HIDDEN, ReLU>;
    typealias Output = LinearLayer<HIDDEN, NET_OUTPUTS, Identity>;

    /// Frequency (NeRF-style) encoding: p = (2 * entry - 1, dir), then sin / cos(2^k pi p) for
    /// each frequency k.
    static float[INPUTS] encode(float3 entry, float3 dir)
    {
        float p[NET_RAY_DIMS] = { 2.0 * entry.x - 1.0, 2.0 * entry.y - 1.0, 2.0 * entry.z - 1.0,
                                  dir.x, dir.y, dir.z };
        float x[INPUTS] = {};
        [ForceUnroll]
        for (int d = 0; d < NET_RAY_DIMS; d++)
            x[d] = p[d];
        [ForceUnroll]
        for (int k = 0; k < FREQS; k++)
        {
            float s = float(1 << k) * NET_PI;
            [ForceUnroll]
            for (int d = 0; d < NET_RAY_DIMS; d++)
            {
                x[NET_RAY_DIMS * (1 + 2 * k) + d] = sin(s * p[d]);
                x[NET_RAY_DIMS * (2 + 2 * k) + d] = cos(s * p[d]);
            }
        }
        return x;
    }

    /// The forward pass: raw outputs (hit logit, t logit).
    [Differentiable]
    static float2 evaluate<W : IWeights>(W w, no_diff float3 entry, no_diff float3 dir)
    {
        var h = Input::forward(w, 0, no_diff(encode(entry, dir)));
        int offset = Input::ParamCount;
        [ForceUnroll]
        for (int l = 1; l < DEPTH; l++)
        {
            h = Hidden::forward(w, offset, h);
            offset += Hidden::ParamCount;
        }
        let y = Output::forward(w, offset, h);
        return float2(y[0], y[1]);
    }

    /// Rendering: (hit logit, t in [0, 1]).
    static float2 netEval(float3 entry, float3 dir)
    {
        let y = evaluate(ConstantWeights(), entry, dir);
        return float2(y.x, 1.0 / (1.0 + exp(-y.y)));
    }
}

// The sizes a model can have; same list as NET_SIZES in src/nrelief/config.py.
typealias Net32x2 = MLP<8, 32, 2>;
typealias Net48x2 = MLP<8, 48, 2>;
typealias Net64x2 = MLP<8, 64, 2>;

// ---------------------------------------------------------------------------
// Training entry points, one per size (SlangPy: module.netForward32x2(weights, entry, dir))
// ---------------------------------------------------------------------------
[Differentiable]
float2 netForward32x2(DiffTensor<float, 1> weights, no_diff float3 entry, no_diff float3 dir)
{
    return Net32x2::evaluate(TensorWeights(weights), entry, dir);
}
[Differentiable]
float2 netForward48x2(DiffTensor<float, 1> weights, no_diff float3 entry, no_diff float3 dir)
{
    return Net48x2::evaluate(TensorWeights(weights), entry, dir);
}
[Differentiable]
float2 netForward64x2(DiffTensor<float, 1> weights, no_diff float3 entry, no_diff float3 dir)
{
    return Net64x2::evaluate(TensorWeights(weights), entry, dir);
}
