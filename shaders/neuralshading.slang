// Neural relief network: ray (box entry point, direction) -> (hit logit, t logit).
// Must match `encode()` / `Net` in src/nrelief/network/net.py.
//
// Weight layout: for each Linear layer, its weights *transposed* (in x out, row-major, so the out
// weights of one input are contiguous) then its bias. Layers:
//   INPUTS (6 * (1 + 2 * FREQS)) -> HIDDEN (x DEPTH, ReLU) -> 2 (hit logit, t logit).
//
// The sizes are generic parameters of MLP, so they are compile-time constants inside each size.
// The sizes a model can have are the typealiases below (Net32x2, ...); each has its own fragment
// entry point in gfx.slang, and src/nrelief/infra.py NET_SIZES lists the same ones.
import slangpy;
import activation;

static const float NET_PI = 3.14159265358979;
static const int NET_RAY_DIMS = 6; // entry (3) + dir (3)
static const int NET_OUTPUTS = 2;  // hit logit, t logit
// Rendering layers with more multiply-adds than this keep their input loop rolled
// (LinearLayer::eval): fully unrolled they take minutes to compile.
static const int NET_UNROLL_LIMIT = 4096;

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

// Rendering weights are bound twice by gfx/scene.py and viewer/window.py: in a buffer, and in
// constant memory when they fit. Constant memory suits weights that every pixel reads at the same
// address: on NVIDIA GPUs the multiply-add takes them straight from the constant bank, without a
// load instruction per weight. The array shares the 64 KiB constant buffer with the other
// uniforms, so it stops a little short of it; must match NET_CONSTANT_FLOATS in
// src/nrelief/infra.py.
static const int NET_CONSTANT_VEC4 = 3968;
static const int NET_CONSTANT_FLOATS = 4 * NET_CONSTANT_VEC4;
StructuredBuffer<float> netWeights;
float4 netConstWeights[NET_CONSTANT_VEC4];

/// Rendering, weights in constant memory.
struct ConstantWeights : IWeights
{
    [Differentiable]
    float get(int i) { return no_diff(netConstWeights[i >> 2][i & 3]); }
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

    /// The same layer for rendering: not differentiable, inputs outside, outputs unrolled (OUT
    /// accumulators live in registers). Small layers unroll the inputs too: every index is then
    /// a compile-time constant, so nothing spills to local memory and each weight address is
    /// fixed. Above NET_UNROLL_LIMIT multiply-adds that makes the shader take minutes to compile,
    /// so the inputs stay a real loop.
    static float[OUT] eval<W : IWeights>(W w, int offset, float x[IN])
    {
        let bias = offset + IN * OUT;
        float[OUT] z;
        [ForceUnroll]
        for (int i = 0; i < OUT; i++)
            z[i] = w.get(bias + i);
        if (IN * OUT <= NET_UNROLL_LIMIT)
        {
            [ForceUnroll]
            for (int j = 0; j < IN; j++)
            {
                let xj = x[j];
                [ForceUnroll]
                for (int i = 0; i < OUT; i++)
                    z[i] += xj * w.get(offset + j * OUT + i);
            }
        }
        else
        {
            [loop]
            for (int j = 0; j < IN; j++)
            {
                let xj = x[j];
                [ForceUnroll]
                for (int i = 0; i < OUT; i++)
                    z[i] += xj * w.get(offset + j * OUT + i);
            }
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

    static const int ParamCount =
        Input::ParamCount + (DEPTH - 1) * Hidden::ParamCount + Output::ParamCount;

    /// Frequency (NeRF-style) encoding, as in network/net.py `encode`:
    /// p = (2 * entry - 1, dir), then sin / cos(2^k pi p) for each frequency k.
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

    /// Raw outputs (hit logit, t logit). The ray hits when the logit is > 0, at fraction
    /// sigmoid(t logit) of its in-box segment.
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

    /// evaluate() for rendering, with LinearLayer::eval: same result, no autodiff.
    static float2 evaluateFast<W : IWeights>(W w, float3 entry, float3 dir)
    {
        var h = Input::eval(w, 0, encode(entry, dir));
        int offset = Input::ParamCount;
        [ForceUnroll]
        for (int l = 1; l < DEPTH; l++)
        {
            h = Hidden::eval(w, offset, h);
            offset += Hidden::ParamCount;
        }
        let y = Output::eval(w, offset, h);
        return float2(y[0], y[1]);
    }

    static float2 netEval(float3 entry, float3 dir)
    {
        float2 y;
        if (ParamCount <= NET_CONSTANT_FLOATS)
        {
            ConstantWeights w = {};
            y = evaluateFast(w, entry, dir);
        }
        else
        {
            BufferWeights w = { netWeights };
            y = evaluateFast(w, entry, dir);
        }
        return float2(y.x, 1.0 / (1.0 + exp(-y.y)));
    }
}

// The sizes a model can have; same list as NET_SIZES in src/nrelief/infra.py.
typealias Net32x2 = MLP<8, 32, 2>;
typealias Net48x2 = MLP<8, 48, 2>;
typealias Net64x2 = MLP<8, 64, 2>;

// ---------------------------------------------------------------------------
// Called from Python (SlangPy)
// ---------------------------------------------------------------------------
/// Forward pass for PyTorch, one per size: the weights are a torch tensor, so autograd reaches
/// them (loss.backward() runs the Slang backward pass into the tensor's .grad).
[Differentiable]
float2 netForward32x2(DiffTensor<float, 1> weights, no_diff float3 entry, no_diff float3 dir)
{
    TensorWeights w = { weights };
    return Net32x2::evaluate(w, entry, dir);
}
[Differentiable]
float2 netForward48x2(DiffTensor<float, 1> weights, no_diff float3 entry, no_diff float3 dir)
{
    TensorWeights w = { weights };
    return Net48x2::evaluate(w, entry, dir);
}
[Differentiable]
float2 netForward64x2(DiffTensor<float, 1> weights, no_diff float3 entry, no_diff float3 dir)
{
    TensorWeights w = { weights };
    return Net64x2::evaluate(w, entry, dir);
}

/// Number of floats in the weight buffer of each size (checked against Python's weight_count).
int3 paramCounts() { return int3(Net32x2::ParamCount, Net48x2::ParamCount, Net64x2::ParamCount); }
