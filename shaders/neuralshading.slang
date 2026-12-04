// Neural relief network: ray (box entry point, direction) -> (hit logit, t logit).
// Must match `encode()` / `Net` in src/nrelief/network/net.py.
//
// Weight layout: for each Linear layer, its weights *transposed* (in x out, row-major, so the out
// weights of one input are contiguous) then its bias. Layers:
//   NET_INPUTS (6 * (1 + 2 * NET_FREQS)) -> NET_HIDDEN (x NET_DEPTH, ReLU) -> 2 (hit logit, t logit).
//
// The sizes below are the single source of truth: Python reads them with netSizes() and refuses
// a network trained with other sizes (infra.check_config).
import slangpy;
import activation;

static const int NET_FREQS = 8;    // frequencies of the encoding
static const int NET_HIDDEN = 128; // width of the hidden layers
static const int NET_DEPTH = 3;    // number of hidden layers

static const float NET_PI = 3.14159265358979;
static const int NET_RAY_DIMS = 6; // entry (3) + dir (3)
static const int NET_INPUTS = NET_RAY_DIMS * (1 + 2 * NET_FREQS);
static const int NET_OUTPUTS = 2;  // hit logit, t logit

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

// ---------------------------------------------------------------------------
// Called from Python (SlangPy)
// ---------------------------------------------------------------------------
/// Forward pass for PyTorch: the weights are a torch tensor, so autograd reaches them
/// (loss.backward() runs the Slang backward pass into the tensor's .grad).
[Differentiable]
float2 netForward(DiffTensor<float, 1> weights, no_diff float3 entry, no_diff float3 dir)
{
    TensorWeights w = { weights };
    return MLP::evaluate(w, entry, dir);
}

/// (freqs, hidden, depth) compiled into this shader.
int3 netSizes() { return int3(NET_FREQS, NET_HIDDEN, NET_DEPTH); }

/// Number of floats in the weight buffer (checked against Python's weight_count).
int paramCount() { return MLP::ParamCount; }

// ---------------------------------------------------------------------------
// Rendering (gfx.slang, RenderMode::Neural)
// ---------------------------------------------------------------------------
StructuredBuffer<float> netWeights; // bound by gfx/scene.py and viewer/window.py

/// (hit logit, t) for the ray entering the unit box at `entry` with unit box-space direction
/// `dir`; the ray hits the solid when the logit is > 0, at fraction t of its in-box segment.
float2 netEval(float3 entry, float3 dir)
{
    BufferWeights w = { netWeights };
    let y = MLP::evaluate(w, entry, dir);
    return float2(y.x, 1.0 / (1.0 + exp(-y.y)));
}
