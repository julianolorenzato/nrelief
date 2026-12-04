// 1-hidden-layer MLP built on Slang's built-in (experimental) `neural` module.
// Same architecture as Network in newbie.slang: IN -> HIDDEN (ReLU) -> OUT (linear).
//
// Parameters live in one flat float buffer, layer after layer (LinearLayout):
//   [ W1 (HIDDEN x IN, row-major) | b1 (HIDDEN) | W2 (OUT x HIDDEN, row-major) | b2 (OUT) ]
// so W1[j][i] = params[j * IN + i]: row j holds the weights of hidden neuron j.
import slang.neural; // the built-in module (plain `import neural` finds shaders/neural.slang)

struct MLP<int IN, int HIDDEN, int OUT>
{
    typealias InVec = InlineVector<float, IN>;
    typealias HiddenVec = InlineVector<float, HIDDEN>;
    typealias OutVec = InlineVector<float, OUT>;

    typealias Hidden = FFLayer<float, InVec, HiddenVec, LinearLayout, ReLU<float>>;
    typealias Output = FFLayer<float, HiddenVec, OutVec, LinearLayout, IdentityActivation<float>>;

    typealias Address = PointerAddress<float>;

    // Total number of floats in the parameter buffer
    static const int ParameterCount = Hidden.StorageSize + Output.StorageSize;

    // Forward pass: y = W2 * relu(W1 * x + b1) + b2
    [Differentiable]
    static OutVec forward(InVec x, Address params)
    {
        let hidden = Hidden();
        let output = Output();
        let h = hidden.eval<Address>(x, params);
        return output.eval<Address>(h, params.getOffset(Hidden.StorageSize));
    }

    // Squared error against a target, for training
    [Differentiable]
    static float loss(InVec x, Address params, no_diff OutVec target)
    {
        let y = forward(x, params);
        float sum = 0.0f;
        [ForceUnroll]
        for (int k = 0; k < OUT; k++)
        {
            let d = y[k] - target[k];
            sum += d * d;
        }
        return sum;
    }

    // Backward pass for one sample: ADDS dLoss/dParams into `grads`
    // (atomically, so many threads can accumulate into the same buffer; zero it before a batch).
    static void backward(InVec x, Address params, Address grads, OutVec target)
    {
        var p = DifferentialPtrPair<Address>(params, grads);
        var dx = diffPair(x); // gradient w.r.t. the input is computed but discarded
        bwd_diff(loss)(dx, p, target, 1.0f);
    }
}
