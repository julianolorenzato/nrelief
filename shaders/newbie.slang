// Weighted sum + bias, no activation (used by the output layer)
[Differentiable]
float linear<int N>(float[N] x, float[N] w, float b)
{
    var sum = b;
    [ForceUnroll]
    for (int i = 0; i < N; i++)
    {
        sum += x[i] * w[i];
    }
    return sum;
}

// Hidden neuron: linear + ReLU
[Differentiable]
float neuron<int N>(float[N] x, float[N] w, float b)
{
    return max(0.0f, linear<N>(x, w, b));
}

// 1-hidden-layer MLP: IN -> HIDDEN (ReLU) -> OUT (linear)
struct Network<int IN, int HIDDEN, int OUT>
{
    float w1[HIDDEN][IN]; // w1[j] = weights of hidden neuron j
    float b1[HIDDEN];
    float w2[OUT][HIDDEN]; // w2[k] = weights of output neuron k
    float b2[OUT];

    [Differentiable]
    float[OUT] forward(float[IN] x)
    {
        float h[HIDDEN] = {};
        [ForceUnroll]
        for (int j = 0; j < HIDDEN; j++)
        {
            h[j] = neuron<IN>(x, w1[j], b1[j]);
        }

        float y[OUT] = {};
        [ForceUnroll]
        for (int k = 0; k < OUT; k++)
        {
            y[k] = linear<HIDDEN>(h, w2[k], b2[k]);
        }
        return y;
    }
}

float loss(int2 pixel, float3 origin, float3 direction)
{
}

void optimize(inout float t, float grad, float learning_rate)
{
    t = t - learning_rate * grad;
}

void main()
{
}
