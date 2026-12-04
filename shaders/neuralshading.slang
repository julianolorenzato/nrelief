import activation;

struct LinearLayer<let IN : int, let OUT : int, ACT : IActivation> : IDifferentiable
{
    float w[OUT][IN];
    float b[OUT];

    [Differentiable]
    float[OUT] forward(float x[IN])
    {
        float[OUT] z;
        [ForceUnroll]
        for (int i = 0; i < OUT; i++)
        {
            var sum = b[i];
            [ForceUnroll]
            for (int j = 0; j < IN; j++)
            {
                sum += x[j] * w[i][j];
            }

            z[i] = ACT::eval(sum);
        }
        return z;
    }
}

struct MLP : IDifferentiable
{
    LinearLayer<2, 10, ReLU> layer0;
    LinearLayer<10, 10, ReLU> layer1;
    LinearLayer<10, 3, Identity> layer2;

    [Differentiable]
    float3 evaluate(float[2] input)
    {
        var out0 = layer0.forward(input);
        var out1 = layer1.forward(out0);
        var out2 = layer2.forward(out1);

        return float3(out2[0], out2[1], out2[2]);
    }

    [Differentiable]
    float loss(no_diff float2 uv, no_diff float3 target)
    {
        let d = this.evaluate( { uv.x, uv.y }) - target;
        return dot(d, d);
    }
}
