import slangpy;

struct NetworkParameters<int INPUTS, int OUTPUTS>
{
    RWTensor<float, 1> biases;
    RWTensor<float, 2> weights;

    AtomicTensor<float, 1> biases_grad;
    AtomicTensor<float, 2> weights_grad;

    [Differentiable]
    float get_bias(int neuron)
    {
        return biases[neuron].getv();
    }
}
