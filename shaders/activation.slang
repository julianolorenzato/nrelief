interface IActivation
{
    [Differentiable]
    static float eval(float z);
}

struct ReLU : IActivation
{
    [Differentiable]
    static float eval(float z)
    {
        return max(0.0f, z);
    }
}

struct Identity : IActivation
{
    [Differentiable]
    static float eval(float z)
    {
        return z;
    }
}
