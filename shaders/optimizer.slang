// Optimizers update one scalar parameter at a time.
// Hyperparameters live in the optimizer struct (shared by all parameters);
// anything that must be remembered between steps lives in State (one per parameter).
interface IOptimizer
{
    associatedtype State;

    // State for a parameter that has not been updated yet
    State init_state();

    // One update: param <- param - (something based on grad and state)
    void step(inout float param, float grad, inout State state);
}

// ---------------------------------------------------------------------------
// SGD with momentum (momentum = 0 gives plain SGD)
//   v <- momentum * v + grad
//   p <- p - lr * v
// ---------------------------------------------------------------------------
struct SGDState
{
    float velocity;
}

struct SGD : IOptimizer
{
    typealias State = SGDState;

    float learning_rate;
    float momentum;

    SGDState init_state()
    {
        SGDState s;
        s.velocity = 0.0f;
        return s;
    }

    void step(inout float param, float grad, inout SGDState state)
    {
        state.velocity = momentum * state.velocity + grad;
        param -= learning_rate * state.velocity;
    }
}

// ---------------------------------------------------------------------------
// Adam (Kingma & Ba, 2015)
//   m <- b1 * m + (1 - b1) * g
//   v <- b2 * v + (1 - b2) * g^2
//   m_hat = m / (1 - b1^t),  v_hat = v / (1 - b2^t)
//   p <- p - lr * m_hat / (sqrt(v_hat) + eps)
// ---------------------------------------------------------------------------
struct AdamState
{
    float m;  // 1st moment (mean of gradients)
    float v;  // 2nd moment (mean of squared gradients)
    int t;    // number of steps taken, for bias correction
}

struct Adam : IOptimizer
{
    typealias State = AdamState;

    float learning_rate; // typical: 1e-3
    float beta1;         // typical: 0.9
    float beta2;         // typical: 0.999
    float epsilon;       // typical: 1e-8

    AdamState init_state()
    {
        AdamState s;
        s.m = 0.0f;
        s.v = 0.0f;
        s.t = 0;
        return s;
    }

    void step(inout float param, float grad, inout AdamState state)
    {
        state.t += 1;
        state.m = beta1 * state.m + (1.0f - beta1) * grad;
        state.v = beta2 * state.v + (1.0f - beta2) * grad * grad;

        float m_hat = state.m / (1.0f - pow(beta1, float(state.t)));
        float v_hat = state.v / (1.0f - pow(beta2, float(state.t)));

        param -= learning_rate * m_hat / (sqrt(v_hat) + epsilon);
    }
}
