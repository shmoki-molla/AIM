import numpy as np

RATE = 0.02
DELTA = 1e-6
LIMIT = 10000
SEED = 42


def initialize(d, width):
    rng = np.random.RandomState(SEED)

    def layer(inputs, outputs):
        bound = np.sqrt(6 / (inputs + outputs))
        return (rng.uniform(-bound, bound, (inputs, outputs)),
                rng.uniform(-bound, bound, outputs))

    w1, b1 = layer(d, width)
    w2, b2 = layer(width, 1)
    return w1, b1, w2[:, 0], b2


def predict(x, params):
    w1, b1, w2, b2 = params
    return np.maximum(x @ w1 + b1, 0) @ w2 + b2


def loss_grad(x, y, params):
    """Половина MSE и её производные по W1, b1, w2, b2."""
    w1, b1, w2, b2 = params
    h = np.maximum(x @ w1 + b1, 0)
    error = h @ w2 + b2 - y
    dy = error / len(y)
    dz = dy[:, None] * w2 * (h > 0)
    return error @ dy / 2, (x.T @ dz, dz.sum(0), h.T @ dy, dy.sum(keepdims=True))


def train(x, y, width, decay=0):
    params = initialize(x.shape[1], width)
    previous = np.inf
    stable = 0
    for step in range(LIMIT):
        loss, gradients = loss_grad(x, y, params)
        if not np.isfinite(loss):
            raise ArithmeticError("Спуск расходится")
        stable = stable + 1 if abs(previous - loss) < DELTA else 0
        if stable == 10:
            return params, step, True
        previous = loss
        rate = RATE / (1 + decay * step)
        for parameter, gradient in zip(params, gradients):
            parameter -= rate * gradient
    return params, LIMIT, False
