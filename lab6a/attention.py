import numpy as np


def count_parameters(n, d, hidden=None):
    size = n * d
    h = size if hidden is None else hidden
    if min(n, d, h) <= 0:
        raise ValueError("Размерности должны быть положительными")
    return dict(qkv_weights=3*d*d, qkv_biases=3*d, qkv_total=3*d*(d+1),
                attention_entries=n*n, attention_trainable=0,
                mlp_weights=2*size*h, mlp_biases=h+size, mlp_total=2*size*h+h+size)


def softmax(z):
    """Нормировка по первому измерению, то есть по ключам для каждого запроса."""
    values = np.exp(z - np.max(z, axis=0))
    return values / values.sum(axis=0)


def jacobian(z):
    y = softmax(z)
    # У максимального компонента 1 - y[i] округляется до нуля.
    j = -np.outer(y, y)
    np.fill_diagonal(j, 0)
    np.fill_diagonal(j, -j.sum(axis=1))
    return j


def attention(x, weights, biases):
    q, k, v = weights @ x + biases
    a = softmax(k.T @ q / np.sqrt(x.shape[0]))
    return v @ a, a


def example():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(3, 4))
    weights = rng.normal(size=(3, 3, 3))
    biases = rng.normal(size=(3, 3, 1))
    p = np.eye(4)[:, [1, 3, 0, 2]]
    return x, weights, biases, p
