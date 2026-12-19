import numpy as np

X = np.array([.03, .19, .34, .46, .78, .81, 1.08, 1.18, 1.39, 1.60, 1.65, 1.90])
Y = np.array([.67, .85, 1.05, 1., 1.40, 1.50, 1.30, 1.54, 1.55, 1.68, 1.73, 1.60])
INITIAL = {"linear": [0., 0.], "quadratic": [0., 0., 0.],
           "relu": [1., 0.1, 1., -0.8, 0.5, -0.3, 0.5]}
RATES = {"GD": .008, "SGD": .008, "NAG": .004, "Adam": .01}
EPOCHS = 1500


def function(z):
    return 1 - .5*np.exp(-10*(z-.65)**2) - .45*np.exp(-50*(z-.35)**2)


def golden(f, a, b, tol=1e-10):
    if a >= b or tol <= 0:
        raise ValueError("Нужны a < b и положительная точность")
    ratio = (np.sqrt(5) - 1) / 2
    c, d = b - ratio*(b-a), a + ratio*(b-a)
    fc, fd = f(c), f(d)
    while b-a > tol:
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - ratio*(b-a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio*(b-a)
            fd = f(d)
    return (a+b)/2


def minima():
    # За пределами [0.35, 0.65] обе экспоненты монотонны в одну сторону.
    grid = np.linspace(.35, .65, 3001)
    values = function(grid)
    indices = np.flatnonzero((values[1:-1] < values[:-2]) &
                             (values[1:-1] < values[2:])) + 1
    return [golden(function, grid[i-1], grid[i+1]) for i in indices]


def predict(model, x, params):
    # Последнее измерение содержит параметры. Допускается сразу несколько наборов.
    p = np.asarray(params)[..., :, None]
    if model == "linear":
        return p[..., 0, :] * x + p[..., 1, :]
    if model == "quadratic":
        return (p[..., 0, :] * x + p[..., 1, :]) * x + p[..., 2, :]
    if model == "relu":
        w11, b11, w12, b12, w21, w22, b21 = np.moveaxis(p, -2, 0)
        h1 = np.maximum(0, w11*x + b11)
        h2 = np.maximum(0, w12*x + b12)
        return np.maximum(0, w21*h1 + w22*h2 + b21)
    raise ValueError(model)


def loss(model, x, y, params, penalty):
    error = predict(model, x, params) - y
    return (error**2).sum(axis=-1) + penalty*(params**2).sum(axis=-1)


def gradient(model, x, y, params, penalty):
    # Центральная разность одновременно по всем координатам.
    h = 1e-5
    delta = h*np.eye(len(params))
    plus = loss(model, x, y, params + delta, penalty)
    minus = loss(model, x, y, params - delta, penalty)
    return (plus - minus)/(2*h)


def train(model, method, batch, penalty=0., epochs=EPOCHS, seed=42):
    n = len(X)
    if batch < 1 or n % batch or (method == "GD" and batch != n):
        raise ValueError("Батч должен делить выборку, для GD нужна вся выборка")
    rng = np.random.default_rng(seed)
    p = np.array(INITIAL[model])
    velocity = np.zeros_like(p)
    m, v = np.zeros_like(p), np.zeros_like(p)
    history = [loss(model, X, Y, p, penalty)]
    step = 0
    for epoch in range(epochs):
        order = np.arange(n) if method == "GD" else rng.permutation(n)
        rate = RATES[method]
        if method != "GD":
            rate *= (1 - .99*epoch/epochs)**2
        for idx in order.reshape(-1, batch):
            step += 1
            point = p + .9*velocity if method == "NAG" else p
            g = gradient(model, X[idx], Y[idx], point, penalty*batch/n)
            if method == "NAG":
                velocity = .9*velocity - rate*g
                p += velocity
            elif method == "Adam":
                m = .9*m + .1*g
                v = .999*v + .001*g**2
                p -= rate*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step)) + 1e-8)
            else:
                p -= rate*g
        history.append(loss(model, X, Y, p, penalty))
    if not np.isfinite(history).all():
        raise ArithmeticError("Получена нечисловая потеря")
    return p, history
