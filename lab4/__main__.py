from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from lab3.data import FEATURES, folds, linear_cv, load, save, scaling, scores
from .model import DELTA, LIMIT, RATE, SEED, predict, train

WIDTHS = (2, 4, 8, 16, 32)
MODES = {"constant": 0, "slow": 0.0005, "fast": 0.005, "sklearn": None}


def fit(x, y, width, mode):
    mean, scale = scaling(x)
    z = (x - mean) / scale
    if mode == "sklearn":
        net = MLPRegressor(hidden_layer_sizes=(width,), activation="relu", solver="sgd",
                           learning_rate_init=RATE, momentum=0.0, alpha=0, batch_size=len(x),
                           shuffle=False, max_iter=LIMIT, tol=DELTA, n_iter_no_change=10,
                           random_state=SEED)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            net.fit(z, y)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        w1, w2 = net.coefs_
        b1, b2 = net.intercepts_
        params = w1, b1, w2[:, 0], b2
        np.testing.assert_allclose(predict(z, params), net.predict(z), atol=1e-10)
        steps = net.n_iter_
    else:
        params, steps, converged = train(z, y, width, MODES[mode])
    # Возвращаем веса для исходных единиц дескрипторов.
    w1, b1, w2, b2 = params
    return (w1 / scale[:, None], b1 - (mean / scale) @ w1, w2, b2), steps, converged


def cross_validate(x, y, width, mode):
    pred = np.empty_like(y)
    importance = np.zeros(x.shape[1])
    rng = np.random.default_rng(SEED)
    for train_idx, test in folds(x):
        params, _, _ = fit(x[train_idx], y[train_idx], width, mode)
        pred[test] = predict(x[test], params)
        if mode == "constant":
            for j in range(x.shape[1]):
                shuffled = np.repeat(x[test][None, :, :], 30, axis=0)
                for sample in shuffled:
                    rng.shuffle(sample[:, j])
                errors = predict(shuffled, params) - y[test]
                importance[j] += np.mean(np.sum(errors**2, axis=1))
    return pred, importance / len(y) - np.mean((pred - y)**2)


def main():
    names, x, y = load()
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    metrics, weights, contributions = [], {}, []
    predictions = {"logP": y, "linear_cv": linear_cv(x, y)}
    print("МНК CV", scores(y, predictions["linear_cv"]))
    for width in WIDTHS:
        for mode in MODES:
            key = f"{mode}_{width}"
            params, steps, converged = fit(x, y, width, mode)
            for name, value in zip(("W1", "b1", "w2", "b2"), params):
                weights[f"{key}_{name}"] = value
            pred = predict(x, params)
            cv, importance = cross_validate(x, y, width, mode)
            predictions[key] = pred
            predictions[key + "_cv"] = cv
            if mode == "constant":
                contributions.append(importance)
            row = [mode, width, steps, converged, *scores(y, pred), *scores(y, cv)]
            metrics.append(row)
            print(*row[:4], *(f"{v:.4f}" for v in row[4:]), flush=True)
    np.savez(out / "weights.npz", **weights)
    save(out / "metrics.csv", "mode hidden steps converged RMSE R2 CV_RMSE CV_R2".split(), metrics)
    save(out / "predictions.csv", ["Вещество", *predictions], zip(names, *predictions.values()))
    avg = np.mean(contributions, axis=0)
    save(out / "importance.csv", ["feature", *WIDTHS, "mean_delta_MSE"],
         zip(FEATURES, *contributions, avg))
    for j in np.argsort(-avg):
        print(FEATURES[j], round(avg[j], 5))


if __name__ == "__main__":
    main()
