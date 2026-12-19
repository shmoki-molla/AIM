import csv
from pathlib import Path

import numpy as np

FEATURES = "RNH2 R2NH R3N ROPO3 ROH RCHO RCOR RCOOH RCOOR ROR RSO2NR RSR RF RCl RBr RSO2R C RINGS AROMATIC HBA1 HBA2 HBD PSA MR".split()


def load():
    with Path(__file__).with_name("lipo.csv").open(encoding="utf-8-sig", newline="") as src:
        reader = csv.reader(src)
        if next(reader) != ["Вещество", "logP", *FEATURES]:
            raise ValueError("Неверный порядок столбцов")
        rows = list(reader)
    values = np.array([row[1:] for row in rows], dtype=float)
    if values.shape != (82, 25) or not np.isfinite(values).all():
        raise ValueError("Ожидаются 82 полные записи")
    return [row[0] for row in rows], values[:, 1:], values[:, 0]


def save(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def scores(y, pred):
    mse = np.mean((y - pred)**2)
    return np.sqrt(mse), 1 - mse / y.var()


def folds(x):
    for test in np.array_split(np.random.default_rng(42).permutation(len(x)), 5):
        train = np.setdiff1d(np.arange(len(x)), test)
        yield train, test


def scaling(x):
    std = x.std(axis=0)
    return x.mean(axis=0), np.where(std == 0, 1, std)


def linear_cv(x, y):
    pred = np.empty_like(y)
    for train, test in folds(x):
        mean, scale = scaling(x[train])
        z = (x - mean) / scale
        center = y[train].mean()
        b = np.linalg.lstsq(z[train], y[train] - center, rcond=None)[0]
        pred[test] = center + z[test] @ b
    return pred
