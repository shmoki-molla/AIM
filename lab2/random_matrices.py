"""Генерация ансамблей и статистика расстояний между уровнями."""

from dataclasses import dataclass
from itertools import product
import math

import numpy as np


SIZES = (2, 4, 16)
DISTRIBUTIONS = ("normal", "bernoulli")
CONSTRUCTIONS = ("symmetrize", "symmetric")


@dataclass
class EnsembleResult:
    size: int
    distribution: str
    construction: str
    pair_index: int  # Индекс меньшего собственного числа, отсчёт с нуля.
    eigenvalues: np.ndarray
    gaps: np.ndarray
    normalized_gaps: np.ndarray
    mean_gap: float
    zero_fraction: float
    near_zero_fraction: float
    ks_distance: float


def generate_ensemble(size, count, distribution, rng, construction="symmetrize"):
    """A+A.T по теории либо независимый верхний треугольник с отражением."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 2:
        raise ValueError("Размер должен быть целым числом не меньше 2.")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("Количество матриц должно быть положительным целым.")
    if distribution not in DISTRIBUTIONS or construction not in CONSTRUCTIONS:
        raise ValueError("Неизвестное распределение или способ построения.")
    shape = (count, size, size)
    if distribution == "normal":
        a = rng.normal(0.0, 1.0, shape)
    else:
        a = (2 * rng.integers(0, 2, shape) - 1).astype(float)
    if construction == "symmetrize":
        return a + a.transpose(0, 2, 1)
    upper = np.triu(a)
    return upper + np.triu(a, 1).transpose(0, 2, 1)


def wigner_density(s):
    """Формула (15): плотность для нормированных расстояний s >= 0."""
    s = np.asarray(s, dtype=float)
    positive = np.maximum(s, 0.0)
    return np.where(s >= 0, math.pi * positive / 2 * np.exp(-math.pi * positive**2 / 4), 0.0)


def wigner_cdf(s):
    s = np.maximum(np.asarray(s, dtype=float), 0.0)
    return -np.expm1(-math.pi * s**2 / 4)


def ks_distance(samples):
    """Расстояние эмпирической CDF от CDF Вигнера; это не p-value."""
    ordered = np.sort(samples)
    n = ordered.size
    if n == 0:
        raise ValueError("Выборка не должна быть пустой.")
    theoretical = wigner_cdf(ordered)
    return float(max(np.max(np.arange(1, n + 1) / n - theoretical),
                     np.max(theoretical - np.arange(n) / n)))


def analyze_ensemble(matrices, distribution, construction, pair_index=None):
    matrices = np.asarray(matrices, dtype=float)
    if (matrices.ndim != 3 or matrices.shape[0] == 0
            or matrices.shape[1] < 2 or matrices.shape[1] != matrices.shape[2]):
        raise ValueError("Нужен непустой ансамбль квадратных матриц размера >= 2.")
    if not np.all(np.isfinite(matrices)):
        raise ValueError("Элементы матриц должны быть конечными.")
    if not np.allclose(matrices, matrices.transpose(0, 2, 1), rtol=0, atol=1e-12):
        raise ValueError("Матрицы должны быть симметричными.")
    size = matrices.shape[1]
    k = size // 2 - 1 if pair_index is None else pair_index
    if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k < size - 1:
        raise ValueError("Индекс пары должен быть целым от 0 до n-2.")
    eigenvalues = np.sort(np.linalg.eigvalsh(matrices), axis=1)
    gaps = eigenvalues[:, k + 1] - eigenvalues[:, k]
    # У вырожденных дискретных матриц eigvalsh может вернуть щель порядка eps.
    tolerance = 64 * np.finfo(float).eps * np.maximum(1.0, np.max(np.abs(eigenvalues), axis=1))
    gaps[gaps <= tolerance] = 0.0
    mean_gap = float(np.mean(gaps))
    if mean_gap <= 0:
        raise ValueError("Средний зазор равен нулю: нормировка невозможна.")
    normalized = gaps / mean_gap
    return EnsembleResult(size, distribution, construction, k, eigenvalues, gaps,
                          normalized, mean_gap, float(np.mean(gaps == 0)),
                          float(np.mean(normalized < 0.1)), ks_distance(normalized))


def bernoulli_2x2_exact(construction="symmetrize"):
    """Аналитический закон и независимая проверка перебором 16 или 8 матриц."""
    if construction == "symmetrize":
        gaps = np.array([0.0, 4.0, 4 * math.sqrt(2)])
        probabilities = np.array([0.25, 0.5, 0.25])
        enumerated = [math.hypot(2 * (d - a), 2 * (b + c))
                      for a, b, c, d in product((-1, 1), repeat=4)]
    elif construction == "symmetric":
        gaps = np.array([2.0, 2 * math.sqrt(2)])
        probabilities = np.array([0.5, 0.5])
        enumerated = [math.hypot(c - a, 2 * b)
                      for a, b, c in product((-1, 1), repeat=3)]
    else:
        raise ValueError("Неизвестный способ построения.")
    mean = float(gaps @ probabilities)
    return {"gaps": gaps, "probabilities": probabilities,
            "mean": mean, "normalized_gaps": gaps / mean,
            "enumerated_gaps": np.array(enumerated)}
