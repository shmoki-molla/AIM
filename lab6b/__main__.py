import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .optimization import EPOCHS, INITIAL, RATES, X, Y, function, minima, predict, train

OUT = Path(__file__).with_name("results")
LABELS = ["Прямая", "Парабола", "Сеть ReLU"]
COLORS = ["#006a7a", "#ce5a21", "#6352a5"]


def finish(fig, filename):
    for ax in fig.axes:
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / filename, dpi=145)
    plt.close(fig)


def task_one():
    points = minima()
    best = min(points, key=function)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    grid = np.linspace(0, 1, 1001)
    ax.plot(grid, function(grid), color=COLORS[0], lw=2)
    for z in points:
        print(z, function(z))
        ax.scatter(z, function(z), color=COLORS[1], zorder=3)
        ax.annotate(f"({z:.5f}, {function(z):.5f})", (z, function(z)),
                    xytext=(10, 4), textcoords="offset points")
    ax.set(xlabel="z", ylabel="f(z)", title=f"Глобальный минимум при z ≈ {best:.6f}", ylim=(.23, 1.03))
    finish(fig, "minimum.png")


def experiment(penalty, writer):
    suffix = "l2" if penalty else "plain"
    grid = np.linspace(0, 2, 301)
    fig, axes = plt.subplots(4, 3, figsize=(12, 10), sharex=True, sharey=True,
                             layout="constrained")
    curves, panels = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for col, model in enumerate(INITIAL):
        axes[0, col].set_title(LABELS[col])
        panels[col].set_title(LABELS[col])
        for row, method in enumerate(RATES):
            ax = axes[row, col]
            ax.scatter(X, Y, s=22, color="#26374c", zorder=5)
            if col == 0:
                ax.set_ylabel(method + "  ·  y")
            if row == 3:
                ax.set_xlabel("x")
            for color, batch in zip(COLORS, [12] if method == "GD" else [2, 4, 6]):
                p, history = train(model, method, batch, penalty)
                sse = np.sum((predict(model, X, p)-Y)**2)
                writer.writerow([penalty, model, method, batch, EPOCHS*len(X)//batch,
                                 sse, np.linalg.norm(p), history[-1], *p, *([""]*(7-len(p)))])
                ax.plot(grid, predict(model, grid, p), color=color, label=f"B={batch}", lw=1.8)
                if batch in (4, 12):
                    panels[col].semilogy(history, label=method, lw=1.3)
            if col == 2:
                ax.legend(fontsize=8, loc="lower right")
        panels[col].set_xlabel("Эпоха")
    panels[0].set_ylabel("Полная функция потерь")
    panels[-1].legend()
    curves.suptitle(f"Обучение при λ = {penalty}  ·  GD на 12 точках, остальные методы на батчах по 4")
    fig.suptitle(f"Прогнозы трёх моделей  ·  λ = {penalty}", fontsize=15)
    finish(fig, f"fits_{suffix}.png")
    finish(curves, f"loss_{suffix}.png")


def main():
    OUT.mkdir(exist_ok=True)
    task_one()
    with (OUT / "metrics.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("lambda model method batch updates SSE norm objective p1 p2 p3 p4 p5 p6 p7".split())
        for penalty in (0., .1):
            experiment(penalty, writer)


if __name__ == "__main__":
    main()
