"""Воспроизводимый эксперимент, рисунки, исходные результаты и отчёт."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .random_matrices import (
    CONSTRUCTIONS, DISTRIBUTIONS, SIZES, analyze_ensemble,
    bernoulli_2x2_exact, generate_ensemble, wigner_density,
)


def draw_panel(ax, result, bins):
    s = result.normalized_gaps
    # Диапазон включает всю выборку: плотность не перенормируется по обрезанному хвосту.
    edges = np.linspace(0, max(4.0, float(s.max()) * 1.02), bins + 1)
    ax.hist(s, bins=edges, density=True, alpha=0.65, color="#487bb0", label="Эксперимент")
    x = np.linspace(0, edges[-1], 600)
    ax.plot(x, wigner_density(x), color="#b83436", lw=2, label="Формула (15)")
    ax.set(title=f"{result.size}×{result.size}; k={result.pair_index + 1}; D={result.ks_distance:.3f}",
           xlabel="s = (λ[k+1] − λ[k]) / средний зазор", ylabel="Плотность вероятности")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)


def save_data(output, result):
    name = f"{result.construction}_{result.distribution}_{result.size}x{result.size}"
    path = output / "data" / f"{name}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["matrix", *[f"lambda_{i+1}" for i in range(result.size)], "gap", "normalized_gap"])
        for i, eigenvalues in enumerate(result.eigenvalues):
            writer.writerow([i + 1, *eigenvalues, result.gaps[i], result.normalized_gaps[i]])
    return name


def make_report(results, count, seed, bins):
    lines = [
        "# Лабораторная работа 2. Свойства случайных матриц", "",
        "## Цель и методика (пункты 1–4, 9)", "",
        f"Для каждого распределения и размера 2×2, 4×4, 16×16 сгенерировано по {count} независимых матриц. "
        f"Начальное состояние генератора: seed={seed}; число интервалов гистограмм: {bins}.", "",
        "Исходные независимые величины имеют закон N(0, 1) либо принимают −1 и +1 с вероятностями 1/2. "
        "Основной эксперимент следует разделу 1.3 задания: B=A+Aᵀ. Для нормального ансамбля "
        "диагональные элементы B имеют стандартное отклонение 2, внедиагональные — √2. "
        "Для дискретного ансамбля диагональ равна ±2, внедиагональные элементы равны −2, 0, 2 "
        "с вероятностями 1/4, 1/2, 1/4.", "",
        "Поскольку пункт 9 можно прочитать как требование ±1 непосредственно для элементов итоговой "
        "симметричной матрицы, дополнительно выполнен буквальный вариант: независимо заполняется "
        "верхний треугольник вместе с диагональю, затем отражается нижний. Он обозначен symmetric. "
        "В нормальном варианте symmetric все уникальные элементы имеют N(0,1); это не точный GOE, "
        "поскольку отношение дисперсий диагональных и внедиагональных элементов отличается от GOE.", "",
        "Несимметричные матрицы A непосредственно не исследуются: их спектр может быть комплексным, "
        "и сравнение действительных упорядоченных уровней с формулой (15) потеряло бы смысл.", "",
        "Собственные числа рассчитаны numpy.linalg.eigvalsh и упорядочены по возрастанию. "
        "Для каждой матрицы используется только центральный зазор λ[k+1]−λ[k]: k=1, 2, 8 "
        "для размеров 2, 4, 16 соответственно (нумерация с единицы). Пара постоянна внутри ансамбля. "
        "Зазоры делятся на их выборочное среднее, поэтому среднее нормированных зазоров равно 1. "
        "Зазоры в пределах 64 машинных eps, умноженных на масштаб спектра, считаются нулевыми "
        "для корректного учёта численно расщеплённых кратных уровней.", "",
        "## Гистограммы и сравнение с догадкой Вигнера (пункты 5, 7, 8)", "",
        "На каждом холсте гистограмма нормирована как плотность (сумма высота×ширина = 1) "
        "и наложена функция ρ(s)=(πs/2) exp(−πs²/4), s≥0. Нулевые зазоры включены в выборку. "
        "Весь хвост входит в диапазон гистограммы. Для дискретного закона высота столбиков зависит "
        "от ширины интервала: она не является вероятностью отдельного атома.", "",
        "Близость измеряется D=sup|Fэмп(s)−FВигнер(s)|, где FВигнер(s)=1−exp(−πs²/4). "
        "Чем меньше D, тем ближе распределения. Это описательная метрика, а не p-value: "
        "масштаб оценён по самой выборке, а для дискретных ансамблей присутствуют атомы.", "",
        "| Построение | Закон | n | k | Средний исходный зазор | Среднее s | P(s=0) | P(s<0.1) | D |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(f"| {r.construction} | {r.distribution} | {r.size} | {r.pair_index+1} | "
                     f"{r.mean_gap:.6f} | {np.mean(r.normalized_gaps):.6f} | {r.zero_fraction:.4f} | "
                     f"{r.near_zero_fraction:.4f} | {r.ks_distance:.4f} |")
    for construction in dict.fromkeys(r.construction for r in results):
        for distribution in DISTRIBUTIONS:
            selected = [r for r in results if r.construction == construction and r.distribution == distribution]
            lines += ["", f"### {construction}, {distribution}", "",
                      f"![Гистограммы и формула Вигнера](figures/{construction}_{distribution}.png)", ""]
            for r in selected:
                if distribution == "normal" and construction == "symmetrize" and r.size == 2:
                    comment = "Для GOE 2×2 нормированный теоретический закон в точности совпадает с формулой (15); отклонение связано с конечной выборкой и оценкой среднего."
                elif distribution == "bernoulli" and r.size == 2:
                    comment = "Закон имеет конечное число атомов; гладкая кривая Вигнера не описывает эти пики. Это подтверждается точным выводом ниже."
                elif distribution == "normal" and construction == "symmetric" and r.size == 2:
                    comment = "Из-за неравных дисперсий b и (c−a)/2 точного закона Вигнера нет, хотя отталкивание уровней сохраняется."
                else:
                    comment = "Сравнение отражает конечный размер и выбранную центральную пару; формула Вигнера здесь служит приближением."
                lines.append(f"- n={r.size}: D={r.ks_distance:.4f}, доля s<0.1={r.near_zero_fraction:.4f}, "
                             f"доля нулевых зазоров={r.zero_fraction:.4f}. {comment}")
    for construction in dict.fromkeys(r.construction for r in results):
        normal = [r for r in results if r.construction == construction and r.distribution == "normal"]
        discrete = [r for r in results if r.construction == construction and r.distribution == "bernoulli"]
        lines += ["", f"В этом запуске ({construction}) нормальные ансамбли дают D от "
                  f"{min(r.ks_distance for r in normal):.4f} до {max(r.ks_distance for r in normal):.4f}: "
                  "гистограммы хорошо согласуются с кривой. Для дискретных ансамблей D при n=2,4,16 "
                  f"равно {', '.join(f'{r.ks_distance:.4f}' for r in discrete)} соответственно. "
                  "При n=16 близость существенно выше, чем при малых размерах; при n=2 и n=4 "
                  "видимая структура пиков и вырождений препятствует совпадению с гладкой плотностью."]
    lines += ["", "## Поведение около нуля (пункт 6)", "",
              "Для непрерывного GOE ρ(s)≈πs/2 при s→0: плотность линейно стремится к нулю, "
              "а вероятность малого зазора P(s<ε)≈πε²/4. Это отталкивание уровней. Для матрицы "
              "[[a,b],[b,c]] зазор равен 2√(d²+b²), d=(c−a)/2. Малый зазор требует одновременно "
              "малых b и d; площадь соответствующего кольца пропорциональна s. Точное совпадение "
              "уровней в непрерывном ансамбле имеет вероятность ноль.", "",
              "Для дискретных матриц эти рассуждения о гладкой плотности неприменимы буквально. "
              "В symmetrize 2×2 имеется атом при s=0 с вероятностью 1/4, поэтому первый столбик "
              "не исчезает. В symmetric 2×2 нулевых зазоров нет, но есть запрещённый интервал "
              "от нуля до минимального положительного зазора. В дискретных матрицах больших размеров "
              "возможны кратные уровни; их доли приведены в таблице. При росте n спектральная "
              "статистика может приближаться к непрерывной, но точного совпадения для конечного n не требуется.", "",
              "## Аналитический дискретный случай 2×2 (пункт 10)", "",
              "**Симметризация из теории.** Пусть исходная матрица A=[[u,v],[w,z]], "
              "где четыре независимые величины равновероятно равны ±1. Тогда a=2u, c=2z, "
              "b=v+w, d=z−u. Переменные b и d независимы и обе принимают −2,0,2 "
              "с вероятностями 1/4,1/2,1/4. Поэтому Δ=2√(b²+d²):", "",
              "| Δ | Вероятность |", "|---:|---:|", "| 0 | 1/4 |", "| 4 | 1/2 |", "| 4√2 | 1/4 |", "",
              "EΔ=2+√2. Точно нормированный закон имеет атомы в 0, 4/(2+√2), "
              "4√2/(2+√2) с теми же вероятностями. В эксперименте используется выборочное "
              "среднее, поэтому положения нормированных пиков немного отличаются от этих пределов.", "",
              "**Непосредственно симметричная матрица с элементами ±1.** "
              "Пусть a,b,c независимы и равны ±1. Тогда b²=1, d=(c−a)/2: "
              "d=0 с вероятностью 1/2 и |d|=1 с вероятностью 1/2. "
              "Δ=2 с вероятностью 1/2 и Δ=2√2 с вероятностью 1/2, EΔ=1+√2. "
              "После точной нормировки атомы находятся в 2/(1+√2) и 2√2/(1+√2). "
              "Таким образом, различие двух способов построения принципиально уже для n=2.", "",
              "Аналитические вероятности дополнительно проверены полным перебором 16 исходных "
              "матриц первого варианта и 8 симметричных матриц второго; таблицы содержатся в exact_2x2.json.", "",
              "## Итог и воспроизводимость (пункт 11)", "",
              "Нормальный GOE показывает отталкивание уровней; для размера 2×2 формула Вигнера "
              "точна после теоретической нормировки. Для 4×4 и 16×16 оценивается близость "
              "центральных зазоров к этому приближению. Дискретные ансамбли малых размеров имеют "
              "отдельные пики и возможные вырождения; закон Вигнера не обязан описывать их. "
              "Нельзя ожидать монотонного уменьшения D с размером в каждой отдельной выборке.", "",
              "Отчёт создан программой из фактически рассчитанных данных. CSV в data/ содержат "
              "все упорядоченные собственные числа, исходный и нормированный зазор каждой матрицы; "
              "summary.json содержит параметры и статистику. Повторный запуск с теми же параметрами "
              "и версиями библиотек воспроизводит результаты. Версии записаны в summary.json.", ""]
    return "\n".join(lines)


def run_experiment(count=5000, seed=42, bins=40, constructions=CONSTRUCTIONS, output=None):
    if isinstance(count, bool) or not isinstance(count, int) or count < 1000:
        raise ValueError("По заданию требуется не менее 1000 матриц в каждом ансамбле.")
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise ValueError("Нужно не меньше двух интервалов гистограммы.")
    if not constructions or any(c not in CONSTRUCTIONS for c in constructions):
        raise ValueError("Неизвестный способ построения.")
    output = Path(output) if output is not None else Path(__file__).parent / "results"
    (output / "figures").mkdir(parents=True, exist_ok=True)
    (output / "data").mkdir(exist_ok=True)
    results = []
    for construction in constructions:
        for distribution in DISTRIBUTIONS:
            fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
            fig.suptitle(f"{construction}: {distribution}; по {count} матриц", fontsize=14)
            for ax, size in zip(axes, SIZES):
                # Каждому ансамблю свой поток, независимый от порядка запуска режимов.
                rng = np.random.default_rng(np.random.SeedSequence(
                    [seed, CONSTRUCTIONS.index(construction), DISTRIBUTIONS.index(distribution), size]))
                matrices = generate_ensemble(size, count, distribution, rng, construction)
                result = analyze_ensemble(matrices, distribution, construction)
                results.append(result)
                save_data(output, result)
                draw_panel(ax, result, bins)
            fig.savefig(output / "figures" / f"{construction}_{distribution}.png", dpi=160)
            plt.close(fig)
    summaries = [{"size": r.size, "distribution": r.distribution, "construction": r.construction,
                  "pair_index_zero_based": r.pair_index, "mean_gap": r.mean_gap,
                  "normalized_mean": float(np.mean(r.normalized_gaps)),
                  "zero_fraction": r.zero_fraction, "near_zero_fraction": r.near_zero_fraction,
                  "ks_distance": r.ks_distance} for r in results]
    metadata = {"count": count, "seed": seed, "bins": bins,
                "numpy_version": np.__version__, "matplotlib_version": matplotlib.__version__,
                "ensembles": summaries}
    (output / "summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    exact = {c: {k: v.tolist() if isinstance(v, np.ndarray) else v
                 for k, v in bernoulli_2x2_exact(c).items()} for c in CONSTRUCTIONS}
    (output / "exact_2x2.json").write_text(json.dumps(exact, indent=2), encoding="utf-8")
    (output / "report.md").write_text(make_report(results, count, seed, bins), encoding="utf-8")
    return results


def main():
    parser = argparse.ArgumentParser(description="Лабораторная 2: все пункты задания")
    parser.add_argument("--count", type=int, default=5000, help="Матриц на ансамбль, не меньше 1000")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bins", type=int, default=40)
    parser.add_argument("--construction", choices=(*CONSTRUCTIONS, "both"), default="both")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    modes = CONSTRUCTIONS if args.construction == "both" else (args.construction,)
    try:
        results = run_experiment(args.count, args.seed, args.bins, modes, args.output)
    except ValueError as error:
        parser.error(str(error))
    print(f"Готово: {len(results)} ансамблей, по {args.count} матриц. Отчёт: {args.output / 'report.md'}")


if __name__ == "__main__":
    main()
