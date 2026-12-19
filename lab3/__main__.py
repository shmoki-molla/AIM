from pathlib import Path

import numpy as np
from scipy import stats

from .data import FEATURES, linear_cv, load, save, scores


def fit(x, y):
    design = np.column_stack((np.ones(len(x)), x))
    b, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    df = len(y) - rank
    if rank != design.shape[1] or df <= 0:
        raise ValueError("Для t-интервалов нужны полный ранг и положительное число степеней свободы")
    e = y - design @ b
    variance = e @ e / df
    # (XᵀX)⁻¹ = R⁻¹R⁻ᵀ для QR-разложения матрицы плана.
    q, r = np.linalg.qr(design)
    se = np.sqrt(variance) * np.linalg.norm(np.linalg.inv(r), axis=1)
    margin = stats.t.ppf(0.975, df) * se
    return b, e, variance, se, margin, q


def main():
    names, x, y = load()
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    b, e, variance, se, margin, q = fit(x, y)
    n, p = x.shape
    df = n - p - 1
    rmse, r2 = scores(y, y - e)
    cv = linear_cv(x, y)
    leverage = (q**2).sum(axis=1)
    beta = b[1:] * x.std(axis=0) / y.std()
    vif = np.linalg.inv(np.corrcoef(x.T)).diagonal()
    save(out / "coefficients.csv", "term b SE t p lower95 upper95 beta_std VIF".split(),
         zip(["intercept", *FEATURES], b, se, b/se, 2*stats.t.sf(abs(b/se), df),
             b-margin, b+margin, ["", *beta], ["", *vif]))
    save(out / "residuals.csv", "Вещество logP fitted residual leverage cv_prediction".split(),
         zip(names, y, y-e, e, leverage, cv))
    a = np.column_stack((y, x))
    save(out / "sample.csv", "variable min mean max std nonzero".split(),
         zip(["logP", *FEATURES], a.min(0), a.mean(0), a.max(0), a.std(0, ddof=1),
             np.count_nonzero(a, axis=0)))
    # Тест Кёнкера — Бройша — Пагана и RESET с квадратом и кубом прогноза.
    bp = n * (1 - np.var(e**2 - q @ (q.T @ (e**2))) / np.var(e**2))
    extended = np.column_stack((q, (y-e)**2, (y-e)**3))
    resid = y - extended @ np.linalg.lstsq(extended, y, rcond=None)[0]
    reset = ((e @ e) / (resid @ resid) - 1) * (df - 2) / 2
    f = r2 / (1-r2) * df / p
    metrics = dict(n=n, rank=q.shape[1], df=df, SSE=e@e, s2=variance, s=np.sqrt(variance),
                   RMSE=rmse, R2=r2, adjusted_R2=1-(1-r2)*(n-1)/df, F=f,
                   F_p=stats.f.sf(f,p,df), t95=stats.t.ppf(.975,df),
                   Shapiro_p=stats.shapiro(e).pvalue, Koenker_p=stats.chi2.sf(bp,p),
                   RESET_p=stats.f.sf(reset,2,df-2), CV_RMSE=scores(y,cv)[0],
                   CV_R2=scores(y,cv)[1])
    save(out / "metrics.csv", ["metric", "value"], metrics.items())
    for key, value in metrics.items():
        print(f"{key} = {value:.7g}")
    for j in np.argsort(-abs(beta)):
        print(FEATURES[j], round(beta[j], 4), round(vif[j], 2), abs(b[j+1]) > margin[j+1])
    print("Единичный рычаг:", [names[i] for i in np.flatnonzero(np.isclose(leverage, 1))])


if __name__ == "__main__":
    main()
