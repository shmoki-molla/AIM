from pathlib import Path

import numpy as np

from .attention import attention, count_parameters, example, jacobian, softmax


def main():
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    x, w, b, p = example()
    d, n = x.shape
    print(f"N={n}, D={d}, H={d*n}", count_parameters(n, d))
    y, a = attention(x, w, b)
    yp, ap = attention(x @ p, w, b)
    errors = []
    for name, actual, expected in [("A", ap, p.T @ a @ p), ("Sa", yp, y @ p)]:
        np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)
        errors.append(f"{name}: {np.max(abs(actual-expected)):.4e}")
    print(*errors, sep="\n")
    (out / "verification.txt").write_text("\n".join(errors) + "\n", encoding="utf-8")
    z = np.array([-3., 1., 100., 5., -1.])
    j = jacobian(z)
    np.savetxt(out / "softmax.csv", np.column_stack((z, softmax(z))),
               delimiter=",", header="z,y", comments="")
    np.savetxt(out / "jacobian.csv", j, delimiter=",", header="z1,z2,z3,z4,z5", comments="")
    print("softmax =", softmax(z))
    print("J =", j)


if __name__ == "__main__":
    main()
