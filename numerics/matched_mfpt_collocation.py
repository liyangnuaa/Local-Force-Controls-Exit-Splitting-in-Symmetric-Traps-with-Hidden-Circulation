"""Independent continuum collocation check of the three reported mean times.

Run python numerics/matched_mfpt_collocation.py after matched_mfpt.py.
Requires NumPy and SciPy.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp


HERE = Path(__file__).resolve().parent


def collocation_mean(shape):
    epsilon, diffusivity, b = 0.06, 0.025, 0.75
    forces = np.array([-1., 0., 1.])
    q = np.array([[-1.02, 1., 0.02], [0.02, -1.02, 1.], [1., 0.02, -1.02]])
    # Use a common time unit so relative collocation residuals are resolved
    # both in the well interior and in the steep absorbing layers.
    unit = 1.e5

    def jacobian(x, _state):
        restoring = -x * (1 + shape * (1 - (x / b)**2))
        jac = np.zeros((6, 6, len(x)))
        # State variables are the internal-state mean, differences from T_2,
        # and all three derivatives, expressed in the same time unit.
        jac[0, 3:] = 1. / 3
        jac[1, 3] = jac[2, 4] = 1.
        jac[1, 5] = jac[2, 5] = -1.
        jac[3:, 1:3] = -q[:, :2, None] / (epsilon**2 * diffusivity)
        for state, force in enumerate(forces):
            jac[3 + state, 3 + state] = -(restoring + force) / (epsilon * diffusivity)
        return jac

    def derivative(x, state):
        result = np.einsum("ijn,jn->in", jacobian(x, state), state)
        result[3:] -= 1. / (unit * epsilon * diffusivity)
        return result

    def boundary(left, right):
        return np.r_[left[:3], right[:3]]

    x = np.linspace(-b, b, 151)
    sol = solve_bvp(derivative, boundary, x, np.zeros((6, len(x))),
                    fun_jac=jacobian, tol=3.e-7, max_nodes=50000)
    if not sol.success:
        raise ArithmeticError(sol.message)
    return unit * sol.sol(0.)[0]


def main():
    with (HERE / "matched_mfpt.csv").open(encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if float(row["epsilon"]) == .06]
    for row in rows:
        shape = float(row["c"])
        mean = collocation_mean(shape)
        error = abs(mean / float(row["mean_extrapolated"]) - 1.)
        print(f"c={shape:+.2f}  collocation_mean={mean:.10g}  relative_difference={error:.3g}")
        if error > 2.e-5:
            raise ArithmeticError("Collocation check failed")


if __name__ == "__main__":
    main()
