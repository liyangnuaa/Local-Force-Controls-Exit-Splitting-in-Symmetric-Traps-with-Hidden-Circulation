"""Full mean first-passage times and splitting probabilities for matched traps.

Run python numerics/matched_mfpt.py. Only Python's standard library is used.
The full centered finite-difference systems are solved by banded Gaussian
elimination in 50-digit decimal arithmetic. No escape action or prefactor
enters these equations.
"""
import csv
from decimal import Decimal, localcontext
from pathlib import Path


HERE = Path(__file__).resolve().parent
ZERO, ONE = Decimal(0), Decimal(1)
B = Decimal("0.75")
D = Decimal("0.025")
U, V = ONE, Decimal("0.02")
SHAPES = [Decimal("-0.75"), ZERO, Decimal("0.75")]
EPSILONS = [Decimal("0.10"), Decimal("0.06"), Decimal("0.04")]
MESHES = (60, 120, 240)
STATES = 3


def solve_grid(epsilon, shape, mesh):
    half = int((B * mesh / epsilon).to_integral_value(rounding="ROUND_CEILING"))
    h = B / half
    spatial_points = 2 * half - 1
    size = STATES * spatial_points
    width = STATES  # largest column offset in spatial-layer ordering
    band = [[ZERO] * (2 * width + 1) for _ in range(size)]
    time_rhs = [ONE] * size
    prob_rhs = [ZERO] * size
    diffusion = epsilon * D / h**2
    forward, reverse = U / epsilon, V / epsilon
    diagonal = 2 * diffusion + forward + reverse
    spatial_rates = []
    for layer in range(spatial_points):
        x = (layer + 1 - half) * h
        force = -x * (1 + shape * (1 - (x / B)**2))
        for state in range(STATES):
            i = layer * STATES + state
            drift = (force + state - 1) / (2 * h)
            left, right = diffusion - drift, diffusion + drift
            if min(left, right) <= 0:
                raise ValueError("Spatial jump rates must be positive")
            spatial_rates.append((left, right))
            row = band[i]
            row[width] = diagonal
            row[width + (state + 1) % STATES - state] = -forward
            row[width + (state - 1) % STATES - state] = -reverse
            if layer > 0:
                row[0] = -left
            if layer < spatial_points - 1:
                row[-1] = -right
            else:
                prob_rhs[i] = right  # right boundary value of the committor

    # Dirichlet -L is a nonsingular M-matrix, with positive elimination pivots.
    for k in range(size):
        pivot_row = band[k]
        pivot = pivot_row[width]
        if pivot <= 0:
            raise ArithmeticError("Nonpositive elimination pivot")
        end = min(size, k + width + 1)
        for j in range(k + 1, end):
            row = band[j]
            offset = width + k - j
            factor = row[offset] / pivot
            if not factor:
                continue
            for step in range(1, end - k):
                row[offset + step] -= factor * pivot_row[width + step]
            time_rhs[j] -= factor * time_rhs[k]
            prob_rhs[j] -= factor * prob_rhs[k]
    for k in reversed(range(size)):
        row = band[k]
        for step in range(1, min(width + 1, size - k)):
            time_rhs[k] -= row[width + step] * time_rhs[k + step]
            prob_rhs[k] -= row[width + step] * prob_rhs[k + step]
        time_rhs[k] /= row[width]
        prob_rhs[k] /= row[width]

    # Evaluate the uneliminated backward equations in jump-difference form.
    residual = ZERO
    for i, time in enumerate(time_rhs):
        layer, state = divmod(i, STATES)
        base = layer * STATES
        left, right = spatial_rates[i]
        tleft = time_rhs[i - STATES] if layer else ZERO
        tright = time_rhs[i + STATES] if layer + 1 < spatial_points else ZERO
        lhs = (left * (time - tleft) + right * (time - tright)
               + forward * (time - time_rhs[base + (state + 1) % STATES])
               + reverse * (time - time_rhs[base + (state - 1) % STATES]))
        residual = max(residual, abs(lhs - ONE))
    start = (half - 1) * STATES
    mean = sum(time_rhs[start:start + STATES]) / STATES
    prob = sum(prob_rhs[start:start + STATES]) / STATES
    return h, mean, prob, residual


def extrapolate(grids, column):
    result = []
    for a, b in zip(grids, grids[1:]):
        correction = (b[column] - a[column]) / ((a[0] / b[0])**2 - 1)
        result.append(b[column] + correction)
    return result


def main():
    rows = []
    with localcontext() as context:
        context.prec = 50
        for eps in EPSILONS:
            for shape in SHAPES:
                grids = [solve_grid(eps, shape, mesh) for mesh in MESHES]
                coarse_time, time = extrapolate(grids, 1)
                _, prob = extrapolate(grids, 2)
                rows.append(dict(
                    epsilon=eps, c=shape, h_coarse=grids[0][0], h_fine=grids[-1][0],
                    mean_coarse=grids[0][1], mean_middle=grids[1][1],
                    mean_fine=grids[2][1], mean_extrapolated=time,
                    relative_extrapolation_change=abs(coarse_time / time - 1),
                    right_extrapolated=prob, max_unit_source_residual=max(g[3] for g in grids)))
    with (HERE / "matched_mfpt.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({name: format(value, ".14g") for name, value in row.items()})


if __name__ == "__main__":
    main()
