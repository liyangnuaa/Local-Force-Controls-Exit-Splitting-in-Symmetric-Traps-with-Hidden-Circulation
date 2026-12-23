"""Transfer the measured weak-force bias of the order-II four-state ring to a saddle.

Run python numerics/four_state_transfer.py. The two finite-interval solves do
not use half-space data. The reversed ring is solved separately in both traps.
"""
import math

import numpy as np
from scipy.linalg import eig

from four_state import ARRANGEMENTS, backward, generator
from reproduce import B, D, U, V, write_table


FORCE = ARRANGEMENTS["II"]
MESHES = (60, 120, 240)
REGULAR_FORCES = (0.04, 0.02, 0.01)
SADDLE_NOISE = (0.0004, 0.0001, 0.000025)


def cell_and_wall(q):
    """Solve the centered backward cell and zero-force half-space equations."""
    n = len(FORCE)
    ones = np.ones(n)
    bordered = np.block([[q, ones[:, None]], [ones[None, :], np.zeros((1, 1))]])
    chi = np.linalg.solve(bordered, np.r_[-FORCE, 0.])[:n]
    deff = D + FORCE @ chi / n
    identity = np.eye(n)
    pencil = np.block([[np.zeros((n, n)), identity], [-q/D, np.diag(FORCE)/D]])
    roots, modes = eig(pencil)
    stable = roots.real < -1.e-6
    if np.count_nonzero(stable) != n-1:
        raise ArithmeticError("Wrong number of decaying half-space modes")
    length = np.linalg.solve(np.column_stack([ones, modes[:n, stable]]), chi)[0]
    if abs(length.imag) > 1.e-9:
        raise ArithmeticError("Nonreal extrapolation length")
    return deff, length.real


def solve_case(q, geometry, force, epsilon):
    family = 2 if geometry == "saddle" else 0
    halves = [math.ceil(B*m/epsilon) for m in MESHES]
    p = [backward(epsilon, n, q, FORCE, family, force) for n in halves]
    extrap = [p[i+1]+(p[i+1]-p[i])/((halves[i+1]/halves[i])**2-1.)
              for i in (0, 1)]
    scale = math.sqrt(epsilon) if geometry == "saddle" else force
    return dict(geometry=geometry, endpoint_force=force, epsilon=epsilon,
                b=B, n_half_coarse=halves[0], n_half_middle=halves[1],
                n_half_fine=halves[2], p_coarse=p[0], p_middle=p[1],
                p_fine=p[2], p_extrapolated=extrap[-1],
                backward_ratio=(extrap[-1]-.5)/scale,
                ratio_mesh_change=abs(extrap[1]-extrap[0])/scale)


def run():
    rows = []
    cases = [("regular", f, .1*f*f) for f in REGULAR_FORCES]
    cases += [("saddle", 0., eps) for eps in SADDLE_NOISE]
    for orientation, u, v in (("forward", U, V), ("reverse", V, U)):
        q = generator(4, u, v)
        deff, length = cell_and_wall(q)
        deff_rev, length_rev = cell_and_wall(q.T)
        if abs(deff-deff_rev) > 1.e-12:
            raise ArithmeticError("Diffusivity must be invariant under reversal")
        slope = (length_rev-length)/(4*deff)
        factor = math.sqrt(4*deff/math.pi)  # g=2 for the saddle trap.
        solution = [solve_case(q, *case) for case in cases]
        interior = min((r for r in solution if r["geometry"] == "regular"),
                       key=lambda r:r["endpoint_force"])
        transferred = interior["backward_ratio"]*factor
        for r in solution:
            saddle = r["geometry"] == "saddle"
            rows.append(dict(order="II", orientation=orientation, u=u, v=v,
                             D=D, D_eff=deff, ell_direct=length,
                             ell_reversed=length_rev, g=2., **r,
                             wall_prediction=slope*factor if saddle else slope,
                             well_force=interior["endpoint_force"],
                             well_epsilon=interior["epsilon"],
                             well_to_saddle_prediction=transferred,
                             relative_transfer_difference=(
                                 abs(r["backward_ratio"]/transferred-1.)
                                 if saddle else None)))
    return rows


if __name__ == "__main__":
    write_table("four_state_transfer.csv", run())
