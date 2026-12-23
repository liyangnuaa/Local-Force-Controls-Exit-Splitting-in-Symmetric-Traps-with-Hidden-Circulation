"""Reproduce the four-state-ring threshold tests and Fig. 1.

Run ``python numerics/four_state.py``. The asymptotic calculation uses only
the endpoint force. The independent backward calculation uses the full grid.
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit
from scipy.integrate import quad
from scipy.linalg import eig
from scipy.optimize import brentq

from reproduce import B, D, U, V, FIGURES, eliminate, restore, set_figure_type, write_table


ARRANGEMENTS = {
    "I": np.array([-1., -.3, 1., .3]),
    "II": np.array([-1., -.3, .3, 1.]),
}
EPSILONS = (.006, .01, .025, .05, .075, .10, .15, .20, .30)


def generator(n, clockwise, counterclockwise):
    identity = np.eye(n)
    return (clockwise * np.roll(identity, 1, axis=1)
            + counterclockwise * np.roll(identity, -1, axis=1)
            - (clockwise + counterclockwise) * identity)


def endpoint_weight(q, force, inward_force):
    n = len(force)
    identity = np.eye(n)

    def perron(p):
        matrix = q.T + p * np.diag(force)
        values, left, right = eig(matrix, left=True, right=True)
        index = np.argmax(values.real)
        r = right[:, index].real
        r = r / r.sum()
        l = left[:, index].real
        l = l / (l @ r)
        return matrix, r, l

    # Summing the eigenvector equation gives Lambda/p = force @ r. This
    # identity avoids subtracting two noisy eigenvalues at small momentum.
    def endpoint_relation(p):
        return D * p + force @ perron(p)[1] - inward_force

    momentum = brentq(endpoint_relation, 0., inward_force / D + 1.)

    def log_transport_derivative(p):
        matrix, r, l = perron(p)
        mean = force @ r
        velocity = l @ (force * r)
        bordered = np.block([[matrix - p * mean * identity, r[:, None]],
                             [np.ones((1, n)), np.zeros((1, 1))]])
        derivative = np.linalg.solve(bordered, np.r_[(velocity - force) * r, 0.])[:n]
        shift = D * p - mean
        return (force @ derivative - l @ ((shift + force) * derivative)) / (shift + velocity)

    transport = np.exp(quad(log_transport_derivative, 0., momentum, epsabs=1e-11)[0])
    drift = np.diag(force - inward_force)
    companion = np.block([[np.zeros((n, n)), identity], [-q.T / D, -drift / D]])
    modes, vectors = eig(companion)
    include = (modes.real < -1e-8) | (np.abs(modes) < 1e-8)
    if np.count_nonzero(include) != n:
        raise ArithmeticError("Wrong dimension of the non-growing boundary modes")
    r = perron(momentum)[1]
    stable = vectors[:n, include]
    coefficients = np.linalg.solve(stable, -r)
    flux = D * np.sum(momentum * r + (stable * modes[include]) @ coefficients)
    if abs(flux.imag) > 1e-9 or flux.real <= 0.:
        raise ArithmeticError("The boundary flux must be real and outward")
    return momentum, transport, flux.real


@njit
def sweep(direction, epsilon, half, q, force, family=0, endpoint=B):
    """Eliminate four-state spatial layers without subtracting escape rates."""
    h = B / half
    diffusion = epsilon * D / h**2
    n = len(force)
    sink = 2*n
    rates = np.zeros((sink+1, sink+1))
    prior = np.zeros((n, n+1))
    log_scale = 0.
    multiplier = np.ones(1)
    for layer in range(1, half):
        x = direction * (half - layer) * h
        neighbor = x - direction*h
        drift = restore(x, B, family, endpoint, 0.)
        inner_drift = restore(neighbor, B, family, endpoint, 0.)
        rates[:, :] = 0.
        for i in range(n):
            for j in range(n):
                if j != i:
                    rates[i, j] = prior[i, j] + q[i, j] / epsilon
            outward = diffusion + direction * (force[i] + drift) / (2*h)
            inward = diffusion - direction * (force[i] + drift) / (2*h)
            outward_neighbor = diffusion + direction * (force[i] + inner_drift) / (2*h)
            if min(outward, inward, outward_neighbor) < 0.:
                raise ValueError("Refine the spatial grid to keep all rates positive")
            rates[i, sink] = prior[i, n] + (outward if layer == 1 else 0.)
            rates[i, n+i] = inward
            rates[n+i, i] = outward_neighbor
        for i in range(n):
            eliminate(rates, i, sink, multiplier)
        prior[:, :] = rates[n:sink, n:sink+1]
        sink_norm = np.max(prior[:, n])
        if sink_norm < 1e-70:
            prior[:, n] /= sink_norm
            log_scale += np.log(sink_norm)
            multiplier[0] = np.exp(log_scale)
    return prior, log_scale


@njit
def backward(epsilon, half, q, force, family=0, endpoint=B):
    """Average the central splitting probabilities; default to the harmonic Fig. 1 trap."""
    n = len(force)
    left, log_left = sweep(-1, epsilon, half, q, force, family, endpoint)
    right, log_right = sweep(1, epsilon, half, q, force, family, endpoint)
    multipliers = np.exp(np.array([log_left, log_right]))
    probability = 0.
    for initial in range(n):
        rates = np.zeros((n+2, n+2))
        for row in range(n):
            i = (initial + row + 1) % n
            for col in range(n):
                j = (initial + col + 1) % n
                if i != j:
                    rates[row, col] = left[i, j] + right[i, j] + q[i, j]/epsilon
            rates[row, n] = left[i, n]
            rates[row, n+1] = right[i, n]
        for row in range(n-1):
            eliminate(rates, row, n, multipliers)
        log_odds = log_right - log_left + np.log(rates[n-1, n+1]) - np.log(rates[n-1, n])
        probability += 1. / (1. + np.exp(-log_odds)) / n
    return probability


def compute():
    results = []
    for name, force in ARRANGEMENTS.items():
        for orientation, u, v in [("forward", U, V), ("reverse", V, U)]:
            q = generator(len(force), u, v)
            momentum, k_right, j_right = endpoint_weight(q, force, B)
            _, k_left, j_left = endpoint_weight(q, -force, B)
            predicted = k_right*j_right / (k_right*j_right + k_left*j_left)
            for epsilon in EPSILONS:
                halves = [math.ceil(B*m/epsilon) for m in (60, 120, 240)]
                p = [backward(epsilon, half, q, force) for half in halves]
                extrap = [p[i+1] + (p[i+1]-p[i])/((halves[i+1]/halves[i])**2-1.)
                          for i in (0, 1)]
                results.append(dict(order=name, orientation=orientation, u=u, v=v,
                                    D=D, b=B, epsilon=epsilon, p_b=momentum,
                                    K_right=k_right, j_right=j_right,
                                    K_left=k_left, j_left=j_left, prediction=predicted,
                                    n_half_coarse=halves[0], n_half_middle=halves[1],
                                    n_half_fine=halves[2], p_coarse=p[0], p_middle=p[1],
                                    p_fine=p[2], p_extrapolated=extrap[-1],
                                    extrapolation_change=abs(extrap[1]-extrap[0])))
    return results


def plot(rows):
    set_figure_type(8)
    plt.rcParams.update({'axes.linewidth': .65})
    fig = plt.figure(figsize=(3.35, 2.90), layout='constrained')
    layout = fig.add_gridspec(2, 2, height_ratios=[.77, 1.40])
    direct, reverse, neutral = '#15568a', '#a94323', '#52565b'
    positions = np.array([[-.78, .38], [.78, .38], [.78, -.38], [-.78, -.38]])
    for col, (name, levels) in enumerate(ARRANGEMENTS.items()):
        ax = fig.add_subplot(layout[0, col])
        ax.set(xlim=(-1.17, 1.17), ylim=(-.72, .84), aspect='equal')
        ax.axis('off')
        ax.text(.5, .99, f'Order {name}', transform=ax.transAxes,
                ha='center', va='top', weight='bold', fontsize=7.6)
        for i, pos in enumerate(positions):
            end = positions[(i+1) % len(positions)]
            relative_pad = np.array([.31, .17]) if end[1] == pos[1] else np.array([.16, .25])
            step = np.sign(end-pos) * relative_pad
            ax.annotate('', xy=end-step, xytext=pos+step,
                        arrowprops=dict(arrowstyle='-|>', color=neutral, lw=.75,
                                        mutation_scale=7., shrinkA=0., shrinkB=0.))
            ax.text(*pos, f'${levels[i]:+g}$', ha='center', va='center', fontsize=8)
    ax = fig.add_subplot(layout[1, :])
    for orientation, color, marker in [('forward', direct, 'o'), ('reverse', reverse, 's')]:
        rows_ii = [r for r in rows if r['order'] == 'II' and r['orientation'] == orientation]
        ax.axhline(100*rows_ii[0]['prediction'], color=color, lw=.8, ls=(0,(4,2)))
        ax.plot([r['epsilon'] for r in rows_ii], [100*r['p_extrapolated'] for r in rows_ii],
                ls='none', marker=marker, ms=3.5, mfc='white', mec=color, mew=.9,
                label=f'II, {orientation}')
    rows_i = [r for r in rows if r['order'] == 'I' and r['orientation'] == 'forward']
    ax.axhline(50., color=neutral, lw=.8)
    ax.plot([r['epsilon'] for r in rows_i], [100*r['p_extrapolated'] for r in rows_i],
            ls='none', marker='D', ms=2.8, color=neutral, label='I, either')
    ax.set(xscale='log', xlim=(.0047,.39), ylim=(28.5, 63.5),
           xlabel=r'Noise scale $\varepsilon$', ylabel=r'Right exits (\%)', yticks=[40, 50, 60])
    ax.set_xticks([.006, .025, .1, .3], ['0.006', '0.025', '0.1', '0.3'])
    ax.tick_params(axis='both', which='major', length=3, pad=2)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='lower center', frameon=False, ncol=3, fontsize=6.8,
              handletextpad=.28, columnspacing=1.2, borderaxespad=.05)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES/'four-state.pdf',backend='pgf')
    plt.close(fig)


if __name__ == '__main__':
    rows = compute()
    write_table('four_state.csv', rows)
    plot(rows)
