"""Test both wall-length predictions against finite-interval backward equations.

Run python numerics/cross_prediction.py from any directory. Both rate
pairs have the same thermal diffusivity. Fig. 4 also reads the four-state
data from four_state_transfer.csv. None of the finite-interval calculations
receives the extrapolation lengths as input.
"""
import math

import matplotlib.pyplot as plt

from reproduce import (B, D, FIGURES, compute, endpoint_prediction, extrapolation_length,
                       read_table, set_figure_type, write_table)


PROTOCOLS = ((1.0, 0.02), (0.35, 0.95))
FORCES = (0.01, 0.02, 0.04, 0.08)
SADDLE_NOISE = (0.000025, 0.0001, 0.0004, 0.0016, 0.0064)
REGULAR_NOISE_FACTOR = 0.1
SADDLE_GRADIENT = 2.0


def test_predictions():
    rows = []
    for u, v in PROTOCOLS:
        deff = D + (u + v) / (3 * (u*u + u*v + v*v))
        ell_direct = extrapolation_length(u, v)
        ell_reversed = extrapolation_length(v, u)
        length_difference = ell_reversed - ell_direct
        regular_slope = length_difference / (4 * deff)
        saddle_coefficient = (length_difference / 4
                              * math.sqrt(2 * SADDLE_GRADIENT / (math.pi * deff)))
        regular_limits = {f: (endpoint_prediction(f, u, v, D) - 0.5) / f
                          for f in FORCES}
        drive = dict(u=u, v=v, D=D, D_eff=deff, ell_direct=ell_direct,
                     ell_reversed=ell_reversed)
        # In the harmonic trap f(x)=-F x/b. Decreasing epsilon/F keeps the
        # action divided by epsilon growing as F tends to zero.
        cases = [('regular', force, REGULAR_NOISE_FACTOR * force**2)
                 for force in FORCES]
        # Resolve the separate epsilon limit at the smallest fixed force.
        for factor in (0.4, 0.2, 0.05):
            cases.append(('fixed_force', FORCES[0], factor * FORCES[0]**2))
        cases.extend(('saddle', 0.0, eps) for eps in SADDLE_NOISE)
        for geometry, force, eps in cases:
            at_saddle = geometry == 'saddle'
            result = compute(eps, B, 2 if at_saddle else 0, force, 0., u, v, D)
            scale = math.sqrt(eps) if at_saddle else force
            rows.append(dict(**drive, geometry=geometry, endpoint_force=force,
                             wall_prediction=saddle_coefficient if at_saddle else regular_slope,
                             fixed_force_endpoint_limit=regular_limits.get(force),
                             backward_ratio=(result['p_extrapolated'] - 0.5) / scale,
                             ratio_mesh_change=result['extrapolation_change'] / scale,
                             **result))
    return rows


def make_figure(three_state_rows, four_state_rows):
    set_figure_type(7)
    plt.rcParams.update({'axes.linewidth': .65, 'legend.frameon': False})
    fig, axes = plt.subplots(1, 2, figsize=(3.40, 2.02))
    fig.subplots_adjust(left=.16, right=.975, bottom=.23, top=.76, wspace=.70)
    drives = [
        ([r for r in three_state_rows if (r['u'], r['v']) == (u, v)],
         rf'3-state $({u:g},{v:g})$', color, marker)
        for (u, v), color, marker in zip(PROTOCOLS, ('#15568a', '#a94323'), ('o', 's'))
    ]
    drives.append(([r for r in four_state_rows if r['order'] == 'II' and r['orientation'] == 'forward'],
                   '4-state II', '#246b59', '^'))
    for rows, label, color, marker in drives:
        regular = [r for r in rows if r['geometry'] == 'regular']
        saddle = [r for r in rows if r['geometry'] == 'saddle']
        well_observation = min(regular, key=lambda r: (r['endpoint_force'], r['epsilon']))
        transferred = well_observation['backward_ratio'] * math.sqrt(
            2 * SADDLE_GRADIENT * well_observation['D_eff'] / math.pi)
        for ax, series, xs, prediction in (
            (axes[0], regular, [r['endpoint_force'] for r in regular], well_observation['wall_prediction']),
            (axes[1], saddle, [math.sqrt(r['epsilon']) for r in saddle], transferred),
        ):
            ax.axhline(prediction, color=color, lw=.80, ls=(0, (3, 2)), zorder=1)
            ax.plot(xs, [r['backward_ratio'] for r in series], ls='none',
                    marker=marker, mfc='white', mec=color, mew=.85, ms=3.8,
                    label=label, zorder=2)
    for ax, title in zip(axes, (r'\textbf{(a)} Harmonic well', r'\textbf{(b)} Barrier top')):
        ax.set_xlim(0, .086)
        ax.set_xticks([0, .04, .08], ['0', '0.04', '0.08'])
        ax.tick_params(direction='out', length=2.9, pad=2, labelsize=6.7)
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.text(0., 1.025, title, transform=ax.transAxes, va='bottom', fontsize=7.2)
    axes[0].set(xlabel=r'Endpoint force $F$', ylabel=r'$(P_R-1/2)/F$',
                ylim=(-.09, .265), yticks=[-.05, .00, .10, .20])
    axes[1].set(xlabel=r'$\sqrt{\varepsilon}$', ylabel=r'$(P_R-1/2)/\sqrt{\varepsilon}$',
                ylim=(-.065, .175), yticks=[-.05, 0, .05, .10, .15])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.50, 1.012),
               ncol=3, fontsize=6.8, handlelength=.85, handletextpad=.30, columnspacing=1.0)
    fig.savefig(FIGURES / 'cross-prediction.pdf', backend='pgf')
    plt.close(fig)


if __name__ == '__main__':
    data = test_predictions()
    write_table('cross_prediction.csv', data)
    make_figure(data, read_table('four_state_transfer'))
