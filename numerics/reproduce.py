"""Recompute manuscript data and vector figures.

Run `python numerics/reproduce.py` from any working directory. Dependencies
are NumPy, SciPy, Numba, and Matplotlib. No input data or random seed is used.
"""
from pathlib import Path
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit
from scipy.integrate import quad
from scipy.linalg import eig
from scipy.optimize import brentq
from scipy.special import ndtr


HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent / "figures"
D, U, V = .025, 1., .02
B = .75
FORCE = np.array([-1., 0., 1.])
DEFF = D + (U + V) / (3 * (U**2 + U * V + V**2))


def read_table(stem):
    return np.genfromtxt(HERE / f'{stem}.csv', delimiter=',', names=True,
                         dtype=None, encoding='utf-8')


def write_table(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@njit
def restore(x, b, family, endpoint, shape):
    if family == 2:  # Fixed field; the saddle remains at B for every boundary.
        return -x * (1 - (x / B)**2)
    z = x / b
    if family == 1:
        return -endpoint * z * (1 + shape * np.sin(np.pi * z)**2)
    return -endpoint * z * (1 + shape * (1 - z*z))


@njit
def eliminate(rates, index, first_sink, sink_multiplier):
    """Eliminate one vertex using positive off-diagonal transition rates."""
    n = rates.shape[0]
    leaving = 0.
    for j in range(index+1, first_sink):
        leaving += rates[index, j]
    for j in range(first_sink, n):
        leaving += rates[index, j]*sink_multiplier[j-first_sink]
    for i in range(index+1, n):
        fraction = rates[i, index] / leaving
        if fraction != 0.:
            for j in range(index+1, n):
                if i != j:
                    rates[i, j] += fraction * rates[index, j]


@njit
def sweep(direction, b, epsilon, half, family, endpoint, shape, u, v, d):
    # Eliminate each three-state spatial layer from an absorbing endpoint
    # towards the origin. The last node of the 7x7 stencil is the absorber.
    h = b / half
    diffusion = epsilon * d / h**2
    prior = np.zeros((3, 4))
    rates = np.zeros((7, 7))
    log_scale = 0.
    sink_multiplier = np.ones(1)
    for layer in range(1, half):
        x = direction * (half-layer) * h
        f = restore(x, b, family, endpoint, shape)
        fnext = restore(x-direction*h, b, family, endpoint, shape)
        rates[:, :] = 0.
        for i in range(3):
            for j in range(3):
                rates[i, j] = prior[i, j]
            rates[i, (i+1) % 3] += u/epsilon
            rates[i, (i+2) % 3] += v/epsilon
            outward = diffusion + direction*(f+FORCE[i])/(2*h)
            inward = diffusion - direction*(f+FORCE[i])/(2*h)
            inward_neighbor = diffusion + direction*(fnext+FORCE[i])/(2*h)
            if min(outward, inward, inward_neighbor) < 0:
                raise ValueError("Mesh does not give positive jump rates")
            rates[i, 6] = prior[i, 3] + (outward if layer == 1 else 0.)
            rates[i, 3+i] = inward
            rates[3+i, i] = inward_neighbor
        for i in range(3):
            eliminate(rates, i, 6, sink_multiplier)
        prior[:, :] = rates[3:6, 3:7]
        # A common log scale keeps exponentially small absorbing rates
        # representable. True rates enter the outgoing sums at every pivot.
        norm = max(prior[0,3], prior[1,3], prior[2,3])
        if norm < 1e-70:
            prior[:,3] /= norm
            log_scale += np.log(norm)
            sink_multiplier[0] = np.exp(log_scale)
    return prior, log_scale


@njit
def committor(epsilon, b, mesh, family, endpoint, shape, u=U, v=V, d=D):
    half = math.ceil(b*mesh/epsilon)
    left, logleft = sweep(-1, b, epsilon, half, family, endpoint, shape, u, v, d)
    right, logright = sweep(1, b, epsilon, half, family, endpoint, shape, u, v, d)
    sink_multiplier = np.array([np.exp(logleft), np.exp(logright)])
    result = 0.
    for init in range(3):
        # Leave the chosen initial state as the last transient vertex.
        perm = ((init+1) % 3, (init+2) % 3, init)
        rates = np.zeros((5, 5))
        for ii in range(3):
            i = perm[ii]
            for jj in range(3):
                j = perm[jj]
                rates[ii, jj] = left[i, j]+right[i, j]
                if j == (i+1) % 3:
                    rates[ii, jj] += u/epsilon
                elif j == (i+2) % 3:
                    rates[ii, jj] += v/epsilon
            rates[ii, 3] = left[i, 3]
            rates[ii, 4] = right[i, 3]
        eliminate(rates, 0, 3, sink_multiplier)
        eliminate(rates, 1, 3, sink_multiplier)
        logodds = logright-logleft+np.log(rates[2,4])-np.log(rates[2,3])
        result += 1/(1+np.exp(-logodds))/3
    return result


def compute(eps, b, family, endpoint, shape, u=U, v=V, d=D):
    # Richardson extrapolation with the actual grid widths (ceil matters).
    vals = [committor(eps, b, m, family, endpoint, shape,u,v,d) for m in (60,120,240)]
    hs = [b/math.ceil(b*m/eps) for m in (60,120,240)]
    ex = [vals[i+1]+(vals[i+1]-vals[i])/((hs[i]/hs[i+1])**2-1)
          for i in (0,1)]
    return dict(epsilon=eps, b=b, h_coarse=hs[0], h_middle=hs[1], h_fine=hs[2],
                p_coarse=vals[0], p_middle=vals[1], p_fine=vals[2],
                p_extrapolated=ex[-1], extrapolation_change=abs(ex[1]-ex[0]))


def principal(p,u=U,v=V):
    if p == 0.:
        return 0.
    s, t = u+v, u*u+u*v+v*v
    def poly(x):
        return x*(x*x+3*s*x+3*t)-(x+s)*p*p
    return brentq(poly, 0., p, xtol=1e-30)


def momentum(g,u=U,v=V,d=D):
    if g < 1e-14:
        return 0.
    def relation(p):
        return d*p+(principal(p,u,v)/p if p else 0.)-g
    return brentq(relation, 0., g/d+1.)


def weight(g, u, v, d=D):
    s = u+v
    Q = np.array([[-s, u, v], [v, -s, u], [u, v, -s]])
    eye = np.eye(3)
    p = momentum(g,u,v,d)

    def vectors(t):
        mat = Q.T+t*np.diag(FORCE)
        w, ls, rs = eig(mat, left=True, right=True)
        j = w.real.argmax()
        r = rs[:,j].real.copy()
        r /= r.sum()
        l = ls[:,j].real.copy()
        l /= l@r
        return mat, r, l

    def integrand(t):
        mat,r,l = vectors(t)
        lam = principal(t,u,v)
        lp = l@(FORCE*r)
        bordered = np.block([[mat-lam*eye, r[:,None]],
                             [np.ones((1,3)), np.zeros((1,1))]])
        rp = np.linalg.solve(bordered, np.r_[(lp-FORCE)*r,0.])[:3]
        f = -d*t-lam/t
        return -(lam/t**2-lp/t + l@((f+2*d*t+FORCE)*rp))/(f+2*d*t+lp)

    cut = min(2e-5, p/100)
    logk = quad(integrand,cut,p,epsabs=1e-10)[0]+cut*integrand(cut)
    Bmat = np.diag(FORCE-g)
    companion = np.block([[np.zeros((3,3)),eye],[-Q.T/d,-Bmat/d]])
    roots,modes = eig(companion)
    select = (roots.real < -1e-7) | (np.abs(roots) < 1e-7)
    stable = modes[:3,select]
    r = vectors(p)[1]
    amplitudes = np.linalg.solve(stable,-r)
    j = d*np.sum(p*r+(stable*roots[select])@amplitudes).real
    return np.exp(logk)*j


def endpoint_prediction(g,u=U,v=V,d=D):
    direct,reverse = weight(g,u,v,d), weight(g,v,u,d)
    return direct/(direct+reverse)


def extrapolation_length(u,v):
    s=u+v
    Q=np.array([[-s,u,v],[v,-s,u],[u,v,-s]])
    A=np.diag(FORCE)
    bordered=np.block([[Q,np.ones((3,1))],[np.ones((1,3)),np.zeros((1,1))]])
    chi=np.linalg.solve(bordered,np.r_[-FORCE,0.])[:3]
    roots,modes=eig(np.block([[np.zeros((3,3)),np.eye(3)],[-Q/D,A/D]]))
    indices=np.argsort(roots.real)[:2]
    stable=modes[:3,indices]
    return np.linalg.solve(np.column_stack([np.ones(3),stable]),chi)[0].real


def saddle_prediction(eta):
    delta=extrapolation_length(V,U)-extrapolation_length(U,V)
    return np.sqrt(2/DEFF)*delta/4*np.exp(-eta**2/2)/np.sqrt(2*np.pi)/ndtr(eta)


def build_data():
    shapes = [-.75,0.,.75]
    eps_iso = [.006,.01,.02,.04,.06,.10]
    same = []
    for shape in shapes:
        barrier = quad(lambda x: momentum(-restore(x,B,0,B,shape)),0,B)[0]
        for eps in eps_iso:
            same.append(dict(c=shape, action=barrier, **compute(eps,B,0,B,shape)))
    write_table("same_endpoint.csv",same)
    endpoint_values = [.12,.24,.36,.48,.60,.72,.84,.96]
    profiles = [(0,0.,"linear"),(0,.65,"cubic"),(1,.75,"sine-squared")]
    collapse = []
    for family,shape,name in profiles:
        for g in endpoint_values:
            collapse.append(dict(profile=name, endpoint=g, shape=shape,
                                 **compute(.006,B,family,g,shape)))
    write_table("endpoint_collapse.csv",collapse)
    g_grid=np.unique(np.r_[np.linspace(.08,1.02,70),endpoint_values,B])
    theory=[dict(endpoint=g,p_estimate=endpoint_prediction(g)) for g in g_grid]
    write_table("endpoint_theory.csv",theory)
    thresholds=[]
    for b in [.60,.75,1.]:
        for eps in [.002,.004,.006,.01,.02,.04,.06,.10]:
            thresholds.append(compute(eps,b,2,0.,0.))
    write_table("thresholds.csv",thresholds)
    scaling=[]
    for eps in [.0005,.002,.006,.02]:
        for eta in np.linspace(-2,2,13):
            b=B+eta*np.sqrt(eps*DEFF/2)
            scaling.append(dict(eta=eta,scaled_prediction=saddle_prediction(eta),
                                **compute(eps,b,2,0.,0.)))
    write_table("saddle_layer.csv",scaling)
    saddle_points=[]
    for eps in [.0001,.0002,.0005,.001,.002,.006,.02]:
        saddle_points.append(dict(scaled_prediction=saddle_prediction(0.),
                                  **compute(eps,B,2,0.,0.)))
    write_table("saddle_intercept.csv",saddle_points)
    checks=[]
    for eps in [.006,.06,.20]:
        for up,down in [(U,V),(V,U),((U+V)/2,(U+V)/2)]:
            checks.append(dict(epsilon=eps,u=up,v=down,
                               p=committor(eps,B,240,0,B,0.,up,down)))
    write_table("orientation_checks.csv",checks)
    drive=[]
    for u,v,d in [(1.,.20,.025),(.80,.40,.025),(.20,1.,.025),
                  (.80,.15,.05),(1.,.02,.10),(.45,.45,.08)]:
        law=endpoint_prediction(B,u,v,d)
        for eps in [.005,.01,.02]:
            drive.append(dict(u=u,v=v,diffusivity=d,p_prediction=law,
                              **compute(eps,B,0,B,0.,u,v,d)))
    write_table("drive_scan.csv",drive)
    return same,collapse,theory,thresholds,scaling


COLORS = ['#15568a','#a94323','#2d7762']
MKS = ['o','s','^']


def set_figure_type(size):
    """Use the Letter's pdfLaTeX text and math fonts throughout each figure."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': size,
        'text.usetex': True,
        'pgf.texsystem': 'pdflatex',
        'pgf.rcfonts': False,
        'pgf.preamble': r'\usepackage[T1]{fontenc}\usepackage{amsmath}',
    })


def style_axes(axes):
    for ax,letter in zip(axes,"abc"):
        ax.text(0.,1.015,'('+letter+')',fontweight='bold',transform=ax.transAxes,
                va='bottom',ha='left',fontsize=9.5)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(direction='out',length=3,pad=2.5)
        ax.set_axisbelow(True)


def build_plots(same,collapse,theory,thresholds,scaling):
    FIGURES.mkdir(exist_ok=True)
    set_figure_type(8.1)
    plt.rcParams.update({'axes.linewidth':.7,'lines.linewidth':1.3,
       'legend.frameon':False,'legend.fontsize':7})
    fig,axes=plt.subplots(1,3,figsize=(7.,2.4),layout='constrained')
    style_axes(axes)
    ax=axes[0]
    x=np.linspace(0,B,160)
    for i,c in enumerate([-.75,0.,.75]):
        ax.plot(x/B,[-restore(z,B,0,B,c) for z in x],c=COLORS[i],
                ls=['--','-','-.'][i],label=rf'${c:g}$')
    ax.set(xlabel=r'$x/b$',ylabel=r'Inward force $-f(x)$',ylim=(-.035,.97))
    ax.legend(title=r'$c$',title_fontsize=7,loc='lower right',labelspacing=.15,handlelength=1.5)
    ax=axes[1]
    for i,c in enumerate([-.75,0.,.75]):
        sel=[z for z in same if z['c']==c]
        ax.plot([z['epsilon'] for z in sel],[100*z['p_extrapolated'] for z in sel],
                marker=MKS[i],ms=3.4,c=COLORS[i])
    ref=endpoint_prediction(B)
    ax.axhline(100*ref,c='0.20',ls=(0,(3,2)),lw=.9,label='Weak-noise limit')
    ax.set(xscale='log',xlabel=r'$\varepsilon$',ylabel=r'Right exits (\%)',
           ylim=(54.57,54.97))
    ax.set_xticks([.006,.02,.06],['0.006','0.02','0.06'])
    ax.legend(loc='lower left',fontsize=7,handlelength=1.6)
    ax=axes[2]
    ax.plot([z['endpoint'] for z in theory],[100*z['p_estimate'] for z in theory],
            c='.16',label='Asymptotic law',lw=1.2)
    names=['linear','cubic','sine-squared']
    for i,name in enumerate(names):
        sel=[z for z in collapse if z['profile']==name]
        # Hollow symbols at common abscissae nest around one another.
        ax.plot([z['endpoint'] for z in sel],[100*z['p_extrapolated'] for z in sel],
            ls='',marker=MKS[i],mfc='none',mec=COLORS[i],mew=.76,ms=[6,4,3.6][i],
            label=name.capitalize())
    ax.set(xlabel=r'Endpoint force $|f(b)|$',ylabel=r'Right exits (\%)',ylim=(49.85,56))
    ax.legend(loc='lower right',handlelength=1.5,labelspacing=.14)
    fig.savefig(FIGURES/'endpoint-law.pdf',backend='pgf')
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(6.95,2.43),layout='constrained')
    style_axes(axes)
    ax=axes[0]
    for i,b in enumerate([.6,.75,1.]):
        sel=[z for z in thresholds if z['b']==b]
        ax.plot([z['epsilon'] for z in sel],[z['p_extrapolated']-.5 for z in sel],
           marker=MKS[i],c=COLORS[i],ms=3.6,label=rf'$b={b:.2f}$')
    ax.set(xscale='log',yscale='log',ylim=(1.5e-7,.13),
           xlabel=r'$\varepsilon$',ylabel=r'Exit bias $P_R-1/2$')
    ax.legend(loc='lower right',labelspacing=.2)
    ax=axes[1]
    for i,eps in enumerate([.0005,.002,.02]):
        sel=[z for z in scaling if z['epsilon']==eps]
        ax.plot([z['eta'] for z in sel],[(z['p_extrapolated']-.5)/np.sqrt(eps) for z in sel],
            c=COLORS[i],marker=MKS[i],ms=3.6,label=rf'$\varepsilon={eps:g}$')
    eta=np.linspace(-2,2,120)
    ax.plot(eta,saddle_prediction(eta),c='.15',ls='--',lw=1.2,label='Boundary-layer law')
    ax.set(xlabel=r'Scaled threshold $\eta=(b-x_s)/w_s$',
           ylabel=r'$(P_R-1/2)/\sqrt{\varepsilon}$',ylim=(-.008,.29))
    ax.axvline(0,color='.65',lw=.7,ls=':',zorder=0)
    ax.legend(loc='upper right',labelspacing=.2)
    fig.savefig(FIGURES/'threshold-scan.pdf',backend='pgf')
    plt.close(fig)


if __name__=="__main__":
    build_plots(*build_data())
