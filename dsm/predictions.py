"""Predictions of Sec. 4, computed before any run.

The two-mode family is symmetric in the directions orthogonal to e_1, so the flow depends on x_1 only ("Reduction to one
dimension", Sec. 4.1): every prediction is a closed-form or one-dimensional numerical quantity along e_1. Nothing is
sampled here except the sigma_max rule.

    Geometry of the mixture   dens_grid, valley (separatrix x_v), barrier_nats, sigma_crit (overlap level), x1_variance
    Transport (P2)            tail_mass, top_threshold (b_T), frozen_weight
    Bound (P3a)               tv_prior
    One level                 level_pred (VE: P2, P3a, Eq. 4.1), vp_pred (VP)
    Experiments               p1_predictions (B1), b2_predictions (B2), reduction_predictions (B2b)
"""

import math

import numpy as np
import scipy.optimize
import scipy.stats

from .config import gen, seed_of
from .mixture import make_gmm
from .schedules import SIG_MIN, Sched, sigma_max_rule


# ---- Geometry of the mixture along e_1 ------------------------------------------------------------------------------

def dens_grid(gm, c):
    """Density of the level-(1, c) marginal along e_1 and its derivative, on a grid. Returns x, density, derivative."""
    sd_ = math.sqrt(gm.var(1.0, c))
    m = [gm.mu[k, 0].item() for k in range(gm.K)]
    x = np.linspace(min(m) - 6 * sd_, max(m) + 6 * sd_, 4001)
    dens = sum(gm.pi[k].item() * scipy.stats.norm.pdf(x, m[k], sd_) for k in range(gm.K))
    return x, dens, np.gradient(dens, x)


def valley(gm, c):
    """Separatrix x_v (P1): position of the density minimum between the two modes along e_1 at level (1, c)."""
    x, dens, _ = dens_grid(gm, c)
    m = gm.mu[:, 0].numpy()
    between = (x >= m.min()) & (x <= m.max())
    return float(x[between][np.argmin(dens[between])])


def barrier_nats(gm):
    """Barrier seen by plain Langevin (P1): log of the density at the peak of the lighter mode over the density at the
    separatrix, level SIG_MIN, along e_1 (the barrier of the heavier mode is larger)."""
    x, dens, _ = dens_grid(gm, SIG_MIN)
    light = gm.mu[int(np.argmin(gm.pi.numpy())), 0].item()
    return float(np.log(np.interp(light, x, dens) / np.interp(valley(gm, SIG_MIN), x, dens)))


def sigma_crit(gm):
    """Overlap level sigma_c (P3): the largest sigma at which the marginal along e_1 still has two modes,
    from a scan of 600 log-spaced levels (two modes = two sign changes of the derivative from + to -)."""
    levels = np.geomspace(SIG_MIN, 20 * float(gm.mu[:, 0].abs().max()) * 2, 600)
    has_two_modes = [np.sum((d[:-1] > 0) & (d[1:] <= 0)) >= 2 for d in (dens_grid(gm, c)[2] for c in levels)]
    return float(levels[np.max(np.nonzero(has_two_modes)[0])])


def x1_variance(gm):
    """Sigma = Var(x_1) under p (enters the factor R of Eq. 4.1 through tau + Sigma)."""
    mu, pi = gm.mu[:, 0].numpy(), gm.pi.numpy()
    return float((pi * (mu - (pi * mu).sum()) ** 2).sum() + gm.s ** 2)


# ---- Mass-conserving transport (P2) ---------------------------------------------------------------------------------

def tail_mass(gm, a, c, b):
    """P(x_1 > b) under the level-(a, c) marginal:  sum_k pi_k Phibar((b - a mu_k1) / sqrt(v))."""
    sd_ = math.sqrt(gm.var(a, c))
    return float(sum(gm.pi[k].item() * scipy.stats.norm.sf((b - a * gm.mu[k, 0].item()) / sd_) for k in range(gm.K)))


def top_threshold(gm, a, c):
    """Threshold b_T with  q_(a,c)(x_1 > b_T) = pi_1: the preimage of the heavy basin under the monotone 1-d flow,
    found by root-finding."""
    w = 10 * math.sqrt(gm.var(a, c)) + 2 * abs(a) * float(gm.mu[:, 0].abs().max())
    return scipy.optimize.brentq(lambda b: tail_mass(gm, a, c, b) - float(gm.pi[0]), -w, w)


def frozen_weight(gm, a, c, prior_sd):
    """Heavy weight returned by a mass-conserving transport started from N(0, prior_sd^2 I) at level (a, c):
    the prior mass above the threshold, Phibar(b_T / prior_sd)."""
    return float(scipy.stats.norm.sf(top_threshold(gm, a, c) / prior_sd))


# ---- Total-variation bound (P3a) ------------------------------------------------------------------------------------

def tv_prior(gm, a, c, prior_sd):
    """Total variation TV_1 between N(0, prior_sd^2) and the level-(a, c) marginal along e_1:
    an upper bound on the weight error of any sampler started from that prior."""
    sd_ = math.sqrt(gm.var(a, c))
    L = 12 * max(sd_, prior_sd) + 3
    x = np.linspace(-L, L, 20001)
    q = sum(gm.pi[k].item() * scipy.stats.norm.pdf(x, a * gm.mu[k, 0].item(), sd_) for k in range(gm.K))
    r = scipy.stats.norm.pdf(x, 0, prior_sd)
    return 0.5 * float(np.abs(q - r).sum() * (x[1] - x[0]))


# ---- All predictions at one top level -------------------------------------------------------------------------------

def level_pred(gm, sigma_c, st):
    """All predictions for a VE ladder with top level sigma_top = st (prior N(0, st^2 I)):
        w_fr, b_fr  frozen weight and signed frozen bias (P2)
        R, b_sde    contraction factor and signed SDE bias R * b_frozen (Eq. 4.1)
        tv          TV bound (P3a)"""
    w_fr = frozen_weight(gm, 1.0, st, st)
    b_fr = w_fr - float(gm.pi[0])
    R = math.sqrt((min(st, sigma_c) ** 2 + x1_variance(gm)) / (st ** 2 + x1_variance(gm)))
    return dict(st=st, w_fr=w_fr, b_fr=b_fr, R=R, b_sde=R * b_fr, tv=tv_prior(gm, 1.0, st, st))


def vp_pred(gm):
    """Frozen prediction of the VP schedule (150 levels, prior N(0, I)) and its TV bound."""
    a, c = Sched("vp", 150).lev(150)
    w_fr = frozen_weight(gm, a, c, 1.0)
    return dict(w_fr=w_fr, b_fr=w_fr - float(gm.pi[0]), tv=tv_prior(gm, a, c, 1.0))


# ---- Predictions of each experiment ---------------------------------------------------------------------------------

def p1_predictions(settings, shifts, tag):
    """B1 (P1): one row per setting (d, Delta, pi_1) and shift m of the start N(m e_1, sigma_max^2 I), with
    sigma_max from the paper's rule, the separatrix x_v of q_{SIG_MIN}, the barrier, and the prediction
    pred = 1 - Phi((x_v - m) / sigma_max)."""
    rows = []
    for (d, delta, pi1) in settings:
        gm = make_gmm(d, delta, pi1)
        smax = sigma_max_rule(gm, gen(seed_of("smax", d, delta, pi1)))       # std of the starting Gaussian
        xv, bar = valley(gm, SIG_MIN), barrier_nats(gm)
        rows += [dict(tag=tag, setting=(d, delta, pi1), gm=gm, m=m, smax=smax, xv=xv, barrier=bar,
                      pred=float(scipy.stats.norm.sf((xv - m) / smax))) for m in shifts]
    return rows


def b2_predictions(settings, ratios):
    """B2 (P2, P3) in d = 1: one row per setting (Delta, pi_1) and top level sigma_top = ratio * sigma_c (VE),
    plus one VP row per setting. Returns (B2, B2_VP)."""
    B2, B2_VP = [], []
    for (delta, pi1) in settings:
        gm = make_gmm(1, delta, pi1)
        sc = sigma_crit(gm)                                               # overlap level
        for ratio in ratios:
            r = dict(setting=(delta, pi1), gm=gm, sc=sc, **level_pred(gm, sc, ratio * sc))
            r["ratio"] = ratio
            B2.append(r)
        B2_VP.append(dict(setting=(delta, pi1), gm=gm, **vp_pred(gm)))
    return B2, B2_VP


def reduction_predictions(settings, B2, dims, ratios):
    """B2b (P4): the one-dimensional predictions evaluated in dimension d > 1.
        kind "grid": the levels sigma_top = ratio * sigma_c of the d = 1 sweep, for each d in dims
        kind "rule": the paper's sigma_max rule point of each real d (1 and dims), from exact samples of that d
    sigma_c is taken from the d = 1 rows of B2 (it depends on x_1 only). Returns (RED, RED_VP)."""
    RED, RED_VP = [], []
    for (delta, pi1) in settings:
        sc = next(r["sc"] for r in B2 if r["setting"] == (delta, pi1))
        for d in dims:
            gm = make_gmm(d, delta, pi1)
            for ratio in ratios:
                r = dict(kind="grid", d=d, setting=(delta, pi1), gm=gm, sc=sc, **level_pred(gm, sc, ratio * sc))
                r["ratio"] = ratio
                RED.append(r)
        for d in [1] + list(dims):
            gm = make_gmm(d, delta, pi1)
            smax = sigma_max_rule(gm, gen(seed_of("rule", d, delta, pi1)))
            r = dict(kind="rule", d=d, setting=(delta, pi1), gm=gm, sc=sc, **level_pred(gm, sc, smax))
            r["ratio"] = smax / sc
            RED.append(r)
        for d in dims:
            gm = make_gmm(d, delta, pi1)
            RED_VP.append(dict(d=d, setting=(delta, pi1), gm=gm, **vp_pred(gm)))
    return RED, RED_VP
