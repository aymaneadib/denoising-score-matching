"""Samplers driven by a score function sf(x, a, c) (Sec. 2 and Sec. 3).

    run_sampler   plain Langevin at SIG_MIN, or Heun's scheme for the probability-flow ODE (VE or VP)

All steps of `run_sampler` act on tensors of shape (S, n, d): S independent batches of n chains in d dimensions.
References: Song et al. (2021) Eqs. 43-47 and Algs. 4-5.
"""

import math

import torch

from .schedules import SIG_MIN, Sched, beta_vp


# ---- Score functions ------------------------------------------------------------------------------------------------

def exact(gm):
    """Score function sf(x, a, c) of the exact marginals of the mixture gm."""
    return lambda x, a, c: gm.score(x, a, c)


# ---- One step of the ODE scheme -------------------------------------------------------------------------------------

def heun_step(kind, sc, i, x, sf):
    """Heun (explicit trapezoid) step of the probability-flow ODE dx = [f - g^2 s / 2] dt from level i to i-1
    (2 score evaluations)."""
    a, c = sc.lev(i)
    a2, c2 = sc.lev(i - 1)
    s1 = sf(x, a, c)

    if kind == "ve":
        # with tau = sigma^2 the backward flow is dx/dtau = +s/2
        d = sc.c[i] ** 2 - sc.c[i - 1] ** 2
        x_pred = x + 0.5 * d * s1
        s2 = sf(x_pred, a2, c2)
        return x + 0.25 * d * (s1 + s2)

    # VP: dx/dt = -beta(t)/2 (x + s), integrated backwards in t
    h = sc.t[i] - sc.t[i - 1]
    F1 = -0.5 * beta_vp(sc.t[i]) * (x + s1)
    x_pred = x - h * F1
    s2 = sf(x_pred, a2, c2)
    F2 = -0.5 * beta_vp(sc.t[i - 1]) * (x_pred + s2)
    return x - 0.5 * h * (F1 + F2)


# ---- Driver ---------------------------------------------------------------------------------------------------------

def run_sampler(name, gm, sf, kind, nfe, param, S, n, g, sig_max, init_shift=0.0, exact_prior=False):
    """Run one sampler on S independent batches of n chains. Returns x of shape (S, n, d).

    name       : "langevin" (plain, at SIG_MIN) or "heun" (probability-flow ODE)
    sf         : score function sf(x, a, c);   kind: "ve" or "vp";   nfe: number of score evaluations
    param      : step factor of plain Langevin (alpha = param * variance); ignored for "heun"
    sig_max    : top noise level of the VE schedule and std of the VE prior
    init_shift : plain Langevin only, mean shift of the prior along e_1
    exact_prior: start from the exact top-level marginal instead of the paper's prior (diagnostic of prior mismatch)
    """
    d = gm.d
    noise = lambda: torch.randn(S, n, d, generator=g)

    # ---- plain Langevin at the smallest level, started from N(init_shift e_1, sig_max^2 I) ----
    if name == "langevin":
        a, c = 1.0, SIG_MIN
        alpha = param * gm.var(a, c)
        x = sig_max * noise()
        x[..., 0] += init_shift
        for _ in range(nfe):
            x = x + 0.5 * alpha * sf(x, a, c) + math.sqrt(alpha) * noise()
        return x

    # ---- Heun: walks down a schedule from the top level ----
    prior_sd = sig_max if kind == "ve" else 1.0

    def initial_state(sc):
        """Initial state (S, n, d): exact top-level marginal if exact_prior, else the paper's prior."""
        return gm.sample_q((S, n), *sc.lev(sc.N), g) if exact_prior else prior_sd * noise()

    if name == "heun":                                          # two score evaluations per level
        N = nfe // 2
        sc = Sched(kind, N, sig_max)
        x = initial_state(sc)
        for i in range(N, 0, -1):
            x = heun_step(kind, sc, i, x, sf)
        return x

    raise ValueError(name)
